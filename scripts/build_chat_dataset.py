#!/usr/bin/env python3
"""
Build chat JSONL for fine-tuning: dialogue windows -> OpenAI -> question (modern) + answer (Shakespeare-style).

Loads OPENAI_API_KEY from a `.env` file in the project root (if present), or from the environment.

Usage:
  python scripts/build_chat_dataset.py [--utterances PATH] [--partial PATH] \\
    [--train PATH] [--val PATH] [--window 6] [--stride 3] [--model gpt-4o-mini] \\
    [--limit N] [--dry-run]

Resume: reuses segment_ids already present in the partial file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

QUESTION_STYLES = [
    "Ask a specific question about a person or action in the dialogue",
    "Ask a 'why' question",
    "Ask a 'how' question",
    "Ask a direct factual question",
    "Ask a descriptive question like 'What are they doing?'",
    "Ask a short casual question like 'What's going on here?'"
]

def pick_style():
    return random.choices(
        QUESTION_STYLES,
        weights=[3, 2, 2, 3, 2, 1],  # casual lowest weight
        k=1
    )[0]


def load_dotenv_from_project_root() -> Path:
    """Load `.env` from repo root; does not override existing env vars."""
    root = Path(__file__).resolve().parents[1]
    try:
        from dotenv import load_dotenv
    except ImportError:
        return root
    load_dotenv(root / ".env", override=False)
    return root


SYSTEM_DEFAULT = (
    "Reply in Early Modern English in the style of Shakespearean drama."
)

USER_INSTRUCTION = """You are given a short excerpt from a Shakespeare play (speaker labels and lines).

1) Write one plain, modern English question that a reader might ask about this exchange.

IMPORTANT:
- Vary the type of question across examples.
- Use a mix of:
  • why / what / how questions
  • direct factual questions
  • specific questions tied to names or actions in the dialogue
  • occasional casual questions (e.g., "What's going on here?")

- DO NOT overuse vague questions like:
  • "What's the problem?"
  • "What's going on?"
- Prefer specific and meaningful questions when possible.

2) Write an answer in Shakespearean / Early Modern English style.

IMPORTANT:
- The answer must be CLEAR and directly answer the question.
- Do not be vague or overly poetic without meaning.
- Stay strictly grounded in the dialogue.
- Do NOT introduce new facts not present in the excerpt.
- Reuse and weave phrases from the dialogue where possible.
- Do not add interpretation or explanation beyond what is clearly supported by the dialogue.

Return ONLY valid JSON with exactly these keys: "question" and "answer".
No markdown, no extra keys.

--- DIALOGUE ---
"""


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="OpenAI dialogue -> chat JSONL dataset")
    p.add_argument(
        "--utterances",
        type=Path,
        default=root / "data" / "utterances.jsonl",
        help="Input utterances from parse_shakespeare.py",
    )
    p.add_argument(
        "--partial",
        type=Path,
        default=root / "data" / "shakespeare_chat_partial.jsonl",
        help="Append raw generations here (for resume)",
    )
    p.add_argument(
        "--train",
        type=Path,
        default=root / "data" / "shakespeare_chat_train.jsonl",
        help="Output train JSONL (messages only)",
    )
    p.add_argument(
        "--val",
        type=Path,
        default=root / "data" / "shakespeare_chat_val.jsonl",
        help="Output validation JSONL (messages only)",
    )
    p.add_argument("--window", type=int, default=6, help="Utterances per chunk")
    p.add_argument("--stride", type=int, default=3, help="Step between chunk starts")
    p.add_argument("--model", type=str, default="gpt-4o-mini", help="OpenAI model id")
    p.add_argument("--temperature", type=float, default=0.35)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--limit", type=int, default=0, help="Max new API calls (0 = all)")
    p.add_argument(
        "--no-system",
        action="store_true",
        help="Omit system message from output rows",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print one sample prompt and exit (no API)",
    )
    return p.parse_args()


def load_utterances(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_segments(
    utterances: list[dict],
    window: int,
    stride: int,
) -> list[dict]:
    segments: list[dict] = []
    n = len(utterances)
    if n < window:
        return segments
    last_start = n - window
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)
    for start in starts:
        chunk = utterances[start : start + window]
        lines: list[str] = []
        for u in chunk:
            lines.append(f"{u['speaker']}: {u['text']}")
        segments.append(
            {
                "segment_id": start,
                "dialogue": "\n".join(lines),
                "end_speaker": chunk[-1]["speaker"],
            }
        )
    return segments


def load_done_ids(partial_path: Path) -> set[int]:
    done: set[int] = set()
    if not partial_path.is_file():
        return done
    with partial_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            done.add(int(obj["segment_id"]))
    return done


def call_openai_json(
    client,
    model: str,
    dialogue_block: str,
    temperature: float,
) -> dict:
    """Call OpenAI chat completions; return parsed JSON dict with question/answer."""
    style = pick_style()

    user_content = (
    USER_INSTRUCTION
    + f"\nAdditional instruction: {style}.\n"
    + "The question must be specific and meaningful.\n"
    + "Avoid vague questions like 'What's happening?' unless absolutely necessary.\n\n"
    + dialogue_block
    )
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You output only compact JSON objects. "
                            "Follow the user's format exactly."
                        ),
                    },
                    {"role": "user", "content": user_content},
                ],
                response_format={"type": "json_object"},
                temperature=temperature,
            )
            raw = resp.choices[0].message.content
            if not raw:
                raise ValueError("Empty completion")
            return json.loads(raw)
        except Exception as e:
            last_err = e
            time.sleep(2**attempt)
    raise RuntimeError(f"OpenAI call failed after retries: {last_err}")


def normalize_key(q: str, a: str) -> str:
    qn = re.sub(r"\s+", " ", q.strip().lower())
    an = re.sub(r"\s+", " ", a.strip().lower())
    return hashlib.sha256(f"{qn}\n{an}".encode()).hexdigest()


def messages_row(
    question: str,
    answer: str,
    include_system: bool,
) -> dict:
    messages: list[dict] = []
    if include_system:
        messages.append({"role": "system", "content": SYSTEM_DEFAULT})
    messages.extend(
        [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": answer.strip()},
        ]
    )
    return {"messages": messages}


def finalize_train_val(
    partial_path: Path,
    train_path: Path,
    val_path: Path,
    seed: int,
    val_fraction: float,
    include_system: bool,
) -> tuple[int, int]:
    rows_raw: list[dict] = []
    with partial_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows_raw.append(json.loads(line))

    seen_hashes: set[str] = set()
    deduped: list[dict] = []
    for row in rows_raw:
        q = row.get("question", "")
        a = row.get("answer", "")
        if not q or not a:
            continue
        h = normalize_key(q, a)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        deduped.append(
            messages_row(q, a, include_system)
            | ({"segment_id": row["segment_id"]} if "segment_id" in row else {})
        )

    rng = random.Random(seed)
    rng.shuffle(deduped)
    if not deduped:
        train_set, val_set = [], []
    elif len(deduped) == 1:
        train_set, val_set = deduped, []
    else:
        n_val = max(1, int(len(deduped) * val_fraction))
        val_set = deduped[:n_val]
        train_set = deduped[n_val:]

    def strip_meta(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            if "segment_id" in r:
                r = {"messages": r["messages"]}
            out.append(r)
        return out

    train_set = strip_meta(train_set)
    val_set = strip_meta(val_set)

    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_set:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for r in val_set:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(train_set), len(val_set)


def main() -> int:
    load_dotenv_from_project_root()
    args = parse_args()
    if not args.utterances.is_file():
        print(f"Missing utterances: {args.utterances}", file=sys.stderr)
        return 1

    utterances = load_utterances(args.utterances)
    segments = build_segments(utterances, args.window, args.stride)
    if args.dry_run:
        if not segments:
            print("No segments (utterances shorter than window?)", file=sys.stderr)
            return 1
        print(USER_INSTRUCTION + segments[0]["dialogue"])
        print(f"\n[dry-run] Would call model={args.model} for {len(segments)} segments", file=sys.stderr)
        return 0

    done = load_done_ids(args.partial)
    to_run = [s for s in segments if s["segment_id"] not in done]
    if args.limit > 0:
        to_run = to_run[: args.limit]

    try:
        from openai import OpenAI
    except ImportError:
        print("Install openai: pip install openai", file=sys.stderr)
        return 1

    client = OpenAI()
    args.partial.parent.mkdir(parents=True, exist_ok=True)

    new_count = 0
    with args.partial.open("a", encoding="utf-8") as partial_f:
        for seg in to_run:
            try:
                result = call_openai_json(
                    client,
                    args.model,
                    seg["dialogue"],
                    args.temperature,
                )
            except Exception as e:
                print(f"segment_id={seg['segment_id']} error: {e}", file=sys.stderr)
                continue
            q = result.get("question", "").strip()
            a = result.get("answer", "").strip()
            if not q or not a:
                print(f"segment_id={seg['segment_id']} missing keys, skip", file=sys.stderr)
                continue
            record = {
                "segment_id": seg["segment_id"],
                "question": q,
                "answer": a,
            }
            partial_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            partial_f.flush()
            new_count += 1

    print(f"Appended {new_count} new rows to {args.partial}", file=sys.stderr)

    n_train, n_val = finalize_train_val(
        args.partial,
        args.train,
        args.val,
        args.seed,
        args.val_fraction,
        include_system=not args.no_system,
    )
    print(f"Wrote train={n_train} val={n_val} -> {args.train} , {args.val}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
