#!/usr/bin/env python3
"""
Parse Project Gutenberg-style Shakespeare script lines into utterances JSONL.

Speaker lines are required to span the full line: "NAME:" with optional trailing
whitespace, so mid-line colons (e.g. "brave Titus:") are not treated as speakers.

Usage:
  python scripts/parse_shakespeare.py [--input PATH] [--output PATH] [--min-chars N]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

# Full line only: Name starts with capital; allow letters, digits, spaces, . ' -
SPEAKER_LINE = re.compile(r"^([A-Z][A-Za-z0-9 .'\-]*):\s*$")


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description="Parse shakespeare.txt into utterances.jsonl")
    p.add_argument(
        "--input",
        type=Path,
        default=root / "data" / "shakespeare.txt",
        help="Path to shakespeare.txt",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=root / "data" / "utterances.jsonl",
        help="Output JSONL path",
    )
    p.add_argument(
        "--min-chars",
        type=int,
        default=8,
        help="Drop utterances shorter than this (after whitespace normalize); "
        "keep short interjections like 'Speak, speak.'",
    )
    return p.parse_args()


def normalize_ws(s: str) -> str:
    return " ".join(s.split())


def parse_utterances(
    lines: list[str],
    min_chars: int,
) -> list[dict]:
    utterances: list[dict] = []
    current_speaker: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_speaker, current_lines
        if not current_speaker:
            current_lines = []
            return
        text = normalize_ws("\n".join(current_lines))
        if len(text) >= min_chars:
            utterances.append({"id": len(utterances), "speaker": current_speaker, "text": text})
        current_speaker = None
        current_lines = []

    for raw in lines:
        line = raw.rstrip("\n\r")
        m = SPEAKER_LINE.match(line)
        if m:
            flush()
            current_speaker = m.group(1).strip()
        elif current_speaker is not None:
            if line.strip() or current_lines:
                current_lines.append(line)
        # Skip prologue garbage before first speaker if any

    flush()
    # Re-index ids sequentially after filters
    for i, u in enumerate(utterances):
        u["id"] = i
    return utterances


def main() -> int:
    args = parse_args()
    if not args.input.is_file():
        print(f"Input not found: {args.input}", file=sys.stderr)
        return 1
    text = args.input.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    utterances = parse_utterances(lines, args.min_chars)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for u in utterances:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"Wrote {len(utterances)} utterances to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
