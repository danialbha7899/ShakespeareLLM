# ShakespeareLLM

A Mistral-7B-Instruct chatbot fine-tuned to reply to everyday questions in
**Early Modern English in the style of Shakespearean drama**.

- Base model: [`mistralai/Mistral-7B-Instruct-v0.2`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2)
- Fine-tuned model on the Hub: [`danialbha7899/mistral-7b-shakespeare-chat`](https://huggingface.co/danialbha7899/mistral-7b-shakespeare-chat)
- Training method: 4-bit QLoRA SFT (PEFT + TRL)

---

## Sample replies

| You ask | The bard replies |
|---|---|
| *How is the weather today?* | The weather is hot and dry, like untamed fire in the forest. |
| *How are you today?* | I am well, but with a heavy heart, for our lord is gone. |
| *I am sad. How can I feel better?* | Come, come, my sad friend, let us leave our tears; There is a balm for sorrow that doth lie In laughter. |

---

## Repository layout

```
ShakespeareLLM/
├── data/
│   ├── shakespeare.txt                   # Source corpus (Project Gutenberg)
│   ├── utterances.jsonl                  # Parsed speaker/text utterances
│   ├── shakespeare_chat_partial.jsonl    # Raw GPT-generated Q&A (resumable)
│   ├── shakespeare_chat_train.jsonl      # 2,409 training examples
│   └── shakespeare_chat_val.jsonl        # 126 validation examples
├── scripts/
│   ├── parse_shakespeare.py              # Step 1: text -> utterances
│   └── build_chat_dataset.py             # Step 2: utterances -> chat Q&A
├── training/
│   └── shakepeare.ipynb                  # Step 3: QLoRA fine-tune (Colab)
├── model/                                # Local copy of LoRA adapter + tokenizer
├── requirements.txt
└── README.md
```

---

## Pipeline overview

```
shakespeare.txt
      │
      │  parse_shakespeare.py
      ▼
utterances.jsonl                  (~7.6k speaker-tagged lines)
      │
      │  build_chat_dataset.py    (windows of 6 lines -> GPT-4o-mini)
      ▼
shakespeare_chat_train.jsonl      (modern question / Shakespearean answer)
shakespeare_chat_val.jsonl
      │
      │  training/shakepeare.ipynb   (QLoRA on Mistral-7B-Instruct-v0.2)
      ▼
LoRA adapter  ──merge──▶  danialbha7899/mistral-7b-shakespeare-chat
                                              │
                                              ▼
                                   chat(user_input) -> Shakespeare reply
```

---

## Step 1 — Collect and parse the corpus

We start from the Project Gutenberg complete works of Shakespeare
(`data/shakespeare.txt`). The parser walks the text line by line, treats any
full line of the form `NAME:` as a speaker label, and groups everything between
two speaker labels as that speaker's utterance.

```bash
python scripts/parse_shakespeare.py \
    --input data/shakespeare.txt \
    --output data/utterances.jsonl \
    --min-chars 8
```

Each output row looks like:

```json
{"id": 42, "speaker": "HAMLET", "text": "To be, or not to be, that is the question..."}
```

This produced **~7,640 utterances**.

---

## Step 2 — Generate (modern question, Shakespearean answer) pairs

The model only sees Shakespeare's *answers* during training, but we still need
**modern English questions** to pair them with so the model learns to map
casual questions to Bard-style replies. We ask GPT-4o-mini to do that, grounded
in the source dialogue.

`scripts/build_chat_dataset.py`:

1. Slides a window of **6 utterances** over the corpus with **stride 3**.
2. For each window, sends GPT-4o-mini a prompt asking for one JSON object with:
   - `question` — a plain modern-English question about the exchange (with
     varied templates: why / how / factual / casual / etc., picked randomly).
   - `answer` — a Shakespeare-styled reply, grounded in the dialogue and
     reusing phrases from it where possible.
3. Writes raw outputs to `shakespeare_chat_partial.jsonl` (so re-runs resume
   instead of re-billing).
4. Deduplicates by SHA-256 of `(question, answer)`, shuffles with a fixed seed,
   and splits 95/5 train/val.

```bash
# Requires OPENAI_API_KEY in .env or environment
python scripts/build_chat_dataset.py \
    --window 6 --stride 3 \
    --model gpt-4o-mini \
    --val-fraction 0.05
```

Each training row is a chat-format JSON line:

```json
{"messages": [
  {"role": "system",    "content": "Reply in Early Modern English in the style of Shakespearean drama."},
  {"role": "user",      "content": "What does Lady Anne accuse Gloucester of?"},
  {"role": "assistant", "content": "For that he hath done unworthy slaughter upon others..."}
]}
```

Final dataset: **2,409 train / 126 val** examples.

---

## Step 3 — Fine-tune Mistral-7B with QLoRA

Done in `training/shakepeare.ipynb` on a single Colab T4/A100. Key choices:

| | |
|---|---|
| Base model | `mistralai/Mistral-7B-Instruct-v0.2` |
| Quantization (load) | 4-bit NF4, double-quant, fp16 compute (`BitsAndBytesConfig`) |
| LoRA | r = 16, α = 32, dropout = 0.05, on `q_proj` / `k_proj` / `v_proj` / `o_proj` |
| Trainer | TRL `SFTTrainer` |
| Sequence length | 768 (truncate + pad) |
| Batch | 4 × 2 grad-accum = effective 8 |
| Optimizer | AdamW (`adamw_torch`), lr 2e-4, cosine schedule, 5 % warmup |
| Epochs | 4 |
| Total steps | 1,208 |

After training the LoRA adapter is merged back into the base weights with
`model.merge_and_unload()` and pushed to the Hub:

```python
from huggingface_hub import notebook_login
notebook_login()  # Use a write-scoped token

repo_name = "danialbha7899/mistral-7b-shakespeare-chat"
model.push_to_hub(repo_name)
tokenizer.push_to_hub(repo_name)
```

---

## How to run the model yourself

### Option A — Open in Google Colab (easiest, free GPU)

If you don't have a GPU locally, the simplest way to test (or even retrain)
the model is to import the notebook and the dataset files into
[Google Colab](https://colab.research.google.com/) and run them on Colab's
free T4 GPU.

**1. Put the dataset files in Google Drive.**

Create the folder `Colab Notebooks/Shakespeare-LLM/` in your Drive and upload
these files into it (the notebook expects this exact path):

- `data/shakespeare_chat_train.jsonl`
- `data/shakespeare_chat_val.jsonl`

**2. Upload the notebook to Colab.**

In Colab: **File → Upload notebook** and pick `training/shakepeare.ipynb` from
this repo. (Alternatively, push this repo to GitHub and open the notebook with
a one-click link of the form
`https://colab.research.google.com/github/<user>/<repo>/blob/main/training/shakepeare.ipynb`.)

**3. Switch the runtime to GPU.**

**Runtime → Change runtime type → T4 GPU** (free) and click **Save**.

**4. Run the notebook.**

- To **just chat with the already-trained model**, skip ahead to the final
  cells where the merged model is loaded from
  `danialbha7899/mistral-7b-shakespeare-chat` and a `chat()` helper is
  defined. Try `chat("How is the weather today?")`.
- To **retrain from scratch** on Colab, run all cells top to bottom. The
  notebook will mount Drive, load the JSONL files you uploaded in step 1,
  fine-tune for 4 epochs (~30–60 min on T4), merge the LoRA adapter, and push
  the result to your own Hugging Face repo (you'll be asked for a
  write-scoped HF token).

### Option B — Python + Hugging Face `transformers` (run locally with a GPU)

You will need a CUDA GPU with ~16 GB VRAM for fp16, or ~6 GB with 4-bit
quantization.

```bash
pip install transformers accelerate torch sentencepiece
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "danialbha7899/mistral-7b-shakespeare-chat"
tokenizer = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(
    repo,
    torch_dtype=torch.float16,
    device_map="auto",
)

def chat(user_input):
    prompt = f"""<s>[INST] <<SYS>>
Reply in Early Modern English in the style of Shakespearean drama.
<</SYS>>

{user_input} [/INST]"""

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    output = model.generate(
        **inputs,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
    )

    return tokenizer.decode(output[0], skip_special_tokens=True)

print(chat("How is the weather today?"))
```

The training data always uses the system message
`Reply in Early Modern English in the style of Shakespearean drama.` and the
Mistral instruct format `[INST] <<SYS>>...<</SYS>>\n\n{user_input} [/INST]`.
Re-using that exact format at inference time gives the best results.

### Option C — No GPU? Run a 4-bit GGUF locally with Ollama

For people without a GPU, the cleanest path is to convert the merged model to
a Q4_K_M GGUF and serve it via [Ollama](https://ollama.com/).

1. Convert once on Colab (or any machine with the model checkout) using
   [`gguf-my-repo`](https://huggingface.co/spaces/ggml-org/gguf-my-repo) —
   paste `danialbha7899/mistral-7b-shakespeare-chat`, pick `Q4_K_M`, submit.
   It commits the GGUF back to the same repo.
2. Download the `.gguf` file into a working directory and create a file named
   `Modelfile` next to it with these contents (update the `FROM` line to match
   your filename):

   ```text
   FROM ./shakespeare-lora-merged.q4_k_m.gguf

   SYSTEM Reply in Early Modern English in the style of Shakespearean drama.

   PARAMETER temperature 0.7
   PARAMETER num_ctx 4096
   ```
3. Run:
   ```bash
   ollama create shakespeare-tone -f Modelfile
   ollama run shakespeare-tone "How is the weather today?"
   ```

---

## Reproducing the project end-to-end

```bash
# 1. clone and install
git clone <this repo>
cd ShakespeareLLM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. (optional) regenerate the dataset from raw text
echo 'OPENAI_API_KEY=sk-...' > .env
python scripts/parse_shakespeare.py
python scripts/build_chat_dataset.py

# 3. open training/shakepeare.ipynb in Google Colab and run all cells
#    (see "Option A" above for the exact Drive folder layout it expects)
```

---

## Credits & license

- Source text: William Shakespeare, public domain (Project Gutenberg).
- Base model: Mistral AI's
  [`Mistral-7B-Instruct-v0.2`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2),
  Apache-2.0.
- Question generation: OpenAI `gpt-4o-mini` (used only for synthesizing modern
  questions paired with Shakespeare's own words; see OpenAI usage policies).
- Fine-tuning stack: 🤗 `transformers`, `peft`, `trl`, `bitsandbytes`,
  `datasets`, `accelerate`.

This project is provided for educational and creative purposes. The fine-tuned
model inherits the base model's license (Apache-2.0).
