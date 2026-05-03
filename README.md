## Fine-tune `loubb/aria-medium-base` on MAESTRO (MIDI)

This repo tokenizes piano MIDI into fixed-length token blocks using Aria's tokenizer, then fine-tunes the causal LM with Hugging Face `Trainer`.

Reference model: [`loubb/aria-medium-base`](https://huggingface.co/loubb/aria-medium-base)

### Setup

Use **Python 3.11+** (the `aria-utils` tokenizer package requires it). Aria’s tooling is vendored under `vendor/aria-utils` and installed from disk (avoids fragile `git+` installs behind some corporate proxies).

```bash
cd aria-maestro-finetune
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install ./vendor/aria-utils
pip install -e .
```

### 0) (Optional) Download the base model for offline use

If `huggingface.co` is blocked or you want a fully local run, on a machine that **can** reach the Hub, download a snapshot and copy the folder to this project (e.g. `models/loubb--aria-medium-base/`), then pass `--model_name_or_path` to the scripts below. See `models/README.txt`.

### 1) Get MAESTRO MIDI

You can either:

- **Option A (recommended)**: download MAESTRO yourself (for license clarity), and point the scripts at the folder that contains `.mid`/`.midi`.
- **Option B**: try loading it through `datasets` if it's available in your environment.

### 2) Tokenize and pack into blocks

This scans a folder of MIDI files and writes packed arrays to `data/packed/`.

```bash
python scripts/prepare_tokens.py \
  --model_name_or_path loubb/aria-medium-base \
  --midi_root /path/to/maestro \
  --out_dir data/packed \
  --block_size 2048 \
  --val_ratio 0.02
```

Outputs:
- `data/packed/train.npy` (shape: `[num_blocks, block_size]`, dtype int32)
- `data/packed/val.npy`
- `data/packed/stats.json`

### 3) Fine-tune

```bash
python scripts/train.py \
  --packed_dir data/packed \
  --output_dir runs/aria-maestro \
  --model_name_or_path loubb/aria-medium-base \
  --block_size 2048 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-5 \
  --num_train_epochs 1
```

To cap how long training runs (for smoke tests or limited GPU time), add e.g. `--max_steps 500` together with smaller `--eval_steps` / `--save_steps`.

### 4) Generate a continuation (audition)

```bash
python scripts/generate.py \
  --checkpoint runs/aria-maestro \
  --prompt_midi /path/to/prompt.mid \
  --out_midi out/continuation.mid \
  --prompt_tokens 512 \
  --max_length 2048 \
  --temperature 0.97 \
  --top_p 0.95
```

### Notes on "better sound"

This model is **symbolic MIDI**: fine-tuning changes *musical structure and performance tokens*, not audio timbre. If you want better *audio sound*, you’ll also need a **MIDI-to-audio renderer** (piano VST / SoundFont / diffusion audio model) downstream.
