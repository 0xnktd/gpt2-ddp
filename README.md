# GPT-2 DDP

A from-scratch GPT-2 (124M) implementation trained with PyTorch Distributed Data Parallel on Modal.

## Setup

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Usage

### 1. Create Modal secret for W&B logging

```bash
modal secret create wandb WANDB_API_KEY=<your-key>
```

### 2. Preprocess OpenWebText

Downloads and tokenizes [OpenWebText](https://huggingface.co/datasets/Geralt-Targaryen/openwebtext2) into a binary file on a Modal Volume.

```bash
uv run modal run modal_launch.py::preprocess
```

### 3. Train

Launches DDP training on 4x A100 GPUs on Modal. Logs to Weights & Biases.

```bash
uv run modal run modal_launch.py
```

### Local commands

```bash
# Verify model param count (~124M)
uv run python model.py

# Print default config
uv run python config.py

# Train locally (requires CUDA GPUs)
uv run python train.py
```

## Architecture

- **config.py** — `GPT2Config` and `DatasetConfig` dataclasses
- **model.py** — GPT-2 model: `CausalSelfAttention`, `MLP`, `TransformerBlock`, `GPT2` with weight tying between token embeddings and output head
- **data.py** — OpenWebText preprocessing (tokenize with tiktoken, write uint16 memmap) and `OpenWebTextDataset` for training
- **train.py** — DDP training loop with mixed precision (bfloat16), AdamW with weight decay, gradient clipping
- **modal_launch.py** — Modal app with `preprocess` and `run_training` functions, W&B secret injection

## Training config

| Param | Value |
|---|---|
| Model | GPT-2 124M (12 layers, 12 heads, 768 dim) |
| Context | 1024 tokens |
| Optimizer | AdamW (lr=6e-4, betas=0.9/0.95, weight decay=0.1) |
| Precision | bfloat16 autocast |
| GPUs | 4x A100 (Modal) |
| Data | OpenWebText (~12.7B tokens) |
