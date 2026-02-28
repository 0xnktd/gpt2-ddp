# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A from-scratch GPT-2 (124M) implementation with Distributed Data Parallel (DDP) training on Modal.com. Python 3.13, managed with `uv`. Training logs to Weights & Biases.

## Commands

```bash
# Install dependencies
uv sync

# Run the model sanity check (prints param count: ~124M)
uv run python model.py

# Print default config
uv run python config.py

# Preprocess OpenWebText on Modal (tokenize → uint16 memmap on Modal Volume)
uv run modal run modal_launch.py::preprocess

# Train on Modal (4x A100, DDP)
uv run modal run modal_launch.py

# Train locally (requires CUDA GPUs)
uv run python train.py

# Debug dataset on Modal notebook
uv run python debug_data.py
```

## Architecture

Two config dataclasses in `config.py`: `GPT2Config` (model hyperparams) and `DatasetConfig` (dataset repo, bin path, batch size).

**Model** (`model.py`):
- `GPT2` → `nn.ModuleDict` containing `wte` (token embed), `wpe` (positional embed), `h` (list of `TransformerBlock`s), `ln_f` (final LayerNorm)
- `TransformerBlock` = pre-norm LayerNorm → `CausalSelfAttention` (residual) → pre-norm LayerNorm → `MLP` (residual)
- `CausalSelfAttention`: manual QKV split, causal mask registered as buffer, no flash attention yet
- Weight tying: `wte.weight` is shared with `lm_head.weight`
- Custom `LayerNorm` (not `nn.LayerNorm`) with explicit `gamma`/`beta` parameters

**Data** (`data.py`):
- `preprocess_dataset()`: downloads from HuggingFace, tokenizes with tiktoken `gpt2` encoding via `datasets.map()` with `num_proc`, writes uint16 memmap binary
- `OpenWebTextDataset`: reads memmap, returns non-overlapping `(x, y)` chunks of `block_size` shifted by 1
- Data stored on Modal Volume `gpt2-data` at `/data/train.bin` (~12.7B tokens, ~23.7 GiB)

**Training** (`train.py`):
- `setup()` / `cleanup()` manage `torch.distributed` process group (NCCL backend)
- `train(rank, world_size)` — called by `mp.spawn`, each rank gets one GPU
- DDP wrapping, `DistributedSampler`, mixed precision via `torch.autocast(dtype=bfloat16)`
- AdamW with separate param groups: weight decay 0.1 for 2D params (linear weights), 0.0 for 1D params (biases, LayerNorm)
- Gradient clipping at 1.0, lr=6e-4, betas=(0.9, 0.95)
- Rank 0 logs to W&B and saves checkpoints to `/data/checkpoints/`

**Modal** (`modal_launch.py`):
- Image: debian slim + torch/numpy/datasets/tiktoken/wandb, local code copied via `add_local_dir`
- `preprocess()`: CPU-only function, tokenizes dataset to Modal Volume, must call `volume.commit()`
- `run_training()`: 4x A100, W&B secret injected, uses `mp.spawn` to launch DDP
- `@app.local_entrypoint()` → `run_training.remote()`

**Not yet implemented**: `generate.py`, `utils.py`

## Key Design Notes

- `CausalSelfAttention` uses manual scaled dot-product attention (not `F.scaled_dot_product_attention`) — relevant when adding flash attention.
- Default config matches GPT-2 124M (12 layers, 12 heads, 768 embed dim, 1024 context).
- Modal Volume `gpt2-data` persists preprocessed data across runs — only preprocess once.
- W&B API key stored as Modal secret `wandb` — create with `modal secret create wandb WANDB_API_KEY=<key>`.
- Checkpoints saved as `model.module.state_dict()` (unwrap DDP) on rank 0 only.
- If preprocessing is interrupted, the memmap will have trailing zeros — must rerun to completion.
