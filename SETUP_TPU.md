# TPU Setup Guide (v6e-8)

Step-by-step environment setup and training pipeline for Google Cloud TPU v6e-8 (8 Trillium chips, 32 GB HBM each, 918 TFLOPS BF16/chip).

## Prerequisites

- Google Cloud TPU v6e-8 (spot or on-demand)
- Host: 180 vCPUs, 1.4 TB RAM
- Python 3.10+ for training, Python 3.11+ for inference (vLLM requires 3.11)
- A Hugging Face account with access to gated models (Gemma 3 requires accepting Google's terms)

## Environment Setup

Two separate virtual environments are needed: one for training (PyTorch/XLA), one for inference (vLLM on TPU).

### Training Environment (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements_tpu.txt
```

`requirements_tpu.txt` installs torch 2.9.0, torch_xla 2.9.0, transformers, peft, trl, datasets, timm, and supporting packages.

### libtpu

`torch_xla` requires `TPU_LIBRARY_PATH` to point to `libtpu.so`. The shell scripts resolve this automatically:

```bash
pip install libtpu==2.9.0 -f https://storage.googleapis.com/libtpu-releases/index.html
export TPU_LIBRARY_PATH=$(python -c "import libtpu; print(libtpu.get_library_path())")
```

Or let `run_5epoch_tpu.sh` handle it — it finds `libtpu` via `libtpu.get_library_path()` and exits with an error message if it's not installed.

### Inference Environment (Python 3.11+)

vLLM on TPU requires Python 3.11 and a separate environment from the training stack:

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
pip install vllm  # TPU-compatible build
```

## TPU Runtime Variables

The following environment variables must be set before running any TPU script. Training scripts set `PJRT_DEVICE=TPU` internally, but you can also set them in the shell:

```bash
export PJRT_DEVICE=TPU
export XLA_USE_BF16=0          # Precision is controlled via torch.autocast, not this flag
export HF_HUB_VERBOSITY=warning
```

## Authenticate

All training scripts read the Hugging Face token from `.env` in the project root:

```bash
echo "HF_TOKEN=your_token_here" > .env
```

## Data Root

TPU training scripts default `DATA_ROOT` to the repo root (not `/workspace` like GPU scripts). Override if needed:

```bash
export DATA_ROOT=/path/to/storage
```

## XLA Compilation Cache

First-run XLA graph compilation takes 5–10+ minutes. Persisting the cache avoids recompilation after spot preemption or restart. `setup_xla_cache()` in `training/kaggle_upload.py` configures this automatically — it is called at the top of every TPU training script before any `torch_xla` imports.

The cache location defaults to `{OUTPUT_DIR}/xla_cache` and can be overridden:

```bash
export XLA_PERSISTENT_CACHE_PATH=/path/to/xla_cache
```

## Kaggle Checkpoint Upload (Spot Instance Persistence)

TPU scripts support opt-in background uploads to Kaggle Datasets so checkpoints survive preemption. Uploads never block training — they run in a daemon thread.

To enable, add to `.env`:

```bash
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
KAGGLE_UPLOAD=1
```

Without `KAGGLE_UPLOAD=1`, the `KaggleUploader` is instantiated but does nothing. The variable defaults to `"0"` (disabled).

## Download Models & Datasets

```bash
source .venv/bin/activate
python setup/download_models.py    # → $DATA_ROOT/models/
python setup/download_datasets.py  # → $DATA_ROOT/datasets/
```

## LLM Training Pipeline (SFT + DPO)

TPU training uses PyTorch/XLA with 8-chip data parallelism via `xmp.spawn()`. Each script launches one process per chip. The training loop is hand-rolled (not TRL) to support XLA constraints.

**Key differences from GPU training:**
- `xmp.spawn()` instead of `torchrun`
- `MpDeviceLoader` for overlapped host→TPU data transfer
- `xm.reduce_gradients()` then `clip_grad_norm_()` (XLA-safe gradient reduction order)
- `xm.mark_step()` to flush the lazy execution graph
- `xm.save()` for mid-training checkpoints (avoids SIGSEGV from `model.cpu()` mid-graph)
- Gradient checkpointing is **not supported** on PyTorch XLA 2.9 — `seq_len=1024` is used instead of 2048, which fits within 32 GB HBM per chip
- DPO is implemented manually (PEFT adapter toggling for reference policy), not via TRL `DPOTrainer`

### SFT Hyperparameters (hardcoded in each script)

| Parameter | Value | Note |
|---|---|---|
| max_seq_length | 1024 | 2048 OOMs on 32 GB HBM |
| per_chip_batch_size | 2 | |
| gradient_accumulation_steps | 1 | effective batch = 8 × 2 × 1 = 16 |
| num_epochs | 1 | 1 epoch over 20K samples |
| learning_rate | 2e-4 | QLoRA paper default |
| warmup_ratio | 0.03 | 3% warmup |
| weight_decay | 0.01 | |
| max_grad_norm | 1.0 | |
| lora_r | 32 | matches GPU config |
| lora_alpha | 64 | 2×r |
| lora_dropout | 0.05 | |
| optimizer | AdamW | betas=(0.9, 0.999) |
| save_every | 200 steps | 3 checkpoints kept |

### DPO Hyperparameters (hardcoded in each script)

| Parameter | Value | Note |
|---|---|---|
| max_seq_length | 1024 | |
| per_chip_batch_size | 1 | DPO needs 4 forward passes per step |
| gradient_accumulation_steps | 2 | effective batch = 8 × 1 × 2 = 16 |
| num_epochs | 1 | |
| learning_rate | 5e-6 | ~40× lower than SFT |
| warmup_ratio | 0.1 | 10% warmup for DPO stability |
| beta | 0.1 | KL penalty strength |
| lora_r | 16 | lower than SFT |
| lora_alpha | 16 | 1×r for DPO |
| save_every | 100 steps | 3 checkpoints kept |

### Gemma 3 4B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/tpu/finetune_gemma3.py
python inference/tpu/merge_lora_gemma3.py      # → $DATA_ROOT/output/gemma3-4b-sft-merged/

# Stage 2: DPO (requires SFT merge to be done first)
python training/tpu/dpo_gemma3.py
python inference/tpu/merge_lora_dpo_gemma3.py  # → $DATA_ROOT/output/gemma3-4b-dpo-merged/
```

### Qwen3 4B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/tpu/finetune_qwen3.py
python inference/tpu/merge_lora_qwen3.py       # → $DATA_ROOT/output/qwen3-4b-sft-merged/

# Stage 2: DPO
python training/tpu/dpo_qwen3.py
python inference/tpu/merge_lora_dpo_qwen3.py   # → $DATA_ROOT/output/qwen3-4b-dpo-merged/
```

### Ministral 3B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/tpu/finetune_ministral.py
python inference/tpu/merge_lora_ministral.py       # → $DATA_ROOT/output/ministral-3b-sft-merged/

# Stage 2: DPO
python training/tpu/dpo_ministral.py
python inference/tpu/merge_lora_dpo_ministral.py   # → $DATA_ROOT/output/ministral-3b-dpo-merged/
```

## Inference

TPU inference uses vLLM only — there is no transformers fallback. Tensor parallelism must divide evenly into the model's KV head count.

**Important:** The inference scripts use **relative paths** (not `DATA_ROOT`). Run them from the repo root so that `models/` and `output/` resolve correctly.

```bash
source .venv311/bin/activate

python inference/tpu/inference_gemma3.py       # TP=4 (4 KV heads)
python inference/tpu/inference_qwen3.py        # TP=8 (8 KV heads)
python inference/tpu/inference_ministral.py    # TP=8 (8 KV heads)
```

Each script accepts `--base-model` to bypass merged models and load the base directly.

**Note — path mismatch in Gemma 3 and Qwen3 inference scripts:** `inference_gemma3.py` looks for `output/gemma3-4b-merged` and `inference_qwen3.py` looks for `output/qwen3-4b-merged`, but the merge scripts create `output/gemma3-4b-sft-merged` / `output/gemma3-4b-dpo-merged` (and `qwen3` equivalents). If those paths don't exist the scripts fall back to the base model silently. Use `--base-model` intentionally or symlink the merged output to the expected path. `inference_ministral.py` looks for `output/ministral-3b-sft-merged` and `output/ministral-3b-dpo-merged`, which do match the merge scripts.

| Model | TP size | Reason |
|---|---|---|
| Gemma 3 4B | 4 | 4 KV heads; cannot shard across 8 chips |
| Qwen3 4B | 8 | 8 KV heads |
| Ministral 3B | 8 | 8 KV heads |

vLLM on TPU compiles XLA graphs on first load — this can take several minutes. Subsequent loads reuse the compiled graph.

## Vision Training (ImageNet-1K)

ResNet-50 and ViT-S/16 training on ImageNet-1K. Data is streamed from HuggingFace — no local download required. Uses `torch_xla.launch()` (not `xmp.spawn()`) for 8-chip data parallelism.

### Quick Start (benchmark + 5 epochs)

```bash
export HF_TOKEN=hf_...
cd training/tpu
bash run_5epoch_tpu.sh
```

This benchmarks throughput first (100 steps each model), then trains ResNet-50 for 5 epochs, then ViT-S/16 for 5 epochs. Output goes to `training/tpu/output_5epoch/`.

### ResNet-50 (90 epochs)

```bash
cd training/tpu
python train_resnet50_tpu.py \
    --epochs 90 \
    --batch-size 128 \
    --lr 0.1 \
    --warmup-epochs 5 \
    --label-smoothing 0.1 \
    --num-workers 4 \
    --save-interval 1 \
    --log-interval 50 \
    --output-dir ./output_tpu_resnet50
```

Effective batch size: 128/chip × 8 chips = 1024. LR of 0.1 corresponds to linear scaling from batch 256 baseline.

### ViT-S/16 (90 epochs)

```bash
cd training/tpu
python train_vit_tpu.py \
    --epochs 90 \
    --model vit_s16 \
    --batch-size 128 \
    --num-workers 4 \
    --save-interval 1 \
    --log-interval 50 \
    --output-dir ./output_tpu_vit
```

### Benchmark Only

```bash
cd training/tpu
python ../../benchmarks/tpu/benchmark_tpu.py --models resnet50,vit_s16 --batch-size 128 --epochs 5
```

## Training Notes

- **Gradient checkpointing** is incompatible with PyTorch XLA 2.9 — `torch.utils.checkpoint` calls `getattr(torch, "xla")` which does not exist. `seq_len=1024` is used instead to stay within 32 GB HBM per chip.
- **`xm.mark_step()`** must be called at the end of every micro-step (including steps that do not trigger an optimizer update) to flush the XLA lazy execution graph.
- **Checkpointing during training** uses `xm.save()` rather than `model.cpu()` + `torch.save()`. Moving the model off the XLA device mid-training corrupts the graph state and causes a SIGSEGV.
- **DPO reference policy** is implemented via PEFT adapter toggling (`model.disable_adapter()` / `model.enable_adapter()`), not a separate frozen model copy. This keeps memory to one model copy (~8 GB) rather than two.
- **First-batch time** includes XLA graph compilation. Subsequent steps run at steady-state speed. The XLA cache persists this across restarts.
- **num_workers=4** per rank — the host has 180 vCPUs so 4 × 8 = 32 total workers is conservative and avoids contention.
