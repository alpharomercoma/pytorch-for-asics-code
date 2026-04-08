# GPU Setup Guide (RTX 5090)

Step-by-step environment setup and training pipeline for 1x NVIDIA GeForce RTX 5090 (32 GB GDDR7, Blackwell).

All training hyperparameters are in **[`configs/gpu_training.yaml`](configs/gpu_training.yaml)** — edit that file when switching hardware instead of modifying training scripts.

## Prerequisites

- 1x NVIDIA RTX 5090 with CUDA 12.8+ drivers
- Python 3.10+ (training), Python 3.11+ (inference with vLLM)
- A Hugging Face account with access to gated models (Gemma 3 requires accepting Google's terms)

## Quick Start (Automated)

```bash
bash setup.sh
```

This creates a venv, installs all packages, prompts for your HF token, and downloads models + datasets. See below for manual steps.

## Manual Setup

### 1. Create the `.env` File

Add your Hugging Face token to the project root:

```bash
echo "HF_TOKEN=your_token_here" > .env
```

### 2. Set the Data Root

All scripts store models, datasets, and output under `DATA_ROOT` (default: `/workspace`):

```bash
export DATA_ROOT=/workspace
```

### 3. Create Virtual Environment

```bash
# Create venv on network volume (reuses system torch)
python3 -m venv --system-site-packages $DATA_ROOT/.venv

# Symlink into project
ln -s $DATA_ROOT/.venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install --cache-dir $DATA_ROOT/.pip-cache -r requirements_gpu.txt
```

**Note:** Flash Attention 2 does NOT support RTX 5090 (Blackwell SM 12.0) as of April 2026. All scripts use PyTorch's native SDPA attention, which is configured in `configs/gpu_training.yaml`.

### 5. Verify Installation

```bash
python -c "import torch; print(f'torch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
python -c "import transformers, peft, trl, datasets; print('All training packages OK')"
python -c "from configs import get_sft_config; print('Config system OK:', get_sft_config('gemma3')['per_device_train_batch_size'])"
```

### 6. Download Models & Datasets

```bash
python setup/download_models.py
python setup/download_datasets.py
```

| Model | Directory | Size |
|---|---|---|
| google/gemma-3-4b-it | `$DATA_ROOT/models/google/gemma-3-4b-it` | ~8 GB |
| Qwen/Qwen3-4B-Instruct-2507 | `$DATA_ROOT/models/Qwen/Qwen3-4B-Instruct-2507` | ~8 GB |
| mistralai/Ministral-3-3B-Instruct-2512 | `$DATA_ROOT/models/ministral/Ministral-3b-instruct` | ~9 GB |

| Dataset | Directory | Used For |
|---|---|---|
| HuggingFaceH4/ultrachat_200k | `$DATA_ROOT/datasets/HuggingFaceH4/ultrachat_200k` | SFT (all models) |
| argilla/distilabel-intel-orca-dpo-pairs | `$DATA_ROOT/datasets/argilla/distilabel-intel-orca-dpo-pairs` | DPO (all models) |

**Storage note:** If `/workspace` is limited (~50 GB), download only the model you plan to train. Gemma 3 4B (~8 GB) + datasets (~5 GB) + merged outputs (~16 GB) fits in ~30 GB.

## SFT + DPO Training Pipeline

All three models follow the same two-stage pipeline: SFT on ultrachat_200k (20K sample), then DPO alignment on distilabel-intel-orca-dpo-pairs.

### Gemma 3 4B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/gpu/finetune_gemma3.py
python inference/gpu/merge_lora.py              # -> $DATA_ROOT/output/gemma3-4b-sft-merged/

# Stage 2: DPO
python training/gpu/dpo_gemma3.py
python inference/gpu/merge_lora_dpo.py          # -> $DATA_ROOT/output/gemma3-4b-dpo-merged/
```

### Qwen3 4B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/gpu/finetune_qwen3.py
python inference/gpu/merge_lora_qwen3.py        # -> $DATA_ROOT/output/qwen3-4b-sft-merged/

# Stage 2: DPO
python training/gpu/dpo_qwen3.py
python inference/gpu/merge_lora_dpo_qwen3.py    # -> $DATA_ROOT/output/qwen3-4b-dpo-merged/
```

### Ministral 3B

```bash
source .venv/bin/activate

# Stage 1: SFT
python training/gpu/finetune_ministral.py
python inference/gpu/merge_lora_ministral.py      # -> $DATA_ROOT/output/ministral-3b-sft-merged/

# Stage 2: DPO
python training/gpu/dpo_ministral.py
python inference/gpu/merge_lora_dpo_ministral.py  # -> $DATA_ROOT/output/ministral-3b-dpo-merged/
```

## Inference

All inference scripts auto-select the best available model (DPO-merged > SFT-merged > base):

```bash
source .venv/bin/activate

python inference/gpu/inference_gemma3.py               # best available
python inference/gpu/inference_gemma3.py --base-model   # force base model

python inference/gpu/inference_qwen3.py
python inference/gpu/inference_ministral.py
```

Override flags: `--dpo-model`, `--sft-model`, `--base-model`, `--no-vllm` (force transformers backend).

**Note:** vLLM requires building from source for RTX 5090. Scripts auto-fall back to transformers if vLLM is unavailable.

## ImageNet-1K Vision Benchmarks

Industry-standard vision training benchmarks. Both use multi-GPU DDP with AMP and comprehensive logging (JSON, CSV, TensorBoard).

### Download ImageNet-1K

Requires accepting the [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) license on HuggingFace.

```bash
pip install -r requirements_vision.txt
cd training/imagenet_resnet
python download_imagenet.py --token $HF_TOKEN --data-dir /workspace/imagenet --workers 32
```

### ResNet-50 (90 epochs)

```bash
cd training/imagenet_resnet
python train_pytorch.py --epochs 90 --batch-size 256 --num-workers 16
python evaluate.py --checkpoint ./output_pytorch/best_model.pt
```

### ViT-S/16 DeiT-Small (90 epochs)

```bash
cd training/imagenet_vit
python train_pytorch.py --epochs 90 --batch-size 512 --num-workers 16
python evaluate.py --checkpoint ./output_pytorch/best_model.pt
```

## Hyperparameter Reference

All LLM training hyperparameters are centralized in [`configs/gpu_training.yaml`](configs/gpu_training.yaml). Key RTX 5090 settings:

| Parameter | SFT | DPO | Rationale |
|---|---|---|---|
| per_device_train_batch_size | 2 | 1 | 32 GB VRAM constraint |
| gradient_accumulation_steps | 8 | 16 | Maintain effective batch 16 |
| gradient_checkpointing | true | true | Required for 32 GB |
| torch_compile | true | true | Blackwell kernel fusion |
| attention_implementation | sdpa | sdpa | flash-attn incompatible with SM 12.0 |
| dataloader_num_workers | 16 | 16 | 256 CPU cores available |
| bf16 | true | true | Blackwell BF16 tensor cores |

## Training Metrics

All training scripts log comprehensive metrics:

- **JSON** (`training_log.json`): Full summary with hardware info, config, per-step/epoch history, timing, peak memory
- **CSV** (`training_log.csv`): Per-step (LLM) or per-epoch (vision) metrics for plotting
- **TensorBoard** (`runs/`): Real-time loss, accuracy, LR, throughput, memory curves

View TensorBoard:
```bash
tensorboard --logdir $DATA_ROOT/output/gemma3-4b-sft/runs
```

## Training Notes

- **`DATA_ROOT`:** All scripts read `DATA_ROOT` from the environment (default: `/workspace`).
- **Config:** All hyperparameters in `configs/gpu_training.yaml` — edit there when switching hardware.
- **LoRA config (SFT):** r=32, alpha=64 — targets all attention + MLP modules
- **LoRA config (DPO):** r=16, alpha=32 — smaller adapter for alignment stage
- **Precision:** BF16 with TF32 tensor cores enabled
- **Optimizer:** Fused AdamW (faster on Blackwell/Ampere+)
- **Checkpoints:** SFT saves every 200 steps, DPO every 100 steps, last 3 kept
- **Gemma 3 and Ministral 3B** are multimodal — training extracts the text-only model; merge scripts copy fine-tuned weights back into the full multimodal wrapper
- **Ministral 3B FP8:** The base model is FP8 quantized. Training and merge scripts dequantize weights automatically.
