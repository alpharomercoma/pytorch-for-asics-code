# Fine-Tuning & Inference Setup

This project implements a two-stage training pipeline (SFT + DPO) with LoRA for three language models, targeting both GPU and TPU hardware.

## Models

| Model | Type | Parameters |
|---|---|---|
| [mistralai/Ministral-3-3B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512) | Multimodal, FP8 quantized (dequantized for training) | 3B |
| [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Text-only | 4B |
| [google/gemma-3-4b-it](https://huggingface.co/google/gemma-3-4b-it) | Multimodal (text extracted for training) | 4B |

## Datasets

| Dataset | Pipeline Stage |
|---|---|
| [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | SFT (20K sample) |
| [argilla/distilabel-intel-orca-dpo-pairs](https://huggingface.co/datasets/argilla/distilabel-intel-orca-dpo-pairs) | DPO alignment |

## Pipeline Overview

```
Base Model
  → SFT (ultrachat_200k, LoRA r=32)
    → Merge LoRA → SFT-merged model
      → DPO (distilabel-intel-orca-dpo-pairs, LoRA r=16)
        → Merge LoRA → DPO-merged model
          → Inference (vLLM or transformers, auto-selects best available)
```

## Platform-Specific Setup

| Platform | Hardware | Guide |
|---|---|---|
| GPU | 1x NVIDIA RTX 5090 (32 GB GDDR7) | [SETUP_GPU.md](SETUP_GPU.md) |
| TPU | Google Cloud v6e-8 (8 chips, 32 GB HBM each) | [SETUP_TPU.md](SETUP_TPU.md) |

For GPU setup and training, follow **[SETUP_GPU.md](SETUP_GPU.md)**. For TPU, follow **[SETUP_TPU.md](SETUP_TPU.md)**.

## Project Structure

```
├── configs/
│   ├── gpu_training.yaml           # All GPU training hyperparameters (single source of truth)
│   └── __init__.py                 # Config loader (get_sft_config, get_dpo_config)
├── setup/
│   ├── download_models.py          # Download all models from HF Hub
│   └── download_datasets.py        # Download all datasets from HF Hub
├── setup.sh                        # Automated environment setup (venv + packages + downloads)
├── training/
│   ├── gpu/                        # GPU training scripts
│   │   ├── finetune_*.py           # SFT stage (one per model)
│   │   ├── dpo_*.py                # DPO stage (one per model)
│   │   ├── imagenet_resnet/        # ResNet-50 ImageNet-1K (DDP benchmark)
│   │   │   ├── download_imagenet.py
│   │   │   ├── train_pytorch.py
│   │   │   └── evaluate.py
│   │   └── imagenet_vit/           # ViT-S/16 & ViT-B/16 ImageNet-1K (DeiT recipe)
│   │       ├── train_pytorch.py
│   │       └── evaluate.py
│   └── tpu/                        # TPU training scripts (v6e-8)
│       ├── finetune_*.py           # SFT stage (one per model)
│       ├── dpo_*.py                # DPO stage (one per model)
│       ├── train_resnet50_tpu.py   # ResNet-50 ImageNet on TPU
│       ├── train_vit_tpu.py        # ViT-S/16 ImageNet on TPU
│       └── run_5epoch_tpu.sh       # Benchmark + 5-epoch launcher
├── inference/
│   ├── gpu/                        # GPU inference (vLLM or transformers, TP=1)
│   │   ├── inference_*.py          # Interactive generation
│   │   ├── merge_lora_*.py         # Merge SFT LoRA adapters
│   │   └── merge_lora_dpo_*.py     # Merge DPO LoRA adapters
│   └── tpu/                        # TPU inference (vLLM, TP=4/8)
│       ├── inference_*.py
│       └── merge_lora_*.py
├── requirements_gpu.txt
├── requirements_tpu.txt
├── requirements_vision.txt
├── SETUP.md                        # This file
└── SETUP_GPU.md                    # GPU setup guide
```

## Data Root

All scripts store models, datasets, and training output under a configurable root directory. Set the `DATA_ROOT` environment variable to override the default (`/workspace`):

```bash
export DATA_ROOT=/your/storage/path
```

Directory layout under `DATA_ROOT`:

```
$DATA_ROOT/
├── models/       # Downloaded base models
├── datasets/     # Downloaded datasets
└── output/       # Training checkpoints and merged models
```

## Authenticate

All scripts read the Hugging Face token from a `.env` file in the project root:

```bash
echo "HF_TOKEN=your_token_here" > .env
```

## Download Models & Datasets

```bash
python setup/download_models.py    # → $DATA_ROOT/models/
python setup/download_datasets.py  # → $DATA_ROOT/datasets/
```

## Notes

- **`DATA_ROOT`:** All scripts read `DATA_ROOT` from the environment (default: `/workspace`). Set it to change where models, datasets, and output are stored.
- **Tensor parallelism** must divide evenly into the model's KV head count. Gemma 3 has 4 KV heads (TP=4 on TPU), Qwen3 and Ministral have 8 (TP=8 on TPU). GPU uses TP=1.
- **Multimodal models** (Gemma 3, Ministral 3B): training extracts the text-only model for efficiency; merge scripts copy fine-tuned weights back into the full multimodal wrapper for vLLM compatibility. The base model's `config.json` and `preprocessor_config.json` are also copied to avoid transformers 5.x config expansion issues.
- **Ministral 3B FP8:** The base model is FP8 quantized. Training and merge scripts dequantize weights automatically (`weight * scale_inv`). The SFT merge uses `safetensors.save_file()` directly to guarantee pure BF16 output.
- **Qwen3 4B** is text-only (`Qwen3ForCausalLM`), loaded directly without extraction.
- **Inference fallback:** All GPU inference scripts try vLLM first, then fall back to transformers if vLLM is unavailable or has version incompatibilities (e.g., vLLM 0.11 + transformers 5.x). Use `--no-vllm` to force the transformers backend.
- Training output goes to `$DATA_ROOT/output/`.
