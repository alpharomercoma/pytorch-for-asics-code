#!/bin/bash
# =============================================================================
# ResNet-50 ImageNet Training on TPU v6e-8 (Trillium)
# =============================================================================
#
# Hardware: TPU v6e-8 (8 Trillium chips, 32GB HBM each, 918 TFLOPS BF16/chip)
# Host:     180 vCPUs, 1.4TB RAM, ~80GB disk (spot instance)
# Dataset:  ImageNet-1K streamed from HuggingFace (no local download needed)
# Model:    ResNet-50 (25.6M params, pure PyTorch -- no torchvision)
#
# Key TPU optimizations:
#   - Lazy tensor execution for whole-graph XLA compilation
#   - BF16 autocast for peak MXU throughput (no grad scaler needed)
#   - MpDeviceLoader for async host->TPU data prefetch
#   - XLA persistent compilation cache (saves 10+ min on restart)
#   - 8-chip data parallelism via torch_xla.launch()
#
# Spot instance resilience:
#   - Checkpoint saved locally every epoch, uploaded to Kaggle every epoch
#   - XLA compilation cache uploaded every 5 epochs
#   - Auto-recovers from Kaggle on restart (--resume-from-kaggle)
#   - Manual resume: add --resume ./output_tpu_resnet50/latest_checkpoint.pt
#
# Comparison target: H100 SXM (~3-4h for 90 epochs, ~4000 img/s)
#
# Usage:
#   chmod +x run_resnet50_tpu.sh
#   ./run_resnet50_tpu.sh            # full 90-epoch training
#   ./run_resnet50_tpu.sh --resume ./output_tpu_resnet50/latest_checkpoint.pt
# =============================================================================

set -euo pipefail

# --- TPU runtime ---
export PJRT_DEVICE=TPU

# --- HuggingFace ---
export HF_TOKEN="${HF_TOKEN:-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}"

# --- Kaggle checkpoint persistence ---
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-alpharomercoma}"
export KAGGLE_KEY="${KAGGLE_KEY:-469e33c75af760c5f00bbbf939250fd1}"
export KAGGLE_UPLOAD="${KAGGLE_UPLOAD:-1}"

# --- XLA tuning ---
# Persistent compilation cache: skip 10+ min recompilation on restart
export XLA_PERSISTENT_CACHE_PATH="./output_tpu_resnet50/xla_cache"

# Suppress noisy XLA info logs
export TPU_STDERR_LOG_LEVEL=0
export TF_CPP_MIN_LOG_LEVEL=2

cd "$(dirname "$0")"

echo "============================================================"
echo "ResNet-50 ImageNet Training on TPU v6e-8"
echo "============================================================"
echo "  Chips:           8 x Trillium (TPU v6e)"
echo "  HBM:             256 GB total (32 GB/chip)"
echo "  BF16 TFLOPS:     7,344 total (918/chip)"
echo "  Batch size:      128/chip = 1024 effective"
echo "  LR:              0.4 (0.1 * 1024/256 linear scaling)"
echo "  Dataset:         ImageNet-1K (1.28M train, 50K val)"
echo "  Data source:     HuggingFace streaming (no local storage)"
echo "  Kaggle upload:   ${KAGGLE_UPLOAD}"
echo "============================================================"

python3 train_resnet50_tpu.py \
    --epochs 90 \
    --batch-size 128 \
    --lr 0.1 \
    --warmup-epochs 5 \
    --label-smoothing 0.1 \
    --num-workers 4 \
    --shuffle-buffer 5000 \
    --save-interval 1 \
    --log-interval 50 \
    --kaggle-slug resnet50-tpu-v6e-ckpts \
    --output-dir ./output_tpu_resnet50 \
    --resume-from-kaggle \
    "$@"
