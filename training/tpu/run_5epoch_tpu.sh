#!/usr/bin/env bash
# =============================================================================
# Run 5-epoch ImageNet training for ResNet-50 and ViT-S/16 on TPU v6e-8.
#
# Step 1: Benchmark (100 steps each model) → prints timing predictions
# Step 2: Train ResNet-50 for 5 epochs
# Step 3: Train ViT-S/16 for 5 epochs
#
# Storage: Training streams from HuggingFace. Only ~6.7GB val is cached.
# Total disk usage: ~8 GB (well within 90 GB limit).
#
# Usage:
#   export HF_TOKEN=hf_...
#   bash run_5epoch_tpu.sh
#
#   # Or pass token inline:
#   HF_TOKEN=hf_... bash run_5epoch_tpu.sh
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ---------------------------------------------------------------------------
# Require HF token
# ---------------------------------------------------------------------------
HF_TOKEN="${HF_TOKEN:-}"
if [[ -z "$HF_TOKEN" ]]; then
    echo "ERROR: Set HF_TOKEN environment variable."
    echo "  export HF_TOKEN=hf_..."
    exit 1
fi
export HF_TOKEN

# ---------------------------------------------------------------------------
# TPU runtime
# ---------------------------------------------------------------------------
export PJRT_DEVICE=TPU
export XLA_USE_BF16=0   # We control precision via torch.autocast, not env var

# Locate libtpu.so — torch_xla requires TPU_LIBRARY_PATH to be set
if [[ -z "${TPU_LIBRARY_PATH:-}" ]]; then
    _libtpu=$(python -c "import libtpu; print(libtpu.get_library_path())" 2>/dev/null || true)
    if [[ -n "$_libtpu" ]]; then
        export TPU_LIBRARY_PATH="$_libtpu"
    else
        echo "ERROR: TPU_LIBRARY_PATH not set and libtpu package not found."
        echo "  Run: pip install libtpu==2.9.0 -f https://storage.googleapis.com/libtpu-releases/index.html"
        exit 1
    fi
fi
echo "libtpu: $TPU_LIBRARY_PATH"

# Reduce HF Hub verbose logging
export HF_HUB_VERBOSITY=warning

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EPOCHS=5
BATCH_SIZE=128          # Per-chip (effective = 128 * 8 chips = 1024)
NUM_WORKERS=8           # 8 workers/rank × 8 ranks = 64 workers; host has 180 vCPUs
OUTPUT_BASE="./output_5epoch"
CACHE_DIR="/tmp/hf_cache"

RESNET_OUT="${OUTPUT_BASE}/resnet50"
VIT_OUT="${OUTPUT_BASE}/vit_s16"
LOG_DIR="${OUTPUT_BASE}/logs"

mkdir -p "$RESNET_OUT" "$VIT_OUT" "$LOG_DIR"

# ---------------------------------------------------------------------------
# Helper: timestamp
# ---------------------------------------------------------------------------
ts() { date '+%Y-%m-%d %H:%M:%S'; }

echo ""
echo "============================================================"
echo "  TPU v6e-8 — 5-Epoch ImageNet Training"
echo "  $(ts)"
echo "============================================================"
echo "  Epochs:        $EPOCHS"
echo "  Batch/chip:    $BATCH_SIZE (effective: $((BATCH_SIZE * 8)) across 8 chips)"
echo "  Data:          HuggingFace streaming (no local download)"
echo "  Disk budget:   ~8 GB (val cache + checkpoints)"
echo "============================================================"
echo ""

# =============================================================================
# STEP 1: Benchmark — measure actual TPU throughput and predict timing
# =============================================================================
echo "------------------------------------------------------------"
echo "STEP 1: Benchmarking throughput (100 steps each model)"
echo "        This gives you real timing predictions before training."
echo "------------------------------------------------------------"

BENCH_LOG="${LOG_DIR}/benchmark.log"
python benchmark_tpu.py \
    --models resnet50,vit_s16 \
    --batch-size "$BATCH_SIZE" \
    --epochs "$EPOCHS" \
    2>&1 | tee "$BENCH_LOG"

echo ""
echo "Benchmark log saved: $BENCH_LOG"
echo ""

# =============================================================================
# STEP 2: Train ResNet-50 for 5 epochs
# =============================================================================
echo "------------------------------------------------------------"
echo "STEP 2: Training ResNet-50 for $EPOCHS epochs"
echo "        $(ts)"
echo "------------------------------------------------------------"

RESNET_LOG="${LOG_DIR}/resnet50_train.log"
python train_resnet50_tpu.py \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --warmup-epochs 2 \
    --output-dir "$RESNET_OUT" \
    --cache-dir "$CACHE_DIR" \
    --log-interval 200 \
    --save-interval 1 \
    2>&1 | tee "$RESNET_LOG"

echo ""
echo "ResNet-50 training complete: $(ts)"
echo "Log: $RESNET_LOG"
echo ""

# =============================================================================
# STEP 3: Train ViT-S/16 for 5 epochs
# =============================================================================
echo "------------------------------------------------------------"
echo "STEP 3: Training ViT-S/16 for $EPOCHS epochs"
echo "        $(ts)"
echo "------------------------------------------------------------"

VIT_LOG="${LOG_DIR}/vit_s16_train.log"
python train_vit_tpu.py \
    --epochs "$EPOCHS" \
    --model vit_s16 \
    --batch-size "$BATCH_SIZE" \
    --num-workers "$NUM_WORKERS" \
    --warmup-epochs 2 \
    --output-dir "$VIT_OUT" \
    --cache-dir "$CACHE_DIR" \
    --log-interval 200 \
    --save-interval 1 \
    2>&1 | tee "$VIT_LOG"

echo ""
echo "ViT-S/16 training complete: $(ts)"
echo "Log: $VIT_LOG"
echo ""

# =============================================================================
# SUMMARY
# =============================================================================
echo "============================================================"
echo "  ALL DONE — $(ts)"
echo "============================================================"
echo ""
echo "Outputs:"
echo "  ResNet-50:  $RESNET_OUT"
echo "  ViT-S/16:   $VIT_OUT"
echo "  Logs:       $LOG_DIR"
echo ""

# Print per-epoch timing from training logs
for model_dir in "$RESNET_OUT" "$VIT_OUT"; do
    log_json="${model_dir}/training_log.json"
    if [[ -f "$log_json" ]]; then
        echo "--- $(basename "$model_dir") epoch times ---"
        python3 -c "
import json, sys
with open('$log_json') as f:
    d = json.load(f)
epochs = d.get('epochs', [])
total = d.get('total_time_seconds', 0)
model = d.get('model', '')
print(f'Model: {model}')
for e in epochs:
    ep = e['epoch']
    t = e['epoch_time']
    thr = e['throughput_img_sec']
    v1 = e['val_top1']
    print(f'  Epoch {ep}: {t:.0f}s ({t/60:.1f}m) | {thr:,.0f} img/s | val_top1={v1}%')
print(f'  Total: {total:.0f}s ({total/60:.1f}m)')
"
        echo ""
    fi
done
