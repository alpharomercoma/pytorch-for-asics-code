#!/bin/bash
# ============================================================================
# Reproducible GPU Training Environment Setup
# ============================================================================
# Usage:
#   bash setup.sh                     # Full setup (venv + packages + downloads)
#   bash setup.sh --skip-downloads    # Skip model/dataset downloads
#
# Prerequisites:
#   - NVIDIA GPU with CUDA drivers installed
#   - Python 3.10+ with venv support
#   - PyTorch pre-installed (system-wide or via pip)
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-/workspace}"
SKIP_DOWNLOADS=false

for arg in "$@"; do
    case $arg in
        --skip-downloads) SKIP_DOWNLOADS=true ;;
    esac
done

echo "============================================"
echo "  GPU Training Environment Setup"
echo "============================================"
echo "DATA_ROOT: $DATA_ROOT"
echo ""

# ── 1. Virtual Environment ──────────────────────────────────────────────────
echo "[1/5] Creating virtual environment..."
if [ ! -d "$DATA_ROOT/.venv" ]; then
    python3 -m venv --system-site-packages "$DATA_ROOT/.venv"
    echo "  Created $DATA_ROOT/.venv (with system-site-packages for torch)"
else
    echo "  $DATA_ROOT/.venv already exists, reusing"
fi

# Symlink into project root if not already there
if [ ! -e "$SCRIPT_DIR/.venv" ]; then
    ln -s "$DATA_ROOT/.venv" "$SCRIPT_DIR/.venv"
    echo "  Symlinked .venv into project root"
fi

# Activate
source "$DATA_ROOT/.venv/bin/activate"
echo "  Activated venv (Python: $(python --version))"

# ── 2. Install Dependencies ─────────────────────────────────────────────────
echo ""
echo "[2/5] Installing dependencies..."
pip install --cache-dir "$DATA_ROOT/.pip-cache" -q -r "$SCRIPT_DIR/requirements_gpu.txt"
echo "  All packages installed"

# ── 3. HuggingFace Token ────────────────────────────────────────────────────
echo ""
echo "[3/5] Setting up HuggingFace authentication..."
if [ -f "$SCRIPT_DIR/.env" ]; then
    echo "  .env already exists"
else
    if [ -n "${HF_TOKEN:-}" ]; then
        echo "HF_TOKEN=$HF_TOKEN" > "$SCRIPT_DIR/.env"
        echo "  Created .env from HF_TOKEN environment variable"
    else
        read -rp "  Enter your HuggingFace token: " token
        echo "HF_TOKEN=$token" > "$SCRIPT_DIR/.env"
        echo "  Created .env"
    fi
fi

# ── 4. Download Models & Datasets ───────────────────────────────────────────
echo ""
if [ "$SKIP_DOWNLOADS" = true ]; then
    echo "[4/5] Skipping downloads (--skip-downloads)"
else
    echo "[4/5] Downloading models and datasets..."
    echo "  Downloading Gemma 3 4B model..."
    python "$SCRIPT_DIR/setup/download_models.py"
    echo "  Downloading datasets (ultrachat_200k + DPO pairs)..."
    python "$SCRIPT_DIR/setup/download_datasets.py"
fi

# ── 5. Verification ─────────────────────────────────────────────────────────
echo ""
echo "[5/5] Verifying installation..."
python -c "
import torch
print(f'  PyTorch:       {torch.__version__}')
print(f'  CUDA:          {torch.cuda.is_available()} ({torch.version.cuda})')
if torch.cuda.is_available():
    print(f'  GPU:           {torch.cuda.get_device_name(0)}')
    print(f'  VRAM:          {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
import transformers, peft, trl, datasets, yaml
print(f'  Transformers:  {transformers.__version__}')
print(f'  PEFT:          {peft.__version__}')
print(f'  TRL:           {trl.__version__}')
print('  All packages:  OK')
"

echo ""
echo "============================================"
echo "  Setup complete!"
echo "============================================"
echo ""
echo "Activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "Train Gemma 3 (SFT → merge → DPO → merge):"
echo "  python training/gpu/finetune_gemma3.py"
echo "  python inference/gpu/merge_lora.py"
echo "  python training/gpu/dpo_gemma3.py"
echo "  python inference/gpu/merge_lora_dpo.py"
echo ""
echo "Run inference:"
echo "  python inference/gpu/inference_gemma3.py"
echo ""
