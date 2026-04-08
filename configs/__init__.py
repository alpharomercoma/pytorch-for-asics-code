"""Centralized GPU training configuration loader.

All hyperparameters live in configs/gpu_training.yaml so that hardware
changes only touch one file instead of every training script.
"""

import os
from pathlib import Path

import yaml

_CONFIG_DIR = Path(__file__).resolve().parent
_GPU_CONFIG_PATH = _CONFIG_DIR / "gpu_training.yaml"

_gpu_config_cache = None


def load_gpu_config() -> dict:
    """Load and cache the GPU training config."""
    global _gpu_config_cache
    if _gpu_config_cache is None:
        with open(_GPU_CONFIG_PATH) as f:
            _gpu_config_cache = yaml.safe_load(f)
    return _gpu_config_cache


def get_hardware_config() -> dict:
    """Return the hardware section of the GPU config."""
    return load_gpu_config()["hardware"]


def _merge_common(stage: str, model: str) -> dict:
    """Merge common config with model-specific overrides for a stage."""
    cfg = load_gpu_config()[stage]
    merged = dict(cfg["common"])
    merged.update(cfg[model])
    # Inject hardware-level settings
    hw = get_hardware_config()
    merged.setdefault("bf16", hw["bf16"])
    merged.setdefault("tf32", hw["tf32"])
    merged.setdefault("dataloader_num_workers", hw["dataloader_num_workers"])
    return merged


def get_sft_config(model: str) -> dict:
    """Get merged SFT config for a model (common + model-specific + hardware).

    Args:
        model: One of 'gemma3', 'qwen3', 'ministral'.
    """
    return _merge_common("sft", model)


def get_dpo_config(model: str) -> dict:
    """Get merged DPO config for a model (common + model-specific + hardware).

    Args:
        model: One of 'gemma3', 'qwen3', 'ministral'.
    """
    return _merge_common("dpo", model)
