"""Merge SFT LoRA adapter into base Qwen3 4B-Instruct and save as a full model.

Copies the base model's config.json after saving to prevent transformers 5.x
from expanding rope_scaling into a format that vLLM cannot parse.
"""

import os
import shutil
import torch
from transformers import Qwen3ForCausalLM
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
MODEL_DIR = os.path.join(DATA_ROOT, "models/Qwen/Qwen3-4B-Instruct-2507")
ADAPTER_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-sft")
MERGED_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-sft-merged")

if not os.path.isdir(ADAPTER_DIR):
    raise FileNotFoundError(f"{ADAPTER_DIR} not found. Run finetune_qwen3.py first.")

print("Loading base model...")
model = Qwen3ForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map="auto",
)

print("Loading SFT LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model = model.merge_and_unload()
print("Adapter merged.")

print(f"Saving merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
model.save_pretrained(MERGED_DIR)

# Overwrite config.json with the base model's version — transformers 5.x saves an
# expanded config with rope_parameters that vLLM cannot parse.
shutil.copy2(os.path.join(MODEL_DIR, "config.json"), os.path.join(MERGED_DIR, "config.json"))

# Copy tokenizer files directly from base model to avoid version-mismatch issues
for fname in os.listdir(MODEL_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json"):
        shutil.copy2(os.path.join(MODEL_DIR, fname), os.path.join(MERGED_DIR, fname))

print("Done. SFT-merged model saved.")
