"""Merge DPO LoRA adapter into SFT-merged Qwen3 4B and save for vLLM inference.

Copies the base model's config.json after saving to prevent transformers 5.x
from expanding rope_scaling into a format that vLLM cannot parse.
"""

import os
import shutil
import torch
from transformers import AutoModelForCausalLM
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
BASE_MODEL_DIR = os.path.join(DATA_ROOT, "models/Qwen/Qwen3-4B-Instruct-2507")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-sft-merged")
DPO_ADAPTER_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-dpo")
DPO_MERGED_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-dpo-merged")

if not os.path.isdir(SFT_MERGED_DIR):
    raise FileNotFoundError(f"{SFT_MERGED_DIR} not found. Run merge_lora_qwen3.py first.")
if not os.path.isdir(DPO_ADAPTER_DIR):
    raise FileNotFoundError(f"{DPO_ADAPTER_DIR} not found. Run dpo_qwen3.py first.")

print("Loading SFT-merged model...")
model = AutoModelForCausalLM.from_pretrained(
    SFT_MERGED_DIR,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
    device_map="auto",
)

print("Loading DPO LoRA adapter...")
model = PeftModel.from_pretrained(model, DPO_ADAPTER_DIR)
model = model.merge_and_unload()
print("DPO adapter merged.")

print(f"Saving DPO-merged model to {DPO_MERGED_DIR}...")
os.makedirs(DPO_MERGED_DIR, exist_ok=True)
model.save_pretrained(DPO_MERGED_DIR)

# Overwrite config.json with the base model's version — transformers 5.x saves an
# expanded config with rope_parameters that vLLM cannot parse.
shutil.copy2(os.path.join(BASE_MODEL_DIR, "config.json"), os.path.join(DPO_MERGED_DIR, "config.json"))

# Copy tokenizer files from SFT-merged model
for fname in os.listdir(SFT_MERGED_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json"):
        shutil.copy2(os.path.join(SFT_MERGED_DIR, fname), os.path.join(DPO_MERGED_DIR, fname))

print("Done. DPO-merged model saved.")
