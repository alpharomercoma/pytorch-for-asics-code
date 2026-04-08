"""Merge LoRA adapter into base Qwen3 4B-Instruct and save as a full model for vLLM."""

import os
import shutil
import torch
from transformers import Qwen3ForCausalLM
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_DIR = os.path.join(DATA_ROOT, "models/Qwen/Qwen3-4B-Instruct-2507")
ADAPTER_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-sft")
MERGED_DIR = os.path.join(DATA_ROOT, "output/qwen3-4b-sft-merged")

print("Loading base model...")
model = Qwen3ForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    attn_implementation="eager",
)

print("Loading LoRA adapter...")
model = PeftModel.from_pretrained(model, ADAPTER_DIR)
model = model.merge_and_unload()
print("Adapter merged.")

print(f"Saving merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
model.save_pretrained(MERGED_DIR)

# Copy tokenizer files directly from base model to avoid version-mismatch issues
# (transformers 5.x saves extra_special_tokens as list, 4.x expects dict)
for fname in os.listdir(MODEL_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json"):
        shutil.copy2(os.path.join(MODEL_DIR, fname), os.path.join(MERGED_DIR, fname))

print("Done. Merged model saved.")
