"""Merge DPO LoRA adapter into SFT-merged Gemma 3 4B and save for vLLM inference.

The SFT-merged model is now saved as Gemma3ForConditionalGeneration (multimodal
wrapper). This script extracts the text model, merges the DPO LoRA, copies
weights back into the wrapper, and saves — keeping vLLM compatibility.
"""

import os
import shutil
import torch
from transformers import (
    AutoConfig, Gemma3ForCausalLM, Gemma3ForConditionalGeneration,
)
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE_MODEL_DIR = os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft-merged")
DPO_ADAPTER_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-dpo")
DPO_MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-dpo-merged")

if not os.path.isdir(SFT_MERGED_DIR):
    raise FileNotFoundError(f"{SFT_MERGED_DIR} not found. Run merge_lora_gemma3.py first.")
if not os.path.isdir(DPO_ADAPTER_DIR):
    raise FileNotFoundError(f"{DPO_ADAPTER_DIR} not found. Run dpo_gemma3.py first.")

print("Loading SFT-merged model...")
full_model = Gemma3ForConditionalGeneration.from_pretrained(
    SFT_MERGED_DIR,
    torch_dtype=torch.bfloat16,
)

# Extract text model for LoRA merge
text_config = AutoConfig.from_pretrained(BASE_MODEL_DIR).text_config
text_config._attn_implementation = "eager"
text_config.use_cache = True

text_model = Gemma3ForCausalLM(text_config)
text_model.model.load_state_dict(full_model.model.language_model.state_dict())
text_model.lm_head.load_state_dict(full_model.lm_head.state_dict())
text_model = text_model.to(torch.bfloat16)

print("Loading DPO LoRA adapter...")
text_model = PeftModel.from_pretrained(text_model, DPO_ADAPTER_DIR)
text_model = text_model.merge_and_unload()
print("DPO adapter merged.")

# Copy fine-tuned weights back into the multimodal wrapper for vLLM compatibility
full_model.model.language_model.load_state_dict(text_model.model.state_dict())
full_model.lm_head.load_state_dict(text_model.lm_head.state_dict())
del text_model

print(f"Saving DPO-merged model to {DPO_MERGED_DIR}...")
os.makedirs(DPO_MERGED_DIR, exist_ok=True)
full_model.save_pretrained(DPO_MERGED_DIR)
del full_model

# Overwrite config.json with the base model's config — transformers 5.x saves an
# expanded text_config with rope_parameters that vLLM cannot parse.
# Also copy preprocessor_config.json needed by vLLM for multimodal models.
for cfg in ("config.json", "preprocessor_config.json"):
    src = os.path.join(BASE_MODEL_DIR, cfg)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(DPO_MERGED_DIR, cfg))

# Copy tokenizer files from SFT-merged model
for fname in os.listdir(SFT_MERGED_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json"):
        shutil.copy2(os.path.join(SFT_MERGED_DIR, fname), os.path.join(DPO_MERGED_DIR, fname))

print("Done. DPO-merged model saved.")
