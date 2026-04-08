"""Merge DPO LoRA adapter into SFT-merged Ministral 3B and save for vLLM inference.

vLLM only supports Mistral3ForConditionalGeneration (multimodal wrapper), so
merged text weights are copied back into the multimodal model before saving.
"""

import json
import os
import shutil
import torch
from transformers import (
    AutoConfig,
    MinistralForCausalLM, Mistral3ForConditionalGeneration,
)
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
BASE_MODEL_DIR = os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft-merged")
DPO_ADAPTER_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-dpo")
DPO_MERGED_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-dpo-merged")

if not os.path.isdir(SFT_MERGED_DIR):
    raise FileNotFoundError(f"{SFT_MERGED_DIR} not found. Run merge_lora_ministral.py first.")
if not os.path.isdir(DPO_ADAPTER_DIR):
    raise FileNotFoundError(f"{DPO_ADAPTER_DIR} not found. Run dpo_ministral.py first.")

print("Loading SFT-merged multimodal model...")
full_model = Mistral3ForConditionalGeneration.from_pretrained(
    SFT_MERGED_DIR, torch_dtype=torch.bfloat16, device_map="auto",
)
text_config = AutoConfig.from_pretrained(BASE_MODEL_DIR).text_config
text_config._attn_implementation = "eager"
text_config.use_cache = True

print("Extracting text-only language model...")
text_model = MinistralForCausalLM(text_config)
text_model.model.load_state_dict(full_model.model.language_model.state_dict())
text_model.lm_head.load_state_dict(full_model.lm_head.state_dict())
text_model = text_model.to(torch.bfloat16)

print("Loading DPO LoRA adapter...")
text_model = PeftModel.from_pretrained(text_model, DPO_ADAPTER_DIR)
text_model = text_model.merge_and_unload()
print("DPO adapter merged.")

# Copy merged weights back into the full multimodal model
print("Copying merged weights back into multimodal wrapper...")
full_model.model.language_model.load_state_dict(text_model.model.state_dict())
full_model.lm_head.load_state_dict(text_model.lm_head.state_dict())
del text_model

print(f"Saving DPO-merged model to {DPO_MERGED_DIR}...")
os.makedirs(DPO_MERGED_DIR, exist_ok=True)
full_model.save_pretrained(DPO_MERGED_DIR)

# Overwrite config.json with the base model's version — transformers 5.x saves an
# expanded config with rope_parameters that vLLM cannot parse.
# Also copy processor_config.json needed by vLLM for multimodal models.
for cfg in ("config.json", "processor_config.json"):
    src = os.path.join(BASE_MODEL_DIR, cfg)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(DPO_MERGED_DIR, cfg))

# Strip FP8 quantization_config from copied config.json — the merged weights are BF16
cfg_path = os.path.join(DPO_MERGED_DIR, "config.json")
with open(cfg_path) as f:
    cfg_data = json.load(f)
cfg_data.pop("quantization_config", None)
with open(cfg_path, "w") as f:
    json.dump(cfg_data, f, indent=2)

# Copy tokenizer files from SFT-merged model
for fname in os.listdir(SFT_MERGED_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json",
                                      "chat_template.jinja", "tekken.json"):
        shutil.copy2(os.path.join(SFT_MERGED_DIR, fname), os.path.join(DPO_MERGED_DIR, fname))

print("Done. DPO-merged model saved.")
