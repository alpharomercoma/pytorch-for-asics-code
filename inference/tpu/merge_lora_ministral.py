"""Merge LoRA adapter into base Ministral 3B-Instruct and save as a full model for vLLM.

vLLM only supports Mistral3ForConditionalGeneration (multimodal), not the
text-only Ministral3ForCausalLM. So we merge the LoRA adapter into the
extracted text model, then copy the merged weights back into the full
multimodal wrapper before saving.
"""

import os
import shutil
import torch
from transformers import (
    AutoConfig,
    Ministral3ForCausalLM, Mistral3ForConditionalGeneration,
)
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_DIR = os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct")
ADAPTER_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft")
MERGED_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft-merged")

print("Loading multimodal base model...")
full_model = Mistral3ForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16
)
text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
text_config._attn_implementation = "eager"
text_config.use_cache = True

print("Extracting text-only language model...")
text_model = Ministral3ForCausalLM(text_config)
text_model.model.load_state_dict(full_model.model.language_model.state_dict())
text_model.lm_head.load_state_dict(full_model.lm_head.state_dict())
text_model = text_model.to(torch.bfloat16)

print("Loading LoRA adapter...")
text_model = PeftModel.from_pretrained(text_model, ADAPTER_DIR)
text_model = text_model.merge_and_unload()
print("Adapter merged.")

# Copy merged weights back into the full multimodal model
print("Copying merged weights back into multimodal wrapper...")
full_model.model.language_model.load_state_dict(text_model.model.state_dict())
full_model.lm_head.load_state_dict(text_model.lm_head.state_dict())
del text_model

print(f"Saving merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
full_model.save_pretrained(MERGED_DIR)

# Copy tokenizer files directly from base model to avoid version-mismatch issues
for fname in os.listdir(MODEL_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json",
                                      "chat_template.jinja", "tekken.json"):
        shutil.copy2(os.path.join(MODEL_DIR, fname), os.path.join(MERGED_DIR, fname))

print("Done. Merged model saved.")
