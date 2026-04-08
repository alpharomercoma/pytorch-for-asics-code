"""Merge SFT LoRA adapter into base Gemma 3 4B-IT and save as a full model.

Saves the complete Gemma3ForConditionalGeneration (multimodal wrapper) so that
vLLM can load it directly — it expects the full model, not the text-only submodel.
"""

import os
import shutil
import torch
from transformers import AutoConfig, Gemma3ForCausalLM, Gemma3ForConditionalGeneration
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_DIR = os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it")
ADAPTER_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft")
MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft-merged")

if not os.path.isdir(ADAPTER_DIR):
    raise FileNotFoundError(f"{ADAPTER_DIR} not found. Run finetune_gemma3.py first.")

print("Loading base model...")
full_model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16,
)
text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
text_config._attn_implementation = "eager"
text_config.use_cache = True

# Extract text model, merge LoRA, then copy weights back into multimodal wrapper
text_model = Gemma3ForCausalLM(text_config)
text_model.model.load_state_dict(full_model.model.language_model.state_dict())
text_model.lm_head.load_state_dict(full_model.lm_head.state_dict())
text_model = text_model.to(torch.bfloat16)

print("Loading LoRA adapter...")
text_model = PeftModel.from_pretrained(text_model, ADAPTER_DIR)
text_model = text_model.merge_and_unload()
print("Adapter merged.")

# Copy fine-tuned weights back into the multimodal wrapper for vLLM compatibility
full_model.model.language_model.load_state_dict(text_model.model.state_dict())
full_model.lm_head.load_state_dict(text_model.lm_head.state_dict())
del text_model

print(f"Saving merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
full_model.save_pretrained(MERGED_DIR)
del full_model

# Overwrite config.json with the base model's config — transformers 5.x saves an
# expanded text_config with rope_parameters that vLLM cannot parse.
# Also copy preprocessor_config.json needed by vLLM for multimodal models.
for cfg in ("config.json", "preprocessor_config.json"):
    src = os.path.join(MODEL_DIR, cfg)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(MERGED_DIR, cfg))

# Copy tokenizer files directly from base model to avoid version-mismatch issues
for fname in os.listdir(MODEL_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json"):
        shutil.copy2(os.path.join(MODEL_DIR, fname), os.path.join(MERGED_DIR, fname))

print("Done. Merged model saved.")
