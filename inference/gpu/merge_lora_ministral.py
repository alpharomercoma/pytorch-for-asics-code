"""Merge SFT LoRA adapter into base Ministral 3B-Instruct and save as a full model for vLLM.

vLLM only supports Mistral3ForConditionalGeneration (multimodal), not the
text-only MinistralForCausalLM. So we merge the LoRA adapter into the
extracted text model, then reassemble the full multimodal state dict for saving.

The base model is FP8 quantized — weights must be dequantized (weight * scale_inv)
before use.  We save with safetensors directly to guarantee BF16 output, because
save_pretrained() recasts tensors to the model's parameter dtypes (FP8).
"""

import json
import os
import shutil
import torch
from safetensors.torch import save_file
from transformers import (
    AutoConfig,
    MinistralForCausalLM, Mistral3ForConditionalGeneration,
)
from peft import PeftModel

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
MODEL_DIR = os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct")
ADAPTER_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft")
MERGED_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft-merged")

if not os.path.isdir(ADAPTER_DIR):
    raise FileNotFoundError(f"{ADAPTER_DIR} not found. Run finetune_ministral.py first.")


def _dequantize_fp8(sd):
    """Dequantize FP8 weights to BF16 using their scale factors."""
    result = {}
    for k, v in sd.items():
        if k.endswith(("weight_scale_inv", "activation_scale", "input_scale")):
            continue
        scale_key = k + "_scale_inv"
        if scale_key in sd and v.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            result[k] = v.to(torch.bfloat16) * sd[scale_key].to(torch.bfloat16)
        else:
            result[k] = v.to(torch.bfloat16) if v.is_floating_point() else v
    return result


print("Loading multimodal base model...")
full_model = Mistral3ForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, device_map="auto",
)
text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
text_config._attn_implementation = "eager"
text_config.use_cache = True

print("Extracting text-only language model...")
text_model = MinistralForCausalLM(text_config)
text_model.model.load_state_dict(_dequantize_fp8(full_model.model.language_model.state_dict()))
text_model.lm_head.load_state_dict(_dequantize_fp8(full_model.lm_head.state_dict()))
text_model = text_model.to(torch.bfloat16)

print("Loading SFT LoRA adapter...")
text_model = PeftModel.from_pretrained(text_model, ADAPTER_DIR)
text_model = text_model.merge_and_unload()
print("Adapter merged.")

# Build a clean BF16 state dict from the components — avoids save_pretrained's
# dtype recasting that would convert our BF16 values back to FP8.
print("Building clean BF16 state dict...")
clean_sd = {}
for k, v in full_model.model.vision_tower.state_dict().items():
    clean_sd[f"model.vision_tower.{k}"] = v.to(torch.bfloat16)
for k, v in full_model.model.multi_modal_projector.state_dict().items():
    clean_sd[f"model.multi_modal_projector.{k}"] = v.to(torch.bfloat16)
for k, v in text_model.model.state_dict().items():
    clean_sd[f"model.language_model.{k}"] = v.to(torch.bfloat16)
for k, v in text_model.lm_head.state_dict().items():
    clean_sd[f"lm_head.{k}"] = v.to(torch.bfloat16).clone()
del text_model, full_model

print(f"Saving merged model to {MERGED_DIR}...")
os.makedirs(MERGED_DIR, exist_ok=True)
save_file(clean_sd, os.path.join(MERGED_DIR, "model.safetensors"))
del clean_sd

# Save config from base model (avoids transformers 5.x rope_parameters expansion
# that vLLM cannot parse), stripping FP8 quantization_config since weights are BF16.
for cfg in ("config.json", "processor_config.json"):
    src = os.path.join(MODEL_DIR, cfg)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(MERGED_DIR, cfg))

cfg_path = os.path.join(MERGED_DIR, "config.json")
with open(cfg_path) as f:
    cfg_data = json.load(f)
cfg_data.pop("quantization_config", None)
with open(cfg_path, "w") as f:
    json.dump(cfg_data, f, indent=2)

# Copy tokenizer files directly from base model to avoid version-mismatch issues
for fname in os.listdir(MODEL_DIR):
    if "token" in fname or fname in ("merges.txt", "vocab.json", "special_tokens_map.json",
                                      "chat_template.jinja", "tekken.json"):
        shutil.copy2(os.path.join(MODEL_DIR, fname), os.path.join(MERGED_DIR, fname))

print("Done. SFT-merged model saved.")
