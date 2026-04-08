"""Fine-tune Ministral 3B-Instruct on GPU using TRL SFTTrainer + LoRA.

SFT stage: trains on a 20K sample of HuggingFaceH4/ultrachat_200k.
Ministral 3B is multimodal (Mistral3ForConditionalGeneration), so we extract
the text-only language model (MinistralForCausalLM) for fine-tuning.
Hyperparameters are loaded from configs/gpu_training.yaml.
"""

import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))    # training/
sys.path.insert(0, os.path.join(_HERE, "../..")) # repo root

import torch
from datasets import load_dataset
from dotenv import load_dotenv
from peft import LoraConfig
from transformers import AutoConfig, AutoTokenizer, MinistralForCausalLM, Mistral3ForConditionalGeneration
from trl import SFTConfig, SFTTrainer

from configs import get_hardware_config, get_sft_config
from kaggle_upload import KaggleUploadCallback
from metrics import MetricsLogger

load_dotenv()

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
MODEL_DIR = os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct")
DATASET_DIR = os.path.join(DATA_ROOT, "datasets/HuggingFaceH4/ultrachat_200k")
OUTPUT_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft")

hw_config = get_hardware_config()
cfg = get_sft_config("ministral")
ATTN_IMPL = hw_config["attention_implementation"]
SFT_SAMPLE_SIZE = cfg["sample_size"]

# ── Tokenizer ──────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.padding_side = "right"

# ── Dataset ────────────────────────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_DIR, split="train_sft")
dataset = dataset.shuffle(seed=42).select(range(min(SFT_SAMPLE_SIZE, len(dataset))))

# Filter: ensure valid conversations (≥2 messages, last is assistant, no empty content)
dataset = dataset.filter(
    lambda x: len(x["messages"]) >= 2
    and x["messages"][-1]["role"] == "assistant"
    and all(msg.get("content") for msg in x["messages"])
)

def format_for_sft(sample):
    """Convert messages list to conversational prompt-completion format.

    TRL's SFTTrainer with completion_only_loss=True will apply the chat
    template and only compute loss on the completion (assistant) tokens.
    """
    messages = sample["messages"]
    return {
        "prompt": messages[:-1],
        "completion": [messages[-1]],
    }

dataset = dataset.map(format_for_sft, remove_columns=dataset.column_names)
print(f"Dataset ready: {len(dataset)} samples")

# ── Model (extract text-only from multimodal) ──────────────────────────────
print("Loading multimodal model...")
full_model = Mistral3ForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16,
)
text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
text_config._attn_implementation = ATTN_IMPL
text_config.use_cache = False
if getattr(text_config, "sliding_window", None) is None:
    text_config.sliding_window = 4096
if not hasattr(text_config, "layer_types") or text_config.layer_types is None:
    text_config.layer_types = ["sliding_attention"] * text_config.num_hidden_layers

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

print("Extracting text-only language model...")
model = MinistralForCausalLM(text_config)
model.model.load_state_dict(_dequantize_fp8(full_model.model.language_model.state_dict()))
model.lm_head.load_state_dict(_dequantize_fp8(full_model.lm_head.state_dict()))
model = model.to(torch.bfloat16)
del full_model
print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B params")

# ── LoRA ───────────────────────────────────────────────────────────────────
lora_config = LoraConfig(
    r=cfg["lora_r"],
    lora_alpha=cfg["lora_alpha"],
    lora_dropout=cfg["lora_dropout"],
    target_modules=cfg["lora_target_modules"],
    task_type="CAUSAL_LM",
)

# ── Training ───────────────────────────────────────────────────────────────
training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=cfg["per_device_train_batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    num_train_epochs=cfg["num_train_epochs"],
    learning_rate=cfg["learning_rate"],
    warmup_ratio=cfg["warmup_ratio"],
    weight_decay=cfg["weight_decay"],
    max_grad_norm=cfg["max_grad_norm"],
    lr_scheduler_type="cosine",
    bf16=cfg["bf16"],
    tf32=cfg["tf32"],
    optim=cfg["optim"],
    logging_steps=cfg["logging_steps"],
    save_strategy="steps",
    save_steps=cfg["save_steps"],
    save_total_limit=cfg["save_total_limit"],
    gradient_checkpointing=cfg["gradient_checkpointing"],
    torch_compile=hw_config["torch_compile"],
    max_length=cfg["max_length"],
    completion_only_loss=True,
    packing=False,
    report_to="tensorboard",
    logging_dir=os.path.join(OUTPUT_DIR, "runs"),
    dataloader_pin_memory=True,
    dataloader_num_workers=cfg["dataloader_num_workers"],
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
    callbacks=[
        MetricsLogger(OUTPUT_DIR, "ministral-3b", stage="sft"),
        KaggleUploadCallback("ministral-3b-sft-ckpts"),
    ],
)

trainer.train()
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. SFT LoRA adapter saved to {OUTPUT_DIR}")
