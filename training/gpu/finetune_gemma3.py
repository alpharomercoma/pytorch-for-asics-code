"""Fine-tune Gemma 3 4B-IT on GPU using TRL SFTTrainer + LoRA.

SFT stage: trains on a 20K sample of HuggingFaceH4/ultrachat_200k.
Hyperparameters are loaded from configs/gpu_training.yaml — edit that
file when switching hardware instead of modifying this script.
Loss is only computed on the model's response tokens via completion_only_loss.
"""

import gc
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
from transformers import AutoConfig, AutoTokenizer, Gemma3ForCausalLM, Gemma3ForConditionalGeneration
from trl import SFTConfig, SFTTrainer

from configs import get_hardware_config, get_sft_config
from kaggle_upload import KaggleUploadCallback
from metrics import MetricsLogger

load_dotenv()

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
MODEL_DIR = os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it")
DATASET_DIR = os.path.join(DATA_ROOT, "datasets/HuggingFaceH4/ultrachat_200k")
OUTPUT_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft")

hw_config = get_hardware_config()
cfg = get_sft_config("gemma3")
ATTN_IMPL = hw_config["attention_implementation"]
SFT_SAMPLE_SIZE = cfg["sample_size"]

# ── Tokenizer ──────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
tokenizer.padding_side = "right"

# ── Dataset ────────────────────────────────────────────────────────────────
print("Loading dataset...")
dataset = load_dataset(DATASET_DIR, split="train_sft")
dataset = dataset.shuffle(seed=42).select(range(min(SFT_SAMPLE_SIZE, len(dataset))))

# Filter: ensure valid conversations (≥2 messages, last is assistant)
dataset = dataset.filter(
    lambda x: len(x["messages"]) >= 2 and x["messages"][-1]["role"] == "assistant"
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
print("Loading model...")
full_model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cpu",
)
text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
text_config._attn_implementation = ATTN_IMPL
text_config.use_cache = False

model = Gemma3ForCausalLM(text_config)
model.model.load_state_dict(full_model.model.language_model.state_dict())
model.lm_head.load_state_dict(full_model.lm_head.state_dict())
model = model.to(torch.bfloat16)
del full_model
gc.collect()
torch.cuda.empty_cache()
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
        MetricsLogger(OUTPUT_DIR, "gemma3-4b", stage="sft"),
        KaggleUploadCallback("gemma3-4b-sft-ckpts"),
    ],
)

trainer.train()
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. SFT LoRA adapter saved to {OUTPUT_DIR}")
