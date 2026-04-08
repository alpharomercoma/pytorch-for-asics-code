"""DPO-align Ministral 3B on GPU using TRL DPOTrainer + LoRA.

DPO stage: trains on argilla/distilabel-intel-orca-dpo-pairs using the
SFT-merged model as the starting point. The SFT merge saves a full
multimodal model (Mistral3ForConditionalGeneration) for vLLM compatibility,
so we must extract the text-only language model for DPO training.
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
from trl import DPOConfig, DPOTrainer

from configs import get_dpo_config, get_hardware_config
from kaggle_upload import KaggleUploadCallback
from metrics import MetricsLogger

load_dotenv()

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft-merged")
DATASET_DIR = os.path.join(DATA_ROOT, "datasets/argilla/distilabel-intel-orca-dpo-pairs")
OUTPUT_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-dpo")

if not os.path.isdir(SFT_MERGED_DIR):
    raise FileNotFoundError(
        f"{SFT_MERGED_DIR} not found. Run finetune_ministral.py then merge_lora_ministral.py first."
    )

hw_config = get_hardware_config()
cfg = get_dpo_config("ministral")
ATTN_IMPL = hw_config["attention_implementation"]

# ── Tokenizer ──────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(SFT_MERGED_DIR)
tokenizer.padding_side = "right"

# ── Dataset ────────────────────────────────────────────────────────────────
print("Loading DPO dataset...")
dataset = load_dataset(DATASET_DIR, split="train")

# Quality filter per Argilla's recommendation: skip ties, low-quality pairs,
# and samples that overlap with GSM8K train set (benchmark contamination)
dataset = dataset.filter(
    lambda x: x["status"] != "tie"
    and x["chosen_score"] is not None
    and x["chosen_score"] >= 8
    and not x["in_gsm8k_train"]
)


def format_for_dpo(sample):
    """Convert to conversational preference format for DPOTrainer.

    Ministral supports system role natively, so system instructions are
    passed as a proper system message in the prompt.
    """
    system = sample.get("system", "") or ""
    user_input = sample["input"]

    prompt = []
    if system.strip():
        prompt.append({"role": "system", "content": system.strip()})
    prompt.append({"role": "user", "content": user_input})

    return {
        "prompt": prompt,
        "chosen": [{"role": "assistant", "content": sample["chosen"]}],
        "rejected": [{"role": "assistant", "content": sample["rejected"]}],
    }


dataset = dataset.map(format_for_dpo, remove_columns=dataset.column_names)
print(f"DPO dataset ready: {len(dataset)} samples (after quality filter)")

# ── Model (extract text-only from SFT-merged multimodal) ─────────────────
print("Loading SFT-merged multimodal model...")
full_model = Mistral3ForConditionalGeneration.from_pretrained(
    SFT_MERGED_DIR, torch_dtype=torch.bfloat16,
)
text_config = AutoConfig.from_pretrained(SFT_MERGED_DIR).text_config
text_config._attn_implementation = ATTN_IMPL
text_config.use_cache = False
if getattr(text_config, "sliding_window", None) is None:
    text_config.sliding_window = 4096
if not hasattr(text_config, "layer_types") or text_config.layer_types is None:
    text_config.layer_types = ["sliding_attention"] * text_config.num_hidden_layers

print("Extracting text-only language model...")
model = MinistralForCausalLM(text_config)
model.model.load_state_dict(full_model.model.language_model.state_dict())
model.lm_head.load_state_dict(full_model.lm_head.state_dict())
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
training_args = DPOConfig(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=cfg["per_device_train_batch_size"],
    gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
    num_train_epochs=cfg["num_train_epochs"],
    learning_rate=cfg["learning_rate"],
    warmup_ratio=cfg["warmup_ratio"],
    weight_decay=0.01,
    max_grad_norm=1.0,
    lr_scheduler_type="cosine",
    beta=cfg["beta"],
    loss_type=cfg["loss_type"],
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
    precompute_ref_log_probs=cfg["precompute_ref_log_probs"],
    report_to="tensorboard",
    logging_dir=os.path.join(OUTPUT_DIR, "runs"),
    dataloader_pin_memory=True,
    dataloader_num_workers=cfg["dataloader_num_workers"],
)

trainer = DPOTrainer(
    model=model,
    ref_model=None,                        # PEFT: frozen base weights = reference policy
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
    callbacks=[
        MetricsLogger(OUTPUT_DIR, "ministral-3b", stage="dpo"),
        KaggleUploadCallback("ministral-3b-dpo-ckpts"),
    ],
)

trainer.train()
trainer.save_model()
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. DPO LoRA adapter saved to {OUTPUT_DIR}")
