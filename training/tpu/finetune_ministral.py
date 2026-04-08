"""Fine-tune Ministral 3B-Instruct (text-only) on TPU v6e-8 using PyTorch/XLA + LoRA.

SFT stage: trains on a 20K sample of HuggingFaceH4/ultrachat_200k.
Uses all 8 TPU chips via xmp.spawn for data-parallel training.
Ministral 3B is multimodal (Mistral3ForConditionalGeneration), so we extract the
text-only language model (Ministral3ForCausalLM) for efficient fine-tuning.
Logs training metrics to JSON and CSV for post-hoc analysis.

Optimized for TPU v6e-8: 8 Trillium chips, 32 GB HBM each (256 GB total),
918 TFLOPS bf16 per chip, 1638 GB/s memory bandwidth, ICI 800 GB/s.
"""

import csv
import json
import os
import time

os.environ["PJRT_DEVICE"] = "TPU"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoConfig,
    Ministral3ForCausalLM, Mistral3ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL_DIR = os.path.join(DATA_ROOT, "models/ministral/Ministral-3b-instruct")
DATASET_DIR = os.path.join(DATA_ROOT, "datasets/HuggingFaceH4/ultrachat_200k")
OUTPUT_DIR = os.path.join(DATA_ROOT, "output/ministral-3b-sft")

# ── XLA compilation cache (persist across spot preemptions) ──────────────
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaggle_upload import KaggleUploader, setup_xla_cache
XLA_CACHE_DIR = setup_xla_cache(OUTPUT_DIR)

# ── TPU v6e-8 optimized hyperparameters ───────────────────────────────────
MAX_SEQ_LENGTH = 1024              # fits within 32 GB HBM per chip
BATCH_SIZE = 2                     # per-chip
GRADIENT_ACCUMULATION_STEPS = 1    # effective batch = 8 chips × 2 × 1 = 16
SFT_SAMPLE_SIZE = 20_000           # 20K sample from ultrachat_200k
NUM_EPOCHS = 1                     # single epoch over 20K sample
LEARNING_RATE = 2e-4               # QLoRA paper default for small models
WARMUP_RATIO = 0.03                # 3% warmup (QLoRA paper default)
WEIGHT_DECAY = 0.01                # AdamW regularization
MAX_GRAD_NORM = 1.0                # gradient clipping for stability
LORA_R = 32                        # match GPU config
LORA_ALPHA = 64                    # alpha = 2×r (Raschka best practice, QLoRA default)
LORA_DROPOUT = 0.05                # light regularization
LOG_EVERY = 10
SAVE_EVERY = 200                   # checkpoint every 200 optimizer steps
SAVE_TOTAL_LIMIT = 3               # keep only the 3 most recent checkpoints


def log(msg, rank=0):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_checkpoint(model, tokenizer, output_dir, global_step, save_total_limit):
    """Save a LoRA checkpoint without moving the model off TPU.

    Uses xm.save() which handles XLA→CPU conversion internally, avoiding
    the SIGSEGV that occurs when model.cpu()/model.to(device) corrupts
    XLA graph state mid-training.
    """
    import glob
    import shutil
    ckpt_dir = os.path.join(output_dir, f"checkpoint-{global_step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    xm.save(model.state_dict(), os.path.join(ckpt_dir, "adapter_model.safetensors"))
    model.peft_config["default"].save_pretrained(ckpt_dir)
    tokenizer.save_pretrained(ckpt_dir)
    ckpts = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")),
                   key=lambda p: int(p.split("-")[-1]))
    while len(ckpts) > save_total_limit:
        shutil.rmtree(ckpts.pop(0))
    return ckpt_dir


def train_fn(index):
    """Training function that runs on each TPU chip."""
    import torch_xla.distributed.parallel_loader as pl

    device = torch_xla.device()
    rank = xr.global_ordinal()
    world_size = xr.world_size()
    log(f"Started {world_size} workers. Training on {device}", rank)

    # ── Tokenizer ──────────────────────────────────────────────────────────
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    pad_id = tokenizer.pad_token_id  # Ministral uses 11 (<pad>)

    # ── Dataset ────────────────────────────────────────────────────────────
    log("Loading & tokenizing dataset...", rank)
    dataset = load_dataset(DATASET_DIR, split="train_sft")
    dataset = dataset.shuffle(seed=42).select(range(min(SFT_SAMPLE_SIZE, len(dataset))))

    # Filter: ensure valid conversations (≥2 messages, last is assistant)
    dataset = dataset.filter(
        lambda x: len(x["messages"]) >= 2 and x["messages"][-1]["role"] == "assistant"
    )

    # Token IDs for finding where the model response starts
    response_prefix_ids = tokenizer.encode(
        "[/INST]", add_special_tokens=False
    )

    def format_and_tokenize(sample):
        messages = sample["messages"]
        # Build chat text from messages using Ministral chat template
        parts = []
        i = 0
        while i < len(messages):
            if messages[i]["role"] == "user":
                user_content = messages[i]["content"]
                assistant_content = messages[i + 1]["content"] if i + 1 < len(messages) and messages[i + 1]["role"] == "assistant" else ""
                parts.append(f"[INST]{user_content}[/INST]{assistant_content}")
                i += 2
            else:
                i += 1
        text = "</s>".join(parts) + "</s>"

        encoded = tokenizer(
            text,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
            padding="max_length",
        )

        # Only compute loss on the assistant's response (after [/INST])
        input_ids = encoded["input_ids"]
        labels = [-100] * len(input_ids)

        prefix_len = len(response_prefix_ids)
        response_start = None
        for i in range(len(input_ids) - prefix_len + 1):
            if input_ids[i : i + prefix_len] == response_prefix_ids:
                response_start = i + prefix_len
                break

        if response_start is not None:
            for i in range(response_start, len(input_ids)):
                if input_ids[i] != pad_id:
                    labels[i] = input_ids[i]

        encoded["labels"] = labels
        return encoded

    dataset = dataset.map(format_and_tokenize, remove_columns=dataset.column_names)
    dataset.set_format("torch")

    # Sanity check: verify label masking worked on a sample
    sample_labels = dataset[0]["labels"]
    non_masked = (sample_labels != -100).sum().item()
    assert non_masked > 0, (
        "Label masking failed: all labels are -100. Check tokenizer special token handling."
    )
    log(f"Dataset ready: {len(dataset)} samples, seq_len={MAX_SEQ_LENGTH} "
        f"(sample has {non_masked} unmasked tokens)", rank)

    # ── Model (extract text-only from multimodal) ─────────────────────────
    log("Loading multimodal model...", rank)
    full_model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
    )
    text_config = AutoConfig.from_pretrained(MODEL_DIR).text_config
    text_config._attn_implementation = "eager"
    text_config.use_cache = False

    log("Extracting text-only language model...", rank)
    model = Ministral3ForCausalLM(text_config)
    model.model.load_state_dict(full_model.model.language_model.state_dict())
    model.lm_head.load_state_dict(full_model.lm_head.state_dict())
    model = model.to(torch.bfloat16)
    del full_model
    log(f"Model: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B params", rank)

    # ── LoRA ───────────────────────────────────────────────────────────────
    log("Applying LoRA...", rank)
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",  # attention
            "gate_proj", "up_proj", "down_proj",       # MLP
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    if rank == 0:
        model.print_trainable_parameters()

    # ── Move to TPU ────────────────────────────────────────────────────────
    log("Moving model to TPU...", rank)
    model = model.to(device)
    log("Model on TPU.", rank)

    # ── Optimizer ─────────────────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.999),
    )

    # ── DataLoader with distributed sampler ────────────────────────────────
    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        drop_last=True,
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        drop_last=True,
        num_workers=4,                 # v6e-8 has 180 vCPUs, can afford more workers
    )

    # MpDeviceLoader: overlaps data transfer with TPU compute
    loader = pl.MpDeviceLoader(dataloader, device)

    # ── LR Schedule (linear warmup + cosine decay) ────────────────────────
    steps_per_epoch = len(dataloader) // GRADIENT_ACCUMULATION_STEPS
    total_steps = steps_per_epoch * NUM_EPOCHS
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    log(f"Training: {NUM_EPOCHS} epochs, {len(dataloader)} micro-steps/epoch, "
        f"{total_steps} optimizer steps (grad_accum={GRADIENT_ACCUMULATION_STEPS}, "
        f"world_size={world_size}, warmup={warmup_steps})", rank)

    # ── Kaggle uploader (rank 0 only, opt-in via KAGGLE_UPLOAD=1) ────────
    uploader = None
    if rank == 0:
        uploader = KaggleUploader(dataset_slug="ministral-3b-sft-ckpts")

    # ── Metrics tracking (rank 0 only) ────────────────────────────────────
    log_history = []
    train_start_time = time.time()

    # ── Training Loop ──────────────────────────────────────────────────────
    model.train()
    global_step = 0
    accum_loss = 0.0

    for epoch in range(NUM_EPOCHS):
        sampler.set_epoch(epoch)
        log(f"Epoch {epoch + 1}/{NUM_EPOCHS}", rank)

        for step, batch in enumerate(loader):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            accum_loss += loss.detach()

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                # XLA-safe gradient clipping: reduce gradients first, then clip
                xm.reduce_gradients(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()
                xm.mark_step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOG_EVERY == 0 or global_step == 1:
                    loss_val = accum_loss.item()
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - train_start_time

                    log(f"Step {global_step}/{total_steps} | "
                        f"Loss: {loss_val:.4f} | LR: {lr:.2e} | "
                        f"Elapsed: {elapsed:.0f}s", rank)

                    if rank == 0:
                        eff_batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * world_size
                        log_history.append({
                            "step": global_step,
                            "loss": round(loss_val, 6),
                            "learning_rate": round(lr, 8),
                            "epoch": round(epoch + (step + 1) / len(dataloader), 4),
                            "elapsed_seconds": round(elapsed, 1),
                            "samples_per_second": round(
                                global_step * eff_batch / elapsed, 2
                            ) if elapsed > 0 else 0,
                        })

                # Mid-training checkpoint (rank 0 only)
                if global_step % SAVE_EVERY == 0 and rank == 0:
                    log(f"Saving checkpoint at step {global_step}...")
                    ckpt_dir = save_checkpoint(
                        model, tokenizer, OUTPUT_DIR, global_step, SAVE_TOTAL_LIMIT)
                    log(f"Checkpoint saved to {ckpt_dir}")
                    # Save metrics incrementally (survives preemption)
                    os.makedirs(OUTPUT_DIR, exist_ok=True)
                    with open(os.path.join(OUTPUT_DIR, "training_log.json"), "w") as f:
                        json.dump({"log_history": log_history, "step": global_step}, f, indent=2)
                    if log_history:
                        keys = list(dict.fromkeys(k for entry in log_history for k in entry))
                        with open(os.path.join(OUTPUT_DIR, "training_log.csv"), "w", newline="") as f:
                            w = csv.DictWriter(f, fieldnames=keys)
                            w.writeheader()
                            w.writerows(log_history)
                    if uploader:
                        uploader.upload(ckpt_dir, step=global_step, extra_files=[
                            os.path.join(OUTPUT_DIR, "training_log.json"),
                            os.path.join(OUTPUT_DIR, "training_log.csv"),
                        ])
                        uploader.upload_metrics(OUTPUT_DIR, step=global_step)
                        uploader.upload_xla_cache(step=global_step)

                accum_loss = 0.0
            else:
                xm.mark_step()

        log(f"Epoch {epoch + 1} complete. Global step: {global_step}", rank)

    # ── Save metrics + model (rank 0 only) ────────────────────────────────
    total_time = time.time() - train_start_time

    if rank == 0:
        eff_batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * world_size
        summary = {
            "model": "ministral-3b",
            "stage": "sft",
            "framework": "pytorch_xla",
            "hardware": {
                "accelerator": "TPU v6e-8",
                "chip_count": world_size,
                "hbm_per_chip_gb": 32,
                "tflops_bf16_per_chip": 918,
            },
            "config": {
                "per_device_train_batch_size": BATCH_SIZE,
                "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
                "effective_batch_size": eff_batch,
                "learning_rate": LEARNING_RATE,
                "num_train_epochs": NUM_EPOCHS,
                "max_length": MAX_SEQ_LENGTH,
                "bf16": True,
                "optimizer": "adamw",
                "lora_r": LORA_R,
                "lora_alpha": LORA_ALPHA,
                "dataset": "HuggingFaceH4/ultrachat_200k",
            },
            "results": {
                "total_steps": global_step,
                "total_time_seconds": round(total_time, 1),
                "samples_per_second": round(
                    global_step * eff_batch / total_time, 2
                ) if total_time > 0 else 0,
            },
            "log_history": log_history,
        }

        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(os.path.join(OUTPUT_DIR, "training_log.json"), "w") as f:
            json.dump(summary, f, indent=2)
        if log_history:
            keys = list(dict.fromkeys(
                k for entry in log_history for k in entry))
            with open(os.path.join(OUTPUT_DIR, "training_log.csv"),
                      "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(log_history)

        log(f"Training complete in {total_time:.0f}s")
        log(f"Logs saved to {OUTPUT_DIR}/training_log.json")

        log("Saving final LoRA adapter...")
        model = model.cpu()
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        log(f"Model saved to {OUTPUT_DIR}")

        if uploader:
            uploader.upload_final(OUTPUT_DIR)
            uploader.upload_metrics(OUTPUT_DIR, step="final")
            uploader.upload_xla_cache(step="final")
            log("Waiting for Kaggle uploads to finish...")
            uploader.wait()
            log("Kaggle uploads complete.")

    xm.rendezvous("training_done")
    log("Done.", rank)


if __name__ == "__main__":
    xmp.spawn(train_fn, args=())
