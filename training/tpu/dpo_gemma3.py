"""DPO-align Gemma 3 4B on TPU v6e-8 using PyTorch/XLA + LoRA.

DPO stage: trains on argilla/distilabel-intel-orca-dpo-pairs using the
SFT-merged model as the starting point. Uses all 8 TPU chips via xmp.spawn
for data-parallel training. The frozen base weights (with LoRA adapters
disabled) serve as the reference policy — no separate model copy needed.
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
import torch.nn.functional as F
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch_xla.distributed.xla_multiprocessing as xmp
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoConfig,
    Gemma3ForCausalLM, Gemma3ForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)
from peft import LoraConfig, get_peft_model
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────────────────────────
DATA_ROOT = os.environ.get("DATA_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
BASE_MODEL_DIR = os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft-merged")
DATASET_DIR = os.path.join(DATA_ROOT, "datasets/argilla/distilabel-intel-orca-dpo-pairs")
OUTPUT_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-dpo")

# ── XLA compilation cache (persist across spot preemptions) ──────────────
import sys; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kaggle_upload import KaggleUploader, setup_xla_cache
XLA_CACHE_DIR = setup_xla_cache(OUTPUT_DIR)

# ── TPU v6e-8 optimized hyperparameters ───────────────────────────────────
# 8 Trillium chips × 32 GB HBM each = 256 GB total
# DPO needs 4 forward passes per step (policy+ref × chosen+rejected) but
# with adapter toggling we only keep one model copy (~8 GB) instead of two.
MAX_SEQ_LENGTH = 1024              # shorter than SFT to fit DPO's 4x forward passes
BATCH_SIZE = 1                     # per-chip; DPO is memory-heavy
GRADIENT_ACCUMULATION_STEPS = 2    # effective batch = 8 chips × 1 × 2 = 16
NUM_EPOCHS = 1                     # single pass for DPO alignment
LEARNING_RATE = 5e-6               # conservative LR for DPO alignment (was 5e-5, caused gibberish)
WARMUP_RATIO = 0.1                 # 10% warmup for DPO stability
WEIGHT_DECAY = 0.01                # AdamW regularization
MAX_GRAD_NORM = 1.0                # gradient clipping
BETA = 0.1                         # DPO KL penalty strength
LORA_R = 16                        # lower rank for DPO (less capacity needed)
LORA_ALPHA = 16                    # alpha = r (effective scaling 1.0, was 2×r)
LORA_DROPOUT = 0.05                # light regularization
LOG_EVERY = 10
SAVE_EVERY = 100                   # checkpoint every 100 optimizer steps
SAVE_TOTAL_LIMIT = 3               # keep only the 3 most recent checkpoints


def log(msg, rank=0):
    if rank == 0:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_log_probs(model, input_ids, attention_mask, labels):
    """Compute per-token average log probabilities for labeled positions."""
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]  # shift: predict next token
    target = labels[:, 1:]              # shift labels

    log_probs = F.log_softmax(logits, dim=-1)
    per_token = torch.gather(log_probs, 2, target.clamp(min=0).unsqueeze(2)).squeeze(2)

    # Mask out positions where labels == -100 (prompt tokens, padding)
    mask = (target != -100).float()
    return (per_token * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def save_checkpoint(model, tokenizer, output_dir, global_step, save_total_limit):
    """Save a LoRA checkpoint without moving the model off TPU.

    Uses xm.save() to avoid the SIGSEGV from model.cpu()/model.to(device)
    corrupting XLA graph state mid-training.
    """
    import glob, shutil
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
    tokenizer = AutoTokenizer.from_pretrained(SFT_MERGED_DIR)
    tokenizer.padding_side = "right"
    pad_id = tokenizer.pad_token_id

    # ── Dataset ────────────────────────────────────────────────────────────
    log("Loading DPO dataset...", rank)
    dataset = load_dataset(DATASET_DIR, split="train")

    # Quality filter per Argilla's recommendation
    dataset = dataset.filter(
        lambda x: x["status"] != "tie"
        and x["chosen_score"] is not None
        and x["chosen_score"] >= 8
        and not x["in_gsm8k_train"]
    )
    log(f"DPO dataset after filter: {len(dataset)} samples", rank)

    # Pre-compute token IDs for label masking
    response_prefix_ids = tokenizer.encode("<start_of_turn>model\n", add_special_tokens=False)
    end_turn_ids = tokenizer.encode("<end_of_turn>", add_special_tokens=False)

    def make_labels(input_ids):
        """Unmask only the assistant response tokens (exclude <end_of_turn>)."""
        labels = [-100] * len(input_ids)
        prefix_len = len(response_prefix_ids)
        i = 0
        while i < len(input_ids) - prefix_len + 1:
            if input_ids[i : i + prefix_len] == response_prefix_ids:
                start = i + prefix_len
                end = len(input_ids)
                for j in range(start, len(input_ids) - len(end_turn_ids) + 1):
                    if input_ids[j : j + len(end_turn_ids)] == end_turn_ids:
                        end = j  # exclude <end_of_turn> tokens from loss
                        break
                for k in range(start, end):
                    if input_ids[k] != pad_id:
                        labels[k] = input_ids[k]
                i = end + len(end_turn_ids)
            else:
                i += 1
        return labels

    def format_and_tokenize(sample):
        """Tokenize chosen and rejected responses with label masking."""
        system = sample.get("system", "") or ""
        user_input = sample["input"]

        if system.strip():
            user_content = f"{system.strip()}\n\n{user_input}"
        else:
            user_content = user_input

        chosen_msgs = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": sample["chosen"]},
        ]
        rejected_msgs = [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": sample["rejected"]},
        ]

        chosen_text = tokenizer.apply_chat_template(chosen_msgs, tokenize=False)
        rejected_text = tokenizer.apply_chat_template(rejected_msgs, tokenize=False)

        chosen_enc = tokenizer(chosen_text, truncation=True, max_length=MAX_SEQ_LENGTH, padding="max_length")
        rejected_enc = tokenizer(rejected_text, truncation=True, max_length=MAX_SEQ_LENGTH, padding="max_length")

        return {
            "chosen_input_ids": chosen_enc["input_ids"],
            "chosen_attention_mask": chosen_enc["attention_mask"],
            "chosen_labels": make_labels(chosen_enc["input_ids"]),
            "rejected_input_ids": rejected_enc["input_ids"],
            "rejected_attention_mask": rejected_enc["attention_mask"],
            "rejected_labels": make_labels(rejected_enc["input_ids"]),
        }

    dataset = dataset.map(format_and_tokenize, remove_columns=dataset.column_names)
    dataset.set_format("torch")

    # Sanity check: verify label masking worked
    sample_chosen = dataset[0]["chosen_labels"]
    sample_rejected = dataset[0]["rejected_labels"]
    assert (sample_chosen != -100).sum().item() > 0, "Label masking failed on chosen"
    assert (sample_rejected != -100).sum().item() > 0, "Label masking failed on rejected"
    log(f"DPO dataset ready: {len(dataset)} samples, seq_len={MAX_SEQ_LENGTH}", rank)

    # ── Model (extract text-only from SFT-merged multimodal) ──────────────
    if not os.path.isdir(SFT_MERGED_DIR):
        raise FileNotFoundError(
            f"{SFT_MERGED_DIR} not found. Run finetune_gemma3.py then merge_lora first."
        )

    log("Loading SFT-merged model...", rank)
    full_model = Gemma3ForConditionalGeneration.from_pretrained(
        SFT_MERGED_DIR,
        torch_dtype=torch.bfloat16,
    )
    text_config = AutoConfig.from_pretrained(BASE_MODEL_DIR).text_config
    text_config._attn_implementation = "eager"
    text_config.use_cache = False
    model = Gemma3ForCausalLM(text_config)
    model.model.load_state_dict(full_model.model.language_model.state_dict())
    model.lm_head.load_state_dict(full_model.lm_head.state_dict())
    model = model.to(torch.bfloat16)
    del full_model
    log(f"Model: {sum(p.numel() for p in model.parameters()) / 1e9:.1f}B params", rank)

    # ── LoRA ───────────────────────────────────────────────────────────────
    # Apply LoRA AFTER model creation. For reference policy, we toggle adapters
    # off (disable_adapter_layers) instead of keeping a full model copy — this
    # saves ~8 GB HBM per chip and is semantically correct: the reference is
    # the clean SFT base without any LoRA modifications.
    log("Applying LoRA...", rank)
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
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
        [p for p in model.parameters() if p.requires_grad],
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
        num_workers=4,                 # v6e-8 has 180 vCPUs
    )

    loader = pl.MpDeviceLoader(dataloader, device)

    # ── LR Schedule ───────────────────────────────────────────────────────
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
        f"world_size={world_size}, warmup={warmup_steps}, beta={BETA})", rank)

    # ── Kaggle uploader (rank 0 only, opt-in via KAGGLE_UPLOAD=1) ────────
    uploader = None
    if rank == 0:
        uploader = KaggleUploader(dataset_slug="gemma3-4b-dpo-ckpts")

    # ── Metrics tracking ──────────────────────────────────────────────────
    log_history = []
    train_start_time = time.time()

    # ── Training Loop ──────────────────────────────────────────────────────
    model.train()
    global_step = 0
    accum_loss = 0.0
    accum_chosen_rewards = 0.0
    accum_rejected_rewards = 0.0
    accum_accuracy = 0.0
    accum_count = 0

    for epoch in range(NUM_EPOCHS):
        sampler.set_epoch(epoch)
        log(f"Epoch {epoch + 1}/{NUM_EPOCHS}", rank)

        for step, batch in enumerate(loader):
            # ── Policy forward (adapters enabled) ─────────────────────────
            policy_chosen_logps = get_log_probs(
                model, batch["chosen_input_ids"],
                batch["chosen_attention_mask"], batch["chosen_labels"],
            )
            policy_rejected_logps = get_log_probs(
                model, batch["rejected_input_ids"],
                batch["rejected_attention_mask"], batch["rejected_labels"],
            )

            # ── Reference forward (adapters disabled — pure base model) ───
            with torch.no_grad():
                model.disable_adapter_layers()
                ref_chosen_logps = get_log_probs(
                    model, batch["chosen_input_ids"],
                    batch["chosen_attention_mask"], batch["chosen_labels"],
                )
                ref_rejected_logps = get_log_probs(
                    model, batch["rejected_input_ids"],
                    batch["rejected_attention_mask"], batch["rejected_labels"],
                )
                model.enable_adapter_layers()

            # ── DPO loss (sigmoid) ────────────────────────────────────────
            chosen_rewards = BETA * (policy_chosen_logps - ref_chosen_logps)
            rejected_rewards = BETA * (policy_rejected_logps - ref_rejected_logps)
            loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
            loss = loss / GRADIENT_ACCUMULATION_STEPS
            loss.backward()
            accum_loss += loss.detach()
            accum_chosen_rewards += chosen_rewards.detach().mean()
            accum_rejected_rewards += rejected_rewards.detach().mean()
            accum_accuracy += (chosen_rewards > rejected_rewards).float().mean().detach()
            accum_count += 1

            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                # XLA-safe gradient clipping
                xm.reduce_gradients(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM)
                optimizer.step()
                xm.mark_step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % LOG_EVERY == 0 or global_step == 1:
                    # Batch XLA→CPU transfers: stack all metrics, single .cpu()
                    metrics_tensor = torch.stack([
                        accum_loss,
                        accum_chosen_rewards / accum_count,
                        accum_rejected_rewards / accum_count,
                        accum_accuracy / accum_count,
                    ])
                    metrics_cpu = metrics_tensor.cpu().tolist()
                    avg_loss, avg_chosen, avg_rejected, avg_acc = metrics_cpu
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - train_start_time
                    reward_margin = avg_chosen - avg_rejected

                    log(f"Step {global_step}/{total_steps} | "
                        f"Loss: {avg_loss:.4f} | Margin: {reward_margin:.4f} | "
                        f"Acc: {avg_acc:.2%} | LR: {lr:.2e} | "
                        f"Elapsed: {elapsed:.0f}s", rank)

                    if rank == 0:
                        eff_batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * world_size
                        log_history.append({
                            "step": global_step,
                            "loss": round(avg_loss, 6),
                            "rewards/chosen": round(avg_chosen, 6),
                            "rewards/rejected": round(avg_rejected, 6),
                            "rewards/margin": round(reward_margin, 6),
                            "rewards/accuracies": round(avg_acc, 6),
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
                accum_chosen_rewards = 0.0
                accum_rejected_rewards = 0.0
                accum_accuracy = 0.0
                accum_count = 0
            else:
                xm.mark_step()

        log(f"Epoch {epoch + 1} complete. Global step: {global_step}", rank)

    # ── Save metrics + model (rank 0 only) ────────────────────────────────
    total_time = time.time() - train_start_time

    if rank == 0:
        eff_batch = BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS * world_size
        summary = {
            "model": "gemma3-4b",
            "stage": "dpo",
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
                "beta": BETA,
                "bf16": True,
                "optimizer": "adamw",
                "lora_r": LORA_R,
                "lora_alpha": LORA_ALPHA,
                "dataset": "argilla/distilabel-intel-orca-dpo-pairs",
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

        log("Saving final DPO LoRA adapter...")
        model = model.cpu()
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        log(f"DPO LoRA adapter saved to {OUTPUT_DIR}")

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
