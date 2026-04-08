"""Train ViT-S/16 on ImageNet-1K using TPU v6e-8 with PyTorch/XLA.

Optimized for TPU v6e-8 (Trillium): 8 chips, 32GB HBM each, 918 TFLOPS BF16.
Uses the DeiT training recipe: AdamW, cosine LR with warmup, BF16 autocast.
Streams training data from HuggingFace to stay within 90GB disk budget.

Key differences from ResNet-50 TPU training:
  - Model: ViT-S/16 via timm (22M params, patch 16, 12 layers, 384 dim)
  - Optimizer: AdamW (not SGD) — ViT requires adaptive gradient methods
  - LR scaling: linear by batch size (base 5e-4 for BS=1024)
  - No Mixup/CutMix (omitted for simplicity; DeiT uses them for 300-epoch runs)
  - Same streaming data pipeline as ResNet TPU script

Architecture:
  ViT-S/16: 12 layers, 6 heads, 384 dim, MLP 1536, patch 16, ~22M params
  90-epoch DeiT recipe achieves ~76-77% top-1 on ImageNet

Usage:
    export HF_TOKEN=hf_...
    export PJRT_DEVICE=TPU
    python train_vit_tpu.py --epochs 5 --batch-size 128

Resume from checkpoint:
    python train_vit_tpu.py --epochs 5 --resume ./output_tpu_vit/latest_checkpoint.pt
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.runtime as xr

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from resnet50_data import (
    get_streaming_dataloaders, download_val_dataset,
    HFValDataset, TRAIN_SIZE, NUM_CLASSES,
)
from kaggle_upload import KaggleUploader, setup_xla_cache

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description="Train ViT-S/16 on ImageNet (TPU v6e-8)")

    # Training
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128,
                   help="Per-chip batch size (effective = batch_size * 8 chips)")
    p.add_argument("--lr", type=float, default=5e-4,
                   help="Base LR for effective batch 1024 (auto-scaled)")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--min-lr", type=float, default=1e-5)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--clip-grad", type=float, default=1.0,
                   help="Gradient clip max norm (0 to disable)")

    # Model
    p.add_argument("--model", type=str, default="vit_s16",
                   choices=["vit_s16", "vit_b16"],
                   help="ViT variant (vit_s16=22M params, vit_b16=86M)")
    p.add_argument("--drop-path", type=float, default=0.1,
                   help="Stochastic depth rate")

    # Data
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--shuffle-buffer", type=int, default=5000)
    p.add_argument("--cache-dir", type=str, default="/tmp/hf_cache")

    # Output
    p.add_argument("--output-dir", type=str, default="./output_tpu_vit")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=1)

    # Kaggle
    p.add_argument("--kaggle-slug", type=str, default="vit-tpu-v6e-ckpts")

    # Resume
    p.add_argument("--resume", type=str, default="")

    # Misc
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_vit(model_name: str, drop_path_rate: float, num_classes: int = NUM_CLASSES):
    """Create ViT model via timm."""
    import timm
    timm_name = {
        "vit_s16": "vit_small_patch16_224",
        "vit_b16": "vit_base_patch16_224",
    }[model_name]
    return timm.create_model(
        timm_name,
        pretrained=False,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate,
    )


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, args,
                    world_size, ordinal):
    """Train one epoch on TPU with BF16 autocast."""
    model.train()
    num_batches = 0

    acc_loss = torch.zeros(1, device=device)
    acc_correct = torch.zeros(1, device=device)
    acc_total = torch.zeros(1, device=device, dtype=torch.int64)

    epoch_start = time.time()

    for batch_idx, (inputs, targets) in enumerate(loader):
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast("xla", dtype=torch.bfloat16):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        loss.backward()

        if args.clip_grad > 0:
            # Clip before optimizer step: sync grads across chips first,
            # then clip, then step. mark_step() flushes the lazy graph.
            xm.mark_step()
            nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

        xm.optimizer_step(optimizer)

        # Accumulate on-device (no sync)
        acc_loss += loss.detach()
        _, predicted = outputs.max(1)
        acc_correct += predicted.eq(targets).sum()
        acc_total += targets.size(0)
        num_batches += 1

        if ordinal == 0 and (batch_idx + 1) % args.log_interval == 0:
            cur_loss = loss.item()
            cur_correct = predicted.eq(targets).sum().item()
            elapsed = time.time() - epoch_start
            throughput = (batch_idx + 1) * args.batch_size * world_size / elapsed
            print(
                f"[TRAIN]   Epoch {epoch+1} [{batch_idx+1}] "
                f"Loss: {cur_loss:.4f} "
                f"BatchAcc: {100.0 * cur_correct / targets.size(0):.1f}% "
                f"({throughput:,.0f} img/s)",
                flush=True,
            )

    epoch_time = time.time() - epoch_start

    if num_batches == 0:
        return {"loss": 0, "acc": 0, "time": 0, "throughput": 0,
                "batches": 0, "samples": 0}

    metrics = torch.cat([acc_loss, acc_correct.float(), acc_total.float()])
    reduced = xm.all_reduce(xm.REDUCE_SUM, metrics)
    torch_xla.sync()

    total_loss = reduced[0].item()
    total_correct = reduced[1].item()
    total_count = reduced[2].item()

    throughput = total_count / epoch_time if epoch_time > 0 else 0

    return {
        "loss": total_loss / max(num_batches * world_size, 1),
        "acc": 100.0 * total_correct / max(total_count, 1),
        "time": round(epoch_time, 2),
        "throughput": round(throughput, 1),
        "batches": num_batches,
        "samples": int(total_count),
    }


@torch.no_grad()
def validate(model, loader, criterion, device, ordinal):
    """Validate on TPU. Each chip validates its DistributedSampler shard."""
    model.eval()
    num_batches = 0

    acc_loss = torch.zeros(1, device=device)
    acc_correct = torch.zeros(1, device=device)
    acc_correct5 = torch.zeros(1, device=device)
    acc_total = torch.zeros(1, device=device, dtype=torch.int64)

    for inputs, targets in loader:
        with torch.autocast("xla", dtype=torch.bfloat16):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        acc_loss += loss.detach()
        _, predicted = outputs.max(1)
        acc_total += targets.size(0)
        acc_correct += predicted.eq(targets).sum()

        _, pred_top5 = outputs.topk(5, 1, True, True)
        acc_correct5 += pred_top5.eq(
            targets.view(-1, 1).expand_as(pred_top5)
        ).sum()
        num_batches += 1

    metrics = torch.cat([acc_loss, acc_correct.float(),
                         acc_correct5.float(), acc_total.float()])
    reduced = xm.all_reduce(xm.REDUCE_SUM, metrics)
    torch_xla.sync()

    rl = reduced[0].item()
    c = reduced[1].item()
    c5 = reduced[2].item()
    t = reduced[3].item()

    return {
        "loss": rl / max(num_batches * xr.world_size(), 1),
        "top1": round(100.0 * c / max(t, 1), 2),
        "top5": round(100.0 * c5 / max(t, 1), 2),
    }


def save_checkpoint(model, optimizer, scheduler, epoch, best_val_acc, args, path):
    state = model.state_dict()
    xm.save({
        "epoch": epoch + 1,
        "model_state_dict": state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"]
    best_val_acc = ckpt["best_val_acc"]
    log.info(f"Resumed from epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%")
    return start_epoch, best_val_acc


def _train_fn(index, args):
    """Per-chip training function launched by torch_xla.launch()."""
    logging.basicConfig(
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
        force=True,
    )

    device = xm.xla_device()
    ordinal = xr.global_ordinal()
    world_size = xr.world_size()

    def xlog(msg):
        if ordinal == 0:
            print(f"[TRAIN] {msg}", flush=True)

    xlog(f"ViT TPU v6e-8 training: {world_size} chips")
    xlog(f"Model: {args.model} | Device: {device}")
    if ordinal == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed + ordinal)

    # --- Validation data (rank 0 downloads, then barrier) ---
    hf_token = os.environ.get("HF_TOKEN", "")
    if ordinal == 0:
        xlog("Downloading validation dataset (rank 0 only)...")
        download_val_dataset(hf_token, args.cache_dir)
        xlog("Validation dataset ready.")

    xm.rendezvous("val_download_complete")

    # --- Data loaders ---
    val_dataset = HFValDataset(hf_token=hf_token, cache_dir=args.cache_dir)
    train_loader, val_loader = get_streaming_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        hf_token=hf_token,
        cache_dir=args.cache_dir,
        world_size=world_size,
        rank=ordinal,
        val_dataset=val_dataset,
    )

    train_loader = pl.MpDeviceLoader(train_loader, device)
    val_loader = pl.MpDeviceLoader(val_loader, device)

    effective_batch = args.batch_size * world_size
    xlog(f"Per-chip batch: {args.batch_size} | Effective: {effective_batch}")

    # --- Model ---
    model = make_vit(args.model, args.drop_path).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    xlog(f"{args.model} parameters: {param_count:,}")

    # --- Optimizer: AdamW (canonical for ViT/DeiT) ---
    # Linear LR scaling: base 5e-4 for effective batch 1024
    effective_lr = args.lr * (effective_batch / 1024.0)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=effective_lr,
        weight_decay=args.weight_decay,
    )

    # Cosine schedule with linear warmup
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1e-6 / max(effective_lr, 1e-10),
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(args.epochs - args.warmup_epochs, 1),
        eta_min=args.min_lr,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    xlog(
        f"Effective LR: {effective_lr:.6f} "
        f"(base {args.lr} * batch_scale {effective_batch/1024:.2f}) | "
        f"BF16 autocast | clip_grad={args.clip_grad}"
    )

    # --- Resume ---
    start_epoch = 0
    best_val_acc = 0.0
    if args.resume and os.path.isfile(args.resume):
        start_epoch, best_val_acc = load_checkpoint(
            args.resume, model, optimizer, scheduler
        )

    # --- Kaggle uploader (rank 0 only) ---
    uploader = None
    if ordinal == 0:
        uploader = KaggleUploader(dataset_slug=args.kaggle_slug)

    # --- CSV logger ---
    csv_file = None
    csv_writer = None
    if ordinal == 0:
        csv_path = os.path.join(args.output_dir, "training_log.csv")
        csv_file = open(csv_path, "a" if start_epoch > 0 else "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=[
            "epoch", "train_loss", "train_acc", "val_loss", "val_top1",
            "val_top5", "lr", "epoch_time", "throughput_img_sec",
        ])
        if start_epoch == 0:
            csv_writer.writeheader()

    # --- Training loop ---
    history = []
    total_start = time.time()

    for epoch in range(start_epoch, args.epochs):
        xlog(f"{'='*60}")
        xlog(f"Epoch {epoch+1}/{args.epochs}")
        xlog(f"{'='*60}")

        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, args, world_size, ordinal,
        )

        val_metrics = validate(model, val_loader, criterion, device, ordinal)

        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        xlog(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"Train Loss: {train_metrics['loss']:.4f} "
            f"Acc: {train_metrics['acc']:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} "
            f"Top1: {val_metrics['top1']:.2f}% "
            f"Top5: {val_metrics['top5']:.2f}% | "
            f"LR: {lr:.6f} | Time: {train_metrics['time']}s | "
            f"Throughput: {train_metrics['throughput']} img/s"
        )

        if ordinal == 0:
            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": round(train_metrics["loss"], 4),
                "train_acc": round(train_metrics["acc"], 2),
                "val_loss": round(val_metrics["loss"], 4),
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
                "lr": round(lr, 6),
                "epoch_time": train_metrics["time"],
                "throughput_img_sec": train_metrics["throughput"],
            }
            history.append(epoch_record)

            if csv_writer:
                csv_writer.writerow(epoch_record)
                csv_file.flush()

            save_checkpoint(
                model, optimizer, scheduler, epoch, best_val_acc, args,
                os.path.join(args.output_dir, "latest_checkpoint.pt"),
            )

            if val_metrics["top1"] > best_val_acc:
                best_val_acc = val_metrics["top1"]
                save_checkpoint(
                    model, optimizer, scheduler, epoch, best_val_acc, args,
                    os.path.join(args.output_dir, "best_model.pt"),
                )
                xlog(f"  -> New best (val_top1={best_val_acc:.2f}%)")

            if uploader and uploader.enabled and (epoch + 1) % args.save_interval == 0:
                uploader.upload(
                    args.output_dir, step=epoch + 1,
                    extra_files=[os.path.join(args.output_dir, "training_log.csv")],
                )
                uploader.upload_metrics(args.output_dir, step=epoch + 1)
                if (epoch + 1) % 5 == 0:
                    uploader.upload_xla_cache(step=epoch + 1)

    total_time = time.time() - total_start

    if ordinal == 0:
        if csv_file:
            csv_file.close()

        training_log = {
            "framework": "pytorch_xla",
            "model": args.model,
            "dataset": "imagenet-1k",
            "hardware": {
                "accelerator": "TPU v6e-8 (Trillium)",
                "chips": world_size,
                "hbm_per_chip_gb": 32,
                "total_hbm_gb": 32 * world_size,
                "bf16_tflops_per_chip": 918,
            },
            "args": vars(args),
            "model_params": param_count,
            "effective_batch_size": effective_batch,
            "effective_lr": effective_lr,
            "best_val_top1": best_val_acc,
            "best_val_top5": max((h["val_top5"] for h in history), default=0),
            "total_time_seconds": round(total_time, 1),
            "avg_throughput_img_sec": round(
                sum(h["throughput_img_sec"] for h in history) / max(len(history), 1), 1
            ),
            "epochs": history,
        }
        json_path = os.path.join(args.output_dir, "training_log.json")
        with open(json_path, "w") as f:
            json.dump(training_log, f, indent=2)

        log.info(
            f"\nTraining complete. "
            f"Best val top-1: {best_val_acc:.2f}% | "
            f"Total time: {total_time:.0f}s ({total_time/60:.1f}m)"
        )

        if uploader and uploader.enabled:
            uploader.upload_final(args.output_dir)
            uploader.upload_metrics(args.output_dir, step="final")
            uploader.upload_xla_cache(step="final")
            log.info("Waiting for final Kaggle uploads...")
            uploader.wait()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    xla_cache_dir = setup_xla_cache(args.output_dir)
    log.info(f"XLA cache: {xla_cache_dir}")
    torch_xla.launch(_train_fn, args=(args,))


if __name__ == "__main__":
    main()
