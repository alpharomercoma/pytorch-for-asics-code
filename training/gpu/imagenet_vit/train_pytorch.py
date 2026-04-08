"""Train ViT on ImageNet-1K using DDP with DeiT recipe.

Supports ViT-S/16 (22M, default) and ViT-B/16 (86M).
Uses DeiT training recipe: AdamW, Mixup/CutMix, stochastic depth,
gradient clipping, cosine schedule with warmup.

Logs comprehensive metrics: JSON summary, per-epoch CSV, and TensorBoard.

Usage (1x H100 SXM — ViT-S/16, 90 epochs, ~3-5h):
    python train_pytorch.py --epochs 90 --batch-size 512

Usage (1x H100 SXM — ViT-B/16, 300 epochs, ~30-40h):
    python train_pytorch.py --model vit_b16 --epochs 300 --batch-size 256

Resume from checkpoint:
    python train_pytorch.py --resume ./output_pytorch/latest_checkpoint.pt
"""

import argparse
import csv
import json
import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy

from data import get_dataloaders, NUM_CLASSES
from model import get_model, MODEL_REGISTRY

# Optional TensorBoard
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

logging.basicConfig(
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Train ViT on ImageNet-1K (DeiT recipe, PyTorch DDP)")

    # Model
    p.add_argument("--model", type=str, default="vit_s16",
                   choices=list(MODEL_REGISTRY),
                   help="Model variant (default: vit_s16)")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512,
                   help="Per-GPU batch size (effective = batch_size * num_gpus)")
    p.add_argument("--lr", type=float, default=2e-3,
                   help="LR linearly scaled for 8×H100: 5e-4 × (512×8/1024) = 2e-3")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--warmup-lr", type=float, default=1e-6,
                   help="Starting LR for warmup")
    p.add_argument("--min-lr", type=float, default=1e-5,
                   help="Minimum LR for cosine schedule")
    p.add_argument("--clip-grad", type=float, default=1.0,
                   help="Gradient clipping max norm (0 to disable)")

    # Augmentation
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--mixup", type=float, default=0.8,
                   help="Mixup alpha (0 to disable)")
    p.add_argument("--cutmix", type=float, default=1.0,
                   help="CutMix alpha (0 to disable)")
    p.add_argument("--mixup-switch-prob", type=float, default=0.5,
                   help="Probability of switching between Mixup and CutMix")
    p.add_argument("--reprob", type=float, default=0.25,
                   help="Random erasing probability (set in data.py)")

    # Data
    p.add_argument("--data-dir", type=str, default="/home/alpha/pytorch-for-asics-train/imagenet")
    p.add_argument("--num-workers", type=int, default=16)

    # Output & logging
    p.add_argument("--output-dir", type=str, default="/home/alpha/pytorch-for-asics-train/output/vit-s16-imagenet")
    p.add_argument("--log-interval", type=int, default=100,
                   help="Batches between progress prints")
    p.add_argument("--save-interval", type=int, default=5,
                   help="Epochs between periodic checkpoints")

    # Resume
    p.add_argument("--resume", type=str, default="",
                   help="Path to checkpoint for resuming training")

    # Misc
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", default=True,
                   help="Use automatic mixed precision (default: True)")
    p.add_argument("--no-amp", action="store_true",
                   help="Disable automatic mixed precision")

    args = p.parse_args()
    if args.no_amp:
        args.amp = False
    return args


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def setup_distributed():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_distributed():
    return dist.is_available() and dist.is_initialized()


def is_main_process():
    return not is_distributed() or dist.get_rank() == 0


def get_world_size():
    return dist.get_world_size() if is_distributed() else 1


def get_rank():
    return dist.get_rank() if is_distributed() else 0


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# Hardware info
# ---------------------------------------------------------------------------
def get_hardware_info(device):
    info = {
        "gpu_name": torch.cuda.get_device_name(device),
        "gpu_count": get_world_size(),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(device).total_memory / 1024**3, 1),
        "cuda_version": torch.version.cuda or "N/A",
        "pytorch_version": torch.__version__,
    }
    cap = torch.cuda.get_device_capability(device)
    info["compute_capability"] = f"{cap[0]}.{cap[1]}"
    return info


# ---------------------------------------------------------------------------
# Optimizer parameter groups (DeiT convention)
# ---------------------------------------------------------------------------
def create_optimizer(model, args):
    """Create AdamW with weight decay exclusion for bias, norm, and embeddings."""
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in name or "norm" in name or "cls_token" in name or "pos_embed" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW([
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.999))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, mixup_fn,
                    device, epoch, args):
    model.train()
    running_loss = 0.0
    num_batches = 0

    torch.cuda.synchronize()
    epoch_start = time.time()

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        # Mixup/CutMix (produces soft labels)
        if mixup_fn is not None:
            inputs, targets = mixup_fn(inputs, targets)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=args.amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()

        # Gradient clipping
        if args.clip_grad > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad)

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        num_batches += 1

        if is_main_process() and (batch_idx + 1) % args.log_interval == 0:
            avg_loss = running_loss / num_batches
            log.info(
                f"  Epoch {epoch+1} [{batch_idx+1}/{len(loader)}] "
                f"Loss: {avg_loss:.4f}"
            )

    torch.cuda.synchronize()
    epoch_time = time.time() - epoch_start

    # Aggregate loss across GPUs
    if is_distributed():
        loss_tensor = torch.tensor([running_loss, float(num_batches)], device=device)
        dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
        running_loss = loss_tensor[0].item()
        num_batches = int(loss_tensor[1].item())

    # Total images processed (for throughput)
    total_images = num_batches * args.batch_size  # per-GPU count already reduced

    peak_mem = torch.cuda.max_memory_allocated(device) / 1024**2
    torch.cuda.reset_peak_memory_stats(device)

    return {
        "loss": running_loss / num_batches,
        "time": round(epoch_time, 2),
        "throughput": round(total_images / epoch_time, 1),
        "peak_memory_mb": round(peak_mem, 1),
    }


# ---------------------------------------------------------------------------
# Validation (clean images, hard labels — no Mixup)
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, device, args):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    running_loss = 0.0
    correct = 0
    correct_top5 = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=args.amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        _, pred_top5 = outputs.topk(5, 1, True, True)
        correct_top5 += pred_top5.eq(
            targets.view(-1, 1).expand_as(pred_top5)
        ).sum().item()

    # Aggregate across GPUs
    if is_distributed():
        metrics = torch.tensor(
            [running_loss, float(correct), float(correct_top5), float(total)],
            device=device,
        )
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        running_loss = metrics[0].item()
        correct = metrics[1].item()
        correct_top5 = metrics[2].item()
        total = metrics[3].item()
        num_batches = len(loader) * get_world_size()
    else:
        num_batches = len(loader)

    return {
        "loss": running_loss / num_batches,
        "top1": round(100.0 * correct / total, 2),
        "top5": round(100.0 * correct_top5 / total, 2),
    }


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_val_acc, args, path):
    state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
    torch.save({
        "epoch": epoch + 1,
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "best_val_acc": best_val_acc,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)

    state_dict = ckpt["model_state_dict"]
    if hasattr(model, "module"):
        model.module.load_state_dict(state_dict)
    else:
        model.load_state_dict(state_dict)

    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    scaler.load_state_dict(ckpt["scaler_state_dict"])

    start_epoch = ckpt["epoch"]
    best_val_acc = ckpt["best_val_acc"]
    log.info(f"Resumed from epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%")
    return start_epoch, best_val_acc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()

    # --- DDP init ---
    distributed = "LOCAL_RANK" in os.environ
    if distributed:
        local_rank = setup_distributed()
        device = torch.device(f"cuda:{local_rank}")
    else:
        local_rank = 0
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    world_size = get_world_size()
    set_seed(args.seed)

    # --- H100 optimizations ---
    torch.set_float32_matmul_precision("high")      # TF32 tensor cores for FP32 ops

    if is_main_process():
        os.makedirs(args.output_dir, exist_ok=True)
        log.info(f"Device: {device} | World size: {world_size}")
        if device.type == "cuda":
            log.info(f"GPU: {torch.cuda.get_device_name(device)}")

    # --- Data ---
    train_loader, val_loader, train_sampler = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        data_dir=args.data_dir,
        distributed=distributed,
        rank=get_rank(),
        world_size=world_size,
    )

    effective_batch_size = args.batch_size * world_size
    if is_main_process():
        log.info(f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")
        log.info(f"Effective batch size: {effective_batch_size}")

    # --- Model ---
    model = get_model(args.model)
    # No SyncBatchNorm needed — ViT uses LayerNorm (per-sample)
    model = model.to(device)
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    param_count = sum(p.numel() for p in model.parameters())
    if is_main_process():
        log.info(f"Model parameters: {param_count:,}")

    # torch.compile disabled: requires Python dev headers (Python.h) for Triton
    # H100 with AMP + SDPA achieves strong throughput without it

    # --- Optimizer, scheduler, loss ---
    optimizer = create_optimizer(model.module if distributed else model, args)

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=args.warmup_lr / args.lr,
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs - args.warmup_epochs,
        eta_min=args.min_lr,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )

    # Mixup/CutMix (batch-level augmentation)
    mixup_fn = None
    if args.mixup > 0 or args.cutmix > 0:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup,
            cutmix_alpha=args.cutmix,
            prob=1.0,
            switch_prob=args.mixup_switch_prob,
            label_smoothing=args.label_smoothing,
            num_classes=NUM_CLASSES,
        )

    # SoftTargetCrossEntropy for Mixup soft labels; fallback to CE if no Mixup
    if mixup_fn is not None:
        criterion = SoftTargetCrossEntropy()
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    if is_main_process():
        log.info(f"LR: {args.lr} | WD: {args.weight_decay} | AMP: {args.amp}")
        log.info(f"Mixup: {args.mixup} | CutMix: {args.cutmix} | "
                 f"Grad clip: {args.clip_grad}")

    # --- Resume ---
    start_epoch = 0
    best_val_acc = 0.0
    if args.resume:
        start_epoch, best_val_acc = load_checkpoint(
            args.resume, model, optimizer, scheduler, scaler, device
        )

    # --- Logging setup (rank 0 only) ---
    tb_writer = None
    csv_file = None
    csv_writer = None

    if is_main_process():
        if HAS_TENSORBOARD:
            tb_dir = os.path.join(args.output_dir, "runs",
                                  datetime.now().strftime("%Y%m%d_%H%M%S"))
            tb_writer = SummaryWriter(log_dir=tb_dir)
            log.info(f"TensorBoard: {tb_dir}")

        csv_path = os.path.join(args.output_dir, "training_log.csv")
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=[
            "epoch", "train_loss", "val_loss", "val_top1", "val_top5",
            "lr", "epoch_time", "throughput_img_sec", "peak_memory_mb",
        ])
        csv_writer.writeheader()

    # --- Training loop ---
    history = []
    total_start = time.time()
    time_to_target = None  # accuracy target (76% for vit_s16, 81% for vit_b16)
    throughput_sum = 0.0

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, mixup_fn,
            device, epoch, args
        )

        # Validate (clean images, hard labels)
        val_metrics = validate(model, val_loader, device, args)

        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        throughput_sum += train_metrics["throughput"]

        # Check accuracy target (76% for ViT-S, 81% for ViT-B)
        acc_target = 76.0 if args.model == "vit_s16" else 81.0
        if time_to_target is None and val_metrics["top1"] >= acc_target:
            time_to_target = round(time.time() - total_start, 1)
            if is_main_process():
                log.info(f"  *** Reached {acc_target}% top-1 at epoch {epoch+1} "
                         f"({time_to_target}s) ***")

        if is_main_process():
            log.info(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} Top1: {val_metrics['top1']:.2f}% "
                f"Top5: {val_metrics['top5']:.2f}% | "
                f"LR: {lr:.6f} | Time: {train_metrics['time']}s | "
                f"Throughput: {train_metrics['throughput']} img/s | "
                f"Mem: {train_metrics['peak_memory_mb']:.0f}MB"
            )

            epoch_record = {
                "epoch": epoch + 1,
                "train_loss": round(train_metrics["loss"], 4),
                "val_loss": round(val_metrics["loss"], 4),
                "val_top1": val_metrics["top1"],
                "val_top5": val_metrics["top5"],
                "lr": round(lr, 6),
                "epoch_time": train_metrics["time"],
                "throughput_img_sec": train_metrics["throughput"],
                "peak_memory_mb": train_metrics["peak_memory_mb"],
            }
            history.append(epoch_record)

            # CSV
            if csv_writer:
                csv_writer.writerow(epoch_record)
                csv_file.flush()

            # TensorBoard
            if tb_writer:
                tb_writer.add_scalar("Loss/train", train_metrics["loss"], epoch + 1)
                tb_writer.add_scalar("Loss/val", val_metrics["loss"], epoch + 1)
                tb_writer.add_scalar("Accuracy/val_top1", val_metrics["top1"], epoch + 1)
                tb_writer.add_scalar("Accuracy/val_top5", val_metrics["top5"], epoch + 1)
                tb_writer.add_scalar("LR", lr, epoch + 1)
                tb_writer.add_scalar("Throughput/img_per_sec", train_metrics["throughput"], epoch + 1)
                tb_writer.add_scalar("Memory/peak_MB", train_metrics["peak_memory_mb"], epoch + 1)
                tb_writer.flush()

            # --- Checkpointing ---
            save_checkpoint(
                model, optimizer, scheduler, scaler, epoch, best_val_acc, args,
                os.path.join(args.output_dir, "latest_checkpoint.pt"),
            )

            if val_metrics["top1"] > best_val_acc:
                best_val_acc = val_metrics["top1"]
                save_checkpoint(
                    model, optimizer, scheduler, scaler, epoch, best_val_acc, args,
                    os.path.join(args.output_dir, "best_model.pt"),
                )
                log.info(f"  -> New best model (val_top1={best_val_acc:.2f}%)")

            if (epoch + 1) % args.save_interval == 0:
                save_checkpoint(
                    model, optimizer, scheduler, scaler, epoch, best_val_acc, args,
                    os.path.join(args.output_dir, f"checkpoint_epoch_{epoch+1:03d}.pt"),
                )

    total_time = time.time() - total_start
    num_completed = len(history)

    # --- Final summary (rank 0) ---
    if is_main_process():
        if csv_file:
            csv_file.close()
        if tb_writer:
            tb_writer.close()

        hardware_info = get_hardware_info(device) if device.type == "cuda" else {"device": "cpu"}

        training_log = {
            "framework": "pytorch_ddp" if distributed else "pytorch",
            "model": args.model,
            "dataset": "imagenet-1k",
            "args": vars(args),
            "hardware": hardware_info,
            "model_params": param_count,
            "effective_batch_size": effective_batch_size,
            "best_epoch": max(history, key=lambda x: x["val_top1"])["epoch"] if history else 0,
            "best_val_top1": best_val_acc,
            "best_val_top5": max((h["val_top5"] for h in history), default=0),
            "total_time_seconds": round(total_time, 1),
            "time_to_target_seconds": time_to_target,
            "avg_throughput_img_sec": round(throughput_sum / num_completed, 1) if num_completed else 0,
            "epochs": history,
        }
        json_path = os.path.join(args.output_dir, "training_log.json")
        with open(json_path, "w") as f:
            json.dump(training_log, f, indent=2)

        log.info(
            f"Training complete. "
            f"Best val top-1: {best_val_acc:.2f}% | "
            f"Total time: {total_time:.0f}s | "
            f"Avg throughput: {training_log['avg_throughput_img_sec']} img/s"
        )
        if time_to_target:
            log.info(f"Time to 81.0% top-1: {time_to_target}s")

    if distributed:
        cleanup_distributed()


if __name__ == "__main__":
    main()
