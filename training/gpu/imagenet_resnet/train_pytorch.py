
"""Train ResNet-50 on ImageNet-1K with AMP, torch.compile, and channels_last.

Industry-standard benchmark for comparing GPU, TPU, and Trainium throughput.
Optimized for H100 SXM: TF32, NHWC memory format, Inductor max-autotune.
Logs comprehensive metrics: JSON summary, per-epoch CSV, and TensorBoard.

Usage (1x H100 SXM, ~3-4h):
    python train_pytorch.py --epochs 90 --batch-size 256 --num-workers 16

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

from data import get_dataloaders
from model import resnet50_imagenet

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
    p = argparse.ArgumentParser(description="Train ResNet-50 on ImageNet-1K (PyTorch DDP)")

    # Training hyperparameters
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512,
                   help="Per-GPU batch size (effective = batch_size * num_gpus)")
    p.add_argument("--lr", type=float, default=0.05,
                   help="Base LR (auto-scaled by world_size; 0.05×8=0.4 effective for 8×H100 5-epoch run)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--label-smoothing", type=float, default=0.1)

    # Data
    p.add_argument("--data-dir", type=str, default="/home/alpha/pytorch-for-asics-train/imagenet")
    p.add_argument("--num-workers", type=int, default=16)

    # Output & logging
    p.add_argument("--output-dir", type=str, default="/home/alpha/pytorch-for-asics-train/output/resnet50-imagenet")
    p.add_argument("--log-interval", type=int, default=100,
                   help="Batches between progress prints")
    p.add_argument("--save-interval", type=int, default=10,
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
    p.add_argument("--sync-bn", action="store_true", default=True,
                   help="Convert BatchNorm to SyncBatchNorm for DDP")
    p.add_argument("--no-sync-bn", action="store_true",
                   help="Disable SyncBatchNorm")

    args = p.parse_args()
    if args.no_amp:
        args.amp = False
    if args.no_sync_bn:
        args.sync_bn = False
    return args


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------
def setup_distributed():
    """Initialize DDP from torchrun env vars. Returns local_rank."""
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
    # Use benchmark mode for ImageNet throughput (not deterministic)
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
# Training
# ---------------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch, args):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    torch.cuda.synchronize()
    epoch_start = time.time()

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs = inputs.to(device, memory_format=torch.channels_last, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=args.amp):
            outputs = model(inputs)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        if is_main_process() and (batch_idx + 1) % args.log_interval == 0:
            batch_acc = 100.0 * correct / total
            avg_loss = running_loss / (batch_idx + 1)
            log.info(
                f"  Epoch {epoch+1} [{batch_idx+1}/{len(loader)}] "
                f"Loss: {avg_loss:.4f} Acc: {batch_acc:.2f}%"
            )

    torch.cuda.synchronize()
    epoch_time = time.time() - epoch_start

    # Aggregate across GPUs
    if is_distributed():
        metrics = torch.tensor([running_loss, float(correct), float(total)],
                               device=device)
        dist.all_reduce(metrics, op=dist.ReduceOp.SUM)
        running_loss = metrics[0].item()
        correct = metrics[1].item()
        total = metrics[2].item()
        num_batches = len(loader) * get_world_size()
    else:
        num_batches = len(loader)

    peak_mem = torch.cuda.max_memory_allocated(device) / 1024**2  # MB
    torch.cuda.reset_peak_memory_stats(device)

    return {
        "loss": running_loss / num_batches,
        "acc": 100.0 * correct / total,
        "time": round(epoch_time, 2),
        "throughput": round(total / epoch_time, 1),
        "peak_memory_mb": round(peak_mem, 1),
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@torch.no_grad()
def validate(model, loader, criterion, device, args):
    model.eval()
    running_loss = 0.0
    correct = 0
    correct_top5 = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device, memory_format=torch.channels_last, non_blocking=True)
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
    # Move optimizer state to correct device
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
    model = resnet50_imagenet()
    if distributed and args.sync_bn:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.to(device, memory_format=torch.channels_last)  # NHWC for tensor cores
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])

    param_count = sum(p.numel() for p in model.parameters())
    if is_main_process():
        log.info(f"Model parameters: {param_count:,}")

    # torch.compile disabled: requires Python dev headers (Python.h) for Triton
    # H100 with AMP + channels_last achieves strong throughput without it

    # --- Optimizer, scheduler, loss ---
    effective_lr = args.lr * world_size
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=effective_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.01,   # always start at 1% of target LR
        total_iters=args.warmup_epochs,
    )
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs - args.warmup_epochs,
    )
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[args.warmup_epochs],
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)

    if is_main_process():
        log.info(f"Effective LR: {effective_lr} | AMP: {args.amp} | "
                 f"SyncBN: {args.sync_bn and distributed}")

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
        # TensorBoard
        if HAS_TENSORBOARD:
            tb_dir = os.path.join(args.output_dir, "runs",
                                  datetime.now().strftime("%Y%m%d_%H%M%S"))
            tb_writer = SummaryWriter(log_dir=tb_dir)
            log.info(f"TensorBoard: {tb_dir}")

        # CSV
        csv_path = os.path.join(args.output_dir, "training_log.csv")
        csv_file = open(csv_path, "w", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=[
            "epoch", "train_loss", "train_acc", "val_loss", "val_top1", "val_top5",
            "lr", "epoch_time", "throughput_img_sec", "peak_memory_mb",
        ])
        csv_writer.writeheader()

    # --- Training loop ---
    history = []
    total_start = time.time()
    time_to_target = None  # MLPerf 75.9% target
    throughput_sum = 0.0

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch, args
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, args)

        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        throughput_sum += train_metrics["throughput"]

        # Check MLPerf target
        if time_to_target is None and val_metrics["top1"] >= 75.9:
            time_to_target = round(time.time() - total_start, 1)
            if is_main_process():
                log.info(f"  *** Reached 75.9% top-1 at epoch {epoch+1} "
                         f"({time_to_target}s) ***")

        if is_main_process():
            log.info(
                f"Epoch {epoch+1}/{args.epochs} | "
                f"Train Loss: {train_metrics['loss']:.4f} Acc: {train_metrics['acc']:.2f}% | "
                f"Val Loss: {val_metrics['loss']:.4f} Top1: {val_metrics['top1']:.2f}% "
                f"Top5: {val_metrics['top5']:.2f}% | "
                f"LR: {lr:.6f} | Time: {train_metrics['time']}s | "
                f"Throughput: {train_metrics['throughput']} img/s | "
                f"Mem: {train_metrics['peak_memory_mb']:.0f}MB"
            )

            # Per-epoch record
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
                tb_writer.add_scalar("Accuracy/train_top1", train_metrics["acc"], epoch + 1)
                tb_writer.add_scalar("Accuracy/val_top1", val_metrics["top1"], epoch + 1)
                tb_writer.add_scalar("Accuracy/val_top5", val_metrics["top5"], epoch + 1)
                tb_writer.add_scalar("LR", lr, epoch + 1)
                tb_writer.add_scalar("Throughput/img_per_sec", train_metrics["throughput"], epoch + 1)
                tb_writer.add_scalar("Memory/peak_MB", train_metrics["peak_memory_mb"], epoch + 1)
                tb_writer.flush()

            # --- Checkpointing ---
            # Latest (for resume)
            save_checkpoint(
                model, optimizer, scheduler, scaler, epoch, best_val_acc, args,
                os.path.join(args.output_dir, "latest_checkpoint.pt"),
            )

            # Best model
            if val_metrics["top1"] > best_val_acc:
                best_val_acc = val_metrics["top1"]
                save_checkpoint(
                    model, optimizer, scheduler, scaler, epoch, best_val_acc, args,
                    os.path.join(args.output_dir, "best_model.pt"),
                )
                log.info(f"  -> New best model (val_top1={best_val_acc:.2f}%)")

            # Periodic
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
            "model": "resnet50",
            "dataset": "imagenet-1k",
            "args": vars(args),
            "hardware": hardware_info,
            "model_params": param_count,
            "effective_batch_size": effective_batch_size,
            "effective_lr": effective_lr,
            "best_epoch": max(history, key=lambda x: x["val_top1"])["epoch"] if history else 0,
            "best_val_top1": best_val_acc,
            "best_val_top5": max((h["val_top5"] for h in history), default=0),
            "total_time_seconds": round(total_time, 1),
            "time_to_75.9_seconds": time_to_target,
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
            log.info(f"Time to 75.9% top-1: {time_to_target}s")

    # --- Cleanup ---
    if distributed:
        cleanup_distributed()


if __name__ == "__main__":
    main()
