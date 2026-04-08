"""Train ResNet-50 on ImageNet-1K using TPU v6e-8 with PyTorch/XLA.

Optimized for TPU v6e-8 (Trillium): 8 chips, 32GB HBM each, 918 TFLOPS BF16.
Uses data parallelism via torch_xla.launch() with lazy tensor execution.
Streams training data from HuggingFace to stay within 80GB disk budget.
Uploads checkpoints to Kaggle every epoch for spot-instance recovery.

Key design decisions:
- Lazy tensor mode (NOT torch.compile) for whole-graph optimization
- BF16 autocast for peak MXU utilization (no grad scaler needed)
- MpDeviceLoader for async host->device data prefetch
- XLA persistent compilation cache to survive preemption
- Per-epoch Kaggle upload of checkpoints + metrics + XLA cache
- HF-native file-level sharding (split_dataset_by_node) to avoid bandwidth waste
- Validation downloaded once by rank 0, barrier-synced, distributed across chips
- LR follows linear scaling rule: base_lr * (effective_batch / 256)

Usage:
    export HF_TOKEN=...
    export KAGGLE_USERNAME=... KAGGLE_KEY=... KAGGLE_UPLOAD=1
    export PJRT_DEVICE=TPU
    python train_resnet50_tpu.py --epochs 90 --batch-size 128

Resume from Kaggle after spot preemption:
    python train_resnet50_tpu.py --resume-from-kaggle

Compare with H100 GPU baseline (train_pytorch.py):
    H100 SXM: ~3-4h for 90 epochs, ~4000 img/s throughput
    TPU v6e-8: targeting similar or better throughput
"""

import argparse
import csv
import json
import logging
import os
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn

# XLA imports
import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.distributed.parallel_loader as pl
import torch_xla.runtime as xr

# Local imports
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from resnet50_model import resnet50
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
    p = argparse.ArgumentParser(description="Train ResNet-50 on ImageNet (TPU v6e-8)")

    # Training
    p.add_argument("--epochs", type=int, default=90)
    p.add_argument("--batch-size", type=int, default=128,
                   help="Per-chip batch size (effective = batch_size * 8 chips)")
    p.add_argument("--lr", type=float, default=0.1,
                   help="Base LR for batch size 256 (auto-scaled by linear rule)")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--label-smoothing", type=float, default=0.1)

    # Data
    p.add_argument("--num-workers", type=int, default=4,
                   help="DataLoader workers per rank (4 is optimal for streaming)")
    p.add_argument("--shuffle-buffer", type=int, default=5000)
    p.add_argument("--cache-dir", type=str, default="/tmp/hf_cache")

    # Output
    p.add_argument("--output-dir", type=str, default="./output_tpu_resnet50")
    p.add_argument("--log-interval", type=int, default=100)
    p.add_argument("--save-interval", type=int, default=1,
                   help="Epochs between Kaggle uploads (local save every epoch)")

    # Kaggle
    p.add_argument("--kaggle-slug", type=str, default="resnet50-tpu-v6e-ckpts")

    # Resume
    p.add_argument("--resume", type=str, default="",
                   help="Path to local checkpoint file")
    p.add_argument("--resume-from-kaggle", action="store_true",
                   help="Download latest checkpoint from Kaggle before resuming")

    # Misc
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, args,
                    world_size, ordinal):
    """Train one epoch on TPU with BF16 autocast.

    Accumulates loss/accuracy on-device to minimize host-device sync.
    Only syncs for logging at log_interval and once at epoch end.
    """
    model.train()
    num_batches = 0
    total_samples = 0

    # On-device accumulators to avoid per-batch sync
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
        xm.optimizer_step(optimizer)

        # Accumulate on-device (no sync)
        acc_loss += loss.detach()
        _, predicted = outputs.max(1)
        acc_correct += predicted.eq(targets).sum()
        acc_total += targets.size(0)
        num_batches += 1
        total_samples += targets.size(0)

        if ordinal == 0 and (batch_idx + 1) % args.log_interval == 0:
            # Sync only for logging
            cur_loss = loss.item()
            cur_correct = predicted.eq(targets).sum().item()
            print(f"[TRAIN]   Epoch {epoch+1} [{batch_idx+1}] "
                  f"Loss: {cur_loss:.4f} "
                  f"BatchAcc: {100.0 * cur_correct / targets.size(0):.1f}%",
                  flush=True)

    epoch_time = time.time() - epoch_start

    if num_batches == 0:
        return {"loss": 0, "acc": 0, "time": 0, "throughput": 0,
                "batches": 0, "samples": 0}

    # Single end-of-epoch sync to get epoch averages
    metrics = torch.cat([acc_loss, acc_correct.float(), acc_total.float()])
    reduced = xm.all_reduce(xm.REDUCE_SUM, metrics)
    torch_xla.sync()

    total_loss = reduced[0].item()
    total_correct = reduced[1].item()
    total_count = reduced[2].item()

    # Throughput: total samples across all chips / wall time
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

    # All-reduce across chips (single sync point)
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
    """Save checkpoint (xm.save ensures only ordinal 0 writes)."""
    state_dict = model.state_dict()
    xm.save({
        "epoch": epoch + 1,
        "model_state_dict": state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "args": vars(args),
    }, path)


def load_checkpoint(path, model, optimizer, scheduler, device):
    """Load checkpoint for resuming. All ranks load the same file."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    start_epoch = ckpt["epoch"]
    best_val_acc = ckpt["best_val_acc"]
    log.info(f"Resumed from epoch {start_epoch}, best_val_acc={best_val_acc:.2f}%")
    return start_epoch, best_val_acc


def download_kaggle_checkpoint(kaggle_slug, output_dir):
    """Download latest checkpoint from Kaggle for spot instance recovery."""
    import subprocess
    import shutil

    username = os.environ.get("KAGGLE_USERNAME", "")
    dataset_id = f"{username}/{kaggle_slug}"
    dl_dir = os.path.join(output_dir, "_kaggle_download")

    log.info(f"Attempting to download checkpoint from Kaggle: {dataset_id}")
    try:
        os.makedirs(dl_dir, exist_ok=True)
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_id,
             "-p", dl_dir, "--unzip"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            log.warning(f"Kaggle download failed: {result.stderr or result.stdout}")
            shutil.rmtree(dl_dir, ignore_errors=True)
            return None

        ckpt_path = os.path.join(dl_dir, "latest_checkpoint.pt")
        if os.path.isfile(ckpt_path):
            dest = os.path.join(output_dir, "latest_checkpoint.pt")
            shutil.move(ckpt_path, dest)
            log.info(f"Recovered checkpoint from Kaggle: {dest}")

            for fname in ("training_log.csv", "training_log.json"):
                src = os.path.join(dl_dir, fname)
                if os.path.isfile(src):
                    shutil.move(src, os.path.join(output_dir, fname))

            shutil.rmtree(dl_dir, ignore_errors=True)
            return dest

        log.warning("No latest_checkpoint.pt found in Kaggle dataset")
        shutil.rmtree(dl_dir, ignore_errors=True)
        return None

    except Exception as e:
        log.error(f"Kaggle checkpoint recovery failed: {e}")
        shutil.rmtree(dl_dir, ignore_errors=True)
        return None


def download_kaggle_xla_cache(kaggle_slug, output_dir):
    """Download XLA compilation cache from Kaggle to skip recompilation."""
    import subprocess
    import shutil

    username = os.environ.get("KAGGLE_USERNAME", "")
    cache_slug = f"{kaggle_slug}-xla-cache"
    dataset_id = f"{username}/{cache_slug}"
    cache_dir = os.environ.get("XLA_PERSISTENT_CACHE_PATH",
                               os.path.join(output_dir, "xla_cache"))

    log.info(f"Attempting to download XLA cache from Kaggle: {dataset_id}")
    try:
        dl_dir = os.path.join(output_dir, "_kaggle_xla_download")
        os.makedirs(dl_dir, exist_ok=True)
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", dataset_id,
             "-p", dl_dir, "--unzip"],
            capture_output=True, text=True, timeout=300,
        )
        if result.returncode != 0:
            log.warning("XLA cache download failed (may not exist yet)")
            shutil.rmtree(dl_dir, ignore_errors=True)
            return

        os.makedirs(cache_dir, exist_ok=True)
        for item in os.listdir(dl_dir):
            src = os.path.join(dl_dir, item)
            dst = os.path.join(cache_dir, item)
            if os.path.isdir(src):
                if os.path.exists(dst):
                    shutil.rmtree(dst)
                shutil.move(src, dst)
            else:
                shutil.move(src, dst)

        shutil.rmtree(dl_dir, ignore_errors=True)
        log.info(f"Recovered XLA cache to {cache_dir}")

    except Exception as e:
        log.warning(f"XLA cache recovery failed: {e}")


def _train_fn(index, args):
    """Per-chip training function launched by torch_xla.launch()."""
    # Re-configure logging in spawned child process (basicConfig doesn't
    # propagate across multiprocessing spawn boundaries)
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
        """Log on rank 0 only, with flush to ensure visibility in log files."""
        if ordinal == 0:
            print(f"[TRAIN] {msg}", flush=True)

    xlog(f"TPU v6e-8 training starting on {world_size} chips")
    xlog(f"Device: {device}")
    if ordinal == 0:
        os.makedirs(args.output_dir, exist_ok=True)

    set_seed(args.seed + ordinal)

    # --- Download val data on rank 0 only, then barrier ---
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

    # Wrap with MpDeviceLoader for async host->device prefetch
    train_loader = pl.MpDeviceLoader(train_loader, device)
    val_loader = pl.MpDeviceLoader(val_loader, device)

    effective_batch_size = args.batch_size * world_size
    xlog(f"Per-chip batch: {args.batch_size} | Effective batch: {effective_batch_size}")

    # --- Model ---
    model = resnet50(num_classes=NUM_CLASSES).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    xlog(f"ResNet-50 parameters: {param_count:,}")

    # --- Optimizer & Scheduler ---
    # Linear scaling rule: LR 0.1 is for batch 256, scale proportionally
    effective_lr = args.lr * (effective_batch_size / 256.0)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=effective_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0 / max(args.warmup_epochs, 1),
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

    xlog(f"Effective LR: {effective_lr:.4f} "
         f"(base {args.lr} * batch_scale {effective_batch_size/256:.1f}) | "
         f"BF16 autocast enabled")

    # --- Resume ---
    start_epoch = 0
    best_val_acc = 0.0
    resume_path = args.resume
    if resume_path and os.path.isfile(resume_path):
        start_epoch, best_val_acc = load_checkpoint(
            resume_path, model, optimizer, scheduler, device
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
    time_to_target = None

    for epoch in range(start_epoch, args.epochs):
        xlog(f"{'='*60}")
        xlog(f"Epoch {epoch+1}/{args.epochs}")
        xlog(f"{'='*60}")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            epoch, args, world_size, ordinal,
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, ordinal)

        lr = scheduler.get_last_lr()[0]
        scheduler.step()

        # Check MLPerf target
        if time_to_target is None and val_metrics["top1"] >= 75.9:
            time_to_target = round(time.time() - total_start, 1)
            xlog(f"  *** Reached 75.9% top-1 at epoch {epoch+1} "
                 f"({time_to_target}s) ***")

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

            # --- Checkpointing (every epoch for spot tolerance) ---
            save_checkpoint(
                model, optimizer, scheduler, epoch, best_val_acc, args,
                os.path.join(args.output_dir, "latest_checkpoint.pt"),
            )

            # Best model
            if val_metrics["top1"] > best_val_acc:
                best_val_acc = val_metrics["top1"]
                save_checkpoint(
                    model, optimizer, scheduler, epoch, best_val_acc, args,
                    os.path.join(args.output_dir, "best_model.pt"),
                )
                xlog(f"  -> New best model (val_top1={best_val_acc:.2f}%)")

            # Upload to Kaggle every save_interval epochs
            if uploader and uploader.enabled and (epoch + 1) % args.save_interval == 0:
                uploader.upload(
                    args.output_dir, step=epoch+1,
                    extra_files=[
                        os.path.join(args.output_dir, "training_log.csv"),
                    ],
                )
                uploader.upload_metrics(args.output_dir, step=epoch+1)
                if (epoch + 1) % 5 == 0:
                    uploader.upload_xla_cache(step=epoch+1)

    total_time = time.time() - total_start

    # --- Final summary ---
    if ordinal == 0:
        if csv_file:
            csv_file.close()

        training_log = {
            "framework": "pytorch_xla",
            "model": "resnet50",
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
            "effective_batch_size": effective_batch_size,
            "effective_lr": effective_lr,
            "best_epoch": max(history, key=lambda x: x["val_top1"])["epoch"] if history else 0,
            "best_val_top1": best_val_acc,
            "best_val_top5": max((h["val_top5"] for h in history), default=0),
            "total_time_seconds": round(total_time, 1),
            "time_to_75.9_seconds": time_to_target,
            "avg_throughput_img_sec": round(
                sum(h["throughput_img_sec"] for h in history) / len(history), 1
            ) if history else 0,
            "epochs": history,
        }
        json_path = os.path.join(args.output_dir, "training_log.json")
        with open(json_path, "w") as f:
            json.dump(training_log, f, indent=2)

        log.info(
            f"\nTraining complete. "
            f"Best val top-1: {best_val_acc:.2f}% | "
            f"Total time: {total_time:.0f}s | "
            f"Avg throughput: {training_log['avg_throughput_img_sec']} img/s"
        )
        if time_to_target:
            log.info(f"Time to 75.9% top-1: {time_to_target}s")

        # Final Kaggle upload
        if uploader and uploader.enabled:
            uploader.upload_final(args.output_dir)
            uploader.upload_metrics(args.output_dir, step="final")
            uploader.upload_xla_cache(step="final")
            log.info("Waiting for final Kaggle uploads...")
            uploader.wait()
            log.info("All uploads complete.")


def main():
    args = parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Set up XLA compilation cache BEFORE any torch_xla imports in workers
    xla_cache_dir = setup_xla_cache(args.output_dir)
    log.info(f"XLA cache: {xla_cache_dir}")

    # Auto-recover from Kaggle (runs in main process before launch)
    if args.resume_from_kaggle:
        download_kaggle_xla_cache(args.kaggle_slug, args.output_dir)
        if not args.resume:
            local_ckpt = os.path.join(args.output_dir, "latest_checkpoint.pt")
            if not os.path.isfile(local_ckpt):
                kaggle_ckpt = download_kaggle_checkpoint(
                    args.kaggle_slug, args.output_dir
                )
                if kaggle_ckpt:
                    args.resume = kaggle_ckpt
            else:
                args.resume = local_ckpt
                log.info(f"Local checkpoint found: {local_ckpt}")

    # Launch on all TPU chips
    torch_xla.launch(_train_fn, args=(args,))


if __name__ == "__main__":
    main()
