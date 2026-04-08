#!/usr/bin/env python3
"""Recover training_log.json from training_log.csv and checkpoint."""

import argparse
import csv
import json
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="./training_log.csv")
    parser.add_argument("--checkpoint", default="./training/imagenet_resnet/output_pytorch/latest_checkpoint.pt")
    parser.add_argument("--output", default="./training_log.json")
    args = parser.parse_args()

    # Load CSV history
    with open(args.csv) as f:
        reader = csv.DictReader(f)
        history = []
        for row in reader:
            history.append({
                "epoch": int(row["epoch"]),
                "train_loss": float(row["train_loss"]),
                "train_acc": float(row["train_acc"]),
                "val_loss": float(row["val_loss"]),
                "val_top1": float(row["val_top1"]),
                "val_top5": float(row["val_top5"]),
                "lr": float(row["lr"]),
                "epoch_time": float(row["epoch_time"]),
                "throughput_img_sec": float(row["throughput_img_sec"]),
                "peak_memory_mb": float(row["peak_memory_mb"]),
            })

    # Load checkpoint for args and best_val_acc
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {})
    best_val_acc = ckpt.get("best_val_acc", 0.0)

    # Compute stats
    total_time = sum(h["epoch_time"] for h in history)
    throughput_avg = sum(h["throughput_img_sec"] for h in history) / len(history) if history else 0
    best_epoch = max(history, key=lambda x: x["val_top1"]) if history else {}
    best_top5 = max((h["val_top5"] for h in history), default=0)

    # Time to 75.9%
    time_to_target = None
    cumulative = 0.0
    for h in history:
        cumulative += h["epoch_time"]
        if h["val_top1"] >= 75.9:
            time_to_target = round(cumulative, 1)
            break

    # Hardware info
    hardware_info = {"device": "recovered_from_csv"}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        cap = torch.cuda.get_device_capability(0)
        hardware_info = {
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(props.total_memory / 1024**3, 1),
            "cuda_version": torch.version.cuda or "N/A",
            "pytorch_version": torch.__version__,
            "compute_capability": f"{cap[0]}.{cap[1]}",
        }

    training_log = {
        "framework": "pytorch",
        "model": "resnet50",
        "dataset": "imagenet-1k",
        "args": ckpt_args,
        "hardware": hardware_info,
        "best_epoch": best_epoch.get("epoch", 0),
        "best_val_top1": best_val_acc,
        "best_val_top5": best_top5,
        "total_time_seconds": round(total_time, 1),
        "time_to_75.9_seconds": time_to_target,
        "avg_throughput_img_sec": round(throughput_avg, 1),
        "epochs": history,
    }

    with open(args.output, "w") as f:
        json.dump(training_log, f, indent=2)

    print(f"Recovered -> {args.output}")
    print(f"  {len(history)} epochs | Best top-1: {best_val_acc:.2f}% | Best top-5: {best_top5:.2f}%")
    if time_to_target:
        print(f"  Time to 75.9%: {time_to_target}s")


if __name__ == "__main__":
    main()
