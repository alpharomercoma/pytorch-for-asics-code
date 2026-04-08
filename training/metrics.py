"""Shared training metrics callback for GPU fine-tuning scripts."""

import csv
import json
import os
import time

import torch
from transformers import TrainerCallback


class MetricsLogger(TrainerCallback):
    """Log training metrics to JSON and CSV for post-hoc analysis."""

    def __init__(self, output_dir, model_name, stage="sft"):
        self.output_dir = output_dir
        self.model_name = model_name
        self.stage = stage
        self.log_history = []
        self.start_time = None

    def on_train_begin(self, args, state, control, **kwargs):
        self.start_time = time.time()
        torch.cuda.reset_peak_memory_stats()

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            entry = {
                "step": state.global_step,
                **{k: round(v, 6) if isinstance(v, float) else v
                   for k, v in logs.items()},
            }
            self.log_history.append(entry)

    def on_train_end(self, args, state, control, **kwargs):
        total_time = time.time() - self.start_time
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
        eff_batch = (args.per_device_train_batch_size
                     * args.gradient_accumulation_steps
                     * max(torch.cuda.device_count(), 1))
        summary = {
            "model": self.model_name,
            "stage": self.stage,
            "framework": "pytorch",
            "hardware": {
                "gpu": torch.cuda.get_device_name(0),
                "gpu_count": torch.cuda.device_count(),
                "gpu_memory_gb": round(
                    torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
                "peak_memory_gb": round(peak_mem, 2),
                "cuda_version": torch.version.cuda,
            },
            "config": {
                "per_device_train_batch_size": args.per_device_train_batch_size,
                "gradient_accumulation_steps": args.gradient_accumulation_steps,
                "effective_batch_size": eff_batch,
                "learning_rate": args.learning_rate,
                "num_train_epochs": args.num_train_epochs,
                "max_length": getattr(args, "max_length", None),
                "beta": getattr(args, "beta", None),
                "bf16": args.bf16,
                "tf32": args.tf32,
                "optimizer": args.optim,
            },
            "results": {
                "total_steps": state.global_step,
                "total_time_seconds": round(total_time, 1),
                "samples_per_second": round(
                    state.global_step * eff_batch / total_time, 2
                ) if total_time > 0 else 0,
            },
            "log_history": self.log_history,
        }
        os.makedirs(self.output_dir, exist_ok=True)
        with open(os.path.join(self.output_dir, "training_log.json"), "w") as f:
            json.dump(summary, f, indent=2)
        if self.log_history:
            keys = list(dict.fromkeys(
                k for entry in self.log_history for k in entry))
            with open(os.path.join(self.output_dir, "training_log.csv"),
                      "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                writer.writeheader()
                writer.writerows(self.log_history)
        print(f"\nTraining complete in {total_time:.0f}s | "
              f"Peak GPU memory: {peak_mem:.1f} GB")
        print(f"Logs saved to {self.output_dir}/training_log.json")
