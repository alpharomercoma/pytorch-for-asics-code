"""Benchmark ResNet-50 and ViT-S/16 on TPU v6e-8 and predict 5-epoch training time.

Runs a fixed number of training steps with fake data to measure:
  - First-batch time: includes XLA graph compilation (JIT traces the graph)
  - Steady-state throughput: average over the next BENCH_STEPS steps
  - Extrapolated epoch time and 5-epoch total time

Because this uses fake data (torch.randn), results reflect pure TPU compute
and avoid any HF streaming variance. Real training will be slightly slower
due to data loading (roughly 5-15% overhead with MpDeviceLoader prefetch).

Usage:
    export HF_TOKEN=hf_...
    export PJRT_DEVICE=TPU
    python benchmarks/tpu/benchmark_tpu.py
    python benchmarks/tpu/benchmark_tpu.py --models resnet50  # single model
    python benchmarks/tpu/benchmark_tpu.py --batch-size 64    # smaller batch for ViT-B
"""

import argparse
import logging
import os
import sys
import time

import torch
import torch.nn as nn

import torch_xla
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr

_TRAINING_TPU = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../training/tpu")
sys.path.insert(0, _TRAINING_TPU)

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
    force=True,
)
log = logging.getLogger(__name__)

TRAIN_SIZE = 1_281_167   # ImageNet training images
VAL_SIZE = 50_000         # ImageNet validation images
NUM_CLASSES = 1000
BENCH_STEPS = 100         # Steps for steady-state timing
WARMUP_STEPS = 5          # Discard these after compilation batch


def parse_args():
    p = argparse.ArgumentParser(description="TPU v6e-8 training benchmark")
    p.add_argument("--models", type=str, default="resnet50,vit_s16",
                   help="Comma-separated list of models to benchmark")
    p.add_argument("--batch-size", type=int, default=128,
                   help="Per-chip batch size")
    p.add_argument("--epochs", type=int, default=5,
                   help="Number of epochs to predict timing for")
    return p.parse_args()


def make_model(name: str, num_classes: int = NUM_CLASSES):
    """Create model. Uses local resnet50 to avoid torchvision ABI issues."""
    if name == "resnet50":
        from resnet50_model import resnet50
        return resnet50(num_classes=num_classes)
    elif name in ("vit_s16", "vit_small"):
        import timm
        return timm.create_model(
            "vit_small_patch16_224",
            pretrained=False,
            num_classes=num_classes,
            drop_path_rate=0.1,
        )
    elif name in ("vit_b16", "vit_base"):
        import timm
        return timm.create_model(
            "vit_base_patch16_224",
            pretrained=False,
            num_classes=num_classes,
            drop_path_rate=0.1,
        )
    else:
        raise ValueError(f"Unknown model: {name}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def benchmark_one_model(model_name: str, batch_size: int, epochs: int, device):
    """Benchmark a single model on the current TPU chip.

    Returns a dict with timing stats.
    """
    world_size = xr.world_size()
    ordinal = xr.global_ordinal()
    effective_batch = batch_size * world_size

    if ordinal == 0:
        log.info(f"\n{'='*60}")
        log.info(f"Benchmarking: {model_name}")
        log.info(f"  Per-chip batch: {batch_size} | Effective: {effective_batch}")
        log.info(f"{'='*60}")

    # --- Model ---
    model = make_model(model_name).to(device)
    params = count_params(model)
    if ordinal == 0:
        log.info(f"  Parameters: {params:,}")

    # --- Optimizer (same as real training) ---
    if model_name == "resnet50":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4
        )
    else:
        # ViT uses AdamW
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=5e-4, weight_decay=0.05
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # --- Fake data (avoids streaming latency in benchmark) ---
    fake_images = torch.randn(batch_size, 3, 224, 224, device=device)
    fake_labels = torch.randint(0, NUM_CLASSES, (batch_size,), device=device)

    model.train()

    # -----------------------------------------------------------------------
    # Step 1: First forward+backward (includes XLA graph compilation)
    # -----------------------------------------------------------------------
    if ordinal == 0:
        log.info("  Running first step (includes XLA compilation)...")

    t_compile_start = time.time()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("xla", dtype=torch.bfloat16):
        out = model(fake_images)
        loss = criterion(out, fake_labels)
    loss.backward()
    xm.optimizer_step(optimizer)
    torch_xla.sync()  # Force execution + compilation
    t_compile_end = time.time()
    compile_time = t_compile_end - t_compile_start

    if ordinal == 0:
        log.info(f"  First step time (compilation): {compile_time:.1f}s")

    # -----------------------------------------------------------------------
    # Step 2: Warmup — sync every step so XLA doesn't queue up a huge graph
    # -----------------------------------------------------------------------
    for _ in range(WARMUP_STEPS):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("xla", dtype=torch.bfloat16):
            out = model(fake_images)
            loss = criterion(out, fake_labels)
        loss.backward()
        xm.optimizer_step(optimizer)
        torch_xla.sync()  # flush each step — prevents unbounded graph accumulation

    # -----------------------------------------------------------------------
    # Step 3: Steady-state timing — sync every step, log every 10
    # -----------------------------------------------------------------------
    if ordinal == 0:
        log.info(f"  Running {BENCH_STEPS} benchmark steps (logging every 10)...")

    step_times = []
    for step in range(BENCH_STEPS):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("xla", dtype=torch.bfloat16):
            out = model(fake_images)
            loss = criterion(out, fake_labels)
        loss.backward()
        xm.optimizer_step(optimizer)
        torch_xla.sync()  # block until this step is actually done
        step_times.append(time.time() - t0)

        if ordinal == 0 and (step + 1) % 10 == 0:
            recent_avg = sum(step_times[-10:]) / 10
            imgs_s = (batch_size * world_size) / recent_avg
            log.info(f"  Step {step+1:>3}/{BENCH_STEPS}: {recent_avg*1000:.1f}ms/step  {imgs_s:,.0f} img/s")
    # Drop the first few steps (can still include sub-graph compilations)
    stable_times = step_times[10:]
    time_per_step = sum(stable_times) / len(stable_times)
    throughput = effective_batch / time_per_step

    # -----------------------------------------------------------------------
    # Step 4: Extrapolate to epoch and N-epoch totals
    # -----------------------------------------------------------------------
    steps_per_epoch = TRAIN_SIZE // effective_batch
    val_steps_per_epoch = VAL_SIZE // effective_batch

    # Epoch time breakdown:
    #   train steps: steps_per_epoch × time_per_step
    #   validation:  ~same throughput, but val is small (adds ~5-10%)
    train_time_per_epoch = steps_per_epoch * time_per_step
    val_time_per_epoch = val_steps_per_epoch * time_per_step  # approximate
    epoch_overhead = 30.0  # seconds: checkpoint save, metric all-reduce, etc.
    epoch_time = train_time_per_epoch + val_time_per_epoch + epoch_overhead

    # First epoch is slower due to XLA compilation (the compile_time we measured
    # is for 1 step, but the graph is compiled on first encounter of each shape,
    # so effectively compilation overhead ≈ compile_time for entire first epoch
    # minus what steady-state would have been for those same steps)
    first_step_overhead = max(0, compile_time - time_per_step)
    # Estimate: compilation adds ~first_step_overhead to the first epoch
    # (conservative: XLA may compile multiple sub-graphs, add buffer)
    first_epoch_time = epoch_time + first_step_overhead

    # Validation on first epoch also compiles (separate graph)
    first_epoch_time += val_steps_per_epoch * time_per_step * 0.5  # val compile buffer

    # Total N epochs: first epoch is slower, rest are steady-state
    total_time = first_epoch_time + (epochs - 1) * epoch_time

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    if ordinal == 0:
        log.info(f"\n  --- {model_name} Results ---")
        log.info(f"  Compilation (first step):    {compile_time:.1f}s")
        log.info(f"  Steady-state step time:      {time_per_step*1000:.1f}ms/step")
        log.info(f"  Throughput:                  {throughput:,.0f} img/s")
        log.info(f"  Steps per epoch:             {steps_per_epoch:,}")
        log.info(f"  Train time per epoch:        {_fmt_time(train_time_per_epoch)}")
        log.info(f"  Val   time per epoch:        {_fmt_time(val_time_per_epoch)}")
        log.info(f"  Total time per epoch (est):  {_fmt_time(epoch_time)}")
        log.info(f"  First epoch (with compile):  {_fmt_time(first_epoch_time)}")
        log.info(f"  Total {epochs} epochs:           {_fmt_time(total_time)}")

    return {
        "model": model_name,
        "params": params,
        "batch_size_per_chip": batch_size,
        "effective_batch_size": effective_batch,
        "compile_time_s": round(compile_time, 1),
        "time_per_step_ms": round(time_per_step * 1000, 2),
        "throughput_img_s": round(throughput, 1),
        "steps_per_epoch": steps_per_epoch,
        "train_time_per_epoch_s": round(train_time_per_epoch, 1),
        "val_time_per_epoch_s": round(val_time_per_epoch, 1),
        "epoch_time_s": round(epoch_time, 1),
        "first_epoch_time_s": round(first_epoch_time, 1),
        f"total_{epochs}_epoch_time_s": round(total_time, 1),
    }


def _fmt_time(seconds: float) -> str:
    """Format seconds as Xm Ys or Xh Ym."""
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}m {s}s"
    else:
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        return f"{h}h {m}m"


def _benchmark_fn(index, args):
    """Per-chip benchmark function launched by torch_xla.launch()."""
    logging.basicConfig(
        format="[%(asctime)s] %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
        level=logging.INFO,
        force=True,
    )

    device = xm.xla_device()
    ordinal = xr.global_ordinal()
    world_size = xr.world_size()

    if ordinal == 0:
        log.info(f"TPU v6e-8 Benchmark")
        log.info(f"  Chips: {world_size} | Device: {device}")
        log.info(f"  Per-chip batch: {args.batch_size}")
        log.info(f"  Predicting {args.epochs}-epoch training times")

    model_names = [m.strip() for m in args.models.split(",")]
    results = []

    for model_name in model_names:
        xm.rendezvous(f"before_bench_{model_name}")
        result = benchmark_one_model(
            model_name, args.batch_size, args.epochs, device
        )
        results.append(result)
        xm.rendezvous(f"after_bench_{model_name}")

    # Final summary on rank 0
    if ordinal == 0:
        log.info(f"\n{'='*60}")
        log.info(f"TIMING SUMMARY — TPU v6e-8 ({world_size} chips)")
        log.info(f"{'='*60}")
        log.info(f"{'Model':<12} {'Params':>10} {'img/s':>10} {'Epoch':>12} "
                 f"{'1st Epoch':>12} {f'{args.epochs} Epochs':>12}")
        log.info(f"{'-'*60}")
        for r in results:
            log.info(
                f"{r['model']:<12} "
                f"{r['params']:>10,} "
                f"{r['throughput_img_s']:>10,.0f} "
                f"{_fmt_time(r['epoch_time_s']):>12} "
                f"{_fmt_time(r['first_epoch_time_s']):>12} "
                f"{_fmt_time(r[f'total_{args.epochs}_epoch_time_s']):>12}"
            )
        log.info(f"{'='*60}")
        log.info("")
        log.info("Notes:")
        log.info("  - '1st Epoch' includes XLA graph compilation (traced once, cached)")
        log.info("  - Subsequent epochs use the compiled graph (steady-state speed)")
        log.info("  - Real training adds ~5-15% overhead for HF data streaming")
        log.info("  - Val time included in each epoch estimate")
        log.info("  - Checkpoint save adds ~30s overhead per epoch (included above)")
        log.info("")
        log.info("Storage usage:")
        log.info("  - Training data:  0 GB  (streamed from HuggingFace)")
        log.info("  - Validation:     ~6.7 GB  (cached once)")
        log.info("  - Checkpoints:    ~100-350 MB per model")
        log.info("  - XLA cache:      ~500 MB per model")
        log.info("  - Total:          ~8 GB  (well within 90 GB limit)")


def main():
    args = parse_args()
    torch_xla.launch(_benchmark_fn, args=(args,))


if __name__ == "__main__":
    main()
