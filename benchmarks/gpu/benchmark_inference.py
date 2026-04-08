"""Inference performance benchmark for DPO-merged LLMs.

Measures TTFT, output tokens/sec, E2E latency, peak VRAM, and prompt
throughput across varying prompt lengths.  Uses proper CUDA event timing
with warmup passes for accurate GPU measurements.

Saves results to JSON + CSV in $DATA_ROOT/output/benchmarks/.

Usage:
    python benchmarks/gpu/benchmark_inference.py --model gemma3
    python benchmarks/gpu/benchmark_inference.py --model qwen3
    python benchmarks/gpu/benchmark_inference.py --model ministral
    python benchmarks/gpu/benchmark_inference.py --model all
"""

import argparse
import csv
import json
import os
import statistics
import time
from datetime import datetime, timezone

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ── Prompt suite: 15 prompts across 3 complexity tiers ─────────────────────
PROMPTS = {
    "short": [
        "What is the capital of France?",
        "Explain what a CPU does in one sentence.",
        "Translate 'hello world' to Spanish.",
        "What is 17 * 23?",
        "Name three primary colors.",
    ],
    "medium": [
        "Explain the difference between supervised and unsupervised learning in machine learning.",
        "Write a Python function that checks whether a string is a palindrome. Include a docstring.",
        "Summarize the causes and consequences of the French Revolution in a short paragraph.",
        "What are the key differences between TCP and UDP protocols? When would you use each?",
        "Describe how a transformer neural network processes a sentence step by step.",
    ],
    "long": [
        (
            "You are a senior software engineer. Design a REST API for a library management "
            "system that supports books, authors, members, and borrowing records. Include "
            "endpoint definitions, HTTP methods, request/response schemas, authentication "
            "strategy, pagination approach, and error handling conventions."
        ),
        (
            "Write a detailed technical comparison of Python, Rust, and Go for building "
            "high-performance web services. Cover memory management, concurrency models, "
            "ecosystem maturity, developer productivity, and deployment considerations. "
            "Include concrete examples where possible."
        ),
        (
            "Explain the complete lifecycle of training a large language model from scratch: "
            "data collection and cleaning, tokenizer training, pre-training objectives, "
            "hardware requirements, distributed training strategies, evaluation metrics, "
            "fine-tuning approaches (SFT, RLHF, DPO), and deployment considerations."
        ),
        (
            "You are a data architect. Design a real-time analytics pipeline that ingests "
            "clickstream events at 100K events/second, enriches them with user profile data, "
            "computes session-level aggregates, and serves dashboards with sub-second latency. "
            "Describe the architecture, technology choices, data models, failure handling, "
            "and scaling strategy."
        ),
        (
            "Write a comprehensive guide to Git branching strategies for a team of 20 "
            "developers working on a SaaS product with weekly releases. Compare Git Flow, "
            "GitHub Flow, and trunk-based development. Recommend a strategy and explain "
            "your CI/CD pipeline integration, hotfix procedures, and release management."
        ),
    ],
}

# ── Model configurations ───────────────────────────────────────────────────
MODEL_CONFIGS = {
    "gemma3": {
        "name": "Gemma 3 4B-IT",
        "params": "4B",
        "base_dir": "models/google/gemma-3-4b-it",
        "dpo_dir": "output/gemma3-4b-dpo-merged",
        "dpo_adapter_dir": "output/gemma3-4b-dpo",
        "chat_template": "<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
        "eos_token_ids": [1, 106],
        "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
    },
    "qwen3": {
        "name": "Qwen3 4B-Instruct",
        "params": "4B",
        "base_dir": "models/Qwen/Qwen3-4B-Instruct-2507",
        "dpo_dir": "output/qwen3-4b-dpo-merged",
        "dpo_adapter_dir": "output/qwen3-4b-dpo",
        "chat_template": "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        "eos_token_ids": [151645, 151643],
        "sampling": {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    },
    "ministral": {
        "name": "Ministral 3B-Instruct",
        "params": "3B",
        "base_dir": "models/ministral/Ministral-3b-instruct",
        "dpo_dir": "output/ministral-3b-dpo-merged",
        "dpo_adapter_dir": "output/ministral-3b-dpo",
        "chat_template": "[INST]{prompt}[/INST]",
        "eos_token_ids": [2],
        "sampling": {"temperature": 0.7, "top_p": 0.9, "top_k": 50},
    },
}

MAX_NEW_TOKENS = 512  # Cap output for consistent benchmarking
WARMUP_RUNS = 3


def load_model(model_key: str, data_root: str):
    """Load tokenizer and model, preferring DPO-merged > base+adapter > base."""
    cfg = MODEL_CONFIGS[model_key]
    dpo_merged = os.path.join(data_root, cfg["dpo_dir"])
    dpo_adapter = os.path.join(data_root, cfg["dpo_adapter_dir"])
    base_path = os.path.join(data_root, cfg["base_dir"])

    use_adapter = False
    if os.path.exists(dpo_merged):
        model_path, label = dpo_merged, "DPO-merged"
    elif os.path.exists(dpo_adapter):
        model_path, label = base_path, "DPO-adapter"
        use_adapter = True
    else:
        model_path, label = base_path, "Base"

    print(f"Loading {cfg['name']} ({label}) from {model_path} ...")
    if use_adapter:
        print(f"  + LoRA adapter: {dpo_adapter}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Handle Ministral's multimodal wrapper architecture
    config = AutoConfig.from_pretrained(model_path)
    if config.model_type == "mistral3":
        from transformers import Mistral3ForConditionalGeneration
        model = Mistral3ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto",
        )

    if use_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, dpo_adapter)
        model = model.merge_and_unload()
        print("  LoRA adapter merged into base model.")

    model.eval()
    return tokenizer, model, model_path, label


def measure_generation(tokenizer, model, text, eos_ids, sampling):
    """Run a single generation and return detailed timing metrics."""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    # CUDA events for accurate GPU timing
    start_event = torch.cuda.Event(enable_timing=True)
    first_token_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_event.record()

    with torch.no_grad():
        # Prefill: process prompt and get first token
        outputs = model(**inputs, use_cache=True)
        first_token_event.record()

        # Decode: generate remaining tokens autoregressively
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            eos_token_id=eos_ids,
            **sampling,
        )

    end_event.record()
    torch.cuda.synchronize()

    new_ids = output_ids[0][input_len:]
    output_len = len(new_ids)
    response = tokenizer.decode(new_ids, skip_special_tokens=True)

    ttft_ms = start_event.elapsed_time(first_token_event)
    total_ms = start_event.elapsed_time(end_event)
    decode_ms = total_ms - ttft_ms
    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)

    output_tps = output_len / (total_ms / 1000) if total_ms > 0 else 0
    decode_tps = output_len / (decode_ms / 1000) if decode_ms > 0 else 0

    return {
        "input_tokens": input_len,
        "output_tokens": output_len,
        "ttft_ms": round(ttft_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(total_ms, 2),
        "output_tps": round(output_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "response": response,
    }


def run_benchmark(model_key: str, data_root: str):
    """Run full benchmark for one model."""
    cfg = MODEL_CONFIGS[model_key]
    tokenizer, model, model_path, label = load_model(model_key, data_root)

    # ── Warmup ──────────────────────────────────────────────────────────
    print(f"Running {WARMUP_RUNS} warmup passes ...")
    warmup_text = cfg["chat_template"].format(prompt="Hello, how are you?")
    for _ in range(WARMUP_RUNS):
        inputs = tokenizer(warmup_text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            model.generate(
                **inputs, max_new_tokens=32, do_sample=True,
                eos_token_id=cfg["eos_token_ids"], **cfg["sampling"],
            )
    torch.cuda.synchronize()
    print("Warmup done.\n")

    # ── Benchmark prompts ───────────────────────────────────────────────
    results = []
    all_prompts = []
    for tier, prompts in PROMPTS.items():
        for prompt in prompts:
            all_prompts.append((tier, prompt))

    for idx, (tier, prompt) in enumerate(all_prompts, 1):
        text = cfg["chat_template"].format(prompt=prompt)
        print(f"[{idx}/{len(all_prompts)}] {tier}: {prompt[:60]}...")

        metrics = measure_generation(
            tokenizer, model, text, cfg["eos_token_ids"], cfg["sampling"],
        )
        metrics["tier"] = tier
        metrics["prompt"] = prompt
        metrics["prompt_index"] = idx
        results.append(metrics)

        print(
            f"  -> {metrics['output_tokens']} tokens, "
            f"TTFT={metrics['ttft_ms']:.0f}ms, "
            f"{metrics['output_tps']:.1f} tok/s, "
            f"total={metrics['total_ms']:.0f}ms, "
            f"VRAM={metrics['peak_vram_gb']:.2f}GB"
        )

    # ── Aggregate statistics ────────────────────────────────────────────
    def percentile(data, p):
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * (p / 100)
        f, c = int(k), int(k) + 1
        if c >= len(sorted_data):
            return sorted_data[f]
        return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])

    tps_values = [r["output_tps"] for r in results]
    ttft_values = [r["ttft_ms"] for r in results]
    latency_values = [r["total_ms"] for r in results]
    vram_values = [r["peak_vram_gb"] for r in results]

    summary = {
        "model": cfg["name"],
        "model_key": model_key,
        "model_path": model_path,
        "variant": label,
        "params": cfg["params"],
        "max_new_tokens": MAX_NEW_TOKENS,
        "num_prompts": len(results),
        "warmup_runs": WARMUP_RUNS,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1),
            "cuda_version": torch.version.cuda,
            "pytorch_version": torch.__version__,
            "dtype": "bfloat16",
        },
        "output_tps": {
            "mean": round(statistics.mean(tps_values), 2),
            "std": round(statistics.stdev(tps_values), 2) if len(tps_values) > 1 else 0,
            "p50": round(percentile(tps_values, 50), 2),
            "p90": round(percentile(tps_values, 90), 2),
            "p99": round(percentile(tps_values, 99), 2),
            "min": round(min(tps_values), 2),
            "max": round(max(tps_values), 2),
        },
        "ttft_ms": {
            "mean": round(statistics.mean(ttft_values), 2),
            "std": round(statistics.stdev(ttft_values), 2) if len(ttft_values) > 1 else 0,
            "p50": round(percentile(ttft_values, 50), 2),
            "p90": round(percentile(ttft_values, 90), 2),
            "p99": round(percentile(ttft_values, 99), 2),
        },
        "total_latency_ms": {
            "mean": round(statistics.mean(latency_values), 2),
            "std": round(statistics.stdev(latency_values), 2) if len(latency_values) > 1 else 0,
            "p50": round(percentile(latency_values, 50), 2),
            "p90": round(percentile(latency_values, 90), 2),
            "p99": round(percentile(latency_values, 99), 2),
        },
        "peak_vram_gb": round(max(vram_values), 3),
        "per_tier": {},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    # Per-tier breakdown
    for tier in PROMPTS:
        tier_results = [r for r in results if r["tier"] == tier]
        tier_tps = [r["output_tps"] for r in tier_results]
        tier_ttft = [r["ttft_ms"] for r in tier_results]
        summary["per_tier"][tier] = {
            "num_prompts": len(tier_results),
            "avg_input_tokens": round(statistics.mean(r["input_tokens"] for r in tier_results), 1),
            "avg_output_tokens": round(statistics.mean(r["output_tokens"] for r in tier_results), 1),
            "avg_tps": round(statistics.mean(tier_tps), 2),
            "avg_ttft_ms": round(statistics.mean(tier_ttft), 2),
        }

    # ── Save results ────────────────────────────────────────────────────
    out_dir = os.path.join(data_root, "output", "benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    # JSON: full results + summary
    json_path = os.path.join(out_dir, f"{model_key}_dpo_inference_benchmark.json")
    with open(json_path, "w") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    # CSV: per-prompt results
    csv_path = os.path.join(out_dir, f"{model_key}_dpo_inference_benchmark.csv")
    csv_fields = [
        "prompt_index", "tier", "prompt", "input_tokens", "output_tokens",
        "ttft_ms", "decode_ms", "total_ms", "output_tps", "decode_tps",
        "peak_vram_gb", "response",
    ]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in csv_fields})

    print(f"\n{'=' * 60}")
    print(f"BENCHMARK COMPLETE: {cfg['name']} ({label})")
    print(f"{'=' * 60}")
    print(f"  Output tokens/sec : {summary['output_tps']['mean']:.1f} avg "
          f"(p50={summary['output_tps']['p50']:.1f}, p90={summary['output_tps']['p90']:.1f})")
    print(f"  TTFT              : {summary['ttft_ms']['mean']:.0f}ms avg "
          f"(p50={summary['ttft_ms']['p50']:.0f}ms, p90={summary['ttft_ms']['p90']:.0f}ms)")
    print(f"  Total latency     : {summary['total_latency_ms']['mean']:.0f}ms avg")
    print(f"  Peak VRAM         : {summary['peak_vram_gb']:.2f} GB")
    print(f"  JSON  -> {json_path}")
    print(f"  CSV   -> {csv_path}")
    print()

    # Free GPU memory
    del model, tokenizer
    torch.cuda.empty_cache()

    return summary


def main():
    parser = argparse.ArgumentParser(description="LLM inference performance benchmark")
    parser.add_argument(
        "--model", required=True,
        choices=["gemma3", "qwen3", "ministral", "all"],
        help="Which DPO model to benchmark (or 'all')",
    )
    args = parser.parse_args()

    data_root = os.environ.get("DATA_ROOT", "/workspace")
    models = list(MODEL_CONFIGS.keys()) if args.model == "all" else [args.model]

    all_summaries = []
    for model_key in models:
        summary = run_benchmark(model_key, data_root)
        all_summaries.append(summary)

    if len(all_summaries) > 1:
        out_dir = os.path.join(data_root, "output", "benchmarks")
        combined_path = os.path.join(out_dir, "all_models_inference_summary.json")
        with open(combined_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"Combined summary -> {combined_path}")


if __name__ == "__main__":
    main()
