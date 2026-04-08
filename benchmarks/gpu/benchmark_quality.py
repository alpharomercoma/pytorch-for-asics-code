"""Quality benchmark using EleutherAI lm-evaluation-harness + tinyBenchmarks.

Runs industry-standard evaluation tasks (tinyMMLU, tinyHellaSwag, tinyArc,
tinyTruthfulQA, tinyWinogrande, tinyGSM8k) — ~600 examples total, designed
to approximate full benchmark scores within ~2% error in 5-10 minutes.

Also runs IFEval (instruction following) from the Open LLM Leaderboard v2
as a small but official benchmark (~541 examples, ~5 min).

Saves results to JSON + CSV in $DATA_ROOT/output/benchmarks/.

Prerequisites:
    pip install lm-eval[math,ifeval] lm-eval[tiny]

Usage:
    python benchmarks/gpu/benchmark_quality.py --model gemma3
    python benchmarks/gpu/benchmark_quality.py --model qwen3
    python benchmarks/gpu/benchmark_quality.py --model ministral
    python benchmarks/gpu/benchmark_quality.py --model all
    python benchmarks/gpu/benchmark_quality.py --model gemma3 --tasks tinyBenchmarks
    python benchmarks/gpu/benchmark_quality.py --model gemma3 --tasks leaderboard_ifeval
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")

MODEL_CONFIGS = {
    "gemma3": {
        "name": "Gemma 3 4B-IT",
        "params": "4B",
        "base_dir": "models/google/gemma-3-4b-it",
        "dpo_dir": "output/gemma3-4b-dpo-merged",
        "dpo_adapter_dir": "output/gemma3-4b-dpo",
    },
    "qwen3": {
        "name": "Qwen3 4B-Instruct",
        "params": "4B",
        "base_dir": "models/Qwen/Qwen3-4B-Instruct-2507",
        "dpo_dir": "output/qwen3-4b-dpo-merged",
        "dpo_adapter_dir": "output/qwen3-4b-dpo",
    },
    "ministral": {
        "name": "Ministral 3B-Instruct",
        "params": "3B",
        "base_dir": "models/ministral/Ministral-3b-instruct",
        "dpo_dir": "output/ministral-3b-dpo-merged",
        "dpo_adapter_dir": "output/ministral-3b-dpo",
    },
}

# Default task suite: tinyBenchmarks (~600 examples) + IFEval (~541 examples)
# Total ~1,100 examples, runs in ~10-15 minutes per model on RTX 5090
DEFAULT_TASKS = "tinyBenchmarks,leaderboard_ifeval"


def extract_ministral_text_model(src_dir: str, dst_dir: str) -> None:
    """Extract the text-only CausalLM from Ministral's multimodal wrapper.

    The DPO-merged Ministral model is saved as Mistral3ForConditionalGeneration
    (multimodal wrapper).  lm-eval's AutoModelForCausalLM cannot load that
    architecture.  This function loads the wrapper, extracts the inner
    Ministral3ForCausalLM (text model + lm_head), and saves it to *dst_dir*
    so that lm-eval can load it normally.
    """
    import torch
    from transformers import (
        AutoTokenizer,
        Ministral3ForCausalLM,
        Mistral3ForConditionalGeneration,
    )

    print(f"  Extracting text model from multimodal wrapper ...")
    print(f"    src: {src_dir}")
    print(f"    dst: {dst_dir}")

    wrapper = Mistral3ForConditionalGeneration.from_pretrained(
        src_dir, torch_dtype=torch.bfloat16, device_map="cpu",
    )

    text_config = wrapper.model.language_model.config
    text_config.architectures = ["Ministral3ForCausalLM"]
    causal_lm = Ministral3ForCausalLM(text_config)
    causal_lm.model = wrapper.model.language_model
    causal_lm.lm_head = wrapper.lm_head
    causal_lm.save_pretrained(dst_dir)

    tokenizer = AutoTokenizer.from_pretrained(src_dir)
    tokenizer.save_pretrained(dst_dir)

    del wrapper, causal_lm
    torch.cuda.empty_cache()
    print(f"  Text model saved ({sum(f.stat().st_size for f in __import__('pathlib').Path(dst_dir).rglob('*') if f.is_file()) / 1e9:.1f} GB)")


def resolve_model_path(model_key: str) -> tuple[str, str | None, str]:
    """Return (model_path, peft_path_or_None, variant_label).

    Prefers DPO-merged.  Falls back to base + DPO LoRA adapter (lm-eval
    supports PEFT natively via the ``peft=`` model arg).
    """
    cfg = MODEL_CONFIGS[model_key]
    dpo_merged = os.path.join(DATA_ROOT, cfg["dpo_dir"])
    dpo_adapter = os.path.join(DATA_ROOT, cfg["dpo_adapter_dir"])
    base_path = os.path.join(DATA_ROOT, cfg["base_dir"])

    if os.path.exists(dpo_merged):
        return dpo_merged, None, "DPO-merged"
    if os.path.exists(dpo_adapter):
        return base_path, dpo_adapter, "DPO-adapter"
    return base_path, None, "Base"


def run_lm_eval(model_key: str, tasks: str) -> dict:
    """Run lm-evaluation-harness and return parsed results."""
    cfg = MODEL_CONFIGS[model_key]
    model_path, peft_path, variant = resolve_model_path(model_key)

    out_dir = os.path.join(DATA_ROOT, "output", "benchmarks", "lm_eval_raw")
    os.makedirs(out_dir, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(out_dir, f"{model_key}_{timestamp}")

    # Ministral's DPO-merged model is saved as Mistral3ForConditionalGeneration
    # (multimodal wrapper) which AutoModelForCausalLM cannot load.  Extract the
    # inner text-only CausalLM to a temp directory for lm-eval.
    tmp_dir = None
    if model_key == "ministral" and peft_path is None:
        import json as _json
        cfg_path = os.path.join(model_path, "config.json")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                model_cfg = _json.load(f)
            if model_cfg.get("model_type") == "mistral3":
                tmp_dir = tempfile.mkdtemp(
                    prefix="ministral_text_", dir=os.path.join(DATA_ROOT, "output"),
                )
                extract_ministral_text_model(model_path, tmp_dir)
                model_path = tmp_dir

    print(f"\n{'=' * 60}")
    print(f"Running lm-eval: {cfg['name']} ({variant})")
    print(f"  Model : {model_path}")
    if peft_path:
        print(f"  PEFT  : {peft_path}")
    print(f"  Tasks : {tasks}")
    print(f"  Output: {output_path}")
    print(f"{'=' * 60}\n")

    model_args = f"pretrained={model_path},dtype=bfloat16,trust_remote_code=True"
    if peft_path:
        model_args += f",peft={peft_path}"

    cmd = [
        sys.executable, "-m", "lm_eval",
        "--model", "hf",
        "--model_args", model_args,
        "--tasks", tasks,
        "--batch_size", "auto",
        "--device", "cuda:0",
        "--output_path", output_path,
        "--log_samples",
        "--apply_chat_template",
    ]

    # Qwen3 has thinking mode on by default which makes generation ~5x slower
    # and is not a fair comparison.  Disable it via system instruction.
    if model_key == "qwen3":
        cmd += [
            "--system_instruction",
            "/no_think",
        ]

    start = time.time()
    try:
        result = subprocess.run(cmd, capture_output=False, text=True)
    finally:
        # Clean up extracted text model to reclaim disk space
        if tmp_dir and os.path.exists(tmp_dir):
            print(f"  Cleaning up temp model dir: {tmp_dir}")
            shutil.rmtree(tmp_dir)

    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"ERROR: lm-eval exited with code {result.returncode}")
        return {}

    # Parse the results JSON that lm-eval writes
    results_data = {}
    for root, dirs, files in os.walk(output_path):
        for fname in files:
            if fname == "results.json":
                with open(os.path.join(root, fname)) as f:
                    results_data = json.load(f)
                break

    # Build our summary
    summary = {
        "model": cfg["name"],
        "model_key": model_key,
        "model_path": model_path,
        "variant": variant,
        "params": cfg["params"],
        "tasks": tasks,
        "eval_time_seconds": round(elapsed, 1),
        "eval_time_minutes": round(elapsed / 60, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "lm_eval_output_dir": output_path,
        "scores": {},
    }

    # Extract scores from lm-eval results
    if "results" in results_data:
        for task_name, task_results in results_data["results"].items():
            task_scores = {}
            for metric, value in task_results.items():
                if metric.endswith(",none"):
                    clean_metric = metric.replace(",none", "")
                    if isinstance(value, (int, float)):
                        task_scores[clean_metric] = round(value, 4) if isinstance(value, float) else value
                elif isinstance(value, (int, float)) and not metric.startswith("alias"):
                    task_scores[metric] = round(value, 4) if isinstance(value, float) else value
            if task_scores:
                summary["scores"][task_name] = task_scores

    return summary


def save_results(model_key: str, summary: dict):
    """Save benchmark results to JSON and CSV."""
    out_dir = os.path.join(DATA_ROOT, "output", "benchmarks")
    os.makedirs(out_dir, exist_ok=True)

    # JSON
    json_path = os.path.join(out_dir, f"{model_key}_dpo_quality_benchmark.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    # CSV: flatten scores into rows
    csv_path = os.path.join(out_dir, f"{model_key}_dpo_quality_benchmark.csv")
    rows = []
    for task_name, metrics in summary.get("scores", {}).items():
        for metric_name, value in metrics.items():
            rows.append({
                "model": summary["model"],
                "variant": summary["variant"],
                "task": task_name,
                "metric": metric_name,
                "value": value,
            })

    if rows:
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["model", "variant", "task", "metric", "value"])
            writer.writeheader()
            writer.writerows(rows)

    print(f"\n  JSON -> {json_path}")
    print(f"  CSV  -> {csv_path}")

    # Print score summary
    print(f"\n{'=' * 60}")
    print(f"QUALITY SCORES: {summary['model']} ({summary['variant']})")
    print(f"{'=' * 60}")
    for task_name, metrics in summary.get("scores", {}).items():
        primary = next(
            (v for k, v in metrics.items() if k in ("acc_norm", "acc", "exact_match", "prompt_level_strict_acc")),
            None,
        )
        if primary is not None:
            print(f"  {task_name:30s} : {primary:.4f}")
        else:
            for k, v in metrics.items():
                print(f"  {task_name:30s} [{k}] : {v}")
    print(f"  {'Eval time':30s} : {summary['eval_time_minutes']:.1f} min")
    print()


def main():
    parser = argparse.ArgumentParser(description="LLM quality benchmark via lm-evaluation-harness")
    parser.add_argument(
        "--model", required=True,
        choices=["gemma3", "qwen3", "ministral", "all"],
        help="Which DPO model to benchmark (or 'all')",
    )
    parser.add_argument(
        "--tasks", default=DEFAULT_TASKS,
        help=f"Comma-separated lm-eval task names (default: {DEFAULT_TASKS})",
    )
    args = parser.parse_args()

    models = list(MODEL_CONFIGS.keys()) if args.model == "all" else [args.model]

    all_summaries = []
    for model_key in models:
        summary = run_lm_eval(model_key, args.tasks)
        if summary:
            save_results(model_key, summary)
            all_summaries.append(summary)

    if len(all_summaries) > 1:
        out_dir = os.path.join(DATA_ROOT, "output", "benchmarks")
        combined_path = os.path.join(out_dir, "all_models_quality_summary.json")
        with open(combined_path, "w") as f:
            json.dump(all_summaries, f, indent=2)
        print(f"Combined summary -> {combined_path}")

        # Comparison CSV
        comp_path = os.path.join(out_dir, "all_models_quality_comparison.csv")
        rows = []
        for s in all_summaries:
            row = {"model": s["model"], "variant": s["variant"]}
            for task, metrics in s.get("scores", {}).items():
                primary = next(
                    (v for k, v in metrics.items() if k in ("acc_norm", "acc", "exact_match", "prompt_level_strict_acc")),
                    None,
                )
                if primary is not None:
                    row[task] = primary
            rows.append(row)
        if rows:
            all_tasks = sorted({k for r in rows for k in r if k not in ("model", "variant")})
            with open(comp_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=["model", "variant"] + all_tasks)
                writer.writeheader()
                writer.writerows(rows)
            print(f"Comparison CSV   -> {comp_path}")


if __name__ == "__main__":
    main()
