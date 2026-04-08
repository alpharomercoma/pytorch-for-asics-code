"""Run inference with Ministral 3B-Instruct on TPU v6e-8 using vLLM.

Uses the merged fine-tuned model if available, otherwise falls back to base model.
To use a fine-tuned model: run finetune_ministral.py, then merge_lora_ministral.py.

Note: vLLM loads this as Mistral3ForConditionalGeneration (multimodal wrapper).
The merge script saves the full multimodal model with fine-tuned text weights.
"""

import argparse
import os
import time
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--base-model", action="store_true", help="Use base model instead of fine-tuned")
args = parser.parse_args()

DPO_MERGED_DIR = "output/ministral-3b-dpo-merged"
SFT_MERGED_DIR = "output/ministral-3b-sft-merged"
BASE_DIR = "models/ministral/Ministral-3b-instruct"

if args.base_model:
    MODEL_DIR = BASE_DIR
elif os.path.exists(DPO_MERGED_DIR):
    MODEL_DIR = DPO_MERGED_DIR
elif os.path.exists(SFT_MERGED_DIR):
    MODEL_DIR = SFT_MERGED_DIR
else:
    MODEL_DIR = BASE_DIR
MAX_NEW_TOKENS = 16384
TENSOR_PARALLEL_SIZE = 8  # Ministral 3B has 8 KV heads, shards evenly across 8 chips

print("Loading model with vLLM (first run compiles XLA graphs, may take several minutes)...")
start = time.time()
llm = LLM(
    model=MODEL_DIR,
    tensor_parallel_size=TENSOR_PARALLEL_SIZE,
    max_model_len=128000,
    dtype="bfloat16",
)
print(f"Model loaded in {time.time() - start:.1f}s")

sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.9,
    top_k=50,
    max_tokens=MAX_NEW_TOKENS,
    stop_token_ids=[2],  # </s> (eos_token_id)
)


def generate(prompt):
    text = f"[INST]{prompt}[/INST]"
    start = time.time()
    outputs = llm.generate([text], sampling_params)
    elapsed = time.time() - start
    response = outputs[0].outputs[0].text
    num_tokens = len(outputs[0].outputs[0].token_ids)
    tok_per_sec = num_tokens / elapsed if elapsed > 0 else 0
    return response, num_tokens, elapsed, tok_per_sec


# ── Interactive Loop ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
if MODEL_DIR == BASE_DIR:
    model_label = "Base"
elif "dpo" in MODEL_DIR:
    model_label = "DPO Fine-tuned"
else:
    model_label = "SFT Fine-tuned"
print(f"Ministral 3B {model_label} — vLLM Inference on TPU v6e-8")
print("Type 'quit' to exit.")
print("=" * 60 + "\n")

while True:
    prompt = input(">>> ")
    if prompt.strip().lower() in ("quit", "exit", "q"):
        break
    if not prompt.strip():
        continue

    response, num_tokens, elapsed, tok_per_sec = generate(prompt)
    print(f"\n{response}\n")
    print(f"({num_tokens} tokens, {elapsed:.1f}s, {tok_per_sec:.1f} tok/s)\n")
