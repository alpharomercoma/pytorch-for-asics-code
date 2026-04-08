"""Run inference with Gemma 3 4B-IT on TPU v6e-8 using vLLM.

Uses the merged fine-tuned model if available, otherwise falls back to base model.
To use a fine-tuned model: run finetune_gemma3.py, then merge_lora.py.
"""

import argparse
import os
import time
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--base-model", action="store_true", help="Use base model instead of fine-tuned")
args = parser.parse_args()

MERGED_DIR = "output/gemma3-4b-merged"
BASE_DIR = "models/google/gemma-3-4b-it"

if args.base_model:
    MODEL_DIR = BASE_DIR
else:
    MODEL_DIR = MERGED_DIR if os.path.exists(MERGED_DIR) else BASE_DIR
MAX_NEW_TOKENS = 16384
TENSOR_PARALLEL_SIZE = 4  # Gemma 3 4B has 4 KV heads, can't shard across 8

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
    temperature=1.0,
    top_p=0.95,
    top_k=64,
    max_tokens=MAX_NEW_TOKENS,
    stop_token_ids=[1, 106],  # <eos> and <end_of_turn>
)


def generate(prompt):
    text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    start = time.time()
    outputs = llm.generate([text], sampling_params)
    elapsed = time.time() - start
    response = outputs[0].outputs[0].text
    num_tokens = len(outputs[0].outputs[0].token_ids)
    tok_per_sec = num_tokens / elapsed if elapsed > 0 else 0
    return response, num_tokens, elapsed, tok_per_sec


# ── Interactive Loop ───────────────────────────────────────────────────────
print("\n" + "=" * 60)
model_label = "Base" if args.base_model or MODEL_DIR == BASE_DIR else "Fine-tuned"
print(f"Gemma 3 4B {model_label} — vLLM Inference on TPU v6e-8")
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
