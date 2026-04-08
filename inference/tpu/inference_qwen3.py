"""Run inference with Qwen3 4B-Instruct on TPU v6e-8 using vLLM.

Uses the merged fine-tuned model if available, otherwise falls back to base model.
To use a fine-tuned model: run finetune_qwen3.py, then merge_lora_qwen3.py.
"""

import argparse
import os
import time
from vllm import LLM, SamplingParams

parser = argparse.ArgumentParser()
parser.add_argument("--base-model", action="store_true", help="Use base model instead of fine-tuned")
args = parser.parse_args()

MERGED_DIR = "output/qwen3-4b-merged"
BASE_DIR = "models/Qwen/Qwen3-4B-Instruct-2507"

if args.base_model:
    MODEL_DIR = BASE_DIR
else:
    MODEL_DIR = MERGED_DIR if os.path.exists(MERGED_DIR) else BASE_DIR
MAX_NEW_TOKENS = 16384
TENSOR_PARALLEL_SIZE = 8  # Qwen3 4B has 8 KV heads, shards evenly across 8 chips

print("Loading model with vLLM (first run compiles XLA graphs, may take several minutes)...")
start = time.time()
llm = LLM(
    model=MODEL_DIR,
    tensor_parallel_size=TENSOR_PARALLEL_SIZE,
    max_model_len=128000,
    dtype="bfloat16",
)
print(f"Model loaded in {time.time() - start:.1f}s")

# Qwen3 official generation config: temperature=0.7, top_p=0.8, top_k=20
sampling_params = SamplingParams(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    max_tokens=MAX_NEW_TOKENS,
    stop_token_ids=[151645, 151643],  # <|im_end|> and <|endoftext|>
)


def generate(prompt):
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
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
print(f"Qwen3 4B {model_label} — vLLM Inference on TPU v6e-8")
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
