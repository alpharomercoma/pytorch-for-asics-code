"""Run inference with Gemma 3 4B-IT on GPU.

Supports three model variants: base, SFT fine-tuned, and DPO-aligned.
Default priority: DPO-merged > SFT-merged > base model.
Uses vLLM when available and compatible, otherwise falls back to transformers.
"""

import argparse
import os
import time

parser = argparse.ArgumentParser()
parser.add_argument("--base-model", action="store_true", help="Use base model")
parser.add_argument("--sft-model", action="store_true", help="Use SFT fine-tuned model")
parser.add_argument("--dpo-model", action="store_true", help="Use DPO-aligned model")
parser.add_argument("--no-vllm", action="store_true", help="Force transformers backend")
args = parser.parse_args()

DATA_ROOT = os.environ.get("DATA_ROOT", "/workspace")
BASE_DIR = os.path.join(DATA_ROOT, "models/google/gemma-3-4b-it")
SFT_MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft-merged")
SFT_ADAPTER_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-sft")
DPO_MERGED_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-dpo-merged")
DPO_ADAPTER_DIR = os.path.join(DATA_ROOT, "output/gemma3-4b-dpo")

ADAPTER_DIR = None  # Set when loading base + LoRA adapter

if args.base_model:
    MODEL_DIR = BASE_DIR
    model_label = "Base"
elif args.sft_model:
    if os.path.exists(SFT_MERGED_DIR):
        MODEL_DIR = SFT_MERGED_DIR
    else:
        MODEL_DIR = BASE_DIR
        ADAPTER_DIR = SFT_ADAPTER_DIR
    model_label = "SFT"
elif args.dpo_model:
    if os.path.exists(DPO_MERGED_DIR):
        MODEL_DIR = DPO_MERGED_DIR
    else:
        MODEL_DIR = BASE_DIR
        ADAPTER_DIR = DPO_ADAPTER_DIR
    model_label = "DPO"
else:
    # Default: prefer DPO > SFT > Base
    if os.path.exists(DPO_MERGED_DIR):
        MODEL_DIR = DPO_MERGED_DIR
        model_label = "DPO"
    elif os.path.exists(DPO_ADAPTER_DIR):
        MODEL_DIR = BASE_DIR
        ADAPTER_DIR = DPO_ADAPTER_DIR
        model_label = "DPO"
    elif os.path.exists(SFT_MERGED_DIR):
        MODEL_DIR = SFT_MERGED_DIR
        model_label = "SFT"
    elif os.path.exists(SFT_ADAPTER_DIR):
        MODEL_DIR = BASE_DIR
        ADAPTER_DIR = SFT_ADAPTER_DIR
        model_label = "SFT"
    else:
        MODEL_DIR = BASE_DIR
        model_label = "Base"

MAX_NEW_TOKENS = 8192

# ── Try vLLM first, fall back to transformers ─────────────────────────────
use_vllm = False
if not args.no_vllm:
    try:
        from vllm import LLM, SamplingParams
        print("Loading model with vLLM...")
        start = time.time()
        llm = LLM(
            model=MODEL_DIR,
            tensor_parallel_size=1,
            max_model_len=8192,
            dtype="bfloat16",
            gpu_memory_utilization=0.90,
        )
        print(f"Model loaded in {time.time() - start:.1f}s")
        use_vllm = True
    except Exception as e:
        print(f"vLLM unavailable ({e.__class__.__name__}), using transformers.")

if not use_vllm:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    print("Loading model with transformers...")
    start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, torch_dtype=torch.bfloat16, device_map="auto",
    )
    if ADAPTER_DIR and os.path.exists(ADAPTER_DIR):
        from peft import PeftModel
        print(f"Applying LoRA adapter from {ADAPTER_DIR} ...")
        model = PeftModel.from_pretrained(model, ADAPTER_DIR)
        model = model.merge_and_unload()
    model.eval()
    print(f"Model loaded in {time.time() - start:.1f}s")


def generate(prompt):
    text = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
    start = time.time()

    if use_vllm:
        sampling_params = SamplingParams(
            temperature=1.0, top_p=0.95, top_k=64,
            max_tokens=MAX_NEW_TOKENS,
            stop_token_ids=[1, 106],
        )
        outputs = llm.generate([text], sampling_params)
        elapsed = time.time() - start
        response = outputs[0].outputs[0].text
        num_tokens = len(outputs[0].outputs[0].token_ids)
    else:
        inputs = tokenizer(text, return_tensors="pt").to(model.device)
        with torch.no_grad():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=1.0, top_p=0.95, top_k=64,
                do_sample=True,
                eos_token_id=[1, 106],
            )
        elapsed = time.time() - start
        new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_ids, skip_special_tokens=True)
        num_tokens = len(new_ids)

    tok_per_sec = num_tokens / elapsed if elapsed > 0 else 0
    return response, num_tokens, elapsed, tok_per_sec


# ── Interactive Loop ───────────────────────────────────────────────────────
backend = "vLLM" if use_vllm else "transformers"
print("\n" + "=" * 60)
print(f"Gemma 3 4B {model_label} — {backend} Inference on GPU")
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
