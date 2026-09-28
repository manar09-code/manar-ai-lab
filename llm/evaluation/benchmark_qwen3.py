import time
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-8B"

PROMPT = (
    "Explain the difference between REST APIs and GraphQL "
    "to a software engineering student."
)

MAX_NEW_TOKENS = [64, 128, 256, 512]
RUNS = 3

print(f"Loading {MODEL_NAME}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.bfloat16,
    device_map="auto",
)

messages = [{"role": "user", "content": PROMPT}]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(text, return_tensors="pt").to(model.device)

print("\nModel loaded.")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(
    f"Initial VRAM: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)

print("\n=== BENCHMARK ===")

results = []

for max_tokens in MAX_NEW_TOKENS:
    times = []
    token_counts = []

    for run in range(RUNS):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        start = time.perf_counter()

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
            )

        torch.cuda.synchronize()

        elapsed = time.perf_counter() - start

        new_tokens = (
            outputs.shape[1]
            - inputs["input_ids"].shape[1]
        )

        times.append(elapsed)
        token_counts.append(new_tokens)

    avg_time = statistics.mean(times)
    avg_tokens = statistics.mean(token_counts)
    tokens_per_second = avg_tokens / avg_time

    peak_vram = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    result = {
        "max_new_tokens": max_tokens,
        "avg_time": avg_time,
        "avg_tokens": avg_tokens,
        "tokens_per_second": tokens_per_second,
        "peak_vram": peak_vram,
    }

    results.append(result)

    print(
        f"\nMax tokens: {max_tokens}"
        f"\n  Avg generation time: {avg_time:.2f}s"
        f"\n  Avg generated tokens: {avg_tokens:.0f}"
        f"\n  Tokens/sec: {tokens_per_second:.2f}"
        f"\n  Peak VRAM: {peak_vram:.2f} GB"
    )

print("\n=== SUMMARY ===")

for r in results:
    print(
        f"{r['max_new_tokens']:>4} tokens | "
        f"{r['tokens_per_second']:>6.2f} tok/s | "
        f"{r['peak_vram']:>5.2f} GB VRAM"
    )
