import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


MODEL_ID = "Qwen/Qwen3-8B"
LORA_PATH = "outputs/qwen3-8b-lora"
QLORA_PATH = "outputs/qwen3-8b-qlora"

MAX_NEW_TOKENS = 256

PROMPTS = [
    "Explain the difference between REST and GraphQL to a software engineering student.",
    "Write a Python function that checks whether a string is a palindrome and explain its complexity.",
    "What are the main benefits and risks of using Docker in software development?",
    "Explain database indexing using a simple practical example.",
    "Design a simple architecture for a web application with a React frontend, FastAPI backend, and PostgreSQL database.",
    "A production API suddenly becomes slow. Give a systematic debugging approach.",
]


def generate(model, tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    start = time.perf_counter()

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    elapsed = time.perf_counter() - start

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return {
        "response": response,
        "elapsed_seconds": round(elapsed, 3),
        "generated_tokens": len(generated_tokens),
        "tokens_per_second": round(
            len(generated_tokens) / elapsed, 2
        ) if elapsed > 0 else 0,
    }


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    model.eval()
    return model, tokenizer


def load_lora():
    tokenizer = AutoTokenizer.from_pretrained(LORA_PATH)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(
        base_model,
        LORA_PATH,
    )

    model.eval()
    return model, tokenizer


def load_qlora():
    tokenizer = AutoTokenizer.from_pretrained(QLORA_PATH)

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(
        base_model,
        QLORA_PATH,
    )

    model.eval()
    return model, tokenizer


def run_evaluation(name, loader):
    print(f"\n{'=' * 70}")
    print(f"Evaluating: {name}")
    print(f"{'=' * 70}")

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model, tokenizer = loader()

    results = []

    for index, prompt in enumerate(PROMPTS, start=1):
        print(f"\n[{index}/{len(PROMPTS)}] {prompt}")

        result = generate(model, tokenizer, prompt)

        print(
            f"Generated {result['generated_tokens']} tokens "
            f"at {result['tokens_per_second']} tok/s"
        )

        results.append({
            "prompt_id": index,
            "prompt": prompt,
            **result,
        })

    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    del model
    del tokenizer
    torch.cuda.empty_cache()

    return {
        "model": name,
        "peak_vram_gb": round(peak_vram_gb, 2),
        "results": results,
    }


def main():
    print("Qwen3-8B Held-Out Evaluation")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Prompts: {len(PROMPTS)}")
    print(f"Max new tokens: {MAX_NEW_TOKENS}")

    evaluations = []

    evaluations.append(
        run_evaluation(
            "base",
            load_base,
        )
    )

    evaluations.append(
        run_evaluation(
            "lora",
            load_lora,
        )
    )

    evaluations.append(
        run_evaluation(
            "qlora",
            load_qlora,
        )
    )

    output_dir = Path("outputs/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "qwen3-heldout-results.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            evaluations,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\nEvaluation complete.")
    print(f"Results saved to: {output_file}")


if __name__ == "__main__":
    main()
