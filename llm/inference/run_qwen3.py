import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen3-8B"

print(f"Loading model: {MODEL_NAME}")
start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

load_time = time.perf_counter() - start

print(f"Model loaded in {load_time:.2f} seconds")
print(f"GPU: {torch.cuda.get_device_name(0)}")
print(
    f"VRAM allocated: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)

prompt = "Explain what a REST API is to a software engineering student."

messages = [
    {"role": "user", "content": prompt}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(text, return_tensors="pt").to(model.device)

torch.cuda.synchronize()
start = time.perf_counter()

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
    )

torch.cuda.synchronize()
generation_time = time.perf_counter() - start

new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)

print("\n--- RESPONSE ---")
print(response)

print("\n--- METRICS ---")
print(f"Generation time: {generation_time:.2f} seconds")
print(f"New tokens: {new_tokens}")
print(f"Tokens/second: {new_tokens / generation_time:.2f}")
print(
    f"Peak VRAM: "
    f"{torch.cuda.max_memory_allocated() / 1024**3:.2f} GB"
)
