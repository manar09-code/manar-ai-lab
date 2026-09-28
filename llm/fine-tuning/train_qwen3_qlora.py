import time

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig
from trl import SFTTrainer


MODEL_NAME = "Qwen/Qwen3-8B"
DATASET_PATH = "data/alpaca-1000"
OUTPUT_DIR = "outputs/qwen3-8b-qlora"


print(f"Loading dataset from {DATASET_PATH}...")

dataset = load_from_disk(DATASET_PATH)


def format_example(example):
    user_content = example["instruction"]

    if example["input"].strip():
        user_content += "\n\n" + example["input"]

    return {
        "messages": [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": example["output"]},
        ]
    }


dataset = dataset.map(
    format_example,
    remove_columns=dataset.column_names,
)

print(f"Training examples: {len(dataset)}")


# 4-bit quantization configuration
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)


print(f"\nLoading quantized model: {MODEL_NAME}")
start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)

print(f"Model loaded in {time.perf_counter() - start:.2f}s")
print(f"GPU: {torch.cuda.get_device_name(0)}")

print(
    f"Initial VRAM: "
    f"{torch.cuda.memory_allocated() / 1024**3:.2f} GB"
)


# LoRA configuration
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
)


training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=10,
    save_strategy="epoch",
    bf16=True,
    gradient_checkpointing=True,
    report_to="none",
    optim="paged_adamw_8bit",
)


trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)


print("\n=== QLoRA TRAINING ===")

torch.cuda.reset_peak_memory_stats()

train_start = time.perf_counter()

trainer.train()

train_time = time.perf_counter() - train_start

peak_vram = (
    torch.cuda.max_memory_allocated()
    / 1024**3
)


print("\n=== QLORA TRAINING COMPLETE ===")

print(f"Training time: {train_time / 60:.2f} minutes")
print(f"Peak VRAM: {peak_vram:.2f} GB")


print("\nSaving QLoRA adapter...")

trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print(f"QLoRA adapter saved to: {OUTPUT_DIR}")
