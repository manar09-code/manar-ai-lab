import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from trl import SFTConfig, SFTTrainer
from trl.chat_template_utils import get_training_chat_template


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "llm" / "fine-tuning" / "datasets"
TRAIN_FILE = DATA_DIR / "agent_tool_use_train.jsonl"
VALIDATION_FILE = DATA_DIR / "agent_tool_use_validation.jsonl"

MODEL_NAME = "Qwen/Qwen3-8B"
OUTPUT_DIR = ROOT / "outputs" / "qwen3-8b-agent-qlora"
SMOKE_OUTPUT_DIR = ROOT / "outputs" / "qwen3-8b-agent-qlora-smoke"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="QLoRA fine-tuning for Manar AI Lab's custom JSON tool-use protocol."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run only two training steps and save to a separate smoke-test directory.",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=3.0,
        help="Number of training epochs for the full run (default: 3).",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=1536,
        help="Maximum packed conversation length in tokens (default: 1536).",
    )
    return parser.parse_args()


def validate_data_files() -> None:
    for path in (TRAIN_FILE, VALIDATION_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")

    for path in (TRAIN_FILE, VALIDATION_FILE):
        with path.open("r", encoding="utf-8") as stream:
            row_count = sum(1 for line in stream if line.strip())
        if row_count == 0:
            raise ValueError(f"Dataset file contains no examples: {path}")


def load_splits():
    dataset_dict = load_dataset(
        "json",
        data_files={
            "train": str(TRAIN_FILE),
            "validation": str(VALIDATION_FILE),
        },
    )

    train_dataset = dataset_dict["train"]
    validation_dataset = dataset_dict["validation"]

    for split_name, dataset in (
        ("train", train_dataset),
        ("validation", validation_dataset),
    ):
        if "messages" not in dataset.column_names:
            raise ValueError(
                f"{split_name} data must have a conversational 'messages' column"
            )

    train_dataset = train_dataset.remove_columns(
        [column for column in train_dataset.column_names if column != "messages"]
    )
    validation_dataset = validation_dataset.remove_columns(
        [
            column for column in validation_dataset.column_names
            if column != "messages"
        ]
    )

    return train_dataset, validation_dataset


def main() -> None:
    args = parse_args()
    set_seed(42)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. Start the NVIDIA L40S instance before training."
        )

    validate_data_files()
    train_dataset, validation_dataset = load_splits()

    output_dir = SMOKE_OUTPUT_DIR if args.smoke_test else OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("MANAR AI LAB: QWEN3-8B AGENT QLORA")
    print("=" * 78)
    print(f"Model: {MODEL_NAME}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(validation_dataset)}")
    print(f"Max sequence length: {args.max_length}")
    print(f"Output: {output_dir}")
    print(f"Mode: {'2-step smoke test' if args.smoke_test else 'full training'}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    training_template = get_training_chat_template(tokenizer)
    if training_template is None:
        raise RuntimeError("Could not create a training-compatible chat template.")
    tokenizer.chat_template = training_template
    print("Training-compatible chat template applied.")

    if tokenizer.eos_token is None:
        raise ValueError("The tokenizer must define an EOS token.")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print("\nLoading quantized base model...")
    model_load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=quantization_config,
        dtype=torch.float16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    print(f"Model load seconds: {time.perf_counter() - model_load_start:.2f}")
    print(f"Initial allocated VRAM: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    training_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=1 if args.smoke_test else args.epochs,
        max_steps=2 if args.smoke_test else -1,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=1e-5,
        logging_steps=1 if args.smoke_test else 5,
        eval_strategy="no" if args.smoke_test else "epoch",
        save_strategy="no" if args.smoke_test else "epoch",
        bf16=False,
        fp16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        report_to="none",
        max_length=args.max_length,
        assistant_only_loss=True,
        packing=False,
        eos_token=tokenizer.eos_token,
        seed=42,
        data_seed=42,
        dataloader_num_workers=0,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None if args.smoke_test else validation_dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    training_start = time.perf_counter()

    train_result = trainer.train()

    training_seconds = time.perf_counter() - training_start
    peak_vram_gb = torch.cuda.max_memory_allocated() / 1024**3

    evaluation_metrics = {}
    if not args.smoke_test:
        evaluation_metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {
        "model": MODEL_NAME,
        "mode": "smoke_test" if args.smoke_test else "full_training",
        "train_examples": len(train_dataset),
        "validation_examples": len(validation_dataset),
        "epochs_requested": 1 if args.smoke_test else args.epochs,
        "max_sequence_length": args.max_length,
        "lora": {
            "r": 16,
            "alpha": 32,
            "dropout": 0.05,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        },
        "quantization": "4-bit NF4, double quantization, FP16 compute",
        "training_seconds": round(training_seconds, 2),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "train_metrics": train_result.metrics,
        "evaluation_metrics": evaluation_metrics,
        "adapter_directory": str(output_dir.relative_to(ROOT)),
    }

    metrics_path = output_dir / "training_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\nTraining complete.")
    print(f"Training seconds: {training_seconds:.2f}")
    print(f"Peak allocated VRAM: {peak_vram_gb:.2f} GB")
    print(f"Adapter saved to: {output_dir}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()
