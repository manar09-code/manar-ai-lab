# Experiment 003: Qwen3-8B LoRA Fine-Tuning

## Objective

Fine-tune Qwen3-8B using Low-Rank Adaptation (LoRA) on a controlled
1,000-example instruction dataset, while measuring training time,
loss, token accuracy, and GPU memory usage.

## Environment

- GPU: NVIDIA L40S 48 GB
- PyTorch: 2.14.0+cu126
- Transformers: 5.17.0
- PEFT: 0.21.0
- TRL: 1.14.0
- Dataset: `tatsu-lab/alpaca`
- Training subset: 1,000 examples
- Precision: BF16

## LoRA Configuration

- Rank (`r`): 16
- Alpha: 32
- Dropout: 0.05
- Bias: none
- Target modules:
  - `q_proj`
  - `k_proj`
  - `v_proj`
  - `o_proj`
- Epochs: 1
- Batch size: 2
- Gradient accumulation: 4
- Learning rate: 2e-4
- Optimizer: AdamW
- Gradient checkpointing: enabled

## Results

| Metric | Result |
|---|---:|
| Training time | 1.78 min |
| Training samples | 1,000 |
| Training steps | 125 |
| Final training loss | 1.42 |
| Mean token accuracy | 69.24% |
| Peak VRAM | 16.35 GB |
| Adapter size | 257 MB |

## Training Progress

The training loss decreased during the run:

`2.459 → 1.198`

Mean token accuracy increased from approximately 56.85% early
in training to approximately 70.71% near the end.

## Output

The trained LoRA adapter was saved to:

`outputs/qwen3-8b-lora`

The output contains:

- `adapter_model.safetensors`
- `adapter_config.json`
- tokenizer files
- training configuration
- checkpoint-125

The complete Qwen3-8B base model is not duplicated in the adapter output.

## Observations

1. LoRA fine-tuning completed successfully on the L40S.
2. Peak VRAM increased only slightly compared with baseline Qwen3-8B
   inference, reaching 16.35 GB.
3. The adapter occupies approximately 257 MB.
4. The training run was intentionally small and controlled to establish
   the fine-tuning pipeline before larger experiments.
5. Training loss alone does not establish generalization. A separate
   evaluation experiment is required.

## Next Experiment

Experiment 004 will repeat the fine-tuning workflow using QLoRA with
4-bit quantization to measure the memory/compute tradeoff against
standard BF16 LoRA.
