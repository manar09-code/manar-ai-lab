# Experiment 004: Qwen3-8B QLoRA Fine-Tuning

## Objective

Fine-tune Qwen3-8B using QLoRA with 4-bit NF4 quantization and compare
its memory usage and training performance with the BF16 LoRA experiment.

## Environment

- GPU: NVIDIA L40S 48 GB
- PyTorch: 2.14.0+cu126
- Transformers: 5.17.0
- PEFT: 0.21.0
- TRL: 1.14.0
- bitsandbytes: 0.50.2
- Dataset: `tatsu-lab/alpaca`
- Training subset: 1,000 examples
- Compute dtype: BF16
- Quantization: 4-bit NF4
- Double quantization: enabled

## QLoRA Configuration

- LoRA rank (`r`): 16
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
- Optimizer: paged AdamW 8-bit
- Gradient checkpointing: enabled

## Results

| Metric | Result |
|---|---:|
| Initial VRAM | 5.67 GB |
| Peak VRAM | 6.59 GB |
| Training time | 2.27 min |
| Training steps | 125 |
| Final training loss | 1.439 |
| Mean token accuracy | 68.94% |

## Training Progress

Training loss decreased from:

`2.474 → 1.210`

Mean token accuracy increased from approximately 56.56%
early in training to approximately 70.21% near the end.

## Output

The trained QLoRA adapter was saved to:

`outputs/qwen3-8b-qlora`

The complete Qwen3-8B model is not duplicated in the adapter output.

## Observations

1. QLoRA fine-tuning completed successfully on the NVIDIA L40S.
2. 4-bit quantization substantially reduced GPU memory usage.
3. Peak VRAM was 6.59 GB compared with 16.35 GB for the BF16 LoRA experiment.
4. QLoRA required more training time in this experiment:
   2.27 minutes compared with 1.78 minutes for BF16 LoRA.
5. Training loss and token accuracy were similar to the BF16 LoRA experiment.
6. The experiment used the same dataset, LoRA configuration, and training
   schedule as Experiment 003 to make the comparison meaningful.

## Next Experiment

Experiment 005 will provide a direct LoRA vs QLoRA comparison and analyze
the memory, training-time, and training-metric tradeoffs.
