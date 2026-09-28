# Experiment 005: LoRA vs QLoRA Comparison

## Objective

Compare standard LoRA fine-tuning and QLoRA fine-tuning of Qwen3-8B under the same training setup, with a focus on GPU memory usage, training time, and training metrics.

This experiment reuses the results from Experiments 003 and 004. No additional GPU training run is required.

## Experimental Setup

| Parameter | LoRA | QLoRA |
|---|---|---|
| Base model | Qwen/Qwen3-8B | Qwen/Qwen3-8B |
| Training data | Alpaca, 1,000 examples | Alpaca, 1,000 examples |
| Epochs | 1 | 1 |
| Batch size | 2 | 2 |
| Gradient accumulation | 4 | 4 |
| Learning rate | 2e-4 | 2e-4 |
| LoRA rank | 16 | 16 |
| LoRA alpha | 32 | 32 |
| LoRA dropout | 0.05 | 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj | q_proj, k_proj, v_proj, o_proj |
| Compute dtype | BF16 | BF16 |
| Base model precision | BF16 | 4-bit NF4 |
| Quantization | None | NF4 + double quantization |
| Optimizer | AdamW (PyTorch) | paged AdamW 8-bit |
| Gradient checkpointing | Enabled | Enabled |

## Results

| Metric | LoRA | QLoRA |
|---|---:|---:|
| Initial VRAM | 15.26 GB | 5.67 GB |
| Peak VRAM | 16.35 GB | 6.59 GB |
| Training time | 1.78 min | 2.27 min |
| Training steps | 125 | 125 |
| Final training loss | 1.420 | 1.439 |
| Mean token accuracy | 69.24% | 68.94% |

## Memory Analysis

QLoRA reduced peak VRAM from 16.35 GB to 6.59 GB.

This is a reduction of approximately 59.7%:

(16.35 - 6.59) / 16.35 × 100 ≈ 59.7%

The reduction comes from loading the base Qwen3-8B model in 4-bit NF4 precision while keeping the trainable LoRA adapters in higher precision.

## Training-Time Analysis

LoRA completed the run in 1.78 minutes, while QLoRA took 2.27 minutes.

QLoRA was therefore approximately 27.5% slower in this particular experiment.

This should be treated as an observation for this hardware, software stack, dataset, and configuration rather than a universal performance claim.

## Training-Metric Comparison

The final training losses were close:

- LoRA: 1.420
- QLoRA: 1.439

Mean token accuracy was also very close:

- LoRA: 69.24%
- QLoRA: 68.94%

The difference in these training metrics is small relative to the large difference in GPU memory consumption.

However, training loss and token accuracy alone do not establish that either adapter generalizes better to unseen instructions. That question is deferred to the evaluation phase.

## Engineering Trade-off

Under this experimental setup, the main observed trade-off is:

**LoRA**
- Higher GPU memory consumption
- Faster training
- Slightly better training metrics in this run

**QLoRA**
- Much lower GPU memory consumption
- Slightly slower training
- Very similar training metrics

The results demonstrate why QLoRA is useful when GPU memory is a constraint. It allows a large model such as Qwen3-8B to be fine-tuned with substantially less VRAM.

The results do not establish that QLoRA is universally superior to LoRA. The appropriate choice depends on available hardware, training requirements, runtime constraints, and the desired trade-off between memory and speed.

## Limitations

1. Both experiments used only 1,000 Alpaca examples and one epoch.
2. The comparison was performed on a single NVIDIA L40S 48 GB GPU.
3. The experiments used one specific software stack and optimizer configuration.
4. Training metrics were measured on the training process and are not a substitute for held-out evaluation.
5. No statistically repeated runs were performed.
6. The dataset and configuration are intentionally small for rapid experimentation and GPU-cost control.

## Next Step

The next experiment will evaluate the base Qwen3-8B model, the LoRA adapter, and the QLoRA adapter on the same set of unseen prompts.

The goal is to measure whether fine-tuning improves instruction-following behavior and to compare the resulting outputs under a controlled evaluation setup.
