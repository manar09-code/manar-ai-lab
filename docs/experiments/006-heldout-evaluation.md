# Experiment 006: Qwen3-8B Held-Out Adapter Evaluation

## Objective

Evaluate the base Qwen3-8B model, the LoRA adapter, and the QLoRA adapter
on the same six unseen software-engineering prompts.

The purpose of this experiment is to compare inference behavior after
fine-tuning, including response generation speed, GPU memory usage, and
qualitative response characteristics.

This evaluation is separate from the training metrics reported in
Experiments 003 and 004.

## Environment

- GPU: NVIDIA L40S 48 GB
- Model: `Qwen/Qwen3-8B`
- Prompts: 6
- Maximum new tokens: 256
- Generation: deterministic (`do_sample=False`)
- Base precision: BF16
- LoRA: BF16 base model + LoRA adapter
- QLoRA: 4-bit NF4 base model + QLoRA adapter

## Evaluation Setup

All three configurations received the same six prompts:

1. REST vs GraphQL
2. Python palindrome implementation and complexity
3. Docker benefits and risks
4. Database indexing
5. React + FastAPI + PostgreSQL architecture
6. Systematic debugging of a slow production API

The prompts were not part of the 1,000-example Alpaca training subset used
for the adapter experiments.

## Results

| Metric | Base | LoRA | QLoRA |
|---|---:|---:|---:|
| Peak VRAM | 15.30 GB | 15.38 GB | 5.84 GB |
| Prompt count | 6 | 6 | 6 |
| Maximum new tokens | 256 | 256 | 256 |
| Average generation speed | ~37.4 tok/s | ~34.0 tok/s | ~24.4 tok/s |

## Per-Prompt Generation

### Base

| Prompt | Tokens | tok/s |
|---|---:|---:|
| REST vs GraphQL | 256 | 34.18 |
| Palindrome | 256 | 38.04 |
| Docker | 256 | 37.91 |
| Database indexing | 256 | 38.08 |
| Web architecture | 256 | 38.08 |
| API debugging | 256 | 38.08 |

### LoRA

| Prompt | Tokens | tok/s |
|---|---:|---:|
| REST vs GraphQL | 119 | 33.32 |
| Palindrome | 54 | 34.09 |
| Docker | 105 | 34.14 |
| Database indexing | 94 | 34.14 |
| Web architecture | 72 | 34.08 |
| API debugging | 166 | 33.92 |

### QLoRA

| Prompt | Tokens | tok/s |
|---|---:|---:|
| REST vs GraphQL | 116 | 24.22 |
| Palindrome | 60 | 24.53 |
| Docker | 113 | 24.07 |
| Database indexing | 104 | 24.31 |
| Web architecture | 162 | 24.71 |
| API debugging | 170 | 24.62 |

## Observations

### Memory

QLoRA substantially reduced inference memory usage in this experiment.

Compared with the LoRA configuration:

- LoRA peak VRAM: 15.38 GB
- QLoRA peak VRAM: 5.84 GB
- Reduction: approximately 62%

This demonstrates the practical memory advantage of 4-bit quantization for
adapter-based inference on the L40S.

### Generation Speed

The LoRA configuration generated approximately 34 tokens/second on average,
while QLoRA generated approximately 24.4 tokens/second.

Therefore, QLoRA traded inference speed for substantially lower GPU memory
usage in this experiment.

### Response Behavior

The base model frequently used its output budget for `<think>` reasoning and
reached the 256-token generation limit on all six prompts.

The LoRA and QLoRA configurations produced shorter, more direct responses.
Both correctly generated software-engineering answers for the tested prompts.

The QLoRA architecture response contained noticeable repetition. This is an
observation from this small evaluation, not evidence of a general quality
difference between LoRA and QLoRA.

## Limitations

This evaluation contains only six prompts and does not provide a formal
automated quality score.

The results therefore should not be interpreted as a statistically
significant comparison of model quality.

Generation length is also not a direct measure of answer quality.

A larger held-out benchmark with explicit evaluation criteria would be
required for a stronger quality comparison.

## Conclusion

The experiment demonstrates a clear engineering trade-off.

LoRA inference retained near-BF16 memory usage while providing higher
generation throughput than QLoRA in this setup.

QLoRA reduced peak inference memory by approximately 62% compared with LoRA,
at the cost of lower generation throughput.

Together with the training results from Experiments 003 and 004, these
experiments show how quantization changes the memory/performance trade-off
when fine-tuning and serving an 8B language model.

## Next Step

The next phase will move beyond adapter fine-tuning toward retrieval
augmentation (RAG), including document chunking, embeddings, vector
retrieval, and grounded generation.
