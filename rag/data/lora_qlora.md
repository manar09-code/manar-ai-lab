# LoRA and QLoRA

LoRA, or Low-Rank Adaptation, fine-tunes a small number of trainable adapter
parameters instead of updating all parameters of a language model.

A LoRA configuration can target attention projection modules such as q_proj,
k_proj, v_proj, and o_proj.

QLoRA combines parameter-efficient fine-tuning with quantization. A common
configuration loads the base model using 4-bit NF4 quantization while
performing computation using BF16.

QLoRA can substantially reduce GPU memory requirements compared with
full-precision LoRA training. The trade-off can include additional
quantization overhead and different training performance.

LoRA and QLoRA should be compared using the same dataset, number of epochs,
batch configuration, learning rate, target modules, and evaluation procedure
when the goal is to measure their engineering trade-offs.
