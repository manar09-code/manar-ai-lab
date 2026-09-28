# LLM Inference

LLM inference is the process of using a trained language model to generate
outputs from input prompts.

Qwen3-8B can be loaded with Transformers and executed on an NVIDIA GPU using
BF16 precision. With automatic device mapping, Transformers can place model
weights on the available accelerator.

Inference performance can be measured using generation latency, generated
tokens per second, and GPU memory consumption.

For deterministic benchmarking, generation can use do_sample=False. The
maximum number of generated tokens should be controlled so that different
runs can be compared fairly.

GPU memory usage is an important engineering metric because it determines
whether a model can run on a particular accelerator.
