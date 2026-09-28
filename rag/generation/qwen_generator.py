import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen3-8B"


class QwenGenerator:
    def __init__(self, model_name: str = MODEL_NAME):
        print(f"Loading model: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=torch.bfloat16,
            device_map="auto",
        )

        self.model.eval()

    def build_prompt(
        self,
        question: str,
        contexts: list[dict],
    ) -> str:
        context_blocks = []

        for i, context in enumerate(contexts, start=1):
            context_blocks.append(
                f"[Source {i}: {context['source']}]\n"
                f"{context['text']}"
            )

        context = "\n\n".join(context_blocks)

        return f"""You are a technical assistant answering questions using a provided knowledge base.

Rules:
1. Answer using only the provided context.
2. Do not invent facts that are not supported by the context.
3. If the context does not contain enough information to answer, say so clearly.
4. Give a concise technical answer.
5. At the end, list the source filenames used.

Context:
{context}

Question:
{question}

Answer:"""

    def generate(
        self,
        question: str,
        contexts: list[dict],
        max_new_tokens: int = 256,
    ) -> dict:
        prompt = self.build_prompt(question, contexts)

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
        ).to(self.model.device)

        torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        elapsed = time.perf_counter() - start

        generated_tokens = output.shape[1] - inputs["input_ids"].shape[1]

        answer = self.tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )

        peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 3)

        return {
            "answer": answer.strip(),
            "generated_tokens": int(generated_tokens),
            "generation_time_seconds": elapsed,
            "tokens_per_second": (
                generated_tokens / elapsed
                if elapsed > 0
                else 0.0
            ),
            "peak_vram_gb": peak_vram,
        }
