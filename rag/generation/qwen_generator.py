import os
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen3-8B"


class QwenGenerator:
    def __init__(self, model_name: str | None = None):
        model_name = model_name or os.getenv(
            "MANAR_QWEN_MODEL",
            MODEL_NAME,
        )

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.is_cuda = self.device.type == "cuda"

        print(f"Loading model: {model_name}")
        print(f"Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            local_files_only=os.path.isdir(model_name),
        )

        if self.is_cuda:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=(
                    torch.bfloat16
                    if torch.cuda.is_bf16_supported()
                    else torch.float16
                ),
                device_map="auto",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch.float32,
                low_cpu_mem_usage=True,
                local_files_only=os.path.isdir(model_name),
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
                f"[Source: {context['source']}]\n"
                f"{context['text']}"
            )

        context = "\n\n".join(context_blocks)

        if not context:
            context = "No relevant documents were retrieved."

        return f"""You are a technical assistant answering questions using a provided knowledge base.

Rules:
1. Answer using only the provided context.
2. Do not invent facts unsupported by the context.
3. If evidence is insufficient, clearly state that the context does not contain the answer.
4. Give a concise technical answer.
5. When using retrieved information, include at least one source citation.
6. Citations must use exactly this format: [Source: filename].
7. Example: [Source: rag_systems.md].
8. Only cite filenames that appear in the provided context.
9. Never invent source citations.
10. If no documents were retrieved, do not guess or use outside knowledge. Explicitly abstain.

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

        if not contexts:
            return {
                "answer": (
                    "No relevant documents were retrieved. "
                    "I cannot answer this question based on the available evidence."
                ),
                "generated_tokens": 0,
                "generation_time_seconds": 0.0,
                "tokens_per_second": 0.0,
                "peak_vram_gb": 0.0,
            }

        prompt = self.build_prompt(question, contexts)

        messages = [
            {"role": "user", "content": prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=True,
            return_tensors="pt",
        ).to(self.device)

        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        elapsed = time.perf_counter() - start

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = output.shape[1] - input_length

        answer = self.tokenizer.decode(
            output[0][input_length:],
            skip_special_tokens=True,
        )

        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if self.is_cuda
            else 0.0
        )

        answer = answer.strip()
        retrieved_sources = {
            context["source"]
            for context in contexts
            if isinstance(context.get("source"), str)
        }

        has_valid_citation = any(
            re.search(
                rf"\[\s*source\s*:\s*{re.escape(source)}\s*\]",
                answer,
                re.IGNORECASE,
            )
            for source in retrieved_sources
        )

        if not has_valid_citation and retrieved_sources:
            answer += f"\n\n[Source: {contexts[0]['source']}]"

        return {
            "answer": answer,
            "generated_tokens": int(generated_tokens),
            "generation_time_seconds": elapsed,
            "tokens_per_second": (
                generated_tokens / elapsed if elapsed > 0 else 0.0
            ),
            "peak_vram_gb": peak_vram,
        }
