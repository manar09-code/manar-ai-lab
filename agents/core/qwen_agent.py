import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agents.core.protocol import format_tool_result, parse_tool_call
from agents.core.register_tools import create_registry


MODEL_NAME = "Qwen/Qwen3-8B"


class QwenAgent:
    def __init__(self):
        self.registry = create_registry()

        print(f"Loading model: {MODEL_NAME}")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME,
            dtype=torch.bfloat16,
            device_map="auto",
        )

        self.model.eval()

    def _tool_descriptions(self):
        tools = []

        for tool in self.registry.list_tools():
            tools.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
            )

        return json.dumps(tools, indent=2)

    def _generate(self, messages):
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
        ).to(self.model.device)

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        generated = output[0][inputs["input_ids"].shape[1]:]

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

    def generate_direct(self, prompt: str):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        messages = [
            {
                "role": "user",
                "content": prompt,
            }
        ]

        answer = self._generate(messages)

        elapsed = time.perf_counter() - start

        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available()
            else 0.0
        )

        return {
            "answer": answer,
            "generation_time_seconds": elapsed,
            "peak_vram_gb": peak_vram,
        }

    def run(self, question: str):
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a tool-using AI agent. "
                    "You have access to the tools listed below. "
                    "If a tool is required, respond ONLY with valid JSON "
                    "in this exact format: "
                    '{"tool":"tool_name","arguments":{"key":"value"}}. '
                    "If no tool is required, answer the user normally. "
                    "Never invent tool results.\\n\\n"
                    f"AVAILABLE TOOLS:\\n{self._tool_descriptions()}"
                ),
            },
            {
                "role": "user",
                "content": question,
            },
        ]

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start = time.perf_counter()

        first_response = self._generate(messages)

        tool_call = parse_tool_call(first_response)

        if tool_call is None:
            elapsed = time.perf_counter() - start

            peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

            return {
                "answer": first_response,
                "tool_used": None,
                "tool_calls": 0,
                "generation_time_seconds": elapsed,
                "peak_vram_gb": peak_vram,
            }

        tool_name = tool_call["tool"]
        arguments = tool_call["arguments"]

        tool_result = self.registry.execute(
            tool_name,
            **arguments,
        )

        messages.append(
            {
                "role": "assistant",
                "content": first_response,
            }
        )

        messages.append(
            {
                "role": "user",
                "content": (
                    "Tool execution result:\n"
                    + format_tool_result(tool_name, tool_result)
                    + "\n\nProvide the final answer to the original question."
                ),
            }
        )

        final_response = self._generate(messages)

        elapsed = time.perf_counter() - start

        peak_vram = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0

        return {
            "answer": final_response,
            "tool_used": tool_name,
            "tool_calls": 1,
            "tool_arguments": arguments,
            "tool_result": tool_result,
            "generation_time_seconds": elapsed,
            "peak_vram_gb": peak_vram,
        }


if __name__ == "__main__":
    agent = QwenAgent()

    questions = [
        "What is 17.5% of 842?",
        "Explain what a REST API is.",
        "According to the internal knowledge base, how does QLoRA reduce GPU memory usage?",
        "According to the internal knowledge base, what optimizer was used during Qwen3 training?",
    ]

    for question in questions:
        print("\n" + "=" * 80)
        print("QUESTION:", question)
        print("=" * 80)

        result = agent.run(question)

        print("Tool:", result["tool_used"])
        print("Tool calls:", result["tool_calls"])
        print("Generation time:", f'{result["generation_time_seconds"]:.2f}s')
        print("Peak VRAM:", f'{result["peak_vram_gb"]:.2f} GB')
        print("Answer:", result["answer"])
