import json
import os
import threading
import time

try:
    import torch
except ImportError:
    torch = None

from agents.core.rag_evidence import validate_evidence_records
from agents.core.protocol import format_tool_result, parse_tool_call
from agents.core.tool_policy import required_tool_sequence
from agents.evaluation.citation_checks import (
    check_citations,
    get_retrieved_sources,
    get_retrieved_source_pages,
)


# Default model. Can be overridden using QWEN_MODEL_NAME.
MODEL_NAME = "Qwen/Qwen3-8B"


class QwenAgent:
    def __init__(
        self,
        adapter_path: str | None = None,
        quantized: bool = False,
        model_name: str | None = None,
    ):
        self._inference_lock = threading.Lock()
        self.model_name = (
            model_name
            or os.getenv("QWEN_MODEL_NAME", MODEL_NAME)
        )

        global torch

        try:
            import torch as torch_module
            from peft import PeftModel
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
            )
            from agents.core.register_tools import create_registry
        except ImportError as exc:
            raise RuntimeError(
                "Loading a real QwenAgent requires torch, peft, transformers, "
                "and the agent tool dependencies."
            ) from exc

        torch = torch_module
        self.registry = create_registry()

        print(f"Loading model: {self.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        if quantized:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=quantization_config,
                dtype=torch.float16,
                device_map={"": 0},
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                dtype=torch.bfloat16,
                device_map="cpu",
            )

        if adapter_path:
            print(f"Loading LoRA adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
                is_trainable=False,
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

        generation_started = time.perf_counter()

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )

        generation_elapsed = time.perf_counter() - generation_started
        generated = output[0][inputs["input_ids"].shape[1]:]

        print(
            "[QWEN_TIMING] "
            f"input_tokens={inputs['input_ids'].shape[1]} "
            f"output_tokens={generated.shape[0]} "
            f"generation_seconds={generation_elapsed:.2f}",
            flush=True,
        )

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()

    def generate_direct(self, prompt: str):
        with self._inference_lock:
            return self._generate_direct_locked(prompt)

    def _generate_direct_locked(self, prompt: str):
        if torch is not None and torch.cuda.is_available():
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
            if torch is not None and torch.cuda.is_available()
            else 0.0
        )

        return {
            "answer": answer,
            "generation_time_seconds": elapsed,
            "peak_vram_gb": peak_vram,
        }

    def run(
        self,
        question: str,
        max_tool_calls: int = 3,
        conversation_history=None,
    ):
        with self._inference_lock:
            return self._run_locked(
                question,
                max_tool_calls,
                conversation_history,
            )

    def _run_locked(
        self,
        question: str,
        max_tool_calls: int = 3,
        conversation_history=None,
    ):
        if (
            isinstance(max_tool_calls, bool)
            or not isinstance(max_tool_calls, int)
            or max_tool_calls < 1
        ):
            raise ValueError("max_tool_calls must be a positive integer")

        required_tools = required_tool_sequence(question)
        required_tool_index = 0

        if conversation_history is None:
            conversation_history = []

        if not isinstance(conversation_history, list):
            raise ValueError("conversation_history must be a list")

        validated_history = []

        for message in conversation_history[-10:]:
            if not isinstance(message, dict):
                continue

            role = message.get("role")
            content = message.get("content")

            if (
                role in ("user", "assistant")
                and isinstance(content, str)
                and content.strip()
            ):
                validated_history.append(
                    {
                        "role": role,
                        "content": content,
                    }
                )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a tool-using AI agent. "
                    "You have access to the tools listed below. "
                    "Use the tools whenever they are required to solve the user's request. "
                    "Answer general knowledge questions directly using your existing knowledge. "
                    "Do not call rag_search merely because a question concerns programming, "
                    "software development, technology, or machine learning. "
                    "Call rag_search when the user explicitly asks about the internal knowledge "
                    "base, provided documents, project documentation, or specific supplied sources. "
                    "If no specific source or arithmetic is required, answer directly without tools. "
                    "Do not use rag_search as a general-purpose search engine or substitute "
                    "for your own knowledge. "
                    "For technical definitions, explain the defining characteristics as well "
                    "as the purpose. Use precise terminology when it matters: REST APIs are "
                    "stateless, meaning each request is handled independently without relying "
                    "on stored client session state; unit tests verify individual units of "
                    "code in isolation. Keep explanations concise and appropriate to the "
                    "question. "
                    "For questions requiring information from the internal knowledge base, "
                    "you MUST use the rag_search tool. "
                    "For arithmetic or numerical calculations, you MUST use the calculator tool "
                    "instead of calculating mentally. "
                    "Use the calculator only when the user's original request requires "
                    "an arithmetic or numerical calculation. "
                    "Numbers appearing in retrieved text do not by themselves require a "
                    "calculator call. "
                    "Do not make extra tool calls once the required information has been "
                    "retrieved and the original question can be answered. "
                    "If the request requires both information retrieval and calculation, "
                    "use the required tools in sequence and continue until the entire request "
                    "is solved. "
                    "After every tool result, reassess the original question and determine "
                    "whether another tool is required. "
                    "If rag_search returns found=false, the internal knowledge base does not "
                    "contain enough relevant information. Do not answer that part from your "
                    "own knowledge and do not invent missing information. "
                    "Instead, clearly state that the internal knowledge base does not contain "
                    "the requested information. "
                    "When answering a question grounded in retrieved knowledge-base evidence, "
                    "base factual claims on the returned source text, not on unstated assumptions "
                    "or outside knowledge. Cite PDF sources with their retrieved page number "
                    "using a form such as [Source: report.pdf, page 3]. Cite TXT and Markdown "
                    "sources using their filename, such as [Source: guide.md]. Only cite PDF "
                    "pages actually returned by rag_search. Cite only sources actually returned "
                    "by rag_search. "
                    "Similarity scores rank retrieval results; they do not prove a "
                    "claim is true. If sources conflict or the retrieved text does not answer "
                    "the question, explain the limitation instead of guessing. Keep calculations "
                    "separate: use the calculator tool for arithmetic and explain which retrieved "
                    "value was used. "
                    "For questions that ask you to count items in retrieved evidence, enumerate "
                    "each distinct item explicitly from the returned source text before calculating. "
                    "Count only items that belong to the specific category named in the question. "
                    "Exclude items belonging to separate or neighboring categories, even when they appear in the same retrieved section. "
                    "For example, retrieval metrics must not be counted together with generation-quality criteria. "
                    "Do not merge distinct criteria into fewer categories or infer a count from memory. "
                    "Use the count supported by that enumeration in the calculator expression. "
                    "If the retrieved evidence does not let you distinguish the items, state the "
                    "limitation rather than guessing. "
                    "If a tool is required, respond ONLY with valid JSON "
                    "in this exact format: "
                    '{"tool":"tool_name","arguments":{"key":"value"}}. '
                    "Only provide a final natural-language answer when all required tool work "
                    "is complete. "
                    "Never invent tool results. "
                    "Example: if the user asks for a fact from the knowledge base and then "
                    "asks for arithmetic using that fact, first call rag_search, then call "
                    "calculator using the retrieved value, then provide the final answer. "
                    "Do not perform that arithmetic yourself when the calculator tool is available. "
                    f"AVAILABLE TOOLS:\n{self._tool_descriptions()}"
                ),
            },
            *validated_history,
            {
                "role": "user",
                "content": question,
            },
        ]

        if torch is not None and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        start_time = time.perf_counter()

        tool_calls = 0
        tool_history = []
        executed_tool_calls = set()
        policy_reprompts = 0
        max_policy_reprompts = 2

        def build_result(answer):
            retrieved_sources = get_retrieved_sources(tool_history)
            retrieved_source_pages = get_retrieved_source_pages(tool_history)

            if (
                isinstance(answer, str)
                and retrieved_sources
                and not check_citations(answer, tool_history)
            ):
                source_references = []

                for source in retrieved_sources:
                    pages = sorted(retrieved_source_pages.get(source, set()))

                    if pages:
                        source_references.extend(
                            f"[Source: {source}, page {page}]"
                            for page in pages
                        )
                    else:
                        source_references.append(f"[Source: {source}]")

                references = ", ".join(source_references)
                answer = f"{answer.rstrip()}\n\nSources: {references}"

            elapsed = time.perf_counter() - start_time

            peak_vram = (
                torch.cuda.max_memory_allocated() / (1024 ** 3)
                if torch is not None and torch.cuda.is_available()
                else 0.0
            )

            return {
                "answer": answer,
                "tool_used": tool_history[-1]["tool"] if tool_history else None,
                "tool_calls": tool_calls,
                "tool_history": tool_history,
                "generation_time_seconds": elapsed,
                "peak_vram_gb": peak_vram,
            }

        # Execute mandatory first-step RAG retrieval directly. The policy
        # already determines that retrieval is required, so generating tool-call
        # JSON first would waste an entire model inference pass.
        if (
            required_tools
            and required_tools[0] == "rag_search"
            and getattr(self, "preexecute_required_rag", True)
        ):
            tool_name = "rag_search"
            arguments = {"query": question}
            arguments_signature = json.dumps(
                arguments,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            call_identity = (tool_name, arguments_signature)
            executed_tool_calls.add(call_identity)

            tool_started = time.perf_counter()

            try:
                tool_result = self.registry.execute(
                    tool_name,
                    **arguments,
                )
                error = None
            except Exception as exc:
                tool_result = None
                error = f"{type(exc).__name__}: {exc}"

            tool_elapsed = time.perf_counter() - tool_started
            print(
                "[TOOL_TIMING] "
                f"tool={tool_name} "
                f"seconds={tool_elapsed:.2f} "
                f"failed={error is not None}",
                flush=True,
            )

            tool_calls += 1
            tool_history.append({
                "tool": tool_name,
                "arguments": arguments,
                "result": tool_result,
                "error": error,
            })

            if error is not None:
                return build_result(
                    "I couldn't answer this from the internal knowledge base "
                    "because retrieval failed. I won't calculate from unavailable "
                    "or unsupported evidence."
                )

            try:
                if (
                    not isinstance(tool_result, dict)
                    or type(tool_result.get("found")) is not bool
                ):
                    raise ValueError("Malformed RAG result payload.")

                evidence = validate_evidence_records(
                    tool_result.get("results")
                )

                if tool_result["found"] is False and evidence:
                    raise ValueError(
                        "RAG reported no results but supplied evidence."
                    )

            except ValueError:
                return build_result(
                    "I couldn't answer this from the internal knowledge base "
                    "because the RAG tool returned malformed evidence. "
                    "I won't calculate from unsupported evidence."
                )

            if tool_result["found"] is False or not evidence:
                return build_result(
                    "I couldn't answer this from the internal knowledge base because "
                    "no relevant evidence or usable source text was returned. "
                    "I won't calculate from an unsupported value."
                )

            required_tool_index = 1

            result_text = format_tool_result(tool_name, tool_result)

            messages.append({
                "role": "assistant",
                "content": json.dumps(
                    {
                        "tool": tool_name,
                        "arguments": arguments,
                    },
                    ensure_ascii=False,
                ),
            })

            messages.append({
                "role": "user",
                "content": (
                    "Tool execution result:\n"
                    + result_text
                    + "\n\n"
                    "Continue solving the original question using the retrieved "
                    "source text. Inspect the actual evidence before answering. "
                    "For category-specific counting, enumerate every distinct "
                    "matching item and exclude items from other categories. "
                    "For calculations, use the calculator tool with an expression "
                    "based on the retrieved evidence. Never invent a count or use "
                    "zero as a substitute for an unknown value. "
                    "Cite the returned source filename in the final answer. "
                    "For PDF sources, include page metadata when available. "
                    "Only cite sources and pages actually returned by rag_search. "
                    "State when evidence is insufficient or conflicting. "
                    "Do not treat similarity scores as proof. "
                    "If another required tool remains, respond ONLY with valid "
                    "tool-call JSON. Otherwise provide the final answer."
                ),
            })

            if tool_calls >= max_tool_calls:
                if required_tool_index < len(required_tools):
                    remaining = " -> ".join(
                        required_tools[required_tool_index:]
                    )
                    return build_result(
                        "I couldn't complete this request because the required "
                        f"tool workflow remains incomplete: {remaining}."
                    )

                messages.append({
                    "role": "user",
                    "content": (
                        "The maximum number of tool calls has been reached. "
                        "Provide the final answer using only the retrieved evidence. "
                        "Do not call another tool."
                    ),
                })
                return build_result(self._generate(messages))

        unrequired_tool_reprompts = 0

        while tool_calls < max_tool_calls:
            response = self._generate(messages)
            tool_call = parse_tool_call(response)
            required_tool = (
                required_tools[required_tool_index]
                if required_tool_index < len(required_tools)
                else None
            )

            if required_tool is not None and (
                tool_call is None or tool_call.get("tool") != required_tool
            ):
                if policy_reprompts >= max_policy_reprompts:
                    return build_result(
                        "I couldn't complete this request because I was unable to "
                        f"execute the required {required_tool} tool. "
                        "Please retry after the tool workflow issue is resolved."
                    )

                policy_reprompts += 1
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": (
                        f"Required workflow step: call the `{required_tool}` tool now. "
                        "Do not provide a final answer or call a different tool yet. "
                        "Respond ONLY with valid JSON shaped like "
                        '{"tool":"tool_name","arguments":{"key":"value"}}'
                    ),
                })
                continue

            if tool_call is None:
                return build_result(response)

            tool_name = tool_call["tool"]
            arguments = tool_call["arguments"]

            arguments_signature = json.dumps(
                arguments,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
            )
            call_identity = (tool_name, arguments_signature)

            if call_identity in executed_tool_calls:
                return build_result(
                    "I stopped because the agent attempted to repeat an identical "
                    "tool call. The previous attempt is already recorded in the "
                    "tool history, so no duplicate execution was performed."
                )

            if required_tool is None:
                if unrequired_tool_reprompts >= 1:
                    return build_result(
                        "I retrieved the required information but could not "
                        "produce a final answer without attempting unnecessary "
                        "tool calls."
                    )

                unrequired_tool_reprompts += 1
                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": (
                        "All required tool calls are complete. Do not call any "
                        "more tools. Provide the final natural-language answer "
                        "to the original question using the information already "
                        "available. Do not output tool-call JSON."
                    ),
                })
                continue

            executed_tool_calls.add(call_identity)

            tool_started = time.perf_counter()

            try:
                tool_result = self.registry.execute(
                    tool_name,
                    **arguments,
                )
                error = None
            except Exception as exc:
                tool_result = None
                error = f"{type(exc).__name__}: {exc}"

            tool_elapsed = time.perf_counter() - tool_started
            print(
                "[TOOL_TIMING] "
                f"tool={tool_name} "
                f"seconds={tool_elapsed:.2f} "
                f"failed={error is not None}",
                flush=True,
            )

            tool_calls += 1

            tool_history.append(
                {
                    "tool": tool_name,
                    "arguments": arguments,
                    "result": tool_result,
                    "error": error,
                }
            )

            if error is not None and tool_name == "rag_search":
                return build_result(
                    "I couldn't answer this from the internal knowledge base "
                    "because retrieval failed. I won't calculate from unavailable "
                    "or unsupported evidence."
                )

            # Validate RAG payloads again at the agent boundary.
            if error is None and tool_name == "rag_search":
                try:
                    if (
                        not isinstance(tool_result, dict)
                        or type(tool_result.get("found")) is not bool
                    ):
                        raise ValueError("Malformed RAG result payload.")

                    evidence = validate_evidence_records(
                        tool_result.get("results")
                    )

                    if tool_result["found"] is False and evidence:
                        raise ValueError(
                            "RAG reported no results but supplied evidence."
                        )

                except ValueError:
                    return build_result(
                        "I couldn't answer this from the internal knowledge base "
                        "because the RAG tool returned malformed evidence. "
                        "I won't calculate from unsupported evidence."
                    )

                if tool_result["found"] is False or not evidence:
                    return build_result(
                        "I couldn't answer this from the internal knowledge base because "
                        "no relevant evidence or usable source text was returned. "
                        "I won't calculate from an unsupported value."
                    )

            if (
                error is None
                and required_tool is not None
                and tool_name == required_tool
            ):
                required_tool_index += 1
                policy_reprompts = 0

            messages.append(
                {
                    "role": "assistant",
                    "content": response,
                }
            )

            if error is not None:
                result_text = json.dumps(
                    {
                        "tool": tool_name,
                        "error": error,
                    },
                    ensure_ascii=False,
                )
            else:
                result_text = format_tool_result(
                    tool_name,
                    tool_result,
                )

            if tool_calls >= max_tool_calls:
                if required_tool_index < len(required_tools):
                    remaining = " -> ".join(required_tools[required_tool_index:])
                    return build_result(
                        "I couldn't complete this request because the required "
                        f"tool workflow remains incomplete: {remaining}."
                    )

                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool execution result:\n"
                            + result_text
                            + "\n\n"
                            "The maximum number of tool calls has been reached. "
                            "Provide the best final answer to the original question "
                            "using only the information available so far."
                        ),
                    }
                )

                final_response = self._generate(messages)

                return build_result(final_response)

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool execution result:\n"
                        + result_text
                        + "\n\n"
                        "Continue solving the original question using the tool result above. "
                        "Treat returned source text as available evidence and inspect its "
                        "actual contents before deciding whether information is missing. "
                        "For category-specific counting, identify every distinct source-listed "
                        "item that belongs to the requested category, exclude items from "
                        "other categories, and use the resulting count in the calculation. "
                        "Do not claim that information is unavailable when the returned text "
                        "explicitly contains it. "
                        "For calculations, construct the calculator expression from the "
                        "retrieved evidence and the user's numerical values. Never use zero "
                        "as a substitute for an uncomputed or unknown count. "
                        "Cite the returned source filename in the final answer. "
                        "Cite PDF sources using [Source: filename.pdf, page N] when the retrieved "
                        "evidence includes page metadata. Cite TXT and Markdown sources using "
                        "their filename, such as [Source: filename]. Only cite sources and PDF pages "
                        "actually returned by rag_search. "
                        "State when the evidence is insufficient or conflicting. "
                        "Do not treat similarity scores as proof. "
                        "If another tool is required, respond ONLY with the tool-call JSON "
                        "format. Otherwise provide the final answer."
                    ),
                }
            )

        raise RuntimeError("Agent terminated unexpectedly.")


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
