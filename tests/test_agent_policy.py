import threading
import unittest
from pathlib import Path

from agents.core.qwen_agent import QwenAgent
from agents.tools.calculator import calculate


class FakeRegistry:
    def __init__(self, rag_result=None, rag_error=None):
        self.calls = []
        self.rag_error = rag_error
        self.rag_result = rag_result if rag_result is not None else {
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.82,
                "source": "guide.md",
                "chunk_id": 7,
                "text": "QLoRA uses 4-bit NF4.",
            }],
        }

    def list_tools(self):
        return []

    def execute(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if name == "rag_search":
            if self.rag_error is not None:
                raise self.rag_error
            return self.rag_result
        if name == "calculator":
            return calculate(kwargs["expression"])
        raise KeyError(name)


class FakeAgent(QwenAgent):
    def __init__(self, responses):
        self._inference_lock = threading.Lock()
        self.registry = FakeRegistry()
        self.responses = iter(responses)
        self.preexecute_required_rag = False

    def _tool_descriptions(self):
        return "[]"

    def _generate(self, messages):
        self.last_messages = messages
        return next(self.responses)


class TestAgentPolicy(unittest.TestCase):
    def test_adds_retrieved_source_when_model_omits_citation(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"QLoRA bit width"}}',
            "QLoRA uses 4-bit NF4 quantization.",
        ])

        result = agent.run(
            "According to the internal knowledge base, "
            "how many bits does QLoRA use?"
        )

        self.assertIn("QLoRA uses 4-bit NF4 quantization.", result["answer"])
        self.assertIn("[Source: guide.md]", result["answer"])

    def test_enforces_rag_then_calculator(self):
        agent = FakeAgent([
            "The answer is 16.",
            '{"tool":"calculator","arguments":{"expression":"4**2"}}',
            '{"tool":"rag_search","arguments":{"query":"QLoRA bit width"}}',
            "Four bits squared is 16.",
            '{"tool":"calculator","arguments":{"expression":"4^2"}}',
            "Final answer: 16.",
        ])

        result = agent.run(
            "According to the internal knowledge base, how many bits are used? "
            "Then square that number."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search", "calculator"],
        )
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["rag_search", "calculator"],
        )
        self.assertEqual(result["tool_history"][1]["result"], 16)
        self.assertIn("Final answer: 16.", result["answer"])
        self.assertIn("[Source: guide.md]", result["answer"])

    def test_rejects_unrequired_tool_after_rag_completion(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"QLoRA precision"}}',
            '{"tool":"calculator","arguments":{"expression":"4+4"}}',
            "QLoRA uses 4-bit NF4 quantization and BF16 compute precision. "
            "[Source: guide.md]",
        ])

        result = agent.run(
            "According to the internal knowledge base, "
            "what quantization and compute precision are used?"
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["rag_search"],
        )
        self.assertIn("BF16", result["answer"])
        self.assertIn("[Source: guide.md]", result["answer"])

    def test_stops_after_repeated_unrequired_tool_reprompt(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"QLoRA precision"}}',
            '{"tool":"calculator","arguments":{"expression":"4+4"}}',
            '{"tool":"calculator","arguments":{"expression":"5+5"}}',
        ])

        result = agent.run(
            "According to the internal knowledge base, "
            "what quantization and compute precision are used?"
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["rag_search"],
        )
        self.assertIn("could not", result["answer"].lower())
        self.assertIn("unnecessary", result["answer"].lower())


    def test_rag_execution_error_abstains_without_calculator(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"missing criterion"}}',
        ])
        agent.registry = FakeRegistry(
            rag_error=RuntimeError("retriever unavailable")
        )

        result = agent.run(
            "According to the internal knowledge base, how many criteria are listed? "
            "Multiply the count by 5.",
            max_tool_calls=1,
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            result["tool_history"][0]["error"],
            "RuntimeError: retriever unavailable",
        )
        self.assertIn("retrieval failed", result["answer"].lower())
        self.assertIn("won't calculate", result["answer"].lower())


    def test_fails_closed_when_rag_evidence_has_no_source_metadata(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"criteria"}}',
            '{"tool":"calculator","arguments":{"expression":"3*5"}}',
            "The answer is 15.",
        ])
        agent.registry = FakeRegistry(rag_result={
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.82,
                "chunk_id": 7,
                "text": "Three criteria were identified.",
            }],
        })

        result = agent.run(
            "According to the internal knowledge base, how many criteria are listed? "
            "Multiply the count by 5."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn("malformed", result["answer"].lower())
        self.assertIn("won't calculate", result["answer"].lower())


    def test_fails_safely_after_repeated_policy_violations(self):
        agent = FakeAgent([
            "The answer is 16.",
            "The answer is 16.",
            "The answer is 16.",
        ])

        result = agent.run("Calculate 4^2.")

        self.assertEqual(result["tool_calls"], 0)
        self.assertIn("unable to execute", result["answer"])
        self.assertEqual(agent.registry.calls, [])

    def test_does_not_calculate_when_rag_finds_no_evidence(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"missing criterion"}}',
            '{"tool":"calculator","arguments":{"expression":"3*5"}}',
            "The answer is 15.",
        ])
        agent.registry = FakeRegistry(rag_result={"found": False, "results": []})

        result = agent.run(
            "According to the internal knowledge base, how many criteria are listed? "
            "Multiply the count by 5."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn("no relevant evidence", result["answer"].lower())
        self.assertIn("won't calculate", result["answer"].lower())

    def test_fails_closed_when_rag_claims_found_but_results_are_empty(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"missing criterion"}}',
            '{"tool":"calculator","arguments":{"expression":"3*5"}}',
            "The answer is 15.",
        ])
        agent.registry = FakeRegistry(
            rag_result={"found": True, "results": []}
        )

        result = agent.run(
            "According to the internal knowledge base, how many criteria are listed? "
            "Multiply the count by 5."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn("usable source text", result["answer"].lower())
        self.assertIn("won't calculate", result["answer"].lower())

    def test_fails_closed_when_rag_results_have_no_text(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"missing criterion"}}',
            '{"tool":"calculator","arguments":{"expression":"3*5"}}',
            "The answer is 15.",
        ])
        agent.registry = FakeRegistry(
            rag_result={"found": True, "results": [{"score": 0.9, "source": "notes.md"}]}
        )

        result = agent.run(
            "According to the internal knowledge base, how many criteria are listed? "
            "Multiply the count by 5."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertIn("malformed evidence", result["answer"].lower())

    def test_rag_followup_instructs_model_to_cite_returned_sources(self):
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"QLoRA memory usage"}}',
            "QLoRA uses quantization and low-rank adapters. [Source: guide.md]",
        ])
        agent.registry = FakeRegistry(rag_result={
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.82,
                "source": "guide.md",
                "chunk_id": 7,
                "text": "QLoRA uses quantization and low-rank adapters.",
            }],
        })

        result = agent.run(
            "According to the internal knowledge base, how does QLoRA reduce memory?"
        )

        self.assertIn("[Source: guide.md]", result["answer"])
        system_prompt = agent.last_messages[0]["content"].lower()
        follow_up = agent.last_messages[-1]["content"].lower()
        self.assertIn("base factual claims on the returned source text", system_prompt)
        self.assertIn("similarity scores", system_prompt)
        self.assertIn("cite the returned source filename", follow_up)

    def test_counting_instruction_supports_source_grounded_multi_step_count(self):
        source_text = (
            "Generation quality can be evaluated using these three criteria:\n"
            "1. Factual grounding.\n"
            "2. Relevance.\n"
            "3. Whether the answer is supported by retrieved context."
        )
        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"RAG generation-quality criteria"}}',
            '{"tool":"calculator","arguments":{"expression":"3*5"}}',
            "There are three generation-quality criteria. 3 times 5 is 15. "
            "[Source: rag_systems.md]",
        ])
        agent.registry = FakeRegistry(rag_result={
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.9,
                "source": "rag_systems.md",
                "chunk_id": 8,
                "text": source_text,
            }],
        })

        result = agent.run(
            "According to the internal knowledge base, how many "
            "generation-quality criteria are listed for RAG? "
            "Multiply the count by 5."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search", "calculator"],
        )
        self.assertEqual(result["tool_history"][1]["result"], 15)
        self.assertIn("15", result["answer"])

        system_prompt = agent.last_messages[0]["content"].lower()
        self.assertIn("enumerate each distinct item explicitly", system_prompt)
        self.assertIn(
            "do not merge distinct criteria into fewer categories",
            system_prompt,
        )
        self.assertIn(
            "use the count supported by that enumeration in the calculator expression",
            system_prompt,
        )

        conversation_text = "\n".join(
            message.get("content", "") for message in agent.last_messages
        ).lower()
        self.assertIn("factual grounding", conversation_text)
        self.assertIn("relevance", conversation_text)
        self.assertIn(
            "whether the answer is supported by retrieved context",
            conversation_text,
        )

    def test_projection_module_count_supports_grounded_calculation(self):
        source_text = Path("rag/data/lora_qlora.md").read_text(
            encoding="utf-8"
        )

        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"LoRA target projection modules"}}',
            '{"tool":"calculator","arguments":{"expression":"4*3"}}',
            (
                "The four projection modules are q_proj, k_proj, v_proj, "
                "and o_proj. Four multiplied by 3 is 12. "
                "[Source: lora_qlora.md]"
            ),
        ])
        agent.registry = FakeRegistry(rag_result={
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.9,
                "source": "lora_qlora.md",
                "chunk_id": 1,
                "text": source_text,
            }],
        })

        result = agent.run(
            "The knowledge base lists the LoRA target projection modules. "
            "Count them and multiply the count by 3."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search", "calculator"],
        )
        self.assertEqual(
            agent.registry.calls[1][1]["expression"],
            "4*3",
        )
        self.assertEqual(result["tool_history"][1]["result"], 12)
        self.assertIn("12", result["answer"])
        self.assertIn("[Source: lora_qlora.md]", result["answer"])

        conversation_text = "\n".join(
            message.get("content", "") for message in agent.last_messages
        ).lower()

        for module in ("q_proj", "k_proj", "v_proj", "o_proj"):
            self.assertIn(module, conversation_text)

        system_prompt = agent.last_messages[0]["content"].lower()
        self.assertIn("enumerate each distinct item explicitly", system_prompt)
        self.assertIn(
            "use the count supported by that enumeration in the calculator expression",
            system_prompt,
        )

    def test_semantically_related_rag_result_is_forwarded_with_abstention_guidance(self):
        source_text = Path("rag/data/lora_qlora.md").read_text(encoding="utf-8")

        agent = FakeAgent([
            '{"tool":"rag_search","arguments":{"query":"original Qwen3 pretraining optimizer"}}',
            "The internal knowledge base does not contain information about "
            "the optimizer used for original Qwen3 pretraining.",
        ])
        agent.registry = FakeRegistry(rag_result={
            "found": True,
            "results": [{
                "rank": 1,
                "score": 0.386,
                "source": "lora_qlora.md",
                "chunk_id": 1,
                "text": source_text,
            }],
        })

        result = agent.run(
            "According to the internal knowledge base, which optimizer "
            "was used for original Qwen3 pretraining?"
        )

        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertIn("does not contain information", result["answer"].lower())

        conversation_text = "\n".join(
            message.get("content", "") for message in agent.last_messages
        )
        self.assertIn("QLoRA combines parameter-efficient fine-tuning", conversation_text)

        system_prompt = agent.last_messages[0]["content"].lower()
        follow_up = agent.last_messages[-1]["content"].lower()

        self.assertIn("similarity scores rank retrieval results", system_prompt)
        self.assertIn("does not answer the question", system_prompt)
        self.assertIn("state when the evidence is insufficient", follow_up)


    def test_preexecutes_required_rag_before_model_generation(self):
        agent = FakeAgent([
            "The RAG pipeline retrieves relevant project documents. "
            "[Source: guide.md]"
        ])
        agent.preexecute_required_rag = True

        result = agent.run(
            "According to the internal knowledge base, explain the RAG pipeline."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search"],
        )
        self.assertEqual(
            agent.registry.calls[0][1]["query"],
            "According to the internal knowledge base, explain the RAG pipeline.",
        )
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["rag_search"],
        )
        self.assertIn("[Source: guide.md]", result["answer"])
        self.assertEqual(len(agent.last_messages), 4)
        self.assertIn("QLoRA uses 4-bit NF4.", str(agent.last_messages))

    def test_preexecuted_rag_still_enforces_calculator_sequence(self):
        agent = FakeAgent([
            '{"tool":"calculator","arguments":{"expression":"4**2"}}',
            "Four bits squared is 16. [Source: guide.md]",
        ])
        agent.preexecute_required_rag = True

        result = agent.run(
            "According to the internal knowledge base, how many bits are used? "
            "Then square that number."
        )

        self.assertEqual(
            [name for name, _ in agent.registry.calls],
            ["rag_search", "calculator"],
        )
        self.assertEqual(result["tool_calls"], 2)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["rag_search", "calculator"],
        )
        self.assertEqual(result["tool_history"][1]["result"], 16)
        self.assertIn("16", result["answer"])
        self.assertIn("[Source: guide.md]", result["answer"])

    def test_general_question_can_be_answered_directly(self):
        agent = FakeAgent(["QLoRA uses low-rank adaptation and quantization."])

        result = agent.run("What is QLoRA and why is it useful?")

        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(agent.registry.calls, [])


    def test_rejects_malformed_or_contradictory_rag_payloads(self):
        valid_evidence = [{
            "rank": 1,
            "score": 0.82,
            "source": "guide.md",
            "chunk_id": 7,
            "text": "Three criteria are listed.",
        }]

        invalid_payloads = [
            {
                "found": "yes",
                "results": [],
            },
            {
                "found": False,
                "results": valid_evidence,
            },
        ]

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                agent = FakeAgent([
                    '{"tool":"rag_search","arguments":{"query":"criteria"}}',
                ])
                agent.registry = FakeRegistry(rag_result=payload)

                result = agent.run(
                    "According to the internal knowledge base, how many "
                    "criteria are listed? Multiply the count by 5."
                )

                self.assertEqual(result["tool_calls"], 1)
                self.assertEqual(
                    [name for name, _ in agent.registry.calls],
                    ["rag_search"],
                )
                self.assertIn("malformed", result["answer"].lower())
                self.assertIn("won't calculate", result["answer"].lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
