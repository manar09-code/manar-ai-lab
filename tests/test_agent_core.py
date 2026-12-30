import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from agents.core.protocol import parse_tool_call
from agents.core.rag_evidence import validate_evidence_records
from agents.core.qwen_agent import QwenAgent
from agents.core.tool_registry import Tool, ToolRegistry
from agents.tools.calculator import calculate


class FakeRegistry:
    def __init__(self):
        self.calls = []

    def list_tools(self):
        return []

    def execute(self, name, **kwargs):
        self.calls.append((name, kwargs))

        if name == "calculator":
            return calculate(kwargs["expression"])

        if name == "failing_tool":
            raise ValueError("intentional tool failure")

        raise KeyError(f"Unknown tool: {name}")


class FakeAgent(QwenAgent):
    def __init__(self, responses):
        self.registry = FakeRegistry()
        self.responses = iter(responses)
        self._inference_lock = threading.Lock()
        self.generated_messages = []

    def _tool_descriptions(self):
        return "[]"

    def _generate(self, messages):
        self.generated_messages.append(
            [dict(message) for message in messages]
        )
        return next(self.responses)


class ConcurrentFakeAgent(QwenAgent):
    def __init__(self):
        self.registry = FakeRegistry()
        self._inference_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self.active_generations = 0
        self.max_active_generations = 0

    def _tool_descriptions(self):
        return "[]"

    def _generate(self, messages):
        with self._state_lock:
            self.active_generations += 1
            self.max_active_generations = max(
                self.max_active_generations,
                self.active_generations,
            )
        try:
            time.sleep(0.05)
            return "Completed safely."
        finally:
            with self._state_lock:
                self.active_generations -= 1


class TestProtocol(unittest.TestCase):
    def test_direct_json_tool_call(self):
        result = parse_tool_call(
            '{"tool":"calculator","arguments":{"expression":"4*4"}}'
        )
        self.assertEqual(
            result,
            {
                "tool": "calculator",
                "arguments": {"expression": "4*4"},
            },
        )

    def test_embedded_json_tool_call(self):
        result = parse_tool_call(
            'Use the calculator:\n'
            '{"tool":"calculator","arguments":{"expression":"4*4"}}'
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["tool"], "calculator")

    def test_invalid_tool_call(self):
        self.assertIsNone(parse_tool_call("not a tool call"))


    def test_rejects_empty_and_malformed_json_payloads(self):
        invalid_inputs = [
            "",
            "   ",
            "{invalid json}",
            "[]",
            '{"arguments":{"expression":"4*4"}}',
            '{"tool":123,"arguments":{"expression":"4*4"}}',
            '{"tool":"calculator","arguments":"4*4"}',
        ]

        for raw_input in invalid_inputs:
            with self.subTest(raw_input=raw_input):
                self.assertIsNone(parse_tool_call(raw_input))


class TestRagEvidence(unittest.TestCase):
    def test_rejects_non_list_evidence_records(self):
        for records in (None, {}, "evidence", ()):
            with self.subTest(records=records):
                with self.assertRaisesRegex(
                    ValueError,
                    "must return a list",
                ):
                    validate_evidence_records(records)

    def test_rejects_integer_score_that_cannot_convert_to_float(self):
        record = {
            "rank": 1,
            "score": 10 ** 10000,
            "source": "guide.md",
            "chunk_id": 0,
            "text": "Valid evidence text.",
        }

        with self.assertRaisesRegex(
            ValueError,
            "invalid similarity score",
        ):
            validate_evidence_records([record])

    def test_preserves_document_metadata(self):
        record = {
            "rank": 1,
            "score": 0.91,
            "source": "report.pdf",
            "chunk_id": 4,
            "document_id": "sha256:test-document",
            "document_type": "pdf",
            "chunk_index": 2,
            "page_number": 3,
            "text": "Evidence from page three.",
        }

        result = validate_evidence_records([record])

        self.assertEqual(len(result), 1)

        for field in (
            "document_id",
            "document_type",
            "chunk_index",
            "page_number",
        ):
            self.assertEqual(result[0][field], record[field])

    def test_accepts_null_page_number(self):
        record = {
            "rank": 1,
            "score": 0.91,
            "source": "notes.txt",
            "chunk_id": 0,
            "document_type": "txt",
            "page_number": None,
            "text": "Text document evidence.",
        }

        result = validate_evidence_records([record])

        self.assertIsNone(result[0]["page_number"])

    def test_rejects_invalid_page_numbers(self):
        record = {
            "rank": 1,
            "score": 0.91,
            "source": "report.pdf",
            "chunk_id": 0,
            "page_number": 3,
            "text": "Evidence.",
        }

        for page_number in (0, -1, True, 1.5, "3"):
            with self.subTest(page_number=page_number):
                invalid_record = {
                    **record,
                    "page_number": page_number,
                }

                with self.assertRaisesRegex(ValueError, "invalid page number"):
                    validate_evidence_records([invalid_record])
    def test_rejects_non_sequential_ranks(self):
        record = {
            "rank": 2,
            "score": 0.9,
            "source": "a.md",
            "chunk_id": 0,
            "text": "Evidence.",
        }
        with self.assertRaisesRegex(ValueError, "sequential rank"):
            validate_evidence_records([record])

    def test_rejects_duplicate_chunk_ids(self):
        record = {
            "rank": 1,
            "score": 0.9,
            "source": "a.md",
            "chunk_id": 0,
            "text": "Evidence.",
        }
        with self.assertRaisesRegex(ValueError, "duplicate chunk ID"):
            validate_evidence_records([record, {**record, "rank": 2}])

    def test_rejects_malformed_document_types(self):
        for invalid_type in ([], {}, 123, True):
            record = {
                "rank": 1,
                "score": 0.9,
                "source": "report.pdf",
                "chunk_id": 0,
                "document_type": invalid_type,
                "text": "Evidence.",
            }
            with self.subTest(document_type=invalid_type):
                with self.assertRaisesRegex(ValueError, "unsupported document type"):
                    validate_evidence_records([record])
    def test_enforces_document_page_consistency(self):
        record = {
            "rank": 1,
            "score": 0.9,
            "source": "report.pdf",
            "chunk_id": 0,
            "document_type": "pdf",
            "text": "Evidence.",
        }
        with self.assertRaisesRegex(ValueError, "page number for PDF"):
            validate_evidence_records([record])

        txt_record = {
            **record,
            "source": "notes.txt",
            "document_type": "txt",
            "page_number": None,
        }
        self.assertEqual(len(validate_evidence_records([txt_record])), 1)

class TestCalculator(unittest.TestCase):
    def test_calculation(self):
        self.assertEqual(calculate("12 * 5"), 60)

    def test_rejects_unsupported_expression(self):
        with self.assertRaises(ValueError):
            calculate("2 + unknown")


class TestToolRegistry(unittest.TestCase):
    def test_successful_tool_execution(self):
        result = self.registry.execute(
            "calculator",
            expression="2 + 2",
        )
        self.assertEqual(result, 4)

    def test_rejects_duplicate_tool_registration(self):
        calculator = self.registry.get("calculator")
        with self.assertRaisesRegex(ValueError, "already registered"):
            self.registry.register(calculator)

    def test_lists_registered_tools(self):
        tools = self.registry.list_tools()
        names = [tool.name for tool in tools]
        self.assertIn("calculator", names)
        self.assertIn("rag_search", names)

    def test_rejects_non_string_argument(self):
        with self.assertRaisesRegex(TypeError, "must be a string"):
            self.registry.execute("calculator", expression=123)

    def setUp(self):
        from agents.core.register_tools import create_registry

        self.registry = create_registry()

    def test_missing_argument(self):
        with self.assertRaises(ValueError):
            self.registry.execute("calculator")

    def test_unknown_tool(self):
        with self.assertRaises(KeyError):
            self.registry.execute("unknown", value="x")

    def test_unexpected_argument(self):
        with self.assertRaises(ValueError):
            self.registry.execute(
                "calculator",
                expression="2 + 2",
                extra="value",
            )

    def test_rag_top_k_limit(self):
        with self.assertRaises(ValueError):
            self.registry.execute(
                "rag_search",
                query="QLoRA",
                top_k=20,
            )

    def test_rag_top_k_type(self):
        with self.assertRaises(TypeError):
            self.registry.execute(
                "rag_search",
                query="QLoRA",
                top_k="3",
            )


class TestAgent(unittest.TestCase):

    def test_conversation_history_is_passed_to_model(self):
        agent = FakeAgent(["I asked about Python."])

        history = [
            {"role": "user", "content": "What is Python?"},
            {"role": "assistant", "content": "Python is a programming language."},
        ]

        result = agent.run(
            "What did I ask?",
            conversation_history=history,
        )

        messages = agent.generated_messages[0]

        self.assertEqual(messages[1:3], history)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(messages[-1]["content"], "What did I ask?")
        self.assertEqual(result["answer"], "I asked about Python.")

    def test_conversation_history_uses_only_latest_ten_messages(self):
        agent = FakeAgent(["History received."])

        history = [
            {
                "role": "user" if index % 2 == 0 else "assistant",
                "content": f"Message {index}",
            }
            for index in range(12)
        ]

        agent.run(
            "Continue our conversation.",
            conversation_history=history,
        )

        messages = agent.generated_messages[0]

        self.assertEqual(messages[1:11], history[-10:])
        self.assertEqual(len(messages), 12)

    def test_conversation_history_rejects_non_list(self):
        agent = FakeAgent(["unused"])

        with self.assertRaisesRegex(
            ValueError,
            "conversation_history must be a list",
        ):
            agent.run(
                "Test",
                conversation_history="invalid history",
            )

    def test_run_and_direct_generation_do_not_overlap(self):
        agent = ConcurrentFakeAgent()
        barrier = threading.Barrier(8)

        def invoke(index):
            barrier.wait(timeout=3)
            if index % 2:
                return agent.generate_direct("Say hello.")
            return agent.run("Say hello.")

        with ThreadPoolExecutor(max_workers=8) as executor:
            results = list(executor.map(invoke, range(8)))

        self.assertEqual(len(results), 8)
        self.assertEqual(agent.max_active_generations, 1)

    def test_direct_answer(self):
        agent = FakeAgent(["The answer is 42."])

        result = agent.run("What is the answer?")

        self.assertEqual(result["answer"], "The answer is 42.")
        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(result["tool_used"], None)

    def test_single_tool_call(self):
        agent = FakeAgent(
            [
                '{"tool":"calculator","arguments":{"expression":"12*5"}}',
                "The result is 60.",
            ]
        )

        result = agent.run("Calculate 12*5")

        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(result["tool_used"], "calculator")
        self.assertEqual(result["tool_history"][0]["result"], 60)
        self.assertEqual(result["answer"], "The result is 60.")

    def test_rejects_extra_calculator_step_after_required_step(self):
        agent = FakeAgent(
            [
                '{"tool":"calculator","arguments":{"expression":"4*4"}}',
                '{"tool":"calculator","arguments":{"expression":"16+2"}}',
                "The first calculation result is 16.",
            ]
        )

        result = agent.run("Calculate 4*4.", max_tool_calls=3)

        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [item["tool"] for item in result["tool_history"]],
            ["calculator"],
        )
        self.assertEqual(
            [item["result"] for item in result["tool_history"]],
            [16],
        )
        self.assertEqual(result["answer"], "The first calculation result is 16.")

    def test_repeated_identical_tool_call_is_not_executed_twice(self):
        agent = FakeAgent([
            '{"tool":"calculator","arguments":{"expression":"12*5"}}',
            '{"tool":"calculator","arguments":{"expression":"12*5"}}',
            "The result is 60.",
        ])

        result = agent.run("Calculate 12*5.", max_tool_calls=3)

        self.assertEqual(len(agent.registry.calls), 1)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(len(result["tool_history"]), 1)
        self.assertEqual(result["tool_history"][0]["result"], 60)
        self.assertIn("identical tool call", result["answer"].lower())


    def test_repeated_failed_tool_call_is_not_retried(self):
        call = '{"tool":"calculator","arguments":{"expression":"1/0"}}'
        agent = FakeAgent([
            call,
            call,
            "The operation could not be completed.",
        ])

        result = agent.run("Calculate 1/0.", max_tool_calls=3)

        self.assertEqual(len(agent.registry.calls), 1)
        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(len(result["tool_history"]), 1)
        self.assertEqual(
            result["tool_history"][0]["error"],
            "ZeroDivisionError: division by zero",
        )
        self.assertIn("identical tool call", result["answer"].lower())


    def test_max_tool_call_limit(self):
        agent = FakeAgent(
            [
                '{"tool":"calculator","arguments":{"expression":"1+1"}}',
                "Maximum reached.",
            ]
        )

        result = agent.run("Keep calculating.", max_tool_calls=1)

        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            [item["result"] for item in result["tool_history"]],
            [2],
        )
        self.assertEqual(result["answer"], "Maximum reached.")

    def test_tool_error_is_captured(self):
        agent = FakeAgent(
            [
                '{"tool":"calculator","arguments":{"expression":"1/0"}}',
            ]
        )

        result = agent.run("Calculate 1/0.", max_tool_calls=1)

        self.assertEqual(result["tool_calls"], 1)
        self.assertEqual(
            result["tool_history"][0]["error"],
            "ZeroDivisionError: division by zero",
        )
        self.assertIsNone(result["tool_history"][0]["result"])

    def test_invalid_max_tool_calls(self):
        agent = FakeAgent(["unused"])

        with self.assertRaises(ValueError):
            agent.run("Test", max_tool_calls=0)

        with self.assertRaises(ValueError):
            agent.run("Test", max_tool_calls=-1)

        with self.assertRaises(ValueError):
            agent.run("Test", max_tool_calls="3")

        with self.assertRaises(ValueError):
            agent.run("Test", max_tool_calls=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
