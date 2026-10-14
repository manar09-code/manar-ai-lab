import unittest

from agents.core.qwen_agent import QwenAgent
from agents.tools.calculator import calculate


class FakeRegistry:
    def __init__(self):
        self.calls = []

    def list_tools(self):
        return []

    def execute(self, name, **kwargs):
        self.calls.append((name, kwargs))
        if name == "rag_search":
            return {"found": True, "results": [{"text": "QLoRA uses 4-bit NF4."}]}
        if name == "calculator":
            return calculate(kwargs["expression"])
        raise KeyError(name)


class FakeAgent(QwenAgent):
    def __init__(self, responses):
        self.registry = FakeRegistry()
        self.responses = iter(responses)

    def _tool_descriptions(self):
        return "[]"

    def _generate(self, messages):
        return next(self.responses)


class TestAgentPolicy(unittest.TestCase):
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
        self.assertEqual(result["answer"], "Final answer: 16.")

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

    def test_general_question_can_be_answered_directly(self):
        agent = FakeAgent(["QLoRA uses low-rank adaptation and quantization."])

        result = agent.run("What is QLoRA and why is it useful?")

        self.assertEqual(result["tool_calls"], 0)
        self.assertEqual(agent.registry.calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
