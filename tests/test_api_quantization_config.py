import os
import unittest
from unittest.mock import patch

import api.main as api_main


class TestAPIQuantizationConfig(unittest.TestCase):
    def setUp(self):
        self.original_agent = api_main._agent
        self.original_state = api_main._agent_state
        api_main._agent = None
        api_main._agent_state = "not_initialized"

    def tearDown(self):
        api_main._agent = self.original_agent
        api_main._agent_state = self.original_state

    def test_default_loading_keeps_existing_behavior(self):
        with patch.dict(os.environ, {"QWEN_LOAD_IN_4BIT": "false"}):
            with patch.object(
                api_main, "configured_adapter_path", return_value=None
            ):
                with patch.object(api_main, "QwenAgent") as factory:
                    api_main.get_agent()
                    factory.assert_called_once_with()

    def test_four_bit_loading_without_adapter(self):
        with patch.dict(os.environ, {"QWEN_LOAD_IN_4BIT": "true"}):
            with patch.object(
                api_main, "configured_adapter_path", return_value=None
            ):
                with patch.object(api_main, "QwenAgent") as factory:
                    api_main.get_agent()
                    factory.assert_called_once_with(quantized=True)

    def test_four_bit_loading_with_adapter(self):
        adapter_path = "/tmp/test-adapter"

        with patch.dict(os.environ, {"QWEN_LOAD_IN_4BIT": "true"}):
            with patch.object(
                api_main,
                "configured_adapter_path",
                return_value=adapter_path,
            ):
                with patch.object(api_main, "QwenAgent") as factory:
                    api_main.get_agent()
                    factory.assert_called_once_with(
                        adapter_path=adapter_path,
                        quantized=True,
                    )


if __name__ == "__main__":
    unittest.main()
