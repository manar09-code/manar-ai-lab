import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import api.main as api_main


class TestOptionalAdapterConfiguration(unittest.TestCase):
    def setUp(self):
        self.previous_agent = api_main._agent
        self.previous_state = api_main._agent_state
        self.original_path = os.environ.pop("QWEN_ADAPTER_PATH", None)
        api_main._agent = None
        api_main._agent_state = "not_initialized"

    def tearDown(self):
        api_main._agent = self.previous_agent
        api_main._agent_state = self.previous_state
        os.environ.pop("QWEN_ADAPTER_PATH", None)
        if self.original_path is not None:
            os.environ["QWEN_ADAPTER_PATH"] = self.original_path

    def test_unset_path_loads_base_model(self):
        with patch("api.main.QwenAgent", return_value=object()) as factory:
            api_main.get_agent()
        factory.assert_called_once_with()

    def test_valid_path_loads_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text("{}")
            (adapter / "adapter_model.safetensors").write_bytes(b"test")
            os.environ["QWEN_ADAPTER_PATH"] = directory

            with patch("api.main.QwenAgent", return_value=object()) as factory:
                api_main.get_agent()

            factory.assert_called_once_with(
                adapter_path=str(adapter.resolve())
            )

    def test_invalid_adapter_paths_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing = root / "missing"
            no_config = root / "no-config"
            no_weights = root / "no-weights"
            no_config.mkdir()
            no_weights.mkdir()
            (no_weights / "adapter_config.json").write_text("{}")

            cases = [
                (missing, "existing directory"),
                (no_config, "adapter_config.json"),
                (no_weights, "adapter weights"),
            ]

            for path, message in cases:
                with self.subTest(path=path.name):
                    os.environ["QWEN_ADAPTER_PATH"] = str(path)
                    with patch("api.main.QwenAgent") as factory:
                        with self.assertRaisesRegex(FileNotFoundError, message):
                            api_main.get_agent()
                    factory.assert_not_called()
                    self.assertIsNone(api_main._agent)
                    self.assertEqual(api_main._agent_state, "failed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
