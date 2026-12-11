import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from api.main import app


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.original_key = os.environ.get("MANAR_API_KEY")
        os.environ["MANAR_API_KEY"] = "test-secret-key"
        self.client = TestClient(app)

    def tearDown(self):
        if self.original_key is None:
            os.environ.pop("MANAR_API_KEY", None)
        else:
            os.environ["MANAR_API_KEY"] = self.original_key

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ok",
                "service": "manar-ai-lab",
            },
        )

    def test_empty_question_rejected(self):
        response = self.client.post(
            "/agent",
            json={"question": ""},
            headers={"X-API-Key": "test-secret-key"},
        )

        self.assertEqual(response.status_code, 422)

    def test_max_tool_calls_rejects_non_integer_types(self):
        invalid_values = [True, "3", 2.5]

        for value in invalid_values:
            with self.subTest(value=value):
                with patch("api.main.get_agent") as get_agent:
                    get_agent.return_value.run.return_value = {
                        "answer": "Test answer",
                        "tool_used": None,
                        "tool_calls": 0,
                        "tool_history": [],
                        "generation_time_seconds": 0.0,
                        "peak_vram_gb": 0.0,
                    }

                    response = self.client.post(
                        "/agent",
                        json={
                            "question": "test",
                            "max_tool_calls": value,
                        },
                        headers={"X-API-Key": "test-secret-key"},
                    )

                    self.assertEqual(response.status_code, 422)
                    get_agent.assert_not_called()

    def test_valid_max_tool_calls_and_default(self):
        cases = [
            ({"question": "test", "max_tool_calls": 3}, 3),
            ({"question": "test"}, 3),
        ]

        for payload, expected_limit in cases:
            with self.subTest(payload=payload):
                with patch("api.main.get_agent") as get_agent:
                    get_agent.return_value.run.return_value = {
                        "answer": "Test answer",
                        "tool_used": None,
                        "tool_calls": 0,
                        "tool_history": [],
                        "generation_time_seconds": 0.0,
                        "peak_vram_gb": 0.0,
                    }

                    response = self.client.post(
                        "/agent",
                        json=payload,
                        headers={"X-API-Key": "test-secret-key"},
                    )

                    self.assertEqual(response.status_code, 200)
                    get_agent.return_value.run.assert_called_once_with(
                        "test",
                        max_tool_calls=expected_limit,
                    )

    def test_max_tool_calls_limit(self):
        response = self.client.post(
            "/agent",
            json={
                "question": "test",
                "max_tool_calls": 6,
            },
            headers={"X-API-Key": "test-secret-key"},
        )

        self.assertEqual(response.status_code, 422)

    def test_missing_api_key_rejected(self):
        response = self.client.post(
            "/agent",
            json={"question": "Hello"},
        )

        self.assertEqual(response.status_code, 401)

    def test_wrong_api_key_rejected(self):
        response = self.client.post(
            "/agent",
            json={"question": "Hello"},
            headers={"X-API-Key": "wrong-key"},
        )

        self.assertEqual(response.status_code, 401)


class TestAuthenticationConfiguration(unittest.TestCase):
    def test_missing_api_key_configuration_fails_closed(self):
        original_key = os.environ.pop("MANAR_API_KEY", None)

        try:
            client = TestClient(app)

            response = client.post(
                "/agent",
                json={"question": "Hello"},
            )

            self.assertEqual(response.status_code, 500)
            self.assertEqual(
                response.json()["detail"],
                "API authentication is not configured.",
            )
        finally:
            if original_key is not None:
                os.environ["MANAR_API_KEY"] = original_key


if __name__ == "__main__":
    unittest.main(verbosity=2)
