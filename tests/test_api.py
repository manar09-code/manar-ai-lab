import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api.main as api_main
from api.main import app
from memory.conversation_manager import ConversationManager
from memory.database import MemoryDatabase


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
                        conversation_history=[],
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




class TestReadiness(unittest.TestCase):
    def setUp(self):
        self.previous_agent = api_main._agent
        self.previous_state = getattr(
            api_main, "_agent_state", "not_initialized"
        )
        api_main._agent = None
        api_main._agent_state = "not_initialized"
        self.client = TestClient(app)

    def tearDown(self):
        api_main._agent = self.previous_agent
        api_main._agent_state = self.previous_state

    def test_readiness_is_unavailable_before_initialization(self):
        response = self.client.get("/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["status"], "not_ready")
        self.assertEqual(
            response.json()["agent_state"],
            "not_initialized",
        )

    def test_readiness_becomes_ready_after_initialization(self):
        with patch("api.main.QwenAgent", return_value=object()):
            api_main.get_agent()

        response = self.client.get("/ready")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ready")
        self.assertEqual(response.json()["agent_state"], "ready")

    def test_readiness_reports_failed_initialization(self):
        with patch(
            "api.main.QwenAgent",
            side_effect=RuntimeError("model loading failed"),
        ):
            with self.assertRaisesRegex(RuntimeError, "model loading failed"):
                api_main.get_agent()

        response = self.client.get("/ready")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["agent_state"], "failed")

    def test_readiness_reports_initializing_without_blocking(self):
        initialization_started = threading.Event()
        allow_initialization = threading.Event()

        def slow_initialization():
            initialization_started.set()
            if not allow_initialization.wait(timeout=3):
                raise TimeoutError("Test initialization timed out")
            return object()

        try:
            with patch(
                "api.main.QwenAgent",
                side_effect=slow_initialization,
            ):
                with ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(api_main.get_agent)

                    self.assertTrue(initialization_started.wait(timeout=3))

                    health_response = self.client.get("/health")
                    ready_response = self.client.get("/ready")

                    self.assertEqual(health_response.status_code, 200)
                    self.assertEqual(ready_response.status_code, 503)
                    self.assertEqual(
                        ready_response.json()["agent_state"],
                        "initializing",
                    )

                    allow_initialization.set()
                    future.result(timeout=3)

            ready_response = self.client.get("/ready")
            self.assertEqual(ready_response.status_code, 200)
            self.assertEqual(ready_response.json()["agent_state"], "ready")
        finally:
            allow_initialization.set()



class TestAgentInitialization(unittest.TestCase):
    def test_concurrent_initialization_creates_one_agent(self):
        previous_agent = api_main._agent
        previous_state = api_main._agent_state
        api_main._agent = None
        api_main._agent_state = "not_initialized"

        barrier = threading.Barrier(8)
        initialization_count = 0
        count_lock = threading.Lock()

        def create_agent():
            nonlocal initialization_count
            with count_lock:
                initialization_count += 1
            time.sleep(0.05)
            return object()

        try:
            with patch("api.main.QwenAgent", side_effect=create_agent):
                def request_agent():
                    barrier.wait(timeout=3)
                    return api_main.get_agent()

                with ThreadPoolExecutor(max_workers=8) as executor:
                    agents = list(executor.map(
                        lambda _: request_agent(),
                        range(8),
                    ))

            self.assertEqual(initialization_count, 1)
            self.assertTrue(all(agent is agents[0] for agent in agents))
        finally:
            api_main._agent = previous_agent
            api_main._agent_state = previous_state

class TestWarmup(unittest.TestCase):
    def setUp(self):
        self.original_key = os.environ.get("MANAR_API_KEY")
        os.environ["MANAR_API_KEY"] = "test-secret-key"

        self.previous_agent = api_main._agent
        self.previous_state = api_main._agent_state

        api_main._agent = None
        api_main._agent_state = "not_initialized"
        self.client = TestClient(app)

    def tearDown(self):
        if self.original_key is None:
            os.environ.pop("MANAR_API_KEY", None)
        else:
            os.environ["MANAR_API_KEY"] = self.original_key

        api_main._agent = self.previous_agent
        api_main._agent_state = self.previous_state

    def test_warmup_initializes_agent_and_marks_ready(self):
        with patch("api.main.QwenAgent", return_value=object()) as factory:
            response = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "ready",
                "service": "manar-ai-lab",
                "agent_state": "ready",
            },
        )
        factory.assert_called_once()

        readiness = self.client.get("/ready")
        self.assertEqual(readiness.status_code, 200)

    def test_repeated_warmup_reuses_initialized_agent(self):
        with patch("api.main.QwenAgent", return_value=object()) as factory:
            first = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )
            second = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        factory.assert_called_once()

    def test_failed_warmup_returns_503_and_keeps_readiness_unavailable(self):
        with patch(
            "api.main.QwenAgent",
            side_effect=RuntimeError("model loading failed"),
        ):
            response = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json()["detail"],
            "Agent initialization failed.",
        )

        readiness = self.client.get("/ready")
        self.assertEqual(readiness.status_code, 503)
        self.assertEqual(readiness.json()["agent_state"], "failed")

    def test_failed_warmup_can_be_retried(self):
        with patch(
            "api.main.QwenAgent",
            side_effect=[
                RuntimeError("temporary model loading failure"),
                object(),
            ],
        ) as factory:
            first = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )
            second = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )

        self.assertEqual(first.status_code, 503)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(api_main._agent_state, "ready")
        self.assertEqual(self.client.get("/ready").status_code, 200)
        self.assertEqual(factory.call_count, 2)

    def test_concurrent_warmup_requests_initialize_agent_once(self):
        workers = 6
        barrier = threading.Barrier(workers)
        initialization_started = threading.Event()
        allow_initialization = threading.Event()
        count_lock = threading.Lock()
        initialization_count = 0

        def create_agent():
            nonlocal initialization_count
            with count_lock:
                initialization_count += 1

            initialization_started.set()
            if not allow_initialization.wait(timeout=5):
                raise TimeoutError("Warm-up test initialization timed out")

            return object()

        def send_warmup():
            barrier.wait(timeout=5)
            with TestClient(app) as client:
                response = client.post(
                    "/warmup",
                    headers={"X-API-Key": "test-secret-key"},
                )
                return response.status_code

        try:
            with patch("api.main.QwenAgent", side_effect=create_agent) as factory:
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    futures = [
                        executor.submit(send_warmup)
                        for _ in range(workers)
                    ]

                    self.assertTrue(initialization_started.wait(timeout=5))
                    time.sleep(0.05)
                    allow_initialization.set()

                    statuses = [
                        future.result(timeout=10)
                        for future in futures
                    ]

            self.assertEqual(statuses, [200] * workers)
            self.assertEqual(initialization_count, 1)
            factory.assert_called_once()
            self.assertEqual(self.client.get("/ready").status_code, 200)
        finally:
            allow_initialization.set()


    def test_warmup_rejects_missing_api_key(self):
        with patch("api.main.get_agent") as get_agent:
            response = self.client.post("/warmup")

        self.assertEqual(response.status_code, 401)
        get_agent.assert_not_called()

    def test_warmup_fails_closed_when_api_key_is_not_configured(self):
        os.environ.pop("MANAR_API_KEY", None)

        with patch("api.main.get_agent") as get_agent:
            response = self.client.post(
                "/warmup",
                headers={"X-API-Key": "test-secret-key"},
            )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "API authentication is not configured.",
        )
        get_agent.assert_not_called()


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


class TestConversationAPI(unittest.TestCase):
    def setUp(self):
        self.original_key = os.environ.get("MANAR_API_KEY")
        os.environ["MANAR_API_KEY"] = "test-secret-key"

        self.temp_dir = tempfile.TemporaryDirectory()
        database_path = Path(self.temp_dir.name) / "test_conversations.db"

        self.manager = ConversationManager(
            MemoryDatabase(database_path)
        )

        self.original_manager = api_main._conversation_manager
        api_main._conversation_manager = self.manager

        self.client = TestClient(app)

    def tearDown(self):
        api_main._conversation_manager = self.original_manager

        if self.original_key is None:
            os.environ.pop("MANAR_API_KEY", None)
        else:
            os.environ["MANAR_API_KEY"] = self.original_key

        self.temp_dir.cleanup()

    def test_conversation_crud_endpoints(self):
        headers = {"X-API-Key": "test-secret-key"}

        created = self.client.post(
            "/conversations",
            json={"title": "Integration test"},
            headers=headers,
        )

        self.assertEqual(created.status_code, 200)
        conversation_id = created.json()["id"]

        listed = self.client.get("/conversations", headers=headers)
        self.assertEqual(listed.status_code, 200)
        self.assertTrue(
            any(item["id"] == conversation_id for item in listed.json())
        )

        detail = self.client.get(
            f"/conversations/{conversation_id}",
            headers=headers,
        )
        self.assertEqual(detail.status_code, 200)
        self.assertEqual(detail.json()["title"], "Integration test")

        deleted = self.client.delete(
            f"/conversations/{conversation_id}",
            headers=headers,
        )
        self.assertEqual(deleted.status_code, 200)

        missing = self.client.get(
            f"/conversations/{conversation_id}",
            headers=headers,
        )
        self.assertEqual(missing.status_code, 404)

    def test_agent_conversation_persistence_and_isolation(self):
        headers = {"X-API-Key": "test-secret-key"}

        first_id = self.manager.create_conversation()
        second_id = self.manager.create_conversation()

        mock_result = {
            "answer": "Test answer",
            "tool_used": None,
            "tool_calls": 0,
            "tool_history": [],
            "generation_time_seconds": 0.01,
            "peak_vram_gb": 0.0,
        }

        with patch("api.main.get_agent") as mock_get_agent:
            mock_agent = mock_get_agent.return_value
            mock_agent.run.return_value = mock_result

            first_response = self.client.post(
                "/agent",
                json={
                    "question": "First conversation question",
                    "conversation_id": first_id,
                },
                headers=headers,
            )
            self.assertEqual(first_response.status_code, 200)

            second_response = self.client.post(
                "/agent",
                json={
                    "question": "Second conversation question",
                    "conversation_id": second_id,
                },
                headers=headers,
            )
            self.assertEqual(second_response.status_code, 200)

            follow_up = self.client.post(
                "/agent",
                json={
                    "question": "First conversation follow-up",
                    "conversation_id": first_id,
                },
                headers=headers,
            )
            self.assertEqual(follow_up.status_code, 200)

        calls = mock_agent.run.call_args_list

        self.assertEqual(calls[0].kwargs["conversation_history"], [])
        self.assertEqual(calls[1].kwargs["conversation_history"], [])
        self.assertEqual(
            len(calls[2].kwargs["conversation_history"]),
            2,
        )
        self.assertEqual(
            calls[2].kwargs["conversation_history"][0]["content"],
            "First conversation question",
        )
        self.assertEqual(
            calls[2].kwargs["conversation_history"][1]["content"],
            "Test answer",
        )

        self.assertEqual(len(self.manager.get_history(first_id)), 4)
        self.assertEqual(len(self.manager.get_history(second_id)), 2)

    def test_agent_rejects_unknown_conversation(self):
        response = self.client.post(
            "/agent",
            json={
                "question": "Hello",
                "conversation_id": "nonexistent-conversation",
            },
            headers={"X-API-Key": "test-secret-key"},
        )

        self.assertEqual(response.status_code, 404)


if __name__ == "__main__":
    unittest.main(verbosity=2)
