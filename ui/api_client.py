import os

import httpx


class APIError(Exception):
    """Raised when the backend API returns an error."""


class APIClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 300.0,
    ):
        self.base_url = (
            base_url or os.getenv(
                "MANAR_API_URL",
                "http://127.0.0.1:8000",
            )
        ).rstrip("/")

        self.api_key = api_key or os.getenv("MANAR_API_KEY")

        if not self.api_key:
            raise APIError("MANAR_API_KEY is not configured.")

        self.timeout = timeout

    def _request(self, method: str, endpoint: str, **kwargs):
        headers = kwargs.pop("headers", {})
        headers["X-API-Key"] = self.api_key

        try:
            response = httpx.request(
                method,
                f"{self.base_url}{endpoint}",
                headers=headers,
                timeout=self.timeout,
                **kwargs,
            )
        except httpx.TimeoutException as exc:
            raise APIError("The backend request timed out.") from exc
        except httpx.RequestError as exc:
            raise APIError(
                "Cannot connect to the backend API."
            ) from exc

        if response.is_error:
            try:
                detail = response.json().get(
                    "detail",
                    response.text,
                )
            except ValueError:
                detail = response.text

            raise APIError(
                f"API error ({response.status_code}): {detail}"
            )

        if response.status_code == 204:
            return None

        return response.json()

    def health(self):
        return self._request("GET", "/health")

    def readiness(self):
        try:
            return self._request("GET", "/ready")
        except APIError as exc:
            if "503" in str(exc):
                return {
                    "status": "not_ready",
                    "agent_state": "initializing_or_unavailable",
                }
            raise

    def warmup(self):
        return self._request("POST", "/warmup")

    def list_conversations(self):
        return self._request("GET", "/conversations")

    def create_conversation(self, title: str | None = None):
        payload = {"title": title} if title else {}
        return self._request(
            "POST",
            "/conversations",
            json=payload,
        )

    def get_conversation(self, conversation_id: str):
        return self._request(
            "GET",
            f"/conversations/{conversation_id}",
        )

    def delete_conversation(self, conversation_id: str):
        return self._request(
            "DELETE",
            f"/conversations/{conversation_id}",
        )

    def send_message(
        self,
        question: str,
        conversation_id: str | None = None,
        max_tool_calls: int = 3,
    ):
        payload = {
            "question": question,
            "max_tool_calls": max_tool_calls,
            "conversation_id": conversation_id,
        }

        return self._request(
            "POST",
            "/agent",
            json=payload,
        )
