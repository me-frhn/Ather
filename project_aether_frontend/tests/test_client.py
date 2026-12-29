from types import SimpleNamespace

from api.client import AetherClient


class FakeResponse:
    content = b'{"answer":"local answer"}'

    def raise_for_status(self):
        return None

    def json(self):
        return {"answer": "local answer"}


def test_copilot_query_uses_chat_timeout(monkeypatch):
    call = {}

    def fake_post(url, json, timeout):
        call.update(url=url, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("api.client.requests.post", fake_post)
    settings = SimpleNamespace(
        API_URL="http://127.0.0.1:8000",
        MOCK_MODE=False,
        REQUEST_TIMEOUT=8,
        CHAT_TIMEOUT=180,
    )

    result = AetherClient(settings).query("Explain the active alert")

    assert result.ok
    assert call["url"] == "http://127.0.0.1:8000/api/query"
    assert call["timeout"] == 180
