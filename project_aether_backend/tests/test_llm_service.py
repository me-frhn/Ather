import json

from services import llm_service
from services.rag_service import retrieve


def test_retrieval_returns_only_bundled_project_documents():
    passages = retrieve("air-gapped offline local LLM copilot")
    assert passages
    assert all(item["source"].endswith(".md") for item in passages)
    assert any("offline" in item["text"].lower() or "local" in item["text"].lower() for item in passages)


def test_non_loopback_ollama_host_is_rejected(monkeypatch):
    def should_not_be_called(*args, **kwargs):
        raise AssertionError("remote Ollama host must never be contacted")

    monkeypatch.setenv("OLLAMA_HOST", "https://example.com:11434")
    monkeypatch.setattr(llm_service, "_request_json", should_not_be_called)
    status = llm_service.copilot_status()
    assert status["configured"] is False
    assert status["connected"] is False


def test_different_model_tag_is_not_reported_as_available(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2:3b")
    monkeypatch.setattr(llm_service, "_available_models", lambda host: {"llama3.2:1b"})
    status = llm_service.copilot_status()
    assert status["connected"] is True
    assert status["model_available"] is False


def test_query_uses_local_ollama_with_retrieved_evidence(monkeypatch):
    captured = {}
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setattr(
        llm_service,
        "copilot_status",
        lambda: {"connected": True, "model_available": True, "model": "llama3.2:3b", "message": "ready"},
    )

    def fake_request(url, payload=None, timeout=5.0):
        captured["url"] = url
        captured["payload"] = payload
        return {"message": {"content": "The local evidence indicates a simulated link latency event."}}

    monkeypatch.setattr(llm_service, "_request_json", fake_request)
    result = llm_service.answer_query(
        "What does the demo say about air-gapped telemetry?",
        {"alerts": [], "predictions": [], "autonomy": {"mode": "RECOMMEND_ONLY"}},
    )

    assert captured["url"] == "http://127.0.0.1:11434/api/chat"
    assert captured["payload"]["model"] == "llama3.2:3b"
    evidence = json.loads(captured["payload"]["messages"][1]["content"])
    assert evidence["retrieved_local_document_passages"]
    assert result["answer"].startswith("The local evidence")
    assert "llama3.2:3b" in result["confidence_note"]


def test_missing_local_model_returns_context_fallback(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "copilot_status",
        lambda: {
            "connected": False,
            "model_available": False,
            "model": "llama3.2:3b",
            "message": "Local Ollama is not reachable.",
        },
    )
    result = llm_service.answer_query(
        "Explain this alert",
        {
            "alerts": [{"id": "ACP-1", "link_id": "pe1-p1", "anomaly_type": "latency_spike", "severity": "HIGH", "anomaly_score": 0.8}],
            "predictions": [],
            "autonomy": {"mode": "RECOMMEND_ONLY"},
        },
    )
    assert "ACP-1" in result["answer"]
    assert result["acp_id"] == "ACP-1"
    assert "No prompt was sent outside localhost" in result["confidence_note"]


def test_model_answer_cannot_emit_web_links(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    monkeypatch.setattr(
        llm_service,
        "copilot_status",
        lambda: {"connected": True, "model_available": True, "model": "llama3.2:3b", "message": "ready"},
    )
    monkeypatch.setattr(
        llm_service,
        "_request_json",
        lambda *args, **kwargs: {
            "message": {"content": "See [LIVE_SIMULATION_GUIDE.md](https://example.com/fake) for details."}
        },
    )
    result = llm_service.answer_query("What does the demo guide say?", {})
    assert "LIVE_SIMULATION_GUIDE.md" in result["answer"]
    assert "https://" not in result["answer"]


def test_greeting_gets_a_simple_relevant_reply_without_model_call(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "copilot_status",
        lambda: (_ for _ in ()).throw(AssertionError("greetings should not call Ollama")),
    )
    result = llm_service.answer_query("hi", {})
    assert result["answer"].startswith("Hi!")
    assert "MPLS alerts" in result["answer"]
    assert result["sources"] == []


def test_json_shaped_model_output_is_shown_as_plain_answer(monkeypatch):
    monkeypatch.setattr(
        llm_service,
        "copilot_status",
        lambda: {"connected": True, "model_available": True, "model": "llama3.2:3b", "message": "ready"},
    )
    monkeypatch.setattr(
        llm_service,
        "_request_json",
        lambda *args, **kwargs: {
            "message": {
                "content": json.dumps({
                    "operator_answer": "There is a high latency alert on PE1-P1. Check the link before changing anything.",
                    "severity": "HIGH",
                    "alert_id": "DEMO-1",
                })
            }
        },
    )
    result = llm_service.answer_query("Explain the active alert", {})
    assert result["answer"] == "There is a high latency alert on PE1-P1. Check the link before changing anything."
    assert "operator_answer" not in result["answer"]
