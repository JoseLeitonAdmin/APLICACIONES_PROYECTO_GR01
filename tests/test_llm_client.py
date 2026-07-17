from __future__ import annotations

from app.config.models import LlmConfig
from app.llm.client import LlmClient
from app.llm.models import LlmRequest


def test_llm_client_uses_json_only_summary() -> None:
    response = LlmClient(LlmConfig(provider="groq", enabled=False)).analyze(
        LlmRequest(summary={"detections": [1], "events": [1], "alerts": [1, 2]})
    )
    assert "2 alertas" in response.analysis
    assert "1 detecciones" in response.analysis


def test_llm_client_gemini_disabled() -> None:
    response = LlmClient(LlmConfig(provider="gemini", enabled=False)).analyze(
        LlmRequest(summary={"detections": [1], "events": [1], "alerts": [1, 2]})
    )
    assert "Analisis local (disabled)" in response.analysis

