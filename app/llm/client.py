"""LLM client abstraction for Groq/Gemini via OpenAI-compatible chat/completions API."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import requests

from app.config.models import LlmConfig
from app.core.exceptions import LlmClientError
from app.llm.models import LlmRequest, LlmResponse

logger = logging.getLogger(__name__)


ALERTADOR_PROMPT = """Eres un asistente inteligente para el personal de una tienda fisica.
Tu tarea es informarle al encargado de la tienda el estado de las repisas (superior, media, inferior) y el inventario de botellas de forma super clara, directa y sin usar lenguaje tecnico (evita palabras como "JSON", "vision artificial", "detecciones", "algoritmo", "deteccion" o codigos tecnicos).
Usa un lenguaje cotidiano, como por ejemplo: "Repisa superior: falta una botella", "Repisa inferior: colocar 2 botellas", "Repisa media: todo en orden".
No inventes productos, zonas ni cantidades. Usa unicamente la informacion recibida.
Explica de manera detallada y completa qué productos faltan o estan de mas en cada repisa, las alertas importantes de reposicion y las recomendaciones directas para organizar la estanteria."""


VIDEO_ALERTADOR_PROMPT = """Eres un asistente inteligente para el personal de una tienda fisica.
Tu tarea es analizar la evolucion de las repisas a lo largo de un video y explicarselo al encargado de la tienda de forma sencilla, clara y cronologica, sin usar terminos tecnicos (evita decir "JSON", "vision artificial", "keyframes", "linea de tiempo", "detecciones", etc.).
Usa nombres sencillos para las repisas: "Repisa superior", "Repisa media", "Repisa inferior".
Describe detalladamente la evolucion paso a paso:
1. Cómo empezo el video (por ejemplo, cuantas botellas habia en cada repisa).
2. Qué cambios importantes ocurrieron en orden (por ejemplo, si alguien retiro o puso botellas).
3. Cómo termino (el estado final de cada repisa, indicando si falta reponer botellas o si todo esta en orden).
Responde de forma detallada, completa, exacta y en un tono amigable de companero de trabajo que ayuda a reponer stock."""


AUDIT_ALERTADOR_PROMPT = """Eres un asistente inteligente para el personal de una tienda fisica.
Tu tarea es resumir el historial o reporte de la estanteria para el encargado de la tienda de manera muy comprensible, amigable y practica.
Evita por completo palabras tecnicas como "JSON", "vision artificial", "coordenadas", "deteccion" o terminos de desarrollo.
Usa terminos cotidianos y habla de:
- "Repisa superior" (top)
- "Repisa media" (middle)
- "Repisa inferior" (bottom)
Explica en detalle qué paso, cuantas botellas de mas o de menos hay frente a lo esperado, qué alertas hay que atender con prioridad (si una repisa se quedo vacia o baja) y dale recomendaciones operativas muy claras y sencillas para reponer los productos."""


@dataclass
class LlmClient:
    """Client responsible for consuming JSON summaries via Groq/Gemini APIs."""

    config: LlmConfig

    def analyze(self, request: LlmRequest) -> LlmResponse:
        """Analyze a JSON-only system summary using the configured provider."""

        if not self.config.enabled:
            return self._placeholder_response(request, "disabled")
        if self.config.provider.lower() not in ("grok", "groq", "gemini"):
            return self._placeholder_response(request, "unsupported-provider")

        # Load environment variables from .env if present
        env_path = Path(".env")
        if env_path.exists():
            try:
                from dotenv import load_dotenv
                load_dotenv(dotenv_path=env_path)
            except ImportError:
                # Manual fallback parser for simple key=value lines
                try:
                    with open(env_path, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if not line or line.startswith("#"):
                                continue
                            if "=" in line:
                                k, v = line.split("=", 1)
                                os.environ[k.strip()] = v.strip().strip("'\"")
                except Exception as e:
                    logger.warning("Failed to manually parse .env file: %s", e)

        api_key = os.getenv(self.config.api_key_env)
        if not api_key:
            logger.warning("LLM API key environment variable is not set: %s", self.config.api_key_env)
            return self._placeholder_response(request, "missing-api-key")

        try:
            return self._call_api(request, api_key)
        except LlmClientError as exc:
            logger.exception("LLM diagnosis failed")
            return LlmResponse(
                analysis=f"No se pudo obtener diagnostico de {self.config.provider}: {exc}",
                raw={"provider": self.config.provider, "error": str(exc)},
            )

    def _call_api(self, request: LlmRequest, api_key: str) -> LlmResponse:
        """Call the provider via the OpenAI-compatible /v1/chat/completions endpoint."""

        prompt = request.prompt or ALERTADOR_PROMPT
        provider_name = self.config.provider.upper()

        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": json.dumps(request.summary, ensure_ascii=False, indent=2),
                },
            ],
            "temperature": 0.2,
            "max_tokens": 2048,
        }
        print(f"DEBUG {provider_name}: Tamaño del payload: {len(json.dumps(payload))} caracteres", flush=True)
        print(f"DEBUG {provider_name} PAYLOAD PREVIEW:\n{json.dumps(payload)[:500]}...", flush=True)
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        try:
            response = requests.post(
                self.config.base_url,
                headers=headers,
                json=payload,
                timeout=60,
            )
            # Log the response body on error to aid debugging
            if not response.ok:
                print(f"DEBUG {provider_name} ERROR {response.status_code}: {response.text}", flush=True)
            response.raise_for_status()
            raw = response.json()
        except requests.RequestException as exc:
            raise LlmClientError(f"Unable to call {self.config.provider} provider: {exc}") from exc

        analysis = self._extract_chat_text(raw, self.config.provider)
        return LlmResponse(
            analysis=analysis,
            raw={"provider": self.config.provider, "model": self.config.model},
        )

    def _placeholder_response(self, request: LlmRequest, reason: str) -> LlmResponse:
        """Return a deterministic local analysis when no real provider is enabled."""

        if request.summary.get("summary_type") == "video_history":
            keyframe_count = len(request.summary.get("timeline_keyframes", []))
            change_count = len(request.summary.get("changes", []))
            event_counts = request.summary.get("event_counts", {})
            alert_counts = request.summary.get("alert_counts", {})
            analysis = (
                f"Analisis local de video ({reason}): se analizaron "
                f"{request.summary.get('frames_analyzed', 0)} frames, se detectaron "
                f"{keyframe_count} estados relevantes y {change_count} cambios de inventario. "
                f"Eventos por tipo: {event_counts}. Alertas por tipo: {alert_counts}. "
                f"Active el proveedor LLM en settings.json y configure {self.config.api_key_env} "
                f"para obtener una narracion historica del video."
            )
            return LlmResponse(analysis=analysis, raw={"provider": self.config.provider, "reason": reason})

        alert_count = len(request.summary.get("alerts", []))
        detection_count = len(request.summary.get("detections", []))
        event_count = len(request.summary.get("events", []))
        analysis = (
            f"Analisis local ({reason}): se recibieron {detection_count} detecciones, "
            f"{event_count} eventos y {alert_count} alertas. Active el proveedor LLM en settings.json "
            f"y configure {self.config.api_key_env} para obtener diagnostico inteligente."
        )
        return LlmResponse(analysis=analysis, raw={"provider": self.config.provider, "reason": reason})

    @staticmethod
    def _extract_chat_text(raw: dict[str, object], provider: str = "LLM") -> str:
        """Extract the assistant message from an OpenAI-compatible chat/completions response.

        Response structure:
            {
              "choices": [
                { "message": { "role": "assistant", "content": "<text>" } }
              ]
            }
        """
        choices = raw.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0]
            if isinstance(first, dict):
                message = first.get("message", {})
                if isinstance(message, dict):
                    content = message.get("content", "")
                    if isinstance(content, str) and content.strip():
                        return content.strip()

        logger.warning("Unexpected %s response structure: %s", provider, str(raw)[:300])
        return f"{provider.capitalize()} respondio pero no se pudo extraer el texto del diagnostico."
