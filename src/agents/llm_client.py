"""Reusable Groq REST JSON client with bounded retries, telemetry, and safe fallback."""

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from src.config import AppConfig
from src.feature_store.hopsworks_repo import build_agent_call_id

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ATTEMPTS = 2
REQUEST_TIMEOUT_SEC = 20

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*(\{.*?\})\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)


@dataclass
class LLMCallResult:
    """Structured outcome and telemetry from one LLM call or deterministic fallback."""

    text: str
    parsed_json: dict[str, Any] | None
    provider: str
    model_name: str
    status: str
    used_fallback: bool
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_chars: int
    response_chars: int
    error_message: str
    called_at_utc: str


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object cleanly, stripping Markdown code fences if returned."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx > start_idx:
            cleaned = cleaned[start_idx : end_idx + 1]

    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object from LLM.")
    return parsed


def make_fallback_result(
    status: str,
    error_message: str,
    prompt_chars: int = 0,
    model_name: str = "none",
    latency_ms: float = 0.0,
) -> LLMCallResult:
    """Create a standardized fallback result preserving telemetry context."""
    return LLMCallResult(
        text="",
        parsed_json=None,
        provider="deterministic_fallback",
        model_name=model_name,
        status=status,
        used_fallback=True,
        latency_ms=round(latency_ms, 2),
        prompt_tokens=0,
        completion_tokens=0,
        total_tokens=0,
        prompt_chars=int(prompt_chars),
        response_chars=0,
        error_message=error_message[:300],
        called_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def call_groq_json(
    config: AppConfig,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    max_tokens: int = 1200,
    disable_llm: bool = False,
) -> LLMCallResult:
    """Call Groq OpenAI-compatible endpoint expecting a JSON object, degrading gracefully on failure."""
    prompt_chars = len(system_prompt) + len(user_prompt)

    if disable_llm:
        return make_fallback_result(
            status="fallback_disabled",
            error_message="LLM bypassed via --no-llm flag.",
            prompt_chars=prompt_chars,
        )

    if not config.groq_api_key:
        return make_fallback_result(
            status="fallback_no_key",
            error_message="GROQ_API_KEY not configured in environment.",
            prompt_chars=prompt_chars,
        )

    if not config.groq_model:
        return make_fallback_result(
            status="fallback_no_model",
            error_message="GROQ_MODEL not configured in environment (check console.groq.com/docs/models).",
            prompt_chars=prompt_chars,
        )

    headers = {
        "Authorization": f"Bearer {config.groq_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": config.groq_model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    t_start = time.perf_counter()
    last_status = "fallback_error"
    last_error = "Unknown Groq error"

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            resp = requests.post(
                GROQ_CHAT_URL,
                headers=headers,
                json=payload,
                timeout=REQUEST_TIMEOUT_SEC,
            )
            elapsed_ms = (time.perf_counter() - t_start) * 1000.0

            if resp.status_code == 200:
                body = resp.json()
                raw_content = str(body["choices"][0]["message"].get("content") or "")
                usage = body.get("usage") or {}
                prompt_tok = int(usage.get("prompt_tokens") or 0)
                comp_tok = int(usage.get("completion_tokens") or 0)
                total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))

                try:
                    parsed = extract_json_object(raw_content)
                except (ValueError, json.JSONDecodeError) as exc:
                    return LLMCallResult(
                        text=raw_content,
                        parsed_json=None,
                        provider="groq",
                        model_name=config.groq_model,
                        status="fallback_invalid_json",
                        used_fallback=True,
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=prompt_tok,
                        completion_tokens=comp_tok,
                        total_tokens=total_tok,
                        prompt_chars=prompt_chars,
                        response_chars=len(raw_content),
                        error_message=f"JSON parse error: {exc}"[:300],
                        called_at_utc=datetime.now(timezone.utc).isoformat(),
                    )

                return LLMCallResult(
                    text=raw_content,
                    parsed_json=parsed,
                    provider="groq",
                    model_name=config.groq_model,
                    status="ok",
                    used_fallback=False,
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=prompt_tok,
                    completion_tokens=comp_tok,
                    total_tokens=total_tok,
                    prompt_chars=prompt_chars,
                    response_chars=len(raw_content),
                    error_message="",
                    called_at_utc=datetime.now(timezone.utc).isoformat(),
                )

            last_status = f"fallback_http_{resp.status_code}"
            last_error = f"HTTP {resp.status_code}: {resp.text[:220]}"
            logger.warning("Groq attempt %d/%d failed (%s)", attempt, MAX_ATTEMPTS, last_error)

            # Retry once only on rate limits (429) or transient server errors (5xx)
            if attempt < MAX_ATTEMPTS and (resp.status_code == 429 or resp.status_code >= 500):
                retry_after_raw = resp.headers.get("Retry-After", "1.5")
                try:
                    sleep_s = min(max(float(retry_after_raw), 0.5), 3.0)
                except ValueError:
                    sleep_s = 1.5
                time.sleep(sleep_s)
                continue
            break

        except requests.Timeout:
            last_status = "fallback_timeout"
            last_error = f"Request timed out after {REQUEST_TIMEOUT_SEC}s."
            logger.warning("Groq attempt %d/%d timed out.", attempt, MAX_ATTEMPTS)
            if attempt < MAX_ATTEMPTS:
                time.sleep(1.0)
                continue
            break
        except requests.RequestException as exc:
            last_status = "fallback_network_error"
            last_error = str(exc)
            logger.warning("Groq request exception: %s", exc)
            break

    total_elapsed = (time.perf_counter() - t_start) * 1000.0
    return make_fallback_result(
        status=last_status,
        error_message=last_error,
        prompt_chars=prompt_chars,
        model_name=config.groq_model,
        latency_ms=total_elapsed,
    )


def build_agent_call_log_row(
    result: LLMCallResult,
    run_id: str,
    city: str,
    node_name: str,
) -> dict[str, Any]:
    """Convert an LLMCallResult into a row dict matching agent_call_logs_fg."""
    return {
        "call_id": build_agent_call_id(city, run_id, node_name),
        "called_at_utc": result.called_at_utc,
        "run_id": run_id,
        "city": city,
        "node_name": node_name,
        "provider": result.provider,
        "model_name": result.model_name,
        "status": result.status,
        "used_fallback": 1 if result.used_fallback else 0,
        "latency_ms": float(result.latency_ms),
        "prompt_tokens": int(result.prompt_tokens),
        "completion_tokens": int(result.completion_tokens),
        "total_tokens": int(result.total_tokens),
        "prompt_chars": int(result.prompt_chars),
        "response_chars": int(result.response_chars),
        "error_message": result.error_message,
    }