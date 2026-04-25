"""MLX server inference client using OpenAI-compatible API."""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from src.config import InferenceConfig

logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    text: str
    tokens_generated: int
    latency_ms: float
    time_to_first_token_ms: float | None = None
    reasoning: str | None = None


class InferenceClient:
    """Communicates with the MLX server via OpenAI-compatible API.

    Uses urllib.request (stdlib) with streaming for TTFT measurement.
    Retries on transient failures with exponential backoff.
    """

    _MAX_RETRIES = 3
    _BASE_DELAY = 1.0
    _REQUEST_TIMEOUT = 120

    def __init__(self, base_url: str, config: InferenceConfig, model_name: str = "default") -> None:
        self._base_url = base_url.rstrip("/")
        self._config = config
        self._model_name = model_name

    def generate(
        self, messages: list[dict[str, str]], max_tokens: int | None = None
    ) -> InferenceResult:
        payload: dict = {
            "model": self._model_name,
            "messages": messages,
            "max_tokens": max_tokens or self._config.max_tokens,
            "temperature": self._config.temperature,
            "top_p": self._config.top_p,
        }
        if self._config.reasoning_mode == "none":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return self._request_with_retries(payload)

    def health_check(self) -> bool:
        url = f"{self._base_url}/v1/models"
        try:
            req = urllib.request.Request(url, method="GET")
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def _request_with_retries(self, payload: dict) -> InferenceResult:
        last_error: Exception | None = None
        for attempt in range(self._MAX_RETRIES):
            try:
                return self._try_streaming_request(payload)
            except (urllib.error.URLError, urllib.error.HTTPError, OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self._MAX_RETRIES - 1:
                    delay = self._BASE_DELAY * (2 ** attempt)
                    logger.warning(
                        "Request failed (attempt %d/%d): %s — retrying in %.1fs",
                        attempt + 1, self._MAX_RETRIES, exc, delay,
                    )
                    time.sleep(delay)
        raise RuntimeError(f"All {self._MAX_RETRIES} attempts failed") from last_error

    def _try_streaming_request(self, payload: dict) -> InferenceResult:
        try:
            return self._execute_streaming(payload)
        except (ValueError, urllib.error.HTTPError) as exc:
            logger.debug("Streaming request failed (%s), falling back to non-streaming", exc)
            return self._execute_non_streaming(payload)

    def _execute_streaming(self, payload: dict) -> InferenceResult:
        stream_payload = {**payload, "stream": True}
        url = f"{self._base_url}/v1/chat/completions"
        body = json.dumps(stream_payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )

        start = time.monotonic()
        first_token_time: float | None = None
        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []

        with urllib.request.urlopen(req, timeout=self._REQUEST_TIMEOUT) as resp:
            buf = ""
            raw_lines: list[str] = []
            while True:
                raw = resp.read(4096)
                if not raw:
                    break
                buf += raw.decode("utf-8")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if not line:
                        continue
                    raw_lines.append(line)
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: "):]
                    if data_str == "[DONE]":
                        break
                    try:
                        parsed = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    delta = parsed.get("choices", [{}])[0].get("delta", {})
                    content = delta.get("content")
                    reasoning = delta.get("reasoning")
                    if content:
                        if first_token_time is None:
                            first_token_time = time.monotonic()
                        content_chunks.append(content)
                    if reasoning:
                        if first_token_time is None:
                            first_token_time = time.monotonic()
                        reasoning_chunks.append(reasoning)

        text = "".join(content_chunks)
        reasoning_text = "".join(reasoning_chunks) if reasoning_chunks else None

        if not text and not reasoning_text:
            logger.debug(
                "Streaming SSE lines received (%d): %s",
                len(raw_lines),
                "\n".join(raw_lines[:10]),
            )
            raise ValueError("Streaming produced no content — server may not support SSE")

        if not text and reasoning_text:
            logger.warning(
                "Model used all tokens on reasoning (reasoning_len=%d). "
                "Consider increasing max_tokens or setting reasoning_mode='none'.",
                len(reasoning_text),
            )

        end = time.monotonic()
        latency_ms = (end - start) * 1000.0
        ttft_ms = (first_token_time - start) * 1000.0 if first_token_time is not None else latency_ms

        return InferenceResult(
            text=text,
            tokens_generated=len(content_chunks) + len(reasoning_chunks),
            latency_ms=latency_ms,
            time_to_first_token_ms=ttft_ms,
            reasoning=reasoning_text,
        )

    def _execute_non_streaming(self, payload: dict) -> InferenceResult:
        non_stream_payload = {**payload, "stream": False}
        url = f"{self._base_url}/v1/chat/completions"
        body = json.dumps(non_stream_payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=body, method="POST",
            headers={"Content-Type": "application/json"},
        )

        start = time.monotonic()
        with urllib.request.urlopen(req, timeout=self._REQUEST_TIMEOUT) as resp:
            raw = resp.read().decode("utf-8")
        end = time.monotonic()

        result = json.loads(raw)
        logger.debug("Non-streaming response: %s", json.dumps(result, ensure_ascii=False)[:500])

        choice = result.get("choices", [{}])[0]
        message = choice.get("message", {})
        reasoning = message.get("reasoning")
        text = message.get("content") or ""

        finish_reason = choice.get("finish_reason")
        if not text and not reasoning:
            logger.warning(
                "Empty response (finish_reason=%s). Full choice: %s",
                finish_reason, json.dumps(choice, ensure_ascii=False)[:300],
            )
        elif not text and reasoning:
            logger.info(
                "Model used all tokens on reasoning (finish_reason=%s, reasoning_len=%d). "
                "Consider increasing max_tokens.",
                finish_reason, len(reasoning),
            )

        tokens = result.get("usage", {}).get("completion_tokens", 0)
        latency_ms = (end - start) * 1000.0

        return InferenceResult(
            text=text,
            tokens_generated=tokens,
            latency_ms=latency_ms,
            time_to_first_token_ms=latency_ms,
            reasoning=reasoning,
        )
