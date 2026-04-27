"""Fallback DeepSeek client via Yandex Cloud for intent classification."""
from __future__ import annotations

import logging
import os
import time

import httpx

try:
    import openai
except ImportError:  # pragma: no cover - handled at runtime when fallback is enabled.
    openai = None

from src.generation import GenerationResult
from src.intent_config import ModelProfileConfig, YandexCloudConfig

logger = logging.getLogger(__name__)


class YandexIntentModel:
    """Calls a larger fallback model when embedding routing is not confident."""

    _YANDEX_BASE_URL = "https://ai.api.cloud.yandex.net/v1"
    _FALSE_VALUES = {"0", "false", "no", "off"}

    def __init__(self, config: ModelProfileConfig):
        """Initialize a Yandex Cloud client for the configured DeepSeek model."""
        if openai is None:
            raise ImportError("The 'openai' package is required to use the fallback model.")
        if config.provider != "yandex_cloud":
            raise ValueError(f"Unsupported major model provider: {config.provider}")

        folder_id = config.yandex_cloud.folder_id or os.getenv("YANDEX_CLOUD_FOLDER", "")
        api_key = config.yandex_cloud.api_key or os.getenv("YANDEX_CLOUD_API_KEY", "")
        if not folder_id or not api_key:
            raise ValueError(
                "Missing Yandex Cloud credentials. "
                "Set models.major.yandex_cloud credentials or environment variables "
                "YANDEX_CLOUD_FOLDER / YANDEX_CLOUD_API_KEY."
            )

        self.config = config
        self.model_name = f"gpt://{folder_id}/{config.yandex_cloud.model}"
        self.model_identifier = self.model_name
        verify = self._resolve_ssl_verify(config.yandex_cloud)
        if verify is False:
            logger.warning("SSL verification is disabled for fallback model requests.")

        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=self._YANDEX_BASE_URL,
            http_client=httpx.Client(verify=verify),
        )

    def generate(self, system_prompt: str, user_message: str) -> GenerationResult:
        """Generate a structured classification answer using the fallback model."""
        start_time = time.perf_counter()
        response = self._client.chat.completions.create(
            model=self.model_name,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
            top_p=self.config.top_p,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
        )
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        message = response.choices[0].message
        text = message.content or ""
        if not text:
            reasoning_content = getattr(message, "reasoning_content", None)
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                logger.warning(
                    "Fallback model returned empty content; using reasoning_content instead. finish_reason=%s",
                    response.choices[0].finish_reason,
                )
                text = reasoning_content
        if not text:
            logger.warning(
                "Fallback model returned empty content. finish_reason=%s",
                response.choices[0].finish_reason,
            )
        completion_tokens = 0
        if response.usage is not None and response.usage.completion_tokens is not None:
            completion_tokens = response.usage.completion_tokens

        return GenerationResult(
            text=text,
            tokens_generated=completion_tokens,
            latency_ms=total_latency_ms,
            time_to_first_token_ms=total_latency_ms,
        )

    def _resolve_ssl_verify(self, config: YandexCloudConfig) -> bool | str:
        """Resolve SSL verification mode from config and environment."""
        ca_bundle_path = (
            config.ca_bundle_path
            or os.getenv("YANDEX_CLOUD_CA_BUNDLE", "")
            or os.getenv("SSL_CERT_FILE", "")
            or os.getenv("REQUESTS_CA_BUNDLE", "")
        )
        if ca_bundle_path:
            return ca_bundle_path

        ssl_verify_env = os.getenv("YANDEX_CLOUD_SSL_VERIFY")
        if ssl_verify_env is None:
            ssl_verify_env = os.getenv("SSL_VERIFY")
        if ssl_verify_env is not None:
            return self._parse_ssl_verify_flag(ssl_verify_env)

        return config.verify_ssl

    def _parse_ssl_verify_flag(self, value: str) -> bool:
        """Parse truthy and falsy environment values for SSL verification."""
        return value.strip().lower() not in self._FALSE_VALUES
