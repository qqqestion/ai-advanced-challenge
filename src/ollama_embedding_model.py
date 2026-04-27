"""Client for local Ollama embedding models."""
from __future__ import annotations

import logging

import httpx

from src.intent_config import ModelProfileConfig

logger = logging.getLogger(__name__)


class OllamaEmbeddingModel:
    """Calls a local Ollama embedding model for stage 1 routing."""

    def __init__(self, config: ModelProfileConfig):
        """Initialize an HTTP client for a configured Ollama embedding model."""
        if config.provider != "ollama":
            raise ValueError(f"Unsupported Ollama provider configuration: {config.provider}")

        self.config = config
        self.base_url = config.ollama.base_url.rstrip("/")
        self.model_name = config.ollama.model
        self.model_identifier = f"{self.base_url}/{self.model_name}"
        self._client = httpx.Client(base_url=self.base_url, timeout=config.ollama.timeout_seconds)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string."""
        if not texts:
            return []

        try:
            return self._embed_batch(texts)
        except httpx.HTTPStatusError as exc:
            logger.debug("Ollama /api/embed failed with %s, trying legacy endpoint", exc.response.status_code)
        except httpx.RequestError as exc:
            logger.debug("Ollama /api/embed request failed: %s", exc)

        return [self._embed_single_legacy(text) for text in texts]

    def warmup(self) -> None:
        """Prime the embedding model so the first real query is less cold."""
        self.embed_texts(["warmup"])

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Call the modern Ollama batch embedding endpoint."""
        response = self._client.post(
            "/api/embed",
            json={
                "model": self.model_name,
                "input": texts,
            },
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise ValueError("Ollama /api/embed did not return one embedding per input.")
        return [self._validate_embedding(vector) for vector in embeddings]

    def _embed_single_legacy(self, text: str) -> list[float]:
        """Call the legacy single-item Ollama embedding endpoint."""
        response = self._client.post(
            "/api/embeddings",
            json={
                "model": self.model_name,
                "prompt": text,
            },
        )
        response.raise_for_status()
        payload = response.json()
        return self._validate_embedding(payload.get("embedding"))

    def _validate_embedding(self, vector: object) -> list[float]:
        """Validate and normalize one embedding vector from Ollama."""
        if not isinstance(vector, list) or not vector:
            raise ValueError("Ollama returned an empty embedding vector.")
        return [float(value) for value in vector]
