"""Model registry for stage-based inference."""
from __future__ import annotations

from typing import Protocol

from src.config import ModelProfileConfig
from src.generation import GenerationResult
from src.major_model import MajorPIIModel
from src.model import PIImodel


class InferenceClient(Protocol):
    """Common interface shared by stage inference clients."""

    model_identifier: str

    def generate(self, system_prompt: str, user_message: str) -> GenerationResult:
        """Run inference for a system and user message pair."""


class InferenceRegistry:
    """Resolve named model references into reusable inference clients."""

    def __init__(self, models: dict[str, ModelProfileConfig], seed: int = 42):
        """Initialize the registry with model profiles.

        Args:
            models: Model profiles keyed by alias.
            seed: Random seed passed to local MLX-backed models.
        """
        self._models = models
        self._seed = seed
        self._clients: dict[str, InferenceClient] = {}

    def get_client(self, model_ref: str) -> InferenceClient:
        """Return a cached client for the referenced model profile."""
        if model_ref not in self._clients:
            self._clients[model_ref] = self._build_client(model_ref)
        return self._clients[model_ref]

    def warmup(self, model_ref: str) -> None:
        """Warm up a client when the provider supports it."""
        client = self.get_client(model_ref)
        warmup = getattr(client, "warmup", None)
        if callable(warmup):
            warmup()

    def resolve_identifier(self, model_ref: str) -> str:
        """Return a human-readable identifier for a configured model profile."""
        client = self.get_client(model_ref)
        return client.model_identifier

    def _build_client(self, model_ref: str) -> InferenceClient:
        """Instantiate the provider-specific client for a model reference."""
        if model_ref not in self._models:
            raise ValueError(f"Unknown model reference: {model_ref}")

        config = self._models[model_ref]
        if config.provider == "mlx":
            return PIImodel(config, seed=self._seed)
        if config.provider == "yandex_cloud":
            return MajorPIIModel(config)

        raise ValueError(f"Unsupported provider for model '{model_ref}': {config.provider}")
