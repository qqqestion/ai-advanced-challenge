"""Configuration models for the intent classification pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from src.intent_catalog import STAGE2_INTENTS


@dataclass
class YandexCloudConfig:
    """Yandex Cloud credentials and target model."""

    folder_id: str = ""
    api_key: str = ""
    model: str = "deepseek-v32/latest"
    verify_ssl: bool = False
    ca_bundle_path: str = ""

    def __post_init__(self) -> None:
        """Normalize YAML-loaded values into runtime booleans."""
        if isinstance(self.verify_ssl, str):
            self.verify_ssl = self.verify_ssl.strip().lower() not in {"0", "false", "no", "off"}


@dataclass
class OllamaConfig:
    """Local Ollama embedding model configuration."""

    model: str = "nomic-embed-text"
    base_url: str = "http://localhost:11434"
    timeout_seconds: float = 30.0


@dataclass
class ModelProfileConfig:
    """Configuration for a named model profile."""

    provider: str
    max_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 0.95
    yandex_cloud: YandexCloudConfig = field(default_factory=YandexCloudConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)

    def __post_init__(self) -> None:
        """Convert nested mappings loaded from YAML into dataclasses."""
        if isinstance(self.yandex_cloud, dict):
            self.yandex_cloud = YandexCloudConfig(**self.yandex_cloud)
        if isinstance(self.ollama, dict):
            self.ollama = OllamaConfig(**self.ollama)


@dataclass
class DataConfig:
    """Input and output paths."""

    input_path: str
    output_dir: str = "./data/output"
    reports_dir: str = "./reports"


@dataclass
class RoutingConfig:
    """Thresholds and allowed labels for routing."""

    similarity_threshold: float = 0.82
    llm_accept_confidence: str = "HIGH"
    llm_labels: list[str] = field(default_factory=lambda: list(STAGE2_INTENTS))


@dataclass
class IntentClassifierConfig:
    """Top-level configuration for the intent classification pipeline."""

    models: dict[str, ModelProfileConfig]
    data: DataConfig
    routing: RoutingConfig
    seed: int = 42
    config_path: str = ""

    @classmethod
    def from_yaml(cls, path: Path) -> "IntentClassifierConfig":
        """Load configuration from a YAML file."""
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)

        if not isinstance(raw, dict):
            raise ValueError("Configuration file must contain a YAML mapping at the top level.")

        for section in ("models", "data", "routing"):
            if section not in raw:
                raise ValueError(f"Missing required configuration section: '{section}'")

        models = cls._parse_models(raw["models"])
        data = cls._parse_data(raw["data"])
        routing = cls._parse_routing(raw["routing"])
        seed = int(raw.get("seed", 42))

        if "micro" not in models:
            raise ValueError("The config must define a 'micro' model profile for stage 1 embeddings.")
        if "major" not in models:
            raise ValueError("The config must define a 'major' model profile for stage 2 fallback.")

        return cls(
            models=models,
            data=data,
            routing=routing,
            seed=seed,
            config_path=str(path),
        )

    @staticmethod
    def _parse_models(raw_models: object) -> dict[str, ModelProfileConfig]:
        """Parse named model profiles from YAML."""
        if not isinstance(raw_models, dict) or not raw_models:
            raise ValueError("'models' section must be a non-empty mapping.")

        models: dict[str, ModelProfileConfig] = {}
        for alias, model_raw in raw_models.items():
            if not isinstance(model_raw, dict):
                raise ValueError(f"'models.{alias}' must be a mapping.")

            provider = str(model_raw.get("provider", "")).strip()
            if not provider:
                raise ValueError(f"'models.{alias}.provider' is required.")

            model = ModelProfileConfig(
                provider=provider,
                max_tokens=int(model_raw.get("max_tokens", 256)),
                temperature=float(model_raw.get("temperature", 0.0)),
                top_p=float(model_raw.get("top_p", 0.95)),
                yandex_cloud=model_raw.get("yandex_cloud", {}),
                ollama=model_raw.get("ollama", {}),
            )
            IntentClassifierConfig._validate_model(alias=str(alias), model=model)
            models[str(alias)] = model

        return models

    @staticmethod
    def _validate_model(alias: str, model: ModelProfileConfig) -> None:
        """Validate provider-specific model fields."""
        if model.provider == "ollama":
            if not model.ollama.model:
                raise ValueError(f"'models.{alias}.ollama.model' is required for provider ollama.")
            return

        if model.provider == "yandex_cloud":
            return

        raise ValueError(f"Unsupported model provider for 'models.{alias}': {model.provider}")

    @staticmethod
    def _parse_data(raw_data: object) -> DataConfig:
        """Parse input and output paths."""
        if not isinstance(raw_data, dict):
            raise ValueError("'data' section must be a mapping.")
        if "input_path" not in raw_data:
            raise ValueError("'data.input_path' is required.")
        return DataConfig(
            input_path=str(raw_data["input_path"]),
            output_dir=str(raw_data.get("output_dir", "./data/output")),
            reports_dir=str(raw_data.get("reports_dir", "./reports")),
        )

    @staticmethod
    def _parse_routing(raw_routing: object) -> RoutingConfig:
        """Parse routing thresholds and labels."""
        if not isinstance(raw_routing, dict):
            raise ValueError("'routing' section must be a mapping.")

        labels_raw = raw_routing.get("llm_labels", list(STAGE2_INTENTS))
        if not isinstance(labels_raw, list) or not labels_raw:
            raise ValueError("'routing.llm_labels' must be a non-empty list.")

        labels = [str(label) for label in labels_raw]
        unsupported_labels = [label for label in labels if label not in STAGE2_INTENTS]
        if unsupported_labels:
            raise ValueError(
                f"'routing.llm_labels' contains unsupported labels: {', '.join(unsupported_labels)}."
            )

        confidence = str(raw_routing.get("llm_accept_confidence", "HIGH")).strip().upper()
        if confidence not in {"HIGH", "MEDIUM", "LOW"}:
            raise ValueError("'routing.llm_accept_confidence' must be one of HIGH, MEDIUM, LOW.")

        threshold = float(raw_routing.get("similarity_threshold", 0.82))
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("'routing.similarity_threshold' must be between 0.0 and 1.0.")

        return RoutingConfig(
            similarity_threshold=threshold,
            llm_accept_confidence=confidence,
            llm_labels=labels,
        )
