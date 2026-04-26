"""PII redaction configuration loaded from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class YandexCloudConfig:
    """Yandex Cloud credentials and target model."""

    folder_id: str = ""
    api_key: str = ""
    model: str = "deepseek-v32/latest"
    verify_ssl: bool = False
    ca_bundle_path: str = ""

    def __post_init__(self) -> None:
        """Normalize YAML-loaded values into consistent runtime types."""
        if isinstance(self.verify_ssl, str):
            self.verify_ssl = self.verify_ssl.strip().lower() not in {"0", "false", "no", "off"}


@dataclass
class ModelProfileConfig:
    """Configuration for a model profile referenced by pipeline stages."""

    provider: str
    path: str = ""
    max_tokens: int = 2048
    temperature: float = 0.1
    top_p: float = 0.95
    repeat_penalty: float = 1.1
    yandex_cloud: YandexCloudConfig = field(default_factory=YandexCloudConfig)

    def __post_init__(self) -> None:
        """Convert nested mappings loaded from YAML into dataclasses."""
        if isinstance(self.yandex_cloud, dict):
            self.yandex_cloud = YandexCloudConfig(**self.yandex_cloud)


@dataclass
class DataConfig:
    """Input/output data paths."""

    input_path: str
    output_dir: str = "./data/output"
    reports_dir: str = "./reports"


@dataclass
class RedactionConfig:
    """PII redaction parameters."""

    replacement: str = "[####]"
    pii_types: list[str] = field(default_factory=lambda: ["passport", "phone", "name", "card_number"])


@dataclass
class PromptConfig:
    """Prompt template configuration."""

    system_prompt: str
    user_template: str


@dataclass
class PipelineStageConfig:
    """Configuration for one inference stage."""

    name: str
    model_ref: str
    prompt: PromptConfig


@dataclass
class PipelineConfig:
    """Ordered multi-stage inference pipeline definition."""

    stages: list[PipelineStageConfig]


@dataclass
class RedactorConfig:
    """Top-level configuration for the PII redaction pipeline."""

    models: dict[str, ModelProfileConfig]
    data: DataConfig
    redaction: RedactionConfig
    pipeline: PipelineConfig
    seed: int = 42
    config_path: str = ""

    @classmethod
    def from_yaml(cls, path: Path) -> RedactorConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Fully constructed RedactorConfig.

        Raises:
            FileNotFoundError: If the YAML file does not exist.
            ValueError: If the YAML structure is invalid or missing required fields.
        """
        if not path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            raw: dict = yaml.safe_load(f)

        if not isinstance(raw, dict):
            raise ValueError("Configuration file must contain a YAML mapping at the top level.")

        for section in ("models", "data", "redaction", "pipeline"):
            if section not in raw:
                raise ValueError(f"Missing required configuration section: '{section}'")

        models = cls._parse_models(raw["models"])
        data = cls._parse_data(raw["data"])
        redaction = cls._parse_redaction(raw["redaction"])
        pipeline = cls._parse_pipeline(raw["pipeline"], models)
        seed = int(raw.get("seed", 42))

        return cls(
            models=models,
            data=data,
            redaction=redaction,
            pipeline=pipeline,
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

            model_config = ModelProfileConfig(
                provider=provider,
                path=str(model_raw.get("path", "")),
                max_tokens=int(model_raw.get("max_tokens", 2048)),
                temperature=float(model_raw.get("temperature", 0.1)),
                top_p=float(model_raw.get("top_p", 0.95)),
                repeat_penalty=float(model_raw.get("repeat_penalty", 1.1)),
                yandex_cloud=model_raw.get("yandex_cloud", {}),
            )
            RedactorConfig._validate_model(alias=str(alias), model=model_config)
            models[str(alias)] = model_config

        return models

    @staticmethod
    def _validate_model(alias: str, model: ModelProfileConfig) -> None:
        """Validate provider-specific model fields."""
        if model.provider == "mlx":
            if not model.path:
                raise ValueError(f"'models.{alias}.path' is required for provider mlx.")
            return

        if model.provider == "yandex_cloud":
            return

        raise ValueError(f"Unsupported model provider for 'models.{alias}': {model.provider}")

    @staticmethod
    def _parse_data(data_raw: object) -> DataConfig:
        """Parse data paths configuration."""
        if not isinstance(data_raw, dict):
            raise ValueError("'data' section must be a mapping.")
        if "input_path" not in data_raw:
            raise ValueError("'data.input_path' is required.")
        return DataConfig(
            input_path=str(data_raw["input_path"]),
            output_dir=str(data_raw.get("output_dir", "./data/output")),
            reports_dir=str(data_raw.get("reports_dir", "./reports")),
        )

    @staticmethod
    def _parse_redaction(redaction_raw: object) -> RedactionConfig:
        """Parse redaction parameters."""
        if not isinstance(redaction_raw, dict):
            raise ValueError("'redaction' section must be a mapping.")
        pii_types_raw = redaction_raw.get("pii_types", ["passport", "phone", "name", "card_number"])
        if not isinstance(pii_types_raw, list):
            raise ValueError("'redaction.pii_types' must be a list.")
        return RedactionConfig(
            replacement=str(redaction_raw.get("replacement", "[####]")),
            pii_types=[str(item) for item in pii_types_raw],
        )

    @staticmethod
    def _parse_pipeline(
        pipeline_raw: object,
        models: dict[str, ModelProfileConfig],
    ) -> PipelineConfig:
        """Parse the ordered inference stages."""
        if not isinstance(pipeline_raw, dict):
            raise ValueError("'pipeline' section must be a mapping.")

        stages_raw = pipeline_raw.get("stages")
        if not isinstance(stages_raw, list) or not stages_raw:
            raise ValueError("'pipeline.stages' must be a non-empty list.")

        stages: list[PipelineStageConfig] = []
        for index, stage_raw in enumerate(stages_raw, start=1):
            if not isinstance(stage_raw, dict):
                raise ValueError(f"'pipeline.stages[{index - 1}]' must be a mapping.")

            name = str(stage_raw.get("name", "")).strip()
            model_ref = str(stage_raw.get("model_ref", "")).strip()
            prompt_raw = stage_raw.get("prompt")
            if not name:
                raise ValueError(f"'pipeline.stages[{index - 1}].name' is required.")
            if not model_ref:
                raise ValueError(f"'pipeline.stages[{index - 1}].model_ref' is required.")
            if model_ref not in models:
                raise ValueError(
                    f"'pipeline.stages[{index - 1}].model_ref' references unknown model '{model_ref}'."
                )
            if not isinstance(prompt_raw, dict):
                raise ValueError(f"'pipeline.stages[{index - 1}].prompt' must be a mapping.")
            if "system_prompt" not in prompt_raw:
                raise ValueError(f"'pipeline.stages[{index - 1}].prompt.system_prompt' is required.")
            if "user_template" not in prompt_raw:
                raise ValueError(f"'pipeline.stages[{index - 1}].prompt.user_template' is required.")

            stages.append(
                PipelineStageConfig(
                    name=name,
                    model_ref=model_ref,
                    prompt=PromptConfig(
                        system_prompt=str(prompt_raw["system_prompt"]),
                        user_template=str(prompt_raw["user_template"]),
                    ),
                )
            )

        if len(stages) != 3:
            raise ValueError("The pipeline must contain exactly 3 stages.")

        return PipelineConfig(stages=stages)
