"""PII redaction configuration loaded from YAML."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """MLX model configuration."""

    path: str
    max_tokens: int = 2048
    temperature: float = 0.1
    top_p: float = 0.95
    repeat_penalty: float = 1.1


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
class MajorModelConfig:
    """Fallback model configuration for low-confidence local answers."""

    enabled: bool = False
    provider: str = "yandex_cloud"
    max_tokens: int = 4096
    temperature: float = 0.1
    top_p: float = 0.95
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
class RedactorConfig:
    """Top-level configuration for the PII redaction pipeline."""

    model: ModelConfig
    data: DataConfig
    redaction: RedactionConfig
    prompt: PromptConfig
    major_model: MajorModelConfig = field(default_factory=MajorModelConfig)
    seed: int = 42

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

        # Validate required top-level sections
        for section in ("model", "data", "redaction", "prompt"):
            if section not in raw:
                raise ValueError(f"Missing required configuration section: '{section}'")

        # Parse model config
        model_raw = raw["model"]
        if not isinstance(model_raw, dict):
            raise ValueError("'model' section must be a mapping.")
        if "path" not in model_raw:
            raise ValueError("'model.path' is required.")
        model = ModelConfig(
            path=str(model_raw["path"]),
            max_tokens=int(model_raw.get("max_tokens", 2048)),
            temperature=float(model_raw.get("temperature", 0.1)),
            top_p=float(model_raw.get("top_p", 0.95)),
            repeat_penalty=float(model_raw.get("repeat_penalty", 1.1)),
        )

        major_model_raw = raw.get("major_model", {})
        if not isinstance(major_model_raw, dict):
            raise ValueError("'major_model' section must be a mapping.")
        major_model = MajorModelConfig(
            enabled=bool(major_model_raw.get("enabled", False)),
            provider=str(major_model_raw.get("provider", "yandex_cloud")),
            max_tokens=int(major_model_raw.get("max_tokens", 4096)),
            temperature=float(major_model_raw.get("temperature", 0.1)),
            top_p=float(major_model_raw.get("top_p", 0.95)),
            yandex_cloud=major_model_raw.get("yandex_cloud", {}),
        )

        # Parse data config
        data_raw = raw["data"]
        if not isinstance(data_raw, dict):
            raise ValueError("'data' section must be a mapping.")
        if "input_path" not in data_raw:
            raise ValueError("'data.input_path' is required.")
        data = DataConfig(
            input_path=str(data_raw["input_path"]),
            output_dir=str(data_raw.get("output_dir", "./data/output")),
            reports_dir=str(data_raw.get("reports_dir", "./reports")),
        )

        # Parse redaction config
        redaction_raw = raw["redaction"]
        if not isinstance(redaction_raw, dict):
            raise ValueError("'redaction' section must be a mapping.")
        pii_types_raw = redaction_raw.get("pii_types", ["passport", "phone", "name", "card_number"])
        if not isinstance(pii_types_raw, list):
            raise ValueError("'redaction.pii_types' must be a list.")
        redaction = RedactionConfig(
            replacement=str(redaction_raw.get("replacement", "[####]")),
            pii_types=[str(t) for t in pii_types_raw],
        )

        # Parse prompt config
        prompt_raw = raw["prompt"]
        if not isinstance(prompt_raw, dict):
            raise ValueError("'prompt' section must be a mapping.")
        if "system_prompt" not in prompt_raw:
            raise ValueError("'prompt.system_prompt' is required.")
        if "user_template" not in prompt_raw:
            raise ValueError("'prompt.user_template' is required.")
        prompt = PromptConfig(
            system_prompt=str(prompt_raw["system_prompt"]),
            user_template=str(prompt_raw["user_template"]),
        )

        seed = int(raw.get("seed", 42))

        return cls(
            model=model,
            major_model=major_model,
            data=data,
            redaction=redaction,
            prompt=prompt,
            seed=seed,
        )
