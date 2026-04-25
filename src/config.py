"""Benchmark configuration loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass, fields as dc_fields, field
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    hf_id: str
    mlx_path: str
    quantize: bool = True
    q_bits: int = 4
    q_group_size: int = 64


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8080
    startup_timeout: int = 120
    startup_retries: int = 30


@dataclass
class InferenceConfig:
    max_tokens: int = 512
    temperature: float = 0.3
    top_p: float = 0.9
    concurrency: int = 1
    warmup_prompts: int = 3
    reasoning_mode: str = "full"  # "full" — model reasons freely, "none" — disables thinking tokens


@dataclass
class DatasetConfig:
    path: str
    train_ratio: float = 0.8


@dataclass
class MetricsConfig:
    measure_latency: bool = True
    measure_throughput: bool = True
    measure_ttft: bool = True
    measure_memory: bool = True
    compute_bleu: bool = True
    compute_rouge: bool = True


@dataclass
class YandexCloudConfig:
    folder_id: str = ""
    api_key: str = ""
    model: str = "deepseek-v32/latest"


@dataclass
class JudgeConfig:
    provider: str = "yandex_cloud"
    yandex_cloud: YandexCloudConfig = field(default_factory=YandexCloudConfig)
    temperature: float = 0.1
    max_tokens: int = 1024

    def __post_init__(self) -> None:
        if isinstance(self.yandex_cloud, dict):
            self.yandex_cloud = YandexCloudConfig(**self.yandex_cloud)


@dataclass
class FormatConfig:
    expected_types: list[str] = field(default_factory=list)


@dataclass
class OutputConfig:
    before_dir: str = "./outputs/before"
    after_dir: str = "./outputs/after"
    report_dir: str = "./reports"
    report_filename: str = "comparison_report.md"


_REQUIRED_MODEL_FIELDS = ("hf_id", "mlx_path")
_REQUIRED_DATASET_FIELDS = ("path",)


def _extract_section(
    data: dict, key: str, required_fields: tuple[str, ...] = (), dc_cls: type | None = None
) -> dict:
    section = data.get(key, {})
    if not isinstance(section, dict):
        raise ValueError(f"Config section '{key}' must be a mapping, got {type(section).__name__}")
    for field_name in required_fields:
        if field_name not in section:
            raise ValueError(f"Missing required field '{field_name}' in config section '{key}'")
    if dc_cls is not None:
        known = {f.name for f in dc_fields(dc_cls)}
        return {k: v for k, v in section.items() if k in known}
    return section


@dataclass
class BenchmarkConfig:
    """Top-level benchmark configuration assembled from YAML."""

    model: ModelConfig
    server: ServerConfig
    inference: InferenceConfig
    dataset: DatasetConfig
    metrics: MetricsConfig
    judge: JudgeConfig
    format: FormatConfig
    output: OutputConfig
    seed: int = 42

    @classmethod
    def from_yaml(cls, path: Path) -> BenchmarkConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            Fully-populated BenchmarkConfig instance.

        Raises:
            FileNotFoundError: If the config file does not exist.
            ValueError: If required fields are missing or have wrong types.
        """
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f)

        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a YAML mapping, got {type(data).__name__}")

        model_data = _extract_section(data, "model", _REQUIRED_MODEL_FIELDS, ModelConfig)
        dataset_data = _extract_section(data, "dataset", _REQUIRED_DATASET_FIELDS, DatasetConfig)

        return cls(
            model=ModelConfig(**_extract_section(data, "model", _REQUIRED_MODEL_FIELDS, ModelConfig)),
            server=ServerConfig(**_extract_section(data, "server", dc_cls=ServerConfig)),
            inference=InferenceConfig(**_extract_section(data, "inference", dc_cls=InferenceConfig)),
            dataset=DatasetConfig(**_extract_section(data, "dataset", _REQUIRED_DATASET_FIELDS, DatasetConfig)),
            metrics=MetricsConfig(**_extract_section(data, "metrics", dc_cls=MetricsConfig)),
            judge=JudgeConfig(**_extract_section(data, "judge", dc_cls=JudgeConfig)),
            format=FormatConfig(**_extract_section(data, "format", dc_cls=FormatConfig)),
            output=OutputConfig(**_extract_section(data, "output", dc_cls=OutputConfig)),
            seed=data.get("seed", 42),
        )
