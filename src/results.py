"""Shared run/result dataclasses for redaction pipeline outputs."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.generation import GenerationResult
from src.parser import ParsedRedaction
from src.validator import ValidationResult


@dataclass
class StageExecutionResult:
    """Execution details for a single inference stage."""

    stage_name: str
    model_ref: str
    model_identifier: str
    provider: str
    raw_output: str
    parsed_json: dict[str, object]
    generation: GenerationResult


@dataclass
class RedactionResult:
    """Complete result for a single document."""

    sample_id: str
    original_text: str
    parsed: ParsedRedaction
    validation: ValidationResult
    generation: GenerationResult
    stages: list[StageExecutionResult] = field(default_factory=list)


@dataclass
class RedactionRun:
    """Results of a complete redaction run."""

    results: list[RedactionResult] = field(default_factory=list)
    total_time_seconds: float = 0.0
    config_path: str = ""
    input_path: str = ""
    pipeline_models: dict[str, str] = field(default_factory=dict)
