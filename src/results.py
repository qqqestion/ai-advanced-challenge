"""Shared run/result dataclasses for redaction pipeline outputs."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.generation import GenerationResult
from src.parser import ParsedRedaction
from src.validator import ValidationResult


@dataclass
class RedactionResult:
    """Complete result for a single document."""

    sample_id: str
    original_text: str
    parsed: ParsedRedaction
    validation: ValidationResult
    generation: GenerationResult
    local_parsed: ParsedRedaction
    local_validation: ValidationResult
    local_generation: GenerationResult
    major_model_called: bool = False
    major_model_name: str | None = None
    major_model_error: str | None = None
    major_parsed: ParsedRedaction | None = None
    major_validation: ValidationResult | None = None
    major_generation: GenerationResult | None = None


@dataclass
class RedactionRun:
    """Results of a complete redaction run."""

    results: list[RedactionResult] = field(default_factory=list)
    total_time_seconds: float = 0.0
    config_path: str = ""
    model_path: str = ""
    major_model_path: str | None = None
