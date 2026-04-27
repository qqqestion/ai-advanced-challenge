"""Dataclasses for intent classification runs and per-stage outputs."""
from __future__ import annotations

from dataclasses import dataclass, field

from src.generation import GenerationResult


@dataclass
class IntentStageExecutionResult:
    """Execution details for a single pipeline stage."""

    stage_name: str
    model_ref: str
    model_identifier: str
    provider: str
    raw_output: str
    parsed_json: dict[str, object]
    generation: GenerationResult


@dataclass
class IntentClassificationResult:
    """Final result for a single user query."""

    sample_id: str
    query: str
    predicted_intent: str
    expected_intent: str | None
    matched_expected: bool | None
    route: str
    similarity: float
    similarity_threshold: float
    llm_confidence: str | None
    generation: GenerationResult
    stages: list[IntentStageExecutionResult] = field(default_factory=list)


@dataclass
class IntentClassificationRun:
    """Complete run metadata and all per-query outputs."""

    results: list[IntentClassificationResult] = field(default_factory=list)
    total_time_seconds: float = 0.0
    config_path: str = ""
    input_path: str = ""
    pipeline_models: dict[str, str] = field(default_factory=dict)
