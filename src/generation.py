"""Shared generation result dataclasses."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenerationResult:
    """Result of a single generation call."""

    text: str
    tokens_generated: int
    latency_ms: float
    time_to_first_token_ms: float
