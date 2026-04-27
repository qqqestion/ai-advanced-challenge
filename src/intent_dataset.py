"""JSONL dataset loader for intent classification samples."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class IntentSample:
    """A single intent classification sample."""

    id: str
    query: str
    expected_intent: str | None = None


class IntentDatasetLoader:
    """Loads and validates JSONL intent classification datasets."""

    def load(self, path: Path) -> list[IntentSample]:
        """Load a JSONL file and return validated samples."""
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        samples: list[IntentSample] = []
        with open(path, "r", encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Line {line_number}: invalid JSON - {exc}") from exc

                if not isinstance(record, dict):
                    raise ValueError(f"Line {line_number}: expected a JSON object, got {type(record).__name__}")
                if "id" not in record:
                    raise ValueError(f"Line {line_number}: missing required field 'id'")
                if "query" not in record:
                    raise ValueError(f"Line {line_number}: missing required field 'query'")
                if not isinstance(record["id"], str):
                    raise ValueError(f"Line {line_number}: 'id' must be a string")
                if not isinstance(record["query"], str):
                    raise ValueError(f"Line {line_number}: 'query' must be a string")

                expected_intent = record.get("expected_intent")
                if expected_intent is not None and not isinstance(expected_intent, str):
                    raise ValueError(f"Line {line_number}: 'expected_intent' must be a string when provided")

                samples.append(
                    IntentSample(
                        id=record["id"],
                        query=record["query"],
                        expected_intent=expected_intent,
                    )
                )

        return samples
