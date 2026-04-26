"""JSONL dataset loader for PII redaction samples."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class PIISample:
    """A single document with optional ground-truth annotations."""

    id: str
    text: str
    expected_replacements: int | None = None
    expected_redacted_text: str | None = None
    pii_types: list[str] = field(default_factory=list)


class DatasetLoader:
    """Loads and validates JSONL PII redaction datasets."""

    def load(self, path: Path) -> list[PIISample]:
        """Load a JSONL file and return a list of validated PIISample objects.

        Args:
            path: Path to the JSONL file.

        Returns:
            List of PIISample parsed from the file.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If a line contains malformed JSON or missing required fields.
        """
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        samples: list[PIISample] = []
        with open(path, "r", encoding="utf-8") as f:
            for line_number, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Line {line_number}: invalid JSON — {exc}") from exc

                if not isinstance(record, dict):
                    raise ValueError(f"Line {line_number}: expected a JSON object, got {type(record).__name__}")

                if "id" not in record:
                    raise ValueError(f"Line {line_number}: missing required field 'id'")
                if "text" not in record:
                    raise ValueError(f"Line {line_number}: missing required field 'text'")

                if not isinstance(record["id"], str):
                    raise ValueError(f"Line {line_number}: 'id' must be a string")
                if not isinstance(record["text"], str):
                    raise ValueError(f"Line {line_number}: 'text' must be a string")

                expected_replacements: int | None = None
                if "expected_replacements" in record:
                    val = record["expected_replacements"]
                    if not isinstance(val, int):
                        raise ValueError(f"Line {line_number}: 'expected_replacements' must be an integer")
                    expected_replacements = val

                expected_redacted_text: str | None = None
                if "expected_redacted_text" in record:
                    val = record["expected_redacted_text"]
                    if not isinstance(val, str):
                        raise ValueError(f"Line {line_number}: 'expected_redacted_text' must be a string")
                    expected_redacted_text = val

                pii_types: list[str] = []
                if "pii_types" in record:
                    val = record["pii_types"]
                    if not isinstance(val, list):
                        raise ValueError(f"Line {line_number}: 'pii_types' must be a list")
                    pii_types = [str(item) for item in val]

                samples.append(PIISample(
                    id=record["id"],
                    text=record["text"],
                    expected_replacements=expected_replacements,
                    expected_redacted_text=expected_redacted_text,
                    pii_types=pii_types,
                ))

        return samples
