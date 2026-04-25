"""JSONL dataset loader for benchmark samples."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class BenchmarkSample:
    messages: list[dict[str, str]]
    expected_format: str | None = None
    expected_answer: str | None = None


class DatasetLoader:
    """Loads and validates JSONL benchmark datasets."""

    def load(self, path: Path) -> list[BenchmarkSample]:
        """Load benchmark samples from a JSONL file.

        Args:
            path: Path to the JSONL file containing benchmark data.

        Returns:
            List of validated BenchmarkSample instances.

        Raises:
            FileNotFoundError: If the dataset file does not exist.
            ValueError: If any line is malformed or missing required fields.
        """
        if not path.exists():
            raise FileNotFoundError(f"Dataset file not found: {path}")

        samples: list[BenchmarkSample] = []
        raw_lines = path.read_text(encoding="utf-8").splitlines()

        for line_num, line in enumerate(raw_lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_num}: invalid JSON — {exc}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"Line {line_num}: expected a JSON object, got {type(record).__name__}")

            messages = record.get("messages")
            if not isinstance(messages, list):
                raise ValueError(f"Line {line_num}: 'messages' must be a list")
            if len(messages) == 0:
                raise ValueError(f"Line {line_num}: 'messages' must not be empty")

            for msg_idx, msg in enumerate(messages):
                if not isinstance(msg, dict):
                    raise ValueError(f"Line {line_num}: messages[{msg_idx}] must be a dict")
                if "role" not in msg or "content" not in msg:
                    raise ValueError(f"Line {line_num}: messages[{msg_idx}] missing 'role' or 'content'")

            expected_format = record.get("expected_format")
            expected_answer = record.get("expected_answer")

            if expected_format is not None and not isinstance(expected_format, str):
                raise ValueError(f"Line {line_num}: 'expected_format' must be a string if present")
            if expected_answer is not None and not isinstance(expected_answer, str):
                raise ValueError(f"Line {line_num}: 'expected_answer' must be a string if present")

            if messages[-1]["role"] == "assistant" and expected_answer is None:
                expected_answer = messages[-1]["content"]
                expected_format = expected_format or self._detect_format(expected_answer)
                messages = messages[:-1]

            samples.append(
                BenchmarkSample(
                    messages=messages,
                    expected_format=expected_format,
                    expected_answer=expected_answer,
                )
            )

        if len(samples) == 0:
            raise ValueError(f"Dataset file is empty or contains only blank lines: {path}")

        return samples

    @staticmethod
    def _detect_format(text: str) -> str | None:
        try:
            json.loads(text)
            return "json"
        except (json.JSONDecodeError, ValueError):
            pass
        return None
