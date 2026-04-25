"""Response format validation for benchmark samples."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from src.benchmark import SampleResult


@dataclass
class FormatResult:
    total: int
    valid: int
    invalid: int
    compliance_rate: float
    failures: list[dict[str, str]] = field(default_factory=list)


_VALIDATORS: dict[str, type] = {}


def _register(format_type: str):
    def decorator(cls: type) -> type:
        _VALIDATORS[format_type] = cls
        return cls
    return decorator


class FormatChecker:
    """Validates response formats (JSON, markdown, list, code) against expectations."""

    def check(self, results: list[SampleResult]) -> FormatResult:
        to_check = [r for r in results if r.expected_format is not None]
        if not to_check:
            return FormatResult(total=0, valid=0, invalid=0, compliance_rate=1.0)

        failures: list[dict[str, str]] = []
        valid = 0

        for r in to_check:
            fmt = (r.expected_format or "").lower()
            validator = _VALIDATORS.get(fmt)
            if validator is None:
                failures.append({
                    "index": str(r.sample_index),
                    "expected": fmt,
                    "got": "<no validator>",
                    "error": f"Unknown format type: {fmt}",
                })
                continue

            is_valid = validator().validate(r.response)
            if is_valid:
                valid += 1
            else:
                failures.append({
                    "index": str(r.sample_index),
                    "expected": fmt,
                    "got": r.response[:200],
                    "error": f"Response does not match expected format: {fmt}",
                })

        total = len(to_check)
        return FormatResult(
            total=total,
            valid=valid,
            invalid=total - valid,
            compliance_rate=valid / total if total > 0 else 1.0,
            failures=failures,
        )

    def _validate_json(self, text: str) -> bool:
        try:
            json.loads(text)
            return True
        except (json.JSONDecodeError, ValueError):
            return False

    def _validate_markdown(self, text: str) -> bool:
        has_header = bool(re.search(r"^#{1,6}\s", text, re.MULTILINE))
        has_bold = "**" in text or "__" in text
        has_list = bool(re.search(r"^[-*+]\s", text, re.MULTILINE))
        has_link = bool(re.search(r"\[.+\]\(.+\)", text))
        return has_header or has_bold or has_list or has_link

    def _validate_list(self, text: str) -> bool:
        has_bullets = bool(re.search(r"^[-*+]\s", text, re.MULTILINE))
        has_numbered = bool(re.search(r"^\d+[.)]\s", text, re.MULTILINE))
        return has_bullets or has_numbered

    def _validate_code(self, text: str) -> bool:
        has_fenced = bool(re.search(r"```", text))
        has_inline = bool(re.search(r"`[^`]+`", text))
        has_indent = bool(re.search(r"^( {4}|\t)", text, re.MULTILINE))
        return has_fenced or has_inline or has_indent


@_register("json")
class _JsonValidator:
    def validate(self, text: str) -> bool:
        checker = FormatChecker()
        return checker._validate_json(text)


@_register("markdown")
class _MarkdownValidator:
    def validate(self, text: str) -> bool:
        checker = FormatChecker()
        return checker._validate_markdown(text)


@_register("list")
class _ListValidator:
    def validate(self, text: str) -> bool:
        checker = FormatChecker()
        return checker._validate_list(text)


@_register("code")
class _CodeValidator:
    def validate(self, text: str) -> bool:
        checker = FormatChecker()
        return checker._validate_code(text)
