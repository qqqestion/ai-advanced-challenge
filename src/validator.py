"""Validation of model self-checks and accuracy."""
from __future__ import annotations

from dataclasses import dataclass

from src.parser import ParsedRedaction


@dataclass
class ValidationResult:
    """Result of validating a single redaction output."""

    count_match: bool
    claimed_count: int
    actual_count: int
    confidence: str

    expected_replacements: int | None
    replacement_count_match: bool | None  # claimed vs expected
    actual_count_match: bool | None  # actual vs expected (NEW)
    missed_pii: bool | None
    text_match: bool | None


class RedactionValidator:
    """Validates model self-checks and compares with ground truth."""

    def __init__(self, replacement: str = "[####]"):
        self.replacement = replacement

    def validate(
        self,
        parsed: ParsedRedaction,
        expected_replacements: int | None = None,
        expected_redacted_text: str | None = None,
        original_text: str = "",
    ) -> ValidationResult:
        """Validate parsed model output against self-checks and ground truth.

        Performs three checks:
        1. Self-check: whether claimed count matches actual replacement count in text.
        2. Ground-truth count: whether claimed count matches expected count (if provided).
        3. Missed PII: whether any PII substrings from ground truth still appear unredacted.

        Args:
            parsed: The parsed model output.
            expected_replacements: Ground-truth replacement count (optional).
            expected_redacted_text: Ground-truth redacted text for PII extraction (optional).
            original_text: The original unredacted text.

        Returns:
            ValidationResult with all check outcomes.
        """
        actual_count = parsed.redacted_text.count(self.replacement)
        count_match = parsed.replacement_count == actual_count

        replacement_count_match: bool | None = None
        actual_count_match: bool | None = None
        if expected_replacements is not None:
            replacement_count_match = parsed.replacement_count == expected_replacements
            actual_count_match = actual_count == expected_replacements

        missed_pii: bool | None = None
        text_match: bool | None = None
        if expected_redacted_text is not None:
            text_match = parsed.redacted_text.strip() == expected_redacted_text.strip()
            if original_text:
                pii_substrings = self._extract_pii_substrings(
                    original_text, expected_redacted_text
                )
                missed_pii = self._check_missed_pii(parsed.redacted_text, pii_substrings)

        return ValidationResult(
            count_match=count_match,
            claimed_count=parsed.replacement_count,
            actual_count=actual_count,
            confidence=parsed.confidence,
            expected_replacements=expected_replacements,
            replacement_count_match=replacement_count_match,
            actual_count_match=actual_count_match,
            missed_pii=missed_pii,
            text_match=text_match,
        )

    def _extract_pii_substrings(self, original: str, expected_redacted: str) -> list[str]:
        """Diff original vs expected_redacted to find PII substrings that were replaced.

        Walks both strings in parallel. When expected_redacted has a replacement marker,
        the corresponding span in original is the PII value.
        """
        pii_values: list[str] = []
        replacement_len = len(self.replacement)
        oi = 0  # original index
        ri = 0  # redacted index

        while ri < len(expected_redacted) and oi < len(original):
            if expected_redacted[ri:ri + replacement_len] == self.replacement:
                pii_start = oi
                ri += replacement_len
                oi = self._find_resume_index(original, expected_redacted, oi, ri)
                if oi > pii_start:
                    pii_values.append(original[pii_start:oi])
            elif expected_redacted[ri] == original[oi]:
                ri += 1
                oi += 1
            else:
                oi += 1

        return pii_values

    def _find_resume_index(
        self,
        original: str,
        expected_redacted: str,
        original_start: int,
        redacted_pos: int,
    ) -> int:
        """Find where original text resumes matching expected_redacted after a replacement.

        Scans forward from original_start looking for a substring matching the text
        in expected_redacted starting at redacted_pos.
        """
        if redacted_pos >= len(expected_redacted):
            return len(original)

        window_size = min(3, len(expected_redacted) - redacted_pos)
        target = expected_redacted[redacted_pos:redacted_pos + window_size]
        if not target:
            return len(original)

        idx = original.find(target, original_start)
        if idx == -1:
            return len(original)
        return idx

    def _check_missed_pii(self, redacted_text: str, pii_substrings: list[str]) -> bool:
        """Check if any original PII substrings still appear in the redacted text."""
        for pii in pii_substrings:
            stripped = pii.strip()
            if stripped and stripped in redacted_text:
                return True
        return False
