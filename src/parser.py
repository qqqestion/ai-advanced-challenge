"""Parser for model PII redaction output."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ParsedRedaction:
    """Structured output from the model."""

    replacement_count: int
    redacted_text: str
    confidence: str
    raw_output: str
    clean_output: str


class RedactionParser:
    """Parses structured model output into ParsedRedaction."""

    VALID_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}
    _STRUCTURED_BLOCK_PATTERN = re.compile(
        r"##\s*Число замен\s*\n\s*(?P<count>\d+)\s*\n"
        r"##\s*Текст\s*\n(?P<text>.*?)\n"
        r"##\s*Уверенность\s*\n\s*(?P<confidence>[A-Za-z]+)",
        re.DOTALL,
    )

    def parse(self, raw_output: str) -> ParsedRedaction:
        """Parse model output into structured fields.

        Tries to extract three sections delimited by ## headers.
        Falls back to safe defaults for any missing or malformed sections.

        Args:
            raw_output: The raw text output from the model.

        Returns:
            ParsedRedaction with extracted or default values. Never raises.
        """
        stripped_output = self._remove_reasoning(raw_output).strip()
        structured_output = self._extract_structured_output(stripped_output)
        if structured_output is None:
            return ParsedRedaction(
                replacement_count=0,
                redacted_text="",
                confidence="LOW",
                raw_output=raw_output,
                clean_output=stripped_output,
            )

        normalized = self._normalize_output(structured_output)
        replacement_count = self._extract_count(normalized)
        redacted_text = self._extract_text(normalized)
        confidence = self._extract_confidence(normalized)

        return ParsedRedaction(
            replacement_count=replacement_count,
            redacted_text=redacted_text,
            confidence=confidence,
            raw_output=raw_output,
            clean_output=structured_output,
        )

    def _remove_reasoning(self, text: str) -> str:
        """Remove model reasoning blocks from the generated output."""
        patterns = [
            r"<\|thinking\|>.*?<\|/thinking\|>",
            r"<thinking>.*?</thinking>",
            r"<think>.*?</think>",
            r"<reasoning>.*?</reasoning>",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.DOTALL)
        return text

    def _normalize_output(self, text: str) -> str:
        """Trim auxiliary prefixes and keep the structured answer for parsing."""
        match = re.search(r"##\s+\w+", text)
        if match:
            return text[match.start():]
        return text

    def _extract_structured_output(self, text: str) -> str | None:
        """Extract the final structured answer block from the model output."""
        matches = list(self._STRUCTURED_BLOCK_PATTERN.finditer(text))
        for match in reversed(matches):
            confidence = match.group("confidence").upper()
            if confidence not in self.VALID_CONFIDENCE:
                continue

            redacted_text = match.group("text").strip()
            if self._looks_like_placeholder(redacted_text):
                continue

            trailing_text = text[match.end():].strip()
            if trailing_text and len(trailing_text) > 80:
                continue

            return match.group(0).strip()
        return None

    def _looks_like_placeholder(self, text: str) -> bool:
        """Return True when extracted text looks like a copied template placeholder."""
        stripped = text.strip()
        return bool(re.fullmatch(r"<[^>]+>", stripped))

    def count_replacements(self, text: str, replacement: str = "[####]") -> int:
        """Count actual occurrences of the replacement string in text."""
        return text.count(replacement)

    def _extract_count(self, text: str) -> int:
        """Extract the integer after the '## Число замен' header."""
        pattern = r"##\s*Число замен\s*\n\s*(\d+)"
        match = re.search(pattern, text)
        if match is None:
            return 0
        try:
            return int(match.group(1))
        except (ValueError, IndexError):
            return 0

    def _extract_text(self, text: str) -> str:
        """Extract text between '## Текст' and '## Уверенность' headers."""
        pattern = r"##\s*Текст\s*\n(.*?)(?=##\s*Уверенность|$)"
        match = re.search(pattern, text, re.DOTALL)
        if match is None:
            return text
        return match.group(1).strip()

    def _extract_confidence(self, text: str) -> str:
        """Extract the confidence level after '## Уверенность' header."""
        pattern = r"##\s*Уверенность\s*\n\s*(\w+)"
        match = re.search(pattern, text)
        if match is None:
            return "LOW"
        value = match.group(1).upper()
        if value not in self.VALID_CONFIDENCE:
            return "LOW"
        return value
