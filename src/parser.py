"""Parser for strict JSON model outputs."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass


@dataclass
class ParsedRedaction:
    """Structured output from the final render stage."""

    replacement_count: int
    redacted_text: str
    confidence: str
    raw_output: str
    clean_output: str


@dataclass
class AnalysisCandidate:
    """Candidate PII mention surfaced during the analysis stage."""

    id: str
    text: str
    context: str
    pii_type_hint: str


@dataclass
class AnalysisStageResult:
    """Parsed JSON payload from the analysis stage."""

    normalized_text: str
    language: str
    contains_pii: bool
    candidates: list[AnalysisCandidate]


@dataclass
class ClassificationDecision:
    """Decision emitted for one analysis candidate."""

    id: str
    text: str
    action: str
    pii_type: str
    confidence: str


@dataclass
class ClassificationStageResult:
    """Parsed JSON payload from the decision stage."""

    contains_pii: bool
    document_confidence: str
    decisions: list[ClassificationDecision]


class RedactionParser:
    """Parse strict JSON outputs for every stage of the pipeline."""

    VALID_CONFIDENCE = {"HIGH", "MEDIUM", "LOW"}
    VALID_ACTIONS = {"redact", "keep"}

    def parse_analysis(self, raw_output: str) -> AnalysisStageResult:
        """Parse the analysis stage JSON payload."""
        data, _ = self._load_json_object(raw_output)
        candidates_raw = self._coerce_list_field(data, "candidates")

        candidates: list[AnalysisCandidate] = []
        for index, candidate_raw in enumerate(candidates_raw):
            candidates.append(self._normalize_candidate(candidate_raw, index))

        return AnalysisStageResult(
            normalized_text=self._coerce_str_field(
                data,
                "normalized_text",
                alternate_names=("text", "original_text"),
            ),
            language=self._optional_str(data, ("language", "lang")) or "other",
            contains_pii=self._coerce_bool_field(data, "contains_pii", default=bool(candidates)),
            candidates=candidates,
        )

    def parse_classification(self, raw_output: str) -> ClassificationStageResult:
        """Parse the classification stage JSON payload."""
        data, _ = self._load_json_object(raw_output)
        decisions_raw = self._coerce_list_field(data, "decisions")

        decisions: list[ClassificationDecision] = []
        for index, decision_raw in enumerate(decisions_raw):
            decisions.append(self._normalize_decision(decision_raw, index, data))

        return ClassificationStageResult(
            contains_pii=self._coerce_bool_field(data, "contains_pii", default=bool(decisions)),
            document_confidence=self._confidence_or_default(data, "document_confidence", default="LOW"),
            decisions=decisions,
        )

    def parse_final(self, raw_output: str) -> ParsedRedaction:
        """Parse the final rendering stage JSON payload."""
        data, clean_output = self._load_json_object(raw_output)
        replacement_count = self._coerce_int_field(data, "replacement_count")
        if replacement_count < 0:
            raise ValueError("'replacement_count' must be non-negative.")

        return ParsedRedaction(
            replacement_count=replacement_count,
            redacted_text=self._require_str(data, "redacted_text"),
            confidence=self._confidence_or_default(data, "confidence", default="LOW"),
            raw_output=raw_output,
            clean_output=clean_output,
        )

    def serialize_analysis(self, parsed: AnalysisStageResult) -> dict[str, object]:
        """Serialize the parsed analysis payload back to JSON-compatible data."""
        return asdict(parsed)

    def serialize_classification(self, parsed: ClassificationStageResult) -> dict[str, object]:
        """Serialize the parsed classification payload back to JSON-compatible data."""
        return asdict(parsed)

    def serialize_final(self, parsed: ParsedRedaction) -> dict[str, object]:
        """Serialize the parsed final payload back to JSON-compatible data."""
        return {
            "redacted_text": parsed.redacted_text,
            "replacement_count": parsed.replacement_count,
            "confidence": parsed.confidence,
        }

    def count_replacements(self, text: str, replacement: str = "[####]") -> int:
        """Count actual occurrences of the replacement string in text."""
        return text.count(replacement)

    def _load_json_object(self, raw_output: str) -> tuple[dict[str, object], str]:
        """Extract and decode the final JSON object from raw model output."""
        stripped_output = self._remove_reasoning(raw_output).strip()
        json_text = self._extract_json_object(stripped_output)
        try:
            payload = json.loads(json_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Model output is not valid JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError("Model output JSON must be an object.")
        return payload, json_text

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

    def _extract_json_object(self, text: str) -> str:
        """Extract a JSON object from model output, tolerating wrappers and fences."""
        decoder = json.JSONDecoder()
        candidates: list[str] = []
        for index, char in enumerate(text):
            if char != "{":
                continue
            try:
                _, offset = decoder.raw_decode(text[index:])
            except json.JSONDecodeError:
                continue

            candidate = text[index:index + offset].strip()
            trailing = text[index + offset:].strip()
            if trailing and len(trailing) > 80:
                continue
            candidates.append(candidate)

        if candidates:
            return max(candidates, key=len)

        raise ValueError("Could not extract a JSON object from model output.")

    def _require_mapping(self, value: object, field_name: str) -> dict[str, object]:
        """Validate that a value is a JSON object."""
        if not isinstance(value, dict):
            raise ValueError(f"'{field_name}' must be an object.")
        return value

    def _coerce_list_field(self, data: dict[str, object], field_name: str) -> list[object]:
        """Return a list field, normalizing common near-valid JSON variants."""
        value = data.get(field_name)
        if value is None:
            return []
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            return list(value.values())
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            try:
                decoded = json.loads(stripped)
            except json.JSONDecodeError:
                return [value]
            if isinstance(decoded, list):
                return decoded
            if isinstance(decoded, dict):
                return list(decoded.values())
        raise ValueError(f"'{field_name}' must be a list.")

    def _require_list(self, data: dict[str, object], field_name: str) -> list[object]:
        """Validate that a JSON field is a list."""
        value = data.get(field_name)
        if not isinstance(value, list):
            raise ValueError(f"'{field_name}' must be a list.")
        return value

    def _require_str(
        self,
        data: dict[str, object],
        field_name: str,
        prefix: str | None = None,
    ) -> str:
        """Validate that a JSON field is a string."""
        value = data.get(field_name)
        if not isinstance(value, str):
            label = f"{prefix}.{field_name}" if prefix else field_name
            raise ValueError(f"'{label}' must be a string.")
        return value

    def _require_bool(self, data: dict[str, object], field_name: str) -> bool:
        """Validate that a JSON field is a boolean."""
        value = data.get(field_name)
        if not isinstance(value, bool):
            raise ValueError(f"'{field_name}' must be a boolean.")
        return value

    def _coerce_bool_field(
        self,
        data: dict[str, object],
        field_name: str,
        default: bool | None = None,
    ) -> bool:
        """Parse booleans from strict or stringified JSON fields."""
        value = data.get(field_name)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1"}:
                return True
            if normalized in {"false", "no", "0"}:
                return False
        if default is not None:
            return default
        raise ValueError(f"'{field_name}' must be a boolean.")

    def _require_int(self, data: dict[str, object], field_name: str) -> int:
        """Validate that a JSON field is an integer."""
        value = data.get(field_name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError(f"'{field_name}' must be an integer.")
        return value

    def _coerce_int_field(self, data: dict[str, object], field_name: str) -> int:
        """Parse integers from strict or stringified JSON fields."""
        value = data.get(field_name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.isdigit() or (stripped.startswith("-") and stripped[1:].isdigit()):
                return int(stripped)
        raise ValueError(f"'{field_name}' must be an integer.")

    def _coerce_str_field(
        self,
        data: dict[str, object],
        field_name: str,
        alternate_names: tuple[str, ...] = (),
    ) -> str:
        """Return a string field using fallback names when needed."""
        candidate_names = (field_name, *alternate_names)
        for name in candidate_names:
            value = data.get(name)
            if isinstance(value, str):
                return value
        raise ValueError(f"'{field_name}' must be a string.")

    def _require_confidence(
        self,
        data: dict[str, object],
        field_name: str,
        prefix: str | None = None,
    ) -> str:
        """Validate that a JSON field contains a supported confidence label."""
        value = self._require_str(data, field_name, prefix)
        normalized = value.upper()
        if normalized not in self.VALID_CONFIDENCE:
            label = f"{prefix}.{field_name}" if prefix else field_name
            raise ValueError(f"'{label}' must be one of {sorted(self.VALID_CONFIDENCE)}.")
        return normalized

    def _normalize_candidate(self, raw_candidate: object, index: int) -> AnalysisCandidate:
        """Normalize one candidate entry into the canonical analysis schema."""
        if isinstance(raw_candidate, str):
            return AnalysisCandidate(
                id=f"c{index + 1}",
                text=raw_candidate,
                context="",
                pii_type_hint="unknown",
            )

        candidate = self._require_mapping(raw_candidate, f"candidates[{index}]")
        candidate_id = self._optional_str(candidate, ("id", "candidate_id", "key")) or f"c{index + 1}"
        text = self._optional_str(candidate, ("text", "value", "candidate", "span")) or ""
        pii_type_hint = self._optional_str(candidate, ("pii_type_hint", "pii_type", "type")) or "unknown"
        context = self._optional_str(candidate, ("context", "surrounding_text", "source_context")) or ""
        return AnalysisCandidate(
            id=candidate_id,
            text=text,
            context=context,
            pii_type_hint=pii_type_hint,
        )

    def _normalize_decision(
        self,
        raw_decision: object,
        index: int,
        payload: dict[str, object],
    ) -> ClassificationDecision:
        """Normalize one decision entry into the canonical classification schema."""
        if isinstance(raw_decision, str):
            return ClassificationDecision(
                id=f"c{index + 1}",
                text=raw_decision,
                action="redact",
                pii_type="unknown",
                confidence=self._require_confidence(payload, "document_confidence"),
            )

        decision = self._require_mapping(raw_decision, f"decisions[{index}]")
        action = (
            self._optional_str(decision, ("action", "decision"))
            or "redact"
        ).lower()
        if action not in self.VALID_ACTIONS:
            raise ValueError(f"Invalid action in decisions[{index}]: {action}")

        pii_type = self._optional_str(decision, ("pii_type", "pii_type_hint", "type")) or "unknown"
        if action == "keep":
            pii_type = "none"

        decision_confidence = self._optional_str(decision, ("confidence",))
        if decision_confidence is None:
            decision_confidence = self._require_confidence(payload, "document_confidence")

        return ClassificationDecision(
            id=self._optional_str(decision, ("id", "candidate_id", "key")) or f"c{index + 1}",
            text=self._optional_str(decision, ("text", "value", "candidate", "span")) or "",
            action=action,
            pii_type=pii_type,
            confidence=self._normalize_confidence_value(decision_confidence, f"decisions[{index}].confidence"),
        )

    def _optional_str(self, data: dict[str, object], field_names: tuple[str, ...]) -> str | None:
        """Return the first available string value for a list of candidate field names."""
        for field_name in field_names:
            value = data.get(field_name)
            if isinstance(value, str):
                return value
        return None

    def _normalize_confidence_value(self, value: str, field_name: str) -> str:
        """Validate and normalize a confidence string."""
        normalized = value.upper()
        if normalized not in self.VALID_CONFIDENCE:
            raise ValueError(f"'{field_name}' must be one of {sorted(self.VALID_CONFIDENCE)}.")
        return normalized

    def _confidence_or_default(
        self,
        data: dict[str, object],
        field_name: str,
        default: str,
    ) -> str:
        """Return a confidence value or a conservative default."""
        value = self._optional_str(data, (field_name,))
        if value is None:
            return default
        return self._normalize_confidence_value(value, field_name)
