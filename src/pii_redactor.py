"""PII redaction pipeline orchestrator."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from src.config import RedactorConfig
from src.dataset import DatasetLoader, PIISample
from src.generation import GenerationResult
from src.major_model import MajorPIIModel
from src.model import PIImodel
from src.parser import ParsedRedaction, RedactionParser
from src.results import RedactionResult, RedactionRun
from src.validator import RedactionValidator, ValidationResult

logger = logging.getLogger(__name__)


class PIIRedactor:
    """Orchestrates the PII redaction pipeline: load → generate → parse → validate."""

    def __init__(self, config: RedactorConfig):
        self.config = config
        logger.info("Initializing PII redactor with model: %s", config.model.path)
        self.model = PIImodel(config.model, seed=config.seed)
        self.major_model: MajorPIIModel | None = None
        if config.major_model.enabled:
            self.major_model = MajorPIIModel(config.major_model)
            logger.info("Enabled fallback model: %s", self.major_model.model_name)
        self.parser = RedactionParser()
        self.validator = RedactionValidator(replacement=config.redaction.replacement)
        self.loader = DatasetLoader()

    def redact_single(self, sample: PIISample) -> RedactionResult:
        """Process a single document through the full pipeline.

        Args:
            sample: Input document with optional ground-truth annotations.

        Returns:
            RedactionResult containing parsed output, validation, and generation metrics.
        """
        user_message = self.config.prompt.user_template.format(text=sample.text)

        logger.info("Processing document %s", sample.id)
        local_generation = self.model.generate(
            system_prompt=self.config.prompt.system_prompt,
            user_message=user_message,
        )

        local_parsed = self.parser.parse(local_generation.text)
        local_validation = self._validate_sample(sample, local_parsed)

        major_model_called = False
        major_model_name: str | None = None
        major_model_error: str | None = None
        major_generation: GenerationResult | None = None
        major_parsed: ParsedRedaction | None = None
        major_validation: ValidationResult | None = None

        parsed = local_parsed
        validation = local_validation
        generation = local_generation

        if self.major_model is not None and local_parsed.confidence != "HIGH":
            major_model_called = True
            major_model_name = self.major_model.model_name
            logger.info(
                "Local confidence for %s is %s; calling fallback model %s",
                sample.id,
                local_parsed.confidence,
                major_model_name,
            )
            try:
                major_generation = self.major_model.generate(
                    system_prompt=self.config.prompt.system_prompt,
                    user_message=user_message,
                )
                major_parsed = self.parser.parse(major_generation.text)
                major_validation = self._validate_sample(sample, major_parsed)
                parsed = major_parsed
                validation = major_validation
                generation = self._merge_generation_results(local_generation, major_generation)
            except Exception as exc:
                major_model_error = str(exc)
                logger.exception(
                    "Fallback model failed for %s; using local result instead.",
                    sample.id,
                )

        self._log_sample_result(sample.id, parsed, validation, major_model_called)

        return RedactionResult(
            sample_id=sample.id,
            original_text=sample.text,
            parsed=parsed,
            validation=validation,
            generation=generation,
            local_parsed=local_parsed,
            local_validation=local_validation,
            local_generation=local_generation,
            major_model_called=major_model_called,
            major_model_name=major_model_name,
            major_model_error=major_model_error,
            major_parsed=major_parsed,
            major_validation=major_validation,
            major_generation=major_generation,
        )

    def run(self, input_path: Path | None = None, limit: int | None = None) -> RedactionRun:
        """Run redaction on all documents in the dataset.

        Args:
            input_path: Override the config input path if provided.
            limit: Maximum number of documents to process (None = all).

        Returns:
            RedactionRun with all results and timing metadata.
        """
        path = input_path or Path(self.config.data.input_path)
        logger.info("Loading dataset from %s", path)
        samples = self.loader.load(path)
        if limit is not None:
            samples = samples[:limit]
            logger.info("Limiting to first %d documents", len(samples))
        else:
            logger.info("Loaded %d documents", len(samples))

        self.model.warmup()

        run = RedactionRun(
            config_path=str(path),
            model_path=self.config.model.path,
            major_model_path=self.major_model.model_name if self.major_model is not None else None,
        )

        start_time = time.perf_counter()

        for i, sample in enumerate(samples, start=1):
            logger.info("Processing %d/%d: %s", i, len(samples), sample.id)
            result = self.redact_single(sample)
            run.results.append(result)

        run.total_time_seconds = time.perf_counter() - start_time
        logger.info(
            "Redaction complete: %d documents in %.1f seconds",
            len(run.results),
            run.total_time_seconds,
        )

        return run

    def save_results(self, run: RedactionRun, output_dir: Path) -> Path:
        """Save results to a JSON file with metadata.

        Args:
            run: The redaction run results.
            output_dir: Directory to write the output file.

        Returns:
            Path to the written JSON file.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "redaction_results.json"

        data = {
            "metadata": {
                "model_path": run.model_path,
                "major_model_path": run.major_model_path,
                "config_path": run.config_path,
                "total_documents": len(run.results),
                "total_time_seconds": run.total_time_seconds,
            },
            "results": [],
        }

        for result in run.results:
            data["results"].append({
                "sample_id": result.sample_id,
                "original_text": result.original_text,
                "redacted_text": result.parsed.redacted_text,
                "model_response": result.parsed.clean_output,
                "claimed_replacements": result.parsed.replacement_count,
                "actual_replacements": result.validation.actual_count,
                "count_match": result.validation.count_match,
                "confidence": result.parsed.confidence,
                "expected_replacements": result.validation.expected_replacements,
                "replacement_count_match": result.validation.replacement_count_match,
                "actual_count_match": result.validation.actual_count_match,
                "missed_pii": result.validation.missed_pii,
                "text_match": result.validation.text_match,
                "generation_time_ms": result.generation.latency_ms,
                "tokens_generated": result.generation.tokens_generated,
                "ttft_ms": result.generation.time_to_first_token_ms,
                "major_model_called": result.major_model_called,
                "major_model_name": result.major_model_name,
                "major_model_error": result.major_model_error,
                "local_result": self._serialize_stage_result(
                    parsed=result.local_parsed,
                    validation=result.local_validation,
                    generation=result.local_generation,
                ),
                "major_result": self._serialize_stage_result(
                    parsed=result.major_parsed,
                    validation=result.major_validation,
                    generation=result.major_generation,
                ) if (
                    result.major_parsed is not None
                    and result.major_validation is not None
                    and result.major_generation is not None
                ) else None,
            })

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info("Results saved to %s", output_path)
        return output_path

    def _log_sample_result(
        self,
        sample_id: str,
        parsed: ParsedRedaction,
        validation: ValidationResult,
        major_model_called: bool,
    ) -> None:
        """Log a summary line for a single processed document."""
        gt_status = ""
        if validation.replacement_count_match is not None:
            gt_status = f", GT match={validation.replacement_count_match}"
        if validation.missed_pii is not None:
            gt_status += f", missed_pii={validation.missed_pii}"

        logger.info(
            "  %s: claimed=%d actual=%d match=%s conf=%s fallback=%s%s",
            sample_id,
            parsed.replacement_count,
            validation.actual_count,
            validation.count_match,
            parsed.confidence,
            major_model_called,
            gt_status,
        )

    def _validate_sample(
        self,
        sample: PIISample,
        parsed: ParsedRedaction,
    ) -> ValidationResult:
        """Validate a parsed answer against self-checks and optional ground truth."""
        return self.validator.validate(
            parsed=parsed,
            expected_replacements=sample.expected_replacements,
            expected_redacted_text=sample.expected_redacted_text,
            original_text=sample.text,
        )

    def _serialize_stage_result(
        self,
        parsed: ParsedRedaction,
        validation: ValidationResult,
        generation: GenerationResult,
    ) -> dict[str, object]:
        """Serialize a single model stage for JSON output."""
        return {
            "redacted_text": parsed.redacted_text,
            "model_response": parsed.clean_output,
            "claimed_replacements": parsed.replacement_count,
            "actual_replacements": validation.actual_count,
            "count_match": validation.count_match,
            "confidence": parsed.confidence,
            "expected_replacements": validation.expected_replacements,
            "replacement_count_match": validation.replacement_count_match,
            "actual_count_match": validation.actual_count_match,
            "missed_pii": validation.missed_pii,
            "text_match": validation.text_match,
            "generation_time_ms": generation.latency_ms,
            "tokens_generated": generation.tokens_generated,
            "ttft_ms": generation.time_to_first_token_ms,
        }

    def _merge_generation_results(
        self,
        local_generation: GenerationResult,
        major_generation: GenerationResult,
    ) -> GenerationResult:
        """Merge stage timings into a single end-to-end generation result."""
        return GenerationResult(
            text=major_generation.text,
            tokens_generated=local_generation.tokens_generated + major_generation.tokens_generated,
            latency_ms=local_generation.latency_ms + major_generation.latency_ms,
            time_to_first_token_ms=local_generation.latency_ms + major_generation.time_to_first_token_ms,
        )
