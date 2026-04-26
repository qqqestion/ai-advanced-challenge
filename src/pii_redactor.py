"""PII redaction pipeline orchestrator."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.config import RedactorConfig
from src.dataset import DatasetLoader, PIISample
from src.model import GenerationResult, PIImodel
from src.parser import ParsedRedaction, RedactionParser
from src.validator import RedactionValidator, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class RedactionResult:
    """Complete result for a single document."""

    sample_id: str
    original_text: str
    parsed: ParsedRedaction
    validation: ValidationResult
    generation: GenerationResult


@dataclass
class RedactionRun:
    """Results of a complete redaction run."""

    results: list[RedactionResult] = field(default_factory=list)
    total_time_seconds: float = 0.0
    config_path: str = ""
    model_path: str = ""


class PIIRedactor:
    """Orchestrates the PII redaction pipeline: load → generate → parse → validate."""

    def __init__(self, config: RedactorConfig):
        self.config = config
        logger.info("Initializing PII redactor with model: %s", config.model.path)
        self.model = PIImodel(config.model, seed=config.seed)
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
        generation = self.model.generate(
            system_prompt=self.config.prompt.system_prompt,
            user_message=user_message,
        )

        parsed = self.parser.parse(generation.text)

        validation = self.validator.validate(
            parsed=parsed,
            expected_replacements=sample.expected_replacements,
            expected_redacted_text=sample.expected_redacted_text,
            original_text=sample.text,
        )

        self._log_sample_result(sample.id, parsed, validation)

        return RedactionResult(
            sample_id=sample.id,
            original_text=sample.text,
            parsed=parsed,
            validation=validation,
            generation=generation,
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
    ) -> None:
        """Log a summary line for a single processed document."""
        gt_status = ""
        if validation.replacement_count_match is not None:
            gt_status = f", GT match={validation.replacement_count_match}"
        if validation.missed_pii is not None:
            gt_status += f", missed_pii={validation.missed_pii}"

        logger.info(
            "  %s: claimed=%d actual=%d match=%s conf=%s%s",
            sample_id,
            parsed.replacement_count,
            validation.actual_count,
            validation.count_match,
            parsed.confidence,
            gt_status,
        )
