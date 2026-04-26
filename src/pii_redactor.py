"""PII redaction pipeline orchestrator."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from src.config import PipelineStageConfig, RedactorConfig
from src.dataset import DatasetLoader, PIISample
from src.generation import GenerationResult
from src.inference import InferenceRegistry
from src.parser import (
    AnalysisStageResult,
    ClassificationStageResult,
    ParsedRedaction,
    RedactionParser,
)
from src.results import RedactionResult, RedactionRun, StageExecutionResult
from src.validator import RedactionValidator, ValidationResult

logger = logging.getLogger(__name__)


class PIIRedactor:
    """Orchestrates the PII redaction pipeline: load → generate → parse → validate."""

    def __init__(self, config: RedactorConfig):
        self.config = config
        logger.info("Initializing PII redactor with %d configured model profiles", len(config.models))
        self.registry = InferenceRegistry(config.models, seed=config.seed)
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
        logger.info("Processing document %s", sample.id)
        stage_context = self._build_prompt_context(sample)
        analysis_stage_config, classify_stage_config, render_stage_config = self.config.pipeline.stages

        _analysis_parsed, analysis_stage = self._run_analysis_stage(
            sample=sample,
            stage=analysis_stage_config,
            context=stage_context,
        )
        stage_context["stage1_json"] = self._to_pretty_json(analysis_stage.parsed_json)

        _classification_parsed, classification_stage = self._run_classification_stage(
            sample=sample,
            stage=classify_stage_config,
            context=stage_context,
        )
        stage_context["stage2_json"] = self._to_pretty_json(classification_stage.parsed_json)

        final_parsed, final_stage = self._run_render_stage(
            sample=sample,
            stage=render_stage_config,
            context=stage_context,
        )

        stages = [analysis_stage, classification_stage, final_stage]
        validation = self._validate_sample(sample, final_parsed)
        generation = self._merge_generation_results(stages)

        self._log_sample_result(sample.id, final_parsed, validation, stages)

        return RedactionResult(
            sample_id=sample.id,
            original_text=sample.text,
            parsed=final_parsed,
            validation=validation,
            generation=generation,
            stages=stages,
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

        self._warmup_models()

        run = RedactionRun(
            config_path=self.config.config_path,
            input_path=str(path),
            pipeline_models=self._resolve_pipeline_models(),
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
                "config_path": run.config_path,
                "input_path": run.input_path,
                "pipeline_models": run.pipeline_models,
                "total_documents": len(run.results),
                "total_time_seconds": run.total_time_seconds,
            },
            "results": [],
        }

        for result in run.results:
            final_stage = result.stages[-1]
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
                "final_result": self._serialize_stage_execution(final_stage),
                "stages": [self._serialize_stage_execution(stage) for stage in result.stages],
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
        stages: list[StageExecutionResult],
    ) -> None:
        """Log a summary line for a single processed document."""
        gt_status = ""
        if validation.replacement_count_match is not None:
            gt_status = f", GT match={validation.replacement_count_match}"
        if validation.missed_pii is not None:
            gt_status += f", missed_pii={validation.missed_pii}"
        stage_trace = ", ".join(f"{stage.stage_name}:{stage.model_ref}" for stage in stages)

        logger.info(
            "  %s: claimed=%d actual=%d match=%s conf=%s stages=[%s]%s",
            sample_id,
            parsed.replacement_count,
            validation.actual_count,
            validation.count_match,
            parsed.confidence,
            stage_trace,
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

    def _serialize_stage_execution(
        self,
        stage: StageExecutionResult,
    ) -> dict[str, object]:
        """Serialize a single stage execution for JSON output."""
        return {
            "stage_name": stage.stage_name,
            "model_ref": stage.model_ref,
            "model_identifier": stage.model_identifier,
            "provider": stage.provider,
            "raw_output": stage.raw_output,
            "parsed_json": stage.parsed_json,
            "generation_time_ms": stage.generation.latency_ms,
            "tokens_generated": stage.generation.tokens_generated,
            "ttft_ms": stage.generation.time_to_first_token_ms,
        }

    def _merge_generation_results(
        self,
        stages: list[StageExecutionResult],
    ) -> GenerationResult:
        """Merge stage timings into a single end-to-end generation result."""
        total_tokens = sum(stage.generation.tokens_generated for stage in stages)
        total_latency = sum(stage.generation.latency_ms for stage in stages)
        ttft = stages[-1].generation.time_to_first_token_ms
        if len(stages) > 1:
            ttft += sum(stage.generation.latency_ms for stage in stages[:-1])

        return GenerationResult(
            text=stages[-1].raw_output,
            tokens_generated=total_tokens,
            latency_ms=total_latency,
            time_to_first_token_ms=ttft,
        )

    def _build_prompt_context(self, sample: PIISample) -> dict[str, str]:
        """Build formatting variables shared by all stage prompts."""
        return {
            "text": sample.text,
            "replacement": self.config.redaction.replacement,
            "pii_types_json": json.dumps(self.config.redaction.pii_types, ensure_ascii=False),
            "stage1_json": "{}",
            "stage2_json": "{}",
        }

    def _run_analysis_stage(
        self,
        sample: PIISample,
        stage: PipelineStageConfig,
        context: dict[str, str],
    ) -> tuple[AnalysisStageResult, StageExecutionResult]:
        """Execute the analysis stage and parse its strict JSON output."""
        generation = self._generate_for_stage(sample, stage, context)
        try:
            parsed = self.parser.parse_analysis(generation.text)
        except ValueError as exc:
            raise ValueError(self._format_stage_parse_error(stage.name, exc, generation.text)) from exc
        stage_result = self._build_stage_result(
            stage=stage,
            raw_output=generation.text,
            generation=generation,
            parsed_json=self.parser.serialize_analysis(parsed),
        )
        return parsed, stage_result

    def _run_classification_stage(
        self,
        sample: PIISample,
        stage: PipelineStageConfig,
        context: dict[str, str],
    ) -> tuple[ClassificationStageResult, StageExecutionResult]:
        """Execute the classification stage and parse its strict JSON output."""
        generation = self._generate_for_stage(sample, stage, context)
        try:
            parsed = self.parser.parse_classification(generation.text)
        except ValueError as exc:
            raise ValueError(self._format_stage_parse_error(stage.name, exc, generation.text)) from exc
        stage_result = self._build_stage_result(
            stage=stage,
            raw_output=generation.text,
            generation=generation,
            parsed_json=self.parser.serialize_classification(parsed),
        )
        return parsed, stage_result

    def _run_render_stage(
        self,
        sample: PIISample,
        stage: PipelineStageConfig,
        context: dict[str, str],
    ) -> tuple[ParsedRedaction, StageExecutionResult]:
        """Execute the final render stage and parse its strict JSON output."""
        generation = self._generate_for_stage(sample, stage, context)
        try:
            parsed = self.parser.parse_final(generation.text)
        except ValueError as exc:
            raise ValueError(self._format_stage_parse_error(stage.name, exc, generation.text)) from exc
        stage_result = self._build_stage_result(
            stage=stage,
            raw_output=generation.text,
            generation=generation,
            parsed_json=self.parser.serialize_final(parsed),
        )
        return parsed, stage_result

    def _generate_for_stage(
        self,
        sample: PIISample,
        stage: PipelineStageConfig,
        context: dict[str, str],
    ) -> GenerationResult:
        """Render prompts and invoke the configured model for a stage."""
        client = self.registry.get_client(stage.model_ref)
        system_prompt = stage.prompt.system_prompt.format(**context)
        user_message = stage.prompt.user_template.format(**context)

        logger.info(
            "Document %s stage %s using model_ref=%s (%s)",
            sample.id,
            stage.name,
            stage.model_ref,
            client.model_identifier,
        )
        return client.generate(system_prompt=system_prompt, user_message=user_message)

    def _build_stage_result(
        self,
        stage: PipelineStageConfig,
        raw_output: str,
        generation: GenerationResult,
        parsed_json: dict[str, object],
    ) -> StageExecutionResult:
        """Construct a serializable stage execution result."""
        client = self.registry.get_client(stage.model_ref)
        provider = self.config.models[stage.model_ref].provider
        return StageExecutionResult(
            stage_name=stage.name,
            model_ref=stage.model_ref,
            model_identifier=client.model_identifier,
            provider=provider,
            raw_output=raw_output,
            parsed_json=parsed_json,
            generation=generation,
        )

    def _resolve_pipeline_models(self) -> dict[str, str]:
        """Resolve every stage to its effective model identifier."""
        return {
            stage.name: self.registry.resolve_identifier(stage.model_ref)
            for stage in self.config.pipeline.stages
        }

    def _warmup_models(self) -> None:
        """Warm up each distinct model profile used by the pipeline once."""
        warmed_refs: set[str] = set()
        for stage in self.config.pipeline.stages:
            if stage.model_ref in warmed_refs:
                continue
            self.registry.warmup(stage.model_ref)
            warmed_refs.add(stage.model_ref)

    def _to_pretty_json(self, data: dict[str, object]) -> str:
        """Convert parsed stage payloads into readable JSON for next-stage prompts."""
        return json.dumps(data, ensure_ascii=False, indent=2)

    def _format_stage_parse_error(self, stage_name: str, error: ValueError, raw_output: str) -> str:
        """Build an actionable parse error with a snippet of raw model output."""
        snippet = raw_output.strip().replace("\n", "\\n")
        if len(snippet) > 400:
            snippet = f"{snippet[:400]}..."
        return f"Failed to parse {stage_name} output: {error}. Raw output snippet: {snippet}"
