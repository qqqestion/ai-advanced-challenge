"""Generate markdown report from PII redaction results."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generation import GenerationResult
from src.parser import ParsedRedaction
from src.report import ReportGenerator
from src.results import RedactionRun, RedactionResult, StageExecutionResult
from src.validator import ValidationResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _deserialize_parsed_redaction(data: dict[str, object], raw_output: str) -> ParsedRedaction:
    """Rebuild the parsed final redaction from serialized JSON fields."""
    replacement_count = data.get("replacement_count", data.get("claimed_replacements", 0))
    redacted_text = data.get("redacted_text", "")
    confidence = data.get("confidence", "LOW")
    if not isinstance(replacement_count, int):
        raise ValueError("Serialized replacement_count must be an integer.")
    if not isinstance(redacted_text, str):
        raise ValueError("Serialized redacted_text must be a string.")
    if not isinstance(confidence, str):
        raise ValueError("Serialized confidence must be a string.")

    clean_output = json.dumps(data, ensure_ascii=False)
    return ParsedRedaction(
        replacement_count=replacement_count,
        redacted_text=redacted_text,
        confidence=confidence,
        raw_output=raw_output,
        clean_output=clean_output,
    )


def _deserialize_stage_execution(data: dict[str, object]) -> StageExecutionResult:
    """Rebuild one stage execution from serialized JSON."""
    parsed_json = data.get("parsed_json")
    if not isinstance(parsed_json, dict):
        parsed_json = {
            "redacted_text": data.get("redacted_text", ""),
            "replacement_count": data.get("replacement_count", data.get("claimed_replacements", 0)),
            "confidence": data.get("confidence", "LOW"),
        }

    raw_output = data.get("raw_output", data.get("model_response", ""))
    if not isinstance(raw_output, str):
        raise ValueError("Serialized raw_output must be a string.")

    generation = GenerationResult(
        text=raw_output,
        tokens_generated=int(data.get("tokens_generated", 0)),
        latency_ms=float(data.get("generation_time_ms", 0.0)),
        time_to_first_token_ms=float(data.get("ttft_ms", 0.0)),
    )
    return StageExecutionResult(
        stage_name=str(data.get("stage_name", "final")),
        model_ref=str(data.get("model_ref", "unknown")),
        model_identifier=str(data.get("model_identifier", data.get("model_ref", "unknown"))),
        provider=str(data.get("provider", "unknown")),
        raw_output=raw_output,
        parsed_json=parsed_json,
        generation=generation,
    )


def load_run(results_path: Path) -> RedactionRun:
    """Load a RedactionRun from a JSON file."""
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    with open(results_path, encoding="utf-8") as f:
        data = json.load(f)

    metadata = data.get("metadata", {})
    run = RedactionRun(
        total_time_seconds=metadata.get("total_time_seconds", 0.0),
        config_path=metadata.get("config_path", ""),
        input_path=metadata.get("input_path", ""),
        pipeline_models=metadata.get("pipeline_models", {}),
    )

    for r in data["results"]:
        stages: list[StageExecutionResult] = []
        serialized_stages = r.get("stages")
        if isinstance(serialized_stages, list):
            stages = [
                _deserialize_stage_execution(stage)
                for stage in serialized_stages
                if isinstance(stage, dict)
            ]
        else:
            legacy_stage = r.get("local_result")
            if isinstance(legacy_stage, dict):
                stage_payload = {
                    "stage_name": "legacy_local",
                    "model_ref": "legacy_local",
                    "model_identifier": metadata.get("model_path", "legacy_local"),
                    "provider": "unknown",
                    **legacy_stage,
                }
                stages.append(_deserialize_stage_execution(stage_payload))

            major_stage = r.get("major_result")
            if isinstance(major_stage, dict):
                stage_payload = {
                    "stage_name": "legacy_major",
                    "model_ref": "legacy_major",
                    "model_identifier": metadata.get("major_model_path", "legacy_major"),
                    "provider": "unknown",
                    **major_stage,
                }
                stages.append(_deserialize_stage_execution(stage_payload))

        final_stage_raw = r.get("final_result")
        if isinstance(final_stage_raw, dict):
            final_stage = _deserialize_stage_execution(final_stage_raw)
        elif stages:
            final_stage = stages[-1]
        else:
            final_stage = _deserialize_stage_execution(r)

        parsed = _deserialize_parsed_redaction(final_stage.parsed_json, final_stage.raw_output)
        validation = ValidationResult(
            count_match=bool(r.get("count_match", False)),
            claimed_count=int(r.get("claimed_replacements", parsed.replacement_count)),
            actual_count=int(r.get("actual_replacements", 0)),
            confidence=str(r.get("confidence", parsed.confidence)),
            expected_replacements=r.get("expected_replacements"),
            replacement_count_match=r.get("replacement_count_match"),
            actual_count_match=r.get("actual_count_match"),
            missed_pii=r.get("missed_pii"),
            text_match=r.get("text_match"),
        )
        generation = GenerationResult(
            text=final_stage.raw_output,
            tokens_generated=int(r.get("tokens_generated", final_stage.generation.tokens_generated)),
            latency_ms=float(r.get("generation_time_ms", final_stage.generation.latency_ms)),
            time_to_first_token_ms=float(r.get("ttft_ms", final_stage.generation.time_to_first_token_ms)),
        )

        result = RedactionResult(
            sample_id=r["sample_id"],
            original_text=r["original_text"],
            parsed=parsed,
            validation=validation,
            generation=generation,
            stages=stages,
        )
        run.results.append(result)

    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown report from redaction results.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/output/redaction_results.json"),
        help="Path to redaction results JSON file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/pii_redaction_report.md"),
        help="Path to output markdown report.",
    )
    args = parser.parse_args()

    run = load_run(args.results)
    logger.info(f"Loaded {len(run.results)} results from {args.results}")

    generator = ReportGenerator()
    metrics = generator.compute_metrics(run)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report_path = generator.generate_markdown(metrics, run, args.output)

    logger.info(f"Report generated at {report_path}")


if __name__ == "__main__":
    main()
