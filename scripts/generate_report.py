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
from src.results import RedactionRun, RedactionResult
from src.validator import ValidationResult

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _deserialize_stage_result(
    data: dict[str, object],
) -> tuple[ParsedRedaction, ValidationResult, GenerationResult]:
    """Rebuild parsed, validation, and generation objects from saved JSON."""
    model_response = data.get("model_response", data["redacted_text"])
    parsed = ParsedRedaction(
        replacement_count=data["claimed_replacements"],
        redacted_text=data["redacted_text"],
        confidence=data["confidence"],
        raw_output=model_response,
        clean_output=model_response,
    )

    validation = ValidationResult(
        count_match=data["count_match"],
        claimed_count=data["claimed_replacements"],
        actual_count=data["actual_replacements"],
        confidence=data["confidence"],
        expected_replacements=data.get("expected_replacements"),
        replacement_count_match=data.get("replacement_count_match"),
        actual_count_match=data.get("actual_count_match"),
        missed_pii=data.get("missed_pii"),
        text_match=data.get("text_match"),
    )

    generation = GenerationResult(
        text=model_response,
        tokens_generated=data["tokens_generated"],
        latency_ms=data["generation_time_ms"],
        time_to_first_token_ms=data["ttft_ms"],
    )
    return parsed, validation, generation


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
        model_path=metadata.get("model_path", ""),
        major_model_path=metadata.get("major_model_path"),
    )

    for r in data["results"]:
        parsed, validation, generation = _deserialize_stage_result(r)
        local_stage = r.get("local_result", r)
        local_parsed, local_validation, local_generation = _deserialize_stage_result(local_stage)

        major_parsed = None
        major_validation = None
        major_generation = None
        major_stage = r.get("major_result")
        if isinstance(major_stage, dict):
            major_parsed, major_validation, major_generation = _deserialize_stage_result(major_stage)

        result = RedactionResult(
            sample_id=r["sample_id"],
            original_text=r["original_text"],
            parsed=parsed,
            validation=validation,
            generation=generation,
            local_parsed=local_parsed,
            local_validation=local_validation,
            local_generation=local_generation,
            major_model_called=bool(r.get("major_model_called", False)),
            major_model_name=r.get("major_model_name"),
            major_parsed=major_parsed,
            major_validation=major_validation,
            major_generation=major_generation,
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
