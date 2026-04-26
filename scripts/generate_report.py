"""Generate markdown report from PII redaction results."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import RedactorConfig
from src.pii_redactor import RedactionRun, RedactionResult
from src.report import ReportGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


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
    )

    for r in data["results"]:
        from src.parser import ParsedRedaction
        from src.validator import ValidationResult
        from src.model import GenerationResult

        model_response = r.get("model_response", r["redacted_text"])
        parsed = ParsedRedaction(
            replacement_count=r["claimed_replacements"],
            redacted_text=r["redacted_text"],
            confidence=r["confidence"],
            raw_output=model_response,
            clean_output=model_response,
        )

        validation = ValidationResult(
            count_match=r["count_match"],
            claimed_count=r["claimed_replacements"],
            actual_count=r["actual_replacements"],
            confidence=r["confidence"],
            expected_replacements=r.get("expected_replacements"),
            replacement_count_match=r.get("replacement_count_match"),
            actual_count_match=r.get("actual_count_match"),
            missed_pii=r.get("missed_pii"),
            text_match=r.get("text_match"),
        )

        generation = GenerationResult(
            text=model_response,
            tokens_generated=r["tokens_generated"],
            latency_ms=r["generation_time_ms"],
            time_to_first_token_ms=r["ttft_ms"],
        )

        result = RedactionResult(
            sample_id=r["sample_id"],
            original_text=r["original_text"],
            parsed=parsed,
            validation=validation,
            generation=generation,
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
