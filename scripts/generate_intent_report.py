"""Generate a markdown report from saved intent classification results."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.generation import GenerationResult
from src.intent_report import IntentReportGenerator
from src.intent_results import (
    IntentClassificationResult,
    IntentClassificationRun,
    IntentStageExecutionResult,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _deserialize_stage_execution(data: dict[str, object]) -> IntentStageExecutionResult:
    """Rebuild one stage execution from serialized JSON."""
    generation = GenerationResult(
        text=str(data.get("raw_output", "")),
        tokens_generated=int(data.get("tokens_generated", 0)),
        latency_ms=float(data.get("generation_time_ms", 0.0)),
        time_to_first_token_ms=float(data.get("ttft_ms", 0.0)),
    )
    parsed_json = data.get("parsed_json", {})
    if not isinstance(parsed_json, dict):
        parsed_json = {}
    return IntentStageExecutionResult(
        stage_name=str(data.get("stage_name", "unknown_stage")),
        model_ref=str(data.get("model_ref", "unknown_model")),
        model_identifier=str(data.get("model_identifier", "unknown_model")),
        provider=str(data.get("provider", "unknown")),
        raw_output=str(data.get("raw_output", "")),
        parsed_json=parsed_json,
        generation=generation,
    )


def load_run(results_path: Path) -> IntentClassificationRun:
    """Load an IntentClassificationRun from a JSON file."""
    if not results_path.exists():
        raise FileNotFoundError(f"Results file not found: {results_path}")

    with open(results_path, encoding="utf-8") as file:
        data = json.load(file)

    metadata = data.get("metadata", {})
    run = IntentClassificationRun(
        total_time_seconds=float(metadata.get("total_time_seconds", 0.0)),
        config_path=str(metadata.get("config_path", "")),
        input_path=str(metadata.get("input_path", "")),
        pipeline_models=dict(metadata.get("pipeline_models", {})),
    )

    for row in data.get("results", []):
        if not isinstance(row, dict):
            continue
        stages_raw = row.get("stages", [])
        stages = [
            _deserialize_stage_execution(stage)
            for stage in stages_raw
            if isinstance(stage, dict)
        ]
        generation = GenerationResult(
            text=stages[-1].raw_output if stages else "",
            tokens_generated=int(row.get("tokens_generated", 0)),
            latency_ms=float(row.get("generation_time_ms", 0.0)),
            time_to_first_token_ms=float(row.get("ttft_ms", 0.0)),
        )
        run.results.append(
            IntentClassificationResult(
                sample_id=str(row.get("sample_id", "")),
                query=str(row.get("query", "")),
                predicted_intent=str(row.get("predicted_intent", "HUMAN")),
                expected_intent=(
                    str(row["expected_intent"]) if row.get("expected_intent") is not None else None
                ),
                matched_expected=(
                    bool(row["matched_expected"]) if row.get("matched_expected") is not None else None
                ),
                route=str(row.get("route", "embedding")),
                similarity=float(row.get("similarity", 0.0)),
                similarity_threshold=float(row.get("similarity_threshold", 0.0)),
                llm_confidence=(
                    str(row["llm_confidence"]) if row.get("llm_confidence") is not None else None
                ),
                generation=generation,
                stages=stages,
            )
        )

    return run


def main() -> None:
    """Load saved results and write a markdown report."""
    parser = argparse.ArgumentParser(description="Generate markdown report from intent routing results.")
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/output/intent_classification_results.json"),
        help="Path to JSON results file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/intent_classification_report.md"),
        help="Path to output markdown report.",
    )
    args = parser.parse_args()

    run = load_run(args.results)
    generator = IntentReportGenerator()
    metrics = generator.compute_metrics(run)
    report_path = generator.generate_markdown(metrics, run, args.output)
    logger.info("Report generated at %s", report_path)


if __name__ == "__main__":
    main()
