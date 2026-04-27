"""Run the embedding-first intent classification pipeline."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.intent_classifier import IntentClassifier
from src.intent_config import IntentClassifierConfig
from src.intent_report import IntentReportGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    """Load config, run classification, save JSON results, and build a markdown report."""
    parser = argparse.ArgumentParser(description="Run intent classification on a dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
        help="Path to configuration YAML file.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Override input path from config.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries to process.",
    )
    args = parser.parse_args()

    config = IntentClassifierConfig.from_yaml(args.config)
    classifier = IntentClassifier(config)
    run = classifier.run(input_path=args.input, limit=args.limit)

    output_dir = Path(config.data.output_dir)
    reports_dir = Path(config.data.reports_dir if hasattr(config.data, "reports_dir") else config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results_path = classifier.save_results(run, output_dir)
    report_path = reports_dir / "intent_classification_report.md"
    generator = IntentReportGenerator()
    metrics = generator.compute_metrics(run)
    generator.generate_markdown(metrics, run, report_path)

    logger.info("Classification complete. Results saved to %s", results_path)
    logger.info("Report generated at %s", report_path)


if __name__ == "__main__":
    main()
