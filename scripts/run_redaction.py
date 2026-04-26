"""Main script to run PII redaction on a dataset."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import RedactorConfig
from src.pii_redactor import PIIRedactor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PII redaction on a dataset.")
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
        help="Limit number of documents to process.",
    )
    args = parser.parse_args()

    config = RedactorConfig.from_yaml(args.config)
    logger.info(f"Loaded config from {args.config}")

    redactor = PIIRedactor(config)

    run = redactor.run(input_path=args.input, limit=args.limit)

    output_dir = Path(config.data.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = redactor.save_results(run, output_dir)

    logger.info(f"Redaction complete. Results saved to {result_path}")
    logger.info(f"Processed {len(run.results)} documents in {run.total_time_seconds:.2f}s")


if __name__ == "__main__":
    main()
