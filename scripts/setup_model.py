#!/usr/bin/env python3
"""Download and convert a HuggingFace model to MLX format."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BenchmarkConfig
from src.model_manager import ModelManager


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and convert model to MLX format")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    config = BenchmarkConfig.from_yaml(args.config)
    manager = ModelManager()
    model_path = manager.ensure_model(config.model)
    print(f"Model ready at: {model_path}")


if __name__ == "__main__":
    main()
