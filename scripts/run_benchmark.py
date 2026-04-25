#!/usr/bin/env python3
"""Run a single benchmark pass (before or after fine-tuning)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BenchmarkConfig
from src.dataset import DatasetLoader
from src.client import InferenceClient
from src.benchmark import BenchmarkRunner
from src.server import MLXServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run benchmark for a model tag")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--tag", choices=["before", "after"], required=True)
    parser.add_argument("--adapter-path", type=Path, default=None, help="LoRA adapter path (for 'after' tag)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    config = BenchmarkConfig.from_yaml(args.config)

    model_path = Path(config.model.mlx_path)
    if not model_path.exists():
        print(f"Model not found at {model_path}. Run scripts/setup_model.py first.")
        sys.exit(1)

    adapter_path = args.adapter_path
    if args.tag == "after" and adapter_path is None:
        adapter_path = Path("adapters/qwen35-9b")
        if not adapter_path.exists():
            print(f"Adapter not found at {adapter_path}. Run fine-tuning first.")
            sys.exit(1)

    dataset_loader = DatasetLoader()
    samples = dataset_loader.load(Path(config.dataset.path))
    print(f"Loaded {len(samples)} benchmark samples")

    server = MLXServer(model_path, config.server, adapter_path=adapter_path)
    client = InferenceClient(
        base_url=f"http://{config.server.host}:{config.server.port}",
        config=config.inference,
        model_name=str(model_path.resolve()),
    )
    runner = BenchmarkRunner(client, config)

    with server:
        result = runner.run(samples, tag=args.tag, model_path=str(model_path))

    output_dir = Path(config.output.before_dir if args.tag == "before" else config.output.after_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "benchmark_result.json"

    with open(output_file, "w", encoding="utf-8") as f:
        data = asdict(result)
        for sample in data.get("sample_results", []):
            sample.pop("reasoning", None)
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Results saved to {output_file}")
    print(f"Total time: {result.total_time_seconds:.1f}s, Samples: {len(result.sample_results)}")


if __name__ == "__main__":
    main()
