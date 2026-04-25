#!/usr/bin/env python3
"""Compare before/after benchmark results and generate report."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import BenchmarkConfig
from src.benchmark import BenchmarkResult, SampleResult
from src.metrics import MetricsComputer, SpeedMetrics, QualityMetrics
from src.format_checker import FormatChecker, FormatResult
from src.judge import LLMJudge, JudgeReport
from src.report import ReportGenerator


def _load_result(path: Path) -> BenchmarkResult:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    sample_results = [
        SampleResult(
            sample_index=s["sample_index"],
            prompt=s["prompt"],
            response=s["response"],
            expected_answer=s.get("expected_answer"),
            expected_format=s.get("expected_format"),
            latency_ms=s["latency_ms"],
            time_to_first_token_ms=s.get("time_to_first_token_ms"),
            tokens_generated=s["tokens_generated"],
            memory_peak_mb=s["memory_peak_mb"],
        )
        for s in data["sample_results"]
    ]
    return BenchmarkResult(
        tag=data["tag"],
        model_path=data["model_path"],
        timestamp=data["timestamp"],
        seed=data["seed"],
        sample_results=sample_results,
        total_time_seconds=data["total_time_seconds"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare before/after and generate report")
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--before", type=Path, default=Path("outputs/before/benchmark_result.json"))
    parser.add_argument("--after", type=Path, default=Path("outputs/after/benchmark_result.json"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--skip-judge", action="store_true", help="Skip LLM judge evaluation")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s")

    config = BenchmarkConfig.from_yaml(args.config)

    before_result = _load_result(args.before)
    after_result = _load_result(args.after)
    print(f"Before: {len(before_result.sample_results)} samples from {before_result.model_path}")
    print(f"After:  {len(after_result.sample_results)} samples from {after_result.model_path}")

    metrics = MetricsComputer()
    before_speed = metrics.compute_speed(before_result)
    after_speed = metrics.compute_speed(after_result)
    before_quality = metrics.compute_quality(before_result)
    after_quality = metrics.compute_quality(after_result)

    format_checker = FormatChecker()
    format_before = format_checker.check(before_result.sample_results) if any(
        s.expected_format is not None for s in before_result.sample_results
    ) else None
    format_after = format_checker.check(after_result.sample_results) if any(
        s.expected_format is not None for s in after_result.sample_results
    ) else None

    judge_report: JudgeReport | None = None
    if not args.skip_judge:
        print("Running LLM judge evaluation...")
        judge = LLMJudge(config.judge)
        judge_report = judge.evaluate(before_result.sample_results, after_result.sample_results)
        print(f"Judge: before={judge_report.before_wins}, after={judge_report.after_wins}, ties={judge_report.ties}")

    output_path = args.output or Path(config.output.report_dir) / config.output.report_filename

    report_gen = ReportGenerator()
    report_path = report_gen.generate(
        before_result=before_result,
        after_result=after_result,
        before_speed=before_speed,
        after_speed=after_speed,
        before_quality=before_quality,
        after_quality=after_quality,
        format_result_before=format_before,
        format_result_after=format_after,
        judge_report=judge_report,
        output_path=output_path,
    )
    print(f"\nReport generated: {report_path}")


if __name__ == "__main__":
    main()
