"""Aggregate metrics computation from benchmark results."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sacrebleu
from rouge_score import rouge_scorer

from src.benchmark import BenchmarkResult, SampleResult


@dataclass
class SpeedMetrics:
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    p99_latency_ms: float
    avg_throughput_tps: float
    avg_ttft_ms: float | None
    total_tokens: int
    total_time_seconds: float


@dataclass
class QualityMetrics:
    avg_bleu: float | None
    avg_rouge_l: float | None
    exact_match_count: int
    total_samples: int


class MetricsComputer:
    """Computes aggregate speed and quality metrics from BenchmarkResult."""

    def compute_speed(self, result: BenchmarkResult) -> SpeedMetrics:
        latencies = np.array([s.latency_ms for s in result.sample_results], dtype=np.float64)
        total_tokens = sum(s.tokens_generated for s in result.sample_results)

        ttft_values = [s.time_to_first_token_ms for s in result.sample_results if s.time_to_first_token_ms is not None]
        avg_ttft: float | None = float(np.mean(ttft_values)) if ttft_values else None

        throughput = total_tokens / result.total_time_seconds if result.total_time_seconds > 0 else 0.0

        return SpeedMetrics(
            avg_latency_ms=float(np.mean(latencies)),
            p50_latency_ms=float(np.percentile(latencies, 50)),
            p95_latency_ms=float(np.percentile(latencies, 95)),
            p99_latency_ms=float(np.percentile(latencies, 99)),
            avg_throughput_tps=throughput,
            avg_ttft_ms=avg_ttft,
            total_tokens=total_tokens,
            total_time_seconds=result.total_time_seconds,
        )

    def compute_quality(self, result: BenchmarkResult) -> QualityMetrics | None:
        scored: list[SampleResult] = [
            s for s in result.sample_results if s.expected_answer is not None
        ]
        if not scored:
            return None

        bleu_scores: list[float] = []
        rouge_scores: list[float] = []
        exact_count = 0
        scorer = rouge_scorer.RougeScorer(["rougeL"])

        for sample in scored:
            ref = sample.expected_answer
            assert ref is not None
            hyp = sample.response

            bleu = sacrebleu.sentence_bleu(hyp, [ref])
            bleu_scores.append(bleu.score)

            rouge_l = scorer.score(ref, hyp)["rougeL"].fmeasure
            rouge_scores.append(rouge_l)

            if hyp.strip().lower() == ref.strip().lower():
                exact_count += 1

        return QualityMetrics(
            avg_bleu=float(np.mean(bleu_scores)),
            avg_rouge_l=float(np.mean(rouge_scores)),
            exact_match_count=exact_count,
            total_samples=len(scored),
        )
