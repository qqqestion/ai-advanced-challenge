"""Benchmark runner that orchestrates inference runs and collects results."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import psutil

from src.client import InferenceClient, InferenceResult
from src.config import BenchmarkConfig
from src.dataset import BenchmarkSample

logger = logging.getLogger(__name__)


@dataclass
class SampleResult:
    sample_index: int
    prompt: str
    response: str
    expected_answer: str | None
    expected_format: str | None
    latency_ms: float
    time_to_first_token_ms: float | None
    tokens_generated: int
    memory_peak_mb: float
    reasoning: str | None = None


@dataclass
class BenchmarkResult:
    tag: str
    model_path: str
    timestamp: str
    seed: int
    sample_results: list[SampleResult]
    total_time_seconds: float


_WARMUP_PROMPTS = [
    [{"role": "user", "content": "Hello, how are you?"}],
    [{"role": "user", "content": "What is 2 + 2?"}],
    [{"role": "user", "content": "Write a short greeting."}],
    [{"role": "user", "content": "Explain what a function is in one sentence."}],
    [{"role": "user", "content": "Name three primary colors."}],
]


class BenchmarkRunner:
    """Orchestrates the full benchmark: warmup, inference, memory tracking."""

    def __init__(self, client: InferenceClient, config: BenchmarkConfig) -> None:
        self._client = client
        self._config = config

    def run(
        self, samples: list[BenchmarkSample], tag: str, model_path: str
    ) -> BenchmarkResult:
        self._warmup()

        process = psutil.Process()
        results: list[SampleResult] = []
        overall_start = time.monotonic()

        for idx, sample in enumerate(samples):
            mem_before = process.memory_info().rss / (1024 * 1024)

            logger.info(f"Messages {sample.messages}")
            inference_result = self._client.generate(
                messages=sample.messages,
                max_tokens=self._config.inference.max_tokens,
            )
            logger.info(f"Response {inference_result.text}")

            mem_after = process.memory_info().rss / (1024 * 1024)
            peak_mb = max(mem_before, mem_after)

            prompt_text = sample.messages[-1]["content"] if sample.messages else ""
            results.append(
                SampleResult(
                    sample_index=idx,
                    prompt=prompt_text,
                    response=inference_result.text,
                    expected_answer=sample.expected_answer,
                    expected_format=sample.expected_format,
                    latency_ms=inference_result.latency_ms,
                    time_to_first_token_ms=inference_result.time_to_first_token_ms,
                    tokens_generated=inference_result.tokens_generated,
                    memory_peak_mb=peak_mb,
                    reasoning=inference_result.reasoning,
                )
            )
            logger.info(
                "Sample %d/%d — %.1f ms, %d tokens, reasoning=%s",
                idx + 1, len(samples), inference_result.latency_ms,
                inference_result.tokens_generated,
                f"{len(inference_result.reasoning)} chars" if inference_result.reasoning else "none",
            )

        overall_end = time.monotonic()
        return BenchmarkResult(
            tag=tag,
            model_path=model_path,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            seed=self._config.seed,
            sample_results=results,
            total_time_seconds=overall_end - overall_start,
        )

    def _warmup(self) -> None:
        count = self._config.inference.warmup_prompts
        if count <= 0:
            return
        prompts = (_WARMUP_PROMPTS * ((count // len(_WARMUP_PROMPTS)) + 1))[:count]
        logger.info("Running %d warmup prompt(s)", count)
        for i, messages in enumerate(prompts):
            try:
                self._client.generate(messages=messages, max_tokens=64)
                logger.debug("Warmup %d/%d complete", i + 1, count)
            except (RuntimeError, OSError) as exc:
                logger.warning("Warmup prompt %d failed: %s", i + 1, exc)
