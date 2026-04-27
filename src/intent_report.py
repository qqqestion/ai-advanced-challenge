"""Report generation for intent classification runs."""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.intent_results import IntentClassificationRun, IntentStageExecutionResult

logger = logging.getLogger(__name__)


@dataclass
class IntentReportMetrics:
    """Aggregate metrics for an intent classification run."""

    total_queries: int
    labeled_queries: int
    correct_predictions: int
    accuracy: float
    stage1_labeled_queries: int
    stage1_correct_predictions: int
    stage1_accuracy: float
    stage2_labeled_queries: int
    stage2_correct_predictions: int
    stage2_accuracy: float
    route_counts: dict[str, int]
    final_intent_counts: dict[str, int]
    llm_confidence_counts: dict[str, int]
    avg_similarity: float
    embedding_accept_avg_similarity: float
    fallback_avg_similarity: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: float
    avg_tokens_generated: float
    total_time_seconds: float


class IntentReportGenerator:
    """Generates markdown reports from intent classification outputs."""

    def compute_metrics(self, run: IntentClassificationRun) -> IntentReportMetrics:
        """Compute aggregate metrics from a complete run."""
        total = len(run.results)
        if total == 0:
            return IntentReportMetrics(
                total_queries=0,
                labeled_queries=0,
                correct_predictions=0,
                accuracy=0.0,
                stage1_labeled_queries=0,
                stage1_correct_predictions=0,
                stage1_accuracy=0.0,
                stage2_labeled_queries=0,
                stage2_correct_predictions=0,
                stage2_accuracy=0.0,
                route_counts={},
                final_intent_counts={},
                llm_confidence_counts={},
                avg_similarity=0.0,
                embedding_accept_avg_similarity=0.0,
                fallback_avg_similarity=0.0,
                avg_latency_ms=0.0,
                p50_latency_ms=0.0,
                p95_latency_ms=0.0,
                avg_ttft_ms=0.0,
                avg_tokens_generated=0.0,
                total_time_seconds=0.0,
            )

        labeled = [result for result in run.results if result.matched_expected is not None]
        correct_predictions = sum(1 for result in labeled if result.matched_expected is True)
        accuracy = correct_predictions / len(labeled) if labeled else 0.0

        stage1_labeled_queries = 0
        stage1_correct_predictions = 0
        stage2_labeled_queries = 0
        stage2_correct_predictions = 0
        for result in labeled:
            stage1_intent = self._extract_stage_intent(result.stages, "stage1_embedding_router", "best_intent_type")
            if stage1_intent is not None and result.expected_intent is not None:
                stage1_labeled_queries += 1
                if stage1_intent == result.expected_intent:
                    stage1_correct_predictions += 1

            stage2_intent = self._extract_stage_intent(result.stages, "stage2_llm_fallback", "intent_type")
            if stage2_intent is not None and result.expected_intent is not None:
                stage2_labeled_queries += 1
                if stage2_intent == result.expected_intent:
                    stage2_correct_predictions += 1

        stage1_accuracy = stage1_correct_predictions / stage1_labeled_queries if stage1_labeled_queries else 0.0
        stage2_accuracy = stage2_correct_predictions / stage2_labeled_queries if stage2_labeled_queries else 0.0

        route_counts: dict[str, int] = {}
        final_intent_counts: dict[str, int] = {}
        llm_confidence_counts: dict[str, int] = {}
        for result in run.results:
            route_counts[result.route] = route_counts.get(result.route, 0) + 1
            final_intent_counts[result.predicted_intent] = final_intent_counts.get(result.predicted_intent, 0) + 1
            if result.llm_confidence:
                llm_confidence_counts[result.llm_confidence] = llm_confidence_counts.get(result.llm_confidence, 0) + 1

        similarities = [result.similarity for result in run.results]
        embedding_hits = [result.similarity for result in run.results if result.route == "embedding"]
        fallbacks = [result.similarity for result in run.results if result.route != "embedding"]

        latencies = [result.generation.latency_ms for result in run.results]
        ttfts = [result.generation.time_to_first_token_ms for result in run.results]
        tokens = [result.generation.tokens_generated for result in run.results]

        return IntentReportMetrics(
            total_queries=total,
            labeled_queries=len(labeled),
            correct_predictions=correct_predictions,
            accuracy=accuracy,
            stage1_labeled_queries=stage1_labeled_queries,
            stage1_correct_predictions=stage1_correct_predictions,
            stage1_accuracy=stage1_accuracy,
            stage2_labeled_queries=stage2_labeled_queries,
            stage2_correct_predictions=stage2_correct_predictions,
            stage2_accuracy=stage2_accuracy,
            route_counts=route_counts,
            final_intent_counts=final_intent_counts,
            llm_confidence_counts=llm_confidence_counts,
            avg_similarity=statistics.mean(similarities),
            embedding_accept_avg_similarity=statistics.mean(embedding_hits) if embedding_hits else 0.0,
            fallback_avg_similarity=statistics.mean(fallbacks) if fallbacks else 0.0,
            avg_latency_ms=statistics.mean(latencies),
            p50_latency_ms=statistics.median(latencies),
            p95_latency_ms=self._percentile(latencies, 95) if len(latencies) >= 2 else latencies[0],
            avg_ttft_ms=statistics.mean(ttfts),
            avg_tokens_generated=statistics.mean(tokens),
            total_time_seconds=run.total_time_seconds,
        )

    def generate_markdown(
        self,
        metrics: IntentReportMetrics,
        run: IntentClassificationRun,
        output_path: Path,
    ) -> Path:
        """Generate a markdown report in Russian."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        lines.append("# Отчет по intent routing")
        lines.append("")
        lines.append(f"**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        if run.config_path:
            lines.append(f"**Конфиг:** {run.config_path}")
        if run.input_path:
            lines.append(f"**Входной датасет:** {run.input_path}")
        lines.append(f"**Общее время:** {metrics.total_time_seconds:.1f} с")
        lines.append("")

        self._write_pipeline_section(lines, run)
        self._write_summary_section(lines, metrics)
        self._write_model_accuracy_section(lines, metrics)
        self._write_routes_section(lines, metrics)
        self._write_intent_distribution_section(lines, metrics)
        self._write_llm_confidence_section(lines, metrics)
        self._write_performance_section(lines, metrics)
        self._write_stage_performance_section(lines, run)
        self._write_errors_section(lines, run)
        self._write_per_query_table(lines, run)

        with open(output_path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

        logger.info("Report generated: %s", output_path)
        return output_path

    def _write_pipeline_section(self, lines: list[str], run: IntentClassificationRun) -> None:
        """Append the effective model lineup."""
        if not run.pipeline_models:
            return
        lines.append("## Конфигурация пайплайна")
        lines.append("")
        lines.append("| Этап | Модель |")
        lines.append("|------|--------|")
        for stage_name, model_identifier in run.pipeline_models.items():
            lines.append(f"| {stage_name} | {model_identifier} |")
        lines.append("")

    def _write_summary_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append top-level run metrics."""
        lines.append("## Сводка")
        lines.append("")
        lines.append(f"- **Всего запросов:** {metrics.total_queries}")
        if metrics.labeled_queries > 0:
            lines.append(
                f"- **Accuracy по размеченным примерам:** {metrics.correct_predictions} "
                f"из {metrics.labeled_queries} ({metrics.accuracy:.1%})"
            )
        lines.append(f"- **Среднее максимальное similarity stage 1:** {metrics.avg_similarity:.3f}")
        lines.append(
            f"- **Среднее similarity для срабатываний stage 1:** {metrics.embedding_accept_avg_similarity:.3f}"
        )
        if metrics.fallback_avg_similarity > 0:
            lines.append(f"- **Среднее similarity для fallback-кейсов:** {metrics.fallback_avg_similarity:.3f}")
        lines.append("")

    def _write_model_accuracy_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append per-stage model correctness on labeled data."""
        if metrics.labeled_queries == 0:
            return

        lines.append("## Правильные ответы по этапам")
        lines.append("")
        lines.append("| Этап | Правильных ответов | Всего размеченных кейсов этапа | Accuracy |")
        lines.append("|------|--------------------|-------------------------------|----------|")
        lines.append(
            f"| stage1_embedding_router | {metrics.stage1_correct_predictions} "
            f"| {metrics.stage1_labeled_queries} | {metrics.stage1_accuracy:.1%} |"
        )
        lines.append(
            f"| stage2_llm_fallback | {metrics.stage2_correct_predictions} "
            f"| {metrics.stage2_labeled_queries} | {metrics.stage2_accuracy:.1%} |"
        )
        lines.append("")
        lines.append(
            "Для `stage2_llm_fallback` учитываются только те запросы, где действительно вызывался fallback LLM."
        )
        lines.append("")

    def _write_routes_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append route distribution."""
        lines.append("## Маршрутизация по этапам")
        lines.append("")
        lines.append("| Route | Кол-во | Доля |")
        lines.append("|-------|--------|------|")
        for route in ("embedding", "llm", "human_fallback"):
            count = metrics.route_counts.get(route, 0)
            share = count / metrics.total_queries if metrics.total_queries else 0.0
            lines.append(f"| {route} | {count} | {share:.1%} |")
        lines.append("")

    def _write_intent_distribution_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append final predicted intent distribution."""
        lines.append("## Распределение итоговых intent")
        lines.append("")
        lines.append("| Intent | Кол-во | Доля |")
        lines.append("|--------|--------|------|")
        for intent_type, count in sorted(metrics.final_intent_counts.items()):
            share = count / metrics.total_queries if metrics.total_queries else 0.0
            lines.append(f"| {intent_type} | {count} | {share:.1%} |")
        lines.append("")

    def _write_llm_confidence_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append fallback LLM confidence distribution."""
        if not metrics.llm_confidence_counts:
            return
        llm_total = sum(metrics.llm_confidence_counts.values())
        lines.append("## Confidence fallback LLM")
        lines.append("")
        lines.append("| Confidence | Кол-во | Доля среди fallback |")
        lines.append("|------------|--------|---------------------|")
        for confidence in ("HIGH", "MEDIUM", "LOW"):
            count = metrics.llm_confidence_counts.get(confidence, 0)
            share = count / llm_total if llm_total else 0.0
            lines.append(f"| {confidence} | {count} | {share:.1%} |")
        lines.append("")

    def _write_performance_section(self, lines: list[str], metrics: IntentReportMetrics) -> None:
        """Append latency and token metrics."""
        lines.append("## Производительность")
        lines.append("")
        lines.append("| Метрика | Значение |")
        lines.append("|---------|----------|")
        lines.append(f"| Средняя задержка | {metrics.avg_latency_ms:.0f} мс |")
        lines.append(f"| P50 latency | {metrics.p50_latency_ms:.0f} мс |")
        lines.append(f"| P95 latency | {metrics.p95_latency_ms:.0f} мс |")
        lines.append(f"| Средний TTFT | {metrics.avg_ttft_ms:.0f} мс |")
        lines.append(f"| Среднее кол-во токенов | {metrics.avg_tokens_generated:.1f} |")
        lines.append("")

    def _write_stage_performance_section(self, lines: list[str], run: IntentClassificationRun) -> None:
        """Append aggregate stage timings."""
        stage_runs: dict[str, list[IntentStageExecutionResult]] = {}
        for result in run.results:
            for stage in result.stages:
                stage_runs.setdefault(stage.stage_name, []).append(stage)

        if not stage_runs:
            return

        lines.append("## Производительность по этапам")
        lines.append("")
        lines.append("| Этап | Модель | Средняя задержка (мс) | Средний TTFT (мс) | Среднее кол-во токенов |")
        lines.append("|------|--------|-----------------------|-------------------|------------------------|")
        for stage_name, stages in sorted(stage_runs.items()):
            avg_latency = statistics.mean(stage.generation.latency_ms for stage in stages)
            avg_ttft = statistics.mean(stage.generation.time_to_first_token_ms for stage in stages)
            avg_tokens = statistics.mean(stage.generation.tokens_generated for stage in stages)
            lines.append(
                f"| {stage_name} | {stages[0].model_identifier} | {avg_latency:.0f} | {avg_ttft:.0f} | {avg_tokens:.1f} |"
            )
        lines.append("")

    def _write_errors_section(self, lines: list[str], run: IntentClassificationRun) -> None:
        """Append mismatches against expected labels."""
        mismatches = [result for result in run.results if result.matched_expected is False]
        if not mismatches:
            return

        lines.append("## Ошибки на размеченных данных")
        lines.append("")
        lines.append("| ID | Ожидался | Предсказан | Route | Similarity |")
        lines.append("|----|----------|------------|-------|------------|")
        for result in mismatches:
            lines.append(
                f"| {result.sample_id} | {result.expected_intent} | {result.predicted_intent} "
                f"| {result.route} | {result.similarity:.3f} |"
            )
        lines.append("")

    def _write_per_query_table(self, lines: list[str], run: IntentClassificationRun) -> None:
        """Append a compact per-query table."""
        lines.append("## Детали по запросам")
        lines.append("")
        lines.append("| ID | Ожидался | Предсказан | Route | Similarity | LLM conf | Latency (мс) |")
        lines.append("|----|----------|------------|-------|------------|----------|--------------|")
        for result in run.results:
            lines.append(
                f"| {result.sample_id} | {result.expected_intent or '—'} | {result.predicted_intent} "
                f"| {result.route} | {result.similarity:.3f} | {result.llm_confidence or '—'} "
                f"| {result.generation.latency_ms:.0f} |"
            )
        lines.append("")

    def _percentile(self, data: list[float], percentile: int) -> float:
        """Compute a percentile from a list of floats."""
        sorted_data = sorted(data)
        position = (len(sorted_data) - 1) * (percentile / 100.0)
        lower = int(position)
        upper = lower + 1
        if upper >= len(sorted_data):
            return sorted_data[lower]
        weight = position - lower
        return sorted_data[lower] * (1 - weight) + sorted_data[upper] * weight

    def _extract_stage_intent(
        self,
        stages: list[IntentStageExecutionResult],
        stage_name: str,
        intent_key: str,
    ) -> str | None:
        """Extract a predicted intent from a named stage when present."""
        for stage in stages:
            if stage.stage_name != stage_name:
                continue
            intent_value = stage.parsed_json.get(intent_key)
            if isinstance(intent_value, str):
                return intent_value
            return None
        return None
