"""Report generation from PII redaction results."""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.results import RedactionRun

logger = logging.getLogger(__name__)


@dataclass
class ReportMetrics:
    """Aggregate metrics for the report."""

    total_documents: int

    self_check_pass_rate: float
    self_check_fail_count: int

    ground_truth_available: bool
    replacement_count_mismatch: int
    replacement_count_mismatch_rate: float
    actual_count_match_count: int
    actual_count_match_rate: float
    missed_pii_count: int
    missed_pii_rate: float
    text_match_count: int
    text_match_rate: float

    confidence_high: int
    confidence_medium: int
    confidence_low: int
    non_high_confidence_count: int
    non_high_confidence_rate: float
    major_model_called_count: int
    major_model_called_rate: float

    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: float
    avg_tokens_generated: float
    total_time_seconds: float


class ReportGenerator:
    """Generates markdown reports from redaction results."""

    def compute_metrics(self, run: RedactionRun) -> ReportMetrics:
        """Compute aggregate metrics from a RedactionRun.

        Args:
            run: The complete redaction run results.

        Returns:
            ReportMetrics with all computed aggregate values.
        """
        total = len(run.results)
        if total == 0:
            return self._empty_metrics()

        self_check_pass = sum(1 for r in run.results if r.validation.count_match)
        self_check_fail_count = total - self_check_pass
        self_check_pass_rate = self_check_pass / total

        has_ground_truth = any(
            r.validation.expected_replacements is not None for r in run.results
        )

        gt_results = [
            r for r in run.results if r.validation.expected_replacements is not None
        ]
        if gt_results:
            replacement_count_mismatch = sum(
                1 for r in gt_results if r.validation.replacement_count_match is False
            )
            actual_count_match_count = sum(
                1 for r in gt_results if r.validation.actual_count_match is True
            )
            missed_pii_count = sum(
                1 for r in gt_results if r.validation.missed_pii is True
            )
            text_match_count = sum(
                1 for r in gt_results if r.validation.text_match is True
            )
            gt_total = len(gt_results)
            replacement_count_mismatch_rate = replacement_count_mismatch / gt_total
            actual_count_match_rate = actual_count_match_count / gt_total
            missed_pii_rate = missed_pii_count / gt_total
            text_match_rate = text_match_count / gt_total
        else:
            replacement_count_mismatch = 0
            actual_count_match_count = 0
            missed_pii_count = 0
            text_match_count = 0
            replacement_count_mismatch_rate = 0.0
            actual_count_match_rate = 0.0
            missed_pii_rate = 0.0
            text_match_rate = 0.0

        confidence_high = sum(1 for r in run.results if r.parsed.confidence == "HIGH")
        confidence_medium = sum(1 for r in run.results if r.parsed.confidence == "MEDIUM")
        confidence_low = sum(1 for r in run.results if r.parsed.confidence == "LOW")
        non_high_confidence_count = total - confidence_high
        non_high_confidence_rate = non_high_confidence_count / total
        major_model_called_count = sum(1 for r in run.results if r.major_model_called)
        major_model_called_rate = major_model_called_count / total

        latencies = [r.generation.latency_ms for r in run.results]
        ttfts = [r.generation.time_to_first_token_ms for r in run.results]
        tokens = [r.generation.tokens_generated for r in run.results]

        avg_latency_ms = statistics.mean(latencies)
        p50_latency_ms = statistics.median(latencies)
        p95_latency_ms = self._percentile(latencies, 95) if len(latencies) >= 2 else latencies[0]
        avg_ttft_ms = statistics.mean(ttfts)
        avg_tokens_generated = statistics.mean(tokens)

        return ReportMetrics(
            total_documents=total,
            self_check_pass_rate=self_check_pass_rate,
            self_check_fail_count=self_check_fail_count,
            ground_truth_available=has_ground_truth,
            replacement_count_mismatch=replacement_count_mismatch,
            replacement_count_mismatch_rate=replacement_count_mismatch_rate,
            actual_count_match_count=actual_count_match_count,
            actual_count_match_rate=actual_count_match_rate,
            missed_pii_count=missed_pii_count,
            missed_pii_rate=missed_pii_rate,
            text_match_count=text_match_count,
            text_match_rate=text_match_rate,
            confidence_high=confidence_high,
            confidence_medium=confidence_medium,
            confidence_low=confidence_low,
            non_high_confidence_count=non_high_confidence_count,
            non_high_confidence_rate=non_high_confidence_rate,
            major_model_called_count=major_model_called_count,
            major_model_called_rate=major_model_called_rate,
            avg_latency_ms=avg_latency_ms,
            p50_latency_ms=p50_latency_ms,
            p95_latency_ms=p95_latency_ms,
            avg_ttft_ms=avg_ttft_ms,
            avg_tokens_generated=avg_tokens_generated,
            total_time_seconds=run.total_time_seconds,
        )

    def generate_markdown(
        self,
        metrics: ReportMetrics,
        run: RedactionRun,
        output_path: Path,
    ) -> Path:
        """Generate a markdown report file in Russian.

        Args:
            metrics: Pre-computed aggregate metrics.
            run: The redaction run for per-document details.
            output_path: Where to write the markdown file.

        Returns:
            Path to the generated report.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        lines: list[str] = []
        lines.append("# Отчёт о маскировании персональных данных (PII)")
        lines.append("")
        lines.append(f"**Дата:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append(f"**Модель:** {run.model_path}")
        if run.major_model_path:
            lines.append(f"**Старшая модель:** {run.major_model_path}")
        lines.append(f"**Общее время:** {metrics.total_time_seconds:.1f} с")
        lines.append("")

        self._write_summary_section(lines, metrics)
        self._write_self_check_section(lines, metrics)

        if metrics.ground_truth_available:
            self._write_ground_truth_section(lines, metrics)

        self._write_confidence_section(lines, metrics)
        self._write_performance_section(lines, metrics)
        self._write_per_document_table(lines, run)

        content = "\n".join(lines)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

        logger.info("Report generated: %s", output_path)
        return output_path

    def _empty_metrics(self) -> ReportMetrics:
        """Return zeroed-out metrics for an empty run."""
        return ReportMetrics(
            total_documents=0,
            self_check_pass_rate=0.0,
            self_check_fail_count=0,
            ground_truth_available=False,
            replacement_count_mismatch=0,
            replacement_count_mismatch_rate=0.0,
            actual_count_match_count=0,
            actual_count_match_rate=0.0,
            missed_pii_count=0,
            missed_pii_rate=0.0,
            text_match_count=0,
            text_match_rate=0.0,
            confidence_high=0,
            confidence_medium=0,
            confidence_low=0,
            non_high_confidence_count=0,
            non_high_confidence_rate=0.0,
            major_model_called_count=0,
            major_model_called_rate=0.0,
            avg_latency_ms=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            avg_ttft_ms=0.0,
            avg_tokens_generated=0.0,
            total_time_seconds=0.0,
        )

    def _write_summary_section(self, lines: list[str], metrics: ReportMetrics) -> None:
        """Append the summary section to the report."""
        lines.append("## Сводка")
        lines.append("")
        lines.append(f"- **Всего обработано документов:** {metrics.total_documents}")
        lines.append(
            f"- **Успешная самопроверка:** {metrics.self_check_pass_rate:.1%}"
        )
        lines.append(
            f"- **Не-HIGH уверенность:** {metrics.non_high_confidence_rate:.1%}"
        )
        lines.append(
            f"- **Вызов старшей модели:** {metrics.major_model_called_count} "
            f"({metrics.major_model_called_rate:.1%})"
        )
        lines.append("")

    def _write_self_check_section(self, lines: list[str], metrics: ReportMetrics) -> None:
        """Append the self-check accuracy section."""
        lines.append("## Точность самопроверки")
        lines.append("")
        lines.append(
            f"Заявленное моделью количество замен совпало с фактическим числом `[####]` в тексте "
            f"в **{metrics.self_check_pass_rate:.1%}** случаев."
        )
        lines.append("")
        lines.append(f"| Метрика | Значение |")
        lines.append(f"|---------|----------|")
        lines.append(f"| Успешно | {metrics.total_documents - metrics.self_check_fail_count} |")
        lines.append(f"| Неудачно | {metrics.self_check_fail_count} |")
        lines.append(f"| Доля успехов | {metrics.self_check_pass_rate:.1%} |")
        lines.append("")

    def _write_ground_truth_section(self, lines: list[str], metrics: ReportMetrics) -> None:
        """Append the PII detection accuracy section (ground truth comparison)."""
        lines.append("## Точность обнаружения PII (по ground truth)")
        lines.append("")
        lines.append(
            f"Сравнение с эталонными данными (ground truth)."
        )
        lines.append("")
        lines.append(f"| Метрика | Значение |")
        lines.append(f"|---------|----------|")
        lines.append(
            f"| Совпадение фактического количества с ожидаемым | {metrics.actual_count_match_count} "
            f"({metrics.actual_count_match_rate:.1%}) |"
        )
        lines.append(
            f"| Несовпадение заявленного с ожидаемым | {metrics.replacement_count_mismatch} "
            f"({metrics.replacement_count_mismatch_rate:.1%}) |"
        )
        lines.append(
            f"| Пропущенная PII | {metrics.missed_pii_count} "
            f"({metrics.missed_pii_rate:.1%}) |"
        )
        lines.append(
            f"| Полное текстовое совпадение | {metrics.text_match_count} "
            f"({metrics.text_match_rate:.1%}) |"
        )
        lines.append("")

    def _write_confidence_section(self, lines: list[str], metrics: ReportMetrics) -> None:
        """Append the confidence distribution section."""
        lines.append("## Распределение уверенности")
        lines.append("")
        lines.append(f"| Уровень | Кол-во | Доля |")
        lines.append(f"|---------|-------|------|")
        if metrics.total_documents > 0:
            lines.append(
                f"| HIGH | {metrics.confidence_high} "
                f"| {metrics.confidence_high / metrics.total_documents:.1%} |"
            )
            lines.append(
                f"| MEDIUM | {metrics.confidence_medium} "
                f"| {metrics.confidence_medium / metrics.total_documents:.1%} |"
            )
            lines.append(
                f"| LOW | {metrics.confidence_low} "
                f"| {metrics.confidence_low / metrics.total_documents:.1%} |"
            )
        lines.append("")

    def _write_performance_section(self, lines: list[str], metrics: ReportMetrics) -> None:
        """Append the performance metrics section."""
        lines.append("## Производительность")
        lines.append("")
        lines.append(f"| Метрика | Значение |")
        lines.append(f"|---------|----------|")
        lines.append(f"| Средняя задержка (latency) | {metrics.avg_latency_ms:.0f} мс |")
        lines.append(f"| P50 latency | {metrics.p50_latency_ms:.0f} мс |")
        lines.append(f"| P95 latency | {metrics.p95_latency_ms:.0f} мс |")
        lines.append(f"| Средний TTFT | {metrics.avg_ttft_ms:.0f} мс |")
        lines.append(f"| Среднее кол-во токенов | {metrics.avg_tokens_generated:.1f} |")
        lines.append(f"| Общее время | {metrics.total_time_seconds:.1f} с |")
        lines.append("")

    def _write_per_document_table(self, lines: list[str], run: RedactionRun) -> None:
        """Append the per-document details table."""
        lines.append("## Детали по документам")
        lines.append("")
        lines.append("| ID | Ожид. | Факт | Совпад. | Уверенность | Старшая модель | Задержка (мс) | Факт=Ожид. |")
        lines.append("|----|-------|------|---------|-------------|----------------|---------------|------------|")

        for result in run.results:
            actual_match_str = (
                "✓" if result.validation.actual_count_match is True
                else "✗" if result.validation.actual_count_match is False
                else "—"
            )
            lines.append(
                f"| {result.sample_id} "
                f"| {result.validation.expected_replacements if result.validation.expected_replacements is not None else '—'} "
                f"| {result.validation.actual_count} "
                f"| {'✓' if result.validation.count_match else '✗'} "
                f"| {result.parsed.confidence} "
                f"| {'Да' if result.major_model_called else 'Нет'} "
                f"| {result.generation.latency_ms:.0f} "
                f"| {actual_match_str} |"
            )
        lines.append("")
        lines.append("**Пояснения к колонкам:**")
        lines.append("")
        lines.append("- **ID** — идентификатор документа")
        lines.append("- **Ожид.** — ожидаемое количество замен из ground truth")
        lines.append("- **Факт** — фактическое количество `[####]` в сгенерированном тексте")
        lines.append("- **Совпад.** — ✓ если заявленное число равно факту, ✗ если нет")
        lines.append("- **Уверенность** — самооценка модели: HIGH/MEDIUM/LOW")
        lines.append("- **Старшая модель** — была ли вызвана DeepSeek через Yandex Cloud")
        lines.append("- **Задержка (мс)** — время генерации ответа")
        lines.append("- **Факт=Ожид.** — ✓ если фактические замены соответствуют ожидаемым, — если нет данных")
        lines.append("")

    def _percentile(self, data: list[float], percentile: int) -> float:
        """Compute the given percentile from a list of floats."""
        sorted_data = sorted(data)
        k = (len(sorted_data) - 1) * (percentile / 100.0)
        lower = int(k)
        upper = lower + 1
        if upper >= len(sorted_data):
            return sorted_data[lower]
        weight = k - lower
        return sorted_data[lower] * (1 - weight) + sorted_data[upper] * weight
