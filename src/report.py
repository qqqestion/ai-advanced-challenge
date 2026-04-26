"""Report generation from PII redaction results."""
from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from src.results import RedactionResult, RedactionRun, StageExecutionResult

logger = logging.getLogger(__name__)


@dataclass
class ReportMetrics:
    """Aggregate metrics for the report."""

    total_documents: int
    total_error_count: int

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
    confidence_error_counts: dict[str, int]
    riskiest_confidence_level: str | None
    riskiest_confidence_error_count: int
    riskiest_confidence_error_rate: float
    non_high_confidence_count: int
    non_high_confidence_rate: float

    error_stage_counts: dict[str, int]
    attributed_error_count: int
    unattributed_error_count: int
    most_common_error_stage: str | None
    most_common_error_stage_count: int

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

        total_error_count = sum(1 for r in run.results if self._result_has_error(r))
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
        confidence_totals = {
            "HIGH": confidence_high,
            "MEDIUM": confidence_medium,
            "LOW": confidence_low,
        }
        confidence_error_counts = {
            level: sum(
                1
                for r in run.results
                if r.parsed.confidence == level and self._result_has_error(r)
            )
            for level in confidence_totals
        }
        riskiest_confidence_level = None
        riskiest_confidence_error_count = 0
        riskiest_confidence_error_rate = 0.0
        for level, total_by_level in confidence_totals.items():
            if total_by_level == 0:
                continue
            error_count = confidence_error_counts[level]
            error_rate = error_count / total_by_level
            if (
                riskiest_confidence_level is None
                or error_rate > riskiest_confidence_error_rate
                or (
                    error_rate == riskiest_confidence_error_rate
                    and error_count > riskiest_confidence_error_count
                )
            ):
                riskiest_confidence_level = level
                riskiest_confidence_error_count = error_count
                riskiest_confidence_error_rate = error_rate
        non_high_confidence_count = total - confidence_high
        non_high_confidence_rate = non_high_confidence_count / total

        error_stage_counts: dict[str, int] = {}
        for result in run.results:
            if not self._result_has_error(result):
                continue
            error_stage = self._detect_error_stage(result)
            if error_stage is None:
                continue
            error_stage_counts[error_stage] = error_stage_counts.get(error_stage, 0) + 1
        attributed_error_count = sum(error_stage_counts.values())
        unattributed_error_count = total_error_count - attributed_error_count
        most_common_error_stage = None
        most_common_error_stage_count = 0
        if error_stage_counts:
            most_common_error_stage, most_common_error_stage_count = max(
                error_stage_counts.items(),
                key=lambda item: item[1],
            )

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
            total_error_count=total_error_count,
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
            confidence_error_counts=confidence_error_counts,
            riskiest_confidence_level=riskiest_confidence_level,
            riskiest_confidence_error_count=riskiest_confidence_error_count,
            riskiest_confidence_error_rate=riskiest_confidence_error_rate,
            non_high_confidence_count=non_high_confidence_count,
            non_high_confidence_rate=non_high_confidence_rate,
            error_stage_counts=error_stage_counts,
            attributed_error_count=attributed_error_count,
            unattributed_error_count=unattributed_error_count,
            most_common_error_stage=most_common_error_stage,
            most_common_error_stage_count=most_common_error_stage_count,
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
        if run.config_path:
            lines.append(f"**Конфиг:** {run.config_path}")
        if run.input_path:
            lines.append(f"**Входной датасет:** {run.input_path}")
        lines.append(f"**Общее время:** {metrics.total_time_seconds:.1f} с")
        lines.append("")

        self._write_pipeline_section(lines, run)
        self._write_summary_section(lines, metrics)
        self._write_self_check_section(lines, metrics)

        if metrics.ground_truth_available:
            self._write_ground_truth_section(lines, metrics)

        self._write_confidence_section(lines, metrics)
        self._write_stage_error_section(lines, metrics, run)
        self._write_performance_section(lines, metrics)
        self._write_stage_performance_section(lines, run)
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
            total_error_count=0,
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
            confidence_error_counts={"HIGH": 0, "MEDIUM": 0, "LOW": 0},
            riskiest_confidence_level=None,
            riskiest_confidence_error_count=0,
            riskiest_confidence_error_rate=0.0,
            non_high_confidence_count=0,
            non_high_confidence_rate=0.0,
            error_stage_counts={},
            attributed_error_count=0,
            unattributed_error_count=0,
            most_common_error_stage=None,
            most_common_error_stage_count=0,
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
        lines.append(f"- **Документов с ошибками:** {metrics.total_error_count}")
        lines.append(
            f"- **Не-HIGH уверенность:** {metrics.non_high_confidence_rate:.1%}"
        )
        if metrics.most_common_error_stage is not None and metrics.attributed_error_count > 0:
            lines.append(
                f"- **Чаще всего ошибка возникала на этапе:** {metrics.most_common_error_stage} "
                f"({metrics.most_common_error_stage_count} из {metrics.attributed_error_count} "
                f"атрибутированных ошибок)"
            )
        if metrics.riskiest_confidence_level is not None:
            lines.append(
                f"- **Максимальная доля ошибок у confidence:** "
                f"{metrics.riskiest_confidence_level} "
                f"({metrics.riskiest_confidence_error_rate:.1%})"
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
        lines.append("### Ошибки по уровням уверенности")
        lines.append("")
        lines.append(
            "Ошибка считается как любая неуспешная самопроверка или расхождение с ground truth."
        )
        lines.append("")
        lines.append("| Уровень | Всего | С ошибкой | Error rate | Доля всех ошибок |")
        lines.append("|---------|-------|-----------|------------|------------------|")
        confidence_totals = {
            "HIGH": metrics.confidence_high,
            "MEDIUM": metrics.confidence_medium,
            "LOW": metrics.confidence_low,
        }
        for level, total_by_level in confidence_totals.items():
            error_count = metrics.confidence_error_counts[level]
            error_rate = error_count / total_by_level if total_by_level else 0.0
            error_share = (
                error_count / metrics.total_error_count if metrics.total_error_count else 0.0
            )
            lines.append(
                f"| {level} | {total_by_level} | {error_count} | "
                f"{error_rate:.1%} | {error_share:.1%} |"
            )
        if metrics.riskiest_confidence_level is not None:
            lines.append("")
            lines.append(
                f"Наибольшая доля ошибок наблюдается при confidence "
                f"**{metrics.riskiest_confidence_level}**: "
                f"{metrics.riskiest_confidence_error_count} ошибок "
                f"({metrics.riskiest_confidence_error_rate:.1%} внутри уровня)."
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

    def _write_pipeline_section(self, lines: list[str], run: RedactionRun) -> None:
        """Append the configured pipeline stages and their effective models."""
        if not run.pipeline_models:
            return

        lines.append("## Конфигурация пайплайна")
        lines.append("")
        lines.append("| Этап | Модель |")
        lines.append("|------|--------|")
        for stage_name, model_identifier in run.pipeline_models.items():
            lines.append(f"| {stage_name} | {model_identifier} |")
        lines.append("")

    def _write_stage_performance_section(self, lines: list[str], run: RedactionRun) -> None:
        """Append aggregate performance numbers for each stage."""
        if not run.results or not run.results[0].stages:
            return

        stage_names = [stage.stage_name for stage in run.results[0].stages]
        lines.append("## Производительность по этапам")
        lines.append("")
        lines.append("| Этап | Модель | Средняя задержка (мс) | Средний TTFT (мс) | Среднее кол-во токенов |")
        lines.append("|------|--------|-----------------------|-------------------|------------------------|")

        for stage_name in stage_names:
            stage_runs = [
                stage
                for result in run.results
                for stage in result.stages
                if stage.stage_name == stage_name
            ]
            if not stage_runs:
                continue

            avg_latency = statistics.mean(stage.generation.latency_ms for stage in stage_runs)
            avg_ttft = statistics.mean(stage.generation.time_to_first_token_ms for stage in stage_runs)
            avg_tokens = statistics.mean(stage.generation.tokens_generated for stage in stage_runs)
            lines.append(
                f"| {stage_name} | {stage_runs[0].model_identifier} | {avg_latency:.0f} "
                f"| {avg_ttft:.0f} | {avg_tokens:.1f} |"
            )
        lines.append("")

    def _write_stage_error_section(
        self,
        lines: list[str],
        metrics: ReportMetrics,
        run: RedactionRun,
    ) -> None:
        """Append which pipeline stage most often introduces errors."""
        if not run.results or not run.results[0].stages or metrics.total_error_count == 0:
            return

        lines.append("## Ошибки по этапам пайплайна")
        lines.append("")
        lines.append(
            "Этап ошибки определяется как первое отклонение от ожидаемого числа замен: "
            "`stage1` по числу кандидатов, `stage2` по числу решений `redact`, "
            "`stage3` по фактическому числу `[####]` и финальной самопроверке."
        )
        lines.append("")
        lines.append("| Этап | Ошибок | Доля атрибутированных ошибок |")
        lines.append("|------|--------|-----------------------------|")
        for stage in run.results[0].stages:
            stage_error_count = metrics.error_stage_counts.get(stage.stage_name, 0)
            error_share = (
                stage_error_count / metrics.attributed_error_count
                if metrics.attributed_error_count
                else 0.0
            )
            lines.append(
                f"| {stage.stage_name} | {stage_error_count} | {error_share:.1%} |"
            )
        if metrics.unattributed_error_count > 0:
            lines.append(
                f"| Не удалось атрибутировать | {metrics.unattributed_error_count} "
                f"| {metrics.unattributed_error_count / metrics.total_error_count:.1%} |"
            )
        if metrics.most_common_error_stage is not None:
            lines.append("")
            lines.append(
                f"Чаще всего ошибка впервые проявлялась на этапе "
                f"**{metrics.most_common_error_stage}** "
                f"({metrics.most_common_error_stage_count} случаев)."
            )
        lines.append("")

    def _write_per_document_table(self, lines: list[str], run: RedactionRun) -> None:
        """Append the per-document details table."""
        lines.append("## Детали по документам")
        lines.append("")
        lines.append("| ID | Ожид. | Факт | Совпад. | Уверенность | Задержка (мс) | Факт=Ожид. |")
        lines.append("|----|-------|------|---------|-------------|---------------|------------|")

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
        lines.append("- **Задержка (мс)** — суммарное время всех 3 этапов инференса")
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

    def _result_has_error(self, result: RedactionResult) -> bool:
        """Return whether the document contains any validation failure."""
        if not result.validation.count_match:
            return True
        if result.validation.replacement_count_match is False:
            return True
        if result.validation.actual_count_match is False:
            return True
        if result.validation.missed_pii is True:
            return True
        if result.validation.text_match is False:
            return True
        return False

    def _detect_error_stage(self, result: RedactionResult) -> str | None:
        """Infer the earliest pipeline stage that diverged for this document."""
        if not result.stages:
            return None

        render_stage = self._find_render_stage(result)
        expected_replacements = result.validation.expected_replacements
        if expected_replacements is None:
            if self._result_has_error(result) and render_stage is not None:
                return render_stage.stage_name
            return None

        analysis_stage = self._find_stage_with_key(result, "candidates")
        analysis_count = self._analysis_candidate_count(analysis_stage)
        if analysis_stage is not None and analysis_count != expected_replacements:
            return analysis_stage.stage_name

        classification_stage = self._find_stage_with_key(result, "decisions")
        classification_count = self._classification_redact_count(classification_stage)
        if classification_stage is not None and classification_count != expected_replacements:
            return classification_stage.stage_name

        if render_stage is None:
            return None
        if result.validation.actual_count != expected_replacements:
            return render_stage.stage_name
        if not result.validation.count_match:
            return render_stage.stage_name
        if result.validation.replacement_count_match is False:
            return render_stage.stage_name
        if result.validation.text_match is False:
            return render_stage.stage_name
        return None

    def _find_stage_with_key(
        self,
        result: RedactionResult,
        key: str,
    ) -> StageExecutionResult | None:
        """Return the first stage whose parsed JSON contains the given key."""
        for stage in result.stages:
            if key in stage.parsed_json:
                return stage
        return None

    def _find_render_stage(self, result: RedactionResult) -> StageExecutionResult | None:
        """Return the final rendering stage when present."""
        for stage in reversed(result.stages):
            if "redacted_text" in stage.parsed_json and "replacement_count" in stage.parsed_json:
                return stage
        return result.stages[-1] if result.stages else None

    def _analysis_candidate_count(self, stage: StageExecutionResult | None) -> int | None:
        """Count surfaced candidates in the analysis stage."""
        if stage is None:
            return None
        candidates = stage.parsed_json.get("candidates")
        if not isinstance(candidates, list):
            return None
        return len(candidates)

    def _classification_redact_count(
        self,
        stage: StageExecutionResult | None,
    ) -> int | None:
        """Count `redact` decisions in the classification stage."""
        if stage is None:
            return None
        decisions = stage.parsed_json.get("decisions")
        if not isinstance(decisions, list):
            return None
        return sum(
            1
            for decision in decisions
            if isinstance(decision, dict) and str(decision.get("action", "")).lower() == "redact"
        )
