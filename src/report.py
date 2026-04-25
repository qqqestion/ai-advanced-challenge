"""Markdown report generator with matplotlib visualizations."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.benchmark import BenchmarkResult
from src.metrics import QualityMetrics, SpeedMetrics
from src.format_checker import FormatResult
from src.judge import JudgeReport

logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generates Markdown reports with embedded matplotlib plots."""

    def generate(
        self,
        before_result: BenchmarkResult,
        after_result: BenchmarkResult,
        before_speed: SpeedMetrics,
        after_speed: SpeedMetrics,
        before_quality: QualityMetrics | None,
        after_quality: QualityMetrics | None,
        format_result_before: FormatResult | None,
        format_result_after: FormatResult | None,
        judge_report: JudgeReport | None,
        output_path: Path,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plot_dir = output_path.parent / "plots"
        plot_dir.mkdir(exist_ok=True)

        plot_paths: list[Path] = []
        plot_paths.extend(self._write_speed_plots(before_speed, after_speed, plot_dir))
        if before_quality and after_quality:
            plot_paths.append(self._write_quality_plot(before_quality, after_quality, plot_dir))
        if format_result_before and format_result_after:
            plot_paths.append(self._write_format_plot(format_result_before, format_result_after, plot_dir))
        if judge_report:
            plot_paths.append(self._write_judge_plot(judge_report, plot_dir))

        md = self._build_markdown(
            before_result, after_result,
            before_speed, after_speed,
            before_quality, after_quality,
            format_result_before, format_result_after,
            judge_report,
            plot_paths,
        )

        output_path.write_text(md, encoding="utf-8")
        logger.info("Report written to %s", output_path)
        return output_path

    def _build_markdown(
        self,
        before_result: BenchmarkResult,
        after_result: BenchmarkResult,
        before_speed: SpeedMetrics,
        after_speed: SpeedMetrics,
        before_quality: QualityMetrics | None,
        after_quality: QualityMetrics | None,
        format_before: FormatResult | None,
        format_after: FormatResult | None,
        judge_report: JudgeReport | None,
        plot_paths: list[Path],
    ) -> str:
        sections: list[str] = []
        sections.append("# Benchmark Comparison Report\n")
        sections.append(f"**Before**: `{before_result.model_path}` ({before_result.timestamp})  ")
        sections.append(f"**After**: `{after_result.model_path}` ({after_result.timestamp})\n")

        sections.append("## 1. Summary\n")
        sections.append(self._summary_table(before_speed, after_speed, before_quality, after_quality))
        sections.append("")

        if plot_paths:
            sections.append("## 2. Speed Comparison\n")
            for p in plot_paths:
                rel = p.relative_to(p.parent.parent)
                sections.append(f"![{p.stem}]({rel})\n")

        sections.append("## 3. Quality Metrics\n")
        sections.append(self._quality_section(before_quality, after_quality))
        sections.append("")

        sections.append("## 4. Format Compliance\n")
        sections.append(self._format_section(format_before, format_after))
        sections.append("")

        if judge_report:
            sections.append("## 5. LLM Judge Results\n")
            sections.append(self._judge_section(judge_report))
            sections.append("")

        sections.append("## 6. Per-Sample Detail\n")
        sections.append(self._detail_table(before_result, after_result))

        return "\n".join(sections)

    def _summary_table(
        self,
        before: SpeedMetrics,
        after: SpeedMetrics,
        before_q: QualityMetrics | None,
        after_q: QualityMetrics | None,
    ) -> str:
        rows = [
            "| Metric | Before | After | Delta |",
            "|--------|--------|-------|-------|",
            f"| Avg Latency (ms) | {before.avg_latency_ms:.1f} | {after.avg_latency_ms:.1f} "
            f"| {after.avg_latency_ms - before.avg_latency_ms:+.1f} |",
            f"| P50 Latency (ms) | {before.p50_latency_ms:.1f} | {after.p50_latency_ms:.1f} "
            f"| {after.p50_latency_ms - before.p50_latency_ms:+.1f} |",
            f"| P95 Latency (ms) | {before.p95_latency_ms:.1f} | {after.p95_latency_ms:.1f} "
            f"| {after.p95_latency_ms - before.p95_latency_ms:+.1f} |",
            f"| Throughput (tok/s) | {before.avg_throughput_tps:.2f} | {after.avg_throughput_tps:.2f} "
            f"| {after.avg_throughput_tps - before.avg_throughput_tps:+.2f} |",
            f"| Avg TTFT (ms) | {before.avg_ttft_ms or 'N/A'} | {after.avg_ttft_ms or 'N/A'} "
            f"| {(after.avg_ttft_ms or 0) - (before.avg_ttft_ms or 0):+.1f} |",
            f"| Total Tokens | {before.total_tokens} | {after.total_tokens} "
            f"| {after.total_tokens - before.total_tokens:+d} |",
        ]
        if before_q and after_q:
            bleu_delta = (after_q.avg_bleu or 0) - (before_q.avg_bleu or 0)
            rouge_delta = (after_q.avg_rouge_l or 0) - (before_q.avg_rouge_l or 0)
            rows.append(
                f"| Avg BLEU | {before_q.avg_bleu or 'N/A'} | {after_q.avg_bleu or 'N/A'} "
                f"| {bleu_delta:+.2f} |"
            )
            rows.append(
                f"| Avg ROUGE-L | {before_q.avg_rouge_l or 'N/A'} | {after_q.avg_rouge_l or 'N/A'} "
                f"| {rouge_delta:+.4f} |"
            )
            rows.append(
                f"| Exact Match | {before_q.exact_match_count}/{before_q.total_samples} "
                f"| {after_q.exact_match_count}/{after_q.total_samples} |"
            )
        return "\n".join(rows)

    def _quality_section(
        self, before_q: QualityMetrics | None, after_q: QualityMetrics | None
    ) -> str:
        if not before_q and not after_q:
            return "No quality metrics available (no expected answers in dataset).\n"
        parts: list[str] = []
        if before_q:
            parts.append(
                f"**Before** — BLEU: {before_q.avg_bleu:.2f}, ROUGE-L: {before_q.avg_rouge_l:.4f}, "
                f"Exact Match: {before_q.exact_match_count}/{before_q.total_samples}"
            )
        if after_q:
            parts.append(
                f"**After** — BLEU: {after_q.avg_bleu:.2f}, ROUGE-L: {after_q.avg_rouge_l:.4f}, "
                f"Exact Match: {after_q.exact_match_count}/{after_q.total_samples}"
            )
        return "\n".join(parts) + "\n"

    def _format_section(
        self, fb: FormatResult | None, fa: FormatResult | None
    ) -> str:
        if not fb and not fa:
            return "No format checks performed.\n"
        parts: list[str] = []
        if fb:
            parts.append(f"**Before** — {fb.valid}/{fb.total} valid ({fb.compliance_rate:.1%})")
        if fa:
            parts.append(f"**After** — {fa.valid}/{fa.total} valid ({fa.compliance_rate:.1%})")
        return "\n".join(parts) + "\n"

    def _judge_section(self, report: JudgeReport) -> str:
        lines = [
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Before Wins | {report.before_wins} |",
            f"| After Wins | {report.after_wins} |",
            f"| Ties | {report.ties} |",
            f"| Avg Before Score | {report.avg_before_score:.2f} |" if report.avg_before_score else "| Avg Before Score | N/A |",
            f"| Avg After Score | {report.avg_after_score:.2f} |" if report.avg_after_score else "| Avg After Score | N/A |",
        ]
        return "\n".join(lines) + "\n"

    def _detail_table(
        self, before: BenchmarkResult, after: BenchmarkResult
    ) -> str:
        header = "| # | Prompt | Before Latency | After Latency | Before Tokens | After Tokens |"
        sep = "|---|--------|----------------|---------------|---------------|-------------|"
        rows = [header, sep]

        b_map = {s.sample_index: s for s in before.sample_results}
        a_map = {s.sample_index: s for s in after.sample_results}
        all_indices = sorted(set(b_map) | set(a_map))

        for idx in all_indices:
            b = b_map.get(idx)
            a = a_map.get(idx)
            source = b or a
            assert source is not None
            prompt = source.prompt[:50].replace("|", "\\|")
            bl = f"{b.latency_ms:.1f}" if b else "—"
            al = f"{a.latency_ms:.1f}" if a else "—"
            bt = str(b.tokens_generated) if b else "—"
            at = str(a.tokens_generated) if a else "—"
            rows.append(f"| {idx} | {prompt} | {bl} | {al} | {bt} | {at} |")

        return "\n".join(rows) + "\n"

    def _write_speed_plots(
        self, before: SpeedMetrics, after: SpeedMetrics, plot_dir: Path
    ) -> list[Path]:
        paths: list[Path] = []
        paths.append(self._bar_chart(
            ["Avg Latency", "P50", "P95", "P99"],
            [before.avg_latency_ms, before.p50_latency_ms, before.p95_latency_ms, before.p99_latency_ms],
            [after.avg_latency_ms, after.p50_latency_ms, after.p95_latency_ms, after.p99_latency_ms],
            "Latency (ms)", "Latency Comparison", plot_dir / "latency.png",
        ))
        paths.append(self._bar_chart(
            ["Throughput"],
            [before.avg_throughput_tps],
            [after.avg_throughput_tps],
            "Tokens/sec", "Throughput Comparison", plot_dir / "throughput.png",
        ))
        if before.avg_ttft_ms is not None and after.avg_ttft_ms is not None:
            paths.append(self._bar_chart(
                ["Avg TTFT"],
                [before.avg_ttft_ms],
                [after.avg_ttft_ms],
                "ms", "Time-to-First-Token", plot_dir / "ttft.png",
            ))
        return paths

    def _write_quality_plot(
        self, before: QualityMetrics, after: QualityMetrics, plot_dir: Path
    ) -> Path:
        labels: list[str] = []
        b_vals: list[float] = []
        a_vals: list[float] = []
        if before.avg_bleu is not None and after.avg_bleu is not None:
            labels.append("BLEU")
            b_vals.append(before.avg_bleu)
            a_vals.append(after.avg_bleu)
        if before.avg_rouge_l is not None and after.avg_rouge_l is not None:
            labels.append("ROUGE-L")
            b_vals.append(before.avg_rouge_l * 100)
            a_vals.append(after.avg_rouge_l * 100)
        return self._bar_chart(
            labels, b_vals, a_vals, "Score", "Quality Comparison", plot_dir / "quality.png",
        )

    def _write_format_plot(
        self, fb: FormatResult, fa: FormatResult, plot_dir: Path
    ) -> Path:
        return self._bar_chart(
            ["Valid", "Invalid"],
            [fb.valid, fb.invalid],
            [fa.valid, fa.invalid],
            "Count", "Format Compliance", plot_dir / "format.png",
        )

    def _write_judge_plot(self, report: JudgeReport, plot_dir: Path) -> Path:
        return self._bar_chart(
            ["Before Wins", "After Wins", "Ties"],
            [report.before_wins, report.after_wins, report.ties],
            None,
            "Count", "LLM Judge Results", plot_dir / "judge.png",
            single_color="#4c78a8",
        )

    @staticmethod
    def _bar_chart(
        labels: list[str],
        before_vals: list[float],
        after_vals: list[float] | None,
        ylabel: str,
        title: str,
        path: Path,
        single_color: str | None = None,
    ) -> Path:
        fig, ax = plt.subplots(figsize=(8, 5))
        x = range(len(labels))
        width = 0.35

        if after_vals is not None and single_color is None:
            ax.bar([i - width / 2 for i in x], before_vals, width, label="Before", color="#4c78a8")
            ax.bar([i + width / 2 for i in x], after_vals, width, label="After", color="#e45756")
            ax.legend()
        else:
            vals = before_vals
            ax.bar(x, vals, color=single_color or "#4c78a8")

        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
