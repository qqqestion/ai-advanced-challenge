"""LLM-based judge for comparing before/after benchmark responses."""

from __future__ import annotations

import logging
import os
import random
import re
from dataclasses import dataclass, field

import openai

from src.config import JudgeConfig

logger = logging.getLogger(__name__)


_JUDGE_SYSTEM_PROMPT = """\
You are an expert, impartial judge evaluating two AI responses (Model A and Model B). 

The models were given a transcript of a user's speech. Their specific task was to extract a clear, actionable list of tasks (to-dos) from the messy speech input.

Evaluate which response is better based on the following strict criteria:
1. Completeness (Recall): Did the model capture ALL the actionable tasks mentioned in the speech? Missing a real task is a severe penalty.
2. Precision (No Hallucinations): Did the model invent tasks that were not requested? Did it include general statements/context as tasks? Hallucinated tasks are a severe penalty.
3. Actionability: Are the items phrased as clear actions (e.g., "Send the report to Sarah" vs "Sarah report")?
4. Context Retention: Did the model preserve crucial parameters (deadlines, specific numbers, names) without losing them?
5. De-duplication & Filtering: Speech is repetitive. Did the model successfully filter out filler words, repetitions, and non-actionable rambling?

Evaluation Rules:
- Do NOT favor a response simply because it is longer (Verbosity Bias). A concise, accurate list is better than a long, bloated one.
- Penalize hallucinations (inventing tasks) more heavily than minor formatting issues.
- You must provide your Reasoning FIRST to think through the criteria before declaring the scores.

Respond in this exact format, with no conversational filler before or after:
Winner: A/B/Tie
Reasoning: <evaluate both models against the 5 criteria, point out missing tasks or hallucinations, then justify your conclusion>
Score A: <1-10>
Score B: <1-10>
"""

_JUDGE_USER_TEMPLATE = """\
Prompt: {prompt}

Response A: {response_a}

Response B: {response_b}"""


@dataclass
class JudgeVerdict:
    sample_index: int
    winner: str
    reasoning: str
    before_score: float | None
    after_score: float | None


@dataclass
class JudgeReport:
    verdicts: list[JudgeVerdict] = field(default_factory=list)
    before_wins: int = 0
    after_wins: int = 0
    ties: int = 0
    avg_before_score: float | None = None
    avg_after_score: float | None = None


class LLMJudge:
    """Evaluates response quality by prompting a Yandex Cloud LLM to compare before/after pairs."""

    def __init__(self, config: JudgeConfig) -> None:
        self._config = config
        yc = config.yandex_cloud

        folder_id = yc.folder_id
        api_key = yc.api_key

        if not folder_id or not api_key:
            raise ValueError(
                "Missing Yandex Cloud credentials. "
                "Set yandex_cloud.folder_id and yandex_cloud.api_key in config "
                "or environment variables YANDEX_CLOUD_FOLDER / YANDEX_CLOUD_API_KEY."
            )

        self._folder_id = folder_id
        self._model_id = f"gpt://{folder_id}/{yc.model}"
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url="https://ai.api.cloud.yandex.net/v1",
        )

    def evaluate(self, before: list, after: list) -> JudgeReport:
        paired = list(zip(before, after))
        verdicts: list[JudgeVerdict] = []

        for b_sample, a_sample in paired:
            swap = random.random() < 0.5
            if swap:
                resp_a, resp_b = a_sample.response, b_sample.response
            else:
                resp_a, resp_b = b_sample.response, a_sample.response

            user_input = _JUDGE_USER_TEMPLATE.format(
                prompt=b_sample.prompt,
                response_a=resp_a,
                response_b=resp_b,
            )

            try:
                raw_text = self._call_judge(user_input)
                verdict = self._parse_verdict(raw_text, swap, b_sample.sample_index)
            except (openai.APIError, OSError, ValueError) as exc:
                logger.warning("Judge failed on sample %d: %s", b_sample.sample_index, exc)
                verdict = JudgeVerdict(
                    sample_index=b_sample.sample_index,
                    winner="tie",
                    reasoning=f"Judge call failed: {exc}",
                    before_score=None,
                    after_score=None,
                )

            verdicts.append(verdict)

        return self._aggregate(verdicts)

    def _call_judge(self, user_input: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model_id,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            messages=[
                {"role": "system", "content": _JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": user_input},
            ],
        )
        return response.choices[0].message.content or ""

    def _parse_verdict(self, text: str, swap: bool, sample_index: int) -> JudgeVerdict:
        winner_raw = "Tie"
        reasoning = ""
        score_a: float | None = None
        score_b: float | None = None

        for line in text.strip().split("\n"):
            stripped = line.strip()
            lower = stripped.lower()

            if lower.startswith("winner:"):
                winner_raw = stripped.split(":", 1)[1].strip()
            elif lower.startswith("reasoning:"):
                reasoning = stripped.split(":", 1)[1].strip()
            elif lower.startswith("score a:"):
                score_a = self._parse_score(stripped.split(":", 1)[1].strip())
            elif lower.startswith("score b:"):
                score_b = self._parse_score(stripped.split(":", 1)[1].strip())

        mapped_winner = self._map_winner(winner_raw, swap)

        if swap:
            before_score, after_score = score_b, score_a
        else:
            before_score, after_score = score_a, score_b

        return JudgeVerdict(
            sample_index=sample_index,
            winner=mapped_winner,
            reasoning=reasoning,
            before_score=before_score,
            after_score=after_score,
        )

    @staticmethod
    def _parse_score(raw: str) -> float | None:
        match = re.search(r"(\d+(?:\.\d+)?)", raw)
        if match is None:
            return None
        value = float(match.group(1))
        return max(1.0, min(10.0, value))

    @staticmethod
    def _map_winner(winner_raw: str, swap: bool) -> str:
        normalized = winner_raw.strip().lower()
        if normalized in ("a", "response a"):
            return "after" if swap else "before"
        if normalized in ("b", "response b"):
            return "before" if swap else "after"
        return "tie"

    @staticmethod
    def _aggregate(verdicts: list[JudgeVerdict]) -> JudgeReport:
        before_wins = sum(1 for v in verdicts if v.winner == "before")
        after_wins = sum(1 for v in verdicts if v.winner == "after")
        ties = sum(1 for v in verdicts if v.winner == "tie")

        before_scores = [v.before_score for v in verdicts if v.before_score is not None]
        after_scores = [v.after_score for v in verdicts if v.after_score is not None]

        return JudgeReport(
            verdicts=verdicts,
            before_wins=before_wins,
            after_wins=after_wins,
            ties=ties,
            avg_before_score=sum(before_scores) / len(before_scores) if before_scores else None,
            avg_after_score=sum(after_scores) / len(after_scores) if after_scores else None,
        )
