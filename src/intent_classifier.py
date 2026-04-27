"""Embedding-first intent classifier with LLM fallback."""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from src.generation import GenerationResult
from src.intent_catalog import INTENT_QUERY_MAP
from src.intent_config import IntentClassifierConfig
from src.intent_dataset import IntentDatasetLoader, IntentSample
from src.intent_results import (
    IntentClassificationResult,
    IntentClassificationRun,
    IntentStageExecutionResult,
)
from src.ollama_embedding_model import OllamaEmbeddingModel
from src.yandex_intent_model import YandexIntentModel

logger = logging.getLogger(__name__)


class EmbeddingClient(Protocol):
    """Common interface for stage 1 embedding clients."""

    model_identifier: str

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per text."""

    def warmup(self) -> None:
        """Warm up the local model if supported."""


class LLMClient(Protocol):
    """Common interface for fallback LLM clients."""

    model_identifier: str

    def generate(self, system_prompt: str, user_message: str) -> GenerationResult:
        """Generate a structured fallback classification response."""


@dataclass
class _CatalogEntry:
    """One exemplar query and its intent label."""

    intent_type: str
    query: str


class IntentClassifier:
    """Routes clear intents with embeddings first and falls back to an LLM when needed."""

    def __init__(
        self,
        config: IntentClassifierConfig,
        embedding_client: EmbeddingClient | None = None,
        llm_client: LLMClient | None = None,
    ):
        """Initialize the classifier and lazy-load exemplar embeddings."""
        self.config = config
        self.loader = IntentDatasetLoader()
        self.embedding_client = embedding_client or OllamaEmbeddingModel(config.models["micro"])
        self.llm_client = llm_client or YandexIntentModel(config.models["major"])
        self._catalog_entries = self._build_catalog_entries()
        self._catalog_matrix: np.ndarray | None = None
        self._catalog_norms: np.ndarray | None = None

    def classify_single(self, sample: IntentSample) -> IntentClassificationResult:
        """Classify a single query using the configured 3-level routing logic."""
        logger.info("Processing query %s", sample.id)
        self._ensure_catalog_embeddings()

        embedding_payload, embedding_stage = self._run_embedding_stage(sample.query)
        stages = [embedding_stage]

        predicted_intent = str(embedding_payload["best_intent_type"])
        route = "embedding"
        llm_confidence: str | None = None

        if not bool(embedding_payload["accepted"]):
            llm_payload, llm_stage = self._run_llm_stage(sample.query, embedding_payload)
            stages.append(llm_stage)
            llm_confidence = str(llm_payload["confidence"])

            if self._is_llm_confident(llm_confidence):
                predicted_intent = str(llm_payload["intent_type"])
                route = "llm"
            else:
                predicted_intent = "HUMAN"
                route = "human_fallback"
                stages.append(self._build_human_fallback_stage(llm_payload))

        matched_expected = None
        if sample.expected_intent is not None:
            matched_expected = predicted_intent == sample.expected_intent

        generation = self._merge_generation_results(stages)
        return IntentClassificationResult(
            sample_id=sample.id,
            query=sample.query,
            predicted_intent=predicted_intent,
            expected_intent=sample.expected_intent,
            matched_expected=matched_expected,
            route=route,
            similarity=float(embedding_payload["best_similarity"]),
            similarity_threshold=self.config.routing.similarity_threshold,
            llm_confidence=llm_confidence,
            generation=generation,
            stages=stages,
        )

    def run(self, input_path: Path | None = None, limit: int | None = None) -> IntentClassificationRun:
        """Run classification for all samples from the dataset."""
        path = input_path or Path(self.config.data.input_path)
        logger.info("Loading dataset from %s", path)
        samples = self.loader.load(path)
        if limit is not None:
            samples = samples[:limit]
            logger.info("Limiting run to %d samples", len(samples))
        else:
            logger.info("Loaded %d samples", len(samples))

        self._warmup_models()
        run = IntentClassificationRun(
            config_path=self.config.config_path,
            input_path=str(path),
            pipeline_models=self._resolve_pipeline_models(),
        )

        start_time = time.perf_counter()
        for index, sample in enumerate(samples, start=1):
            logger.info("Classifying %d/%d: %s", index, len(samples), sample.id)
            run.results.append(self.classify_single(sample))
        run.total_time_seconds = time.perf_counter() - start_time
        return run

    def save_results(self, run: IntentClassificationRun, output_dir: Path) -> Path:
        """Serialize a complete run into JSON."""
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "intent_classification_results.json"

        payload: dict[str, object] = {
            "metadata": {
                "config_path": run.config_path,
                "input_path": run.input_path,
                "pipeline_models": run.pipeline_models,
                "total_queries": len(run.results),
                "total_time_seconds": run.total_time_seconds,
            },
            "results": [],
        }

        serialized_results: list[dict[str, object]] = []
        for result in run.results:
            serialized_results.append(
                {
                    "sample_id": result.sample_id,
                    "query": result.query,
                    "predicted_intent": result.predicted_intent,
                    "expected_intent": result.expected_intent,
                    "matched_expected": result.matched_expected,
                    "route": result.route,
                    "similarity": result.similarity,
                    "similarity_threshold": result.similarity_threshold,
                    "llm_confidence": result.llm_confidence,
                    "generation_time_ms": result.generation.latency_ms,
                    "tokens_generated": result.generation.tokens_generated,
                    "ttft_ms": result.generation.time_to_first_token_ms,
                    "stages": [self._serialize_stage_execution(stage) for stage in result.stages],
                }
            )

        payload["results"] = serialized_results
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)

        logger.info("Results saved to %s", output_path)
        return output_path

    def _build_catalog_entries(self) -> list[_CatalogEntry]:
        """Flatten the hardcoded intent map into a stable exemplar list."""
        entries: list[_CatalogEntry] = []
        for intent_type, queries in INTENT_QUERY_MAP.items():
            for query in queries:
                entries.append(_CatalogEntry(intent_type=intent_type, query=query))
        return entries

    def _warmup_models(self) -> None:
        """Warm up the local embedding model and precompute exemplar embeddings once."""
        self.embedding_client.warmup()
        self._ensure_catalog_embeddings()

    def _ensure_catalog_embeddings(self) -> None:
        """Compute exemplar embeddings once per process."""
        if self._catalog_matrix is not None and self._catalog_norms is not None:
            return

        exemplar_texts = [entry.query for entry in self._catalog_entries]
        vectors = self.embedding_client.embed_texts(exemplar_texts)
        matrix = np.asarray(vectors, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] != len(self._catalog_entries):
            raise ValueError("Embedding stage returned an invalid exemplar embedding matrix.")

        self._catalog_matrix = matrix
        self._catalog_norms = np.linalg.norm(matrix, axis=1)

    def _run_embedding_stage(self, query: str) -> tuple[dict[str, object], IntentStageExecutionResult]:
        """Embed the query, compare against all exemplars, and pick the best intent."""
        if self._catalog_matrix is None or self._catalog_norms is None:
            raise ValueError("Catalog embeddings are not initialized.")

        start_time = time.perf_counter()
        query_embedding = self.embedding_client.embed_texts([query])[0]
        latency_ms = (time.perf_counter() - start_time) * 1000.0

        query_vector = np.asarray(query_embedding, dtype=float)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0.0:
            similarities = np.zeros(len(self._catalog_entries), dtype=float)
        else:
            numerators = self._catalog_matrix @ query_vector
            denominators = self._catalog_norms * query_norm
            similarities = np.divide(
                numerators,
                denominators,
                out=np.zeros_like(numerators, dtype=float),
                where=denominators > 0,
            )

        top_indices = np.argsort(similarities)[::-1][:3]
        top_matches: list[dict[str, object]] = []
        for index in top_indices:
            entry = self._catalog_entries[int(index)]
            top_matches.append(
                {
                    "intent_type": entry.intent_type,
                    "query": entry.query,
                    "similarity": float(similarities[int(index)]),
                }
            )

        best_match = top_matches[0]
        accepted = float(best_match["similarity"]) >= self.config.routing.similarity_threshold
        parsed_json = {
            "best_intent_type": best_match["intent_type"],
            "best_similarity": float(best_match["similarity"]),
            "best_exemplar_query": best_match["query"],
            "threshold": self.config.routing.similarity_threshold,
            "accepted": accepted,
            "top_matches": top_matches,
        }
        generation = GenerationResult(
            text=json.dumps(parsed_json, ensure_ascii=False),
            tokens_generated=0,
            latency_ms=latency_ms,
            time_to_first_token_ms=latency_ms,
        )
        return parsed_json, IntentStageExecutionResult(
            stage_name="stage1_embedding_router",
            model_ref="micro",
            model_identifier=self.embedding_client.model_identifier,
            provider="ollama",
            raw_output=json.dumps(parsed_json, ensure_ascii=False, indent=2),
            parsed_json=parsed_json,
            generation=generation,
        )

    def _run_llm_stage(
        self,
        query: str,
        embedding_payload: dict[str, object],
    ) -> tuple[dict[str, object], IntentStageExecutionResult]:
        """Call the fallback LLM when stage 1 similarity is below threshold."""
        system_prompt = self._build_llm_system_prompt()
        user_message = self._build_llm_user_message(query, embedding_payload)
        generation = self.llm_client.generate(system_prompt=system_prompt, user_message=user_message)

        parsed_json = self._parse_llm_output(generation.text)
        parsed_json["accepted"] = self._is_llm_confident(str(parsed_json["confidence"]))
        stage_result = IntentStageExecutionResult(
            stage_name="stage2_llm_fallback",
            model_ref="major",
            model_identifier=self.llm_client.model_identifier,
            provider="yandex_cloud",
            raw_output=generation.text,
            parsed_json=parsed_json,
            generation=generation,
        )
        return parsed_json, stage_result

    def _build_human_fallback_stage(self, llm_payload: dict[str, object]) -> IntentStageExecutionResult:
        """Create the synthetic stage 3 result that maps uncertain LLM answers to HUMAN."""
        parsed_json = {
            "intent_type": "HUMAN",
            "reason": "llm_not_confident",
            "llm_intent_type": llm_payload.get("intent_type", "HUMAN"),
            "llm_confidence": llm_payload.get("confidence", "LOW"),
        }
        raw_output = json.dumps(parsed_json, ensure_ascii=False, indent=2)
        generation = GenerationResult(
            text=raw_output,
            tokens_generated=0,
            latency_ms=0.0,
            time_to_first_token_ms=0.0,
        )
        return IntentStageExecutionResult(
            stage_name="stage3_human_fallback",
            model_ref="rule_based",
            model_identifier="rule://fallback/HUMAN",
            provider="rule_based",
            raw_output=raw_output,
            parsed_json=parsed_json,
            generation=generation,
        )

    def _build_llm_system_prompt(self) -> str:
        """Return the strict JSON prompt for the fallback classifier."""
        labels = ", ".join(self.config.routing.llm_labels)
        return (
            "Ты классифицируешь пользовательский запрос службы поддержки. "
            "Верни строго один JSON-объект без markdown и пояснений. "
            f"Допустимые intent_type: {labels}. "
            'Допустимые confidence: "HIGH", "MEDIUM", "LOW". '
            'Формат ответа: {"intent_type":"LABEL","confidence":"HIGH|MEDIUM|LOW"}. '
            "ORDER_STATUS используй для вопросов о статусе, доставке и местоположении заказа. "
            "REFUND используй для возврата денег, отмены и возмещения. "
            "HUMAN используй для запросов на оператора или случаев, где нужен человек без сложного кейса. "
            "COMPLEX_ISSUE используй для сложных проблем, жалоб, комбинации нескольких задач или нестандартных кейсов. "
            "SPAM используй для рекламы, бессмысленного текста и нерелевантных сообщений."
        )

    def _build_llm_user_message(self, query: str, embedding_payload: dict[str, object]) -> str:
        """Pass the original query and stage 1 evidence to the fallback LLM."""
        return (
            "Запрос пользователя:\n"
            f"{query}\n\n"
            "Этап 1 не прошел по порогу сходства.\n"
            f"Порог: {self.config.routing.similarity_threshold:.2f}\n"
            f"Лучший intent: {embedding_payload['best_intent_type']}\n"
            f"Лучшее сходство: {float(embedding_payload['best_similarity']):.4f}\n"
            "Топ совпадения:\n"
            f"{json.dumps(embedding_payload['top_matches'], ensure_ascii=False, indent=2)}"
        )

    def _parse_llm_output(self, raw_output: str) -> dict[str, object]:
        """Parse the fallback LLM JSON output and coerce invalid answers to LOW confidence."""
        fallback = {
            "intent_type": "HUMAN",
            "confidence": "LOW",
            "fallback_reason": "parse_error",
        }
        try:
            json_text = self._extract_json_object(raw_output)
            payload = json.loads(json_text)
        except (ValueError, json.JSONDecodeError):
            inferred = self._infer_from_reasoning_text(raw_output)
            return inferred or fallback

        if not isinstance(payload, dict):
            return fallback

        intent_type = str(payload.get("intent_type", "HUMAN")).strip().upper()
        confidence = str(payload.get("confidence", "LOW")).strip().upper()

        if intent_type not in self.config.routing.llm_labels:
            intent_type = "HUMAN"
            fallback_reason = "unsupported_intent"
        else:
            fallback_reason = "accepted"

        if confidence not in {"HIGH", "MEDIUM", "LOW"}:
            confidence = "LOW"
            fallback_reason = "invalid_confidence"

        return {
            "intent_type": intent_type,
            "confidence": confidence,
            "fallback_reason": fallback_reason,
        }

    def _extract_json_object(self, raw_output: str) -> str:
        """Extract a JSON object even when the model wraps it in extra text."""
        start = raw_output.find("{")
        end = raw_output.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in fallback model output.")
        return raw_output[start : end + 1]

    def _infer_from_reasoning_text(self, raw_output: str) -> dict[str, object] | None:
        """Infer label and confidence from non-JSON reasoning text."""
        normalized = raw_output.upper()

        intent_positions: list[tuple[int, str]] = []
        for label in self.config.routing.llm_labels:
            patterns = (
                rf'"{re.escape(label)}"',
                rf"\b{re.escape(label)}\b",
            )
            for pattern in patterns:
                match = re.search(pattern, normalized)
                if match:
                    intent_positions.append((match.start(), label))
                    break

        confidence_positions: list[tuple[int, str]] = []
        for confidence in ("HIGH", "MEDIUM", "LOW"):
            patterns = (
                rf'"{confidence}"',
                rf"\b{confidence}\b",
            )
            for pattern in patterns:
                match = re.search(pattern, normalized)
                if match:
                    confidence_positions.append((match.start(), confidence))
                    break

        if not intent_positions:
            return None

        intent_type = min(intent_positions, key=lambda item: item[0])[1]
        confidence = min(confidence_positions, key=lambda item: item[0])[1] if confidence_positions else "LOW"
        return {
            "intent_type": intent_type,
            "confidence": confidence,
            "fallback_reason": "reasoning_text_inference",
        }

    def _is_llm_confident(self, confidence: str) -> bool:
        """Return whether the LLM confidence meets the acceptance threshold."""
        order = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
        return order.get(confidence, 0) >= order[self.config.routing.llm_accept_confidence]

    def _resolve_pipeline_models(self) -> dict[str, str]:
        """Describe the effective models used in each routing stage."""
        return {
            "stage1_embedding_router": self.embedding_client.model_identifier,
            "stage2_llm_fallback": self.llm_client.model_identifier,
            "stage3_human_fallback": "rule://fallback/HUMAN",
        }

    def _serialize_stage_execution(self, stage: IntentStageExecutionResult) -> dict[str, object]:
        """Serialize a single stage execution for JSON output."""
        return {
            "stage_name": stage.stage_name,
            "model_ref": stage.model_ref,
            "model_identifier": stage.model_identifier,
            "provider": stage.provider,
            "raw_output": stage.raw_output,
            "parsed_json": stage.parsed_json,
            "generation_time_ms": stage.generation.latency_ms,
            "tokens_generated": stage.generation.tokens_generated,
            "ttft_ms": stage.generation.time_to_first_token_ms,
        }

    def _merge_generation_results(
        self,
        stages: list[IntentStageExecutionResult],
    ) -> GenerationResult:
        """Merge stage timings into a single end-to-end generation result."""
        total_tokens = sum(stage.generation.tokens_generated for stage in stages)
        total_latency = sum(stage.generation.latency_ms for stage in stages)
        ttft = stages[0].generation.time_to_first_token_ms if stages else 0.0
        return GenerationResult(
            text=stages[-1].raw_output if stages else "",
            tokens_generated=total_tokens,
            latency_ms=total_latency,
            time_to_first_token_ms=ttft,
        )
