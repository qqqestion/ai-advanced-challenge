"""Focused tests for the embedding-first intent router."""
from __future__ import annotations

import unittest

from src.generation import GenerationResult
from src.intent_catalog import INTENT_QUERY_MAP
from src.intent_classifier import IntentClassifier
from src.intent_config import DataConfig, IntentClassifierConfig, ModelProfileConfig, RoutingConfig
from src.intent_dataset import IntentSample


class FakeEmbeddingClient:
    """Deterministic embedding client for routing tests."""

    model_identifier = "fake://embedding"

    def warmup(self) -> None:
        """No-op warmup for tests."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Return small handcrafted vectors."""
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        if text in INTENT_QUERY_MAP["ORDER_STATUS"] or text == "где заказ":
            return [1.0, 0.0, 0.0]
        if text in INTENT_QUERY_MAP["REFUND"]:
            return [0.0, 1.0, 0.0]
        if text in INTENT_QUERY_MAP["HUMAN"]:
            return [0.0, 0.0, 1.0]
        if text == "сложный кейс с доставкой и оплатой":
            return [1.0, 1.0, 1.0]
        if text == "неуверенный кейс":
            return [1.0, 1.0, 1.0]
        return [0.1, 0.1, 0.1]


class FakeLLMClient:
    """Deterministic fallback LLM for routing tests."""

    model_identifier = "fake://llm"

    def generate(self, system_prompt: str, user_message: str) -> GenerationResult:
        """Return a canned JSON response based on the query text."""
        if "сложный кейс с доставкой и оплатой" in user_message:
            payload = '{"intent_type":"COMPLEX_ISSUE","confidence":"HIGH"}'
        elif "неуверенный кейс" in user_message:
            payload = '{"intent_type":"REFUND","confidence":"MEDIUM"}'
        else:
            payload = '{"intent_type":"HUMAN","confidence":"LOW"}'
        return GenerationResult(
            text=payload,
            tokens_generated=12,
            latency_ms=25.0,
            time_to_first_token_ms=25.0,
        )


class IntentClassifierTest(unittest.TestCase):
    """Validate routing decisions across the three fallback levels."""

    def setUp(self) -> None:
        """Build a classifier with fake dependencies."""
        self.classifier = IntentClassifier(
            config=IntentClassifierConfig(
                models={
                    "micro": ModelProfileConfig(provider="ollama"),
                    "major": ModelProfileConfig(provider="yandex_cloud"),
                },
                data=DataConfig(input_path="./data/input/samples.jsonl"),
                routing=RoutingConfig(similarity_threshold=0.82, llm_accept_confidence="HIGH"),
            ),
            embedding_client=FakeEmbeddingClient(),
            llm_client=FakeLLMClient(),
        )

    def test_embedding_stage_returns_intent_without_fallback(self) -> None:
        """Queries above the similarity threshold should stop at stage 1."""
        result = self.classifier.classify_single(
            IntentSample(id="sample_1", query="где заказ", expected_intent="ORDER_STATUS")
        )

        self.assertEqual(result.predicted_intent, "ORDER_STATUS")
        self.assertEqual(result.route, "embedding")
        self.assertIsNone(result.llm_confidence)
        self.assertTrue(result.matched_expected)
        self.assertEqual(len(result.stages), 1)

    def test_llm_fallback_accepts_high_confidence_complex_issue(self) -> None:
        """A low-similarity query should use the LLM when fallback confidence is high."""
        result = self.classifier.classify_single(
            IntentSample(
                id="sample_2",
                query="сложный кейс с доставкой и оплатой",
                expected_intent="COMPLEX_ISSUE",
            )
        )

        self.assertEqual(result.predicted_intent, "COMPLEX_ISSUE")
        self.assertEqual(result.route, "llm")
        self.assertEqual(result.llm_confidence, "HIGH")
        self.assertTrue(result.matched_expected)
        self.assertEqual([stage.stage_name for stage in result.stages], [
            "stage1_embedding_router",
            "stage2_llm_fallback",
        ])

    def test_uncertain_llm_answer_falls_back_to_human(self) -> None:
        """Non-HIGH fallback confidence should be converted into HUMAN."""
        result = self.classifier.classify_single(
            IntentSample(id="sample_3", query="неуверенный кейс", expected_intent="HUMAN")
        )

        self.assertEqual(result.predicted_intent, "HUMAN")
        self.assertEqual(result.route, "human_fallback")
        self.assertEqual(result.llm_confidence, "MEDIUM")
        self.assertTrue(result.matched_expected)
        self.assertEqual([stage.stage_name for stage in result.stages], [
            "stage1_embedding_router",
            "stage2_llm_fallback",
            "stage3_human_fallback",
        ])

    def test_parse_llm_output_can_infer_label_from_reasoning_text(self) -> None:
        """Non-JSON reasoning text should still yield an intent and confidence when possible."""
        parsed = self.classifier._parse_llm_output(
            (
                'Сначала анализирую запрос. Это явно COMPLEX_ISSUE, потому что клиент описывает '
                'несколько проблем сразу. Уровень уверенности HIGH.'
            )
        )

        self.assertEqual(parsed["intent_type"], "COMPLEX_ISSUE")
        self.assertEqual(parsed["confidence"], "HIGH")
        self.assertEqual(parsed["fallback_reason"], "reasoning_text_inference")


if __name__ == "__main__":
    unittest.main()
