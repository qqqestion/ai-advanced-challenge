"""MLX model loading and text generation wrapper."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from src.config import ModelConfig

logger = logging.getLogger(__name__)


@dataclass
class GenerationResult:
    """Result of a single generation call."""

    text: str
    tokens_generated: int
    latency_ms: float
    time_to_first_token_ms: float


class PIImodel:
    """Loads an MLX model and generates PII redaction responses."""

    def __init__(self, config: ModelConfig, seed: int = 42):
        """Load model and tokenizer from config.path.

        Args:
            config: Model configuration with path and generation parameters.
            seed: Random seed for reproducibility.

        Raises:
            FileNotFoundError: If the model path does not exist.
            RuntimeError: If MLX/Metal backend is unavailable.
        """
        self.config = config
        mx.random.seed(seed)

        logger.info("Loading model from %s", config.path)
        try:
            self.model, self.tokenizer = mlx_load(config.path)
        except Exception as exc:
            logger.error("Failed to load model from %s: %s", config.path, exc)
            raise

        logger.info("Model loaded successfully")

    def generate(self, system_prompt: str, user_message: str) -> GenerationResult:
        """Generate response for a system/user message pair.

        Applies the model's chat template, then streams generation token-by-token
        to measure TTFT and total latency.

        Args:
            system_prompt: The system instruction.
            user_message: The user message containing the text to redact.

        Returns:
            GenerationResult with the generated text and timing metrics.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        prompt_text = self._apply_chat_template(messages)

        sampler = make_sampler(temp=self.config.temperature, top_p=self.config.top_p)
        logits_processors = make_logits_processors(
            repetition_penalty=self.config.repeat_penalty
        )

        generated_text = ""
        tokens_generated = 0
        ttft_ms = 0.0
        first_token = True

        start_time = time.perf_counter()

        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt_text,
            max_tokens=self.config.max_tokens,
            sampler=sampler,
            logits_processors=logits_processors,
        ):
            if first_token:
                ttft_ms = (time.perf_counter() - start_time) * 1000.0
                first_token = False

            generated_text += response.text
            tokens_generated = response.generation_tokens

        total_latency_ms = (time.perf_counter() - start_time) * 1000.0

        # Ensure computation is materialized for accurate timing
        mx.eval(mx.array(0))

        return GenerationResult(
            text=generated_text,
            tokens_generated=tokens_generated,
            latency_ms=total_latency_ms,
            time_to_first_token_ms=ttft_ms,
        )

    def warmup(self, prompt: str = "Привет") -> None:
        """Run a short warmup generation to pre-load model caches.

        Args:
            prompt: A short prompt for warmup. Defaults to a greeting.
        """
        logger.info("Running model warmup...")
        messages = [{"role": "user", "content": prompt}]

        prompt_text = self._apply_chat_template(messages)

        sampler = make_sampler(temp=0.0)
        for _ in stream_generate(
            self.model,
            self.tokenizer,
            prompt_text,
            max_tokens=5,
            sampler=sampler,
        ):
            pass

        mx.eval(mx.array(0))
        logger.info("Warmup complete")

    def _apply_chat_template(self, messages: list[dict[str, str]]) -> str:
        """Apply the tokenizer chat template with reasoning disabled when supported."""
        template_kwargs = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        tokenizer = self.tokenizer

        try:
            return tokenizer.apply_chat_template(
                messages,
                enable_thinking=False,
                **template_kwargs,
            )
        except TypeError:
            logger.debug("Tokenizer does not support enable_thinking=False; falling back to default template.")
            return tokenizer.apply_chat_template(messages, **template_kwargs)
