"""Model download and MLX conversion management."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

from src.config import ModelConfig

logger = logging.getLogger(__name__)


class ModelManager:
    """Ensures an MLX-format model is available locally, converting from HuggingFace if needed."""

    def ensure_model(self, config: ModelConfig) -> Path:
        """Return path to a ready-to-use MLX model, converting if necessary.

        Args:
            config: Model configuration with HF ID and local MLX path.

        Returns:
            Path to the MLX model directory.

        Raises:
            RuntimeError: If conversion fails.
        """
        model_path = Path(config.mlx_path)
        if self._model_exists(model_path):
            logger.info("MLX model found at %s", model_path)
            return model_path

        logger.info("MLX model not found at %s — converting from HuggingFace: %s", model_path, config.hf_id)
        self._convert_to_mlx(config)

        if not self._model_exists(model_path):
            raise RuntimeError(f"Conversion completed but model not found at {model_path}")

        return model_path

    def _convert_to_mlx(self, config: ModelConfig) -> None:
        cmd = [
            sys.executable, "-m", "mlx_lm", "convert",
            "--hf-path", config.hf_id,
            "--mlx-path", config.mlx_path,
        ]
        if config.quantize:
            cmd.extend(["-q", "--q-bits", str(config.q_bits), "--q-group-size", str(config.q_group_size)])

        logger.info("Running: %s", " ".join(cmd))

        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        except subprocess.CalledProcessError as exc:
            stderr = exc.stderr or ""
            raise RuntimeError(
                f"MLX conversion failed (exit code {exc.returncode}):\n{stderr}"
            ) from exc
        except FileNotFoundError as exc:
            raise RuntimeError(f"Failed to run mlx_lm — is mlx-lm installed?") from exc

        if result.stdout:
            for line in result.stdout.strip().splitlines():
                logger.info("mlx_lm: %s", line)

    def _model_exists(self, path: Path) -> bool:
        if not path.is_dir():
            return False
        config_file = path / "config.json"
        weights_file = path / "weights.npz"
        safetensors_files = list(path.glob("*.safetensors"))
        has_weights = weights_file.exists() or len(safetensors_files) > 0
        return config_file.exists() and has_weights
