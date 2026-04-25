"""MLX inference server lifecycle management."""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import urllib.request
import urllib.error

from src.config import ServerConfig

logger = logging.getLogger(__name__)

_HEALTH_PATH = "/v1/models"
_HEALTH_POLL_INTERVAL_SEC = 2.0
_SIGTERM_TIMEOUT_SEC = 10


class MLXServer:
    """Manages the mlx_lm.server subprocess with health checks and clean shutdown."""

    def __init__(self, model_path: Path, config: ServerConfig, adapter_path: Path | None = None) -> None:
        self._model_path = model_path
        self._config = config
        self._adapter_path = adapter_path
        self._process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        """Start the MLX server subprocess.

        Raises:
            RuntimeError: If the server process fails to start.
        """
        if self._process is not None and self._process.poll() is None:
            logger.warning("Server already running (PID %d)", self._process.pid)
            return

        cmd = [
            sys.executable, "-m", "mlx_lm", "server",
            "--model", str(self._model_path),
            "--host", self._config.host,
            "--port", str(self._config.port),
        ]
        if self._adapter_path is not None:
            cmd.extend(["--adapter-path", str(self._adapter_path)])

        logger.info("Starting MLX server: %s", " ".join(cmd))

        self._process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            preexec_fn=os.setsid,
        )

        logger.info("Server process started (PID %d)", self._process.pid)

    def wait_for_ready(self) -> None:
        """Block until the server responds to health checks or times out.

        Raises:
            RuntimeError: If the server does not become ready within the configured timeout.
        """
        if self._process is None:
            raise RuntimeError("Server not started — call start() first")

        url = f"http://{self._config.host}:{self._config.port}{_HEALTH_PATH}"
        poll_interval = _HEALTH_POLL_INTERVAL_SEC
        max_attempts = self._config.startup_retries
        timeout_per_attempt = self._config.startup_timeout / max(max_attempts, 1)

        for attempt in range(1, max_attempts + 1):
            # Check if process died
            exit_code = self._process.poll()
            if exit_code is not None:
                stderr_output = ""
                if self._process.stderr is not None:
                    stderr_output = self._process.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"Server process exited unexpectedly with code {exit_code}:\n{stderr_output}"
                )

            try:
                req = urllib.request.Request(url)
                with urllib.request.urlopen(req, timeout=timeout_per_attempt) as resp:
                    if resp.status == 200:
                        logger.info("Server ready after %d attempt(s) (HTTP 200 from %s)", attempt, url)
                        return
            except (urllib.error.URLError, ConnectionError, OSError):
                pass

            if attempt < max_attempts:
                logger.debug("Health check attempt %d/%d failed — retrying in %.1fs", attempt, max_attempts, poll_interval)
                time.sleep(poll_interval)

        raise RuntimeError(
            f"Server did not become ready after {max_attempts} attempts "
            f"(timeout {self._config.startup_timeout}s)"
        )

    def stop(self) -> None:
        """Terminate the server subprocess gracefully (SIGTERM, then SIGKILL)."""
        if self._process is None:
            return

        pid = self._process.pid
        if self._process.poll() is not None:
            logger.info("Server process (PID %d) already exited", pid)
            self._process = None
            return

        logger.info("Stopping server (PID %d) — sending SIGTERM", pid)
        try:
            pgid = os.getpgid(pid)
            os.killpg(pgid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            self._process.terminate()

        try:
            self._process.wait(timeout=_SIGTERM_TIMEOUT_SEC)
            logger.info("Server (PID %d) terminated cleanly", pid)
        except subprocess.TimeoutExpired:
            logger.warning("Server (PID %d) did not exit in %ds — sending SIGKILL", pid, _SIGTERM_TIMEOUT_SEC)
            try:
                pgid = os.getpgid(pid)
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                self._process.kill()
            self._process.wait(timeout=5)
            logger.info("Server (PID %d) killed", pid)

        self._process = None

    def __enter__(self) -> MLXServer:
        self.start()
        self.wait_for_ready()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop()
