#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_PATH="${1:-$ROOT_DIR/configs/config.yaml}"
VENV_DIR="$ROOT_DIR/.venv"

log() {
  printf '[setup] %s\n' "$1"
}

fail() {
  printf '[setup] ERROR: %s\n' "$1" >&2
  exit 1
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || fail "File not found: $path"
}

pick_python() {
  local candidate
  for candidate in python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      "$candidate" - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if sys.version_info >= (3, 11) else 1)
PY
      printf '%s\n' "$candidate"
      return 0
    fi
  done

  return 1
}

wait_for_ollama() {
  local attempt
  for attempt in {1..30}; do
    if ollama list >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
  done
  return 1
}

ensure_ollama_installed() {
  if command -v ollama >/dev/null 2>&1; then
    return 0
  fi

  case "$(uname -s)" in
    Darwin)
      if command -v brew >/dev/null 2>&1; then
        log "Ollama not found. Installing via Homebrew..."
        brew install ollama
        return 0
      fi
      fail "Ollama is not installed. Install Homebrew first or install Ollama manually: https://ollama.com/download/mac"
      ;;
    Linux)
      log "Ollama not found. Installing via official script..."
      curl -fsSL https://ollama.com/install.sh | sh
      ;;
    *)
      fail "Unsupported OS for automatic Ollama installation: $(uname -s)"
      ;;
  esac
}

ensure_ollama_running() {
  if ollama list >/dev/null 2>&1; then
    return 0
  fi

  log "Ollama server is not running. Trying to start it..."

  if [[ "$(uname -s)" == "Darwin" ]]; then
    if command -v brew >/dev/null 2>&1 && brew list ollama >/dev/null 2>&1; then
      brew services start ollama >/dev/null 2>&1 || true
    fi
    open -a Ollama >/dev/null 2>&1 || true
  fi

  if wait_for_ollama; then
    return 0
  fi

  fail "Failed to start Ollama. Start it manually and re-run this script."
}

extract_config_values() {
  "$VENV_DIR/bin/python" - "$CONFIG_PATH" <<'PY'
from pathlib import Path
import sys
import yaml

config_path = Path(sys.argv[1])
with open(config_path, encoding="utf-8") as file:
    config = yaml.safe_load(file)

micro = config.get("models", {}).get("micro", {})
ollama_cfg = micro.get("ollama", {}) if isinstance(micro, dict) else {}
major = config.get("models", {}).get("major", {})
yandex_cfg = major.get("yandex_cloud", {}) if isinstance(major, dict) else {}

print(ollama_cfg.get("model", "nomic-embed-text"))
print(ollama_cfg.get("base_url", "http://localhost:11434"))
print(yandex_cfg.get("folder_id", ""))
print(yandex_cfg.get("api_key", ""))
PY
}

warn_if_yandex_fallback_not_ready() {
  local folder_id="$1"
  local api_key="$2"

  if [[ -n "${YANDEX_CLOUD_FOLDER:-}" && -n "${YANDEX_CLOUD_API_KEY:-}" ]]; then
    log "Yandex Cloud credentials found in environment variables."
    return 0
  fi

  if [[ -z "$folder_id" || -z "$api_key" || "$api_key" == *"XXXX"* || "$api_key" == "api_key" ]]; then
    log "Warning: Yandex Cloud credentials are not fully configured."
    log "Fallback LLM stage may fail until YANDEX_CLOUD_FOLDER and YANDEX_CLOUD_API_KEY are set."
  else
    log "Yandex Cloud credentials found in config."
  fi
}

main() {
  require_file "$ROOT_DIR/requirements.txt"
  require_file "$CONFIG_PATH"

  local python_bin
  python_bin="$(pick_python)" || fail "Python 3.11+ is required."

  log "Using Python: $python_bin"

  if [[ ! -d "$VENV_DIR" ]]; then
    log "Creating virtual environment in $VENV_DIR"
    "$python_bin" -m venv "$VENV_DIR"
  else
    log "Virtual environment already exists: $VENV_DIR"
  fi

  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"

  log "Upgrading pip tooling"
  python -m pip install --upgrade pip setuptools wheel

  log "Installing Python dependencies"
  python -m pip install -r "$ROOT_DIR/requirements.txt"

  mapfile -t config_values < <(extract_config_values)
  local ollama_model="${config_values[0]:-nomic-embed-text}"
  local ollama_base_url="${config_values[1]:-http://localhost:11434}"
  local yandex_folder_id="${config_values[2]:-}"
  local yandex_api_key="${config_values[3]:-}"

  log "Config points to Ollama model: $ollama_model"
  log "Configured Ollama base URL: $ollama_base_url"

  ensure_ollama_installed
  ensure_ollama_running

  if ollama show "$ollama_model" >/dev/null 2>&1; then
    log "Ollama model already downloaded: $ollama_model"
  else
    log "Pulling Ollama model: $ollama_model"
    ollama pull "$ollama_model"
  fi

  mkdir -p "$ROOT_DIR/data/input" "$ROOT_DIR/data/output" "$ROOT_DIR/reports"
  log "Ensured data/output/report directories exist"

  warn_if_yandex_fallback_not_ready "$yandex_folder_id" "$yandex_api_key"

  cat <<EOF

[setup] Done.

Next steps:
  source "$VENV_DIR/bin/activate"
  python "$ROOT_DIR/scripts/run_intent_classification.py" --config "$CONFIG_PATH"
  python "$ROOT_DIR/scripts/generate_intent_report.py" \\
    --results "$ROOT_DIR/data/output/intent_classification_results.json" \\
    --output "$ROOT_DIR/reports/intent_classification_report.md"
EOF
}

main "$@"
