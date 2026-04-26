# AGENTS.md — AI Advanced Challenge

## Project Overview

PII (Personally Identifiable Information) redaction system using a local Qwen 3.5 model via Apple MLX.

The system receives documents containing personal data (passports, phone numbers, names, bank card numbers) and replaces all PII with `[####]`.

Runs locally on Apple Metal (MPS). No cloud required.

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| Model | Qwen 3.5 (9B) via Apple MLX (4-bit quantized) |
| Inference | MLX native Metal backend |
| Visualization | matplotlib |

## Model Details

- **MLX pre-converted**: `mlx-community/Qwen3.5-9B-MLX-4bit` (4-bit, ~5.6 GB)
- Located at `mlx_models/Qwen3.5-9B-4bit/`

## Project Structure

```
.
├── AGENTS.md                  # This file
├── requirements.txt           # Python dependencies
├── .gitignore
│
├── configs/
│   └── config.yaml            # Model, data, prompt, redaction parameters
│
├── data/
│   ├── input/                 # Input JSONL files with documents
│   │   └── sample.jsonl       # Sample dataset
│   └── raw/                   # Raw data (gitignored)
│
├── mlx_models/                # MLX-format model weights (gitignored)
│   └── Qwen3.5-9B-4bit/
│
├── src/                       # Source code
│   ├── __init__.py
│   ├── config.py              # YAML config parsing → dataclasses
│   ├── dataset.py             # JSONL dataset loader with validation
│   ├── model.py               # MLX model loading + generation wrapper
│   ├── parser.py              # Parse model structured output
│   ├── pii_redactor.py        # Pipeline orchestrator
│   ├── report.py              # Markdown report generation
│   └── validator.py           # Self-check and ground-truth validation
│
├── scripts/                   # CLI entry points
│   ├── run_redaction.py       # Run PII redaction on dataset
│   └── generate_report.py     # Generate report from results
│
├── data/output/               # Redaction results JSON (gitignored)
└── reports/                   # Generated markdown reports (gitignored)
```

## How to Run

```bash
source .venv/bin/activate
pip install -r requirements.txt

# Run PII redaction on dataset
python scripts/run_redaction.py --config configs/config.yaml

# Generate report from results
python scripts/generate_report.py --config configs/config.yaml
```

## Input Format

JSONL with one document per line:

```jsonl
{"id": "doc_001", "text": "Паспорт 4510 123456...", "expected_replacements": 2, "pii_types": ["passport"]}
```

Required fields: `id` (str), `text` (str).
Optional fields: `expected_replacements` (int), `expected_redacted_text` (str), `pii_types` (list[str]).

## Model Output Format

```
## Число замен
3
## Текст
Мой паспорт [####], телефон [####], карта [####]
## Уверенность
HIGH
```

## Self-Checks

1. **Count consistency**: model reports `## Число замен` and must match actual `[####]` count in `## Текст`
2. **Confidence level**: model self-assesses as HIGH / MEDIUM / LOW

## Report Metrics

| Metric | Description |
|--------|-------------|
| Self-check pass rate | Fraction where claimed count == actual [####] count |
| Replacement count mismatch | Model count vs ground truth expected count |
| Missed PII count | Documents where model failed to redact known PII |
| Non-HIGH confidence | Documents with MEDIUM or LOW confidence |
| Average latency | Mean time per generation |
| TTFT | Time to first token |

## Conventions

### Code Style
- **Type hints everywhere.** All function signatures must have full type annotations.
- **Google-style docstrings** for all public functions/classes.
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes.
- **No bare `except:`**, no `# type: ignore`.
- **Line length**: 120 chars max.
- Use `pathlib.Path` for all file paths.

### Error Handling
- Handle Metal unavailability gracefully — log warning, fall back to CPU.
- Never silently swallow exceptions. Log with context.
- Validate dataset format — raise `ValueError` with clear message.
- `mx.eval()` before measuring timing or memory.

### Configuration
- All tunable parameters in `configs/config.yaml`.
- No magic numbers in code.

## Key Constraints

1. **MLX-native.** Use `mlx_lm` and `mlx` APIs directly. No PyTorch.
2. **Reproducibility.** Set `mx.random.seed()` and `numpy.random.seed` everywhere.
3. **No large files in git.** Model weights, output files are gitignored.
4. **Structured output.** Results in JSON (machine-readable) + Markdown (human-readable).
5. **MLX is lazy.** Always call `mx.eval()` before measuring timing or memory.
