# AGENTS.md — AI Advanced Challenge

## Project Overview

Benchmarking suite for measuring Qwen 3.5 model quality and performance **before and after fine-tuning** with Apple MLX.

The project runs locally on **Apple Metal (MPS)**. No cloud GPU required.

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.11+ |
| Model | Qwen 3.5 (9B) via Apple MLX |
| Fine-tuning | mlx-lm (LoRA / QLoRA) |
| Inference | MLX native Metal backend |
| Metrics | evaluate, sacrebleu, rouge_score, nltk |
| Visualization | matplotlib |
| Hardware | Apple Metal Performance Shaders (MPS) |

## Model Details

- **Base model**: `Qwen/Qwen3.5-9B-Base` (for fine-tuning)
- **Chat model**: `Qwen/Qwen3.5-9B` (for inference comparison)
- **MLX pre-converted**: `mlx-community/Qwen3.5-9B-MLX-4bit` (4-bit, ~5.6 GB)
- **Full precision**: `mlx-community/Qwen3.5-9B-bf16`
- **Smaller alternatives** (if RAM < 16 GB): `Qwen3.5-4B`, `Qwen3.5-2B`

## Project Structure

```
.
├── AGENTS.md                  # This file — project context for AI agents
├── requirements.txt           # Python dependencies
├── .gitignore
│
├── configs/                   # Configuration files
│   ├── benchmark.yaml         # Benchmark parameters (model, metrics, dataset paths)
│   └── lora_config.yaml       # MLX LoRA fine-tuning hyperparameters
│
├── data/                      # Datasets
│   ├── raw/                   # Raw custom dataset (gitignored)
│   └── processed/             # Preprocessed JSONL for train/eval (gitignored)
│
├── mlx_models/                # MLX-format model weights (gitignored)
│   └── Qwen3.5-9B-4bit/      # Converted model for fine-tuning
│
├── adapters/                  # LoRA adapter checkpoints (gitignored)
│   └── qwen35-9b/
│
├── src/                       # Source code
│   ├── __init__.py
│   ├── benchmark.py           # Run benchmarks: inference + collect metrics
│   ├── metrics.py             # Metric computation (BLEU, ROUGE, accuracy, latency, resources)
│   ├── finetune.py            # MLX LoRA fine-tuning pipeline
│   ├── dataset.py             # Dataset loading, preprocessing, splitting
│   ├── inference.py           # Model loading + generation wrapper (MLX-native)
│   ├── convert.py             # MLX conversion + GGUF export utilities
│   └── report.py              # Generate Markdown report + matplotlib plots
│
├── scripts/                   # CLI entry points
│   ├── convert_model.py       # Convert HuggingFace model to MLX format
│   ├── run_benchmark.py       # Run a single benchmark pass
│   ├── run_finetune.py        # Run fine-tuning with mlx_lm.lora
│   ├── fuse_and_export.py     # Fuse adapters + export to GGUF for Ollama
│   └── compare.py             # Compare before/after results, produce report
│
├── outputs/                   # Benchmark results (gitignored)
│   ├── before/                # Metrics from base model
│   └── after/                 # Metrics from fine-tuned model
│
└── reports/                   # Generated Markdown reports + plots
    └── comparison_report.md
```

## How to Run

```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Step 1: Convert HuggingFace model to MLX format (4-bit quantized)
python scripts/convert_model.py \
  --hf-path "Qwen/Qwen3.5-9B-Base" \
  --mlx-path "./mlx_models/Qwen3.5-9B-4bit" \
  --quantize --q-bits 4 --q-group-size 64

# Step 2: Preprocess dataset
python scripts/run_benchmark.py --config configs/benchmark.yaml --mode preprocess

# Step 3: Benchmark base model (before fine-tuning)
python scripts/run_benchmark.py --config configs/benchmark.yaml --mode benchmark --tag before

# Step 4: Fine-tune with MLX LoRA
python scripts/run_finetune.py --config configs/lora_config.yaml

# Step 5: Benchmark fine-tuned model (after)
python scripts/run_benchmark.py --config configs/benchmark.yaml --mode benchmark --tag after

# Step 6: Compare results and generate report
python scripts/compare.py --before outputs/before/ --after outputs/after/ --output reports/comparison_report.md

# Step 7 (optional): Fuse adapters and export to GGUF for Ollama
python scripts/fuse_and_export.py \
  --model "./mlx_models/Qwen3.5-9B-4bit" \
  --adapter-path "./adapters/qwen35-9b" \
  --output-gguf "qwen35-9b-finetuned.gguf"
```

## Fine-Tuning Configuration

### lora_config.yaml reference

```yaml
# Model and data
model: "./mlx_models/Qwen3.5-9B-4bit"
data: "./data/processed"
train: true

# Training hyperparameters
iters: 1000
batch_size: 2
learning_rate: 1.0e-5
max_seq_length: 2048

# LoRA parameters
lora_parameters:
  rank: 8
  dropout: 0.0
  scale: 20.0
# IMPORTANT: default LoRA targets only q_proj, v_proj (~0.28% params)
# For better results, specify all linear layers in the config
num_layers: 16

# Checkpointing
grad_checkpoint: false
save_every: 100
steps_per_report: 10
steps_per_eval: 100
val_batches: 25

# Output
adapter_path: "./adapters/qwen35-9b"
```

## Metrics Collected

### Quality Metrics
- **BLEU** (sacrebleu) — n-gram overlap with reference answers
- **ROUGE-L** (rouge_score) — longest common subsequence F1
- **Accuracy** — exact match / contains-answer for structured tasks

### Performance Metrics
- **Latency** — time per generated token (ms/token)
- **Throughput** — tokens per second
- **Time-to-first-token** — ms until first token appears

### Resource Metrics
- **MPS Memory** — peak memory during inference (via `mx.eval` + Metal instruments)
- **RAM** — process RSS (psutil)
- **CPU %** — average CPU utilization during inference

## Conventions

### Code Style
- **Type hints everywhere.** All function signatures must have full type annotations.
- **Docstrings** — Google style for all public functions/classes.
- **Naming** — `snake_case` for functions/variables, `PascalCase` for classes.
- **No `as any` equivalents** — no bare `except:`, no `# type: ignore`, no `Optional[X] = None` without explicit check.
- **Line length** — 120 chars max.
- Use `pathlib.Path` for all file paths, not raw strings.

### Error Handling
- All model loading must handle Metal unavailability gracefully — log a warning and fall back to CPU.
- Never silently swallow exceptions. Log them with context.
- Validate dataset format before processing — raise `ValueError` with clear message on malformed input.
- MLX operations are lazy by default (`mx.eval()` required to materialize) — always call `mx.eval()` before measuring memory or timing.

### Testing
- Tests go in `tests/` (mirror `src/` structure).
- Use `pytest` with fixtures for model loading.
- Mock model inference in tests — never load real weights in CI.

### Configuration
- All tunable parameters in YAML configs under `configs/`.
- No magic numbers in code. If a threshold or hyperparameter exists, it belongs in config.
- Config schema should be documented as comments in the YAML file.

## Key Constraints

1. **MLX-native by default.** Use `mlx_lm` and `mlx` APIs directly. PyTorch is only allowed for metric computation (sacrebleu, rouge_score) — never for model loading or inference.
2. **Reproducibility.** Set `mx.random.seed()` and `numpy.random.seed` everywhere. Log seeds in output metadata.
3. **No large files in git.** Model weights, raw datasets, adapter checkpoints, and output files are gitignored. Document how to obtain them.
4. **Memory-efficient.** Use quantized models (4-bit) for fine-tuning. Use `--grad-checkpoint` for long sequences. QLoRA is automatic on quantized MLX models.
5. **Structured output.** All benchmark results must be machine-readable (JSON) alongside human-readable (Markdown).
6. **GGUF export is optional.** `mlx_lm.fuse --export-gguf` does NOT support Qwen architecture. Use `llama.cpp/convert_hf_to_gguf.py` on the fused de-quantized model instead.

## Dataset Format

Training data must be JSONL with chat-style messages:

```jsonl
{"messages": [{"role": "user", "content": "Your prompt here"}, {"role": "assistant", "content": "Expected response"}]}
{"messages": [{"role": "user", "content": "Another prompt"}, {"role": "assistant", "content": "Another response"}]}
```

- Split into `train.jsonl` and `valid.jsonl` (80/20 recommended).
- Use `--mask-prompt` flag during fine-tuning to ignore prompt tokens in loss calculation.

## Dependencies (requirements.txt)

```
mlx>=0.21.0
mlx-lm[train]>=0.21.0
numpy>=1.26.0
evaluate>=0.4.1
sacrebleu>=2.4.0
rouge_score>=0.1.2
nltk>=3.8.0
psutil>=5.9.0
matplotlib>=3.8.0
pyyaml>=6.0
tqdm>=4.66.0
```

## Agent Instructions

When working in this project:

1. **Read configs first.** Check `configs/` for model path, LoRA hyperparameters, and dataset paths before modifying code.
2. **Respect the benchmark pipeline.** Convert → Preprocess → Benchmark (before) → Finetune → Benchmark (after) → Compare. Don't skip steps.
3. **MLX is lazy.** Always call `mx.eval()` before measuring timing or memory. MLX operations return arrays immediately but compute lazily.
4. **Don't modify outputs.** Never edit files in `outputs/` or `reports/` directly — regenerate them via scripts.
5. **Keep metrics honest.** No cherry-picking, no post-hoc threshold adjustment. Report all metrics, even unfavorable ones.
6. **Document deviations.** If a benchmark run had issues (OOM, partial results), note it in the output metadata.
7. **Qwen LoRA defaults are minimal.** Default LoRA targets only `q_proj` and `v_proj` (~0.28% of parameters). For meaningful fine-tuning, configure all linear layers explicitly.
8. **GGUF export requires llama.cpp.** Do NOT use `mlx_lm.fuse --export-gguf` for Qwen — it will fail. Use `llama.cpp/convert_hf_to_gguf.py` on the de-quantized fused model.
