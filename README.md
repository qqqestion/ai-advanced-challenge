# AI Advanced Challenge

Бенчмарк-сьют для измерения качества и скорости модели **Qwen 3.5 (9B)** до и после файн-тюна с помощью **Apple MLX**. Всё работает локально на Apple Metal (MPS), облачный GPU не нужен.

## Содержание

- [Требования](#требования)
- [Быстрый старт](#быстрый-старт)
- [Структура проекта](#структура-проекта)
- [Конфигурация](#конфигурация)
- [Скрипты](#скрипты)
- [API-ключи](#api-ключи)
- [Метрики](#метрики)
- [Отчёт сравнения](#отчёт-сравнения)
- [Формат датасета](#формат-датасета)

## Требования

- **macOS** с Apple Silicon (M1+)
- **Python 3.11+**
- **16 GB+ RAM** (для 9B модели в 4-bit; при меньшем объёме используйте `Qwen3.5-4B` или `Qwen3.5-2B`)

## Быстрый старт

```bash
# 1. Создать и активировать виртуальное окружение
python -m venv .venv
source .venv/bin/activate

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Скопировать шаблоны конфигов и заполнить значения
cp configs/benchmark.yaml.example configs/benchmark.yaml
cp configs/lora_config.yaml.example configs/lora_config.yaml
# ← впишите API-ключи в configs/benchmark.yaml (см. [API-ключи](#api-ключи))

# 4. Скачать и конвертировать модель в MLX-формат
python scripts/setup_model.py --config configs/benchmark.yaml

# 5. Подготовить датасет (положить JSONL в data/processed/benchmark.jsonl)

# 6. Прогнать бенчмарк на базовой модели
python scripts/run_benchmark.py --config configs/benchmark.yaml --tag before

# 7. Сделать LoRA-файн-тюн
python -m mlx_lm.lora --config configs/lora_config.yaml

# 8. Прогнать бенчмарк на зафайнтюненной модели
python scripts/run_benchmark.py --config configs/benchmark.yaml --tag after

# 9. Сравнить результаты и сгенерировать отчёт
python scripts/compare.py --config configs/benchmark.yaml

# Отчёт появится в reports/comparison_report.md
```

## Структура проекта

```
.
├── configs/                  # YAML-конфиги (шаблоны .example, рабочие — гитигнорятся)
│   ├── benchmark.yaml        # Параметры бенчмарка: модель, инференс, метрики, judge
│   ├── benchmark.yaml.example
│   ├── lora_config.yaml      # Гиперпараметры LoRA-файн-тюна
│   └── lora_config.yaml.example
│
├── data/
│   ├── raw/                  # Сырые данные (гитигнорится)
│   └── processed/            # JSONL для train/eval/benchmark (гитигнорится)
│
├── mlx_models/               # MLX-веса модели (гитигнорится)
├── adapters/                 # LoRA-адаптеры (гитигнорится)
│
├── src/                      # Исходный код
│   ├── benchmark.py          # Оркестратор бенчмарка
│   ├── client.py             # HTTP-клиент к MLX-серверу (OpenAI-совместимый)
│   ├── config.py             # Парсинг YAML → dataclass-конфиги
│   ├── dataset.py            # Загрузка и валидация JSONL-датасетов
│   ├── format_checker.py     # Проверка формата ответов (JSON, markdown, …)
│   ├── judge.py              # LLM-judge через Yandex Cloud Foundation Models
│   ├── metrics.py            # BLEU, ROUGE-L, latency, throughput, TTFT, память
│   ├── model_manager.py      # Скачивание и конвертация HF → MLX
│   ├── report.py             # Генерация Markdown-отчёта + matplotlib-графики
│   └── server.py             # Управление жизненным циклом mlx_lm.server
│
├── scripts/                  # CLI-точки входа
│   ├── setup_model.py        # Скачать и конвертировать модель
│   ├── run_benchmark.py      # Запустить один проход бенчмарка
│   └── compare.py            # Сравнить before/after, создать отчёт
│
├── outputs/                  # JSON-результаты бенчмарков (гитигнорится)
│   ├── before/               # benchmark_result.json от базовой модели
│   └── after/                # benchmark_result.json от зафайнтюненной
│
└── reports/                  # Итоговые отчёты и графики
    ├── comparison_report.md  # ← основной отчёт сравнения
    └── plots/                # PNG-графики (latency, throughput, quality, judge)
```

## Конфигурация

Все параметры — в YAML-файлах. В коде нет магических чисел.

### Конфиги с секретами гитигнорятся

Файлы `configs/benchmark.yaml` и `configs/lora_config.yaml` добавлены в `.gitignore` — они содержат API-ключи. Шаблоны без секретов лежат рядом с суффиксом `.example`:

```bash
cp configs/benchmark.yaml.example configs/benchmark.yaml
cp configs/lora_config.yaml.example configs/lora_config.yaml
```

### benchmark.yaml

| Секция | За что отвечает |
|--------|----------------|
| `model` | HF ID модели, путь к MLX-весам, параметры квантизации |
| `server` | Хост/порт MLX-сервера, таймауты запуска |
| `inference` | `max_tokens`, `temperature`, `top_p`, кол-во warmup-запросов |
| `dataset` | Путь к JSONL-файлу, ratio train/eval |
| `metrics` | Какие метрики считать (BLEU, ROUGE, latency, memory…) |
| `judge` | LLM-judge: провайдер, API-ключи, модель, температура |
| `format` | Ожидаемые типы формата ответов (json, markdown, …) |
| `output` | Пути к папкам с результатами и отчётом |
| `seed` | Seed для воспроизводимости |

### lora_config.yaml

Конфиг для `mlx_lm.lora`. Параметры: модель, данные, `iters`, `batch_size`, `learning_rate`, LoRA-ранг/дропаут/скейл, частота чекпойнтинга.

## Скрипты

### `scripts/setup_model.py`

Скачивает модель с HuggingFace и конвертирует в MLX-формат (с квантизацией, если указано). Если модель уже есть локально — пропускает конвертацию.

```bash
python scripts/setup_model.py --config configs/benchmark.yaml
```

### `scripts/run_benchmark.py`

Запускает один проход бенчмарка: поднимает `mlx_lm.server`, прогоняет все сэмплы из датасета, собирает метрики, сохраняет JSON.

```bash
# Базовая модель (до файн-тюна)
python scripts/run_benchmark.py --config configs/benchmark.yaml --tag before

# Зафайн-tюненная модель (после обучения)
python scripts/run_benchmark.py --config configs/benchmark.yaml --tag after

# Указать кастомный путь к адаптеру
python scripts/run_benchmark.py --config configs/benchmark.yaml --tag after --adapter-path ./adapters/my-adapter
```

**Аргументы:**

| Аргумент | Описание | По умолчанию |
|----------|----------|--------------|
| `--config` | Путь к YAML-конфигу | `configs/benchmark.yaml` |
| `--tag` | `before` или `after` | (обязательный) |
| `--adapter-path` | Путь к LoRA-адаптеру (для `--tag after`) | `adapters/qwen35-9b` |

**Результат:** `outputs/<tag>/benchmark_result.json`

### `scripts/compare.py`

Сравнивает два JSON-результата (before/after), считает метрики, запускает LLM-judge, генерирует Markdown-отчёт с графиками.

```bash
# Полный запуск (с LLM-judge)
python scripts/compare.py --config configs/benchmark.yaml

# Без LLM-judge (если нет API-ключа)
python scripts/compare.py --config configs/benchmark.yaml --skip-judge

# Кастомные пути к результатам
python scripts/compare.py \
  --config configs/benchmark.yaml \
  --before outputs/before/benchmark_result.json \
  --after outputs/after/benchmark_result.json \
  --output reports/my_report.md
```

**Аргументы:**

| Аргумент | Описание | По умолчанию |
|----------|----------|--------------|
| `--config` | Путь к YAML-конфигу | `configs/benchmark.yaml` |
| `--before` | Путь к JSON базового бенчмарка | `outputs/before/benchmark_result.json` |
| `--after` | Путь к JSON бенчмарка после файн-тюна | `outputs/after/benchmark_result.json` |
| `--output` | Путь к итоговому отчёту | `reports/comparison_report.md` |
| `--skip-judge` | Пропустить LLM-judge | `false` |

## API-ключи

Для работы проекта нужен **один** внешний API:

### Yandex Cloud Foundation Models (LLM Judge)

Используется для оценки качества ответов «слепым» сравнением: независимая LLM сравнивает ответы базовой и зафайн-tюненной модели по 5 критериям (полнота, точность, açãoбельность, контекст, дедупликация).

**Что нужно:**

1. **Folder ID** — ID каталога в Yandex Cloud
2. **API Key** — сервисный аккаунт с ролью `ai.languageModels.user`

**Где получить:**
- [Yandex Cloud Console](https://console.yandex.cloud/) → Создать каталог → IAM → Сервисные аккаунты → Создать ключ API

**Где указать:**

В `configs/benchmark.yaml`:

```yaml
judge:
  provider: "yandex_cloud"
  yandex_cloud:
    folder_id: "<YOUR_FOLDER_ID>"
    api_key: "<YOUR_API_KEY>"
    model: "deepseek-v32/latest"
```

**Можно пропустить**, если запустить сравнение с флагом `--skip-judge` — тогда отчёт будет без секции LLM Judge.

> HuggingFace-ключ **не нужен**: модель скачивается через `mlx_lm convert` без авторизации (для публичных моделей).

## Метрики

### Качество

| Метрика | Что измеряет |
|---------|-------------|
| **BLEU** (sacrebleu) | N-gram overlap с эталонными ответами |
| **ROUGE-L** | F1 по наибольшей общей подпоследовательности |
| **Exact Match** | Доля точных совпадений с ожидаемым ответом |
| **LLM Judge** | Слепое сравнение before/after независимой LLM (1–10 баллов) |

### Скорость

| Метрика | Что измеряет |
|---------|-------------|
| **Latency** (avg, p50, p95, p99) | Время на генерацию ответа, мс |
| **Throughput** | Токенов в секунду |
| **TTFT** (Time-to-First-Token) | Задержка до первого токена, мс |

### Ресурсы

| Метрика | Что измеряет |
|---------|-------------|
| **MPS Memory** | Пиковое потребление Metal-памяти |
| **RAM** | RSS процесса (psutil) |

## Отчёт сравнения

Итоговый отчёт генерируется скриптом `scripts/compare.py` и лежит в:

```
reports/comparison_report.md
```

Рядом с ним создаются графики в `reports/plots/`:

- `latency.png` — сравнение latency (avg, p50, p95, p99)
- `throughput.png` — сравнение throughput
- `ttft.png` — сравнение time-to-first-token
- `quality.png` — сравнение BLEU / ROUGE-L
- `format.png` — compliance формата ответов
- `judge.png` — результаты LLM-judge

Отчёт содержит 6 секций:
1. **Summary** — сводная таблица всех метрик с дельтой
2. **Speed Comparison** — графики скорости
3. **Quality Metrics** — BLEU, ROUGE-L, Exact Match
4. **Format Compliance** — доля ответов в ожидаемом формате
5. **LLM Judge Results** — who wins + средние баллы
6. **Per-Sample Detail** — детальная таблица по каждому сэмплу

## Формат датасета

Датасет — JSONL-файл с chat-style сообщениями:

```jsonl
{"messages": [{"role": "user", "content": "Извлеки задачи из текста: …"}, {"role": "assistant", "content": "1. Отправить отчёт Саре\n2. …"}], "expected_answer": "Отправить отчёт Саре, …", "expected_format": "list"}
```

Обязательные поля: `messages`. Опциональные: `expected_answer` (для BLEU/ROUGE), `expected_format` (для format compliance).

Положить в `data/processed/benchmark.jsonl` (путь configurable в `benchmark.yaml`).
