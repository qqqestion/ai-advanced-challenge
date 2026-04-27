# Отчет по intent routing

**Дата:** 2026-04-27 13:32:25
**Конфиг:** configs/config.yaml
**Входной датасет:** data/input/samples.jsonl
**Общее время:** 612.4 с

## Конфигурация пайплайна

| Этап | Модель |
|------|--------|
| stage1_embedding_router | http://localhost:11434/nomic-embed-text |
| stage2_llm_fallback | gpt://b1gjpopdobavjj8jmls6/deepseek-v32/latest |
| stage3_human_fallback | rule://fallback/HUMAN |

## Сводка

- **Всего запросов:** 48
- **Accuracy по размеченным примерам:** 39 из 48 (81.2%)
- **Среднее максимальное similarity stage 1:** 0.809
- **Среднее similarity для срабатываний stage 1:** 0.885
- **Среднее similarity для fallback-кейсов:** 0.733

## Правильные ответы по этапам

| Этап | Правильных ответов | Всего размеченных кейсов этапа | Accuracy |
|------|--------------------|-------------------------------|----------|
| stage1_embedding_router | 21 | 48 | 43.8% |
| stage2_llm_fallback | 22 | 24 | 91.7% |

Для `stage2_llm_fallback` учитываются только те запросы, где действительно вызывался fallback LLM.

## Маршрутизация по этапам

| Route | Кол-во | Доля |
|-------|--------|------|
| embedding | 24 | 50.0% |
| llm | 21 | 43.8% |
| human_fallback | 3 | 6.2% |

## Распределение итоговых intent

| Intent | Кол-во | Доля |
|--------|--------|------|
| COMPLEX_ISSUE | 5 | 10.4% |
| HUMAN | 13 | 27.1% |
| ORDER_STATUS | 12 | 25.0% |
| REFUND | 11 | 22.9% |
| SPAM | 7 | 14.6% |

## Confidence fallback LLM

| Confidence | Кол-во | Доля среди fallback |
|------------|--------|---------------------|
| HIGH | 21 | 87.5% |
| MEDIUM | 3 | 12.5% |
| LOW | 0 | 0.0% |

## Производительность

| Метрика | Значение |
|---------|----------|
| Средняя задержка | 12758 мс |
| P50 latency | 6578 мс |
| P95 latency | 37131 мс |
| Средний TTFT | 42 мс |
| Среднее кол-во токенов | 411.3 |

## Производительность по этапам

| Этап | Модель | Средняя задержка (мс) | Средний TTFT (мс) | Среднее кол-во токенов |
|------|--------|-----------------------|-------------------|------------------------|
| stage1_embedding_router | http://localhost:11434/nomic-embed-text | 42 | 42 | 0.0 |
| stage2_llm_fallback | gpt://b1gjpopdobavjj8jmls6/deepseek-v32/latest | 25433 | 25433 | 822.6 |
| stage3_human_fallback | rule://fallback/HUMAN | 0 | 0 | 0.0 |

## Ошибки на размеченных данных

| ID | Ожидался | Предсказан | Route | Similarity |
|----|----------|------------|-------|------------|
| query_010 | COMPLEX_ISSUE | REFUND | embedding | 0.825 |
| query_012 | COMPLEX_ISSUE | ORDER_STATUS | embedding | 0.906 |
| query_014 | SPAM | ORDER_STATUS | embedding | 0.833 |
| query_019 | COMPLEX_ISSUE | REFUND | embedding | 0.825 |
| query_024 | COMPLEX_ISSUE | ORDER_STATUS | embedding | 0.837 |
| query_029 | SPAM | HUMAN | human_fallback | 0.685 |
| query_035 | ORDER_STATUS | HUMAN | human_fallback | 0.780 |
| query_036 | ORDER_STATUS | HUMAN | human_fallback | 0.792 |
| query_039 | REFUND | ORDER_STATUS | embedding | 0.821 |

## Детали по запросам

| ID | Ожидался | Предсказан | Route | Similarity | LLM conf | Latency (мс) |
|----|----------|------------|-------|------------|----------|--------------|
| query_001 | ORDER_STATUS | ORDER_STATUS | embedding | 0.856 | — | 19 |
| query_002 | ORDER_STATUS | ORDER_STATUS | embedding | 0.961 | — | 20 |
| query_003 | ORDER_STATUS | ORDER_STATUS | embedding | 0.902 | — | 19 |
| query_004 | REFUND | REFUND | embedding | 0.924 | — | 18 |
| query_005 | REFUND | REFUND | embedding | 0.880 | — | 18 |
| query_006 | REFUND | REFUND | embedding | 0.898 | — | 18 |
| query_007 | HUMAN | HUMAN | embedding | 0.937 | — | 18 |
| query_008 | HUMAN | HUMAN | embedding | 1.000 | — | 17 |
| query_009 | HUMAN | HUMAN | embedding | 0.874 | — | 20 |
| query_010 | COMPLEX_ISSUE | REFUND | embedding | 0.825 | — | 22 |
| query_011 | COMPLEX_ISSUE | COMPLEX_ISSUE | llm | 0.809 | HIGH | 47643 |
| query_012 | COMPLEX_ISSUE | ORDER_STATUS | embedding | 0.906 | — | 65 |
| query_013 | SPAM | SPAM | llm | 0.704 | HIGH | 17205 |
| query_014 | SPAM | ORDER_STATUS | embedding | 0.833 | — | 52 |
| query_015 | SPAM | SPAM | llm | 0.432 | HIGH | 19864 |
| query_016 | ORDER_STATUS | ORDER_STATUS | embedding | 0.827 | — | 54 |
| query_017 | REFUND | REFUND | embedding | 0.883 | — | 29 |
| query_018 | HUMAN | HUMAN | embedding | 0.945 | — | 22 |
| query_019 | COMPLEX_ISSUE | REFUND | embedding | 0.825 | — | 27 |
| query_020 | COMPLEX_ISSUE | COMPLEX_ISSUE | llm | 0.764 | HIGH | 22033 |
| query_021 | COMPLEX_ISSUE | COMPLEX_ISSUE | llm | 0.755 | HIGH | 34319 |
| query_022 | COMPLEX_ISSUE | COMPLEX_ISSUE | llm | 0.773 | HIGH | 38645 |
| query_023 | COMPLEX_ISSUE | COMPLEX_ISSUE | llm | 0.780 | HIGH | 19193 |
| query_024 | COMPLEX_ISSUE | ORDER_STATUS | embedding | 0.837 | — | 60 |
| query_025 | SPAM | SPAM | llm | 0.791 | HIGH | 17628 |
| query_026 | SPAM | SPAM | llm | 0.687 | HIGH | 17915 |
| query_027 | SPAM | SPAM | llm | 0.789 | HIGH | 27562 |
| query_028 | SPAM | SPAM | llm | 0.691 | HIGH | 14730 |
| query_029 | SPAM | HUMAN | human_fallback | 0.685 | MEDIUM | 31872 |
| query_030 | SPAM | SPAM | llm | 0.439 | HIGH | 13091 |
| query_031 | ORDER_STATUS | ORDER_STATUS | embedding | 0.856 | — | 63 |
| query_032 | ORDER_STATUS | ORDER_STATUS | llm | 0.816 | HIGH | 27525 |
| query_033 | ORDER_STATUS | ORDER_STATUS | llm | 0.744 | HIGH | 18990 |
| query_034 | ORDER_STATUS | ORDER_STATUS | llm | 0.819 | HIGH | 21934 |
| query_035 | ORDER_STATUS | HUMAN | human_fallback | 0.780 | MEDIUM | 30411 |
| query_036 | ORDER_STATUS | HUMAN | human_fallback | 0.792 | MEDIUM | 28138 |
| query_037 | REFUND | REFUND | embedding | 0.912 | — | 56 |
| query_038 | REFUND | REFUND | embedding | 0.895 | — | 23 |
| query_039 | REFUND | ORDER_STATUS | embedding | 0.821 | — | 29 |
| query_040 | REFUND | REFUND | llm | 0.790 | HIGH | 28396 |
| query_041 | REFUND | REFUND | llm | 0.766 | HIGH | 25024 |
| query_042 | REFUND | REFUND | llm | 0.645 | HIGH | 21436 |
| query_043 | HUMAN | HUMAN | embedding | 0.937 | — | 55 |
| query_044 | HUMAN | HUMAN | embedding | 0.875 | — | 21 |
| query_045 | HUMAN | HUMAN | llm | 0.791 | HIGH | 23397 |
| query_046 | HUMAN | HUMAN | llm | 0.773 | HIGH | 25808 |
| query_047 | HUMAN | HUMAN | llm | 0.784 | HIGH | 38838 |
| query_048 | HUMAN | HUMAN | embedding | 0.838 | — | 45 |
