# P4 F1 analysis (hosted models)

Questions: 144; harness re-grade disagreements: 0

## Correct, tokens, cost and latency by model, design and N

| model             | design   |   N |   correct |   n |   grounded |   in_tok |   out_tok |   usd |   latency |
|:------------------|:---------|----:|----------:|----:|-----------:|---------:|----------:|------:|----------:|
| claude-sonnet-5-5 | A1M2     |  64 |        12 |  12 |          1 |  19200   |    1793.5 | 0.66  |    13.19  |
| claude-sonnet-5-5 | A1M2     | 128 |        10 |  12 |          1 |  33446   |    3268.5 | 1.05  |    20.47  |
| claude-sonnet-5-5 | A1M2D    |  64 |        12 |  12 |          1 |   6520.5 |     341.5 | 0.226 |     5.12  |
| claude-sonnet-5-5 | A1M2D    | 128 |        12 |  12 |          1 |   8638   |     417   | 0.329 |     4.32  |
| claude-sonnet-5-5 | A3M2     |  64 |        12 |  12 |          1 |  30159   |    3998.5 | 1.106 |    32.405 |
| claude-sonnet-5-5 | A3M2     | 128 |        10 |  12 |          1 |  49496   |    6230.5 | 1.798 |    45.15  |
| gemini-3.1-pro    | A1M2     |  64 |        12 |  12 |          1 |  17200   |     256   | 0.522 |    51.805 |
| gemini-3.1-pro    | A1M2     | 128 |        11 |  12 |          1 |  30885   |     502.5 | 1.105 |    83.34  |
| gemini-3.1-pro    | A1M2D    |  64 |        12 |  12 |          1 |   4339.5 |      98   | 0.139 |    10.29  |
| gemini-3.1-pro    | A1M2D    | 128 |        12 |  12 |          1 |   6273   |      99   | 0.199 |     8.24  |
| gemini-3.1-pro    | A3M2     |  64 |        12 |  12 |          1 |  39091.5 |    5204.5 | 1.717 |   147.37  |
| gemini-3.1-pro    | A3M2     | 128 |        10 |  12 |          1 |  70969   |    7991.5 | 2.774 |   219.585 |

Total cost at list price: $11.62

## Answer classes

|                                |   aggregation |   correct |
|:-------------------------------|--------------:|----------:|
| ('claude-sonnet-5-5', 'A1M2')  |             2 |        22 |
| ('claude-sonnet-5-5', 'A1M2D') |             0 |        24 |
| ('claude-sonnet-5-5', 'A3M2')  |             2 |        22 |
| ('gemini-3.1-pro', 'A1M2')     |             1 |        23 |
| ('gemini-3.1-pro', 'A1M2D')    |             0 |        24 |
| ('gemini-3.1-pro', 'A3M2')     |             2 |        22 |

## H11: local models on the same cells (reference)

| model                | design   |   N |   correct |   n |
|:---------------------|:---------|----:|----------:|----:|
| gpt-oss-120b@long    | A1M2     |  64 |         8 |  12 |
| gpt-oss-120b@long    | A1M2     | 128 |         2 |  12 |
| gpt-oss-120b@long    | A1M2D    |  64 |        11 |  12 |
| gpt-oss-120b@long    | A1M2D    | 128 |        11 |  12 |
| gpt-oss-120b@long    | A3M2     |  64 |         5 |  12 |
| qwen3.5-35b-a3b@long | A1M2     |  64 |        12 |  12 |
| qwen3.5-35b-a3b@long | A1M2     | 128 |         6 |  12 |
| qwen3.5-35b-a3b@long | A1M2D    |  64 |        11 |  12 |
| qwen3.5-35b-a3b@long | A1M2D    | 128 |        11 |  12 |
| qwen3.5-35b-a3b@long | A3M2     |  64 |         9 |  12 |
| qwen3.5-4b@long      | A1M2     |  64 |         6 |  12 |
| qwen3.5-4b@long      | A1M2     | 128 |         0 |  12 |
| qwen3.5-4b@long      | A1M2D    |  64 |        12 |  12 |
| qwen3.5-4b@long      | A1M2D    | 128 |         9 |  12 |
| qwen3.5-4b@long      | A3M2     |  64 |         6 |  12 |

## Pre-registered tests (F1, hosted models)

- H12: A1M2D 24/24 vs A1M2 21/24 at 128 welds; one-sided Fisher p = 0.1170
- H13: A3M2 44/48 vs A1M2 45/48; difference -0.021 (95% CI -0.140 to +0.096); input-token ratio 1.75; dollar ratio 2.22
