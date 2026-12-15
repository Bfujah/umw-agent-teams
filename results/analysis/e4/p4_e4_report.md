# P4 E4 analysis (team split by batch)

E4 questions: 72; harness re-grade disagreements: 0

## Correct by model, design and N

| model                | design   |   N |   correct |   n |   grounded |   tokens |   latency |
|:---------------------|:---------|----:|----------:|----:|-----------:|---------:|----------:|
| gpt-oss-120b@long    | A1M2     |  64 |         8 |  12 |   1        |  19728   |   518.33  |
| gpt-oss-120b@long    | A1M2     | 128 |         2 |  12 |   1        |  32132   |   585.545 |
| gpt-oss-120b@long    | A1M2D    |  64 |        11 |  12 |   1        |   6755.5 |    53.64  |
| gpt-oss-120b@long    | A1M2D    | 128 |        11 |  12 |   1        |  12021.5 |    53.965 |
| gpt-oss-120b@long    | A3BM2R   |  64 |        11 |  12 |   0.333333 |  59783   |   575.57  |
| gpt-oss-120b@long    | A3BM2R   | 128 |         4 |  12 |   0.416667 |  90849   |  1058.91  |
| gpt-oss-120b@long    | A3LM2R   |  64 |        12 |  12 |   0.666667 |  55143   |   482.82  |
| gpt-oss-120b@long    | A3LM2R   | 128 |        10 |  12 |   0.75     |  75536.5 |   853.295 |
| qwen3.5-35b-a3b@long | A1M2     |  64 |        12 |  12 |   0.916667 |  27363.5 |   163.735 |
| qwen3.5-35b-a3b@long | A1M2     | 128 |         6 |  12 |   0.833333 |  70431.5 |   145.095 |
| qwen3.5-35b-a3b@long | A1M2D    |  64 |        11 |  12 |   0.916667 |  16439.5 |    56.16  |
| qwen3.5-35b-a3b@long | A1M2D    | 128 |        11 |  12 |   0.833333 |  29240.5 |    53.415 |
| qwen3.5-35b-a3b@long | A3BM2R   |  64 |        11 |  12 |   0.833333 |  70462.5 |   258.54  |
| qwen3.5-35b-a3b@long | A3BM2R   | 128 |        12 |  12 |   0.916667 | 104220   |   338.18  |
| qwen3.5-35b-a3b@long | A3LM2R   |  64 |        12 |  12 |   1        |  61051   |   159.13  |
| qwen3.5-35b-a3b@long | A3LM2R   | 128 |        12 |  12 |   1        | 117324   |   279.035 |
| qwen3.5-4b@long      | A1M2     |  64 |         6 |  12 |   0.75     |  99690   |   142.755 |
| qwen3.5-4b@long      | A1M2     | 128 |         0 |  12 |   0.833333 | 171052   |   200.275 |
| qwen3.5-4b@long      | A1M2D    |  64 |        12 |  12 |   0.916667 |  30318.5 |    54.46  |
| qwen3.5-4b@long      | A1M2D    | 128 |         9 |  12 |   1        |  80410   |    57.51  |
| qwen3.5-4b@long      | A3BM2R   |  64 |        10 |  12 |   0.75     | 247560   |   292.595 |
| qwen3.5-4b@long      | A3BM2R   | 128 |         7 |  12 |   0.666667 | 330298   |   491.975 |
| qwen3.5-4b@long      | A3LM2R   |  64 |        10 |  12 |   1        | 179814   |   241.24  |
| qwen3.5-4b@long      | A3LM2R   | 128 |         7 |  12 |   1        | 285763   |   333.32  |

## Correct by task and design

| design   |   P4-counts |   P4-maintenance |   P4-plan |   P4-root-cause |
|:---------|------------:|-----------------:|----------:|----------------:|
| A1M2     |        0.39 |             0.72 |      0.17 |            0.61 |
| A1M2D    |        1    |             0.94 |      0.83 |            0.83 |
| A3BM2R   |        0.67 |             0.83 |      0.61 |            0.94 |
| A3LM2R   |        0.94 |             0.89 |      0.72 |            0.94 |

## Where the E4 errors arise

|                 |   batch agent error |   correct |   correct, ungrounded |   infrastructure |
|:----------------|--------------------:|----------:|----------------------:|-----------------:|
| ('A3BM2R', 64)  |                   4 |        21 |                    11 |                0 |
| ('A3BM2R', 128) |                  12 |        18 |                     5 |                1 |

## Cost (median per question)

| design   |   N |   input_tokens |   coordinator |   batch_agents |   latency_s |
|:---------|----:|---------------:|--------------:|---------------:|------------:|
| A3BM2R   |  64 |          81924 |       18068.5 |        60016.5 |     348.57  |
| A3BM2R   | 128 |         120286 |       25045.5 |        97784   |     491.975 |

## Pre-registered tests (E4)

- H18 (split by batch vs split by line, 64 and 128 welds): A3BM2R 55/72 vs A3LM2R 63/72; difference -0.111 (95% Newcombe CI -0.235 to +0.016)
  two-sided Fisher: A3BM2R 55/72 vs A3LM2R 63/72; two-sided Fisher p = 0.1283
  - gpt-oss-120b@long: A3BM2R 15/24 vs A3LM2R 22/24
  - qwen3.5-35b-a3b@long: A3BM2R 23/24 vs A3LM2R 24/24
  - qwen3.5-4b@long: A3BM2R 17/24 vs A3LM2R 17/24
- H19 (split by batch vs one agent): A3BM2R 55/72 vs A1M2 34/72; one-sided Fisher p = 0.0003
- H20 (secondary: H18 without the maintenance question): A3BM2R 40/54 vs A3LM2R 47/54; difference -0.130 (95% Newcombe CI -0.275 to +0.021)
- Descriptive: split by batch vs code decides: A3BM2R 55/72 vs A1M2D 65/72; difference -0.139 (95% Newcombe CI -0.259 to -0.016)
