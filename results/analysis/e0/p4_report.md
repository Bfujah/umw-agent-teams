# P4 analysis

Questions: 648 (runs: 162); harness re-grade disagreements: 0

## Correct by model, cell and N

| model                | cell   |   N |   correct |   n |   grounded |    tokens |   latency |
|:---------------------|:-------|----:|----------:|----:|-----------:|----------:|----------:|
| gpt-oss-120b@long    | A1M1   |  16 |        11 |  12 |      0.25  |  12089.8  |   144.41  |
| gpt-oss-120b@long    | A1M1   |  32 |         9 |  12 |      0.5   |  20509.3  |   248.917 |
| gpt-oss-120b@long    | A1M1   |  64 |         7 |  12 |      0.417 |  34763.2  |   511.39  |
| gpt-oss-120b@long    | A1M2   |  16 |        11 |  12 |      0.75  |  14372.2  |   140.249 |
| gpt-oss-120b@long    | A1M2   |  32 |        11 |  12 |      0.833 |  14026.2  |   237.505 |
| gpt-oss-120b@long    | A1M2   |  64 |         8 |  12 |      1     |  33858.3  |   489.894 |
| gpt-oss-120b@long    | A1M2C  |  16 |        11 |  12 |      0.833 |  14197.5  |   144.553 |
| gpt-oss-120b@long    | A1M2C  |  32 |        12 |  12 |      0.667 |  20000.2  |   310.963 |
| gpt-oss-120b@long    | A1M2C  |  64 |         7 |  12 |      0.75  |  46383.1  |   779.247 |
| gpt-oss-120b@long    | A3M1   |  16 |        10 |  12 |      0.167 |  18733.8  |   341.618 |
| gpt-oss-120b@long    | A3M1   |  32 |         9 |  12 |      0.083 |  31767.7  |   643.94  |
| gpt-oss-120b@long    | A3M1   |  64 |         6 |  12 |      0.167 |  55614.4  |  1176.87  |
| gpt-oss-120b@long    | A3M2   |  16 |        11 |  12 |      0.833 |  14102.5  |   232.764 |
| gpt-oss-120b@long    | A3M2   |  32 |        11 |  12 |      0.5   |  21429.8  |   346.648 |
| gpt-oss-120b@long    | A3M2   |  64 |         5 |  12 |      0.75  |  39755.1  |   774.32  |
| gpt-oss-120b@long    | A3M2C  |  16 |        10 |  12 |      0.667 |  13527    |   210.276 |
| gpt-oss-120b@long    | A3M2C  |  32 |        12 |  12 |      0.5   |  27008.9  |   423.503 |
| gpt-oss-120b@long    | A3M2C  |  64 |         6 |  12 |      0.667 |  43068.5  |   576.833 |
| qwen3.5-35b-a3b@long | A1M1   |  16 |        12 |  12 |      0.833 |   8374.08 |    43.365 |
| qwen3.5-35b-a3b@long | A1M1   |  32 |        12 |  12 |      0.917 |  19281.6  |    83.078 |
| qwen3.5-35b-a3b@long | A1M1   |  64 |        10 |  12 |      0.667 |  29182    |   135.167 |
| qwen3.5-35b-a3b@long | A1M2   |  16 |        12 |  12 |      1     |  11982.5  |    50.982 |
| qwen3.5-35b-a3b@long | A1M2   |  32 |        12 |  12 |      1     |  16941.7  |    83.048 |
| qwen3.5-35b-a3b@long | A1M2   |  64 |        12 |  12 |      0.917 |  31242.4  |   207.285 |
| qwen3.5-35b-a3b@long | A1M2C  |  16 |        12 |  12 |      1     |  12296.8  |    50.748 |
| qwen3.5-35b-a3b@long | A1M2C  |  32 |        12 |  12 |      1     |  14942.4  |    97.36  |
| qwen3.5-35b-a3b@long | A1M2C  |  64 |        12 |  12 |      0.917 |  31242.4  |   180.504 |
| qwen3.5-35b-a3b@long | A3M1   |  16 |        12 |  12 |      0.917 |  24460    |    94.562 |
| qwen3.5-35b-a3b@long | A3M1   |  32 |        12 |  12 |      0.5   |  34339.2  |   160.563 |
| qwen3.5-35b-a3b@long | A3M1   |  64 |         9 |  12 |      0.5   |  63781    |   182.128 |
| qwen3.5-35b-a3b@long | A3M2   |  16 |        12 |  12 |      0.833 |  26335    |    65.495 |
| qwen3.5-35b-a3b@long | A3M2   |  32 |        12 |  12 |      0.5   |  43591.4  |   137.227 |
| qwen3.5-35b-a3b@long | A3M2   |  64 |         9 |  12 |      0.917 |  97743.8  |   213.484 |
| qwen3.5-35b-a3b@long | A3M2C  |  16 |        12 |  12 |      0.667 |  31207.2  |    80.508 |
| qwen3.5-35b-a3b@long | A3M2C  |  32 |        12 |  12 |      0.667 |  51081.8  |   166.048 |
| qwen3.5-35b-a3b@long | A3M2C  |  64 |        12 |  12 |      0.75  |  78697.8  |   215.214 |
| qwen3.5-4b@long      | A1M1   |  16 |        11 |  12 |      0.833 |  19467.3  |    39.897 |
| qwen3.5-4b@long      | A1M1   |  32 |         9 |  12 |      0.667 |  62469.6  |    79.595 |
| qwen3.5-4b@long      | A1M1   |  64 |         5 |  12 |      0.75  | 102707    |   186.346 |
| qwen3.5-4b@long      | A1M2   |  16 |        12 |  12 |      1     |  29836.7  |    50.051 |
| qwen3.5-4b@long      | A1M2   |  32 |        12 |  12 |      1     |  53026.1  |    93.743 |
| qwen3.5-4b@long      | A1M2   |  64 |         6 |  12 |      0.75  | 113690    |   235.487 |
| qwen3.5-4b@long      | A1M2C  |  16 |        12 |  12 |      0.917 |  33308    |    54.031 |
| qwen3.5-4b@long      | A1M2C  |  32 |        12 |  12 |      0.917 |  58086.5  |    90.394 |
| qwen3.5-4b@long      | A1M2C  |  64 |         6 |  12 |      0.833 | 180670    |   241.957 |
| qwen3.5-4b@long      | A3M1   |  16 |        10 |  12 |      0.75  |  38541.5  |    90.674 |
| qwen3.5-4b@long      | A3M1   |  32 |         9 |  12 |      0.5   |  82299    |   160.035 |
| qwen3.5-4b@long      | A3M1   |  64 |         6 |  12 |      0.5   | 111960    |   249.133 |
| qwen3.5-4b@long      | A3M2   |  16 |        12 |  12 |      0.917 |  53633.5  |    73.182 |
| qwen3.5-4b@long      | A3M2   |  32 |        10 |  12 |      0.75  |  74451.6  |   125.155 |
| qwen3.5-4b@long      | A3M2   |  64 |         6 |  12 |      0.833 | 181995    |   266.684 |
| qwen3.5-4b@long      | A3M2C  |  16 |        12 |  12 |      0.917 |  48599.4  |    78.357 |
| qwen3.5-4b@long      | A3M2C  |  32 |        12 |  12 |      0.917 |  83011    |   117.792 |
| qwen3.5-4b@long      | A3M2C  |  64 |         6 |  12 |      0.917 | 139245    |   352.145 |

## Correct by task and cell

| cell   |   P4-counts |   P4-maintenance |   P4-plan |   P4-root-cause |
|:-------|------------:|-----------------:|----------:|----------------:|
| A1M1   |        0.85 |             0.81 |      0.59 |            0.93 |
| A1M2   |        0.89 |             0.96 |      0.74 |            0.96 |
| A1M2C  |        0.81 |             1    |      0.78 |            0.96 |
| A3M1   |        0.78 |             0.74 |      0.74 |            0.81 |
| A3M2   |        0.74 |             0.81 |      0.74 |            0.96 |
| A3M2C  |        0.81 |             0.93 |      0.78 |            0.96 |

## Answer classes

| cell   |   aggregation |   coordinator coverage |   correct |   correct, ungrounded |   format/budget |   handoff |   incomplete |   no tool calls |
|:-------|--------------:|-----------------------:|----------:|----------------------:|----------------:|----------:|-------------:|----------------:|
| A1M1   |            11 |                      0 |        59 |                    27 |               0 |         0 |           10 |               1 |
| A1M2   |             9 |                      0 |        90 |                     6 |               1 |         0 |            2 |               0 |
| A1M2C  |             7 |                      0 |        87 |                     9 |               0 |         0 |            5 |               0 |
| A3M1   |             5 |                     17 |        44 |                    39 |               0 |         1 |            0 |               2 |
| A3M2   |            13 |                      7 |        69 |                    19 |               0 |         0 |            0 |               0 |
| A3M2C  |             9 |                      5 |        71 |                    23 |               0 |         0 |            0 |               0 |

## Pre-registered tests

- H1 pooled: M2 184/216 vs M1 169/216; one-sided Fisher p = 0.0405
- H1 A1: M2 96/108 vs M1 86/108; one-sided Fisher p = 0.0458
- H1 A3: M2 88/108 vs M1 83/108; one-sided Fisher p = 0.2515
- H2: A3M2 88/108 vs A1M2 96/108; difference -0.074 (95% CI -0.170 to +0.022); input-token ratio A3M2/A1M2 = 1.73
- H3: handoff or coordinator coverage among wrong A3 answers: M1 18/25 vs M2 7/20; one-sided Fisher p = 0.0142
- H4 A1: critic 96/108 vs no critic 96/108; two-sided Fisher p = 1.0000; critic fired 11, on already-correct answers 4, correct->wrong 0, wrong->correct 1
- H4 A3: critic 94/108 vs no critic 88/108; two-sided Fisher p = 0.3504; critic fired 22, on already-correct answers 12, correct->wrong 0, wrong->correct 4
- H5: model x memory interaction (logit) = -0.221 (95% CI -1.308 to +0.866); prediction: negative (gap smaller under M2)
- H6: log2 N slope (M1) = -1.047 (95% CI -1.515 to -0.579); N x memory interaction = -0.743 (95% CI -1.614 to +0.128); prediction: slope < 0, interaction > 0