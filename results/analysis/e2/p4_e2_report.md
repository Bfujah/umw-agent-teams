# P4 E2 analysis

Questions: 432; harness re-grade disagreements: 0

## Correct by model, design and N

| model                | design   |   N |   correct |   n |   grounded |   tokens |   latency |
|:---------------------|:---------|----:|----------:|----:|-----------:|---------:|----------:|
| gpt-oss-120b@long    | A1M2     |  16 |        11 |  12 |   0.75     |  12624   |   127.95  |
| gpt-oss-120b@long    | A1M2     |  32 |        11 |  12 |   0.833333 |  13694.5 |   201.955 |
| gpt-oss-120b@long    | A1M2     |  64 |         8 |  12 |   1        |  19728   |   518.33  |
| gpt-oss-120b@long    | A1M2     | 128 |         2 |  12 |   1        |  32132   |   585.545 |
| gpt-oss-120b@long    | A1M2D    |  16 |        11 |  12 |   0.916667 |   2944.5 |    44.12  |
| gpt-oss-120b@long    | A1M2D    |  32 |        10 |  12 |   0.916667 |   5236   |    52.105 |
| gpt-oss-120b@long    | A1M2D    |  64 |        11 |  12 |   1        |   6755.5 |    53.64  |
| gpt-oss-120b@long    | A1M2D    | 128 |        11 |  12 |   1        |  12021.5 |    53.965 |
| gpt-oss-120b@long    | A1M2F    |  16 |        10 |  12 |   0.583333 |  10011.5 |   122.79  |
| gpt-oss-120b@long    | A1M2F    |  32 |         9 |  12 |   0.583333 |  13279   |   204.585 |
| gpt-oss-120b@long    | A1M2F    |  64 |         7 |  12 |   0.916667 |  21308.5 |   310.55  |
| gpt-oss-120b@long    | A1M2F    | 128 |         2 |  12 |   0.833333 |  34050.5 |   587.43  |
| qwen3.5-35b-a3b@long | A1M2     |  16 |        12 |  12 |   1        |   9492   |    48.37  |
| qwen3.5-35b-a3b@long | A1M2     |  32 |        12 |  12 |   1        |  13705   |    78.645 |
| qwen3.5-35b-a3b@long | A1M2     |  64 |        12 |  12 |   0.916667 |  27363.5 |   163.735 |
| qwen3.5-35b-a3b@long | A1M2     | 128 |         6 |  12 |   0.833333 |  70431.5 |   145.095 |
| qwen3.5-35b-a3b@long | A1M2D    |  16 |        12 |  12 |   0.833333 |   5967   |    15.68  |
| qwen3.5-35b-a3b@long | A1M2D    |  32 |        12 |  12 |   0.916667 |   9635.5 |    24.46  |
| qwen3.5-35b-a3b@long | A1M2D    |  64 |        11 |  12 |   0.916667 |  16439.5 |    56.16  |
| qwen3.5-35b-a3b@long | A1M2D    | 128 |        11 |  12 |   0.833333 |  29240.5 |    53.415 |
| qwen3.5-35b-a3b@long | A1M2F    |  16 |        12 |  12 |   0.916667 |   9597   |    34.08  |
| qwen3.5-35b-a3b@long | A1M2F    |  32 |        12 |  12 |   1        |  14224   |    50.445 |
| qwen3.5-35b-a3b@long | A1M2F    |  64 |        11 |  12 |   1        |  31254.5 |    94.19  |
| qwen3.5-35b-a3b@long | A1M2F    | 128 |         5 |  12 |   0.916667 |  68908.5 |   138.33  |
| qwen3.5-4b@long      | A1M2     |  16 |        12 |  12 |   1        |  27231   |    47.35  |
| qwen3.5-4b@long      | A1M2     |  32 |        12 |  12 |   1        |  50594.5 |    80.415 |
| qwen3.5-4b@long      | A1M2     |  64 |         6 |  12 |   0.75     |  99690   |   142.755 |
| qwen3.5-4b@long      | A1M2     | 128 |         0 |  12 |   0.833333 | 171052   |   200.275 |
| qwen3.5-4b@long      | A1M2D    |  16 |        12 |  12 |   1        |  26775.5 |    31.83  |
| qwen3.5-4b@long      | A1M2D    |  32 |        12 |  12 |   1        |  22248   |    40.845 |
| qwen3.5-4b@long      | A1M2D    |  64 |        12 |  12 |   0.916667 |  30318.5 |    54.46  |
| qwen3.5-4b@long      | A1M2D    | 128 |         9 |  12 |   1        |  80410   |    57.51  |
| qwen3.5-4b@long      | A1M2F    |  16 |        11 |  12 |   0.916667 |  28722.5 |    49.265 |
| qwen3.5-4b@long      | A1M2F    |  32 |        11 |  12 |   0.75     |  47276.5 |    91.57  |
| qwen3.5-4b@long      | A1M2F    |  64 |         9 |  12 |   0.916667 |  78866.5 |   138.885 |
| qwen3.5-4b@long      | A1M2F    | 128 |         2 |  12 |   0.666667 | 158220   |   120.695 |

## Correct by task and design

| design   |   P4-counts |   P4-maintenance |   P4-plan |   P4-root-cause |
|:---------|------------:|-----------------:|----------:|----------------:|
| A1M2     |        0.69 |             0.83 |      0.56 |            0.81 |
| A1M2D    |        0.97 |             0.97 |      0.86 |            0.92 |
| A1M2F    |        0.69 |             0.72 |      0.53 |            0.86 |

## Answer classes

| design   |   aggregation |   correct |   correct, ungrounded |   format/budget |   incomplete |   unread board |   wrong query |
|:---------|--------------:|----------:|----------------------:|----------------:|-------------:|---------------:|--------------:|
| A1M2     |            33 |        97 |                     7 |               2 |            4 |              1 |             0 |
| A1M2D    |             8 |       126 |                     8 |               0 |            1 |              0 |             1 |
| A1M2F    |            30 |        90 |                    11 |               0 |           10 |              3 |             0 |

Code time per weld decision (A1M2D): median 0.0035 ms

## Pre-registered tests (E2)

- H7: A1M2D 65/72 vs A1M2 34/72 at 64 and 128 welds; one-sided Fisher p = 0.0000
  - gpt-oss-120b@long: A1M2D 22/24 vs A1M2 10/24
  - qwen3.5-35b-a3b@long: A1M2D 22/24 vs A1M2 18/24
  - qwen3.5-4b@long: A1M2D 21/24 vs A1M2 6/24
- H8: A1M2D log2 N slope = -0.555 (95% CI -1.197 to +0.087); prediction: interval includes 0
  - A1M2 (reference): slope -2.034 (95% CI -2.720 to -1.348)
- H9: plan answers escalating every low-confidence weld: A1M2F 27/36 vs A1M2 22/36; one-sided Fisher p = 0.1560
- H10: A1M2D answers using references: 19/144; of these with a weld ID not in the question: 0
