# P4 E3 analysis (team split by line)

E3 questions: 144; harness re-grade disagreements: 0

## Correct by model, design and N (E3 and reference cells)

| model                | design   |   N |   correct |   n |   grounded |   tokens |   latency |
|:---------------------|:---------|----:|----------:|----:|-----------:|---------:|----------:|
| gpt-oss-120b@long    | A1M2     |  64 |         8 |  12 |   1        |  19728   |   518.33  |
| gpt-oss-120b@long    | A1M2     | 128 |         2 |  12 |   1        |  32132   |   585.545 |
| gpt-oss-120b@long    | A1M2D    |  64 |        11 |  12 |   1        |   6755.5 |    53.64  |
| gpt-oss-120b@long    | A1M2D    | 128 |        11 |  12 |   1        |  12021.5 |    53.965 |
| gpt-oss-120b@long    | A3LM2    |  64 |        11 |  12 |   0.666667 |  55839.5 |   527.28  |
| gpt-oss-120b@long    | A3LM2    | 128 |         9 |  12 |   0.75     |  93920   |   912.775 |
| gpt-oss-120b@long    | A3LM2R   |  64 |        12 |  12 |   0.666667 |  55143   |   482.82  |
| gpt-oss-120b@long    | A3LM2R   | 128 |        10 |  12 |   0.75     |  75536.5 |   853.295 |
| gpt-oss-120b@long    | A3M2     |  64 |         5 |  12 |   0.75     |  31086   |   615.09  |
| qwen3.5-35b-a3b@long | A1M2     |  64 |        12 |  12 |   0.916667 |  27363.5 |   163.735 |
| qwen3.5-35b-a3b@long | A1M2     | 128 |         6 |  12 |   0.833333 |  70431.5 |   145.095 |
| qwen3.5-35b-a3b@long | A1M2D    |  64 |        11 |  12 |   0.916667 |  16439.5 |    56.16  |
| qwen3.5-35b-a3b@long | A1M2D    | 128 |        11 |  12 |   0.833333 |  29240.5 |    53.415 |
| qwen3.5-35b-a3b@long | A3LM2    |  64 |        12 |  12 |   1        |  80086   |   173.19  |
| qwen3.5-35b-a3b@long | A3LM2    | 128 |        12 |  12 |   1        |  97216.5 |   290.03  |
| qwen3.5-35b-a3b@long | A3LM2R   |  64 |        12 |  12 |   1        |  61051   |   159.13  |
| qwen3.5-35b-a3b@long | A3LM2R   | 128 |        12 |  12 |   1        | 117324   |   279.035 |
| qwen3.5-35b-a3b@long | A3M2     |  64 |         9 |  12 |   0.916667 |  74576   |   219.12  |
| qwen3.5-4b@long      | A1M2     |  64 |         6 |  12 |   0.75     |  99690   |   142.755 |
| qwen3.5-4b@long      | A1M2     | 128 |         0 |  12 |   0.833333 | 171052   |   200.275 |
| qwen3.5-4b@long      | A1M2D    |  64 |        12 |  12 |   0.916667 |  30318.5 |    54.46  |
| qwen3.5-4b@long      | A1M2D    | 128 |         9 |  12 |   1        |  80410   |    57.51  |
| qwen3.5-4b@long      | A3LM2    |  64 |         8 |  12 |   0.916667 | 199716   |   267.805 |
| qwen3.5-4b@long      | A3LM2    | 128 |         7 |  12 |   1        | 334380   |   370.24  |
| qwen3.5-4b@long      | A3LM2R   |  64 |        10 |  12 |   1        | 179814   |   241.24  |
| qwen3.5-4b@long      | A3LM2R   | 128 |         7 |  12 |   1        | 285763   |   333.32  |
| qwen3.5-4b@long      | A3M2     |  64 |         6 |  12 |   0.833333 | 107043   |   280.795 |

## Correct by task and design (E3)

| design   |   P4-counts |   P4-maintenance |   P4-plan |   P4-root-cause |
|:---------|------------:|-----------------:|----------:|----------------:|
| A3LM2    |        0.94 |             0.83 |      0.67 |            0.83 |
| A3LM2R   |        0.94 |             0.89 |      0.72 |            0.94 |

## Where the E3 errors arise

|                 |   correct |   correct, ungrounded |   line agent error |   line coverage |   merge error |
|:----------------|----------:|----------------------:|-------------------:|----------------:|--------------:|
| ('A3LM2', 64)   |        27 |                     4 |                  3 |               1 |             1 |
| ('A3LM2', 128)  |        26 |                     2 |                  5 |               0 |             3 |
| ('A3LM2R', 64)  |        30 |                     4 |                  2 |               0 |             0 |
| ('A3LM2R', 128) |        27 |                     2 |                  7 |               0 |             0 |

Wrong answers with every needed line asked and every line answer right (merge errors): 4

## Cost (median per question)

| design   |   N |   input_tokens |   coordinator |   line_agents |   latency_s |
|:---------|----:|---------------:|--------------:|--------------:|------------:|
| A3LM2    |  64 |          80086 |       34021.5 |       54489   |     271.44  |
| A3LM2    | 128 |         119648 |       30065.5 |       85081.5 |     394.8   |
| A3LM2R   |  64 |          75304 |       23620   |       53621.5 |     246.975 |
| A3LM2R   | 128 |         122252 |       36865.5 |       85081.5 |     379.25  |

- A3LM2 / A1M2 input-token ratio (sum over shared cells): 1.92
- A3LM2 / A1M2D input-token ratio (sum over shared cells): 4.22
- A3LM2R / A1M2 input-token ratio (sum over shared cells): 1.63
- A3LM2R / A1M2D input-token ratio (sum over shared cells): 3.59

## Pre-registered tests (E3)

- H14 (split by line vs one agent, 64 and 128 welds): A3LM2R 63/72 vs A1M2 34/72; one-sided Fisher p = 0.0000
  - gpt-oss-120b@long: A3LM2R 22/24 vs A1M2 10/24
  - qwen3.5-35b-a3b@long: A3LM2R 24/24 vs A1M2 18/24
  - qwen3.5-4b@long: A3LM2R 17/24 vs A1M2 6/24
- H15 (split by line vs code decides): A3LM2R 63/72 vs A1M2D 65/72; difference -0.028 (95% Newcombe CI -0.136 to +0.079)
  two-sided Fisher: A3LM2R 63/72 vs A1M2D 65/72; two-sided Fisher p = 0.7918
- H16 (split by line vs split by expert, 64 welds): A3LM2R 34/36 vs A3M2 20/36; one-sided Fisher p = 0.0001
- H17 (references, secondary): A3LM2R 63/72 vs A3LM2 59/72; one-sided Fisher p = 0.2439
