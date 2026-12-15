# P4 experiment E2: code decides each weld (pre-registration)

Fixed on 2026-10-29 at 19:56 UTC, after two pilots (P4_E2_PILOT, P4_E2_PILOT2) and before any main run (`results/p4/P4_E2` does not exist). Any later change is listed under Deviations with its reason. File hashes are at the end. E0 (`P4_PREREG.md`) is complete and is not changed by this file.

## Why E2
E0 found that at 64 welds the agents usually had every value they needed and still answered wrong. The errors were of three kinds, all things code does exactly:
1. **Writing long lists.** Qwen3.5-4B answered 0 of 18 plan questions correctly at 64 welds. 13 of its 17 readable plans contained a weld ID that was not in the question (most often the material order of an L3 weld swapped).
2. **Policy order.** gpt-oss-120b put the same three L4 welds in HOLD instead of ESCALATE in 7 of its 15 wrong plans. Each weld had one confident reason to hold and one condition confidence below 0.6; the policy escalates first.
3. **Threshold comparisons.** Welds escalated for low confidence (a number compared with 0.6) were escalated in 35% (Qwen3.5-4B), 61% (gpt-oss-120b) and 96% (Qwen3.5-35B-A3B) of plan answers. Welds the experts flag directly (unknown fault, out of domain) were escalated in 88 to 100%.

E2 tests the design our four studies point to: **code applies the plant's policy to each weld as it is made and writes the decision to the board; the agent answers the engineer's questions from those decisions.** It also tests a lighter step, where code computes only the escalation flags.

## Question
At plant batch sizes (up to 128 welds), does letting code make each weld's decision, with one agent answering questions from the decision board, keep compound answers correct where an agent applying the policy itself fails? Do code-computed escalation flags alone fix the threshold failure?

## Design
- **Harness:** `scripts/eval_harness_p4_v111.py` (v1.1.1; earlier harness files unchanged). The A1M2 runs at 128 welds use the same file without board extras, which behaves as v1.0.2 apart from the 3,600 s default timeout. Same plant (`p4_plant.py`), experts, policy text, four questions, budgets (20 calls, 30 turns, 16,384 tokens per call) and grading as E0. Client timeout 3,600 s from the start (the E0 deviation).
- **Designs (all one agent with the shared board, no critic):**

  | Design | What code writes to the board | What the agent must do |
  |---|---|---|
  | A1M2 (E0 baseline) | expert results, as in E0 | apply the policy and write the answer |
  | A1M2F, flags | expert results **plus** per-weld escalation flag and reasons (unknown fault, out of domain, low confidence) | apply the line rules to non-escalated welds and write the answer |
  | A1M2D, decisions | expert results **plus** each weld's decision and reasons, written by code in production order as the weld is made | choose the right queries, answer, explain |

- **A1M2D tools:**
  - `read_board(welds, experts)`, as in E0; in this design it returns only each weld's `decision` (with reasons) unless expert results are asked for.
  - `select_welds(decision=, line=, reason=)`: returns the matching weld IDs and their count, with a result ID (`R1`, `R2`, ...).
  - `maintenance_tally(line)`: per line, how many listed welds are predicted to have a worn horn, a worn anvil, or a tool that is not New, and whether that is at least half.
  - **Answer by reference.** The agent may write a result ID in place of a list, for example `ANSWER: SHIP: @R1; HOLD: @R2; INSPECT: @R3; ESCALATE: @R4`. The plan question in this design adds one sentence saying so. The harness replaces each ID with the list code produced before grading, and logs both forms. This is how a deployed system would show the list: the engineer sees the code's list, not one retyped by the LLM.
- **Models:** Qwen3.5-4B, Qwen3.5-35B-A3B, gpt-oss-120b, local, E0 settings.
- **Batch sizes:** 16, 32, 64 and **128** welds. Cohort seed from the E0 seed rule (seed 1 met the rule at 16, 32, 64 and 128).
- **Replicates:** three (seed = replicate).
- **Runs:**
  - A1M2D: 3 models x 4 sizes x 3 replicates = 36 runs
  - A1M2F: 36 runs
  - A1M2 at 128 only (the E0 runs give 16 to 64): 9 runs
  - **Total 81 runs, 324 questions.** Estimated 20 to 30 h of machine time, most of it gpt-oss-120b at 128 welds (E0 A1M2 at 64 took about 32 min per gpt-oss run).

## Primary metric
Exact match with the tool key, as in E0 (references expanded first).

## Hypotheses
- **H7 (code decides).** A1M2D is more accurate than A1M2 at 64 and 128 welds, pooled over models and the two sizes (one-sided Fisher, alpha 0.05). Per model reported descriptively.
- **H8 (scale).** A1M2D accuracy does not fall with batch size: in a logistic regression of correct on log2 N for A1M2D, the 95% interval of the slope includes 0. A1M2 is expected to fall, as in E0.
- **H9 (flags).** The share of plan answers that escalate every low-confidence weld is higher in A1M2F than in A1M2 (pooled over models and sizes, one-sided Fisher).
- **H10 (copying, descriptive).** In A1M2D, no answer given by reference contains a weld ID that is not in the question. Reported with the share of answers that used references.

If a logistic fit fails or a cell is at 0% or 100%, the E0 fallback applies (difference of accuracy between 16 and 128 welds, 95% bootstrap interval, 10,000 resamples, seed 0).

## Secondary measures (descriptive)
- Failure classes as in E0, plus **wrong query** (A1M2D: the agent selected the wrong decision or line) and **retyped list error** (a list typed by the agent that differs from the code's list).
- Grounding: for A1M2D an answer is grounded if the decisions of every listed weld reached the agent (read or selected).
- Escalation correctness by reason, physical-key agreement, tokens, latency, and the time code takes per weld decision (expected milliseconds; this is the online part of the design).

## Exclusions and reruns
As in E0. Infrastructure failures are rerun with the same seed. Pilot runs are not pooled.

## Analysis
```
python analyze_p4_e2.py --runs results/p4/P4_E2 results/p4/P4_E0 results/p4/P4_E0_RERUN --out results/p4/analysis_e2
```
The script reads only the no-critic A1M2 runs of E0 (16 to 64 welds) as the baseline, with the E0 reruns in place of their failed files (the failed files sit in `P4_E0_failed_infra`, which is not read). It was tested on scripted E2 runs combined with the real E0 runs, and on the pilot files (0 grading disagreements).

## Pilot record (not pooled)

| Pilot | Harness | Run | Result |
|---|---|---|---|
| P4_E2_PILOT | v1.1.0 | Qwen3.5-4B, 128 welds, A1M2D | 3/4; plan wrong (list retyped from the board); no references used; root cause read the full board eight times (756k input tokens) |
| P4_E2_PILOT | v1.1.0 | Qwen3.5-4B, 128 welds, A1M2F | 0/4 |
| P4_E2_PILOT | v1.1.0 | gpt-oss-120b, 64 welds, A1M2D | 3/4; no references used; one escalated weld dropped from a retyped root-cause list |
| P4_E2_PILOT2 | v1.1.1 | Qwen3.5-4B, 128 welds, A1M2D | 3/4; plan correct by reference (`SHIP: @R1; HOLD: @R2; ...`); root cause still retyped and wrong |

**Changes made after pilot 1 (harness v1.1.1, 33 offline tests):** in the A1M2D design only, (1) the plan question adds one sentence saying a result ID from `select_welds` may replace a list of weld IDs, because no agent found the option in the tool description alone; (2) `read_board` returns only the decision field unless expert results are requested, because the full board at 128 welds was very large. No other change. Code took about 0.003 ms per weld decision.

## Decisions recorded (2026-10-29)
1. **Flags design (A1M2F) kept.** E2 is 81 runs.
2. **Answer by reference allowed** in A1M2D.
3. **Frontier models:** a separate addendum (F1), run on the weekend after E2 is fixed; not part of E2.

## Sketch of the frontier addendum (F1, not part of E2)
One or two hosted models, designs A1M2, A3M2 and A1M2D, 64 and 128 welds, three replicates: 18 runs and 72 questions per model. Estimated 5 to 6 million input tokens and 2 to 3 million output tokens per model, from the Qwen3.5-35B-A3B token counts in E0 (doubled at 128 welds). Data sent to a hosted API needs the same clearance as in P1.

## Deviations
(none yet)

## File hashes (md5)
```
281c2ab002ceb313043dab63521dcc8e scripts/eval_harness_p4_v111.py
2473ebf8907253ec8c8bce3b272ba281 scripts/p4_tests/test_v111.py
fd525b2bcabcbf65a59fc4ffa4aaf7d8 analyze_p4_e2.py
7694b398f11d1a344db480fa521c5363 analyze_p4.py
4aceeffe900821cbf93bc155fed36ac9 p4_tools/p4_plant.py
5ef2b8491c4e54bbdb485c9c4e888227 p4_config.json
9dce06174a9275632383f0c60f52ed0d run_p1ext.py
1b16b1418e8ce892fd6061a8496fc61e p4_tools/tables/l3_condition.csv
f042beb0a89423849fe21568bdae3db3 p4_tools/tables/l4_condition.csv
ca08e8812cecf1b404e456d3d6e7c65e p4_tools/tables/expert_registry.json
```
