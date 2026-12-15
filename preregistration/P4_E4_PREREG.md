# P4 experiment E4: a team that splits the work by batch (pre-registration)

Fixed on 2026-11-01 at 13:20 UTC, after the pilot (`P4_E4_PILOT`) and before any main run (`results/p4/P4_E4` does not exist). Any later change is listed under Deviations with its reason. File hashes are at the end and were checked on the run machine when the file was fixed. E0, E2, F1 and E3 are complete and are not changed by this file.

## Why E4
In E3 a team that gave each line to its own agent was far more accurate than one agent (63 vs 34 of 72 at 64 and 128 welds) and close to code-decided welds (65 of 72). Splitting by line changed two things at once:
1. **Load.** Each agent handled at most 38 welds instead of 128.
2. **Structure.** Each agent handled one line only, so it needed only that line's rules and experts, and the maintenance question, which is decided per line, fell wholly inside one agent.

E4 separates the two. Its team splits the listed welds into four fixed batches **in the order listed**, so lines are mixed: each batch agent has the same small load as a line agent (16 or 32 welds) but must apply all four line rules, and no agent sees a whole line. If the batch team matches the line team, a small share per agent is what matters, and the design rule ("keep each agent's share small") carries to any process. If it does clearly worse, the split must follow the process structure.

## Question
At 64 and 128 welds, is a team that splits the welds into mixed batches as accurate as the team that splits them by line? Is it more accurate than one agent with the board?

## Design
- **Harness:** `scripts/eval_harness_p4_v140.py` (v1.4.0; earlier harness files unchanged). It is v1.2.1 (the E3 harness) plus one architecture, `--arch A3B`. For the line team (A3L) the questions, tool descriptions and behaviour are byte-identical to v1.2.1 (checked by test). Same plant, experts, policy text, four questions, grading, budgets (coordinator 20 calls and 30 turns; each batch agent 20 calls and 30 turns, as each line agent in E3), 16,384 tokens per call and client timeout 3,600 s.
- **New design A3BM2R (shared board, no critic, answers by reference):**
  - The coordinator has `ask_batch(batch)` and `read_board`. The tool description says the listed welds are split, in the order listed, into four equal batches B1 to B4 (first quarter, second quarter, and so on).
  - Each batch agent receives one opening sentence ("You are the batch agent for B2."), the policy and its batch's welds, holds the four experts and the board limited to its own welds, and answers **the same question for its welds**, built by the same code as the coordinator's question.
  - **Maintenance is the exception.** The maintenance rule is decided per line ("at least half of that line's listed welds"), so a batch agent cannot decide it from part of a line. For this question a batch agent is asked instead for per-line tallies: for each of L1, L3 and L4 in its batch, the number of listed welds and how many the condition model predicts to have a worn horn and a worn anvil, or a tool that is not New. The coordinator must add the tallies and apply the half rule. The tally answer is graded against tallies computed by code from the condition model. This decomposition is part of what a batch split costs, and is reported separately (H20).
  - As in A3LM2R, code stores each group of a batch agent's plan or root-cause answer under a result id that the coordinator may cite.
- **Models:** Qwen3.5-4B, Qwen3.5-35B-A3B, gpt-oss-120b, local, E0 settings; the coordinator and batch agents use the same model (one local model at a time on port 8080).
- **Sizes:** 64 and 128 welds, cohort seed 1 at both sizes (the E3 cohorts).
- **Replicates:** three (seed = replicate).
- **Runs:** 1 design x 3 models x 2 sizes x 3 replicates = **18 runs, 72 questions.** Estimated 8 to 12 h of machine time (E3 took about 17 h for 36 runs).
- Only the version with references is run: in E3 references did not change accuracy (63 vs 59 of 72, p = 0.24), and the comparison of interest is with A3LM2R.

## Batch composition of the cohorts (welds per line)

| Size | Batch | L1 | L2 | L3 | L4 | Total |
|---|---|---|---|---|---|---|
| 64 | B1 | 6 | 3 | 7 | 0 | 16 |
| 64 | B2 | 5 | 3 | 3 | 5 | 16 |
| 64 | B3 | 4 | 3 | 6 | 3 | 16 |
| 64 | B4 | 4 | 4 | 3 | 5 | 16 |
| 128 | B1 | 5 | 8 | 11 | 8 | 32 |
| 128 | B2 | 9 | 6 | 8 | 9 | 32 |
| 128 | B3 | 18 | 3 | 8 | 3 | 32 |
| 128 | B4 | 6 | 9 | 11 | 6 | 32 |

Every batch holds three or four lines. For comparison, the E3 line agents handled 19, 13, 19 and 13 welds at 64 and 38, 26, 38 and 26 at 128, so the largest batch (32) is smaller than the largest line (38).

## Comparison cells (already run, not re-run)
| Design | 64 welds | 128 welds | Source |
|---|---|---|---|
| A1M2, one agent with the board | 26 of 36 | 8 of 36 | E0 (with reruns), E2 |
| A3LM2R, team split by line, by reference | 34 of 36 | 29 of 36 | E3 |
| A1M2D, code decides each weld | 34 of 36 | 31 of 36 | E2 |

## Primary metric
Exact match with the tool key, as in E0 (result ids expanded first).

## Hypotheses
- **H18 (load or structure).** The difference in accuracy A3BM2R minus A3LM2R at 64 and 128 welds, pooled over models and sizes, with a 95% Newcombe interval and a two-sided Fisher test. No direction is predicted.
- **H19 (batch team vs one agent).** A3BM2R is more accurate than A1M2 at 64 and 128 welds, pooled (one-sided Fisher, alpha 0.05).
- **H20 (secondary, decomposition).** H18 repeated without the maintenance question, and accuracy on the maintenance question reported for both teams.

If both cells of a comparison are at the same bound, it is reported as no difference.

## How the result will be read (fixed before any run)
- **H18 interval includes 0 and the difference is within 10 points:** a small share per agent is enough; the line structure added little beyond the smaller load. The paper's rule becomes "split the items so that each agent's share is small".
- **A3BM2R lower and the H18 interval excludes 0:** the structure mattered: a split along the process (one line, one rule set) beats an arbitrary split of the same size.
- **A3BM2R higher and the interval excludes 0:** smaller, mixed batches help more than one line per agent; reported as found.
- H20 says whether any difference comes from the maintenance question, which a batch split must decompose, or also from the plan, counts and root-cause questions.

## Secondary measures (descriptive)
- **Where errors arise:** batch agent error (a batch answer wrong against its own key), merge error (every batch answer right but the merged answer wrong), batch coverage (a needed batch never asked).
- Accuracy by question, grounding, and cost (input tokens split into coordinator and batch agents, latency), with ratios to A3LM2R, A1M2 and A1M2D.
- A3BM2R against A1M2D, with a 95% interval.

## Exclusions and reruns
As in E0: infrastructure failures are rerun with the same seed; failed files are kept apart and not read. Pilot runs are not pooled.

## Harness and tests (v1.4.0)
- `scripts/p4_tests/test_v140.py`: 63 offline tests with scripted models, all passing. They include every v1.2.1 test unchanged, plus: a scripted perfect batch team reaches the tool key at 16, 64 and 128 welds with and without references; the batches are the four quarters of the list in order and each holds at least three lines; each batch agent sees exactly its welds and cannot query others; batch agents get the tally question for maintenance and the normal question otherwise; the tally key reproduces the tool-key maintenance decision when summed; a skipped batch and a wrong batch agent are recorded and localized; the line team's questions are unchanged.
- `analyze_p4_e4.py` was run on scripted E4 runs (one model with a wrong batch agent, one with a skipped batch) together with the real E0, E2 and E3 runs: 0 grading disagreements, the comparison cells match the counts above, and the errors were placed in the right classes.
- Run config: `p4_config.json` gains `P4_E4_PILOT` and `P4_E4` (backup: `p4_config_before_E4.json`).

## Pilot record (not pooled)

| Pilot | Harness | Run | Result |
|---|---|---|---|
| P4_E4_PILOT | v1.4.0 | gpt-oss-120b, 64 welds, A3BM2R | 4/4; every batch answer right; plan and root cause answered by reference; the coordinator added the four tallies and applied the half rule; 43.5 min |
| P4_E4_PILOT | v1.4.0 | Qwen3.5-4B, 128 welds, A3BM2R | 2/4; plan wrong because the B3 agent misplaced welds; counts wrong because the B3 and B4 agents miscounted; root cause right; maintenance right although two batch tallies were wrong (the half-rule decisions did not change); no budget limit reached; 28.2 min |

Checks passed: each batch agent received exactly its quarter of the list (16 or 32 welds), batch agents received the tally question for maintenance and the normal question otherwise, result ids expanded to the batch agents' lists and text, and the coordinators summed the tallies.

**No change after the pilot.** The errors are of the kind E4 measures (batch agents misplacing or miscounting welds).

## Analysis
```
python analyze_p4_e4.py --runs results/p4/P4_E4 --e3 results/p4/P4_E3 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/p4/analysis_e4
```

## Deviations
(none yet)

## File hashes (md5, checked on the run machine at fixing)
```
8a3dccb43c86daf8dfd41d842d27a8d4 scripts/eval_harness_p4_v140.py
1db38688e71dfd4bd37578a657b3433b scripts/p4_tests/test_v140.py
dad0d335937659211dd729073d86ae50 analyze_p4_e4.py
67bec7241bda9cb2956cadc80f17cf22 analyze_p4_e3.py
92abf571d049ab7f7e1d6bf6e429c300 p4_config.json
33b8cc87ba15833136b3bccc049254e9 scripts/eval_harness_p4_v121.py
7694b398f11d1a344db480fa521c5363 analyze_p4.py
2eb1041de3a68f98b2fc4364b9ca2b11 analyze_p4_f1.py
4aceeffe900821cbf93bc155fed36ac9 p4_tools/p4_plant.py
9dce06174a9275632383f0c60f52ed0d run_p1ext.py
```
