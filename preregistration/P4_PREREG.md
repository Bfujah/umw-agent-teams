# P4 pre-registration (main study E0)

Fixed on 2026-10-26 at 23:35 UTC, after the pilots (P4_PILOT, P4_PILOT2) and before any main run (`results/p4/P4_E0` does not exist). Any change after this point is listed under Deviations with its reason. File hashes are at the end.

## Question
When compound quality decisions span several production lines, each with its own validated models and validity domains, does splitting the work across expert agents (A3) or keeping results on a shared board (M2) make agents more accurate, better grounded or cheaper than one agent holding everything in its conversation (A1, M1)? Does a code critic help without harming correct answers?

## Design
- **Harness:** `scripts/eval_harness_p4_v101.py`. **Plant:** `p4_tools/p4_plant.py`, with the rules listed under open item 1. **Task set:** p4-plant, four questions per run: plan, counts, root cause, maintenance.
- **Cells (six):**
  - A1M1: one agent, results in the conversation
  - A1M2: one agent, shared board
  - A1M2C: one agent, shared board, critic on
  - A3M1: coordinator plus expert sub-agents, results in the conversation
  - A3M2: coordinator plus expert sub-agents, shared board
  - A3M2C: coordinator plus expert sub-agents, shared board, critic on
- **Models (three, local, P2/P3 settings):** Qwen3.5-4B, Qwen3.5-35B-A3B, gpt-oss-120b.
- **Batch sizes:** N = 16, 32 and 64 (Bode's choice). The cohort seed comes from the stated seed rule (`p4_plant.first_seed`): seed 1 at every size.
- **Replicates:** three (seed = replicate).
- **Size:** 3 x 6 x 3 x 3 = 162 runs, 648 questions; 108 questions per model and cell. Config: `p4_config.json`, experiment `P4_E0`.
- **Budgets:**

  | Agent | Tool calls | Turns | Max tokens per call |
  |---|---|---|---|
  | Main agent or coordinator | 20 | 30 | 16,384 |
  | Each sub-agent | 8 | 10 | 16,384 |

  The critic makes at most one re-query.
- **A0 (deterministic program)** gives the tool key and the physical key. It is not run as an agent.

## Primary metric
Exact match of each answer with the tool key.

## Hypotheses
- **H1 (memory).** M2 is more accurate than M1. Pooled over models, N and the no-critic cells of both architectures; one-sided Fisher exact test, alpha 0.05. Also tested per architecture.
- **H2 (structure under good memory).** A3M2 is not more accurate than A1M2, and A3 uses more tokens than A1. Reported as the accuracy difference with a 95% interval, and the ratio of total input tokens (coordinator plus sub-agents).
- **H3 (handoff).** In A3M1, failures in which a value the experts produced did not reach the coordinator's answer (coordinator coverage or handoff, decided from the trace) make up a larger share of wrong answers than in A3M2. Descriptive counts with a Fisher test.
- **H4 (critic).** The critic does not lower accuracy in either architecture: A1M2C vs A1M2 and A3M2C vs A3M2, two-sided Fisher. We also report how often it fires on answers that were already correct, and how many correct answers it turned wrong.
- **H5 (memory x capability).** The accuracy gap between Qwen3.5-4B and gpt-oss-120b is smaller under M2 than under M1. Logistic regression with a model x memory interaction; the interaction coefficient with a 95% interval.
- **H6 (scale).** Accuracy falls with N (16, 32, 64), and falls more under M1 than under M2. Logistic regression of correct on log2 N, memory and their interaction.
- **Fallback for H5 and H6.** If the logistic fit fails, or any cell of the 2 x 2 is at 0% or 100%, the interaction is replaced by a difference of accuracy gaps with a 95% bootstrap interval: 10,000 resamples of the questions within each cell, seed 0. For H6 the gap is the drop from N = 16 to N = 64. This fallback is coded in `analyze_p4.py`.

## Secondary measures (descriptive)
- **Grounding:** an answer counts as grounded if every expert value it depends on was retrieved for every weld. It is decided from the expert-call log, as in P2.
- **Failure classes:**
  - no tool calls;
  - incomplete coverage;
  - coordinator coverage (A3: an expert never asked about some welds);
  - handoff (A3M1: a value retrieved by a sub-agent but absent from or changed in its reply);
  - aggregation (all values present, answer wrong);
  - format or budget;
  - critic-induced change.
- **Physical-key agreement and escalation correctness** on out-of-domain and unknown-fault welds.
- **Cost and speed:** tokens (coordinator and sub-agents separately), tool calls, latency.

## Exclusions and reruns
- An infrastructure failure (server crash, timeout, out of memory) is rerun with the same seed; the failed file is kept.
- Harness errors are reported and excluded.
- Pilot runs are not pooled with the main runs.

## Analysis
```
python analyze_p4.py --runs results/p4/P4_E0 --out results/p4/analysis
```
`analyze_p4.py` was tested on the pilot files: 60 questions, 0 grading disagreements with the harness.

## Decisions recorded before fixing
1. **Plant rules:** as in `p4_plant.py` (marked CHOICE). Bode was asked and expressed no preference, so they stand:
   - Cu-Cu is the new L3 material and is escalated.
   - A condition confidence below 0.6 escalates.
   - L1 and L2 use the P3 E1 cost rule; on L1 the process flag means hold.
   - L3: both new → ship; one worn → inspect; both worn → hold.
   - L4: Damaged or Contaminated → hold; Worn or Polished → inspect.
   - Line mix 30/20/30/20.
2. **Batch sizes:** 16, 32 and 64 (Bode). 128 is left to the online experiment.
3. **Online, weld-by-weld design (E2):** a separate experiment with its own pre-registration, planned as P4 E2. It is not part of this grid.

## Deviations
1. **2026-10-28, infrastructure reruns (gpt-oss-120b).** 11 questions in 10 gpt-oss-120b runs at N = 64 ended with `AGENT_ERROR: APITimeoutError`: a single LLM request exceeded the OpenAI client's default timeout of 600 s, which harness v1.0.1 did not set. The runs exited normally, so the run log shows return code 0. Under the exclusion rule above these are infrastructure failures and are rerun with the same seed. Because a fixed seed reproduces a run exactly, the same request would time out again, so the reruns use harness v1.0.2 (`scripts/eval_harness_p4_v102.py`), which differs from v1.0.1 only in a `--request-timeout-s` option (set to 3600 s; the default stays 600 s); tested offline (`scripts/p4_tests/test_v102.py`, 20 tests, plus the 18 v1.0.1 tests). The failed files are kept in `results/p4/P4_E0_failed_infra/`. The reruns are experiment `P4_E0_RERUN` in `p4_config.json` (the only change to that file; backup `p4_config_before_rerun.json`). Affected runs: n64_A1M1 r2; n64_A1M2 r2, r3; n64_A1M2C r2, r3; n64_A3M1 r2; n64_A3M2 r3; n64_A3M2C r1, r2, r3. The analysis is unchanged and reads `results/p4/P4_E0` and `results/p4/P4_E0_RERUN`. No Qwen run was affected.
   - **Addendum 2026-10-29, after the reruns.** The reruns finished without errors (harness v1.0.2, 3600 s). Contrary to the premise above, gpt-oss-120b did not reproduce exactly with the same seed: of the 29 questions in the 10 rerun runs that had not timed out, 18 final answers differ in text and 8 changed grade (3 wrong to correct, 5 correct to wrong); the experts in system memory (`--n-cpu-moe`) are the likely cause. Qwen runs reproduced exactly in the pilots. As registered, the rerun files replace the failed files (the unit is the run). Sensitivity, reported in the paper: H1 pooled p = 0.041 with the registered replacement, 0.052 if only the 11 timed-out questions are taken from the reruns, 0.068 if the timeouts are counted wrong; H1 for one agent alone p = 0.046, 0.069 and 0.100. The other verdicts (H2 to H6, and H1 for the coordinator) do not change.
2. **2026-10-28, analysis environment.** The first full run of `analyze_p4.py` (unchanged, md5 7694b398...) was in an environment without `statsmodels`, so H5 and H6 fell back to the bootstrap for that reason, not for the registered reasons. With `statsmodels` installed, the registered logistic regressions run; those are the results reported.

## Pilot record (not pooled)

| Pilot | Harness | Runs | Result |
|---|---|---|---|
| P4_PILOT | v1.0.0 | Qwen3.5-4B, N = 16, six cells | 20/24 correct; led to the critic fix in v1.0.1 |
| P4_PILOT2 | v1.0.1 | Qwen3.5-4B, N = 16 | 7/8 |
| P4_PILOT2 | v1.0.1 | Qwen3.5-4B, N = 128 | 1/12 |
| P4_PILOT2 | v1.0.1 | Qwen3.5-35B-A3B, N = 16 (A1M2, A3M1) | 8/8, 3-5 min per run |
| P4_PILOT2 | v1.0.1 | gpt-oss-120b, N = 16 (A1M2, A3M1) | 6/8; the two A3M1 failures were coordinator coverage; 8-23 min per run |

## File hashes (md5)
```
674cf7bf54769eefda95727f18951939 scripts/eval_harness_p4_v101.py
4aceeffe900821cbf93bc155fed36ac9 p4_tools/p4_plant.py
12b84bc74f7a4f5102bb2dccddaa510c p4_config.json
7694b398f11d1a344db480fa521c5363 analyze_p4.py
9dce06174a9275632383f0c60f52ed0d run_p1ext.py
1b16b1418e8ce892fd6061a8496fc61e p4_tools/tables/l3_condition.csv
f042beb0a89423849fe21568bdae3db3 p4_tools/tables/l4_condition.csv
ca08e8812cecf1b404e456d3d6e7c65e p4_tools/tables/expert_registry.json
0d45803683a5af8f34651080caf04003 p3_tools/tables/strength_200.csv
761272b0c863b0f39e7a1d49b38403a7 p3_tools/tables/strength_range_200.csv
a7ef75c28bf9feccdb96ea5b96955ba7 p3_tools/tables/residuals_200.csv
89cef9cfeef8589d422663fcc00467ca p3_tools/tables/horn_anvil_200.csv
adca633686d02f041e7957e012eae29f p3_tools/tables/ood_200.csv
d3baeaf8f97f36a4ea0bf28b6975d77c p3_tools/tables/process_200.csv
3d6ba4c7eaba35d40958030df75bba02 p3_tools/tables/cucu_237.csv
369e1960b4c6f84ec2e2b14b95b5bac7 p3_tools/tables/ood_270.csv
```
