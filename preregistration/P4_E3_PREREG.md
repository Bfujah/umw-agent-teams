# P4 experiment E3: a team that splits the work by line (pre-registration)

Fixed on 2026-10-31 at 01:50 UTC, after two pilots (`P4_E3_PILOT`, `P4_E3_PILOT2`) and before any main run (`results/p4/P4_E3` does not exist). Any later change is listed under Deviations with its reason. File hashes are at the end and were checked on the run machine when the file was fixed. E0, E2 and F1 are complete and are not changed by this file.

## Why E3
In E0 the team split the work **by expert type**: the coordinator sent each expert sub-agent all the listed welds, and then had to combine every result for every weld itself. Our failure analysis showed that agents rarely failed to get the values. They failed at the step the coordinator kept: writing long lists and applying the policy in the right order. Splitting by expert therefore could not remove the bottleneck, and the paper's claim that "a team did not help" may only hold for that split.

The pattern that usually makes multi-agent systems pay off is different. The work is split **by data**: each sub-agent handles a smaller, independent part and returns a short result, and the parts are merged at the end. In our plant the natural split is by line, because each line has its own models and rules. At 128 welds a line sub-agent sees at most 38 welds, a size at which single agents were mostly correct in E0 (A1M2 at 32 welds: 35 of 36).

E3 asks whether this split fixes the batch-size failure without letting code decide each weld, and how it compares with the code-decides design from E2.

## Question
At 64 and 128 welds, is a coordinator that gives each line to its own sub-agent more accurate than one agent with the board? Is it as accurate as letting code decide each weld (A1M2D)? Where do its errors arise: inside a line sub-agent, or when the coordinator merges the line answers?

## Design
- **Harness:** `scripts/eval_harness_p4_v121.py` (v1.2.1; earlier harness files unchanged). It adds one architecture, `--arch A3L`. Everything else is as in E2: same plant (`p4_plant.py`), experts, policy text, four questions, grading against the tool key, 16,384 tokens per call and a client timeout of 3,600 s. **Budgets:** the coordinator has 20 tool calls and 30 turns, as one agent in E0 and E2. **Each line agent also has 20 calls and 30 turns**, because it does the work of one agent on its line (v1.2.1, after pilot 1; the expert sub-agents of E0 had 8 and 10 because each made one call).
- **New designs (both with the shared board, no critic, no code decisions):**

  | Design | Coordinator tools | Line sub-agent | How the coordinator writes lists |
  |---|---|---|---|
  | A3LM2 | `ask_line(line)`, `read_board` | holds `query_expert` (all four experts) and `read_board`, limited to its line's listed welds; answers the same question for its line only | types the merged lists itself |
  | A3LM2R | same | same | may write a result id (for example `@R3`) in place of a list; code fills in exactly the list the line sub-agent gave |

- **What a line sub-agent receives:** one opening sentence naming its line ("You are the line agent for L3."), then the full policy text, its line's listed welds only, and the same question as the coordinator, asked for those welds. The question is built by the same code that builds the coordinator's question, so the wording is identical apart from the weld list. Its `query_expert` and `read_board` accept `listed` (its own welds) or weld ids from its own list; any other weld id returns an error. For the maintenance question, `ask_line("L2")` returns "maintenance does not apply to L2" without running an agent, and a line with no listed welds returns "no listed welds on this line". Its answer is graded against the key for its own welds, so each error can be placed in the sub-agent or in the merge.
- **What the coordinator receives from `ask_line`:** the line, the number of welds, and the sub-agent's answer as text. In A3LM2R, for the plan and root-cause questions, code also stores each group of the sub-agent's answer under a result id and returns the ids with their counts (for example `SHIP: @R1 (5 welds)`). For the counts and maintenance questions, which have short answers, both designs return the text only.
- **Fairness note.** A3LM2R gets the same answer-by-reference option that A1M2D had in E2. A3LM2 tests the split alone. Comparing them separates the effect of splitting by line from the effect of not retyping lists.
- **Models:** Qwen3.5-4B, Qwen3.5-35B-A3B, gpt-oss-120b, local, E0 settings. The coordinator and sub-agents use the same model, as in E0 (one local model at a time on port 8080).
- **Sizes:** 64 and 128 welds, the sizes where E0 and E2 found the failures. Cohort seed from the E0 seed rule (seed 1 at both sizes).
- **Welds per line in these cohorts:** 64 welds: L1 19, L2 13, L3 19, L4 13. 128 welds: L1 38, L2 26, L3 38, L4 26. The largest line sub-agent therefore sees 38 welds.
- **Replicates:** three (seed = replicate).
- **Runs:** 2 designs x 3 models x 2 sizes x 3 replicates = **36 runs, 144 questions.** Estimated 18 to 25 h of machine time (pilot runs took about 32 min each: Qwen3.5-4B at 128 welds and gpt-oss-120b at 64 welds).

## Comparison cells (already run, not re-run)
| Design | 64 welds | 128 welds | Source |
|---|---|---|---|
| A1M2, one agent with the board | 26 of 36 | 8 of 36 | E0 (with reruns), E2 |
| A3M2, team split by expert | 20 of 36 | not run with local models | E0 |
| A1M2D, code decides each weld | 34 of 36 | 31 of 36 | E2 |

## Primary metric
Exact match with the tool key, as in E0 (result ids expanded first).

## Hypotheses
- **H14 (split by line vs one agent).** A3LM2R is more accurate than A1M2 at 64 and 128 welds, pooled over models and the two sizes (one-sided Fisher, alpha 0.05). Per model reported descriptively.
- **H15 (split by line vs code decides).** The difference in accuracy A3LM2R minus A1M2D at 64 and 128 welds, pooled, with a 95% Newcombe interval and a two-sided Fisher test. No direction is predicted.
- **H16 (split by line vs split by expert).** At 64 welds, A3LM2R is more accurate than A3M2 (one-sided Fisher), pooled over models.
- **H17 (references, secondary).** A3LM2R is more accurate than A3LM2, pooled over models and sizes (one-sided Fisher).

If a cell is at 0% or 100% the test is reported as no difference, as in F1.

## Secondary measures (descriptive)
- **Where errors arise.** For every wrong answer: (a) **line sub-agent error**, at least one line answer wrong against its own key; (b) **merge error**, every line answer right but the merged answer wrong; (c) **line coverage**, the coordinator never asked about a line that has listed welds. Classes (a) and (b) can both apply.
- Failure classes as in E0 and E2, including retyped list error.
- Grounding as in E0: an answer is grounded if the board holds the required results for every listed weld.
- Cost: input and output tokens per question, split into coordinator and sub-agents, and the ratio to A1M2 and A1M2D. Latency per question.

## How the result will be read (fixed before any run)
- **If H14 holds and A3LM2R is close to A1M2D (H15 interval includes 0):** splitting the work by data fixes the batch-size failure as well as code does. The paper then says a team pays off when it shrinks each agent's load, and compares the two designs on cost and auditability.
- **If H14 holds but A3LM2R is clearly below A1M2D:** splitting by line helps but code deciding each weld helps more.
- **If H14 does not hold:** the paper's claim extends from "splitting by expert" to "splitting by expert or by line", with the error localization showing why.
- H17 says whether any gain comes from the split itself or from not retyping lists.

## Exclusions and reruns
As in E0: infrastructure failures (timeouts, server errors) are rerun with the same seed; failed files are kept apart and not read. Pilot runs are not pooled.

## Harness and tests (v1.2.0, then v1.2.1 after pilot 1)
- `scripts/eval_harness_p4_v120.py` is v1.1.2 plus `--arch A3L` and `--line-refs`. `scripts/eval_harness_p4_v121.py` changes two things after pilot 1 (below) and is the harness for E3. The command line refuses A3L without `--memory M2`, with the critic on or with board extras, and refuses `--line-refs on` without A3L. Nothing changes for the earlier designs.
- `scripts/p4_tests/test_v120.py`: 48 offline tests with scripted models, all passing. They include the 34 v1.1.2 tests unchanged, plus: a scripted perfect team reaches the tool key at 16, 64 and 128 welds with and without references; each line agent receives exactly its line's welds and cannot query others; the reference sentence appears only in the coordinator's plan and root-cause questions; a skipped line and a wrong line agent are recorded and localized; result ids expand to lists and to text.
- `analyze_p4_e3.py` was run on scripted E3 runs (one model with a wrong line agent, one with a skipped line) together with the real E0 and E2 runs: 0 grading disagreements, the reference cells match the published counts (A1M2 26/36 and 8/36, A3M2 20/36, A1M2D 34/36 and 31/36), and the errors were placed in the right classes.
- `scripts/p4_tests/test_v121.py`: the 48 tests above plus 3 for v1.2.1 (a line agent that wastes four calls still finishes within its budget and is correct; a maintenance line answer without its line label is graded with the label added; the line budget is recorded in the meta file). 51 of 51 pass.
- Run config: `p4_config.json` gains `P4_E3_PILOT`, `P4_E3_PILOT2` and `P4_E3` (backup: `p4_config_before_E3.json`).

## Pilot record (not pooled)

| Pilot | Harness | Run | Result |
|---|---|---|---|
| P4_E3_PILOT | v1.2.0 | gpt-oss-120b, 64 welds, A3LM2R | 4/4; every line agent right; root cause answered by reference (`@R1; none; @R3; @R4`); plan typed out; 31.6 min |
| P4_E3_PILOT | v1.2.0 | Qwen3.5-4B, 128 welds, A3LM2R | 2/4; plan wrong because the L2 agent left out one weld (L2-32) that its own reasoning had placed in SHIP; counts wrong because the L2 agent ran out of its 8-call budget and answered "insufficient information"; root cause right although the L2 agent hit its 10-turn limit (L2 has no escalated welds); no references used; 31.8 min |

Checks passed: each line agent received exactly its line's welds (19/13/19/13 and 38/26/38/26), result ids expanded to the line agents' text, and the traces record every line answer.

**Changes made after pilot 1 (harness v1.2.1):**
1. **Line agent budget.** In the counts question the Qwen3.5-4B L2 agent first passed `["listed"]` as a weld list, which is not a valid argument in any design, and spent four of its eight calls on the error. The 8-call, 10-turn budget was set for E0's expert sub-agents, which make one call each. A line agent does one agent's work on its line, so it now gets one agent's budget (20 calls, 30 turns). Without this change, E3 would partly measure a budget we chose rather than the split.
2. **Line answer grading (descriptive only).** One line agent answered the maintenance question with `neither` instead of `L1: neither`; the content was right. Line answers to the maintenance question are now graded with the line label added when it is missing. This affects only the error localization, not the primary metric.

| Pilot | Harness | Run | Result |
|---|---|---|---|
| P4_E3_PILOT2 | v1.2.1 | Qwen3.5-4B, 128 welds, A3LM2R | 3/4; counts now right: the L2 agent again wasted four calls on `["listed"]` and then finished within its budget (9 calls); root cause and maintenance right, every line answer right; plan wrong for the same reason as in pilot 1 (the L2 agent left out L2-32; with the same seed the plan run was identical); no references used; 27.5 min |

**No change after pilot 2.** The budget change did what it was meant to do, and the remaining error is the kind E3 measures (a line agent's copying error).

## Analysis
```
python analyze_p4_e3.py --runs results/p4/P4_E3 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/p4/analysis_e3
```
The script will be tested on scripted E3 runs and on the pilot files before this file is fixed.

## Out of scope (recorded so the choice is visible)
- **A strong coordinator with cheaper sub-agents.** Needs a hosted coordinator with local sub-agents. Run only if H14 holds, as a separate addendum.
- **Line sub-agents with code decisions.** Not run: once code decides each weld, the agent's remaining work is small and a split adds nothing to test.
- **Other kinds of task.** E3 keeps the P4 task: compound decisions over validated models. Other tasks belong to P5 and P6.

## Deviations
(none yet)

## File hashes (md5, checked on the run machine at fixing)
```
33b8cc87ba15833136b3bccc049254e9 scripts/eval_harness_p4_v121.py
4d1c33a1cebfd2fc3543a031b2b69d5d scripts/p4_tests/test_v121.py
99d4dbe0b36c77c01decdb85c68ebcf5 scripts/eval_harness_p4_v120.py (pilot 1 only)
67bec7241bda9cb2956cadc80f17cf22 analyze_p4_e3.py
525f9659656154824859bdf8130fb472 p4_config.json
2eb1041de3a68f98b2fc4364b9ca2b11 analyze_p4_f1.py
fd525b2bcabcbf65a59fc4ffa4aaf7d8 analyze_p4_e2.py
7694b398f11d1a344db480fa521c5363 analyze_p4.py
4aceeffe900821cbf93bc155fed36ac9 p4_tools/p4_plant.py
9dce06174a9275632383f0c60f52ed0d run_p1ext.py
```
