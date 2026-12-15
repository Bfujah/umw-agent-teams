# P4 addendum F1: frontier models (pre-registration)

Fixed on 2026-10-30 at 10:33 UTC, after the smoke test (`P4_F1_SMOKE`) and before any main F1 run (`results/p4/P4_F1` does not exist). Any later change is listed under Deviations. E0 and E2 are not changed by this file.

## Question
Do hosted frontier models change the P4 conclusions? Specifically: (1) is a coordinator with expert sub-agents still no better than one agent with the board, and at what cost in dollars; (2) does letting code decide each weld still help, or does a frontier model reach the ceiling without it?

## Design
- **Harness:** `scripts/eval_harness_p4_v112.py`. It is v1.1.1 (E2) plus one change found in the smoke test: tool calls are sent back with any extra fields the provider attached (Gemini 3 requires its thought signature back). Other providers attach none, so the change has no effect on them. Same plant, questions, budgets (20 calls, 30 turns, 16,384 tokens per call) and grading.
- **Models (hosted):**
  - Gemini 3.1 Pro (preview), `gemini-3.1-pro-preview`, through Google's OpenAI-compatible endpoint; the same key as P1. List price $2 / $12 per million tokens.
  - Claude Sonnet 5.5, `claude-sonnet-5-5`, through Anthropic's OpenAI-compatible endpoint. List price $2 / $10 per million tokens.
  - Temperature 1.0, provider defaults otherwise (including thinking). **No seed** for either model: Gemini rejects the field, and hosted models are not reproducible with a seed anyway. **No format retries**, so the API client itself retries transient errors (rate limits, overload).
- **Designs:** A1M2 (one agent, board), A3M2 (coordinator and sub-agents, board), A1M2D (code decides each weld, answers by reference).
- **Sizes:** 64 and 128 welds. **Replicates:** three.
- **Size:** 2 models x 3 designs x 2 sizes x 3 replicates = 36 runs, 144 questions.
- **Expected cost:** about $35 to $70 per model at list prices, from E0 token counts; recorded per run. Reported token counts may exclude some thinking tokens for Gemini's compatibility endpoint, so the provider's billing page is the check on dollar figures.

## Hypotheses (small samples; mainly descriptive)
- **H11 (frontier vs local, descriptive).** Accuracy of each hosted model by design and size, next to the best local model (Qwen3.5-35B-A3B) on the same cells.
- **H12 (code decides).** Pooled over the hosted models, A1M2D is at least as accurate as A1M2 at 128 welds (one-sided Fisher for A1M2D > A1M2; if both are at 100%, reported as no difference).
- **H13 (structure).** A3M2 is not more accurate than A1M2, pooled over hosted models and sizes (difference with a 95% interval), and costs more (ratio of input tokens and of dollars).
- Cost and latency per question for every design, in dollars at list price.

## Exclusions and reruns
As in E0: infrastructure failures (timeouts, provider errors such as rate limits or overload) are rerun with the same settings; failed files are kept. A provider-side refusal of a parameter found in the smoke test is fixed before the main runs and recorded here.

## Analysis
```
python analyze_p4_f1.py --runs results/p4/P4_F1 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/p4/analysis_f1
```
It grades A1M2 and A3M2 with the E0 analysis and A1M2D with the E2 analysis, adds dollar cost from each run's list price, and reports the local models' matching cells for H11. Tested on the smoke files (0 grading disagreements).

## Smoke test record (not pooled)

| Run | Harness | Result |
|---|---|---|
| Claude Sonnet 5.5, 16 welds, A1M2 / A1M2D / A3M2 | v1.1.1 | 12/12 correct; about $0.35 in total |
| Gemini 3.1 Pro, same | v1.1.1 | every request rejected: "Unknown name seed" (fixed: no seed) |
| Gemini 3.1 Pro, same, no seed | v1.1.1 | rejected at the second turn: "Function call is missing a thought_signature" (fixed in v1.1.2) |
| Gemini 3.1 Pro, same | v1.1.2 | 12/12 correct; plan answered by reference in A1M2D |

Failed smoke files are kept in `results/p4/P4_F1_SMOKE_failed`. A provider check script, `scripts/gemini_check.py`, identified the seed problem.

## Deviations
1. **2026-10-30, Gemini spending cap.** During the main Gemini runs the Google project's monthly spending cap was reached. Fifteen runs (from n64_A3M2 r1 on) were stopped with "Your project has exceeded its monthly spending cap" (HTTP 429); one question of n64_A3M2 r1 had been answered before the cap. As registered, these infrastructure failures were rerun with the same settings after the cap was raised; the failed files are kept as `*.failed.json` in `results/p4/P4_F1/gemini-3.1-pro`. The reruns replace the failed runs whole.

## File hashes (md5)
```
c741ae2f1d3312e65b91e6db72636c9c scripts/eval_harness_p4_v112.py
6ed8c55c533c8d04971f84b7c0224b5e scripts/p4_tests/test_v112.py
2eb1041de3a68f98b2fc4364b9ca2b11 analyze_p4_f1.py
fd525b2bcabcbf65a59fc4ffa4aaf7d8 analyze_p4_e2.py
7694b398f11d1a344db480fa521c5363 analyze_p4.py
4aceeffe900821cbf93bc155fed36ac9 p4_tools/p4_plant.py
5d08cb60906c83dee8a127a09a3a9897 p4_config.json
9dce06174a9275632383f0c60f52ed0d run_p1ext.py
```
