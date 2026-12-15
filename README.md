# Work division in tool-using LLM agent teams for compound multi-line quality decisions

Code, configurations, pre-registrations and graded results for the paper

> O. Ajenifujah, Y. Cao, B. Erol, H. Ghassemi-Armaki, A. Ozdemir, J. F. Arinez, J. A. Abell, C. Shao.
> *Work division in tool-using LLM agent teams for compound multi-line quality decisions in manufacturing.*
> Submitted to the Journal of Manufacturing Systems, 2026.

The study asks LLM agents to make compound quality decisions (which ultrasonic metal welds to
accept, hold, inspect or escalate) over a virtual four-line plant built from four real welding
datasets, and compares agent designs that differ only in how the work is divided, where results
are kept and whether code checks or makes the per-weld decision. Every answer is graded by code
against a key computed from the plant's models, so errors are attributed to the agents and not
to their tools. Five pre-registered experiments posed 1,332 questions (333 runs) to three local
open-weight models and two hosted frontier models.

## What is in this repository

| Path | Contents |
|---|---|
| `p4_tools/p4_plant.py` | The virtual plant: welds, deployed experts, decision policy, tool key and physical key, question cohorts |
| `p3_tools/*.py`, `p4_tools/build_*.py` | Scripts that build the expert tables the plant reads from the original datasets (see Data) |
| `scripts/eval_harness_p4_v*.py` | The agent harness, one frozen file per version used in the paper |
| `scripts/p4_tests/`, `p4_tools/test_p4_plant.py` | Tests of the harness versions and the plant (323 tests; they need the expert tables) |
| `run_p1ext.py` | Runner that starts the local model server, runs every (model, design, batch size, replicate) and logs it (the name is historical) |
| `configs/p4_config.json` | Experiments, models, servers and sampling settings, ready to run |
| `configs/registered/` | The config file exactly as hashed in each pre-registration |
| `preregistration/` | The five pre-registrations (E0, E2, F1, E3, E4), each ending with the MD5 hashes of the files it fixed |
| `verify_hashes.py` | Checks the files in this repository against the hashes in the pre-registrations |
| `analyze_p4*.py` | Registered analyses for each experiment |
| `analyze_p4_sensitivity.py` | Paired McNemar and GEE sensitivity analysis (not registered; Table B.1 of the paper) |
| `summarize_acc_cost.py` | Accuracy and median cost per design at 64 and 128 welds |
| `figures/` | Scripts for the paper's figures |
| `results/analysis/` | Graded per-question tables, the registered reports, `sensitivity.csv` and `acc_cost.csv` |
| `results/figures/` | The figures as produced by the scripts above |
| `results/run_log.csv` | One row per run launched: the 333 runs in the paper and the 25 runs stopped by an infrastructure failure and rerun |

The expert tables and the full run outputs (every answer, tool call and trace, about 200 MB) are
not in this repository; see Data below.

## Agent designs

| Name | Design |
|---|---|
| A1M1 | One agent; results kept in its conversation |
| A1M2 | One agent; results kept on a shared board it reads |
| A3M1, A3M2 | Coordinator with expert sub-agents (conversation or board) |
| suffix C | A coverage critic in code checks the answer before it is returned |
| A1M2F | A1M2, and code adds escalation flags to the board |
| A1M2D | Code applies the decision policy to every weld; the agent answers from the decisions |
| A3LM2, A3LM2R | Coordinator with one sub-agent per production line; R lets it cite line answers by reference |
| A3BM2R | Coordinator with four batch sub-agents, each given a quarter of the welds with lines mixed |

| Experiment | Harness | Pre-registration | Runs |
|---|---|---|---|
| E0 main study (A1/A3 x M1/M2, critic) | v1.0.1 (reruns v1.0.2) | `P4_PREREG.md` | 162 |
| E2 code decides each weld | v1.1.1 | `P4_E2_PREREG.md` | 81 |
| F1 hosted frontier models | v1.1.2 | `P4_F1_PREREG.md` | 36 |
| E3 team split by line | v1.2.1 | `P4_E3_PREREG.md` | 36 |
| E4 team split by batch | v1.4.0 | `P4_E4_PREREG.md` | 18 |

There was no experiment labeled E1. Pilots (v1.0.0, v1.1.0, v1.2.0) were not pooled with the main runs.

## Install

Python 3.10 or later.

```bash
pip install -r requirements.txt
python verify_hashes.py              # files match the pre-registered hashes
# with the expert tables in place (see Data):
python -m pytest -q p4_tools/test_p4_plant.py scripts/p4_tests
python p4_tools/p4_plant.py          # prints a summary of the plant
```

## Reproduce the analyses (no LLM needed)

The graded tables in `results/analysis/` are already included, so the sensitivity analysis, the
cost summary and the figures run directly:

```bash
python analyze_p4_sensitivity.py
python summarize_acc_cost.py
python figures/make_fig_e0.py results/analysis/e0/p4_questions.csv results/figures
python figures/make_fig_e2.py results/analysis/e2/p4_e2_questions.csv results/figures
python figures/make_fig_acc_cost.py results/analysis/acc_cost.csv results/figures
```

To regrade from the raw runs (available on request, see Data), place them in `results/p4/` and run:

```bash
python analyze_p4.py    --runs results/p4/P4_E0 results/p4/P4_E0_RERUN --out results/analysis/e0
python analyze_p4_e2.py --runs results/p4/P4_E2 results/p4/P4_E0 results/p4/P4_E0_RERUN --out results/analysis/e2
python analyze_p4_f1.py --runs results/p4/P4_F1 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/analysis/f1
python analyze_p4_e3.py --runs results/p4/P4_E3 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/analysis/e3
python analyze_p4_e4.py --runs results/p4/P4_E4 --e3 results/p4/P4_E3 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/analysis/e4
```

These commands reproduce the included tables and reports exactly.

## Rerun the experiments

Rerunning needs the expert tables (see Data) in `p3_tools/tables/` and `p4_tools/tables/`.

Local models ran under [llama.cpp](https://github.com/ggml-org/llama.cpp) (`llama-server`, pulled
from Hugging Face with `-hf`, 4-bit quantization; see `configs/p4_config.json`). Put
`llama-server` on your PATH or give its full path in `"llama_server"`. Hosted models use
OpenAI-compatible endpoints and read their keys from `GEMINI_API_KEY` and `ANTHROPIC_API_KEY`.

```bash
python run_p1ext.py --config configs/p4_config.json --list
python run_p1ext.py --config configs/p4_config.json --exp P4_E0 --dry-run
python run_p1ext.py --config configs/p4_config.json --exp P4_E0 --models qwen3.5-4b@long --reps 1-3
```

Runs are written to `results/p4/<experiment>/<model>/<condition>_r<rep>.json` with a `.md` trace
and a `.meta.json` sidecar; a run whose JSON exists is skipped, so an interrupted sweep resumes.
Local runs are seeded per replicate. Qwen3.5-4B reproduced exactly with a fixed seed;
gpt-oss-120b did not (its mixture-of-experts weights ran on the CPU), and hosted models are not
seed-reproducible, so reruns will differ in detail.

## Data

The plant combines four ultrasonic metal welding datasets from separate experiments, described
in Section 3 and Table 2 of the paper: L1, 200 welds under four horn and anvil conditions with
tensile strength; L2, 237 Cu-Cu welds from a design of experiments with peel strength; L3, 798
multi-material welds; and L4, 268 cycles under nine tool and surface conditions.

The welding data are not released with this repository. This covers the derived expert tables
the plant reads (`p3_tools/tables/`, `p4_tools/tables/`) and the raw run outputs, which contain
the tools' outputs for individual welds. Both are available from the corresponding authors on
reasonable request, subject to approval by the data owners. The graded per-question results in
`results/` contain no weld measurements and are included.

The build scripts in `p3_tools/` and `p4_tools/` show how each table was made from the original
datasets and expect them in a sibling folder named `UMW_Code`.

## Notes

- The harness, plant, runner, analysis scripts and registered configs are byte-identical to the
  files hashed in the pre-registrations; `python verify_hashes.py` checks them, and checks the
  expert tables too when they are present. `configs/p4_config.json` is the final config with local paths removed, so its hash differs.
- The project grew out of earlier work, so some names are historical: the runner is
  `run_p1ext.py`, the expert tables for lines L1, L2 and L4 sit in `p3_tools/tables/`, and some
  docstrings refer to internal folders such as `Claude outputs/P4/`, whose documents are in
  `preregistration/`. The registered configs contain the local path of the machine that ran them.

## Citation

See `CITATION.cff`. Please cite the paper if you use this code.

## License

MIT (see `LICENSE`).
