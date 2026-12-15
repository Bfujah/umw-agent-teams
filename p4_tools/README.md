# Expert tables

The tables are not distributed with this repository (see Data in the top-level README); this
file documents what the plant expects in `p3_tools/tables/` and `p4_tools/tables/`.

The plant (`p4_tools/p4_plant.py`) is a set of stateless lookups into these tables. Each table was
built with cross-fitting, so no weld's output comes from a model trained on that weld. Columns
named `true_*`, `measured_*` and similar are the answer keys: they are used only for grading and
are never returned by an agent tool.

| Table | Line | Expert |
|---|---|---|
| `p3_tools/tables/strength_200.csv`, `strength_range_200.csv`, `residuals_200.csv` | L1 | strength model with prediction intervals |
| `p3_tools/tables/horn_anvil_200.csv` | L1 | horn and anvil condition classifier |
| `p3_tools/tables/ood_200.csv` | L1 | unknown-fault detector (calibrated to 10% false alarms) |
| `p3_tools/tables/process_200.csv` | L1 | process check (univariate limits) |
| `p3_tools/tables/cucu_237.csv` | L2 | Cu-Cu peel strength model with intervals |
| `p4_tools/tables/l3_condition.csv` | L3 | horn and anvil condition within material and leave-one-material-out |
| `p4_tools/tables/l4_condition.csv` | L4 | tool and surface condition classifiers |
| `p3_tools/tables/ood_270.csv` | L4 | unknown-fault detector |
| `p4_tools/tables/expert_registry.json` | all | validity domain and validated reliability of every expert |

The `*_validation.json` files hold the out-of-fold validation of each expert and are read by
`p4_tools/build_registry.py`. To rebuild a table, run its `build_*.py` script with the original
dataset in a sibling folder named `UMW_Code` (see each script's docstring).

Rebuilding is not needed to rerun the study. Two builders depend on code that is not in this
repository: `strength_200_candidates.py` uses the PIEL case-study implementation (`piel.piel_cs1`)
of Meng and Shao, and `ood_lu.py` is a port of K.-C. Lu's unknown-fault detector.
