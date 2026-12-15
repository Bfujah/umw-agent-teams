"""P4 line L4 (tool/surface line, 270 controlled cycles, UMW_Code/Dataset): cross-fitted expert tables.

Inputs (UMW_Code):
  results_v4/features.npy   624 DWT features, row order = Dataset/Parameter.csv (checked in P3)
  Dataset/Parameter.csv     Sample, Tool (New/Worn/Damaged), Surface (Clean/Polished/Contaminated), Cycle
Cycles 12827 and 12830 are unreadable and excluded (as in P3): 268 cycles.

Experts written to tables/l4_condition.csv (every value out of fold):
  tool_*      tool condition. Trained leave-one-surface-out: the model for a cycle never saw that
              cycle's surface condition (the honest cross-domain protocol of P1/P2; Meng et al. 2023).
  surface_*   surface condition. Trained leave-one-tool-out, the matching protocol for surface.
  tool_cv_*, surface_cv_*  the same classifiers with ordinary 5-fold cross-fitting over all nine
              tool x surface cells (in-domain reference). Cells were welded in blocks, so in-domain
              accuracy may partly reflect run order.
Truth columns (true_tool, true_surface) are for grading only.
The unknown-fault check for L4 is P3's p3_tools/tables/ood_270.csv (unknown_all9_calibrated).

Usage: python build_l4_experts.py <UMW_Code dir> <out tables dir>
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

UMW = sys.argv[1] if len(sys.argv) > 1 else "UMW_Code"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tables"
BAD = {12827, 12830}
TOOLS = ["New", "Worn", "Damaged"]
SURF = ["Clean", "Polished", "Contaminated"]


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def leave_one_group_out(X, y, groups, classes):
    P = np.zeros((len(y), len(classes)))
    for g in sorted(set(groups)):
        te = groups == g; tr = ~te
        c = clf().fit(X[tr], y[tr])
        P[np.ix_(te, [classes.index(k) for k in c.classes_])] = c.predict_proba(X[te])
    return P


def kfold(X, y, strat, classes, seed=0):
    P = np.zeros((len(y), len(classes)))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, strat):
        c = clf().fit(X[tr], y[tr])
        P[np.ix_(te, [classes.index(k) for k in c.classes_])] = c.predict_proba(X[te])
    return P


def main():
    os.makedirs(OUT, exist_ok=True)
    X = np.load(os.path.join(UMW, "results_v4", "features.npy"))
    P = pd.read_csv(os.path.join(UMW, "Dataset", "Parameter.csv"), encoding="utf-8-sig")
    assert len(P) == len(X) == 270
    keep = ~P.Cycle.isin(BAD).values
    X, P = X[keep], P[keep].reset_index(drop=True)
    yt, ys = P.Tool.values, P.Surface.values
    cell = (P.Tool + "/" + P.Surface).values
    out = pd.DataFrame({"weld": [f"L4-{c}" for c in P.Cycle], "cycle": P.Cycle, "true_tool": yt, "true_surface": ys})
    val = {"n": int(len(P)), "excluded_cycles": sorted(BAD)}
    runs = {"tool": (yt, TOOLS, leave_one_group_out(X, yt, ys, TOOLS), kfold(X, yt, cell, TOOLS)),
            "surface": (ys, SURF, leave_one_group_out(X, ys, yt, SURF), kfold(X, ys, cell, SURF))}
    for name, (y, cls, Plo, Pcv) in runs.items():
        for tag, Pm in (("", Plo), ("_cv", Pcv)):
            pred = np.array(cls)[Pm.argmax(1)]
            out[f"{name}{tag}_pred"] = pred
            out[f"{name}{tag}_conf"] = Pm.max(1).round(4)
            for i, k in enumerate(cls):
                out[f"{name}{tag}_p_{k}"] = Pm[:, i].round(4)
            acc = float((pred == y).mean())
            prec = {k: (round(float((y[pred == k] == k).mean()), 3) if (pred == k).any() else None) for k in cls}
            val[f"{name}{'_cross_domain' if tag == '' else '_in_domain_cv'}"] = {
                "protocol": ("leave-one-surface-out" if name == "tool" else "leave-one-tool-out") if tag == "" else "5-fold stratified by cell",
                "accuracy": round(acc, 3), "precision_by_predicted_class": prec,
                "confusion_rows_true": {"order": cls, "matrix": confusion_matrix(y, pred, labels=cls).tolist()}}
    out.to_csv(os.path.join(OUT, "l4_condition.csv"), index=False)
    json.dump(val, open(os.path.join(OUT, "l4_validation.json"), "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "confusion_rows_true"}) for k, v in val.items()}, indent=1))


if __name__ == "__main__":
    main()
