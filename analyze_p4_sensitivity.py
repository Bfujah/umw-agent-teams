"""Paired sensitivity analysis of the principal P4 comparisons (not pre-registered; Table B.1).

Each pair is one question asked of two designs with the same model, batch size and replicate.
  - exact McNemar test on the discordant pairs (two-sided binomial test)
  - logistic GEE with an exchangeable working correlation, clustered on the matched question
    (model, N, replicate, question), with model fixed effects and log2(N) when several sizes are pooled

Usage (repository root, after the analyze_p4*.py scripts have written results/analysis):
    python analyze_p4_sensitivity.py [--out results/analysis/sensitivity.csv]
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from p4_common import load_local

COMPARISONS = [("A1M2D", "A1M2", [64, 128], "H7"), ("A3LM2R", "A1M2", [64, 128], "H14"),
               ("A3LM2R", "A3M2", [64], "H16"), ("A3BM2R", "A1M2", [64, 128], "H19"),
               ("A3M2", "A1M2", [16, 32, 64], "H2"), ("A3LM2R", "A1M2D", [64, 128], "H15"),
               ("A3BM2R", "A3LM2R", [64, 128], "H18"), ("A1M2", "A1M1", [16, 32, 64], "H1"),
               ("A3M2", "A3M1", [16, 32, 64], "H1")]
KEY = ["model", "N", "rep", "task"]


def paired(D, a, b, Ns):
    X = D[D.N.isin(Ns)]
    A = X[X.design == a].set_index(KEY).ok.rename("a")
    B = X[X.design == b].set_index(KEY).ok.rename("b")
    J = pd.concat([A, B], axis=1).dropna()
    n10 = int(((J.a == 1) & (J.b == 0)).sum()); n01 = int(((J.a == 0) & (J.b == 1)).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    G = X[X.design.isin([a, b])].copy()
    G["unit"] = G.model + "_" + G.N.astype(str) + "_" + G.rep.astype(str) + "_" + G.task
    G["trt"] = (G.design == a).astype(int); G["l2N"] = np.log2(G.N)
    form = "ok ~ trt + C(model)" + (" + l2N" if len(Ns) > 1 else "")
    g = smf.gee(form, "unit", G, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    lo, hi = np.exp(g.conf_int().loc["trt"])
    return dict(pairs=len(J), a_correct=int(J.a.sum()), b_correct=int(J.b.sum()), a_only=n10, b_only=n01,
                mcnemar_p=p, odds_ratio=float(np.exp(g.params["trt"])), or_lo=lo, or_hi=hi, gee_p=float(g.pvalues["trt"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/analysis/sensitivity.csv")
    a = ap.parse_args()
    D = load_local()
    rows = [dict(comparison=f"{x} vs {y}", hypothesis=h, welds=" ".join(map(str, Ns)), **paired(D, x, y, Ns))
            for x, y, Ns, h in COMPARISONS]
    R = pd.DataFrame(rows); R.to_csv(a.out, index=False)
    pd.set_option("display.width", 200); print(R.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
