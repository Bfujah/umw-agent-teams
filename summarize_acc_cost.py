"""Accuracy and median cost per design at 64 and 128 welds, local models pooled (input to
figures/make_fig_acc_cost.py and to the token and time ratios quoted in the paper).

Usage (repository root): python summarize_acc_cost.py [--out results/analysis/acc_cost.csv]
Columns: design, N, k (questions correct), n (questions), tok (median input tokens per question),
lat (median wall time per question, s).
"""
import argparse
from p4_common import load_local


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/analysis/acc_cost.csv")
    a = ap.parse_args()
    D = load_local()
    D = D[D.N.isin([64, 128]) & D.design.isin(["A1M2", "A3M2", "A1M2D", "A1M2F", "A3LM2", "A3LM2R", "A3BM2R"])]
    S = D.groupby(["design", "N"]).agg(k=("ok", "sum"), n=("ok", "size"), tok=("input_tokens", "median"),
                                      lat=("latency_s", "median")).reset_index()
    S.to_csv(a.out, index=False); print(S.to_string(index=False))


if __name__ == "__main__":
    main()
