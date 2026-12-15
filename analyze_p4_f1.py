"""P4 frontier addendum F1 analysis (pre-registration: Claude outputs/P4/P4_F1_PREREG.md).

Usage (from the umw_agentic folder):
    python analyze_p4_f1.py --runs results/p4/P4_F1 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 \
        --out results/p4/analysis_f1

Designs: A1M2 and A3M2 are graded and classed with the E0 analysis (analyze_p4.py), A1M2D with the E2
analysis (analyze_p4_e2.py). --ref adds the local models' matching cells (64 and 128 welds) for H11.
Dollar cost uses the list price stored in each run's meta file (USD per million input / output tokens).
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
import analyze_p4 as A                                    # noqa: E402
import analyze_p4_e2 as E                                 # noqa: E402

DESIGNS = ("A1M2", "A3M2", "A1M2D")


def prices(dirs):
    out = {}
    for d in dirs:
        for f in glob.glob(os.path.join(d, "**", "*.json.meta.json"), recursive=True):
            m = json.load(open(f))
            out[os.path.relpath(f[:-len(".meta.json")], HERE)] = m.get("price") or [0, 0]
    return out


def load(dirs):
    a = A.load(dirs)
    if len(a):
        extra = {}
        for d in dirs:
            for f in glob.glob(os.path.join(d, "**", "*.json.meta.json"), recursive=True):
                extra[os.path.relpath(f[:-len(".meta.json")], HERE)] = json.load(open(f)).get("board_extra") or "none"
        a = a[a.cell.isin(["A1M2", "A3M2"]) & (a.file.map(extra).fillna("none") == "none")]
        a = a.rename(columns={"cell": "design"})
    e = E.load(dirs)
    if len(e):
        e = e[e.design == "A1M2D"]
    df = pd.concat([x for x in (a, e) if len(x)], ignore_index=True)
    p = prices(dirs)
    df["usd"] = [(r.input_tokens * p.get(r.file, [0, 0])[0] + r.output_tokens * p.get(r.file, [0, 0])[1]) / 1e6
                 for r in df.itertuples()]
    return df


def tests(df):
    L = ["## Pre-registered tests (F1, hosted models)", ""]
    big = df[df.N == 128]
    d, b = big[big.design == "A1M2D"].correct, big[big.design == "A1M2"].correct
    if len(d) and len(b):
        if d.all() and b.all():
            L.append(f"- H12: A1M2D {d.sum()}/{len(d)} vs A1M2 {b.sum()}/{len(b)} at 128 welds; both at 100%, no difference")
        else:
            L.append(f"- H12: A1M2D {d.sum()}/{len(d)} vs A1M2 {b.sum()}/{len(b)} at 128 welds; one-sided Fisher "
                     f"p = {A.fisher(d, b, 'greater'):.4f}")
    a3, a1 = df[df.design == "A3M2"], df[df.design == "A1M2"]
    if len(a3) and len(a1):
        dd, lo, hi = A.newcombe(int(a3.correct.sum()), len(a3), int(a1.correct.sum()), len(a1))
        L.append(f"- H13: A3M2 {a3.correct.sum()}/{len(a3)} vs A1M2 {a1.correct.sum()}/{len(a1)}; difference "
                 f"{dd:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); input-token ratio "
                 f"{a3.input_tokens.sum() / max(1, a1.input_tokens.sum()):.2f}; dollar ratio "
                 f"{a3.usd.sum() / max(1e-9, a1.usd.sum()):.2f}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(a.runs)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "p4_f1_questions.csv"), index=False)
    dis = int((df.correct != df.regraded).sum())
    L = ["# P4 F1 analysis (hosted models)", "", f"Questions: {len(df)}; harness re-grade disagreements: {dis}", "",
         "## Correct, tokens, cost and latency by model, design and N", "",
         df.groupby(["model", "design", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                  grounded=("grounded", "mean"), in_tok=("input_tokens", "median"),
                                                  out_tok=("output_tokens", "median"), usd=("usd", "sum"),
                                                  latency=("latency_s", "median")).reset_index().round(3).to_markdown(index=False),
         "", f"Total cost at list price: ${df.usd.sum():.2f}", "",
         "## Answer classes", "", pd.crosstab([df.model, df.design], df.failure).to_markdown(), ""]
    if a.ref:
        r = load(a.ref)
        r = r[r.N.isin(sorted(df.N.unique()))]
        L += ["## H11: local models on the same cells (reference)", "",
              r.groupby(["model", "design", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"))
               .reset_index().to_markdown(index=False), ""]
    L += tests(df)
    open(os.path.join(a.out, "p4_f1_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-4:]))


if __name__ == "__main__":
    main()
