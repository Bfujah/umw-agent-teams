"""P4 experiment E2 analysis (pre-registration: Claude outputs/P4/P4_E2_PREREG.md).

Usage (from the umw_agentic folder):
    python analyze_p4_e2.py --runs results/p4/P4_E2 results/p4/P4_E0 results/p4/P4_E0_RERUN --out results/p4/analysis_e2

Designs (one agent, shared board, no critic):
  A1M2   E0 baseline (E0 runs at 16-64 welds; E2 runs at 128). Only the no-critic A1M2 cells of E0 are read.
  A1M2F  code adds escalation flags to the board (harness --board-extra flags).
  A1M2D  code applies the whole policy to each weld; the agent queries decisions (--board-extra decisions).
Hypotheses H7-H10 as registered. The E0 analysis (analyze_p4.py) is reused for grounding of A1M2 and A1M2F.
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
import analyze_p4 as A                                   # noqa: E402
from p4_tools import p4_plant as PL                      # noqa: E402
import eval_harness_p4_v111 as H                         # noqa: E402

WELD_RE = re.compile(H.WELD_RE)


def design_of(m):
    if m.get("arch") != "A1" or m.get("memory") != "M2" or m.get("critic"):
        return None
    return {"none": "A1M2", "flags": "A1M2F", "decisions": "A1M2D"}[m.get("board_extra") or "none"]


def low_conf_welds(cohort):
    return [w for w in cohort if PL.decision(w)[0] == "ESCALATE" and "low confidence" in H.reason_cats(w)]


def decision_reach(r, cohort):
    """A1M2D: listed welds whose decision (or, for maintenance, condition tally) reached the agent."""
    seen = set()
    for tc in r["tool_calls"]:
        nm, a, res = tc["name"], tc.get("input") or {}, tc.get("result") or {}
        if not isinstance(res, dict) or "error" in res:
            continue
        if nm == "select_welds":
            seen |= set(res.get("welds", []))
        elif nm == "read_board":
            exs = a.get("experts") or ["decision"]
            if "decision" in exs:
                seen |= {row["weld"] for row in res.get("rows", [])}
        elif nm == "maintenance_tally":
            seen |= {w for w in cohort if PL.welds()[w]["line"] == res.get("line")}
    return seen


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_r*.json"), recursive=True)):
            if f.endswith(".meta.json") or not os.path.exists(f + ".meta.json"):
                continue
            m = json.load(open(f + ".meta.json"))
            if m.get("substrate") != "plant":
                continue
            des = design_of(m)
            if des is None:
                continue
            cohort = m["cohort"]; tasks = {t.task_id: t for t in H.build_tasks(cohort)}
            low = low_conf_welds(cohort); cset = set(cohort)
            for r in json.load(open(f)):
                t = tasks[r["task_id"]]; ans = str(r["final_answer"])
                regraded = bool(t.check(ans, t.expected)) if not ans.startswith(("AGENT_ERROR", "FORMAT_ERROR")) else False
                n_calls = len(r["tool_calls"]); refs = r.get("refs_used", 0) or 0
                raw = str(r.get("final_answer_raw", ans))
                typed_bad = [w for w in WELD_RE.findall(raw) if w.rstrip("-") not in cset]
                if des == "A1M2D":
                    if r["task_id"] == "P4-maintenance":
                        need = {w for w in cohort if PL.welds()[w]["line"] in ("L1", "L3", "L4")}
                    else:
                        need = set(cohort)
                    reached = decision_reach(r, cohort)
                    # selecting every decision covers all welds; a plan/counts built from all four selections is grounded
                    sel = [tc for tc in r["tool_calls"] if tc["name"] == "select_welds" and "error" not in (tc.get("result") or {})]
                    if {str((tc.get("input") or {}).get("decision", "")).upper() for tc in sel} >= set(H.DECISIONS):
                        reached |= set(cohort)
                    if r["task_id"] == "P4-root-cause":
                        esc = {w for w in cohort if PL.decision(w)[0] == "ESCALATE"}
                        need = esc
                    cov = len(need & reached) / len(need) if need else 1.0
                    retrieved = reached
                else:
                    need_p = A.needed_pairs(r["task_id"], cohort)
                    retrieved_p, reached_p = A.trace_pairs(r, cohort, "A1", "M2")
                    cov = len(need_p & reached_p) / len(need_p) if need_p else 1.0
                    need, retrieved, reached = need_p, retrieved_p, reached_p
                if r["correct"]:
                    fc = "correct" if cov == 1 else "correct, ungrounded"
                elif r.get("stopped_reason") in ("format_error", "tool_budget_exhausted", "max_turns_reached"):
                    fc = "format/budget"
                elif ans.startswith("AGENT_ERROR"):
                    fc = "infrastructure"
                elif n_calls == 0:
                    fc = "no tool calls"
                elif des == "A1M2D" and refs > 0:
                    fc = "wrong query"
                elif des == "A1M2D" and typed_bad:
                    fc = "retyped list error"
                elif need - retrieved:
                    fc = "incomplete"
                elif need - reached:
                    fc = "unread board"
                else:
                    fc = "aggregation"
                lowc = None
                if r["task_id"] == "P4-plan" and low:
                    got = H.parse_plan(ans)
                    lowc = all(got.get(w) == "ESCALATE" for w in low)
                rows.append({"file": os.path.relpath(f, HERE), "model": m.get("model_key") or m.get("model"),
                             "design": des, "N": len(cohort), "rep": m.get("rep"), "harness": m.get("harness_version"),
                             "task": r["task_id"], "correct": bool(r["correct"]), "regraded": regraded,
                             "coverage": round(cov, 4), "grounded": cov == 1, "failure": fc, "n_calls": n_calls,
                             "refs_used": refs, "typed_bad_ids": len(typed_bad), "lowconf_all_escalated": lowc,
                             "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                             "latency_s": r["latency_s"], "stopped": r.get("stopped_reason"),
                             "code_ms_per_weld": r.get("code_ms_per_weld")})
    return pd.DataFrame(rows)


def tests(df):
    L = ["## Pre-registered tests (E2)", ""]
    big = df[df.N.isin([64, 128])]
    d, b = big[big.design == "A1M2D"].correct, big[big.design == "A1M2"].correct
    if len(d) and len(b):
        L.append(f"- H7: A1M2D {d.sum()}/{len(d)} vs A1M2 {b.sum()}/{len(b)} at 64 and 128 welds; one-sided Fisher "
                 f"p = {A.fisher(d, b, 'greater'):.4f}")
        for mdl, g in big.groupby("model"):
            gd, gb = g[g.design == "A1M2D"].correct, g[g.design == "A1M2"].correct
            L.append(f"  - {mdl}: A1M2D {gd.sum()}/{len(gd)} vs A1M2 {gb.sum()}/{len(gb)}")
    x = df[df.design == "A1M2D"].assign(log2N=lambda t: np.log2(t.N))
    if len(x):
        if A._degenerate(x, ["N"]) or x.N.nunique() < 2:
            lo, hi = x.N.min(), x.N.max()
            a, c = x[x.N == lo].correct.astype(int).values, x[x.N == hi].correct.astype(int).values
            rng = np.random.default_rng(0)
            bs = [rng.choice(c, len(c)).mean() - rng.choice(a, len(a)).mean() for _ in range(10000)]
            est = c.mean() - a.mean()
            L.append(f"- H8 (bootstrap fallback, a cell at 0% or 100%): A1M2D accuracy at N={hi} minus N={lo} = "
                     f"{est:+.3f} (95% CI {np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f}); "
                     "prediction: interval includes 0")
        else:
            p, ci = A.logit_interaction(x, "log2N")
            if p is None:
                L.append(f"- H8: logit failed ({ci})")
            else:
                L.append(f"- H8: A1M2D log2 N slope = {p['log2N']:+.3f} (95% CI {ci.loc['log2N', 0]:+.3f} to "
                         f"{ci.loc['log2N', 1]:+.3f}); prediction: interval includes 0")
        y = df[df.design == "A1M2"].assign(log2N=lambda t: np.log2(t.N))
        if len(y) and not A._degenerate(y, ["N"]):
            p, ci = A.logit_interaction(y, "log2N")
            if p is not None:
                L.append(f"  - A1M2 (reference): slope {p['log2N']:+.3f} (95% CI {ci.loc['log2N', 0]:+.3f} to "
                         f"{ci.loc['log2N', 1]:+.3f})")
    pl = df[df.lowconf_all_escalated.notna()]
    f_, b_ = pl[pl.design == "A1M2F"].lowconf_all_escalated.astype(bool), pl[pl.design == "A1M2"].lowconf_all_escalated.astype(bool)
    if len(f_) and len(b_):
        L.append(f"- H9: plan answers escalating every low-confidence weld: A1M2F {f_.sum()}/{len(f_)} vs A1M2 "
                 f"{b_.sum()}/{len(b_)}; one-sided Fisher p = {A.fisher(f_, b_, 'greater'):.4f}")
    r = df[(df.design == "A1M2D") & (df.refs_used > 0)]
    if len(r):
        L.append(f"- H10: A1M2D answers using references: {len(r)}/{(df.design == 'A1M2D').sum()}; of these with a weld ID "
                 f"not in the question: {(r.typed_bad_ids > 0).sum()}")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(a.runs)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "p4_e2_questions.csv"), index=False)
    dis = int((df.correct != df.regraded).sum())
    L = ["# P4 E2 analysis", "", f"Questions: {len(df)}; harness re-grade disagreements: {dis}", "",
         "## Correct by model, design and N", "",
         df.groupby(["model", "design", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                  grounded=("grounded", "mean"), tokens=("input_tokens", "median"),
                                                  latency=("latency_s", "median")).reset_index().to_markdown(index=False),
         "", "## Correct by task and design", "",
         df.pivot_table(index="design", columns="task", values="correct", aggfunc="mean").round(2).to_markdown(), "",
         "## Answer classes", "", pd.crosstab(df.design, df.failure).to_markdown(), ""]
    if (df.design == "A1M2D").any():
        x = df[df.design == "A1M2D"]
        L += [f"Code time per weld decision (A1M2D): median {x.code_ms_per_weld.median():.4f} ms", ""]
    L += tests(df)
    open(os.path.join(a.out, "p4_e2_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-8:]))


if __name__ == "__main__":
    main()
