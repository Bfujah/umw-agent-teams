"""P4 experiment E4 analysis (pre-registration: Claude outputs/P4/P4_E4_PREREG.md).

Usage (from the umw_agentic folder):
    python analyze_p4_e4.py --runs results/p4/P4_E4 --e3 results/p4/P4_E3 \
        --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 --out results/p4/analysis_e4

New design (harness v1.4.0, --arch A3B --line-refs on): A3BM2R, a coordinator with four batch agents, each given a
fixed quarter of the listed welds in the order listed (lines mixed). For the maintenance question the batch agents
report per-line tallies and the coordinator applies the half rule. Comparison cells: A3LM2R from E3 (team split by
line), and A1M2 and A1M2D from E0 and E2. Hypotheses H18-H20 as registered.
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
import analyze_p4 as A                                   # noqa: E402
import analyze_p4_e3 as E3                               # noqa: E402
from p4_tools import p4_plant as PL                      # noqa: E402
import eval_harness_p4_v140 as H                         # noqa: E402

WELD_RE = re.compile(H.WELD_RE)
SIZES = (64, 128)


def needed_batches(task_id, cohort):
    ctx = H.Ctx(cohort=list(cohort))
    if task_id != "P4-maintenance":
        return set(H.BATCHES)
    return {B for B in H.BATCHES if any(PL.welds()[w]["line"] in ("L1", "L3", "L4") for w in H._batch_welds(ctx, B))}


def load_e4(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_r*.json"), recursive=True)):
            if f.endswith(".meta.json") or not os.path.exists(f + ".meta.json"):
                continue
            m = json.load(open(f + ".meta.json"))
            if m.get("substrate") != "plant" or m.get("arch") != "A3B":
                continue
            des = "A3BM2R" if m.get("line_refs") else "A3BM2"
            cohort = m["cohort"]; tasks = {t.task_id: t for t in H.build_tasks(cohort)}; cset = set(cohort)
            for r in json.load(open(f)):
                t = tasks[r["task_id"]]; ans = str(r["final_answer"])
                bad_run = ans.startswith(("AGENT_ERROR", "FORMAT_ERROR"))
                regraded = bool(t.check(ans, t.expected)) if not bad_run else False
                need = needed_batches(r["task_id"], cohort)
                asked = set(r.get("lines_asked") or [])
                la = r.get("line_answers") or {}
                wrong = sorted(B for B in need & set(la) if not la[B]["correct"])
                missing = sorted(need - asked)
                raw = str(r.get("final_answer_raw", ans))
                g = E3.grounded(r, cohort)
                if r["correct"]:
                    fc = "correct" if g else "correct, ungrounded"
                elif bad_run:
                    fc = "infrastructure"
                elif r.get("stopped_reason") in ("format_error", "tool_budget_exhausted", "max_turns_reached"):
                    fc = "format/budget"
                elif not r["tool_calls"]:
                    fc = "no tool calls"
                elif missing:
                    fc = "batch coverage"
                elif wrong:
                    fc = "batch agent error"
                else:
                    fc = "merge error"
                rows.append({"file": os.path.relpath(f, HERE), "model": m.get("model_key") or m.get("model"),
                             "design": des, "N": len(cohort), "rep": m.get("rep"), "harness": m.get("harness_version"),
                             "task": r["task_id"], "correct": bool(r["correct"]), "regraded": regraded, "grounded": g,
                             "failure": fc, "parts_missing": ",".join(missing), "parts_wrong": ",".join(wrong),
                             "refs_used": r.get("refs_used", 0) or 0,
                             "typed_bad_ids": len([w for w in WELD_RE.findall(raw) if w.rstrip("-") not in cset]),
                             "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                             "coordinator_input_tokens": r.get("coordinator_input_tokens"),
                             "sub_input_tokens": r.get("sub_input_tokens"), "latency_s": r["latency_s"],
                             "stopped": r.get("stopped_reason")})
    return pd.DataFrame(rows)


def _fisher(name, a, b, la, lb, alt):
    if not len(a) or not len(b):
        return f"- {name}: not enough data ({la} {len(a)}, {lb} {len(b)} questions)"
    if (a.all() and b.all()) or (not a.any() and not b.any()):
        return f"- {name}: {la} {a.sum()}/{len(a)} vs {lb} {b.sum()}/{len(b)}; both at the same bound, no difference"
    return (f"- {name}: {la} {a.sum()}/{len(a)} vs {lb} {b.sum()}/{len(b)}; "
            f"{'one-sided' if alt == 'greater' else 'two-sided'} Fisher p = {A.fisher(a, b, alt):.4f}")


def _newcombe(name, a, b, la, lb):
    if not len(a) or not len(b):
        return f"- {name}: not enough data"
    dd, lo, hi = A.newcombe(int(a.sum()), len(a), int(b.sum()), len(b))
    return (f"- {name}: {la} {a.sum()}/{len(a)} vs {lb} {b.sum()}/{len(b)}; difference {dd:+.3f} "
            f"(95% Newcombe CI {lo:+.3f} to {hi:+.3f})")


def tests(df):
    L = ["## Pre-registered tests (E4)", ""]
    big = df[df.N.isin(SIZES)]
    B, Ln = big[big.design == "A3BM2R"], big[big.design == "A3LM2R"]
    L.append(_newcombe("H18 (split by batch vs split by line, 64 and 128 welds)", B.correct, Ln.correct, "A3BM2R", "A3LM2R"))
    L.append("  " + _fisher("two-sided Fisher", B.correct, Ln.correct, "A3BM2R", "A3LM2R", "two-sided")[2:])
    for mdl, g in big.groupby("model"):
        a, b = g[g.design == "A3BM2R"].correct, g[g.design == "A3LM2R"].correct
        if len(a) and len(b):
            L.append(f"  - {mdl}: A3BM2R {a.sum()}/{len(a)} vs A3LM2R {b.sum()}/{len(b)}")
    L.append(_fisher("H19 (split by batch vs one agent)", B.correct, big[big.design == "A1M2"].correct,
                     "A3BM2R", "A1M2", "greater"))
    nb = big[big.task != "P4-maintenance"]
    L.append(_newcombe("H20 (secondary: H18 without the maintenance question)", nb[nb.design == "A3BM2R"].correct,
                       nb[nb.design == "A3LM2R"].correct, "A3BM2R", "A3LM2R"))
    d = big[big.design == "A1M2D"].correct
    L.append(_newcombe("Descriptive: split by batch vs code decides", B.correct, d, "A3BM2R", "A1M2D"))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--e3", nargs="*", default=[])
    ap.add_argument("--ref", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    e4 = load_e4(a.runs)
    e3 = E3.load_e3(a.e3) if a.e3 else pd.DataFrame()
    e3 = e3[e3.design == "A3LM2R"] if len(e3) else e3
    ref = E3.load_ref(a.ref) if a.ref else pd.DataFrame()
    ref = ref[ref.design.isin(["A1M2", "A1M2D"])] if len(ref) else ref
    os.makedirs(a.out, exist_ok=True)
    e4.to_csv(os.path.join(a.out, "p4_e4_questions.csv"), index=False)
    dis = int((e4.correct != e4.regraded).sum()) if len(e4) else 0
    cols = ["model", "design", "N", "task", "correct", "grounded", "failure", "input_tokens", "latency_s"]
    both = pd.concat([x[cols] for x in (e4, e3, ref) if len(x)], ignore_index=True)
    both = both[both.N.isin(SIZES)]
    L = ["# P4 E4 analysis (team split by batch)", "", f"E4 questions: {len(e4)}; harness re-grade disagreements: {dis}",
         "", "## Correct by model, design and N", "",
         both.groupby(["model", "design", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                    grounded=("grounded", "mean"), tokens=("input_tokens", "median"),
                                                    latency=("latency_s", "median")).reset_index().to_markdown(index=False),
         "", "## Correct by task and design", "",
         both.pivot_table(index="design", columns="task", values="correct", aggfunc="mean").round(2).to_markdown(), ""]
    if len(e4):
        L += ["## Where the E4 errors arise", "", pd.crosstab([e4.design, e4.N], e4.failure).to_markdown(), "",
              "## Cost (median per question)", "",
              e4.groupby(["design", "N"]).agg(input_tokens=("input_tokens", "median"),
                                              coordinator=("coordinator_input_tokens", "median"),
                                              batch_agents=("sub_input_tokens", "median"),
                                              latency_s=("latency_s", "median")).reset_index().to_markdown(index=False), ""]
    L += tests(both)
    open(os.path.join(a.out, "p4_e4_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-9:]))


if __name__ == "__main__":
    main()
