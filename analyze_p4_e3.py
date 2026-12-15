"""P4 experiment E3 analysis (pre-registration: Claude outputs/P4/P4_E3_PREREG.md).

Usage (from the umw_agentic folder):
    python analyze_p4_e3.py --runs results/p4/P4_E3 --ref results/p4/P4_E0 results/p4/P4_E0_RERUN results/p4/P4_E2 \
        --out results/p4/analysis_e3

New designs (harness v1.2.1, --arch A3L, shared board, no critic):
  A3LM2   a coordinator gives each line to a line sub-agent and types the merged answer.
  A3LM2R  the same, and the coordinator may cite the line answers by result id (--line-refs on).
Comparison cells come from --ref and are read with the F1 loader (A1M2 and A3M2 from the E0 analysis,
A1M2D from the E2 analysis); only the 64- and 128-weld cells are used. Hypotheses H14-H17 as registered.
"""
from __future__ import annotations
import argparse, glob, json, os, re, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
import analyze_p4 as A                                   # noqa: E402
from p4_tools import p4_plant as PL                      # noqa: E402
import eval_harness_p4_v121 as H                         # noqa: E402

WELD_RE = re.compile(H.WELD_RE)
SIZES = (64, 128)


def needed_lines(task_id, cohort):
    ls = {PL.welds()[w]["line"] for w in cohort}
    return ls - {"L2"} if task_id == "P4-maintenance" else ls


def grounded(r, cohort):
    b = r.get("board") or {}
    if r["task_id"] == "P4-maintenance":
        need = {w: {"condition"} for w in cohort if PL.welds()[w]["line"] in ("L1", "L3", "L4")}
    else:
        kind = "rootcause" if r["task_id"] == "P4-root-cause" else "plan"
        need = {w: H.required_board(w, kind) for w in cohort}
    return all(req <= set(b.get(w, {})) for w, req in need.items())


def line_correct(task_id, L, v, cohort):
    """Line answers re-graded here as in v1.2.1 (a maintenance answer may omit its own line label)."""
    if v["correct"]:
        return True
    if task_id != "P4-maintenance" or re.search(r"\b" + L + r"\s*:", v["answer"] or ""):
        return False
    ws = [w for w in cohort if PL.welds()[w]["line"] == L]
    t = next(t for t in H.build_tasks(ws, coordinator=False) if t.task_id == task_id)
    return bool(t.check(f"{L}: {v['answer']}", t.expected))


def load_e3(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_r*.json"), recursive=True)):
            if f.endswith(".meta.json") or not os.path.exists(f + ".meta.json"):
                continue
            m = json.load(open(f + ".meta.json"))
            if m.get("substrate") != "plant" or m.get("arch") != "A3L":
                continue
            des = "A3LM2R" if m.get("line_refs") else "A3LM2"
            cohort = m["cohort"]; tasks = {t.task_id: t for t in H.build_tasks(cohort)}; cset = set(cohort)
            for r in json.load(open(f)):
                t = tasks[r["task_id"]]; ans = str(r["final_answer"])
                bad_run = ans.startswith(("AGENT_ERROR", "FORMAT_ERROR"))
                regraded = bool(t.check(ans, t.expected)) if not bad_run else False
                need = needed_lines(r["task_id"], cohort)
                asked = set(r.get("lines_asked") or [])
                la = r.get("line_answers") or {}
                line_wrong = sorted(L for L in need & set(la) if not line_correct(r["task_id"], L, la[L], cohort))
                missing = sorted(need - asked)
                raw = str(r.get("final_answer_raw", ans))
                typed_bad = [w for w in WELD_RE.findall(raw) if w.rstrip("-") not in cset]
                g = grounded(r, cohort)
                n_calls = len(r["tool_calls"])
                if r["correct"]:
                    fc = "correct" if g else "correct, ungrounded"
                elif bad_run:
                    fc = "infrastructure"
                elif r.get("stopped_reason") in ("format_error", "tool_budget_exhausted", "max_turns_reached"):
                    fc = "format/budget"
                elif n_calls == 0:
                    fc = "no tool calls"
                elif missing:
                    fc = "line coverage"
                elif line_wrong:
                    fc = "line agent error"
                else:
                    fc = "merge error"
                rows.append({"file": os.path.relpath(f, HERE), "model": m.get("model_key") or m.get("model"),
                             "design": des, "N": len(cohort), "rep": m.get("rep"), "harness": m.get("harness_version"),
                             "task": r["task_id"], "correct": bool(r["correct"]), "regraded": regraded,
                             "grounded": g, "failure": fc, "lines_missing": ",".join(missing),
                             "lines_wrong": ",".join(line_wrong), "line_agents_all_right": not line_wrong and not missing,
                             "refs_used": r.get("refs_used", 0) or 0, "typed_bad_ids": len(typed_bad), "n_calls": n_calls,
                             "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                             "coordinator_input_tokens": r.get("coordinator_input_tokens"),
                             "sub_input_tokens": r.get("sub_input_tokens"), "latency_s": r["latency_s"],
                             "stopped": r.get("stopped_reason")})
    return pd.DataFrame(rows)


def load_ref(dirs):
    import analyze_p4_f1 as F
    df = F.load(dirs)
    return df[df.N.isin(SIZES)][["file", "model", "design", "N", "task", "correct", "grounded", "failure",
                                  "input_tokens", "output_tokens", "latency_s"]]


def _fisher_line(name, a, b, la, lb, alt):
    if not len(a) or not len(b):
        return f"- {name}: not enough data ({la} {len(a)}, {lb} {len(b)} questions)"
    if (a.all() and b.all()) or (not a.any() and not b.any()):
        return f"- {name}: {la} {a.sum()}/{len(a)} vs {lb} {b.sum()}/{len(b)}; both cells at the same bound, no difference"
    return (f"- {name}: {la} {a.sum()}/{len(a)} vs {lb} {b.sum()}/{len(b)}; "
            f"{'one-sided' if alt == 'greater' else 'two-sided'} Fisher p = {A.fisher(a, b, alt):.4f}")


def tests(e3, ref):
    L = ["## Pre-registered tests (E3)", ""]
    big = pd.concat([e3, ref], ignore_index=True)
    big = big[big.N.isin(SIZES)]
    R = big[big.design == "A3LM2R"].correct
    L.append(_fisher_line("H14 (split by line vs one agent, 64 and 128 welds)", R, big[big.design == "A1M2"].correct,
                          "A3LM2R", "A1M2", "greater"))
    for mdl, g in big.groupby("model"):
        a, b = g[g.design == "A3LM2R"].correct, g[g.design == "A1M2"].correct
        if len(a) and len(b):
            L.append(f"  - {mdl}: A3LM2R {a.sum()}/{len(a)} vs A1M2 {b.sum()}/{len(b)}")
    D = big[big.design == "A1M2D"].correct
    if len(R) and len(D):
        dd, lo, hi = A.newcombe(int(R.sum()), len(R), int(D.sum()), len(D))
        L.append(f"- H15 (split by line vs code decides): A3LM2R {R.sum()}/{len(R)} vs A1M2D {D.sum()}/{len(D)}; "
                 f"difference {dd:+.3f} (95% Newcombe CI {lo:+.3f} to {hi:+.3f})")
        L.append("  " + _fisher_line("two-sided Fisher", R, D, "A3LM2R", "A1M2D", "two-sided")[2:])
    s64 = big[big.N == 64]
    L.append(_fisher_line("H16 (split by line vs split by expert, 64 welds)", s64[s64.design == "A3LM2R"].correct,
                          s64[s64.design == "A3M2"].correct, "A3LM2R", "A3M2", "greater"))
    L.append(_fisher_line("H17 (references, secondary)", R, big[big.design == "A3LM2"].correct, "A3LM2R", "A3LM2", "greater"))
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    e3 = load_e3(a.runs)
    ref = load_ref(a.ref) if a.ref else pd.DataFrame(columns=["model", "design", "N", "correct"])
    os.makedirs(a.out, exist_ok=True)
    e3.to_csv(os.path.join(a.out, "p4_e3_questions.csv"), index=False)
    ref.to_csv(os.path.join(a.out, "p4_e3_reference_cells.csv"), index=False)
    dis = int((e3.correct != e3.regraded).sum()) if len(e3) else 0
    both = pd.concat([e3, ref], ignore_index=True)
    L = ["# P4 E3 analysis (team split by line)", "", f"E3 questions: {len(e3)}; harness re-grade disagreements: {dis}", "",
         "## Correct by model, design and N (E3 and reference cells)", "",
         both.groupby(["model", "design", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                    grounded=("grounded", "mean"), tokens=("input_tokens", "median"),
                                                    latency=("latency_s", "median")).reset_index().to_markdown(index=False),
         ""]
    if len(e3):
        L += ["## Correct by task and design (E3)", "",
              e3.pivot_table(index="design", columns="task", values="correct", aggfunc="mean").round(2).to_markdown(), "",
              "## Where the E3 errors arise", "", pd.crosstab([e3.design, e3.N], e3.failure).to_markdown(), "",
              f"Wrong answers with every needed line asked and every line answer right (merge errors): "
              f"{int((e3.failure == 'merge error').sum())}", "",
              "## Cost (median per question)", "",
              e3.groupby(["design", "N"]).agg(input_tokens=("input_tokens", "median"),
                                              coordinator=("coordinator_input_tokens", "median"),
                                              line_agents=("sub_input_tokens", "median"),
                                              latency_s=("latency_s", "median")).reset_index().to_markdown(index=False), ""]
        for des in ("A3LM2", "A3LM2R"):
            x = e3[e3.design == des]
            for base in ("A1M2", "A1M2D"):
                y = ref[ref.design == base] if len(ref) else ref
                if len(x) and len(y):
                    L.append(f"- {des} / {base} input-token ratio (sum over shared cells): "
                             f"{x.input_tokens.sum() / max(1, y[y.N.isin(x.N.unique())].input_tokens.sum()):.2f}")
        L.append("")
    L += tests(e3, ref)
    open(os.path.join(a.out, "p4_e3_report.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[-7:]))


if __name__ == "__main__":
    main()
