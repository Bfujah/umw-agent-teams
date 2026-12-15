"""analyze_p4.py -- P4 main study (multi-line plant; architecture x memory x critic).
Pre-registered in Claude outputs/P4/P4_PREREG.md.

USAGE  python analyze_p4.py --runs results/p4/P4_E0 [more folders] --out results/p4/analysis

Per question (one row per run x task):
  correct            exact match with the tool key (graded by the harness; re-graded here as a check)
  needed / reached   the (expert, weld) values the question needs (p4 plant rules) and the ones that
                     reached the answering agent:
                       A1-M1  query_expert results come back in the tool message -> reached
                       A1-M2  query_expert writes to the board; reached once read_board covers it
                       A3-M1  a sub-agent's value reached the coordinator if the weld id appears in the
                              sub-agent's reply
                       A3-M2  as A1-M2 (the sub-agents write, the coordinator reads)
  coverage, grounded = coverage == 1
  failure class (wrong answers, first that applies): format/budget; no tool calls; coordinator coverage
                     (A3: an expert never asked about a needed weld) or incomplete (A1); handoff (A3-M1:
                     retrieved by a sub-agent, absent from its reply) or unread board (M2: written but not
                     read); aggregation (every needed value reached, answer wrong)
  correct answers that are not grounded are labelled 'correct, ungrounded'
  critic: fired, fired on an answer that was already correct, changed correct -> wrong (pre-critic
          answer taken from the turn the critic answered, re-graded with the same check)
Hypotheses H1-H6 as registered.
"""
from __future__ import annotations
import argparse, glob, json, math, os, re, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
from p4_tools import p4_plant as PL                    # noqa: E402
import eval_harness_p4_v101 as H                         # noqa: E402

ESC = {"domain", "fault", "condition"}


def needed_pairs(task, cohort):
    W = PL.welds(); out = set()
    for w in cohort:
        line = W[w]["line"]; req = H.REQUIRED[line]
        if task in ("P4-plan", "P4-counts"):
            ex = req
        elif task == "P4-root-cause":
            ex = req & ESC
        elif task == "P4-maintenance":
            ex = {"condition"} if line in ("L1", "L3", "L4") else set()
        else:
            ex = set()
        out |= {(e, w) for e in ex}
    return out


def _ws(x, cohort):
    if x in (None, "listed", "all"):
        return list(cohort)
    if isinstance(x, str):
        return [s for s in re.split(r"[,\s]+", x) if s]
    return [str(s) for s in x] if isinstance(x, list) else []


def trace_pairs(r, cohort, arch, memory):
    """(retrieved, reached) sets of (expert, weld)."""
    retrieved, reached, board = set(), set(), set()
    for tc in r["tool_calls"]:
        nm, a, res = tc["name"], tc.get("input") or {}, tc.get("result") or {}
        if nm == "query_expert" and isinstance(res, dict) and "error" not in res:
            ex = a.get("expert"); ws = _ws(a.get("welds", "listed"), cohort)
            pairs = {(ex, w) for w in ws}
            retrieved |= pairs
            (reached if memory == "M1" else board).update(pairs)
        elif nm == "ask_expert":
            ex = a.get("expert"); sub = tc.get("sub_run") or {}
            got = set()
            for s in sub.get("tool_calls", []):
                if s["name"] == "query_expert" and "error" not in (s.get("result") or {}):
                    got |= {(ex, w) for w in _ws((s.get("input") or {}).get("welds", "listed"), cohort)}
            retrieved |= got
            if memory == "M1":
                reply = str(res.get("reply", "")) if isinstance(res, dict) else ""
                reached |= {(e, w) for e, w in got if re.search(re.escape(w) + r"(?![\w-])", reply)}
            else:
                board |= got
        elif nm == "read_board" and isinstance(res, dict) and "error" not in res:
            ws = _ws(a.get("welds", "listed"), cohort); exs = a.get("experts") or list(H.EXPERTS)
            reached |= {(e, w) for e in exs for w in ws if (e, w) in board}
    return retrieved, reached


def first_answer_before_critic(r):
    """The answer the critic responded to (first ANSWER line in the agent's turns), or None."""
    if not (r.get("critic") or {}).get("rejections"):
        return None
    for t in r.get("reasoning_trace", []):
        txt = t["text"].split("[response]")[-1]
        a = H.extract_answer(txt)
        if a is not None:
            return a
    return None


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "**", "*_r*.json"), recursive=True)):
            if f.endswith(".meta.json") or not os.path.exists(f + ".meta.json"):
                continue
            m = json.load(open(f + ".meta.json"))
            if m.get("substrate") != "plant":
                continue
            cohort = m["cohort"]; arch, mem, crit = m["arch"], m["memory"], bool(m["critic"])
            tasks = {t.task_id: t for t in H.build_tasks(cohort)}
            for r in json.load(open(f)):
                t = tasks[r["task_id"]]
                regraded = bool(t.check(r["final_answer"], t.expected)) if not str(r["final_answer"]).startswith(("AGENT_ERROR", "FORMAT_ERROR")) else False
                need = needed_pairs(r["task_id"], cohort)
                retrieved, reached = trace_pairs(r, cohort, arch, mem)
                cov = len(need & reached) / len(need) if need else 1.0
                n_calls = len(r["tool_calls"])
                if r["correct"]:
                    fc = "correct" if cov == 1 else "correct, ungrounded"
                elif r.get("stopped_reason") in ("format_error", "tool_budget_exhausted", "max_turns_reached"):
                    fc = "format/budget"
                elif n_calls == 0:
                    fc = "no tool calls"
                elif need - retrieved:
                    fc = "coordinator coverage" if arch == "A3" else "incomplete"
                elif need - reached:
                    fc = "handoff" if (arch == "A3" and mem == "M1") else ("unread board" if mem == "M2" else "incomplete")
                else:
                    fc = "aggregation"
                pre = first_answer_before_critic(r)
                pre_ok = (bool(t.check(pre, t.expected)) if pre is not None else None)
                rows.append({"file": os.path.relpath(f, HERE), "model": m.get("model_key") or m.get("model"),
                             "arch": arch, "memory": mem, "critic": crit,
                             "cell": f"{arch}{mem}{'C' if crit else ''}", "N": len(cohort), "rep": m.get("rep"),
                             "harness": m.get("harness_version"), "task": r["task_id"], "correct": bool(r["correct"]),
                             "regraded": regraded, "coverage": round(cov, 4), "grounded": cov == 1,
                             "failure": fc, "n_calls": n_calls,
                             "n_sub_runs": sum("sub_run" in tc for tc in r["tool_calls"]),
                             "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                             "coordinator_input_tokens": r.get("coordinator_input_tokens"),
                             "sub_input_tokens": r.get("sub_input_tokens"), "latency_s": r["latency_s"],
                             "stopped": r.get("stopped_reason"),
                             "critic_fired": int((r.get("critic") or {}).get("rejections", 0) > 0),
                             "critic_on_correct": (pre_ok is True), "critic_correct_to_wrong": (pre_ok is True and not r["correct"]),
                             "critic_wrong_to_correct": (pre_ok is False and r["correct"])})
    return pd.DataFrame(rows)


def fisher(a, b, alt):
    from scipy.stats import fisher_exact
    t = [[int(a.sum()), int(len(a) - a.sum())], [int(b.sum()), int(len(b) - b.sum())]]
    return fisher_exact(t, alternative=alt)[1]


def newcombe(k1, n1, k2, n2, z=1.959964):
    def w(k, n):
        p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return c - h, c + h
    p1, p2 = k1 / n1, k2 / n2; l1, u1 = w(k1, n1); l2, u2 = w(k2, n2); dd = p1 - p2
    return dd, dd - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), dd + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def logit_interaction(df, term):
    try:
        import statsmodels.formula.api as smf
        mdl = smf.logit(f"correct ~ {term}", data=df.assign(correct=df.correct.astype(int))).fit(disp=0)
        return mdl.params, mdl.conf_int()
    except Exception as e:  # noqa: BLE001
        return None, str(e)


def boot_diff_of_gaps(df, factor, a_levels, b_col, b_levels, n_boot=10000, seed=0):
    """Fallback when the logit fails or a cell is at 0% or 100%: (gap under b_levels[1]) - (gap under
    b_levels[0]), where gap = accuracy(factor=a_levels[1]) - accuracy(factor=a_levels[0]); 95% bootstrap CI,
    questions resampled within each of the four cells."""
    rng = np.random.default_rng(seed)
    cells = {(a, b): df[(df[factor] == a) & (df[b_col] == b)].correct.astype(int).values for a in a_levels for b in b_levels}
    if any(len(v) == 0 for v in cells.values()):
        return None
    def stat(c):
        g = [c[(a_levels[1], b)].mean() - c[(a_levels[0], b)].mean() for b in b_levels]
        return g[1] - g[0]
    est = stat(cells)
    bs = [stat({k: rng.choice(v, len(v)) for k, v in cells.items()}) for _ in range(n_boot)]
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def _degenerate(df, cols):
    g = df.groupby(cols).correct.mean()
    return bool(((g == 0) | (g == 1)).any())


def tests(df):
    L = ["## Pre-registered tests", ""]
    nc = df[~df.critic]
    m2, m1 = nc[nc.memory == "M2"].correct, nc[nc.memory == "M1"].correct
    if len(m2) and len(m1):
        L.append(f"- H1 pooled: M2 {m2.sum()}/{len(m2)} vs M1 {m1.sum()}/{len(m1)}; one-sided Fisher p = {fisher(m2, m1, 'greater'):.4f}")
    for a in ("A1", "A3"):
        x = nc[nc.arch == a]; b2, b1 = x[x.memory == "M2"].correct, x[x.memory == "M1"].correct
        if len(b2) and len(b1):
            L.append(f"- H1 {a}: M2 {b2.sum()}/{len(b2)} vs M1 {b1.sum()}/{len(b1)}; one-sided Fisher p = {fisher(b2, b1, 'greater'):.4f}")
    a3, a1 = df[df.cell == "A3M2"], df[df.cell == "A1M2"]
    if len(a3) and len(a1):
        d, lo, hi = newcombe(int(a3.correct.sum()), len(a3), int(a1.correct.sum()), len(a1))
        ratio = a3.input_tokens.sum() / max(1, a1.input_tokens.sum())
        L.append(f"- H2: A3M2 {a3.correct.sum()}/{len(a3)} vs A1M2 {a1.correct.sum()}/{len(a1)}; difference {d:+.3f} "
                 f"(95% CI {lo:+.3f} to {hi:+.3f}); input-token ratio A3M2/A1M2 = {ratio:.2f}")
    w = df[(~df.correct) & (df.arch == "A3") & (~df.critic)]
    h1 = w[w.memory == "M1"].failure.isin(["handoff", "coordinator coverage"])
    h2 = w[w.memory == "M2"].failure.isin(["handoff", "coordinator coverage"])
    if len(h1) and len(h2):
        L.append(f"- H3: handoff or coordinator coverage among wrong A3 answers: M1 {h1.sum()}/{len(h1)} vs M2 {h2.sum()}/{len(h2)}; "
                 f"one-sided Fisher p = {fisher(h1, h2, 'greater'):.4f}")
    elif len(h1):
        L.append(f"- H3: A3M1 wrong answers that are handoff or coordinator coverage: {h1.sum()}/{len(h1)}; no wrong A3M2 answers")
    for a in ("A1", "A3"):
        c, n = df[df.cell == f"{a}M2C"], df[df.cell == f"{a}M2"]
        if len(c) and len(n):
            L.append(f"- H4 {a}: critic {c.correct.sum()}/{len(c)} vs no critic {n.correct.sum()}/{len(n)}; two-sided Fisher p = "
                     f"{fisher(c.correct, n.correct, 'two-sided'):.4f}; critic fired {int(c.critic_fired.sum())}, on already-correct "
                     f"answers {int(c.critic_on_correct.sum())}, correct->wrong {int(c.critic_correct_to_wrong.sum())}, "
                     f"wrong->correct {int(c.critic_wrong_to_correct.sum())}")
    x = nc[nc.model.isin(["qwen3.5-4b@long", "gpt-oss-120b@long"])].assign(
        large=lambda d: (d.model == "gpt-oss-120b@long").astype(int), board=lambda d: (d.memory == "M2").astype(int))
    if x.large.nunique() == 2 and x.board.nunique() == 2:
        p, ci = (None, "a cell at 0% or 100%") if _degenerate(x, ["large", "board"]) else logit_interaction(x, "large * board")
        if p is not None:
            L.append(f"- H5: model x memory interaction (logit) = {p['large:board']:+.3f} (95% CI {ci.loc['large:board', 0]:+.3f} to "
                     f"{ci.loc['large:board', 1]:+.3f}); prediction: negative (gap smaller under M2)")
        else:
            b = boot_diff_of_gaps(x, "large", [0, 1], "board", [0, 1])
            L.append(f"- H5 (bootstrap fallback, {ci}): (gpt-oss minus Qwen3.5-4B gap under M2) minus (gap under M1) = "
                     f"{b[0]:+.3f} (95% CI {b[1]:+.3f} to {b[2]:+.3f}); prediction: negative")
    y = nc.assign(log2N=np.log2(nc.N), board=(nc.memory == "M2").astype(int))
    if y.N.nunique() > 1 and y.board.nunique() == 2:
        p, ci = (None, "a cell at 0% or 100%") if _degenerate(y, ["N", "board"]) else logit_interaction(y, "log2N * board")
        if p is not None:
            L.append(f"- H6: log2 N slope (M1) = {p['log2N']:+.3f} (95% CI {ci.loc['log2N', 0]:+.3f} to {ci.loc['log2N', 1]:+.3f}); "
                     f"N x memory interaction = {p['log2N:board']:+.3f} (95% CI {ci.loc['log2N:board', 0]:+.3f} to "
                     f"{ci.loc['log2N:board', 1]:+.3f}); prediction: slope < 0, interaction > 0")
        else:
            lo_n, hi_n = int(y.N.min()), int(y.N.max())
            b = boot_diff_of_gaps(y, "N", [hi_n, lo_n], "board", [1, 0])
            L.append(f"- H6 (bootstrap fallback, {ci}): (drop from N={lo_n} to N={hi_n} under M1) minus (drop under M2) = "
                     f"{b[0]:+.3f} (95% CI {b[1]:+.3f} to {b[2]:+.3f}); prediction: positive" if b else "- H6: not estimable")
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    df = load(a.runs)
    os.makedirs(a.out, exist_ok=True)
    df.to_csv(os.path.join(a.out, "p4_questions.csv"), index=False)
    L = ["# P4 analysis", "", f"Questions: {len(df)} (runs: {df.file.nunique()}); harness re-grade disagreements: "
         f"{int((df.correct != df.regraded).sum())}", ""]
    acc = df.groupby(["model", "cell", "N"]).agg(correct=("correct", "sum"), n=("correct", "size"),
                                                  grounded=("grounded", "mean"), tokens=("input_tokens", "mean"),
                                                  latency=("latency_s", "mean")).reset_index()
    L += ["## Correct by model, cell and N", "", acc.round(3).to_markdown(index=False), ""]
    L += ["## Correct by task and cell", "", df.pivot_table(index="cell", columns="task", values="correct", aggfunc="mean").round(2).to_markdown(), ""]
    L += ["## Answer classes", "", df.groupby(["cell", "failure"]).size().unstack(fill_value=0).to_markdown(), ""]
    L += tests(df)
    open(os.path.join(a.out, "p4_report.md"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
