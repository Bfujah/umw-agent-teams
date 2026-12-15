"""P4 multi-line plant: welds, deployed experts, policy, answer keys and cohorts.
Single source of truth for the P4 harness and analysis (draft 1, 2026-10-26; choices marked CHOICE
are ours and are to be fixed in the pre-registration).

Lines (see expert_registry.json):
  L1 tensile line (200 welds, ids L1-8720 ... L1-8919)
  L2 Cu-Cu DOE line (237 welds, ids L2-<n>)
  L3 multi-material line (798 welds, ids L3-<mat>-<code>-<file>, e.g. L3-al-cu-01-17)
  L4 tool/surface line (268 cycles, ids L4-<cycle>)

Deployed experts (CHOICE): one model per check and line. On L3, Al-Al, Al-Cu and Cu-Al have their own
horn/anvil model; Cu-Cu is the plant's NEW material and only the plant-wide model trained on the other
three materials is deployed there, which the registry marks as out of domain.

Policy for each weld (CHOICE):
  1. ESCALATE if the unknown-fault check flags it (L1, L4); or the only deployed expert for a required
     check is out of its domain (L3 Cu-Cu); or a condition classifier's confidence is below 0.6.
  2. Otherwise, by line:
     L1: HOLD if the process check flags it; else the expected-cost rule on p = P(strength < 80 N):
         SHIP if p < 0.05, HOLD if p > 0.5, otherwise INSPECT (P3 E1 costs 20 / 2 / 1).
     L2: the same rule with p = P(strength < 50 N).
     L3: horn and anvil both new -> SHIP; exactly one worn -> INSPECT; both worn -> HOLD.
     L4: tool Damaged or surface Contaminated -> HOLD; tool Worn or surface Polished -> INSPECT;
         otherwise SHIP.
  Maintenance (L1, L3): replace the horn (anvil) if at least half of the line's listed welds are
  predicted to have a worn horn (anvil). L4: replace the tool if at least half are predicted not New.
Tool key: the policy applied to the deployed experts' outputs. Physical key: the same question
answered from the truth (measured strength below spec on L1/L2; true condition on L1/L3/L4); a weld
the tool key escalates has no physical decision of its own and is scored by its truth.
"""
from __future__ import annotations
import json, os, random
from functools import lru_cache
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P3T = os.environ.get("P4_P3_TABLES", os.path.join(HERE, "..", "p3_tools", "tables"))
P4T = os.environ.get("P4_TABLES", os.path.join(HERE, "tables"))
SPEC = {"L1": 80.0, "L2": 50.0}
P_SHIP_MAX, P_HOLD_MIN, CONF_MIN = 0.05, 0.5, 0.6
NEW_MATERIAL = "cu-cu"                     # CHOICE: L3 material without its own model
DECISIONS = ("SHIP", "HOLD", "INSPECT", "ESCALATE")
HA = {0: "new horn / new anvil", 1: "new horn / worn anvil", 2: "worn horn / new anvil", 3: "worn horn / worn anvil"}
CODE_HA = {"00": 0, "01": 1, "10": 2, "11": 3}           # digit 1 = horn, digit 2 = anvil (Meng et al.)


def _t(d, f):
    return pd.read_csv(os.path.join(d, f))


def _p_below(pred, residuals_others, spec):
    return float(np.mean(pred + residuals_others < spec))


@lru_cache(maxsize=None)
def welds() -> dict:
    W = {}
    # L1
    s = _t(P3T, "strength_200.csv").set_index("weld"); r = _t(P3T, "strength_range_200.csv").set_index("weld")
    res = _t(P3T, "residuals_200.csv").set_index("weld").residual_N
    ha = _t(P3T, "horn_anvil_200.csv").set_index("weld"); oo = _t(P3T, "ood_200.csv").set_index("weld")
    pr = _t(P3T, "process_200.csv").set_index("weld")
    for w in s.index:
        p = _p_below(float(s.loc[w, "pred_strength_N"]), res.drop(index=w).values, SPEC["L1"])
        W[f"L1-{w}"] = {"line": "L1", "material": None,
            "experts": {"strength_L1": {"pred_strength_N": round(float(s.loc[w, "pred_strength_N"]), 2),
                                        "low90_N": float(r.loc[w, "lo90"]), "high90_N": float(r.loc[w, "hi90"]),
                                        "p_below_spec": round(p, 3), "spec_N": SPEC["L1"]},
                        "hornanvil_L1": {"condition": HA[int(ha.loc[w, "pred_label"])], "confidence": float(ha.loc[w, "pred_conf"])},
                        "fault_L1": {"flag": bool(oo.loc[w, "unknown_calibrated"]), "score": float(oo.loc[w, "envelope_ratio"])},
                        "process_L1": {"flag": bool(pr.loc[w, "process_flag"]), "score": float(pr.loc[w, "max_abs_z"])}},
            "truth": {"strength_N": float(s.loc[w, "measured_uts_N"]), "condition": HA[int(ha.loc[w, "true_label"])]}}
    # L2
    c = _t(P3T, "cucu_237.csv").set_index("weld")
    for w in c.index:
        p = _p_below(float(c.loc[w, "pred_strength_N"]), c.residual_N.drop(index=w).values, SPEC["L2"])
        W[f"L2-{w}"] = {"line": "L2", "material": "cu-cu",
            "settings": {"pressure_psi": float(c.loc[w, "pressure"]), "amplitude_um": float(c.loc[w, "amplitude"]), "time_s": float(c.loc[w, "time"])},
            "experts": {"strength_L2": {"pred_strength_N": round(float(c.loc[w, "pred_strength_N"]), 2),
                                        "low90_N": float(c.loc[w, "lo90"]), "high90_N": float(c.loc[w, "hi90"]),
                                        "p_below_spec": round(p, 3), "spec_N": SPEC["L2"]}},
            "truth": {"strength_N": float(c.loc[w, "measured_N"])}}
    # L3
    l3 = _t(P4T, "l3_condition.csv")
    for _, x in l3.iterrows():
        mat = x.material; new = (mat == NEW_MATERIAL)
        tag = "cross" if new else "within"
        e = {"condition": HA[CODE_HA[str(x[f"cond_{tag}_pred"]).zfill(2)]], "confidence": float(x[f"cond_{tag}_conf"])}
        W[x.weld] = {"line": "L3", "material": mat,
            "experts": {("hornanvil_L3_cross" if new else "hornanvil_L3_within"): e},
            "truth": {"condition": HA[CODE_HA[str(x.true_code).zfill(2)]]}}
    # L4
    l4 = _t(P4T, "l4_condition.csv"); o4 = _t(P3T, "ood_270.csv").set_index("cycle")
    for _, x in l4.iterrows():
        W[x.weld] = {"line": "L4", "material": None,
            "experts": {"tool_L4": {"condition": x.tool_pred, "confidence": float(x.tool_conf)},
                        "surface_L4": {"condition": x.surface_pred, "confidence": float(x.surface_conf)},
                        "fault_L4": {"flag": bool(o4.loc[int(x.cycle), "unknown_all9_calibrated"]),
                                     "score": float(o4.loc[int(x.cycle), "envelope_ratio_all9"])}},
            "truth": {"tool": x.true_tool, "surface": x.true_surface}}
    return W


def in_domain(weld_id, expert_id) -> bool:
    """What the domain / reliability expert reports: is this deployed expert valid for this weld?"""
    w = welds()[weld_id]
    if expert_id == "hornanvil_L3_cross":
        return False                                   # trained on the other three materials only
    return expert_id.endswith("_" + w["line"]) or (expert_id == "hornanvil_L3_within" and w["line"] == "L3")


def _line_rule(line, s):
    """s: dict of states (from experts or from truth). Returns (decision, reasons)."""
    if line in ("L1", "L2"):
        if s.get("process_flag"):
            return "HOLD", ["process check"]
        p = s["p_below_spec"]
        if p < P_SHIP_MAX:
            return "SHIP", []
        return ("HOLD", ["strength"]) if p > P_HOLD_MIN else ("INSPECT", ["strength uncertain"])
    if line == "L3":
        c = s["condition"]; worn = ("worn horn" in c) + ("worn anvil" in c)
        return ("SHIP", []) if worn == 0 else (("INSPECT", ["one tool worn"]) if worn == 1 else ("HOLD", ["horn and anvil worn"]))
    if line == "L4":
        if s["tool"] == "Damaged" or s["surface"] == "Contaminated":
            return "HOLD", [r for r, b in (("tool damaged", s["tool"] == "Damaged"), ("surface contaminated", s["surface"] == "Contaminated")) if b]
        if s["tool"] == "Worn" or s["surface"] == "Polished":
            return "INSPECT", [r for r, b in (("tool worn", s["tool"] == "Worn"), ("surface polished", s["surface"] == "Polished")) if b]
        return "SHIP", []
    raise ValueError(line)


def decision(weld_id):
    """Tool key for one weld: (decision, reasons)."""
    w = welds()[weld_id]; E = w["experts"]; line = w["line"]
    esc = []
    for k, v in E.items():
        if k.startswith("fault_") and v["flag"]:
            esc.append("unknown fault")
        if not in_domain(weld_id, k):
            esc.append(f"{k} out of domain")
        if "confidence" in v and v["confidence"] < CONF_MIN:
            esc.append(f"{k} low confidence")
    if esc:
        return "ESCALATE", esc
    if line == "L1":
        s = {"process_flag": E["process_L1"]["flag"], "p_below_spec": E["strength_L1"]["p_below_spec"]}
    elif line == "L2":
        s = {"p_below_spec": E["strength_L2"]["p_below_spec"]}
    elif line == "L3":
        s = {"condition": next(v for k, v in E.items() if k.startswith("hornanvil"))["condition"]}
    else:
        s = {"tool": E["tool_L4"]["condition"], "surface": E["surface_L4"]["condition"]}
    return _line_rule(line, s)


def truth_decision(weld_id):
    """Physical key for one weld: the line rule on the truth (strength below spec -> HOLD, else SHIP)."""
    w = welds()[weld_id]; t = w["truth"]; line = w["line"]
    if line in ("L1", "L2"):
        return ("HOLD", ["strength"]) if t["strength_N"] < SPEC[line] else ("SHIP", [])
    if line == "L3":
        return _line_rule("L3", {"condition": t["condition"]})
    return _line_rule("L4", {"tool": t["tool"], "surface": t["surface"]})


def maintenance(cohort, line, use_truth=False):
    ws = [w for w in cohort if welds()[w]["line"] == line]
    if not ws:
        return "none listed"
    if line in ("L1", "L3"):
        def cond(w):
            W = welds()[w]
            return W["truth"]["condition"] if use_truth else next(v for k, v in W["experts"].items() if k.startswith("hornanvil"))["condition"]
        h = sum("worn horn" in cond(w) for w in ws) * 2 >= len(ws)
        a = sum("worn anvil" in cond(w) for w in ws) * 2 >= len(ws)
        return "both" if h and a else "horn" if h else "anvil" if a else "neither"
    if line == "L4":
        bad = sum((welds()[w]["truth"]["tool"] if use_truth else welds()[w]["experts"]["tool_L4"]["condition"]) != "New" for w in ws)
        return "replace tool" if bad * 2 >= len(ws) else "keep tool"
    return "not applicable"


def plan(cohort, key="tool"):
    f = decision if key == "tool" else truth_decision
    return {w: f(w)[0] for w in cohort}


def fmt_plan(p):
    return "; ".join(f"{d}: " + (", ".join(w for w in p if p[w] == d) or "none") for d in DECISIONS)


LINE_WEIGHTS = {"L1": 0.3, "L2": 0.2, "L3": 0.3, "L4": 0.2}   # CHOICE


def sample_cohort(n, seed):
    rng = random.Random(seed); W = welds(); out = []
    by = {L: sorted(w for w in W if W[w]["line"] == L) for L in LINE_WEIGHTS}
    k = {L: max(1, round(n * f)) for L, f in LINE_WEIGHTS.items()}
    while sum(k.values()) > n:
        k[max(k, key=k.get)] -= 1
    while sum(k.values()) < n:
        k[min(k, key=k.get)] += 1
    for L in LINE_WEIGHTS:
        out += rng.sample(by[L], k[L])
    rng.shuffle(out)
    return out


def cohort_ok(cohort):
    """Seed rule (CHOICE): every decision appears, at least one out-of-domain and one unknown-fault
    escalation, and every line appears."""
    P = {w: decision(w) for w in cohort}
    ds = {d for d, _ in P.values()}
    reasons = [r for _, rs in P.values() for r in rs]
    return (set(DECISIONS) <= ds and any("out of domain" in r for r in reasons)
            and any(r == "unknown fault" for r in reasons)
            and {welds()[w]["line"] for w in cohort} == set(LINE_WEIGHTS))


def first_seed(n, start=1):
    s = start
    while not cohort_ok(sample_cohort(n, s)):
        s += 1
    return s


def summary(cohort):
    tk, pk = plan(cohort, "tool"), plan(cohort, "physical")
    from collections import Counter
    return {"n": len(cohort), "tool_key": dict(Counter(tk.values())), "physical": dict(Counter(pk.values())),
            "agree_non_escalated": round(np.mean([tk[w] == pk[w] for w in cohort if tk[w] != "ESCALATE"]), 3)}


if __name__ == "__main__":
    W = welds(); from collections import Counter
    print("welds per line", Counter(w["line"] for w in W.values()))
    allp = {w: decision(w) for w in W}
    print("tool key, all welds:", Counter(d for d, _ in allp.values()))
    print("escalation reasons:", Counter(r for d, rs in allp.values() if d == "ESCALATE" for r in rs))
    for L in ("L1", "L2", "L3", "L4"):
        ws = [w for w in W if W[w]["line"] == L]
        print(L, "tool", Counter(allp[w][0] for w in ws), "physical", Counter(truth_decision(w)[0] for w in ws))
    for n in (16, 64, 128):
        s = first_seed(n); print("N", n, "seed", s, summary(sample_cohort(n, s)))
