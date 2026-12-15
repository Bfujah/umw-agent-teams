"""Tests for p4_plant.py (run: python -m pytest p4_tools/test_p4_plant.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p4_plant as P


def test_counts():
    W = P.welds()
    from collections import Counter
    assert Counter(w["line"] for w in W.values()) == {"L1": 200, "L2": 237, "L3": 798, "L4": 268}


def test_truth_never_in_expert_outputs():
    for wid, w in P.welds().items():
        for k, v in w["experts"].items():
            assert not any(b in f for f in v for b in ("measured", "true")), (wid, k)


def test_new_material_escalates():
    W = P.welds()
    cc = [w for w in W if W[w]["line"] == "L3" and W[w]["material"] == P.NEW_MATERIAL]
    assert len(cc) == 200 and all(P.decision(w)[0] == "ESCALATE" for w in cc)


def test_other_l3_materials_use_within_model():
    W = P.welds()
    for w in W:
        if W[w]["line"] == "L3" and W[w]["material"] != P.NEW_MATERIAL:
            assert list(W[w]["experts"]) == ["hornanvil_L3_within"] and P.in_domain(w, "hornanvil_L3_within")


def test_cost_rule_thresholds():
    assert P._line_rule("L2", {"p_below_spec": 0.04})[0] == "SHIP"
    assert P._line_rule("L2", {"p_below_spec": 0.5})[0] == "INSPECT"
    assert P._line_rule("L2", {"p_below_spec": 0.51})[0] == "HOLD"
    assert P._line_rule("L1", {"p_below_spec": 0.0, "process_flag": True})[0] == "HOLD"


def test_l3_l4_rules():
    assert P._line_rule("L3", {"condition": "new horn / new anvil"})[0] == "SHIP"
    assert P._line_rule("L3", {"condition": "worn horn / new anvil"})[0] == "INSPECT"
    assert P._line_rule("L3", {"condition": "worn horn / worn anvil"})[0] == "HOLD"
    assert P._line_rule("L4", {"tool": "New", "surface": "Clean"})[0] == "SHIP"
    assert P._line_rule("L4", {"tool": "Worn", "surface": "Clean"})[0] == "INSPECT"
    assert P._line_rule("L4", {"tool": "New", "surface": "Contaminated"})[0] == "HOLD"


def test_seed_rule_and_determinism():
    for n in (16, 64, 128):
        s = P.first_seed(n)
        a, b = P.sample_cohort(n, s), P.sample_cohort(n, s)
        assert a == b and len(set(a)) == n and P.cohort_ok(a)


def test_fmt_plan_roundtrip():
    c = P.sample_cohort(16, P.first_seed(16))
    txt = P.fmt_plan(P.plan(c))
    for d in P.DECISIONS:
        assert d + ":" in txt
