"""Offline tests for eval_harness_p4_v140.py with scripted models (no server).
Run from the umw_agentic folder: PYTHONPATH=. python -m pytest -q scripts/p4_tests/test_v100.py

The scripted 'oracle' agent decides only from what the tools returned to it (tool messages, the
board, or sub-agent replies), so a pass shows that every design delivers enough information to
reach the tool key, and that the key, parsing and grading agree."""
import json, os, re, sys, types, itertools
import pytest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
import eval_harness_p4_v140 as H   # noqa: E402
from p4_tools import p4_plant as PL  # noqa: E402

_ids = itertools.count()


def _tc(name, args):
    return types.SimpleNamespace(id=f"c{next(_ids)}", function=types.SimpleNamespace(name=name, arguments=json.dumps(args)))


def _resp(content="", tcs=None):
    msg = types.SimpleNamespace(content=content, tool_calls=tcs or None, model_extra={})
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")],
                                 usage=types.SimpleNamespace(prompt_tokens=100, completion_tokens=10))


# ---------------- oracle reasoning from tool outputs only
def decide(rows):
    """rows: {weld: {expert: output dict}} -> (plan, reasons)"""
    plan, reasons = {}, {}
    for w, e in rows.items():
        line = e["domain"]["line"] if "line" in e["domain"] else w[:2]
        rs = []
        if e.get("fault", {}).get("unknown_fault"):
            rs.append("unknown fault")
        if any(not m["in_domain"] for m in e["domain"]["models"]):
            rs.append("out of domain")
        c = e.get("condition", {})
        if any(c.get(k, 1) < 0.6 for k in ("confidence", "tool_confidence", "surface_confidence")):
            rs.append("low confidence")
        if rs:
            plan[w], reasons[w] = "ESCALATE", sorted(set(rs)); continue
        if line in ("L1", "L2"):
            if e.get("fault", {}).get("process_flag"):
                plan[w] = "HOLD"; continue
            p = e["strength"]["p_below_spec"]
            plan[w] = "SHIP" if p < 0.05 else "HOLD" if p > 0.5 else "INSPECT"
        elif line == "L3":
            n = ("worn horn" in c["horn_anvil"]) + ("worn anvil" in c["horn_anvil"])
            plan[w] = ["SHIP", "INSPECT", "HOLD"][n]
        else:
            if c["tool"] == "Damaged" or c["surface"] == "Contaminated":
                plan[w] = "HOLD"
            elif c["tool"] == "Worn" or c["surface"] == "Polished":
                plan[w] = "INSPECT"
            else:
                plan[w] = "SHIP"
    return plan, reasons


def answer_for(question, rows, cohort):
    plan, reasons = decide(rows)
    if "How many welds get each decision" in question:
        from collections import Counter
        c = Counter(plan.values()); return "ANSWER: " + "; ".join(f"{d}: {c.get(d, 0)}" for d in H.DECISIONS)
    if "give the reason or reasons" in question:
        esc = [w for w in cohort if plan[w] == "ESCALATE"]
        return "ANSWER: " + ("; ".join(f"{w}: {', '.join(reasons[w])}" for w in esc) or "none")
    if "Maintenance:" in question:
        parts = []
        for L in ("L1", "L3", "L4"):
            ws = [w for w in cohort if w.startswith(L)]
            if not ws:
                continue
            if L == "L4":
                bad = sum(rows[w]["condition"]["tool"] != "New" for w in ws)
                parts.append(f"L4: {'replace tool' if bad * 2 >= len(ws) else 'keep tool'}")
            else:
                h = sum("worn horn" in rows[w]["condition"]["horn_anvil"] for w in ws) * 2 >= len(ws)
                a = sum("worn anvil" in rows[w]["condition"]["horn_anvil"] for w in ws) * 2 >= len(ws)
                parts.append(f"{L}: {'both' if h and a else 'horn' if h else 'anvil' if a else 'neither'}")
        return "ANSWER: " + "; ".join(parts)
    return "ANSWER: " + PL.fmt_plan({w: plan[w] for w in cohort})


def _rows_from_tool_msgs(messages):
    rows = {}
    for m in messages:
        if m.get("role") != "tool":
            continue
        r = json.loads(m["content"])
        for x in r.get("rows", []):
            if "expert" in r:
                rows.setdefault(x["weld"], {})[r["expert"]] = x
            else:   # read_board
                for ex in H.EXPERTS:
                    if isinstance(x.get(ex), dict):
                        rows.setdefault(x["weld"], {})[ex] = {**x[ex], "line": x["line"]}
        if "reply" in r and r["reply"] and r["reply"] != "done":
            for line in r["reply"].splitlines():
                line = line.strip()
                if line.startswith("{"):
                    x = json.loads(line); rows.setdefault(x["weld"], {})[r["expert"]] = x
    return rows


class Oracle:
    """Scripted model. mode: 'perfect' or 'drop' (omits the first listed weld from the plan once)."""
    def __init__(self, mode="perfect"):
        self.mode = mode; self.dropped = False
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        msgs = kw["messages"]; tools = {t["function"]["name"] for t in kw["tools"]}
        user = msgs[1]["content"]; done = [m for m in msgs if m.get("role") == "tool"]
        if "expert agent" in user:                       # sub-agent
            if not done:
                return _resp("", [_tc("query_expert", {"welds": "listed"})])
            r = json.loads(done[-1]["content"])
            if "rows" in r:
                return _resp("ANSWER:\n" + "\n".join(json.dumps(x) for x in r["rows"]))
            return _resp(f"ANSWER: done, {r['stored_on_board']}")
        cohort = re.search(r"Welds to consider: (.*?)\.\n", user).group(1).split(", ")
        call = "query_expert" if "query_expert" in tools else "ask_expert"
        n_ex = sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls")
                   for tc in m["tool_calls"] if tc["function"]["name"] == call)
        if n_ex < len(H.EXPERTS):
            return _resp("", [_tc(call, {"expert": ex, "welds": "listed"}) for ex in H.EXPERTS])
        if "read_board" in tools and not any(json.loads(m["content"]).get("rows") and "domain" in json.loads(m["content"])["rows"][0]
                                             for m in done if "rows" in json.loads(m["content"])):
            return _resp("", [_tc("read_board", {"welds": "listed"})])
        rows = _rows_from_tool_msgs(msgs)
        ans = answer_for(user, rows, cohort)
        if self.mode == "drop" and not self.dropped and ans.startswith("ANSWER: SHIP"):
            self.dropped = True
            ans = ans.replace(cohort[0] + ", ", "").replace(", " + cohort[0], "").replace(cohort[0], "")
        return _resp(ans)


def setup(arch, memory, critic=False):
    H.ARCH, H.MEMORY, H.CRITIC = arch, memory, critic
    H.SAMPLING = {}; H.KEEP_REASONING = False; H.FORMAT_RETRIES = 0
    if hasattr(H, "BOARD_EXTRA"):
        H.BOARD_EXTRA = "none"
    H.LINE_REFS = False


@pytest.mark.parametrize("arch,memory", [("A1", "M1"), ("A1", "M2"), ("A3", "M1"), ("A3", "M2")])
@pytest.mark.parametrize("n", [16, 64])
def test_perfect_oracle_gets_tool_key(arch, memory, n):
    setup(arch, memory)
    cohort = PL.sample_cohort(n, PL.first_seed(n))
    res = H.run(Oracle(), "scripted", cohort, (20, 30))
    assert [r["task_id"] for r in res] == ["P4-plan", "P4-counts", "P4-root-cause", "P4-maintenance"]
    assert all(r["correct"] for r in res), [(r["task_id"], r["final_answer"][:200], r["expected_answer"][:200]) for r in res if not r["correct"]]


def test_a3_logs_sub_runs_and_tokens():
    setup("A3", "M1")
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    r = H.run(Oracle(), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    subs = [tc for tc in r["tool_calls"] if "sub_run" in tc]
    assert len(subs) == 4 and all(tc["sub_run"]["role"].startswith("sub:") for tc in subs)
    assert r["sub_input_tokens"] > 0 and r["input_tokens"] == r["coordinator_input_tokens"] + r["sub_input_tokens"]


def test_truth_never_reaches_agent():
    setup("A1", "M1")
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    ctx = H.Ctx(cohort=cohort)
    for ex in H.EXPERTS:
        txt = json.dumps(H.tool_query_expert(ctx, ex, "listed"))
        assert "measured" not in txt and "truth" not in txt and "strength_N\"" not in txt.replace("pred_strength_N", "")


def test_out_of_domain_only_visible_in_domain_expert():
    setup("A1", "M1")
    W = PL.welds()
    w = next(x for x in W if W[x]["line"] == "L3" and W[x]["material"] == PL.NEW_MATERIAL)
    assert "in_domain" not in json.dumps(H.expert_output("condition", w))
    d = H.expert_output("domain", w)
    assert d["models"] == [{"model": "hornanvil_L3_cross", "in_domain": False}]


def test_critic_catches_missing_weld_once():
    setup("A1", "M2", critic=True)
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    r = H.run(Oracle("drop"), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    assert r["critic"]["rejections"] == 1 and r["correct"]


def test_critic_off_lets_missing_weld_through():
    setup("A1", "M2", critic=False)
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    r = H.run(Oracle("drop"), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    assert not r["correct"]


def test_board_only_in_m2():
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    setup("A1", "M1"); assert H.run(Oracle(), "s", cohort, (20, 30), only={"P4-plan"})[0]["board"] is None
    setup("A1", "M2"); b = H.run(Oracle(), "s", cohort, (20, 30), only={"P4-plan"})[0]["board"]
    assert set(b) == set(cohort) and all(H.required_board(w) <= set(b[w]) for w in cohort)


def test_cli_writes_json_meta_trace(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OpenAI", lambda **kw: Oracle())
    out = tmp_path / "run.json"
    H.main(["--dataset", ".", "--model", "local", "--base-url", "http://127.0.0.1:8080/v1", "--arch", "A3",
            "--memory", "M2", "--critic", "on", "--cohort-size", "16", "--seed", "1", "--temperature", "1.0",
            "--save-json", str(out), "--save-trace", str(tmp_path / "run.md"), "--design", "A3M2C"])
    res = json.loads(out.read_text()); meta = json.loads((tmp_path / "run.json.meta.json").read_text())
    assert len(res) == 4 and all(r["correct"] for r in res)
    assert meta["arch"] == "A3" and meta["memory"] == "M2" and meta["critic"] is True and meta["cohort_seed"] == PL.first_seed(16)
    assert (tmp_path / "run.md").exists()


def test_critic_requires_m2():
    with pytest.raises(SystemExit):
        H.main(["--dataset", ".", "--model", "m", "--memory", "M1", "--critic", "on"])


def test_rootcause_critic_does_not_require_strength():
    setup("A1", "M2", critic=True)
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    ctx = H.Ctx(cohort=cohort)
    for ex in ("domain", "fault", "condition"):
        H.tool_query_expert(ctx, ex, "listed")
    rc = PL.decision
    esc = [w for w in cohort if rc(w)[0] == "ESCALATE"]
    reasons = {w: sorted({c for c in H.REASON_CATS if any(c in r for r in rc(w)[1])}) for w in esc}
    ans = "; ".join(f"{w}: {', '.join(r)}" for w, r in reasons.items())
    assert H.make_critic(ctx, "rootcause")(ans) is None          # strength not needed
    assert H.make_critic(ctx, "plan")(PL.fmt_plan(PL.plan(cohort))) is not None   # plan still needs strength


def test_required_board_by_kind():
    W = PL.welds()
    l1 = next(w for w in W if W[w]["line"] == "L1"); l2 = next(w for w in W if W[w]["line"] == "L2")
    assert H.required_board(l1, "plan") == {"domain", "fault", "condition", "strength"}
    assert H.required_board(l1, "rootcause") == {"domain", "fault", "condition"}
    assert H.required_board(l2, "rootcause") == {"domain"}


# ======================= E2 (v1.1.0) tests =======================
class DecisionOracle:
    """Scripted agent for --board-extra decisions: uses select_welds / maintenance_tally and answers by reference."""
    def __init__(self, by_reference=True):
        self.by_ref = by_reference
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        msgs = kw["messages"]; user = msgs[1]["content"]
        done = [json.loads(m["content"]) for m in msgs if m.get("role") == "tool"]
        cohort = re.search(r"Welds to consider: (.*?)\.\n", user).group(1).split(", ")
        if "Maintenance:" in user:
            lines = [L for L in ("L1", "L3", "L4") if any(w.startswith(L + "-") for w in cohort)]
            if len(done) < len(lines):
                return _resp("", [_tc("maintenance_tally", {"line": L}) for L in lines])
            parts = []
            for t in done:
                if t["line"] == "L4":
                    parts.append(f"L4: {'replace tool' if t['at_least_half_not_new'] else 'keep tool'}")
                else:
                    h, a = t["horn_at_least_half"], t["anvil_at_least_half"]
                    parts.append(f"{t['line']}: {'both' if h and a else 'horn' if h else 'anvil' if a else 'neither'}")
            return _resp("ANSWER: " + "; ".join(parts))
        if not done:
            return _resp("", [_tc("select_welds", {"decision": d}) for d in H.DECISIONS])
        sel = {d: t for d, t in zip(H.DECISIONS, done[:4])}
        if "How many welds get each decision" in user:
            return _resp("ANSWER: " + "; ".join(f"{d}: {sel[d]['count']}" for d in H.DECISIONS))
        if "give the reason or reasons" in user:
            if len(done) == 4:
                return _resp("", [_tc("read_board", {"welds": sel["ESCALATE"]["welds"] or "listed", "experts": ["decision"]})])
            rows = done[4]["rows"]
            parts = [f"{r['weld']}: {', '.join(r['decision']['reasons'])}" for r in rows if r["decision"]["decision"] == "ESCALATE"]
            return _resp("ANSWER: " + ("; ".join(parts) or "none"))
        if self.by_ref:
            return _resp("ANSWER: " + "; ".join(f"{d}: @{sel[d]['result_id']}" for d in H.DECISIONS))
        return _resp("ANSWER: " + "; ".join(f"{d}: " + (", ".join(sel[d]["welds"]) or "none") for d in H.DECISIONS))


def setup_e2(extra):
    setup("A1", "M2"); H.BOARD_EXTRA = extra


@pytest.mark.parametrize("n", [16, 32, 64, 128])
@pytest.mark.parametrize("by_ref", [True, False])
def test_decisions_oracle_gets_tool_key(n, by_ref):
    setup_e2("decisions")
    cohort = PL.sample_cohort(n, PL.first_seed(n))
    res = H.run(DecisionOracle(by_ref), "scripted", cohort, (20, 30))
    assert all(r["correct"] for r in res), [(r["task_id"], r["final_answer"][:150]) for r in res if not r["correct"]]
    plan = res[0]
    assert (plan["refs_used"] == 4) == by_ref and plan["board_extra"] == "decisions"
    assert plan["code_ms_per_weld"] is not None
    H.BOARD_EXTRA = "none"


def test_decision_board_matches_tool_key_and_hides_truth():
    setup_e2("decisions")
    cohort = PL.sample_cohort(128, PL.first_seed(128)); ctx = H.Ctx(cohort=cohort); H.prefill_board(ctx)
    assert {w: ctx.board[w]["decision"]["decision"] for w in cohort} == PL.plan(cohort, "tool")
    txt = json.dumps(ctx.board)
    assert "truth" not in txt and "measured" not in txt
    H.BOARD_EXTRA = "none"


def test_flags_written_when_escalation_experts_present():
    setup_e2("flags")
    cohort = PL.sample_cohort(64, PL.first_seed(64)); ctx = H.Ctx(cohort=cohort)
    H.tool_query_expert(ctx, "domain", "listed")
    assert not any("flags" in ctx.board[w] for w in cohort if PL.welds()[w]["line"] in ("L1", "L3", "L4"))
    assert all("flags" in ctx.board[w] for w in cohort if PL.welds()[w]["line"] == "L2")
    H.tool_query_expert(ctx, "fault", "listed"); H.tool_query_expert(ctx, "condition", "listed")
    for w in cohort:
        assert ctx.board[w]["flags"]["escalate"] == (PL.decision(w)[0] == "ESCALATE")
    low = [w for w in cohort if ctx.board[w]["flags"]["reasons"] == ["low confidence"]]
    assert low, "the 64-weld cohort has low-confidence welds"
    rb = H.tool_read_board(ctx, "listed", ["flags"])
    assert all("flags" in r for r in rb["rows"])
    H.BOARD_EXTRA = "none"


@pytest.mark.parametrize("n", [16, 128])
def test_flags_design_perfect_oracle(n):
    setup_e2("flags")
    cohort = PL.sample_cohort(n, PL.first_seed(n))
    res = H.run(Oracle(), "scripted", cohort, (20, 30))
    assert all(r["correct"] for r in res)
    H.BOARD_EXTRA = "none"


def test_expand_refs_unknown_and_empty():
    ctx = H.Ctx(cohort=["L1-8720"]); ctx.results = {"R1": ["L1-8720", "L2-1"], "R2": []}
    assert H.expand_refs("SHIP: @R1; HOLD: @R2; INSPECT: @R9", ctx) == "SHIP: L1-8720, L2-1; HOLD: none; INSPECT: @R9"


def test_cli_board_extra_rules_and_meta(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(H, "OpenAI", lambda **kw: (seen.update(kw), DecisionOracle())[1])
    out = tmp_path / "r.json"
    H.main(["--dataset", ".", "--model", "local", "--arch", "A1", "--memory", "M2", "--board-extra", "decisions",
            "--cohort-size", "128", "--seed", "1", "--save-json", str(out), "--design", "A1M2D"])
    meta = json.loads((tmp_path / "r.json.meta.json").read_text())
    assert meta["board_extra"] == "decisions" and meta["harness_version"] == "1.4.0" and seen["timeout"] == 3600
    assert all(r["correct"] for r in json.loads(out.read_text()))
    H.BOARD_EXTRA = "none"
    for bad in (["--arch", "A3", "--memory", "M2"], ["--arch", "A1", "--memory", "M1"],
                ["--arch", "A1", "--memory", "M2", "--critic", "on"]):
        with pytest.raises(SystemExit):
            H.main(["--dataset", ".", "--model", "m", "--board-extra", "flags"] + bad)
    H.BOARD_EXTRA = "none"


def test_v111_decision_default_and_plan_sentence():
    setup_e2("decisions")
    cohort = PL.sample_cohort(16, PL.first_seed(16)); ctx = H.Ctx(cohort=cohort); H.prefill_board(ctx)
    rows = H.tool_read_board(ctx)["rows"]
    assert all(set(r) == {"weld", "line", "decision"} for r in rows)
    assert "@R1" in H.build_tasks(cohort)[0].question
    H.BOARD_EXTRA = "none"
    assert "@R1" not in H.build_tasks(cohort)[0].question


def test_v112_echoes_thought_signature():
    """A tool call carrying provider extra fields (Gemini 3 thought signature) is sent back unchanged."""
    setup("A1", "M2")
    sent = []
    class Sig:
        def __init__(self):
            self.n = 0
            self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))
        def create(self, **kw):
            sent.append(json.loads(json.dumps(kw["messages"], default=str))); self.n += 1
            if self.n == 1:
                tc = _tc("query_expert", {"expert": "domain", "welds": "listed"})
                tc.model_extra = {"extra_content": {"google": {"thought_signature": "SIG123"}}}
                return _resp("", [tc])
            return _resp("ANSWER: none")
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    H.run(Sig(), "scripted", cohort, (20, 30), only={"P4-plan"})
    am = [m for m in sent[1] if m.get("role") == "assistant"][0]
    assert am["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "SIG123"}}
    # without extra fields nothing is added
    am0 = [m for m in sent[0] if m.get("role") == "assistant"]
    assert am0 == []


# ======================= E3 (v1.2.0) tests: line split =======================
class LineOracle:
    """Scripted model for --arch A3L. Line agents behave as the perfect Oracle on their own welds.
    The coordinator asks every line, then merges the line answers (by reference when ids are given).
    skip: a line the coordinator never asks. wrong_line: a line whose agent drops its first weld from the plan."""
    def __init__(self, skip=None, wrong_line=None, by_reference=True):
        self.skip, self.wrong, self.by_ref = skip, wrong_line, by_reference
        self.line = Oracle()
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        msgs = kw["messages"]; user = msgs[1]["content"]
        tools = {t["function"]["name"] for t in kw["tools"]}
        if user.startswith("You are the line agent for"):
            L = user[27:29]
            r = self.line.create(**kw)
            m = r.choices[0].message
            if self.wrong == L and not m.tool_calls and (m.content or "").startswith("ANSWER: SHIP"):
                cohort = re.search(r"Welds to consider: (.*?)\.\n", user).group(1).split(", ")
                m.content = m.content.replace(cohort[0] + ", ", "").replace(", " + cohort[0], "").replace(cohort[0], "")
            return r
        assert "ask_line" in tools and "query_expert" not in tools
        cohort = re.search(r"Welds to consider: (.*?)\.\n", user).group(1).split(", ")
        lines = [L for L in H.LINES if any(w.startswith(L + "-") for w in cohort) and L != self.skip]
        done = [json.loads(m["content"]) for m in msgs if m.get("role") == "tool"]
        if not done:
            return _resp("", [_tc("ask_line", {"line": L}) for L in lines])
        got = {d["line"]: d for d in done}
        if "How many welds get each decision" in user:
            from collections import Counter
            c = Counter()
            for d in got.values():
                for lab, body in H.parse_groups(d["answer"], H.DECISIONS).items():
                    c[lab] += int(re.findall(r"\d+", body)[0])
            return _resp("ANSWER: " + "; ".join(f"{x}: {c.get(x, 0)}" for x in H.DECISIONS))
        if "Maintenance:" in user:
            parts = [p.strip() for d in got.values() if d["line"] != "L2" for p in d["answer"].split(";")]
            return _resp("ANSWER: " + "; ".join(parts))
        if "give the reason or reasons" in user:
            if self.by_ref and all("result_ids" in d for d in got.values()):
                return _resp("ANSWER: " + "; ".join("@" + d["result_ids"]["result_id"] for d in got.values()))
            parts = [d["answer"] for d in got.values() if d["answer"].strip().lower() != "none"]
            return _resp("ANSWER: " + ("; ".join(parts) or "none"))
        if self.by_ref and all("result_ids" in d for d in got.values()):
            return _resp("ANSWER: " + "; ".join(
                f"{x}: " + ", ".join("@" + d["result_ids"][x]["result_id"] for d in got.values()) for x in H.DECISIONS))
        merged = {x: [] for x in H.DECISIONS}
        for d in got.values():
            for w, lab in H.parse_plan(d["answer"]).items():
                merged[lab].append(w)
        return _resp("ANSWER: " + "; ".join(f"{x}: " + (", ".join(merged[x]) or "none") for x in H.DECISIONS))


def setup_e3(refs):
    setup("A3L", "M2"); H.LINE_REFS = refs


@pytest.mark.parametrize("n", [16, 64, 128])
@pytest.mark.parametrize("refs", [True, False])
def test_line_split_oracle_gets_tool_key(n, refs):
    setup_e3(refs)
    cohort = PL.sample_cohort(n, PL.first_seed(n))
    res = H.run(LineOracle(by_reference=refs), "scripted", cohort, (20, 30))
    assert all(r["correct"] for r in res), [(r["task_id"], r["final_answer"][:200]) for r in res if not r["correct"]]
    present = {PL.welds()[w]["line"] for w in cohort}
    for r in res:
        assert set(r["lines_asked"]) == present and r["line_refs"] == refs
        assert all(v["correct"] for v in r["line_answers"].values())
        assert r["sub_input_tokens"] > 0 and r["input_tokens"] == r["coordinator_input_tokens"] + r["sub_input_tokens"]
    plan, rc = res[0], res[2]
    assert (plan["refs_used"] > 0) == refs and (rc["refs_used"] > 0) == refs
    assert all(H.required_board(w) <= set(plan["board"][w]) for w in cohort)
    H.LINE_REFS = False


def test_line_agent_only_sees_its_line():
    setup_e3(False)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    seen = []
    class Spy(LineOracle):
        def create(self, **kw):
            u = kw["messages"][1]["content"]
            if u.startswith("You are the line agent for"):
                seen.append((u[27:29], re.search(r"Welds to consider: (.*?)\.\n", u).group(1).split(", ")))
            return super().create(**kw)
    H.run(Spy(), "scripted", cohort, (20, 30), only={"P4-plan"})
    W = PL.welds()
    assert {L for L, _ in seen} == {"L1", "L2", "L3", "L4"}
    for L, ws in seen:
        assert ws == [w for w in cohort if W[w]["line"] == L]
    ctx = H.Ctx(cohort=cohort, task_id="P4-plan")
    l1 = [w for w in cohort if W[w]["line"] == "L1"]; l3 = [w for w in cohort if W[w]["line"] == "L3"]
    assert H._limit(l1, "listed") == (l1, None)
    out, err = H._limit(l1, [l3[0]])
    assert out is None and "not on your line" in err


def test_line_agent_question_has_no_ref_sentence_and_names_line():
    setup_e3(True)
    cohort = PL.sample_cohort(16, PL.first_seed(16))
    coord = H.build_tasks(cohort)
    line = H.build_tasks(cohort[:3], coordinator=False)
    assert "ask_line" in coord[0].question and "ask_line" in coord[2].question
    assert "ask_line" not in coord[1].question and "ask_line" not in coord[3].question
    assert all("ask_line" not in t.question and "@R1" not in t.question for t in line)
    setup_e3(False)
    assert all("ask_line" not in t.question for t in H.build_tasks(cohort))
    H.LINE_REFS = False


def test_skipped_line_is_wrong_and_logged():
    setup_e3(True)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    r = H.run(LineOracle(skip="L4"), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    assert not r["correct"] and "L4" not in r["lines_asked"] and all(v["correct"] for v in r["line_answers"].values())
    H.LINE_REFS = False


@pytest.mark.parametrize("refs", [True, False])
def test_wrong_line_agent_is_localized(refs):
    setup_e3(refs)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    r = H.run(LineOracle(wrong_line="L3", by_reference=refs), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    la = r["line_answers"]
    assert not r["correct"] and la["L3"]["correct"] is False and all(la[L]["correct"] for L in ("L1", "L2", "L4"))
    H.LINE_REFS = False


def test_l2_maintenance_and_empty_line():
    setup_e3(False)
    W = PL.welds()
    cohort = [w for w in PL.sample_cohort(16, PL.first_seed(16)) if W[w]["line"] in ("L1", "L2")]
    ctx = H.Ctx(cohort=cohort, task_id="P4-maintenance")
    assert H._line_agent(None, "m", ctx, "L2")["answer"] == "maintenance does not apply to L2"
    assert H._line_agent(None, "m", ctx, "L3") == {"line": "L3", "n_welds": 0, "answer": "no listed welds on this line"}
    assert "error" in H._line_agent(None, "m", ctx, "L9")


def test_expand_refs_string_and_list():
    ctx = H.Ctx(cohort=[]); ctx.results = {"R1": ["L1-1", "L1-2"], "R2": "L3-a: low confidence", "R3": "none", "R4": []}
    assert H.expand_refs("SHIP: @R1, @R4; x", ctx) == "SHIP: L1-1, L1-2, none; x"
    assert H.expand_refs("@R2; @R3", ctx) == "L3-a: low confidence; none"


def test_cli_a3l_rules_and_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OpenAI", lambda **kw: LineOracle())
    out = tmp_path / "r.json"
    H.main(["--dataset", ".", "--model", "local", "--arch", "A3L", "--memory", "M2", "--line-refs", "on",
            "--cohort-size", "64", "--seed", "1", "--save-json", str(out), "--save-trace", str(tmp_path / "r.md"),
            "--design", "A3LM2R"])
    meta = json.loads((tmp_path / "r.json.meta.json").read_text())
    assert meta["arch"] == "A3L" and meta["line_refs"] is True and meta["harness_version"] == "1.4.0"
    assert all(r["correct"] for r in json.loads(out.read_text()))
    assert "line answer:" in (tmp_path / "r.md").read_text()
    H.LINE_REFS = False
    for bad in (["--arch", "A3L", "--memory", "M1"], ["--arch", "A3L", "--memory", "M2", "--critic", "on"],
                ["--arch", "A3L", "--memory", "M2", "--board-extra", "decisions"],
                ["--arch", "A1", "--memory", "M2", "--line-refs", "on"], ["--arch", "A3", "--memory", "M2", "--line-refs", "on"]):
        with pytest.raises(SystemExit):
            H.main(["--dataset", ".", "--model", "m"] + bad)
    H.LINE_REFS = False


# ======================= v1.2.1 (after the E3 pilot) =======================
class Wasteful(LineOracle):
    """Line agents first waste four calls on a bad weld argument (as Qwen3.5-4B did in the pilot), then work normally."""
    def create(self, **kw):
        msgs = kw["messages"]; user = msgs[1]["content"]
        if user.startswith("You are the line agent for"):
            n_tool = sum(1 for m in msgs if m.get("role") == "tool")
            if n_tool == 0:
                return _resp("", [_tc("query_expert", {"expert": ex, "welds": ["listed"]}) for ex in H.EXPERTS])
            kw = dict(kw, messages=[m for m in msgs if not (m.get("role") == "tool" and "not on your line" in m["content"])
                                    and not (m.get("role") == "assistant" and m.get("tool_calls") and
                                             all(json.loads(t["function"]["arguments"]).get("welds") == ["listed"]
                                                 for t in m["tool_calls"]))])
        return super().create(**kw)


def test_line_agent_gets_one_agent_budget():
    setup_e3(True)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    r = H.run(Wasteful(), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    assert r["correct"] and all(v["correct"] for v in r["line_answers"].values())
    assert H.LINE_BUDGET == (20, 30)
    subs = [tc["sub_run"] for tc in r["tool_calls"] if tc["name"] == "ask_line"]
    assert all(len(sr["tool_calls"]) > 8 for sr in subs)        # would have hit the old 8-call sub-agent budget
    H.LINE_REFS = False


def test_maintenance_line_answer_without_label():
    setup_e3(False)
    cohort = PL.sample_cohort(128, PL.first_seed(128))
    W = PL.welds()
    class Bare(LineOracle):
        def create(self, **kw):
            r = super().create(**kw); m = r.choices[0].message
            u = kw["messages"][1]["content"]
            if u.startswith("You are the line agent for L1") and not m.tool_calls and (m.content or "").startswith("ANSWER: L1:"):
                m.content = m.content.replace("ANSWER: L1:", "ANSWER:")
            return r
    r = H.run(Bare(), "scripted", cohort, (20, 30), only={"P4-maintenance"})[0]
    assert r["line_answers"]["L1"]["answer"].strip() in ("horn", "anvil", "both", "neither")
    assert r["line_answers"]["L1"]["correct"]
    H.LINE_REFS = False


def test_meta_records_line_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OpenAI", lambda **kw: LineOracle())
    out = tmp_path / "r.json"
    H.main(["--dataset", ".", "--model", "local", "--arch", "A3L", "--memory", "M2", "--cohort-size", "16", "--seed", "1",
            "--max-tool-calls", "20", "--max-turns", "30", "--save-json", str(out), "--design", "A3LM2"])
    meta = json.loads((tmp_path / "r.json.meta.json").read_text())
    assert meta["line_max_tool_calls"] == 20 and meta["line_max_turns"] == 30 and meta["harness_version"] == "1.4.0"
    H.LINE_REFS = False


# ======================= v1.4.0 (E4): batch split =======================
class BatchOracle:
    """Scripted model for --arch A3B. Batch agents behave as the perfect Oracle on their welds (and report tallies for
    maintenance); the coordinator asks every batch and merges. skip: a batch never asked; wrong: a batch whose agent
    drops its first weld from the plan."""
    def __init__(self, skip=None, wrong=None, by_reference=True):
        self.skip, self.wrong, self.by_ref = skip, wrong, by_reference
        self.inner = Oracle()
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **kw):
        msgs = kw["messages"]; user = msgs[1]["content"]
        if user.startswith("You are the batch agent for"):
            B = user[28:30]
            r = self.inner.create(**kw); m = r.choices[0].message
            if m.tool_calls:
                return r
            cohort = re.search(r"Welds to consider: (.*?)\.\n", user).group(1).split(", ")
            if "Maintenance tally:" in user:
                rows = _rows_from_tool_msgs(msgs); parts = []
                for L in ("L1", "L3", "L4"):
                    ws = [w for w in cohort if w.startswith(L + "-")]
                    if not ws:
                        continue
                    if L == "L4":
                        parts.append(f"L4: {len(ws)} welds, {sum(rows[w]['condition']['tool'] != 'New' for w in ws)} tool not New")
                    else:
                        h = sum("worn horn" in rows[w]["condition"]["horn_anvil"] for w in ws)
                        a = sum("worn anvil" in rows[w]["condition"]["horn_anvil"] for w in ws)
                        parts.append(f"{L}: {len(ws)} welds, {h} worn horn, {a} worn anvil")
                m.content = "ANSWER: " + "; ".join(parts)
            elif self.wrong == B and (m.content or "").startswith("ANSWER: SHIP"):
                m.content = m.content.replace(cohort[0] + ", ", "").replace(", " + cohort[0], "").replace(cohort[0], "")
            return r
        tools = {t["function"]["name"] for t in kw["tools"]}
        assert "ask_batch" in tools and "query_expert" not in tools
        done = [json.loads(m["content"]) for m in msgs if m.get("role") == "tool"]
        if not done:
            return _resp("", [_tc("ask_batch", {"batch": B}) for B in H.BATCHES if B != self.skip])
        got = {d["batch"]: d for d in done}
        if "How many welds get each decision" in user:
            from collections import Counter
            c = Counter()
            for d in got.values():
                for lab, body in H.parse_groups(d["answer"], H.DECISIONS).items():
                    c[lab] += int(re.findall(r"\d+", body)[0])
            return _resp("ANSWER: " + "; ".join(f"{x}: {c.get(x, 0)}" for x in H.DECISIONS))
        if "Maintenance:" in user:
            tot = {}
            for d in got.values():
                for L, body in re.findall(r"\b(L[134])\s*:\s*([^;\n]*)", d["answer"]):
                    nums = [int(x) for x in re.findall(r"\d+", body)]
                    tot[L] = [x + y for x, y in zip(tot.get(L, [0] * len(nums)), nums)]
            parts = []
            for L in ("L1", "L3", "L4"):
                if L not in tot:
                    continue
                if L == "L4":
                    parts.append(f"L4: {'replace tool' if tot[L][1] * 2 >= tot[L][0] else 'keep tool'}")
                else:
                    h, a = tot[L][1] * 2 >= tot[L][0], tot[L][2] * 2 >= tot[L][0]
                    parts.append(f"{L}: {'both' if h and a else 'horn' if h else 'anvil' if a else 'neither'}")
            return _resp("ANSWER: " + "; ".join(parts))
        if "give the reason or reasons" in user:
            if self.by_ref and all("result_ids" in d for d in got.values()):
                return _resp("ANSWER: " + "; ".join("@" + d["result_ids"]["result_id"] for d in got.values()))
            parts = [d["answer"] for d in got.values() if d["answer"].strip().lower() != "none"]
            return _resp("ANSWER: " + ("; ".join(parts) or "none"))
        if self.by_ref and all("result_ids" in d for d in got.values()):
            return _resp("ANSWER: " + "; ".join(
                f"{x}: " + ", ".join("@" + d["result_ids"][x]["result_id"] for d in got.values()) for x in H.DECISIONS))
        merged = {x: [] for x in H.DECISIONS}
        for d in got.values():
            for w, lab in H.parse_plan(d["answer"]).items():
                merged[lab].append(w)
        return _resp("ANSWER: " + "; ".join(f"{x}: " + (", ".join(merged[x]) or "none") for x in H.DECISIONS))


def setup_e4(refs):
    setup("A3B", "M2"); H.LINE_REFS = refs


@pytest.mark.parametrize("n", [16, 64, 128])
@pytest.mark.parametrize("refs", [True, False])
def test_batch_split_oracle_gets_tool_key(n, refs):
    setup_e4(refs)
    cohort = PL.sample_cohort(n, PL.first_seed(n))
    res = H.run(BatchOracle(by_reference=refs), "scripted", cohort, (20, 30))
    assert all(r["correct"] for r in res), [(r["task_id"], r["final_answer"][:200]) for r in res if not r["correct"]]
    for r in res:
        assert r["lines_asked"] == ["B1", "B2", "B3", "B4"]
        assert all(v["correct"] for v in r["line_answers"].values()), r["line_answers"]
        assert r["input_tokens"] == r["coordinator_input_tokens"] + r["sub_input_tokens"] and r["sub_input_tokens"] > 0
    assert (res[0]["refs_used"] > 0) == refs and (res[2]["refs_used"] > 0) == refs
    assert all(H.required_board(w) <= set(res[0]["board"][w]) for w in cohort)
    H.LINE_REFS = False


def test_batches_are_quarters_in_list_order():
    setup_e4(False)
    for n in (64, 128):
        cohort = PL.sample_cohort(n, PL.first_seed(n)); ctx = H.Ctx(cohort=cohort)
        parts = [H._batch_welds(ctx, B) for B in H.BATCHES]
        assert [len(p) for p in parts] == [n // 4] * 4 and sum(parts, []) == cohort
        assert all(len({PL.welds()[w]["line"] for w in p}) >= 3 for p in parts)    # lines mixed
    H.LINE_REFS = False


def test_batch_agent_sees_only_its_batch_and_tally_question():
    setup_e4(True)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    seen = []
    class Spy(BatchOracle):
        def create(self, **kw):
            u = kw["messages"][1]["content"]
            if u.startswith("You are the batch agent for"):
                seen.append((u[28:30], re.search(r"Welds to consider: (.*?)\.\n", u).group(1).split(", "), u))
            return super().create(**kw)
    H.run(Spy(), "scripted", cohort, (20, 30), only={"P4-plan", "P4-maintenance"})
    ctx = H.Ctx(cohort=cohort)
    for B, ws, u in seen:
        assert ws == H._batch_welds(ctx, B)
        assert ("Maintenance tally:" in u) != ("Decide every weld" in u)
        assert "ask_batch" not in u and "@R1" not in u
    out, err = H._limit(H._batch_welds(ctx, "B1"), [H._batch_welds(ctx, "B2")[0]])
    assert out is None
    H.LINE_REFS = False


def test_tally_key_matches_tool_key_maintenance():
    cohort = PL.sample_cohort(128, PL.first_seed(128))
    tot = H.tally_expected(cohort)
    for L, v in tot.items():
        if L == "L4":
            dec = "replace tool" if v[1] * 2 >= v[0] else "keep tool"
        else:
            h, a = v[1] * 2 >= v[0], v[2] * 2 >= v[0]
            dec = "both" if h and a else "horn" if h else "anvil" if a else "neither"
        assert dec == PL.maintenance(cohort, L)
    t = H.tally_task(cohort[:32])
    assert t.check(t.expected, t.expected) and not t.check("L1: 1 welds, 0 worn horn, 0 worn anvil", t.expected)


def test_skipped_and_wrong_batch_localized():
    setup_e4(True)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    r = H.run(BatchOracle(skip="B3"), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    assert not r["correct"] and "B3" not in r["lines_asked"]
    r = H.run(BatchOracle(wrong="B2"), "scripted", cohort, (20, 30), only={"P4-plan"})[0]
    la = r["line_answers"]
    assert not r["correct"] and la["B2"]["correct"] is False and all(la[B]["correct"] for B in ("B1", "B3", "B4"))
    H.LINE_REFS = False


def test_cli_a3b_rules_and_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(H, "OpenAI", lambda **kw: BatchOracle())
    out = tmp_path / "r.json"
    H.main(["--dataset", ".", "--model", "local", "--arch", "A3B", "--memory", "M2", "--line-refs", "on",
            "--cohort-size", "128", "--seed", "1", "--save-json", str(out), "--save-trace", str(tmp_path / "r.md"),
            "--design", "A3BM2R"])
    meta = json.loads((tmp_path / "r.json.meta.json").read_text())
    assert meta["arch"] == "A3B" and meta["line_refs"] is True and meta["harness_version"] == "1.4.0"
    assert meta["line_max_tool_calls"] == 20
    assert all(r["correct"] for r in json.loads(out.read_text()))
    assert "batch answer:" in (tmp_path / "r.md").read_text()
    H.LINE_REFS = False
    for bad in (["--arch", "A3B", "--memory", "M1"], ["--arch", "A3B", "--memory", "M2", "--critic", "on"],
                ["--arch", "A3B", "--memory", "M2", "--board-extra", "decisions"]):
        with pytest.raises(SystemExit):
            H.main(["--dataset", ".", "--model", "m"] + bad)
    H.LINE_REFS = False


def test_line_split_unchanged_in_v140():
    setup_e3(True)
    cohort = PL.sample_cohort(64, PL.first_seed(64))
    q = H.build_tasks(cohort)[0].question
    assert "returned by ask_line" in q and "ask_batch" not in q
    res = H.run(LineOracle(), "scripted", cohort, (20, 30))
    assert all(r["correct"] for r in res)
    H.LINE_REFS = False
