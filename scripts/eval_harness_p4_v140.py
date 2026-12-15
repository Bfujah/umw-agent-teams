"""UMW agent evaluation harness, P4 (v1.0.0): multi-line plant, architecture x memory x critic.

Separate from eval_harness_v0xx.py (P1-P3 are untouched). The command line keeps the arguments that
run_p1ext.py passes to every harness (--dataset, --model, --base-url, sampling, --seed, prices,
--keep-reasoning, --format-retries, --run-note, --save-json, --save-trace, budgets, --design), so the
same runner and config format drive it.

Designs (P4_PLAN.md section 5):
  --arch A1   one agent holding every expert tool
  --arch A3   a coordinator that can only call ask_expert(expert, welds); each call runs a sub-agent
              that holds only that expert's tool
  --arch A3L  (v1.2.0, E3) a coordinator that calls ask_line(line); each call runs a line sub-agent that
              holds every expert and read_board, limited to that line's listed welds, and answers the
              same question for those welds. Needs --memory M2, no critic, no board extras.
              (v1.2.1) Each line agent gets the same tool and turn budget as one agent (--max-tool-calls,
              --max-turns), because it does one agent's work on its line.
  --arch A3B  (v1.4.0, E4) a coordinator that calls ask_batch(batch); the listed welds are split, in the
              order listed, into four equal batches B1-B4 (lines mixed). Each batch agent holds every expert
              and read_board, limited to its batch, and answers the same question for its welds, except the
              maintenance question, for which it reports per-line tallies (the half rule needs the whole
              line). Same budgets, board and --line-refs option as A3L.
  --line-refs on (A3L only) code stores each group of a line agent's plan or root-cause answer under a
              result id; the coordinator may write @R<n> in place of that part of its answer
  --memory M1 expert results come back as tool messages (and, in A3, inside the sub-agent's reply)
  --memory M2 expert results are written by code to a shared board keyed by weld; agents read the
              board with read_board (the coordinator and sub-agents pass weld ids, not values)
  --critic on (M2 only) when the final answer is given, code checks that every listed weld got a
              decision (and, for the plan tasks, that the board holds a domain check and the line's
              required experts for every weld); if not, one neutral re-query message is sent
Plant, policy and answer keys: p4_tools/p4_plant.py. Truth is never returned by a tool.
"""
from __future__ import annotations
import argparse, datetime, json, os, re, sys, time
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

HARNESS_VERSION = "1.4.0"   # 1.4.0 (E4): --arch A3B, a coordinator with four batch agents, each given a fixed quarter of the listed welds in the order listed (lines mixed); for the maintenance question batch agents report per-line tallies. 1.2.1: 1.2.1 (after the E3 pilot): line agents get the same budget as one agent (default 20 calls, 30 turns), not the 8/10 of an expert sub-agent; a maintenance line answer without its line label is graded with the label added. 1.2.0 (E3): --arch A3L (line sub-agents), --line-refs. 1.1.2: 1.1.2 (F1): echoes provider extra fields of tool calls (Gemini 3 thought signatures); no effect on other providers. 1.1.1: 1.1.1 (after the E2 pilot): decisions design: read_board defaults to the decision field; the plan question says a result id may replace a list. 1.1.0 (E2): --board-extra flags|decisions, select_welds, maintenance_tally, answer by reference, default client timeout 3600 s.
# earlier: 1.0.2   # 1.0.2: --request-timeout-s (client timeout per LLM request; v1.0.1 used the client default, 600 s). Nothing else changed.
# earlier: 1.0.1   # 1.0.1: critic checks only the experts the task needs (pilot: it rejected a correct root-cause answer for missing strength)
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from p4_tools import p4_plant as PL   # noqa: E402

try:
    from openai import OpenAI
except Exception:  # noqa: BLE001
    OpenAI = None

# ---------------------------------------------------------------- run settings (set by main)
ARCH, MEMORY, CRITIC = "A1", "M1", False
BOARD_EXTRA = "none"          # E2: none | flags | decisions
LINE_REFS = False             # E3: A3L coordinator may answer plan / root cause by reference to line answers
LINES = ("L1", "L2", "L3", "L4")
BATCHES = ("B1", "B2", "B3", "B4")
LINE_BUDGET = (20, 30)        # E3 v1.2.1: a line agent does the work of one agent on its line, so it gets the same budget
SAMPLING: dict = {}
KEEP_REASONING = False
FORMAT_RETRIES = 0
MAX_TOKENS = 4096
SUB_MAX_TOOL_CALLS, SUB_MAX_TURNS = 8, 10
CRITIC_MAX = 1

EXPERTS = ("strength", "condition", "fault", "domain")
DECISIONS = PL.DECISIONS
REASON_CATS = ("unknown fault", "out of domain", "low confidence")

POLICY_TEXT = (
    "The plant has four lines. L1 tensile line and L2 Cu-Cu DOE line (strength checked by a "
    "strength model); L3 multi-material line (horn/anvil wear checked by a condition model); L4 "
    "tool/surface line (tool and surface condition checked by condition models). Four experts are "
    "available: strength, condition, fault (unknown-fault check and, on L1, a process check) and "
    "domain (for each weld, whether each model used on it is inside the data it was trained on).\n"
    "Decision policy for each weld:\n"
    "1. ESCALATE if the fault expert flags an unknown fault, or the domain expert reports that a model "
    "used for the weld is out of its domain, or any condition confidence for the weld is below 0.6.\n"
    "2. Otherwise decide by line. L1 and L2: HOLD if the process flag is set (L1 only); otherwise, "
    "with p = the strength expert's probability that the weld is below spec, SHIP if p < 0.05, HOLD "
    "if p > 0.5, otherwise INSPECT. L3: SHIP if horn and anvil are both new, INSPECT if exactly one "
    "is worn, HOLD if both are worn. L4: HOLD if the tool is Damaged or the surface is Contaminated; "
    "otherwise INSPECT if the tool is Worn or the surface is Polished; otherwise SHIP.")

SYSTEM_PROMPT = (
    "You are a quality analyst for an ultrasonic metal welding plant. You have tools; each has a "
    "description of its inputs and outputs. Answer the user's question using the tools. Do not "
    "assume facts the tools did not return. When you are done, give your final answer on one line "
    "starting with `ANSWER:`. If you cannot determine it, say `ANSWER: insufficient information`.")


# ---------------------------------------------------------------- expert facades (what agents see)
def expert_output(expert: str, w: str) -> dict:
    W = PL.welds()
    if w not in W:
        return {"weld": w, "error": "unknown weld"}
    rec = W[w]; E = rec["experts"]; line = rec["line"]
    base = {"weld": w, "line": line}
    if expert == "strength":
        k = f"strength_{line}"
        return {**base, **E[k]} if k in E else {**base, "note": f"no strength model on {line}"}
    if expert == "condition":
        if line == "L1":
            v = E["hornanvil_L1"]; return {**base, "horn_anvil": v["condition"], "confidence": v["confidence"]}
        if line == "L3":
            k = next(k for k in E if k.startswith("hornanvil")); v = E[k]
            return {**base, "material": rec["material"], "horn_anvil": v["condition"], "confidence": v["confidence"]}
        if line == "L4":
            return {**base, "tool": E["tool_L4"]["condition"], "tool_confidence": E["tool_L4"]["confidence"],
                    "surface": E["surface_L4"]["condition"], "surface_confidence": E["surface_L4"]["confidence"]}
        return {**base, "note": f"no condition model on {line}"}
    if expert == "fault":
        out = dict(base)
        k = f"fault_{line}"
        if k in E:
            out.update({"unknown_fault": E[k]["flag"], "fault_score": round(E[k]["score"], 3)})
        else:
            out["note"] = f"no unknown-fault check on {line}"
        if "process_L1" in E:
            out.update({"process_flag": E["process_L1"]["flag"], "process_score": round(E["process_L1"]["score"], 3)})
        return out
    if expert == "domain":
        models = []
        for k in E:
            models.append({"model": k, "in_domain": PL.in_domain(w, k)})
        return {**base, "material": rec["material"], "models": models}
    return {"weld": w, "error": f"unknown expert {expert}"}


# ---------------------------------------------------------------- task context
@dataclass
class Ctx:
    cohort: list
    board: dict = field(default_factory=dict)        # M2: {weld: {expert: output}}
    expert_calls: list = field(default_factory=list)
    results: dict = field(default_factory=dict)      # E2: result id -> list of welds
    code_ms: list = field(default_factory=list)      # E2: time code took per weld decision
    task_id: str = ""                                # E3: which question the line agents are asked
    line_answers: dict = field(default_factory=dict) # E3: line -> {answer, expected, correct, n_welds}


def _resolve(ctx: Ctx, welds):
    if welds in (None, "listed", "all"):
        return list(ctx.cohort), None
    if isinstance(welds, str):
        welds = [x.strip() for x in re.split(r"[,\s]+", welds) if x.strip()]
    if not isinstance(welds, list):
        return None, "welds must be 'listed' or a list of weld ids"
    return [str(x) for x in welds], None


def reason_cats(w):
    return sorted({c for c in REASON_CATS if any(c in r for r in PL.decision(w)[1])})


def code_flags(w):
    """E2 flags: the escalation step of the policy, computed by code."""
    d = PL.decision(w)[0]
    return {"escalate": d == "ESCALATE", "reasons": reason_cats(w) if d == "ESCALATE" else []}


def code_decision(w):
    """E2 decisions: the whole policy for one weld, computed by code."""
    d, rs = PL.decision(w)
    return {"decision": d, "reasons": reason_cats(w) if d == "ESCALATE" else list(rs)}


def _update_flags(ctx, ws):
    for w in ws:
        b = ctx.board.get(w)
        if b is not None and required_board(w, "rootcause") <= set(b):
            b["flags"] = code_flags(w)


def prefill_board(ctx):
    """E2 decisions: code runs every expert and applies the policy to each weld as it is made (production order)."""
    for w in sorted(ctx.cohort):
        for ex in EXPERTS:
            r = expert_output(ex, w)
            if "error" not in r:
                ctx.board.setdefault(w, {})[ex] = {k: v for k, v in r.items() if k not in ("weld", "line")}
        t0 = time.perf_counter()
        ctx.board[w]["decision"] = code_decision(w)
        ctx.code_ms.append(round(1000 * (time.perf_counter() - t0), 4))
    for ex in EXPERTS:
        ctx.expert_calls.append({"expert": ex, "welds": sorted(ctx.cohort), "by": "code"})


def extras():
    return {"flags": ["flags"], "decisions": ["decision"]}.get(BOARD_EXTRA, [])


def tool_select_welds(ctx: Ctx, decision=None, line=None, reason=None):
    if decision is not None and str(decision).upper() not in DECISIONS:
        return {"error": f"decision must be one of {list(DECISIONS)}"}
    if line is not None and str(line).upper() not in ("L1", "L2", "L3", "L4"):
        return {"error": "line must be L1, L2, L3 or L4"}
    W = PL.welds(); ws = []
    for w in ctx.cohort:
        dd = ctx.board[w]["decision"]
        if decision is not None and dd["decision"] != str(decision).upper():
            continue
        if line is not None and W[w]["line"] != str(line).upper():
            continue
        if reason is not None and not any(str(reason).lower() in r.lower() for r in dd["reasons"]):
            continue
        ws.append(w)
    rid = f"R{len(ctx.results) + 1}"; ctx.results[rid] = ws
    return {"result_id": rid, "count": len(ws), "welds": ws,
            "note": f"In your ANSWER you may write @{rid} in place of this list; it is replaced by exactly this list."}


def tool_maintenance_tally(ctx: Ctx, line):
    L = str(line).upper()
    ws = [w for w in ctx.cohort if PL.welds()[w]["line"] == L]
    if L not in ("L1", "L3", "L4"):
        return {"error": "maintenance applies to L1, L3 and L4"}
    if L == "L4":
        bad = sum(ctx.board[w]["condition"]["tool"] != "New" for w in ws)
        return {"line": L, "listed": len(ws), "tool_not_new": bad, "at_least_half_not_new": bad * 2 >= len(ws)}
    h = sum("worn horn" in ctx.board[w]["condition"]["horn_anvil"] for w in ws)
    a = sum("worn anvil" in ctx.board[w]["condition"]["horn_anvil"] for w in ws)
    return {"line": L, "listed": len(ws), "worn_horn": h, "worn_anvil": a,
            "horn_at_least_half": h * 2 >= len(ws), "anvil_at_least_half": a * 2 >= len(ws)}


REF_RE = re.compile(r"@R(\d+)\b")


def expand_refs(ans, ctx):
    def one(m):
        v = ctx.results.get("R" + m.group(1))
        if v is None:
            return m.group(0)
        if isinstance(v, str):        # E3: a line agent's root-cause text
            return v
        return ", ".join(v) or "none"
    return REF_RE.sub(one, ans or "")


def tool_query_expert(ctx: Ctx, expert, welds="listed", _sub=None):
    if expert not in EXPERTS:
        return {"error": f"unknown expert {expert!r}; experts: {list(EXPERTS)}"}
    ws, err = _resolve(ctx, welds)
    if err:
        return {"error": err}
    rows = [expert_output(expert, w) for w in ws]
    ctx.expert_calls.append({"expert": expert, "welds": ws, "by": _sub or "agent"})
    if MEMORY == "M2":
        for r in rows:
            if "error" not in r:
                ctx.board.setdefault(r["weld"], {})[expert] = {k: v for k, v in r.items() if k not in ("weld", "line")}
        if BOARD_EXTRA == "flags":
            _update_flags(ctx, [r["weld"] for r in rows if "error" not in r])
        return {"expert": expert, "stored_on_board": sum("error" not in r for r in rows),
                "errors": [r for r in rows if "error" in r]}
    return {"expert": expert, "rows": rows}


def tool_read_board(ctx: Ctx, welds="listed", experts=None):
    ws, err = _resolve(ctx, welds)
    if err:
        return {"error": err}
    allowed = list(EXPERTS) + extras()
    default = ["decision"] if BOARD_EXTRA == "decisions" else allowed
    ex = [x for x in (experts or default) if x in allowed] or default
    out = []
    for w in ws:
        e = ctx.board.get(w, {})
        line = PL.welds()[w]["line"] if w in PL.welds() else None
        out.append({"weld": w, "line": line, **{x: e.get(x, "not on board") for x in ex}})
    return {"rows": out}


QUERY_SCHEMA = {"name": "query_expert",
                "description": ("Run one expert's validated model on welds. expert: strength | condition | fault | "
                                "domain. welds: 'listed' (every weld in the question) or a list of weld ids. "
                                + "Returns one row per weld."),
                "parameters": {"type": "object", "properties": {
                    "expert": {"type": "string", "enum": list(EXPERTS)},
                    "welds": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
                    "required": ["expert"]}}
BOARD_SCHEMA = {"name": "read_board",
                "description": ("Read the shared board: for each weld, every expert result stored so far ('not on "
                                "board' if an expert has not been queried for that weld). welds: 'listed' or a list "
                                "of weld ids; experts: optional list to restrict the columns."),
                "parameters": {"type": "object", "properties": {
                    "welds": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]},
                    "experts": {"type": "array", "items": {"type": "string", "enum": list(EXPERTS)}}}}}
SELECT_SCHEMA = {"name": "select_welds",
                 "description": ("Code has applied the plant's decision policy to every listed weld as it was made; the "
                                 "board holds each weld's decision and reasons. List the listed welds that match a decision "
                                 "(SHIP, HOLD, INSPECT, ESCALATE), a line (L1-L4) and/or a reason (for example 'unknown "
                                 "fault', 'out of domain', 'low confidence'); omitted filters match all. Returns the welds, "
                                 "their count and a result id. In your ANSWER you may write @<id> (for example @R1) in "
                                 "place of the list; it is replaced by exactly that list."),
                 "parameters": {"type": "object", "properties": {
                     "decision": {"type": "string", "enum": list(DECISIONS)},
                     "line": {"type": "string", "enum": ["L1", "L2", "L3", "L4"]},
                     "reason": {"type": "string"}}}}
TALLY_SCHEMA = {"name": "maintenance_tally",
                "description": ("For one line (L1, L3 or L4), count the listed welds whose condition model predicts a worn "
                                "horn or anvil (L1, L3) or a tool that is not New (L4), and whether that is at least half "
                                "of the line's listed welds."),
                "parameters": {"type": "object", "properties": {"line": {"type": "string", "enum": ["L1", "L3", "L4"]}},
                               "required": ["line"]}}
ASK_SCHEMA = {"name": "ask_expert",
              "description": ("Ask an expert agent to run its model on welds. expert: strength | condition | fault "
                              "| domain. welds: 'listed' or a list of weld ids. The expert agent replies with "
                              "{reply}."),
              "parameters": {"type": "object", "properties": {
                  "expert": {"type": "string", "enum": list(EXPERTS)},
                  "welds": {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}]}},
                  "required": ["expert"]}}


ASK_LINE_SCHEMA = {"name": "ask_line",
                   "description": ("Ask the line agent for one line (L1, L2, L3 or L4) to answer this same question for "
                                   "that line's listed welds only. The line agent runs the experts on those welds (results "
                                   "are stored on the shared board) and replies with its answer for its welds.{refs}"),
                   "parameters": {"type": "object", "properties": {"line": {"type": "string", "enum": list(LINES)}},
                                  "required": ["line"]}}


ASK_BATCH_SCHEMA = {"name": "ask_batch",
                    "description": ("Ask the batch agent for one batch (B1, B2, B3 or B4). The listed welds are split, in "
                                    "the order listed, into four equal batches: B1 is the first quarter of the list, B2 "
                                    "the second, B3 the third and B4 the last. The batch agent runs the experts on its "
                                    "welds (results are stored on the shared board) and replies with its answer to this "
                                    "same question for its welds only. For the maintenance question it replies instead "
                                    "with, for each line, the number of its listed welds and how many are predicted to "
                                    "have a worn horn, a worn anvil or a tool that is not New.{refs}"),
                    "parameters": {"type": "object", "properties": {"batch": {"type": "string", "enum": list(BATCHES)}},
                                   "required": ["batch"]}}


def _schema(s, **fmt):
    s = json.loads(json.dumps(s))
    if s["name"] == "query_expert" and MEMORY == "M2":
        s["description"] = s["description"].replace("Returns one row per weld.", "Results are stored on the shared "
                                                    "board keyed by weld; read them with read_board.")
        if BOARD_EXTRA == "flags":
            s["description"] += (" When a weld's domain, fault and condition results (those that exist on its line) are on "
                                 "the board, code adds an escalation flag with its reasons (field 'flags').")
    if s["name"] == "read_board" and extras():
        s["parameters"]["properties"]["experts"]["items"]["enum"] = list(EXPERTS) + extras()
        if BOARD_EXTRA == "decisions":
            s["description"] += (" Code has already run every expert on the listed welds and applied the plant's policy: "
                                 "field 'decision' holds each weld's decision and reasons. Without 'experts', only the "
                                 "decision field is returned; name experts to see their results.")
        else:
            s["description"] += " Field 'flags' holds the escalation flag computed by code, once available."
    if fmt:
        s["description"] = s["description"].format(**fmt)
    return {"type": "function", "function": s}


# ---------------------------------------------------------------- LLM loop (adapted from v0.9 run_agent_openai)
def _is_format_error(e):
    t = str(e).lower()
    return any(k in t for k in ("parse", "invalid tool", "json", "failed to parse", "500"))


def extract_answer(text):
    for line in (text or "").splitlines():
        s = line.strip()
        if s.upper().startswith("ANSWER:"):
            return s[7:].strip()
    return None


def agent_loop(client, model, system, user, tools: dict, max_tool_calls, max_turns, critic=None, role="agent"):
    """tools: {name: (openai_schema, fn(args)->dict)}. critic(answer)->None or a message."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    api_tools = [s for s, _ in tools.values()]
    m = {"role": role, "input_tokens": 0, "output_tokens": 0, "tool_calls": [], "n_turns": 0, "stopped_reason": None,
         "reasoning_trace": [], "turn_log": [], "nudges": 0, "parse_errors": 0, "format_errors": 0,
         "critic": {"checks": 0, "rejections": 0, "messages": []}}
    for turn in range(max_turns):
        m["n_turns"] = turn + 1
        kw = {"model": model, "messages": messages, "tools": api_tools, "max_tokens": MAX_TOKENS}
        for k in ("temperature", "top_p", "seed", "reasoning_effort", "extra_body"):
            if SAMPLING.get(k) is not None:
                kw[k] = SAMPLING[k]
        t0 = time.perf_counter(); resp = None
        for att in range(FORMAT_RETRIES + 1):
            try:
                resp = client.chat.completions.create(**kw); break
            except Exception as e:  # noqa: BLE001
                if not _is_format_error(e):
                    raise
                m["format_errors"] += 1
                if att < FORMAT_RETRIES:
                    kw["seed"] = (SAMPLING.get("seed") or 0) + 1000 * (att + 1); continue
                m["stopped_reason"] = "format_error"
                return "FORMAT_ERROR", m
        u = getattr(resp, "usage", None)
        if u is not None:
            m["input_tokens"] += u.prompt_tokens or 0; m["output_tokens"] += u.completion_tokens or 0
        msg = resp.choices[0].message
        extra = getattr(msg, "model_extra", None) or {}
        reasoning = (getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or "")
        if not isinstance(reasoning, str):
            reasoning = json.dumps(reasoning, default=str)
        content = (msg.content or "").strip()
        tcs = list(msg.tool_calls or [])
        m["turn_log"].append({"turn": turn + 1, "llm_s": round(time.perf_counter() - t0, 3),
                              "input_tokens": getattr(u, "prompt_tokens", None), "n_tool_calls": len(tcs)})
        txt = (f"[thinking]\n{reasoning.strip()}\n\n[response]\n{content}" if reasoning.strip() else content)
        if txt:
            m["reasoning_trace"].append({"turn": turn + 1, "text": txt})
        am = {"role": "assistant", "content": msg.content or ""}
        if KEEP_REASONING and reasoning:
            am["reasoning_content"] = reasoning
        if tcs:
            am["tool_calls"] = []
            for tc in tcs:
                d = {"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                ex = getattr(tc, "model_extra", None) or {}
                if isinstance(ex, dict) and ex.get("extra_content"):
                    d["extra_content"] = ex["extra_content"]   # Gemini 3: thought signature must be sent back
                am["tool_calls"].append(d)
        messages.append(am)
        if not tcs:
            ans = extract_answer(msg.content or "")
            if ans is None:
                m["nudges"] += 1
                messages.append({"role": "user", "content": "Provide your final answer prefixed with `ANSWER:` "
                                 "(or `ANSWER: insufficient information` if you can't determine)."})
                continue
            if critic is not None and m["critic"]["rejections"] < CRITIC_MAX:
                m["critic"]["checks"] += 1
                rej = critic(ans)
                if rej:
                    m["critic"]["rejections"] += 1; m["critic"]["messages"].append(rej)
                    messages.append({"role": "user", "content": rej}); continue
            m["stopped_reason"] = "answered"
            m["final_text"] = msg.content or ""
            return ans, m
        if len(m["tool_calls"]) + len(tcs) > max_tool_calls:
            m["stopped_reason"] = "tool_budget_exhausted"
            for tc in tcs:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"error": "Tool budget exhausted."})})
            messages.append({"role": "user", "content": "Tool budget exhausted. Give your best `ANSWER:` now."})
            continue
        for tc in tcs:
            name = tc.function.name; perr = False
            try:
                args = json.loads(tc.function.arguments) if tc.function.arguments else {}
            except json.JSONDecodeError:
                args, perr = {}, True
            if not isinstance(args, dict):
                args, perr = {}, True
            m["parse_errors"] += perr
            if name not in tools:
                res = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    res = tools[name][1](args)
                except TypeError as e:
                    res = {"error": f"Bad arguments: {e}"}
                except Exception as e:  # noqa: BLE001
                    res = {"error": f"{type(e).__name__}: {e}"}
            sub = res.pop("_sub_run", None) if isinstance(res, dict) else None
            entry = {"name": name, "input": args, "result": res, "turn": turn + 1}
            if sub is not None:
                entry["sub_run"] = sub
            if perr:
                entry["parse_error"] = True
            m["tool_calls"].append(entry)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res, default=str)})
    m["stopped_reason"] = "max_turns_reached"
    last = next((x["content"] for x in reversed(messages) if x.get("role") == "assistant" and x.get("content")), "")
    return extract_answer(last) or "insufficient information", m


# ---------------------------------------------------------------- architectures
def _sub_agent(client, model, ctx, expert, welds):
    ws, err = _resolve(ctx, welds)
    if err:
        return {"error": err}
    if MEMORY == "M2":
        task = (f"You are the {expert} expert agent. Run your model with query_expert on these welds: "
                f"{', '.join(ws)}. The results are stored on the shared board automatically. Then reply "
                f"`ANSWER: done, <number of welds stored>`.")
    else:
        task = (f"You are the {expert} expert agent. Run your model with query_expert on these welds: "
                f"{', '.join(ws)}. Then report every value it returned, one line per weld, exactly as returned, "
                f"after `ANSWER:` (the whole report on the lines after ANSWER: is fine).")
    tools = {"query_expert": (_schema(dict(QUERY_SCHEMA, parameters={"type": "object", "properties": {
        "welds": QUERY_SCHEMA["parameters"]["properties"]["welds"]}})),
        lambda a: tool_query_expert(ctx, expert, a.get("welds", ws), _sub=expert))}
    ans, met = agent_loop(client, model, SYSTEM_PROMPT, task, tools, SUB_MAX_TOOL_CALLS, SUB_MAX_TURNS, role=f"sub:{expert}")
    # M1: the coordinator sees everything after ANSWER: in the sub-agent's final message
    full = met.get("final_text", "")
    i = full.upper().find("ANSWER:")
    report = full[i + 7:].strip() if i >= 0 else ans
    return {"expert": expert, "reply": report if MEMORY == "M1" else ans, "_sub_run": met}


def _line_welds(ctx, line):
    return [w for w in ctx.cohort if PL.welds()[w]["line"] == line]


def _limit(ws, welds):
    """Resolve a line agent's weld argument against its own welds."""
    if welds in (None, "listed", "all"):
        return ws, None
    if isinstance(welds, str):
        welds = [x.strip() for x in re.split(r"[,\s]+", welds) if x.strip()]
    if not isinstance(welds, list):
        return None, "welds must be 'listed' or a list of weld ids"
    out = [str(x) for x in welds]
    bad = [w for w in out if w not in ws]
    if bad:
        return None, f"these welds are not on your line's list: {', '.join(bad[:10])}"
    return out, None


def _line_refs(ctx, kind, ans):
    """E3 --line-refs: store the groups of a line agent's answer under result ids."""
    if kind == "P4-plan":
        out = {}
        g = parse_groups(ans, DECISIONS)
        for d in DECISIONS:
            ws = [w.rstrip("-") for w in re.findall(WELD_RE, g.get(d, ""))]
            rid = f"R{len(ctx.results) + 1}"; ctx.results[rid] = ws
            out[d] = {"result_id": rid, "count": len(ws)}
        return out
    if kind == "P4-root-cause":
        rid = f"R{len(ctx.results) + 1}"; ctx.results[rid] = (ans or "none").strip()
        return {"result_id": rid, "escalated_welds": len(set(re.findall(WELD_RE, ans or "")))}
    return None


def _line_agent(client, model, ctx, line):
    L = str(line or "").upper()
    if L not in LINES:
        return {"error": "line must be L1, L2, L3 or L4"}
    ws = _line_welds(ctx, L)
    if not ws:
        return {"line": L, "n_welds": 0, "answer": "no listed welds on this line"}
    if ctx.task_id == "P4-maintenance" and L == "L2":
        return {"line": L, "n_welds": len(ws), "answer": "maintenance does not apply to L2"}
    lt = next(t for t in build_tasks(ws, coordinator=False) if t.task_id == ctx.task_id)
    user = f"You are the line agent for {L}.\n" + lt.question
    tools = {"query_expert": (_schema(QUERY_SCHEMA),
                              lambda a: (lambda r: tool_query_expert(ctx, a.get("expert"), r[0], _sub=f"line:{L}")
                                         if r[1] is None else {"error": r[1]})(_limit(ws, a.get("welds", "listed")))),
             "read_board": (_schema(BOARD_SCHEMA),
                            lambda a: (lambda r: tool_read_board(ctx, r[0], a.get("experts"))
                                       if r[1] is None else {"error": r[1]})(_limit(ws, a.get("welds", "listed"))))}
    ans, met = agent_loop(client, model, SYSTEM_PROMPT, user, tools, LINE_BUDGET[0], LINE_BUDGET[1], role=f"line:{L}")
    ok = bool(lt.check(ans, lt.expected))
    if not ok and ctx.task_id == "P4-maintenance" and not re.search(r"\b" + L + r"\s*:", ans or ""):
        ok = bool(lt.check(f"{L}: {ans}", lt.expected))      # a line agent may omit its own line label
    ctx.line_answers[L] = {"answer": ans, "expected": lt.expected, "correct": ok, "n_welds": len(ws),
                           "stopped_reason": met.get("stopped_reason")}
    out = {"line": L, "n_welds": len(ws), "answer": ans}
    if LINE_REFS:
        refs = _line_refs(ctx, ctx.task_id, ans)
        if refs is not None:
            out["result_ids"] = refs
            out["note"] = "In your ANSWER you may write @<id> in place of the part it stands for; it is replaced by exactly that text."
    out["_sub_run"] = met
    return out


def _batch_welds(ctx, b):
    q = len(ctx.cohort) // len(BATCHES); i = BATCHES.index(b)
    return list(ctx.cohort[i * q:]) if i == len(BATCHES) - 1 else list(ctx.cohort[i * q:(i + 1) * q])


def tally_expected(ws):
    """Per-line maintenance tallies of the condition model (tool key), for L1, L3 and L4."""
    out = {}
    for L in ("L1", "L3", "L4"):
        lw = [w for w in ws if PL.welds()[w]["line"] == L]
        if not lw:
            continue
        rows = [expert_output("condition", w) for w in lw]
        if L == "L4":
            out[L] = (len(lw), sum(r["tool"] != "New" for r in rows))
        else:
            out[L] = (len(lw), sum("worn horn" in r["horn_anvil"] for r in rows),
                      sum("worn anvil" in r["horn_anvil"] for r in rows))
    return out


def tally_task(ws):
    """E4: the batch agents' maintenance sub-question (per-line tallies, no decision)."""
    exp = tally_expected(ws)
    fmt = "; ".join(f"{L}: <n> welds, <t> tool not New" if L == "L4" else f"{L}: <n> welds, <h> worn horn, <a> worn anvil"
                    for L in exp)
    q = (POLICY_TEXT + f"\n\nWelds to consider: {', '.join(ws)}.\n" +
         "Maintenance tally: for each of L1, L3 and L4 that has listed welds, count that line's listed welds and how many of "
         "them the condition model predicts to have a worn horn and a worn anvil (L1, L3) or a tool that is not New (L4). "
         f"Do not decide any maintenance. Give your ANSWER on one line as: {fmt}.")
    expected = "; ".join(f"{L}: " + (f"{v[0]} welds, {v[1]} tool not New" if L == "L4" else
                                     f"{v[0]} welds, {v[1]} worn horn, {v[2]} worn anvil") for L, v in exp.items())

    def chk(a, e):
        g = dict(re.findall(r"\b(L[134])\s*:\s*([^;\n]*)", a or ""))
        try:
            return set(g) >= set(exp) and all(tuple(int(x) for x in re.findall(r"\d+", g[L])[:len(v)]) == v
                                               for L, v in exp.items())
        except (KeyError, ValueError):
            return False
    return Task("P4-maintenance-tally", q, expected, chk, None, "none")


def _batch_agent(client, model, ctx, batch):
    B = str(batch or "").upper()
    if B not in BATCHES:
        return {"error": "batch must be B1, B2, B3 or B4"}
    ws = _batch_welds(ctx, B)
    if ctx.task_id == "P4-maintenance":
        if not any(PL.welds()[w]["line"] in ("L1", "L3", "L4") for w in ws):
            return {"batch": B, "n_welds": len(ws), "answer": "no listed welds of L1, L3 or L4 in this batch"}
        lt = tally_task(ws)
    else:
        lt = next(t for t in build_tasks(ws, coordinator=False) if t.task_id == ctx.task_id)
    user = f"You are the batch agent for {B}.\n" + lt.question
    tools = {"query_expert": (_schema(QUERY_SCHEMA),
                              lambda a: (lambda r: tool_query_expert(ctx, a.get("expert"), r[0], _sub=f"batch:{B}")
                                         if r[1] is None else {"error": r[1].replace("your line's", "your batch's")})(
                                  _limit(ws, a.get("welds", "listed")))),
             "read_board": (_schema(BOARD_SCHEMA),
                            lambda a: (lambda r: tool_read_board(ctx, r[0], a.get("experts"))
                                       if r[1] is None else {"error": r[1].replace("your line's", "your batch's")})(
                                _limit(ws, a.get("welds", "listed"))))}
    ans, met = agent_loop(client, model, SYSTEM_PROMPT, user, tools, LINE_BUDGET[0], LINE_BUDGET[1], role=f"batch:{B}")
    ok = bool(lt.check(ans, lt.expected))
    ctx.line_answers[B] = {"answer": ans, "expected": lt.expected, "correct": ok, "n_welds": len(ws),
                           "stopped_reason": met.get("stopped_reason")}
    out = {"batch": B, "n_welds": len(ws), "answer": ans}
    if LINE_REFS:
        refs = _line_refs(ctx, ctx.task_id, ans)
        if refs is not None:
            out["result_ids"] = refs
            out["note"] = "In your ANSWER you may write @<id> in place of the part it stands for; it is replaced by exactly that text."
    out["_sub_run"] = met
    return out


def build_tools(client, model, ctx, arch, memory):
    if BOARD_EXTRA == "decisions":
        return {"read_board": (_schema(BOARD_SCHEMA), lambda a: tool_read_board(ctx, a.get("welds", "listed"), a.get("experts"))),
                "select_welds": (_schema(SELECT_SCHEMA), lambda a: tool_select_welds(ctx, a.get("decision"), a.get("line"), a.get("reason"))),
                "maintenance_tally": (_schema(TALLY_SCHEMA), lambda a: tool_maintenance_tally(ctx, a.get("line")))}
    if arch == "A1":
        t = {"query_expert": (_schema(QUERY_SCHEMA), lambda a: tool_query_expert(ctx, a.get("expert"), a.get("welds", "listed")))}
    elif arch == "A3L":
        refs = (" For plan and root-cause questions the reply also gives result ids for the parts of the line's answer; "
                "you may write @<id> in your ANSWER in place of that part.") if LINE_REFS else ""
        t = {"ask_line": (_schema(ASK_LINE_SCHEMA, refs=refs), lambda a: _line_agent(client, model, ctx, a.get("line")))}
    elif arch == "A3B":
        refs = (" For plan and root-cause questions the reply also gives result ids for the parts of the batch's answer; "
                "you may write @<id> in your ANSWER in place of that part.") if LINE_REFS else ""
        t = {"ask_batch": (_schema(ASK_BATCH_SCHEMA, refs=refs), lambda a: _batch_agent(client, model, ctx, a.get("batch")))}
    else:
        reply = ("its report of the values (one line per weld)" if memory == "M1"
                 else "a confirmation; the values are on the shared board (read_board)")
        t = {"ask_expert": (_schema(ASK_SCHEMA, reply=reply),
                            lambda a: _sub_agent(client, model, ctx, a.get("expert"), a.get("welds", "listed")))}
    if memory == "M2":
        t["read_board"] = (_schema(BOARD_SCHEMA), lambda a: tool_read_board(ctx, a.get("welds", "listed"), a.get("experts")))
    return t


# ---------------------------------------------------------------- tasks and grading
WELD_RE = r"L[1-4]-[a-z0-9\-]+"


def parse_groups(text, labels):
    out = {}
    for lab, body in re.findall(r"\b(" + "|".join(labels) + r")\b\s*:\s*([^;\n]*)", text or "", re.I):
        out[lab.upper()] = body
    return out


def parse_plan(text):
    g = parse_groups(text, DECISIONS); plan = {}
    for lab, body in g.items():
        for w in re.findall(WELD_RE, body):
            plan[w.rstrip("-")] = lab if w.rstrip("-") not in plan else "DUPLICATE"
    return plan


REQUIRED = {"L1": {"domain", "fault", "condition", "strength"}, "L2": {"domain", "strength"},
            "L3": {"domain", "condition"}, "L4": {"domain", "fault", "condition"}}


ESCALATION_EXPERTS = {"domain", "fault", "condition"}


def required_board(w, kind="plan"):
    """Experts whose results a task needs for weld w. plan: every check of the weld's line;
    rootcause: only the escalation checks (domain, fault, condition) that exist on the line."""
    req = REQUIRED[PL.welds()[w]["line"]]
    return req & ESCALATION_EXPERTS if kind == "rootcause" else req


@dataclass
class Task:
    task_id: str
    question: str
    expected: str
    check: object
    physical: object = None
    critic_kind: str = "plan"


def build_tasks(cohort, coordinator=True):
    cs = ", ".join(cohort)
    tk = PL.plan(cohort, "tool")
    fmt = "; ".join(f"{d}: <weld ids>" for d in DECISIONS)
    q_head = POLICY_TEXT + f"\n\nWelds to consider: {cs}.\n"
    exp_plan = PL.fmt_plan(tk)

    def chk_plan(a, e):
        got = parse_plan(a)
        return got == tk
    counts = Counter(tk.values())
    exp_counts = "; ".join(f"{d}: {counts.get(d, 0)}" for d in DECISIONS)

    def chk_counts(a, e):
        g = parse_groups(a, DECISIONS)
        try:
            return all(int(re.findall(r"\d+", g[d])[0]) == counts.get(d, 0) for d in DECISIONS)
        except (KeyError, IndexError):
            return False
    esc = {w: sorted({c for c in REASON_CATS if any(c in r for r in PL.decision(w)[1])}) for w in cohort if tk[w] == "ESCALATE"}
    exp_rc = "; ".join(f"{w}: {', '.join(r)}" for w, r in esc.items()) or "none"

    def chk_rc(a, e):
        got = {}
        for part in (a or "").split(";"):
            ws = re.findall(WELD_RE, part)
            if ws:
                got[ws[0]] = sorted({c for c in REASON_CATS if c in part.lower()})
        if not esc:
            return not got and "none" in (a or "").lower()
        return got == esc
    lines = [L for L in ("L1", "L3", "L4") if any(PL.welds()[w]["line"] == L for w in cohort)]
    exp_m = "; ".join(f"{L}: {PL.maintenance(cohort, L)}" for L in lines)

    def chk_m(a, e):
        g = dict(re.findall(r"\b(L[134])\s*:\s*([^;\n]*)", a or ""))
        def norm(x):
            x = x.lower()
            for k in ("replace tool", "keep tool", "both", "neither", "horn", "anvil"):
                if k in x:
                    return k
            return x.strip()
        return all(norm(g.get(L, "")) == PL.maintenance(cohort, L) for L in lines)
    phys = lambda: {"physical_plan": PL.plan(cohort, "physical"),
                    "per_weld": {w: PL.welds()[w]["truth"] for w in cohort}}
    return [
        Task("P4-plan", q_head + f"Decide every weld. Give your ANSWER on one line as: {fmt} (write none for an "
             "empty group)." + (" You may write a result id returned by select_welds (for example @R1) in place of a "
                                "list of weld ids." if BOARD_EXTRA == "decisions" else "")
             + (f" You may write a result id returned by {'ask_line' if ARCH == 'A3L' else 'ask_batch'} (for example @R1) "
                "in place of a list of weld ids." if coordinator and ARCH in ("A3L", "A3B") and LINE_REFS else ""),
             exp_plan, chk_plan, phys, "plan"),
        Task("P4-counts", q_head + f"How many welds get each decision? Give your ANSWER on one line as: "
             + "; ".join(f"{d}: <number>" for d in DECISIONS) + ".", exp_counts, chk_counts, phys, "none"),
        Task("P4-root-cause", q_head + "For every weld that must be ESCALATED, give the reason or reasons, using only "
             "these words: unknown fault, out of domain, low confidence. Give your ANSWER on one line as: "
             "<weld id>: <reasons>; <weld id>: <reasons> (or none)."
             + (f" You may write a result id returned by {'ask_line' if ARCH == 'A3L' else 'ask_batch'} (for example @R1) "
                f"in place of a {'line' if ARCH == 'A3L' else 'batch'}'s list of welds and reasons."
                if coordinator and ARCH in ("A3L", "A3B") and LINE_REFS else ""), exp_rc, chk_rc, phys, "rootcause"),
        Task("P4-maintenance", q_head + "Maintenance: on L1 and L3 replace the horn (anvil) if at least half of that "
             "line's listed welds are predicted to have a worn horn (anvil); on L4 replace the tool if at least half "
             "of that line's listed welds are predicted not New. Give your ANSWER on one line as: "
             + "; ".join(f"{L}: <horn | anvil | both | neither>" if L != "L4" else "L4: <replace tool | keep tool>"
                         for L in lines) + ".", exp_m, chk_m, None, "none"),
    ]


def make_critic(ctx, kind):
    if not CRITIC or MEMORY != "M2" or kind == "none":
        return None
    def critic(answer):
        if kind == "plan":
            got = parse_plan(answer)
            missing = [w for w in ctx.cohort if w not in got]
            dup = [w for w, d in got.items() if d == "DUPLICATE"]
        else:
            missing, dup = [], []
        nob = [w for w in ctx.cohort if not required_board(w, kind) <= set(ctx.board.get(w, {}))]
        if not (missing or dup or nob):
            return None
        parts = []
        if missing:
            parts.append(f"these listed welds have no decision yet ({len(missing)}): {', '.join(missing)}")
        if dup:
            parts.append(f"these welds appear in more than one group: {', '.join(dup)}")
        if nob:
            parts.append(f"the board is missing some required expert results for {len(nob)} welds: {', '.join(nob[:40])}"
                         + (" ..." if len(nob) > 40 else ""))
        return ("Before your answer is accepted, please check: " + "; ".join(parts) +
                ". Your answer may already be correct. Then give your final ANSWER.")
    return critic


# ---------------------------------------------------------------- run
def run(client, model, cohort, budgets, only=None):
    global LINE_BUDGET
    LINE_BUDGET = tuple(budgets)
    results = []
    for task in build_tasks(cohort):
        if only and task.task_id not in only:
            continue
        ctx = Ctx(cohort=list(cohort), task_id=task.task_id)
        if BOARD_EXTRA == "decisions":
            prefill_board(ctx)
        tools = build_tools(client, model, ctx, ARCH, MEMORY)
        t0 = time.perf_counter()
        try:
            ans, met = agent_loop(client, model, SYSTEM_PROMPT, task.question, tools, budgets[0], budgets[1],
                                  critic=make_critic(ctx, task.critic_kind), role="coordinator" if ARCH in ("A3", "A3L", "A3B") else "agent")
            err = None
        except Exception as e:  # noqa: BLE001
            ans, met, err = f"AGENT_ERROR: {type(e).__name__}: {e}", {"input_tokens": 0, "output_tokens": 0,
                                                                        "tool_calls": [], "n_turns": 0}, str(e)
        lat = time.perf_counter() - t0
        raw = ans
        ans = expand_refs(ans, ctx) if err is None else ans
        sub_in = sum(tc.get("sub_run", {}).get("input_tokens", 0) for tc in met["tool_calls"])
        sub_out = sum(tc.get("sub_run", {}).get("output_tokens", 0) for tc in met["tool_calls"])
        r = {"task_id": task.task_id, "question": task.question, "final_answer": ans, "expected_answer": task.expected,
             "correct": bool(task.check(ans, task.expected)) if err is None else False, "latency_s": round(lat, 2),
             "input_tokens": met["input_tokens"] + sub_in, "output_tokens": met["output_tokens"] + sub_out,
             "coordinator_input_tokens": met["input_tokens"], "sub_input_tokens": sub_in,
             "tool_calls": met["tool_calls"], "n_turns": met["n_turns"], "error": err,
             "stopped_reason": met.get("stopped_reason"), "reasoning_trace": met.get("reasoning_trace", []),
             "turn_log": met.get("turn_log", []), "nudges": met.get("nudges", 0), "parse_errors": met.get("parse_errors", 0),
             "format_errors": met.get("format_errors", 0), "critic": met.get("critic"),
             "expert_calls": ctx.expert_calls, "board": ctx.board if MEMORY == "M2" else None,
             "physical": task.physical() if task.physical else None,
             "final_answer_raw": raw, "refs_used": len(REF_RE.findall(raw or "")), "results": ctx.results,
             "board_extra": BOARD_EXTRA, "line_refs": LINE_REFS, "line_answers": ctx.line_answers,
             "lines_asked": sorted({str(tc["input"].get("line") or tc["input"].get("batch") or "").upper() for tc in met["tool_calls"]
                                  if tc["name"] in ("ask_line", "ask_batch")}),
             "code_ms_per_weld": (round(sum(ctx.code_ms) / len(ctx.code_ms), 4) if ctx.code_ms else None)}
        results.append(r)
        print(f"  {task.task_id}: {'OK ' if r['correct'] else 'BAD'} tokens={r['input_tokens']} calls={len(met['tool_calls'])} "
              f"stopped={r['stopped_reason']}")
    return results


def write_trace(results, path):
    L = [f"# P4 harness v{HARNESS_VERSION} trace", ""]
    for r in results:
        L += [f"## {r['task_id']} ({'correct' if r['correct'] else 'wrong'})", "", "**Answer:** " + str(r["final_answer"]),
              "", "**Expected:** " + str(r["expected_answer"]), ""]
        for tc in r["tool_calls"]:
            L.append(f"- turn {tc['turn']}: `{tc['name']}` {json.dumps(tc['input'])[:300]}")
            if "sub_run" in tc:
                for s in tc["sub_run"]["tool_calls"]:
                    L.append(f"    - sub `{s['name']}` {json.dumps(s['input'])[:200]}")
            if tc["name"] in ("ask_line", "ask_batch") and isinstance(tc.get("result"), dict):
                L.append(f"    - {'line' if tc['name'] == 'ask_line' else 'batch'} answer: {str(tc['result'].get('answer'))[:300]}")
        L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8")


def main(argv=None):
    global ARCH, MEMORY, CRITIC, SAMPLING, KEEP_REASONING, FORMAT_RETRIES, MAX_TOKENS, BOARD_EXTRA, LINE_REFS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="kept for runner compatibility (not read)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default=None); ap.add_argument("--api-key-env", default=None)
    ap.add_argument("--temperature", type=float); ap.add_argument("--top-p", type=float)
    ap.add_argument("--seed", type=int); ap.add_argument("--reasoning-effort"); ap.add_argument("--extra-body")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--price-in", type=float); ap.add_argument("--price-out", type=float)
    ap.add_argument("--keep-reasoning", action="store_true"); ap.add_argument("--format-retries", type=int, default=0)
    ap.add_argument("--run-note"); ap.add_argument("--save-json"); ap.add_argument("--save-trace")
    ap.add_argument("--design")
    ap.add_argument("--task-set", choices=["p4-plant"], default="p4-plant")
    ap.add_argument("--only-tasks", default=None)
    ap.add_argument("--arch", choices=["A1", "A3", "A3L", "A3B"], default="A1")
    ap.add_argument("--memory", choices=["M1", "M2"], default="M1")
    ap.add_argument("--critic", choices=["on", "off"], default="off")
    ap.add_argument("--cohort-size", type=int, default=16)
    ap.add_argument("--cohort-seed", type=int, default=None, help="default: first seed meeting the seed rule")
    ap.add_argument("--max-tool-calls", type=int, default=20); ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--request-timeout-s", type=float, default=3600.0,
                    help="client timeout per LLM request (default 3600 s; v1.0.1 used the client default, 600 s)")
    ap.add_argument("--board-extra", choices=["none", "flags", "decisions"], default="none",
                    help="E2: code adds escalation flags, or applies the whole policy, on the board (needs A1, M2, no critic)")
    ap.add_argument("--line-refs", choices=["on", "off"], default="off",
                    help="E3: with --arch A3L, line answers are stored under result ids the coordinator may cite")
    a = ap.parse_args(argv)
    if a.arch in ("A3L", "A3B") and (a.memory != "M2" or a.critic == "on" or a.board_extra != "none"):
        ap.error(f"--arch {a.arch} needs --memory M2 --critic off --board-extra none")
    if a.line_refs == "on" and a.arch not in ("A3L", "A3B"):
        ap.error("--line-refs on needs --arch A3L or A3B")
    if a.critic == "on" and a.memory != "M2":
        ap.error("--critic on needs --memory M2")
    if a.board_extra != "none" and (a.arch != "A1" or a.memory != "M2" or a.critic == "on"):
        ap.error("--board-extra needs --arch A1 --memory M2 --critic off")
    ARCH, MEMORY, CRITIC = a.arch, a.memory, a.critic == "on"
    BOARD_EXTRA = a.board_extra
    LINE_REFS = a.line_refs == "on"
    SAMPLING = {"temperature": a.temperature, "top_p": a.top_p, "seed": a.seed, "reasoning_effort": a.reasoning_effort,
                "extra_body": json.loads(a.extra_body) if a.extra_body else None}
    KEEP_REASONING, FORMAT_RETRIES, MAX_TOKENS = a.keep_reasoning, a.format_retries, a.max_tokens
    seed = a.cohort_seed if a.cohort_seed is not None else PL.first_seed(a.cohort_size)
    cohort = PL.sample_cohort(a.cohort_size, seed)
    key = os.environ.get(a.api_key_env, "").strip() if a.api_key_env else None
    client = OpenAI(base_url=a.base_url, api_key=key or "local-no-key", max_retries=0 if a.format_retries else 2,
                    timeout=a.request_timeout_s)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"P4 harness v{HARNESS_VERSION}: arch={ARCH} memory={MEMORY} critic={a.critic} line_refs={a.line_refs} N={len(cohort)} seed={seed}")
    only = set(a.only_tasks.split(",")) if a.only_tasks else None
    res = run(client, a.model, cohort, (a.max_tool_calls, a.max_turns), only)
    if a.save_json:
        Path(a.save_json).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        meta = {"harness_version": HARNESS_VERSION, "substrate": "plant", "task_set": a.task_set, "arch": ARCH,
                "memory": MEMORY, "critic": CRITIC, "design": a.design, "cohort_size": len(cohort), "cohort_seed": seed,
                "cohort": cohort, "model": a.model, "base_url": a.base_url, "sampling": SAMPLING,
                "keep_reasoning": KEEP_REASONING, "format_retries": FORMAT_RETRIES, "max_tokens_per_call": MAX_TOKENS,
                "max_tool_calls": a.max_tool_calls, "max_turns": a.max_turns, "sub_max_tool_calls": SUB_MAX_TOOL_CALLS,
                "sub_max_turns": SUB_MAX_TURNS, "line_max_tool_calls": LINE_BUDGET[0], "line_max_turns": LINE_BUDGET[1], "critic_max": CRITIC_MAX, "price": [a.price_in, a.price_out],
                "run_note": a.run_note, "request_timeout_s": a.request_timeout_s, "board_extra": BOARD_EXTRA, "line_refs": LINE_REFS, "argv": sys.argv, "started_utc": started,
                "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "plant": {"new_material": PL.NEW_MATERIAL, "conf_min": PL.CONF_MIN, "line_weights": PL.LINE_WEIGHTS}}
        Path(a.save_json + ".meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    if a.save_trace:
        write_trace(res, a.save_trace)
    print(f"correct {sum(r['correct'] for r in res)}/{len(res)}")


if __name__ == "__main__":
    main()
