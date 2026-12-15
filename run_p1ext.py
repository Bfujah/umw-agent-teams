"""
run_p1ext.py -- runs the Project 1 extension experiments from one config file.

For each experiment it loops over models, variants (e.g. thinking on / off),
conditions (task set or cohort), and replicates; it starts and stops the local
model server when a model needs one (llama.cpp llama-server, Ollama, ...),
waits until the server answers, skips any run whose result JSON already exists
(so an interrupted sweep resumes where it stopped), and logs every run.

Results land in   results/p1ext/<experiment>/<model-key>/<condition>[__<variant>]_r<rep>.json
with the harness's .md trace and .meta.json sidecar next to each JSON. The
runner adds model_key, model_label, experiment, condition, variant and rep to
the .meta.json so analyze_p1ext.py can group runs.

USAGE (project root)
  python run_p1ext.py --list                                   # experiments and models
  python run_p1ext.py --exp E1_ladder --dry-run                # print the commands only
  python run_p1ext.py --exp E1_ladder --models qwen3.5-4b --reps 1-3
  python run_p1ext.py --exp E4_position
  python run_p1ext.py --exp E1_ladder --smoke                  # smoke-test each server first
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse_reps(spec, default):
    if spec is None:
        spec = default
    if isinstance(spec, int):
        return list(range(1, spec + 1))
    if isinstance(spec, list):
        return [int(x) for x in spec]
    out = []
    for part in str(spec).split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def served_models(base_url: str) -> list[str]:
    """Model ids the server at base_url reports (empty if it does not answer)."""
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as fh:
            d = json.loads(fh.read().decode("utf-8"))
        return [str(x.get("id")) for x in d.get("data", [])]
    except Exception:  # noqa: BLE001
        return []


def expected_model(cmd: list[str]) -> str | None:
    """What the server command loads: the -hf repo:quant, or the -m file name."""
    if "-hf" in cmd:
        return cmd[cmd.index("-hf") + 1]
    if "-m" in cmd:
        return os.path.basename(cmd[cmd.index("-m") + 1])
    return None


def identity_ok(base_url: str, cmd: list[str]) -> tuple[bool, list[str]]:
    want = expected_model(cmd)
    ids = served_models(base_url)
    if want is None:
        return True, ids
    return any(want == i or want in i or i in want for i in ids), ids


def server_ready(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models", timeout=5) as fh:
            return fh.status == 200
    except Exception:  # noqa: BLE001
        return False


INSTALL_HELP = """
llama-server was not found. Install llama.cpp for Windows (one time):
  1. Open https://github.com/ggml-org/llama.cpp/releases and download, from the newest
     release, the Windows CUDA zip  llama-bXXXX-bin-win-cuda-<version>-x64.zip  AND the
     matching runtime zip  cudart-llama-bin-win-cuda-<version>-x64.zip  (same <version>;
     pick the highest CUDA version offered, the RTX 5090 is a Blackwell GPU).
  2. Unzip BOTH into the same folder, e.g. C:\\llama.cpp  (llama-server.exe and the
     cudart/cublas DLLs must sit side by side).
  3. Check it sees the GPU:   C:\\llama.cpp\\llama-server.exe --list-devices
  4. Put that path in p1ext_config.json  ->  "llama_server".
"""


def resolve_cmd(cmd: list[str], llama_server: str | None) -> list[str]:
    """Substitute {llama_server} and check the executable exists."""
    cmd = [(llama_server or "llama-server") if x == "{llama_server}" else x for x in cmd]
    exe = cmd[0]
    if not (os.path.isfile(exe) or shutil.which(exe)):
        raise SystemExit(f"\n[error] server executable not found: {exe}\n{INSTALL_HELP}")
    return cmd


class Server:
    """Starts a local model server, waits until /models answers, stops it."""

    def __init__(self, name: str, spec: dict, log_dir: Path, llama_server: str | None = None):
        self.name, self.spec, self.proc, self.reused = name, spec, None, False
        self.llama_server = llama_server
        self.log_path = log_dir / f"{name}.log"

    def start(self):
        url = self.spec["base_url"]
        if server_ready(url):
            ok, ids = identity_ok(url, self.spec["cmd"])
            if not ok:
                raise SystemExit(
                    f"\n[error] {url} is already serving {ids}, but {self.name} needs "
                    f"{expected_model(self.spec['cmd'])}.\nAnother run_p1ext.py (or a "
                    "llama-server you started) is using the port. Run one local-model "
                    "experiment at a time: wait for it to finish, or close that window, "
                    "then start this one again.")
            print(f"  [server] {self.name}: the right model is already running at {url}; "
                  "reusing it.")
            self.reused = True
            return
        self.spec = dict(self.spec, cmd=resolve_cmd(self.spec["cmd"], self.llama_server))
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n==== start {datetime.datetime.now().isoformat()} {self.spec['cmd']}\n")
        log.flush()
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        env = dict(os.environ, **{k: str(v) for k, v in self.spec.get("env", {}).items()})
        self.proc = subprocess.Popen(self.spec["cmd"], stdout=log, stderr=subprocess.STDOUT,
                                     creationflags=flags, env=env)
        timeout = self.spec.get("ready_timeout_s", 1800)
        t0 = time.time()
        print(f"  [server] starting {self.name} (log: {self.log_path}) ...", flush=True)
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server {self.name} exited with code {self.proc.returncode}; "
                                   f"see {self.log_path}")
            if server_ready(url):
                # llama-server answers /models while the weights still load; give a
                # short grace period and confirm with a tiny completion.
                if self._tiny_completion_ok(url):
                    print(f"  [server] {self.name} ready after {time.time() - t0:.0f}s")
                    return
            time.sleep(5)
        self.stop()
        raise RuntimeError(f"server {self.name} not ready after {timeout}s")

    @staticmethod
    def _tiny_completion_ok(url: str) -> bool:
        body = json.dumps({"model": "probe", "max_tokens": 1,
                           "messages": [{"role": "user", "content": "hi"}]}).encode()
        req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as fh:
                return fh.status == 200
        except Exception:  # noqa: BLE001
            return False

    def stop(self):
        if self.proc is None:
            return
        print(f"  [server] stopping {self.name}")
        try:
            self.proc.terminate()
            self.proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.proc.kill()
        self.proc = None
        time.sleep(5)          # let the GPU memory free up before the next model


def merged(*dicts):
    out = {}
    for d in dicts:
        for k, v in (d or {}).items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merged(out[k], v)
            else:
                out[k] = v
    return out


def harness_cmd(cfg, model_key, m, variant, cond, rep, json_path, exp=None):
    v = (m.get("variants") or {}).get(variant, {}) if variant else {}
    exp = exp or {}
    # An experiment may pin its own harness file ("harness") and add per-model
    # harness arguments ("model_args": {model_key: [...]}), e.g. --prompt-cache
    # for the Anthropic models only.
    cmd = [sys.executable, str(HERE / exp.get("harness", cfg["harness"])), "--dataset", cfg["dataset"],
           "--model", m.get("model", model_key)]
    base_url = m.get("base_url") or (cfg["servers"][m["server"]]["base_url"] if m.get("server") else None)
    if base_url:
        cmd += ["--base-url", base_url]
    if m.get("api_key_env"):
        cmd += ["--api-key-env", m["api_key_env"]]
    sampling = merged(m.get("sampling"), v.get("sampling"))
    for key, flag in (("temperature", "--temperature"), ("top_p", "--top-p")):
        if sampling.get(key) is not None:
            cmd += [flag, str(sampling[key])]
    effort = v.get("reasoning_effort", m.get("reasoning_effort"))
    if effort:
        cmd += ["--reasoning-effort", effort]
    extra = merged(m.get("extra_body"), v.get("extra_body"))
    if extra:
        cmd += ["--extra-body", json.dumps(extra)]
    if m.get("seed_per_rep"):
        cmd += ["--seed", str(rep)]
    if m.get("price") is not None:
        cmd += ["--price-in", str(m["price"][0]), "--price-out", str(m["price"][1])]
    if m.get("max_tokens"):
        cmd += ["--max-tokens", str(m["max_tokens"])]
    cmd += list(m.get("harness_args", [])) + list(v.get("harness_args", []))
    cmd += list((exp.get("model_args") or {}).get(model_key, []))
    cmd += list(cond.get("args", []))
    note = "; ".join(x for x in (m.get("note"), f"variant={variant}" if variant else None) if x)
    if note:
        cmd += ["--run-note", note]
    cmd += ["--save-json", str(json_path), "--save-trace", str(json_path.with_suffix(".md"))]
    return cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "p1ext_config.json"))
    ap.add_argument("--exp", default=None)
    ap.add_argument("--models", nargs="+", default=None, help="Subset of model keys.")
    ap.add_argument("--reps", default=None, help="e.g. 1-3 or 4-10 (overrides the config).")
    ap.add_argument("--conditions", nargs="+", default=None, help="Subset of condition ids.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="Run smoke_test_local.py once per local server before its runs.")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--run-timeout-s", type=int, default=3 * 3600)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.list or not args.exp:
        print("Experiments:")
        for k, e in cfg["experiments"].items():
            print(f"  {k:<16} {e.get('description', '')}")
        print("Models:")
        for k, m in cfg["models"].items():
            print(f"  {k:<22} {m.get('label', '')}  {'(local server: ' + m['server'] + ')' if m.get('server') else ''}")
        return
    exp = cfg["experiments"][args.exp]
    out_root = HERE / cfg.get("out_root", "results/p1ext")
    conds = exp.get("conditions", [])
    if exp.get("conditions_file"):
        cf = HERE / exp["conditions_file"]
        if not cf.exists():
            sys.exit(f"{cf} not found. Run: python design_position_cohorts.py --dataset ...")
        conds = json.loads(cf.read_text())
    if args.conditions:
        conds = [c for c in conds if c["id"] in args.conditions]
    reps = parse_reps(args.reps, exp.get("reps", 3))
    models = args.models or exp["models"]
    unknown = [k for k in models if k not in cfg["models"]]
    if unknown:
        sys.exit(f"Unknown model keys: {unknown}")
    log_csv = out_root / "run_log.csv"
    out_root.mkdir(parents=True, exist_ok=True)

    plan = []
    for mk in models:
        m = cfg["models"][mk]
        variants = (exp.get("variant_sets") or {}).get(mk, [None])
        for var in variants:
            if var and var not in (m.get("variants") or {}):
                print(f"  [skip] {mk}: variant {var!r} not defined in the config")
                continue
            for c in conds:
                for r in reps:
                    stem = c["id"] + (f"__{var}" if var else "") + f"_r{r}"
                    plan.append((mk, var, c, r, out_root / args.exp / mk / f"{stem}.json"))
    todo = [p for p in plan if not p[4].exists()]
    print(f"{args.exp}: {len(plan)} runs planned, {len(plan) - len(todo)} already done, "
          f"{len(todo)} to run.")

    server, server_name = None, None
    try:
        for mk, var, c, r, jp in todo:
            m = cfg["models"][mk]
            cmd = harness_cmd(cfg, mk, m, var, c, r, jp, exp)
            if args.dry_run:
                print("  " + subprocess.list2cmdline(cmd))
                continue
            want = m.get("server")
            if want != server_name:
                if server:
                    server.stop()
                server, server_name = None, None
                if want:
                    server = Server(want, cfg["servers"][want], out_root / "server_logs",
                                    cfg.get("llama_server"))
                    server.start()
                    server_name = want
                    if args.smoke:
                        sm = out_root / "smoke" / f"{mk}"
                        sm.parent.mkdir(parents=True, exist_ok=True)
                        rc = subprocess.call([sys.executable, str(HERE / "smoke_test_local.py"),
                                              "--base-url", cfg["servers"][want]["base_url"],
                                              "--model", m.get("model", "local"),
                                              "--out", str(sm)])
                        if rc != 0:
                            print(f"  [smoke] {mk} FAILED required checks; skipping its runs. "
                                  f"See {sm}.json")
                            server.stop()
                            server, server_name = None, None
                            continue
            if want:
                # Guard against another runner swapping the model on the same port.
                ok, ids = identity_ok(cfg["servers"][want]["base_url"],
                                      cfg["servers"][want]["cmd"])
                if not ok:
                    raise SystemExit(f"\n[error] the server now serves {ids}, not "
                                     f"{expected_model(cfg['servers'][want]['cmd'])}. Another "
                                     "run_p1ext.py changed it. Stopping so no run is "
                                     "recorded under the wrong model; restart when the "
                                     "other run has finished.")
            jp.parent.mkdir(parents=True, exist_ok=True)
            print(f"\n=== {args.exp} | {mk} | {c['id']} | variant={var} | rep {r}", flush=True)
            t0 = time.time()
            try:
                # harness_env (config key, optional): extra environment variables for every harness
                # run, e.g. UMW_CHANNEL_NAMES=legacy for the P1/P2 configs (v0.1 sensor labels).
                henv = dict(os.environ, **{k: str(v) for k, v in cfg.get("harness_env", {}).items()})
                rc = subprocess.call(cmd, timeout=args.run_timeout_s, cwd=str(HERE), env=henv)
            except subprocess.TimeoutExpired:
                rc = "timeout"
            secs = round(time.time() - t0, 1)
            # A run where every task errored (e.g. the server died or the API key
            # is missing) is moved aside so a later invocation re-runs it.
            if jp.exists():
                try:
                    recs = json.loads(jp.read_text(encoding="utf-8"))
                    infra = ("RateLimitError", "APIConnectionError", "APITimeoutError",
                             "Error code: 429", "Error code: 502", "Error code: 503",
                             "Error code: 504", "Connection error",
                             "credit balance is too low", "insufficient_quota",
                             "exceeded your current quota", "RESOURCE_EXHAUSTED")
                    if recs and (all(r.get("error") for r in recs) or
                                 any(any(p in str(r.get("error") or "") for p in infra)
                                     for r in recs)):
                        failed = jp.with_name(jp.stem + ".failed.json")
                        jp.replace(failed)
                        print(f"  [warn] task errors (quota/network/server); moved to {failed.name} so it re-runs")
                        rc = rc or "all-tasks-errored"
                except Exception:  # noqa: BLE001
                    pass
            if want and jp.exists():
                ok, ids = identity_ok(cfg["servers"][want]["base_url"], cfg["servers"][want]["cmd"])
                if not ok:
                    bad = jp.with_name(jp.stem + ".wrongserver.json")
                    jp.replace(bad)
                    print(f"  [error] server changed to {ids} during the run; result moved to "
                          f"{bad.name} and will be re-run.")
                    rc = rc or "wrong-server"
            meta_p = Path(str(jp) + ".meta.json")
            if meta_p.exists():
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                meta.update({"model_key": mk, "model_label": m.get("label", mk),
                             "experiment": args.exp, "condition": c["id"], "variant": var,
                             "rep": r, "server_cmd": resolve_cmd(cfg["servers"][m["server"]]["cmd"],
                                                         cfg.get("llama_server"))
                             if m.get("server") else None})
                meta_p.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
            new = not log_csv.exists()
            with open(log_csv, "a", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(["time", "experiment", "model", "variant", "condition", "rep",
                                "return_code", "seconds", "json"])
                w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), args.exp, mk,
                            var or "", c["id"], r, rc, secs, str(jp.relative_to(HERE))])
            if rc != 0:
                print(f"  [warn] run returned {rc}; continuing.")
    finally:
        if server:
            server.stop()


if __name__ == "__main__":
    main()
