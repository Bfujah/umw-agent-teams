"""Shared loader for the per-question tables written by the analyze_p4*.py scripts.

Reads results/analysis/{e0,e2,e3,e4}/*questions.csv (local models only) into one table with one
row per (model, design, N, replicate, question) and a 0/1 column `ok`. The E2 table repeats the
E0 A1M2 cells at 16 to 64 welds as its reference; duplicates are dropped, keeping the last copy.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = [("e0/p4_questions.csv", "cell"), ("e2/p4_e2_questions.csv", "design"),
           ("e3/p4_e3_questions.csv", "design"), ("e4/p4_e4_questions.csv", "design")]


def load_local(analysis_dir=os.path.join(HERE, "results", "analysis")):
    parts = []
    for rel, col in SOURCES:
        d = pd.read_csv(os.path.join(analysis_dir, rel))
        d["design"] = d[col]
        d["model"] = d["model"].str.replace("@long", "", regex=False)
        d["ok"] = d["correct"].astype(str).str.lower().eq("true").astype(int)
        parts.append(d[["model", "design", "N", "rep", "task", "ok", "input_tokens", "latency_s"]])
    D = pd.concat(parts, ignore_index=True)
    return D.drop_duplicates(["model", "design", "N", "rep", "task"], keep="last")
