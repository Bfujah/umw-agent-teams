"""Validate and build the unknown-fault tool on the 270-weld dataset.

Validation A (Lu's experiment): known = 6 classes (tool New/Worn x 3 surfaces), unknown = all
90 Damaged-tool welds. Known-class false alarms are measured out of fold (5-fold stratified CV
over the known welds), not on training welds.
Validation B: hold out each of the 9 tool/surface classes in turn as the unknown class.
Deployment table: every readable weld scored by a detector trained on all 9 classes with that
weld's fold left out (5-fold cross-fitting), so a flag means the weld is atypical for its own
kind, not that it was memorized. Also the 'Damaged held out' variant (Lu's scenario).
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0, os.path.dirname(__file__))
from ood_lu import LuOOD

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = np.load(os.path.join(ROOT, "..", "UMW_Code", "results_v4", "features.npy"))
P = pd.read_csv(os.path.join(ROOT, "..", "UMW_Code", "Dataset", "Parameter.csv"), encoding="utf-8-sig")
BAD = {12827, 12830}
ok = ~P.Cycle.isin(BAD).values
cls = (P.Tool + "/" + P.Surface).values
res = {}

def cv_known_false_alarm(known_mask, unk_mask, seed=10):
    Xk, yk = X[known_mask], cls[known_mask]
    fa = np.zeros(len(yk), bool)
    det = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xk, yk):
        m = LuOOD().fit(Xk[tr], yk[tr])
        fa[te] = m.predict(Xk[te])[0]
        det.append(m.predict(X[unk_mask])[0])
    det = np.mean(det, axis=0)  # fraction of folds flagging each unknown weld
    return float(fa.mean()), float((det >= 0.5).mean()), int(fa.sum()), int(len(fa))

# A: Damaged as unknown (Lu)
known = ok & (P.Tool.values != "Damaged"); unk = ok & (P.Tool.values == "Damaged")
fa, dr, nfa, nk = cv_known_false_alarm(known, unk)
m_all_known = LuOOD().fit(X[known], cls[known])
in_sample_fa = float(m_all_known.predict(X[known])[0].mean())
res["A_damaged_unknown"] = {"known_false_alarm_rate_cv": fa, "known_false_alarms": f"{nfa}/{nk}",
                            "unknown_detection_rate": dr, "n_unknown": int(unk.sum()),
                            "known_false_alarm_rate_in_sample": in_sample_fa,
                            "lu_reported": "Ch.4 Fig. 4.2a: 169/180 known accepted (11 false alarms, in-sample), 90/90 Damaged flagged"}
# B: each class held out
B = {}
for c in sorted(set(cls)):
    k = ok & (cls != c); u = ok & (cls == c)
    fa, dr, nfa, nk = cv_known_false_alarm(k, u)
    B[c] = {"known_false_alarm_rate_cv": round(fa, 3), "unknown_detection_rate": round(dr, 3)}
res["B_each_class_held_out"] = B
# deployment tables
rows = []
yk = cls[ok]; idx = np.flatnonzero(ok)
flag = np.zeros(len(P), dtype=object); near = np.zeros(len(P), dtype=object); marg = np.full(len(P), np.nan)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=10).split(X[ok], yk):
    m = LuOOD().fit(X[idx[tr]], yk[tr])
    u, n, s, _ = m.predict(X[idx[te]])
    flag[idx[te]] = u; near[idx[te]] = n; marg[idx[te]] = s
u2, n2, s2, _ = m_all_known.predict(X)
T = pd.DataFrame({"cycle": P.Cycle, "tool": P.Tool, "surface": P.Surface, "readable": ok,
                  "unknown_all9": [bool(f) if r else None for f, r in zip(flag, ok)],
                  "nearest_class_all9": [x if r else None for x, r in zip(near, ok)],
                  "envelope_ratio_all9": np.where(ok, np.round(marg, 4), np.nan),
                  "unknown_damaged_held_out": np.where(ok, u2, None),
                  "envelope_ratio_damaged_held_out": np.where(ok, np.round(s2, 4), np.nan)})
res["deployment_all9_flag_rate"] = float(pd.Series(flag[ok]).astype(bool).mean())
os.makedirs(os.path.join(os.path.dirname(__file__), "tables"), exist_ok=True)
T.to_csv(os.path.join(os.path.dirname(__file__), "tables", "ood_270.csv"), index=False)
json.dump(res, open(os.path.join(os.path.dirname(__file__), "tables", "ood_270_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
