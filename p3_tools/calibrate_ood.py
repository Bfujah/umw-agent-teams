"""Calibrated threshold for the unknown-fault tools. Lu's fixed 3-sigma envelope gives 31-40%
false alarms on out-of-fold known welds, so we also provide a flag whose threshold on the
envelope ratio is the 90th percentile of out-of-fold KNOWN-weld ratios (target 10% false
alarm), pooled over the hold-out experiments. Detection at that threshold is reported."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from ood_lu import LuOOD
def pooled(X, y, held):
    K, U = [], []
    for c in held:
        k, u = y != c, y == c; Xk, yk = X[k], y[k]; ru = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=10).split(Xk, yk):
            m = LuOOD().fit(Xk[tr], yk[tr]); K.append(m.predict(Xk[te])[2]); ru.append(m.predict(X[u])[2])
        U.append(np.median(ru, axis=0))
    return np.concatenate(K), np.concatenate(U)
out = {}
# 200 set
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
A = pd.read_csv(os.path.join(D, "features.csv"))
X = A[[c for c in A.columns if c != "ToolCondition"]].values.astype(float); y = A.ToolCondition.values
K, U = pooled(X, y, range(4)); t = float(np.quantile(K, 0.90))
out["set200"] = {"threshold": round(t, 4), "known_false_alarm": round(float((K > t).mean()), 3), "unknown_detection": round(float((U > t).mean()), 3)}
T = pd.read_csv(os.path.join(H, "tables", "ood_200.csv")); T["unknown_calibrated"] = T.envelope_ratio > t
T.to_csv(os.path.join(H, "tables", "ood_200.csv"), index=False)
# 270 set (Damaged held out = Lu's experiment, plus every tool class)
ROOT = os.path.dirname(H)
X2 = np.load(os.path.join(ROOT, "..", "UMW_Code", "results_v4", "features.npy"))
P = pd.read_csv(os.path.join(ROOT, "..", "UMW_Code", "Dataset", "Parameter.csv"), encoding="utf-8-sig")
ok = ~P.Cycle.isin({12827, 12830}).values
K2, U2 = pooled(X2[ok], (P.Tool + "/" + P.Surface).values[ok], sorted(set((P.Tool + "/" + P.Surface).values)))
t2 = float(np.quantile(K2, 0.90))
out["set270"] = {"threshold": round(t2, 4), "known_false_alarm": round(float((K2 > t2).mean()), 3), "unknown_detection": round(float((U2 > t2).mean()), 3)}
T2 = pd.read_csv(os.path.join(H, "tables", "ood_270.csv")); T2["unknown_all9_calibrated"] = np.where(T2.readable, T2.envelope_ratio_all9 > t2, None)
T2.to_csv(os.path.join(H, "tables", "ood_270.csv"), index=False)
json.dump(out, open(os.path.join(H, "tables", "ood_calibration.json"), "w"), indent=1); print(json.dumps(out, indent=1))
