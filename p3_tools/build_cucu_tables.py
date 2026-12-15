"""Cu-Cu DOE substrate for the P3 abstention experiment (E1).

Source: UMW_Code/strength_table.csv (237 Cu-Cu welds from the DOE peel study, Meng and Shao 2022;
out-of-fold PIEL strength predictions as used for P2's strength substrate; maxload_N = measured
T-peel strength, the physical key, never returned by a tool). Process settings: pressure,
amplitude, weld time per weld.
Writes tables/cucu_237.csv (weld, pred_strength_N, measured_N, settings, lo90/hi90/lo80/hi80) and
tables/cucu_237_validation.json. Intervals: leave-one-out split conformal on |measured - predicted|,
as for the 200-weld set (build_new_tools_200.py).
"""
import json, math, os
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); TB = os.path.join(H, "tables")
S = pd.read_csv(os.path.join(H, "..", "..", "UMW_Code", "strength_table.csv"))
S = S.rename(columns={"index": "weld", "maxload_N": "measured_N"})
S["weld"] = S.weld.astype(int)
assert S.weld.is_unique and len(S) == 237
r = (S.measured_N - S.pred_strength_N).values; absr = np.abs(r); n = len(S)
def loo_q(i, cov):
    o = np.sort(np.delete(absr, i)); k = min(len(o), math.ceil((len(o) + 1) * cov)); return float(o[k - 1])
out = {"n": n, "rmse_N": round(float(np.sqrt(np.mean(r ** 2))), 2),
       "r2": round(float(1 - (r ** 2).sum() / ((S.measured_N - S.measured_N.mean()) ** 2).sum()), 3),
       "settings_ranges": {c: [float(S[c].min()), float(S[c].max())] for c in ("pressure", "amplitude", "time")}}
for cov in (0.8, 0.9):
    q = np.array([loo_q(i, cov) for i in range(n)])
    S[f"lo{int(cov*100)}"] = np.round(S.pred_strength_N - q, 2); S[f"hi{int(cov*100)}"] = np.round(S.pred_strength_N + q, 2)
    inside = (S.measured_N >= S[f"lo{int(cov*100)}"]) & (S.measured_N <= S[f"hi{int(cov*100)}"])
    out[f"coverage_{cov}"] = round(float(inside.mean()), 3); out[f"halfwidth_{cov}_median_N"] = round(float(np.median(q)), 2)
S["residual_N"] = np.round(r, 4)
S.to_csv(os.path.join(TB, "cucu_237.csv"), index=False)
json.dump(out, open(os.path.join(TB, "cucu_237_validation.json"), "w"), indent=1)
print(json.dumps(out, indent=1)); print(S.weld.min(), S.weld.max())
