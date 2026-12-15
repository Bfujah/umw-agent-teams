"""Unknown-fault tool on the 200-weld dataset: Lu's detector (ood_lu.py) on the 100 manual
features. Validation: each horn/anvil class held out as the unknown class in turn; known-class
false alarms measured out of fold. Deployment table: detector trained on all 4 classes, each
weld scored with its own fold left out (5-fold cross-fitting)."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from ood_lu import LuOOD
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
A = pd.read_csv(os.path.join(D, "features.csv")); T = pd.read_excel(os.path.join(D, "TensileTest_2020-02-29.xlsx"))
X = A[[c for c in A.columns if c != "ToolCondition"]].values.astype(float); y = A.ToolCondition.values
res = {"held_out": {}}
for c in range(4):
    k, u = y != c, y == c
    Xk, yk = X[k], y[k]; fa = np.zeros(len(yk), bool); rk = np.zeros(len(yk)); ru = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=10).split(Xk, yk):
        m = LuOOD().fit(Xk[tr], yk[tr]); uu, _, s, _ = m.predict(Xk[te]); fa[te] = uu; rk[te] = s
        ru.append(m.predict(X[u])[2])
    ru = np.median(ru, axis=0)
    res["held_out"][int(c)] = {"known_false_alarm_cv": round(float(fa.mean()), 3), "unknown_detection": round(float((ru > 1).mean()), 3),
                              "auc": round(float(roc_auc_score(np.r_[np.zeros(len(rk)), np.ones(len(ru))], np.r_[rk, ru])), 3)}
flag = np.zeros(len(y), bool); ratio = np.zeros(len(y)); near = np.zeros(len(y), int)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=10).split(X, y):
    m = LuOOD().fit(X[tr], y[tr]); uu, nn, s, _ = m.predict(X[te]); flag[te] = uu; ratio[te] = s; near[te] = nn
res["deployment_flag_rate"] = round(float(flag.mean()), 3)
pd.DataFrame({"weld": T.CycleCount.values, "row": np.arange(len(y)), "unknown": flag, "envelope_ratio": ratio.round(4),
              "nearest_label": near}).to_csv(os.path.join(H, "tables", "ood_200.csv"), index=False)
json.dump(res, open(os.path.join(H, "tables", "ood_200_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
