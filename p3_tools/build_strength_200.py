"""SUPERSEDED for deployment by strength_200_candidates.py (gbm_shallow); kept as the PIEL-MF replication attempt.
Strength-prediction tool on the 200-weld tensile dataset: PIEL case study 1 (Meng & Shao
2022, Sec. 3.1) with manual features (their 'PIEL-MF'), using our PIEL replication
(UMW_Code/PIEL2/piel/piel_cs1.py): an MLP(64, 32, 16) tool-condition classifier routes each
weld to a per-condition gradient-boosting ensemble trained on features with |r| > 0.35.
xgboost/lightgbm/catboost are not installed in this environment, so the ensemble uses its
documented fallback (sklearn GradientBoostingRegressor). 5-fold cross-fitting: every weld's
prediction comes from a model that never saw it. Measured strength stays hidden (physical key).
Paper (Table 5, 70/30 split): PIEL-MF test RMSE 16.46 N, R2 0.13; GlobAvg 18.32 N."""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(H, "..", "..", "UMW_Code", "PIEL2"))
from piel.piel_cs1 import PIEL_CS1
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
A = pd.read_csv(os.path.join(D, "features.csv")); M = pd.read_csv(os.path.join(D, "maxloads.csv"))
T = pd.read_excel(os.path.join(D, "TensileTest_2020-02-29.xlsx"))
FEAT = [c for c in A.columns if c != "ToolCondition"]
X, y, p = A[FEAT].values.astype(float), M.UTS.values.astype(float), A.ToolCondition.values
assert np.allclose(y, T.UTS.values, atol=0.01)
pred = np.zeros(len(y)); t0 = time.time()
for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, p)):
    m = PIEL_CS1(cv_folds=3, random_state=0).fit(X[tr], y[tr], p[tr])
    pred[te] = m.predict(X[te]); print("fold", k, round(time.time() - t0), "s", flush=True)
rmse = float(np.sqrt(np.mean((pred - y) ** 2))); r2 = float(1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2))
glob = float(np.sqrt(np.mean((y - y.mean()) ** 2)))
res = {"oof_rmse_N": round(rmse, 2), "oof_r2": round(r2, 3), "glob_avg_rmse_N": round(glob, 2), "mae_N": round(float(np.mean(np.abs(pred - y))), 2),
       "paper_piel_mf": {"test_rmse": 16.46, "r2": 0.13}, "paper_globavg_rmse": 18.32,
       "ensemble_backend": "sklearn GradientBoostingRegressor (fallback)"}
out = pd.DataFrame({"weld": T.CycleCount.values, "row": np.arange(len(y)), "pred_strength_N": pred.round(3),
                    "measured_uts_N": y.round(3), "true_label": p})
out.to_csv(os.path.join(H, "tables", "strength_200.csv"), index=False)
json.dump(res, open(os.path.join(H, "tables", "strength_200_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
