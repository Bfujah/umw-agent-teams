"""Three new P3 tools on the 200-weld tensile set (welds 8720-8919; 40 psi, 45 um, 0.5 s),
built only from data and out-of-fold predictions already in tables/:

1. strength_range_weld200: conformal prediction interval around the cross-fitted strength
   prediction. For weld i the half-width is the finite-sample quantile of |measured - predicted|
   over the OTHER 199 welds (leave-one-out split conformal), at 80% and 90% coverage. A
   per-condition (Mondrian) variant is evaluated and reported but not deployed unless it keeps
   coverage with narrower intervals.
2. model_reliability_weld200: how far to trust each model's output for this weld, from the
   out-of-fold validation: precision of the predicted horn/anvil class, accuracy of predictions in
   the same confidence band, strength error among welds predicted in the same condition, the
   detector's validated rates, and the process settings the models were trained on.
3. similar_welds_weld200 (computed at call time in tools.py): nearest earlier welds in the
   standardized 100-feature space and their measured strength. This script writes the feature
   matrix and evaluates a k-NN strength estimate out of sample.
Writes tables/strength_range_200.csv, tables/residuals_200.csv, tables/reliability_200.csv,
tables/features_200_std.npy and tables/new_tools_200_validation.json.
"""
import json, math, os
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler

H = os.path.dirname(os.path.abspath(__file__)); TB = os.path.join(H, "tables")
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
S = pd.read_csv(os.path.join(TB, "strength_200.csv"))
HA = pd.read_csv(os.path.join(TB, "horn_anvil_200.csv"))
assert (S.weld.values == HA.weld.values).all() and (S.weld.values == np.arange(8720, 8920)).all()
r = S.measured_uts_N.values - S.pred_strength_N.values
n = len(r)
out = {"n": n, "settings": {"pressure_psi": 40, "amplitude_um": 45, "weld_time_s": 0.5}}


def loo_q(absr, i, cov):
    o = np.delete(absr, i); m = len(o)
    k = min(m, math.ceil((m + 1) * cov))          # split-conformal rank
    return float(np.sort(o)[k - 1])


absr = np.abs(r)
rows = {"weld": S.weld.values, "pred_strength_N": S.pred_strength_N.values}
cov_res = {}
for cov in (0.8, 0.9):
    q = np.array([loo_q(absr, i, cov) for i in range(n)])
    lo, hi = S.pred_strength_N.values - q, S.pred_strength_N.values + q
    rows[f"lo{int(cov*100)}"] = np.round(lo, 2); rows[f"hi{int(cov*100)}"] = np.round(hi, 2)
    covered = (S.measured_uts_N.values >= lo) & (S.measured_uts_N.values <= hi)
    # Mondrian by PREDICTED horn/anvil condition
    qm = np.zeros(n)
    for c in np.unique(HA.pred_label):
        idx = np.flatnonzero(HA.pred_label.values == c)
        for j, i in enumerate(idx):
            qm[i] = loo_q(absr[idx], j, cov)
    cov_m = (np.abs(r) <= qm)
    cov_res[str(cov)] = {"global_coverage": round(float(covered.mean()), 3), "global_halfwidth_N": round(float(np.median(q)), 2),
                         "mondrian_coverage": round(float(cov_m.mean()), 3), "mondrian_median_halfwidth_N": round(float(np.median(qm)), 2),
                         "coverage_by_true_condition": {int(c): round(float(covered[HA.true_label.values == c].mean()), 3) for c in range(4)}}
out["strength_range"] = cov_res
out["strength_range"]["deployed"] = "global leave-one-out split conformal"
pd.DataFrame(rows).to_csv(os.path.join(TB, "strength_range_200.csv"), index=False)
pd.DataFrame({"weld": S.weld.values, "residual_N": np.round(r, 4)}).to_csv(os.path.join(TB, "residuals_200.csv"), index=False)

# --- reliability
yt, yp, conf = HA.true_label.values, HA.pred_label.values, HA.pred_conf.values
prec = {int(c): round(float((yt[yp == c] == c).mean()), 3) for c in range(4)}
bands = [(0.0, 0.6), (0.6, 0.9), (0.9, 1.01)]
band_acc = {}
for a, b in bands:
    m = (conf >= a) & (conf < b)
    band_acc[f"{a:.1f}-{min(b,1.0):.1f}"] = {"n": int(m.sum()), "accuracy": round(float((yt[m] == yp[m]).mean()), 3) if m.any() else None}
rmse_pred_cond = {int(c): round(float(np.sqrt(np.mean(r[yp == c] ** 2))), 2) for c in range(4)}
out["reliability"] = {"horn_anvil_precision_by_predicted_class": prec, "horn_anvil_accuracy_by_confidence": band_acc,
                      "strength_rmse_by_predicted_condition_N": rmse_pred_cond}
rel = []
for i in range(n):
    band = next(k for (a, b), k in zip(bands, band_acc) if a <= conf[i] < b)
    rel.append({"weld": int(S.weld[i]), "pred_label": int(yp[i]), "conf_band": band,
                "horn_anvil_class_precision": prec[int(yp[i])], "horn_anvil_band_accuracy": band_acc[band]["accuracy"],
                "strength_rmse_this_condition_N": rmse_pred_cond[int(yp[i])]})
pd.DataFrame(rel).to_csv(os.path.join(TB, "reliability_200.csv"), index=False)

# --- similar welds: standardized features + out-of-sample k-NN check
A = pd.read_csv(os.path.join(D, "features.csv"))
X = StandardScaler().fit_transform(A[[c for c in A.columns if c != "ToolCondition"]].values.astype(float))
np.save(os.path.join(TB, "features_200_std.npy"), X)
Dm = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)); np.fill_diagonal(Dm, np.inf)
y = S.measured_uts_N.values
knn = {}
for k in (5, 10, 20):
    nb = np.argsort(Dm, axis=1)[:, :k]
    est = y[nb].mean(1)
    knn[str(k)] = {"rmse_N": round(float(np.sqrt(np.mean((est - y) ** 2))), 2),
                   "corr_with_measured": round(float(np.corrcoef(est, y)[0, 1]), 3),
                   "corr_with_model_residual": round(float(np.corrcoef(est - S.pred_strength_N.values, r)[0, 1]), 3)}
out["similar_welds_knn_mean_leave_one_out"] = knn
out["model_rmse_N_for_reference"] = 16.84
json.dump(out, open(os.path.join(TB, "new_tools_200_validation.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
