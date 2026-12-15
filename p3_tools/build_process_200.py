"""Process-envelope (compaction and energy) check on the 200-weld tensile dataset, in the spirit
of Lee et al. (2014: total energy and horn displacement vs weld attributes) and Guo et al.
(2016: univariate control limits on welder-log and LVDT features).
For each physical feature (welder-log energy and peak power, pre- and post-weld height, height
drop, LVDT displacement change), a robust z-score is computed against the welds of the other
four folds (median and 1.4826*MAD), so a weld never sets its own limits. A weld is flagged when
any |z| > 3. Reported: flag rate, and how well the largest |z| separates low-strength welds
(measured UTS in the bottom 10%), which the tool never sees."""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
A = pd.read_csv(os.path.join(D, "features.csv")); y = pd.read_csv(os.path.join(D, "maxloads.csv")).UTS.values
T = pd.read_excel(os.path.join(D, "TensileTest_2020-02-29.xlsx"))
F = pd.DataFrame({"energy_J": A.log_Energy, "peak_power": A.log_Power, "pre_height_mm": A.log_PreHeight,
                  "post_height_mm": A.log_PostHeight, "height_drop_mm": A.log_PreHeight - A.log_PostHeight,
                  "lvdt_disp_change": A.Disp_change})
Z = np.zeros(F.shape)
for tr, te in KFold(5, shuffle=True, random_state=0).split(F):
    med = F.iloc[tr].median(); mad = 1.4826 * (F.iloc[tr] - med).abs().median()
    Z[te] = ((F.iloc[te] - med) / mad.replace(0, np.nan)).fillna(0).values
zmax = np.abs(Z).max(1); flag = zmax > 3
low = y < np.quantile(y, 0.10)
res = {"flag_rate": round(float(flag.mean()), 3), "n_flagged": int(flag.sum()),
       "auc_max_abs_z_for_low_strength_bottom10pct": round(float(roc_auc_score(low, zmax)), 3),
       "low_strength_rate_flagged": round(float(low[flag].mean()), 3) if flag.any() else None,
       "low_strength_rate_not_flagged": round(float(low[~flag].mean()), 3),
       "per_feature_auc_low_strength": {c: round(float(max(roc_auc_score(low, F[c]), roc_auc_score(low, -F[c]))), 3) for c in F},
       "flag_rate_by_true_condition": {int(k): round(float(flag[A.ToolCondition.values == k].mean()), 3) for k in range(4)}}
out = pd.DataFrame({"weld": T.CycleCount.values, "row": np.arange(len(y))})
for i, c in enumerate(F.columns):
    out[c] = F[c].round(4); out[f"z_{c}"] = Z[:, i].round(3)
out["max_abs_z"] = zmax.round(3); out["process_flag"] = flag
out.to_csv(os.path.join(H, "tables", "process_200.csv"), index=False)
json.dump(res, open(os.path.join(H, "tables", "process_200_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
