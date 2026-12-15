"""Horn/anvil condition tool on the 200-weld tensile dataset (Nazir et al. 2021; Wu et al. 2022;
Meng & Shao 2022 case study 1).

Data: Yuquan_MTL_Data/MTL_Data/Simple_Qasim/features.csv (200 welds x 100 manual features,
welder-log, statistical, PSD and displacement features) with measured strength in maxloads.csv
(same row order as TensileTest_2020-02-29.xlsx, cycles 8720-8919).
Labels: features.csv coding (0 new/new, 1 new/worn, 2 worn horn/new anvil, 3 worn/worn). The
tensile workbook swaps 2 and 3; features.csv is used because it agrees with Wu et al. (2022),
whose 69.69 N weld (cycle 8902, row 182) is 'worn horn and worn anvil' = label 3 here, and with
the PIEL notebook (loads[150:200] = worn horn, worn anvil).
Training sets compared:
  (i) Nazir's 1,086 labelled welds (Data Processing_Qasim/features.csv; 50 psi, 50 um, 0.5 s),
      tested on the 200 (40 psi, 45 um, 0.5 s): a true cross-dataset test.
  (ii) 5-fold cross-fitting within the 200.
"""
import json, os
import numpy as np, pandas as pd
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data")
A = pd.read_csv(os.path.join(D, "Simple_Qasim", "features.csv"))
T = pd.read_excel(os.path.join(D, "Simple_Qasim", "TensileTest_2020-02-29.xlsx"))
N = pd.read_csv(os.path.join(D, "Data Processing_Qasim", "features.csv"))
FEAT = [c for c in A.columns if c != "ToolCondition"]
NAMES = {0: "new horn / new anvil", 1: "new horn / worn anvil", 2: "worn horn / new anvil", 3: "worn horn / worn anvil"}
Xa, ya = A[FEAT].values.astype(float), A.ToolCondition.values
Xn, yn = N[FEAT].values.astype(float), N.ToolCondition.values
def mlp():
    return make_pipeline(StandardScaler(), MLPClassifier((64, 32, 16), max_iter=2000, random_state=0))
def qda():
    return make_pipeline(StandardScaler(), QuadraticDiscriminantAnalysis(reg_param=0.1))
res = {"n_200": len(ya), "n_1086": len(yn), "class_counts_1086": {int(k): int(v) for k, v in zip(*np.unique(yn, return_counts=True))}}
cross = {}
for name, f in [("mlp", mlp), ("qda", qda)]:
    m = f().fit(Xn, yn); p = m.predict(Xa)
    cross[name] = {"acc_on_200": round(float((p == ya).mean()), 3),
                   "confusion_rows_true_0123": confusion_matrix(ya, p, labels=[0, 1, 2, 3]).tolist()}
res["cross_dataset_train1086_test200"] = cross
oof = {}
for name, f in [("mlp", mlp), ("qda", qda)]:
    p = np.zeros(len(ya), int); pr = np.zeros((len(ya), 4))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xa, ya):
        m = f().fit(Xa[tr], ya[tr]); p[te] = m.predict(Xa[te]); pr[te] = m.predict_proba(Xa[te])
    oof[name] = (p, pr)
    res.setdefault("within200_5fold", {})[name] = {"acc": round(float((p == ya).mean()), 3),
        "confusion_rows_true_0123": confusion_matrix(ya, p, labels=[0, 1, 2, 3]).tolist()}
best = max(oof, key=lambda k: (oof[k][0] == ya).mean())
p, pr = oof[best]
res["deployed"] = f"within-200 5-fold cross-fitted {best} (each weld predicted by a model not trained on it)"
out = pd.DataFrame({"weld": T.CycleCount.values, "row": np.arange(len(ya)), "true_label": ya,
                    "true_condition": [NAMES[int(v)] for v in ya], "pred_label": p,
                    "pred_condition": [NAMES[int(v)] for v in p], "pred_conf": pr.max(1).round(4)})
for k in range(4):
    out[f"p_{k}"] = pr[:, k].round(4)
out["horn_worn_pred"] = out.pred_label.isin([2, 3]); out["anvil_worn_pred"] = out.pred_label.isin([1, 3])
out.to_csv(os.path.join(H, "tables", "horn_anvil_200.csv"), index=False)
json.dump(res, open(os.path.join(H, "tables", "horn_anvil_200_validation.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
