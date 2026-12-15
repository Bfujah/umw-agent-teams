"""P4 line L3 (multi-material line, Dataset2): build cross-fitted expert tables.

Inputs (UMW_Code):
  Yuquan_MTL_Data/MTL_Data/Transfer_Thick_Material/WL_{al_al,al_cu,cu_al,cu_cu}_v2.csv
      624 wavelet features + label; rows in blocks of 50 per condition code 00, 01, 10, 11, files 1..50
      in order (TransferLearning_Trials.ipynb: ind2code / code2num). WL_al_al_v2 has 199 rows. Checked
      2026-10-26 by correlating raw-signal statistics with the features: its al-al-11 block holds files
      1-49 (file 50 is missing, not file 27). File 27 of al-al-11 is invalid (readme.txt; its channels
      are shifted and its features are extreme outliers), so it is dropped here: 798 welds.
      Numeric file order (1, 2, ..., 50) was also checked on cu-cu-01 (correlation 0.81 vs 0.44 for
      lexicographic order).
  Dataset2/<mat>-<code>/thickness.xlsx  (Number, PreThickness, PostThickness; mm)

Experts written to tables/ (one row per weld; every value out of fold):
  l3_condition.csv
    cond_within_*   horn/anvil condition from a classifier trained on the same material (5-fold, stratified)
    cond_cross_*    from a classifier trained on the other three materials only (leave-one-material-out),
                    the "plant-wide model meets a new material" case
  l3_thickness.csv
    post_pred_mm, post_lo90_mm, post_hi90_mm  post-weld thickness from features + pre-thickness
    (5-fold within material; 90% split-conformal interval from the material's out-of-fold residuals,
    leave-one-out)
  l3_validation.json  accuracies, confusion matrices, thickness RMSE / R2 / coverage
Truth columns (true_code, post_mm) are kept for grading and never returned by agent tools.

Usage: python build_l3_experts.py <UMW_Code dir> <out tables dir>
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix

UMW = sys.argv[1] if len(sys.argv) > 1 else "UMW_Code"
OUT = sys.argv[2] if len(sys.argv) > 2 else "tables"
MATS = ["al-al", "al-cu", "cu-al", "cu-cu"]
CODES = ["00", "01", "10", "11"]
SEED = 0
WL = os.path.join(UMW, "Yuquan_MTL_Data", "MTL_Data", "Transfer_Thick_Material")


def load():
    rows = []
    for m in MATS:
        df = pd.read_csv(os.path.join(WL, f"WL_{m.replace('-', '_')}_v2.csv"))
        X = df.drop(columns=["label"]).values
        lab = df["label"].astype(int).values
        k = 0
        for ci, code in enumerate(CODES):
            th = pd.read_excel(os.path.join(UMW, "Dataset2", f"{m}-{code}", "thickness.xlsx"))
            files = list(range(1, 50)) if (m == "al-al" and code == "11") else list(range(1, 51))
            for f in files:
                assert lab[k] == ci, (m, code, f, lab[k])
                if m == "al-al" and code == "11" and f == 27:      # invalid file (readme.txt)
                    k += 1
                    continue
                t = th[th.Number == f].iloc[0]
                rows.append({"weld": f"L3-{m}-{code}-{f:02d}", "material": m, "true_code": code, "label": ci,
                             "file": f, "pre_mm": float(t.PreThickness), "post_mm": float(t.PostThickness),
                             "x": X[k]})
                k += 1
        assert k == len(df), (m, k, len(df))
    return pd.DataFrame(rows)


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))


def main():
    os.makedirs(OUT, exist_ok=True)
    d = load()
    X = np.stack(d.x.values); y = d.label.values
    val = {"n": len(d), "materials": MATS, "codes": CODES,
           "note": "code = two digits for the two tools (00 both new, 11 both worn); which digit is the horn is to be confirmed"}
    pw = np.zeros((len(d), 4)); pc = np.zeros((len(d), 4))
    # within-material, 5-fold stratified
    for m in MATS:
        idx = np.where(d.material == m)[0]
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(idx, y[idx]):
            c = clf().fit(X[idx[tr]], y[idx[tr]]); pw[idx[te]] = c.predict_proba(X[idx[te]])
    # leave-one-material-out
    for m in MATS:
        te = np.where(d.material == m)[0]; tr = np.where(d.material != m)[0]
        c = clf().fit(X[tr], y[tr]); pc[te] = c.predict_proba(X[te])
    cond = d[["weld", "material", "true_code"]].copy()
    for tag, P in (("within", pw), ("cross", pc)):
        cond[f"cond_{tag}_pred"] = [CODES[i] for i in P.argmax(1)]
        cond[f"cond_{tag}_conf"] = P.max(1).round(4)
        for i, code in enumerate(CODES):
            cond[f"cond_{tag}_p{code}"] = P[:, i].round(4)
        acc = {m: float((P[d.material == m].argmax(1) == y[d.material == m]).mean()) for m in MATS}
        val[f"condition_{tag}"] = {"accuracy_by_material": {m: round(a, 3) for m, a in acc.items()},
                                   "accuracy_all": round(float((P.argmax(1) == y).mean()), 3),
                                   "confusion_rows_true_00_01_10_11": {m: confusion_matrix(y[d.material == m], P[d.material == m].argmax(1), labels=[0, 1, 2, 3]).tolist() for m in MATS}}
    cond.to_csv(os.path.join(OUT, "l3_condition.csv"), index=False)
    # thickness: post from features + pre, within material
    th = d[["weld", "material", "pre_mm", "post_mm"]].copy(); pred = np.zeros(len(d))
    Xt = np.c_[X, d.pre_mm.values]
    for m in MATS:
        idx = np.where(d.material == m)[0]
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(idx):
            r = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30))).fit(Xt[idx[tr]], d.post_mm.values[idx[tr]])
            pred[idx[te]] = r.predict(Xt[idx[te]])
    th["post_pred_mm"] = pred.round(4)
    res = d.post_mm.values - pred
    lo, hi = np.zeros(len(d)), np.zeros(len(d)); thv = {}
    for m in MATS:
        idx = np.where(d.material == m)[0]; r = np.abs(res[idx]); n = len(idx)
        for j, i in enumerate(idx):
            others = np.delete(r, j)
            q = np.sort(others)[int(np.ceil(0.9 * n)) - 1]          # LOO split-conformal, n-1 scores
            lo[i], hi[i] = pred[i] - q, pred[i] + q
        cov = float(((d.post_mm.values[idx] >= lo[idx]) & (d.post_mm.values[idx] <= hi[idx])).mean())
        ss = ((d.post_mm.values[idx] - d.post_mm.values[idx].mean()) ** 2).sum()
        thv[m] = {"rmse_mm": round(float(np.sqrt((res[idx] ** 2).mean())), 4),
                  "r2": round(float(1 - (res[idx] ** 2).sum() / ss), 3),
                  "sd_post_mm": round(float(d.post_mm.values[idx].std()), 4),
                  "coverage_90": round(cov, 3), "median_halfwidth_90_mm": round(float(np.median(hi[idx] - lo[idx]) / 2), 4)}
    th["post_lo90_mm"], th["post_hi90_mm"] = lo.round(4), hi.round(4)
    th.to_csv(os.path.join(OUT, "l3_thickness.csv"), index=False)
    val["thickness"] = thv
    json.dump(val, open(os.path.join(OUT, "l3_validation.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in val.items() if k != "note"}, indent=1)[:3000])


if __name__ == "__main__":
    main()
