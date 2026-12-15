"""Compare simple strength models on the 200 welds (5-fold OOF, same folds)."""
import json, os
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
H = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(H, "..", "..", "UMW_Code", "Yuquan_MTL_Data", "MTL_Data", "Simple_Qasim")
A = pd.read_csv(os.path.join(D, "features.csv")); y = pd.read_csv(os.path.join(D, "maxloads.csv")).UTS.values
FEAT = [c for c in A.columns if c != "ToolCondition"]; X = A[FEAT].values.astype(float); p = A.ToolCondition.values
folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, p))
def oof(fit_pred):
    o = np.zeros(len(y))
    for tr, te in folds: o[te] = fit_pred(tr, te)
    return o
def classavg(tr, te):
    clf = make_pipeline(StandardScaler(), MLPClassifier((64, 32, 16), max_iter=2000, random_state=0)).fit(X[tr], p[tr])
    mu = {c: y[tr][p[tr] == c].mean() for c in np.unique(p[tr])}
    return np.array([mu[c] for c in clf.predict(X[te])])
C = {
 "glob_avg": lambda tr, te: np.full(len(te), y[tr].mean()),
 "class_avg_pred_condition": classavg,
 "ridge": lambda tr, te: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 30))).fit(X[tr], y[tr]).predict(X[te]),
 "random_forest": lambda tr, te: RandomForestRegressor(500, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(X[tr], y[tr]).predict(X[te]),
 "gbm_shallow": lambda tr, te: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=0).fit(X[tr], y[tr]).predict(X[te]),
}
res = {}
for k, f in C.items():
    o = oof(f); r = float(np.sqrt(np.mean((o - y) ** 2)))
    res[k] = {"rmse": round(r, 2), "r2": round(float(1 - np.sum((o - y) ** 2) / np.sum((y - y.mean()) ** 2)), 3)}
    np.save(os.path.join(H, "cache", f"strength200_oof_{k}.npy"), o)
json.dump(res, open(os.path.join(H, "tables", "strength_200_candidates.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
