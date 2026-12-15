"""Unknown-fault (out-of-distribution) detector, ported from Kuan-Chieh Lu,
"Unknown detection (2).py" (PhD dissertation, UIUC 2025, Ch. 4).

Method (as in Lu's script):
  1. MLP(150, 100, 50), relu, adam, max_iter 300, random_state 10, trained on the known classes.
  2. Pass every sample through the first two hidden layers (100 activations).
  3. For each known class: standardize that class's activations, fit PCA with 30 components,
     threshold_p = sigma * std of the class's scores on component p (sigma = 3).
  4. A new sample belongs to class c if |score_p| < threshold_p for components 5..28
     (Lu's decision line uses newX[:, 5:-1]); it is UNKNOWN if no known class accepts it.
Inputs here are our 624 DWT features (Meng et al. 2023), standardized, instead of Lu's
GA-selected segment features, which are not in the shared folder.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

L_PC, PC_LO, PC_HI = 30, 5, 29  # components 5..28 inclusive, as in Lu's newX[:, 5:-1]


def hidden(model, X, n_layers=2):
    h = X
    for i in range(n_layers):
        h = np.maximum(h @ model.coefs_[i] + model.intercepts_[i], 0.0)
    return h


class LuOOD:
    def __init__(self, sigma=3.0, seed=10):
        self.sigma, self.seed = sigma, seed

    def fit(self, X, y):
        self.sc = StandardScaler().fit(X)
        Xs = self.sc.transform(X)
        self.mlp = MLPClassifier(hidden_layer_sizes=(150, 100, 50), max_iter=300, activation="relu",
                                 solver="adam", random_state=self.seed).fit(Xs, y)
        H = hidden(self.mlp, Xs)
        self.cls = []
        for c in np.unique(y):
            Hc = H[y == c]
            st = StandardScaler().fit(Hc)
            n = min(L_PC, Hc.shape[0] - 1, Hc.shape[1])
            pca = PCA(n_components=n).fit(st.transform(Hc))
            sd = pca.transform(st.transform(Hc)).std(axis=0)
            self.cls.append((c, st, pca, sd))
        return self

    def scores(self, X):
        """Per class: max over components 5..28 of |score| / (sigma * sd); <1 means accepted."""
        H = hidden(self.mlp, self.sc.transform(X))
        out = {}
        for c, st, pca, sd in self.cls:
            Z = pca.transform(st.transform(H))
            hi = min(PC_HI, Z.shape[1])
            r = np.abs(Z[:, PC_LO:hi]) / (self.sigma * np.maximum(sd[PC_LO:hi], 1e-12))
            out[c] = r.max(axis=1)
        return out

    def predict(self, X):
        s = self.scores(X)
        names = list(s)
        M = np.column_stack([s[c] for c in names])
        accepted = M < 1.0
        unknown = ~accepted.any(axis=1)
        nearest = np.array(names)[M.argmin(axis=1)]
        return unknown, nearest, M.min(axis=1), {c: s[c] for c in names}
