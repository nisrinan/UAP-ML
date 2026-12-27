"""Forward-pass FNN murni numpy (inference; Dropout dilewati)."""
import json, numpy as np

class NumpyFNN:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False); self.z = z
        self.spec = json.loads(str(z["spec"]))

    def predict_proba(self, X):
        x = np.asarray(X, dtype="float64")
        for kind, i, extra in self.spec:
            if kind == "dense":
                x = x @ self.z[f"W{i}"] + self.z[f"b{i}"]
                x = np.maximum(x, 0) if extra == "relu" else 1 / (1 + np.exp(-x))
            else:
                x = self.z[f"g{i}"] * (x - self.z[f"mu{i}"]) / np.sqrt(self.z[f"var{i}"] + extra) + self.z[f"be{i}"]
        return x.ravel()
