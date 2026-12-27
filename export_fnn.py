"""Ekspor bobot FNN Keras -> numpy, supaya web tidak perlu TensorFlow (ringan untuk deploy)."""
import numpy as np
from tensorflow import keras
m = keras.models.load_model("models/fnn.keras")
arrs, spec = {}, []
for i, l in enumerate(m.layers):
    n = l.__class__.__name__
    if n == "Dense":
        W, b = l.get_weights(); arrs[f"W{i}"], arrs[f"b{i}"] = W, b
        spec.append(("dense", i, l.get_config()["activation"]))
    elif n == "BatchNormalization":
        g, be, mu, var = l.get_weights()
        arrs[f"g{i}"], arrs[f"be{i}"], arrs[f"mu{i}"], arrs[f"var{i}"] = g, be, mu, var
        spec.append(("bn", i, float(l.epsilon)))
import json
arrs["spec"] = np.array(json.dumps(spec))
np.savez("models/fnn_weights.npz", **arrs)
print("OK", spec)
