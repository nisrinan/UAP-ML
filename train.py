"""Training: FNN (Keras) vs XGBoost pada Airline Passenger Satisfaction.
Jalankan:  python train.py
Output  :  models/, reports/ (grafik + metrics.json)
"""
import json, time, joblib, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, ParameterSampler
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)
import xgboost as xgb
import shap
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import features as F

SEED = 42
np.random.seed(SEED); tf.keras.utils.set_random_seed(SEED)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})

# ---------------------------------------------------------------- data
raw_tr = pd.read_csv("data/train.csv"); raw_te = pd.read_csv("data/test.csv")
X_all, y_all = F.encode(raw_tr), F.target(raw_tr)
X_te, y_te = F.encode(raw_te), F.target(raw_te)
X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.2, stratify=y_all, random_state=SEED)
print("train/val/test:", X_tr.shape, X_va.shape, X_te.shape, flush=True)

# ---------------------------------------------------------------- EDA
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
raw_tr[F.TARGET].value_counts().plot.bar(ax=ax[0], color=["#e07a5f", "#3d85c6"], rot=0); ax[0].set_title("Distribusi target")
sns.countplot(data=raw_tr, x="Class", hue=F.TARGET, ax=ax[1]); ax[1].set_title("Kepuasan per kelas kabin")
sns.countplot(data=raw_tr, x="Type of Travel", hue=F.TARGET, ax=ax[2]); ax[2].set_title("Kepuasan per tipe perjalanan")
plt.tight_layout(); plt.savefig("reports/eda_overview.png"); plt.close()
corr = X_all.assign(satisfied=y_all).corr()["satisfied"].drop("satisfied").sort_values()
plt.figure(figsize=(7, 7)); corr.plot.barh(color=np.where(corr > 0, "#3d85c6", "#e07a5f")); plt.title("Korelasi fitur dengan 'satisfied'")
plt.tight_layout(); plt.savefig("reports/eda_correlation.png"); plt.close()

def metrics(y, proba):
    pred = (proba >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred),
                recall=recall_score(y, pred), f1=f1_score(y, pred), roc_auc=roc_auc_score(y, proba),
                confusion=confusion_matrix(y, pred).tolist())

results, probas = {}, {}

# ---------------------------------------------------------------- XGBoost
t = time.time()
base = xgb.XGBClassifier(n_estimators=300, random_state=SEED, n_jobs=2, eval_metric="logloss")
base.fit(X_tr, y_tr)
results["XGBoost (default)"] = {"val": metrics(y_va, base.predict_proba(X_va)[:, 1]),
                                "test": metrics(y_te, base.predict_proba(X_te)[:, 1])}
print("xgb default", results["XGBoost (default)"]["val"]["accuracy"], flush=True)

space = {"max_depth": [4, 6, 8, 10], "learning_rate": [0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
         "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5], "reg_lambda": [1, 5, 10]}
best, best_params, search = -1, None, []
for p in ParameterSampler(space, n_iter=12, random_state=SEED):
    m = xgb.XGBClassifier(n_estimators=1000, early_stopping_rounds=40, random_state=SEED, n_jobs=2,
                          eval_metric="logloss", **p)
    m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    acc = accuracy_score(y_va, m.predict(X_va))
    search.append({**p, "best_iter": int(m.best_iteration), "val_acc": acc})
    if acc > best: best, best_params, best_m = acc, p, m
    print("  search", p, round(acc, 4), flush=True)
xgbm = best_m
probas["XGBoost (tuned)"] = xgbm.predict_proba(X_te)[:, 1]
results["XGBoost (tuned)"] = {"val": metrics(y_va, xgbm.predict_proba(X_va)[:, 1]),
                              "test": metrics(y_te, probas["XGBoost (tuned)"]),
                              "params": {**best_params, "n_estimators": int(xgbm.best_iteration) + 1}}
xgbm.save_model("models/xgb.json")
pd.DataFrame(search).sort_values("val_acc", ascending=False).to_csv("reports/xgb_search.csv", index=False)
print("xgb tuned", results["XGBoost (tuned)"]["val"]["accuracy"], f"{time.time()-t:.0f}s", flush=True)

# ---------------------------------------------------------------- FNN
scaler = StandardScaler().fit(X_tr[F.CONT_COLS])
def prep(X):
    Z = X.copy(); Z[F.CONT_COLS] = scaler.transform(X[F.CONT_COLS]); return Z.values.astype("float32")
Xtr_n, Xva_n, Xte_n = prep(X_tr), prep(X_va), prep(X_te)
joblib.dump(scaler, "models/scaler.joblib")

def build(units, drop, bn, lr):
    inp = keras.Input(shape=(Xtr_n.shape[1],)); x = inp
    for u in units:
        x = layers.Dense(u, activation="relu", kernel_initializer="he_normal")(x)
        if bn: x = layers.BatchNormalization()(x)
        if drop: x = layers.Dropout(drop)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy", metrics=["accuracy"])
    return m

cfgs = {"FNN baseline (64-32)": dict(units=[64, 32], drop=0.0, bn=False, lr=1e-3),
        "FNN improved (256-128-64, BN, Dropout)": dict(units=[256, 128, 64], drop=0.3, bn=True, lr=1e-3)}
histories, best_fnn, best_fnn_acc = {}, None, -1
for name, c in cfgs.items():
    tf.keras.utils.set_random_seed(SEED)
    m = build(**c); t = time.time()
    h = m.fit(Xtr_n, y_tr.values, validation_data=(Xva_n, y_va.values), epochs=60, batch_size=256, verbose=0,
              callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
                         keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)])
    histories[name] = h.history
    pv, pt = m.predict(Xva_n, verbose=0).ravel(), m.predict(Xte_n, verbose=0).ravel()
    results[name] = {"val": metrics(y_va, pv), "test": metrics(y_te, pt), "epochs": len(h.history["loss"]),
                     "config": c, "params": int(m.count_params())}
    print(name, results[name]["val"]["accuracy"], "epochs", len(h.history["loss"]), f"{time.time()-t:.0f}s", flush=True)
    if results[name]["val"]["accuracy"] > best_fnn_acc:
        best_fnn_acc, best_fnn, best_fnn_name, probas["FNN"] = results[name]["val"]["accuracy"], m, name, pt
best_fnn.save("models/fnn.keras")

# learning curves
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for name, h in histories.items():
    short = name.split(" (")[0]
    ax[0].plot(h["loss"], label=f"{short} train"); ax[0].plot(h["val_loss"], "--", label=f"{short} val")
    ax[1].plot(h["accuracy"], label=f"{short} train"); ax[1].plot(h["val_accuracy"], "--", label=f"{short} val")
ax[0].set_title("Loss"); ax[1].set_title("Accuracy"); ax[0].legend(fontsize=8); ax[0].set_xlabel("epoch"); ax[1].set_xlabel("epoch")
plt.tight_layout(); plt.savefig("reports/fnn_learning_curves.png"); plt.close()

# ---------------------------------------------------------------- perbandingan
final = {"FNN": best_fnn_name, "XGBoost": "XGBoost (tuned)"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
for lbl, key in final.items():
    pr = probas["FNN"] if lbl == "FNN" else probas["XGBoost (tuned)"]
    fpr, tpr, _ = roc_curve(y_te, pr); ax[0].plot(fpr, tpr, label=f"{lbl} (AUC={roc_auc_score(y_te, pr):.4f})")
ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("ROC curve (test)"); ax[0].legend(); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR")
names = ["accuracy", "precision", "recall", "f1", "roc_auc"]; w = 0.38
for i, (lbl, key) in enumerate(final.items()):
    ax[1].bar(np.arange(5) + i * w, [results[key]["test"][n] for n in names], w, label=lbl)
ax[1].set_xticks(np.arange(5) + w / 2); ax[1].set_xticklabels(names); ax[1].set_ylim(0.9, 1.0); ax[1].legend(); ax[1].set_title("Metrik (test)")
plt.tight_layout(); plt.savefig("reports/model_comparison.png"); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, (lbl, key) in zip(ax, final.items()):
    sns.heatmap(results[key]["test"]["confusion"], annot=True, fmt="d", cmap="Blues", ax=a, cbar=False,
                xticklabels=["Tidak puas", "Puas"], yticklabels=["Tidak puas", "Puas"]); a.set_title(f"Confusion matrix — {lbl}")
    a.set_xlabel("Prediksi"); a.set_ylabel("Aktual")
plt.tight_layout(); plt.savefig("reports/confusion_matrices.png"); plt.close()

# ---------------------------------------------------------------- SHAP (global)
bg = X_tr.sample(2000, random_state=SEED)
expl = shap.TreeExplainer(xgbm)
sv = expl.shap_values(bg)
plt.figure(); shap.summary_plot(sv, bg, show=False, max_display=15); plt.tight_layout(); plt.savefig("reports/shap_summary.png", bbox_inches="tight"); plt.close()
plt.figure(); shap.summary_plot(sv, bg, plot_type="bar", show=False, max_display=15); plt.tight_layout(); plt.savefig("reports/shap_bar.png", bbox_inches="tight"); plt.close()
imp = pd.Series(np.abs(sv).mean(0), index=F.FEATURES).sort_values(ascending=False)
imp.to_csv("reports/shap_importance.csv", header=["mean_abs_shap"])

# agreement
agree = float(((probas["FNN"] >= .5) == (probas["XGBoost (tuned)"] >= .5)).mean())
out = {"results": results, "final": final, "agreement_test": agree, "n_train": len(X_tr), "n_val": len(X_va), "n_test": len(X_te),
       "top_shap": imp.head(10).round(4).to_dict(), "defaults": {"arrival_fill": "departure_delay"}}
json.dump(out, open("models/metrics.json", "w"), indent=2)
print("SELESAI", flush=True)
