"""SkyScore — web AI prediksi kepuasan penumpang maskapai (Flask)."""
import json, os
import joblib, numpy as np, pandas as pd, xgboost as xgb
from flask import Flask, jsonify, render_template, request
import features as F
from nn_numpy import NumpyFNN

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__)

booster_model = xgb.XGBClassifier(); booster_model.load_model(os.path.join(BASE, "models/xgb.json"))
booster = booster_model.get_booster()
scaler = joblib.load(os.path.join(BASE, "models/scaler.joblib"))
fnn = NumpyFNN(os.path.join(BASE, "models/fnn_weights.npz"))
METRICS = json.load(open(os.path.join(BASE, "models/metrics.json")))

CAT = {"Gender": ["Male", "Female"], "Customer Type": ["Loyal Customer", "disloyal Customer"],
       "Type of Travel": ["Business travel", "Personal Travel"], "Class": ["Eco", "Eco Plus", "Business"]}
RANGES = {"Age": (7, 85), "Flight Distance": (30, 5000), "Departure Delay in Minutes": (0, 1600),
          "Arrival Delay in Minutes": (0, 1600)}
LABEL = {"Inflight wifi service": "Wi-Fi", "Departure/Arrival time convenient": "Kenyamanan jadwal",
         "Ease of Online booking": "Kemudahan booking online", "Gate location": "Lokasi gate",
         "Food and drink": "Makanan & minuman", "Online boarding": "Online boarding", "Seat comfort": "Kenyamanan kursi",
         "Inflight entertainment": "Hiburan di pesawat", "On-board service": "Layanan on-board",
         "Leg room service": "Ruang kaki", "Baggage handling": "Penanganan bagasi", "Checkin service": "Layanan check-in",
         "Inflight service": "Layanan penerbangan", "Cleanliness": "Kebersihan", "Age": "Usia",
         "Flight Distance": "Jarak terbang", "Departure Delay in Minutes": "Delay keberangkatan",
         "Arrival Delay in Minutes": "Delay kedatangan", "Gender": "Gender", "Customer Type": "Tipe pelanggan",
         "Type of Travel": "Tipe perjalanan", "Class": "Kelas kabin"}


def parse(payload: dict) -> pd.DataFrame:
    row = {}
    for c, opts in CAT.items():
        v = payload.get(c)
        if v not in opts: raise ValueError(f"{c} harus salah satu dari {opts}")
        row[c] = v
    for c, (lo, hi) in RANGES.items():
        v = float(payload.get(c, 0)); row[c] = min(max(v, lo), hi)
    for c in F.RATING_COLS:
        v = int(payload.get(c, 3)); row[c] = min(max(v, 0), 5)
    return pd.DataFrame([row])


def p_xgb(X):  return booster_model.predict_proba(X)[:, 1]
def p_fnn(X):
    Z = X.copy(); Z[F.CONT_COLS] = scaler.transform(X[F.CONT_COLS]); return fnn.predict_proba(Z.values)


@app.route("/")
def index():
    return render_template("index.html", cat=CAT, ratings=F.RATING_COLS, label=LABEL)


@app.route("/compare")
def compare():
    return render_template("compare.html", m=METRICS)


def analyze(payload: dict) -> dict:
    """Prediksi 2 model + SHAP + simulasi. Dipakai bersama oleh Flask dan streamlit_app.py."""
    X = F.encode(parse(payload))
    px, pf = float(p_xgb(X)[0]), float(p_fnn(X)[0])
    # SHAP per-prediksi (TreeSHAP bawaan XGBoost): kontribusi tiap fitur pada log-odds
    contrib = booster.predict(xgb.DMatrix(X), pred_contribs=True)[0]
    shap_rows = sorted(({"feature": LABEL[f], "value": float(X.iloc[0][f]), "shap": float(s)}
                        for f, s in zip(F.FEATURES, contrib[:-1])), key=lambda r: -abs(r["shap"]))[:8]
    # "Bagaimana kalau ...": naikkan tiap rating +1 -> seberapa naik peluang puas?
    what_if = []
    for c in F.RATING_COLS:
        v = int(X.iloc[0][c])
        if v >= 5: continue
        X2 = X.copy(); X2.at[X.index[0], c] = v + 1
        what_if.append({"feature": LABEL[c], "from": v, "to": v + 1, "delta": float(p_xgb(X2)[0]) - px})
    what_if = sorted(what_if, key=lambda r: -r["delta"])[:4]
    avg = (px + pf) / 2
    return dict(xgb=px, fnn=pf, avg=avg, verdict="satisfied" if avg >= .5 else "dissatisfied",
                agree=(px >= .5) == (pf >= .5), base=float(contrib[-1]), shap=shap_rows, what_if=what_if)


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        return jsonify(analyze(request.get_json(force=True)))
    except (ValueError, TypeError, KeyError) as e:
        return jsonify(error=str(e)), 400


@app.route("/api/metrics")
def metrics(): return jsonify(METRICS)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
