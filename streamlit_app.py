"""SkyScore versi Streamlit (untuk live demo). Model & perhitungan sama dengan app.py (Flask)."""
import os
import pandas as pd
import streamlit as st
import features as F
from app import BASE, CAT, LABEL, METRICS, RANGES, analyze

st.set_page_config(page_title="SkyScore — Prediksi Kepuasan Penumpang", page_icon="✈️", layout="wide")

st.html("""<style>
.brand{font-weight:800;font-size:1.3rem}.brand b{color:#ffb84d}
.verdict{font-size:1.4rem;font-weight:800;text-align:center}.good{color:#3ddc97}.bad{color:#ff6b6b}
.sub{color:#8fa2c8;font-size:.85rem;text-align:center;margin:4px 0 12px}
.gauge{height:18px;background:#18274a;border-radius:9px;overflow:hidden;margin:10px 0}
.gauge div{height:100%}
.big{font-size:3rem;font-weight:800;text-align:center;line-height:1.1}
.row{display:grid;grid-template-columns:140px 1fr 48px;gap:8px;align-items:center;font-size:.85rem;margin:5px 0}
.track{position:relative;height:16px;background:#18274a;border-radius:5px}
.mid{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#8fa2c8}
.b{position:absolute;top:2px;bottom:2px;border-radius:4px}
.wi{display:flex;justify-content:space-between;background:#18274a;border-radius:10px;padding:9px 12px;margin:6px 0;font-size:.9rem}
</style>""")

# Contoh cepat: urutan rating mengikuti F.RATING_COLS
PRESETS = {
    "💼 Bisnis puas": (["Male", "Loyal Customer", "Business travel", "Business"], [42, 2500, 0, 0],
                       [4, 4, 4, 4, 4, 5, 4, 5, 5, 5, 5, 5, 5, 5]),
    "🧳 Wisata, kecewa": (["Female", "disloyal Customer", "Personal Travel", "Eco"], [24, 600, 0, 0],
                          [2, 3, 2, 3, 2, 2, 2, 2, 3, 2, 3, 3, 3, 2]),
    "⏱ Delay parah": (["Male", "Loyal Customer", "Business travel", "Eco"], [50, 900, 240, 255], [3] * 14),
}
NUM_LABEL = {"Age": "Usia", "Flight Distance": "Jarak terbang (mil)",
             "Departure Delay in Minutes": "Delay berangkat (menit)",
             "Arrival Delay in Minutes": "Delay tiba (menit)"}
DEFAULT = (["Male", "Loyal Customer", "Business travel", "Eco"], [35, 1200, 0, 0], [3] * 14)


def apply_preset(preset):
    cats, nums, ratings = preset
    st.session_state.update(zip(CAT, cats))
    st.session_state.update(zip(F.NUM_COLS, nums))
    st.session_state.update(zip(F.RATING_COLS, ratings))


if "Gender" not in st.session_state:
    apply_preset(DEFAULT)


def show_result(d):
    good = d["avg"] >= .5
    color = "#3ddc97" if good else "#ff6b6b"
    st.html(f"""<div class="big">{d['avg']:.0%}</div><div class="sub">Peluang puas (rata-rata 2 model)</div>
    <div class="gauge"><div style="width:{d['avg']:.1%};background:{color}"></div></div>
    <div class="verdict {'good' if good else 'bad'}">{'Puas 😊' if good else 'Netral / Tidak puas 😕'}</div>
    <div class="sub">{'Kedua model sepakat.' if d['agree'] else '⚠ Kedua model berbeda pendapat: kasus ini borderline.'}</div>""")
    a, b = st.columns(2)
    a.metric("XGBoost", f"{d['xgb']:.1%}", border=True)
    b.metric("Feedforward NN", f"{d['fnn']:.1%}", border=True)

    st.subheader("Kenapa? (SHAP)")
    st.caption('Hijau mendorong ke "puas", merah mendorong ke "tidak puas". Berdasarkan XGBoost.')
    top = max(abs(s["shap"]) for s in d["shap"]) or 1
    st.html("".join(
        f"""<div class="row"><span>{s['feature']}</span><div class="track"><div class="mid"></div>
        <div class="b" style="{'left' if s['shap'] > 0 else 'right'}:50%;width:{abs(s['shap']) / top * 50:.1f}%;
        background:{'#3ddc97' if s['shap'] > 0 else '#ff6b6b'}"></div></div><span>{s['shap']:+.2f}</span></div>"""
        for s in d["shap"]))

    st.subheader("Bagaimana kalau…")
    st.caption("Perubahan peluang puas jika satu layanan naik 1 poin (simulasi model, bukan sebab-akibat).")
    if not d["what_if"]:
        st.write("Semua layanan sudah maksimal.")
    # dibulatkan dulu; "+ 0.0" mengubah -0.0 menjadi 0.0
    rows = [(w, round(w["delta"] * 100, 1) + 0.0) for w in d["what_if"]]
    st.html("".join(
        f"""<div class="wi"><span>{w['feature']}: {w['from']} → {w['to']}</span>
        <b class="{'good' if pts >= 0 else 'bad'}">{pts:+.1f} poin</b></div>"""
        for w, pts in rows) or "<span></span>")


def page_predict():
    st.title("Apakah penumpang ini akan puas?")
    st.write('Isi data "boarding pass" di bawah. FNN dan XGBoost memprediksi secara langsung, SHAP menjelaskan '
             'alasannya, dan simulasi menunjukkan layanan yang paling berpengaruh.')
    left, right = st.columns([1.15, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Boarding Pass Penumpang")
        for col, (name, preset) in zip(st.columns(len(PRESETS)), PRESETS.items()):
            col.button(name, on_click=apply_preset, args=(preset,), width="stretch")
        c1, c2 = st.columns(2)
        for i, (c, opts) in enumerate(CAT.items()):
            (c1, c2)[i % 2].selectbox(LABEL[c], opts, key=c)
        for i, c in enumerate(F.NUM_COLS):
            (c1, c2)[i % 2].number_input(NUM_LABEL[c], *RANGES[c], step=1, key=c)
        st.subheader("Penilaian Layanan")
        st.caption("0 = tidak relevan, 1 = buruk, 5 = sangat baik")
        r1, r2 = st.columns(2)
        for i, c in enumerate(F.RATING_COLS):
            (r1, r2)[i % 2].slider(LABEL[c], 0, 5, key=c)
    payload = {c: st.session_state[c] for c in [*CAT, *F.NUM_COLS, *F.RATING_COLS]}
    with right, st.container(border=True):
        st.subheader("Hasil Prediksi")
        if all(payload[c] == 0 for c in F.RATING_COLS):
            st.warning("Semua rating 0 tidak realistis; model dilatih pada data yang rata-rata terisi 1–5.")
        show_result(analyze(payload))


def images(*names):
    for col, name in zip(st.columns(len(names)), names):
        col.image(os.path.join(BASE, "reports", name), width="stretch")


def page_compare():
    m = METRICS
    st.title("Perbandingan FNN vs XGBoost")
    st.write(f"Dilatih pada {m['n_train']:,} data, divalidasi pada {m['n_val']:,} data, dan diuji pada "
             f"{m['n_test']:,} data test terpisah. Kedua model sepakat pada {m['agreement_test']:.2%} prediksi test.")
    st.subheader("Metrik pada Data Test")
    cols = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
    table = pd.DataFrame({name: r["test"] for name, r in m["results"].items()}).T[list(cols)].astype(float)
    final = set(m["final"].values())
    st.table(table.rename(columns=cols).style.format("{:.4f}").apply(
        lambda r: ["color:#3ddc97;font-weight:800" if r.name in final else ""] * len(r), axis=1))
    st.caption("Baris hijau = model final yang dipakai di web.")
    images("model_comparison.png", "confusion_matrices.png")
    images("fnn_learning_curves.png")
    st.subheader("Fitur Paling Berpengaruh (SHAP, XGBoost)")
    images("shap_summary.png", "shap_bar.png")
    st.subheader("Eksplorasi Data")
    images("eda_overview.png", "eda_correlation.png")


st.html('<div class="brand">✈ Sky<b>Score</b></div>')
tab_predict, tab_compare = st.tabs(["Prediksi", "Perbandingan Model"])
with tab_predict:
    page_predict()
with tab_compare:
    page_compare()
st.caption("SkyScore · FNN vs XGBoost · Dataset: Airline Passenger Satisfaction (Kaggle) · Praktikum Machine Learning UMM")
