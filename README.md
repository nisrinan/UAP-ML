# ✈ SkyScore — Prediksi Kepuasan Penumpang Maskapai

Web AI berbasis **Flask** yang memprediksi apakah seorang penumpang akan **puas** atau **netral/tidak puas**, memakai dua model deep/machine learning — **Feedforward Neural Network (FNN)** dan **XGBoost** — lengkap dengan penjelasan **SHAP** dan simulasi "bagaimana kalau".

> Tugas UAP Praktikum Machine Learning — Laboratorium Informatika, Universitas Muhammadiyah Malang.
> **Live demo:** https://uap-ml-skyscore.streamlit.app/

## 1. Deskripsi Proyek
**Latar belakang.** Kepuasan penumpang menentukan loyalitas dan reputasi maskapai. Maskapai mengumpulkan survei, tetapi sulit tahu *layanan mana* yang paling menentukan kepuasan. Proyek ini memprediksi kepuasan dari profil penumpang + 14 penilaian layanan, lalu menjelaskan alasannya.

**Tujuan.** (1) membandingkan FNN dan XGBoost pada data tabular besar, (2) membuat web interaktif untuk prediksi, (3) memberi penjelasan (XAI) agar prediksi bisa dipertanggungjawabkan.

**Dataset.** [Airline Passenger Satisfaction (Kaggle)](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction) — 103.904 data train + 25.976 data test, 22 fitur setelah pembersihan (4 kategorikal, 4 numerik, 14 rating layanan 0–5), target `satisfaction`. Memenuhi syarat tabular (>50.000 data, ≥12 kolom). Tanpa augmentasi data.

## 2. Instalasi & Menjalankan
```bash
git clone https://github.com/nisrinan/UAP-ML && cd UAP-ML
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # cukup untuk menjalankan web
python app.py                                         # versi Flask, buka http://localhost:5000
streamlit run streamlit_app.py                        # versi Streamlit (live demo), buka http://localhost:8501
```
**Melatih ulang model** (opsional): taruh `train.csv` & `test.csv` Kaggle di folder `data/`, lalu
```bash
pip install -r requirements-train.txt
python train.py          # latih FNN + XGBoost, buat grafik & SHAP
python export_fnn.py     # ekspor bobot FNN ke numpy (web tidak butuh TensorFlow)
cp reports/*.png static/reports/
```
Deploy: live demo memakai Streamlit Community Cloud dengan `streamlit_app.py`. Versi Flask bisa dijalankan dengan `gunicorn app:app` (lihat `Procfile`). Keduanya memakai fungsi prediksi yang sama, `analyze()` di `app.py`.

## 3. Deskripsi Model
**Preprocessing (`features.py`, dipakai bersama oleh training & web):** buang `id` dan kolom indeks; `Gender`, `Customer Type`, `Type of Travel` → biner; `Class` → ordinal (Eco < Eco Plus < Business); `Arrival Delay` yang kosong (310 baris) diisi `Departure Delay` (korelasi 0,965); kolom kontinu di-standardisasi khusus FNN. Data train dibagi 80/20 (stratified) menjadi train/validasi; `test.csv` dipakai **hanya** untuk evaluasi akhir.

| Model | Arsitektur / setelan |
|---|---|
| **XGBoost** | Random search 12 kandidat dengan early stopping pada validasi. Terbaik: `max_depth=10, lr=0.1, subsample=1.0, colsample=0.8, min_child_weight=5, reg_lambda=5`, 192 pohon |
| **FNN** | Input 22 → Dense 256 → 128 → 64 (ReLU, BatchNorm, Dropout 0,3) → sigmoid; Adam lr 1e-3, batch 256, EarlyStopping + ReduceLROnPlateau; 48.897 parameter |
| FNN baseline | Dense 64 → 32 tanpa regularisasi (pembanding untuk peningkatan akurasi) |

## 4. Hasil & Analisis (data test, 25.976 baris)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| XGBoost (default) | 0,9629 | 0,9678 | 0,9469 | 0,9573 | 0,9949 |
| **XGBoost (tuned)** | **0,9641** | 0,9716 | 0,9459 | **0,9586** | **0,9954** |
| FNN baseline | 0,9534 | 0,9527 | 0,9405 | 0,9466 | 0,9916 |
| **FNN (improved)** | 0,9639 | **0,9752** | 0,9416 | 0,9581 | 0,9949 |

![perbandingan](reports/model_comparison.png)
![confusion](reports/confusion_matrices.png)

**Analisis.**
- Perbaikan FNN (lebih dalam + BatchNorm + Dropout) menaikkan akurasi test **0,9534 → 0,9639** dan menghilangkan sebagian besar false positive. Tuning XGBoost hanya menaikkan 0,9629 → 0,9641 karena modelnya sudah kuat dari awal.
- XGBoost dan FNN **setara**: selisih akurasi 0,02 poin, jauh di bawah galat standar ±0,12 poin pada 26 ribu data test, sehingga tidak bisa disebut berbeda nyata. Keduanya sepakat pada 98,5% prediksi.
- FNN sedikit lebih presisi (jarang salah menyebut "puas"), XGBoost sedikit lebih sensitif. XGBoost lebih cepat dilatih (±47 dtk vs ±119 dtk) dan lebih mudah dijelaskan, jadi dipakai untuk SHAP.
- **Fitur terpenting (SHAP):** Inflight wifi service, Type of Travel, Online boarding, Customer Type, Class.

![shap](reports/shap_summary.png)

## 5. Fitur Web
- Form "boarding pass" interaktif, prediksi langsung saat input berubah
- Dua model + rata-rata (ensemble), indikator saat dua model tidak sepakat
- **SHAP per penumpang** (kontribusi tiap fitur)
- **"Bagaimana kalau…"**: kenaikan peluang puas jika satu layanan naik 1 poin
- Halaman perbandingan model, kurva belajar, dan grafik EDA
- Validasi input di server (400 untuk nilai tidak valid)

## 6. Struktur
```
app.py            web Flask + API (/api/predict) + fungsi analyze()
streamlit_app.py  web Streamlit (live demo), memakai analyze() dari app.py
features.py       preprocessing bersama (anti training-serving skew)
nn_numpy.py       inferensi FNN murni numpy
train.py          training, evaluasi, SHAP, grafik
export_fnn.py     ekspor bobot FNN
models/           xgb.json, fnn.keras, fnn_weights.npz, scaler.joblib, metrics.json
templates/ static/ reports/
```

## 7. Keterbatasan
Dataset berasal dari survei satu maskapai; model menangkap **korelasi**, bukan sebab-akibat, sehingga "bagaimana kalau" adalah simulasi model, bukan jaminan. Rating 0 berarti "tidak relevan" pada data asli.

## Lisensi data
Data milik pengunggah Kaggle (tidak disertakan di repo; unduh sendiri).
