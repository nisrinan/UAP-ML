"""Preprocessing bersama untuk training DAN web app (supaya tidak ada training-serving skew)."""
import pandas as pd

TARGET = "satisfaction"
CLASS_ORDER = {"Eco": 0, "Eco Plus": 1, "Business": 2}

RATING_COLS = [
    "Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
    "Gate location", "Food and drink", "Online boarding", "Seat comfort",
    "Inflight entertainment", "On-board service", "Leg room service",
    "Baggage handling", "Checkin service", "Inflight service", "Cleanliness",
]
NUM_COLS = ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]
FEATURES = ["Gender", "Customer Type", "Type of Travel", "Class"] + NUM_COLS + RATING_COLS
CONT_COLS = NUM_COLS  # kolom yang di-scale untuk FNN

# nilai pengisi Arrival Delay yang kosong (diisi saat training dari median train)
DEFAULTS = {"Arrival Delay in Minutes": 0.0}


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Ubah data mentah -> tabel numerik dengan urutan kolom FEATURES."""
    out = pd.DataFrame(index=df.index)
    out["Gender"] = (df["Gender"] == "Male").astype(int)
    out["Customer Type"] = (df["Customer Type"] == "Loyal Customer").astype(int)
    out["Type of Travel"] = (df["Type of Travel"] == "Business travel").astype(int)
    out["Class"] = df["Class"].map(CLASS_ORDER).astype(int)
    for c in NUM_COLS + RATING_COLS:
        out[c] = pd.to_numeric(df[c])
    # Arrival delay kosong -> diisi Departure delay (keduanya sangat berkorelasi)
    out["Arrival Delay in Minutes"] = out["Arrival Delay in Minutes"].fillna(
        out["Departure Delay in Minutes"])
    return out[FEATURES]


def target(df: pd.DataFrame):
    return (df[TARGET] == "satisfied").astype(int)
