"""Trusted local data and artifact loading."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Group6_FinalProject_Dataset.csv"
ART = ROOT / "artifacts"
SOURCE = "https://www.kaggle.com/datasets/shivasingh4945/student-social-media-and-mental-health-impact"
SHA = "32b542a497c39389735710fb4e2f43bdf444af5d9bacde6289801d201b6bebd3"
STRESS = "Stress_Level"
TARGET = "Mental_Health_Score"
USAGE = "Avg_Daily_Usage_Hours"
ACTIVITY = "Physical_Activity_Hours"
SLEEP = "Sleep_Hours_Per_Night"
GROUP = ["Kevin Lolo (00000145004)", "Rafael William B.G (00000144262)",
         "Alvian Rizky Saputro (00000160604)", "Ridhwan Rafii Trisutarno (00000160588)"]
STRESS_ORDER = ["Low", "Medium", "High", "Very High"]
LABELS = {
    "Age":"Usia (tahun)", "Gender":"Gender tercatat", "Country":"Negara/kategori tercatat",
    "Academic_Level":"Jenjang pendidikan", "Most_Used_Platform":"Platform utama",
    "Purpose_Of_Use":"Tujuan penggunaan", USAGE:"Durasi media sosial (jam/hari)",
    "Daily_Unlocks":"Buka ponsel per hari", "Study_Hours":"Durasi belajar (jam/hari)",
    ACTIVITY:"Aktivitas fisik (jam/hari)", SLEEP:"Durasi tidur (jam/malam)",
    STRESS:"Tingkat stres tercatat", TARGET:"Skor tercatat",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    if digest(DATASET) != SHA:
        raise ValueError("Hash CSV differs from the approved experiment.")
    raw = pd.read_csv(DATASET)
    if raw.shape != (5000,13) or set(raw) != set(LABELS):
        raise ValueError("Schema differs from the approved experiment.")
    clean = raw.drop_duplicates().copy()
    numeric = clean.select_dtypes("number").columns
    clean[numeric] = clean[numeric].replace([np.inf,-np.inf],np.nan)
    clean.loc[clean[ACTIVITY].lt(0),ACTIVITY] = np.nan
    return raw, clean.dropna(subset=[TARGET]).reset_index(drop=True)


def load_results():
    metadata = json.loads((ART / "model_metadata.json").read_text(encoding="utf-8"))
    notebook = ROOT/"Group6_FinalProject_Notebook.ipynb"
    if metadata["csv_sha256"] != SHA:
        raise ValueError("Dataset provenance differs from the provided source.")
    if notebook.exists() and metadata["notebook_sha256"] != digest(notebook):
        raise ValueError("Notebook provenance differs from the provided source.")
    return (metadata,pd.read_csv(ART/"evaluation_metrics.csv"),pd.read_csv(ART/"holdout_predictions.csv"),
            pd.read_csv(ART/"stress_sensitivity.csv"),pd.read_csv(ART/"error_by_score_band.csv"),
            json.loads((ART/"audit_summary.json").read_text(encoding="utf-8")),
            pd.read_csv(ART/"daily_feature_importance.csv"),
            pd.read_csv(ART/"daily_feature_ablation.csv"),
            pd.read_csv(ART/"rf_tuning_summary.csv"))


def load_pipeline(key, fingerprint):
    if key not in {f"s{s}_m{m}" for s in range(2) for m in range(5)}:
        raise ValueError("Unknown pipeline")
    path = ROOT/"models"/f"{key}.joblib"
    if digest(path) != fingerprint:
        raise ValueError("Unexpected pipeline fingerprint")
    return joblib.load(path)

