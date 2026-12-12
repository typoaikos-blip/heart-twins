"""Data loading and cleaning for the UCI Heart Disease dataset (920 patients, 4 hospitals).

Cleaning decisions (all documented in the report):
* target ``y`` = 1 if ``num`` > 0 (any angiographic disease), else 0;
* ``chol == 0`` and ``trestbps == 0`` are physiologically impossible -> treated as missing;
* ``ca`` (66% missing) and ``thal`` (53% missing) are dropped;
* boolean / categorical gaps are kept as an explicit ``"missing"`` level;
* ``dataset`` (hospital) and ``id`` are metadata, never model inputs.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "heart_disease_uci.csv"
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "results"

SEED = 42
SEEDS = [0, 1, 2, 3, 4]

NUM_COLS = ["age", "trestbps", "chol", "thalch", "oldpeak"]
CAT_COLS = ["sex", "cp", "fbs", "restecg", "exang", "slope"]
FEATURES = NUM_COLS + CAT_COLS
TARGET = "y"

CATEGORIES = {
    "sex": ["Female", "Male"],
    "cp": ["asymptomatic", "atypical angina", "non-anginal", "typical angina"],
    "fbs": ["FALSE", "TRUE", "missing"],
    "restecg": ["lv hypertrophy", "normal", "st-t abnormality", "missing"],
    "exang": ["FALSE", "TRUE", "missing"],
    "slope": ["downsloping", "flat", "upsloping", "missing"],
}


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 44, 54, 64, 120], labels=["<45", "45-54", "55-64", "65+"]).astype(str)


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    for c in CAT_COLS:
        df[c] = df[c].astype("object").where(df[c].notna(), "missing").astype(str)
        df[c] = df[c].replace({"True": "TRUE", "False": "FALSE"})
    df[TARGET] = (df["num"] > 0).astype(int)
    df["age_band"] = age_band(df["age"])
    return df.drop(columns=["ca", "thal"])


def load_clean() -> pd.DataFrame:
    return clean(load_raw())


def make_preprocessor(features: list[str] | None = None) -> ColumnTransformer:
    features = features or FEATURES
    nums = [c for c in NUM_COLS if c in features]
    cats = [c for c in CAT_COLS if c in features]
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = OneHotEncoder(categories=[CATEGORIES[c] for c in cats], handle_unknown="ignore")
    return ColumnTransformer([("num", num, nums), ("cat", cat, cats)])


def split(df: pd.DataFrame, seed: int = SEED, test_size: float = 0.3):
    """Stratified by target x sex so that women (21% of data) appear in both parts."""
    strat = df[TARGET].astype(str) + "_" + df["sex"]
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=strat)


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)
