"""Risk-scoring API for coronary artery disease (research demo, NOT a medical device)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "model.joblib"))
META_PATH = MODEL_PATH.with_name("metadata.json")

DISCLAIMER = (
    "Research prototype built on the UCI Heart Disease data (920 patients, 1981-1988, 4 hospitals, 79% male). "
    "Not a medical device and not validated for clinical use. Sensitivity for women is lower than for men. "
    "Do not use for diagnosis or treatment decisions."
)

app = FastAPI(title="Digital Patient Twins - CAD risk API", version="1.0.0")
_state: dict = {}


def load_model() -> None:
    _state["model"] = joblib.load(MODEL_PATH)
    _state["meta"] = json.loads(META_PATH.read_text()) if META_PATH.exists() else {}


@app.on_event("startup")
def _startup() -> None:
    if MODEL_PATH.exists():
        load_model()


class Patient(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "age": 58, "sex": "Male", "cp": "asymptomatic", "trestbps": 140, "chol": 260, "fbs": False,
        "restecg": "normal", "thalch": 120, "exang": True, "oldpeak": 2.0, "slope": "flat"}})

    age: int = Field(..., ge=18, le=100, description="years")
    sex: Literal["Male", "Female"]
    cp: Literal["asymptomatic", "atypical angina", "non-anginal", "typical angina"]
    trestbps: Optional[float] = Field(None, ge=60, le=250, description="resting blood pressure, mm Hg")
    chol: Optional[float] = Field(None, ge=80, le=700, description="serum cholesterol, mg/dl")
    fbs: Optional[bool] = Field(None, description="fasting blood sugar > 120 mg/dl")
    restecg: Optional[Literal["normal", "lv hypertrophy", "st-t abnormality"]] = None
    thalch: Optional[float] = Field(None, ge=50, le=230, description="max heart rate achieved")
    exang: Optional[bool] = Field(None, description="exercise-induced angina")
    oldpeak: Optional[float] = Field(None, ge=-3, le=7, description="ST depression")
    slope: Optional[Literal["upsloping", "flat", "downsloping"]] = None


class Prediction(BaseModel):
    risk_probability: float
    risk_band: Literal["low", "moderate", "high"]
    predicted_label: int
    threshold: float
    model_version: str
    disclaimer: str


def to_frame(p: Patient) -> pd.DataFrame:
    d = p.model_dump()
    for c in ["fbs", "exang"]:
        d[c] = "missing" if d[c] is None else ("TRUE" if d[c] else "FALSE")
    for c in ["restecg", "slope"]:
        d[c] = d[c] or "missing"
    for c in ["trestbps", "chol", "thalch", "oldpeak"]:
        d[c] = np.nan if d[c] is None else d[c]
    return pd.DataFrame([d])


@app.get("/health")
def health() -> dict:
    loaded = "model" in _state
    return {"status": "ok" if loaded else "degraded", "model_loaded": loaded,
            "model_version": _state.get("meta", {}).get("model_version")}


@app.post("/predict", response_model=Prediction)
def predict(patient: Patient) -> Prediction:
    if "model" not in _state:
        raise HTTPException(status_code=503, detail="model not loaded")
    meta = _state["meta"]
    thr = float(meta.get("threshold", 0.5))
    prob = float(_state["model"].predict_proba(to_frame(patient))[0, 1])
    band = "low" if prob < 0.3 else ("moderate" if prob < 0.6 else "high")
    return Prediction(risk_probability=round(prob, 4), risk_band=band, predicted_label=int(prob >= thr),
                      threshold=thr, model_version=meta.get("model_version", "unknown"), disclaimer=DISCLAIMER)
