"""Train the risk-scoring model that the API serves, track it with MLflow, save artefacts.

Model: logistic regression on the 11 clinical features (interpretable, well calibrated on small data).
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from src.data import FEATURES, NUM_COLS, ROOT, SEED, SEEDS, TARGET, load_clean, make_preprocessor, split

MODEL_DIR = ROOT / "models"
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
THRESHOLD = 0.5


def build_model(features: list[str] | None = None, C: float = 1.0) -> Pipeline:
    return Pipeline([("pre", make_preprocessor(features)), ("clf", LogisticRegression(C=C, max_iter=2000))])


def main():
    df = load_clean()
    train, test = split(df)
    model = build_model().fit(train[FEATURES], train[TARGET])
    p = model.predict_proba(test[FEATURES])[:, 1]
    yhat = (p >= THRESHOLD).astype(int)
    cv = [cross_val_score(build_model(), df[FEATURES], df[TARGET], scoring="roc_auc",
                          cv=StratifiedKFold(5, shuffle=True, random_state=s)).mean() for s in SEEDS]
    metrics = {
        "test_auc": float(roc_auc_score(test[TARGET], p)),
        "test_accuracy": float(accuracy_score(test[TARGET], yhat)),
        "test_sensitivity": float(recall_score(test[TARGET], yhat)),
        "test_specificity": float(recall_score(test[TARGET], yhat, pos_label=0)),
        "test_brier": float(brier_score_loss(test[TARGET], p)),
        "cv_auc_mean_5x5": float(np.mean(cv)),
        "cv_auc_std_5x5": float(np.std(cv)),
    }
    # reference distribution for drift monitoring (training data, numeric features)
    reference = {c: train[c].dropna().round(2).tolist() for c in NUM_COLS}
    meta = {
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": THRESHOLD,
        "features": FEATURES,
        "train_size": int(len(train)),
        "seed": SEED,
        "metrics": metrics,
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metadata.json").write_text(json.dumps(meta, indent=2))
    (MODEL_DIR / "reference.json").write_text(json.dumps(reference))

    try:  # MLflow tracking (local ./mlruns); skipped gracefully if not installed (e.g. inside the API image)
        import mlflow

        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("digital-patient-twins")
        with mlflow.start_run(run_name=f"logreg-v{MODEL_VERSION}"):
            mlflow.log_params({"model": "LogisticRegression", "C": 1.0, "threshold": THRESHOLD, "seed": SEED,
                               "features": ",".join(FEATURES), "model_version": MODEL_VERSION})
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(MODEL_DIR / "model.joblib"))
            mlflow.log_artifact(str(MODEL_DIR / "metadata.json"))
    except ImportError:
        pass
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
