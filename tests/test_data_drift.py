import numpy as np
import pandas as pd

from src.data import clean
from src.drift import ks_pvalue, psi_categorical, psi_numeric


def _raw_row(**kw):
    base = {"id": 1, "age": 50, "sex": "Male", "dataset": "Cleveland", "cp": "asymptomatic", "trestbps": 130,
            "chol": 0, "fbs": np.nan, "restecg": "normal", "thalch": 150, "exang": False, "oldpeak": 1.0,
            "slope": np.nan, "ca": np.nan, "thal": np.nan, "num": 2}
    base.update(kw)
    return pd.DataFrame([base])


def test_clean_zero_cholesterol_is_missing_and_target_binary():
    d = clean(_raw_row())
    assert np.isnan(d.loc[0, "chol"])
    assert d.loc[0, "y"] == 1
    assert d.loc[0, "fbs"] == "missing" and d.loc[0, "slope"] == "missing"
    assert d.loc[0, "exang"] == "FALSE"
    assert "ca" not in d and "thal" not in d


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert psi_numeric(x, x) < 1e-6
    assert psi_numeric(x, x + 1.0) > 0.2


def test_psi_counts_missingness_as_drift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    y = x.copy()
    y[:600] = np.nan
    assert psi_numeric(x, y) > 0.2


def test_psi_categorical_and_ks():
    a = np.array(["a"] * 50 + ["b"] * 50)
    assert psi_categorical(a, a) < 1e-9
    assert psi_categorical(a, np.array(["a"] * 90 + ["b"] * 10)) > 0.2
    rng = np.random.default_rng(1)
    assert ks_pvalue(rng.normal(size=500), rng.normal(2, 1, size=500)) < 0.01
