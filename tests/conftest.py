import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def client():
    if not (ROOT / "models" / "model.joblib").exists():
        from src.train_model import main as train

        train()
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def patient():
    return {"age": 58, "sex": "Male", "cp": "asymptomatic", "trestbps": 140, "chol": 260, "fbs": False,
            "restecg": "normal", "thalch": 120, "exang": True, "oldpeak": 2.0, "slope": "flat"}
