def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"]


def test_predict_valid(client, patient):
    r = client.post("/predict", json=patient)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["risk_probability"] <= 1.0
    assert body["risk_band"] in {"low", "moderate", "high"}
    assert body["predicted_label"] in {0, 1}
    assert "Not a medical device" in body["disclaimer"]


def test_predict_missing_optional_fields(client):
    r = client.post("/predict", json={"age": 45, "sex": "Female", "cp": "non-anginal"})
    assert r.status_code == 200


def test_rejects_out_of_range_age(client, patient):
    patient["age"] = 7
    assert client.post("/predict", json=patient).status_code == 422


def test_rejects_unknown_category(client, patient):
    patient["cp"] = "chest pain"
    assert client.post("/predict", json=patient).status_code == 422


def test_rejects_unknown_field(client, patient):
    patient["dataset"] = "Cleveland"  # hospital must never be a model input
    assert client.post("/predict", json=patient).status_code == 422


def test_clinically_sensible_direction(client, patient):
    low = {"age": 35, "sex": "Female", "cp": "non-anginal", "thalch": 180, "exang": False, "oldpeak": 0.0,
           "slope": "upsloping"}
    p_high = client.post("/predict", json=patient).json()["risk_probability"]
    p_low = client.post("/predict", json=low).json()["risk_probability"]
    assert p_high > p_low
