from fastapi.testclient import TestClient
import pytest

import main

client = TestClient(main.app)

VALID_PAYLOAD = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def test_health():
    r = client.get("/")
    assert r.status_code == 200
    data = r.json()
    assert data.get("status") == "ok"
    assert "model_loaded" in data


def test_predict_valid():
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    data = r.json()
    assert "prediction" in data
    assert "prediction_index" in data
    assert isinstance(data["prediction_index"], int)
    assert data["prediction_index"] >= 0
    assert "probabilities" in data


def test_predict_missing_field():
    payload = {k: VALID_PAYLOAD[k] for k in VALID_PAYLOAD if k != "petal_width"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


def test_predict_model_not_loaded(monkeypatch):
    monkeypatch.setattr(main, "model", None)
    monkeypatch.setattr(main, "load_error", "simulated-failure")

    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 500
    data = r.json()
    assert "Model not loaded" in data.get("detail", "") or "simulated-failure" in data.get("detail", "")

