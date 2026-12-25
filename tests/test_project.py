import json

import pytest
from fastapi.testclient import TestClient

import release
from app import create_app
from config import BASELINE, CANDIDATE
from evaluate import evaluate
from model import read_dataset
from monitor import summarize


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "RUNTIME", tmp_path)
    with TestClient(create_app(log_file=tmp_path / "log.jsonl")) as api:
        yield api


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_version"] == BASELINE


@pytest.mark.parametrize("text,expected", [
    ("Excellent quality and great service", "positive"),
    ("Terrible quality and awful service", "negative"),
    ("The package contains two items", "neutral"),
])
def test_prediction(client, text, expected):
    response = client.post("/predict", json={"text": text})
    assert response.status_code == 200
    assert response.json()["sentiment"] == expected
    assert 0 <= response.json()["confidence"] <= 1
    assert response.headers["X-Request-ID"]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": " "},
                                    {"text": 123}, {"text": "x" * 1001}])
def test_invalid_feedback(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_logging(client, tmp_path):
    response = client.post("/predict", json={"text": "Great quality"})
    client.post("/predict", json={})
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert rows[0]["request_id"] == response.headers["X-Request-ID"]
    assert rows[0]["model_version"] == BASELINE
    assert rows[0]["status"] == 200 and rows[0]["latency_ms"] >= 0
    assert rows[1]["status"] == 422
    assert rows[0]["word_count"] == 2


def test_golden_dataset():
    texts, labels = read_dataset("golden.csv")
    train_texts, _ = read_dataset("train.csv")
    assert len(texts) >= 20 and len(texts) == len(set(texts))
    assert set(texts).isdisjoint(train_texts)
    assert set(labels) == {"positive", "negative", "neutral"}


def test_actual_candidate_is_blocked(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "RUNTIME", tmp_path)
    monkeypatch.setattr(release, "REPORTS", tmp_path)
    baseline = evaluate(BASELINE)
    candidate = evaluate(CANDIDATE)
    assert baseline["accuracy"] >= 0.8 and baseline["macro_f1"] >= 0.8
    assert not release.check_gate(baseline, candidate)["passed"]
    result = release.release_candidate()
    assert result["decision"] == "BLOCKED"
    assert release.active_version() == BASELINE


def test_gate_accepts_good_metrics():
    assert release.check_gate({"accuracy": .88, "macro_f1": .87},
                              {"accuracy": .9, "macro_f1": .9})["passed"]


def test_staging_rollback(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "RUNTIME", tmp_path)
    with TestClient(create_app("staging", tmp_path / "staging.jsonl")) as staging:
        release.set_version(CANDIDATE, "staging")
        assert staging.get("/health").json()["model_version"] == CANDIDATE
        assert release.active_version() == BASELINE
        release.rollback("staging")
        prediction = staging.post("/predict", json={"text": "Excellent quality and great service"})
        assert prediction.json()["model_version"] == BASELINE
        assert prediction.json()["sentiment"] == "positive"


def test_monitoring_alerts():
    rows = [{"path": "/predict", "status": 200, "latency_ms": 10, "word_count": 20}
            for _ in range(8)]
    rows.extend([{"path": "/predict", "status": 422, "latency_ms": 250, "word_count": None}
                 for _ in range(2)])
    result = summarize(rows, 0)
    assert result["error_rate"] == .2
    assert result["p95_latency_ms"] == 250
    assert set(result["alerts"]) == {"HIGH_ERROR_RATE", "HIGH_P95_LATENCY", "INPUT_LENGTH_DRIFT"}
