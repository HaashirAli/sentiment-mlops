"""Reproduce the failed release, staging rollback and recovery checks."""
import json

from fastapi.testclient import TestClient

from app import create_app
from config import BASELINE, CANDIDATE, REPORTS
from release import active_version, release_candidate, rollback, set_version


def smoke_check(client):
    health = client.get("/health")
    prediction = client.post("/predict", json={"text": "Excellent quality and great service"})
    invalid = client.post("/predict", json={"text": " "})
    return {"health_status": health.status_code, "health": health.json(),
            "prediction_status": prediction.status_code, "prediction": prediction.json(),
            "invalid_status": invalid.status_code,
            "request_id": prediction.headers.get("X-Request-ID")}


def run_demo():
    rollback("production")
    rollback("staging")
    path = REPORTS / "rollback-requests.jsonl"
    path.unlink(missing_ok=True)
    with TestClient(create_app("staging", path)) as staging, TestClient(create_app("production")) as prod:
        before = smoke_check(staging)
        set_version(CANDIDATE, "staging")
        candidate = smoke_check(staging)
        result = release_candidate()
        production_while_blocked = smoke_check(prod)
        rollback("staging")
        recovery = smoke_check(staging)
        recovered = (before["prediction"]["sentiment"] == "positive"
                     and candidate["prediction"]["sentiment"] == "negative"
                     and not result["passed"]
                     and result["production_after"] == BASELINE
                     and production_while_blocked["health"]["model_version"] == BASELINE
                     and recovery["health_status"] == 200
                     and recovery["prediction_status"] == 200
                     and recovery["prediction"]["model_version"] == BASELINE
                     and recovery["prediction"]["sentiment"] == "positive"
                     and recovery["invalid_status"] == 422)
        report = {"scenario": "Candidate trial in isolated local staging; production was never promoted.",
                  "baseline_staging": before, "candidate_staging": candidate,
                  "gate_decision": result["decision"],
                  "production_during_block": production_while_blocked,
                  "staging_after_rollback": recovery,
                  "production_active": active_version(), "recovery_passed": recovered}
        (REPORTS / "rollback.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return recovered


if __name__ == "__main__":
    raise SystemExit(0 if run_demo() else 1)
