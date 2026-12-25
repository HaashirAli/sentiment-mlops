"""Send sample traffic and detect operational alerts and input drift."""
import json
import math

from fastapi.testclient import TestClient

from app import create_app
from config import (REPORTS, MAX_ERROR_RATE, MAX_P95_MS, MAX_DRIFT, LONG_TEXT_WORDS)
from model import read_dataset


def summarize(records, reference_long_share):
    requests = [row for row in records if row["path"] == "/predict"]
    if not requests:
        raise ValueError("No prediction requests")
    latency = sorted(row["latency_ms"] for row in requests)
    valid_lengths = [row["word_count"] for row in requests
                     if row["word_count"] is not None and row["status"] == 200]
    error_rate = sum(row["status"] >= 400 for row in requests) / len(requests)
    p95 = latency[math.ceil(0.95 * len(latency)) - 1]
    # Share of valid feedback with more than 12 words; compare with training data.
    current_share = (sum(length > LONG_TEXT_WORDS for length in valid_lengths)
                     / len(valid_lengths)) if valid_lengths else None
    drift = abs(current_share - reference_long_share) if current_share is not None else None
    alerts = []
    if error_rate > MAX_ERROR_RATE:
        alerts.append("HIGH_ERROR_RATE")
    if p95 > MAX_P95_MS:
        alerts.append("HIGH_P95_LATENCY")
    if drift is not None and drift > MAX_DRIFT:
        alerts.append("INPUT_LENGTH_DRIFT")
    return {"requests": len(requests), "errors": sum(row["status"] >= 400 for row in requests),
            "error_rate": error_rate, "p95_latency_ms": p95,
            "valid_input_count": len(valid_lengths), "reference_long_share": reference_long_share,
            "current_long_share": current_share, "drift_score": drift, "alerts": alerts}


def run_monitoring():
    REPORTS.mkdir(exist_ok=True)
    reference, _ = read_dataset("train.csv")
    ref_share = sum(len(text.split()) > LONG_TEXT_WORDS for text in reference) / len(reference)
    golden, _ = read_dataset("golden.csv")
    normal = [{"text": text} for text in golden]  # 30 valid requests
    changed = [{"text": text + " and I would like to provide additional details about this customer experience"}
               for text in golden[:24]] + [{"text": " "}, {}, {"text": ""}, {"text": 123},
                                            {"text": "x" * 1001}, {"wrong_key": "feedback"}]
    report = {"method": "Synthetic in-process HTTP traffic using FastAPI TestClient",
              "thresholds": {"error_rate": MAX_ERROR_RATE, "p95_latency_ms": MAX_P95_MS,
                             "drift_score": MAX_DRIFT, "long_text_words": LONG_TEXT_WORDS}}
    for name, payloads in [("normal", normal), ("shifted", changed)]:
        path = REPORTS / f"requests-{name}.jsonl"
        path.unlink(missing_ok=True)
        with TestClient(create_app(log_file=path)) as client:
            for payload in payloads:
                client.post("/predict", json=payload)
        records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        report[name] = summarize(records, ref_share)
    (REPORTS / "monitoring.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_monitoring()
