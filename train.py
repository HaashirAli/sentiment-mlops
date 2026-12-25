"""Train both versions, evaluate them and track experiments in MLflow."""
import json
import subprocess

import mlflow
from mlflow.tracking import MlflowClient

from config import BASELINE, CANDIDATE, DATA, REPORTS, ROOT
from evaluate import evaluate
from model import train_model, model_path, fingerprint, read_dataset


def code_version():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "uncommitted"


def train():
    mlflow.set_tracking_uri("sqlite:///" + str(ROOT / "tracking.db"))
    mlflow.set_experiment("Customer Feedback Sentiment")
    REPORTS.mkdir(exist_ok=True)
    run_ids = []
    for version in (BASELINE, CANDIDATE):
        with mlflow.start_run(run_name=f"sentiment-{version}") as run:
            train_model(version)
            metrics = evaluate(version)
            parameters = {
                "model_version": version, "algorithm": "TF-IDF + LogisticRegression",
                "random_state": 42, "C": 5, "ngram_range": "1,2",
                "training_rows": len(read_dataset("train.csv")[0]),
                "label_mapping": "normal" if version == BASELINE else "positive-negative-swapped",
                "training_data_sha256": fingerprint(DATA / "train.csv"),
                "golden_data_sha256": fingerprint(DATA / "golden.csv"),
                "model_sha256": fingerprint(model_path(version)),
                "code_commit": code_version(),
                "model_code_sha256": fingerprint(ROOT / "model.py"),
            }
            mlflow.log_params(parameters)
            mlflow.log_metrics({"accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"]})
            mlflow.log_artifact(str(model_path(version)), artifact_path="model")
            mlflow.log_artifacts(str(DATA), artifact_path="data")
            mlflow.log_artifact(str(ROOT / "model.py"), artifact_path="code")
            mlflow.log_artifact(str(ROOT / "requirements.txt"), artifact_path="code")
            mlflow.log_artifact(str(REPORTS / f"evaluation-{version}.json"), artifact_path="evaluation")
            mlflow.log_artifact(str(REPORTS / f"predictions-{version}.csv"), artifact_path="evaluation")
            run_ids.append(run.info.run_id)

    client = MlflowClient()
    comparison = []
    for run_id in run_ids:
        run = client.get_run(run_id)
        comparison.append({"run_id": run_id, "run_name": run.info.run_name,
                           "status": run.info.status, "params": run.data.params,
                           "metrics": run.data.metrics,
                           "artifact_folders": [a.path for a in client.list_artifacts(run_id)]})
    (REPORTS / "mlflow-comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    for run in comparison:
        print(run["run_name"], run["run_id"], run["metrics"])


if __name__ == "__main__":
    train()
