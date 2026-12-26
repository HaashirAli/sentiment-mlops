
# Customer Feedback Sentiment Analysis — MLOps

Module 9 practical assignment | PSEB AI Engineering Bootcamp | Faisalabad

A local FastAPI service classifies English customer feedback as positive, neutral, or negative. The project demonstrates reproducible model training, MLflow experiment tracking, model evaluation, a safe release gate, monitoring, input drift, automated tests, CI, and rollback. No Docker, separate frontend, paid APIs, or cloud deployment are needed.

## 1. Setup

Use Python 3.14 and Git. From the project directory:

```bash
python -m venv .venv
```

Activate the environment (Linux/macOS):

```bash
source .venv/bin/activate
```

On Windows PowerShell, instead run:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies and generate the models and MLflow runs:

```bash
python -m pip install -r requirements.txt
python train.py
```

The included models and reports are from an actual reference execution. Training regenerates the model artifacts, evaluation results, and MLflow run comparison. The SQLite database and MLflow artifact directory are created locally; no external tracking server or credentials are required. Run all commands from the repository root. Do not load joblib files from untrusted sources.

## 2. Run the service

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8001
```

Open http://127.0.0.1:8001/docs to use FastAPI's built-in Swagger UI.

Port 8001 is used to avoid potential conflicts with other local applications. Some reference screenshots show port 8000, which does not affect the functionality of the service.

- GET /health checks the active model, returning HTTP 200 when available (503 if missing).
- POST /predict accepts JSON with a nonblank string, maximum 1,000 characters.
- POST /predict returns the predicted sentiment, confidence (estimated class probability) and model_version; invalid input returns 422.
- Each response has an X-Request-ID header.

Example request:

```json
{"text": "Excellent quality and great service"}
```

Expected baseline response (probability may vary with the trained artifact):

```json
{"sentiment":"positive","confidence":0.8403,"model_version":"1.0.0"}
```

Try the body {"text": " "} for invalid input. The active production model defaults to 1.0.0. Stop the server with Ctrl+C.

## 3. MLflow

In a separate terminal, activate the same environment and run:

```bash
python -m mlflow server --backend-store-uri sqlite:///tracking.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000, select **Customer Feedback Sentiment**, then switch to **Model training** and open the **Runs** tab. Compare the baseline and candidate runs. Each call to train.py creates two additional runs. Each run logs:

- Parameters: model version, algorithm, hyperparameters, random seed, label mapping and training row count.
- Metrics: accuracy and macro F1.
- Artifacts: model file, training/golden data, source model code, requirements, evaluation report and per-case predictions.
- Reproducibility metadata: Git commit and SHA-256 fingerprints of model code, data, model artifact.

The exported comparison is in reports/mlflow-comparison.json; the local database and artifact storage are intentionally ignored by Git because they are regenerated on training and contain machine-specific paths. The exported comparison preserves the actual run IDs and metrics.

## 4. Evaluation and release gate

The 54-row synthetic training set and 30-row fixed golden test set are separate CSV files. The golden set contains 10 examples for each class. No external customer data is used.

Both models use TF-IDF and logistic regression. The candidate intentionally swaps positive and negative training labels to simulate a defective label-mapping change. This is a controlled negative release example, not an attempted model improvement.

```bash
python evaluate.py
python release.py gate
```

| Version | Accuracy | Macro F1 | Release decision |
| --- | ---: | ---: | --- |
| 1.0.0 baseline | 96.67% | 96.66% | Known-good |
| 1.1.0 candidate | 33.33% | 31.75% | Blocked |

The gate requires accuracy >= 0.80, macro F1 >= 0.80, and no accuracy or F1 drop greater than 0.05 relative to the baseline. A failure produces a report and process exit code 1, without changing production. This expected failure is evidence of the release gate working.

Accuracy is the fraction of correct predictions. Macro F1 averages class F1 scores equally, giving each class the same importance. These results describe only this small synthetic evaluation set, not real-world model performance.

## 5. Monitoring and drift

```bash
python monitor.py
```

This sends 60 synthetic HTTP requests through the real FastAPI app using TestClient: 30 normal valid requests, followed by a separate 30-request shifted batch (24 valid long texts, 6 invalid inputs). Every prediction request logs timestamp, unique request ID, served model version, HTTP status, latency in ms and valid input word count; raw feedback is not logged.

- Error rate = HTTP status >= 400 / total prediction requests (includes invalid client requests for this assignment).
- P95 latency = nearest-rank 95th percentile of measured middleware response latency. Alert if above 200 ms.
- Input drift = absolute change in the fraction of successful feedback with more than 12 words, relative to training data. Alert if above 0.30.
- Alert if the error rate exceeds 10%.

The normal batch triggered no alert. The shifted batch triggered HIGH_ERROR_RATE (20%) and INPUT_LENGTH_DRIFT (0% -> 100%). It did not need to breach the latency threshold. Requests are in-process local test traffic, not production traffic; measured timings vary with hardware. Reports and raw JSONL records are in reports/.

## 6. CI, safe rollback, recovery

```bash
python -m pytest -q
python demo.py
```

The rollback demo starts on baseline, tries 1.1.0 in isolated local staging, observes the deliberately faulty prediction, attempts a gated release (blocked), confirms production stayed on 1.0.0, restores staging to baseline, and verifies health, prediction, and invalid-request handling. This is local staging/production simulation using separate version pointers, not a cloud deployment.

Individual commands for an optional live demo:

```bash
python release.py stage
python -m uvicorn app:staging_app --port 8002
```

Open http://127.0.0.1:8002/docs. In a second terminal run:

```bash
python release.py gate
python release.py rollback --environment staging
```

The staging app loads the active version per request; just repeat /health and /predict to see the rollback. For production rollback use python release.py rollback.

The GitHub Actions workflow (.github/workflows/ci.yml) runs training, tests, monitoring and recovery on push/pull request. A manual workflow run with attempt_release enabled runs the real release gate, and its exit code 1 prevents the release step. The reference evidence was executed locally; GitHub-hosted Actions must be run after publishing to GitHub. The default validation flow should pass.

## 7. Files and rubric

| Rubric section | Evidence |
| --- | --- |
| AI service (15) | app.py, model.py, models/, API screenshots and pytest output |
| MLflow (15) | train.py, reports/mlflow-comparison.json, training-output.txt, MLflow screenshots |
| Evaluation and gate (25) | data/golden.csv, evaluate.py, release.py, evaluation JSONs, predictions CSVs and release-gate.json |
| Monitoring (20) | monitor.py, reports/monitoring.json, requests-normal.jsonl, requests-shifted.jsonl |
| CI and rollback (15) | Git history/tags, .github/workflows/ci.yml, tests/, demo.py, rollback.json, pytest-output.txt |
| Documentation (10) | README.md, RELEASE_NOTES.md, reports/ and reports/evidence/ |

Config thresholds and model versions are in config.py. See reports/RESULTS.md for the reference run summary. Runtime data, virtual environments, and local MLflow databases are ignored by Git; all submitted source and evidence are in the repository.
