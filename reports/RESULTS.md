# Reference execution results

## Model quality

| Version | Accuracy | Macro F1 | MLflow run ID |
|---|---:|---:|---|
| 1.0.0 | 96.67% | 96.66% | `0de5e7dc92894b439e89826e5b009790` |
| 1.1.0 | 33.33% | 31.75% | `2a38cb26997849c5bcaf03dec28e5a37` |

Both runs finished. Training data: 54 synthetic rows; independent golden test data: 30 synthetic rows. The candidate's positive/negative labels were deliberately swapped.

Release gate decision: **BLOCKED** (exit code 1). Production stayed on 1.0.0.

## Monitoring

| Metric | Normal | Shifted |
|---|---:|---:|
| Prediction requests | 30 | 30 |
| Errors | 0 | 6 |
| Error rate | 0.0% | 20.0% |
| P95 latency | 4.710 ms | 3.851 ms |
| Long input share | 0.0% | 100.0% |
| Drift score | 0.00 | 1.00 |

Reference training long-text share: 0.0%. Alerts: HIGH_ERROR_RATE, INPUT_LENGTH_DRIFT. No latency alert in this measured run. These were synthetic local TestClient requests.

## Rollback

- Baseline staging prediction: positive (1.0.0).
- Candidate staging prediction: negative (1.1.0).
- After failed gate, production remained 1.0.0.
- Staging rollback restored 1.0.0; health 200, prediction 200, invalid request 422.
- Recovery passed: True.

## Automated checks and limitations

15 pytest tests passed locally. The installed FastAPI/Starlette TestClient emitted one dependency deprecation warning, not a failed test. GitHub's hosted CI has not been run before repository publication; the corresponding commands ran locally.

The dataset is small and synthetic, designed for an educational demonstration rather than a production model. Drift is a simple length-distribution proxy and does not establish a drop in real-world accuracy. Latency measurements depend on the machine.
