# Evidence captures

All PNGs were captured from actual browser sessions or actual saved execution reports during the reference run; they are not mock interfaces.

- 01–04: live FastAPI Swagger UI/health response with valid and invalid requests.
- 05: live MLflow Runs table, showing two training invocations (four completed runs total). The report exports the latest pair of runs.
- 06: baseline MLflow run with its actual metrics and logged parameters.
- 07–10: browser screenshots of the actual monitoring, release-gate CLI output, rollback and pytest reports.

The corresponding editable text/JSON/CSV/JSONL files are in the parent reports directory. Reproduce with the commands in the main README. GitHub Actions hosted screenshots are not included because the project has not yet been published; the local commands and tests were run successfully.
