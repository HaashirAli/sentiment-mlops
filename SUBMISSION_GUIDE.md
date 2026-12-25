# Submission and demonstration checklist

The LMS requires exactly one .txt file containing the accessible Git repository URL. Do NOT upload the transfer ZIP or standalone report to LMS.

## Before publication
1. Extract the project ZIP. Show hidden files if needed: it includes a local .git repository with commits and tags.
2. Open a terminal in the extracted sentiment-mlops directory.
3. Follow README setup with Python 3.12 and run train.py, pytest, monitor.py and demo.py. The intentional release gate must fail with exit code 1.
4. Read the scripts and verify each result yourself. Be ready to explain the deliberate candidate fault and the synthetic nature of the dataset.
5. Inspect git status and ensure the README, code, data, models, tests, reports and screenshots are included. No secrets.

## Publish with Git
Create a new empty GitHub repository, e.g. sentiment-mlops. Choose public only if comfortable and permitted. For a private repository, grant your instructor access and confirm that they can view it. Do not initialize the remote with an extra README, license or gitignore.

In the local project directory run:
```bash
git status
git log --oneline
git tag
git remote add origin https://github.com/YOUR_USERNAME/sentiment-mlops.git
git push -u origin main
git push origin --tags
```
Replace YOUR_USERNAME with your actual GitHub username. GitHub may prompt you to authenticate; never paste an access token into the repository or chat. If you have made edits or regenerated reports, review changes, stage them with git add, and commit before pushing. If using a new Git environment, configure your own name/email for your own commits.

On GitHub, open Actions and confirm the validation run passes. If you want GitHub-hosted failed-gate evidence, select MLOps CI -> Run workflow -> enable attempt_release. That run should show a successful validation job and a failed gate job; the candidate release step is skipped. Capture these in reports/evidence/ if desired, commit, push, and recheck access.

## Submit
1. Copy the actual GitHub repository URL from its address bar (not the .git clone suffix).
2. Create a plain text file called Module_9_Submission.txt containing the URL on one line.
3. Check the URL opens for the instructor; sign out to check public access or verify private collaborator access.
4. Upload only Module_9_Submission.txt to LMS and confirm the submission receipt.

## Short demonstration order
1. /health and /predict (valid and blank request).
2. MLflow runs and parameters/metrics/artifacts.
3. Golden dataset and gate thresholds; show blocked candidate.
4. Monitoring outputs: 60 requests, P95, error alert and drift alert.
5. Staging rollback and successful recovery.
6. Pytest results, Git history/tags and CI workflow.
