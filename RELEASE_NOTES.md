# Release notes

## Model v1.0.0 — stable
- English customer feedback classification using TF-IDF and logistic regression.
- Fixed golden dataset accuracy: 96.67%; macro F1: 96.66%.
- Default production version and known-good rollback target.

## Model v1.1.0 — release candidate (rejected)
- Controlled positive/negative label-mapping regression introduced during training.
- Accuracy: 33.33%; macro F1: 31.75%.
- Failed all release-gate quality checks; production remained on v1.0.0.
- Staging was rolled back to v1.0.0, with successful health and prediction checks.

Versioning uses MAJOR.MINOR.PATCH. Git tags v1.0.0 and v1.1.0-rc.1 identify the project snapshot containing the stable model and the rejected candidate respectively. The candidate tag is a prerelease marker, not approval to deploy.
