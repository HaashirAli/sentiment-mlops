"""Evaluate both versions against the same fixed golden dataset."""
import csv
import json

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from config import BASELINE, CANDIDATE, LABELS, REPORTS
from model import load_model, read_dataset


def evaluate(version):
    texts, expected = read_dataset("golden.csv")
    predicted = load_model(version).predict(texts)
    metrics = {
        "model_version": version,
        "cases": len(expected),
        "accuracy": float(accuracy_score(expected, predicted)),
        "macro_f1": float(f1_score(expected, predicted, labels=LABELS, average="macro",
                                   zero_division=0)),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix": confusion_matrix(expected, predicted, labels=LABELS).tolist(),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"evaluation-{version}.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    with (REPORTS / f"predictions-{version}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "expected", "predicted", "correct"])
        for text, actual, prediction in zip(texts, expected, predicted):
            writer.writerow([text, actual, prediction, actual == prediction])
    return metrics


if __name__ == "__main__":
    for version in (BASELINE, CANDIDATE):
        print(json.dumps(evaluate(version), indent=2))
