"""Release gate and local active-version management."""
import argparse
import json

from config import (BASELINE, CANDIDATE, MIN_ACCURACY, MIN_F1, MAX_REGRESSION,
                    REPORTS, RUNTIME)
from evaluate import evaluate
from model import load_model


def active_version(environment="production"):
    path = RUNTIME / f"{environment}.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else BASELINE


def set_version(version, environment):
    load_model(version)  # Verify artifact exists before changing the pointer.
    RUNTIME.mkdir(exist_ok=True)
    path = RUNTIME / f"{environment}.txt"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(version + "\n", encoding="utf-8")
    temporary.replace(path)  # Atomic update.


def check_gate(baseline, candidate):
    checks = {
        "minimum_accuracy": candidate["accuracy"] >= MIN_ACCURACY,
        "minimum_macro_f1": candidate["macro_f1"] >= MIN_F1,
        "maximum_accuracy_regression": baseline["accuracy"] - candidate["accuracy"] <= MAX_REGRESSION,
        "maximum_f1_regression": baseline["macro_f1"] - candidate["macro_f1"] <= MAX_REGRESSION,
    }
    return {"passed": all(checks.values()), "checks": checks,
            "thresholds": {"accuracy": MIN_ACCURACY, "macro_f1": MIN_F1,
                           "max_regression": MAX_REGRESSION},
            "baseline": baseline, "candidate": candidate}


def release_candidate():
    result = check_gate(evaluate(BASELINE), evaluate(CANDIDATE))
    result["production_before"] = active_version()
    if result["passed"]:
        set_version(CANDIDATE, "production")
    result["production_after"] = active_version()
    result["decision"] = "PROMOTED" if result["passed"] else "BLOCKED"
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "release-gate.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def rollback(environment="production"):
    if environment not in ("production", "staging"):
        raise ValueError("Unknown environment")
    # The baseline is the known-good version for this assignment.
    set_version(BASELINE, environment)
    return active_version(environment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["gate", "rollback", "stage"])
    parser.add_argument("--environment", choices=["production", "staging"], default="production")
    args = parser.parse_args()
    if args.action == "gate":
        result = release_candidate()
        print(json.dumps(result, indent=2))
        raise SystemExit(0 if result["passed"] else 1)
    elif args.action == "stage":
        set_version(CANDIDATE, "staging")
        print("Candidate loaded in staging only:", active_version("staging"))
    else:
        print("Rolled back", args.environment, "to", rollback(args.environment))
