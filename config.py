"""Shared paths, model versions and thresholds."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
RUNTIME = ROOT / "runtime"
BASELINE = "1.0.0"
CANDIDATE = "1.1.0"
LABELS = ["negative", "neutral", "positive"]
MIN_ACCURACY = 0.80
MIN_F1 = 0.80
MAX_REGRESSION = 0.05
MAX_ERROR_RATE = 0.10
MAX_P95_MS = 200
MAX_DRIFT = 0.30
LONG_TEXT_WORDS = 12
