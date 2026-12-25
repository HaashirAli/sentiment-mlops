"""Train and load simple text classification models."""
import csv
import hashlib
from functools import lru_cache

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from config import BASELINE, CANDIDATE, DATA, MODELS


def read_dataset(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [row["text"] for row in rows], [row["label"] for row in rows]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_path(version):
    if version not in (BASELINE, CANDIDATE):
        raise ValueError("Unknown model version")
    return MODELS / f"sentiment-{version}.joblib"


def train_model(version):
    texts, labels = read_dataset("train.csv")
    if version == CANDIDATE:
        # Deliberate label-mapping regression for the release-gate demo.
        # The original training data and golden labels remain unchanged.
        swap = {"positive": "negative", "negative": "positive", "neutral": "neutral"}
        labels = [swap[label] for label in labels]
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42, C=5)),
    ])
    model.fit(texts, labels)
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, model_path(version))
    load_model.cache_clear()
    return model


@lru_cache(maxsize=2)
def load_model(version):
    # Only load trusted local model artifacts created by train.py.
    return joblib.load(model_path(version))


def predict(text, version):
    model = load_model(version)
    label = model.predict([text])[0]
    confidence = max(model.predict_proba([text])[0])
    return {"sentiment": str(label), "confidence": round(float(confidence), 4),
            "model_version": version}
