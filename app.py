"""FastAPI service: health check, prediction and request logging."""
import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import FastAPI, Request, HTTPException
from pydantic import BaseModel, Field, field_validator

from config import RUNTIME
from model import load_model, predict
from release import active_version


class Feedback(BaseModel):
    text: str = Field(min_length=1, max_length=1000)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Feedback cannot be blank")
        return value


def create_app(environment="production", log_file=None):
    api = FastAPI(title="Customer Feedback Sentiment API", version="1.0.0")
    log_file = log_file or RUNTIME / f"{environment}-requests.jsonl"

    @api.middleware("http")
    async def log_request(request: Request, call_next):
        start = time.perf_counter()
        request_id = str(uuid.uuid4())
        request.state.version = active_version(environment)
        request.state.word_count = None
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            record = {"timestamp": datetime.now(timezone.utc).isoformat(),
                      "request_id": request_id, "model_version": request.state.version,
                      "method": request.method, "path": request.url.path,
                      "status": status, "latency_ms": round(elapsed, 3),
                      "word_count": request.state.word_count}
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")

    @api.get("/health")
    def health(request: Request):
        try:
            load_model(request.state.version)
        except (OSError, ValueError):
            raise HTTPException(status_code=503, detail="Model unavailable")
        return {"status": "healthy", "model_version": request.state.version,
                "environment": environment}

    @api.post("/predict")
    def classify(feedback: Feedback, request: Request):
        request.state.word_count = len(feedback.text.split())
        try:
            return predict(feedback.text, request.state.version)
        except (OSError, ValueError):
            raise HTTPException(status_code=503, detail="Model unavailable")

    return api


app = create_app()
staging_app = create_app("staging")
