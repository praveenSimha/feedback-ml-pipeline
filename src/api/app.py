# src/api/app.py

from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import joblib
import time
import logging
from pathlib import Path

# Directories
MODELS_DIR = Path("models")
FEATURES_DIR = Path("data/features")
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)
LOG_FILE = LOGS_DIR / "predictions.log"

# Setup structured logging
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format="%(asctime)s | %(message)s"
)

# Pydantic model for request
class ReviewRequest(BaseModel):
    texts: List[str]

# Pydantic model for response
class PredictionResponse(BaseModel):
    predictions: List[str]
    probs: List[List[float]]
    model_version: Optional[str] = "baseline_v1"
    latency_ms: Optional[float] = None

# Initialize FastAPI
app = FastAPI(title="Customer Feedback Classifier")

# Load model & vectorizer
model_path = MODELS_DIR / "baseline_model.joblib"
vectorizer_path = FEATURES_DIR / "tfidf_vectorizer.pkl"

clf = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

print(f"✅ Model loaded from: {model_path}")
print(f"✅ Vectorizer loaded from: {vectorizer_path}")

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: ReviewRequest):
    start_time = time.time()
    
    # Transform input
    X = vectorizer.transform(request.texts)
    preds = clf.predict(X)
    probs = clf.predict_proba(X).tolist()
    
    latency = (time.time() - start_time) * 1000  # ms

    # Log each request
    for text, pred, prob in zip(request.texts, preds, probs):
        logging.info(
            f"text_len={len(text)} | pred={pred} | prob={prob} | latency_ms={latency:.2f}"
        )

    return PredictionResponse(
        predictions=preds.tolist(),
        probs=probs,
        model_version="baseline_v1",
        latency_ms=latency
    )

@app.get("/health")
async def health():
    return {"status": "ok"}
