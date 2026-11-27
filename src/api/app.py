from pathlib import Path
from typing import List, Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib

from src.data.preprocess import clean_text
from src.utils.alerts import send_negative_alert

app = FastAPI(title="Customer Review Sentiment Analysis API", version="1.0.0")

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve model paths safely
BASE_DIR = Path(__file__).resolve().parents[2]
model_path = BASE_DIR / "models" / "sentiment_model.pkl"
if not model_path.exists():
    model_path = Path("models/sentiment_model.pkl")

vectorizer_path = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
if not vectorizer_path.exists():
    vectorizer_path = Path("models/tfidf_vectorizer.pkl")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)


class Review(BaseModel):
    text: str


class BatchReview(BaseModel):
    reviews: List[str]


@app.get("/")
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "Customer Review NLP Sentiment API",
        "classes": list(model.classes_) if hasattr(model, "classes_") else ["negative", "neutral", "positive"],
    }


@app.post("/predict")
def predict(review: Review):
    cleaned = clean_text(review.text)
    X = vectorizer.transform([cleaned])

    sentiment = model.predict(X)[0]

    # Probabilities and confidence
    probabilities = {}
    confidence = 1.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        for cls_name, prob in zip(model.classes_, probs):
            probabilities[str(cls_name)] = round(float(prob), 4)
        confidence = round(float(max(probs)), 4)

    # Business outcome: push negatives to the owner instantly
    alert_sent = False
    if sentiment == "negative":
        alert_sent = send_negative_alert(review.text)

    return {
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": probabilities,
        "cleaned_text": cleaned,
        "alert_sent": alert_sent,
    }


@app.post("/predict/batch")
def predict_batch(batch: BatchReview):
    results = []
    for text in batch.reviews:
        cleaned = clean_text(text)
        X = vectorizer.transform([cleaned])
        sentiment = model.predict(X)[0]

        probabilities = {}
        confidence = 1.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X)[0]
            for cls_name, prob in zip(model.classes_, probs):
                probabilities[str(cls_name)] = round(float(prob), 4)
            confidence = round(float(max(probs)), 4)

        alert_sent = False
        if sentiment == "negative":
            alert_sent = send_negative_alert(text)

        results.append({
            "text": text,
            "sentiment": sentiment,
            "confidence": confidence,
            "probabilities": probabilities,
            "cleaned_text": cleaned,
            "alert_sent": alert_sent,
        })

    return {"results": results, "total": len(results)}
