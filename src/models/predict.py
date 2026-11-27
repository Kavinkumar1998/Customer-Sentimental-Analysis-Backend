from pathlib import Path
import sys

import joblib

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.preprocess import clean_text
 
model = joblib.load(
    "models/sentiment_model.pkl"
)
 
vectorizer = joblib.load(
    "models/tfidf_vectorizer.pkl"
)
 
while True:
 
    review = input(
        "\nEnter Review: "
    )
 
    X = vectorizer.transform(
        [clean_text(review)]
    )
 
    prediction = model.predict(X)
 
    print(
        "\nPrediction:",
        prediction[0]
    )
