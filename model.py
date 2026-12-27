"""Model definition and routing shared by training, the CLI and the app."""
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
# Below this confidence a ticket goes to a person. Chosen on validation data in train.py.
REVIEW_BELOW = 0.40


def build_model():
    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    # Character n-grams keep part of a misspelled word recognisable.
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True)
    return make_pipeline(make_union(words, chars), LogisticRegression(C=20, max_iter=1000))


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("No trained model found. Run `python train.py` first.")
    return joblib.load(MODEL_PATH)


def classify(model, text, top=3):
    """Return the best intents and whether a person should check the ticket."""
    if not text or not text.strip():
        raise ValueError("Ticket text is empty.")
    scores = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, scores), key=lambda pair: -pair[1])[:top]
    return {
        "intent": ranked[0][0],
        "confidence": float(ranked[0][1]),
        "needs_review": bool(ranked[0][1] < REVIEW_BELOW),
        "alternatives": [(name, float(score)) for name, score in ranked[1:]],
    }
