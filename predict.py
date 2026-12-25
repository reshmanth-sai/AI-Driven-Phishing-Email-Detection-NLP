"""Score one email with the saved model. usage: python predict.py "email text"   (or: python predict.py < email.txt)"""
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import csr_matrix, hstack

PIPELINE = Path(__file__).with_name("phishing_detector_pipeline.pkl")
URGENT_WORDS = (
    "urgent immediately verify suspended action required click confirm expire expires "
    "alert blocked limited password security update account login bank risk"
).split()


def phishing_risk(email, pipeline):
    """Probability from 0 to 1 that the email is phishing."""
    # The training emails had no capitals or punctuation. Raw text would switch on
    # signals the model never learned, so make new emails look like the training data.
    text = " ".join(re.sub(r"[^\w\s]", " ", email.lower()).split())[:5000]
    if not text:
        raise ValueError("The email is empty.")
    words = " ".join(re.sub(r"[^a-z\s]", " ", text).split())
    signals = pd.DataFrame([{
        "url_count": 0, "ip_url_count": 0,  # always 0 in training
        "urgent_word_count": sum(text.count(w) for w in URGENT_WORDS),
        "capital_char_ratio": 0, "excl_count": 0,
        "text_length": len(text), "word_count": len(text.split()),
    }])[pipeline["meta_cols"]]
    features = hstack([
        pipeline["tfidf_vectorizer"].transform([words]),
        csr_matrix(pipeline["scaler"].transform(signals)),
    ]).tocsr()
    return float(pipeline["model"].predict_proba(features)[0, 1])


if __name__ == "__main__":
    email = " ".join(sys.argv[1:]) or ("" if sys.stdin.isatty() else sys.stdin.read())
    if not email.strip():
        sys.exit(__doc__)
    risk = phishing_risk(email, joblib.load(PIPELINE))
    print(f"{'PHISHING' if risk >= 0.5 else 'LEGITIMATE'}  risk {risk:.2%}")
