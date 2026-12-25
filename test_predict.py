"""Run with: python test_predict.py"""
import joblib

from predict import PIPELINE, phishing_risk

FRIENDLY = (
    "Hi Sarah, attached are the project roadmap updates for Q3. Please review the slides when you get "
    "a chance and let me know if you have any feedback before our Friday meeting. Thanks!"
)
BAIT = (
    "URGENT ATTENTION REQUIRED! Your online banking account access has been suspended due to suspicious "
    "activity. Click http://192.168.1.100/verify-identity immediately to log in and confirm your security "
    "credentials or your account will be deleted."
)
pipeline = joblib.load(PIPELINE)
assert phishing_risk(FRIENDLY, pipeline) < 0.05
assert phishing_risk(FRIENDLY.upper(), pipeline) == phishing_risk(FRIENDLY, pipeline)
assert phishing_risk(BAIT, pipeline) > 0.95
print("ok")
