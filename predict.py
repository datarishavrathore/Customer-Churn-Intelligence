import joblib
import pandas as pd
from functools import lru_cache
from train import FEATURES
@lru_cache(maxsize=1)
def model():
    return joblib.load("artifacts/model.joblib")
def predict(record):
    frame=pd.DataFrame([record],columns=FEATURES)
    p=float(model().predict_proba(frame)[0,1])
    risk="High" if p>=.7 else "Medium" if p>=.4 else "Low"
    action="Offer contract review and support outreach" if risk=="High" else "Review satisfaction" if risk=="Medium" else "Routine engagement"
    return {"probability":p,"risk":risk,"action":action}
