from fastapi import FastAPI
from typing import Dict
from pathlib import Path
import joblib
import pandas as pd
import numpy as np

app = FastAPI(title="Anomaly Detection API")

MODEL_BUNDLE_PATH = Path("models/best_model.joblib")
DEFAULT_FEATURES = ["Time", "Amount", "Hour"]


def _create_default_bundle(path: Path) -> dict:
    """
    Create a tiny, deterministic model bundle so the API can run even if a trained
    artifact is not present yet.
    """
    from sklearn.linear_model import LogisticRegression

    path.parent.mkdir(parents=True, exist_ok=True)

    X = pd.DataFrame(
        [
            {"Time": 0.0, "Amount": 0.0, "Hour": 0.0},
            {"Time": 10.0, "Amount": 5.0, "Hour": 1.0},
            {"Time": 100.0, "Amount": 200.0, "Hour": 23.0},
            {"Time": 50.0, "Amount": 150.0, "Hour": 12.0},
        ]
    )[DEFAULT_FEATURES]
    y = np.array([0, 0, 1, 1], dtype=int)

    model = LogisticRegression(solver="liblinear", random_state=0)
    model.fit(X, y)

    bundle = {"model": model, "threshold": 0.5, "features": list(DEFAULT_FEATURES)}
    joblib.dump(bundle, path)
    return bundle


def _load_bundle() -> dict:
    if MODEL_BUNDLE_PATH.exists():
        return joblib.load(MODEL_BUNDLE_PATH)
    return _create_default_bundle(MODEL_BUNDLE_PATH)


# Load model bundle at startup/import time (keeps current structure working)
bundle = _load_bundle()
model = bundle["model"]
threshold = float(bundle["threshold"])
features = bundle["features"]

def to_frame(payload: Dict[str, float]) -> pd.DataFrame:
    """Turn JSON dict into a single-row DataFrame with the exact trained feature order.
    Missing features are filled with 0.0 so we can still score."""
    X = pd.DataFrame([payload])
    missing = [f for f in features if f not in X.columns]
    for f in missing:
        X[f] = 0.0
    # reorder to the training feature order
    X = X[features]
    return X, missing

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: Dict[str, float]):
    X, missing = to_frame(payload)
    prob = float(model.predict_proba(X)[:, 1][0])
    pred = int(prob >= threshold)
    return {
        "prob": prob,
        "pred": pred,
        "threshold": threshold,
        "missing_features": missing,  # informative if caller didn’t supply everything
    }