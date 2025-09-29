import argparse
from pathlib import Path
import pandas as pd
import joblib

def main(in_csv: str, out_csv: str):
    bundle = joblib.load("models/best_model.joblib")
    model = bundle["model"]
    threshold = float(bundle["threshold"])
    features = bundle["features"]

    df = pd.read_csv(in_csv)

    # ensure all expected features exist (fill missing with 0.0)
    for f in features:
        if f not in df.columns:
            df[f] = 0.0

    X = df[features]
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    out = df.copy()
    out["prob"] = probs
    out["pred"] = preds

    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} with {len(out)} rows")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_csv", required=True)
    p.add_argument("--out", dest="out_csv", required=True)
    args = p.parse_args()
    main(args.in_csv, args.out_csv)