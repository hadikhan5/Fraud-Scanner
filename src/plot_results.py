from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve, average_precision_score

IN_CSV = "scored/creditcard_scored.csv"
OUT_DIR = Path("plots")
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(IN_CSV)
y_true = df["Class"].astype(int).to_numpy()
y_prob = df["prob"].to_numpy()
y_pred = df["pred"].astype(int).to_numpy()

# 1) Confusion matrix (using your tuned threshold, already in 'pred')
cm = confusion_matrix(y_true, y_pred, labels=[0,1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0,1])
plt.figure()
disp.plot(values_format="d")
plt.title("Confusion Matrix (tuned threshold)")
plt.savefig(OUT_DIR / "confusion_matrix.png", bbox_inches="tight")
plt.close()

# 2) Precision–Recall curve (threshold-agnostic)
prec, rec, thr = precision_recall_curve(y_true, y_prob)
ap = average_precision_score(y_true, y_prob)
plt.figure()
plt.step(rec, prec, where="post")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title(f"Precision–Recall Curve (AP = {ap:.3f})")
plt.savefig(OUT_DIR / "pr_curve.png", bbox_inches="tight")
plt.close()

print("Saved:", OUT_DIR / "confusion_matrix.png")
print("Saved:", OUT_DIR / "pr_curve.png")