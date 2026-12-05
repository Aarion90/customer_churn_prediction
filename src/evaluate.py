"""Metrics and visualization.

Usage:
    python src/evaluate.py [--model models/model.pkl] [--test data/processed/test.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
DOCS_DIR = ROOT / "documentation"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained model")
    parser.add_argument("--model", default=str(MODELS_DIR / "model.pkl"))
    parser.add_argument("--test", default=str(PROCESSED_DIR / "test.csv"))
    args = parser.parse_args()

    model = joblib.load(args.model)
    test = pd.read_csv(args.test)
    y_true, y_pred = test["label"], model.predict(test["clean_text"])

    metrics = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro"), 4),
    }
    print(classification_report(y_true, y_pred))
    print(metrics)
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    DOCS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion matrix")
    fig.tight_layout()
    fig.savefig(DOCS_DIR / "confusion_matrix.png", dpi=150)
    print(f"Saved -> {(DOCS_DIR / 'confusion_matrix.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
