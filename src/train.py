"""Model training and saving.

Baseline: TF-IDF + Logistic Regression. Swap the model in `build_model()`.

Usage:
    python src/train.py [--data data/processed/processed.csv] [--test-size 0.2]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def build_model() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50_000)),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the model")
    parser.add_argument("--data", default=str(PROCESSED_DIR / "processed.csv"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--model-name", default="model.pkl")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"], df["label"],
        test_size=args.test_size, random_state=RANDOM_STATE, stratify=df["label"],
    )

    model = build_model()
    model.fit(X_train, y_train)
    print(f"Train accuracy: {model.score(X_train, y_train):.3f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / args.model_name
    joblib.dump(model, model_path)

    test_path = PROCESSED_DIR / "test.csv"
    pd.DataFrame({"clean_text": X_test, "label": y_test}).to_csv(test_path, index=False)
    print(f"Saved model -> {model_path.relative_to(ROOT)}")
    print(f"Saved test split -> {test_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
