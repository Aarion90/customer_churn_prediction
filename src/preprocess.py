"""Text cleaning / feature engineering.

Usage:
    python src/preprocess.py --input data/raw/<file>.csv --text-col text --label-col label
"""
from __future__ import annotations

import argparse
import re
import string
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<.*?>")
_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")
_PUNCT = str.maketrans(string.punctuation, " " * len(string.punctuation))


def clean_text(text: str) -> str:
    """Lowercase, remove URLs, HTML tags, digits and punctuation, collapse spaces."""
    text = str(text).lower()
    text = _URL.sub(" ", text)
    text = _HTML.sub(" ", text)
    text = _DIGITS.sub(" ", text)
    text = text.translate(_PUNCT)
    return _SPACES.sub(" ", text).strip()


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read a CSV from data/raw (or any path)."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = RAW_DIR / path
    return pd.read_csv(path)


def preprocess(df: pd.DataFrame, text_col: str = "text", label_col: str = "label") -> pd.DataFrame:
    """Keep text + label, drop empty rows and duplicates, add a `clean_text` column."""
    out = df[[text_col, label_col]].dropna().drop_duplicates().copy()
    out = out.rename(columns={text_col: "text", label_col: "label"})
    out["clean_text"] = out["text"].map(clean_text)
    out = out[out["clean_text"].str.len() > 0].reset_index(drop=True)
    return out


def save_processed(df: pd.DataFrame, filename: str = "processed.csv") -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / filename
    df.to_csv(path, index=False)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the raw dataset")
    parser.add_argument("--input", required=True, help="CSV file in data/raw/ (or a full path)")
    parser.add_argument("--text-col", default="text")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--output", default="processed.csv")
    args = parser.parse_args()

    df = preprocess(load_raw(args.input), args.text_col, args.label_col)
    path = save_processed(df, args.output)
    print(f"Saved {len(df):,} rows -> {path.relative_to(ROOT)}")
    print(df["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
