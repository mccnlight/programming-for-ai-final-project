from __future__ import annotations

from typing import Tuple

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from config import PROCESSED_DATA_PATH


def load_clean_dataset(path: str = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """
    Load processed dataset containing at least 'clean_text' and 'label' columns.
    """
    df = pd.read_csv(path)
    if "clean_text" not in df.columns or "label" not in df.columns:
        raise ValueError(
            "Dataset must contain 'clean_text' and 'label' columns. "
            "Run 'Prepare data' from the main menu first."
        )
    # Drop rows with missing labels and ensure clean_text is a string without NaN
    df = df.dropna(subset=["label"]).copy()
    df["clean_text"] = df["clean_text"].fillna("").astype(str)
    return df


def build_tfidf_features(
    train_texts, test_texts, max_features: int = 5000
) -> Tuple:
    """
    Fit a TF-IDF vectorizer on train_texts and transform both train/test.
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
    )
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    return X_train, X_test, vectorizer


