from __future__ import annotations

from typing import Tuple

import os

import pandas as pd

from config import RAW_FAKE_PATH, RAW_TRUE_PATH, PROCESSED_DATA_PATH


def load_raw_data(
    fake_path: str = RAW_FAKE_PATH, true_path: str = RAW_TRUE_PATH
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load raw Fake and True news CSV files.

    Returns two dataframes: (fake_df, true_df).
    """
    if not os.path.exists(fake_path):
        raise FileNotFoundError(f"Fake news file not found: {fake_path}")
    if not os.path.exists(true_path):
        raise FileNotFoundError(f"True news file not found: {true_path}")

    fake_df = pd.read_csv(fake_path)
    true_df = pd.read_csv(true_path)

    return fake_df, true_df


def build_processed_dataset(
    fake_df: pd.DataFrame, true_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Combine fake and true news into a single dataframe with a binary label.

    label = 1 for fake, 0 for real.
    """
    fake_df = fake_df.copy()
    true_df = true_df.copy()

    fake_df["label"] = 1
    true_df["label"] = 0

    # Standardize text column name if necessary
    # Kaggle dataset uses 'text' column for article content.
    if "text" not in fake_df.columns or "text" not in true_df.columns:
        raise ValueError("Expected 'text' column in both Fake and True datasets.")

    combined = pd.concat([fake_df, true_df], ignore_index=True)

    # Optional: shuffle rows
    combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)

    return combined


def save_processed_data(df: pd.DataFrame, path: str = PROCESSED_DATA_PATH) -> None:
    """Save processed combined dataset to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)


def prepare_and_save_dataset() -> None:
    """
    High-level function:
    - load raw Fake/True CSVs
    - combine them
    - save to processed path
    """
    fake_df, true_df = load_raw_data()
    combined_df = build_processed_dataset(fake_df, true_df)
    save_processed_data(combined_df)


