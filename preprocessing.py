from __future__ import annotations

import re
import string
from typing import Iterable, List

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from config import PROCESSED_DATA_PATH


_NLTK_INITIALIZED = False


def _ensure_nltk_resources() -> None:
    """
    Ensure that required NLTK resources are available.

    If they are missing, attempt to download them.
    """
    global _NLTK_INITIALIZED
    if _NLTK_INITIALIZED:
        return

    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ]

    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name)

    _NLTK_INITIALIZED = True


def clean_text(text: str) -> str:
    """
    Basic NLP cleaning pipeline:
    - lowercase
    - remove URLs, digits, punctuation
    - tokenize
    - remove stopwords
    - lemmatize
    """
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    # Remove digits
    text = re.sub(r"\d+", " ", text)

    # Remove punctuation
    translator = str.maketrans("", "", string.punctuation)
    text = text.translate(translator)

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords
    stop_words = set(stopwords.words("english"))
    tokens = [token for token in tokens if token not in stop_words and len(token) > 2]

    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens]

    return " ".join(tokens)


def preprocess_corpus(texts: Iterable[str]) -> List[str]:
    """Apply `clean_text` to an iterable of texts."""
    _ensure_nltk_resources()
    return [clean_text(t) for t in texts]


def apply_preprocessing_to_dataset(
    input_path: str = PROCESSED_DATA_PATH, output_path: str = PROCESSED_DATA_PATH
) -> None:
    """
    Load the combined dataset, clean the 'text' column,
    and save the result with an additional 'clean_text' column.
    """
    df = pd.read_csv(input_path)

    if "text" not in df.columns:
        raise ValueError(f"'text' column not found in dataset: {input_path}")

    df["clean_text"] = preprocess_corpus(df["text"])
    df.to_csv(output_path, index=False)


