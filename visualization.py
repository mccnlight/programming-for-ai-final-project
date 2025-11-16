from __future__ import annotations

import os
from collections import Counter
from typing import Iterable

import matplotlib.pyplot as plt
from wordcloud import WordCloud

from config import REPORTS_DIR
from features import load_clean_dataset


def _get_tokens_from_clean_text(clean_texts: Iterable[str]) -> list[str]:
    tokens: list[str] = []
    for doc in clean_texts:
        if not isinstance(doc, str):
            continue
        tokens.extend(doc.split())
    return tokens


def plot_top_words_barplot(
    top_n: int = 20,
    output_dir: str = REPORTS_DIR,
    title: str = "Top Words in News Dataset",
) -> str:
    """
    Build a simple barplot of the most frequent tokens in the whole corpus.
    Returns path to the saved image.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = load_clean_dataset()
    tokens = _get_tokens_from_clean_text(df["clean_text"])
    counter = Counter(tokens)
    most_common = counter.most_common(top_n)

    words = [w for w, _ in most_common]
    freqs = [c for _, c in most_common]

    plt.figure(figsize=(10, 5))
    plt.bar(words, freqs)
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()

    path = os.path.join(output_dir, "top_words_barplot.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


def generate_wordcloud(
    output_dir: str = REPORTS_DIR,
    title: str = "WordCloud - News Dataset",
) -> str:
    """
    Generate a wordcloud image from the whole corpus.
    Returns path to the saved image.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = load_clean_dataset()

    text = " ".join(df["clean_text"].astype(str).tolist())

    wc = WordCloud(width=1200, height=600, background_color="white").generate(text)

    plt.figure(figsize=(12, 6))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title(title)
    plt.tight_layout()

    path = os.path.join(output_dir, "wordcloud.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    return path


