from __future__ import annotations

import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from config import PROCESSED_DATA_PATH, REPORTS_DIR
from features import build_tfidf_features, load_clean_dataset
from models import get_models
from visualization import plot_top_words_barplot, generate_wordcloud


def compute_basic_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray | None = None
) -> Dict[str, float]:
    """Compute Accuracy, F1-macro and optionally ROC-AUC."""
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro")
    metrics = {"accuracy": float(acc), "f1_macro": float(f1)}

    if y_scores is not None:
        try:
            roc = roc_auc_score(y_true, y_scores)
        except Exception:
            roc = float("nan")
        metrics["roc_auc"] = float(roc)

    return metrics


def plot_confusion_matrix_and_roc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray | None,
    model_name: str,
    output_dir: str = REPORTS_DIR,
) -> Tuple[str, str | None]:
    """
    Save confusion matrix (always) and ROC-curve (if scores given) plots.
    Returns paths to saved images.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=[0, 1])
    disp.plot(cmap="Blues")
    cm_path = os.path.join(output_dir, f"confusion_matrix_{model_name}.png")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.savefig(cm_path, bbox_inches="tight")
    plt.close()

    roc_path = None
    if y_scores is not None:
        try:
            fpr, tpr, _ = roc_curve(y_true, y_scores)
            plt.figure()
            plt.plot(fpr, tpr, label=f"{model_name} ROC")
            plt.plot([0, 1], [0, 1], "k--", label="Random")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"ROC Curve - {model_name}")
            plt.legend(loc="lower right")
            roc_path = os.path.join(output_dir, f"roc_curve_{model_name}.png")
            plt.savefig(roc_path, bbox_inches="tight")
            plt.close()
        except Exception:
            roc_path = None

    return cm_path, roc_path


def error_analysis(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    text_column: str = "text",
    n_examples: int = 10,
) -> pd.DataFrame:
    """
    Return dataframe with a sample of misclassified examples.
    Columns: original text, true label, predicted label.
    """
    errors_mask = y_true != y_pred
    errors_df = df.loc[errors_mask, [text_column]].copy()
    errors_df["true_label"] = y_true[errors_mask]
    errors_df["pred_label"] = y_pred[errors_mask]

    if len(errors_df) > n_examples:
        errors_df = errors_df.sample(n_examples, random_state=42)
    return errors_df


def evaluate_all_models_and_save_reports(
    output_dir: str = REPORTS_DIR,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate all candidate models on a train/test split, compute metrics,
    plot confusion matrix & ROC, and save a CSV with error analysis
    for the best model.
    Returns dict with metrics per model.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = load_clean_dataset(PROCESSED_DATA_PATH)
    X_text = df["clean_text"].values
    y = df["label"].values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_test, vectorizer = build_tfidf_features(X_train_text, X_test_text)

    models = get_models()

    all_metrics: Dict[str, Dict[str, float]] = {}

    best_name = None
    best_f1 = -1.0
    best_y_pred = None
    best_y_scores = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # probabilities or decision function
        y_scores = None
        try:
            if hasattr(model, "predict_proba"):
                y_scores = model.predict_proba(X_test)[:, 1]
            else:
                y_scores = model.decision_function(X_test)
        except Exception:
            y_scores = None

        metrics = compute_basic_metrics(y_test, y_pred, y_scores)
        all_metrics[name] = metrics

        # Confusion matrix & ROC plots
        plot_confusion_matrix_and_roc(y_test, y_pred, y_scores, model_name=name, output_dir=output_dir)

        # Track best model by F1-macro
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = name
            best_y_pred = y_pred
            best_y_scores = y_scores

    # Error analysis for best model
    if best_name is not None and best_y_pred is not None:
        # Build a test dataframe aligned with y_test / y_pred
        test_df = pd.DataFrame(
            {
                "text": X_test_text,
                "label": y_test,
            }
        )
        errors_df = error_analysis(test_df, y_test, best_y_pred, text_column="text")
        errors_path = os.path.join(output_dir, f"errors_{best_name}.csv")
        errors_df.to_csv(errors_path, index=False)

    # Save summary metrics
    metrics_df = pd.DataFrame(all_metrics).T
    metrics_path = os.path.join(output_dir, "metrics_summary.csv")
    metrics_df.to_csv(metrics_path)

    # Also generate basic corpus visualizations
    barplot_path = plot_top_words_barplot(output_dir=output_dir)
    wc_path = generate_wordcloud(output_dir=output_dir)
    print(f"[INFO] Saved top-words barplot to: {barplot_path}")
    print(f"[INFO] Saved wordcloud to: {wc_path}")

    return all_metrics


