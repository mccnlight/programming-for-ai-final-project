from __future__ import annotations

import os
import pickle
from typing import Dict, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from config import BEST_MODEL_PATH, BEST_VECTORIZER_PATH, MODEL_DIR
from features import build_tfidf_features, load_clean_dataset


def get_models() -> Dict[str, object]:
    """Return a dictionary of candidate models."""
    models = {
        "logreg": LogisticRegression(
            max_iter=1000,
            n_jobs=-1,
            class_weight="balanced",
        ),
        "svm": LinearSVC(
            class_weight="balanced",
        ),
        "nb": MultinomialNB(),
    }
    return models


def evaluate_models_kfold(X, y, n_splits: int = 5) -> Dict[str, Dict[str, float]]:
    """
    Perform K-Fold evaluation for each model and return average metrics.
    Metrics: accuracy, f1_macro.
    (ROC-AUC потребует вероятности, поэтому добавим позже на этапе evaluation.)
    """
    models = get_models()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    metrics: Dict[str, Dict[str, float]] = {}

    for name, model in models.items():
        acc_scores = []
        f1_scores = []

        for train_index, val_index in kf.split(X):
            X_train, X_val = X[train_index], X[val_index]
            y_train, y_val = y[train_index], y[val_index]

            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            acc_scores.append(accuracy_score(y_val, y_pred))
            f1_scores.append(f1_score(y_val, y_pred, average="macro"))

        metrics[name] = {
            "accuracy_mean": float(np.mean(acc_scores)),
            "f1_macro_mean": float(np.mean(f1_scores)),
        }

    return metrics


def train_best_model_test_split() -> Tuple[object, object, Dict[str, float]]:
    """
    Train models with a train/test split, choose the best by F1-macro,
    and save the best model and TF-IDF vectorizer.
    Returns (best_model, vectorizer, test_metrics_dict).
    """
    df = load_clean_dataset()
    X_text = df["clean_text"].values
    y = df["label"].values

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_test, vectorizer = build_tfidf_features(X_train_text, X_test_text)

    models = get_models()
    best_name = None
    best_model = None
    best_f1 = -1.0
    best_metrics = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")

        # For ROC-AUC, we need probabilities or decision function
        try:
            if hasattr(model, "predict_proba"):
                y_scores = model.predict_proba(X_test)[:, 1]
            else:
                y_scores = model.decision_function(X_test)
            roc = roc_auc_score(y_test, y_scores)
        except Exception:
            roc = float("nan")

        metrics = {"accuracy": float(acc), "f1_macro": float(f1), "roc_auc": float(roc)}

        # Choose the best model by F1-macro
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_model = model
            best_metrics = metrics

    # Save best model and vectorizer
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(BEST_MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)
    with open(BEST_VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"[INFO] Best model: {best_name} (F1-macro={best_f1:.4f})")
    print(f"[INFO] Saved best model to: {BEST_MODEL_PATH}")
    print(f"[INFO] Saved TF-IDF vectorizer to: {BEST_VECTORIZER_PATH}")

    return best_model, vectorizer, best_metrics


def load_best_model_and_vectorizer() -> Tuple[object, object]:
    """Load the best saved model and its TF-IDF vectorizer."""
    if not os.path.exists(BEST_MODEL_PATH) or not os.path.exists(
        BEST_VECTORIZER_PATH
    ):
        raise FileNotFoundError(
            "Best model or vectorizer not found. "
            "Please train models first (menu option 2)."
        )

    with open(BEST_MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(BEST_VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


