"""Fold-scoped classical baselines without global scale or vocabulary leakage (FEAT-005 S5)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_STRUCTURAL_FEATURES: tuple[str, ...] = (
    "char_count",
    "word_count",
    "n_artigos",
    "n_paragrafos",
    "has_plv",
    "n_pareceres",
    "page_count",
)


@dataclass(frozen=True)
class BaselinePrediction:
    """Predictions and fitted fold-scoped pipeline for one classical baseline."""

    name: str
    score_positive: np.ndarray
    pipeline: Pipeline


def build_classical_baselines(
    seed: int = 42,
    rf_n_estimators: int = 100,
) -> dict[str, Pipeline]:
    """Instantiate unfitted scikit-learn pipelines for classical benchmark baselines."""
    return {
        "dummy": Pipeline(
            [
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "tfidf_lr": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=20000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=rf_n_estimators,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
    }


def predict_positive_scores(pipeline: Pipeline, inputs: Any) -> np.ndarray:
    """Extract positive-class score vector while guarding single-class folds."""
    scores = pipeline.predict_proba(inputs)
    classes = list(pipeline.classes_)
    if 1 in classes:
        return np.asarray(scores[:, classes.index(1)], dtype=np.float64)
    return np.zeros(len(scores), dtype=np.float64)


def predict_baseline_scores(
    name: str,
    pipeline: Pipeline,
    df_eval: pd.DataFrame,
    text_col: str = "texto_original",
    feature_cols: Sequence[str] = DEFAULT_STRUCTURAL_FEATURES,
) -> np.ndarray:
    """Route text vs numeric inputs for a fitted baseline pipeline and return positive-class scores."""
    if name in {"dummy", "tfidf_lr"}:
        inputs: Any = df_eval[text_col].fillna("").astype(str)
    else:
        inputs = df_eval[list(feature_cols)].apply(pd.to_numeric, errors="coerce")
    return predict_positive_scores(pipeline, inputs)


def evaluate_classical_baselines(
    df: pd.DataFrame,
    train_idx: np.ndarray | Sequence[int],
    eval_idx: np.ndarray | Sequence[int],
    target: str = "teve_veto",
    feature_cols: Sequence[str] | None = None,
    text_col: str = "texto_original",
    seed: int = 42,
) -> dict[str, BaselinePrediction]:
    """Fit Dummy, TF-IDF+LR, and Random Forest strictly on train_idx and score eval_idx."""
    train_arr = np.asarray(train_idx, dtype=np.int64)
    eval_arr = np.asarray(eval_idx, dtype=np.int64)
    if train_arr.size == 0 or eval_arr.size == 0:
        raise ValueError("train_idx and eval_idx must both be non-empty.")
    if np.intersect1d(train_arr, eval_arr).size > 0:
        raise ValueError("train_idx and eval_idx must not overlap.")

    cols = tuple(feature_cols) if feature_cols is not None else DEFAULT_STRUCTURAL_FEATURES
    missing = sorted({target, text_col, *cols} - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    train_df = df.iloc[train_arr]
    eval_df = df.iloc[eval_arr]

    y_train = train_df[target].to_numpy(dtype=np.int64)
    pipelines = build_classical_baselines(seed=seed)
    results: dict[str, BaselinePrediction] = {}
    for name, pipeline in pipelines.items():
        x_train: Any = (
            train_df[text_col].fillna("").astype(str)
            if name in {"dummy", "tfidf_lr"}
            else train_df[list(cols)].apply(pd.to_numeric, errors="coerce")
        )
        pipeline.fit(x_train, y_train)
        scores = predict_baseline_scores(
            name=name,
            pipeline=pipeline,
            df_eval=eval_df,
            text_col=text_col,
            feature_cols=cols,
        )
        results[name] = BaselinePrediction(name=name, score_positive=scores, pipeline=pipeline)

    return results
