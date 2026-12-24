"""FP/FN error analysis sliced by year, extraction source, token bucket, and truncation (FEAT-005 S5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_binary_confusion_and_macro_f1


def assign_token_bucket(n_tokens: int) -> str:
    """Map a token count to its diagnostic length bucket."""
    if n_tokens <= 512:
        return "<=512"
    if n_tokens <= 2048:
        return "513-2048"
    return ">2048"


def _compute_slice_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float]:
    """Compute TP/FP/FN/TN counts, error rates, and binary Macro-F1 for a slice."""
    stats = compute_binary_confusion_and_macro_f1(y_true, y_pred)
    tp = int(stats["tp"])
    fp = int(stats["fp"])
    fn = int(stats["fn"])
    tn = int(stats["tn"])
    fp_denom = fp + tn
    fn_denom = fn + tp
    return {
        "n": int(len(y_true)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "fp_rate": float(fp / fp_denom) if fp_denom > 0 else 0.0,
        "fn_rate": float(fn / fn_denom) if fn_denom > 0 else 0.0,
        "f1_macro": float(stats["f1_macro"]),
    }


def _slice_by_labels(
    labels: Sequence[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, dict[str, int | float]]:
    """Aggregate slice metrics grouped deterministically by string label."""
    label_arr = np.asarray(list(labels), dtype=object)
    slices: dict[str, dict[str, int | float]] = {}
    for key in sorted(set(labels)):
        mask = label_arr == key
        slices[key] = _compute_slice_metrics(y_true[mask], y_pred[mask])
    return slices


def _resolve_column_labels(
    df_eval: pd.DataFrame,
    primary_col: str,
    fallback_col: str | None = None,
) -> list[str]:
    """Extract string grouping labels from df_eval with an optional fallback column."""
    if primary_col in df_eval.columns:
        col = primary_col
    elif fallback_col is not None and fallback_col in df_eval.columns:
        col = fallback_col
    else:
        return ["unknown"] * len(df_eval)
    return [
        str(int(val)) if isinstance(val, float) and val.is_integer() else str(val)
        for val in df_eval[col].fillna("unknown").tolist()
    ]


def _resolve_token_counts(
    df_eval: pd.DataFrame,
    token_counts: Sequence[int] | np.ndarray | None,
) -> np.ndarray:
    """Resolve per-sample token counts from explicit input, n_tokens, or text words."""
    if token_counts is not None:
        arr = np.asarray(token_counts, dtype=np.int64)
    elif "n_tokens" in df_eval.columns:
        arr = df_eval["n_tokens"].fillna(0).to_numpy(dtype=np.int64)
    elif "texto_original" in df_eval.columns:
        arr = np.array(
            [len(str(txt).split()) for txt in df_eval["texto_original"].fillna("")],
            dtype=np.int64,
        )
    else:
        arr = np.zeros(len(df_eval), dtype=np.int64)

    if len(arr) != len(df_eval):
        raise ValueError("token_counts length must match df_eval length.")
    return arr


def _resolve_truncated_flags(
    df_eval: pd.DataFrame,
    truncated_flags: Sequence[bool] | np.ndarray | None,
    token_counts: np.ndarray,
) -> np.ndarray:
    """Resolve boolean truncation flags from explicit input, column, or 512-token cap."""
    if truncated_flags is not None:
        arr = np.asarray(truncated_flags, dtype=bool)
    elif "truncated" in df_eval.columns:
        arr = df_eval["truncated"].fillna(False).to_numpy(dtype=bool)
    else:
        arr = token_counts > 512

    if len(arr) != len(df_eval):
        raise ValueError("truncated_flags length must match df_eval length.")
    return arr


def build_error_analysis_report(
    df_eval: pd.DataFrame,
    y_true: np.ndarray | Sequence[int],
    score_positive: np.ndarray | Sequence[float],
    threshold: float = 0.5,
    token_counts: Sequence[int] | np.ndarray | None = None,
    truncated_flags: Sequence[bool] | np.ndarray | None = None,
    year_col: str = "ano",
    source_col: str = "source_tier",
) -> dict[str, Any]:
    """Build a JSON-serializable TP/FP/FN/TN error analysis report across key slices."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(score_positive, dtype=np.float64)
    n_samples = len(df_eval)
    if len(y_arr) != n_samples or len(score_arr) != n_samples:
        raise ValueError("df_eval, y_true, and score_positive must have identical lengths.")

    tokens_arr = _resolve_token_counts(df_eval, token_counts)
    trunc_arr = _resolve_truncated_flags(df_eval, truncated_flags, tokens_arr)
    years = _resolve_column_labels(df_eval, year_col, fallback_col="year")
    sources = _resolve_column_labels(df_eval, source_col)

    y_pred = (score_arr >= float(threshold)).astype(np.int64)
    token_buckets = [assign_token_bucket(int(tok)) for tok in tokens_arr]
    truncated_labels = ["true" if bool(flag) else "false" for flag in trunc_arr]

    return {
        "threshold": float(threshold),
        "overall": _compute_slice_metrics(y_arr, y_pred),
        "by_year": _slice_by_labels(years, y_arr, y_pred),
        "by_source_tier": _slice_by_labels(sources, y_arr, y_pred),
        "by_token_bucket": _slice_by_labels(token_buckets, y_arr, y_pred),
        "by_truncated": _slice_by_labels(truncated_labels, y_arr, y_pred),
    }
