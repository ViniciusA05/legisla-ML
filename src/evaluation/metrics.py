"""Statistical evaluation metrics, stratified bootstrap CIs, threshold tuner, and McNemar test."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class BootstrapCI:
    """Point estimate and percentile confidence interval from stratified bootstrap."""

    point: float
    ci_low: float
    ci_high: float


def _fast_macro_f1(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> float:
    """Compute binary Macro-F1 via vectorized confusion counts for fast bootstrap loops."""
    y_pred = y_prob >= threshold
    pos_mask = y_true == 1
    neg_mask = ~pos_mask

    tp1 = int(np.sum(pos_mask & y_pred))
    fp1 = int(np.sum(neg_mask & y_pred))
    fn1 = int(np.sum(pos_mask & ~y_pred))
    tp0 = int(np.sum(neg_mask & ~y_pred))

    denom1 = 2 * tp1 + fp1 + fn1
    denom0 = 2 * tp0 + fn1 + fp1
    f1_1 = (2.0 * tp1) / denom1 if denom1 > 0 else 0.0
    f1_0 = (2.0 * tp0) / denom0 if denom0 > 0 else 0.0
    return 0.5 * (f1_0 + f1_1)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics at a fixed decision threshold."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    y_pred = (prob_arr >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_arr)) > 1
    pr_auc = float(average_precision_score(y_arr, prob_arr)) if has_both_classes else 0.0

    return {
        "f1_macro": float(f1_score(y_arr, y_pred, average="macro", zero_division=0)),
        "recall_pos": float(recall_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "precision_pos": float(precision_score(y_arr, y_pred, pos_label=1, zero_division=0)),
        "pr_auc": pr_auc,
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, y_pred)),
        "accuracy": float(accuracy_score(y_arr, y_pred)),
    }


def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select the binary threshold maximizing Macro-F1 on pre-holdout validation scores."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    thresholds = (
        np.round(np.linspace(0.05, 0.95, 91), 2)
        if grid is None
        else np.asarray(grid, dtype=np.float64)
    )

    best_tau = 0.5
    best_score = -1.0
    for tau_val in thresholds:
        tau = float(tau_val)
        score = _fast_macro_f1(y_arr, prob_arr, tau)
        if score > best_score or (
            math.isclose(score, best_score, abs_tol=1e-12)
            and abs(tau - 0.5) < abs(best_tau - 0.5)
        ):
            best_score = score
            best_tau = tau
    return best_tau, float(best_score)


def _draw_stratified_sample(
    rng: np.random.Generator,
    neg_idx: np.ndarray,
    pos_idx: np.ndarray,
) -> np.ndarray:
    sampled_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True) if len(neg_idx) else neg_idx
    sampled_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True) if len(pos_idx) else pos_idx
    return np.concatenate([sampled_neg, sampled_pos])


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute a deterministic stratified bootstrap confidence interval."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    prob_arr = np.asarray(y_prob, dtype=np.float64)
    fn = metric_fn or (lambda yt, yp: _fast_macro_f1(yt, yp, threshold))

    point = float(fn(y_arr, prob_arr))
    neg_idx = np.flatnonzero(y_arr == 0)
    pos_idx = np.flatnonzero(y_arr == 1)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = _draw_stratified_sample(rng, neg_idx, pos_idx)
        boot_vals[b] = float(fn(y_arr[idx], prob_arr[idx]))

    return BootstrapCI(
        point=point,
        ci_low=float(np.quantile(boot_vals, alpha / 2.0)),
        ci_high=float(np.quantile(boot_vals, 1.0 - alpha / 2.0)),
    )


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute paired stratified bootstrap CI for metric(A) - metric(B)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(y_prob_a, dtype=np.float64)
    pb = np.asarray(y_prob_b, dtype=np.float64)
    if y_arr.shape != pa.shape or y_arr.shape != pb.shape:
        raise ValueError("y_true, y_prob_a, and y_prob_b must share identical shapes.")

    fn_a = metric_fn or (lambda yt, yp: _fast_macro_f1(yt, yp, threshold_a))
    fn_b = metric_fn or (lambda yt, yp: _fast_macro_f1(yt, yp, threshold_b))

    point = float(fn_a(y_arr, pa) - fn_b(y_arr, pb))
    neg_idx = np.flatnonzero(y_arr == 0)
    pos_idx = np.flatnonzero(y_arr == 1)

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = _draw_stratified_sample(rng, neg_idx, pos_idx)
        deltas[b] = float(fn_a(y_arr[idx], pa[idx]) - fn_b(y_arr[idx], pb[idx]))

    return BootstrapCI(
        point=point,
        ci_low=float(np.quantile(deltas, alpha / 2.0)),
        ci_high=float(np.quantile(deltas, 1.0 - alpha / 2.0)),
    )


def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict[str, float | int | str]:
    """Run exact binomial (<25) or Edwards continuity-corrected chi2 (>=25) McNemar test."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(y_pred_a, dtype=np.int64)
    pb = np.asarray(y_pred_b, dtype=np.int64)

    a_correct = pa == y_arr
    b_correct = pb == y_arr
    n01 = int(np.sum(a_correct & ~b_correct))
    n10 = int(np.sum(~a_correct & b_correct))
    total_discordant = n01 + n10

    if total_discordant == 0:
        return {
            "n01": 0,
            "n10": 0,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "exact_binomial",
        }

    if total_discordant < 25:
        k = min(n01, n10)
        tail = sum(math.comb(total_discordant, i) for i in range(k + 1)) * (0.5**total_discordant)
        p_value = min(1.0, 2.0 * tail)
        return {
            "n01": n01,
            "n10": n10,
            "statistic": float(k),
            "p_value": float(p_value),
            "method": "exact_binomial",
        }

    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / float(total_discordant)
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n01": n01,
        "n10": n10,
        "statistic": float(chi2),
        "p_value": float(p_value),
        "method": "chi2_continuity",
    }
