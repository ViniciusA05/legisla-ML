"""Statistical evaluation metrics, stratified bootstrap CIs, threshold tuner, and McNemar test."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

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


def compute_binary_confusion_and_macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int | float]:
    """Compute binary confusion counts and derived classification metrics."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(y_pred, dtype=np.int64)
    pos_mask = y_arr == 1
    neg_mask = ~pos_mask
    pred_pos = p_arr == 1

    tp = int(np.sum(pos_mask & pred_pos))
    fp = int(np.sum(neg_mask & pred_pos))
    fn = int(np.sum(pos_mask & ~pred_pos))
    tn = int(np.sum(neg_mask & ~pred_pos))

    denom1 = 2 * tp + fp + fn
    denom0 = 2 * tn + fn + fp
    f1_1 = (2.0 * tp) / denom1 if denom1 > 0 else 0.0
    f1_0 = (2.0 * tn) / denom0 if denom0 > 0 else 0.0
    recall_pos = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    recall_neg = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision_pos = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "f1_macro": float(0.5 * (f1_0 + f1_1)),
        "recall_pos": recall_pos,
        "precision_pos": precision_pos,
        "balanced_accuracy": float(0.5 * (recall_pos + recall_neg)),
    }


def _fast_macro_f1(y_true: np.ndarray, score_positive: np.ndarray, threshold: float) -> float:
    """Compute binary Macro-F1 via vectorized confusion counts for fast bootstrap loops."""
    y_pred = (score_positive >= threshold).astype(np.int64)
    return float(compute_binary_confusion_and_macro_f1(y_true, y_pred)["f1_macro"])


def _vectorized_confusion_metrics(
    y_boot: np.ndarray,
    pred_boot: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute binary metrics across (B, N) bootstrap matrices in a single vectorized pass."""
    pos_mask = y_boot == 1
    neg_mask = ~pos_mask
    pred_pos = pred_boot == 1

    tp = np.sum(pos_mask & pred_pos, axis=1).astype(np.float64)
    fp = np.sum(neg_mask & pred_pos, axis=1).astype(np.float64)
    fn = np.sum(pos_mask & ~pred_pos, axis=1).astype(np.float64)
    tn = np.sum(neg_mask & ~pred_pos, axis=1).astype(np.float64)

    denom1 = 2.0 * tp + fp + fn
    denom0 = 2.0 * tn + fn + fp
    f1_1 = np.divide(2.0 * tp, denom1, out=np.zeros_like(tp), where=denom1 > 0.0)
    f1_0 = np.divide(2.0 * tn, denom0, out=np.zeros_like(tn), where=denom0 > 0.0)
    recall_pos = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0.0)
    recall_neg = np.divide(tn, tn + fp, out=np.zeros_like(tn), where=(tn + fp) > 0.0)
    precision_pos = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0.0)

    return {
        "f1_macro": 0.5 * (f1_0 + f1_1),
        "recall_pos": recall_pos,
        "precision_pos": precision_pos,
        "balanced_accuracy": 0.5 * (recall_pos + recall_neg),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    score_positive: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute classification metrics at a fixed decision threshold."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(score_positive, dtype=np.float64)
    y_pred = (score_arr >= threshold).astype(np.int64)

    has_both_classes = len(np.unique(y_arr)) > 1
    pr_auc = float(average_precision_score(y_arr, score_arr)) if has_both_classes else 0.0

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
    score_positive: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Select the binary threshold maximizing Macro-F1 on pre-holdout validation scores."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(score_positive, dtype=np.float64)
    thresholds = (
        np.round(np.linspace(0.05, 0.95, 91), 2)
        if grid is None
        else np.asarray(grid, dtype=np.float64)
    )

    best_tau = 0.5
    best_score = -1.0
    for tau_val in thresholds:
        tau = float(tau_val)
        score = _fast_macro_f1(y_arr, score_arr, tau)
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


def _draw_stratified_matrix(
    rng: np.random.Generator,
    neg_idx: np.ndarray,
    pos_idx: np.ndarray,
    n_bootstrap: int,
) -> np.ndarray:
    parts: list[np.ndarray] = []
    if len(neg_idx):
        parts.append(rng.choice(neg_idx, size=(n_bootstrap, len(neg_idx)), replace=True))
    if len(pos_idx):
        parts.append(rng.choice(pos_idx, size=(n_bootstrap, len(pos_idx)), replace=True))
    if not parts:
        return np.empty((n_bootstrap, 0), dtype=np.int64)
    return np.concatenate(parts, axis=1)


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    score_positive: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute a deterministic stratified bootstrap confidence interval."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(score_positive, dtype=np.float64)
    fn = metric_fn or (lambda yt, ys: _fast_macro_f1(yt, ys, threshold))

    point = float(fn(y_arr, score_arr))
    neg_idx = np.flatnonzero(y_arr == 0)
    pos_idx = np.flatnonzero(y_arr == 1)

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = _draw_stratified_sample(rng, neg_idx, pos_idx)
        boot_vals[b] = float(fn(y_arr[idx], score_arr[idx]))

    return BootstrapCI(
        point=point,
        ci_low=float(np.quantile(boot_vals, alpha / 2.0)),
        ci_high=float(np.quantile(boot_vals, 1.0 - alpha / 2.0)),
    )


def compute_fast_bootstrap_summary(
    y_true: np.ndarray,
    score_positive: np.ndarray,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Compute vectorized stratified bootstrap CIs for thresholded metrics and PR-AUC."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    score_arr = np.asarray(score_positive, dtype=np.float64)
    y_pred = (score_arr >= threshold).astype(np.int64)

    point_metrics = compute_classification_metrics(y_arr, score_arr, threshold=threshold)
    neg_idx = np.flatnonzero(y_arr == 0)
    pos_idx = np.flatnonzero(y_arr == 1)

    rng = np.random.default_rng(seed)
    boot_idx = _draw_stratified_matrix(rng, neg_idx, pos_idx, n_bootstrap)
    y_boot = y_arr[boot_idx]
    pred_boot = y_pred[boot_idx]

    vec_metrics = _vectorized_confusion_metrics(y_boot, pred_boot)
    summary: dict[str, dict[str, float]] = {}
    for key in ("f1_macro", "recall_pos", "precision_pos", "balanced_accuracy"):
        vals = vec_metrics[key]
        summary[key] = asdict(
            BootstrapCI(
                point=float(point_metrics[key]),
                ci_low=float(np.quantile(vals, alpha / 2.0)),
                ci_high=float(np.quantile(vals, 1.0 - alpha / 2.0)),
            )
        )

    has_both_classes = len(pos_idx) > 0 and len(neg_idx) > 0
    if has_both_classes:
        score_boot = score_arr[boot_idx]
        pr_auc_vals = np.array(
            [
                float(average_precision_score(y_boot[b], score_boot[b]))
                for b in range(n_bootstrap)
            ],
            dtype=np.float64,
        )
    else:
        pr_auc_vals = np.zeros(n_bootstrap, dtype=np.float64)
    summary["pr_auc"] = asdict(
        BootstrapCI(
            point=float(point_metrics["pr_auc"]),
            ci_low=float(np.quantile(pr_auc_vals, alpha / 2.0)),
            ci_high=float(np.quantile(pr_auc_vals, 1.0 - alpha / 2.0)),
        )
    )
    return summary


def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute paired stratified bootstrap CI for metric(A) - metric(B)."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)
    sb = np.asarray(scores_b, dtype=np.float64)
    if y_arr.shape != sa.shape or y_arr.shape != sb.shape:
        raise ValueError("y_true, scores_a, and scores_b must share identical shapes.")

    fn_a = metric_fn or (lambda yt, ys: _fast_macro_f1(yt, ys, threshold_a))
    fn_b = metric_fn or (lambda yt, ys: _fast_macro_f1(yt, ys, threshold_b))

    point = float(fn_a(y_arr, sa) - fn_b(y_arr, sb))
    neg_idx = np.flatnonzero(y_arr == 0)
    pos_idx = np.flatnonzero(y_arr == 1)

    rng = np.random.default_rng(seed)
    if metric_fn is None:
        boot_idx = _draw_stratified_matrix(rng, neg_idx, pos_idx, n_bootstrap)
        y_boot = y_arr[boot_idx]
        pred_a = (sa >= threshold_a).astype(np.int64)[boot_idx]
        pred_b = (sb >= threshold_b).astype(np.int64)[boot_idx]
        f1_a = _vectorized_confusion_metrics(y_boot, pred_a)["f1_macro"]
        f1_b = _vectorized_confusion_metrics(y_boot, pred_b)["f1_macro"]
        deltas = f1_a - f1_b
    else:
        deltas = np.empty(n_bootstrap, dtype=np.float64)
        for b in range(n_bootstrap):
            idx = _draw_stratified_sample(rng, neg_idx, pos_idx)
            deltas[b] = float(fn_a(y_arr[idx], sa[idx]) - fn_b(y_arr[idx], sb[idx]))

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
