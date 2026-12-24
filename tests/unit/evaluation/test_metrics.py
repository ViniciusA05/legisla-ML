"""Unit tests for statistical evaluation metrics, bootstrap CIs, and McNemar test (FEAT-005 S4)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    BootstrapCI,
    compute_classification_metrics,
    compute_fast_bootstrap_summary,
    mcnemar_test,
    paired_bootstrap_delta_ci,
    stratified_bootstrap_ci,
    tune_threshold,
)


def test_stratified_bootstrap_ci_deterministic_and_classification_metrics() -> None:
    """TC11 (I6): Stratified bootstrap is deterministic and classification metrics stay valid."""
    y_true = np.array([0] * 40 + [1] * 10, dtype=np.int64)
    scores = np.array([0.15] * 35 + [0.65] * 5 + [0.30] * 2 + [0.85] * 8, dtype=np.float64)

    metrics = compute_classification_metrics(y_true, scores, threshold=0.5)
    assert set(metrics.keys()) == {
        "f1_macro",
        "recall_pos",
        "precision_pos",
        "pr_auc",
        "balanced_accuracy",
        "accuracy",
    }
    for val in metrics.values():
        assert 0.0 <= val <= 1.0

    ci_run1 = stratified_bootstrap_ci(
        y_true, scores, threshold=0.5, n_bootstrap=2000, seed=42
    )
    ci_run2 = stratified_bootstrap_ci(
        y_true, scores, threshold=0.5, n_bootstrap=2000, seed=42
    )
    assert isinstance(ci_run1, BootstrapCI)
    assert ci_run1 == ci_run2
    assert 0.0 <= ci_run1.ci_low <= ci_run1.point <= ci_run1.ci_high <= 1.0
    assert ci_run1.point == pytest.approx(metrics["f1_macro"], abs=1e-12)

    fast1 = compute_fast_bootstrap_summary(y_true, scores, threshold=0.5, n_bootstrap=500, seed=42)
    fast2 = compute_fast_bootstrap_summary(y_true, scores, threshold=0.5, n_bootstrap=500, seed=42)
    assert fast1 == fast2
    assert set(fast1.keys()) == {
        "f1_macro",
        "recall_pos",
        "precision_pos",
        "balanced_accuracy",
        "pr_auc",
    }
    for entry in fast1.values():
        assert 0.0 <= entry["ci_low"] <= entry["point"] <= entry["ci_high"] <= 1.0


def test_paired_bootstrap_delta_ci_separation_and_identical_zero() -> None:
    """TC12 (I6): Detect true separation (ci_low > 0) and exact zero for identical scores."""
    y_true = np.array([0] * 30 + [1] * 15, dtype=np.int64)
    scores_strong = np.array([0.1] * 29 + [0.7] + [0.2] + [0.9] * 14, dtype=np.float64)
    scores_weak = np.array([0.4] * 20 + [0.6] * 10 + [0.4] * 10 + [0.6] * 5, dtype=np.float64)

    delta = paired_bootstrap_delta_ci(
        y_true, scores_strong, scores_weak, n_bootstrap=2000, seed=42
    )
    assert delta.ci_low > 0.0
    assert delta.ci_low <= delta.point <= delta.ci_high

    zero_delta = paired_bootstrap_delta_ci(
        y_true, scores_strong, scores_strong, n_bootstrap=2000, seed=42
    )
    assert zero_delta.point == 0.0
    assert zero_delta.ci_low == 0.0
    assert zero_delta.ci_high == 0.0


def test_mcnemar_test_and_pre_holdout_threshold_tuner() -> None:
    """TC13 (I6): Exact binomial (<25) and continuity-corrected chi2 (>=25) plus threshold tuning."""
    y_true = np.array([1] * 20, dtype=np.int64)
    pred_a = np.array([1] * 8 + [0] + [1] * 11, dtype=np.int64)
    pred_b = np.array([0] * 8 + [1] + [1] * 11, dtype=np.int64)

    res_exact = mcnemar_test(y_true, pred_a, pred_b)
    assert res_exact["n01"] == 8
    assert res_exact["n10"] == 1
    assert res_exact["method"] == "exact_binomial"
    assert res_exact["p_value"] == pytest.approx(20 / 512, abs=1e-9)
    assert res_exact["p_value"] < 0.05

    y_large = np.array([1] * 30, dtype=np.int64)
    pred_a_large = np.array([1] * 20 + [0] * 5 + [1] * 5, dtype=np.int64)
    pred_b_large = np.array([0] * 20 + [1] * 5 + [1] * 5, dtype=np.int64)
    res_chi2 = mcnemar_test(y_large, pred_a_large, pred_b_large)
    assert res_chi2["n01"] == 20
    assert res_chi2["n10"] == 5
    assert res_chi2["method"] == "chi2_continuity"
    assert res_chi2["p_value"] < 0.05

    res_tied = mcnemar_test(y_true, pred_a, pred_a)
    assert res_tied["p_value"] == 1.0

    y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    val_scores = np.array([0.10, 0.20, 0.55, 0.60, 0.65, 0.75, 0.85, 0.90], dtype=np.float64)
    best_tau, best_f1 = tune_threshold(y_val, val_scores)
    assert 0.66 <= best_tau <= 0.75
    assert best_f1 == pytest.approx(1.0, abs=1e-12)
