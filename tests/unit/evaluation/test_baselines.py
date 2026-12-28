"""Unit tests for fold-scoped classical baselines and FP/FN error analysis (FEAT-005 S5)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.evaluation.baselines import (
    DEFAULT_STRUCTURAL_FEATURES,
    BaselinePrediction,
    evaluate_classical_baselines,
)
from src.evaluation.error_analysis import assign_token_bucket, build_error_analysis_report


def _build_synthetic_corpus() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build a synthetic corpus where eval features shift sharply in scale."""
    rng = np.random.default_rng(123)
    n_train = 30
    n_eval = 12

    train_texts = [
        f"Art. {i} Dispoe sobre credito extraordinario e veto orcamentario."
        if i % 3 == 0
        else f"Art. {i} Altera programa regular administrativo sem restricao."
        for i in range(n_train)
    ]
    eval_texts = [
        f"Art. {i} Texto com token unicorno_exclusivo_eval e credito extraordinario."
        if i % 2 == 0
        else f"Art. {i} Texto administrativo unicorno_exclusivo_eval regular."
        for i in range(n_eval)
    ]

    train_targets = [1 if i % 3 == 0 else 0 for i in range(n_train)]
    eval_targets = [1 if i % 2 == 0 else 0 for i in range(n_eval)]

    train_feats = {
        "char_count": rng.integers(10, 50, size=n_train).astype(float),
        "word_count": rng.integers(10, 40, size=n_train).astype(float),
        "n_artigos": rng.integers(1, 10, size=n_train).astype(float),
        "n_paragrafos": rng.integers(1, 12, size=n_train).astype(float),
        "has_plv": rng.integers(0, 2, size=n_train).astype(float),
        "n_pareceres": rng.integers(1, 8, size=n_train).astype(float),
        "page_count": rng.integers(1, 15, size=n_train).astype(float),
    }
    eval_feats = {
        "char_count": rng.integers(10_000, 50_000, size=n_eval).astype(float),
        "word_count": rng.integers(10_000, 40_000, size=n_eval).astype(float),
        "n_artigos": rng.integers(10_000, 20_000, size=n_eval).astype(float),
        "n_paragrafos": rng.integers(10_000, 25_000, size=n_eval).astype(float),
        "has_plv": np.ones(n_eval, dtype=float),
        "n_pareceres": rng.integers(10_000, 15_000, size=n_eval).astype(float),
        "page_count": rng.integers(10_000, 30_000, size=n_eval).astype(float),
    }
    eval_feats["char_count"][0] = np.nan

    df_train = pd.DataFrame(
        {
            "id": [f"mp-{i}" for i in range(n_train)],
            "texto_original": train_texts,
            "teve_veto": train_targets,
            **train_feats,
        }
    )
    df_eval = pd.DataFrame(
        {
            "id": [f"mp-{n_train + i}" for i in range(n_eval)],
            "texto_original": eval_texts,
            "teve_veto": eval_targets,
            **eval_feats,
        }
    )
    df = pd.concat([df_train, df_eval], ignore_index=True)
    train_idx = np.arange(0, n_train)
    eval_idx = np.arange(n_train, n_train + n_eval)
    return df, train_idx, eval_idx


def test_evaluate_classical_baselines_fold_scoped_no_scale_leakage() -> None:
    """TC14 (I3): Baselines fit strictly on train indices with zero vocabulary or scale leakage."""
    df, train_idx, eval_idx = _build_synthetic_corpus()

    results = evaluate_classical_baselines(
        df=df,
        train_idx=train_idx,
        eval_idx=eval_idx,
        target="teve_veto",
        feature_cols=DEFAULT_STRUCTURAL_FEATURES,
        seed=42,
    )

    assert set(results.keys()) == {"dummy", "tfidf_lr", "random_forest"}
    for name, pred in results.items():
        assert isinstance(pred, BaselinePrediction)
        assert pred.name == name
        assert pred.score_positive.shape == (len(eval_idx),)
        assert np.all(np.isfinite(pred.score_positive))
        assert np.all((pred.score_positive >= 0.0) & (pred.score_positive <= 1.0))

    tfidf_vocab = results["tfidf_lr"].pipeline.named_steps["tfidf"].vocabulary_
    assert "unicorno_exclusivo_eval" not in tfidf_vocab

    rf_pipeline = results["random_forest"].pipeline
    scaler_mean = rf_pipeline.named_steps["scaler"].mean_
    imputer_stats = rf_pipeline.named_steps["imputer"].statistics_
    assert np.all(scaler_mean < 100.0)
    assert np.all(imputer_stats < 100.0)

    results_repeat = evaluate_classical_baselines(
        df=df,
        train_idx=train_idx,
        eval_idx=eval_idx,
        target="teve_veto",
        feature_cols=DEFAULT_STRUCTURAL_FEATURES,
        seed=42,
    )
    for name in results:
        np.testing.assert_allclose(
            results[name].score_positive, results_repeat[name].score_positive
        )

    with pytest.raises(ValueError, match="overlap"):
        evaluate_classical_baselines(
            df=df,
            train_idx=np.array([0, 1, 2, 30]),
            eval_idx=eval_idx,
            target="teve_veto",
            feature_cols=DEFAULT_STRUCTURAL_FEATURES,
            seed=42,
        )

    with pytest.raises(ValueError, match="Missing required columns"):
        evaluate_classical_baselines(
            df=df,
            train_idx=train_idx,
            eval_idx=eval_idx,
            target="teve_veto",
            feature_cols=("nonexistent_feature",),
            seed=42,
        )


def test_build_error_analysis_report_slices_tp_fp_fn_tn() -> None:
    """TC15 (FR05): Error analysis slices TP/FP/FN/TN by year, source_tier, token bucket, and truncation."""
    assert assign_token_bucket(512) == "<=512"
    assert assign_token_bucket(513) == "513-2048"
    assert assign_token_bucket(2048) == "513-2048"
    assert assign_token_bucket(2049) == ">2048"

    df_eval = pd.DataFrame(
        {
            "ano": [2024, 2024, 2024, 2024, 2025, 2025, 2025, 2025],
            "source_tier": [
                "camara_plv",
                "camara_plv",
                "camara_rdf",
                "senado_autografo",
                "camara_plv",
                "camara_rdf",
                "camara_rdf",
                "senado_autografo",
            ],
        }
    )
    token_counts = np.array([200, 400, 900, 1500, 2500, 3000, 512, 513], dtype=np.int64)
    truncated_flags = np.array([False, False, True, True, True, True, False, True], dtype=bool)
    y_true = np.array([1, 0, 1, 0, 1, 1, 0, 0], dtype=np.int64)
    y_prob = np.array([0.9, 0.8, 0.2, 0.1, 0.7, 0.3, 0.4, 0.6], dtype=np.float64)

    report = build_error_analysis_report(
        df_eval=df_eval,
        y_true=y_true,
        score_positive=y_prob,
        threshold=0.5,
        token_counts=token_counts,
        truncated_flags=truncated_flags,
    )

    assert set(report.keys()) == {
        "threshold",
        "overall",
        "by_year",
        "by_source_tier",
        "by_token_bucket",
        "by_truncated",
    }
    assert report["threshold"] == 0.5
    assert report["overall"]["n"] == 8
    assert report["overall"]["tp"] == 2
    assert report["overall"]["fp"] == 2
    assert report["overall"]["fn"] == 2
    assert report["overall"]["tn"] == 2
    assert report["overall"]["fp_rate"] == pytest.approx(0.5)
    assert report["overall"]["fn_rate"] == pytest.approx(0.5)

    assert report["by_year"]["2024"] == {
        **report["by_year"]["2024"],
        "n": 4,
        "tp": 1,
        "fp": 1,
        "fn": 1,
        "tn": 1,
    }
    assert report["by_source_tier"]["camara_plv"]["tp"] == 2
    assert report["by_source_tier"]["camara_plv"]["fp"] == 1
    assert report["by_source_tier"]["camara_rdf"]["fn"] == 2
    assert report["by_source_tier"]["camara_rdf"]["tn"] == 1
    assert report["by_source_tier"]["senado_autografo"]["fp"] == 1
    assert report["by_source_tier"]["senado_autografo"]["tn"] == 1

    assert report["by_token_bucket"]["<=512"]["n"] == 3
    assert report["by_token_bucket"]["513-2048"]["n"] == 3
    assert report["by_token_bucket"][">2048"]["n"] == 2

    assert report["by_truncated"]["false"]["n"] == 3
    assert report["by_truncated"]["true"]["n"] == 5

    for dim in ("by_year", "by_source_tier", "by_token_bucket", "by_truncated"):
        assert sum(entry["n"] for entry in report[dim].values()) == len(df_eval)

    serialized = json.dumps(report)
    assert isinstance(serialized, str)

    with pytest.raises(ValueError, match="length"):
        build_error_analysis_report(
            df_eval=df_eval,
            y_true=y_true[:-1],
            score_positive=y_prob,
            threshold=0.5,
        )


def test_error_analysis_fallbacks_and_validation_errors() -> None:
    """Cover fallback column resolution, automatic token/truncation derivation, and length guards."""
    df_year_and_tokens = pd.DataFrame(
        {
            "year": [2024.0, 2025.0, 2025.0],
            "n_tokens": [100, 600, 2100],
        }
    )
    y_true = np.array([1, 0, 1], dtype=np.int64)
    y_prob = np.array([0.9, 0.2, 0.8], dtype=np.float64)

    report_year = build_error_analysis_report(
        df_eval=df_year_and_tokens,
        y_true=y_true,
        score_positive=y_prob,
        threshold=0.5,
    )
    assert set(report_year["by_year"].keys()) == {"2024", "2025"}
    assert set(report_year["by_source_tier"].keys()) == {"unknown"}
    assert report_year["by_truncated"]["false"]["n"] == 1
    assert report_year["by_truncated"]["true"]["n"] == 2

    df_text_and_trunc = pd.DataFrame(
        {
            "ano": [2024, 2024],
            "texto_original": ["Art. 1o Texto curto", "Art. 2o Outro texto"],
            "truncated": [False, True],
        }
    )
    report_text = build_error_analysis_report(
        df_eval=df_text_and_trunc,
        y_true=np.array([0, 1], dtype=np.int64),
        score_positive=np.array([0.1, 0.9], dtype=np.float64),
    )
    assert report_text["by_token_bucket"]["<=512"]["n"] == 2
    assert report_text["by_truncated"]["false"]["n"] == 1
    assert report_text["by_truncated"]["true"]["n"] == 1

    df_empty_cols = pd.DataFrame({"ano": [2024, 2024]})
    report_zero = build_error_analysis_report(
        df_eval=df_empty_cols,
        y_true=np.array([0, 1], dtype=np.int64),
        score_positive=np.array([0.1, 0.9], dtype=np.float64),
    )
    assert report_zero["by_token_bucket"]["<=512"]["n"] == 2

    with pytest.raises(ValueError, match="token_counts length"):
        build_error_analysis_report(
            df_eval=df_empty_cols,
            y_true=np.array([0, 1], dtype=np.int64),
            score_positive=np.array([0.1, 0.9], dtype=np.float64),
            token_counts=[10],
        )

    with pytest.raises(ValueError, match="truncated_flags length"):
        build_error_analysis_report(
            df_eval=df_empty_cols,
            y_true=np.array([0, 1], dtype=np.int64),
            score_positive=np.array([0.1, 0.9], dtype=np.float64),
            truncated_flags=[True],
        )


def test_evaluate_classical_baselines_edge_cases() -> None:
    """Cover empty index guard and single-class training fold zero-score guard."""
    df, train_idx, eval_idx = _build_synthetic_corpus()

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_classical_baselines(df=df, train_idx=[], eval_idx=eval_idx)

    with pytest.raises(ValueError, match="non-empty"):
        evaluate_classical_baselines(df=df, train_idx=train_idx, eval_idx=[])

    df_single = df.copy()
    df_single.loc[train_idx, "teve_veto"] = 0
    from sklearn.dummy import DummyClassifier
    from sklearn.pipeline import Pipeline

    from src.evaluation.baselines import predict_positive_scores

    dummy_pipe = Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])
    dummy_pipe.fit(
        df_single.iloc[train_idx]["texto_original"], df_single.iloc[train_idx]["teve_veto"]
    )
    scores = predict_positive_scores(dummy_pipe, df_single.iloc[eval_idx]["texto_original"])
    np.testing.assert_allclose(scores, np.zeros(len(eval_idx)))
