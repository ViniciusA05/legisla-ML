"""Offline unit tests for logit-margin aggregation and hierarchical runner seam."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.chunking import ChunkConfig
from src.hierarchical import (
    HierarchicalConfig,
    aggregate_chunk_scores,
    aggregate_document_margins,
    evaluate_aggregators_on_val,
    make_hierarchical_bert_runner,
    scores_to_margins,
)
from tests.fixtures.synthetic_statutes import DeterministicMockTokenizer


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


# ---------------------------------------------------------------------------
# Seam S2: Logit-Margin Aggregators (TC14-TC19)
# ---------------------------------------------------------------------------


def test_tc14_scores_to_margins_clipping_and_round_trip() -> None:
    scores = np.array([0.0, 1e-9, 0.2, 0.5, 0.85, 1.0 - 1e-9, 1.0], dtype=np.float64)
    margins = scores_to_margins(scores, eps=1e-6)

    assert np.all(np.isfinite(margins))
    lo = math.log(1e-6 / (1.0 - 1e-6))
    hi = math.log((1.0 - 1e-6) / 1e-6)
    assert np.all(margins >= lo - 1e-12)
    assert np.all(margins <= hi + 1e-12)
    assert np.allclose(_sigmoid(margins[2:5]), scores[2:5], atol=1e-6)


def test_tc15_exact_closed_form_aggregators() -> None:
    m = np.array([-2.0, 0.0, 1.0, 3.0, 5.0], dtype=np.float64)

    assert math.isclose(aggregate_document_margins(m, "max"), 5.0)
    assert math.isclose(aggregate_document_margins(m, "mean"), 1.4)
    assert math.isclose(aggregate_document_margins(m, "topk", topk=3), 3.0)
    assert math.isclose(aggregate_document_margins(m, "topk", topk=10), 1.4)

    expected_lse_1 = math.log(np.mean(np.exp(m)))
    assert math.isclose(
        aggregate_document_margins(m, "lse", lse_temperature=1.0),
        expected_lse_1,
        abs_tol=1e-9,
    )
    assert math.isclose(
        aggregate_document_margins(m, "lse", lse_temperature=0.01),
        5.0,
        abs_tol=0.05,
    )
    assert math.isclose(
        aggregate_document_margins(m, "lse", lse_temperature=100.0),
        1.4,
        abs_tol=0.05,
    )


def test_tc16_algebraic_aggregation_invariants() -> None:
    rng = np.random.default_rng(7)
    m = np.array([-3.0, -0.5, 0.2, 1.5, 4.0], dtype=np.float64)
    m_perm = rng.permutation(m)
    m_inc = m.copy()
    m_inc[2] += 1.2

    for method in ("max", "mean", "topk", "lse"):
        val = aggregate_document_margins(m, method, topk=3, lse_temperature=1.0)
        val_perm = aggregate_document_margins(m_perm, method, topk=3, lse_temperature=1.0)
        val_inc = aggregate_document_margins(m_inc, method, topk=3, lse_temperature=1.0)
        assert math.isclose(val, val_perm, abs_tol=1e-12)
        assert val_inc >= val - 1e-12

    mean_v = aggregate_document_margins(m, "mean")
    max_v = aggregate_document_margins(m, "max")
    topk_v = aggregate_document_margins(m, "topk", topk=3)
    lse_v = aggregate_document_margins(m, "lse", lse_temperature=1.0)
    assert mean_v <= topk_v <= max_v
    assert mean_v <= lse_v <= max_v

    # K=1 identity
    s1 = 0.73
    m1 = scores_to_margins(np.array([s1]))
    for method in ("max", "mean", "topk", "lse"):
        s_doc = aggregate_document_margins(m1, method, topk=3, lse_temperature=1.0)
        assert math.isclose(float(_sigmoid(s_doc)), s1, abs_tol=1e-6)


def test_tc17_aggregate_chunk_scores_grouping_and_validation() -> None:
    # Interleaved chunks across 3 documents
    chunk_scores = np.array([0.2, 0.9, 0.4, 0.8, 0.1, 0.6], dtype=np.float64)
    doc_index = [0, 2, 0, 1, 2, 1]
    scores = aggregate_chunk_scores(chunk_scores, doc_index, n_docs=3, method="max")

    assert scores.shape == (3,)
    assert np.all((scores > 0.0) & (scores < 1.0))
    assert np.allclose(scores, np.array([0.4, 0.8, 0.9]), atol=1e-6)

    with pytest.raises(ValueError, match="length"):
        aggregate_chunk_scores(chunk_scores, [0, 1], n_docs=2)
    with pytest.raises(ValueError, match="zero chunks"):
        aggregate_chunk_scores(np.array([0.5, 0.5]), [0, 0], n_docs=2)
    with pytest.raises(ValueError, match="out of range"):
        aggregate_chunk_scores(np.array([0.5]), [3], n_docs=2)
    with pytest.raises(ValueError, match="Unsupported"):
        aggregate_document_margins(np.array([0.0]), method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="topk"):
        aggregate_document_margins(np.array([0.0]), method="topk", topk=0)
    with pytest.raises(ValueError, match="lse_temperature"):
        aggregate_document_margins(np.array([0.0]), method="lse", lse_temperature=0.0)
    with pytest.raises(ValueError, match="empty"):
        aggregate_document_margins(np.array([]), method="max")


def test_tc18_evaluate_aggregators_on_val_only() -> None:
    val_chunk_scores = np.array([0.1, 0.2, 0.8, 0.9, 0.15, 0.7, 0.85, 0.3], dtype=np.float64)
    val_doc_index = [0, 0, 1, 1, 2, 3, 3, 2]
    val_labels = np.array([0, 1, 0, 1], dtype=np.int64)

    result = evaluate_aggregators_on_val(val_chunk_scores, val_doc_index, val_labels)
    assert set(result.keys()) == {"max", "mean", "topk_1", "topk_3", "topk_5", "lse"}
    for entry in result.values():
        assert set(entry.keys()) == {"tau_star", "val_f1_macro_at_tau"}
        assert 0.0 < entry["tau_star"] < 1.0
        assert 0.0 <= entry["val_f1_macro_at_tau"] <= 1.0


def test_tc19_lse_numerical_stability_extreme_margins() -> None:
    margins = np.concatenate([np.full(100, -13.8), np.full(100, 13.8)])
    mean_v = float(np.mean(margins))
    max_v = float(np.max(margins))

    for tau in (0.1, 1.0, 10.0):
        val = aggregate_document_margins(margins, method="lse", lse_temperature=tau)
        assert math.isfinite(val)
        assert mean_v - 1e-9 <= val <= max_v + 1e-9


# ---------------------------------------------------------------------------
# Seam S4: Hierarchical Runner Factory (TC24-TC26)
# ---------------------------------------------------------------------------


def _make_long_doc(tag: str, n_words: int) -> str:
    return "Art. 1º " + " ".join(f"{tag}{i}" for i in range(n_words))


def test_tc24_tc25_runner_contract_single_shot_holdout_and_val_only_ablation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import src.hierarchical as hier_mod

    tokenizer = DeterministicMockTokenizer()
    cfg = HierarchicalConfig(
        chunk_config=ChunkConfig(
            strategy="structural",
            content_budget=40,
            window_overlap=8,
            max_chunks_train=4,
            max_chunks_infer=None,
        ),
        aggregation="topk",
        topk=3,
        lse_temperature=1.0,
        ablate_aggregators_on_val=True,
    )
    ft_calls: list[dict] = []
    predict_calls: list[list[str]] = []
    agg_calls: list[tuple[np.ndarray, str, int]] = []
    ablation_calls: list[tuple[np.ndarray, np.ndarray]] = []

    orig_agg = hier_mod.aggregate_chunk_scores
    orig_ablate = hier_mod.evaluate_aggregators_on_val

    def _agg_spy(chunk_scores, doc_index, n_docs, method="topk", *, topk=3, lse_temperature=1.0):
        agg_calls.append((np.asarray(chunk_scores, dtype=np.float64), method, int(topk)))
        return orig_agg(
            chunk_scores,
            doc_index,
            n_docs,
            method=method,
            topk=topk,
            lse_temperature=lse_temperature,
        )

    def _ablate_spy(val_chunk_scores, val_doc_index, val_labels, *, lse_temperature=1.0):
        ablation_calls.append(
            (np.asarray(val_chunk_scores, dtype=np.float64), np.asarray(val_labels, dtype=np.int64))
        )
        return orig_ablate(
            val_chunk_scores, val_doc_index, val_labels, lse_temperature=lse_temperature
        )

    monkeypatch.setattr(hier_mod, "aggregate_chunk_scores", _agg_spy)
    monkeypatch.setattr(hier_mod, "evaluate_aggregators_on_val", _ablate_spy)

    def _fake_ft(**kwargs):
        ft_calls.append(kwargs)
        return SimpleNamespace(
            best_model_path=str(tmp_path / "best.pt"),
            best_epoch=2,
            best_val_loss=0.45,
            best_val_pr_auc=0.72,
            peak_cuda_vram_mb=1234.5,
            run_id="mock-run-123",
            stopped_early=True,
        )

    def _fake_predict(*, checkpoint_path, texts, tokenizer_dir_or_name, batch_size):
        predict_calls.append(list(texts))
        # Distinguish val vs holdout chunk score arrays cleanly for spy assertions
        is_ho = all("HO" in t for t in texts)
        if is_ho:
            scores = np.array([0.81 if "POS" in t else 0.19 for t in texts], dtype=np.float64)
        else:
            scores = np.array([0.85 if "POS" in t else 0.15 for t in texts], dtype=np.float64)
        token_counts = np.array([len(t.split()) for t in texts], dtype=np.int64)
        truncated = np.zeros(len(texts), dtype=bool)
        return scores, token_counts, truncated

    runner = make_hierarchical_bert_runner(
        config=cfg,
        model_name="mock/bert",
        target="teve_veto",
        epochs=3,
        batch_size=4,
        grad_accum_steps=4,
        learning_rate=2e-5,
        selection_metric="val_loss",
        patience=2,
        save_dir=tmp_path,
        seed=42,
        experiment_name="exp",
        tracking_uri=None,
        fine_tune_fn=_fake_ft,
        predict_fn=_fake_predict,
        tokenizer_obj=tokenizer,
    )

    train_texts = [_make_long_doc("TRPOS", 220), _make_long_doc("TRNEG", 50)]
    val_texts = [_make_long_doc("VAPOS", 180), _make_long_doc("VANEG", 180)]
    ho_texts = [_make_long_doc("HONEG", 180), _make_long_doc("HOPOS", 180)]

    out = runner(
        train_texts,
        val_texts,
        np.array([1, 0], dtype=np.int64),
        np.array([1, 0], dtype=np.int64),
        ho_texts,
        np.array([0, 1], dtype=np.int64),
    )

    # TC24: capped train chunks, uncapped val/holdout chunks, exact doc order
    assert len(ft_calls) == 1
    tr_chunks = ft_calls[0]["train_texts"]
    va_chunks = ft_calls[0]["val_texts"]
    assert sum(1 for t in tr_chunks if "TRPOS" in t) == 4  # capped at max_chunks_train=4
    assert sum(1 for t in va_chunks if "VAPOS" in t) > 4  # uncapped val

    # TC25: predict called once for val, once for holdout (single-shot)
    assert len(predict_calls) == 2
    assert all("VA" in t for t in predict_calls[0])
    assert all("HO" in t for t in predict_calls[1])

    # TC25 spies: holdout scores aggregated exactly once with primary topk(k=3),
    # and never passed to evaluate_aggregators_on_val (called once on val only).
    assert len(ablation_calls) == 1
    assert set(np.unique(ablation_calls[0][0]).tolist()) == {0.15, 0.85}
    assert ablation_calls[0][1].tolist() == [1, 0]

    ho_agg_calls = [
        (method, k)
        for scores, method, k in agg_calls
        if set(np.unique(scores).tolist()).issubset({0.19, 0.81})
    ]
    assert ho_agg_calls == [("topk", 3)]
    primary_val_agg_calls = [
        (method, k)
        for scores, method, k in agg_calls[:2]
        if set(np.unique(scores).tolist()).issubset({0.15, 0.85})
    ]
    assert primary_val_agg_calls == [("topk", 3)]

    required_keys = {
        "val_scores",
        "holdout_scores",
        "token_counts",
        "truncated_flags",
        "best_epoch",
        "best_val_loss",
        "best_val_pr_auc",
        "peak_cuda_vram_mb",
        "best_model_path",
        "run_id",
        "stopped_early",
        "chunking_summary",
        "val_aggregator_ablation",
    }
    assert required_keys.issubset(out.keys())
    assert out["val_scores"][0] > out["val_scores"][1]
    assert out["holdout_scores"][1] > out["holdout_scores"][0]
    assert len(out["token_counts"]) == 2
    assert list(out["truncated_flags"]) == [False, False]
    assert set(out["chunking_summary"].keys()) == {"train", "val", "holdout"}
    assert set(out["val_aggregator_ablation"].keys()) == {
        "max",
        "mean",
        "topk_1",
        "topk_3",
        "topk_5",
        "lse",
    }


@pytest.mark.parametrize("fail_on,expected_split", [("val", "validation"), ("holdout", "holdout")])
def test_tc26_runner_raises_on_chunk_truncation(
    fail_on: str, expected_split: str, tmp_path: Path
) -> None:
    tokenizer = DeterministicMockTokenizer()
    cfg = HierarchicalConfig(
        chunk_config=ChunkConfig(strategy="structural", content_budget=40, window_overlap=8),
        aggregation="topk",
        topk=3,
    )

    def _fake_ft(**kwargs):
        return SimpleNamespace(
            best_model_path=str(tmp_path / "best.pt"),
            best_epoch=1,
            best_val_loss=0.5,
            best_val_pr_auc=0.5,
            peak_cuda_vram_mb=100.0,
            run_id="r1",
            stopped_early=False,
        )

    def _fake_predict(*, checkpoint_path, texts, tokenizer_dir_or_name, batch_size):
        scores = np.full(len(texts), 0.5, dtype=np.float64)
        counts = np.full(len(texts), 512, dtype=np.int64)
        trunc = np.zeros(len(texts), dtype=bool)
        is_target_split = (fail_on == "val" and all("VA" in t for t in texts)) or (
            fail_on == "holdout" and all("HO" in t for t in texts)
        )
        if is_target_split and len(trunc) > 1:
            trunc[1] = True
        return scores, counts, trunc

    runner = make_hierarchical_bert_runner(
        config=cfg,
        model_name="mock/bert",
        target="teve_veto",
        epochs=1,
        batch_size=4,
        grad_accum_steps=4,
        learning_rate=2e-5,
        selection_metric="val_loss",
        patience=1,
        save_dir=tmp_path,
        seed=42,
        experiment_name="exp",
        tracking_uri=None,
        fine_tune_fn=_fake_ft,
        predict_fn=_fake_predict,
        tokenizer_obj=tokenizer,
    )

    with pytest.raises(RuntimeError, match=expected_split):
        runner(
            [_make_long_doc("TR", 80)],
            [_make_long_doc("VA", 80)],
            np.array([1], dtype=np.int64),
            np.array([1], dtype=np.int64),
            [_make_long_doc("HO", 80)],
            np.array([0], dtype=np.int64),
        )
