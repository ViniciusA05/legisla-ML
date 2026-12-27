"""Parameter-free logit-margin aggregation and hierarchical BERT runner factory (serving-safe)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.chunking import ChunkConfig, build_chunk_corpus, summarize_chunking
from src.evaluation.metrics import tune_threshold

AggregationMethod = Literal["max", "mean", "topk", "lse"]
VALID_AGGREGATIONS: tuple[AggregationMethod, ...] = ("max", "mean", "topk", "lse")


@dataclass(frozen=True)
class HierarchicalConfig:
    """Configuration for two-stage chunk scoring and parameter-free aggregation."""

    chunk_config: ChunkConfig = field(default_factory=ChunkConfig)
    aggregation: AggregationMethod = "topk"
    topk: int = 3
    lse_temperature: float = 1.0
    ablate_aggregators_on_val: bool = True


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def scores_to_margins(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip positive-class scores (score_positive) to [eps, 1 - eps] and return logit margins log(s / (1 - s))."""
    arr = np.asarray(scores, dtype=np.float64)
    clipped = np.clip(arr, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def aggregate_document_margins(
    margins: np.ndarray,
    method: AggregationMethod = "topk",
    *,
    topk: int = 3,
    lse_temperature: float = 1.0,
) -> float:
    """Aggregate 1D chunk margins into a scalar document margin (parameter-free, I5)."""
    arr = np.asarray(margins, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("margins must be a non-empty 1D array.")
    if method not in VALID_AGGREGATIONS:
        raise ValueError(
            f"Unsupported aggregation method {method!r}; expected one of {VALID_AGGREGATIONS}."
        )
    if method == "max":
        return float(np.max(arr))
    if method == "mean":
        return float(np.mean(arr))
    if method == "topk":
        if topk <= 0:
            raise ValueError(f"topk must be > 0, got {topk}.")
        m = min(int(topk), int(arr.size))
        top_vals = np.partition(arr, -m)[-m:]
        return float(np.mean(top_vals))

    # Numerically stable max-shifted log-sum-exp with -log(K) normalization.
    if lse_temperature <= 0.0:
        raise ValueError(f"lse_temperature must be > 0, got {lse_temperature}.")
    tau = float(lse_temperature)
    m_max = float(np.max(arr))
    return float(m_max + tau * np.log(np.mean(np.exp((arr - m_max) / tau))))


def aggregate_chunk_scores(
    chunk_scores: np.ndarray,
    doc_index: Sequence[int],
    n_docs: int,
    method: AggregationMethod = "topk",
    *,
    topk: int = 3,
    lse_temperature: float = 1.0,
) -> np.ndarray:
    """Group chunk positive-class scores by doc_index and return sigmoid(S_doc) of shape (n_docs,)."""
    scores = np.asarray(chunk_scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(doc_index):
        raise ValueError(
            f"chunk_scores and doc_index must have matching 1D length "
            f"(got {scores.shape} vs {len(doc_index)})."
        )
    if n_docs <= 0:
        raise ValueError(f"n_docs must be > 0, got {n_docs}.")

    grouped: list[list[float]] = [[] for _ in range(n_docs)]
    margins = scores_to_margins(scores)
    for margin, d_idx in zip(margins, doc_index):
        if d_idx < 0 or d_idx >= n_docs:
            raise ValueError(f"doc_index value {d_idx} is out of range [0, {n_docs}).")
        grouped[int(d_idx)].append(float(margin))

    doc_margins = np.empty(n_docs, dtype=np.float64)
    for d_idx, doc_m in enumerate(grouped):
        if not doc_m:
            raise ValueError(f"Document {d_idx} has zero chunks.")
        doc_margins[d_idx] = aggregate_document_margins(
            np.asarray(doc_m, dtype=np.float64),
            method=method,
            topk=topk,
            lse_temperature=lse_temperature,
        )
    return np.asarray(_sigmoid(doc_margins), dtype=np.float64)


def evaluate_aggregators_on_val(
    val_chunk_scores: np.ndarray,
    val_doc_index: Sequence[int],
    val_labels: np.ndarray,
    *,
    lse_temperature: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Run val-only ablation across {max, mean, topk_1, topk_3, topk_5, lse} (I6)."""
    y_val = np.asarray(val_labels, dtype=np.int64)
    n_docs = int(len(y_val))
    specs: list[tuple[str, AggregationMethod, int]] = [
        ("max", "max", 1),
        ("mean", "mean", 1),
        ("topk_1", "topk", 1),
        ("topk_3", "topk", 3),
        ("topk_5", "topk", 5),
        ("lse", "lse", 1),
    ]
    results: dict[str, dict[str, float]] = {}
    for name, method, k in specs:
        scores = aggregate_chunk_scores(
            val_chunk_scores,
            val_doc_index,
            n_docs=n_docs,
            method=method,
            topk=k,
            lse_temperature=lse_temperature,
        )
        tau_star, val_f1 = tune_threshold(y_val, scores)
        results[name] = {
            "tau_star": float(tau_star),
            "val_f1_macro_at_tau": float(val_f1),
        }
    return results


def _predict_and_check_truncation(
    pred_callable: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    checkpoint_path: str,
    texts: list[str],
    tokenizer_dir_or_name: str,
    batch_size: int,
    split_name: str,
) -> np.ndarray:
    """Run chunk inference and hard-fail if any chunk is truncated (I2)."""
    chunk_scores, _, trunc = pred_callable(
        checkpoint_path=checkpoint_path,
        texts=texts,
        tokenizer_dir_or_name=tokenizer_dir_or_name,
        batch_size=batch_size,
    )
    if np.any(trunc):
        raise RuntimeError(
            f"Detected {int(np.sum(trunc))} truncated {split_name} chunk(s) (violates I2)."
        )
    return chunk_scores


def make_hierarchical_bert_runner(
    *,
    config: HierarchicalConfig,
    model_name: str,
    target: str,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    learning_rate: float,
    selection_metric: str,
    patience: int,
    save_dir: Path,
    seed: int,
    experiment_name: str,
    tracking_uri: str | None,
    tokenizer_dir_or_name: str | None = None,
    fine_tune_fn: Callable[..., Any] | None = None,
    predict_fn: Callable[..., tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
    tokenizer_obj: Any | None = None,
) -> Callable[..., dict[str, Any]]:
    """Return a 6-argument bert_runner callable compatible with run_evaluation_protocol."""

    def _runner(
        train_texts: list[str],
        val_texts: list[str],
        train_labels: np.ndarray,
        val_labels: np.ndarray,
        holdout_texts: list[str],
        holdout_labels: np.ndarray,
    ) -> dict[str, Any]:
        # Lazy imports keep src/hierarchical.py free of torch/mlflow/pandas at import time (NFR08).
        tok_source = tokenizer_dir_or_name or model_name
        if tokenizer_obj is not None:
            tokenizer = tokenizer_obj
        else:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(tok_source)

        if fine_tune_fn is not None and predict_fn is not None:
            ft_callable = fine_tune_fn
            pred_callable = predict_fn
        else:
            from src.train_legislabl_bert import predict_texts, run_fine_tuning

            ft_callable = fine_tune_fn or run_fine_tuning
            pred_callable = predict_fn or predict_texts

        tr_corpus = build_chunk_corpus(
            train_texts,
            train_labels.tolist() if hasattr(train_labels, "tolist") else train_labels,
            tokenizer,
            config.chunk_config,
            is_train=True,
            seed=seed,
        )
        va_corpus = build_chunk_corpus(
            val_texts,
            val_labels.tolist() if hasattr(val_labels, "tolist") else val_labels,
            tokenizer,
            config.chunk_config,
            is_train=False,
            seed=seed,
        )
        ho_corpus = build_chunk_corpus(
            holdout_texts,
            holdout_labels.tolist() if hasattr(holdout_labels, "tolist") else holdout_labels,
            tokenizer,
            config.chunk_config,
            is_train=False,
            seed=seed,
        )

        ft = ft_callable(
            target_column=target,
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            learning_rate=learning_rate,
            save_dir=str(save_dir),
            seed=seed,
            train_texts=tr_corpus.texts,
            val_texts=va_corpus.texts,
            train_labels=np.asarray(tr_corpus.labels, dtype=np.int64),
            val_labels=np.asarray(va_corpus.labels, dtype=np.int64),
            selection_metric=selection_metric,
            patience=patience,
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            return_details=True,
        )

        eval_batch_size = max(batch_size, 16)
        val_chunk_scores = _predict_and_check_truncation(
            pred_callable,
            checkpoint_path=ft.best_model_path,
            texts=va_corpus.texts,
            tokenizer_dir_or_name=tok_source,
            batch_size=eval_batch_size,
            split_name="validation",
        )
        ho_chunk_scores = _predict_and_check_truncation(
            pred_callable,
            checkpoint_path=ft.best_model_path,
            texts=ho_corpus.texts,
            tokenizer_dir_or_name=tok_source,
            batch_size=eval_batch_size,
            split_name="holdout",
        )

        # Primary pre-registered aggregation only (single-shot on holdout, I6).
        val_scores = aggregate_chunk_scores(
            val_chunk_scores,
            va_corpus.doc_index,
            n_docs=len(val_texts),
            method=config.aggregation,
            topk=config.topk,
            lse_temperature=config.lse_temperature,
        )
        holdout_scores = aggregate_chunk_scores(
            ho_chunk_scores,
            ho_corpus.doc_index,
            n_docs=len(holdout_texts),
            method=config.aggregation,
            topk=config.topk,
            lse_temperature=config.lse_temperature,
        )

        doc_token_counts = np.asarray(
            [len(tokenizer.encode(t, add_special_tokens=False)) for t in holdout_texts],
            dtype=np.int64,
        )
        doc_truncated_flags = np.asarray(
            [dropped > 0 for dropped in ho_corpus.doc_dropped_counts],
            dtype=bool,
        )

        result: dict[str, Any] = {
            "val_scores": val_scores,
            "holdout_scores": holdout_scores,
            "token_counts": doc_token_counts,
            "truncated_flags": doc_truncated_flags,
            "best_epoch": ft.best_epoch,
            "best_val_loss": ft.best_val_loss,
            "best_val_pr_auc": ft.best_val_pr_auc,
            "peak_cuda_vram_mb": ft.peak_cuda_vram_mb,
            "best_model_path": ft.best_model_path,
            "run_id": ft.run_id,
            "stopped_early": ft.stopped_early,
            "chunking_summary": {
                "train": summarize_chunking(tr_corpus),
                "val": summarize_chunking(va_corpus),
                "holdout": summarize_chunking(ho_corpus),
            },
        }
        if config.ablate_aggregators_on_val:
            result["val_aggregator_ablation"] = evaluate_aggregators_on_val(
                val_chunk_scores,
                va_corpus.doc_index,
                val_labels,
                lse_temperature=config.lse_temperature,
            )
        return result

    return _runner
