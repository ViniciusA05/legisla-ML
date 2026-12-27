"""Leakage-free temporal holdout evaluation orchestrator with bootstrap CIs and registry gating."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from src.evaluation.baselines import (
    DEFAULT_STRUCTURAL_FEATURES,
    evaluate_classical_baselines,
    predict_baseline_scores,
)
from src.evaluation.error_analysis import build_error_analysis_report
from src.evaluation.metrics import (
    compute_classification_metrics,
    compute_fast_bootstrap_summary,
    mcnemar_test,
    paired_bootstrap_delta_ci,
    tune_threshold,
)
from src.evaluation.parity import verify_slim_serving_parity
from src.evaluation.registry import AnalyticalGateCriteria, register_and_promote_champion
from src.splits import build_stratified_kfold_splits

__all__ = [
    "compare_variant_reports",
    "run_evaluation_protocol",
    "run_kfold_baselines_control",
    "validate_disjoint_splits",
    "verify_slim_serving_parity",
]


def validate_disjoint_splits(
    train_idx: np.ndarray | Sequence[int],
    val_idx: np.ndarray | Sequence[int],
    holdout_idx: np.ndarray | Sequence[int],
) -> None:
    """Enforce non-empty, pairwise disjoint train, internal_val, and holdout indices (I5)."""
    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    ho = np.asarray(holdout_idx, dtype=np.int64)
    if tr.size == 0 or va.size == 0 or ho.size == 0:
        raise ValueError("train_idx, val_idx, and holdout_idx must all be non-empty.")
    if (
        np.intersect1d(tr, va).size > 0
        or np.intersect1d(tr, ho).size > 0
        or np.intersect1d(va, ho).size > 0
    ):
        raise ValueError("train_idx, val_idx, and holdout_idx must not overlap.")


def run_kfold_baselines_control(
    df: pd.DataFrame,
    target: str = "teve_veto",
    feature_cols: Sequence[str] | None = None,
    text_col: str = "texto_original",
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Run CPU stratified K-fold control for classical baselines only (M-03)."""
    folds = build_stratified_kfold_splits(df, target=target, n_splits=n_splits, seed=seed)
    per_model: dict[str, list[dict[str, float]]] = {}
    for train_idx, val_idx in folds:
        preds = evaluate_classical_baselines(
            df=df,
            train_idx=train_idx,
            eval_idx=val_idx,
            target=target,
            feature_cols=feature_cols,
            text_col=text_col,
            seed=seed,
        )
        y_val = df.iloc[val_idx][target].to_numpy(dtype=np.int64)
        for name, pred in preds.items():
            metrics = compute_classification_metrics(y_val, pred.score_positive, threshold=0.5)
            per_model.setdefault(name, []).append(metrics)

    summary: dict[str, dict[str, float]] = {}
    for name, entries in per_model.items():
        summary[name] = {}
        for metric_key in ("f1_macro", "pr_auc", "recall_pos", "balanced_accuracy"):
            vals = np.asarray([e[metric_key] for e in entries], dtype=np.float64)
            summary[name][f"{metric_key}_mean"] = float(np.mean(vals))
            summary[name][f"{metric_key}_std"] = float(np.std(vals))
    return summary


def _default_bert_runner(
    *,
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
) -> Callable[..., dict[str, Any]]:
    def _runner(
        train_texts: list[str],
        val_texts: list[str],
        train_labels: np.ndarray,
        val_labels: np.ndarray,
        holdout_texts: list[str],
        holdout_labels: np.ndarray,
    ) -> dict[str, Any]:
        from src.train_legislabl_bert import predict_texts, run_fine_tuning

        ft = run_fine_tuning(
            target_column=target,
            model_name=model_name,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            learning_rate=learning_rate,
            save_dir=str(save_dir),
            seed=seed,
            train_texts=train_texts,
            val_texts=val_texts,
            train_labels=train_labels,
            val_labels=val_labels,
            selection_metric=selection_metric,
            patience=patience,
            experiment_name=experiment_name,
            tracking_uri=tracking_uri,
            return_details=True,
        )
        holdout_scores, token_counts, truncated_flags = predict_texts(
            checkpoint_path=ft.best_model_path,
            texts=holdout_texts,
            tokenizer_dir_or_name=model_name,
            batch_size=max(batch_size, 16),
        )
        return {
            "val_scores": ft.val_scores,
            "holdout_scores": holdout_scores,
            "token_counts": token_counts,
            "truncated_flags": truncated_flags,
            "best_epoch": ft.best_epoch,
            "best_val_loss": ft.best_val_loss,
            "best_val_pr_auc": ft.best_val_pr_auc,
            "peak_cuda_vram_mb": ft.peak_cuda_vram_mb,
            "best_model_path": ft.best_model_path,
            "run_id": ft.run_id,
            "stopped_early": ft.stopped_early,
        }

    return _runner


def run_evaluation_protocol(
    df: pd.DataFrame,
    train_idx: np.ndarray | Sequence[int],
    val_idx: np.ndarray | Sequence[int],
    holdout_idx: np.ndarray | Sequence[int],
    target: str = "teve_veto",
    feature_cols: Sequence[str] | None = None,
    text_col: str = "texto_original",
    model_name: str = "neuralmind/bert-base-portuguese-cased",
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    learning_rate: float = 2e-5,
    selection_metric: str = "val_loss",
    patience: int = 2,
    n_bootstrap: int = 2000,
    seed: int = 42,
    run_kfold_control: bool = False,
    kfold_n_splits: int = 5,
    register_model: bool = False,
    tokenizer_dir: Path | str = ".local/tokenizer",
    experiment_name: str = "legislabl-bert-v2",
    tracking_uri: str | None = "sqlite:///mlflow.db",
    model_registry_name: str = "legislabert-veto",
    gate_criteria: AnalyticalGateCriteria | None = None,
    out_dir: Path | str = "reports/feat-005",
    log_to_mlflow: bool = True,
    bert_runner: Callable[..., dict[str, Any]] | None = None,
    model_key: str = "legislabert",
) -> dict[str, Any]:
    """Execute symmetric train-only fitting, val tau* tuning, and single-shot holdout scoring."""
    if register_model and model_key != "legislabert":
        raise ValueError(
            f"register_model=True is disabled for non-default model_key {model_key!r} in FEAT-006 "
            "(ADR-0001/ADR-0003 serving parity is defined only for head_tail / 'legislabert')."
        )
    validate_disjoint_splits(train_idx, val_idx, holdout_idx)
    tr = np.asarray(train_idx, dtype=np.int64)
    va = np.asarray(val_idx, dtype=np.int64)
    ho = np.asarray(holdout_idx, dtype=np.int64)
    cols = tuple(feature_cols) if feature_cols is not None else DEFAULT_STRUCTURAL_FEATURES

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df = df.iloc[tr]
    val_df = df.iloc[va]
    holdout_df = df.iloc[ho]

    y_train = train_df[target].to_numpy(dtype=np.int64)
    y_val = val_df[target].to_numpy(dtype=np.int64)
    y_holdout = holdout_df[target].to_numpy(dtype=np.int64)
    prevalence = float(np.mean(y_holdout))

    # 1. Classical baselines fit strictly on train_idx; scored on val then holdout (no refit)
    classical_val = evaluate_classical_baselines(
        df=df,
        train_idx=tr,
        eval_idx=va,
        target=target,
        feature_cols=cols,
        text_col=text_col,
        seed=seed,
    )

    models_report: dict[str, dict[str, Any]] = {}
    val_scores_by_model: dict[str, np.ndarray] = {}
    holdout_scores_by_model: dict[str, np.ndarray] = {}
    tau_by_model: dict[str, float] = {}

    for name, pred in classical_val.items():
        tau_star, val_f1 = tune_threshold(y_val, pred.score_positive)
        ho_scores = predict_baseline_scores(
            name=name,
            pipeline=pred.pipeline,
            df_eval=holdout_df,
            text_col=text_col,
            feature_cols=cols,
        )
        ho_metrics = compute_classification_metrics(y_holdout, ho_scores, threshold=tau_star)
        boot_ci = compute_fast_bootstrap_summary(
            y_holdout, ho_scores, threshold=tau_star, n_bootstrap=n_bootstrap, seed=seed
        )

        val_scores_by_model[name] = np.asarray(pred.score_positive, dtype=np.float64)
        holdout_scores_by_model[name] = ho_scores
        tau_by_model[name] = tau_star
        models_report[name] = {
            "tau_star": float(tau_star),
            "val_f1_macro_at_tau": float(val_f1),
            "holdout_metrics": ho_metrics,
            "bootstrap_ci_95": boot_ci,
        }

    # 2. LegislaBERT trained strictly on train_idx with continuous early stopping on val_idx
    runner = bert_runner or _default_bert_runner(
        model_name=model_name,
        target=target,
        epochs=epochs,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        learning_rate=learning_rate,
        selection_metric=selection_metric,
        patience=patience,
        save_dir=out_path / "models",
        seed=seed,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri if log_to_mlflow else None,
    )
    bert_out = runner(
        train_df[text_col].fillna("").astype(str).tolist(),
        val_df[text_col].fillna("").astype(str).tolist(),
        y_train,
        y_val,
        holdout_df[text_col].fillna("").astype(str).tolist(),
        y_holdout,
    )
    bert_val_scores = np.asarray(bert_out["val_scores"], dtype=np.float64)
    bert_ho_scores = np.asarray(bert_out["holdout_scores"], dtype=np.float64)
    bert_tau, bert_val_f1 = tune_threshold(y_val, bert_val_scores)
    bert_ho_metrics = compute_classification_metrics(y_holdout, bert_ho_scores, threshold=bert_tau)
    bert_boot_ci = compute_fast_bootstrap_summary(
        y_holdout, bert_ho_scores, threshold=bert_tau, n_bootstrap=n_bootstrap, seed=seed
    )

    val_scores_by_model[model_key] = bert_val_scores
    holdout_scores_by_model[model_key] = bert_ho_scores
    tau_by_model[model_key] = bert_tau
    models_report[model_key] = {
        "tau_star": float(bert_tau),
        "val_f1_macro_at_tau": float(bert_val_f1),
        "holdout_metrics": bert_ho_metrics,
        "bootstrap_ci_95": bert_boot_ci,
        "best_epoch": int(bert_out.get("best_epoch", 0)),
        "best_val_loss": float(bert_out.get("best_val_loss", 0.0)),
        "best_val_pr_auc": float(bert_out.get("best_val_pr_auc", 0.0)),
        "peak_cuda_vram_mb": float(bert_out.get("peak_cuda_vram_mb", 0.0)),
        "stopped_early": bool(bert_out.get("stopped_early", False)),
        "best_model_path": str(bert_out.get("best_model_path", "")),
        "run_id": bert_out.get("run_id") or None,
    }
    for optional_key in ("chunking_summary", "val_aggregator_ablation"):
        if optional_key in bert_out:
            models_report[model_key][optional_key] = bert_out[optional_key]

    # 3. Paired bootstrap deltas and McNemar test against all classical baselines
    paired_comparisons: dict[str, dict[str, Any]] = {}
    delta_cis_for_gate: dict[str, dict[str, float]] = {}
    bert_preds = (bert_ho_scores >= bert_tau).astype(np.int64)
    for baseline_name in ("dummy", "tfidf_lr", "random_forest"):
        base_scores = holdout_scores_by_model[baseline_name]
        base_tau = tau_by_model[baseline_name]
        delta_ci = paired_bootstrap_delta_ci(
            y_true=y_holdout,
            scores_a=bert_ho_scores,
            scores_b=base_scores,
            threshold_a=bert_tau,
            threshold_b=base_tau,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        base_preds = (base_scores >= base_tau).astype(np.int64)
        delta_dict = asdict(delta_ci)
        delta_cis_for_gate[baseline_name] = delta_dict
        paired_comparisons[baseline_name] = {
            "delta_f1_macro_ci_95": delta_dict,
            "mcnemar": mcnemar_test(y_holdout, bert_preds, base_preds),
        }

    # 4. Structured FP/FN error analysis on holdout
    error_analysis = build_error_analysis_report(
        df_eval=holdout_df,
        y_true=y_holdout,
        score_positive=bert_ho_scores,
        threshold=bert_tau,
        token_counts=bert_out.get("token_counts"),
        truncated_flags=bert_out.get("truncated_flags"),
    )

    report: dict[str, Any] = {
        "target": target,
        "experiment_name": experiment_name,
        "selection_metric": selection_metric,
        "patience": patience,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "splits": {
            "train_n": int(len(tr)),
            "val_n": int(len(va)),
            "holdout_n": int(len(ho)),
            "holdout_prevalence": prevalence,
        },
        "models": models_report,
        "paired_comparisons": paired_comparisons,
        "error_analysis": error_analysis,
        "predictions": {
            "val_labels": y_val.astype(int).tolist(),
            "holdout_labels": y_holdout.astype(int).tolist(),
            "val_scores": {name: scores.tolist() for name, scores in val_scores_by_model.items()},
            "holdout_scores": {
                name: scores.tolist() for name, scores in holdout_scores_by_model.items()
            },
        },
    }

    if run_kfold_control:
        report["kfold_control"] = run_kfold_baselines_control(
            df=df,
            target=target,
            feature_cols=cols,
            text_col=text_col,
            n_splits=kfold_n_splits,
            seed=seed,
        )

    # 5. Optional integrated slim export + TestClient parity + 3-layer MLflow Registry gate
    if register_model:
        from src.serving.export import export_slim_checkpoint

        slim_path = out_path / f"slim_{target}.pt"
        export_slim_checkpoint(
            src=models_report[model_key]["best_model_path"],
            dst=slim_path,
            target=target,
        )
        parity_report, slim_sha256 = verify_slim_serving_parity(
            slim_checkpoint_path=slim_path,
            tokenizer_dir=tokenizer_dir,
            val_texts=val_df[text_col].fillna("").astype(str).tolist(),
            val_labels=y_val,
            reference_scores=bert_val_scores,
            target=target,
            threshold=bert_tau,
        )
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        client = MlflowClient(tracking_uri=tracking_uri) if tracking_uri else MlflowClient()
        registry_result = register_and_promote_champion(
            client=client,
            model_name=model_registry_name,
            run_id=models_report[model_key]["run_id"],
            artifact_uri=str(slim_path.resolve()),
            parity_report=parity_report,
            slim_sha256=slim_sha256,
            holdout_metrics=bert_ho_metrics,
            delta_cis=delta_cis_for_gate,
            prevalence=prevalence,
            decision_threshold=bert_tau,
            criteria=gate_criteria,
        )
        report["parity"] = parity_report
        report["registry"] = registry_result

    report_path = out_path / "evaluation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if log_to_mlflow:
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=f"eval-protocol-{target}"):
            mlflow.log_params(
                {
                    "target": target,
                    "selection_metric": selection_metric,
                    "patience": patience,
                    "n_bootstrap": n_bootstrap,
                    "seed": seed,
                    "train_n": int(len(tr)),
                    "val_n": int(len(va)),
                    "holdout_n": int(len(ho)),
                }
            )
            mlflow.log_metrics(
                {
                    "holdout_f1_macro_bert": float(bert_ho_metrics["f1_macro"]),
                    "holdout_pr_auc_bert": float(bert_ho_metrics["pr_auc"]),
                    "holdout_recall_pos_bert": float(bert_ho_metrics["recall_pos"]),
                    "bert_tau_star": float(bert_tau),
                    "peak_cuda_vram_mb": float(models_report[model_key]["peak_cuda_vram_mb"]),
                }
            )
            mlflow.log_artifact(str(report_path))

    return report


def compare_variant_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
    *,
    model_key_a: str = "legislabert",
    model_key_b: str = "legislabert",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two persisted evaluation reports via paired bootstrap delta Macro-F1 and McNemar."""
    if "predictions" not in report_a or "predictions" not in report_b:
        raise ValueError("Both reports must include a 'predictions' block for paired comparison.")

    preds_a = report_a["predictions"]
    preds_b = report_b["predictions"]
    labels_a = np.asarray(preds_a["holdout_labels"], dtype=np.int64)
    labels_b = np.asarray(preds_b["holdout_labels"], dtype=np.int64)
    if labels_a.shape != labels_b.shape or not np.array_equal(labels_a, labels_b):
        raise ValueError("holdout_labels must match exactly in length and order across reports.")

    scores_a = np.asarray(preds_a["holdout_scores"][model_key_a], dtype=np.float64)
    scores_b = np.asarray(preds_b["holdout_scores"][model_key_b], dtype=np.float64)
    tau_a = float(report_a["models"][model_key_a]["tau_star"])
    tau_b = float(report_b["models"][model_key_b]["tau_star"])

    delta_ci = paired_bootstrap_delta_ci(
        y_true=labels_a,
        scores_a=scores_a,
        scores_b=scores_b,
        threshold_a=tau_a,
        threshold_b=tau_b,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    bin_a = (scores_a >= tau_a).astype(np.int64)
    bin_b = (scores_b >= tau_b).astype(np.int64)
    return {
        "model_a": model_key_a,
        "model_b": model_key_b,
        "delta_f1_macro_ci_95": asdict(delta_ci),
        "mcnemar": mcnemar_test(labels_a, bin_a, bin_b),
    }
