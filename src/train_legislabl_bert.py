"""
LegislaBERT Fine-Tuning Pipeline (FEAT-001 / FEAT-005).

Trains a BERTimbau sequence classifier with Head-Tail Window sampling (512 tokens),
inverse-frequency weighted cross-entropy loss, mixed-precision (fp16) gradient
accumulation, continuous early stopping (val_loss or val_pr_auc), and MLflow tracking.
"""

from __future__ import annotations

import argparse
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass

import mlflow
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from src.legislabert import LegislaBERTClassifier, LegislaBERTDataset, head_tail_encode
from src.splits import build_legacy_train_val_split

__all__ = [
    "AutoModel",
    "AutoTokenizer",
    "LegislaBERTClassifier",
    "LegislaBERTDataset",
]

VALID_SELECTION_METRICS = ("val_loss", "val_pr_auc")


@dataclass(frozen=True)
class FineTuningResult:
    """Detailed artifacts and telemetry returned by run_fine_tuning(return_details=True)."""

    best_epoch: int
    best_metric_value: float
    best_f1_macro: float
    best_val_loss: float
    best_val_pr_auc: float
    best_model_path: str
    val_scores: np.ndarray
    peak_cuda_vram_mb: float
    selection_metric: str
    stopped_early: bool
    run_id: str | None


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def calculate_class_weights(y: np.ndarray, num_classes: int = 2) -> torch.Tensor:
    """Compute inverse-frequency class weights: w_c = N_total / (C * N_c)."""
    counts = np.bincount(y, minlength=num_classes)
    total = len(y)
    weights = total / (num_classes * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: GradScaler,
    device: torch.device,
    grad_accum_steps: int = 4,
) -> float:
    """Execute one training epoch with mixed precision (fp16) and gradient accumulation."""
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(dataloader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with autocast("cuda", enabled=device.type == "cuda"):
            logits, _ = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss_scaled = loss / grad_accum_steps

        scaler.scale(loss_scaled).backward()
        total_loss += loss.item()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(dataloader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad()

    return total_loss / max(len(dataloader), 1)


def predict_positive_scores(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> np.ndarray:
    """Compute positive-class softmax scores for all batches in dataloader."""
    model.eval()
    score_batches: list[np.ndarray] = []
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with autocast("cuda", enabled=device.type == "cuda"):
                logits, _ = model(input_ids, attention_mask)
            batch_scores = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            score_batches.append(batch_scores)
    if not score_batches:
        return np.empty(0, dtype=np.float64)
    return np.asarray(np.concatenate(score_batches), dtype=np.float64)


def predict_texts(
    checkpoint_path: str | os.PathLike[str],
    texts: Sequence[str],
    tokenizer_dir_or_name: str,
    batch_size: int = 16,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Score raw texts with a training checkpoint and return (scores, token_counts, truncated)."""
    target_device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = payload.get("config", {})
    model_name = str(config.get("model_name", "neuralmind/bert-base-portuguese-cased"))
    max_length = int(config.get("max_length", 512))

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir_or_name)
    token_counts: list[int] = []
    truncated_flags: list[bool] = []
    for text in texts:
        _, _, n_tok, trunc = head_tail_encode(tokenizer, text, max_length=max_length)
        token_counts.append(int(n_tok))
        truncated_flags.append(bool(trunc))

    dummy_labels = [0] * len(texts)
    dataset = LegislaBERTDataset(texts, dummy_labels, tokenizer, max_length=max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = LegislaBERTClassifier(model_name=model_name, num_classes=2)
    model.load_state_dict(payload["model_state_dict"])
    model.to(target_device)

    scores = predict_positive_scores(model, loader, target_device)
    return (
        scores,
        np.asarray(token_counts, dtype=np.int64),
        np.asarray(truncated_flags, dtype=bool),
    )


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
):
    """Evaluate model on the validation split and return scalar classification metrics."""
    model.eval()
    total_loss = 0.0
    all_preds: list[int] = []
    all_labels: list[int] = []
    all_scores: list[float] = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with autocast("cuda", enabled=device.type == "cuda"):
                logits, _ = model(input_ids, attention_mask)
                loss = criterion(logits, labels)

            total_loss += loss.item()
            scores_pos = torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_scores.extend(scores_pos.tolist())
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    avg_loss = total_loss / max(len(dataloader), 1)
    f1_macro = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc = accuracy_score(all_labels, all_preds)
    balanced_acc = balanced_accuracy_score(all_labels, all_preds)
    precision_1 = precision_score(all_labels, all_preds, pos_label=1, zero_division=0)
    recall_1 = recall_score(all_labels, all_preds, pos_label=1, zero_division=0)
    has_both_classes = len(set(all_labels)) > 1
    pr_auc = (
        float(average_precision_score(all_labels, all_scores)) if has_both_classes else 0.0
    )
    report = classification_report(
        all_labels, all_preds, output_dict=True, zero_division=0
    )

    metrics = {
        "loss": float(avg_loss),
        "pr_auc": float(pr_auc),
        "f1_macro": float(f1_macro),
        "accuracy": float(acc),
        "balanced_accuracy": float(balanced_acc),
        "precision_veto": float(precision_1),
        "recall_veto": float(recall_1),
        "classification_report": report,
    }
    return metrics, all_preds, all_labels


def _is_metric_improved(selection_metric: str, current: float, best: float) -> bool:
    if selection_metric == "val_loss":
        return current < best
    return current > best


def _extract_selection_value(selection_metric: str, val_metrics: dict) -> float:
    if selection_metric == "val_loss":
        return float(val_metrics["loss"])
    return float(val_metrics.get("pr_auc", 0.0))


def run_fine_tuning(
    data_path: str = "data/processed/leis_clean.csv",
    features_path: str = "data/processed/leis_features.csv",
    target_column: str = "teve_veto",
    model_name: str = "neuralmind/bert-base-portuguese-cased",
    epochs: int = 5,
    batch_size: int = 4,
    grad_accum_steps: int = 4,
    learning_rate: float = 2e-5,
    save_dir: str = "models",
    seed: int = 42,
    train_texts: Sequence[str] | None = None,
    val_texts: Sequence[str] | None = None,
    train_labels: Sequence[int] | np.ndarray | None = None,
    val_labels: Sequence[int] | np.ndarray | None = None,
    selection_metric: str = "val_loss",
    patience: int = 2,
    experiment_name: str = "legislabl-bert-v2",
    tracking_uri: str | None = None,
    return_details: bool = False,
) -> float | FineTuningResult:
    """Run the LegislaBERT fine-tuning pipeline with continuous early stopping and MLflow tracking."""
    if selection_metric not in VALID_SELECTION_METRICS:
        raise ValueError(
            f"Unsupported selection_metric {selection_metric!r}; "
            f"expected one of {VALID_SELECTION_METRICS}."
        )

    set_seed(seed)
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LegislaBERT] Execution device: {device}")

    external_split_provided = all(
        item is not None for item in (train_texts, val_texts, train_labels, val_labels)
    )
    if external_split_provided:
        tr_texts = list(train_texts)  # type: ignore[arg-type]
        va_texts = list(val_texts)  # type: ignore[arg-type]
        tr_labels = np.asarray(train_labels, dtype=np.int64)
        va_labels = np.asarray(val_labels, dtype=np.int64)
    else:
        tr_texts, va_texts, tr_labels, va_labels = build_legacy_train_val_split(
            data_path=data_path,
            features_path=features_path,
            target=target_column,
            seed=seed,
        )

    all_labels = np.concatenate([tr_labels, va_labels])
    class_counts = np.bincount(all_labels, minlength=2)
    print(
        f"[LegislaBERT] Loaded {len(all_labels)} unique statutes | "
        f"Target '{target_column}' distribution: {class_counts.tolist()}"
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    train_dataset = LegislaBERTDataset(tr_texts, tr_labels, tokenizer)
    val_dataset = LegislaBERTDataset(va_texts, va_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = LegislaBERTClassifier(model_name=model_name, num_classes=2).to(device)

    class_weights = calculate_class_weights(tr_labels, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=0.01
    )
    steps_per_epoch = max(len(train_loader) // grad_accum_steps, 1)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    scaler = GradScaler("cuda", enabled=device.type == "cuda")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=f"bert-finetuning-{target_column}") as active_run:
        run_id = getattr(getattr(active_run, "info", None), "run_id", None)
        mlflow.log_params(
            {
                "model_name": model_name,
                "target": target_column,
                "epochs": epochs,
                "batch_size_per_step": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": batch_size * grad_accum_steps,
                "learning_rate": learning_rate,
                "class_weights": class_weights.cpu().numpy().tolist(),
                "train_samples": len(tr_texts),
                "val_samples": len(va_texts),
                "selection_metric": selection_metric,
                "patience": patience,
                "seed": seed,
            }
        )

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        best_selection_value = float("inf") if selection_metric == "val_loss" else -1.0
        best_f1 = -1.0
        best_val_loss = float("inf")
        best_val_pr_auc = 0.0
        best_epoch = 0
        epochs_without_improvement = 0
        stopped_early = False
        best_state_dict: dict[str, torch.Tensor] | None = None
        best_model_path = os.path.join(
            save_dir, f"best_legislabl_bert_{target_column}.pt"
        )

        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                scheduler,
                scaler,
                device,
                grad_accum_steps,
            )
            val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
            current_selection = _extract_selection_value(selection_metric, val_metrics)
            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated(device) / (1024**2))
                if device.type == "cuda"
                else 0.0
            )

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val PR-AUC: {val_metrics.get('pr_auc', 0.0):.4f} | "
                f"Val Macro-F1: {val_metrics['f1_macro']:.4f} | "
                f"Val Minority Recall: {val_metrics['recall_veto']:.4f}"
            )

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "val_pr_auc": float(val_metrics.get("pr_auc", 0.0)),
                    "val_f1_macro": val_metrics["f1_macro"],
                    "val_accuracy": val_metrics["accuracy"],
                    "val_balanced_acc": val_metrics["balanced_accuracy"],
                    "val_precision_veto": val_metrics["precision_veto"],
                    "val_recall_veto": val_metrics["recall_veto"],
                    "peak_cuda_vram_mb": peak_vram_mb,
                },
                step=epoch,
            )

            if _is_metric_improved(selection_metric, current_selection, best_selection_value):
                best_selection_value = current_selection
                best_epoch = epoch
                best_f1 = float(val_metrics["f1_macro"])
                best_val_loss = float(val_metrics["loss"])
                best_val_pr_auc = float(val_metrics.get("pr_auc", 0.0))
                epochs_without_improvement = 0
                best_state_dict = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "metrics": val_metrics,
                        "config": {"model_name": model_name, "max_length": 512},
                    },
                    best_model_path,
                )
                mlflow.log_artifact(best_model_path)
                print(
                    f"[Checkpoint] New best {selection_metric} ({best_selection_value:.4f}) "
                    f"at epoch {epoch} saved to {best_model_path}"
                )
            else:
                epochs_without_improvement += 1
                if patience > 0 and epochs_without_improvement >= patience:
                    stopped_early = True
                    print(
                        f"[EarlyStop] Stopping at epoch {epoch} after {patience} "
                        f"epochs without {selection_metric} improvement."
                    )
                    break

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device) / (1024**2))
            if device.type == "cuda"
            else 0.0
        )
        mlflow.log_metrics({"best_epoch": float(best_epoch), "peak_cuda_vram_mb": peak_vram_mb})

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            model.to(device)
        best_val_scores = predict_positive_scores(model, val_loader, device)

        print(
            f"[LegislaBERT] Training complete. Best {selection_metric}: "
            f"{best_selection_value:.4f} (epoch {best_epoch}) | Macro-F1: {best_f1:.4f}"
        )
        if return_details:
            return FineTuningResult(
                best_epoch=best_epoch,
                best_metric_value=best_selection_value,
                best_f1_macro=best_f1,
                best_val_loss=best_val_loss,
                best_val_pr_auc=best_val_pr_auc,
                best_model_path=best_model_path,
                val_scores=best_val_scores,
                peak_cuda_vram_mb=peak_vram_mb,
                selection_metric=selection_metric,
                stopped_early=stopped_early,
                run_id=run_id,
            )
        return best_f1


if __name__ == "__main__":  # pragma: no cover
    parser = argparse.ArgumentParser(
        description="LegislaBERT Fine-Tuning Pipeline with MLflow Tracking"
    )
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Physical micro-batch size per forward pass"
    )
    parser.add_argument(
        "--grad-accum", type=int, default=4, help="Gradient accumulation steps"
    )
    parser.add_argument(
        "--lr", type=float, default=2e-5, help="AdamW initial learning rate"
    )
    parser.add_argument(
        "--selection-metric",
        type=str,
        default="val_loss",
        choices=list(VALID_SELECTION_METRICS),
        help="Continuous validation metric used for checkpoint selection and early stopping",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=2,
        help="Early-stopping patience in epochs",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="teve_veto",
        choices=["teve_veto", "instavel"],
        help="Target variable to predict",
    )
    args = parser.parse_args()

    run_fine_tuning(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        target_column=args.target,
        selection_metric=args.selection_metric,
        patience=args.patience,
    )
