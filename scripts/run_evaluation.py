"""CLI entrypoint for FEAT-005 leakage-free temporal holdout evaluation and registry gating."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.protocol import run_evaluation_protocol  # noqa: E402
from src.splits import build_temporal_holdout_split, load_deduplicated_corpus  # noqa: E402


def _parse_years(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FEAT-005 temporal holdout benchmark, bootstrap CIs, and MLflow registry gate"
    )
    parser.add_argument("--data-path", default="data/processed/mp_plv_clean.csv")
    parser.add_argument("--features-path", default="data/processed/mp_plv_features.csv")
    parser.add_argument("--target", default="teve_veto")
    parser.add_argument("--val-years", default="2022,2023")
    parser.add_argument("--holdout-years", default="2024,2025,2026")
    parser.add_argument("--model-name", default="neuralmind/bert-base-portuguese-cased")
    parser.add_argument(
        "--selection-metric",
        default="val_loss",
        choices=["val_loss", "val_pr_auc"],
    )
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--kfold-control", action="store_true")
    parser.add_argument("--register-model", action="store_true")
    parser.add_argument("--tokenizer-dir", default=".local/tokenizer")
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--model-registry-name", default="legislabert-veto")
    parser.add_argument("--out-dir", default="reports/feat-005")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    df = load_deduplicated_corpus(
        data_path=args.data_path,
        features_path=args.features_path,
        target=args.target,
    )
    split = build_temporal_holdout_split(
        df,
        val_years=_parse_years(args.val_years),
        holdout_years=_parse_years(args.holdout_years),
    )
    report = run_evaluation_protocol(
        df=df,
        train_idx=split.train_idx,
        val_idx=split.val_idx,
        holdout_idx=split.holdout_idx,
        target=args.target,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        selection_metric=args.selection_metric,
        patience=args.patience,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        run_kfold_control=args.kfold_control,
        register_model=args.register_model,
        tokenizer_dir=args.tokenizer_dir,
        tracking_uri=args.tracking_uri,
        model_registry_name=args.model_registry_name,
        out_dir=args.out_dir,
    )
    summary = {
        "splits": report["splits"],
        "models": {
            name: {
                "tau_star": entry["tau_star"],
                "holdout_f1_macro": entry["holdout_metrics"]["f1_macro"],
                "f1_ci_95": entry["bootstrap_ci_95"]["f1_macro"],
            }
            for name, entry in report["models"].items()
        },
        "registry": report.get("registry"),
        "out_dir": str(args.out_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
