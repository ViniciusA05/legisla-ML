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
    parser.add_argument(
        "--chunking",
        default="head_tail",
        choices=["head_tail", "structural", "fixed_window"],
    )
    parser.add_argument(
        "--aggregation",
        default="topk",
        choices=["max", "mean", "topk", "lse"],
    )
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--lse-temperature", type=float, default=1.0)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--max-chunks-train", type=int, default=16)
    parser.add_argument("--max-chunks-infer", type=int, default=None)
    return parser.parse_args(argv)


def _derive_model_key(chunking: str, aggregation: str, topk: int) -> str:
    if chunking == "head_tail":
        return "legislabert"
    prefix = "legislabert_hier" if chunking == "structural" else "legislabert_win"
    suffix = f"{aggregation}{topk}" if aggregation == "topk" else aggregation
    return f"{prefix}_{suffix}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunking != "head_tail" and args.register_model:
        raise ValueError(
            "--register-model is disabled for hierarchical/window chunking arms in FEAT-006 "
            "(ADR-0001/ADR-0003 serving parity is defined only for head_tail)."
        )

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

    model_key = _derive_model_key(args.chunking, args.aggregation, args.topk)
    bert_runner = None
    if args.chunking != "head_tail":
        from src.chunking import ChunkConfig
        from src.hierarchical import HierarchicalConfig, make_hierarchical_bert_runner

        hier_config = HierarchicalConfig(
            chunk_config=ChunkConfig(
                strategy=args.chunking,
                window_overlap=args.chunk_overlap,
                max_chunks_train=args.max_chunks_train,
                max_chunks_infer=args.max_chunks_infer,
            ),
            aggregation=args.aggregation,
            topk=args.topk,
            lse_temperature=args.lse_temperature,
        )
        bert_runner = make_hierarchical_bert_runner(
            config=hier_config,
            model_name=args.model_name,
            target=args.target,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            selection_metric=args.selection_metric,
            patience=args.patience,
            save_dir=Path(args.out_dir) / "models",
            seed=args.seed,
            experiment_name="legislabl-bert-v2",
            tracking_uri=args.tracking_uri,
            tokenizer_dir_or_name=args.tokenizer_dir,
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
        bert_runner=bert_runner,
        model_key=model_key,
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
