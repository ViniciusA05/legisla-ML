"""CPU-only chunk census CLI reporting per-split chunking distributions before GPU runs (FR09)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chunking import ChunkConfig, build_chunk_corpus, summarize_chunking  # noqa: E402
from src.splits import build_temporal_holdout_split, load_deduplicated_corpus  # noqa: E402


def _parse_years(raw: str) -> tuple[int, ...]:
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run FEAT-006 CPU-only chunk census across train, internal_val, and holdout."
    )
    parser.add_argument("--data-path", default="data/processed/mp_plv_clean.csv")
    parser.add_argument("--features-path", default="data/processed/mp_plv_features.csv")
    parser.add_argument("--target", default="teve_veto")
    parser.add_argument("--text-col", default="texto_original")
    parser.add_argument("--val-years", default="2022,2023")
    parser.add_argument("--holdout-years", default="2024,2025,2026")
    parser.add_argument("--tokenizer-dir", default=".local/tokenizer")
    parser.add_argument(
        "--strategy",
        default="structural",
        choices=["structural", "fixed_window"],
    )
    parser.add_argument("--content-budget", type=int, default=510)
    parser.add_argument("--chunk-overlap", type=int, default=64)
    parser.add_argument("--max-chunks-train", type=int, default=16)
    parser.add_argument("--max-chunks-infer", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out-path",
        default="reports/feat-006/chunk_census_structural.json",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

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
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    config = ChunkConfig(
        strategy=args.strategy,
        content_budget=args.content_budget,
        window_overlap=args.chunk_overlap,
        max_chunks_train=args.max_chunks_train,
        max_chunks_infer=args.max_chunks_infer,
    )

    splits_map = [
        ("train", split.train_idx, True),
        ("internal_val", split.val_idx, False),
        ("holdout", split.holdout_idx, False),
    ]
    report: dict[str, object] = {
        "strategy": args.strategy,
        "content_budget": args.content_budget,
        "chunk_overlap": args.chunk_overlap,
        "max_chunks_train": args.max_chunks_train,
        "max_chunks_infer": args.max_chunks_infer,
        "splits": {},
    }
    split_summaries: dict[str, dict[str, object]] = {}
    print(
        f"{'split':<14} {'docs':>5} {'chunks':>7} {'p50':>6} {'p95':>6} "
        f"{'max':>5} {'max_tok':>8} {'fb%':>7} {'drop':>6} {'cov%':>7}"
    )
    for name, idx, is_train in splits_map:
        sub_df = df.iloc[idx]
        corpus = build_chunk_corpus(
            sub_df[args.text_col].fillna("").astype(str).tolist(),
            sub_df[args.target].astype(int).tolist(),
            tokenizer,
            config,
            is_train=is_train,
            seed=args.seed,
        )
        summary = summarize_chunking(corpus)
        split_summaries[name] = summary
        cpd = summary["chunks_per_doc"]
        print(
            f"{name:<14} {summary['n_docs']:>5} {summary['n_chunks_total']:>7} "
            f"{cpd['p50']:>6.1f} {cpd['p95']:>6.1f} {cpd['max']:>5} "
            f"{summary['tokens_per_chunk_max']:>8} {summary['fallback_doc_ratio'] * 100:>6.1f}% "
            f"{summary['dropped_chunks_total']:>6} {summary['mean_coverage_ratio'] * 100:>6.1f}%"
        )

    report["splits"] = split_summaries
    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved chunk census report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
