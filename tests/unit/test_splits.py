"""Unit tests for canonical corpus splitting and parity metrics (FEAT-005 S2 / I2, I4)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.splits import (
    TemporalHoldoutBundle,
    build_legacy_validation_split,
    build_stratified_kfold_splits,
    build_temporal_holdout_split,
    compute_parity_report,
    load_deduplicated_corpus,
)


def _write_legacy_csv_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic CSV pair matching legacy leis_clean/leis_features with duplicate IDs."""
    rows_clean = []
    rows_feat = []
    for i in range(25):
        law_id = f"law-{i:03d}"
        year = 2015 + (i % 12)
        date_str = f"{(i % 28) + 1:02d}/06/{year}" if i % 5 != 0 else None
        rows_clean.append(
            {
                "id": law_id,
                "ano": year,
                "data": date_str,
                "texto_original": f"Art. 1o Texto normativo da proposicao {i} para avaliacao.",
            }
        )
        rows_feat.append({"id": law_id, "teve_veto": 1 if i % 4 == 0 else 0})

    # Inject duplicate IDs as observed in v1/v2 data on disk
    rows_clean.extend(rows_clean[:5])
    rows_feat.extend(rows_feat[:5])

    data_path = tmp_path / "leis_clean.csv"
    feat_path = tmp_path / "leis_features.csv"
    pd.DataFrame(rows_clean).to_csv(data_path, index=False)
    pd.DataFrame(rows_feat).to_csv(feat_path, index=False)
    return data_path, feat_path


def test_load_deduplicated_corpus_and_temporal_holdout_split(tmp_path: Path) -> None:
    """TC04 (I2): Enforce zero ID overlap and strict chronological ordering across partitions."""
    rows = []
    years = [2018, 2019, 2020, 2021, 2022, 2022, 2023, 2023, 2024, 2025, 2026]
    for idx, year in enumerate(years):
        rows.append(
            {
                "id": f"mp-{idx:03d}",
                "ano": year,
                "data": f"15/05/{year}" if idx % 3 != 0 else "",
                "texto_original": f"Art. 1o Conteudo pre-sancao {idx}.",
                "teve_veto": 1 if idx % 3 == 0 else 0,
            }
        )
    # Add duplicate row that must be deduplicated
    rows.append(dict(rows[0]))

    csv_path = tmp_path / "mp_plv_clean.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    df = load_deduplicated_corpus(csv_path, target="teve_veto")
    assert len(df) == len(years)
    assert df["id"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(df["signature_date"])

    bundle = build_temporal_holdout_split(
        df,
        val_years=(2022, 2023),
        holdout_years=(2024, 2025, 2026),
    )
    assert isinstance(bundle, TemporalHoldoutBundle)
    assert len(bundle.train_idx) == 4
    assert len(bundle.val_idx) == 4
    assert len(bundle.holdout_idx) == 3

    train_ids = set(df.iloc[bundle.train_idx]["id"])
    val_ids = set(df.iloc[bundle.val_idx]["id"])
    holdout_ids = set(df.iloc[bundle.holdout_idx]["id"])
    assert train_ids.isdisjoint(val_ids)
    assert holdout_ids.isdisjoint(train_ids | val_ids)

    max_train = df.iloc[bundle.train_idx]["signature_date"].max()
    min_val = df.iloc[bundle.val_idx]["signature_date"].min()
    max_val = df.iloc[bundle.val_idx]["signature_date"].max()
    min_hold = df.iloc[bundle.holdout_idx]["signature_date"].min()
    assert max_train < min_val <= max_val < min_hold

    with pytest.raises(ValueError, match="overlap|chronological"):
        build_temporal_holdout_split(df, val_years=(2023, 2024), holdout_years=(2024, 2025))


def test_build_stratified_kfold_splits_disjoint_and_balanced() -> None:
    """TC05 (I2): Yield 5 disjoint folds covering 100% of IDs with preserved class balance."""
    n_samples = 50
    df = pd.DataFrame(
        {
            "id": [f"mp-{i:03d}" for i in range(n_samples)],
            "teve_veto": [1 if i < 10 else 0 for i in range(n_samples)],
        }
    )

    folds = build_stratified_kfold_splits(df, target="teve_veto", n_splits=5, seed=42)
    assert len(folds) == 5

    seen_val: list[int] = []
    pos_counts: list[int] = []
    for train_idx, val_idx in folds:
        assert set(train_idx).isdisjoint(set(val_idx))
        assert len(train_idx) + len(val_idx) == n_samples
        seen_val.extend(val_idx.tolist())
        pos_counts.append(int(df.iloc[val_idx]["teve_veto"].sum()))

    assert sorted(seen_val) == list(range(n_samples))
    assert max(pos_counts) - min(pos_counts) <= 1


def test_legacy_validation_split_equivalence_and_parity_report(tmp_path: Path) -> None:
    """TC06 (I4): Match legacy v0.2.0 split exactly and compute max_abs_score_diff."""
    data_path, feat_path = _write_legacy_csv_pair(tmp_path)

    df_clean = pd.read_csv(data_path)
    df_feat = pd.read_csv(feat_path)
    merged = (
        df_clean.merge(df_feat[["id", "teve_veto"]], on="id")
        .dropna(subset=["texto_original", "teve_veto"])
        .drop_duplicates(subset=["id"])
    )
    merged["teve_veto"] = merged["teve_veto"].astype(int)
    _, expected_texts, _, expected_labels = train_test_split(
        merged["texto_original"].tolist(),
        merged["teve_veto"].to_numpy(dtype=np.int64),
        test_size=0.2,
        random_state=42,
        stratify=merged["teve_veto"].to_numpy(dtype=np.int64),
    )

    val_texts, val_labels = build_legacy_validation_split(
        data_path, feat_path, target="teve_veto", seed=42
    )
    assert val_texts == expected_texts
    assert np.array_equal(val_labels, expected_labels)

    y_true = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    scores_ref = np.array([0.10, 0.80, 0.25, 0.65, 0.40, 0.90], dtype=np.float64)
    scores_srv = np.array([0.10, 0.80015, 0.25, 0.65005, 0.40, 0.90], dtype=np.float64)

    report = compute_parity_report(y_true, scores_ref, scores_srv, threshold=0.5)
    assert report["max_abs_score_diff"] == pytest.approx(1.5e-4, abs=1e-12)
    assert report["mean_abs_score_diff"] == pytest.approx((1.5e-4 + 0.5e-4) / 6.0, abs=1e-12)
    assert report["abs_diff_macro_f1"] == pytest.approx(0.0, abs=1e-12)


def test_load_deduplicated_corpus_merges_structural_features_without_suffixes(
    tmp_path: Path,
) -> None:
    """Retain structural features and single target column when clean and features CSVs overlap."""
    clean_path = tmp_path / "mp_plv_clean.csv"
    feat_path = tmp_path / "mp_plv_features.csv"

    clean_rows = [
        {
            "id": 1001,
            "ano": 2022,
            "signature_date": "2022-05-10",
            "texto_original": "Art. 1o Texto A.",
            "source_tier": "camara_plv",
            "has_plv": 1,
            "n_pareceres": 2,
            "page_count": 4,
            "teve_veto": 1,
        },
        {
            "id": 1002,
            "ano": 2023,
            "signature_date": "2023-06-15",
            "texto_original": "Art. 1o Texto B.",
            "source_tier": "camara_rdf",
            "has_plv": 0,
            "n_pareceres": 1,
            "page_count": 2,
            "teve_veto": 0,
        },
    ]
    feat_rows = [
        {
            "id": 1001,
            "ano": 2022,
            "char_count": 16,
            "word_count": 4,
            "n_artigos": 1,
            "n_paragrafos": 0,
            "has_plv": 1,
            "n_pareceres": 2,
            "page_count": 4,
            "teve_veto": 1,
        },
        {
            "id": 1002,
            "ano": 2023,
            "char_count": 16,
            "word_count": 4,
            "n_artigos": 1,
            "n_paragrafos": 0,
            "has_plv": 0,
            "n_pareceres": 1,
            "page_count": 2,
            "teve_veto": 0,
        },
        # Duplicate ID row in features file
        {
            "id": 1001,
            "ano": 2022,
            "char_count": 16,
            "word_count": 4,
            "n_artigos": 1,
            "n_paragrafos": 0,
            "has_plv": 1,
            "n_pareceres": 2,
            "page_count": 4,
            "teve_veto": 1,
        },
    ]
    pd.DataFrame(clean_rows).to_csv(clean_path, index=False)
    pd.DataFrame(feat_rows).to_csv(feat_path, index=False)

    df = load_deduplicated_corpus(clean_path, features_path=feat_path, target="teve_veto")
    assert len(df) == 2
    assert "teve_veto" in df.columns
    assert "teve_veto_x" not in df.columns
    assert "teve_veto_y" not in df.columns
    expected_features = {
        "char_count",
        "word_count",
        "n_artigos",
        "n_paragrafos",
        "has_plv",
        "n_pareceres",
        "page_count",
    }
    assert expected_features.issubset(set(df.columns))


def test_temporal_split_year_rollover_inner_join_and_duplicate_audit(tmp_path: Path) -> None:
    """Partition by conversion signature_date across year rollover and audit near-duplicates."""
    from src.splits import audit_corpus_duplicates

    df = pd.DataFrame(
        {
            "id": ["mp-1", "mp-2", "mp-3", "mp-4"],
            "numero": [100, 101, 101, 102],
            "ano": [2020, 2021, 2022, 2023],
            "signature_date": pd.to_datetime(
                ["2020-08-01", "2022-03-15", "2023-05-10", "2024-06-20"]
            ),
            "texto_original": [
                "Art. 1o Texto unico um.",
                "Art. 1o Texto   repetido!",
                "art. 1o texto repetido!",
                "Art. 1o Texto unico quatro.",
            ],
            "teve_veto": [0, 1, 0, 1],
        }
    )

    bundle = build_temporal_holdout_split(
        df,
        val_years=(2022, 2023),
        holdout_years=(2024,),
    )
    assert list(bundle.train_idx) == [0]
    assert list(bundle.val_idx) == [1, 2]
    assert list(bundle.holdout_idx) == [3]

    audit = audit_corpus_duplicates(df)
    assert audit["duplicate_ids"] == 0
    assert audit["duplicate_text_sha256"] == 1
    assert audit["unique_text_sha256"] == 3

    # Inner-join ID filter runs even when features CSV introduces zero extra columns
    clean_p = tmp_path / "clean_same.csv"
    feat_p = tmp_path / "feat_same.csv"
    df[["id", "ano", "signature_date", "texto_original", "teve_veto"]].to_csv(clean_p, index=False)
    df.iloc[:2][["id", "teve_veto"]].to_csv(feat_p, index=False)
    merged = load_deduplicated_corpus(clean_p, features_path=feat_p, target="teve_veto")
    assert set(merged["id"]) == {"mp-1", "mp-2"}
