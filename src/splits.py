"""Canonical corpus loading, deduplication, temporal splits, and parity metrics (FEAT-005 S2)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split


@dataclass(frozen=True)
class TemporalHoldoutBundle:
    """Disjoint chronological indices for train, internal validation, and untouched holdout."""

    train_idx: np.ndarray
    val_idx: np.ndarray
    holdout_idx: np.ndarray
    val_years: tuple[int, ...]
    holdout_years: tuple[int, ...]


def _load_merged_deduplicated_df(
    data_path: Path | str,
    features_path: Path | str | None,
    target: str,
) -> pd.DataFrame:
    data_file = Path(data_path)
    if not data_file.is_file():
        raise FileNotFoundError(f"Required processed file missing at {data_file}.")

    df = pd.read_csv(data_file)
    if features_path is not None:
        feat_file = Path(features_path)
        if not feat_file.is_file():
            raise FileNotFoundError(
                f"Required processed files missing at {data_file} or {feat_file}."
            )
        df_feat = pd.read_csv(feat_file).drop_duplicates(subset=["id"])
        extra_cols = [c for c in df_feat.columns if c != "id" and c not in df.columns]
        merge_cols = ["id", *extra_cols]
        df = df.merge(df_feat[merge_cols], on="id", how="inner")

    df = df.dropna(subset=["texto_original", target]).drop_duplicates(subset=["id"]).copy()
    df[target] = df[target].astype(int)
    return df


def load_deduplicated_corpus(
    data_path: Path | str,
    features_path: Path | str | None = None,
    target: str = "teve_veto",
) -> pd.DataFrame:
    """Load deduplicated corpus and sort deterministically by chronological signature date."""
    df = _load_merged_deduplicated_df(data_path, features_path, target)

    if "signature_date" in df.columns:
        parsed_dates = pd.to_datetime(df["signature_date"], errors="coerce")
    elif "data" in df.columns:
        parsed_dates = pd.to_datetime(df["data"], dayfirst=True, errors="coerce")
    else:
        parsed_dates = pd.Series(pd.NaT, index=df.index)

    fallback_mask = parsed_dates.isna()
    if fallback_mask.any() and "ano" in df.columns:
        fallback_dates = pd.to_datetime(
            df.loc[fallback_mask, "ano"].astype(int).astype(str) + "-12-31",
            errors="coerce",
        )
        parsed_dates = parsed_dates.fillna(fallback_dates)

    df["signature_date"] = parsed_dates
    df["date_is_fallback"] = fallback_mask
    if "ano" not in df.columns:
        df["ano"] = df["signature_date"].dt.year

    df = df.sort_values(by=["signature_date", "id"], kind="mergesort").reset_index(drop=True)
    return df


def build_temporal_holdout_split(
    df: pd.DataFrame,
    val_years: tuple[int, ...],
    holdout_years: tuple[int, ...],
) -> TemporalHoldoutBundle:
    """Partition corpus chronologically into disjoint train, internal_val, and holdout indices."""
    val_set = set(val_years)
    holdout_set = set(holdout_years)
    if not val_set or not holdout_set:
        raise ValueError("val_years and holdout_years must be non-empty.")
    if val_set & holdout_set or max(val_set) >= min(holdout_set):
        raise ValueError(
            "val_years and holdout_years must not overlap and must be strictly chronological."
        )

    years = (
        pd.to_datetime(df["signature_date"]).dt.year
        if "signature_date" in df.columns
        else df["ano"].astype(int)
    )

    min_val_year = min(val_set)
    train_idx = np.flatnonzero((years < min_val_year).to_numpy())
    val_idx = np.flatnonzero(years.isin(val_set).to_numpy())
    holdout_idx = np.flatnonzero(years.isin(holdout_set).to_numpy())

    if "id" in df.columns:
        train_ids = set(df.iloc[train_idx]["id"])
        val_ids = set(df.iloc[val_idx]["id"])
        hold_ids = set(df.iloc[holdout_idx]["id"])
        if not train_ids.isdisjoint(val_ids) or not hold_ids.isdisjoint(train_ids | val_ids):
            raise ValueError("Temporal split partitions must have zero ID overlap.")

    if "signature_date" in df.columns and len(train_idx) and len(val_idx) and len(holdout_idx):
        max_train = df.iloc[train_idx]["signature_date"].max()
        min_val = df.iloc[val_idx]["signature_date"].min()
        max_val = df.iloc[val_idx]["signature_date"].max()
        min_hold = df.iloc[holdout_idx]["signature_date"].min()
        if not (max_train < min_val <= max_val < min_hold):
            raise ValueError("Signature dates violate strict chronological split ordering.")

    return TemporalHoldoutBundle(
        train_idx=train_idx,
        val_idx=val_idx,
        holdout_idx=holdout_idx,
        val_years=tuple(sorted(val_set)),
        holdout_years=tuple(sorted(holdout_set)),
    )


def build_stratified_kfold_splits(
    df: pd.DataFrame,
    target: str = "teve_veto",
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build deterministic stratified K-fold index pairs for random-split optimism control."""
    y = df[target].to_numpy(dtype=np.int64)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(train_idx, val_idx) for train_idx, val_idx in splitter.split(np.zeros(len(df)), y)]


def build_legacy_train_val_split(
    data_path: Path | str,
    features_path: Path | str,
    target: str = "teve_veto",
    seed: int = 42,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Reproduce the exact deduplicated random split used in v0.2.0 QG6."""
    df = _load_merged_deduplicated_df(data_path, features_path, target)
    texts = df["texto_original"].tolist()
    labels = df[target].to_numpy(dtype=np.int64)
    class_counts = np.bincount(labels, minlength=2)
    can_stratify = len(np.unique(labels)) > 1 and np.min(class_counts) >= 2

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=seed,
        stratify=labels if can_stratify else None,
    )
    return train_texts, val_texts, train_labels, val_labels


def build_legacy_validation_split(
    data_path: Path | str,
    features_path: Path | str,
    target: str = "teve_veto",
    seed: int = 42,
) -> tuple[list[str], np.ndarray]:
    """Return the exact validation texts and labels used in v0.2.0 QG6 parity checks."""
    _, val_texts, _, val_labels = build_legacy_train_val_split(
        data_path=data_path,
        features_path=features_path,
        target=target,
        seed=seed,
    )
    return val_texts, val_labels


def compute_parity_report(
    y_true: np.ndarray,
    scores_ref: np.ndarray,
    scores_srv: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compare reference and serving positive-class score vectors at sample level."""
    ref_arr = np.asarray(scores_ref, dtype=np.float64)
    srv_arr = np.asarray(scores_srv, dtype=np.float64)
    y_arr = np.asarray(y_true, dtype=np.int64)

    if ref_arr.shape != srv_arr.shape or ref_arr.shape != y_arr.shape:
        raise ValueError("y_true, scores_ref, and scores_srv must share identical 1D shapes.")

    abs_diffs = np.abs(ref_arr - srv_arr)
    f1_ref = float(f1_score(y_arr, ref_arr >= threshold, average="macro", zero_division=0))
    f1_srv = float(f1_score(y_arr, srv_arr >= threshold, average="macro", zero_division=0))

    return {
        "max_abs_score_diff": float(np.max(abs_diffs)) if len(abs_diffs) else 0.0,
        "mean_abs_score_diff": float(np.mean(abs_diffs)) if len(abs_diffs) else 0.0,
        "f1_macro_ref": f1_ref,
        "f1_macro_srv": f1_srv,
        "abs_diff_macro_f1": float(abs(f1_ref - f1_srv)),
    }


def audit_corpus_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Audit duplicate IDs, (numero, ano) pairs, and normalized-text SHA-256 collisions (FR02)."""
    dup_ids = int(df.duplicated(subset=["id"]).sum()) if "id" in df.columns else 0
    if {"numero", "ano"}.issubset(df.columns):
        dup_num_ano = int(df.duplicated(subset=["numero", "ano"]).sum())
    else:
        dup_num_ano = 0

    dup_hashes = 0
    unique_hashes = 0
    if "texto_original" in df.columns:
        hashes = [
            hashlib.sha256(
                re.sub(r"\s+", " ", str(txt).strip().lower()).encode("utf-8")
            ).hexdigest()
            for txt in df["texto_original"].fillna("").tolist()
        ]
        unique_hashes = len(set(hashes))
        dup_hashes = len(hashes) - unique_hashes

    return {
        "total_rows": int(len(df)),
        "duplicate_ids": dup_ids,
        "duplicate_numero_ano": dup_num_ano,
        "duplicate_text_sha256": dup_hashes,
        "unique_text_sha256": unique_hashes,
    }
