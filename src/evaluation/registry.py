"""Local MLflow 3.x Model Registry helper with 3-layer analytical @champion gate (FEAT-005 S6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AnalyticalGateCriteria:
    """Thresholds governing @candidate -> @champion promotion."""

    max_score_diff_allowed: float = 1e-3
    max_f1_diff_allowed: float = 0.002
    require_beat_dummy: bool = True
    require_positive_recall: bool = True
    require_pr_auc_above_prevalence: bool = True
    require_non_inferior_baselines: tuple[str, ...] = ("tfidf_lr", "random_forest")
    require_beat_or_match_champion: bool = True


def _ensure_registered_model(client: Any, model_name: str) -> None:
    try:
        client.get_registered_model(model_name)
    except Exception:
        client.create_registered_model(model_name)


def _get_prior_champion_f1(client: Any, model_name: str) -> float | None:
    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
    except Exception:
        return None
    tags = getattr(champion, "tags", None) or {}
    raw_f1 = tags.get("holdout_f1_macro")
    if raw_f1 is None:
        return None
    try:
        return float(raw_f1)
    except (TypeError, ValueError):
        return None


def evaluate_promotion_gate(
    parity_report: dict[str, float],
    holdout_metrics: dict[str, float] | None,
    delta_cis: dict[str, dict[str, float]] | None,
    prevalence: float,
    prior_champion_f1: float | None = None,
    criteria: AnalyticalGateCriteria | None = None,
) -> tuple[bool, list[str], dict[str, bool]]:
    """Evaluate 3-layer promotion gate: parity, analytical sanity, and non-inferiority."""
    cfg = criteria or AnalyticalGateCriteria()
    reasons: list[str] = []

    max_score_diff = float(parity_report.get("max_abs_score_diff", float("inf")))
    abs_f1_diff = float(parity_report.get("abs_diff_macro_f1", float("inf")))

    # Layer 1: Technical serving parity
    if max_score_diff > cfg.max_score_diff_allowed:
        reasons.append(
            f"parity_max_abs_score_diff={max_score_diff:.6g} > {cfg.max_score_diff_allowed:.6g}"
        )
    if abs_f1_diff > cfg.max_f1_diff_allowed:
        reasons.append(
            f"parity_abs_diff_macro_f1={abs_f1_diff:.6g} > {cfg.max_f1_diff_allowed:.6g}"
        )

    deltas = delta_cis or {}
    strict_beats_tfidf = float(deltas.get("tfidf_lr", {}).get("ci_low", -1.0)) > 0.0
    strict_beats_rf = float(deltas.get("random_forest", {}).get("ci_low", -1.0)) > 0.0
    flags = {
        "strict_beats_tfidf": strict_beats_tfidf,
        "strict_beats_rf": strict_beats_rf,
    }

    if holdout_metrics is not None:
        # Layer 2: Analytical sanity against collapsed or uninformative model
        if cfg.require_beat_dummy and "dummy" in deltas:
            dummy_ci_low = float(deltas["dummy"]["ci_low"])
            if dummy_ci_low <= 0.0:
                reasons.append(f"sanity_delta_vs_dummy_ci_low={dummy_ci_low:.4f} <= 0.0")

        recall_pos = float(holdout_metrics.get("recall_pos", 0.0))
        if cfg.require_positive_recall and recall_pos <= 0.0:
            reasons.append(f"sanity_recall_pos={recall_pos:.4f} <= 0.0")

        pr_auc = float(holdout_metrics.get("pr_auc", 0.0))
        if cfg.require_pr_auc_above_prevalence and pr_auc <= float(prevalence):
            reasons.append(f"sanity_pr_auc={pr_auc:.4f} <= prevalence={float(prevalence):.4f}")

        # Layer 3: Non-inferiority vs classical baselines & prior @champion
        for baseline in cfg.require_non_inferior_baselines:
            if baseline in deltas:
                ci_high = float(deltas[baseline]["ci_high"])
                if ci_high < 0.0:
                    reasons.append(
                        f"non_inferiority_{baseline}_ci_high={ci_high:.4f} < 0.0"
                    )

        if (
            cfg.require_beat_or_match_champion
            and prior_champion_f1 is not None
            and float(holdout_metrics.get("f1_macro", 0.0)) < float(prior_champion_f1)
        ):
            reasons.append(
                f"champion_regression_f1_macro={float(holdout_metrics.get('f1_macro', 0.0)):.4f} "
                f"< prior_champion={float(prior_champion_f1):.4f}"
            )

    return len(reasons) == 0, reasons, flags


def register_and_promote_champion(
    client: Any,
    model_name: str,
    run_id: str | None,
    artifact_uri: str,
    parity_report: dict[str, float],
    slim_sha256: str,
    holdout_metrics: dict[str, float] | None = None,
    delta_cis: dict[str, dict[str, float]] | None = None,
    prevalence: float = 0.0,
    decision_threshold: float = 0.5,
    criteria: AnalyticalGateCriteria | None = None,
) -> dict[str, Any]:
    """Register candidate version in MLflow 3.x and promote @champion only if 3-layer gate passes."""
    _ensure_registered_model(client, model_name)
    prior_champion_f1 = _get_prior_champion_f1(client, model_name)

    mv = client.create_model_version(name=model_name, source=artifact_uri, run_id=run_id or None)
    version = str(mv.version)
    client.set_registered_model_alias(model_name, "candidate", version)

    passed, reasons, flags = evaluate_promotion_gate(
        parity_report=parity_report,
        holdout_metrics=holdout_metrics,
        delta_cis=delta_cis,
        prevalence=prevalence,
        prior_champion_f1=prior_champion_f1,
        criteria=criteria,
    )
    promotion_status = "promoted" if passed else "blocked"

    tags: dict[str, str] = {
        "slim_sha256": str(slim_sha256),
        "parity_macro_f1": str(parity_report.get("f1_macro_srv", "")),
        "max_abs_score_diff": str(parity_report.get("max_abs_score_diff", "")),
        "abs_diff_macro_f1": str(parity_report.get("abs_diff_macro_f1", "")),
        "decision_threshold": str(decision_threshold),
        "promotion_status": promotion_status,
        "promotion_reasons": json.dumps(reasons),
        "strict_beats_tfidf": str(flags["strict_beats_tfidf"]).lower(),
        "strict_beats_rf": str(flags["strict_beats_rf"]).lower(),
    }
    if holdout_metrics is not None:
        tags["holdout_f1_macro"] = str(holdout_metrics.get("f1_macro", ""))
        tags["holdout_recall_pos"] = str(holdout_metrics.get("recall_pos", ""))
        tags["holdout_pr_auc"] = str(holdout_metrics.get("pr_auc", ""))
    if delta_cis is not None:
        for baseline, ci in delta_cis.items():
            tags[f"delta_vs_{baseline}_ci_low"] = str(ci.get("ci_low", ""))
            tags[f"delta_vs_{baseline}_ci_high"] = str(ci.get("ci_high", ""))

    for key, value in tags.items():
        client.set_model_version_tag(model_name, version, key, value)

    if passed:
        client.set_registered_model_alias(model_name, "champion", version)

    return {
        "model_name": model_name,
        "version": version,
        "alias_assigned": "champion" if passed else "candidate",
        "promoted": passed,
        "promotion_status": promotion_status,
        "reasons": reasons,
        "slim_sha256": slim_sha256,
        "prior_champion_f1": prior_champion_f1,
        "flags": flags,
    }
