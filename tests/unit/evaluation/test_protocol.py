"""Unit tests for unbiased trainer, analytical MLflow registry gate, and protocol orchestrator (FEAT-005 S6)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

import src.train_legislabl_bert as bert_mod
from src.evaluation.protocol import (
    run_evaluation_protocol,
    run_kfold_baselines_control,
    validate_disjoint_splits,
)
from src.evaluation.registry import (
    AnalyticalGateCriteria,
    evaluate_promotion_gate,
    register_and_promote_champion,
)
from src.train_legislabl_bert import FineTuningResult, predict_texts, run_fine_tuning


class _DummyRunInfo:
    run_id = "run-abc-123"


class _DummyActiveRun:
    info = _DummyRunInfo()

    def __enter__(self) -> _DummyActiveRun:
        return self

    def __exit__(self, *args: Any) -> None:
        pass


@dataclass
class _FakeModelVersion:
    name: str
    version: str
    source: str
    run_id: str
    tags: dict[str, str]


class _FakeMlflowClient:
    """In-memory fake matching MLflow 3.x MlflowClient registry API."""

    def __init__(self, prior_champion_f1: float | None = None) -> None:
        self.registered_models: set[str] = set()
        self.versions: dict[tuple[str, str], _FakeModelVersion] = {}
        self.aliases: dict[tuple[str, str], str] = {}
        self.next_version = 1

        if prior_champion_f1 is not None:
            model_name = "legislabert-veto"
            self.registered_models.add(model_name)
            mv = _FakeModelVersion(
                name=model_name,
                version="1",
                source="runs:/old/model",
                run_id="old-run",
                tags={"holdout_f1_macro": str(prior_champion_f1)},
            )
            self.versions[(model_name, "1")] = mv
            self.aliases[(model_name, "champion")] = "1"
            self.next_version = 2

    def get_registered_model(self, name: str) -> dict[str, str]:
        if name not in self.registered_models:
            raise RuntimeError(f"Model {name} not found")
        return {"name": name}

    def create_registered_model(self, name: str) -> dict[str, str]:
        self.registered_models.add(name)
        return {"name": name}

    def get_model_version_by_alias(self, name: str, alias: str) -> _FakeModelVersion:
        version = self.aliases.get((name, alias))
        if version is None:
            raise RuntimeError(f"Alias @{alias} not found for {name}")
        return self.versions[(name, version)]

    def create_model_version(self, name: str, source: str, run_id: str) -> _FakeModelVersion:
        ver = str(self.next_version)
        self.next_version += 1
        mv = _FakeModelVersion(name=name, version=ver, source=source, run_id=run_id, tags={})
        self.versions[(name, ver)] = mv
        return mv

    def set_model_version_tag(self, name: str, version: str, key: str, value: str) -> None:
        self.versions[(name, version)].tags[key] = str(value)

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[(name, alias)] = str(version)


def _patch_mlflow_and_hf(
    monkeypatch: pytest.MonkeyPatch, mock_backbone: Any, mock_tokenizer: Any
) -> dict[str, list[dict[str, Any]]]:
    logged: dict[str, list[dict[str, Any]]] = {"params": [], "metrics": []}
    monkeypatch.setattr(bert_mod.AutoModel, "from_pretrained", lambda *a, **kw: mock_backbone)
    monkeypatch.setattr(bert_mod.AutoTokenizer, "from_pretrained", lambda *a, **kw: mock_tokenizer)
    monkeypatch.setattr(bert_mod.mlflow, "set_tracking_uri", lambda *a, **kw: None)
    monkeypatch.setattr(bert_mod.mlflow, "set_experiment", lambda *a, **kw: None)
    monkeypatch.setattr(bert_mod.mlflow, "start_run", lambda *a, **kw: _DummyActiveRun())
    monkeypatch.setattr(
        bert_mod.mlflow, "log_params", lambda params: logged["params"].append(dict(params))
    )
    monkeypatch.setattr(
        bert_mod.mlflow,
        "log_metrics",
        lambda metrics, step=None: logged["metrics"].append({"step": step, **metrics}),
    )
    monkeypatch.setattr(bert_mod.mlflow, "log_artifact", lambda *a, **kw: None)
    return logged


def test_unbiased_continuous_early_stopping_and_patience(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    mock_backbone: Any,
    mock_tokenizer: Any,
) -> None:
    """TC16 (I5): Select checkpoint by continuous val_loss/val_pr_auc, not noisy val_f1_macro."""
    logged = _patch_mlflow_and_hf(monkeypatch, mock_backbone, mock_tokenizer)

    epoch_sequence = [
        {
            "loss": 0.40,
            "pr_auc": 0.70,
            "f1_macro": 0.60,
            "accuracy": 0.6,
            "balanced_accuracy": 0.6,
            "precision_veto": 0.6,
            "recall_veto": 0.6,
        },
        {
            "loss": 0.55,
            "pr_auc": 0.65,
            "f1_macro": 0.95,
            "accuracy": 0.95,
            "balanced_accuracy": 0.95,
            "precision_veto": 0.95,
            "recall_veto": 0.95,
        },
        {
            "loss": 0.60,
            "pr_auc": 0.60,
            "f1_macro": 0.50,
            "accuracy": 0.5,
            "balanced_accuracy": 0.5,
            "precision_veto": 0.5,
            "recall_veto": 0.5,
        },
        {
            "loss": 0.70,
            "pr_auc": 0.50,
            "f1_macro": 0.40,
            "accuracy": 0.4,
            "balanced_accuracy": 0.4,
            "precision_veto": 0.4,
            "recall_veto": 0.4,
        },
    ]
    call_idx = {"n": 0}

    def _fake_eval(model: Any, dataloader: Any, criterion: Any, device: Any):
        idx = call_idx["n"]
        call_idx["n"] += 1
        return epoch_sequence[idx], [0, 1, 0, 1], [0, 1, 0, 1]

    monkeypatch.setattr(bert_mod, "evaluate", _fake_eval)

    train_texts = [f"Art. {i} Texto treino" for i in range(6)]
    train_labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    val_texts = [f"Art. {i} Texto validacao" for i in range(4)]
    val_labels = np.array([0, 1, 0, 1], dtype=np.int64)

    result = run_fine_tuning(
        train_texts=train_texts,
        val_texts=val_texts,
        train_labels=train_labels,
        val_labels=val_labels,
        model_name="mock-bertimbau",
        epochs=4,
        batch_size=2,
        grad_accum_steps=1,
        selection_metric="val_loss",
        patience=1,
        save_dir=str(tmp_path / "models"),
        return_details=True,
    )

    assert isinstance(result, FineTuningResult)
    assert result.best_epoch == 1
    assert result.best_val_loss == pytest.approx(0.40)
    assert result.best_f1_macro == pytest.approx(0.60)
    assert result.stopped_early is True
    assert call_idx["n"] == 2
    assert result.val_scores.shape == (4,)
    assert np.all((result.val_scores >= 0.0) & (result.val_scores <= 1.0))
    if torch.cuda.is_available():
        assert result.peak_cuda_vram_mb > 0.0
    else:
        assert result.peak_cuda_vram_mb == 0.0
    assert result.run_id == "run-abc-123"
    assert any("peak_cuda_vram_mb" in entry for entry in logged["metrics"])

    ckpt = torch.load(result.best_model_path, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 1
    assert ckpt["metrics"]["f1_macro"] == pytest.approx(0.60)

    # Test val_pr_auc selection mode (higher is better)
    pr_sequence = [
        {
            "loss": 0.45,
            "pr_auc": 0.55,
            "f1_macro": 0.50,
            "accuracy": 0.5,
            "balanced_accuracy": 0.5,
            "precision_veto": 0.5,
            "recall_veto": 0.5,
        },
        {
            "loss": 0.65,
            "pr_auc": 0.88,
            "f1_macro": 0.72,
            "accuracy": 0.7,
            "balanced_accuracy": 0.7,
            "precision_veto": 0.7,
            "recall_veto": 0.7,
        },
        {
            "loss": 0.70,
            "pr_auc": 0.80,
            "f1_macro": 0.60,
            "accuracy": 0.6,
            "balanced_accuracy": 0.6,
            "precision_veto": 0.6,
            "recall_veto": 0.6,
        },
    ]
    pr_idx = {"n": 0}

    def _fake_eval_pr(model: Any, dataloader: Any, criterion: Any, device: Any):
        idx = pr_idx["n"]
        pr_idx["n"] += 1
        return pr_sequence[idx], [0, 1, 0, 1], [0, 1, 0, 1]

    monkeypatch.setattr(bert_mod, "evaluate", _fake_eval_pr)

    res_pr = run_fine_tuning(
        train_texts=train_texts,
        val_texts=val_texts,
        train_labels=train_labels,
        val_labels=val_labels,
        model_name="mock-bertimbau",
        epochs=3,
        batch_size=2,
        grad_accum_steps=1,
        selection_metric="val_pr_auc",
        patience=2,
        save_dir=str(tmp_path / "models_pr"),
        return_details=True,
    )
    assert res_pr.best_epoch == 2
    assert res_pr.best_val_pr_auc == pytest.approx(0.88)
    assert res_pr.stopped_early is False

    # Test predict_texts helper returns probs, token counts, and truncation flags
    probs, tok_counts, trunc_flags = predict_texts(
        checkpoint_path=result.best_model_path,
        texts=["Art. 1o Curto", "Art. 2o " + ("palavra " * 30)],
        tokenizer_dir_or_name="mock-bertimbau",
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert probs.shape == (2,)
    assert tok_counts.shape == (2,)
    assert trunc_flags.shape == (2,)
    assert trunc_flags.dtype == bool

    with pytest.raises(ValueError, match="selection_metric"):
        run_fine_tuning(
            train_texts=train_texts,
            val_texts=val_texts,
            train_labels=train_labels,
            val_labels=val_labels,
            selection_metric="val_f1_macro",
        )


def _make_temporal_df() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    rows: list[dict[str, Any]] = []
    years = ([2018] * 8) + ([2019] * 8) + ([2022] * 6) + ([2023] * 6) + ([2024] * 6) + ([2025] * 6)
    for i, yr in enumerate(years):
        label = 1 if i % 2 == 0 else 0
        txt = (
            f"Art. {i} Dispoe sobre credito extraordinario e veto orcamentario."
            if label == 1
            else f"Art. {i} Altera programa regular administrativo sem restricao."
        )
        rows.append(
            {
                "id": f"mp-{i:03d}",
                "ano": yr,
                "signature_date": f"{yr}-06-{(i % 20) + 1:02d}",
                "texto_original": txt,
                "source_tier": "camara_plv" if i % 3 != 0 else "camara_rdf",
                "teve_veto": label,
                "char_count": int(len(txt)),
                "word_count": int(len(txt.split())),
                "n_artigos": int(rng.integers(1, 5) + label * 2),
                "n_paragrafos": int(rng.integers(0, 4) + label),
                "has_plv": int(i % 3 != 0),
                "n_pareceres": int(rng.integers(1, 4)),
                "page_count": int(rng.integers(1, 10) + label * 3),
            }
        )
    df = pd.DataFrame(rows)
    train_idx = np.flatnonzero(df["ano"] < 2022)
    val_idx = np.flatnonzero(df["ano"].isin([2022, 2023]))
    holdout_idx = np.flatnonzero(df["ano"].isin([2024, 2025]))
    return df, train_idx, val_idx, holdout_idx


def test_run_evaluation_protocol_holdout_guard_and_end_to_end(tmp_path: Path) -> None:
    """TC17 (I5): Reject overlapping splits and orchestrate full holdout evaluation + k-fold control."""
    df, train_idx, val_idx, holdout_idx = _make_temporal_df()

    with pytest.raises(ValueError, match="overlap"):
        validate_disjoint_splits(train_idx, np.append(val_idx, holdout_idx[0]), holdout_idx)

    with pytest.raises(ValueError, match="overlap"):
        run_evaluation_protocol(
            df=df,
            train_idx=train_idx,
            val_idx=np.append(val_idx, holdout_idx[0]),
            holdout_idx=holdout_idx,
            out_dir=tmp_path / "bad_run",
        )

    bert_calls = {"n": 0}

    def _fake_bert_runner(
        train_texts: list[str],
        val_texts: list[str],
        train_labels: np.ndarray,
        val_labels: np.ndarray,
        holdout_texts: list[str],
        holdout_labels: np.ndarray,
    ) -> dict[str, Any]:
        bert_calls["n"] += 1
        val_scores = np.where(val_labels == 1, 0.85, 0.15).astype(np.float64)
        hold_scores = np.where(holdout_labels == 1, 0.82, 0.18).astype(np.float64)
        return {
            "val_scores": val_scores,
            "holdout_scores": hold_scores,
            "token_counts": np.full(len(holdout_texts), 600, dtype=np.int64),
            "truncated_flags": np.ones(len(holdout_texts), dtype=bool),
            "best_epoch": 2,
            "best_val_loss": 0.35,
            "best_val_pr_auc": 0.90,
            "peak_cuda_vram_mb": 1450.5,
            "best_model_path": str(tmp_path / "fake_best.pt"),
            "run_id": "bert-run-1",
            "stopped_early": True,
        }

    report = run_evaluation_protocol(
        df=df,
        train_idx=train_idx,
        val_idx=val_idx,
        holdout_idx=holdout_idx,
        target="teve_veto",
        n_bootstrap=100,
        seed=42,
        run_kfold_control=True,
        kfold_n_splits=3,
        out_dir=tmp_path / "eval_out",
        log_to_mlflow=False,
        bert_runner=_fake_bert_runner,
    )

    assert bert_calls["n"] == 1
    assert set(report["models"].keys()) == {"dummy", "tfidf_lr", "random_forest", "legislabert"}
    for model_name, entry in report["models"].items():
        assert 0.05 <= entry["tau_star"] <= 0.95
        assert set(entry["holdout_metrics"].keys()) >= {
            "f1_macro",
            "recall_pos",
            "precision_pos",
            "pr_auc",
            "balanced_accuracy",
        }
        assert set(entry["bootstrap_ci_95"].keys()) >= {
            "f1_macro",
            "recall_pos",
            "precision_pos",
            "pr_auc",
            "balanced_accuracy",
        }
        ci = entry["bootstrap_ci_95"]["f1_macro"]
        assert ci["ci_low"] <= ci["point"] <= ci["ci_high"]

    assert set(report["paired_comparisons"].keys()) == {"dummy", "tfidf_lr", "random_forest"}
    for baseline_name, comp in report["paired_comparisons"].items():
        assert "delta_f1_macro_ci_95" in comp
        assert "mcnemar" in comp
        assert comp["mcnemar"]["p_value"] >= 0.0

    assert report["models"]["legislabert"]["peak_cuda_vram_mb"] == pytest.approx(1450.5)
    assert "by_source_tier" in report["error_analysis"]
    assert report["error_analysis"]["by_truncated"]["true"]["n"] == len(holdout_idx)

    assert "kfold_control" in report
    assert set(report["kfold_control"].keys()) == {"dummy", "tfidf_lr", "random_forest"}
    assert (tmp_path / "eval_out" / "evaluation_report.json").is_file()

    loaded = json.loads(
        (tmp_path / "eval_out" / "evaluation_report.json").read_text(encoding="utf-8")
    )
    assert loaded["models"]["legislabert"]["best_epoch"] == 2

    # Direct check of classical k-fold helper
    kf_summary = run_kfold_baselines_control(df, target="teve_veto", n_splits=3, seed=42)
    assert set(kf_summary.keys()) == {"dummy", "tfidf_lr", "random_forest"}


def test_mlflow_registry_analytical_three_layer_gate() -> None:
    """TC18 (FR06): Enforce parity, sanity, non-inferiority, and prior @champion checks."""
    passing_parity = {
        "f1_macro_srv": 0.78,
        "max_abs_score_diff": 1e-4,
        "abs_diff_macro_f1": 0.0,
    }
    failing_parity = {
        "f1_macro_srv": 0.50,
        "max_abs_score_diff": 0.25,
        "abs_diff_macro_f1": 0.28,
    }
    good_holdout = {
        "f1_macro": 0.78,
        "recall_pos": 0.75,
        "precision_pos": 0.80,
        "pr_auc": 0.85,
    }
    good_deltas = {
        "dummy": {"point": 0.35, "ci_low": 0.15, "ci_high": 0.55},
        "tfidf_lr": {"point": 0.04, "ci_low": -0.05, "ci_high": 0.13},
        "random_forest": {"point": 0.02, "ci_low": -0.07, "ci_high": 0.11},
    }

    # 1. Promoted with no prior champion
    client1 = _FakeMlflowClient(prior_champion_f1=None)
    res1 = register_and_promote_champion(
        client=client1,
        model_name="legislabert-veto",
        run_id="run-1",
        artifact_uri="runs:/run-1/slim",
        parity_report=passing_parity,
        slim_sha256="sha-111",
        holdout_metrics=good_holdout,
        delta_cis=good_deltas,
        prevalence=0.30,
        decision_threshold=0.45,
    )
    assert res1["promoted"] is True
    assert res1["promotion_status"] == "promoted"
    assert client1.aliases[("legislabert-veto", "candidate")] == res1["version"]
    assert client1.aliases[("legislabert-veto", "champion")] == res1["version"]
    tags1 = client1.versions[("legislabert-veto", res1["version"])].tags
    assert tags1["slim_sha256"] == "sha-111"
    assert tags1["parity_macro_f1"] == "0.78"
    assert tags1["max_abs_score_diff"] == "0.0001"
    assert tags1["strict_beats_tfidf"] == "false"

    # Test run_id=None handling when log_to_mlflow=False
    res_no_run = register_and_promote_champion(
        client=client1,
        model_name="legislabert-veto",
        run_id=None,
        artifact_uri="runs:/local/slim",
        parity_report=passing_parity,
        slim_sha256="sha-local",
        holdout_metrics=good_holdout,
        delta_cis=good_deltas,
        prevalence=0.30,
    )
    assert res_no_run["promoted"] is True
    assert client1.versions[("legislabert-veto", res_no_run["version"])].run_id is None

    # 2. Blocked on technical parity failure
    client2 = _FakeMlflowClient(prior_champion_f1=None)
    res2 = register_and_promote_champion(
        client=client2,
        model_name="legislabert-veto",
        run_id="run-2",
        artifact_uri="runs:/run-2/slim",
        parity_report=failing_parity,
        slim_sha256="sha-222",
        holdout_metrics=good_holdout,
        delta_cis=good_deltas,
        prevalence=0.30,
    )
    assert res2["promoted"] is False
    assert res2["promotion_status"] == "blocked"
    assert client2.aliases[("legislabert-veto", "candidate")] == res2["version"]
    assert ("legislabert-veto", "champion") not in client2.aliases
    assert any("parity" in r.lower() or "score" in r.lower() for r in res2["reasons"])

    # 3. Blocked on analytical sanity failure (collapsed recall / PR-AUC / Dummy)
    passed3, reasons3, _ = evaluate_promotion_gate(
        parity_report=passing_parity,
        holdout_metrics={"f1_macro": 0.40, "recall_pos": 0.0, "pr_auc": 0.25},
        delta_cis={
            "dummy": {"point": 0.0, "ci_low": -0.05, "ci_high": 0.05},
            "tfidf_lr": {"point": -0.10, "ci_low": -0.20, "ci_high": 0.01},
        },
        prevalence=0.30,
        criteria=AnalyticalGateCriteria(),
    )
    assert passed3 is False
    assert len(reasons3) == 3

    # 4. Blocked on inferiority vs TF-IDF+LR baseline
    inferior_deltas = {
        "dummy": {"point": 0.20, "ci_low": 0.05, "ci_high": 0.35},
        "tfidf_lr": {"point": -0.18, "ci_low": -0.30, "ci_high": -0.02},
        "random_forest": {"point": 0.01, "ci_low": -0.05, "ci_high": 0.08},
    }
    passed4, reasons4, _ = evaluate_promotion_gate(
        parity_report=passing_parity,
        holdout_metrics=good_holdout,
        delta_cis=inferior_deltas,
        prevalence=0.30,
    )
    assert passed4 is False
    assert any("tfidf_lr" in r for r in reasons4)

    # 5. Regression vs prior @champion blocks; improvement promotes
    client5 = _FakeMlflowClient(prior_champion_f1=0.80)
    res5_block = register_and_promote_champion(
        client=client5,
        model_name="legislabert-veto",
        run_id="run-5a",
        artifact_uri="runs:/run-5a/slim",
        parity_report=passing_parity,
        slim_sha256="sha-555a",
        holdout_metrics={**good_holdout, "f1_macro": 0.72},
        delta_cis=good_deltas,
        prevalence=0.30,
    )
    assert res5_block["promoted"] is False
    assert client5.aliases[("legislabert-veto", "champion")] == "1"
    assert any("champion" in r.lower() for r in res5_block["reasons"])

    res5_promo = register_and_promote_champion(
        client=client5,
        model_name="legislabert-veto",
        run_id="run-5b",
        artifact_uri="runs:/run-5b/slim",
        parity_report=passing_parity,
        slim_sha256="sha-555b",
        holdout_metrics={**good_holdout, "f1_macro": 0.85},
        delta_cis={
            **good_deltas,
            "tfidf_lr": {"point": 0.12, "ci_low": 0.03, "ci_high": 0.21},
        },
        prevalence=0.30,
    )
    assert res5_promo["promoted"] is True
    assert client5.aliases[("legislabert-veto", "champion")] == res5_promo["version"]
    assert res5_promo["flags"]["strict_beats_tfidf"] is True


def test_protocol_register_mlflow_and_verify_slim_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cover empty-split guard, integrated register_model, MLflow logging, and slim parity."""
    import src.evaluation.protocol as proto_mod
    import src.serving.app as serving_app_mod
    import src.serving.export as export_mod
    import src.serving.settings as serving_settings_mod

    df, train_idx, val_idx, holdout_idx = _make_temporal_df()

    with pytest.raises(ValueError, match="non-empty"):
        validate_disjoint_splits([], val_idx, holdout_idx)

    # Test verify_slim_serving_parity with a minimal fake TestClient
    slim_file = tmp_path / "slim_teve_veto.pt"
    slim_file.write_bytes(b"fake-slim-checkpoint-bytes")

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeTestClient:
        def __init__(self, app: Any) -> None:
            self.app = app

        def __enter__(self) -> _FakeTestClient:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def get(self, path: str) -> _FakeResp:
            return _FakeResp(200, {"status": "ok"})

        def post(self, path: str, json: dict[str, Any]) -> _FakeResp:
            preds = [
                {"label": 1 if i % 2 == 0 else 0, "score_positive": 0.85 if i % 2 == 0 else 0.15}
                for i, _ in enumerate(json["texts"])
            ]
            return _FakeResp(200, {"predictions": preds})

    import fastapi.testclient as fastapi_tc
    import torch

    monkeypatch.setattr(fastapi_tc, "TestClient", _FakeTestClient)
    monkeypatch.setattr(torch, "load", lambda *a, **kw: {"sha256_of_source": "src-sha"})
    monkeypatch.setattr(serving_app_mod, "create_app", lambda settings: object())
    monkeypatch.setattr(serving_settings_mod, "Settings", lambda **kw: kw)

    val_labels = np.array([1, 0, 1, 0], dtype=np.int64)
    ref_scores = np.array([0.85, 0.15, 0.85, 0.15], dtype=np.float64)
    parity, sha = proto_mod.verify_slim_serving_parity(
        slim_checkpoint_path=slim_file,
        tokenizer_dir=tmp_path,
        val_texts=["a", "b", "c", "d"],
        val_labels=val_labels,
        reference_scores=ref_scores,
        threshold=0.5,
    )
    assert parity["max_abs_score_diff"] == pytest.approx(0.0)
    assert len(sha) == 64

    # Test run_evaluation_protocol with register_model=True and log_to_mlflow=True (mocked)
    fake_client = _FakeMlflowClient(prior_champion_f1=None)
    monkeypatch.setattr(proto_mod, "MlflowClient", lambda **kw: fake_client)
    monkeypatch.setattr(proto_mod.mlflow, "set_tracking_uri", lambda *a, **kw: None)
    monkeypatch.setattr(proto_mod.mlflow, "set_experiment", lambda *a, **kw: None)
    monkeypatch.setattr(proto_mod.mlflow, "start_run", lambda *a, **kw: _DummyActiveRun())
    monkeypatch.setattr(proto_mod.mlflow, "log_params", lambda *a, **kw: None)
    monkeypatch.setattr(proto_mod.mlflow, "log_metrics", lambda *a, **kw: None)
    monkeypatch.setattr(proto_mod.mlflow, "log_artifact", lambda *a, **kw: None)
    monkeypatch.setattr(
        export_mod,
        "export_slim_checkpoint",
        lambda src, dst, target: Path(dst).write_bytes(b"slim-bytes") and Path(dst),
    )
    monkeypatch.setattr(
        proto_mod,
        "verify_slim_serving_parity",
        lambda **kw: (
            {"f1_macro_srv": 0.90, "max_abs_score_diff": 0.0, "abs_diff_macro_f1": 0.0},
            "deadbeef" * 8,
        ),
    )

    # Exercise _default_bert_runner via mocked run_fine_tuning and predict_texts
    def _mock_run_ft(**kw: Any) -> FineTuningResult:
        return FineTuningResult(
            best_epoch=1,
            best_metric_value=0.30,
            best_f1_macro=0.90,
            best_val_loss=0.30,
            best_val_pr_auc=0.92,
            best_model_path=str(tmp_path / "best.pt"),
            val_scores=np.where(np.asarray(kw["val_labels"]) == 1, 0.90, 0.10),
            peak_cuda_vram_mb=512.0,
            selection_metric="val_loss",
            stopped_early=False,
            run_id="run-default-1",
        )

    def _mock_predict_texts(**kw: Any):
        n = len(kw["texts"])
        hold_y = df.iloc[holdout_idx]["teve_veto"].to_numpy(dtype=np.int64)
        return (
            np.where(hold_y == 1, 0.90, 0.10).astype(np.float64),
            np.full(n, 300, dtype=np.int64),
            np.zeros(n, dtype=bool),
        )

    monkeypatch.setattr(bert_mod, "run_fine_tuning", _mock_run_ft)
    monkeypatch.setattr(bert_mod, "predict_texts", _mock_predict_texts)

    report = run_evaluation_protocol(
        df=df,
        train_idx=train_idx,
        val_idx=val_idx,
        holdout_idx=holdout_idx,
        target="teve_veto",
        n_bootstrap=50,
        seed=42,
        register_model=True,
        log_to_mlflow=True,
        tracking_uri="sqlite:///:memory:",
        out_dir=tmp_path / "reg_out",
    )
    assert "parity" in report
    assert "registry" in report
    assert report["registry"]["model_name"] == "legislabert-veto"
    assert report["models"]["legislabert"]["run_id"] == "run-default-1"
