# IMPLEMENTATION — Prescriptive Technical Design & Module Contracts (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Status** | Phase 2 — Verified ([ADR-0005](../../adr/0005-keep-head-tail-champion-and-adaptive-compute.md)) |
| **Designed Against** | `SPEC.md` (`FR01`–`FR11`, `I1`–`I10`, `D1`–`D10`) and `TESTS.md` (`TC01`–`TC34`, `QG1`–`QG8`) |

---

## 1. Repository Module Layout

```text
src/
├── chunking.py                         # NEW: LC 95/1998 segmenter, budgeted packer, ChunkCorpus, census (S1a, S1b, S3; stdlib only)
├── hierarchical.py                     # NEW: logit-margin aggregators, val ablation, runner factory (S2, S4; stdlib + numpy + sklearn)
└── evaluation/
    └── protocol.py                     # MODIFIED (additive): model_key, predictions persistence, compare_variant_reports (S5)

scripts/
├── chunk_census.py                     # NEW: CPU-only chunk census CLI across train/val/holdout (FR09, T09)
└── run_evaluation.py                   # MODIFIED (additive): chunking CLI flags + --register-model fail-fast guard (FR10, FR11)

tests/unit/
├── test_chunking.py                    # NEW: TC01–TC13, TC20–TC23
├── test_hierarchical.py                # NEW: TC14–TC19, TC24–TC26
└── evaluation/
    └── test_protocol.py                # MODIFIED (additive): TC27–TC34

# EXPLICITLY UNTOUCHED (ADR-0001, ADR-0003, I8, I10)
# - src/legislabert.py
# - src/serving/*
# - src/train_legislabl_bert.py
# - src/splits.py
# - src/evaluation/registry.py
# - scripts/verify_parity.py
# - models/slim_teve_veto.pt
```

---

## 2. Typed Module Contracts

### 2.1. `src/chunking.py` (Seams `S1a`, `S1b`, `S3` — Stdlib Only, `NFR08`)

No `torch`, `mlflow`, `pandas`, or `transformers` imports. The tokenizer is duck-typed: any object exposing `encode(text: str, add_special_tokens: bool = False) -> list[int]`.

```python
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

ChunkingStrategy = Literal["structural", "fixed_window"]
StructuralLevel = Literal[0, 1, 2, 3, 4]
UnitKind = Literal["ementa", "artigo", "paragrafo", "inciso", "alinea", "trailer", "fallback"]


@dataclass(frozen=True)
class StructuralUnit:
    """Lossless structural span emitted by the inline LC 95/1998 segmenter."""

    level: StructuralLevel  # 0=ementa/trailer/fallback, 1=artigo, 2=paragrafo, 3=inciso, 4=alinea
    kind: UnitKind
    label: str              # e.g., "Art. 1º", "§ 2º", "Parágrafo único", "I -", "a)", ""
    text: str               # exact whitespace-normalized substring; never empty


@dataclass(frozen=True)
class _ChunkAtom:
    """Internal packable span before merging into final Chunk objects."""

    text: str
    n_tokens: int
    level_summary: str
    fallback_used: bool


@dataclass(frozen=True)
class ChunkConfig:
    """Deterministic chunking and capping configuration."""

    strategy: ChunkingStrategy = "structural"
    content_budget: int = 510       # MAX_LENGTH (512) - 2 special tokens ([CLS], [SEP])
    window_overlap: int = 64        # applied ONLY in word-level sliding-window fallback
    max_chunks_train: int | None = 16
    max_chunks_infer: int | None = None


@dataclass(frozen=True)
class Chunk:
    """Single encodable chunk guaranteed to fit within content_budget."""

    text: str
    n_tokens: int
    chunk_index: int
    level_summary: str      # compact summary of unit kinds/labels inside this chunk
    fallback_used: bool     # True when sliding-window or character fallback produced this chunk


@dataclass(frozen=True)
class ChunkCorpus:
    """Per-split flattened chunk list with strict 1-to-1 document provenance."""

    texts: list[str]
    doc_index: list[int]            # maps chunk k -> document index in the originating split
    labels: list[int]               # inherited binary label doc_labels[doc_index[k]]
    doc_chunk_counts: list[int]     # retained chunks per document
    doc_dropped_counts: list[int]   # dropped chunks per document (0 when uncapped)
    doc_coverage_ratios: list[float]  # retained / total chunks per document (1.0 when uncapped)
    fallback_doc_flags: list[bool]  # True if any chunk of doc d used fallback or fixed_window
    chunk_token_counts: list[int]   # token count per retained chunk (keeps summarize_chunking tokenizer-free)
```

#### Inline LC 95/1998 Regex Grammar (Case-Sensitive, Whitespace-Collapsed Input)

Input is first normalized via `_WHITESPACE_RE = re.compile(r"\s+")` (`_WHITESPACE_RE.sub(" ", text).strip()`). Patterns match strictly at token boundaries without requiring newlines:

- **Article (`level=1`, `kind="artigo"`)**: `r"(?:(?<=^)|(?<=\s))Art\.\s+\d+(?:º|°|\.)?(?:-[A-Z])?\b"` *(strict capital `A`; excludes lowercase `art. 5º` prose references, `TC03`)*.
- **Paragraph (`level=2`, `kind="paragrafo"`)**: `r"(?:(?<=^)|(?<=\s))(?:§\s*\d+(?:º|°|\.)?|Parágrafo\s+único\.?)"`
- **Inciso (`level=3`, `kind="inciso"`)**: `r"(?:(?<=^)|(?<=\s))[IVXLCDM]+\s+[–—-]\s+"`
- **Alínea (`level=4`, `kind="alinea"`)**: `r"(?:(?<=^)|(?<=\s))[a-z]\)\s+"`
- **Trailer (`level=0`, `kind="trailer"`)**: `r"(?:(?<=^)|(?<=\s))(?:Sala\s+das\s+Sessões|ANEXO\b)"` *(matched only after the last operative `Art.` marker, `TC02`)*.

#### Public Functions

```python
def segment_legislative_text(text: str) -> list[StructuralUnit]:
    """Segment whitespace-collapsed Portuguese statutory text into lossless LC 95/1998 units.

    Guarantees:
      - Joining [u.text for u in units] with single spaces equals normalized input (TC05, I3).
      - Text without capitalized 'Art.' yields a single fallback unit (level=0, kind='fallback') (TC06).
    """

def chunk_document(
    text: str,
    tokenizer: Any,
    config: ChunkConfig | None = None,
) -> tuple[list[Chunk], bool]:
    """Pack a single document into encodable chunks (n_tokens <= config.content_budget).

    Returns (chunks, fallback_used). Pure deterministic function (no RNG, no global state; I4).
    Behavior:
      - Short docs (n_tokens <= content_budget) return exactly 1 chunk == normalized text (TC11, I5).
      - strategy='fixed_window' ignores structure and applies word sliding window (TC12).
      - strategy='structural' greedily packs consecutive top-level units; oversize units expand
        recursively (artigo -> paragrafo -> inciso -> alinea); oversize leaves split via word
        sliding window (overlap=window_overlap), with character splitting only for single oversize words (TC08-TC10).
    """

def cap_document_chunks(
    chunks: Sequence[Chunk],
    max_chunks: int | None,
    seed: int,
) -> tuple[list[Chunk], int, float]:
    """Apply deterministic Head/Tail-preserving cap to a document's chunks (FR05, I4).

    If max_chunks is None or len(chunks) <= max_chunks, returns (list(chunks), 0, 1.0).
    Otherwise always keeps chunks[0] and chunks[-1], deterministically samples (max_chunks - 2)
    indices from range(1, len(chunks) - 1) using random.Random(seed), sorts ascending to preserve
    document order, and returns (retained, n_dropped, len(retained) / len(chunks)).
    Raises ValueError if max_chunks < 2 when capping is requested.
    """

def build_chunk_corpus(
    texts: Sequence[str],
    labels: Sequence[int],
    tokenizer: Any,
    config: ChunkConfig,
    *,
    is_train: bool,
    seed: int = 42,
) -> ChunkCorpus:
    """Build a split-isolated ChunkCorpus with inherited document labels and provenance (I1).

    Uses config.max_chunks_train when is_train=True and config.max_chunks_infer when is_train=False.
    Per-document cap seed is derived deterministically from (seed, doc_idx) so docs stay independent.
    Raises ValueError if len(texts) != len(labels).
    """

def summarize_chunking(corpus: ChunkCorpus) -> dict[str, Any]:
    """Return JSON-serializable distribution stats for CPU chunk census and reports (FR09, TC13)."""
```

Exact schema returned by `summarize_chunking(corpus)`:
```json
{
  "n_docs": 0,
  "n_chunks_total": 0,
  "chunks_per_doc": {"min": 0, "p50": 0.0, "p95": 0.0, "max": 0, "mean": 0.0},
  "tokens_per_chunk_max": 0,
  "fallback_doc_ratio": 0.0,
  "dropped_chunks_total": 0,
  "mean_coverage_ratio": 1.0
}
```
*(Sliding-window fallback caps carried overlap to `min(window_overlap, content_budget - word_tokens[end])`, or `0` when `word_tokens[end] > content_budget`, guaranteeing forward progress and preventing duplicate shrinking suffix chunks.)*

---

### 2.2. `src/hierarchical.py` (Seams `S2`, `S4` — Stdlib + `numpy` + `src.evaluation.metrics`, `NFR08`)

Module-level imports: stdlib (`math`, `dataclasses`, `pathlib`, `collections.abc`, `typing`), `numpy`, `src.chunking`, and `src.evaluation.metrics.tune_threshold` *(verified: `src/evaluation/metrics.py` imports only stdlib, `numpy`, and `sklearn.metrics` — zero `torch`, `mlflow`, or `pandas`)*. Heavy ML imports (`AutoTokenizer`, `run_fine_tuning`, `predict_texts`) occur **strictly lazily inside the runner closure**.

```python
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from src.chunking import ChunkConfig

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


def scores_to_margins(scores: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Clip positive-class scores (score_positive) to [eps, 1 - eps] and return logit margins log(s / (1 - s))."""

def aggregate_document_margins(
    margins: np.ndarray,
    method: AggregationMethod = "topk",
    *,
    topk: int = 3,
    lse_temperature: float = 1.0,
) -> float:
    """Aggregate 1D chunk margins into a scalar document margin (parameter-free, I5).

    Raises ValueError on empty margins, unknown method, topk <= 0, or lse_temperature <= 0.
    Uses max-shifted log-sum-exp for 'lse': m_max + tau * log(mean(exp((margins - m_max) / tau))).
    """

def aggregate_chunk_scores(
    chunk_scores: np.ndarray,
    doc_index: Sequence[int],
    n_docs: int,
    method: AggregationMethod = "topk",
    *,
    topk: int = 3,
    lse_temperature: float = 1.0,
) -> np.ndarray:
    """Group chunk positive-class scores by doc_index and return sigmoid(S_doc) of shape (n_docs,) (ADR-0002).

    Preserves exact document order 0..n_docs-1. Raises ValueError on mismatched lengths, out-of-range
    indices, or any document index with zero chunks.
    """

def evaluate_aggregators_on_val(
    val_chunk_scores: np.ndarray,
    val_doc_index: Sequence[int],
    val_labels: np.ndarray,
    *,
    lse_temperature: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Run val-only ablation across {max, mean, topk_1, topk_3, topk_5, lse} (I6, TC18).

    Returns {agg_name: {"tau_star": float, "val_f1_macro_at_tau": float}} using tune_threshold.
    Accepts zero holdout inputs by construction.
    """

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
    """Return a 6-argument bert_runner callable compatible with run_evaluation_protocol.

    Inside the returned closure:
      1. Resolve tokenizer (tokenizer_obj -> AutoTokenizer.from_pretrained(tokenizer_dir_or_name or model_name)).
      2. Build split-isolated ChunkCorpora:
         - train: is_train=True (capped via config.chunk_config.max_chunks_train)
         - val:   is_train=False (uncapped by default)
         - holdout: is_train=False (uncapped by default)
      3. Call fine_tune_fn / run_fine_tuning on train & val chunk texts/labels (return_details=True).
      4. Call predict_fn / predict_texts on val chunks and holdout chunks (single shot on holdout, I6).
      5. Assert zero truncated chunks in BOTH val and holdout; raise RuntimeError if any truncated (I2, TC26).
      6. Aggregate val and holdout chunk scores with the pre-registered primary config only (I6).
      7. Optionally run evaluate_aggregators_on_val strictly on val chunk scores and val_labels.
      8. Return the standard protocol dict plus 'chunking_summary' and 'val_aggregator_ablation'.
         'token_counts' and 'truncated_flags' returned to build_error_analysis_report represent
         document-level metadata (original document token counts from tokenizer.encode + whether
         any chunk was dropped by max_chunks_infer, i.e., False when uncapped).
    """
```

*(Injectable `fine_tune_fn`, `predict_fn`, and `tokenizer_obj` allow pure offline CPU unit testing in `TC24`–`TC26` and `TC31` without monkeypatching globals.)*

---

### 2.3. `src/evaluation/protocol.py` (Seam `S5` — Additive Changes Only)

1. Add optional parameter `model_key: str = "legislabert"` to `run_evaluation_protocol(...)`. Fail fast with `ValueError` at entry if `register_model and model_key != "legislabert"` (defense-in-depth `I10` guard). Store the BERT entry under `models_report[model_key]` (and `holdout_scores_by_model[model_key]`, `tau_by_model[model_key]`). Default `"legislabert"` keeps `FEAT-005` report keys unchanged (`TC28`).
2. Pass through optional keys `"chunking_summary"` and `"val_aggregator_ablation"` from `bert_out` into `report["models"][model_key]` when present (`TC27`).
3. Persist a `"predictions"` block in `evaluation_report.json`:
   ```python
   report["predictions"] = {
       "val_labels": y_val.astype(int).tolist(),
       "holdout_labels": y_holdout.astype(int).tolist(),
       "val_scores": {model_key: bert_val_scores.tolist()},
       "holdout_scores": {name: scores.tolist() for name, scores in holdout_scores_by_model.items()},
   }
   ```
   *(Classical baseline `val_scores` may also be included if helpful; `val_labels`, `holdout_labels`, and per-model `val_scores`/`holdout_scores` satisfy `TC27` and `TC29`.)*
4. Update MLflow `run_name` / logged metric keys only additively (keep existing `holdout_f1_macro_bert`, `holdout_pr_auc_bert`, `holdout_recall_pos_bert`, `bert_tau_star`, `peak_cuda_vram_mb`).
5. Add new public helper:
   ```python
   def compare_variant_reports(
       report_a: dict[str, Any],
       report_b: dict[str, Any],
       *,
       model_key_a: str = "legislabert",
       model_key_b: str = "legislabert",
       n_bootstrap: int = 2000,
       seed: int = 42,
   ) -> dict[str, Any]:
       """Compare two persisted evaluation reports via paired bootstrap Δ Macro-F1 CI and McNemar.

       Raises ValueError if 'predictions' block is missing or holdout_labels do not match exactly (TC29).
       Returns {"delta_f1_macro_ci_95": dict, "mcnemar": dict, "model_a": str, "model_b": str}.
       """
   ```

---

### 2.4. `scripts/run_evaluation.py` (Additive CLI Flags & Guard, `FR10`–`FR11`)

New CLI flags (all preserving `FEAT-005` behavior when omitted):
- `--chunking` (`choices=["head_tail", "structural", "fixed_window"]`, default `"head_tail"`)
- `--aggregation` (`choices=["max", "mean", "topk", "lse"]`, default `"topk"`)
- `--topk` (`int`, default `3`)
- `--lse-temperature` (`float`, default `1.0`)
- `--chunk-overlap` (`int`, default `64`)
- `--max-chunks-train` (`int`, default `16`)
- `--max-chunks-infer` (`int | None`, default `None`)

**Fail-fast Registry guard (`FR11`, `I10`, `TC30`)** placed at the very top of `main()`, **before** `load_deduplicated_corpus` or `run_evaluation_protocol`:
```python
if args.chunking != "head_tail" and args.register_model:
    raise ValueError(
        "--register-model is disabled for hierarchical/window chunking arms in FEAT-006 "
        "(ADR-0001/ADR-0003 serving parity is defined only for head_tail)."
    )
```

When `args.chunking != "head_tail"`:
- Derive `model_key`: `f"legislabert_hier_{args.aggregation}{args.topk if args.aggregation == 'topk' else ''}"` for `structural`, or `f"legislabert_win_{args.aggregation}{args.topk if args.aggregation == 'topk' else ''}"` for `fixed_window`.
- Build `HierarchicalConfig` + `make_hierarchical_bert_runner(...)` and pass as `bert_runner=...` to `run_evaluation_protocol(..., model_key=model_key)`.

---

### 2.5. `scripts/chunk_census.py` (CPU-Only Census CLI, `FR09`, `T07`/`T09`)

```text
Usage:
  PYTHONPATH=. .venv/bin/python scripts/chunk_census.py \
    --data-path data/processed/mp_plv_clean.csv \
    --features-path data/processed/mp_plv_features.csv \
    --tokenizer-dir .local/tokenizer \
    --strategy structural \
    --max-chunks-train 16 \
    --out-path reports/feat-006/chunk_census_structural.json
```
Loads the exact `FEAT-005` temporal split via `src.splits`, builds `ChunkCorpus` per split (`train` with `is_train=True`, `internal_val` and `holdout` with `is_train=False`), calls `summarize_chunking`, writes JSON, and prints a concise per-split summary table. Zero GPU, zero network (`HF_HUB_OFFLINE=1`).

---

## 3. Refactoring Boundaries & MLOps Isolation

1. **Zero modification to existing model/serving stack**: `LegislaBERTDataset`, `LegislaBERTClassifier`, `head_tail_encode`, `run_fine_tuning`, `predict_texts`, `src/serving/*`, and `scripts/verify_parity.py` remain untouched (`I8`).
2. **Worktree-local MLflow tracking**: Every `FEAT-006` GPU run specifies its own `MLFLOW_TRACKING_URI` / `--tracking-uri` (e.g., `sqlite:///reports/feat-006/mlflow.db`) so parallel worktrees never contend on the main clone's `mlflow.db`.
3. **No Registry writes**: `legislabert-veto` and `@champion` remain pinned to `FEAT-005` unless a future serving feature adds chunked inference and updates `ADR-0001`/`ADR-0003`.
4. **Minimal doc footprint & v3 compute optimizations**: Measured numbers are recorded in `TESTS.md`, and policy outcomes are captured in [ADR-0005](../../adr/0005-keep-head-tail-champion-and-adaptive-compute.md). Hardware-adaptive training optimizations (dynamic batch padding, pre-tokenization, and auto-scaled physical batch / `DataLoader` workers per `docs/agents/ml-engineering.md`) are deferred to new v3 training modules so `src/train_legislabl_bert.py` remains untouched (`I8`).
