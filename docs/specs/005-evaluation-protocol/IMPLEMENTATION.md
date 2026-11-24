# IMPLEMENTATION — Prescriptive Technical Design & Module Contracts (FEAT-005)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Status** | Phase 1 — Prescriptive Technical Design (Pending Tech Lead Hard Gate) |
| **Designed Against** | `SPEC.md` (`FR01`–`FR09`, `I1`–`I8`) and `TESTS.md` (`TC01`–`TC22`) |

---

## 1. Repository Module Layout

```text
src/
├── sanitization.py                 # NEW: clause-level post-sanction veto marker removal (S1, I1)
├── splits.py                       # NEW: canonical deduplicated loader, temporal CV, k-fold & legacy split (S2, I2, I5)
├── scraper.py                      # MODIFIED: Session+Retry, timeout=(10,60), resume, coverage report, CLI (S3, I8)
├── preprocessing.py                # MODIFIED: sanitize=True hook + ID deduplication on CSV write (S4, I1)
├── features.py                     # MODIFIED: compute_instavel_24m() + raw unscaled tabular features (S4, I3, I4)
├── legislabert.py                  # MODIFIED: pass head_tokens/tail_tokens in LegislaBERTDataset (S7, FR08)
├── train_legislabl_bert.py         # MODIFIED: src.splits integration, continuous early stopping, Peak VRAM (S7, I6)
└── evaluation/                     # NEW
    ├── __init__.py
    ├── metrics.py                  # Bootstrap CIs, paired delta CI, PR-AUC, McNemar, threshold tuner (S5, I7)
    ├── baselines.py                # Dummy, TF-IDF+LR, Random Forest, raw-vs-sanitized probe (S6, I4, FR03)
    ├── error_analysis.py           # FP/FN slicing by year, tipo, token bucket, truncation (S6, FR09)
    └── protocol.py                 # Full evaluation orchestrator + MLflow logging + report writer (S7, FR07–FR09)

scripts/
├── verify_parity.py                # MODIFIED: calls src.splits.build_legacy_validation_split (E-05, I5)
└── run_evaluation.py               # NEW: CLI entrypoint running corpus audit, M-09 probe, CV, holdout & ablations

docs/adr/
└── 0004-deduplicated-evaluation-gates.md   # NEW (Phase 2.9): reconciles legacy FEAT-001 thresholds

tests/unit/
├── test_sanitization.py            # NEW (TC01–TC03)
├── test_splits.py                  # NEW (TC04–TC07)
├── test_scraper_resilience.py      # NEW (TC08–TC11)
├── test_instavel_horizon.py        # NEW (TC12–TC14)
└── evaluation/
    ├── test_metrics.py             # NEW (TC15–TC17)
    ├── test_baselines.py           # NEW (TC18–TC20)
    └── test_protocol.py            # NEW (TC21–TC22)
```

---

## 2. Module Contracts & Public Signatures

### 2.1. `src/sanitization.py` (Seam S1 — `FR03`, `I1`)

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class SanitizationResult:
    cleaned_text: str
    removed_clauses_count: int
    removed_markers_count: int
    residual_veto_mention_count: int

def sanitize_veto_markers(text: str) -> SanitizationResult:
    """Strip complete vetoed structural clauses and post-sanction veto stamps."""
```

- **Ordered Clause-Removal Passes** (compiled module-level `re.Pattern` objects):
  1. Full vetoed structural units whose body consists solely of `(VETADO)` / `(VETADA)` (with optional punctuation/connectors `.;,: e`):
     - Articles: `\bArt\.\s*\d+[º°o]?(?:-[A-Z])?\.?\s*:?\s*\(?VETAD[OA]S?\)?\.?`
     - Paragraphs: `(?:§\s*\d+[º°o]?|Parágrafo\s+único)\.?\s*:?\s*\(?VETAD[OA]S?\)?\.?`
     - Roman items: `\b[IVXLCDM]+\s*[–—\-]\s*\(?VETAD[OA]S?\)?(?:\s*[;.]|\s*;\s*e)?`
     - Lettered/numeric sub-items: `(?:^|[\s;])(?:[a-z]\)|\d+\.)\s*:?\s*\(?VETAD[OA]S?\)?(?:\s*[;.]|\s*;\s*e)?`
  2. Standalone post-sanction veto annotations (`\(VETAD[OA]S?\)`, presidential veto message footnotes/tails where present).
  3. Whitespace normalization (`re.sub(r"\s+", " ", ...).strip()`) and residual count via `\bvetad[oa]s?\b`.
- **Non-interference**: Ordinary statutory text without `(VETADO)` / `(VETADA)` marker syntax is preserved verbatim (`removed_clauses_count == 0`).

### 2.2. `src/splits.py` (Seam S2 — `FR06`, `E-05`, `I2`, `I5`)

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class TemporalSplitFold:
    fold_name: str
    train_years: tuple[int, ...]
    val_years: tuple[int, ...]
    train_idx: np.ndarray
    val_idx: np.ndarray

@dataclass(frozen=True)
class CorpusBundle:
    df: pd.DataFrame
    target: str
    sanitized: bool
    sanitization_stats: dict[str, int]

def load_deduplicated_corpus(
    data_path: Path | str,
    features_path: Path | str,
    target: str,
    sanitize: bool = True,
) -> CorpusBundle: ...

def build_expanding_temporal_splits(
    df: pd.DataFrame,
    holdout_years: tuple[int, ...] = (2025, 2026),
    val_years: tuple[int, ...] = (2022, 2023, 2024),
) -> tuple[list[TemporalSplitFold], np.ndarray]: ...

def build_stratified_kfold_splits(
    df: pd.DataFrame,
    target: str,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]: ...

def build_legacy_validation_split(
    data_path: Path | str,
    features_path: Path | str,
    target: str,
    seed: int = 42,
) -> tuple[list[str], np.ndarray]: ...
```

- **Chronological Ordering**: `load_deduplicated_corpus` parses `data` (`DD/MM/YYYY`, `dayfirst=True`) into `signature_date`, falling back to `<ano>-12-31` if missing (`date_is_fallback=True`), and sorts deterministically by `(signature_date, id)`.
- **Holdout Guard**: `build_expanding_temporal_splits` verifies every `train_idx` has `ano < min(val_years)`, every `val_idx` has `ano < min(holdout_years)`, and `set(train_ids).isdisjoint(val_ids)` and `disjoint(holdout_ids)`.
- **Parity (`I5`)**: `scripts/verify_parity.py::load_validation_split` delegates directly to `src.splits.build_legacy_validation_split` without duplicating `train_test_split` or deduplication logic.

### 2.3. `src/scraper.py` (Seam S3 — `FR01`, `I8`)

```python
@dataclass(frozen=True)
class ScrapeCoverageReport:
    start_year: int
    end_year: int
    counts_by_year: dict[int, int]
    missing_years: list[int]
    total_unique_statutes: int

class LegislacaoScraper:
    def __init__(
        self,
        base_path: str = "data",
        timeout: tuple[float, float] = (10.0, 60.0),
        max_retries: int = 4,
        backoff_factor: float = 1.5,
        session: requests.Session | None = None,
    ) -> None: ...

    def fetch_laws_by_year(self, year: int, sigla: str = "LEI") -> list[dict]: ...
    def run_pipeline(
        self,
        start_year: int = 2010,
        end_year: int = 2026,
        limit_per_year: int = 200,
        sleep_seconds: float = 0.5,
    ) -> ScrapeCoverageReport: ...
```

- **Session & Retries**: Mounts `HTTPAdapter(max_retries=Retry(total=max_retries, backoff_factor=backoff_factor, status_forcelist=(429, 500, 502, 503, 504), allowed_methods=("GET",)))`.
- **Idempotent Resume**: Before calling `fetch_law_metadata` / `scrape_sigen_url` / `fetch_sigen_text`, checks whether `<law_id>_meta.json` (valid JSON) and `<law_id>_text.txt` (non-empty) exist in `data/raw/`. If present, restores index metadata locally and skips remote fetches.
- **Incremental Persistence & Coverage Audit**: Flushes deduplicated `data/raw/index.csv` after each completed year; logs warnings if any `[start_year, end_year]` returns `0` statutes (`missing_years`).
- **CLI**: `python src/scraper.py --start-year 2010 --end-year 2026 --limit-per-year 200 --sleep-seconds 0.5` (`--limit-per-year 0` means unlimited).

### 2.4. `src/preprocessing.py` & `src/features.py` (Seam S4 — `FR02`, `FR04`, `FR05`, `I3`, `I4`)

- **`src/preprocessing.py`**:
  - `LegislacaoPreprocessor.__init__(..., sanitize: bool = True)`.
  - Deduplicates `index.csv` by `id` (`drop_duplicates(subset=["id"])`) before processing and persists deduplicated `leis_clean.csv`.
- **`src/features.py`**:
  ```python
  def compute_instavel_24m(
      signature_date: pd.Timestamp | None,
      vides_list: list[dict],
      cutoff_date: pd.Timestamp,
      horizon_days: int = 730,
  ) -> int | None: ...
  ```
  - Checks `vides_list` entries whose `comentario` matches `alteração|revogação|revogado`. Parses `datAssinatura` (fallback `datapub`, `dayfirst=True`). Returns `1` if `0 <= (event_date - signature_date).days <= horizon_days`, `0` if `(cutoff_date - signature_date).days >= horizon_days`, else `None` (`NaN` in CSV — right-censored).
  - Deduplicates `leis_features.csv` by `id` (`drop_duplicates(subset=["id"])`) and retains raw unscaled columns (`flesch`, `palavras_por_sentenca`, `sentencas_por_artigo`, `densidade_referencias`, `ttr`, `proporcao_termos_tecnicos`) for fold-scoped pipelines.

### 2.5. `src/evaluation/metrics.py` (Seam S5 — `FR08`, `I7`)

```python
@dataclass(frozen=True)
class BootstrapCI:
    point: float
    ci_low: float
    ci_high: float

def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]: ...

def tune_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    grid: np.ndarray | None = None,
) -> tuple[float, float]: ...

def stratified_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn,
    threshold: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> BootstrapCI: ...

def paired_bootstrap_delta_ci(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    threshold_a: float = 0.5,
    threshold_b: float = 0.5,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> BootstrapCI: ...

def mcnemar_test(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
) -> dict[str, float | int]: ...
```

### 2.6. `src/evaluation/baselines.py` & `src/evaluation/error_analysis.py` (Seam S6 — `FR03`, `FR05`, `FR08`, `FR09`, `I4`)

- `evaluate_classical_baselines(df, train_idx, val_idx, target, feature_cols, seed=42) -> dict[str, np.ndarray]`:
  - Runs `DummyClassifier(strategy="most_frequent")`, `Pipeline([TfidfVectorizer(ngram_range=(1, 2), max_features=20000, sublinear_tf=True), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)])`, and `Pipeline([SimpleImputer(strategy="median"), RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed)])`, returning positive-class scores on `val_idx`.
- `run_raw_vs_sanitized_diagnostic(df_raw, df_sanitized, train_idx, eval_idx, target, seed=42) -> dict[str, float]`:
  - Evaluates `TF-IDF + LR` identically on unsanitized vs. sanitized text to quantify `M-09` drop.
- `build_error_analysis_report(df_eval, y_true, y_prob, threshold, token_counts, truncated_flags) -> dict`:
  - Aggregates `TP/FP/FN/TN` and `Macro-F1` / `Recall` sliced by `ano`, `tipo`, token-length buckets (`<=512`, `513-2048`, `>2048`), and `truncated`.

### 2.7. `src/legislabert.py`, `src/train_legislabl_bert.py`, `src/evaluation/protocol.py` & `scripts/run_evaluation.py` (Seam S7 — `FR07`–`FR09`, `I6`)

- `src/train_legislabl_bert.py`:
  - Keeps `__all__ = ["AutoModel", "AutoTokenizer", "LegislaBERTClassifier", "LegislaBERTDataset"]` intact for `FEAT-002` tests.
  - Extends `run_fine_tuning` with optional parameters (`selection_metric: str = "val_loss"`, `patience: int = 2`, `head_tokens: int = 128`, `tail_tokens: int = 382`, `train_texts_override=None`, `val_texts_override=None`, `train_labels_override=None`, `val_labels_override=None`, `return_details: bool = False`) while keeping CLI defaults backward-compatible.
  - Tracks `torch.cuda.max_memory_allocated()` (`peak_cuda_vram_mb`) and returns validation probabilities for OOF threshold tuning.
- `src/evaluation/protocol.py`:
  - `run_evaluation_protocol(...)`: enforces zero holdout overlap (`I6`), orchestrates `M-09` probe, expanding temporal CV, pre-holdout $\tau^*$ tuning, frozen-$\tau^*$ holdout scoring, 5-fold random control, truncation ablation (`Head-Tail 128+382`, `Head-only 510+0`, `Tail-only 0+510`), bootstrap 95% CIs (`B=2000`), McNemar test, error analysis, and MLflow logging (`legislabl-bert-eval`).

---

## 3. CLI Contracts & Dataset Versioning Schema

### 3.1. `scripts/run_evaluation.py`

```bash
PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --data-path data/processed/leis_clean.csv \
  --features-path data/processed/leis_features.csv \
  --target teve_veto \
  --selection-metric val_loss \
  --patience 2 \
  --n-bootstrap 2000 \
  --out-dir reports/feat-005
```

- Flags: `--target {teve_veto,instavel_24m,both}`, `--skip-bert` (runs CPU baselines + `M-09` probe only), `--skip-ablation`, `--seed 42`, `--epochs 5`, `--batch-size 4`, `--grad-accum 4`, `--lr 2e-5`.
- Outputs (git-ignored `reports/` or summarized into `TESTS.md`): `evaluation_report_<target>.json`, `error_analysis_<target>.json`.

### 3.2. Hugging Face Dataset Repo (`<hf-namespace>/leis-federais-2010-2026`, Private)

- Files uploaded after Step 9 audit: `leis_clean.csv` (deduplicated), `leis_features.csv` (deduplicated, with `instavel_24m`), `index.csv`, `SHA256SUMS.txt`, and `README.md` (Dataset Card documenting period `2010–2026`, deduplication, sanitization policy, right-censoring rules, and per-year counts).

---

## 4. Traceability Matrix

| Requirement / Invariant | Implementation Module / Symbol | Verification Test Cases (`TESTS.md`) |
| :--- | :--- | :--- |
| `FR01` / `I8` | `src/scraper.py::LegislacaoScraper` | `TC08`, `TC09`, `TC10`, `TC11` |
| `FR02` / `I4` | `src/preprocessing.py`, `src/features.py`, HF Dataset Repo | `TC14`, `QG4` |
| `FR03` / `I1` | `src/sanitization.py::sanitize_veto_markers`, `src/evaluation/baselines.py` | `TC01`, `TC02`, `TC03`, `TC19` |
| `FR04` / `I3` | `src/features.py::compute_instavel_24m` | `TC12`, `TC13`, `TC14` |
| `FR05` / `I4` | `src/features.py`, `src/evaluation/baselines.py` | `TC14`, `TC18` |
| `FR06` / `I2`, `I5`, `E-05` | `src/splits.py`, `scripts/verify_parity.py` | `TC04`, `TC05`, `TC06`, `TC07`, `QG1` |
| `FR07` / `I6` | `src/train_legislabl_bert.py`, `src/evaluation/metrics.py::tune_threshold`, `src/evaluation/protocol.py` | `TC17`, `TC21`, `TC22` |
| `FR08` / `I7` | `src/evaluation/metrics.py`, `src/evaluation/baselines.py`, `src/legislabert.py` | `TC15`, `TC16`, `TC17`, `TC18`, `TC22` |
| `FR09` | `src/evaluation/error_analysis.py`, `src/train_legislabl_bert.py`, `docs/adr/0004-...md` | `TC20`, `QG6`–`QG8` |
