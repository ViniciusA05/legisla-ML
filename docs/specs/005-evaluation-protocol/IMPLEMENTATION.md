# IMPLEMENTATION — Prescriptive Technical Design & Module Contracts (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Status** | Phase 1 — Amended Technical Design (Pending Tech Lead Hard Gate) |
| **Designed Against** | `SPEC.md` (`FR01`–`FR06`, `I1`–`I6`) and `TESTS.md` (`TC01`–`TC18`) |

---

## 1. Repository Module Layout

```text
pyproject.toml                      # MODIFIED: add pymupdf>=1.24 for CIDFont/ToUnicode PDF extraction
src/
├── pdf_extraction.py               # NEW: pymupdf extractor, cascade fallback, pre-sanction guard (S1, I1)
├── mp_ingestion.py                 # NEW: resilient MP->PLV/RDF & CN vetoes collector + 2024 diagnostic (S3, I6)
├── splits.py                       # NEW: canonical deduplicated loader, temporal holdout, k-fold, legacy split (S2, I2, I4)
├── train_legislabl_bert.py         # MODIFIED: src.splits integration, continuous early stopping, Peak VRAM (S6, I5)
└── evaluation/                     # NEW
    ├── __init__.py
    ├── metrics.py                  # Bootstrap CIs, paired delta CI, PR-AUC, McNemar, threshold tuner (S4, I6)
    ├── baselines.py                # Fold-scoped Dummy, TF-IDF+LR, Random Forest (S5, I3)
    ├── error_analysis.py           # FP/FN slicing by year, source_tier, token bucket, truncation (S5, FR05)
    ├── registry.py                 # Minimal SQLite MLflow Model Registry @candidate -> @champion gate (S6, FR06)
    └── protocol.py                 # Evaluation orchestrator + MLflow logging + report writer (S6, FR04–FR06)

scripts/
├── spike_g0_probe.py               # EXISTING (from spike/g0-mp-plv merged into develop)
├── verify_parity.py                # MODIFIED: delegates split to src.splits & logs max_abs_score_diff (E-05, I4)
└── run_evaluation.py               # NEW: CLI entrypoint running temporal benchmark, CIs, error analysis & registry

docs/adr/
└── 0004-deduplicated-evaluation-gates.md   # NEW (Phase 2.8): reconciles legacy FEAT-001 thresholds

tests/unit/
├── test_pdf_extraction.py          # NEW (TC01–TC03)
├── test_splits.py                  # NEW (TC04–TC06)
├── test_mp_ingestion.py            # NEW (TC07–TC10)
└── evaluation/
    ├── test_metrics.py             # NEW (TC11–TC13)
    ├── test_baselines.py           # NEW (TC14–TC15)
    └── test_protocol.py            # NEW (TC16–TC18)
```

*(Note: `src/scraper.py`, `src/preprocessing.py`, `src/features.py`, and `src/serving/*` remain intact so all `70` existing tests pass unmodified.)*

---

## 2. Module Contracts & Public Signatures

### 2.1. `src/pdf_extraction.py` (Seam S1 — `FR02`, `I1`)

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class PDFExtractionResult:
    text: str
    has_selectable_text: bool
    page_count: int
    char_count: int

@dataclass(frozen=True)
class CascadeResult:
    text: str
    source_tier: str        # "camara_plv" | "camara_rdf" | "senado_avulso" | "senado_autografo"
    page_count: int
    veto_marker_count: int

def extract_pdf_text(raw_bytes: bytes) -> PDFExtractionResult: ...
def check_post_sanction_markers(text: str) -> int: ...
def extract_with_cascade(candidates: list[tuple[str, bytes]]) -> CascadeResult | None: ...
```

- Uses `fitz.open(stream=raw_bytes, filetype="pdf")`, handles `/CIDFont` + `/ToUnicode` encoding cleanly, normalizes whitespace, and treats empty or image-only PDFs (`char_count < 100`) as `has_selectable_text=False`.
- `check_post_sanction_markers` counts `\bvetad[oa]s?\b` / `\(VETAD[OA]S?\)` occurrences as a defensive anti-leakage guard.

### 2.2. `src/splits.py` (Seam S2 — `FR03`, `FR06`, `I2`, `I4`)

```python
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

@dataclass(frozen=True)
class TemporalHoldoutBundle:
    train_idx: np.ndarray
    val_idx: np.ndarray
    holdout_idx: np.ndarray
    val_years: tuple[int, ...]
    holdout_years: tuple[int, ...]

def load_deduplicated_corpus(data_path: Path | str, features_path: Path | str | None = None, target: str = "teve_veto") -> pd.DataFrame: ...
def build_temporal_holdout_split(df: pd.DataFrame, val_years: tuple[int, ...], holdout_years: tuple[int, ...]) -> TemporalHoldoutBundle: ...
def build_stratified_kfold_splits(df: pd.DataFrame, target: str, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]: ...
def build_legacy_validation_split(data_path: Path | str, features_path: Path | str, target: str = "teve_veto", seed: int = 42) -> tuple[list[str], np.ndarray]: ...
def compute_parity_report(y_true: np.ndarray, scores_ref: np.ndarray, scores_srv: np.ndarray, threshold: float = 0.5) -> dict[str, float]: ...
```

- `scripts/verify_parity.py` delegates split loading to `build_legacy_validation_split` and computes `max_abs_score_diff` alongside `Macro-F1`.

### 2.3. `src/mp_ingestion.py` (Seam S3 — `FR01`, `I6`)

```python
@dataclass(frozen=True)
class IngestionReport:
    start_year: int
    end_year: int
    total_mpvs: int
    converted_with_text: int
    scanned_only_skipped: int
    errors: int
    counts_by_year: dict[int, int]

class MPPLVCollector:
    def __init__(self, base_dir: Path | str = "data/raw/mpv", timeout: tuple[float, float] = (10.0, 60.0), sleep_seconds: float = 0.5, session: requests.Session | None = None) -> None: ...
    def fetch_mpvs_by_year(self, year: int) -> list[dict]: ...
    def fetch_cn_vetoes_by_year(self, year: int) -> dict[tuple[int, int], list[dict]]: ...
    def diagnose_conversion(self, mp_record: dict) -> dict: ...
    def run_pipeline(self, start_year: int = 2015, end_year: int = 2026) -> IngestionReport: ...
```

- Uses `https://legis.senado.leg.br/dadosabertos/dados/ListaVetosAnoCN{ano}.xml` (without `/cn/`) and filters `./Vetos/Veto` where `MateriaVetada/Sigla in {"MPV", "PLV"}`.
- Uses Senado `/processo?sigla=MPV&ano={ano}` and `/processo/documento?idProcesso={idProcesso}` (avoiding deprecated `/materia/*` endpoints) as the Senado fallback tier in `extract_with_cascade` and for diagnosing the `2024` anomaly (`normaGerada`).
- Persists deduplicated `data/processed/mp_plv_clean.csv` (schema: `id`, `numero`, `ano`, `signature_date`, `ementa`, `texto_original`, `source_tier`, `teve_veto`, `veto_count`, `veto_marker_count`) and structural features in `data/processed/mp_plv_features.csv`.

### 2.4. `src/evaluation/metrics.py`, `baselines.py`, `error_analysis.py` (Seams S4–S5 — `FR05`, `I3`, `I6`)

- **`metrics.py`**: `compute_classification_metrics`, `tune_threshold`, `stratified_bootstrap_ci` (`B=2000`), `paired_bootstrap_delta_ci`, `mcnemar_test`.
- **`baselines.py`**: `evaluate_classical_baselines(df, train_idx, eval_idx, target, feature_cols, seed=42)` running fold-scoped `Pipeline`s for `DummyClassifier`, `TfidfVectorizer + LogisticRegression`, and `SimpleImputer + RandomForestClassifier`.
- **`error_analysis.py`**: `build_error_analysis_report(df_eval, y_true, y_prob, threshold, token_counts, truncated_flags)` slicing `TP/FP/FN/TN` by `ano`, `source_tier`, token bucket (`<=512`, `513-2048`, `>2048`), and `truncated`.

### 2.5. `src/train_legislabl_bert.py`, `src/evaluation/registry.py`, `src/evaluation/protocol.py` (Seam S6 — `FR04`, `FR06`, `I5`)

- **`src/train_legislabl_bert.py`**: Keeps `__all__ = ["AutoModel", "AutoTokenizer", "LegislaBERTClassifier", "LegislaBERTDataset"]`; adds `selection_metric: str = "val_loss"`, `patience: int = 2`, override inputs, `peak_cuda_vram_mb` logging, and validation probabilities return.
- **`src/evaluation/registry.py`**:
  ```python
  def register_and_promote_champion(
      client,
      model_name: str,
      run_id: str,
      artifact_uri: str,
      parity_report: dict[str, float],
      slim_sha256: str,
      max_score_diff_allowed: float = 1e-3,
  ) -> dict[str, str | bool]: ...
  ```
  Registers the model version in local SQLite MLflow (`sqlite:///mlflow.db`), tags `slim_sha256` and parity metrics, assigns `@candidate`, and promotes `@champion` **only if** `parity_report["max_abs_score_diff"] <= max_score_diff_allowed` and `parity_report["abs_diff_macro_f1"] <= 0.002`. Docker runtime remains `HF_HUB_OFFLINE=1` (`ADR-0001`).
- **`src/evaluation/protocol.py` & `scripts/run_evaluation.py`**: Enforces zero holdout overlap (`I5`), runs baselines + `LegislaBERT`, tunes $\tau^*$ on `internal_val`, evaluates frozen $\tau^*$ once on `holdout`, logs bootstrap 95% CIs (`B=2000`), McNemar test, error analysis, and `Peak CUDA VRAM` to MLflow (`legislabl-bert-eval`).

---

## 3. Traceability Matrix

| Requirement / Invariant | Implementation Module / Symbol | Verification Test Cases (`TESTS.md`) |
| :--- | :--- | :--- |
| `FR02` / `I1` | `src/pdf_extraction.py` | `TC01`, `TC02`, `TC03` |
| `FR03`, `FR06` / `I2`, `I4` | `src/splits.py`, `scripts/verify_parity.py` | `TC04`, `TC05`, `TC06`, `QG1` |
| `FR01` / `I6` | `src/mp_ingestion.py::MPPLVCollector` | `TC07`, `TC08`, `TC09`, `TC10` |
| `FR05` / `I6` | `src/evaluation/metrics.py` | `TC11`, `TC12`, `TC13` |
| `FR05` / `I3` | `src/evaluation/baselines.py`, `src/evaluation/error_analysis.py` | `TC14`, `TC15` |
| `FR04`, `FR06` / `I5` | `src/train_legislabl_bert.py`, `src/evaluation/protocol.py`, `src/evaluation/registry.py` | `TC16`, `TC17`, `TC18`, `QG5`–`QG7` |
