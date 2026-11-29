# TESTS — Prescriptive TDD Specification & Quality Gates (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Status** | Phase 1 — Amended Test Specification (Pending Tech Lead Hard Gate) |
| **TDD Workflow** | `Red -> Green -> Optimize` (authored prior to `IMPLEMENTATION.md`) |
| **Test Stack** | `pytest`, `pytest-cov`, `unittest.mock`, `scikit-learn`, `pymupdf`, synthetic CPU PyTorch mocks |

---

## 1. Public Seams & Invariant Traceability

| Seam | Public Interface Under Test | Target File | Invariant(s) | Requirements |
| :--- | :--- | :--- | :--- | :--- |
| **S1: Cascading PDF Extraction & Guard** | `extract_pdf_text`, `extract_with_cascade`, `check_post_sanction_markers` | `tests/unit/test_pdf_extraction.py` | `I1` | `FR02` |
| **S2: Corpus Splitting & Parity Metrics** | `load_deduplicated_corpus`, `build_temporal_holdout_split`, `build_stratified_kfold_splits`, `build_legacy_validation_split`, `compute_parity_report` | `tests/unit/test_splits.py` | `I2`, `I4` | `FR03`, `FR06`, `E-05` |
| **S3: Unified `MP → PLV` & CN Collector** | `MPPLVCollector` (`fetch_mpvs_by_year`, `fetch_cn_vetoes_by_year`, `run_pipeline`) | `tests/unit/test_mp_ingestion.py` | `I6` | `FR01` |
| **S4: Statistical Metrics & Bootstrap** | `stratified_bootstrap_ci`, `paired_bootstrap_delta_ci`, `mcnemar_test`, `tune_threshold` | `tests/unit/evaluation/test_metrics.py` | `I6` | `FR05` |
| **S5: Fold-Scoped Baselines & Error Analysis** | `evaluate_classical_baselines`, `build_error_analysis_report` | `tests/unit/evaluation/test_baselines.py` | `I3` | `FR05` |
| **S6: Unbiased Protocol & Minimal Registry** | `run_fine_tuning(selection_metric, patience)`, `run_evaluation_protocol`, `register_and_promote_champion` | `tests/unit/evaluation/test_protocol.py` | `I5` | `FR04`, `FR06`, `QG1` |

---

## 2. Prescriptive Test Matrix (Written in Phase 2 `Red` Before Implementation)

### Seam S1 (`tests/unit/test_pdf_extraction.py`)
- **TC01 (`I1` — Selectable Text vs. Scanned PDF Detection)**:
  - *Given*: Two mocked/synthetic PDF payloads: (a) selectable text PDF containing Portuguese statutory clauses (`Art. 1º ...`) and (b) image-only PDF with zero extractable text characters.
  - *When*: `extract_pdf_text(raw_bytes)` runs.
  - *Then*: Returns `has_selectable_text=True` with normalized text for (a), and `has_selectable_text=False` with empty text for (b) without raising exceptions.
- **TC02 (`I1` — Deterministic Source Cascade Fallback)**:
  - *Given*: Candidate sources `[("camara_plv", scanned_bytes), ("camara_rdf", text_bytes), ("senado_autografo", other_bytes)]`.
  - *When*: `extract_with_cascade(candidates)` runs.
  - *Then*: Skips `camara_plv`, stops at `camara_rdf`, returns `source_tier == "camara_rdf"`, and does not attempt downstream sources.
- **TC03 (`I1` — Defensive Post-Sanction Marker Guard)**:
  - *Given*: Clean pre-sanction `PLV` text vs. text accidentally contaminated with `(VETADO)` / `§ 6º (VETADO).`.
  - *When*: `check_post_sanction_markers(text)` runs.
  - *Then*: Reports `0` markers on clean pre-sanction text and positive marker count on contaminated text.

### Seam S2 (`tests/unit/test_splits.py`)
- **TC04 (`I2` — Zero ID Overlap & Strict Temporal Ordering)**:
  - *Given*: Deduplicated/duplicate-containing synthetic MP corpus spanning `2015–2026` with conversion dates.
  - *When*: `build_temporal_holdout_split(df, val_years=(2022, 2023), holdout_years=(2024, 2025, 2026))` runs.
  - *Then*: `ids(train)`, `ids(val)`, and `ids(holdout)` are pairwise disjoint and `max(date_train) < min(date_val) <= max(date_val) < min(date_holdout)`.
- **TC05 (`I2` — Stratified K-Fold Control)**:
  - *Given*: Synthetic corpus with `~20%` positive vetoes.
  - *When*: `build_stratified_kfold_splits(df, target="teve_veto", n_splits=5, seed=42)` runs.
  - *Then*: Exactly `5` disjoint validation partitions covering 100% of `id`s once, preserving class ratio within `±1` sample per fold.
- **TC06 (`I4` — Legacy QG6 Parity Split Equivalence & Max Score Diff)**:
  - *Given*: Synthetic CSV pair matching the legacy `leis_clean.csv` / `leis_features.csv` schema with duplicate `id` rows, plus two score vectors differing by `1.5e-4`.
  - *When*: `build_legacy_validation_split` and `compute_parity_report` run.
  - *Then*: Produces exact legacy `(val_texts, val_labels)` order and reports `max_abs_score_diff == 1.5e-4` accurately.

### Seam S3 (`tests/unit/test_mp_ingestion.py`)
- **TC07 (`I6` — Retry Backoff & Structured Logging on API Failures)**:
  - *Given*: Mocked HTTP transport raising `requests.ReadTimeout` or HTTP `503` before returning valid Câmara JSON (or failing permanently).
  - *When*: `MPPLVCollector.fetch_mpvs_by_year` runs.
  - *Then*: Retries transient failures under `timeout=(10, 60)` and logs structured error counts instead of swallowing failures silently.
- **TC08 (`I6` — CN Vetos XML Parsing With `MPV`/`PLV` Sigla Filter)**:
  - *Given*: Mocked `ListaVetosAnoCN{ano}.xml` containing `<Vetos><Veto>` items with `<MateriaVetada><Sigla>` in `{"MPV", "PLV", "PLC", "PL"}`.
  - *When*: `MPPLVCollector.fetch_cn_vetoes_by_year(2010)` runs against `/dados/ListaVetosAnoCN2010.xml` (no `/cn/`).
  - *Then*: Captures both `MPV` and `PLV` vetoes while excluding `PLC`/`PL`, and extracts `<CodigoMateria>` / `<UrlDispositivos>`.
- **TC09 (`I6` — Idempotent Resume Skipping Persisted MPs)**:
  - *Given*: Temporary `data/raw/mpv/` already containing valid persisted metadata + text for `mp_id="1001"`.
  - *When*: `run_pipeline` processes `1001` and new `1002`.
  - *Then*: `1001` triggers zero detail/PDF fetches, `1002` is fetched via cascade, and both appear deduplicated in `index.csv`.
- **TC10 (`I6` — `2024` Anomaly Diagnostic Metadata)**:
  - *Given*: Mocked `MPV` with `0` `PLV` links in `/relacionadas` whose Senado `/processo` returns `normaGerada`.
  - *When*: `MPPLVCollector.diagnose_conversion` inspects the record.
  - *Then*: Flags `conversion_via_senado_norma=True` cleanly without misclassifying converted statutes as expired.

### Seam S4 (`tests/unit/evaluation/test_metrics.py`)
- **TC11 (`I6` — Deterministic Stratified Bootstrap CI)**:
  - *Given*: Binary `y_true` and probabilities `y_prob`.
  - *When*: `stratified_bootstrap_ci(y_true, y_prob, ..., n_bootstrap=2000, seed=42)` runs twice.
  - *Then*: Bit-identical `(point, ci_low, ci_high)` with `ci_low <= point <= ci_high` in `[0, 1]`.
- **TC12 (`I6` — Paired Bootstrap Delta CI)**:
  - *Given*: Strong model vs. weak model predictions on identical `y_true`.
  - *When*: `paired_bootstrap_delta_ci` runs.
  - *Then*: `ci_low > 0.0` for separated models; identical predictions yield `point == ci_low == ci_high == 0.0`.
- **TC13 (`I6` — McNemar Test & Pre-Holdout Threshold Tuner)**:
  - *Given*: Discordant counts `(n01=8, n10=1)` and validation probabilities.
  - *When*: `mcnemar_test` and `tune_threshold` run.
  - *Then*: McNemar `p < 0.05` and `tune_threshold` returns the `[0.05, 0.95]` threshold maximizing validation `Macro-F1`.

### Seam S5 (`tests/unit/evaluation/test_baselines.py`)
- **TC14 (`I3` — Fold-Scoped Classical Baselines Without Global Scale Leakage)**:
  - *Given*: Synthetic train/val split with raw text and structural features whose scales shift sharply between train and val.
  - *When*: `evaluate_classical_baselines` runs `Dummy`, `TF-IDF+LR`, and `Random Forest`.
  - *Then*: Pipelines fit strictly on `train` indices and output valid `(N_val,)` probability vectors.
- **TC15 (`FR05` — FP/FN Error Analysis Grouping)**:
  - *Given*: Predictions, labels, `year`, `source_tier`, `n_tokens`, and `truncated` flags.
  - *When*: `build_error_analysis_report` runs.
  - *Then*: Produces exact `TP/FP/FN/TN` counts sliced by `year`, `source_tier`, token bucket, and `truncated`.

### Seam S6 (`tests/unit/evaluation/test_protocol.py`)
- **TC16 (`I5` — Unbiased Continuous Early Stopping & Patience)**:
  - *Given*: Mocked PyTorch training loop where `val_loss` reaches minimum at epoch `1` while `val_f1_macro` peaks noisily at epoch `2`.
  - *When*: `run_fine_tuning(..., selection_metric="val_loss", patience=1)` executes on CPU.
  - *Then*: Saves checkpoint from epoch `1` (minimum `val_loss`) and stops after patience exhaustion.
- **TC17 (`I5` — Holdout Isolation Guard)**:
  - *Given*: Evaluation call where `val_idx` overlaps `holdout_idx`.
  - *When*: `run_evaluation_protocol` validates partitions.
  - *Then*: Raises `ValueError` before tuning $\tau^*$ or scoring holdout.
- **TC18 (`FR06` — Minimal Local MLflow Registry `@candidate` → `@champion` Promotion)**:
  - *Given*: Mocked `MlflowClient` and parity report with `max_abs_score_diff <= 1e-3` vs. failing parity (`max_abs_score_diff = 0.25`).
  - *When*: `register_and_promote_champion` runs.
  - *Then*: Logs `parity_macro_f1`, `max_abs_score_diff`, and `slim_sha256`; assigns `@champion` alias only when parity gate passes, keeping `@candidate` blocked otherwise.

---

## 3. TDD Execution Protocol (`Red -> Green -> Optimize`)

| Phase | Mandatory Check | Exit Criterion |
| :--- | :--- | :--- |
| **1. Red** | Author `TC01`–`TC18` unit tests first against this specification | `pytest` fails specifically on missing modules/symbols |
| **2. Green** | Implement minimal clean modules per `IMPLEMENTATION.md` | All `TC01`–`TC18` AND all `70` existing tests pass |
| **3. Optimize** | Deduplicate HTTP/metric helpers, verify `ruff` & coverage | `ruff check src/ tests/ scripts/` clean (`0` errors), coverage `>= 85%` |

---

## 4. Quality Gates (Definition of Done)

| Gate | Criterion | Current Status |
| :--- | :--- | :--- |
| QG1 | All `70` existing `FEAT-002` + `FEAT-003` tests pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 parity (`Δ <= 0.002`) | *Pending Phase 2* |
| QG2 | Invariants `I1`–`I6` each covered by automated offline unit tests (`TC01`–`TC18`) | *Pending Phase 2* |
| QG3 | Global test coverage `>= 85%` and every new/modified module `>= 85%` | *Pending Phase 2* |
| QG4 | `2015–2026` converted `MP → PLV/RDF` corpus collected (`2024` anomaly checked), deduplicated, zero `(VETADO)` leakage, and HF Dataset Repo `revision` SHA recorded | *Pending Phase 2* |
| QG5 | Full benchmark run on identical `(train / val / untouched_holdout)` (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT`) with `Peak CUDA VRAM < 3.8 GB` recorded | *Pending Phase 2* |
| QG6 | Frozen-$\tau^*$ holdout metrics, bootstrap 95% CIs (`B=2000`), McNemar test, and error analysis persisted in MLflow and Section 5 below | *Pending Phase 2* |
| QG7 | Minimal MLflow Model Registry (`@candidate` → `@champion`), `ADR-0004` authored, `ruff check` clean, zero PII/local paths in git, and SDD closure done | *Pending Phase 2* |

---

## 5. Empirical Evidence & Benchmark Results *(To Be Populated in Phase 2)*

### 5.1. Unit Test Suite, Coverage & `v0.2.0` Parity Regression
*(Pending Phase 2 execution.)*

### 5.2. `2015–2026` `MP → PLV/RDF` Corpus Coverage, `2024` Diagnostic & HF Dataset `revision`
*(Pending Phase 2 execution.)*

### 5.3. Paired Holdout Benchmark & Bootstrap 95% CIs (`Dummy`, `TF-IDF+LR`, `RF`, `LegislaBERT`)
*(Pending Phase 2 execution.)*

### 5.4. Error Analysis, MLflow Registry `@champion` & `Peak CUDA VRAM`
*(Pending Phase 2 execution.)*
