# TESTS — Prescriptive TDD Specification & Quality Gates (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Status** | Phase 2 — Verified |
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
| QG1 | All `70` existing `FEAT-002` + `FEAT-003` tests pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 parity (`Δ <= 0.002`) | **Passed** (`95/95` passed; `v0.2.0` `Macro-F1 = 0.733990`, `abs_diff_checkpoint = 0.0`) |
| QG2 | Invariants `I1`–`I6` each covered by automated offline unit tests (`TC01`–`TC18`) | **Passed** (`TC01`–`TC18` green) |
| QG3 | Global test coverage `>= 85%` and every new/modified module `>= 85%` | **Passed** (`93.39%` global; new/modified modules `86%–100%`) |
| QG4 | `2015–2026` converted `MP → PLV/RDF` corpus collected (`2024` anomaly checked), deduplicated, zero `(VETADO)` leakage, and HF Dataset Repo `revision` SHA recorded | **Verified locally** (`410` MPs, `0` dupes, `SHA256SUMS.txt` + `DATASET_CARD.md` ready; private HF upload pending Tech Lead credentials/namespace) |
| QG5 | Full benchmark run on identical `(train / val / untouched_holdout)` (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT`) with `Peak CUDA VRAM < 3.8 GB` recorded | **Passed** (`Peak CUDA VRAM = 2758.12 MB`) |
| QG6 | Frozen-$\tau^*$ holdout metrics, bootstrap 95% CIs (`B=2000`), McNemar test, and error analysis persisted in MLflow and Section 5 below | **Passed** (`reports/feat-005/evaluation_report.json` + MLflow) |
| QG7 | Minimal MLflow Model Registry (`@candidate` → `@champion`), `ADR-0004` authored, `ruff check` clean, zero PII/local paths in git, and SDD closure done | **Passed** (`legislabert-veto` `v1` `@champion`; `docs/adr/0004-deduplicated-evaluation-gates.md`; `ruff` clean) |

---

## 5. Empirical Evidence & Benchmark Results *(Phase 2 — Verified)*

### 5.1. Unit Test Suite, Coverage & `v0.2.0` Parity Regression

- **Unit suite (`PYTHONPATH=. .venv/bin/pytest tests/unit --cov=src --cov-fail-under=85`)**: **`95 passed, 0 failed`** (`93.39%` global coverage; 18 pre-existing scikit-learn warnings in `tests/unit/test_deduplication.py`).
- **Per-module coverage (new & modified modules)**:
  - `src/evaluation/baselines.py`: **`100%`**
  - `src/evaluation/error_analysis.py`: **`100%`**
  - `src/evaluation/protocol.py`: **`100%`**
  - `src/train_legislabl_bert.py`: **`99%`**
  - `src/pdf_extraction.py`: **`98%`**
  - `src/evaluation/metrics.py`: **`96%`**
  - `src/evaluation/registry.py`: **`96%`**
  - `src/evaluation/parity.py`: **`93%`**
  - `src/splits.py`: **`92%`**
  - `src/mp_ingestion.py`: **`86%`**
- **Linter (`.venv/bin/ruff check --config pyproject.toml src/ tests/ scripts/`)**: **`All checks passed!`** (`0` errors).
- **`v0.2.0` QG6 serving parity regression (`scripts/verify_parity.py`)**: `val_samples = 36`, `f1_macro = 0.7339901477832512`, `abs_diff_checkpoint = 0.0`, `abs_diff_expected = 9.85e-6`, **`passed = true`**.

### 5.2. `2015–2026` `MP → PLV/RDF` Corpus Coverage, `2024` Diagnostic & Checksums

- **Ingestion (`python -m src.mp_ingestion --start-year 2015 --end-year 2026 --sleep-seconds 0.5`)**:
  - `742` MPVs scanned -> **`410` converted with selectable text** (`155` vetoes, **`37.8%`** prevalence), `1` scanned-only skipped, **`0` API errors**. (`2010–2014` extension not needed.)
  - **Duplicate audit (`audit_corpus_duplicates`)**: `duplicate_ids = 0`, `duplicate_numero_ano = 0`, `duplicate_text_sha256 = 0`, `date_is_fallback = 0`.
  - **Pre-sanction leakage guard (`check_post_sanction_markers`)**: `1` hit overall (`MP 814/2017`, `camara_plv`, `teve_veto = 0`); **`0` hits among veto positives**.
  - **Source tiers**: `camara_rdf: 377`, `camara_plv: 25`, `senado_plv: 8`.
  - **Year rollovers (`ano != conv_year`)**: `120` of `410` MPs (motivating conversion-date splitting on `signature_date`).
  - **`2024` anomaly diagnostic**: `senado_norma_only = 0` across all 12 years (`2024` issuance: `17` Câmara-linked, `64` unconverted/expired; `2024` conversion year: `13` MPs, **`0` vetoes**).
- **Local dataset release artifacts** (private HF Dataset Repo upload pending Tech Lead credentials/namespace):
  - `data/processed/mp_plv_clean.csv` SHA-256: `37d93e7f7669627550cde5e52006656205593fa2cf8ae837a1b991f617ae7a13`
  - `data/processed/mp_plv_features.csv` SHA-256: `1dd26f34d2e16a2c0d3462bfa23d4537a65250a6dee075365790d2af6f7c71d3`
  - Checksums and card saved to `data/processed/SHA256SUMS.txt` and `data/processed/DATASET_CARD.md` (git-ignored).

### 5.3. Paired Holdout Benchmark & Bootstrap 95% CIs (`Dummy`, `TF-IDF+LR`, `RF`, `LegislaBERT`)

- **Strict chronological split on `signature_date`**: `train = 2015–2021` (`n=267`, `125` vetoes, `46.8%`), `internal_val = 2022–2023` (`n=79`, `20` vetoes, `25.3%`), `holdout = 2024–2026` (`n=64`, `10` vetoes, `15.6%`).
- **Training curve (`val_loss`, `patience=2`, `fp16`, `batch_size=4`, `grad_accum=4`)**:
  - Epoch 1: `val_loss=0.6140`, `val_pr_auc=0.5813`, `val_f1_macro=0.4783`
  - Epoch 2: `val_loss=0.6108`, `val_pr_auc=0.5116`, `val_f1_macro=0.5969`
  - **Epoch 3 (selected)**: **`val_loss=0.5949`**, `val_pr_auc=0.4966`, `val_f1_macro=0.5861`
  - Epoch 4: `val_loss=0.6888`, `val_pr_auc=0.5234`
  - Epoch 5: `val_loss=0.6421`, `val_pr_auc=0.5211` (early stop triggered, Epoch 3 restored)

| Model | $\tau^*$ (`val`) | `Macro-F1` `[95% CI]` | `PR-AUC` `[95% CI]` | `Recall_pos` | `Precision_pos` | `Bal. Acc.` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dummy` | `0.50` | `0.4576` `[0.458, 0.458]` | `0.1563` `[0.156, 0.156]` | `0.00` | `0.000` | `0.5000` |
| `TF-IDF + LR` | `0.58` | **`0.8145`** `[0.695, 0.921]` | **`0.6686`** `[0.479, 0.949]` | **`0.80`** | `0.615` | **`0.8537`** |
| `Random Forest` | `0.60` | `0.7085` `[0.561, 0.845]` | `0.5785` `[0.391, 0.849]` | `0.60` | `0.462` | `0.7352` |
| `LegislaBERT` | `0.61` | `0.7414` `[0.585, 0.898]` | `0.6229` `[0.435, 0.905]` | `0.50` | **`0.625`** | `0.7222` |

- **Paired holdout comparisons (`LegislaBERT` − Baseline, `B=2000`)**:
  - vs. `Dummy`: $\Delta\text{Macro-F1} = +0.2838$ `[+0.1270, +0.4406]`, McNemar exact `p = 0.727` (**statistically superior**: `ci_low > 0`).
  - vs. `TF-IDF + LR`: $\Delta\text{Macro-F1} = -0.0731$ `[-0.2455, +0.0720]`, McNemar exact `p = 1.000` (**statistical parity**: `strict_beats_tfidf = false`).
  - vs. `Random Forest`: $\Delta\text{Macro-F1} = +0.0329$ `[-0.1666, +0.2232]`, McNemar exact `p = 0.508` (**statistical parity**: `strict_beats_rf = false`).
- **CPU 5-fold stratified classical control (`M-03`, `410` MPs)**:
  - `Dummy`: `Macro-F1 = 0.3835 ± 0.000`, `PR-AUC = 0.3780 ± 0.000`
  - `TF-IDF + LR`: `Macro-F1 = 0.7059 ± 0.059`, `PR-AUC = 0.6991 ± 0.061`
  - `Random Forest`: `Macro-F1 = 0.6969 ± 0.032`, `PR-AUC = 0.6261 ± 0.100`

### 5.4. Error Analysis, MLflow Registry `@champion` & `Peak CUDA VRAM`

- **Error analysis (`holdout`, `n=64`, $\tau^*=0.61$)**: `TP=5, FP=3, FN=5, TN=51` (`fp_rate=0.056`, `fn_rate=0.500`).
  - **`100%` of veto positives (`10/10`) and `100%` of errors (`3 FP + 5 FN`) occurred in MPs `> 2048` tokens**.
  - **`57/64` (`89.1%`)** holdout documents were truncated by the 512-token `Head-Tail` window, while `TF-IDF + LR` scored the full document — directly motivating LC 95/1998 hierarchical article-level chunking in v3.
- **VRAM telemetry**: `peak_cuda_vram_mb = 2758.12 MB` (comfortably under the `3800 MB` ceiling within a `4 GB VRAM ceiling`).
- **Slim export & offline serving parity**: `max_abs_score_diff = 0.000415`, `mean_abs_score_diff = 0.000108`, `f1_macro_ref = f1_macro_srv = 0.693323`, `abs_diff_macro_f1 = 0.0`, `slim_sha256 = 0412c8a0fbb5be616b47408cafa9ba00ce1361cdc7ca91a80d55875f1184490e`.
- **MLflow Model Registry (`sqlite:///mlflow.db`)**: MLflow run `ac7a9b615b004e8fb3be748b321c4c07`, registered model **`legislabert-veto` `v1`**, aliases **`@candidate`, `@champion`**, `promotion_status = promoted` (passed 3-layer analytical gate; `strict_beats_tfidf = false`, `strict_beats_rf = false`).
- **ADR reconciliation**: documented in [0004-deduplicated-evaluation-gates.md](../../adr/0004-deduplicated-evaluation-gates.md).
