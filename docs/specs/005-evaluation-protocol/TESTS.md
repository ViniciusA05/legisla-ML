# TESTS — Prescriptive TDD Specification & Quality Gates (FEAT-005)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Status** | Phase 1 — Test Specification (Pending Phase 2 Execution) |
| **TDD Workflow** | `Red -> Green -> Optimize` (authored prior to `IMPLEMENTATION.md`) |
| **Test Stack** | `pytest`, `pytest-cov`, `unittest.mock`, `scikit-learn`, synthetic CPU PyTorch mocks |

---

## 1. Public Seams & Invariant Traceability

| Seam | Public Interface Under Test | Target File | Invariant(s) | Requirements |
| :--- | :--- | :--- | :--- | :--- |
| **S1: Post-Sanction Sanitization** | `sanitize_veto_markers(text)` | `tests/unit/test_sanitization.py` | `I1` | `FR03` |
| **S2: Corpus Splitting & Legacy Parity** | `load_deduplicated_corpus`, `build_expanding_temporal_splits`, `build_stratified_kfold_splits`, `build_legacy_validation_split` | `tests/unit/test_splits.py` | `I2`, `I5` | `FR06`, `E-05` |
| **S3: Scraper Resilience & Resume** | `LegislacaoScraper` (`fetch_laws_by_year`, `run_pipeline`, CLI) | `tests/unit/test_scraper_resilience.py` | `I8` | `FR01` |
| **S4: Uncensored Target & Feature Integrity** | `compute_instavel_24m`, `LegislacaoFeatureExtractor.run_pipeline`, `LegislacaoPreprocessor.run_pipeline` | `tests/unit/test_instavel_horizon.py` | `I3`, `I4` | `FR02`, `FR04`, `FR05` |
| **S5: Statistical Metrics & Bootstrap** | `stratified_bootstrap_ci`, `paired_bootstrap_delta_ci`, `mcnemar_test`, `tune_threshold` | `tests/unit/evaluation/test_metrics.py` | `I7` | `FR07`, `FR08` |
| **S6: Fold-Scoped Baselines & Error Analysis** | `evaluate_classical_baselines`, `run_raw_vs_sanitized_diagnostic`, `build_error_analysis_report` | `tests/unit/evaluation/test_baselines.py` | `I4` | `FR03`, `FR05`, `FR08`, `FR09` |
| **S7: Unbiased Trainer & Protocol** | `run_fine_tuning(selection_metric, patience, head_tokens, tail_tokens)`, `run_evaluation_protocol` | `tests/unit/evaluation/test_protocol.py` | `I6` | `FR07`, `FR08`, `FR09`, `QG1` |

---

## 2. Prescriptive Test Matrix (Written in Phase 2 `Red` Before Implementation)

### Seam S1 (`tests/unit/test_sanitization.py`)
- **TC01 (`I1` — Full Sigen Veto Clause Removal)**:
  - *Given*: Statutory text containing real Senate Sigen veto units (`§ 6º (VETADO).`, `Art. 24. (VETADO).`, `Parágrafo único. : (VETADO).`, `XXVII – (VETADO).`, `c) (VETADO);`, `3. (VETADO);`) interleaved with intact articles.
  - *When*: `sanitize_veto_markers(text)` runs.
  - *Then*: All complete vetoed clauses and markers are stripped, zero dangling punctuation stubs (`§ 6º .`, `Art. 24. .`) remain, `residual_veto_mention_count == 0`, and `removed_clauses_count >= 6`.
- **TC02 (`I1` — Non-Vetoed Substantive Text Preservation)**:
  - *Given*: Clean statutory articles containing general legal terminology (*"nos termos da lei"*, *"veto do Poder Executivo"* in constitutional descriptions or ordinary provisions without post-sanction `(VETADO)` markers).
  - *When*: `sanitize_veto_markers(text)` runs.
  - *Then*: Substantive provisions remain intact and `removed_clauses_count == 0`.
- **TC03 (`I1` — Determinism & Empty Input Safety)**:
  - *Given*: Empty string `""` and whitespace-only string `"   "`.
  - *When*: `sanitize_veto_markers` runs twice.
  - *Then*: Returns empty `cleaned_text` with zero counts without raising exceptions.

### Seam S2 (`tests/unit/test_splits.py`)
- **TC04 (`I2` — Zero ID Overlap & Strict Temporal Ordering)**:
  - *Given*: Synthetic corpus spanning `2010–2026` with duplicate `id` rows across `LEI` and `LCP`, signature dates in `DD/MM/YYYY`, and missing-date fallback cases.
  - *When*: `build_expanding_temporal_splits(df, holdout_years=(2025, 2026))` runs.
  - *Then*: Each expanding fold satisfies `ids(train) ∩ ids(val) == ∅`, `ids(holdout) ∩ (ids(train) ∪ ids(val)) == ∅`, and `max(date_train) < min(date_val) < min(date_holdout)`.
- **TC05 (`I2` — Mature Holdout Window for `instavel_24m`)**:
  - *Given*: Corpus with `instavel_24m = NaN` for `2025–2026` statutes and populated `0/1` values for `2010–2024`.
  - *When*: `load_deduplicated_corpus(..., target="instavel_24m")` + `build_expanding_temporal_splits(..., holdout_years=(2023, 2024))` runs.
  - *Then*: `NaN` rows are excluded prior to splitting and `holdout` covers `2023–2024` cleanly.
- **TC06 (`I2` — Stratified K-Fold Control)**:
  - *Given*: Deduplicated synthetic corpus with imbalanced binary target (`~20%` positive).
  - *When*: `build_stratified_kfold_splits(df, n_splits=5, seed=42)` runs.
  - *Then*: Exactly `5` disjoint validation partitions covering 100% of `id`s once, preserving class ratio within `±1` sample per fold.
- **TC07 (`I5` — Legacy QG6 Parity Split Equivalence)**:
  - *Given*: Synthetic processed CSV pair with duplicate `id` rows matching the schema of `leis_clean.csv` / `leis_features.csv`.
  - *When*: `build_legacy_validation_split(data_path, features_path, target="teve_veto", seed=42)` runs.
  - *Then*: Emits the exact same `(val_texts, val_labels)` list/array order as the legacy `train_test_split(..., test_size=0.2, random_state=42, stratify=...)` reference.

### Seam S3 (`tests/unit/test_scraper_resilience.py`)
- **TC08 (`I8` — HTTP Retry & Structured Logging on Transient Errors)**:
  - *Given*: Mocked HTTP transport raising `requests.ReadTimeout` or HTTP `503` on the first attempt before succeeding (or exhausting retries).
  - *When*: `LegislacaoScraper.fetch_laws_by_year` executes.
  - *Then*: `urllib3.Retry` backoff config is active (`timeout=(10, 60)`), transient errors retry, and unrecoverable failures log a structured warning with `(year, sigla)` instead of swallowing silently.
- **TC09 (`I8` — Idempotent Resume Skipping Persisted IDs)**:
  - *Given*: Temporary `data/raw/` already containing `1001_meta.json` and `1001_text.txt` for `law_id="1001"`.
  - *When*: `run_pipeline` runs for that year with `1001` and a new `1002` in the API response.
  - *Then*: `1001` triggers zero detail/Sigen HTTP fetches, `1002` is fetched and persisted, and both appear in `index.csv`.
- **TC10 (`I8` — Deduplication Across `LEI` and `LCP` & Incremental Flush)**:
  - *Given*: Mocked API returning the same `law_id` under both `sigla="LEI"` and `sigla="LCP"`.
  - *When*: `run_pipeline` completes.
  - *Then*: `index.csv` contains strictly unique `id`s (`len(df) == df["id"].nunique()`).
- **TC11 (`I8` — Zero-Year Coverage Audit)**:
  - *Given*: Mocked API returning `[]` for year `2025` while `2024` and `2026` return records.
  - *When*: `run_pipeline(start_year=2024, end_year=2026)` completes.
  - *Then*: The returned/logged `coverage_report` explicitly flags `2025` as a zero-count gap (`missing_years == [2025]`).

### Seam S4 (`tests/unit/test_instavel_horizon.py`)
- **TC12 (`I3` — 730-Day Uncensored Horizon Classification)**:
  - *Given*: Three synthetic statutes with signature date $t_0$:
    - (a) amendment `Vide` at $t_0 + 365\text{d}$ (`<= 730d`),
    - (b) amendment `Vide` at $t_0 + 900\text{d}$ (`> 730d`) with $t_{\text{cutoff}} - t_0 = 1200\text{d}$,
    - (c) no amendment `Vide` with $t_{\text{cutoff}} - t_0 = 200\text{d} < 730\text{d}$.
  - *When*: `compute_instavel_24m` runs.
  - *Then*: Returns `1` for (a), `0` for (b), and `NaN`/`None` for (c).
- **TC13 (`I3` — Date Fallback & Invalid Event Date Guard)**:
  - *Given*: `Vide` missing `datAssinatura` but having valid `datapub` (`DD/MM/YYYY`), and a `Vide` with date earlier than $t_0$.
  - *When*: `compute_instavel_24m` runs.
  - *Then*: Uses `datapub` fallback and ignores negative delta (`t_v - t_0 < 0`).
- **TC14 (`I4` — Deduplicated CSV Persistence & Unscaled Feature Columns)**:
  - *Given*: Temporary `data/raw/index.csv` containing duplicate `id` rows.
  - *When*: `LegislacaoPreprocessor.run_pipeline()` and `LegislacaoFeatureExtractor.run_pipeline()` run.
  - *Then*: Both output CSVs contain unique `id`s, `instavel_24m` column is present, and feature columns (`flesch`, `ttr`, etc.) remain raw unscaled values.

### Seam S5 (`tests/unit/evaluation/test_metrics.py`)
- **TC15 (`I7` — Deterministic Stratified Bootstrap CI)**:
  - *Given*: Binary ground-truth `y_true` and predicted probabilities `y_prob`.
  - *When*: `stratified_bootstrap_ci(y_true, y_prob, threshold=0.5, n_bootstrap=2000, seed=42)` runs twice.
  - *Then*: Both runs yield bit-identical `(point, ci_low, ci_high)` with `ci_low <= point <= ci_high` and valid `[0, 1]` bounds.
- **TC16 (`I7` — Paired Bootstrap Delta CI)**:
  - *Given*: Model A with near-perfect predictions vs. Model B near chance on the same `y_true`.
  - *When*: `paired_bootstrap_delta_ci(y_true, prob_a, prob_b, ...)` runs.
  - *Then*: `ci_low > 0.0` (detecting real separation); identical predictions yield `point == 0.0`, `ci_low == 0.0`, `ci_high == 0.0`.
- **TC17 (`I7` — McNemar Contingency Counts & Pre-Holdout Threshold Tuner)**:
  - *Given*: Constructed binary predictions with known discordant counts `n01=8, n10=1` and validation score array.
  - *When*: `mcnemar_test` and `tune_threshold` run.
  - *Then*: McNemar exact p-value `< 0.05` (`n01=8, n10=1`) and `tune_threshold` returns the grid point in `[0.05, 0.95]` maximizing validation `Macro-F1`.

### Seam S6 (`tests/unit/evaluation/test_baselines.py`)
- **TC18 (`I4` — Fold-Scoped Classical Baselines Without Global Scaling Leakage)**:
  - *Given*: Synthetic train/val split with raw text and tabular features where train and val have strongly shifted feature magnitudes.
  - *When*: `evaluate_classical_baselines` runs `Dummy`, `TF-IDF + LogisticRegression`, and `Random Forest`.
  - *Then*: Each model runs through an isolated `sklearn.pipeline.Pipeline` fit strictly on `train` indices and returns valid probability vectors `(N_val,)` + `Macro-F1`.
- **TC19 (`FR03` — Empirical Raw vs. Sanitized Leakage Diagnostic)**:
  - *Given*: Synthetic corpus where `95%` of positives contain `(VETADO)` and `5%` of negatives do, while underlying words carry weak signal.
  - *When*: `run_raw_vs_sanitized_diagnostic` runs `TF-IDF + LR`.
  - *Then*: Reports `raw_macro_f1 > sanitized_macro_f1` and positive leakage delta `raw - sanitized > 0`.
- **TC20 (`FR09` — FP/FN Error Analysis Grouping)**:
  - *Given*: Predictions, labels, years, `tipo`, `n_tokens`, and `truncated` booleans.
  - *When*: `build_error_analysis_report` runs.
  - *Then*: Produces exact counts of `TP`, `FP`, `FN`, `TN` sliced by `year`, `tipo`, token-length bucket, and `truncated`.

### Seam S7 (`tests/unit/evaluation/test_protocol.py`)
- **TC21 (`I6` — Unbiased Continuous Early Stopping & Patience)**:
  - *Given*: Synthetic PyTorch training run using mocked backbone/tokenizer where `val_loss` reaches its minimum at epoch 1 and worsens at epochs 2–3 while `val_f1_macro` fluctuates higher noisily.
  - *When*: `run_fine_tuning(..., selection_metric="val_loss", patience=1)` executes on CPU.
  - *Then*: Best checkpoint corresponds to the minimum `val_loss` epoch (not the noisy `val_f1_macro` peak) and stops early after patience exhaustion.
- **TC22 (`FR08` / `I6` / `QG1` — Truncation Ablation & Holdout Isolation Guard)**:
  - *Given*: `LegislaBERTDataset` invoked with `(head_tokens=510, tail_tokens=0)` (`Head-only`) and `(head_tokens=0, tail_tokens=510)` (`Tail-only`), plus an evaluation config where `holdout_idx` overlaps `val_idx`.
  - *When*: Dataset encodes long synthetic text and `run_evaluation_protocol` validates splits.
  - *Then*: `Head-only` preserves only head markers, `Tail-only` preserves only tail markers, and overlapping holdout indices raise `ValueError` immediately before threshold tuning or evaluation.

---

## 3. TDD Execution Protocol (`Red -> Green -> Optimize`)

Every step `2.1–2.7` in `PLAN.md` enforces the loop below:

| Phase | Mandatory Check | Exit Criterion |
| :--- | :--- | :--- |
| **1. Red** | Write the seam's `TCxx` unit tests first against the contract in this document | `pytest tests/unit/<target>` runs and fails specifically on missing module/method or unimplemented behavior |
| **2. Green** | Implement the minimal clean module matching `IMPLEMENTATION.md` | All new `TCxx` tests AND all `70` existing tests (`FEAT-002` + `FEAT-003`) pass |
| **3. Optimize** | Refactor duplicate helpers, vectorize bootstrap/metrics, audit `4 GB VRAM ceiling` defaults & regex compile cost | `ruff check src/ tests/ scripts/` passes (`0` errors), coverage `--cov-fail-under=85` passes globally and on `src/scraper.py` + new modules |

---

## 4. Quality Gates (Definition of Done)

| Gate | Criterion | Current Status |
| :--- | :--- | :--- |
| QG1 | All `70` existing `FEAT-002` + `FEAT-003` tests pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 parity (`Δ <= 0.002`) | *Pending Phase 2* |
| QG2 | Invariants `I1`–`I8` each covered by automated offline unit tests (`TC01`–`TC22`) | *Pending Phase 2* |
| QG3 | Total test coverage `>= 85%`, with `src/scraper.py >= 85%` and every new module `>= 85%` | *Pending Phase 2* |
| QG4 | Expanded `2010–2026` corpus collected with non-zero coverage across years (including `2025`), zero `id` duplicates, near-duplicate audit done, and HF Dataset Repo `revision` SHA recorded | *Pending Phase 2* |
| QG5 | Empirical `M-09` diagnostic (`raw` vs. `sanitized` `TF-IDF + LR`) logged and quantified | *Pending Phase 2* |
| QG6 | Full benchmark executed on identical folds (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT` + truncation ablation) with `Peak CUDA VRAM < 3.8 GB` recorded | *Pending Phase 2* |
| QG7 | Frozen $\tau^*$ untouched holdout evaluation, bootstrap 95% CIs (`B=2000`), McNemar test, and qualitative FP/FN error analysis logged in MLflow and Section 5 below | *Pending Phase 2* |
| QG8 | `ADR-0004` authored, `ruff check` clean, zero PII/local paths/hardware models in git, and SDD artifacts finalized | *Pending Phase 2* |

---

## 5. Empirical Evidence & Benchmark Results *(To Be Populated in Phase 2)*

### 5.1. Unit Test Suite & Coverage Gate
*(Pending Phase 2 execution — paste `pytest --cov=src --cov-fail-under=85` summary and `verify_parity.py` output.)*

### 5.2. Historical Corpus Coverage (`2010–2026`) & Near-Duplicate Audit
*(Pending Phase 2 execution — per-year counts `2010..2026`, class counts for `teve_veto` and `instavel_24m`, Hugging Face Dataset Repo `revision` SHA.)*

### 5.3. Empirical `M-09` Leakage Diagnostic (`raw` vs. `sanitized`)
*(Pending Phase 2 execution — `TF-IDF + LogisticRegression` Macro-F1 and Recall before vs. after `sanitize_veto_markers`.)*

### 5.4. Paired Benchmark & Bootstrap 95% CIs (`teve_veto` & `instavel_24m`)
*(Pending Phase 2 execution — Expanding-Window Temporal CV, Frozen-$\tau^*$ Untouched Holdout, 5-Fold Random Control, `Paired Δ Macro-F1 CI_95%`, and McNemar p-values.)*

### 5.5. Truncation Ablation, Error Analysis & Hardware Telemetry
*(Pending Phase 2 execution — `Head-Tail (128+382)` vs. `Head-only (510+0)` vs. `Tail-only (0+510)`, FP/FN breakdown, MLflow run IDs, and `Peak CUDA VRAM` in MB.)*
