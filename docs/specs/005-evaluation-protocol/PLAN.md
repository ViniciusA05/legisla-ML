# PLAN — Pre-Sanction MP→PLV Corpus, Rigorous Holdout Evaluation & Minimal MLflow Registry (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Phase** | Stage 1 (Post-`v0.2.0` Scientific Audit & Benchmark Rigor) |
| **Timebox** | Strict **2-week** execution window |
| **Owner** | Tech Lead |
| **Status** | Phase 2 — Verified |

---

## 1. Work Breakdown Structure (WBS)

```mermaid
flowchart TD
    P0["Spike G0 Merged into develop (scripts/spike_g0_probe.py)"] --> P1["Phase 1 Amended (Tests-First): SPEC -> PLAN -> TESTS -> IMPLEMENTATION -> QUICKSTART"]
    P1 --> G1{{"Hard Gate: Tech Lead approval"}}

    subgraph "Phase 2: Execution (post-approval, Red -> Green -> Optimize, 2-week timebox)"
        G1 -->|Approved| S1["2.1 Cascading pymupdf extraction & pre-sanction guard (TC01-TC03, I1)"]
        S1 --> S2["2.2 Shared splits + verify_parity & max|Δ score| (TC04-TC06, I2, I4)"]
        S2 --> S3["2.3 MP->PLV & CN Vetos collector + 2024 diagnostic (TC07-TC10, I6)"]
        S3 --> S4["2.4 Evaluation metrics: bootstrap CIs, McNemar, tune_threshold (TC11-TC13, I6)"]
        S4 --> S5["2.5 Fold-scoped baselines & error analysis (TC14-TC15, I3)"]
        S5 --> S6["2.6 Protocol orchestrator, unbiased trainer & MLflow Registry helper (TC16-TC18, I5)"]
        S6 --> S7["2.7 Collect 2015-2026 MP->PLV corpus, check 2024 & push HF Dataset"]
        S7 --> S8["2.8 GPU benchmark, holdout scoring, Registry @champion & ADR-0004"]
        S8 --> S9["2.9 Evidence closure in TESTS, QUICKSTART, PLAN, SPEC"]
    end

    S9 --> PR["PR to develop, merge, prune branch"]
```

Steps `2.1–2.6` execute strictly via **Red → Green → Optimize** using offline CPU unit tests (`NFR01`) before running network collection (`2.7`) or GPU training (`2.8`). Every step ends with clean `ruff check`, green `pytest`, and an atomic commit per `docs/agents/git-and-pr.md`.

---

## 2. Sequential Execution Steps

### Step 1: Phase 1 Amendment & Hard Gate (Current Step)
- [x] Execute Spike G0 (`scripts/spike_g0_probe.py` across `2010/2015/2019/2021/2024`, `0` errors), validate `GO-com-ressalva` (`2015–2026` primary corpus), and merge `spike/g0-mp-plv` into `develop`.
- [x] Amend the 5 Phase 1 SDD artifacts in `docs/specs/005-evaluation-protocol/` to `FEAT-005-lite` (`D-12`, `D-14`, `D-16`, `D-17`).
- [x] **HARD GATE**: Tech Lead reviews the amended `FEAT-005-lite` package (`SPEC.md`, `PLAN.md`, `TESTS.md`, `IMPLEMENTATION.md`, `QUICKSTART.md`) and approves before any `src/` or `tests/` edits begin.

### Step 2: Cascading `pymupdf` Extraction & Pre-Sanction Guard (Phase 2.1 — FR02, I1)
- [x] **Red**: Create `tests/unit/test_pdf_extraction.py` implementing `TC01`–`TC03` from `TESTS.md` (mocked/synthetic PDF bytes: selectable text vs. image-only scanned PDF, cascade fallback `PLV → RDF → Senado`, defensive `(VETADO)` marker scan); confirm failure.
- [x] **Green**: Add `pymupdf` (`fitz`) to `pyproject.toml` and implement `src/pdf_extraction.py` (`extract_pdf_text`, `extract_with_cascade`, `check_post_sanction_markers`).
- [x] **Optimize**: Handle `/CIDFont` + empty/corrupt stream edge cases cleanly, verify `ruff check` and `>= 85%` module coverage.
- [x] Commit: `feat(feat-005): add cascading pymupdf extractor and pre-sanction guard`.

### Step 3: Shared Splits Module & Parity Metrics Refactor (Phase 2.2 — FR03, FR06, I2, I4)
- [x] **Red**: Create `tests/unit/test_splits.py` implementing `TC04`–`TC06`; confirm failure (`ModuleNotFoundError: src.splits`).
- [x] **Green**: Implement `src/splits.py` (`load_deduplicated_corpus`, `build_temporal_holdout_split`, `build_stratified_kfold_splits`, `build_legacy_validation_split`) and update `scripts/verify_parity.py` to call `build_legacy_validation_split` (`E-05`) and compute `max_abs_score_diff`.
- [x] **Optimize**: Remove duplicate split code in `src/train_legislabl_bert.py`, run `pytest` (`70+` tests green) and `scripts/verify_parity.py` confirming `Macro-F1 = 0.733990` (`Δ = 0.0`).
- [x] Commit: `refactor(feat-005): centralize splits and extend verify_parity score diff`.

### Step 4: Unified `MP → PLV` & CN Vetos Collector (Phase 2.3 — FR01, I6)
- [x] **Red**: Create `tests/unit/test_mp_ingestion.py` implementing `TC07`–`TC10` (100% mocked Câmara/Senado HTTP + XML `./Vetos/Veto` with `MPV`/`PLV` filter, retry/backoff, idempotent resume, coverage audit); confirm failure.
- [x] **Green**: Implement `src/mp_ingestion.py` (`MPPLVCollector`) reusing `requests.Session` + `Retry`, `timeout=(10, 60)`, Câmara `MPV`/`PLV`/`RDF`, Senado `/processo/documento`, `ListaVetosAnoCN{ano}.xml` (without `/cn/`), and `src/pdf_extraction.py`.
- [x] **Optimize**: Extract shared HTTP/XML parsing helpers, verify `>= 85%` coverage and `ruff check`.
- [x] Commit: `feat(feat-005): add resilient MP->PLV and CN vetoes collector`.

### Step 5: Statistical Evaluation Metrics (Phase 2.4 — FR05, I6)
- [x] **Red**: Create `tests/unit/evaluation/test_metrics.py` implementing `TC11`–`TC13` (`stratified_bootstrap_ci`, `paired_bootstrap_delta_ci`, `mcnemar_test`, `tune_threshold`); confirm failure.
- [x] **Green**: Implement `src/evaluation/metrics.py` per `IMPLEMENTATION.md`.
- [x] **Optimize**: Vectorize inner F1/confusion computations for `< 1s` at `B=2000`, verify deterministic seeded runs and `>= 85%` coverage.
- [x] Commit: `feat(feat-005): add stratified bootstrap CIs, threshold tuner, and mcnemar test`.

### Step 6: Fold-Scoped Baselines & Error Analysis (Phase 2.5 — FR05, I3)
- [x] **Red**: Create `tests/unit/evaluation/test_baselines.py` implementing `TC14`–`TC15` (fold-scoped `Pipeline` for `Dummy`, `TF-IDF+LR`, `Random Forest`; FP/FN breakdown by `year`, `source_tier`, `token_bucket`, `truncated`); confirm failure.
- [x] **Green**: Implement `src/evaluation/baselines.py` and `src/evaluation/error_analysis.py`.
- [x] **Optimize**: Share pipeline scoring logic, confirm zero global scaling leakage (`I3`), verify `ruff check` and coverage (`100%`).
- [ ] Commit (ready in working tree awaiting Tech Lead sign-off).

### Step 7: Protocol Orchestrator, Unbiased Trainer & Minimal Registry (Phase 2.6 — FR04–FR06, I5)
- [x] **Red**: Create `tests/unit/evaluation/test_protocol.py` implementing `TC16`–`TC18` (continuous `val_loss`/`val_pr_auc` early stopping + `patience`, holdout overlap guard, minimal MLflow Registry `@candidate` → `@champion` parity + 3-layer analytical gate logic); confirm failure.
- [x] **Green**: Update `src/train_legislabl_bert.py` (preserving all `FEAT-002`/`FEAT-003` exports) and implement `src/evaluation/parity.py`, `src/evaluation/protocol.py`, `src/evaluation/registry.py`, and `scripts/run_evaluation.py`.
- [x] **Optimize**: Confirm `Peak CUDA VRAM` telemetry, run full `pytest tests/unit --cov=src --cov-fail-under=85` (`95 passed`, `93.39%` coverage), and re-verify `scripts/verify_parity.py`.
- [ ] Commit (ready in working tree awaiting Tech Lead sign-off).

### Step 8: `2015–2026` MP→PLV Collection, `2024` Check & HF Dataset Versioning (Phase 2.7 — QG4)
- [x] Run `src/mp_ingestion.py --start-year 2015 --end-year 2026` (`410` MPs, `155` vetoes, `0` errors), inspect `2024` anomaly (`senado_norma_only=0`, `13` conversions / `0` vetoes in `conv_year=2024`), and lock `val_years=(2022, 2023)` / `holdout_years=(2024, 2025, 2026)`.
- [x] Audit deduplication (`0` duplicates), near-duplicates (`0` SHA-256 collisions), and `check_post_sanction_markers` (`0` hits among veto positives). `2010–2014` extension not needed.
- [ ] Publish clean corpus (`mp_plv_clean.csv`, `mp_plv_features.csv`, `SHA256SUMS.txt`, `DATASET_CARD.md`) to private HF Dataset Repo (local checksums & card prepared; upload pending Tech Lead credentials/namespace).

### Step 9: GPU Benchmark, Minimal Registry Promotion & `ADR-0004` (Phase 2.8 — QG5–QG7)
- [x] Run `scripts/run_evaluation.py` across `(train / internal_val / untouched_holdout)` for `Dummy`, `TF-IDF+LR`, `Random Forest`, and `LegislaBERT`, capturing `Peak CUDA VRAM = 2758.12 MB (< 3.8 GB)`, frozen-$\tau^*$ holdout metrics, bootstrap 95% CIs (`B=2000`), McNemar test, CPU 5-fold classical control, and error analysis.
- [x] Register trained `LegislaBERT` candidate in local SQLite MLflow Model Registry (`legislabert-veto` `v1` `@candidate`), validate slim serving parity (`max_abs_score_diff = 0.000415`, `abs_diff_macro_f1 = 0.0`), and promote `@champion` via 3-layer analytical gate (`strict_beats_tfidf=false`, `strict_beats_rf=false`).
- [x] Author `docs/adr/0004-deduplicated-evaluation-gates.md` reconciling legacy `FEAT-001` thresholds (`0.90 / 0.85`).
- [ ] Commit `docs(adr): add adr-0004 reconciling evaluation quality gates` (ready in working tree awaiting Tech Lead sign-off).

### Step 10: Evidence Closure & Integration (Phase 2.9 — QG7)
- [x] Populate Section 5 (`Empirical Evidence & Benchmark Results`) in `TESTS.md`, verify `IMPLEMENTATION.md` matches final signatures, update `QUICKSTART.md`, and mark `SPEC.md` / `PLAN.md` as `Phase 2 — Verified`.
- [x] Run final `ruff check`, `pytest --cov=src --cov-fail-under=85`, `scripts/verify_parity.py`, and `NFR07` hygiene audit.
- [ ] Commit changes, open PR to `develop`, confirm CI 3/3 green, merge, and prune branch.

---

## 3. Execution Budget (2-Week Timebox)

| Workload | Estimated Effort | Contingency |
| :--- | :--- | :--- |
| Phase 2.1–2.6 TDD modules (6 seams, `TC01`–`TC18`) | ~`5–6 days` | Keep all tests CPU/mock-based (`NFR01`); cut zero-value abstractions |
| Phase 2.7 `2015–2026` MP→PLV ingestion + `2024` check | ~`1–2 days` (`~20–30 min` runtime) | Resumable per MP; `2010–2014` remains optional fallback only |
| Phase 2.8 GPU benchmark + Registry + `ADR-0004` | ~`1–2 days` (`~15 min` GPU) | Single temporal split + `fp16` (`B=4, A=4`) keeps GPU time minimal under 4 GB VRAM |
| Phase 2.9 SDD closure & PR | ~`1 day` | Strict timebox: report negative/inconclusive CIs honestly if `CI_95%(Δ) <= 0` |
