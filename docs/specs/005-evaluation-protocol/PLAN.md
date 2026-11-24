# PLAN — Historical Dataset Expansion, Leakage Sanitization & Rigorous Evaluation Protocol

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Phase** | Stage 1 (Post-`v0.2.0` Scientific Audit & Benchmark Rigor) |
| **Owner** | Tech Lead |
| **Status** | Phase 1 — Plan Complete (Pending Tech Lead Hard Gate) |

---

## 1. Work Breakdown Structure (WBS)

```mermaid
flowchart TD
    P0["Skill Integration: .agents/skills/security-audit + skills-lock.json"] --> P1["Phase 1 (Tests-First): SPEC -> PLAN -> TESTS -> IMPLEMENTATION -> QUICKSTART"]
    P1 --> G1{{"Hard Gate: Tech Lead approval"}}

    subgraph "Phase 2: Execution (post-approval, Red -> Green -> Optimize)"
        G1 -->|Approved| S1["2.1 Text sanitization (TC01-TC03, I1)"]
        S1 --> S2["2.2 Shared splits + verify_parity refactor (TC04-TC07, I2, I5)"]
        S2 --> S3["2.3 Scraper resilience & resume (TC08-TC11, I8)"]
        S3 --> S4["2.4 Target instavel_24m & unscaled features (TC12-TC14, I3, I4)"]
        S4 --> S5["2.5 Evaluation metrics: bootstrap CIs & McNemar (TC15-TC17, I7)"]
        S5 --> S6["2.6 Baselines, M-09 probe & error analysis (TC18-TC20, I4)"]
        S6 --> S7["2.7 Protocol orchestrator & trainer refactor (TC21-TC22, I6)"]
        S7 --> S8["2.8 Historical collection (2010–2026), audit & HF Dataset Repo"]
        S8 --> S9["2.9 GPU benchmark, ablations, MLflow & ADR-0004"]
        S9 --> S10["2.10 Evidence closure in TESTS, QUICKSTART, PLAN, SPEC"]
    end

    S10 --> PR["PR to develop, merge, prune branch"]
```

Steps `2.1–2.7` execute strictly via **Red → Green → Optimize** using offline CPU unit tests (`NFR01`) before running network scraping (`2.8`) or GPU training (`2.9`). Every step ends with clean `ruff check`, green `pytest`, and an atomic commit per `docs/agents/git-and-pr.md`.

---

## 2. Sequential Execution Steps

### Step 1: 5-Artifact Phase 1 Package & Hard Gate (Current Step)
- [x] Inspect `src/scraper.py`, `src/preprocessing.py`, `src/features.py`, `src/model.py`, `src/legislabert.py`, `src/train_legislabl_bert.py`, `scripts/verify_parity.py`, `docs/agents/*`, `GLOSSARY.md`, and `data/processed/*`.
- [x] Create branch `feat/005-evaluation-protocol` from `develop` and commit `cloudflare/security-audit-skill` (`chore(agents): add cloudflare security-audit skill`).
- [x] Update SDD governance (`AGENTS.md` and `docs/agents/sdd-workflow.md`) to enforce 5 prescriptive Phase 1 artifacts in tests-first order (`SPEC -> PLAN -> TESTS -> IMPLEMENTATION -> QUICKSTART`) and `Red -> Green -> Optimize` in Phase 2.
- [x] Author full Phase 1 package in `docs/specs/005-evaluation-protocol/` (`SPEC.md` -> `PLAN.md` -> `TESTS.md` -> `IMPLEMENTATION.md` -> `QUICKSTART.md`) and commit atomically (`docs(feat-005): complete 5-artifact phase 1 sdd package (tests-first)`).
- [ ] **HARD GATE**: Present the 5-artifact package, `M-09` findings, and sign-off decisions (`D1`–`D8`) to the Tech Lead. **Zero `src/` or `tests/` edits before explicit approval.**

### Step 2: Post-Sanction Leakage Sanitization (Phase 2.1 — FR03, I1)
- [ ] **Red**: Create `tests/unit/test_sanitization.py` implementing `TC01`–`TC03` from `TESTS.md`; confirm failure (`ModuleNotFoundError: src.sanitization`).
- [ ] **Green**: Implement `src/sanitization.py` (`SanitizationResult`, `sanitize_veto_markers`) per `IMPLEMENTATION.md` and wire `sanitize: bool = True` into `src/preprocessing.py`.
- [ ] **Optimize**: Compile regex patterns at module scope, inspect edge cases for zero residual stubs (`§ 6º .`), verify `ruff check` and `>= 85%` module coverage.
- [ ] Commit: `feat(feat-005): add post-sanction veto marker sanitization module`.

### Step 3: Shared Splits Module & Parity Refactor (Phase 2.2 — FR06, I2, I5)
- [ ] **Red**: Create `tests/unit/test_splits.py` implementing `TC04`–`TC07`; confirm failure (`ModuleNotFoundError: src.splits`).
- [ ] **Green**: Implement `src/splits.py` (`load_deduplicated_corpus`, `build_expanding_temporal_splits`, `build_stratified_kfold_splits`, `build_legacy_validation_split`) and refactor `scripts/verify_parity.py` to call `build_legacy_validation_split` (`E-05`).
- [ ] **Optimize**: Eliminate remaining split duplication in `src/train_legislabl_bert.py`, run `pytest` (`70+` tests green) and `scripts/verify_parity.py` against `models/slim_teve_veto.pt` confirming `Macro-F1 = 0.733990` (`Δ = 0.0`).
- [ ] Commit: `refactor(feat-005): centralize deduplicated and temporal splits in src/splits.py`.

### Step 4: Scraper Hardening & Offline Tests (Phase 2.3 — FR01, I8)
- [ ] **Red**: Create `tests/unit/test_scraper_resilience.py` implementing `TC08`–`TC11` (100% mocked HTTP); confirm failure against current `src/scraper.py` (silent swallow, no retry/resume/CLI).
- [ ] **Green**: Refactor `src/scraper.py` with `requests.Session`, `urllib3.Retry`, `timeout=(10, 60)`, structured logging, idempotent resume, incremental `index.csv` flush, CLI flags, and coverage report.
- [ ] **Optimize**: Deduplicate request error handling into a shared helper, verify `src/scraper.py` coverage rises from `80%` to `>= 85%` and `ruff check` passes.
- [ ] Commit: `feat(scraper): add retry backoff, resumable checkpointing, and coverage audit`.

### Step 5: Right-Censoring-Free `instavel_24m` & Scale Integrity (Phase 2.4 — FR04, FR05, I3, I4)
- [ ] **Red**: Create `tests/unit/test_instavel_horizon.py` implementing `TC12`–`TC14` (`730d` horizon, `< 730d -> NaN`, deduplicated CSV output); confirm failure.
- [ ] **Green**: Implement `compute_instavel_24m` and ID deduplication in `src/features.py` + `src/preprocessing.py` per `IMPLEMENTATION.md`, preserving `teve_veto` and `instavel`.
- [ ] **Optimize**: Isolate date parsing helper, confirm zero scaling leakage (`I4`), verify all tests and `ruff check`.
- [ ] Commit: `feat(feat-005): add uncensored instavel_24m target and deduplicated processing`.

### Step 6: Statistical Evaluation Metrics (Phase 2.5 — FR08, I7)
- [ ] **Red**: Create `tests/unit/evaluation/test_metrics.py` implementing `TC15`–`TC17` (stratified bootstrap CIs, paired delta CI, McNemar exact/chi-square, `tune_threshold`); confirm failure.
- [ ] **Green**: Implement `src/evaluation/metrics.py` per `IMPLEMENTATION.md`.
- [ ] **Optimize**: Vectorize confusion/F1 inner computations for `< 1s` execution at `B=2000`, verify deterministic seeded behavior and `>= 85%` coverage.
- [ ] Commit: `feat(feat-005): add stratified bootstrap CIs, threshold tuner, and mcnemar test`.

### Step 7: Classical Baselines & Error Analysis Modules (Phase 2.6 — FR05, FR08, FR09, I4)
- [ ] **Red**: Create `tests/unit/evaluation/test_baselines.py` implementing `TC18`–`TC20` (fold-scoped `Pipeline`s, `raw` vs. `sanitized` diagnostic, FP/FN error breakdown); confirm failure.
- [ ] **Green**: Implement `src/evaluation/baselines.py` and `src/evaluation/error_analysis.py`.
- [ ] **Optimize**: Ensure shared pipeline evaluation helper with zero duplicate metric loops, verify `ruff check` and coverage.
- [ ] Commit: `feat(feat-005): add fold-scoped baselines and fp-fn error analysis`.

### Step 8: Evaluation Protocol Orchestrator & Unbiased Trainer Refactor (Phase 2.7 — FR07–FR09, I6)
- [ ] **Red**: Create `tests/unit/evaluation/test_protocol.py` implementing `TC21`–`TC22` (`val_loss`/`val_pr_auc` early stopping + `patience`, ablation `(head_tokens, tail_tokens)` pass-through, holdout isolation); confirm failure.
- [ ] **Green**: Update `src/legislabert.py` and `src/train_legislabl_bert.py` (keeping all `FEAT-002`/`FEAT-003` re-exports intact), and implement `src/evaluation/protocol.py` + `scripts/run_evaluation.py`.
- [ ] **Optimize**: Confirm `Peak CUDA VRAM` telemetry helper, run complete `pytest tests/unit --cov=src --cov-fail-under=85` verifying `QG1` (all `70` legacy tests unmodified) and `QG3` (`>= 85%`), then run `scripts/verify_parity.py`.
- [ ] Commit: `feat(feat-005): add unbiased early stopping, truncation ablation, and evaluation protocol CLI`.

### Step 9: Historical Corpus Collection (`2010–2026`), Audit & HF Dataset Versioning (Phase 2.8 — FR01, FR02, QG4)
- [ ] Execute `src/scraper.py --start-year 2010 --end-year 2026 --limit-per-year <approved-cap>` with resumable disk persistence; verify non-zero coverage across all years (specifically confirming `2025` is populated).
- [ ] Run `src/preprocessing.py` and `src/features.py`; run near-duplicate audit across `(tipo, numero, ano)` and normalized text hashes.
- [ ] Create private Hugging Face Dataset Repo `<hf-namespace>/leis-federais-2010-2026`, upload processed CSVs + `index.csv` + `SHA256SUMS.txt` + Dataset Card, and record the immutable `revision` SHA.

### Step 10: GPU Benchmark Execution, Diagnostics & `ADR-0004` (Phase 2.9 — QG5–QG8)
- [ ] Execute `M-09` diagnostic (`raw` vs. `sanitized` `TF-IDF + LR`) and record empirical leakage effect.
- [ ] Execute full GPU benchmark (`scripts/run_evaluation.py`) for `teve_veto` and `instavel_24m`:
  - Expanding-window temporal CV + untouched holdout + `5-fold` random control (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT`);
  - Primary-split truncation ablation (`Head-Tail` vs. `Head-only` vs. `Tail-only`);
  - Frozen $\tau^*$ holdout scoring, bootstrap 95% CIs (`B=2000`), McNemar test, FP/FN error analysis, and `Peak CUDA VRAM` (`< 3.8 GB`).
- [ ] Author `docs/adr/0004-deduplicated-evaluation-gates.md` reconciling `FEAT-001` gates (`0.90 / 0.85`).
- [ ] Commit: `docs(adr): add adr-0004 reconciling evaluation quality gates`.

### Step 11: Evidence Closure & Integration (Phase 2.10 — QG8)
- [ ] Populate Section 5 (`Empirical Evidence & Benchmark Results`) in `TESTS.md`, verify `IMPLEMENTATION.md` matches final signatures 1:1, update `QUICKSTART.md` phase tracker and verified CLI commands, and mark `SPEC.md` / `PLAN.md` as `Phase 2 — Verified`.
- [ ] Run final `ruff check`, `pytest --cov=src --cov-fail-under=85`, `scripts/verify_parity.py`, and anti-leakage grep audit.
- [ ] Commit `docs(feat-005): record phase 2 verification evidence and close sdd`, open PR to `develop`, confirm CI 3/3 green, merge, and prune branch.

---

## 3. Execution Budget & Contingencies

| Workload | Estimated Time / Resource | Contingency |
| :--- | :--- | :--- |
| Historical scraping (`2010–2026`, `limit=200/yr`) | ~`45–90 min` network-bound (resumable per statute) | Interrupted runs resume seamlessly from `data/raw/`; slow/failing years logged and retried individually via `--start-year Y --end-year Y`. |
| GPU training (`3–4` temporal folds + `5-fold` control + `2` ablations, `fp16`, `B=4, A=4`, `4 GB VRAM ceiling`) | ~`3–5 min` per fold depending on corpus size (`~30–60 min` total) | If total runtime exceeds budget, run primary temporal split + `3` expanding windows + `5-fold` control first (`D7`), keeping ablation on primary split only. |
| Bootstrap (`B=2000`) & classical baselines (`TF-IDF+LR`, `RF`) | `< 2 min` on CPU | Vectorized NumPy/scikit-learn with fixed seed (`42`). |
