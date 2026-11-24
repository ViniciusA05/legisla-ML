# PLAN — Historical Dataset Expansion, Leakage Sanitization & Rigorous Evaluation Protocol

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Phase** | Stage 1 (Post-`v0.2.0` Scientific Audit & Benchmark Rigor) |
| **Owner** | Tech Lead |
| **Status** | Phase 1 — Plan (Pending Tech Lead Approval) |

---

## 1. Work Breakdown Structure (WBS)

```mermaid
flowchart TD
    P0["Skill Integration: .agents/skills/security-audit + skills-lock.json"] --> P1["Phase 1: SPEC.md and PLAN.md"]
    P1 --> G1{{"Hard Gate: Tech Lead approval"}}

    subgraph "Phase 2: Execution (post-approval, TDD)"
        G1 -->|Approved| S1["2.1 Text sanitization module (src/sanitization.py, I1)"]
        S1 --> S2["2.2 Shared splits module (src/splits.py) + verify_parity refactor (I2, I5)"]
        S2 --> S3["2.3 Scraper hardening (Retry, timeout 10/60, resume, CLI, I8)"]
        S3 --> S4["2.4 Feature extractor: instavel_24m + unscaled feature integrity (I3, I4)"]
        S4 --> S5["2.5 Evaluation metrics: bootstrap CIs, PR-AUC, McNemar (I7)"]
        S5 --> S6["2.6 Classical baselines & raw-vs-sanitized M-09 diagnostic (I4)"]
        S6 --> S7["2.7 Training/eval protocol: early stopping, frozen tau, Peak VRAM, error analysis (I6)"]
        S7 --> S8["2.8 Historical corpus collection (2010–2026), near-dup audit & HF Dataset versioning"]
        S8 --> S9["2.9 GPU benchmark, ablations, MLflow logging & ADR-0004"]
        S9 --> S10["2.10 SDD closure: IMPLEMENTATION, TESTS, QUICKSTART"]
    end

    S10 --> PR["PR to develop, merge, prune branch"]
```

Steps `2.1–2.7` proceed strictly TDD-first (`Red -> Green -> Refactor`) in pure CPU/offline unit tests before launching long-running network scraping (`2.8`) or GPU training (`2.9`). Every step ends with clean `ruff check` and green `pytest`, committed atomically per `docs/agents/git-and-pr.md`.

---

## 2. Sequential Execution Steps

### Step 1: Specification & Hard Gate (Phase 1 — Current Step)
- [x] Inspect `src/scraper.py`, `src/preprocessing.py`, `src/features.py`, `src/model.py`, `src/legislabert.py`, `src/train_legislabl_bert.py`, `scripts/verify_parity.py`, `docs/agents/*`, `GLOSSARY.md`, and `data/processed/*`.
- [x] Create branch `feat/005-evaluation-protocol` from `develop` and commit `cloudflare/security-audit-skill` (`chore(agents): add cloudflare security-audit skill`).
- [x] Draft `docs/specs/005-evaluation-protocol/SPEC.md` and `PLAN.md` and commit atomically: `docs(feat-005): add phase 1 spec and plan for evaluation protocol`.
- [ ] **HARD GATE**: Present `SPEC.md`, `PLAN.md`, `M-09` findings, and sign-off questions (`D1`–`D8`) to the Tech Lead. **Zero `src/` or `tests/` edits before explicit approval.**

### Step 2: Post-Sanction Leakage Sanitization (Phase 2.1 — FR03, I1)
- [ ] **Red** `tests/unit/test_sanitization.py`:
  - Fixtures with real Sigen clause patterns: `§ 6º (VETADO).`, `Art. 24. (VETADO).`, `Parágrafo único. : (VETADO).`, `XXVII – (VETADO).`, `c) (VETADO);`, `3. (VETADO);`, plus genuine non-vetoed articles that must stay untouched.
  - Assert complete vetoed structural units are stripped without leaving dangling `§ 6º .` stubs, and non-vetoed text (including legitimate legislative references like *"nos termos da lei"* or substantive clauses) remains intact.
- [ ] **Green** `src/sanitization.py`: implement `SanitizationResult` dataclass and `sanitize_veto_markers(text: str)`. Wire optional `sanitize: bool = True` into `src/preprocessing.py`.
- [ ] Commit: `feat(feat-005): add post-sanction veto marker sanitization module`.

### Step 3: Shared Splits Module & Parity Refactor (Phase 2.2 — FR06, I2, I5)
- [ ] **Red** `tests/unit/test_splits.py`:
  - Assert strict zero `id` overlap and chronological bounds ($\max t_{\text{train}} < \min t_{\text{val}} < \min t_{\text{holdout}}$) for `build_expanding_temporal_splits`.
  - Assert `build_stratified_kfold_splits` preserves class stratification and zero overlap.
  - Assert `build_legacy_validation_split` matches the exact `v0.2.0` `train_test_split(..., test_size=0.2, random_state=42, stratify=...)` output on synthetic duplicated fixtures (`I5`).
- [ ] **Green** `src/splits.py`: implement `load_deduplicated_corpus`, `build_expanding_temporal_splits`, `build_stratified_kfold_splits`, and `build_legacy_validation_split`.
- [ ] Refactor `scripts/verify_parity.py` to call `src.splits.build_legacy_validation_split` directly (closing `E-05`), and verify `pytest` + `verify_parity.py` on existing `v0.2.0` slim checkpoint stay unchanged.
- [ ] Commit: `refactor(feat-005): centralize deduplicated and temporal splits in src/splits.py`.

### Step 4: Scraper Hardening & Offline Tests (Phase 2.3 — FR01, I8)
- [ ] **Red** `tests/unit/test_scraper_resilience.py` (100% mocked HTTP, zero network):
  - Timeout/5xx triggers `Retry` backoff and structured log warning rather than silent empty return without trace;
  - Resume behavior skips `law_id`s already present with `*_meta.json` and `*_text.txt` in `data/raw/`;
  - Duplicate `id`s returned across `LEI` and `LCP` produce unique `index.csv` entries;
  - Year-coverage check flags any year in `[start_year, end_year]` with `0` collected records.
- [ ] **Green** `src/scraper.py`: add `requests.Session` + `urllib3.Retry`, `timeout=(10, 60)`, structured logging, incremental flush/resume, CLI (`--start-year`, `--end-year`, `--limit-per-year`, `--sleep-seconds`), and coverage summary. Elevate `src/scraper.py` coverage from `80%` to `>= 85%`.
- [ ] Commit: `feat(scraper): add retry backoff, resumable checkpointing, and coverage audit`.

### Step 5: Right-Censoring-Free `instavel_24m` & Scale Integrity (Phase 2.4 — FR04, FR05, I3, I4)
- [ ] **Red** `tests/unit/test_instavel_horizon.py`:
  - Statute with amendment `Vide` at `365d` -> `instavel_24m = 1`;
  - Statute with amendment `Vide` at `900d` and $t_{\text{cutoff}} - t_0 \ge 730\text{d}$ -> `instavel_24m = 0`;
  - Recent statute with no amendment and $t_{\text{cutoff}} - t_0 = 200\text{d} < 730\text{d}$ -> `instavel_24m = NaN` (`I3`);
  - Deduplication on `id` inside `LegislacaoPreprocessor.run_pipeline()` and `LegislacaoFeatureExtractor.run_pipeline()`.
- [ ] **Green** `src/features.py` & `src/preprocessing.py`: implement `compute_instavel_24m` using `datAssinatura`/`datapub`, persist `data` + `instavel_24m`, preserve `instavel`, and drop duplicate IDs at CSV write time.
- [ ] Commit: `feat(feat-005): add uncensored instavel_24m target and deduplicated processing`.

### Step 6: Statistical Evaluation Metrics (Phase 2.5 — FR08, I7)
- [ ] **Red** `tests/unit/evaluation/test_metrics.py`:
  - Stratified bootstrap CI (`B=2000`, fixed seed) is deterministic and respects `(n_neg, n_pos)` per draw;
  - Paired bootstrap delta CI detects synthetic separation (`CI lower > 0`) vs. tie (`CI spans 0`);
  - McNemar statistic matches analytical counts on constructed $2 \times 2$ contingency table;
  - `tune_threshold` maximizes `Macro-F1` on validation scores only.
- [ ] **Green** `src/evaluation/metrics.py`: implement `compute_classification_metrics`, `stratified_bootstrap_ci`, `paired_bootstrap_delta_ci`, `mcnemar_test`, and `tune_threshold`.
- [ ] Commit: `feat(feat-005): add stratified bootstrap CIs, threshold tuner, and mcnemar test`.

### Step 7: Classical Baselines & Error Analysis Modules (Phase 2.6 — FR05, FR08, FR09, I4)
- [ ] **Red** `tests/unit/evaluation/test_baselines.py`:
  - `Dummy`, `TF-IDF + LogisticRegression`, and `Random Forest` run inside fold-scoped `Pipeline`s (zero global fit leakage);
  - Raw vs. sanitized `TF-IDF + LR` diagnostic cleanly reveals higher artificial F1 on un-sanitized synthetic `(VETADO)` corpus;
  - Error analysis groups FPs/FNs cleanly by `year`, `tipo`, token bucket, and `truncated`.
- [ ] **Green** `src/evaluation/baselines.py` and `src/evaluation/error_analysis.py`.
- [ ] Commit: `feat(feat-005): add fold-scoped baselines and fp-fn error analysis`.

### Step 8: Evaluation Protocol Orchestrator & Unbiased Trainer Refactor (Phase 2.7 — FR07, FR08, FR09, I6)
- [ ] **Red** `tests/unit/evaluation/test_protocol.py`:
  - Verify `train_legislabl_bert.py` supports `selection_metric in ("val_loss", "val_pr_auc")` and `patience`, selecting the checkpoint without peeking at `val_f1_macro` (`I6`);
  - Verify `LegislaBERTDataset` / `head_tail_encode` passes custom `(head_tokens, tail_tokens)` (`510+0` Head-only, `0+510` Tail-only, `128+382` Head-Tail) cleanly;
  - Verify all existing `FEAT-002` + `FEAT-003` tests remain green unmodified (`QG1`).
- [ ] **Green** `src/legislabert.py`, `src/train_legislabl_bert.py`, `src/evaluation/protocol.py`, and `scripts/run_evaluation.py`.
- [ ] Commit: `feat(feat-005): add unbiased early stopping, truncation ablation, and evaluation protocol CLI`.

### Step 9: Historical Corpus Collection (`2010–2026`), Audit & HF Dataset Versioning (Phase 2.8 — FR01, FR02, QG4)
- [ ] Run `src/scraper.py --start-year 2010 --end-year 2026 --limit-per-year <approved-cap>` in WSL with resumable checkpoints; verify non-zero coverage for every year (`2010–2026`, including `2025`!).
- [ ] Run `src/preprocessing.py` and `src/features.py`; run near-duplicate audit across `(tipo, numero, ano)` and normalized text SHA-256 hashes.
- [ ] Create private Hugging Face Dataset Repo `<hf-namespace>/leis-federais-2010-2026`, upload processed/raw index + `SHA256SUMS.txt` + `README.md` Dataset Card, and record the immutable `revision` commit SHA.

### Step 10: GPU Benchmark Execution, Diagnostics & `ADR-0004` (Phase 2.9 — QG5–QG8)
- [ ] Run `M-09` empirical diagnostic (`raw` vs. `sanitized` `TF-IDF + LR`) and record drop from post-sanction stamp removal.
- [ ] Run full GPU benchmark (`scripts/run_evaluation.py`) for `teve_veto` and `instavel_24m`:
  - Expanding-window temporal CV + untouched temporal holdout + `5-fold` random control (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT`);
  - Primary-split truncation ablation (`Head-Tail` vs. `Head-only` vs. `Tail-only`);
  - Frozen $\tau^*$ holdout scoring, bootstrap 95% CIs (`B=2000`), McNemar test, FP/FN error analysis, and `Peak CUDA VRAM` (`< 3.8 GB`).
- [ ] Author `docs/adr/0004-deduplicated-evaluation-gates.md` reconciling `FEAT-001` gates (`0.90 / 0.85`) against empirical deduplicated/sanitized CIs.
- [ ] Commit: `docs(adr): add adr-0004 reconciling evaluation quality gates`.

### Step 11: SDD Closure & Integration (Phase 2.10 — QG8)
- [ ] Write `docs/specs/005-evaluation-protocol/{IMPLEMENTATION.md,TESTS.md,QUICKSTART.md}` documenting exact module signatures, measured tables, bootstrap CIs, HF Dataset `revision`, `Peak CUDA VRAM`, and MLflow run IDs.
- [ ] Update `SPEC.md` and `PLAN.md` status to `Phase 2 — Implemented & Verified`; update `README.md` only if needed via the approved wording (`D-01`).
- [ ] Run final verification (`ruff check`, `pytest --cov=src --cov-fail-under=85`, `verify_parity.py`, anti-leakage grep).
- [ ] Commit, open PR to `develop`, wait for CI 3/3 green, merge, and prune `feat/005-evaluation-protocol`.

---

## 3. Test Strategy Summary

- **Offline Isolation (`NFR01`)**: Every unit test in `tests/unit/` runs strictly on CPU without Hugging Face network calls, Federal Senate HTTP calls, or GPU hardware (`MockBertBackbone`, `DeterministicMockTokenizer`, `unittest.mock` HTTP responses, and synthetic DataFrames).
- **Coverage Target (`NFR02`)**: `--cov=src --cov-fail-under=85` enforced across CI, raising `src/scraper.py` from `80%` to `>= 85%`.
- **Regression Guard (`QG1`)**: All `70` tests from `FEAT-002` and `FEAT-003` and `scripts/verify_parity.py` (`v0.2.0` slim checkpoint) must pass unmodified.

---

## 4. Execution Budget & Contingencies

| Workload | Estimated Time / Resource | Contingency |
| :--- | :--- | :--- |
| Historical scraping (`2010–2026`, `limit=200/yr`) | ~`45–90 min` network-bound (resumable per statute) | Interrupted runs resume seamlessly from `data/raw/`; slow/failing years logged and retried individually via `--start-year Y --end-year Y`. |
| GPU training (`3–4` temporal folds + `5-fold` control + `2` ablations, `fp16`, `B=4, A=4`, `4 GB VRAM ceiling`) | ~`3–5 min` per fold depending on corpus size (`~30–60 min` total) | If total runtime exceeds budget, run primary temporal split + `3` expanding windows + `5-fold` control first (`D7`), keeping ablation on primary split only. |
| Bootstrap (`B=2000`) & classical baselines (`TF-IDF+LR`, `RF`) | `< 2 min` on CPU | Vectorized NumPy/scikit-learn with fixed seed (`42`). |
