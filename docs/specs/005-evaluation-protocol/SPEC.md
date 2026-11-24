# SPEC — Historical Dataset Expansion, Leakage Sanitization & Rigorous Evaluation Protocol

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Role** | ML Engineer / Tech Lead |
| **Status** | Phase 1 — Specification (Pending Tech Lead Approval) |
| **Date** | 2026-11-24 |
| **Branch** | `feat/005-evaluation-protocol` ➔ `develop` |
| **Depends on** | `FEAT-001` (fine-tuning loop), `FEAT-002` (CI + TDD harness), `FEAT-003` (shared `src/legislabert.py` & `verify_parity.py`), `v0.2.0` baseline |

---

## 1. Problem Statement & Motivation

Baseline `v0.2.0` (`main@180f260`) established reproducible CI (`70` CPU tests, `92.27%` coverage), offline FastAPI + Docker serving (`FEAT-003`), and verified serving fidelity (`QG6`: `Macro-F1 = 0.733990`, `Δ = 0.0` vs. checkpoint). However, a rigorous modeling and engineering audit identified critical threats that invalidate any statistical claim of superiority or generalization:

1. **Insufficient Validation Sample (`M-01`)**: After deduplicating `360 -> 180` unique statutes (`2020–2026`), the 20% validation split contains only `36` statutes (`8` positives, `TP=4, FN=4, FP=2, TN=26`). Flipping a single prediction shifts `Macro-F1` by `+0.055` / `-0.029`, and the 95% Wilson confidence interval for positive recall (`4/8`) spans `[0.22, 0.78]`.
2. **Optimistic Epoch Selection & Absence of Untouched Test Partition (`M-02`)**: `src/train_legislabl_bert.py` selects checkpoints by maximizing `val_macro_f1` on the exact split used to report final metrics (epoch `4` was chosen even as `val_loss` rose from `0.5459` at epoch `3` to `0.5916` at epoch `4`).
3. **Random Split Ignores Temporal & Legislative Regime Shift (`M-03`)**: `train_test_split(..., stratify=labels)` leaks thematic and legislative-term correlations across years, whereas real deployment predicts on **future** statutes.
4. **Post-Hoc Textual Target Leakage & Missing `2025` Corpus (`M-09`)**: Direct inspection of the `180` unique statutes reveals that **`39/40` positives (`teve_veto=1`) vs. only `7/140` negatives (`teve_veto=0`) contain literal `\bvetad[oa]s?\b` markers in `texto_original`** because the Senate portal publishes enacted laws with post-sanction stamps (`§ 6º (VETADO).`, `Art. 24. (VETADO).`, `Parágrafo único. : (VETADO).`, `XXVII – (VETADO).`, `c) (VETADO);`). Unsanitized models learn to detect post-veto publication stamps rather than pre-sanction veto risk, and `Head-Tail` (`128+382`) arbitrarily drops middle stamps, distorting comparisons against `TF-IDF + LR`. Furthermore, year **`2025` has `0` collected statutes** (`30` per year in `2020–2024` and `2026`) because `src/scraper.py` uses `timeout=15` against a Federal Senate API that regularly exceeds `15s` read latency and silently swallows failures via `except Exception: return []`.
5. **Global Feature Scaling Leakage & Disk Duplication (`FR05` / `src/features.py`)**: `data/processed/leis_clean.csv` and `leis_features.csv` still contain `360` duplicate rows on disk, and `LegislacaoFeatureExtractor` computes min-max scaling over the full DataFrame before any train/test split.
6. **Duplicated Split Logic (`E-05`)**: `scripts/verify_parity.py` duplicates the `train_test_split` logic of `src/train_legislabl_bert.py`; any change to splitting or deduplication causes silent divergence.
7. **Unreconciled Legacy Quality Gates (`M-04`)**: `docs/specs/001-bert-fine-tuning/TESTS.md` still lists `Macro-F1 >= 0.90` and `Recall >= 0.85`, which were calibrated on the leaked v1 dataset (`360` rows).
8. **Missing Baselines, Ablations, Error Analysis & Hardware Telemetry (`M-08` / `FEAT-001`)**: No trivial linear baseline (`TF-IDF + LogisticRegression`), no truncation ablation (`Head-only` vs. `Tail-only` vs. `Head-Tail`), no systematic FP/FN inspection, and no logged `Peak CUDA VRAM`.

**FEAT-005** resolves all of the above before `FEAT-004` (`serving-hardening`) or v3 (`Sprint 1`), delivering a clean historical corpus (`2010–2026`), leakage-free preprocessing and targets, a shared partitioning module, paired statistical evaluation with bootstrap confidence intervals, and `ADR-0004`.

### 1.1. Non-Goals (Explicitly Out of Scope)

- Serving concurrency controls, dynamic padding, Prometheus `/metrics`, or Docker supply-chain hardening (deferred to `FEAT-004`).
- MLflow Model Registry promotion automation (`@candidate` -> `@champion`) in the serving pipeline (deferred to `FEAT-004`).
- Multi-task / hierarchical LC 95/1998 chunking, legislative rider (`Jabuti`) semantic diffing, or RAG pipelines (`v3` Sprints 1–3).
- Threshold calibration on a production gold-standard sample via Platt/isotonic regression (`M-06` remains `ACEITO` under `ADR-0002` until gold-standard annotation exists).

---

## 2. System Requirements

### 2.1. Functional Requirements (FR)

- **FR01 (Resilient Historical Scraper `2010–2026`)**: Harden `src/scraper.py` (`LegislacaoScraper`) to collect historical federal statutes (`LEI`, `LCP`) across `2010–2026`:
  - Replace bare `requests.get(..., timeout=15)` with a `requests.Session` configured with exponential-backoff retries (`urllib3.util.retry.Retry` on HTTP `429, 500, 502, 503, 504` and read/connect timeouts `timeout=(10, 60)`).
  - Replace silent `except Exception: return []` with structured Python `logging` warnings/errors recording `year`, `sigla`, `law_id`, and failure stage.
  - Support idempotent **checkpoint/resume**: skip `law_id` entries whose valid `*_meta.json` and `*_text.txt` already exist in `data/raw/`, and flush `data/raw/index.csv` incrementally per year so interrupted runs resume cleanly.
  - Expose CLI arguments `--start-year` (default `2010`), `--end-year` (default `2026`), `--limit-per-year` (default `200`; `0` = unlimited), and `--sleep-seconds` (default `0.5`).
  - Enforce strict `id` deduplication at collection time and emit a per-year coverage report raising an explicit warning/failure flag if any year in `[start_year, end_year]` returns `0` statutes.
- **FR02 (Dataset Provenance, Near-Duplicate Audit & Hugging Face Versioning)**:
  - Deduplicate `data/processed/leis_clean.csv` and `data/processed/leis_features.csv` at generation time on `id`.
  - Audit near-duplicates across `(tipo, numero, ano)` and normalized `(ementa, texto_original)` SHA-256 hashes; log and resolve collisions prior to splitting.
  - Version the expanded `2010–2026` corpus (`leis_clean.csv`, `leis_features.csv`, `index.csv`, `SHA256SUMS.txt`, and `README.md` Dataset Card) in a private Hugging Face Dataset Repo with an immutable `revision` commit SHA.
- **FR03 (Post-Sanction Textual Leakage Sanitization — `M-09`)**:
  - Implement `src/sanitization.py::sanitize_veto_markers(text: str) -> SanitizationResult` to strip **entire vetoed structural units** (`Art. N.`, `§ Nº`, `Parágrafo único`, Roman numeral items `I –`, lowercase lettered items `a)`, numeric list items `1.`) whose body is `(VETADO)` / `(VETADA)`, standalone `(VETADO)` / `(VETADA)` markers, and post-sanction veto-message annotations/footnotes, rather than deleting the token `VETADO` alone (which would leave empty structural stubs like `§ 6º .` that preserve structural leakage).
  - Return structured diagnostics (`removed_markers_count`, `removed_clauses_count`, `residual_veto_mention_count`) and run a mandatory empirical diagnostic comparing **`raw` vs. `sanitized`** text using `TF-IDF + LogisticRegression` to quantify the magnitude of `M-09`.
- **FR04 (Right-Censoring-Free Secondary Target — `instavel_24m`)**:
  - Preserve `teve_veto` and legacy `instavel` in `src/features.py` for backward compatibility.
  - Add **`instavel_24m`** (`0 | 1 | NaN`) computed from `datAssinatura` / `datapub` inside `vides` metadata relative to the statute signature date $t_0$: `1` if any subsequent amendment/revocation `Vide` falls within $0 \le t_{\text{vide}} - t_0 \le 730$ days; `0` if none falls within `730` days **and** $t_{\text{cutoff}} - t_0 \ge 730$ days; `NaN` (censored/ineligible) when $t_{\text{cutoff}} - t_0 < 730$ days so recent statutes are not falsely labeled stable.
- **FR05 (Leak-Free Classical Feature Pipeline)**:
  - Ensure `src/features.py` outputs raw unscaled features alongside `score_qualidade` (flagged explicitly as an exploratory heuristic index, excluded from supervised model inputs unless recomputed strictly inside training folds).
  - Ensure all supervised classical baselines (`TF-IDF + LogisticRegression`, `Random Forest`) fit scalers, vectorizers, and imputers strictly inside `sklearn.pipeline.Pipeline` per training fold.
- **FR06 (Shared Splitting Module — `src/splits.py`, `E-05`)**:
  - Centralize all data loading, deduplication, target filtering, and splitting into `src/splits.py`:
    - `load_deduplicated_corpus(data_path, features_path, target, sanitize=True)`: single canonical loader enforcing `id` deduplication, non-null target filtering, chronological date parsing (`dataassinatura` / `ano`), and optional `FR03` sanitization.
    - `build_expanding_temporal_splits(df, val_years_per_fold=1, holdout_years=(2025, 2026), min_train_years=6)`: yields `3–4` chronological `(train_idx, val_idx)` expanding windows strictly prior to the untouched `holdout_idx`. For `instavel_24m`, holdout uses the most recent mature cohort satisfying $t_{\text{cutoff}} - t_0 \ge 730$ days (e.g., `2023–2024`).
    - `build_stratified_kfold_splits(df, n_splits=5, seed=42)`: 5-fold stratified control split over the same corpus solely to quantify random-split optimism (`M-03`).
    - `build_legacy_validation_split(data_path, features_path, target, seed=42)`: shared replacement for the split previously duplicated between `src/train_legislabl_bert.py` and `scripts/verify_parity.py`.
- **FR07 (Unbiased Checkpoint Selection & Frozen Threshold — `M-02`, `D-09`)**:
  - Refactor `src/train_legislabl_bert.py` so checkpoint saving and early stopping use an **a priori continuous validation metric** (`val_loss` min or `val_pr_auc` max with configurable `patience`, default `val_loss`), never the discrete validation `val_f1_macro`.
  - Tune the binary decision threshold $\tau^* \in [0.05, 0.95]$ (grid step `0.01`) to maximize `Macro-F1` strictly on out-of-fold / internal validation predictions **outside** the untouched temporal holdout, freeze $\tau^*$, and evaluate the frozen model + $\tau^*$ exactly **once** on the untouched holdout.
- **FR08 (Paired Baselines, Bootstrap CIs & Ablation — `M-01`, `M-08`, `D-08`, `D-09`)**:
  - Evaluate all models on **identical folds and untouched holdout**:
    1. `DummyClassifier` (most-frequent and stratified sanity baselines);
    2. `TF-IDF + LogisticRegression` (`ngram_range=(1, 2)`, `class_weight="balanced"`, tuned/regularized inside training fold);
    3. `Random Forest` (`class_weight="balanced"`, trained on raw unscaled tabular features without global min-max leakage);
    4. `LegislaBERT` (`BERTimbau`, `Head-Tail 128+382`).
  - Run truncation ablation for `LegislaBERT` on the temporal evaluation comparing **`Head-Tail (128+382)`**, **`Head-only (510+0)`**, and **`Tail-only (0+510)`**.
  - Compute **stratified bootstrap 95% confidence intervals ($B = 2{,}000$)** for `Macro-F1`, `Recall (pos)`, `Precision (pos)`, `PR-AUC`, and `Balanced Accuracy`, plus **paired bootstrap $\Delta\text{Macro-F1}$ CIs** and **McNemar's test** between `LegislaBERT` and `TF-IDF + LR` / `Random Forest`.
- **FR09 (Error Analysis, Peak CUDA VRAM, MLflow & `ADR-0004`)**:
  - Generate structured FP/FN error-analysis tables broken down by `year`, `tipo` (`LEI-n` vs. `LCP`), token-length bucket (`<= 512`, `513–2048`, `> 2048`), truncation status, and residual structural clues (`src/evaluation/error_analysis.py`).
  - Measure and log `peak_cuda_vram_mb` (`torch.cuda.max_memory_allocated() / 1024**2`) in every GPU training run.
  - Instrument all evaluation experiments in MLflow (`legislabl-bert-eval`) logging fold parameters, metrics, bootstrap CIs, `Peak CUDA VRAM`, and JSON/Markdown evaluation reports.
  - Author **`docs/adr/0004-deduplicated-evaluation-gates.md`** reconciling the legacy `FEAT-001` quality gates (`0.90 / 0.85`) against the deduplicated, sanitized benchmark and bootstrap CIs.

### 2.2. Non-Functional & Resource Constraints (NFR)

| ID | Constraint | Target | How It Is Verified |
| :--- | :--- | :--- | :--- |
| NFR01 | Offline unit tests | All new unit tests use synthetic fixtures/HTTP mocks with zero network or GPU required | `pytest tests/unit` in CI without GPU or external network |
| NFR02 | Test coverage | Global coverage `>= 85%`; `src/scraper.py` elevated from `80%` to `>= 85%`; all new modules `>= 85%` | `pytest --cov=src --cov-fail-under=85` |
| NFR03 | Backward compatibility | All `70` existing tests (`FEAT-002` + `FEAT-003`) pass; `verify_parity.py` preserves `v0.2.0` QG6 contract | `pytest` + `verify_parity.py` regression check |
| NFR04 | GPU memory ceiling | Fine-tuning runs reliably under a **4 GB VRAM ceiling** (`peak_cuda_vram_mb < 3800 MB`, `batch_size=4`, `grad_accum=4`, `fp16`) | Logged `torch.cuda.max_memory_allocated()` |
| NFR05 | Reproducibility & determinism | Fixed seeds (`random`, `numpy`, `torch`) for splits, bootstrap resampling (`B=2000`), and baselines | Deterministic unit tests + logged seeds |
| NFR06 | Anti-leakage discipline | `0` overlap of `id` across splits; strict temporal ordering; zero post-sanction `(VETADO)` tokens in sanitized mode; scalers fit on train fold only | Automated invariant tests (`I1`–`I6`) |
| NFR07 | Governance & hygiene | 100% English repository artifacts, repo-relative paths only, zero personal names/machine paths/hardware models | `AGENTS.md` + `ruff check` + grep audit |
| NFR08 | Ethical scraping | Respect rate limiting (`--sleep-seconds >= 0.5`), exponential backoff on `429/5xx`, resumable disk cache (`data/raw/`) | Scraper unit tests + checkpoint resume test |

---

## 3. Mathematical Model & Statistical Protocol

### 3.1. Temporal Prior Shift Under Class-Weighted Loss

Let $y \in \{0, 1\}$ denote presidential veto (`teve_veto`) or 24-month instability (`instavel_24m`). Under inverse-frequency class weights on training window $t$:

$$
w_c^{(t)} = \frac{N_t}{2 \cdot N_{t,c}}, \qquad \mathcal{L}_w = -\sum_{i=1}^{B} w_{y_i}^{(t)} \log p_\theta(y_i \mid x_i)
$$

Minimizing $\mathcal{L}_w$ yields outputs $p'(y=1 \mid x)$ calibrated to a balanced $50/50$ pseudo-prior rather than the true temporal prevalence $\pi_t = P(y=1 \mid t)$. Assuming approximate class-conditional invariance $P(x \mid y)$, Bayes' rule relates the true posterior in future period $t+1$ (prevalence $\pi_{t+1}$) to the balanced-prior output $p'_1(x)$:

$$
\frac{P(y=1 \mid x, t+1)}{P(y=0 \mid x, t+1)} = \frac{\pi_{t+1}}{1 - \pi_{t+1}} \cdot \frac{1 - \pi_t}{\pi_t} \cdot \frac{p'_1(x)}{1 - p'_1(x)}
$$

Consequently, fixed $\tau = 0.5$ is suboptimal whenever $\pi_{t+1} \ne \pi_t$ or whenever `Macro-F1` optimization favors asymmetric precision/recall trade-offs. To eliminate selection bias (`M-02`), $\tau^*$ is selected strictly on **pre-holdout internal validation predictions**:

$$
\tau^* = \arg\max_{\tau \in \{0.05, 0.06, \dots, 0.95\}} \text{Macro-F1}\big(y_{\text{val}}, \mathbb{1}[p'_1(x_{\text{val}}) \ge \tau]\big)
$$

and frozen prior to scoring the untouched temporal holdout $D_{\text{holdout}}$.

### 3.2. Expanding-Window Temporal Cross-Validation

Order statutes chronologically by signature timestamp $t_i$ (derived from `dataassinatura`, falling back to `ano`-12-31 only if signature date is missing and flagged). Partition years into training-era prefix + $K$ expanding windows + untouched final holdout years $Y_{\text{holdout}}$:

$$
\forall k \in \{1, \dots, K\}: \quad \max_{i \in D_{\text{train}}^{(k)}} t_i < \min_{j \in D_{\text{val}}^{(k)}} t_j \le \max_{j \in D_{\text{val}}^{(k)}} t_j < \min_{u \in D_{\text{holdout}}} t_u
$$

For `teve_veto` across `2010–2026`, the reference design uses $Y_{\text{holdout}} = \{2025, 2026\}$ and expanding validation windows across `{2022, 2023, 2024}` (training from `2010` up to $y_{\text{val}} - 1$). For `instavel_24m`, eligible statutes require $t_{\text{cutoff}} - t_0 \ge 730\text{d}$ (`2010–2024` for a `2026-11` cutoff), placing $Y_{\text{holdout}}$ on the latest mature window (`2023–2024`) and expanding folds across earlier mature years.

### 3.3. Right-Censoring-Free Instability Target (`instavel_24m`)

For statute $i$ with signature date $t_{0,i}$ and corpus extraction date $t_{\text{cutoff}}$, let $\mathcal{V}_i^{\text{inst}}$ be the set of `Vide` events whose `comentario` matches amendment/revocation markers (`alteração`, `revogação`, `revogado`) with event date $t_v$ (from `datAssinatura`, falling back to `datapub`):

$$
\text{instavel\_24m}_i =
\begin{cases}
1, & \text{if } \exists\, v \in \mathcal{V}_i^{\text{inst}} : 0 \le (t_v - t_{0,i}) \le 730\text{ days} \\
0, & \text{if } \nexists\, v \in \mathcal{V}_i^{\text{inst}} \text{ within } 730\text{d} \;\land\; (t_{\text{cutoff}} - t_{0,i}) \ge 730\text{ days} \\
\text{NaN}, & \text{if } (t_{\text{cutoff}} - t_{0,i}) < 730\text{ days (right-censored)}
\end{cases}
$$

### 3.4. Paired Bootstrap CIs & Decision Rule

For two models $A$ (`LegislaBERT`) and $B$ (baseline) evaluated on identical predictions over $D_{\text{holdout}}$ (or pooled out-of-fold CV predictions), draw $B = 2{,}000$ stratified bootstrap resamples preserving class counts $(N_0, N_1)$:

- Report 2.5th–97.5th percentile intervals $\text{CI}_{95\%}(M)$ for each metric $M \in \{\text{Macro-F1}, \text{Recall}_1, \text{Precision}_1, \text{PR-AUC}, \text{Balanced Acc}\}$.
- Compute paired differences $\Delta_b = M(A^{(b)}) - M(B^{(b)})$ and McNemar's exact/chi-square statistic on discordant prediction pairs $(n_{01}, n_{10})$.
- **Superiority Criterion**: `LegislaBERT` is declared statistically superior to baseline $B$ **only if** the lower bound of $\text{CI}_{95\%}(\Delta \text{Macro-F1})$ exceeds `0.0` on the **sanitized** temporal holdout (or pooled out-of-fold sanitized evaluation). If the interval spans `0.0`, the evaluation explicitly records statistical parity / inconclusive gain and reconciles `ADR-0004` accordingly.

### 3.5. Invariants (Each Backed by Unit Tests in Phase 2)

- **I1 (Full-Unit Veto Sanitization)**: `sanitize_veto_markers` strips complete vetoed structural clauses (`Art.`, `§`, `Parágrafo único`, incisos, alíneas) without leaving dangling veto tokens or structural stubs, and returns deterministic audit counts.
- **I2 (Zero ID Overlap & Strict Temporal Order)**: In `build_expanding_temporal_splits`, $\text{ids}(D_{\text{train}}) \cap \text{ids}(D_{\text{val}}) = \emptyset$, $\text{ids}(D_{\text{holdout}}) \cap (\text{ids}(D_{\text{train}}) \cup \text{ids}(D_{\text{val}})) = \emptyset$, and $\max(t_{\text{train}}) < \min(t_{\text{val}}) < \min(t_{\text{holdout}})$.
- **I3 (Right-Censoring Guard)**: Any statute with $t_{\text{cutoff}} - t_0 < 730\text{d}$ receives `instavel_24m = NaN` (never `0`), and `Vide` events beyond `730` days do not flip `instavel_24m` to `1`.
- **I4 (Zero Scale Leakage)**: Features produced for classical baselines contain raw unscaled values; scalers/vectorizers inside `src/evaluation/baselines.py` are fit exclusively on `train` indices.
- **I5 (Parity Split Equivalence)**: `build_legacy_validation_split` in `src/splits.py` produces the exact same ordered `(val_texts, val_labels)` as the legacy inline split used in `v0.2.0` QG6.
- **I6 (Unbiased Checkpoint & Frozen Threshold)**: Early stopping selects checkpoints using the configured continuous metric (`val_loss` min or `val_pr_auc` max) strictly on internal validation; $\tau^*$ search rejects any overlap with holdout indices.
- **I7 (Bootstrap & McNemar Reproducibility)**: Stratified bootstrap CIs and paired $\Delta$ intervals are deterministic under fixed `seed` and preserve exact `(n_neg, n_pos)` class ratios per resample.
- **I8 (Resumable & Bounded Scraper)**: `LegislacaoScraper` retries transient HTTP errors (`429/5xx`), logs failed years instead of silently ignoring them, skips already-persisted `law_id`s on resume, and enforces unique `id` in `index.csv`.

---

## 4. Architecture Overview

```text
src/
├── sanitization.py                 # NEW: sanitize_veto_markers(), clause-level post-sanction removal & leakage stats
├── splits.py                       # NEW: canonical deduplication, temporal expanding CV, k-fold & legacy QG6 split
├── scraper.py                      # MODIFIED: Session+Retry, timeout=(10,60), structured logging, resume, CLI
├── preprocessing.py                # MODIFIED: optional sanitization hook + deduplicated output preservation
├── features.py                     # MODIFIED: instavel_24m (730d uncensored window) + raw feature integrity
├── legislabert.py                  # MODIFIED: optional head_tokens/tail_tokens pass-through for truncation ablation
├── train_legislabl_bert.py         # MODIFIED: uses src/splits.py, continuous early stopping (val_loss/PR-AUC), Peak VRAM
└── evaluation/                     # NEW
    ├── __init__.py
    ├── metrics.py                  # Stratified bootstrap CIs, paired delta CI, PR-AUC, McNemar test
    ├── baselines.py                # Dummy, TF-IDF + LogisticRegression, Random Forest (Pipeline per fold)
    ├── error_analysis.py           # FP/FN slicing by year, tipo, token length, truncation, residual clues
    └── protocol.py                 # Orchestrates raw-vs-sanitized probe, temporal CV, k-fold, threshold, ablation & MLflow

scripts/
├── verify_parity.py                # MODIFIED: calls src.splits.build_legacy_validation_split (eliminates duplication)
└── run_evaluation.py               # NEW: reproducible CLI driving corpus audit, baselines, BERT CV & report generation

docs/adr/
└── 0004-deduplicated-evaluation-gates.md   # NEW (Phase 2): formal gate reconciliation after benchmark completion

tests/unit/
├── test_sanitization.py            # NEW (I1)
├── test_splits.py                  # NEW (I2, I5)
├── test_scraper_resilience.py      # NEW (I8, HTTP mocks, no network)
├── test_instavel_horizon.py        # NEW (I3, I4)
└── evaluation/                     # NEW (I6, I7)
    ├── test_metrics.py
    ├── test_baselines.py
    └── test_protocol.py
```

---

## 5. Quality Gates (Definition of Done)

| Gate | Criterion |
| :--- | :--- |
| QG1 | All `70` existing `FEAT-002` + `FEAT-003` tests pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 parity (`Δ <= 0.002`) |
| QG2 | Invariants `I1`–`I8` each covered by automated offline unit tests |
| QG3 | Total test coverage `>= 85%`, with `src/scraper.py >= 85%` and every new module `>= 85%` |
| QG4 | Expanded `2010–2026` corpus collected with non-zero coverage audit across years, zero `id` duplicates, near-duplicate audit completed, and versioned on Hugging Face Dataset Repo with immutable `revision` SHA |
| QG5 | Empirical `M-09` diagnostic (`raw` vs. `sanitized` `TF-IDF + LR`) logged and quantified before final model comparisons |
| QG6 | Full benchmark executed on identical folds (`Dummy`, `TF-IDF+LR`, `Random Forest`, `LegislaBERT` + `Head-only` / `Tail-only` / `Head-Tail` ablation) with `Peak CUDA VRAM < 3.8 GB` recorded |
| QG7 | Frozen $\tau^*$ untouched holdout evaluation, bootstrap 95% CIs (`B=2000`), McNemar test, and qualitative FP/FN error analysis persisted in MLflow and `TESTS.md` |
| QG8 | `ADR-0004` authored, `ruff check` clean, zero PII/local paths/hardware models in git, and SDD closure (`IMPLEMENTATION.md`, `TESTS.md`, `QUICKSTART.md`) completed |

---

## 6. Design Decisions & Trade-offs (Require Tech Lead Sign-Off)

| # | Decision | Proposed Choice | Alternatives Rejected | Rationale / Trade-off |
| :--- | :--- | :--- | :--- | :--- |
| **D1** | Spec numbering order | `005-evaluation-protocol` before `004-serving-hardening` | Rename specs or run `FEAT-004` first | Preserves already-allocated ID `FEAT-005` from audit/roadmap while executing `D-07` ("scientific rigor first"). `FEAT-004` fills the `004` slot next. |
| **D2** | Early stopping criterion (`FR07`) | Minimize `val_loss` with `patience=2` (and configurable `PR-AUC` max option) | Maximize `val_f1_macro` or fixed epochs | `val_loss` is smooth and threshold-free, eliminating discrete small-sample flip noise (`M-02`); `PR-AUC` supported as secondary continuous option for ablation. |
| **D3** | Scraper collection cap (`2010–2026`) | Default `--limit-per-year 200` (with `--limit-per-year 0` for unlimited) and resumable checkpoint | Keep `30` or force unlimited on first pass | With ~`1.0–1.5s` per statute (metadata + Sigen page + Sigen text + ethical sleep), `200/year * 17 years` caps initial collection at ~`3,400` statutes (~`1h–1.5h` resumable) while providing ~`10x–19x` the current sample; `--limit-per-year 0` remains one flag away if higher volume is needed. |
| **D4** | Veto leakage sanitization (`FR03`) | Strip complete vetoed structural units (`Art.`, `§`, incisos, alíneas) + run `raw` vs. `sanitized` diagnostic | Delete only the token `(VETADO)` or ignore `M-09` | Deleting only `(VETADO)` leaves empty `§ 6º .` stubs that leak veto status; stripping the whole unit is stricter, and the `raw` vs. `sanitized` run quantifies residual structural leakage honestly. |
| **D5** | Secondary target horizon (`FR04`) | Add `instavel_24m` (`730d` window, `NaN` if uncensored window `< 730d`), keep legacy `instavel` | Use raw `instavel` across `2010–2026` | Raw `instavel` correlates with age (`2010` laws had 16 years to be amended vs. months for `2026`). `730d` yields an unbiased prospective target for `2010–2024` cohorts. |
| **D6** | Temporal CV + random control (`FR06`) | `3–4` expanding temporal windows (`2022–2024`) + untouched holdout (`2025–2026`) + `5-fold` random stratified control | Only `5x5` random CV (`M-03` unaddressed) | Directly tests legislative regime shift (`2010–2024` -> `2025–2026`) while quantifying random-split optimism via the 5-fold control. |
| **D7** | Truncation ablation budget | Evaluate `Head-Tail (128+382)`, `Head-only (510+0)`, `Tail-only (0+510)` on the primary temporal split (train `2010–2024` -> holdout `2025–2026`) | Run all 3 truncations across every expanding fold (`3x` GPU time) | Saves `~2/3` GPU budget under 4 GB VRAM while directly testing whether the Head, Tail, or combined window carries the real pre-sanction signal. |
| **D8** | Statistical superiority rule | Declare BERT superior to a baseline only if `CI_95%(Δ Macro-F1) > 0` on sanitized holdout/OOF | Report raw point-estimate differences | Prevents overclaiming gains inside sampling noise and feeds directly into `ADR-0004`. |

---

## 7. Risks, Contingencies & Open Questions

| Risk / Question | Impact | Mitigation / Contingency |
| :--- | :--- | :--- |
| Federal Senate API latency spikes / `2025` listing timeout (`Read timed out` at `15s` observed during Phase 1 probe) | Missing years or stalled scraping | Increase timeout to `(10, 60)`, use `Retry` with exponential backoff, persist every statute immediately to `data/raw/`, and enable idempotent resume. Contingency: inspect failing `sigla`/`ano` logs individually and retry only missing years. |
| Residual structural leakage after removing `(VETADO)` units (e.g., numbering gaps `Art. 3º ... Art. 5º` where `Art. 4º` was vetoed) | Model exploits numbering gaps instead of text semantics | Quantify with `TF-IDF+LR` (`raw` vs. `sanitized`) and inspect top positive coefficients / FP-FN error analysis; document residual gap effect transparently in `TESTS.md` and `ADR-0004`. |
| GPU wall-clock runtime across 3–4 expanding folds + 5-fold control + ablation on a 4 GB VRAM ceiling | Long local training runs | `fp16` + `batch_size=4` + `grad_accum=4` + early stopping `patience=2` keeps per-fold convergence to ~`3–4` epochs. Contingency: run `3` expanding windows + primary holdout + `5-fold` control first, deferring extra folds only if runtime exceeds budget. |
| Pre-sanction veto signal in legislative text may yield overlapping CIs between `LegislaBERT` and `TF-IDF+LR` | `ADR-0004` rejects legacy `0.90 / 0.85` target | Spec treats this as a valid scientific outcome (`D8`), documenting true baseline performance and informing `D-03` (v2 as MLOps showcase vs. v3 specialized embeddings). |
| Breaking `FEAT-003` or `verify_parity.py` during `src/splits.py` refactor | Regression in `v0.2.0` serving parity | Keep `build_legacy_validation_split` byte-equivalent (`I5`) and run `pytest` + `verify_parity.py` immediately after refactoring. |

**Tech Lead Sign-Off Questions:**

1. Approve **D1** (`FEAT-005` numbering before `FEAT-004`) and **D2** (`val_loss` minimization as the default continuous early-stopping criterion)?
2. Approve **D3** (`--limit-per-year 200` default with `--limit-per-year 0` unlimited option) for initial `2010–2026` historical scraping?
3. Approve **D4** (full vetoed-unit sanitization + `raw` vs. `sanitized` diagnostic) and **D5** (`instavel_24m` 730-day uncensored horizon)?
4. Approve **D6–D8** (expanding temporal CV + `2025–2026` untouched holdout + 5-fold control, primary-split truncation ablation, and `CI_95%(Δ Macro-F1) > 0` superiority rule)?
