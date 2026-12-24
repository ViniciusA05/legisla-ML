# SPEC — Pre-Sanction MP→PLV Corpus, Rigorous Holdout Evaluation & Minimal MLflow Registry (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Role** | ML Engineer / Tech Lead |
| **Status** | Phase 2 — Verified (reconciled with [ADR-0004](../../adr/0004-deduplicated-evaluation-gates.md)) |
| **Date** | 2026-11-29 *(amended from 2026-11-24 after Spike G0 `GO-com-ressalva` & `D-12`–`D-17`)* |
| **Timebox** | Strict **2-week** execution window |
| **Branch** | `feat/005-evaluation-protocol` ➔ `develop` |
| **Depends on** | `FEAT-001` (fine-tuning loop), `FEAT-002` (CI + TDD harness), `FEAT-003` (`src/legislabert.py` & `verify_parity.py`), `v0.2.0` baseline, Spike G0 (`scripts/spike_g0_probe.py`) |

---

## 1. Problem Statement & Motivation

Baseline `v0.2.0` (`main@180f260`) established reproducible CI (`70` CPU tests, `92.27%` coverage), offline FastAPI + Docker serving (`FEAT-003`), and verified serving fidelity (`QG6`: `Macro-F1 = 0.733990`, `Δ = 0.0` vs. checkpoint). Subsequent audit (`M-01`–`M-09`, `E-05`, `V-01`) and **Spike G0** (`2026-11-28`, `0` API errors across `284` Provisional Measures in `2010/2015/2019/2021/2024`) revealed two decisive facts:

1. **Original `v2` Target & Corpus Are Flawed (`M-01`–`M-03`, `M-09`)**:
   - The `180` unique enacted statutes have only `36` validation samples (`8` positives; 95% Wilson CI for recall `[0.22, 0.78]`), optimistic epoch selection on the validation split (`M-02`), random splitting (`M-03`), missing `2025` statutes, and severe post-sanction target leakage (`39/40` positives vs. `7/140` negatives contain literal `\bvetad[oa]s?\b` publication stamps).
   - Cleaning post-sanction ordinary laws is still solving the wrong formulation: real deployment predicts veto risk **before** presidential sanction.
2. **Spike G0 Validated a Unified Pre-Sanction Bridge (`D-16`, `D-17`)**:
   - Converted Provisional Measures (**`MP → PLV/RDF`, `2015–2026`**) yield an estimated **`~282` converted MPs** (`23.5/year × 12`, well above the `150` threshold) with pre-sanction `PLV`/`RDF` text and CN veto labels (`ListaVetosAnoCN{ano}.xml` without `/cn/`, matching `MateriaVetada/Sigla in {"MPV", "PLV"}`).
   - Using the pre-sanction `PLV`/`RDF` text as model input eliminates post-sanction `(VETADO)` leakage **by construction** while building the exact PDF ingestion and alignment foundation required by v3 (`LegislaJabutis-BR`).
3. **Need for Strict Scope Control (`D-12`, `D-14`)**:
   - Running a full 4-window Expanding-Window CV matrix, full truncation ablations, and `instavel_24m` on a legacy post-sanction target risks spending weeks polishing a dead end.
   - `FEAT-005-lite` trims the protocol to an executable **2-week timebox** focused on rigorous holdout evaluation, honest CIs, `ADR-0004`, and a minimal local MLflow Model Registry (`@candidate` → `@champion`), deferring traffic hardening (`FEAT-004`) until external consumers exist.

### 1.1. Explicitly Cut / Out of Scope (`D-12`, `D-14`)

- **Cut from `FEAT-005-lite`:**
  - `4`-window Expanding-Window Temporal CV (replaced by a clean chronological `train / internal_val / untouched_holdout` split + optional `5-fold` random control only if needed for `M-03` comparison).
  - Full `Head-only` / `Tail-only` / `Head-Tail` truncation ablation matrix.
  - `instavel_24m` secondary target (`730d` right-censoring pipeline).
  - Post-hoc `(VETADO)` regex sanitization as primary leakage fix (replaced by pre-sanction `PLV`/`RDF` input; optional defensive check only).
  - Full `FEAT-004` serving hardening (concurrency semaphore, dynamic padding, Prometheus `/metrics`, JSON structured logs, `MAX_CHARS`/timeout hardening, base image digest pinning).
- **Deferred to v3 Phases 2–3:**
  - LC 95/1998 hierarchical chunking, device-level MP × PLV alignment, weak supervision labeling functions, and cross-encoder rider (`Jabuti`) detection.
- **Accepted Risk (`M-06` / `ADR-0002`):**
  - Platt/isotonic probability calibration remains deferred until a gold-standard sample exists.

---

## 2. System Requirements

### 2.1. Functional Requirements (FR)

- **FR01 (Unified Pre-Sanction `MP → PLV/RDF` Ingestion, `2015–2026` — `D-16`, `D-17`)**:
  - Implement a resilient, resumable collector (`src/mp_ingestion.py` or hardened `src/scraper.py` module) using `requests.Session` + `urllib3.Retry` (`429/5xx`, `timeout=(10, 60)`), rate limiting (`--sleep-seconds >= 0.5`), structured logging (never silent `except Exception`), and idempotent disk persistence (`data/raw/mpv/`).
  - Primary corpus covers **`2015–2026`** (with **`2010–2014` as conditional extension via `RDF`** only if converted MP volume is insufficient).
  - Fetch `MPV` list and `/relacionadas` (`PLV`, `RDF`) from Câmara API v2, cross-referenced with Senado `/processo?sigla=MPV&ano={ano}` and `/processo/documento?idProcesso={idProcesso}` (replacing deprecated `/materia/*` endpoints slated for shutdown on `2026-02-01`).
  - Fetch CN veto ground truth from `https://legis.senado.leg.br/dadosabertos/dados/ListaVetosAnoCN{ano}.xml` (no `/cn/` path segment) filtering `MateriaVetada/Sigla in {"MPV", "PLV"}`, resolving `teve_veto` (`0/1`) accurately per converted MP.
  - **Mandatory `2024` Anomaly Investigation (`D-17`)**: Prior to freezing the temporal holdout, inspect the `2024` drop (`1` `PLV` / `17` `RDF` across `81` `MPV`s observed in Spike G0) via Senado `normaGerada` and Câmara `/tramitacoes` to distinguish expired MPs from missing `/relacionadas` links.
- **FR02 (Cascading `pymupdf` Text Extraction & Defensive Pre-Sanction Guard — `D-17`, `M-09`)**:
  - Extract pre-sanction text using **`pymupdf` (`fitz`)** (handling `/CIDFont` + `/ToUnicode` streams observed in Câmara/Senado PDFs) following a deterministic cascade: **`Câmara PLV → Câmara RDF → Senado Avulso/Autógrafo`**, skipping scanned PDFs (`has_selectable_text == False`) automatically to fall back to the next source in the cascade.
  - Enforce `id` deduplication and near-duplicate audit across `(numero, ano)` and normalized text SHA-256 hashes.
  - Provide an optional lightweight defensive check (`check_post_sanction_markers`) confirming zero post-sanction `(VETADO)` stamps leak into the pre-sanction corpus.
  - Version the clean deduplicated corpus + `SHA256SUMS.txt` + Dataset Card in a private Hugging Face Dataset Repo (`<hf-namespace>/legislaml-mp-plv-2015-2026`) with an immutable `revision` SHA.
- **FR03 (Shared Splitting Module — `src/splits.py`, `E-05`)**:
  - Centralize corpus loading, deduplication, chronological sorting, and splitting into `src/splits.py`:
    - `load_deduplicated_corpus(data_path, features_path=None, target="teve_veto")`: enforces unique `id`, non-null target, and chronological timestamp parsing.
    - `build_temporal_holdout_split(df, holdout_years, val_years)`: partitions strictly by signature/conversion date so `max(t_train) < min(t_val) < min(t_holdout)` with zero `id` overlap (`I2`). Exact `(val_years, holdout_years)` are locked only after the `2024` anomaly check ensures non-trivial positive counts in both `val` and `holdout`.
    - `build_stratified_kfold_splits(df, target, n_splits=5, seed=42)`: optional 5-fold random stratified control to quantify random-split optimism (`M-03`).
    - `build_legacy_validation_split(data_path, features_path, target, seed=42)`: shared replacement for the split duplicated between `src/train_legislabl_bert.py` and `scripts/verify_parity.py` (`I5`).
- **FR04 (Unbiased Checkpoint Selection & Frozen Threshold — `M-02`, `D-09`)**:
  - Refactor `src/train_legislabl_bert.py` to select checkpoints and early-stop via an **a priori continuous validation metric** (`val_loss` min or `val_pr_auc` max with `patience`), never validation `val_f1_macro`.
  - Tune binary threshold $\tau^* \in [0.05, 0.95]$ (step `0.01`) for `Macro-F1` strictly on `internal_val` predictions **outside** the untouched holdout, freeze $\tau^*$, and score the untouched temporal holdout **once**.
- **FR05 (Paired Baselines, Bootstrap CIs & Error Analysis — `M-01`, `M-08`, `D-09`)**:
  - Evaluate identically across `internal_val` / untouched `holdout`:
    1. `DummyClassifier` (`most_frequent`);
    2. `TF-IDF + LogisticRegression` (`ngram_range=(1, 2)`, `class_weight="balanced"`, fold-scoped `Pipeline`);
    3. `Random Forest` (`class_weight="balanced"`, tabular/structural features fit inside `Pipeline` on `train` only — zero global min-max leakage);
    4. `LegislaBERT` (`BERTimbau`, `Head-Tail 128+382`).
  - Compute **stratified bootstrap 95% CIs ($B = 2{,}000$)** for `Macro-F1`, `Recall (pos)`, `Precision (pos)`, `PR-AUC`, and `Balanced Accuracy`, plus **paired bootstrap $\Delta\text{Macro-F1}$ CIs** and **McNemar's test** against `TF-IDF + LR` and `Random Forest`.
  - Generate structured FP/FN error-analysis tables sliced by `year`, extraction source (`camara_plv`, `camara_rdf`, `senado_autografo`), token-length bucket, and truncation status (`src/evaluation/error_analysis.py`).
  - Record `peak_cuda_vram_mb` (`torch.cuda.max_memory_allocated() / 1024**2`) in every GPU run.
- **FR06 (Minimal Local MLflow Model Registry & `ADR-0004` — `D-02`, `D-14`, `V-01`)**:
  - Register trained candidate models in local SQLite MLflow Model Registry (`sqlite:///mlflow.db`) using explicit aliases **`@candidate` → `@champion`**, gating promotion on `scripts/verify_parity.py` logging `parity_macro_f1`, `max_abs_score_diff`, and `slim_sha256` directly to MLflow. Docker serving remains **100% offline (`HF_HUB_OFFLINE=1`)** (`ADR-0001`).
  - Author **`docs/adr/0004-deduplicated-evaluation-gates.md`** reconciling legacy `FEAT-001` gates (`0.90 / 0.85`) against the deduplicated pre-sanction benchmark and bootstrap CIs.

### 2.2. Non-Functional & Resource Constraints (NFR)

| ID | Constraint | Target | How It Is Verified |
| :--- | :--- | :--- | :--- |
| NFR01 | Offline unit tests | All new unit tests use synthetic fixtures/HTTP mocks/synthetic PDFs with zero network or GPU required | `pytest tests/unit` in CI without GPU or network |
| NFR02 | Test coverage | Global coverage `>= 85%`; every modified/new module `>= 85%` | `pytest --cov=src --cov-fail-under=85` |
| NFR03 | Backward compatibility | All `70` existing tests (`FEAT-002` + `FEAT-003`) pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 contract | `pytest` + `verify_parity.py` regression check |
| NFR04 | GPU memory ceiling | Fine-tuning runs under a **4 GB VRAM ceiling** (`peak_cuda_vram_mb < 3800 MB`, `batch_size=4`, `grad_accum=4`, `fp16`) | Logged `torch.cuda.max_memory_allocated()` |
| NFR05 | Reproducibility | Fixed seeds (`random`, `numpy`, `torch`) for splits, bootstrap (`B=2000`), and baselines | Deterministic unit tests + logged seeds |
| NFR06 | Anti-leakage discipline | `0` overlap of `id` across splits; strict temporal ordering; pre-sanction `PLV/RDF` input; scalers fit on `train` only | Automated invariant tests (`I1`–`I6`) |
| NFR07 | Governance & hygiene | 100% English repo artifacts, repo-relative paths only, zero personal names/machine paths/hardware models in git | `AGENTS.md` + `ruff check` + grep audit |
| NFR08 | Ethical scraping | Rate limiting (`--sleep-seconds >= 0.5`), exponential backoff (`429/5xx`), resumable disk cache | Collector unit tests + resume test |

---

## 3. Mathematical Model & Statistical Protocol

### 3.1. Temporal Prior Shift Under Class-Weighted Loss

Let $y \in \{0, 1\}$ denote whether a converted Provisional Measure receives a presidential veto (`teve_veto`). Under inverse-frequency class weights on training window $t$:

$$
w_c^{(t)} = \frac{N_t}{2 \cdot N_{t,c}}, \qquad \mathcal{L}_w = -\sum_{i=1}^{B} w_{y_i}^{(t)} \log p_\theta(y_i \mid x_i)
$$

Minimizing $\mathcal{L}_w$ yields outputs $p'(y=1 \mid x)$ calibrated to a balanced $50/50$ pseudo-prior rather than temporal prevalence $\pi_t = P(y=1 \mid t)$. Threshold $\tau^*$ is selected strictly on **pre-holdout internal validation predictions**:

$$
\tau^* = \arg\max_{\tau \in \{0.05, 0.06, \dots, 0.95\}} \text{Macro-F1}\big(y_{\text{val}}, \mathbb{1}[p'_1(x_{\text{val}}) \ge \tau]\big)
$$

and frozen before evaluating the untouched temporal holdout $D_{\text{holdout}}$.

### 3.2. Temporal Holdout Split

Order converted MPs chronologically by conversion/autógrafo date $t_i$:

$$
\max_{i \in D_{\text{train}}} t_i < \min_{j \in D_{\text{val}}} t_j \le \max_{j \in D_{\text{val}}} t_j < \min_{u \in D_{\text{holdout}}} t_u
$$

Following the `2024` anomaly diagnostic (`FR01`), `(D_train, D_val, D_holdout)` year boundaries are chosen so both `D_val` and `D_holdout` contain representative converted MPs and veto positives.

### 3.3. Paired Bootstrap CIs & Superiority Rule

Draw $B = 2{,}000$ stratified bootstrap resamples on $D_{\text{holdout}}$ preserving $(N_0, N_1)$:

- Report 95% percentile CIs for `Macro-F1`, `Recall_1`, `Precision_1`, `PR-AUC`, and `Balanced Accuracy`.
- Compute paired differences $\Delta_b = M(A^{(b)}) - M(B^{(b)})$ and McNemar's test on discordant pairs $(n_{01}, n_{10})$.
- **Superiority Criterion**: `LegislaBERT` is declared statistically superior to baseline $B$ **only if** the lower bound of $\text{CI}_{95\%}(\Delta \text{Macro-F1}) > 0.0$ on $D_{\text{holdout}}$. Overlapping intervals are reported honestly as inconclusive / statistical parity in `ADR-0004` (including negative outcomes).

### 3.4. Invariants (Backed by Unit Tests in Phase 2)

- **I1 (Cascading Pre-Sanction PDF Extraction & Guard)**: `extract_with_cascade` skips scanned/empty PDFs (`has_selectable_text == False`), selects the first valid selectable text across `Câmara PLV → Câmara RDF → Senado Avulso/Autógrafo`, and flags any residual `(VETADO)` stamps via defensive check.
- **I2 (Zero ID Overlap & Strict Temporal Order)**: In `build_temporal_holdout_split`, `train`, `val`, and `holdout` `id` sets are mutually disjoint and strictly chronologically ordered.
- **I3 (Zero Scale Leakage)**: Features and TF-IDF vocabularies for classical baselines are fit strictly inside `sklearn.pipeline.Pipeline` on `train` indices only.
- **I4 (Parity Split Equivalence)**: `build_legacy_validation_split` in `src/splits.py` reproduces the exact `(val_texts, val_labels)` used in `v0.2.0` QG6 (`Δ = 0.0`).
- **I5 (Unbiased Checkpoint & Frozen Threshold)**: Early stopping tracks the configured continuous metric (`val_loss` min or `val_pr_auc` max) on `internal_val`; $\tau^*$ tuning raises `ValueError` if any index overlaps `holdout_idx`.
- **I6 (Bootstrap, McNemar & Collector Resilience)**: Bootstrap/McNemar results are deterministic under fixed `seed`; the MP/CN collector retries `429/5xx`, parses `./Vetos/Veto` filtering `MateriaVetada/Sigla in {"MPV", "PLV"}`, logs errors instead of swallowing them, and resumes idempotently.

---

## 4. System Boundaries & Quality Gates

`FEAT-005-lite` isolates data acquisition, splitting, statistical evaluation, and local MLflow Registry governance from Docker runtime serving (`src/serving/` remains untouched and `HF_HUB_OFFLINE=1`).

| Gate | Criterion |
| :--- | :--- |
| QG1 | All `70` existing `FEAT-002` + `FEAT-003` tests pass unmodified; `verify_parity.py` preserves `v0.2.0` QG6 parity (`Δ <= 0.002`) and logs `max_abs_score_diff` |
| QG2 | Invariants `I1`–`I6` each covered by automated offline unit tests (`TC01`–`TC18`) |
| QG3 | Global coverage `>= 85%` and all new/modified modules `>= 85%` |
| QG4 | `2015–2026` converted `MP → PLV/RDF` corpus collected (`2024` anomaly documented), deduplicated, checked for post-sanction stamps, and versioned on HF Dataset Repo with immutable `revision` SHA |
| QG5 | Benchmark executed identically on `(train / internal_val / untouched_holdout)` for `Dummy`, `TF-IDF+LR`, `Random Forest`, and `LegislaBERT`, with `Peak CUDA VRAM < 3.8 GB` recorded |
| QG6 | Frozen-$\tau^*$ holdout scores, bootstrap 95% CIs (`B=2000`), McNemar test, and FP/FN error analysis persisted in MLflow and `TESTS.md` |
| QG7 | Minimal local MLflow Model Registry (`@candidate` → `@champion` gated by `verify_parity.py`) operational; `ADR-0004` authored; `ruff check` clean; SDD closure complete |

---

## 5. Design Decisions (`FEAT-005-lite` Tech Lead Sign-Off)

| # | Decision | Choice in `FEAT-005-lite` | Rationale |
| :--- | :--- | :--- | :--- |
| **D1** | Unified pre-sanction corpus (`D-16`) | Converted MPs `2015–2026` (`PLV`/`RDF` text → `teve_veto`) | Eliminates `M-09` post-sanction leakage by construction and reuses 100% of ingestion/PDF code in v3 Phase 2 |
| **D2** | PDF cascade & `pymupdf` (`D-17`) | `Câmara RDF → Câmara PLV → Senado (Avulso / PLV / Autógrafo)` via `fitz` | Reconciled in Phase 2: `RDF` (*Redação Final*) is closest to presidential sanction; Senado `PLV` tier recovers missing Câmara text (`8/410` MPs) |
| **D3** | `2024` anomaly gate (`D-17`) | Inspect `2024` (`1` PLV / `17` RDF in `81` MPs) before locking holdout years | Prevents inadvertently creating a near-empty or zero-positive holdout cohort |
| **D4** | Lean scope cuts (`D-12`) | Cut 4-window Expanding CV, full `Head/Tail` ablation, and `instavel_24m` | Keeps execution strictly inside the 2-week post-exam timebox |
| **D5** | Early stopping & $\tau^*$ | Continuous `val_loss` (`patience=2`, `val_pr_auc` optional) + frozen $\tau^*$ outside holdout | Eliminates `M-02` optimistic selection bias |
| **D6** | Minimal MLflow Registry (`D-14`) | Local SQLite Registry 3-layer analytical gate (`@candidate` → `@champion`); cut full `FEAT-004` | Resolves `V-01` (`Model Registry`) via parity + sanity + non-inferiority checks (`ADR-0004`) without blocking on unused production traffic hardening |
| **D7** | Superiority rule (`D8`) | Superiority only if `CI_95%(Δ Macro-F1) > 0.0`; negative outcomes valid | Guarantees honest claims in `ADR-0004`, README, and Model Card |
