# SPEC — Hierarchical LC 95/1998 Chunking & Chunk-Level Scoring for Long Legislative Texts (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Role** | ML Engineer / Tech Lead |
| **Status** | Phase 2 — Verified ([ADR-0005](../../adr/0005-keep-head-tail-champion-and-adaptive-compute.md)) |
| **Branch** | `feat/006-hierarchical-chunking` ➔ `develop` (already contains `FEAT-005`) |
| **Depends on** | `FEAT-005` (`src/splits.py`, `src/evaluation/*`, `scripts/run_evaluation.py`), `FEAT-001` (`src/train_legislabl_bert.py`), `FEAT-003` (`src/legislabert.py`, serving), `ADR-0001`–`ADR-0004` |
| **Does NOT touch** | `src/legislabert.py`, `src/serving/*`, `scripts/verify_parity.py`, `models/slim_teve_veto.pt`, the `legislabert-veto` `@champion` alias |

---

## 1. Problem Statement & Motivation

`FEAT-005` produced a leakage-free benchmark on the pre-sanction `MP → PLV/RDF` corpus (`2015–2026`, `410` MPs, `155` vetoes; chronological `train n=267` / `internal_val n=79` / `holdout n=64`, `10` holdout vetoes, `15.6%` prevalence). On the untouched `2024–2026` holdout ([ADR-0004](../../adr/0004-deduplicated-evaluation-gates.md)):

| Model | $\tau^*$ (frozen on `internal_val`) | Holdout Macro-F1 `[95% CI]` |
| :--- | :---: | :--- |
| `TF-IDF + LR` (full text) | `0.58` | `0.8145` `[0.695, 0.921]` |
| `LegislaBERT` (`Head-Tail 128+382`) | `0.61` | `0.7414` `[0.585, 0.898]` |

The error analysis located the structural cause rather than a tuning problem:

- `57/64` (`89.1%`) holdout documents are truncated by the `512`-token Head-Tail window (`src/legislabert.py`: `MAX_LENGTH=512`, `HEAD_TOKENS=128`, `TAIL_TOKENS=382`).
- `100%` of the real holdout vetoes (`10/10`) and `100%` of all errors (`3 FP + 5 FN`) fall in MPs longer than `2048` tokens, i.e. documents in which the window discards at least `75%` of the text.
- `TF-IDF + LR` ingests the entire document and reaches statistical parity or better (`Δ = -0.0731` `[-0.2455, +0.0720]`, `strict_beats_tfidf = false`).

**Hypothesis (falsifiable).** Splitting each document along the LC 95/1998 hierarchy into chunks that each fit one `512`-token window, scoring every chunk with the same encoder, and aggregating chunk evidence into a document score will recover the information the Head-Tail window discards, and will narrow (or close) the gap to `TF-IDF + LR`, **without** changing the leakage-free protocol (`ADR-0004`: frozen $\tau^*$ on `internal_val`, holdout scored once, same split indices as the baselines).

**Honest framing.** With `10` holdout positives, the bootstrap CIs are wide. `FEAT-006` is allowed to conclude "no evidence of improvement" (`D8`); it must not tune on the holdout to avoid that conclusion.

### 1.1. Corpus Facts That Shape the Design (read-only probe of `data/processed/mp_plv_clean.csv` and `src/*`, no numbers recorded)

1. `texto_original` is **whitespace-collapsed to a single line** (`src/pdf_extraction.py`: `_WHITESPACE_RE.sub(" ", ...)`). Structural boundaries must therefore be detected from **inline markers** (`Art. 2º`, `§ 1º`, `I -`, `a)`), never from newlines.
2. The texts are raw `PLV/RDF` PDF extractions: they may contain Câmara page headers, `Relator` / `Parecer` blocks, and an `ANEXO` trailer. Not every unit is operative legal text.
3. At least one document has **no** capitalized `Art.` marker, and `alínea` markers (`a)`) are not present in the median document. The chunker must degrade gracefully to a fixed-window fallback.
4. MPs frequently quote amendments to other statutes (`passa a vigorar com a seguinte redação: "Art. 5º ..."`), so a quoted `Art.` is indistinguishable from a top-level article by regex alone (known limitation, `R2`).
5. Existing structural counters (`n_artigos`, `n_paragrafos` in `src/mp_ingestion.py`) use looser, case-insensitive patterns; the chunker uses its own stricter, case-sensitive grammar and does **not** change those features.

### 1.2. Explicitly Cut / Out of Scope

- **Cut (`D1`)**: end-to-end Multiple-Instance Learning with gradients through all chunks of a document (needs gradient checkpointing or chunk sub-sampling; breaks the `4 GB` ceiling for long documents).
- **Cut (`D2`)**: learned aggregators (attention pooling, gated attention, a second-stage head). A head trained on chunk outputs of the same encoder that was fit on `train` sees over-fitted `train` scores (stacking leakage) and would need cross-fitting, which doubles GPU cost.
- **Cut (`D6`)**: serving, Slim Checkpoint export, `verify_parity.py`, Docker, MLflow `@candidate`/`@champion` changes for the hierarchical model. `ADR-0001`/`ADR-0003` are untouched.
- **Cut**: long-context backbones (Longformer/BigBird-style), gradient checkpointing, calibration (`ADR-0002`), the `instavel` target, device-level `MP × PLV` alignment and `Jabuti` detection (`v3` Phase 2+), 5-fold random control for the BERT arms.
- **Cut**: any change to the `FEAT-005` split years (`val_years=(2022, 2023)`, `holdout_years=(2024, 2025, 2026)`), corpus, or baselines.

---

## 2. System Requirements

### 2.1. Functional Requirements (FR)

- **FR01 (Structure-aware segmentation — `src/chunking.py`)**: Segment whitespace-collapsed Portuguese legislative text into an ordered list of `StructuralUnit`s using a deterministic, tokenizer-free grammar over the LC 95/1998 levels `artigo (1) > parágrafo (2) > inciso (3) > alínea (4)`, plus an `ementa` unit (preliminary block before the first `Art.`: epigraph, Ementa, and any leading PDF header) and a `trailer` unit (text after the last operative article that matches a closing-block marker such as `Sala das Sessões`/`ANEXO`, if any). Segmentation is lossless: concatenating unit texts in order reproduces the whitespace-normalized document.
- **FR02 (Budgeted chunk packing)**: Pack units into `Chunk`s with `n_tokens <= content_budget` (`510 = MAX_LENGTH - 2`), measured with the production tokenizer via `tokenizer.encode(text, add_special_tokens=False)`. Policy (`structural` strategy, `D3`):
  1. Greedily pack **consecutive** top-level units into a chunk while the budget allows; never split a unit that fits in an empty chunk.
  2. A unit above the budget is expanded into its children (`artigo → parágrafo → inciso → alínea`), recursively, and the children are packed by rule 1.
  3. A unit with no further structure above the budget is split by a **word-level sliding window** with `window_overlap` tokens (default `64`) of overlap; a single word above the budget is split by characters as a last resort.
  4. A `fixed_window` strategy (control arm, `D5`) ignores structure and applies rule 3 to the whole document.
- **FR03 (Every chunk is encodable without truncation)**: `head_tail_encode(tokenizer, chunk.text)` must return `truncated == False` for every chunk. Chunks are therefore consumed by the **unmodified** `LegislaBERTDataset` / `run_fine_tuning` / `predict_texts` as ordinary short texts.
- **FR04 (Chunk corpus with provenance)**: Build, per split, a `ChunkCorpus` (`texts`, `doc_index`, inherited `labels`) so that chunk scores can be regrouped by document. Chunking is applied **after** the split; chunks never cross documents or splits.
- **FR05 (Training-time chunk cap)**: Optionally cap training chunks per document (`max_chunks_train`, default `16`) by deterministic seeded sampling that always keeps the first and last chunk (the Head/Tail rationale of `docs/agents/ml-engineering.md`). Validation and holdout inference are **uncapped** by default (`max_chunks_infer=None`). Dropped chunks and coverage are reported.
- **FR06 (Parameter-free document aggregation — `src/hierarchical.py`)**: Convert chunk positive-class probabilities to logit margins, aggregate per document with one of `max`, `mean`, `topk`, `lse` (Section 3), and return `score_positive = sigmoid(S_doc) ∈ (0, 1)` (`ADR-0002` semantics: a ranking score, not a probability).
- **FR07 (Pre-registered primary arm)**: The holdout is scored **once** for the primary configuration (`structural` chunking + `topk`, `k=3`). All other aggregators are evaluated on `internal_val` only (`I6`).
- **FR08 (Protocol reuse — additive changes only)**: Plug the hierarchical arm into `run_evaluation_protocol` through its existing `bert_runner` seam. Additive extensions: a `model_key` argument (default `"legislabert"`, so existing reports are unchanged), persistence of per-model `val`/`holdout` scores and labels in `evaluation_report.json`, and `compare_variant_reports(...)` (paired bootstrap $\Delta$ Macro-F1 + McNemar between two BERT arms).
- **FR09 (Chunk census, CPU only)**: `summarize_chunking` + `scripts/chunk_census.py` report, per split, the distribution of chunks per document, tokens per chunk, coverage, and fallback usage, so `D5` caps are confirmed with data **before** any GPU run.
- **FR10 (CLI)**: `scripts/run_evaluation.py` gains `--chunking {head_tail,structural,fixed_window}` (default `head_tail` ⇒ byte-identical `FEAT-005` behaviour), `--aggregation`, `--topk`, `--lse-temperature`, `--chunk-overlap`, `--max-chunks-train`, `--max-chunks-infer`.
- **FR11 (Registry guard, `D6`)**: `--register-model` combined with a hierarchical arm fails fast (before training) with an explicit error; `run_evaluation_protocol` also enforces this guard programmatically (`register_model=True` rejected for any `model_key != "legislabert"`). The `legislabert-veto` registry and `@champion` are never modified by `FEAT-006`.

### 2.2. Non-Functional & Resource Constraints (NFR)

| ID | Constraint | Target | How It Is Verified |
| :--- | :--- | :--- | :--- |
| NFR01 | Offline unit tests | All new tests use a mock tokenizer, mock backbone, and mocked `run_fine_tuning`/`predict_texts`; no network, no GPU | `pytest tests/unit` in CI |
| NFR02 | Coverage | Global `>= 85%`; each new/modified module `>= 85%` | `pytest --cov=src --cov-fail-under=85` |
| NFR03 | Backward compatibility | All existing tests pass **unmodified**; `FEAT-005` report keys unchanged for the default arm | existing suite + `TC28`, `TC34` |
| NFR04 | GPU memory ceiling | `peak_cuda_vram_mb < 3800` with `batch_size=4`, `grad_accum=4`, `fp16` | Logged `torch.cuda.max_memory_allocated()` (`QG7`) |
| NFR05 | Reproducibility | Chunking is deterministic (no RNG); only the training cap, training, and bootstrap use seeds (`seed=42`) | `TC11`, `TC22` |
| NFR06 | Anti-leakage | Chunker has no learned state; boundaries use fixed a-priori rules; aggregator choice and $\tau^*$ use `internal_val` only | `I1`, `I6`, `TC21`, `TC25`, `TC31` |
| NFR07 | Governance & hygiene | English only; repo-relative paths; no personal names, local OS paths, or hardware models | `AGENTS.md` + grep audit (`QG8`) |
| NFR08 | Serving isolation | `src/chunking.py` and `src/hierarchical.py` import neither `torch`, `mlflow`, nor `pandas` (serving-safe, cheap tests) | `TC33` |

---

## 3. Mathematical Model

### 3.1. Chunking

Let a document be a token sequence $x = (x_1, \dots, x_n)$ obtained by tokenizing whitespace-delimited words. Because the BERT basic tokenizer splits on whitespace first, token counts are **additive over whitespace-delimited units**: $|\text{tok}(u \,\|\, v)| = |\text{tok}(u)| + |\text{tok}(v)|$. This lets the chunker measure each unit independently (no character offsets needed) and is verified at run time by the `truncated == False` check (`I2`).

The segmenter produces an ordered partition $x = u_1 \| u_2 \| \dots \| u_M$ with levels $\ell(u_i) \in \{0, 1, 2, 3, 4\}$ (`ementa/trailer`, `artigo`, `parágrafo`, `inciso`, `alínea`). With budget $B = 510$, packing yields chunks $c_1, \dots, c_K$ with

$$
|c_k| \le B, \qquad \bigcup_k c_k = x \ \ (\text{up to the capped chunks}), \qquad K = K(x) \ge 1.
$$

For $n \le B$ the document is a single chunk equal to the full text, so the model input equals the Head-Tail input exactly (`I5`, no regression on short documents). For long documents, $K \approx \lceil n / B \rceil$ plus a structure-driven slack (chunks end at unit boundaries rather than at the budget).

### 3.2. Chunk-Level Logits

Let $f_\theta$ be the unchanged `LegislaBERTClassifier`: $\mathbf{h}_k = \text{BERT}_\theta(c_k)_{[\text{CLS}]} \in \mathbb{R}^{768}$, logits $\mathbf{z}_k = \mathbf{W}\,\text{Dropout}(\mathbf{h}_k) + \mathbf{b} \in \mathbb{R}^2$. Define the **chunk logit margin** and uncalibrated positive-class score (`score_positive`, `ADR-0002`)

$$
s_k = z_{k,1} - z_{k,0} = \log\frac{p_k}{1 - p_k}, \qquad p_k = \operatorname{softmax}(\mathbf{z}_k)_1 = \sigma(s_k).
$$

At scoring time `predict_positive_scores` returns $p_k$ (float32 softmax ranking score, not a calibrated probability); the margin is recovered via `scores_to_margins` as $s_k = \operatorname{logit}(\operatorname{clip}(p_k, \epsilon, 1-\epsilon))$, $\epsilon = 10^{-6}$ (clipping bounds $|s_k| \le \log\frac{1-\epsilon}{\epsilon} \approx 13.8$).

### 3.3. Training Objective (Stage 1, `D1`)

Each training chunk inherits its document label $y_{d(k)}$ (weak, document-level supervision). With chunk-level inverse-frequency class weights computed on the **chunk** label counts $N^{\text{chunk}}_c$ (`calculate_class_weights`, unchanged):

$$
w_c = \frac{N^{\text{chunk}}}{2\,N^{\text{chunk}}_c}, \qquad \mathcal{L}(\theta) = -\frac{1}{|\mathcal{B}|}\sum_{k \in \mathcal{B}} w_{y_{d(k)}} \log p_\theta\big(y_{d(k)} \mid c_k\big).
$$

Optimizer, schedule, clipping, `fp16`, and early stopping are exactly those of `run_fine_tuning` (`AdamW`, $\eta=2\times10^{-5}$, $\lambda=0.01$, $\|\mathbf g\|_2 \le 1$, `val_loss` with `patience=2`). Early stopping uses the **chunk-level** `val_loss` over **uncapped** validation chunks (`D9`).

**Label-noise caveat.** A vetoed MP contains many chunks without any vetoed device; they inherit label `1`. Aggregation with `topk`/`max` partially compensates at inference (the document is flagged by its most suspicious chunks), but the training signal is noisy by construction (`R1`). This is the price of reusing the unmodified trainer and the `4 GB` ceiling.

### 3.4. Document-Level Aggregation (Stage 2, parameter-free, `D2`)

For document $d$ with chunk margins $s_1, \dots, s_K$ (order irrelevant), define $S_d$:

| Aggregator | $S_d$ | Behaviour / trade-off |
| :--- | :--- | :--- |
| `max` | $\max_k s_k$ | Matches "a single risky device triggers a veto" (jabuti-like). **Length-biased**: $\mathbb{E}[\max]$ grows with $K$, and long MPs are already more veto-prone, so it can confound length with risk. Noisy under inherited labels. |
| `mean` | $\frac{1}{K}\sum_k s_k$ | Length-invariant and stable, but **dilutes** a few high-risk chunks across many neutral ones; weakest for sparse-evidence vetoes. |
| `topk` (**primary**, `k=3`) | $\frac{1}{m}\sum_{i=1}^{m} s_{(i)}$, $m=\min(k, K)$, $s_{(1)} \ge s_{(2)} \ge \dots$ | Interpolates between `max` ($k=1$) and `mean` ($k \ge K$); bounded length bias; robust to one noisy chunk. Adds one hyper-parameter $k$ (pre-registered, not tuned on holdout). |
| `lse` | $\tau \log\!\Big(\frac{1}{K}\sum_k e^{s_k/\tau}\Big)$ | Smooth max; $\tau \to 0$ gives `max`, $\tau \to \infty$ gives `mean`; the $-\log K$ term makes $K=1$ the identity and keeps $\text{mean} \le S_d \le \max$. Extra hyper-parameter $\tau$ (default `1.0`). |
| *attention pooling (cut)* | $\mathbf{h}_d = \sum_k a_k \mathbf{h}_k$, $a = \operatorname{softmax}(\mathbf{w}^\top \tanh(\mathbf{V}\mathbf{h}_k))$ | Most expressive and interpretable (weights point to devices), but requires fitting $(\mathbf{V}, \mathbf{w})$ on `train` chunks the encoder has already memorized ⇒ stacking leakage unless cross-fitted. Deferred. |

The document score fed to the unchanged protocol is

$$
\text{score\_positive}(d) = \sigma(S_d) \in (0, 1),
$$

so `tune_threshold` (grid $\tau \in \{0.05, \dots, 0.95\}$), `compute_classification_metrics`, bootstrap CIs, and McNemar run **unmodified**. All four aggregators are **monotone** in every $s_k$ and permutation-invariant (`I5`).

### 3.5. Prior Shift and Threshold

Chunk-level class weights re-balance the chunk prior, not the document prior, and the temporal document prevalence drifts (`46.8% → 25.3% → 15.6%`, `ADR-0004`). As in `FEAT-005`, $\tau^*$ is tuned **only** on the aggregated `internal_val` scores and frozen:

$$
\tau^*_{\text{hier}} = \arg\max_{\tau \in \{0.05, \dots, 0.95\}} \text{Macro-F1}\big(y_{\text{val}},\ \mathbb{1}[\sigma(S_d) \ge \tau]\big).
$$

### 3.6. Compute and VRAM Model

Activation memory depends on the micro-batch shape $B_{\text{phys}} \times L$, not on the number of chunks per document. Stage-1 training uses $B_{\text{phys}}=4$ chunks of $L=512$ with `fp16` and `grad_accum=4` (effective batch `16` **chunks**, not documents) — the same tensor shapes as `FEAT-005`, whose measured peak was `2758.12 MB` (`< 3800 MB`). The peak is expected, not assumed, to be unchanged; `QG7` measures it.

What **does** grow is wall-clock: one epoch costs approximately $\big(N^{\text{train}}_{\text{chunks}} / N^{\text{train}}_{\text{docs}}\big)$ times a `FEAT-005` epoch, and holdout/val scoring costs $K$ forward passes per document (no-grad, `fp16`, batch `16`, as in `predict_texts`). `D5`'s cap and the CPU census (`FR09`) bound this before any GPU time is spent.

---

## 4. Invariants

| ID | Invariant | Enforced By |
| :--- | :--- | :--- |
| **I1** | **Split isolation.** Chunking is stateless and applied per split after `FEAT-005` indices are fixed; every chunk maps to exactly one document of exactly one split; no chunk text from `internal_val`/`holdout` enters training. | `TC20`, `TC21` |
| **I2** | **Token budget.** Every chunk has `n_tokens <= 510` and `head_tail_encode(...).truncated == False`; the runner raises if `predict_texts` reports any truncated chunk. | `TC07`, `TC26` |
| **I3** | **Lossless coverage.** Without caps, concatenating chunk contents (removing the declared window overlap) reproduces the whitespace-normalized document; with caps, `n_chunks_dropped` and `coverage_ratio` are reported. | `TC05`, `TC10`, `TC12` |
| **I4** | **Determinism.** `chunk_document(text, tokenizer, config)` is a pure function (no RNG, no global state); the training cap is a pure function of `(n_chunks, cap, seed)`. | `TC11`, `TC22` |
| **I5** | **Aggregation properties.** Permutation-invariant, monotone in each margin, bounded (`mean ≤ topk ≤ max`; `mean ≤ lse ≤ max`), `K=1` is the identity, and a document with `n ≤ 510` tokens produces exactly one chunk equal to its full text (same encoder input as Head-Tail). | `TC11`, `TC16`, `TC19` |
| **I6** | **Single-shot holdout, pre-registered primary.** $\tau^*$ and the aggregator ablation use `internal_val` only; only the primary configuration is scored on the holdout; the control arm (`fixed_window`) is a separate model reported descriptively. | `TC25`, `TC31` |
| **I7** | **Pairing preserved.** Document scores keep the order of `df.iloc[idx]`; splits, $\tau^*$ procedure, and bootstrap seed equal `FEAT-005`, so paired Δ vs `Dummy`/`TF-IDF + LR`/`Random Forest` remain valid. | `TC24`, `TC28`, `TC29` |
| **I8** | **Parity non-regression.** `src/legislabert.py`, `src/serving/*`, `scripts/verify_parity.py`, and `models/slim_teve_veto.pt` are not modified; `verify_parity.py` still reports `Macro-F1 = 0.733990` with `Δ = 0.0` ([ADR-0003](../../adr/0003-manual-checkpoint-parity-gate.md)). | `TC34`, `QG5` |
| **I9** | **Memory ceiling.** `peak_cuda_vram_mb < 3800` on every GPU run. | `QG7` |
| **I10** | **Registry isolation.** `FEAT-006` never creates a model version or alias in `legislabert-veto` (guarded both in `scripts/run_evaluation.py` and programmatically inside `run_evaluation_protocol`). | `TC30` |

---

## 5. Design Decisions Requiring Tech Lead Sign-Off (`D1`–`D10`)

Each decision lists the **recommended option first**, what it leaves out, and its cost.

- **D1 — Training regime.**
  - **(A, recommended) Two-stage**: fine-tune the encoder on chunks with inherited document labels (unmodified trainer), then aggregate chunk scores without learning. *Cost:* noisy chunk labels (`R1`); no gradient signal from the aggregation rule. *Gain:* zero trainer changes, identical VRAM shapes, `~1.5` weeks.
  - (B) End-to-end MIL with document-level loss: gradients through all `K` chunks require gradient checkpointing or sub-sampling; `+3–4` days, new trainer code, VRAM risk for `K` large.
  - (C) Frozen-encoder embeddings + sklearn head: cheapest, but forfeits fine-tuning (the point of `FEAT-001`).
- **D2 — Aggregators.**
  - **(A, recommended) Parameter-free set `{max, mean, topk, lse}`**, primary `topk` with `k=3`, others reported on `internal_val` only. *Cost:* no learned weighting; `k` is a judgement call (ablation `k ∈ {1, 3, 5}` on val only). *Gain:* no stacking leakage, no extra GPU.
  - (B) Add attention pooling with cross-fitting: `+1` GPU run per fold, `+2` days.
  - (C) Single aggregator only: simplest, but removes the length-bias diagnostic.
- **D3 — Chunk boundary policy.**
  - **(A, recommended) Structure-aware greedy packing** to `510` tokens, expanding oversize units down the hierarchy, window fallback at the leaves. *Cost:* regex grammar fragility on noisy PDF text (`R2`); some chunks mix several short articles.
  - (B) One chunk per article, truncating oversize: discards text again, contradicts the hypothesis.
  - (C) Fixed windows only: robust, but cannot test the "LC 95/1998 structure" claim (kept as the control arm, `D5`).
- **D4 — Budget and overlap.** **(A, recommended)** `content_budget=510`; overlap `64` tokens **only** in the window fallback, none between structural chunks. *Cost:* a cut mid-sentence in the fallback loses local context across the seam (mitigated by the overlap). (B) `0` overlap everywhere; (C) overlap between all chunks (~`+12%` chunks, more GPU).
- **D5 — Caps and control arm.**
  - **(A, recommended)** `max_chunks_train=16` (first + last kept, seeded sample of the middle); validation/holdout uncapped; the CPU census (`T09`) must confirm the cap before any GPU run; plus **one `fixed_window` control run** to separate "more coverage" from "legislative structure". *Cost:* one extra GPU run (≈ the primary run's cost) and a train-time coverage loss for very long MPs.
  - (B) No cap: highest coverage but unbounded epoch time; (C) skip the control: saves a GPU run but the structure claim becomes untestable.
- **D6 — Registry & serving.** **(A, recommended)** No registration, no serving, no parity for the hierarchical arm in `FEAT-006`; `--register-model` fails fast. *Cost:* a better model cannot be promoted until a follow-up feature adds chunked serving (changes `Predictor`, `/v1/predict` latency contract, `ADR-0001`/`ADR-0003` impact). (B) Register `@candidate` only with reload-parity of the training checkpoint: `+1` day, still not servable; (C) full chunked serving: out of scope.
- **D7 — Supervision & weighting.** **(A, recommended)** Chunks inherit document labels; uniform chunk weight; class weights from chunk counts. *Cost:* long vetoed MPs contribute more chunks (partly neutralized by class weights). (B) Document-normalized weights $1/K_d$: needs `reduction="none"` in the loss (trainer change); deferred.
- **D8 — Success/claim policy.** **(A, recommended)** Report-only, no numeric promise. Primary claims: paired $\Delta$ Macro-F1 of `hier-topk3` vs head-tail `LegislaBERT` and vs `TF-IDF + LR` with bootstrap CIs. "Improvement" is stated **only if** `CI_95%(Δ).ci_low > 0`; otherwise "no evidence of improvement". (B) Require `Macro-F1 >= TF-IDF + LR`: a point-estimate gate on `n=64` invites noise-chasing.
- **D9 — Early-stopping metric.** **(A, recommended)** Chunk-level `val_loss` (reuses the trainer; a continuous a-priori metric as `FEAT-005` required). *Cost:* long validation documents weigh more. (B) Document-level aggregated `val_pr_auc`: needs a trainer hook, `+1` day.
- **D10 — Segmentation language scope.** **(A, recommended)** Regex grammar for LC 95/1998 only (no `spaCy`); quoted-amendment `Art.` is a known limitation. (B) Add a quote-aware pass (`“...”` spans): `+1` day, brittle on PDF text.

---

## 6. Risks (carried to `PLAN.md`)

| ID | Risk | Mitigation |
| :--- | :--- | :--- |
| R1 | Inherited chunk labels are noisy, so chunk positive-class scores may be poorly separated | `topk` aggregation; report chunk-score distribution; pre-declared negative outcome (`D8`) |
| R2 | PDF noise (headers, `Parecer`, `ANEXO`) and quoted `Art.` break the grammar | Lossless fallback, `TC04`/`TC06`, census of fallback usage (`T09`) |
| R3 | Epoch time scales with $K$ | Census-first (`T09`), `max_chunks_train` cap, early stopping |
| R4 | `n=64`, `10` positives: wide CIs, GPU non-determinism makes the head-tail rerun differ slightly from the `FEAT-005` numbers | Rerun head-tail in the same session and compare via persisted scores; report both |
| R5 | Multiple arms (primary + control) invite forking paths | Pre-registered primary, holdout once per arm, aggregator ablation on val only (`I6`) |
| R6 | `.scratch/` is not yet git-ignored (verified in `.gitignore`) while local tickets will live there | `T00` adds the ignore entry before any ticket is created |
