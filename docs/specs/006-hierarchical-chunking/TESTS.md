# TESTS — Prescriptive TDD Specification & Quality Gates (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Status** | Phase 1 — Pending Tech Lead approval (authored strictly **before** `IMPLEMENTATION.md`) |
| **TDD Workflow** | `Red -> Green -> Optimize` |
| **Test Stack** | `pytest`, `pytest-cov`, `unittest.mock`, `numpy`, `scikit-learn`, `DeterministicMockTokenizer` (zero network, zero GPU) |

---

## 1. Public Seams & Invariant Traceability

| Seam | Public Interface Under Test | Target Test File | Invariant(s) | Requirement(s) |
| :--- | :--- | :--- | :--- | :--- |
| **S1a: LC 95/1998 Structural Segmenter** | `StructuralUnit`, `segment_legislative_text` | `tests/unit/test_chunking.py` | `I3` | `FR01`, `NFR01`, `NFR05` |
| **S1b: Budgeted Packer & Census Summary** | `ChunkConfig`, `Chunk`, `chunk_document`, `summarize_chunking` | `tests/unit/test_chunking.py` | `I2`, `I3`, `I4`, `I5` | `FR02`, `FR03`, `FR09`, `NFR01`, `NFR05` |
| **S2: Logit-Margin Aggregators** | `probs_to_margins`, `aggregate_document_margins`, `aggregate_chunk_scores`, `evaluate_aggregators_on_val` | `tests/unit/test_hierarchical.py` | `I5` | `FR06`, `FR07`, `NFR01`, `NFR06` |
| **S3: Split-Safe Corpus & Training Cap** | `ChunkCorpus`, `cap_document_chunks`, `build_chunk_corpus` | `tests/unit/test_chunking.py` | `I1`, `I3`, `I4` | `FR04`, `FR05`, `NFR05`, `NFR06` |
| **S4: Hierarchical Runner Seam** | `HierarchicalConfig`, `make_hierarchical_bert_runner` | `tests/unit/test_hierarchical.py` | `I2`, `I6`, `I7` | `FR06`, `FR07`, `FR08`, `NFR01`, `NFR06` |
| **S5: Protocol, CLI, Guards & Isolation** | `run_evaluation_protocol`, `compare_variant_reports`, `scripts/run_evaluation.py` (`parse_args`, `main`), import isolation, parity non-regression | `tests/unit/evaluation/test_protocol.py` | `I6`, `I7`, `I8`, `I10` | `FR08`, `FR10`, `FR11`, `NFR02`, `NFR03`, `NFR08` |

---

## 2. Prescriptive Test Matrix (`TC01`–`TC34`)

All tests run offline on CPU using `tests/fixtures/` mocks (`DeterministicMockTokenizer`), synthetic whitespace-collapsed Portuguese statutory strings, and mocked `run_fine_tuning` / `predict_texts`.

### Seam S1a — LC 95/1998 Structural Segmenter (`tests/unit/test_chunking.py`, Ticket `T01`)

- **TC01 (Hierarchy Levels on Whitespace-Collapsed Text)**:
  - *Given*: A single-line whitespace-collapsed text containing `Art. 1º`, `§ 1º`, `Parágrafo único.`, `I -`, and `a)`.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Produces ordered `StructuralUnit` entries with levels `1` (`artigo`), `2` (`parágrafo`, including `Parágrafo único`), `3` (`inciso`), and `4` (`alínea`), without requiring newline characters.
- **TC02 (Preamble and Trailer Detection)**:
  - *Given*: Text starting with an ementa/epigraph before `Art. 1º` and ending with a closing block (`Sala das Sessões ...` or `ANEXO ...`) after the last operative article.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Leading text is emitted as a level-`0` `preamble` unit and closing block as a level-`0` `trailer` unit.
- **TC03 (Case-Sensitive Strict Grammar)**:
  - *Given*: A statutory clause containing lowercase cross-references such as `"conforme o disposto no art. 5º e no art. 12"` inside `Art. 2º`.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Lowercase `art. 5º` and `art. 12` do **not** trigger spurious `artigo` splits; all prose remains inside `Art. 2º`.
- **TC04 (`R2` — PDF Noise & Quoted Amendments)**:
  - *Given*: Text containing typical `PLV/RDF` PDF artifacts (Câmara page headers, `Relator`/`Parecer` blocks) and quoted amendment text (`passa a vigorar com a seguinte redação: "Art. 5º ..."`).
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Returns a valid ordered list of units without raising exceptions or dropping any character span.
- **TC05 (`I3` — Lossless Segmentation)**:
  - *Given*: Multi-article, multi-level whitespace-collapsed legislative text (including preamble and trailer).
  - *When*: `segment_legislative_text(text)` runs and `" ".join(u.text for u in units)` is computed.
  - *Then*: The reconstructed string matches the whitespace-normalized input byte-for-byte.
- **TC06 (`R2` — Zero Capitalized `Art.` Fallback)**:
  - *Given*: Plain prose or unstructured text containing no capitalized `Art.` markers.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Degrades gracefully to a single fallback unit containing the full normalized text without raising.

### Seam S1b — Budgeted Packing & Census (`tests/unit/test_chunking.py`, Ticket `T02`)

- **TC07 (`I2` — Token Budget & Zero Truncation)**:
  - *Given*: Synthetic long legislative text (`> 1500` tokens) and `ChunkConfig(content_budget=510)` with `DeterministicMockTokenizer`.
  - *When*: `chunk_document(text, tokenizer, config)` runs.
  - *Then*: Every returned `Chunk` satisfies `chunk.n_tokens <= 510` and `head_tail_encode(tokenizer, chunk.text, max_length=512)` returns `truncated == False`.
- **TC08 (Greedy Packing of Consecutive Short Units)**:
  - *Given*: Five short consecutive articles (`~80` tokens each) under `content_budget=510`.
  - *When*: `chunk_document` runs with `strategy="structural"`.
  - *Then*: Consecutive short units are merged greedily into the minimum number of chunks (`1` chunk here) without splitting any unit that fits in an empty chunk.
- **TC09 (Recursive Expansion of Oversize Units)**:
  - *Given*: A single `Artigo` exceeding `510` tokens composed of `Parágrafo` -> `Inciso` -> `Alínea` subunits that each fit within `510` tokens.
  - *When*: `chunk_document` runs with `strategy="structural"`.
  - *Then*: The oversize `Artigo` expands recursively down the hierarchy and packs child units cleanly with `fallback_used == False` for chunks packed strictly from fitting subunits.
- **TC10 (`I3` — Word Sliding-Window & Character Last-Resort Fallback)**:
  - *Given*: (a) An unstructured leaf unit exceeding `510` tokens (multiple words) with `window_overlap=64`; (b) a single unbroken token/word exceeding `510` tokens.
  - *When*: `chunk_document` runs.
  - *Then*: (a) Splits into overlapping word windows with `n_tokens <= 510` and `fallback_used=True`; removing the declared overlap reconstructs the leaf without loss; (b) splits the single oversize word by characters so `n_tokens <= 510` and no text is lost.
- **TC11 (`I4`, `I5`, `NFR05` — Pure Determinism & Short-Document Identity)**:
  - *Given*: (a) Any long document called twice with identical arguments; (b) a short document with `n_tokens <= 510`.
  - *When*: `chunk_document` runs.
  - *Then*: (a) Identical chunk list and `fallback_used` flag on repeated calls; (b) short document yields exactly `1` chunk whose `text` equals the whitespace-normalized full document (identical encoder input to Head-Tail).
- **TC12 (`I3` — `fixed_window` Control Strategy)**:
  - *Given*: Long legislative text with clear `Art.` boundaries and `ChunkConfig(strategy="fixed_window", content_budget=510, window_overlap=64)`.
  - *When*: `chunk_document` runs.
  - *Then*: Structural markers are ignored, sliding windows span the full document with `n_tokens <= 510`, removing declared overlap reproduces the normalized text, and `fallback_used=True` is set.
- **TC13 (`FR09` — Census Summary Statistics)**:
  - *Given*: A `ChunkCorpus` built from multiple documents of varying lengths (including at least one capped document and one fallback document).
  - *When*: `summarize_chunking(corpus)` runs.
  - *Then*: Returns a JSON-serializable dict containing `n_docs`, `n_chunks_total`, `chunks_per_doc` (`min`, `p50`, `p95`, `max`, `mean`), `tokens_per_chunk_max`, `fallback_doc_ratio`, `dropped_chunks_total`, and `mean_coverage_ratio`.

### Seam S2 — Parameter-Free Logit-Margin Aggregators (`tests/unit/test_hierarchical.py`, Ticket `T03`)

- **TC14 (Probability-to-Margin Clipping & Round-Trip)**:
  - *Given*: `probs = np.array([0.0, 1e-9, 0.2, 0.5, 0.85, 1.0 - 1e-9, 1.0])`.
  - *When*: `probs_to_margins(probs, eps=1e-6)` runs.
  - *Then*: Output contains finite floats only (zero `±inf`/`NaN`), clipped within `[logit(1e-6), logit(1 - 1e-6)]`, and `sigmoid(probs_to_margins(p))` recovers interior probabilities within `abs=1e-6`.
- **TC15 (Exact Closed-Form Verification)**:
  - *Given*: Hand-crafted margin vector `m = np.array([-2.0, 0.0, 1.0, 3.0, 5.0])`.
  - *When*: `aggregate_document_margins` is called with `max`, `mean`, `topk(k=3)`, `topk(k=10)` (clamped to `min(k, K)`), and `lse` (`tau=1.0`, `tau=0.01`, `tau=100.0`).
  - *Then*: Matches exact analytical values (`max=5.0`, `mean=1.4`, `topk(3)=3.0`, `topk(10)=mean=1.4`, `lse(0.01) ≈ max`, `lse(100.0) ≈ mean`).
- **TC16 (`I5` — Algebraic Aggregation Invariants)**:
  - *Given*: Arbitrary margin vectors including permutations, element-wise increments, and `K=1`.
  - *When*: All four aggregators (`max`, `mean`, `topk`, `lse`) run.
  - *Then*: Output is strictly permutation-invariant, monotone non-decreasing in each margin, satisfies `mean <= topk <= max` and `mean <= lse <= max`, and for `K=1` satisfies `sigmoid(S_doc) == p_1` (`abs=1e-6`).
- **TC17 (Document Regrouping & Input Validation)**:
  - *Given*: Interleaved or ordered `chunk_probs` with `doc_index` covering `0..n_docs-1`, plus invalid inputs (empty document slot, mismatched array lengths, unknown `method`, `topk <= 0`, `lse_temperature <= 0`).
  - *When*: `aggregate_chunk_scores` runs.
  - *Then*: Valid call returns `np.ndarray` of shape `(n_docs,)` with values in `(0, 1)` ordered by `0..n_docs-1`; invalid calls raise `ValueError`.
- **TC18 (Val-Only Aggregator Ablation)**:
  - *Given*: Synthetic validation chunk scores, `val_doc_index`, and binary `val_labels`.
  - *When*: `evaluate_aggregators_on_val` runs.
  - *Then*: Evaluates `{max, mean, topk_1, topk_3, topk_5, lse}` strictly on validation data, returning each entry's `tau_star` and `val_f1_macro_at_tau` with zero holdout parameter or access.
- **TC19 (`I5` — Numerical Stability of `lse`)**:
  - *Given*: Extreme margins (`±13.8`) across `K=200` chunks and temperatures `tau in {0.1, 1.0, 10.0}`.
  - *When*: `aggregate_document_margins(margins, method="lse", lse_temperature=tau)` runs.
  - *Then*: Uses max-shifted log-sum-exp; returns finite float strictly within `[mean - 1e-9, max + 1e-9]`.

### Seam S3 — Split-Safe Corpus & Training Cap (`tests/unit/test_chunking.py`, Ticket `T04`)

- **TC20 (`I1` — 1-to-1 Provenance & Inherited Labels)**:
  - *Given*: A list of documents with distinct sentinel tokens and binary `doc_labels`.
  - *When*: `build_chunk_corpus` runs.
  - *Then*: Every `doc_index[k]` lies in `[0, len(docs)-1]`, `labels[k] == doc_labels[doc_index[k]]`, and no chunk contains sentinel tokens from two different documents.
- **TC21 (`I1`, `NFR06` — Split Isolation)**:
  - *Given*: Disjoint `train`, `internal_val`, and `holdout` document sets containing unique split sentinel markers.
  - *When*: `build_chunk_corpus` is invoked independently for each split.
  - *Then*: Zero chunk texts from `internal_val` or `holdout` appear in the `train` corpus (and vice versa).
- **TC22 (`I4`, `NFR05` — Deterministic Head/Tail-Preserving Training Cap)**:
  - *Given*: A document yielding `30` chunks and `max_chunks=16`, `seed=42`.
  - *When*: `cap_document_chunks(chunks, max_chunks=16, seed=42)` runs twice (and once with a different seed).
  - *Then*: Always retains original chunk `0` and chunk `29`, returns exactly `16` chunks in ascending original order, reports `n_chunks_dropped=14` and `coverage_ratio=16/30`, is identical across repeated `seed=42` calls, and differs in middle selection when the seed changes.
- **TC23 (`FR05` — Uncapped Validation & Holdout Corpora)**:
  - *Given*: Long documents producing `> 16` chunks with `ChunkConfig(max_chunks_train=16, max_chunks_infer=None)`.
  - *When*: `build_chunk_corpus(..., is_train=False)` runs.
  - *Then*: Retains `100%` of chunks (`doc_dropped_counts == [0, ...]`, `doc_coverage_ratios == [1.0, ...]`).

### Seam S4 — Hierarchical Runner Seam (`tests/unit/test_hierarchical.py`, Ticket `T05`)

- **TC24 (`I7` — Runner Contract & Order Preservation)**:
  - *Given*: Mocked `run_fine_tuning` and `predict_texts` returning deterministic chunk scores, plus multi-document `train`/`val`/`holdout` splits.
  - *When*: `make_hierarchical_bert_runner(...)` executes the 6-argument runner callable.
  - *Then*: Passes capped train chunks and uncapped val chunks to `run_fine_tuning`; passes uncapped val and holdout chunks to `predict_texts`; returns exact document-ordered `val_scores`/`holdout_scores` plus all required keys (`token_counts`, `truncated_flags`, `best_epoch`, `best_val_loss`, `best_val_pr_auc`, `peak_cuda_vram_mb`, `best_model_path`, `run_id`, `stopped_early`, `chunking_summary`, `val_aggregator_ablation`).
- **TC25 (`I6`, `NFR06` — Single-Shot Holdout & Val-Only Ablation)**:
  - *Given*: Spy/mock wrappers around `predict_texts`, `evaluate_aggregators_on_val`, and `aggregate_chunk_scores`.
  - *When*: The hierarchical runner executes.
  - *Then*: Holdout chunks are scored by `predict_texts` **exactly once**, aggregated **only** with the pre-registered primary aggregator (`topk`, `k=3`), and `evaluate_aggregators_on_val` receives validation chunks/labels only (never holdout).
- **TC26 (`I2` — Hard Failure on Chunk Truncation)**:
  - *Given*: Mocked `predict_texts` returning `truncated_flags = np.array([False, True, False])` for a validation or holdout chunk batch.
  - *When*: The hierarchical runner executes.
  - *Then*: Raises `RuntimeError` mentioning chunk truncation rather than silently proceeding.

### Seam S5 — Protocol Extensions, CLI, Guards & Isolation (`tests/unit/evaluation/test_protocol.py`, Ticket `T06`)

- **TC27 (`FR08` — `model_key` & Score/Label Persistence)**:
  - *Given*: Synthetic DataFrame and mocked `bert_runner`.
  - *When*: `run_evaluation_protocol(..., model_key="legislabert_hier_topk3")` runs.
  - *Then*: Stores results under `report["models"]["legislabert_hier_topk3"]`, computes `paired_comparisons` against `dummy`, `tfidf_lr`, `random_forest`, passes through `chunking_summary`/`val_aggregator_ablation` when present, and persists `predictions` (`val_labels`, `holdout_labels`, per-model `val_scores` and `holdout_scores`) in `evaluation_report.json`.
- **TC28 (`NFR03`, `I7` — Backward Compatibility of Default Arm)**:
  - *Given*: Existing `FEAT-005` protocol test fixtures.
  - *When*: `run_evaluation_protocol(...)` runs with default `model_key="legislabert"`.
  - *Then*: All existing `FEAT-005` report keys remain intact and all pre-existing unit tests pass unmodified.
- **TC29 (`FR08`, `I7` — `compare_variant_reports` Paired Delta & Label Guard)**:
  - *Given*: Two report dicts with persisted `predictions` (`holdout_labels`, `holdout_scores`) and frozen `tau_star`.
  - *When*: `compare_variant_reports(report_a, report_b, ...)` runs; and when `holdout_labels` mismatch between reports.
  - *Then*: Valid call returns paired bootstrap Δ Macro-F1 `BootstrapCI` and `mcnemar` result; mismatched labels/length raise `ValueError`.
- **TC30 (`FR11`, `I10` — `--register-model` Fail-Fast Guard)**:
  - *Given*: CLI invocations `["--chunking", "structural", "--register-model"]` and `["--chunking", "fixed_window", "--register-model"]`.
  - *When*: `scripts/run_evaluation.py::main` runs with `run_evaluation_protocol` patched as a spy.
  - *Then*: Fails fast (`SystemExit` / `ValueError`) **before** calling `run_evaluation_protocol`, `load_deduplicated_corpus`, or any MLflow Registry client.
- **TC31 (`I6`, `NFR06` — End-to-End Frozen `tau_star`)**:
  - *Given*: End-to-end mocked `run_evaluation_protocol` wired to `make_hierarchical_bert_runner`.
  - *When*: `holdout_scores` are perturbed while `val_scores` stay fixed.
  - *Then*: The chosen `tau_star` is identical (proving threshold tuning depends strictly on aggregated `internal_val` scores and is applied frozen to holdout).
- **TC32 (`FR10` — CLI Argument Parsing & Default Path)**:
  - *Given*: `scripts/run_evaluation.py::parse_args`.
  - *When*: Called with `[]` and with all new chunking flags (`--chunking`, `--aggregation`, `--topk`, `--lse-temperature`, `--chunk-overlap`, `--max-chunks-train`, `--max-chunks-infer`).
  - *Then*: Default `--chunking` is `"head_tail"` (preserving `FEAT-005` path verbatim) and all new flags parse to the expected typed values.
- **TC33 (`NFR08` — Serving-Safe Import Isolation)**:
  - *Given*: Fresh AST scan / subprocess import of `src.chunking` and `src.hierarchical`.
  - *When*: Checked for top-level imports of `torch`, `mlflow`, and `pandas`.
  - *Then*: Zero module-level imports of `torch`, `mlflow`, or `pandas` exist in either module (heavy imports occur lazily inside the runner closure only).
- **TC34 (`NFR03`, `I8` — Parity Non-Regression)**:
  - *Given*: Existing serving and parity test suites (`tests/unit/serving/`, `tests/unit/test_model.py`, `src/legislabert.py`, `scripts/verify_parity.py`).
  - *When*: Verified unchanged via test run and `git diff`.
  - *Then*: Zero modifications to `src/legislabert.py`, `src/serving/*`, `scripts/verify_parity.py`, or `models/slim_teve_veto.pt`; all parity tests pass unchanged.

---

## 3. Red / Green / Optimize Criteria

| Seam | `Red` (Failing First) | `Green` (Minimal Pass) | `Optimize` (Refactor & Hygiene) |
| :--- | :--- | :--- | :--- |
| **S1a (`T01`)** | `TC01`–`TC06` fail (`ImportError` on `src.chunking`) | Regex grammar & lossless units pass `TC01`–`TC06` | Clean compiled regex constants, zero backtracking hotspots |
| **S1b (`T02`)** | `TC07`–`TC13` fail (missing packer/census helpers) | Greedy pack, expansion, fallback & summary pass | Shared token-counting helper, clean dataclasses |
| **S2 (`T03`)** | `TC14`–`TC19` fail (`ImportError` on `src.hierarchical`) | Vectorized `numpy` aggregators & val ablation pass | Max-shifted log-sum-exp, clean `ValueError` guards |
| **S3 (`T04`)** | `TC20`–`TC23` fail (missing corpus/cap helpers) | Split-safe corpus & seeded cap pass | Zero duplicate loops; reuse `chunk_document` |
| **S4 (`T05`)** | `TC24`–`TC26` fail (missing runner factory) | Lazy imports inside closure, hard truncation check | Document-level error-analysis metadata aligned with `I2` |
| **S5 (`T06`)** | `TC27`–`TC34` fail (missing `model_key`/guard/CLI) | Additive protocol changes & CLI guard pass | `ruff check`, `ruff format --check`, coverage `>= 85%` |

---

## 4. Quality Gates (`QG1`–`QG8`)

| Gate | Criterion | Target | Status |
| :---: | :--- | :--- | :---: |
| **QG1** | Offline unit test suite (`pytest tests/unit/`) | `100%` pass (`TC01`–`TC34` + all legacy tests) | Pending |
| **QG2** | Test coverage & static checks (`make check`) | Global `>= 85%`, each new/modified module `>= 85%`, `ruff check` & `ruff format --check` clean | Pending |
| **QG3** | Real-corpus CPU chunk census (`T09`, `scripts/chunk_census.py`) | `0` chunk truncations, fallback rate documented, `max_chunks_train` confirmed before any GPU run | Pending |
| **QG4** | Import isolation & Registry safety | `src/chunking.py` and `src/hierarchical.py` free of top-level `torch`/`mlflow`/`pandas`; `--register-model` rejected for hierarchical arms | Pending |
| **QG5** | `v0.2.0` serving parity non-regression (`ADR-0003`) | `scripts/verify_parity.py` reports `Macro-F1 = 0.733990`, `Δ = 0.0` (untouched files & checkpoint) | Pending |
| **QG6** | Sequential holdout benchmark (`T10`, `D8`) | Same-session Head-Tail + primary (`structural` + `topk3`) + control (`fixed_window` + `topk3`); paired Δ bootstrap CIs reported honestly (no cherry-picking) | Pending |
| **QG7** | GPU memory ceiling (`I9`) | `peak_cuda_vram_mb < 3800 MB` on every GPU run (`batch_size=4`, `grad_accum=4`, `fp16`) | Pending |
| **QG8** | Governance & hygiene audit (`AGENTS.md`, `check_invariants.py`) | English only, repo-relative paths, zero personal names/local OS paths/hardware models, 5/5 SDD docs reconciled | Pending |

---

## 5. Empirical Evidence & Benchmark Results

> *Pending Phase 2 execution — zero fabricated numbers. All cells below are populated exclusively from real tool outputs in Tickets `T08`–`T11`.*

### 5.1. Code Quality & Parity Verification (`T08`)
- `make check` output: *(pending)*
- Per-module coverage (`src/chunking.py`, `src/hierarchical.py`, `src/evaluation/protocol.py`): *(pending)*
- `scripts/verify_parity.py` (`v0.2.0` regression): *(pending)*

### 5.2. CPU Chunk Census (`T09`)
- Corpus & tokenizer: `data/processed/mp_plv_clean.csv` + `.local/tokenizer`
- Per-split `n_docs`, `n_chunks_total`, `chunks_per_doc` (`p50`/`p95`/`max`/`mean`), `fallback_doc_ratio`, `dropped_chunks_total`, `mean_coverage_ratio`: *(pending)*

### 5.3. Sequential GPU Holdout Benchmark (`T10`, `2024–2026`, `n=64`, `10` vetoes)

| Arm | `chunking` | `aggregation` | $\tau^*$ (`internal_val`) | Holdout Macro-F1 `[95% CI]` | PR-AUC | Recall | `peak_cuda_vram_mb` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` *(ref from `FEAT-005`)* | full text | — | `0.58` | `0.8145` `[0.695, 0.921]` | `0.6686` | `0.80` | CPU |
| `LegislaBERT` *(ref rerun)* | `head_tail` | — | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `LegislaBERT` *(primary)* | `structural` | `topk (k=3)` | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |
| `LegislaBERT` *(control)* | `fixed_window` | `topk (k=3)` | *(pending)* | *(pending)* | *(pending)* | *(pending)* | *(pending)* |

### 5.4. Paired Variant Comparisons (`T10`, `compare_variant_reports`)
- `structural + topk3` vs `head_tail` rerun (`Δ Macro-F1`, `95% CI`, McNemar): *(pending)*
- `structural + topk3` vs `fixed_window + topk3` (`Δ Macro-F1`, `95% CI`, McNemar): *(pending)*
- `structural + topk3` vs `TF-IDF + LR` (`Δ Macro-F1`, `95% CI`, McNemar): *(pending)*

### 5.5. Validation-Only Aggregator Ablation (`T10`, `internal_val` only)
- `{max, mean, topk_1, topk_3, topk_5, lse}` (`tau_star`, `val_f1_macro_at_tau`): *(pending)*
