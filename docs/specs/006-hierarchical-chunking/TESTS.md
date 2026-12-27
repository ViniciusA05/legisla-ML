# TESTS — Prescriptive TDD Specification & Quality Gates (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Status** | Phase 2 — Verified (`QG1`–`QG8` passed; [ADR-0005](../../adr/0005-keep-head-tail-champion-and-adaptive-compute.md)) |
| **TDD Workflow** | `Red -> Green -> Optimize` |
| **Test Stack** | `pytest`, `pytest-cov`, `unittest.mock`, `numpy`, `scikit-learn`, `DeterministicMockTokenizer` (zero network, zero GPU) |

---

## 1. Public Seams & Invariant Traceability

| Seam | Public Interface Under Test | Target Test File | Invariant(s) | Requirement(s) |
| :--- | :--- | :--- | :--- | :--- |
| **S1a: LC 95/1998 Structural Segmenter** | `StructuralUnit`, `segment_legislative_text` | `tests/unit/test_chunking.py` | `I3` | `FR01`, `NFR01`, `NFR05` |
| **S1b: Budgeted Packer & Census Summary** | `ChunkConfig`, `Chunk`, `chunk_document`, `summarize_chunking` | `tests/unit/test_chunking.py` | `I2`, `I3`, `I4`, `I5` | `FR02`, `FR03`, `FR09`, `NFR01`, `NFR05` |
| **S2: Logit-Margin Aggregators** | `scores_to_margins`, `aggregate_document_margins`, `aggregate_chunk_scores`, `evaluate_aggregators_on_val` | `tests/unit/test_hierarchical.py` | `I5` | `FR06`, `FR07`, `NFR01`, `NFR06` |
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
- **TC02 (`ementa` and Trailer Detection)**:
  - *Given*: Text starting with an ementa/epigraph before `Art. 1º` and ending with a closing block (`Sala das Sessões ...` or `ANEXO ...`) after the last operative article.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Leading text is emitted as a level-`0` `ementa` unit and closing block as a level-`0` `trailer` unit.
- **TC03 (Case-Sensitive Strict Grammar)**:
  - *Given*: A statutory clause containing lowercase cross-references such as `"conforme o disposto no art. 5º e no art. 12"` inside `Art. 2º`.
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Lowercase `art. 5º` and `art. 12` do **not** trigger spurious `artigo` splits; all prose remains inside `Art. 2º`.
- **TC04 (`R2` — PDF Noise & Quoted Amendments)**:
  - *Given*: Text containing typical `PLV/RDF` PDF artifacts (Câmara page headers, `Relator`/`Parecer` blocks) and quoted amendment text (`passa a vigorar com a seguinte redação: "Art. 5º ..."`).
  - *When*: `segment_legislative_text(text)` runs.
  - *Then*: Returns a valid ordered list of units without raising exceptions or dropping any character span.
- **TC05 (`I3` — Lossless Segmentation)**:
  - *Given*: Multi-article, multi-level whitespace-collapsed legislative text (including `ementa` and `trailer`).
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
- **TC13 (`FR09` — Census Summary Statistics & Offline CLI Smoke Test)**:
  - *Given*: A `ChunkCorpus` built from multiple documents of varying lengths (including at least one capped document and one fallback document); plus an offline CLI invocation of `scripts/chunk_census.py::main` with synthetic CSVs and mocked tokenizer (`test_chunk_census_cli_offline_smoke`).
  - *When*: `summarize_chunking(corpus)` and `scripts/chunk_census.py::main` run.
  - *Then*: Returns a JSON-serializable dict containing `n_docs`, `n_chunks_total`, `chunks_per_doc` (`min`, `p50`, `p95`, `max`, `mean`), `tokens_per_chunk_max`, `fallback_doc_ratio`, `dropped_chunks_total`, and `mean_coverage_ratio`; CLI exits `0` with `splits` keys `{"train", "internal_val", "holdout"}` and `tokens_per_chunk_max <= 510`.

*(Regression coverage also includes `test_two_pointers_sliding_window_linear_encode_calls` and `test_sliding_window_no_duplicate_shrinking_suffix_before_long_word` for the `window_overlap` progress cap.)*

### Seam S2 — Parameter-Free Logit-Margin Aggregators (`tests/unit/test_hierarchical.py`, Ticket `T03`)

- **TC14 (Score-to-Margin Clipping & Round-Trip)**:
  - *Given*: `scores = np.array([0.0, 1e-9, 0.2, 0.5, 0.85, 1.0 - 1e-9, 1.0])` (`score_positive`, `ADR-0002`).
  - *When*: `scores_to_margins(scores, eps=1e-6)` runs.
  - *Then*: Output contains finite floats only (zero `±inf`/`NaN`), clipped within `[logit(1e-6), logit(1 - 1e-6)]`, and `sigmoid(scores_to_margins(s))` recovers interior scores within `abs=1e-6`.
- **TC15 (Exact Closed-Form Verification)**:
  - *Given*: Hand-crafted margin vector `m = np.array([-2.0, 0.0, 1.0, 3.0, 5.0])`.
  - *When*: `aggregate_document_margins` is called with `max`, `mean`, `topk(k=3)`, `topk(k=10)` (clamped to `min(k, K)`), and `lse` (`tau=1.0`, `tau=0.01`, `tau=100.0`).
  - *Then*: Matches exact analytical values (`max=5.0`, `mean=1.4`, `topk(3)=3.0`, `topk(10)=mean=1.4`, `lse(0.01) ≈ max`, `lse(100.0) ≈ mean`).
- **TC16 (`I5` — Algebraic Aggregation Invariants)**:
  - *Given*: Arbitrary margin vectors including permutations, element-wise increments, and `K=1`.
  - *When*: All four aggregators (`max`, `mean`, `topk`, `lse`) run.
  - *Then*: Output is strictly permutation-invariant, monotone non-decreasing in each margin, satisfies `mean <= topk <= max` and `mean <= lse <= max`, and for `K=1` satisfies `sigmoid(S_doc) == p_1` (`abs=1e-6`).
- **TC17 (Document Regrouping & Input Validation)**:
  - *Given*: Interleaved or ordered `chunk_scores` with `doc_index` covering `0..n_docs-1`, plus invalid inputs (empty document slot, mismatched array lengths, unknown `method`, `topk <= 0`, `lse_temperature <= 0`).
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
  - *Given*: Spy/mock wrappers around `predict_texts`, `src.hierarchical.evaluate_aggregators_on_val`, and `src.hierarchical.aggregate_chunk_scores`.
  - *When*: The hierarchical runner executes.
  - *Then*: Holdout chunks are scored by `predict_texts` **exactly once**, aggregated **only** once with the pre-registered primary aggregator (`topk`, `k=3`), and `evaluate_aggregators_on_val` is called once with validation chunk scores/labels only (never holdout).
- **TC26 (`I2` — Hard Failure on Chunk Truncation)**:
  - *Given*: Mocked `predict_texts` returning `truncated_flags = np.array([False, True, False])` parametrized for **both** validation and holdout chunk batches.
  - *When*: The hierarchical runner executes.
  - *Then*: Raises `RuntimeError` mentioning the offending split (`validation` / `holdout`) rather than silently proceeding.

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
- **TC30 (`FR11`, `I10` — `--register-model` Fail-Fast Guard, CLI & Programmatic)**:
  - *Given*: CLI invocations `["--chunking", "structural", "--register-model"]` and `["--chunking", "fixed_window", "--register-model"]`, plus programmatic call `run_evaluation_protocol(..., model_key="legislabert_hier_topk3", register_model=True)`.
  - *When*: `scripts/run_evaluation.py::main` runs with `run_evaluation_protocol` patched as a spy, and `run_evaluation_protocol` runs with a spy `bert_runner`.
  - *Then*: Both fail fast (`ValueError`) **before** calling `load_deduplicated_corpus`, `bert_runner`, or any MLflow Registry client.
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
| **QG1** | Offline unit test suite (`pytest tests/unit/`) | `100%` pass (`TC01`–`TC34` + all legacy tests) | **Passed** (`159 passed`) |
| **QG2** | Test coverage & static checks (`make check`) | Global `>= 85%`, each new/modified module `>= 85%`, `ruff check` & `ruff format --check` clean | **Passed** (`93.40%`) |
| **QG3** | Real-corpus CPU chunk census (`T09`, `scripts/chunk_census.py`) | `0` chunk truncations, fallback rate documented, `max_chunks_train` confirmed before any GPU run | **Passed** (`0` truncations) |
| **QG4** | Import isolation & Registry safety | `src/chunking.py` and `src/hierarchical.py` free of top-level `torch`/`mlflow`/`pandas`; `--register-model` rejected for hierarchical arms | **Passed** (`TC30`, `TC33`) |
| **QG5** | `v0.2.0` serving parity non-regression (`ADR-0003`) | `scripts/verify_parity.py` reports `Macro-F1 = 0.733990`, `Δ = 0.0` (untouched files & checkpoint) | **Passed** (`Δ = 0.0`) |
| **QG6** | Sequential holdout benchmark (`T10`, `D8`) | Same-session Head-Tail + primary (`structural` + `topk3`) + control (`fixed_window` + `topk3`); paired Δ bootstrap CIs reported honestly (no cherry-picking) | **Passed** (honest `D8` verdict) |
| **QG7** | GPU memory ceiling (`I9`) | `peak_cuda_vram_mb < 3800 MB` on every GPU run (`batch_size=4`, `grad_accum=4`, `fp16`) | **Passed** (`max 2757.08 MB`) |
| **QG8** | Governance & hygiene audit (`AGENTS.md`, `check_invariants.py`) | English only, repo-relative paths, zero personal names/local OS paths/hardware models, 5/5 SDD docs reconciled | **Passed** |

---

## 5. Empirical Evidence & Benchmark Results

> *All Phase 2 verification gates (`T08`–`T11`, `QG1`–`QG8`) are populated from verified tool outputs (`reports/feat-006/`). Decisions codified in [ADR-0005](../../adr/0005-keep-head-tail-champion-and-adaptive-compute.md).*

### 5.1. Code Quality & Parity Verification (`T08`)
- `make check`: **PASS**
  - `ruff check --config pyproject.toml src/ tests/ scripts/`: `All checks passed!`
  - `ruff format --check --config pyproject.toml src/ tests/ scripts/`: `59 files already formatted`
  - `pytest tests/unit/ --cov=src --cov-fail-under=85 --cov-report=term-missing`: **`159 passed, 18 warnings in 27.69s`**, global coverage **`93.40%`**
  - `scripts/check_invariants.py`: `OK: 233 files scanned, all SDD specs complete (no .local/invariants-deny.txt; name deny-list skipped)`
- Per-module coverage (`FEAT-006` touched modules): `src/chunking.py` **`93%`** (`310` stmts, `23` miss), `src/hierarchical.py` **`94%`** (`106` stmts, `6` miss), `src/evaluation/protocol.py` **`100%`** (`148` stmts, `0` miss)
- `scripts/verify_parity.py` (`v0.2.0` regression, `models/slim_teve_veto.pt` + `.local/tokenizer`): **`passed = true`**, `val_samples = 36`, `f1_macro = 0.733990`, `abs_diff_checkpoint = 0.0`, `abs_diff_expected = 9.85e-06`, `tolerance = 0.002`, `elapsed_s = 46.127s`

### 5.2. CPU Chunk Census (`T09`)
- Corpus & tokenizer: `data/processed/mp_plv_clean.csv` + `data/processed/mp_plv_features.csv` + `.local/tokenizer` (`content_budget=510`, `chunk_overlap=64`, `max_chunks_train=16`, `max_chunks_infer=null`).
- Empirical artifacts: `reports/feat-006/chunk_census_structural.json` and `reports/feat-006/chunk_census_fixed_window.json`.

**`structural` (primary arm):**

| Split | `n_docs` | `n_chunks_total` | `p50` | `p95` | `max` | `mean` | `tokens_per_chunk_max` | `fallback_doc_ratio` | `dropped_chunks_total` | `mean_coverage_ratio` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `267` | `2203` | `7.0` | `16.0` | `16` | `8.25` | `510` | `17.6%` | `1548` (`64` docs) | `88.5%` |
| `internal_val` | `79` | `1093` | `6.0` | `46.9` | `86` | `13.84` | `510` | `21.5%` | `0` | `100.0%` |
| `holdout` | `64` | `719` | `5.0` | `35.8` | `98` | `11.23` | `510` | `45.3%` | `0` | `100.0%` |

**`fixed_window` (control arm):**

| Split | `n_docs` | `n_chunks_total` | `p50` | `p95` | `max` | `mean` | `tokens_per_chunk_max` | `fallback_doc_ratio` | `dropped_chunks_total` | `mean_coverage_ratio` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `train` | `267` | `2106` | `6.0` | `16.0` | `16` | `7.89` | `510` | `100.0%` | `1381` (`58` docs) | `89.3%` |
| `internal_val` | `79` | `976` | `5.0` | `39.1` | `79` | `12.35` | `510` | `100.0%` | `0` | `100.0%` |
| `holdout` | `64` | `646` | `5.0` | `32.7` | `86` | `10.09` | `510` | `100.0%` | `0` | `100.0%` |

- **Zero-truncation verification (`I2`, `FR03`):** `head_tail_encode(tokenizer, chunk.text, max_length=512).truncated == False` verified across all `4015` `structural` chunks (`0` truncated) and all `3728` `fixed_window` chunks (`0` truncated).
- **Holdout fallback diagnostic (`structural`):** Only `144/719` (`20.0%`) holdout chunks used fallback; of the `29/64` (`45.3%`) docs flagging `fallback_doc_ratio`, `26` were triggered by oversize `trailer` blocks (`Sala das Sessões`/`ANEXO`), `2` by `ementa`, `1` by `paragrafo`, and `1` by `inciso` (operative article bodies segmented cleanly).
- **`max_chunks_train=16` assessment (`R3`, `D5`):** Train expansion ratio is `8.25x` (`structural`, `2203` vs `3751` uncapped) and `7.89x` (`fixed_window`, `2106` vs `3487` uncapped), retaining `88.5%`–`89.3%` mean document coverage while saving `~40%` of train chunks per epoch. Note that relative to `FEAT-005` (`24m05s` total for 5 epochs at `1` chunk/doc), uncapped val/holdout inference adds `1093`/`719` forward passes (`no_grad`) and each training epoch processes `~8x` more micro-batches; confirm wall-clock tolerance or consider lowering `max_chunks_train` (`16 -> 12`) before running `T10` if desired.

### 5.3. Sequential GPU Holdout Benchmark (`T10`, `2024–2026`, `n=64`, `10` vetoes)

Executed sequentially in a single cloud CUDA GPU session (`batch_size=4`, `grad_accum=4`, `fp16`, `max_chunks_train=16`, `epochs=5`, `patience=2`, `selection_metric=val_loss`, `seed=42`, `B=2000`, worktree-local `reports/feat-006/mlflow.db`, no `--register-model`). The prior local `head_tail` reference rerun (`R4`) is also listed for transparency.

| Arm | `chunking` | `aggregation` | `best_ep` | $\tau^*$ (`internal_val`) | Holdout Macro-F1 `[95% CI]` | PR-AUC `[95% CI]` | Recall | Precision | `peak_cuda_vram_mb` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `TF-IDF + LR` *(ref from `FEAT-005`)* | full text | — | — | `0.58` | `0.8145` `[0.695, 0.921]` | `0.6686` `[0.479, 0.949]` | `0.80` | `0.615` | CPU |
| `LegislaBERT` *(local `head_tail` ref, `R4`)* | `head_tail` | — | `3` | `0.61` | `0.7414` `[0.585, 0.898]` | `0.6229` | `0.50` | `0.625` | `2758.12 MB` |
| `LegislaBERT` *(same-session `head_tail` ref)* | `head_tail` | — | `2` | `0.54` | `0.8061` `[0.643, 0.935]` | `0.6480` `[0.462, 0.956]` | `0.60` | `0.750` | `2754.58 MB` |
| `LegislaBERT` *(primary)* | `structural` | `topk (k=3)` | `1` | `0.60` | `0.7003` `[0.550, 0.857]` | **`0.8850`** `[0.732, 1.000]` | `0.30` | **`1.000`** | `2757.08 MB` |
| `LegislaBERT` *(control)* | `fixed_window` | `topk (k=3)` | `1` | `0.81` | `0.7857` `[0.615, 0.935]` | `0.8042` `[0.605, 0.983]` | `0.50` | `0.833` | `2756.95 MB` |

- **MLflow run IDs (`reports/feat-006/mlflow.db`):** `head_tail` `8f0a1c61ff054555923e2680ae4ec549` (`val_loss=0.5843`, `stopped_early=true`); `structural_topk3` `8e9c6f5db1964add8c673377adb7c81f` (`val_loss=0.6885`, `stopped_early=true`); `fixed_window_topk3` `94a6dd355b754e7caa9fe4ec504d7be0` (`val_loss=0.7470`, `stopped_early=true`).
- **Confusion counts (`n=64`, `10` positives):** `head_tail` `6 TP / 2 FP / 4 FN / 52 TN` (`acc=0.906`); `structural + topk3` `3 TP / 0 FP / 7 FN / 54 TN` (`acc=0.891`); `fixed_window + topk3` `5 TP / 1 FP / 5 FN / 53 TN` (`acc=0.906`).
- **Cross-environment variance (`R4`):** Re-running `head_tail` in the same session shifted `best_epoch` (`3 -> 2`), `tau_star` (`0.61 -> 0.54`), and Macro-F1 (`0.7414 -> 0.8061`), confirming the value of same-session paired comparisons.
- **Honest `D8` verdict (pre-registered primary metric):** **No statistical evidence of Macro-F1 improvement at frozen $\tau^*$** (`ci_low < 0` on all primary comparisons below).
- **Descriptive diagnostic (threshold-free ranking vs. threshold transfer):** Both chunked arms early-stopped at epoch `1` under noisy inherited chunk labels (`R1`, `D9`), yet achieved markedly higher holdout `PR-AUC` (`structural 0.8850 [0.732, 1.000]` and `fixed_window 0.8042 [0.605, 0.983]` vs. `TF-IDF + LR 0.6686 [0.479, 0.949]` and `head_tail 0.6480 [0.462, 0.956]`). With `structural + topk3` reaching `1.000` precision (`0 FP`, `7 FN`), the Macro-F1 drop reflects an overly conservative frozen $\tau^*$ transferred from `internal_val` (`25.3%` prevalence) to `holdout` (`15.6%` prevalence). No holdout threshold re-tuning was performed (`I6`).

### 5.4. Paired Variant Comparisons (`T10`, `compare_variant_reports`, `B=2000`, `seed=42`)

| Comparison (`A` vs `B`) | $\Delta$ Macro-F1 `[95% CI]` | McNemar exact `p` (`n01 / n10`) | `D8` Reading |
| :--- | :---: | :---: | :--- |
| `structural + topk3` vs `head_tail` *(same-session)* | `-0.1057` `[-0.2930, +0.0482]` | `1.0000` (`2 / 3`) | No evidence of improvement |
| `structural + topk3` vs `fixed_window + topk3` | `-0.0854` `[-0.2588, +0.0337]` | `1.0000` (`1 / 2`) | No evidence of improvement |
| `fixed_window + topk3` vs `head_tail` *(same-session)* | `-0.0203` `[-0.2281, +0.1877]` | `1.0000` (`3 / 3`) | Statistical parity |
| `structural + topk3` vs `TF-IDF + LR` | `-0.1142` `[-0.3290, +0.0567]` | `1.0000` (`5 / 5`) | No evidence of improvement |
| `structural + topk3` vs `Random Forest` | `-0.0034` `[-0.1890, +0.1276]` | `0.4531` (`5 / 2`) | Statistical parity |
| `structural + topk3` vs `Dummy` | `+0.2427` `[+0.0924, +0.3995]` | `0.2500` (`3 / 0`) | Strictly beats `Dummy` |

*(Secondary reference: `fixed_window + topk3` vs `TF-IDF + LR`: `Δ = -0.0288 [-0.2070, +0.1036]`, `p = 1.0000`; vs `Random Forest`: `Δ = +0.0820 [-0.0710, +0.2211]`, `p = 0.2188`; vs `Dummy`: `Δ = +0.3281 [+0.1571, +0.4777]`, `p = 0.2188`.)*

### 5.5. Validation-Only Aggregator Ablation (`T10`, `internal_val` only)

| Aggregator | `structural` $\tau^*$ | `structural` `val_f1_macro` | `fixed_window` $\tau^*$ | `fixed_window` `val_f1_macro` |
| :--- | :---: | :---: | :---: | :---: |
| `max` | `0.61` | `0.7482` | `0.83` | `0.7751` |
| `mean` | `0.44` | `0.6235` | `0.74` | `0.6589` |
| `topk_1` | `0.61` | `0.7482` | `0.83` | `0.7751` |
| `topk_3` *(primary)* | `0.60` | `0.7751` | `0.81` | `0.7751` |
| `topk_5` | `0.59` | **`0.7893`** | `0.80` | `0.7751` |
| `lse` (`tau=1.0`) | `0.45` | `0.6569` | `0.74` | `0.7122` |

*Pattern:* sparse-evidence aggregators (`topk`, `max`) consistently outperform diluting aggregators (`mean`, `lse`) on `internal_val`, matching the hypothesis that veto signals concentrate in a small subset of chunks.
