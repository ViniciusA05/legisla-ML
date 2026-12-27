# PLAN — Hierarchical LC 95/1998 Chunking & Chunk-Level Scoring (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Phase** | Post-`FEAT-005` (`ADR-0004`) Long-Context Hypothesis Test |
| **Timebox** | `~1.5 weeks` (CPU TDD first; GPU benchmark strictly after CPU census gate) |
| **Owner** | Tech Lead |
| **Status** | Phase 2 — Verified (`T00`–`T11` complete) |

---

## 1. Work Breakdown Structure (WBS)

```mermaid
flowchart TD
    P1["Phase 1 (5/5, Tests-First): SPEC -> PLAN -> TESTS -> IMPLEMENTATION -> QUICKSTART"] --> G1{{"Hard Gate: Tech Lead approval (D1–D10)"}}

    subgraph "Phase 2: Execution (post-approval, Red -> Green -> Optimize)"
        G1 -->|Approved + Track A merged| T00["T00: Rebase onto origin/develop & generate local tickets (.scratch/)"]
        T00 --> T01["T01 [CPU]: S1a LC 95/1998 inline segmenter (TC01–TC06)"]
        T00 --> T03["T03 [CPU]: S2 Logit-margin aggregators (TC14–TC19)"]
        T01 --> T02["T02 [CPU]: S1b Budgeted packer, fallback & census summary (TC07–TC13)"]
        T02 --> T04["T04 [CPU]: S3 Split-safe ChunkCorpus & training cap (TC20–TC23)"]
        T03 --> T05["T05 [CPU]: S4 Hierarchical runner factory (TC24–TC26)"]
        T04 --> T05
        T04 --> T07["T07 [CPU]: scripts/chunk_census.py CLI (FR09)"]
        T05 --> T06["T06 [CPU]: S5 Protocol extensions, CLI, guards & isolation (TC27–TC34)"]
        T06 --> T08["T08 [CPU]: Pre-GPU gate (make check + verify_parity 0.733990)"]
        T07 --> T08
        T08 --> T09["T09 [CPU]: Mandatory chunk census on real corpus (QG3)"]
        T09 --> T10["T10 [GPU — Human Triggered]: Sequential benchmark (Head-Tail, primary, control; QG6–QG7)"]
        T10 --> T11["T11 [CPU]: Closure (TESTS/PLAN/QUICKSTART/SPEC, ADR-0005?, QG8, PR, vault-sync)"]
    end
```

---

## 2. Ticket-Ready Execution Sequence (`T00`–`T11`)

> **Local Ticket Convention (No GitHub Issues).** After Hard Gate approval and `T00` rebase, `/to-tickets` materializes each step below as an individual Markdown ticket under `.scratch/006-hierarchical-chunking/issues/NN-<slug>.md` (git-ignored once Track A's `.gitignore` update merges). GitHub is used strictly for branches and Pull Requests.

### Summary Table

| Ticket | Scope | Blocked by | TDD Phase | Compute | Exit Criteria |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **T00** | Rebase `feat/006-hierarchical-chunking` onto `origin/develop` (post Track A `ci/quality-gates` merge: `.scratch/` ignore, `Makefile`, `ruff format`, `check_invariants.py`); generate local tickets in `.scratch/006-hierarchical-chunking/issues/` | Hard Gate + Track A merge | Setup | `[CPU / Git]` | Clean rebase; `make check` green on base; 12 local ticket files created |
| **T01** | Seam `S1a` — LC 95/1998 inline structural segmenter (`src/chunking.py`: `StructuralUnit`, `segment_legislative_text`) | `T00` | `Red -> Green -> Optimize` | `[CPU]` | `TC01`–`TC06` pass; `ruff` clean |
| **T02** | Seam `S1b` — Budgeted greedy packer, recursive child expansion, word/char sliding-window fallback, `fixed_window` control mode (`ChunkConfig`, `Chunk`, `chunk_document`, `summarize_chunking`) | `T01` | `Red -> Green -> Optimize` | `[CPU]` | `TC07`–`TC13` pass; `I2`–`I5` verified |
| **T03** | Seam `S2` — Parameter-free logit-margin aggregators (`src/hierarchical.py`: `scores_to_margins`, `aggregate_document_margins`, `aggregate_chunk_scores`, `evaluate_aggregators_on_val`). *Parallelizable with `T01`–`T02`.* | `T00` | `Red -> Green -> Optimize` | `[CPU]` | `TC14`–`TC19` pass; numerical stability verified |
| **T04** | Seam `S3` — Split-safe `ChunkCorpus`, deterministic Head/Tail-preserving training cap, provenance regrouping (`src/chunking.py`: `ChunkCorpus`, `cap_document_chunks`, `build_chunk_corpus`) | `T02` | `Red -> Green -> Optimize` | `[CPU]` | `TC20`–`TC23` pass; `I1`, `I4` verified |
| **T05** | Seam `S4` — Hierarchical runner factory (`src/hierarchical.py`: `HierarchicalConfig`, `make_hierarchical_bert_runner`) plugging into `run_evaluation_protocol`'s `bert_runner` seam, hard-failing on truncated chunks (`I2`), val-only ablation (`I6`) | `T03`, `T04` | `Red -> Green -> Optimize` | `[CPU]` | `TC24`–`TC26` pass |
| **T06** | Seam `S5` — Additive `src/evaluation/protocol.py` extensions (`model_key`, score/label persistence, `compare_variant_reports`), `scripts/run_evaluation.py` CLI flags & `--register-model` fail-fast guard (`FR10`, `FR11`), import-isolation & parity non-regression tests | `T05` | `Red -> Green -> Optimize` | `[CPU]` | `TC27`–`TC34` pass; existing `FEAT-005` tests unmodified and passing |
| **T07** | CPU chunk census CLI (`scripts/chunk_census.py`) wrapping `summarize_chunking` across `train`, `internal_val`, and `holdout`. *Parallelizable with `T05`–`T06`.* | `T04` | Implement + smoke test | `[CPU]` | Runs offline on synthetic/mock CSV and real corpus |
| **T08** | Pre-GPU verification gate: `make check` (`ruff check`, `ruff format --check`, `pytest` >= 85% global & per-module, `check_invariants.py`) + `scripts/verify_parity.py` regression | `T06`, `T07` | Verify | `[CPU]` | `QG1`, `QG2`, `QG4`, `QG5` green (`0.733990`, `Δ = 0.0`) |
| **T09** | Mandatory CPU Chunk Census on `data/processed/mp_plv_clean.csv` + `.local/tokenizer` before any GPU run | `T08` | Audit | `[CPU]` | `QG3`: zero truncations, confirmed `max_chunks_train=16` (or amended), fallback rate & epoch time estimate recorded |
| **T10** | Sequential GPU Benchmark (single GPU process at a time): (a) head-tail reference rerun (`R4`), (b) primary arm `structural` + `topk(k=3)`, (c) control arm `fixed_window` + `topk(k=3)`, plus `compare_variant_reports` | `T09` | Experiment | `[GPU — Human Triggered]` | `QG6`, `QG7`: `peak_cuda_vram_mb < 3800` on all runs; single-shot holdout; val-only ablation saved |
| **T11** | Evidence closure in `TESTS.md`, `PLAN.md`, `QUICKSTART.md`, `SPEC.md`; optional `ADR-0005` if policy changes; final `make check` + hygiene audit (`QG8`); PR to `develop`; post-merge `vault-sync` | `T10` | Closure | `[CPU]` | `QG8` green; all 5 docs reconciled; PR opened |

### Detailed Step Notes

- **Parallelism Frontier:** Right after `T00`, `T01` (`src/chunking.py`) and `T03` (`src/hierarchical.py`) have zero file overlap and can execute concurrently in separate subagents. After `T04`, `T07` (`scripts/chunk_census.py`) can run concurrently with `T05`–`T06`.
- **Single-GPU Constraint:** `T10` runs `(a)`, `(b)`, and `(c)` **strictly sequentially** — never in parallel — inside a worktree-local `MLFLOW_TRACKING_URI`, keeping `scripts/verify_parity.py` and `@champion` untouched.
- **Stop Conditions (Phase 2):** Halt and report to the Tech Lead if (1) any test fails after 2 fix attempts, (2) any `SPEC.md` contract must change, (3) before invoking any GPU run (`T10`), or (4) before any `git commit`.

---

## 3. Execution Budget & Risk Register

### 3.1. Resource & Time Budget

| Phase | Environment | Estimated Effort | Ceiling / Constraint |
| :--- | :--- | :--- | :--- |
| `T00`–`T08` (TDD + Pre-GPU Gate) | CPU, offline mocks | `~2–3` focused sessions | Zero network, zero GPU, coverage `>= 85%` |
| `T09` (Chunk Census) | CPU, local corpus + `.local/tokenizer` | `< 1 min` | Must confirm cap & `0` truncations before `T10` |
| `T10` (3 Sequential GPU Runs) | Local CUDA GPU | Depends on `K_mean` measured in `T09` | `peak_cuda_vram_mb < 3800 MB`, `batch_size=4`, `grad_accum=4`, `fp16` |
| `T11` (Closure & PR) | CPU / Git | `< 1` session | `make check` green; human reviews PR |

### 3.2. Risk Register & Contingencies (`R1`–`R6`)

| ID | Risk | Likelihood / Impact | Trigger | Contingency |
| :--- | :--- | :---: | :--- | :--- |
| **R1** | Inherited chunk labels are noisy; chunk probabilities separate poorly | High / High | Low `val_pr_auc` or flat chunk margins in `T10` | Rely on `topk` aggregation; report chunk-score distribution honestly; apply pre-declared `D8` negative outcome ("no evidence of improvement") — do not tune on holdout |
| **R2** | PDF noise (Câmara headers, `Relator`/`Parecer`, `ANEXO`) and quoted `"Art. 5º ..."` break regex grammar | Medium / Medium | `fallback_doc_ratio` unexpectedly high in `T09` | Lossless sliding-window fallback (`TC04`–`TC06`, `TC10`) absorbs failures without crashing; document fallback rate honestly in `TESTS.md` |
| **R3** | Epoch wall-clock scales with mean chunk count $K$ | High / Medium | `T09` census shows excessive `N_train_chunks` | Adjust `max_chunks_train` (e.g., `16 -> 12`) **before** `T10`, with Tech Lead approval and documented in `SPEC.md`/`TESTS.md` |
| **R4** | `n=64`, `10` positives: wide CIs; GPU non-determinism shifts head-tail rerun vs `FEAT-005` | High / Medium | Head-tail rerun differs from `0.7414` | Rerun head-tail in the same `T10` session; compare via `compare_variant_reports` on persisted scores and report both `FEAT-005` and rerun numbers |
| **R5** | Multiple arms / aggregators invite forking paths | Medium / High | Temptation to pick best aggregator on holdout | Hard-locked by `I6`: primary arm (`structural` + `topk`, `k=3`) and control (`fixed_window` + `topk`, `k=3`) scored once on holdout; ablation strictly on `internal_val` |
| **R6** | `.scratch/` is not yet git-ignored on current branch base | Certain / Low | Running `/to-tickets` before `T00` | `T00` rebases onto `origin/develop` after Track A (`ci/quality-gates`) merges `.gitignore` entry before any ticket file is written |

---

## 4. Phase 2 Milestone Checklist

- [x] `T00` — Rebase onto `origin/develop` (post Track A merge) & create local tickets in `.scratch/006-hierarchical-chunking/issues/`
- [x] `T01` — `S1a`: LC 95/1998 inline structural segmenter (`TC01`–`TC06`)
- [x] `T02` — `S1b`: Budgeted packer, fallback & `fixed_window` (`TC07`–`TC13`)
- [x] `T03` — `S2`: Parameter-free logit-margin aggregators (`TC14`–`TC19`)
- [x] `T04` — `S3`: Split-safe `ChunkCorpus` & training cap (`TC20`–`TC23`)
- [x] `T05` — `S4`: Hierarchical runner factory (`TC24`–`TC26`)
- [x] `T06` — `S5`: Protocol extensions, CLI, `--register-model` guard & isolation (`TC27`–`TC34`)
- [x] `T07` — `scripts/chunk_census.py` CLI (`FR09`)
- [x] `T08` — Pre-GPU gate (`make check` + `verify_parity.py` regression)
- [x] `T09` — Mandatory CPU chunk census on real corpus (`QG3`)
- [x] `T10` — Sequential GPU benchmark (`Head-Tail`, primary, control; `QG6`–`QG7`)
- [x] `T11` — Closure, evidence update, `QG8` audit, PR to `develop`, `vault-sync` *(docs/ADR/checks complete; PR & post-merge `vault-sync` ready for human execution)*
