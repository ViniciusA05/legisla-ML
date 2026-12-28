# LegislaML

Predictive quality modeling, pre-sanction veto risk evaluation, LC 95/1998 hierarchical chunking, and offline containerized inference for Brazilian federal legislation.

The canonical **pre-sanction corpus** (`FEAT-005`) covers **410 converted Provisional Measures** (`MP -> PLV/RDF`, `2015–2026`, `155` presidential vetoes, `0` duplicates, `0` API errors), replacing the legacy enacted-statute dataset (`180` unique `LEI`/`LCP` statutes from `2020–2026`) after auditing post-sanction target leakage (`M-09`).

---

## Architecture Overview

```text
legisla-ML/
├── .github/workflows/ci.yml   # 4 parallel jobs: lint-and-format, invariants, unit-tests, docker-build
├── Makefile                   # Single entry point (`make check`) mirroring CI quality gates
├── docs/
│   ├── adr/                   # Architecture Decision Records (0001–0005)
│   ├── agents/                # SDD, ML engineering, domain, and Git/PR playbooks
│   └── specs/                 # 5-artifact SDD specs (001–003, 005–006)
├── data/processed/
│   ├── mp_plv_clean.csv       # Canonical pre-sanction MP -> PLV/RDF corpus (410 rows)
│   ├── mp_plv_features.csv    # Target labels & metadata (`teve_veto`, `signature_date`)
│   ├── DATASET_CARD.md        # Dataset provenance, splits, and SHA-256 notes
│   └── SHA256SUMS.txt         # Integrity checksums for processed artifacts
├── scripts/
│   ├── check_invariants.py    # Offline local-path / deny-list / 5-artifact SDD checker
│   ├── chunk_census.py        # CPU-only LC 95/1998 vs. fixed-window chunking census
│   ├── run_evaluation.py      # Unbiased temporal holdout protocol & comparison CLI
│   ├── fetch_tokenizer.py     # Bakes BERTimbau tokenizer + config for offline serving
│   ├── smoke_container.sh     # Verifies /healthz=200, /readyz=503 (no ckpt), non-root uid
│   ├── bench_serving.py       # Latency benchmark against a running inference service
│   └── verify_parity.py       # Serving Parity validation (`ADR-0003` / `QG6`)
├── src/
│   ├── mp_ingestion.py        # Cascading MP -> PLV/RDF collector & dual-key veto matcher
│   ├── pdf_extraction.py      # PyMuPDF selectable-text extractor & post-sanction marker guard
│   ├── splits.py              # Deduplicated loader, chronological holdout & duplicate audits
│   ├── chunking.py            # Pure-stdlib LC 95/1998 inline segmenter & budgeted packer
│   ├── hierarchical.py        # Lazy-imported logit-margin aggregators (`max/mean/topk/lse`)
│   ├── evaluation/            # Baselines, bootstrap CIs, McNemar, error analysis, MLflow registry
│   ├── legislabert.py         # Shared pure head_tail_encode, Dataset, and LegislaBERTClassifier
│   ├── train_legislabl_bert.py# BERTimbau fine-tuning loop (fp16, grad accum, MLflow)
│   └── serving/               # FastAPI offline CPU microservice + slim checkpoint export CLI
├── tests/                     # Network-free, GPU-free unit tests (159 passed, 93.40% cov)
├── AGENTS.md                  # Repository governance invariants
├── GLOSSARY.md                # Canonical legislative & ML serving terminology
├── Dockerfile                 # Multi-stage CPU-only runtime image (non-root, HF_HUB_OFFLINE=1)
└── pyproject.toml             # Canonical uv project & dependency groups (default, serving, dev)
```

---

## Empirical Benchmarks & Data Integrity Audits (`teve_veto`)

Two data integrity audits reshaped the modeling protocol:
1. **v1 Duplicate-ID Leakage**: Federal Senate `LEI`/`LCP` queries returned `360` rows representing only `180` unique statutes (`RF` dropped from leaked Macro-F1 `0.9113` to `0.6000` after deduplication).
2. **`M-09` Post-Sanction Target Leakage (`ADR-0004`)**: `39/40` veto-positive enacted statutes in the legacy dataset contained literal `(VETADO)` stamps. `FEAT-005` replaced that dataset with **pre-sanction `PLV`/`RDF` texts** (`410` unique MPs, `0` `(VETADO)` markers among veto positives) and a strictly chronological **Temporal Holdout** partitioned by `signature_date` (`train 2015–2021: n=267 / 46.8%`, `internal_val 2022–2023: n=79 / 25.3%`, `holdout 2024–2026: n=64 / 15.6%`).

### Table 1 — Pre-Sanction Temporal Holdout (`FEAT-005`, `n=64`, `10` vetoes, `B=2,000` stratified bootstrap)

| Model | $\tau^*$ (`val`) | Macro-F1 `[95% CI]` | PR-AUC `[95% CI]` | Recall (`veto=1`) | Bal. Acc. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dummy` | `0.50` | `0.4576` `[0.458, 0.458]` | `0.1563` `[0.156, 0.156]` | `0.00` | `0.5000` |
| **`TF-IDF + LR`** | `0.58` | **`0.8145`** `[0.695, 0.921]` | `0.6686` `[0.479, 0.949]` | **`0.80`** | **`0.8537`** |
| `Random Forest` | `0.60` | `0.7085` `[0.561, 0.845]` | `0.5785` `[0.391, 0.849]` | `0.60` | `0.7352` |
| `LegislaBERT Head-Tail` (Ep 3, `@champion`) | `0.61` | `0.7414` `[0.585, 0.898]` | `0.6229` `[0.435, 0.905]` | `0.50` | `0.7222` |

- **Error analysis finding**: **`100%` of holdout vetoes (`10/10`) and errors (`8/8`)** occurred in Provisional Measures longer than `2,048` tokens (`57/64` documents truncated by the 512-token `Head-Tail` window).

### Table 2 — Hierarchical LC 95/1998 Chunking Benchmark (`FEAT-006`, same-session cloud GPU, `0/4,015` truncations, max VRAM `2,757 MB`)

| Variant | Best Ep | $\tau^*$ (`val`) | Macro-F1 `[95% CI]` | PR-AUC `[95% CI]` | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `head_tail` (same-session ref) | `2` | `0.54` | **`0.8061`** `[0.643, 0.935]` | `0.6480` `[0.462, 0.956]` | **`0.60`** | `0.750` |
| `structural + topk(k=3)` | `1` | `0.60` | `0.7003` `[0.550, 0.857]` | **`0.8850`** `[0.732, 1.000]` | `0.30` | **`1.000`** |
| `fixed_window + topk(k=3)` | `1` | `0.81` | `0.7857` `[0.615, 0.935]` | `0.8042` `[0.605, 0.983]` | `0.50` | `0.833` |

- **Champion Retention (`ADR-0005`)**: Under the pre-registered criterion (`D8`), there was no statistical evidence of frozen-$\tau^*$ Macro-F1 improvement (`95%` paired bootstrap CIs crossed zero; McNemar `p=1.0`). Therefore, **`Head-Tail` remains `@champion` for serving**, while `src/chunking.py` and the **`+23.7 pp` PR-AUC ranking signal** carry forward to device-level supervision in `v3` (avoiding the Epoch-1 early stopping caused by inherited document-level labels and prior shift from `25.3%` to `15.6%`).

---

## Key Architecture & MLOps Decisions

- **Mounted Slim Checkpoint (`ADR-0001`)**: `src.serving.export` strips `optimizer_state_dict`, sanitizes NumPy scalars, hashes the source checkpoint, and writes a ~416 MiB artifact loaded offline with `weights_only=True` and `strict=True`.
- **Uncalibrated `score_positive` (`ADR-0002`)**: Models train under inverse-frequency weighted `CrossEntropyLoss` ($w_c = \frac{N}{C \cdot N_c}$), so the API exposes `score_positive` as a balanced-prior ranking score — never a calibrated real-world probability.
- **Serving Parity Gate (`ADR-0003`)**: Zero train-serve skew via shared `head_tail_encode` in `src/legislabert.py`, verified within `±0.002` Macro-F1 via `scripts/verify_parity.py`.
- **Pre-Sanction Gates & 3-Layer Registry (`ADR-0004`)**: Local MLflow Model Registry (`@candidate` -> `@champion`) enforces serving parity, sanity over `Dummy`, and statistical non-inferiority on the Temporal Holdout.
- **Adaptive Compute Profiles (`ADR-0005`)**: Separates `<= 4 GB` local CUDA smoke/parity profiles (`B=4, A=4, workers=0`) from `>= 12 GB` cloud GPU profiles (`B=8..16, A=2..1`, preserving $B_{\text{eff}}=16$, pre-tokenization, dynamic batch padding).

---

## Quickstart

### 1. Environment Setup (`uv`)

```bash
uv venv .venv
uv pip install --python .venv/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  -r pyproject.toml --group dev --group serving
```

### 2. Quality Gates (`make check`)

```bash
make check
```

Runs `ruff check`, `ruff format --check`, offline CPU unit tests (`>= 85%` coverage gate), and `scripts/check_invariants.py` (local-path scan + 5-artifact SDD spec completeness).

### 3. Pre-Sanction Evaluation & Chunk Census

```bash
PYTHONPATH=. .venv/bin/python scripts/chunk_census.py
PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py --help
```

### 4. Export Slim Checkpoint & Serve (`@champion`)

Serve the canonical pre-sanction `@champion` slim checkpoint (`reports/feat-005/slim_teve_veto.pt`) mounted read-only into the offline CPU container (or re-export from a full checkpoint with `src.serving.export`):

```bash
PYTHONPATH=. .venv/bin/python -m src.serving.export \
  --src reports/feat-005/models/best_legislabl_bert_teve_veto.pt \
  --dst reports/feat-005/slim_teve_veto.pt \
  --target teve_veto

docker build -t legislaml-serving:local .

docker run --rm -p 8000:8000 \
  -v "$(pwd)/reports/feat-005/slim_teve_veto.pt:/models/model.pt:ro" \
  -e LEGISLA_TARGET=teve_veto \
  legislaml-serving:local
```

**Endpoints:** `GET /healthz` (`200` alive) · `GET /readyz` (`200` after load & warm-up; `503` otherwise) · `GET /v1/model` · `POST /v1/predict` · `POST /v1/predict/batch`.

### 5. Verify Serving Parity

```bash
.venv/bin/python scripts/fetch_tokenizer.py --out .local/tokenizer
.venv/bin/python scripts/verify_parity.py \
  --checkpoint models/slim_teve_veto.pt \
  --tokenizer-dir .local/tokenizer \
  --data-path data/processed/leis_clean.csv \
  --features-path data/processed/leis_features.csv \
  --target teve_veto \
  --threads 4
```

Pass `--url http://127.0.0.1:8000` to score against a running container instead of the in-process `TestClient`. Pre-sanction `@champion` slim parity (`FEAT-005`) is verified directly inside `src/evaluation/protocol.py` (`max_abs_score_diff = 0.000415`, `Δ Macro-F1 = 0.0`); the CLI above also reproduces the legacy `v0.2.0` QG6 check (`ADR-0003`).

---

## Verified Quality & Serving Evidence

| Gate / Metric | Target | Verified Measurement |
| :--- | :---: | :--- |
| Unit tests & coverage (`make check` / CI) | `>= 85%` | **`159 passed`**, **`93.40%` coverage** |
| Single-request CPU latency (512 tokens, 4 threads) | `p95 <= 3.0 s` | `p50 = 0.588 s` / **`p95 = 0.705 s`** / `p99 = 0.796 s` |
| Resident memory after warm-up (CPU) | `<= 1.5 GB` | **`~1.0 GB`** (`1,017,480 KB`) |
| Uncompressed Docker image size (`NFR04`) | `<= 2.0 GB` | **`1.29 GB`** disk usage (`263 MB` content size) |
| Slim checkpoint Serving Parity (`FEAT-005` / `QG6`) | `|Δ| <= 0.002` | **`Δ Macro-F1 = 0.0`** (`max_abs_score_diff = 0.000415`) |

---

## Evolution Roadmap (`v3` — Dual-Core AI + ML Engineering)

Further document-level veto tuning on `n=64` is closed. Upcoming work shifts to device-level supervision and verifiable AI engineering:

- **`FEAT-007` (`LegislaJabutis-BR` v0)**: Device-to-device `MP × PLV` alignment reusing `src/chunking.py`, deterministic labeling functions, human-audited golden set (Cohen's Kappa), and `MP 1.031/2021` case study.
- **`FEAT-008` (AI Engineer Core)**: Embedded hybrid retrieval (`BM25 + Dense` over LC 95/1998 chunks), deterministic routing + prompt chaining workflow with Pydantic structured outputs and mandatory inline citations, 3-layer CI Eval Harness (`D-18`), and OpenTelemetry `gen_ai.*` tracing.
- **`FEAT-009` (ML Core)**: Native 8,192-token Portuguese encoder benchmark (`moBERTo` / `NorBERTo` / `EuroBERT-210m`) + LoRA/PEFT with adaptive compute profiles, probability calibration (`ECE`/`Brier`, Temperature/Beta scaling), and class-conditional conformal prediction driving the encoder-to-LLM cascade.
- **`FEAT-010` (MLOps & MCP)**: Batch drift monitoring (Evidently) and thin stateless MCP server reusing the FastAPI service layer.

---

## Documentation & Governance

- [AGENTS.md](AGENTS.md) — Repository invariants and SDD workflow pointers
- [GLOSSARY.md](GLOSSARY.md) — Canonical legislative, evaluation, and ML serving terminology
- [docs/adr/](docs/adr/) — Architecture Decision Records (`0001`–`0005`)
- [docs/specs/](docs/specs/) — Full 5-artifact SDD specs (`001`–`003`, `005`–`006`)
- [data/processed/DATASET_CARD.md](data/processed/DATASET_CARD.md) — Pre-sanction `MP -> PLV/RDF` dataset card
- [LICENSE](LICENSE) — MIT License
