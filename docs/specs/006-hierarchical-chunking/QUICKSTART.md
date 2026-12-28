# QUICKSTART — SDD Tracker & Command Entrypoint (`FEAT-006`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Hierarchical (`Artigo > Parágrafo > Inciso > Alínea`) chunking, chunk-level scoring, and document-level aggregation for `LegislaBERT` |
| **Identifier** | `FEAT-006` |
| **Timebox** | `~1.5 weeks` |
| **Branch** | `feat/006-hierarchical-chunking` ➔ `develop` |
| **Current SDD Stage** | **Phase 2 — Verified (`T00`–`T11` complete; ready for PR to `develop`)** |

---

## 1. Where We Are in the SDD Lifecycle

| Phase | Artifacts / Activity | Status |
| :--- | :--- | :---: |
| **Phase 1 — Prescriptive Package** | `SPEC.md` → `PLAN.md` → `TESTS.md` → `IMPLEMENTATION.md` → `QUICKSTART.md` | **Done (5/5)** |
| **Hard Gate** | Tech Lead approval of `D1`–`D10`, `TESTS.md` (`TC01`–`TC34`), and `IMPLEMENTATION.md` | **Approved** |
| **T00** | Rebase onto `origin/develop` (post Track A `ci/quality-gates` merge) & generate local tickets in `.scratch/006-hierarchical-chunking/issues/` | **Done** |
| **T01–T08 (CPU TDD)** | `Red -> Green -> Optimize` (`TC01`–`TC34`), `scripts/chunk_census.py`, `make check` (`159 passed`, `93.40%`), `verify_parity.py` (`0.733990`, `Δ = 0.0`) | **Done** |
| **T09 (CPU Census Gate)** | Real-corpus census (`data/processed/mp_plv_clean.csv` + `.local/tokenizer`): `0` truncations across `4015` `structural` / `3728` `fixed_window` chunks | **Done (`QG3`)** |
| **T10 (GPU Benchmark)** | Sequential runs (`head_tail`, `structural + topk3`, `fixed_window + topk3`): `max 2757.08 MB < 3800 MB`, honest `D8` verdict recorded | **Done (`QG6`–`QG7`)** |
| **T11 (Closure)** | Final doc reconciliation, `ADR-0005`, hardware-adaptive `ml-engineering.md`, `QG8` audit (PR & post-merge `vault-sync` ready) | **Done (`QG8`)** |

### Sibling Specification Documents (Read in Order)

1. [SPEC.md](./SPEC.md) — Problem statement, corpus facts, `FR01`–`FR11`, `NFR01`–`NFR08`, math model, invariants `I1`–`I10`, sign-off decisions `D1`–`D10`, risks `R1`–`R6`.
2. [PLAN.md](./PLAN.md) — WBS, ticket-ready steps `T00`–`T11` with `Blocked by` edges and compute markers, budget & contingencies.
3. [TESTS.md](./TESTS.md) — Tests-first TDD matrix (`TC01`–`TC34`), Red/Green/Optimize criteria, Quality Gates `QG1`–`QG8`.
4. [IMPLEMENTATION.md](./IMPLEMENTATION.md) — Module layout, typed contracts, inline LC 95/1998 regex grammar, protocol & CLI design.

---

## 2. Baseline Verification Commands (Safe to Run Anytime)

```bash
# Confirm active branch and clean Phase 1 working tree (docs/specs/006-hierarchical-chunking/ only)
git status -sb

# Verify local CUDA availability (read-only)
.venv/bin/python -c "import torch; print('torch:', torch.__version__, 'cuda_avail:', torch.cuda.is_available())"

# Run baseline unit suite & ruff (before T00 rebase brings Makefile)
PYTHONPATH=. .venv/bin/pytest tests/unit --cov=src --cov-fail-under=85
.venv/bin/ruff check --config pyproject.toml src/ tests/ scripts/

# Confirm v0.2.0 QG6 serving parity remains untouched (ADR-0003)
.venv/bin/python scripts/verify_parity.py \
  --checkpoint models/slim_teve_veto.pt \
  --tokenizer-dir .local/tokenizer
```

---

## 3. Phase 2 Commands *(Active ONLY After Tech Lead Hard Gate Approval & `T00` Rebase)*

### 3.1. `T00` — Rebase & Local Tickets (No GitHub Issues)

```bash
# After Track A (ci/quality-gates) is merged into origin/develop:
git fetch --prune origin
git rebase origin/develop

# Materialize T00–T11 as git-ignored local tickets via /to-tickets:
#   .scratch/006-hierarchical-chunking/issues/01-<slug>.md ...
```

### 3.2. `T01`–`T08` — Targeted Offline Unit Tests & Pre-GPU Gate

```bash
PYTHONPATH=. .venv/bin/pytest tests/unit/test_chunking.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_hierarchical.py
PYTHONPATH=. .venv/bin/pytest tests/unit/evaluation/test_protocol.py

# Full pre-GPU gate (available after T00 rebase brings Makefile):
make check
```

### 3.3. `T09` — Mandatory CPU Chunk Census (Before Any GPU Run)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/chunk_census.py \
  --data-path data/processed/mp_plv_clean.csv \
  --features-path data/processed/mp_plv_features.csv \
  --tokenizer-dir .local/tokenizer \
  --strategy structural \
  --max-chunks-train 16 \
  --out-path reports/feat-006/chunk_census_structural.json
```

### 3.4. `T10` — Sequential GPU Benchmark *(Human-Triggered, One Run at a Time)*

> **Never pass `--register-model` for hierarchical/window arms** (`FR11`, `I10`). Always use a worktree-local `--tracking-uri` to avoid SQLite contention with the main clone's `mlflow.db`.

```bash
# (a) Same-session Head-Tail reference rerun (R4)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --chunking head_tail \
  --selection-metric val_loss --patience 2 --epochs 5 \
  --batch-size 4 --grad-accum 4 --lr 2e-5 --n-bootstrap 2000 --seed 42 \
  --tracking-uri sqlite:///reports/feat-006/mlflow.db \
  --out-dir reports/feat-006/head_tail

# (b) Primary arm: structural LC 95/1998 chunking + topk (k=3)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --chunking structural --aggregation topk --topk 3 \
  --chunk-overlap 64 --max-chunks-train 16 \
  --selection-metric val_loss --patience 2 --epochs 5 \
  --batch-size 4 --grad-accum 4 --lr 2e-5 --n-bootstrap 2000 --seed 42 \
  --tracking-uri sqlite:///reports/feat-006/mlflow.db \
  --out-dir reports/feat-006/structural_topk3

# (c) Control arm: fixed sliding window + topk (k=3)
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --chunking fixed_window --aggregation topk --topk 3 \
  --chunk-overlap 64 --max-chunks-train 16 \
  --selection-metric val_loss --patience 2 --epochs 5 \
  --batch-size 4 --grad-accum 4 --lr 2e-5 --n-bootstrap 2000 --seed 42 \
  --tracking-uri sqlite:///reports/feat-006/mlflow.db \
  --out-dir reports/feat-006/fixed_window_topk3
```

---

## 4. Safety & Rollback Notes

- **4 GB VRAM ceiling (`I9`, `QG7`)**: keep `batch_size=4`, `grad_accum=4`, `fp16` (`autocast("cuda")`). Run only **one** GPU training job at a time.
- **Serving & Registry isolation (`I8`, `I10`)**: `FEAT-006` never modifies `src/legislabert.py`, `src/serving/*`, `scripts/verify_parity.py`, `models/slim_teve_veto.pt`, or the `legislabert-veto` `@champion` alias.
- **Rollback**: all experimental outputs live under `reports/feat-006/` (git-ignored). Deleting the branch/worktree leaves `develop`, `v0.2.0` serving, and `FEAT-005` artifacts completely untouched.
