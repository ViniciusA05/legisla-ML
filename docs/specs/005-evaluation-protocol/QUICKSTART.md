# QUICKSTART — SDD Tracker & Command Entrypoint (FEAT-005)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Historical Dataset Expansion (2010–2026), Leakage Sanitization & Rigorous Evaluation Protocol |
| **Identifier** | `FEAT-005` |
| **Branch** | `feat/005-evaluation-protocol` ➔ `develop` |
| **Current SDD Stage** | **Phase 1 Complete (5/5 Docs) — Pending Tech Lead Hard Gate Approval** |

---

## 1. Where We Are in the SDD Lifecycle

| Phase | Artifacts / Activity | Status |
| :--- | :--- | :---: |
| **Phase 1 — Prescriptive Package** | `1. SPEC.md` → `2. PLAN.md` → `3. TESTS.md` → `4. IMPLEMENTATION.md` → `5. QUICKSTART.md` | **Done (5/5)** |
| **Hard Gate** | Tech Lead approval of `SPEC.md` (`D1`–`D8`), `TESTS.md`, and `IMPLEMENTATION.md` | **Active Gate** |
| **Phase 2.1–2.7 (TDD)** | `Red` (`TC01`–`TC22` failing) → `Green` (`IMPLEMENTATION.md`) → `Optimize` (coverage `>= 85%`, `ruff`) | *Queued* |
| **Phase 2.8 (Corpus)** | Scrape `2010–2026` (incl. `2025`), deduplicate, audit near-dups, version on HF Dataset Repo | *Queued* |
| **Phase 2.9 (GPU Benchmark)** | `M-09` probe, temporal CV + holdout + 5-fold control, ablations, MLflow, `ADR-0004` | *Queued* |
| **Phase 2.10 (Closure)** | Populate empirical results in `TESTS.md`, update status here/in `PLAN.md`/`SPEC.md`, PR to `develop` | *Queued* |

### Sibling Specification Documents (Read in Order)

1. [SPEC.md](./SPEC.md) — Problem statement, `FR01`–`FR09`, mathematical protocol, invariants `I1`–`I8`, decisions `D1`–`D8`.
2. [PLAN.md](./PLAN.md) — WBS, `Red -> Green -> Optimize` step sequence, execution budget & contingencies.
3. [TESTS.md](./TESTS.md) — Tests-first TDD matrix (`TC01`–`TC22`), Quality Gates `QG1`–`QG8`, and Phase 2 evidence templates.
4. [IMPLEMENTATION.md](./IMPLEMENTATION.md) — Exact file layout, typed Python contracts, regex specs, and CLI interfaces.

---

## 2. Baseline Verification Commands (Run Anytime from Repo Root)

```bash
# Confirm active branch and clean working tree
git status -sb

# Verify local CUDA availability for Phase 2.9 training runs
.venv/bin/python -c "import torch; print('torch:', torch.__version__, 'cuda_avail:', torch.cuda.is_available())"

# Run full baseline test suite (expected: 70 passed, coverage >= 85%)
PYTHONPATH=. .venv/bin/pytest tests/unit --cov=src --cov-fail-under=85
uvx ruff check --config pyproject.toml src/ tests/ scripts/

# Verify v0.2.0 QG6 serving parity remains intact
.venv/bin/python scripts/verify_parity.py \
  --checkpoint models/slim_teve_veto.pt \
  --tokenizer-dir .local/tokenizer
```

---

## 3. Phase 2 Execution Commands *(Active After Hard Gate Approval)*

```bash
# Step 2.1–2.7: Run new seam unit tests during Red -> Green -> Optimize
PYTHONPATH=. .venv/bin/pytest tests/unit/test_sanitization.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_splits.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_scraper_resilience.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_instavel_horizon.py
PYTHONPATH=. .venv/bin/pytest tests/unit/evaluation/

# Step 2.8: Collect 2010–2026 corpus (resumable), preprocess, and extract features
PYTHONPATH=. .venv/bin/python src/scraper.py --start-year 2010 --end-year 2026 --limit-per-year 200 --sleep-seconds 0.5
PYTHONPATH=. .venv/bin/python src/preprocessing.py
PYTHONPATH=. .venv/bin/python src/features.py

# Step 2.9: Execute full evaluation protocol (M-09 diagnostic, baselines, BERT temporal CV, ablations)
PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --target both \
  --selection-metric val_loss \
  --patience 2 \
  --n-bootstrap 2000 \
  --out-dir reports/feat-005

# Inspect recorded MLflow runs
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 4. Safety & Rollback Notes

- All `FEAT-005` work is isolated on `feat/005-evaluation-protocol` branched off `develop`; `main@180f260` (`v0.2.0`) and `<hf-namespace>/legislabert-veto` (`revision 16708ad5c469fa814624f2a27d5e3cb0b301c1b4`) remain untouched.
- `data/raw/`, `data/processed/`, `models/`, `reports/`, `mlruns/`, and `mlflow.db` are git-ignored; never stage raw datasets or checkpoints into git.
- To abort or reset before Phase 2 starts, simply switch back to `develop` without merging.
