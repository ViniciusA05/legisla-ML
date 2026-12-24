# QUICKSTART — SDD Tracker & Command Entrypoint (`FEAT-005-lite`)

| Metadata | Detail |
| :--- | :--- |
| **Feature** | Unified Pre-Sanction `MP → PLV/RDF` Corpus (`2015–2026`), Leakage-Free Evaluation & Minimal MLflow Registry |
| **Identifier** | `FEAT-005` (`FEAT-005-lite` amendment) |
| **Timebox** | Strict **2-week** execution window |
| **Branch** | `feat/005-evaluation-protocol` ➔ `develop` |
| **Current SDD Stage** | **Phase 2 — Verified (Ready for Commit & PR to `develop`)** |

---

## 1. Where We Are in the SDD Lifecycle

| Phase | Artifacts / Activity | Status |
| :--- | :--- | :---: |
| **Spike G0** | `scripts/spike_g0_probe.py` across `2010/2015/2019/2021/2024` (`0` errors, `GO-com-ressalva`), merged into `develop` | **Done** |
| **Phase 1 — Amended Package** | `SPEC.md` → `PLAN.md` → `TESTS.md` → `IMPLEMENTATION.md` → `QUICKSTART.md` (`FEAT-005-lite`) | **Done (5/5)** |
| **Hard Gate** | Tech Lead approval of `FEAT-005-lite` (`D1`–`D7`), `TESTS.md` (`TC01`–`TC18`), and `IMPLEMENTATION.md` | **Approved** |
| **Phase 2.1–2.6 (TDD)** | `Red` (`TC01`–`TC18`) → `Green` → `Optimize` (`95 passed`, `93.39%` coverage, `ruff` clean) | **Done** |
| **Phase 2.7 (Corpus)** | `2015–2026` `MP → PLV/RDF` collected (`410` MPs, `155` vetoes, `0` errors), audited (`SHA256SUMS.txt` + `DATASET_CARD.md`) | **Verified locally** *(HF push pending)* |
| **Phase 2.8 (GPU & Registry)** | Paired holdout benchmark (`Peak VRAM 2758.12 MB`), `legislabert-veto` `v1` `@champion`, [ADR-0004](../../adr/0004-deduplicated-evaluation-gates.md) | **Done** |
| **Phase 2.9 (Closure)** | Empirical results populated in `TESTS.md`, SDD docs synced & verified | **Done (Ready for PR)** |

### Sibling Specification Documents (Read in Order)

1. [SPEC.md](./SPEC.md) — Amended scope (`D1`–`D7`), `FR01`–`FR06`, invariants `I1`–`I6`, cuts (`D-12`, `D-14`).
2. [PLAN.md](./PLAN.md) — 2-week WBS, `Red -> Green -> Optimize` step sequence & budget.
3. [TESTS.md](./TESTS.md) — Tests-first TDD matrix (`TC01`–`TC18`), Quality Gates `QG1`–`QG7`.
4. [IMPLEMENTATION.md](./IMPLEMENTATION.md) — File layout, typed Python contracts, cascade & Registry design.

---

## 2. Baseline Verification Commands (Run Anytime from Repo Root)

```bash
# Confirm active branch and clean working tree
git status -sb

# Verify local CUDA availability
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
# Steps 2.1–2.6: Run new seam unit tests during Red -> Green -> Optimize
PYTHONPATH=. .venv/bin/pytest tests/unit/test_pdf_extraction.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_splits.py
PYTHONPATH=. .venv/bin/pytest tests/unit/test_mp_ingestion.py
PYTHONPATH=. .venv/bin/pytest tests/unit/evaluation/

# Step 2.7: Collect 2015–2026 MP -> PLV/RDF corpus + CN vetoes (resumable)
PYTHONPATH=. .venv/bin/python -m src.mp_ingestion --start-year 2015 --end-year 2026 --sleep-seconds 0.5

# Step 2.8: Verified temporal holdout evaluation + MLflow Registry 3-layer gate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py \
  --data-path data/processed/mp_plv_clean.csv \
  --features-path data/processed/mp_plv_features.csv \
  --val-years 2022,2023 \
  --holdout-years 2024,2025,2026 \
  --selection-metric val_loss \
  --patience 2 \
  --epochs 5 \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 2e-5 \
  --n-bootstrap 2000 \
  --seed 42 \
  --kfold-control \
  --register-model \
  --tokenizer-dir .local/tokenizer \
  --tracking-uri sqlite:///mlflow.db \
  --model-registry-name legislabert-veto \
  --out-dir reports/feat-005

# Inspect recorded MLflow runs & Model Registry aliases
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db
```

---

## 4. Safety & Rollback Notes

- `main@180f260` (`v0.2.0`) and `<hf-namespace>/legislabert-veto` (`revision 16708ad5c469fa814624f2a27d5e3cb0b301c1b4`) remain untouched.
- `data/raw/`, `data/processed/`, `models/`, `reports/`, `mlruns/`, and `mlflow.db` are git-ignored.
- All Phase 2 code, tests, benchmark artifacts, and SDD documentation are verified; commit atomically and open PR to `develop` upon Tech Lead approval.
