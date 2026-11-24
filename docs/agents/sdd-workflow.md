# SDD Workflow Playbook (Spec & Architecture Agent)

Every feature in LegislaML follows a strict **5-Artifact Tests-First Spec-Driven Development (SDD)** lifecycle inside `docs/specs/XXX-<slug>/`.

## 1. Prescriptive 5-Artifact Lifecycle

All 5 Markdown documents are authored in **Phase 1** (before any `src/` or `tests/` code is written) in the strict **tests-first** order below:

```text
docs/specs/XXX-<slug>/
├── 1. SPEC.md            # Problem statement, FR/NFR, mathematical model, invariants, design trade-offs
├── 2. PLAN.md            # WBS, Red -> Green -> Optimize sequence, execution budget, risks
├── 3. TESTS.md           # Prescriptive TDD contract (ALWAYS drafted BEFORE IMPLEMENTATION.md)
├── 4. IMPLEMENTATION.md  # Module layout, public signatures, data/CLI contracts, refactoring plan
└── 5. QUICKSTART.md      # Live SDD phase tracker, baseline checks, Phase 2 commands & safety notes
```

### Document Responsibilities Across Phases

| Order | Artifact | Phase 1 (Prescriptive Contract — Zero Code Yet) | Phase 2 (Evidence & Status Closure) |
| :---: | :--- | :--- | :--- |
| `1` | `SPEC.md` | **What & Why:** problem motivation, `FR`/`NFR`, math formulation, invariants `I1..In`, and sign-off decisions `D1..Dn`. | Update status to `Phase 2 — Verified` (link ADRs if gates changed). |
| `2` | `PLAN.md` | **Sequence & Risks:** WBS diagram, atomic steps structured in `Red -> Green -> Optimize`, budgets, and contingencies. | Check off `[x]` completed milestones. |
| `3` | `TESTS.md` | **Tests-First Contract:** public seams, `TC01..TCn` (`Given/When/Then`), offline mocks, `Red` failure criteria, `Green` pass criteria, `Optimize` targets, and Quality Gates `QG1..QGn`. **Must precede `IMPLEMENTATION.md`.** | Populate `Empirical Evidence & Benchmark Results` with real `pytest`, coverage, ML metrics, CIs, VRAM, and MLflow run IDs. |
| `4` | `IMPLEMENTATION.md` | **How It Will Be Built:** exact file layout, typed function/class signatures, schemas, CLI flags, and refactoring boundaries designed to satisfy `SPEC.md` + `TESTS.md`. | Reconcile any minor signature adjustments discovered during `Green`/`Optimize` so docs stay 1:1 with `src/`. |
| `5` | `QUICKSTART.md` | **Live SDD Tracker & Command Entrypoint:** shows exact current phase (`Phase 1` vs. `Phase 2: Red/Green/Optimize`), links all 4 sibling docs, baseline checks, and future Phase 2 commands. | Update phase tracker to `Verified`, finalize verified CLI commands, and document rollback notes. |

---

## 2. Phase 1: Specification & Prescriptive Design (Hard Gate)

1. **Explore**: Inspect existing code, `GLOSSARY.md`, and `docs/adr/` to ground all assumptions in repository facts.
2. **Draft in Strict Order**: Write `SPEC.md` -> `PLAN.md` -> `TESTS.md` -> `IMPLEMENTATION.md` -> `QUICKSTART.md` in `docs/specs/XXX-<slug>/`.
3. **Commit**: Stage and commit the full 5-artifact Phase 1 package atomically: `docs(feat-XXX): complete 5-artifact phase 1 sdd package (tests-first)`.
4. **Completion Criterion (Hard Gate)**: Present the package, mathematical model, test matrix, design decisions (`D1..Dn`), and quality gates to the Tech Lead, then **end the turn**. Zero production (`src/`) or test (`tests/`) files may be created or modified before explicit human sign-off.

*(Note: Legacy specs `001-bert-fine-tuning` through `003-model-serving` are preserved as historical artifacts under the prior 2+3 workflow.)*

---

## 3. Phase 2: TDD Execution (`Red -> Green -> Optimize`) & Verification Closure

Triggered only after the Tech Lead explicitly approves Phase 1:

1. **Red**: For each work unit in `PLAN.md`, write the automated unit/integration tests specified in `TESTS.md` first and run `pytest` to confirm they fail for the expected missing behavior.
2. **Green**: Implement the minimal clean production code specified in `IMPLEMENTATION.md` until all new tests and legacy regression suites pass.
3. **Optimize**: Refactor duplicated logic, optimize runtime/memory (e.g., vectorized statistics, `4 GB VRAM ceiling` compliance), enforce `ruff check`, and verify `--cov-fail-under=85` (both globally and for newly added/hardened modules).
4. **Closure**: Run any full-scale data/GPU experiments required by the spec, populate real measurements into `TESTS.md`, update status/trackers in `QUICKSTART.md`, `PLAN.md`, and `SPEC.md`, verify `git status` / anti-leakage hygiene, and open a PR to `develop` per `docs/agents/git-and-pr.md`.
