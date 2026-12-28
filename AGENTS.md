# AGENTS.md — LegislaML Repository Governance

LegislaML is an AI and MLOps platform for predictive quality scoring, semantic diffing, and anomaly detection on Brazilian federal legislation.

## Universal Invariants

1. **Language**: Write all repository artifacts (code, docstrings, comments, SDD specs, ADRs, commit messages, and pull requests) in **English**. Preserve Portuguese exclusively for raw legal corpora, NLP tokenizers (`BERTimbau`/`spaCy`), and domain literals mapped in `GLOSSARY.md`.
2. **Privacy & Path Hygiene**: Use repository-relative paths (`src/...`, `data/...`, `docs/...`) and functional role titles (`Tech Lead`, `ML Engineer`) across all tracked files. Keep personal names, local OS paths, and machine-specific hardware models out of version control.
3. **Two-Phase SDD Gate (Tests-First, 5 Prescriptive Artifacts)**: Every feature (`FEAT-XXX`) lives in `docs/specs/XXX-<slug>/` and executes in two gated phases:
   - **Phase 1 (Specification & Prescriptive Design)**: Author all 5 SDD artifacts in strict tests-first order — `SPEC.md` -> `PLAN.md` -> `TESTS.md` -> `IMPLEMENTATION.md` -> `QUICKSTART.md`, commit atomically (`docs(feat-XXX): ...`), and **halt execution** until the Tech Lead explicitly approves the package. Zero production (`src/`) or test (`tests/`) code files exist before sign-off.
   - **Phase 2 (TDD Execution & Verification)**: After approval, execute each work unit through **Red** (write failing tests from `TESTS.md`) -> **Green** (implement minimal code from `IMPLEMENTATION.md`) -> **Optimize** (refactor, VRAM/runtime optimization, coverage `>= 85%`, `ruff check`), then populate empirical evidence and status updates in `TESTS.md`, `PLAN.md`, `QUICKSTART.md`, and `SPEC.md`.

## Specialized Agent Playbooks (Context Pointers)

Load the target playbook on demand when your task enters its branch:

- **Specifying, planning, or implementing a feature (`FEAT-XXX`)**: Read `docs/agents/sdd-workflow.md` for the 5-artifact contracts (`SPEC`, `PLAN`, `IMPLEMENTATION`, `TESTS`, `QUICKSTART`) and quality gates.
- **Designing models, PyTorch training loops, NLP pipelines, or MLOps tracking**: Read `docs/agents/ml-engineering.md` for multivariable optimization standards, Head+Tail truncation, memory-constrained CUDA defaults (`fp16`, gradient accumulation), and MLflow instrumentation.
- **Branching, committing, opening PRs, or merging**: Read `docs/agents/git-and-pr.md` for the `develop` integration flow, Conventional Commits grammar, PR verification, and immediate post-merge branch pruning.

## Agent skills

### Issue tracker

Tickets live as git-ignored local markdown under `.scratch/`. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five-role vocabulary (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` at root + `docs/adr/`). See `docs/agents/domain.md`.
