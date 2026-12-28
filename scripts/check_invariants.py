#!/usr/bin/env python3
"""Offline repository invariants checker (stdlib only).

Checks, over git-tracked files:
  (a) no machine-specific local OS paths (``/home/<user>/``, ``/Users/<user>/``,
      ``/mnt/<drive>/``, ``C:\\Users``) and no deny-listed personal names;
  (b) every ``docs/specs/NNN-slug/`` directory has the five SDD artifacts.

The personal-name deny-list is NEVER stored in the repository. It is read from the
untracked file ``.local/invariants-deny.txt`` (one case-insensitive term per line,
``#`` comments allowed). When the file is absent (e.g. in CI) only the built-in path
patterns apply.

English-language enforcement is intentionally not part of this checker; see
``scripts/lint_language.py`` (local-only, warning-only).

Usage: ``python scripts/check_invariants.py [--root DIR]``. Exit code 1 on violations.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REQUIRED_SPEC_ARTIFACTS = ("SPEC.md", "PLAN.md", "TESTS.md", "IMPLEMENTATION.md", "QUICKSTART.md")
DENY_LIST_FILE = ".local/invariants-deny.txt"

EXCLUDED_PREFIXES = ("data/", "reports/", ".venv/", ".git/", "node_modules/")
EXCLUDED_FILES = frozenset({"uv.lock", "GLOSSARY.md"})

# Placeholder account names that are not personal and may appear in docs/Dockerfiles.
_PLACEHOLDER_USERS = r"(?:user|username|runner|app|appuser|nonroot|you|me|name|root|ubuntu)"

PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "home directory path",
        re.compile(rf"/home/(?!{_PLACEHOLDER_USERS}(?![\w.-]))[A-Za-z0-9][A-Za-z0-9._-]*/"),
    ),
    (
        "macOS user path",
        re.compile(rf"/Users/(?!{_PLACEHOLDER_USERS}(?![\w.-]))[A-Za-z0-9][A-Za-z0-9._-]*/"),
    ),
    ("WSL drive mount path", re.compile(r"/mnt/[a-zA-Z]/")),
    ("Windows user path", re.compile(r"[A-Za-z]:\\+Users\\+", re.IGNORECASE)),
)

_SPEC_DIR = re.compile(r"^\d{3}-[a-z0-9][a-z0-9-]*$")


@dataclass(frozen=True)
class Violation:
    path: str
    line: int
    message: str

    def format(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line else self.path
        return f"{loc}: {self.message}"


def is_excluded(rel: str) -> bool:
    rel = rel.replace("\\", "/")
    return rel in EXCLUDED_FILES or rel.startswith(EXCLUDED_PREFIXES)


def load_deny_terms(path: Path) -> list[str]:
    if not path.is_file():
        return []
    terms = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        term = raw.strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


def scan_file(path: Path, root: Path, deny_terms: list[str]) -> list[Violation]:
    try:
        data = path.read_bytes()
    except OSError:
        return []
    if b"\x00" in data:
        return []
    rel = path.relative_to(root).as_posix()
    deny = [re.compile(rf"\b{re.escape(t)}\b", re.IGNORECASE) for t in deny_terms]
    found: list[Violation] = []
    for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
        for label, pattern in PATH_PATTERNS:
            if pattern.search(line):
                found.append(Violation(rel, number, f"{label} (use repository-relative paths)"))
        for pattern in deny:
            if pattern.search(line):
                found.append(Violation(rel, number, "deny-listed personal term"))
    return found


def check_spec_artifacts(root: Path) -> list[Violation]:
    specs = root / "docs" / "specs"
    if not specs.is_dir():
        return []
    found: list[Violation] = []
    for directory in sorted(p for p in specs.iterdir() if p.is_dir()):
        if not _SPEC_DIR.match(directory.name):
            continue
        for name in REQUIRED_SPEC_ARTIFACTS:
            if not (directory / name).is_file():
                rel = directory.relative_to(root).as_posix()
                found.append(Violation(rel, 0, f"missing SDD artifact {name}"))
    return found


def list_files(root: Path) -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
        ).stdout.decode("utf-8")
        return [f for f in out.split("\0") if f]
    except (OSError, subprocess.CalledProcessError):
        return sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and not is_excluded(p.relative_to(root).as_posix())
        )


def run(root: Path, files: list[str] | None = None) -> int:
    deny_terms = load_deny_terms(root / DENY_LIST_FILE)
    candidates = list_files(root) if files is None else files
    violations: list[Violation] = []
    scanned = 0
    for rel in candidates:
        if is_excluded(rel) or not (root / rel).is_file():
            continue
        scanned += 1
        violations.extend(scan_file(root / rel, root, deny_terms))
    violations.extend(check_spec_artifacts(root))

    note = "" if deny_terms else f" (no {DENY_LIST_FILE}; name deny-list skipped)"
    if violations:
        for v in violations:
            print(v.format())
        print(f"FAILED: {len(violations)} invariant violation(s) in {scanned} files{note}")
        return 1
    print(f"OK: {scanned} files scanned, all SDD specs complete{note}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    return run(args.root.resolve())


if __name__ == "__main__":
    sys.exit(main())
