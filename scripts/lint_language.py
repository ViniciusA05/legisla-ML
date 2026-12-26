#!/usr/bin/env python3
"""Local-only, warning-only heuristic that flags likely non-English prose.

NOT wired into CI and always exits 0. Run via ``make lint-language``. It scans tracked
Markdown and Python files outside the Portuguese-allowed zones (GLOSSARY.md, data/,
reports/, tests/fixtures/, notebooks/) and warns on lines containing several common
Portuguese stop-words. Expect false positives (legal literals, quoted corpora).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ALLOWED_PREFIXES = ("data/", "reports/", "tests/fixtures/", "notebooks/", ".agents/", ".venv/")
ALLOWED_FILES = {"GLOSSARY.md", "uv.lock"}
SUFFIXES = (".md", ".py", ".yml", ".yaml", ".toml")
STOPWORDS = re.compile(
    r"\b(não|para|com|uma|dos|das|são|você|também|então|porque|isso|esta|está|pelo|pela)\b",
    re.IGNORECASE,
)
THRESHOLD = 2


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    warnings = 0
    for rel in out:
        if rel in ALLOWED_FILES or rel.startswith(ALLOWED_PREFIXES) or not rel.endswith(SUFFIXES):
            continue
        path = root / rel
        if not path.is_file():
            continue
        for number, line in enumerate(
            path.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if len(STOPWORDS.findall(line)) >= THRESHOLD:
                warnings += 1
                print(f"warning: {rel}:{number}: possibly non-English text")
    print(f"lint-language: {warnings} warning(s) (advisory only, never fails)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
