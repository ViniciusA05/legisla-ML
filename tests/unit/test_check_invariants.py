"""Unit tests for scripts/check_invariants.py (offline repository invariants checker)."""

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_invariants.py"
SPEC_FILES = ("SPEC.md", "PLAN.md", "TESTS.md", "IMPLEMENTATION.md", "QUICKSTART.md")

# Built at runtime so this file never contains a literal local path itself.
HOME_PATH = "/" + "home" + "/someone/project/file.py"
MNT_PATH = "/" + "mnt" + "/c/Users/x"
WIN_PATH = "C:" + "\\" + "Users" + "\\someone"


@pytest.fixture(scope="module")
def ci():
    spec = importlib.util.spec_from_file_location("check_invariants", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write(root: Path, rel: str, text: str = "ok\n") -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _make_spec(root: Path, slug: str, missing: tuple[str, ...] = ()) -> None:
    for name in SPEC_FILES:
        if name not in missing:
            _write(root, f"docs/specs/{slug}/{name}")


# ---------- path scanning ----------


@pytest.mark.parametrize("bad", [HOME_PATH, MNT_PATH, WIN_PATH, "/" + "Users" + "/bob/x"])
def test_local_os_paths_are_flagged(ci, tmp_path, bad):
    f = _write(tmp_path, "src/a.py", f"x = '{bad}'\n")
    found = ci.scan_file(f, tmp_path, deny_terms=[])
    assert len(found) == 1
    assert found[0].line == 1
    assert found[0].path == "src/a.py"


@pytest.mark.parametrize(
    "good",
    ["/home/user/x", "/home/runner/work", "/home/<user>/x", "/home/appuser/", "src/data/x.csv"],
)
def test_placeholder_and_relative_paths_are_allowed(ci, tmp_path, good):
    f = _write(tmp_path, "docs/a.md", f"see {good}\n")
    assert ci.scan_file(f, tmp_path, deny_terms=[]) == []


def test_deny_terms_flag_whole_words_case_insensitively(ci, tmp_path):
    f = _write(tmp_path, "docs/a.md", "by Zorblax today\nzorblaxian is fine\n")
    found = ci.scan_file(f, tmp_path, deny_terms=["zorblax"])
    assert [v.line for v in found] == [1]


def test_binary_files_are_skipped(ci, tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"\x00\x01" + HOME_PATH.encode())
    assert ci.scan_file(f, tmp_path, deny_terms=[]) == []


@pytest.mark.parametrize(
    "rel",
    ["data/raw/a.json", "reports/x.md", ".venv/lib/a.py", "uv.lock", "GLOSSARY.md", ".git/x"],
)
def test_excluded_paths(ci, rel):
    assert ci.is_excluded(rel)


def test_regular_paths_are_not_excluded(ci):
    assert not ci.is_excluded("src/model.py")
    assert not ci.is_excluded("docs/specs/001-x/SPEC.md")


def test_load_deny_terms(ci, tmp_path):
    assert ci.load_deny_terms(tmp_path / "missing.txt") == []
    f = _write(tmp_path, "deny.txt", "# comment\n\n Alpha \nbeta\n")
    assert ci.load_deny_terms(f) == ["Alpha", "beta"]


# ---------- spec artefacts ----------


def test_complete_spec_has_no_violations(ci, tmp_path):
    _make_spec(tmp_path, "001-demo")
    assert ci.check_spec_artifacts(tmp_path) == []


def test_missing_artifact_is_reported_by_name(ci, tmp_path):
    _make_spec(tmp_path, "004-demo", missing=("QUICKSTART.md", "TESTS.md"))
    found = ci.check_spec_artifacts(tmp_path)
    assert len(found) == 2
    text = " ".join(v.message for v in found)
    assert "QUICKSTART.md" in text and "TESTS.md" in text
    assert all("004-demo" in v.path for v in found)


def test_non_spec_directories_are_ignored(ci, tmp_path):
    _write(tmp_path, "docs/specs/README.md")
    _write(tmp_path, "docs/specs/notes/x.md")
    assert ci.check_spec_artifacts(tmp_path) == []


def test_no_specs_dir_is_ok(ci, tmp_path):
    assert ci.check_spec_artifacts(tmp_path) == []


# ---------- end-to-end ----------


def test_run_returns_zero_on_clean_tree(ci, tmp_path, capsys):
    _make_spec(tmp_path, "001-demo")
    assert ci.run(tmp_path, files=["docs/specs/001-demo/SPEC.md"]) == 0
    assert "OK" in capsys.readouterr().out


def test_run_returns_one_and_reports(ci, tmp_path, capsys):
    _make_spec(tmp_path, "001-demo", missing=("PLAN.md",))
    _write(tmp_path, "src/a.py", f"p = '{HOME_PATH}'\n")
    code = ci.run(tmp_path, files=["src/a.py"])
    out = capsys.readouterr().out
    assert code == 1
    assert "src/a.py:1" in out and "PLAN.md" in out


def test_run_reads_local_deny_list(ci, tmp_path, capsys):
    _write(tmp_path, ".local/invariants-deny.txt", "zorblax\n")
    _write(tmp_path, "docs/a.md", "hello Zorblax\n")
    assert ci.run(tmp_path, files=["docs/a.md"]) == 1


def test_list_files_falls_back_to_walk_without_git(ci, tmp_path):
    _write(tmp_path, "src/a.py")
    _write(tmp_path, ".git/config")
    _write(tmp_path, ".venv/x.py")
    assert ci.list_files(tmp_path) == ["src/a.py"]


def test_main_uses_cli_root(ci, tmp_path, capsys):
    _make_spec(tmp_path, "001-demo")
    assert ci.main(["--root", str(tmp_path)]) == 0
