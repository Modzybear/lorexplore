"""Tests for Milestone 3 agent ergonomics: path:symbol reads, worktree hooks, and status diagnostics."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from click.testing import CliRunner

from lorexplore.cli import main as cli_main
from lorexplore.engine import LoreEngine
from lorexplore.git_miner import get_git_hooks_dir, get_installed_hooks


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test Dev",
            "-c",
            "user.email=test@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "ergo_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "pkg").mkdir()
    (repo / "pkg" / "service.py").write_text(
        '''"""Service module."""


class RateLimiter:
    def check_quota(self, n: int) -> bool:
        return n <= 10


def top_level_helper(val: str) -> str:
    return val.strip()
''',
        encoding="utf-8",
    )
    (repo / "README.md").write_text("# Ergonomics Repo\n\n## Architecture\n\nDetails.\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: add service module")
    return repo


def test_read_symbol_supports_path_symbol_class_method_dirty_and_miss_hint(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "ergo.db"
    with LoreEngine(repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # path:symbol
        r1 = eng.read_symbol(targets=["pkg/service.py:top_level_helper"], mode="body")
        assert r1["status"] == "ok"
        assert "def top_level_helper" in r1["data"]["items"][0]["content"]

        # path::Class.method
        r2 = eng.read_symbol(targets=["pkg/service.py::RateLimiter.check_quota"], mode="body")
        assert r2["status"] == "ok"
        assert "def check_quota" in r2["data"]["items"][0]["content"]

        # bare Class.method via store suffix lookup
        r3 = eng.read_symbol(targets=["RateLimiter.check_quota"], mode="body")
        assert r3["status"] == "ok"
        assert "def check_quota" in r3["data"]["items"][0]["content"]

        # Non-code indexed doc fallback in _match_symbol_in_file (detect_lang == None)
        r_doc = eng.read_symbol(targets=["README.md:Architecture"], mode="body")
        assert r_doc["status"] == "ok"
        assert "## Architecture" in r_doc["data"]["items"][0]["content"]

        # Uncommitted brand-new file resolved live via dirty parse
        (repo / "pkg" / "live_new.py").write_text(
            "def uncommitted_fn(x: int) -> int:\n    return x * 2\n", encoding="utf-8"
        )
        r_live = eng.read_symbol(targets=["pkg/live_new.py:uncommitted_fn"], mode="body")
        assert r_live["status"] == "ok"
        assert "def uncommitted_fn" in r_live["data"]["items"][0]["content"]

        # Missing target returns actionable hint
        r_miss = eng.read_symbol(targets=["pkg/service.py:does_not_exist"], mode="body")
        assert r_miss["status"] == "empty"
        assert "does_not_exist" in r_miss["hint"]
        assert "path:symbol" in r_miss["hint"]


def test_worktree_install_hooks_and_status_staleness_diagnostics(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    wt = tmp_path / "linked_worktree"
    _git(repo, "worktree", "add", "-b", "wt-hooks", str(wt))
    db = tmp_path / "wt.db"
    runner = CliRunner()

    # Sync worktree and verify status reports clean, not stale, no hooks yet
    assert runner.invoke(cli_main, ["--repo", str(wt), "--db", str(db), "sync"]).exit_code == 0
    st1 = runner.invoke(cli_main, ["--repo", str(wt), "--db", str(db), "--json", "status"])
    assert st1.exit_code == 0, st1.output
    data1 = json.loads(st1.output)
    assert data1["index_stale"] is False
    assert data1["dirty_files"] == 0
    assert data1["hooks_installed"] == []

    # install-hooks succeeds on a linked worktree where `.git` is a file, not a directory!
    assert (wt / ".git").is_file()
    hooks_dir = get_git_hooks_dir(wt)
    assert hooks_dir is not None
    r_hooks = runner.invoke(cli_main, ["--repo", str(wt), "install-hooks"])
    assert r_hooks.exit_code == 0, r_hooks.output
    assert set(get_installed_hooks(wt)) == {"post-commit", "post-merge", "post-checkout"}

    # Commit directly with --no-verify (skipping hook) + create dirty edit -> status shows stale & dirty
    (wt / "pkg" / "extra.py").write_text("X = 1\n", encoding="utf-8")
    _git(wt, "add", "pkg/extra.py")
    _git(wt, "commit", "--no-verify", "-m", "feat: add extra")
    (wt / "pkg" / "service.py").write_text(
        (wt / "pkg" / "service.py").read_text(encoding="utf-8") + "\n# dirty\n",
        encoding="utf-8",
    )

    st_human = runner.invoke(cli_main, ["--repo", str(wt), "--db", str(db), "status"])
    assert st_human.exit_code == 0, st_human.output
    assert "[STALE" in st_human.output
    assert "dirty=1" in st_human.output
    assert "post-commit" in st_human.output

    st_json = runner.invoke(cli_main, ["--repo", str(wt), "--db", str(db), "--json", "status"])
    data2 = json.loads(st_json.output)
    assert data2["index_stale"] is True
    assert data2["dirty_files"] == 1
    assert data2["head_sha"] != data2["last_indexed_sha"]
    assert "post-commit" in data2["hooks_installed"]

    # Non-git directory returns None / [] cleanly
    plain = tmp_path / "plain"
    plain.mkdir()
    assert get_git_hooks_dir(plain) is None
    assert get_installed_hooks(plain) == []
