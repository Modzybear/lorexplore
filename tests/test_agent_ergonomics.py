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


def test_install_hooks_no_orphaned_end_markers_and_dynamic_toplevel(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    runner = CliRunner()
    hook = repo / ".git" / "hooks" / "post-commit"

    # Simulate a pre-existing hook with custom user logic and stacked orphaned end markers
    hook.write_text(
        "#!/bin/sh\n"
        "echo user-hook\n"
        "# end-lorexplore-incremental-sync\n"
        "# end-lorexplore-incremental-sync\n"
        "# lorexplore-incremental-sync\n"
        '"/old/lxp" --repo "/old" sync --quiet >/dev/null 2>&1 || true\n'
        "# end-lorexplore-incremental-sync\n",
        encoding="utf-8",
    )

    for args in (["install-hooks"], ["install-hooks", "--async"], ["install-hooks"]):
        res = runner.invoke(cli_main, ["--repo", str(repo), *args])
        assert res.exit_code == 0, res.output
        text = hook.read_text(encoding="utf-8")
        assert text.count("# lorexplore-incremental-sync") == 1
        assert text.count("# end-lorexplore-incremental-sync") == 1
        assert "echo user-hook" in text
        assert "git rev-parse --show-toplevel" in text

    # Legacy single-line hook block without end marker is also replaced cleanly
    hook.write_text(
        "#!/bin/sh\n"
        "# lorexplore-incremental-sync\n"
        '"/legacy/lxp" --repo "/legacy" sync --quiet >/dev/null 2>&1 || true\n'
        "echo keep-after-legacy\n",
        encoding="utf-8",
    )
    res_legacy = runner.invoke(cli_main, ["--repo", str(repo), "install-hooks"])
    assert res_legacy.exit_code == 0, res_legacy.output
    legacy_text = hook.read_text(encoding="utf-8")
    assert "echo keep-after-legacy" in legacy_text
    assert legacy_text.count("# lorexplore-incremental-sync") == 1
    assert legacy_text.count("# end-lorexplore-incremental-sync") == 1


def test_draft_lore_prioritizes_prod_symbols_excludes_self_directive_and_fixes_hints(
    tmp_path: Path,
) -> None:
    repo = _make_repo(tmp_path)
    (repo / "z_engine").mkdir()
    (repo / "z_engine" / "adapter.py").write_text("def seed_port() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "feat: seed adapter\n\nDirective: Preserve deterministic port ordering.",
    )

    # Commit B adds production symbols in `z_engine/` (alphabetically AFTER `tests/`)
    # plus 12 test symbols in `tests/` that would previously crowd out production symbols
    (repo / "z_engine" / "adapter.py").write_text(
        '''"""Production service adapter."""


class ServiceAdapter:
    def submit_request(self, payload: str) -> bool:
        return bool(payload)


def build_service_ports() -> list[str]:
    return ["primary"]
''',
        encoding="utf-8",
    )
    (repo / "tests").mkdir()
    test_methods = "\n".join(
        f"    def test_case_{i}(self) -> None:\n        assert {i} >= 0\n" for i in range(9)
    )
    (repo / "tests" / "test_adapter.py").write_text(
        "def _make_mock_client() -> object:\n    return object()\n\n"
        "class TestServiceAdapter:\n"
        "    def setUp(self) -> None:\n        pass\n"
        "    def tearDown(self) -> None:\n        pass\n"
        f"{test_methods}",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "feat: add ServiceAdapter\n\nDirective: Commit B own directive must not appear as prior.",
    )
    commit_b = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    db = tmp_path / "draft.db"
    with LoreEngine(repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # Clean tree hints match the requested mode
        empty_wt = eng.draft_lore(staged=False)
        assert empty_wt["status"] == "empty"
        assert "--working-tree" not in empty_wt["hint"]
        assert "--commit" in empty_wt["hint"]

        empty_staged = eng.draft_lore(staged=True)
        assert empty_staged["status"] == "empty"
        assert "--working-tree" in empty_staged["hint"]

        empty_commit = eng.draft_lore(commit_sha="0000000")
        assert empty_commit["status"] == "empty"
        assert "0000000" in empty_commit["hint"]
        assert "--working-tree" not in empty_commit["hint"]

        # Production symbols lead `symbols_added` and `lore_template`; boilerplate is filtered;
        # commit B's own Directive is excluded while Commit A's prior Directive is preserved.
        for ref in (commit_b, "HEAD"):
            res = eng.draft_lore(commit_sha=ref)
            assert res["status"] == "ok"
            added = res["data"]["symbols_added"]
            assert "ServiceAdapter" in added[:3]
            assert "build_service_ports" in added[:3]
            assert "setUp" not in added
            assert "tearDown" not in added
            assert "_make_mock_client" not in added
            assert not any(s.startswith("test_case_") for s in added)
            assert "ServiceAdapter" in res["data"]["lore_template"]

            priors = res["data"]["prior_directives_to_respect"]
            assert any("Preserve deterministic port ordering." in p for p in priors)
            assert not any("Commit B own directive" in p for p in priors)

        # Test-only diff still produces meaningful symbols (and falls back cleanly when only test_* exists)
        (repo / "tests" / "test_only.py").write_text(
            "def test_standalone_check() -> None:\n    assert True\n", encoding="utf-8"
        )
        _git(repo, "add", "tests/test_only.py")
        res_test_only = eng.draft_lore(staged=True)
        assert res_test_only["status"] == "ok"
        assert "test_standalone_check" in res_test_only["data"]["symbols_added"]

        (repo / "tests" / "test_only.py").write_text(
            "class CustomTestSuite:\n    def test_standalone_check(self) -> None:\n        assert True\n",
            encoding="utf-8",
        )
        _git(repo, "add", "tests/test_only.py")
        res_test_class = eng.draft_lore(staged=True)
        assert res_test_class["status"] == "ok"
        assert res_test_class["data"]["symbols_added"] == ["CustomTestSuite"]
