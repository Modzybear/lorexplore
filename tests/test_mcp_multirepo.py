"""Tests for multi-repo MCP routing, --allow-root boundaries, and MCP tool parity."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from lorexplore import mcp_server
from lorexplore.cli import main as cli_main
from lorexplore.engine import LoreEngine
from lorexplore.mcp_server import create_mcp_server
from lorexplore.store.schema import default_db_path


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


def _make_indexed_repo(
    root: Path,
    name: str,
    symbol_name: str,
    *,
    sync_default_cache: bool = True,
) -> Path:
    repo = root / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / "src").mkdir()
    (repo / "src" / "mod.py").write_text(
        f'"""Module for {name}."""\n\n\ndef {symbol_name}(x: int) -> int:\n    return x + 1\n',
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        f"feat: add {symbol_name}\n\nDirective: Preserve {symbol_name} return invariant.",
    )
    if sync_default_cache:
        with LoreEngine(repo) as eng:
            eng.sync(incremental=False)
    return repo


def _tool_map(server: Any) -> dict[str, Any]:
    return {t.name: t.fn for t in server._tool_manager.list_tools()}


def test_multirepo_routes_between_two_repos_and_subdirectories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    ws = tmp_path / "workspaces"
    repo_a = _make_indexed_repo(ws, "alpha", "alpha_compute")
    repo_b = _make_indexed_repo(ws, "beta", "beta_transform")

    srv = create_mcp_server(read_only=True, allowed_roots=[ws])
    tools = _tool_map(srv)

    # Missing repo in multi-repo mode with no default returns REPO_REQUIRED
    err_req = tools["repo_status"]()
    assert err_req["status"] == "error"
    assert err_req["error_code"] == "REPO_REQUIRED"

    # Query repo_a and repo_b cleanly from the same MCPServer instance
    st_a = tools["repo_status"](repo=str(repo_a))
    assert st_a["status"] == "ok"
    assert Path(st_a["data"]["repo"]) == repo_a.resolve()
    assert st_a["data"]["files"] == 1

    loc_a = tools["locate"](query="alpha_compute", repo=str(repo_a))
    assert loc_a["status"] == "ok"
    assert any("alpha_compute" in h["fqname"] for h in loc_a["data"]["hits"])

    loc_b = tools["locate"](query="beta_transform", repo=str(repo_b))
    assert loc_b["status"] == "ok"
    assert any("beta_transform" in h["fqname"] for h in loc_b["data"]["hits"])

    # Passing a subdirectory inside repo_b resolves cleanly to repo_b root
    st_sub = tools["repo_status"](repo=str(repo_b / "src"))
    assert st_sub["status"] == "ok"
    assert Path(st_sub["data"]["repo"]) == repo_b.resolve()


def test_multirepo_supports_git_worktrees(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    ws = tmp_path / "workspaces"
    repo = _make_indexed_repo(ws, "main_repo", "worktree_fn")
    wt = ws / "linked_wt"
    _git(repo, "worktree", "add", "-b", "wt-branch", str(wt))
    with LoreEngine(wt) as eng:
        eng.sync(incremental=False)

    srv = create_mcp_server(read_only=True, allowed_roots=[ws])
    tools = _tool_map(srv)
    res = tools["repo_status"](repo=str(wt))
    assert res["status"] == "ok"
    assert Path(res["data"]["repo"]) == wt.resolve()


def test_single_repo_pinning_and_multirepo_with_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    ws = tmp_path / "workspaces"
    repo_a = _make_indexed_repo(ws, "alpha", "alpha_fn")
    repo_b = _make_indexed_repo(ws, "beta", "beta_fn")

    # Pinned single-repo mode (default when repo_root is passed)
    pinned = create_mcp_server(repo_a, read_only=True)
    pinned_tools = _tool_map(pinned)
    assert pinned_tools["repo_status"]()["status"] == "ok"
    assert pinned_tools["repo_status"](repo=str(repo_a))["status"] == "ok"
    blocked = pinned_tools["repo_status"](repo=str(repo_b))
    assert blocked["status"] == "error"
    assert blocked["error_code"] == "REPO_NOT_ALLOWED"

    # Multi-repo mode WITH a default repo
    multi = create_mcp_server(repo_a, read_only=True, multi_repo=True, allowed_roots=[ws])
    multi_tools = _tool_map(multi)
    assert Path(multi_tools["repo_status"]()["data"]["repo"]) == repo_a.resolve()
    assert Path(multi_tools["repo_status"](repo=str(repo_b))["data"]["repo"]) == repo_b.resolve()


def test_allow_root_security_boundaries_and_error_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    repo_in = _make_indexed_repo(allowed, "inside_repo", "inside_fn")
    repo_out = _make_indexed_repo(outside, "outside_repo", "outside_fn")
    non_git = allowed / "plain_dir"
    non_git.mkdir(parents=True)

    srv = create_mcp_server(read_only=True, allowed_roots=[allowed])
    tools = _tool_map(srv)

    assert tools["repo_status"](repo=str(repo_in))["status"] == "ok"

    # Repo outside --allow-root is blocked
    err_out = tools["repo_status"](repo=str(repo_out))
    assert err_out["status"] == "error"
    assert err_out["error_code"] == "REPO_NOT_ALLOWED"

    # Symlink inside allowed root pointing outside is blocked after canonical resolve
    if os.name != "nt":
        link = allowed / "escape_link"
        link.symlink_to(repo_out)
        err_link = tools["repo_status"](repo=str(link))
        assert err_link["status"] == "error"
        assert err_link["error_code"] == "REPO_NOT_ALLOWED"

    # Nonexistent directory inside allowed root -> REPO_NOT_FOUND
    err_missing = tools["repo_status"](repo=str(allowed / "does_not_exist"))
    assert err_missing["status"] == "error"
    assert err_missing["error_code"] == "REPO_NOT_FOUND"

    # Non-git directory inside allowed root -> NOT_A_GIT_REPO
    err_nongit = tools["repo_status"](repo=str(non_git))
    assert err_nongit["status"] == "error"
    assert err_nongit["error_code"] == "NOT_A_GIT_REPO"


def test_readonly_unindexed_repo_returns_structured_not_indexed_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    ws = tmp_path / "workspaces"
    unindexed = _make_indexed_repo(ws, "fresh_repo", "fresh_fn", sync_default_cache=False)
    assert not default_db_path(unindexed).exists()

    srv = create_mcp_server(read_only=True, allowed_roots=[ws])
    tools = _tool_map(srv)
    res = tools["repo_map"](repo=str(unindexed))
    assert res["status"] == "error"
    assert res["error_code"] == "NOT_INDEXED"
    assert "sync" in res["hint"]
    assert str(unindexed.resolve()) in res["hint"]


def test_mcp_draft_lore_staged_and_working_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    ws = tmp_path / "workspaces"
    repo = _make_indexed_repo(ws, "lore_repo", "guarded_fn")

    # Modify file without staging -> staged=True is empty, staged=False returns draft
    mod = repo / "src" / "mod.py"
    mod.write_text(
        mod.read_text(encoding="utf-8") + "\ndef added_helper() -> int:\n    return 2\n",
        encoding="utf-8",
    )

    srv = create_mcp_server(read_only=True, allowed_roots=[ws])
    tools = _tool_map(srv)

    empty_staged = tools["draft_lore"](staged=True, repo=str(repo))
    assert empty_staged["status"] == "empty"

    wt_draft = tools["draft_lore"](staged=False, repo=str(repo))
    assert wt_draft["status"] == "ok"
    assert "src/mod.py" in wt_draft["data"]["changed_files"]
    assert "added_helper" in wt_draft["data"]["symbols_added"]
    assert "Directive:" in wt_draft["data"]["lore_template"]


def test_serve_cli_and_main_multirepo_flag_wiring(tmp_path: Path) -> None:
    runner = CliRunner()
    fake_mcp = MagicMock()

    with (
        patch.object(mcp_server, "create_mcp_server", return_value=fake_mcp) as mock_create,
        patch.object(mcp_server, "run_mcp_server") as mock_run,
    ):
        # Omitting --repo enables multi-repo automatically with default_repo=None
        r1 = runner.invoke(cli_main, ["--read-only", "serve", "--allow-root", str(tmp_path)])
        assert r1.exit_code == 0, r1.output
        assert mock_create.call_args.args == (None,)
        assert mock_create.call_args.kwargs["multi_repo"] is True
        assert mock_create.call_args.kwargs["read_only"] is True
        assert mock_create.call_args.kwargs["allowed_roots"] == (str(tmp_path),)
        mock_run.assert_called_once()

        mock_create.reset_mock()
        mock_run.reset_mock()

        # Passing --repo without --multi-repo pins strictly to that repo
        r2 = runner.invoke(cli_main, ["--repo", str(tmp_path), "--read-only", "serve"])
        assert r2.exit_code == 0, r2.output
        assert mock_create.call_args.args == (str(tmp_path.resolve()),)
        assert mock_create.call_args.kwargs["multi_repo"] is False

        mock_create.reset_mock()
        mock_run.reset_mock()

        # Passing --repo WITH --multi-repo enables multi-repo with default_repo set
        r3 = runner.invoke(cli_main, ["--repo", str(tmp_path), "serve", "--multi-repo"])
        assert r3.exit_code == 0, r3.output
        assert mock_create.call_args.args == (str(tmp_path.resolve()),)
        assert mock_create.call_args.kwargs["multi_repo"] is True

        mock_create.reset_mock()
        mock_run.reset_mock()

        # Standalone mcp_server.main without --repo enables multi-repo
        mcp_server.main(["--read-only", "--allow-root", str(tmp_path)])
        assert mock_create.call_args.args == (None,)
        assert mock_create.call_args.kwargs["multi_repo"] is True
        assert mock_create.call_args.kwargs["allowed_roots"] == [str(tmp_path)]
