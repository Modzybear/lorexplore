"""Targeted integration tests covering LoreEngine, CLI, and MCP tool branches for >=90% branch coverage."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from click.testing import CliRunner

from lorexplore.cli import main as cli_main
from lorexplore.engine import LoreEngine
from lorexplore.mcp_server import create_mcp_server


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        ["git", "-C", str(repo), "-c", "user.name=Tester", "-c", "user.email=t@example.com", *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "src").mkdir()
    (repo / "docs/plans").mkdir(parents=True)
    (repo / "tests").mkdir()

    (repo / "src/core.py").write_text(
        '"""Core module."""\n'
        "def compute_score(x: int) -> int:\n"
        '    """Compute weighted score."""\n'
        "    a = x + 1\n"
        "    b = a * 2\n"
        "    c = b + 3\n"
        "    d = c + 4\n"
        "    e = d + 5\n"
        "    f = e + 6\n"
        "    g = f + 7\n"
        "    h = g + 8\n"
        "    i = h + 9\n"
        "    return i\n",
        encoding="utf-8",
    )
    (repo / "src/helper.py").write_text(
        "from src.core import compute_score\ndef run_helper(v: int) -> int:\n    return compute_score(v)\n",
        encoding="utf-8",
    )
    (repo / "tests/test_core.py").write_text(
        "from src.core import compute_score\ndef test_score():\n    assert compute_score(1) > 0\n",
        encoding="utf-8",
    )
    (repo / "docs/plans/plan01_core.md").write_text(
        "# Plan 01 Core\n**Status:** ACTIVE\n\nCovers `src/core.py`, `helper.py`, `src/removed.py`, and `missing_file.py`.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "feat: initial core\n\nDirective: Keep compute_score deterministic.\nPlan: Plan 01",
    )

    # Co-change commits + churn on src/core.py
    for i in range(3):
        (repo / "src/core.py").write_text(
            (repo / "src/core.py").read_text(encoding="utf-8") + f"\n# rev {i}\n", encoding="utf-8"
        )
        (repo / "src/helper.py").write_text(
            (repo / "src/helper.py").read_text(encoding="utf-8") + f"\n# rev {i}\n", encoding="utf-8"
        )
        _git(repo, "add", ".")
        _git(repo, "commit", "-m", f"fix: refine core score rev {i}\n\nDetailed note paragraph {i}.")
    return repo


def test_engine_code_history_and_governance_branches(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "idx.db"

    # Empty repo_map before sync in read_only=False auto-syncs; test empty on empty dir first
    empty_dir = tmp_path / "empty_proj"
    empty_dir.mkdir()
    with LoreEngine(empty_dir, db_path=tmp_path / "empty.db") as empty_eng:
        assert empty_eng.repo_map()["status"] == "empty"
        assert empty_eng.audit_stale_docs()["status"] == "empty"
        assert empty_eng.build_timeline()["status"] == "empty"

    # Non-git directory discovery fallback (rglob)
    nongit = tmp_path / "nongit"
    nongit.mkdir()
    (nongit / ".git_ignored_dir").mkdir()
    (nongit / "node_modules").mkdir()
    (nongit / "node_modules/skip.js").write_text("function skip() {}\n", encoding="utf-8")
    (nongit / "main.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
    with LoreEngine(nongit, db_path=tmp_path / "nongit.db") as ng_eng:
        sync_res = ng_eng.sync(incremental=False)
        assert sync_res["status"] == "ok" and sync_res["data"]["files_parsed"] == 1
        # Delete main.py and re-sync incrementally -> removed branch
        (nongit / "main.py").unlink()
        sync_rm = ng_eng.sync(incremental=True)
        assert sync_rm["data"]["files_removed"] == 1

    with LoreEngine(repo, db_path=db) as eng:
        assert eng.sync(incremental=False)["status"] == "ok"

        # repo_map with query seed & tight max_tokens truncation
        rm = eng.repo_map(query="compute_score", max_tokens=60)
        assert rm["status"] == "ok" and rm["truncated"] is True

        # locate error & pagination branches
        assert eng.locate(query="   ")["error_code"] == "EMPTY_QUERY"
        assert eng.locate(query="core", scope="bogus")["error_code"] == "INVALID_SCOPE"
        assert eng.locate(query="zzzz_no_such_symbol_zzzz")["status"] == "empty"
        loc_trunc = eng.locate(query="core", scope="all", max_tokens=60)
        assert loc_trunc["status"] == "ok" and loc_trunc["next_cursor"] is not None

        # read_symbol error, missing target, skeleton >12 lines, and oversized trim
        assert eng.read_symbol(targets=[])["error_code"] == "NO_TARGETS"
        assert eng.read_symbol(targets=["src/core.py"], mode="bogus")["error_code"] == "INVALID_MODE"
        assert eng.read_symbol(targets=["no_such_symbol"])["status"] == "empty"
        rd_range = eng.read_symbol(targets=["src/core.py:2-15"], mode="skeleton", max_tokens=2000)
        assert "omitted in skeleton mode" in rd_range["data"]["items"][0]["content"]
        rd_trim = eng.read_symbol(targets=["src/core.py"], mode="body", max_tokens=30)
        assert rd_trim["truncated"] is True

        # trace_graph invalid direction, tests direction, empty result
        assert eng.trace_graph(target="src/core.py", direction="bogus")["error_code"] == "INVALID_DIRECTION"
        assert eng.trace_graph(target="does_not_exist.py")["status"] == "empty"
        tr_tests = eng.trace_graph(target="src/core.py", direction="tests", depth=2)
        assert tr_tests["status"] == "ok"

        # explain_why symbol resolution & empty target
        assert eng.explain_why(target="compute_score")["status"] == "ok"
        assert eng.explain_why(target="nonexistent_xyz.py")["status"] == "empty"

        # co_change_impact clean tree -> empty; explicit target -> ok
        assert eng.co_change_impact(target="working_tree")["status"] == "empty"
        imp = eng.co_change_impact(target="src/core.py", max_tokens=60)
        assert imp["status"] == "ok"

        # search_history error, fixes-only, path_glob, since, doc hit, empty
        assert eng.search_history(query="")["error_code"] == "EMPTY_QUERY"
        assert eng.search_history(query="core", path_glob="no_match/*")["status"] == "empty"
        assert eng.search_history(query="core", only_fixes_or_reverts=True)["status"] == "ok"
        assert eng.search_history(query="Plan 01", since="2020-01-01")["status"] == "ok"
        assert eng.search_history(query="Plan 01", since="2099-01-01")["status"] == "empty"

        # record_decision validation, write_adr_file, supersedes -> locates SUPERSEDED doc penalty
        assert (
            eng.record_decision(title="", rationale="x", affected_targets=["src/core.py"])["error_code"]
            == "INVALID_INPUT"
        )
        dec = eng.record_decision(
            title="Use deterministic scoring",
            rationale="Guarantees repeatable evaluations.",
            affected_targets=["src/core.py"],
            rejected_alternatives=["Random sampling"],
            supersedes_path="docs/plans/plan01_core.md",
            write_adr_file=True,
        )
        assert dec["status"] == "ok" and (repo / dec["data"]["decision_path"]).is_file()
        loc_doc = eng.locate(query="Plan 01 Core", scope="docs")
        assert any(h.get("doc_status") == "SUPERSEDED" for h in loc_doc["data"]["hits"])

        # audit_stale_docs on newly added active doc with missing + churned refs
        (repo / "docs/plans/plan02_active.md").write_text(
            "# Plan 02\n**Status:** ACTIVE\nRefers to `src/core.py`, `helper.py`, `src/gone.py`, `orphan.py`.\n",
            encoding="utf-8",
        )
        _git(repo, "add", "docs/plans/plan02_active.md")
        _git(repo, "commit", "-m", "docs: add plan 02")
        eng.sync(incremental=True)
        stale = eng.audit_stale_docs(min_churn=1)
        assert stale["status"] == "ok" and stale["data"]["stale_docs"][0]["missing_refs"]

        # draft_lore empty staged diff, working-tree diff with untouched companion, and commit_sha
        assert eng.draft_lore(staged=True)["status"] == "empty"
        (repo / "src/core.py").write_text(
            (repo / "src/core.py").read_text(encoding="utf-8") + "\ndef extra_fn():\n    return 2\n",
            encoding="utf-8",
        )
        dl = eng.draft_lore(staged=False)
        assert dl["status"] == "ok" and "extra_fn" in dl["data"]["symbols_added"]
        # Dirty file shows up in repo_map
        rm_dirty = eng.repo_map()
        assert rm_dirty["freshness"] == "dirty_overlay"

        # import_prs error branches + dict/reviews/files import
        assert eng.import_prs(json_path=tmp_path / "nope.json")["error_code"] == "FILE_NOT_FOUND"
        bad_json = tmp_path / "bad.json"
        bad_json.write_text("{invalid", encoding="utf-8")
        assert eng.import_prs(json_path=bad_json)["error_code"] == "INVALID_JSON"
        bad_schema = tmp_path / "schema.json"
        bad_schema.write_text('"just-a-string"', encoding="utf-8")
        assert eng.import_prs(json_path=bad_schema)["error_code"] == "INVALID_SCHEMA"
        empty_prs = tmp_path / "empty_prs.json"
        empty_prs.write_text(json.dumps([{"no_number": True}]), encoding="utf-8")
        assert eng.import_prs(json_path=empty_prs)["status"] == "empty"
        good_pr = tmp_path / "pr.json"
        good_pr.write_text(
            json.dumps(
                {
                    "number": 12,
                    "title": "Harden scoring",
                    "body": "Improves stability.",
                    "state": "MERGED",
                    "mergedAt": "2026-01-10T00:00:00Z",
                    "reviews": [{"author": {"login": "alice"}, "body": "LGTM"}],
                    "comments": [{"user": "bob", "body": "Nice catch"}],
                    "files": [{"path": "src/core.py"}, "src/helper.py"],
                }
            ),
            encoding="utf-8",
        )
        imp_pr = eng.import_prs(json_path=good_pr)
        assert imp_pr["status"] == "ok" and imp_pr["data"]["imported"] == 1

    # Read-only engine blocks sync, record_decision, import_prs
    with LoreEngine(repo, db_path=db, read_only=True) as ro_eng:
        assert ro_eng.sync()["error_code"] == "READ_ONLY"
        assert (
            ro_eng.record_decision(title="t", rationale="r", affected_targets=["a"])["error_code"]
            == "READ_ONLY"
        )
        assert ro_eng.import_prs(json_path=good_pr)["error_code"] == "READ_ONLY"


def test_cli_and_mcp_tool_invocations(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "cli.db"
    runner = CliRunner()

    # Sync quiet + status JSON + stale + hooks (existing non-lore hook + async + error on non-git)
    assert runner.invoke(cli_main, ["--repo", str(repo), "--db", str(db), "sync", "--quiet"]).exit_code == 0
    st_json = runner.invoke(cli_main, ["--repo", str(repo), "--db", str(db), "--json", "status"])
    assert st_json.exit_code == 0 and json.loads(st_json.output)["files"] >= 3
    assert runner.invoke(cli_main, ["--repo", str(repo), "--db", str(db), "stale"]).exit_code == 0

    # Pre-existing custom post-commit hook preserved when installing hooks
    hook_file = repo / ".git/hooks/post-commit"
    hook_file.write_text("#!/bin/sh\necho custom-hook\n", encoding="utf-8")
    assert runner.invoke(cli_main, ["--repo", str(repo), "install-hooks", "--async"]).exit_code == 0
    assert "custom-hook" in hook_file.read_text(encoding="utf-8")
    assert "nohup" in hook_file.read_text(encoding="utf-8")
    # Re-installing replaces block cleanly
    assert runner.invoke(cli_main, ["--repo", str(repo), "install-hooks"]).exit_code == 0
    assert "nohup" not in hook_file.read_text(encoding="utf-8")

    # install-hooks on non-git directory exits 1
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    assert runner.invoke(cli_main, ["--repo", str(non_git), "install-hooks"]).exit_code == 1

    # Invoke every registered MCP tool directly via MCPServer._tool_manager (covers mcp_server.py tool wrappers!)
    mcp_rw = create_mcp_server(repo, db_path=db, read_only=False)
    tools = {t.name: t.fn for t in mcp_rw._tool_manager.list_tools()}
    assert tools["repo_status"]()["status"] == "ok"
    assert tools["repo_map"](focus_paths=["src"])["status"] == "ok"
    assert tools["locate"](query="compute_score")["status"] == "ok"
    assert tools["read_symbol"](targets=["src/core.py"])["status"] == "ok"
    assert tools["trace_graph"](target="src/core.py")["status"] == "ok"
    assert tools["explain_why"](target="src/core.py")["status"] == "ok"
    assert tools["co_change_impact"](target="src/core.py")["status"] == "ok"
    assert tools["search_history"](query="core")["status"] == "ok"
    assert tools["audit_stale_docs"](min_churn=1)["status"] in ("ok", "empty")
    assert tools["draft_lore"](staged=False)["status"] in ("ok", "empty")
    assert tools["build_timeline"](target="src")["status"] == "ok"
    assert (
        tools["record_decision"](
            title="MCP Decision", rationale="Recorded via MCP test.", affected_targets=["src/core.py"]
        )["status"]
        == "ok"
    )
