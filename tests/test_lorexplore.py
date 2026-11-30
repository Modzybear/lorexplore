"""Comprehensive unit & integration tests for lorexplore v0.1."""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from lorexplore.cli import main as cli_main
from lorexplore.engine import LoreEngine
from lorexplore.mcp_server import create_mcp_server
from lorexplore.models import RequestContext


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


@pytest.fixture()
def sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "demo_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    # Commit 1: Initial core kernel + config + plan01
    (repo / "kernel").mkdir()
    (repo / "kernel" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "kernel" / "policy.py").write_text(
        '''"""Core rate-limit policy module."""

MAX_BURST = 100.0


class PolicyEnvelope:
    """Bounded runtime policy."""

    def validate(self, value: float) -> bool:
        return 0.0 <= value <= MAX_BURST


def evaluate_policy(value: float) -> bool:
    """Evaluate bounded policy guard."""
    return PolicyEnvelope().validate(value)
''',
        encoding="utf-8",
    )
    (repo / "config.yml").write_text("policy_mode: token_bucket\n", encoding="utf-8")
    (repo / "docs" / "implementation_plans").mkdir(parents=True)
    (repo / "docs" / "implementation_plans" / "plan01_legacy_policy.md").write_text(
        "# Plan 01: Legacy Fixed Policy\n\n**Status:** ACTIVE\n\nUses legacy fixed policy on `kernel/policy.py`.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial policy kernel and plan01")

    # Commit 2: Coupled change to kernel/policy.py + config.yml + test with Lore trailers
    (repo / "tests").mkdir()
    (repo / "tests" / "test_policy.py").write_text(
        """from kernel.policy import evaluate_policy


def test_evaluate_policy():
    assert evaluate_policy(50.0) is True
""",
        encoding="utf-8",
    )
    (repo / "kernel" / "policy.py").write_text(
        '''"""Core rate-limit policy module (token bucket enforced)."""

MAX_BURST = 75.0


class PolicyEnvelope:
    """Bounded runtime policy."""

    def validate(self, value: float) -> bool:
        return 0.0 <= value <= MAX_BURST


def evaluate_policy(value: float) -> bool:
    """Evaluate bounded policy guard."""
    return PolicyEnvelope().validate(value)
''',
        encoding="utf-8",
    )
    (repo / "config.yml").write_text("policy_mode: token_bucket\nmax_burst: 75\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "fix(policy): tighten MAX_BURST for token bucket (#12)\n\n"
        "Plan: Plan 02\n"
        "Directive: Enforce token_bucket only; never re-enable legacy fixed policy.\n"
        "Rejected: Dynamic unlimited burst cap.",
    )

    # Commit 3: Plan 02 supersedes Plan 01
    (repo / "docs" / "implementation_plans" / "plan02_token_bucket.md").write_text(
        "# Plan 02: Token Bucket Enforcement\n\n"
        "**Status:** ACTIVE\n"
        "Supersedes: Plan 01\n\n"
        "Enforces token_bucket inside `kernel/policy.py` and `config.yml`.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "docs(plan02): supersede Plan 01 with Token Bucket")

    # Commit 4: Bulk formatting commit (>30 files) — must be excluded from pairwise co_change!
    bulk_dir = repo / "bulk_generated"
    bulk_dir.mkdir()
    for i in range(34):
        (bulk_dir / f"mod_{i}.py").write_text(f"VAL_{i} = {i}\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "chore: bulk formatting sweep across 34 files")

    return repo


def test_sync_incremental_and_bulk_cochange_filter(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "idx.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        r1 = eng.sync(incremental=False)
        assert r1["status"] == "ok"
        assert r1["data"]["commits_inserted"] == 4
        assert r1["data"]["supersessions_linked"] >= 1

        # Incremental sync with no changes skips all files
        r2 = eng.sync(incremental=True)
        assert r2["status"] == "ok"
        assert r2["data"]["files_parsed"] == 0
        assert r2["data"]["commits_inserted"] == 0

        # Bulk commit (>30 files) must NOT pollute co_change
        bulk_cc = eng.store.get_co_changes("bulk_generated/mod_0.py")
        assert bulk_cc == []

        # Genuine 3-file coupled commit MUST appear in co_change
        policy_cc = eng.store.get_co_changes("kernel/policy.py")
        companions = {c["companion_path"] for c in policy_cc}
        assert "config.yml" in companions
        assert "tests/test_policy.py" in companions


def test_bitemporal_supersession_and_explain_why(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "idx.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)
        why = eng.explain_why(target="kernel/policy.py")
        assert why["status"] == "ok"
        commits = why["data"]["commits"]
        assert any("LORE" in c["badges"] for c in commits)
        lore_commit = next(c for c in commits if "LORE" in c["badges"])
        assert "Directive" in lore_commit["lore_trailers"]
        assert "Rejected" in lore_commit["lore_trailers"]
        assert lore_commit["pr"] == 12

        # Plan 01 must be marked SUPERSEDED by Plan 02
        plan01 = eng.store.get_doc_by_path("docs/implementation_plans/plan01_legacy_policy.md")
        assert plan01 is not None
        assert plan01["status"] == "SUPERSEDED"
        assert plan01["superseded_by_path"] == "docs/implementation_plans/plan02_token_bucket.md"


def test_dirty_working_tree_overlay_and_impact(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "idx.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # Uncommitted edit introducing a brand new function (no sync called!)
        policy_file = sample_repo / "kernel" / "policy.py"
        policy_file.write_text(
            policy_file.read_text(encoding="utf-8")
            + "\ndef brand_new_uncommitted_guard(x: int) -> bool:\n    return x > 0\n",
            encoding="utf-8",
        )

        # locate MUST find the uncommitted function via dirty-tree overlay
        loc = eng.locate(query="brand_new_uncommitted_guard", scope="code")
        assert loc["status"] == "ok"
        assert loc["freshness"] == "dirty_overlay"
        assert any("brand_new_uncommitted_guard" in h["fqname"] for h in loc["data"]["hits"])
        assert any(h["dirty"] is True for h in loc["data"]["hits"])

        # co_change_impact(working_tree) surfaces implicit config.yml + static test_policy.py
        imp = eng.co_change_impact(target="working_tree")
        assert imp["status"] == "ok"
        assert imp["freshness"] == "dirty_overlay"
        temporal_paths = {t["path"] for t in imp["data"]["temporal_companions"]}
        assert "config.yml" in temporal_paths
        static_paths = {s["path"] for s in imp["data"]["static_dependents"]}
        assert "tests/test_policy.py" in static_paths


def test_repo_map_read_trace_history_and_record_decision(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "idx.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # 1. repo_map with tight token budget
        rm = eng.repo_map(focus_paths=["kernel/"], max_tokens=250)
        assert rm["status"] == "ok"
        assert rm["data"]["files"][0]["path"].startswith("kernel/")
        assert rm["estimated_tokens"] <= 260

        # 2. read_symbol skeleton vs body
        skel = eng.read_symbol(targets=["kernel/policy.py"], mode="skeleton")
        assert skel["status"] == "ok"
        assert "def evaluate_policy" in skel["data"]["items"][0]["content"]

        # 3. trace_graph finds test caller
        tr = eng.trace_graph(target="kernel/policy.py", direction="tests", depth=2)
        assert tr["status"] == "ok"
        assert any("test_policy.py" in e["src_file"] for e in tr["data"]["edges"])

        # 4. search_history with fixes-only filter
        hist = eng.search_history(query="token_bucket", only_fixes_or_reverts=True)
        assert hist["status"] == "ok"
        assert all(m.get("is_fix") or m.get("is_revert") for m in hist["data"]["matches"])

        # 5. record_decision + bi-temporal supersession
        dec = eng.record_decision(
            title="Freeze Token Bucket Constants",
            rationale="Prevents silent runtime policy drift.",
            affected_targets=["kernel/policy.py"],
            rejected_alternatives=["Runtime monkey-patching"],
            supersedes_path="docs/implementation_plans/plan02_token_bucket.md",
            write_adr_file=True,
        )
        assert dec["status"] == "ok"
        assert dec["data"]["wrote_file"] is True
        assert "Directive:" in dec["data"]["lore_trailers"]
        assert (sample_repo / dec["data"]["decision_path"]).is_file()

        # 6. 3-way error vs empty semantics
        err = eng.locate(query="   ")
        assert err["status"] == "error"
        assert err["error_code"] == "EMPTY_QUERY"
        empty = eng.locate(query="zzzz_definitely_nonexistent_token_999")
        assert empty["status"] == "empty"


def test_read_only_enforcement_and_mcp_tool_surface(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "idx.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

    # Read-only engine blocks mutations
    with LoreEngine(sample_repo, db_path=db, read_only=True) as ro_eng:
        res = ro_eng.record_decision(
            RequestContext(read_only=True),
            title="Blocked",
            rationale="Should fail",
            affected_targets=["kernel/policy.py"],
        )
        assert res["status"] == "error"
        assert res["error_code"] == "READ_ONLY"

    # MCP server exposes 12 tools normally and 11 in --read-only mode
    rw_mcp = create_mcp_server(sample_repo, db_path=db, read_only=False)
    ro_mcp = create_mcp_server(sample_repo, db_path=db, read_only=True)

    async def _list_names(server):
        tools = await server.list_tools()
        return {t.name for t in tools}

    rw_names = asyncio.run(_list_names(rw_mcp))
    ro_names = asyncio.run(_list_names(ro_mcp))
    assert len(rw_names) == 12
    assert "record_decision" in rw_names
    assert "audit_stale_docs" in rw_names
    assert "build_timeline" in rw_names
    assert "draft_lore" in rw_names
    assert "repo_status" in rw_names
    assert len(ro_names) == 11
    assert "record_decision" not in ro_names
    assert "audit_stale_docs" in ro_names
    assert "build_timeline" in ro_names
    assert "draft_lore" in ro_names
    assert "repo_status" in ro_names


def test_cli_json_parity(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "cli.db"
    runner = CliRunner()
    res_sync = runner.invoke(cli_main, ["--repo", str(sample_repo), "--db", str(db), "--json", "sync"])
    assert res_sync.exit_code == 0, res_sync.output
    data = json.loads(res_sync.output)
    assert data["status"] == "ok"

    res_why = runner.invoke(
        cli_main,
        ["--repo", str(sample_repo), "--db", str(db), "--json", "why", "kernel/policy.py"],
    )
    assert res_why.exit_code == 0, res_why.output
    why_data = json.loads(res_why.output)
    assert why_data["status"] == "ok"
    assert len(why_data["data"]["commits"]) >= 2


def test_lazy_imports_and_acronym_fts_precision(sample_repo: Path, tmp_path: Path) -> None:
    # Add a lazy function-scoped import + a decoy file ("astronomy_notes.md")
    (sample_repo / "tests" / "test_lazy_import.py").write_text(
        """def test_ast_purity_guard():
    from kernel.policy import evaluate_policy
    assert evaluate_policy(10.0)
""",
        encoding="utf-8",
    )
    (sample_repo / "docs" / "astronomy_notes.md").write_text(
        "# Astronomy Notes\n\n## Astronomy Review\n\nUnrelated astronomy feedback.\n",
        encoding="utf-8",
    )
    _git(sample_repo, "add", ".")
    _git(sample_repo, "commit", "-m", "test: add lazy import and astronomy decoy")

    db = tmp_path / "precision.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # Lazy import inside test_ast_purity_guard must be captured by trace_graph
        tr = eng.trace_graph(target="kernel/policy.py", direction="callers", depth=2)
        assert tr["status"] == "ok"
        assert any("test_lazy_import.py" in e["src_file"] for e in tr["data"]["edges"])

        # Short acronym "ast" must match "ast purity" (test_ast_purity_guard), NOT "astronomy_notes.md"
        loc = eng.locate(query="ast purity", scope="code")
        assert loc["status"] == "ok"
        top = loc["data"]["hits"][0]
        assert "test_ast_purity_guard" in top["fqname"]
        assert "astronomy" not in top["location"]


def test_install_hooks_sync_mode_and_idempotency(sample_repo: Path) -> None:
    runner = CliRunner()
    r1 = runner.invoke(cli_main, ["--repo", str(sample_repo), "install-hooks"])
    assert r1.exit_code == 0, r1.output
    assert "sync (|| true)" in r1.output

    hook = sample_repo / ".git" / "hooks" / "post-commit"
    text1 = hook.read_text(encoding="utf-8")
    assert text1.startswith("#!/bin/sh\n")
    assert "sync --quiet >/dev/null 2>&1 || true" in text1
    assert text1.count("# lorexplore-incremental-sync") == 1

    # Re-running install-hooks upgrades cleanly in place without duplication
    r2 = runner.invoke(cli_main, ["--repo", str(sample_repo), "install-hooks", "--async"])
    assert r2.exit_code == 0, r2.output
    text2 = hook.read_text(encoding="utf-8")
    assert "nohup" in text2
    assert text2.count("# lorexplore-incremental-sync") == 1


def test_refactor_rename_lineage_symbol_deletion_and_stale_audit(sample_repo: Path, tmp_path: Path) -> None:
    # 1. Add a helper file + a legacy function coupled to kernel/policy.py
    (sample_repo / "kernel" / "old_helper.py").write_text("def helper():\n    return 1\n", encoding="utf-8")
    policy_p = sample_repo / "kernel" / "policy.py"
    policy_p.write_text(
        policy_p.read_text(encoding="utf-8") + "\ndef legacy_guard_v1():\n    return False\n",
        encoding="utf-8",
    )
    _git(sample_repo, "add", ".")
    _git(sample_repo, "commit", "-m", "feat: add old helper and legacy guard")

    # 2. Delete legacy_guard_v1() AND delete old_helper.py with a vague commit message ("cleanup")
    cleaned = policy_p.read_text(encoding="utf-8").replace(
        "\ndef legacy_guard_v1():\n    return False\n", "\n"
    )
    policy_p.write_text(cleaned, encoding="utf-8")
    (sample_repo / "kernel" / "old_helper.py").unlink()
    _git(sample_repo, "add", "-A")
    _git(sample_repo, "commit", "-m", "chore: cleanup")

    # 3. Rename kernel/policy.py -> kernel/policy_v2.py via git mv
    _git(sample_repo, "mv", "kernel/policy.py", "kernel/policy_v2.py")
    _git(sample_repo, "commit", "-m", "refactor: rename policy module to policy_v2")

    db = tmp_path / "refactor.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # A. Rename lineage: explain_why on policy_v2 follows back to pre-rename Lore commit!
        why = eng.explain_why(target="kernel/policy_v2.py", max_commits=10)
        assert why["status"] == "ok"
        assert "kernel/policy.py" in why["data"]["lineage"]
        assert any("LORE" in c["badges"] for c in why["data"]["commits"])
        # Deleted co-changed companion is preserved in archaeology with deleted=True
        deleted_cc = [c for c in why["data"]["co_changes"] if c["path"] == "kernel/old_helper.py"]
        assert deleted_cc and deleted_cc[0].get("deleted") is True

        # B. Deleted companion MUST be excluded from active pre-edit co_change_impact blast radius!
        imp = eng.co_change_impact(target="kernel/policy_v2.py")
        assert imp["status"] == "ok"
        imp_paths = {t["path"] for t in imp["data"]["temporal_companions"]}
        assert "kernel/old_helper.py" not in imp_paths
        assert "config.yml" in imp_paths

        # C. Deleted symbol `legacy_guard_v1` found via commit_symbols despite vague "chore: cleanup" msg!
        hist = eng.search_history(query="legacy_guard_v1")
        assert hist["status"] == "ok"
        assert any(m["subject"] == "chore: cleanup" for m in hist["data"]["matches"])
        assert any(
            sc["symbol"] == "legacy_guard_v1" and sc["op"] == "DELETED"
            for sc in why["data"]["symbol_changes"]
        )

        # D. Stale doc audit flags plan02_token_bucket.md because kernel/policy.py was moved away!
        stale = eng.audit_stale_docs(min_churn=1)
        assert stale["status"] == "ok"
        plan02_flag = [
            d
            for d in stale["data"]["stale_docs"]
            if d["path"] == "docs/implementation_plans/plan02_token_bucket.md"
        ]
        assert plan02_flag and plan02_flag[0]["severity"] == "HIGH"
        assert "kernel/policy.py" in plan02_flag[0]["missing_refs"]


def test_draft_lore_timeline_and_import_prs(sample_repo: Path, tmp_path: Path) -> None:
    db = tmp_path / "lifecycle.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

        # 1. Stage an edit to kernel/policy.py WITHOUT touching co-changed config.yml
        policy_p = sample_repo / "kernel" / "policy.py"
        policy_p.write_text(
            policy_p.read_text(encoding="utf-8")
            + "\ndef enforce_daily_cap(count: float) -> bool:\n    return count <= 50.0\n",
            encoding="utf-8",
        )
        _git(sample_repo, "add", "kernel/policy.py")

        draft = eng.draft_lore(staged=True)
        assert draft["status"] == "ok"
        d = draft["data"]
        assert "enforce_daily_cap" in d["symbols_added"]
        assert any("token_bucket" in dr for dr in d["prior_directives_to_respect"])
        assert any(cc["path"] == "config.yml" for cc in d["untouched_co_change_companions"])
        assert "Directive:" in d["lore_template"]
        assert "Plan: Plan 02" in d["lore_template"]

        # 2. Build chronological timeline
        tl = eng.build_timeline(target="kernel/", max_commits=10)
        assert tl["status"] == "ok"
        events = tl["data"]["events"]
        assert len(events) >= 2
        assert any("LORE" in ev["badges"] for ev in events)

        # 3. Import offline PR review JSON and verify searchability
        pr_json = tmp_path / "prs.json"
        pr_json.write_text(
            json.dumps(
                [
                    {
                        "number": 12,
                        "title": "Tighten Token Bucket Burst Guard",
                        "state": "MERGED",
                        "body": "Locks MAX_BURST to 75 for RFC 6585 safety.",
                        "mergedAt": "2026-11-28T12:00:00Z",
                        "files": [{"path": "kernel/policy.py"}, {"path": "config.yml"}],
                        "reviews": [
                            {"author": {"login": "reviewer1"}, "body": "Confirmed zero legacy fallback path."}
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        imp_res = eng.import_prs(json_path=pr_json)
        assert imp_res["status"] == "ok"
        assert imp_res["data"]["imported"] == 1

        hist = eng.search_history(query="reviewer1 legacy fallback")
        assert hist["status"] == "ok"
        assert any(m.get("path") == "pr/#12" for m in hist["data"]["matches"])


def test_official_mcp_server_and_dns_rebinding_guard(sample_repo: Path, tmp_path: Path) -> None:
    from mcp.server import MCPServer
    from mcp.server.transport_security import TransportSecurityMiddleware
    from starlette.requests import Request

    from lorexplore.mcp_server import build_transport_security

    db = tmp_path / "mcp_guard.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

    srv = create_mcp_server(sample_repo, db_path=db, read_only=True)
    assert isinstance(srv, MCPServer)

    sec = build_transport_security("127.0.0.1", 8770)
    assert sec.enable_dns_rebinding_protection is True
    mw = TransportSecurityMiddleware(sec)

    def _make_req(headers: list[tuple[bytes, bytes]]) -> Request:
        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/mcp",
                "headers": headers,
                "query_string": b"",
            }
        )

    ok_req = _make_req(
        [
            (b"content-type", b"application/json"),
            (b"host", b"127.0.0.1:8770"),
            (b"origin", b"http://127.0.0.1:8770"),
        ]
    )
    assert asyncio.run(mw.validate_request(ok_req, is_post=True)) is None

    evil_origin_req = _make_req(
        [
            (b"content-type", b"application/json"),
            (b"host", b"127.0.0.1:8770"),
            (b"origin", b"https://evil.example"),
        ]
    )
    evil_origin_resp = asyncio.run(mw.validate_request(evil_origin_req, is_post=True))
    assert evil_origin_resp is not None and evil_origin_resp.status_code == 403

    evil_host_req = _make_req(
        [
            (b"content-type", b"application/json"),
            (b"host", b"evil.example"),
        ]
    )
    evil_host_resp = asyncio.run(mw.validate_request(evil_host_req, is_post=True))
    assert evil_host_resp is not None and evil_host_resp.status_code == 421


def test_cli_lazy_group_defers_heavy_imports() -> None:
    import sys

    code = (
        "import sys; "
        "from click.testing import CliRunner; "
        "from lorexplore.cli import main; "
        "r = CliRunner().invoke(main, ['--help']); "
        "assert r.exit_code == 0 and 'serve' in r.output; "
        "r2 = CliRunner().invoke(main, ['--version']); "
        "assert r2.exit_code == 0 and 'lorexplore' in r2.output; "
        "assert 'mcp' not in sys.modules, 'mcp eagerly imported!'; "
        "assert 'fastmcp' not in sys.modules, 'fastmcp eagerly imported!'; "
        "assert 'lorexplore.engine' not in sys.modules, 'engine eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_sqlite_pragmas_user_version_and_corruption_auto_rebuild(sample_repo: Path, tmp_path: Path) -> None:
    from lorexplore.store import SCHEMA_VERSION, SQLiteStore

    db = tmp_path / "hardened.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)
        assert eng.store.get_user_version() == SCHEMA_VERSION
        assert eng.store.quick_check() is True
        cache_sz = eng.store.conn.execute("PRAGMA cache_size;").fetchone()[0]
        mmap_sz = eng.store.conn.execute("PRAGMA mmap_size;").fetchone()[0]
        assert int(cache_sz) == -64000
        assert int(mmap_sz) == 0

    # Intentionally corrupt the SQLite database file and verify atomic self-healing rebuild
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"NOT A VALID SQLITE DATABASE HEADER" * 200)
    store = SQLiteStore(corrupt_db, read_only=False)
    try:
        assert store.rebuilt_from_corruption is True
        assert store.quick_check() is True
        assert store.get_user_version() == SCHEMA_VERSION
    finally:
        store.close()

    with LoreEngine(sample_repo, db_path=corrupt_db) as eng:
        res = eng.sync(incremental=False)
        assert res["status"] == "ok"
        assert res["data"]["commits_inserted"] == 4


def test_git_hardening_unicode_paths_and_sanitized_env(
    sample_repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Add non-ASCII + space filename, commit, rename, and leave dirty edit
    (sample_repo / "café notes.py").write_text("def cafe_guard():\n    return True\n", encoding="utf-8")
    _git(sample_repo, "add", "café notes.py")
    _git(sample_repo, "commit", "-m", "feat: add unicode spaced file")

    _git(sample_repo, "mv", "café notes.py", "café renamed.py")
    _git(sample_repo, "commit", "-m", "refactor: rename unicode spaced file")

    # Poison GIT_DIR / GIT_WORK_TREE as git hooks do for external repos
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "bogus_git_dir"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "bogus_work_tree"))
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "bogus_index"))

    db = tmp_path / "unicode.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        res = eng.sync(incremental=False)
        assert res["status"] == "ok"
        assert res["data"]["commits_inserted"] == 6

        why = eng.explain_why(target="café renamed.py")
        assert why["status"] == "ok"
        assert "café notes.py" in why["data"]["lineage"]

        # Uncommitted edit on unicode spaced file must be caught cleanly via `status -z`
        (sample_repo / "café renamed.py").write_text(
            "def cafe_guard():\n    return True\n\ndef cafe_dirty_fn():\n    return 42\n",
            encoding="utf-8",
        )
        loc = eng.locate(query="cafe_dirty_fn", scope="code")
        assert loc["status"] == "ok"
        assert loc["freshness"] == "dirty_overlay"
        assert any("café renamed.py" in h["location"] for h in loc["data"]["hits"])


def test_cli_markdown_subcommands_end_to_end(sample_repo: Path, tmp_path: Path) -> None:
    """Exercise every CLI command's default Markdown output and lazy package exports."""
    import lorexplore

    assert lorexplore.LoreEngine is LoreEngine
    assert lorexplore.RequestContext is RequestContext

    db = tmp_path / "cli_md.db"
    runner = CliRunner()
    base = ["--repo", str(sample_repo), "--db", str(db)]

    for args in (
        ["sync"],
        ["status"],
        ["map", "--focus", "kernel/"],
        ["locate", "token_bucket"],
        ["read", "kernel/policy.py", "--mode", "skeleton"],
        ["read", "kernel/policy.py:1-15", "--mode", "body"],
        ["trace", "kernel/policy.py", "--direction", "both"],
        ["why", "kernel/policy.py"],
        ["impact", "kernel/policy.py"],
        ["history", "token_bucket"],
        ["stale", "--min-churn", "1"],
        ["timeline", "--target", "kernel/"],
        ["draft-lore", "--commit", "HEAD"],
        ["serve", "--help"],
        [
            "decide",
            "--title",
            "Pin Burst Cap",
            "--rationale",
            "Safety bound",
            "--target",
            "kernel/policy.py",
            "--rejected",
            "No cap",
        ],
    ):
        res = runner.invoke(cli_main, [*base, *args])
        assert res.exit_code == 0, f"{args} failed: {res.output}"
        assert res.output.strip() != ""


def test_mcp_server_all_tool_wrappers_callable(sample_repo: Path, tmp_path: Path) -> None:
    """Invoke every registered official MCPServer tool wrapper end-to-end."""
    db = tmp_path / "mcp_calls.db"
    with LoreEngine(sample_repo, db_path=db) as eng:
        eng.sync(incremental=False)

    srv = create_mcp_server(sample_repo, db_path=db, read_only=False)

    async def _exercise() -> None:
        for tool_name, payload in (
            ("repo_map", {"focus_paths": ["kernel/"], "max_tokens": 500}),
            ("locate", {"query": "token_bucket", "scope": "all"}),
            ("read_symbol", {"targets": ["kernel/policy.py", "evaluate_policy"], "mode": "body"}),
            ("trace_graph", {"target": "kernel/policy.py", "direction": "both", "depth": 2}),
            ("explain_why", {"target": "kernel/policy.py", "max_commits": 5}),
            ("co_change_impact", {"target": "kernel/policy.py", "depth": 2}),
            ("search_history", {"query": "token_bucket"}),
            ("audit_stale_docs", {"min_churn": 1}),
            ("build_timeline", {"target": "kernel/", "max_commits": 10}),
            (
                "record_decision",
                {
                    "title": "MCP Decision Test",
                    "rationale": "Verifies write tool wrapper",
                    "affected_targets": ["kernel/policy.py"],
                    "rejected_alternatives": ["None"],
                },
            ),
        ):
            out = await srv.call_tool(tool_name, payload)
            assert out is not None

    asyncio.run(_exercise())


def test_parser_skeleton_inheritance_docs_and_cli_edge_paths(sample_repo: Path, tmp_path: Path) -> None:
    """Exercise Python inheritance/kwarg skeletons, doc classifications, and CLI help/import-prs."""
    from lorexplore.parser import parse_file, render_skeleton

    py_src = '''"""Advanced policy module."""

import math as m
from pathlib import Path

LIMIT = 42


class BaseGuard:
    """Base guard class."""

    def check(self, x: int, /, scale: float = 1.0, *args: int, strict: bool = True, **kw: str) -> bool:
        """Check value."""
        return m.isfinite(scale) and x <= LIMIT


class StrictGuard(BaseGuard):
    """Derived guard."""

    async def verify(self, target: Path) -> bool:
        return self.check(1)
'''
    parsed = parse_file("kernel/advanced.py", py_src)
    assert any(e.kind == "INHERITS" and e.dst_fqname == "BaseGuard" for e in parsed.edges)
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "math" for e in parsed.edges)
    skel = render_skeleton("kernel/advanced.py", py_src)
    assert "class StrictGuard(BaseGuard):" in skel
    assert "LIMIT = ..." in skel
    assert "async def verify" in skel

    # Exercise ADR/skill/runbook doc classification & CLI import-prs + --help + --version
    (sample_repo / "docs" / "runbook.md").write_text(
        "# Ops Runbook\n\nCovers `kernel/policy.py`.\n", encoding="utf-8"
    )
    (sample_repo / ".agents" / "skills" / "demo").mkdir(parents=True)
    (sample_repo / ".agents" / "skills" / "demo" / "SKILL.md").write_text(
        "# Demo Skill\n\n**Status:** DEFERRED\n\nUses `kernel/policy.py`.\n", encoding="utf-8"
    )
    _git(sample_repo, "add", ".")
    _git(sample_repo, "commit", "-m", "docs: add runbook and deferred skill")

    db = tmp_path / "edge.db"
    runner = CliRunner()
    assert runner.invoke(cli_main, ["--help"]).exit_code == 0
    assert runner.invoke(cli_main, ["--version"]).exit_code == 0
    assert runner.invoke(cli_main, ["--repo", str(sample_repo), "--db", str(db), "sync"]).exit_code == 0

    pr_json = tmp_path / "cli_prs.json"
    pr_json.write_text(
        json.dumps([{"number": 99, "title": "CLI PR Import", "state": "MERGED", "body": "Notes"}]),
        encoding="utf-8",
    )
    res_imp = runner.invoke(
        cli_main, ["--repo", str(sample_repo), "--db", str(db), "import-prs", str(pr_json)]
    )
    assert res_imp.exit_code == 0
    assert "Imported 1 PR" in res_imp.output

    # Empty query error + empty result handling via CLI
    res_err = runner.invoke(cli_main, ["--repo", str(sample_repo), "--db", str(db), "locate", "   "])
    assert res_err.exit_code == 1
    res_empty = runner.invoke(
        cli_main, ["--repo", str(sample_repo), "--db", str(db), "locate", "zzzz_nonexistent_9999"]
    )
    assert res_empty.exit_code == 0 and "(empty)" in res_empty.output
