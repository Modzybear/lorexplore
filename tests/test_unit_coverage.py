"""Focused unit tests covering store, parser, ts_parser, git_miner, docs_miner, pagerank, cli_format & MCP."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from lorexplore import __getattr__, cli_format, docs_miner, git_miner, mcp_server, pagerank, parser, ts_parser
from lorexplore.engine.common import (
    commit_badges,
    fmt_date,
    normalize_graph_seeds,
    pack_within_budget,
    parse_since_ts,
)
from lorexplore.models import EdgeRecord, FileRecord, SymbolRecord, make_response
from lorexplore.store import SQLiteStore, default_db_path, sanitize_fts_query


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


def test_package_lazy_getattr_unknown_raises() -> None:
    with pytest.raises(AttributeError):
        __getattr__("NonExistentExport")


def test_engine_common_helpers() -> None:
    assert fmt_date(0) == "unknown"
    assert fmt_date(1_700_000_000) == "2023-11-14"
    assert parse_since_ts(None) is None
    assert parse_since_ts("1700000000") == 1_700_000_000
    assert parse_since_ts("7d") is not None
    assert parse_since_ts("2w") is not None
    assert parse_since_ts("1m") is not None
    assert parse_since_ts("2026-01-15") is not None
    assert parse_since_ts("2026-01-15T12:00:00Z") is not None
    assert parse_since_ts("not-a-date") is None

    assert commit_badges({"is_merge": 1, "is_revert": 1, "is_fix": 1}, {"Plan": ["1"]}, merge_first=True) == [
        "MERGE",
        "REVERT",
        "FIX",
        "LORE",
    ]
    assert commit_badges({"is_merge": 1}, {}, merge_first=False) == ["MERGE"]

    items = [{"k": "x" * 200}, {"k": "y" * 200}, {"k": "z" * 200}]
    packed, _used, trunc = pack_within_budget(items, used_tokens=10, max_tokens=80)
    assert len(packed) == 1 and trunc is True

    assert "pkg.sub" in normalize_graph_seeds("pkg/sub/__init__.py")
    assert "web/app" in normalize_graph_seeds("web/app.tsx")
    assert "pkg/risk" in normalize_graph_seeds("pkg/risk/guard.go")
    assert "crate::auth::policy" in normalize_graph_seeds("src/auth/policy.rs")
    assert "crate::auth" in normalize_graph_seeds("src/auth/mod.rs")
    assert "deploy.sh" in normalize_graph_seeds("scripts/deploy.sh")


def test_store_schema_paths_and_fts_sanitizer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "override.db"
    monkeypatch.setenv("LOREXPLORE_DB", str(custom))
    assert default_db_path(tmp_path) == custom.resolve()

    monkeypatch.delenv("LOREXPLORE_DB", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    p = default_db_path(tmp_path)
    assert p.parent == tmp_path / "cache" / "lorexplore"

    assert sanitize_fts_query("   ") == ""
    long_q = " ".join(f"token{i:02d}" for i in range(20))
    sanitized = sanitize_fts_query(long_q, operator="OR")
    assert sanitized.count(" OR ") == 11


def test_store_code_mixin_crud_and_recovery(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError):
        SQLiteStore(missing_db, read_only=True)

    db_path = tmp_path / "idx.db"
    store = SQLiteStore(db_path)
    store.init_schema()
    # Second call exercises user_version >= SCHEMA_VERSION fast path
    store.init_schema()

    f1 = FileRecord(path="a.py", lang="python", content_sha="aaa", loc=10)
    s1 = SymbolRecord("a.py", "a.foo", "foo", "function", "def foo()", "doc", 1, 5, "h1")
    e1 = EdgeRecord("a.foo", "a.py", "b.bar", "CALLS", "EXTRACTED")
    store.upsert_file_bundle(f1, [s1], [e1])
    # Update existing file bundle path (UPDATE branch)
    f1_v2 = FileRecord(path="a.py", lang="python", content_sha="bbb", loc=12)
    store.upsert_file_bundle(f1_v2, [s1], [e1])

    syms = store.get_symbol_by_ref("a.foo")
    assert len(syms) == 1
    by_id = store.get_symbol_by_ref(str(syms[0]["id"]))
    assert len(by_id) == 1 and by_id[0]["fqname"] == "a.foo"

    assert len(store.get_all_edges()) == 1
    assert len(store.query_edges_from("a.foo", kinds=["CALLS"])) == 1
    assert len(store.query_edges_from("a.foo")) == 1
    assert len(store.query_edges_to("b.bar", kinds=["CALLS"])) == 1
    assert len(store.query_edges_to("b.bar")) == 1

    store.update_pageranks({})
    store.update_pageranks({"a.py": 0.9})
    assert store.get_file_hashes() == {"a.py": "bbb"}
    assert store.count_commits_after("a.py", 0) == 0
    assert store.get_commit_timestamps_for_paths([]) == {}
    assert store.get_symbol_changes_for_paths([]) == []
    assert store.search_fts_code("   ") == []
    assert store.search_fts_history("   ") == []

    store.delete_files([])
    store.delete_files(["a.py"])
    assert store.get_file_hashes() == {}
    store.close()
    # Double close + checkpoint_truncate on closed store
    assert store.checkpoint_truncate() is None
    store.close()

    # Read-only mode no-ops
    ro = SQLiteStore(db_path, read_only=True)
    ro.init_schema()
    assert ro.checkpoint_truncate() is None
    assert ro.quick_check() is True
    ro.close()

    # Corrupt DB + stale sidecars -> atomic rebuild
    db_path.write_bytes(b"corrupted-not-sqlite" * 20)
    Path(f"{db_path}-wal").write_bytes(b"stale-wal")
    Path(f"{db_path}-shm").write_bytes(b"stale-shm")
    Path(f"{db_path}.tmp").write_bytes(b"old-tmp")
    rebuilt = SQLiteStore(db_path)
    assert rebuilt.rebuilt_from_corruption is True
    assert rebuilt.quick_check() is True
    rebuilt.close()


def test_docs_miner_classification_status_and_supersessions(tmp_path: Path) -> None:
    assert docs_miner.classify_doc_type("notes.txt") is None
    assert docs_miner.classify_doc_type("AGENTS.md") == "agents_md"
    assert docs_miner.classify_doc_type("skills/foo/SKILL.md") == "skill"
    assert docs_miner.classify_doc_type("README.md") == "readme"
    assert docs_miner.classify_doc_type("docs/adr/0001-init.md") == "adr"
    assert docs_miner.classify_doc_type(".lore/decisions/2026-01-01-x.md") == "decision"
    assert docs_miner.classify_doc_type("docs/plans/plan01_init.md") == "plan"
    assert docs_miner.classify_doc_type("docs/rfc/rfc01.md") == "rfc"
    assert docs_miner.classify_doc_type("docs/guide.md") == "doc"
    assert docs_miner.classify_doc_type("random/other.md") is None

    (tmp_path / "docs/plans").mkdir(parents=True)
    (tmp_path / "docs/plans/plan01_old.md").write_text(
        "# Plan 01 Old\n**Status:** Deprecated\nSuperseded by: plan02_new.md\n\n" + ("word " * 80) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/plans/plan02_new.md").write_text(
        "# Plan 02 New\n**Status:** Deferred\nSupersedes: docs/plans/plan01_old.md\nUses `src/app.py` and `src/app.py`.\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/adr").mkdir(parents=True)
    (tmp_path / "docs/adr/adr-01.md").write_text(
        "# ADR 01\nStatus: Draft\nSuperseded by: Plan 2\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/adr/adr-02.md").write_text(
        "# ADR 02\nSupersedes: adr-01.md\n\nPlain body with default active status.\n",
        encoding="utf-8",
    )
    candidates = [
        "docs/plans/plan01_old.md",
        "docs/plans/plan02_new.md",
        "docs/adr/adr-01.md",
        "docs/adr/adr-02.md",
        "docs/missing.md",
        "README.txt",
    ]
    docs, links, sups = docs_miner.mine_docs(tmp_path, candidates, {"src/app.py"})
    by_path = {d.path: d for d in docs}
    assert by_path["docs/plans/plan01_old.md"].status == "SUPERSEDED"
    assert by_path["docs/plans/plan01_old.md"].superseded_by_path == "docs/plans/plan02_new.md"
    assert by_path["docs/plans/plan02_new.md"].status == "DEFERRED"
    assert by_path["docs/adr/adr-01.md"].status == "SUPERSEDED"
    assert by_path["docs/adr/adr-01.md"].superseded_by_path == "docs/plans/plan02_new.md"
    assert by_path["docs/adr/adr-02.md"].status == "ACTIVE"
    assert ("docs/plans/plan01_old.md", "docs/plans/plan02_new.md") in sups
    assert ("docs/adr/adr-01.md", "docs/adr/adr-02.md") in sups
    assert any(lk.target_ref == "src/app.py" for lk in links)


def test_git_miner_edge_cases(tmp_path: Path) -> None:
    assert git_miner._normalize_posix_path("./a\\b.py") == "a/b.py"
    assert git_miner._normalize_numstat_path("a.py") == ("a.py", "M", None)
    assert git_miner._normalize_numstat_path("src/{old.py => new.py}") == ("src/new.py", "R", "src/old.py")
    assert git_miner._normalize_numstat_path("a.py => b.py") == ("b.py", "R", "a.py")
    assert git_miner.list_tracked_files(tmp_path) == []
    assert git_miner.mine_commits(tmp_path) == []
    assert git_miner.extract_diff_summary(tmp_path) == ([], [], "")
    with pytest.raises(RuntimeError):
        git_miner._run_git(tmp_path, ["rev-parse", "HEAD"], check=True)

    _git(tmp_path, "init", "-b", "main")
    assert git_miner.get_head_sha(tmp_path) is None
    assert git_miner.mine_commits(tmp_path) == []

    (tmp_path / "old.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    _git(tmp_path, "add", "old.py")
    _git(tmp_path, "commit", "-m", "feat: add alpha")
    sha1 = git_miner.get_head_sha(tmp_path)
    assert sha1 is not None

    # Rebase/unknown since_sha falls back to HEAD
    rebased = git_miner.mine_commits(tmp_path, since_sha="0" * 40)
    assert len(rebased) == 1

    # Staged rename + working-tree deletion + diff summary modes
    _git(tmp_path, "mv", "old.py", "new.py")
    mod, dele = git_miner.get_dirty_status(tmp_path)
    assert "new.py" in mod and "old.py" in dele
    paths, _syms, stat_out = git_miner.extract_diff_summary(tmp_path, staged=False)
    assert "new.py" in paths or stat_out != ""
    _git(tmp_path, "commit", "-m", "refactor: rename old to new")
    sha2 = git_miner.get_head_sha(tmp_path)
    c_paths, _c_syms, _ = git_miner.extract_diff_summary(tmp_path, commit_sha=sha2)
    assert isinstance(c_paths, list)

    # Delete file in working tree & extract diff against /dev/null
    (tmp_path / "new.py").unlink()
    del_paths, del_syms, _ = git_miner.extract_diff_summary(tmp_path, staged=False)
    assert "new.py" in del_paths
    assert any(s.symbol_name == "alpha" and s.op == "DELETED" for s in del_syms)


def test_parser_and_ts_parser_edge_cases() -> None:
    # Python relative wildcard import, keyword-only args, heuristic attr calls, syntax error skeleton
    py_src = (
        '"""Module doc."""\n'
        "from ..shared import *\n"
        "from pkg import helper as h\n"
        "MAX_ITEMS = 10\n"
        "class Child(Base):\n"
        '    """Child doc."""\n'
        "    async def run(self, a: int, *args, kw: str = 'x', **kwargs) -> bool:\n"
        "        h()\n"
        "        unknown_fn()\n"
        "        obj.custom_call()\n"
        "        return True\n"
    )
    parsed = parser.parse_file("pkg/sub/mod.py", py_src)
    assert any(s.name == "MAX_ITEMS" and s.kind == "constant" for s in parsed.symbols)
    assert any(e.kind == "INHERITS" and e.dst_fqname == "Base" for e in parsed.edges)
    assert any(e.dst_fqname == "unknown_fn" and e.confidence == "HEURISTIC" for e in parsed.edges)
    assert any(e.dst_fqname == "custom_call" and e.confidence == "HEURISTIC" for e in parsed.edges)

    skel = parser.render_skeleton("pkg/sub/mod.py", py_src)
    assert "class Child(Base):" in skel and "MAX_ITEMS = ..." in skel
    assert "broken(" in parser.render_skeleton("bad.py", "def broken(\n    x = 1\n")
    assert "plain text" in parser.render_skeleton("notes.txt", "plain text line\n")

    # Generic regex fallback for markdown and languages
    js_rec = FileRecord("app.js", "javascript", "sha", 2)
    gen_js = parser._parse_generic("app.js", "export async function fetchData() {}\n", js_rec)
    assert any(s.name == "fetchData" for s in gen_js.symbols)
    txt_rec = FileRecord("notes.txt", "text", "sha", 1)
    assert parser._parse_generic("notes.txt", "hello\n", txt_rec).symbols == []

    # Tree-sitter helper edge cases
    assert ts_parser.get_ts_runtime("unknown_lang") is None
    assert ts_parser._load_ts_language("nonexistent_grammar_xyz") is None
    assert ts_parser._resolve_relative_import("a/b.ts", "") == ""
    assert ts_parser._resolve_relative_import("a/b.ts", "lodash") == "lodash"
    assert ts_parser._extract_js_import_bindings("import { foo as bar, baz } from './m'", "m") == {
        "bar": "m.foo",
        "baz": "m.baz",
    }
    assert ts_parser._extract_rust_use_targets("") == ([], {})
    assert ts_parser._extract_rust_use_targets("crate::a::{self, b as c, *, d};") == (
        ["crate::a", "crate::a::b", "crate::a::d"],
        {"a": "crate::a", "c": "crate::a::b", "d": "crate::a::d"},
    )
    assert ts_parser._extract_rust_use_targets("crate::foo as bar;") == (
        ["crate::foo"],
        {"bar": "crate::foo"},
    )
    assert ts_parser._leading_doc_comment(["// line 1", "// line 2", "", "fn a() {}"], 4) == "line 1 line 2"
    assert ts_parser._resolve_code_call("Self::build_guard", {}, {}) == ("Self::build_guard", "EXTRACTED")
    assert ts_parser._resolve_code_call("ext::call_me", {}, {}) == ("ext::call_me", "HEURISTIC")
    assert ts_parser._resolve_code_call("ext::unwrap", {}, {}) == (None, "HEURISTIC")
    assert ts_parser._resolve_code_call("this.helper", {}, {"helper": "a::helper"}) == (
        "a::helper",
        "EXTRACTED",
    )
    assert ts_parser._resolve_code_call("obj.customOp", {}, {}) == ("customOp", "HEURISTIC")
    assert ts_parser._resolve_code_call("console.log", {}, {}) == (None, "HEURISTIC")
    assert ts_parser._resolve_code_call("unknownFn", {}, {}) == ("unknownFn", "HEURISTIC")
    assert ts_parser._resolve_code_call("fn", {}, {}) == (None, "HEURISTIC")


def test_pagerank_polyglot_and_edge_cases() -> None:
    assert pagerank.compute_file_pagerank([], []) == {}
    files = [
        {"path": "web/index.ts", "is_test": 0},
        {"path": "pkg/risk/guard.go", "is_test": 0},
        {"path": "src/lib.rs", "is_test": 0},
        {"path": "src/auth/mod.rs", "is_test": 0},
        {"path": "tests/test_app.py", "is_test": 1},
    ]
    dict_edges = [
        {
            "src_file_path": "tests/test_app.py",
            "dst_fqname": "github.com/org/repo/pkg/risk",
            "kind": "IMPORTS",
            "confidence": "HEURISTIC",
        },
        {
            "src_file_path": "web/index.ts",
            "dst_fqname": "crate::auth",
            "kind": "CALLS",
            "confidence": "EXTRACTED",
        },
        {
            "src_file_path": "unknown.py",
            "dst_fqname": "web/index.ts",
            "kind": "IMPORTS",
            "confidence": "EXTRACTED",
        },
    ]
    scores = pagerank.compute_file_pagerank(files, dict_edges, seed_weights={"nonexistent.py": 1.0})
    assert len(scores) == len(files) and abs(sum(scores.values()) - 1.0) < 1e-6


def test_cli_formatters_full_branches() -> None:
    res_meta = {
        "freshness": "dirty_overlay",
        "estimated_tokens": 100,
        "budget_tokens": 500,
        "truncated": True,
        "total_matches": 9,
        "next_cursor": "3",
    }
    footer = cli_format.meta_footer(res_meta)
    assert "truncated" in footer and "next_cursor=3" in footer

    assert "NOT FOUND" in cli_format.fmt_read(
        {"data": {"items": [{"target": "x", "found": False}]}, "freshness": "clean"}
    )
    why_out = cli_format.fmt_why(
        {
            "data": {
                "target": "b.py",
                "lineage": ["b.py", "a.py"],
                "commits": [
                    {
                        "sha": "12345678",
                        "date": "2026-01-01",
                        "subject": "fix bug",
                        "diff": "+2/-1",
                        "badges": ["FIX"],
                        "pr": 42,
                        "note": "body note",
                    }
                ],
                "symbol_changes": [],
                "docs": [],
                "co_changes": [
                    {
                        "path": "old.py",
                        "co_count": 2,
                        "decayed_score": 1.5,
                        "last_co_change": "2026-01-01",
                        "deleted": True,
                    }
                ],
            },
            "freshness": "clean",
        }
    )
    assert "Rename lineage:" in why_out and "body note" in why_out and "[deleted]" in why_out

    stale_out = cli_format.fmt_stale(
        3,
        {
            "data": {
                "stale_docs": [
                    {
                        "severity": "HIGH",
                        "path": "docs/p1.md",
                        "doc_last_commit": "2026-01-01",
                        "title": "Plan 1",
                        "missing_refs": ["gone.py"],
                        "churned_refs": [{"path": "live.py", "commits_since_doc": 5}],
                    }
                ]
            },
            "freshness": "clean",
        },
    )
    assert "Missing/deleted refs" in stale_out and "Churned since doc" in stale_out

    draft_out = cli_format.fmt_draft_lore(
        {
            "data": {
                "source": "staged",
                "changed_files": ["a.py"],
                "symbols_added": ["foo"],
                "symbols_deleted": ["bar"],
                "symbols_modified": ["baz"],
                "linked_active_plans": ["docs/p1.md (Plan 1)"],
                "prior_directives_to_respect": ["[1234] keep invariant"],
                "untouched_co_change_companions": [
                    {"path": "b.py", "coupled_with": "a.py", "co_count": 3, "decayed_score": 2.1}
                ],
                "lore_template": "Plan: Plan 1",
            },
            "freshness": "clean",
        }
    )
    assert (
        "Added symbols" in draft_out and "Deleted symbols" in draft_out and "Untouched Co-Change" in draft_out
    )

    tl_out = cli_format.fmt_timeline(
        {
            "data": {
                "target": "*",
                "date_range": "2026-01-01 .. 2026-01-02",
                "events": [
                    {
                        "sha": "abcdef12",
                        "date": "2026-01-01",
                        "subject": "feat: rename",
                        "files_changed": 2,
                        "badges": ["LORE"],
                        "pr": 7,
                        "lore_trailers": {"Plan": ["Plan 1"]},
                        "renames": ["a.py -> b.py"],
                        "symbol_changes": ["ADDED:foo"],
                    }
                ],
            },
            "freshness": "clean",
        }
    )
    assert "Renames:" in tl_out and "Symbols:" in tl_out
    assert make_response("ok", {}, total_matches=0)["status"] == "ok"


def test_mcp_server_transport_and_runner_branches(tmp_path: Path) -> None:
    sec_custom = mcp_server.build_transport_security("10.0.0.5", 9000)
    assert "10.0.0.5:9000" in sec_custom.allowed_hosts
    assert "https://10.0.0.5:9000" in sec_custom.allowed_origins

    fake_mcp = MagicMock()
    mcp_server.run_mcp_server(fake_mcp, transport="stdio")
    fake_mcp.run.assert_called_once_with(transport="stdio")

    fake_mcp.reset_mock()
    mcp_server.run_mcp_server(fake_mcp, transport="streamable-http", host="127.0.0.1", port=8770)
    kwargs: dict[str, Any] = fake_mcp.run.call_args.kwargs
    assert kwargs["transport"] == "streamable-http" and kwargs["stateless_http"] is True

    with (
        patch.object(mcp_server, "create_mcp_server", return_value=fake_mcp) as mock_create,
        patch.object(mcp_server, "run_mcp_server") as mock_run,
    ):
        mcp_server.main(["--repo", str(tmp_path), "--read-only", "--transport", "stdio"])
        mock_create.assert_called_once()
        mock_run.assert_called_once()
