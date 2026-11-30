"""Hypothesis property-based fuzzing tests for lorexplore parsers, FTS5, and git plumbing."""

from __future__ import annotations

import subprocess
from pathlib import Path

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from lorexplore.engine import LoreEngine
from lorexplore.git_miner import get_dirty_status, list_tracked_files, mine_commits
from lorexplore.store import SQLiteStore, sanitize_fts_query


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Fuzz Bot",
            "-c",
            "user.email=fuzz@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


_EXOTIC_FTS_CHARS = st.one_of(
    st.text(min_size=0, max_size=120),
    st.from_regex(r'["\'*:\-\^\(\)\{\}\[\]AND OR NOT NEAR \x00a-zA-Z0-9_éü日本語]{0,80}', fullmatch=True),
)


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(raw_query=_EXOTIC_FTS_CHARS, op=st.sampled_from(["AND", "OR"]))
def test_fuzz_fts5_query_sanitizer_never_crashes_sqlite(tmp_path: Path, raw_query: str, op: str) -> None:
    """Arbitrary Unicode, quotes, FTS5 operators, and NUL bytes must never crash MATCH."""
    db_path = tmp_path / "fts_fuzz.db"
    expr = sanitize_fts_query(raw_query, operator=op)
    store = SQLiteStore(db_path)
    try:
        store.init_schema()
        if expr:
            # Must execute without raising sqlite3.OperationalError
            store.conn.execute(
                "SELECT symbol_id FROM fts_code WHERE fts_code MATCH ? LIMIT 5",
                (expr,),
            ).fetchall()
            store.conn.execute(
                "SELECT source_id FROM fts_history WHERE fts_history MATCH ? LIMIT 5",
                (expr,),
            ).fetchall()
    finally:
        store.close()


# Safe cross-platform filename strategy with spaces, Unicode accents, dashes, and quotes
_SAFE_EXOTIC_FILENAME = (
    st.text(
        alphabet=st.characters(
            whitelist_categories=("Lu", "Ll", "Nd"),
            whitelist_characters=" _-'éüñ",
        ),
        min_size=2,
        max_size=28,
    )
    .map(lambda s: s.strip(" ."))
    .filter(lambda s: len(s) >= 2 and not s.startswith("-"))
)


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(stem=_SAFE_EXOTIC_FILENAME)
def test_fuzz_exotic_paths_roundtrip_git_and_sqlite(tmp_path: Path, stem: str) -> None:
    """Spaced and non-ASCII filenames must round-trip losslessly via `core.quotePath=false -z`."""
    repo = tmp_path / f"repo_{abs(hash(stem)) % 100000}"
    if repo.exists():
        return
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")

    filename = f"{stem}.py"
    target = repo / filename
    target.write_text("def fuzz_symbol() -> int:\n    return 1\n", encoding="utf-8")
    _git(repo, "add", "--", filename)
    _git(repo, "commit", "-m", "feat: add exotic filename")

    tracked = list_tracked_files(repo)
    assert filename in tracked

    commits = mine_commits(repo)
    assert len(commits) == 1
    assert any(f.path == filename for f in commits[0].files)

    # Modify file and verify NUL-delimited dirty status catches it losslessly
    target.write_text("def fuzz_symbol() -> int:\n    return 2\n", encoding="utf-8")
    modified, deleted = get_dirty_status(repo)
    assert filename in modified
    assert deleted == []


@settings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    ops=st.lists(
        st.sampled_from(["edit_valid", "edit_broken", "add_untracked", "add_binary", "delete_extra"]),
        min_size=1,
        max_size=6,
    )
)
def test_fuzz_dirty_git_tree_state_machine_never_corrupts(tmp_path: Path, ops: list[str]) -> None:
    """Dirty working-tree mutations (syntax errors, binary blobs, deletions) must never crash queries."""
    repo = tmp_path / f"dirty_{abs(hash(tuple(ops))) % 100000}"
    if repo.exists():
        return
    repo.mkdir(parents=True)
    _git(repo, "init", "-b", "main")

    core_file = repo / "app.py"
    extra_file = repo / "extra.py"
    core_file.write_text("def stable_guard() -> bool:\n    return True\n", encoding="utf-8")
    extra_file.write_text("def helper_fn() -> int:\n    return 7\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial commit")

    db = tmp_path / f"dirty_{abs(hash(tuple(ops))) % 100000}.db"
    with LoreEngine(repo, db_path=db) as eng:
        eng.sync(incremental=False)

        for idx, op in enumerate(ops):
            if op == "edit_valid":
                core_file.write_text(
                    f"def stable_guard() -> bool:\n    return True\n\ndef dirty_fn_{idx}() -> int:\n    return {idx}\n",
                    encoding="utf-8",
                )
            elif op == "edit_broken":
                core_file.write_text(
                    "def stable_guard() -> bool:\n    return True\n\ndef broken_syntax(a, b\n    return a\n",
                    encoding="utf-8",
                )
            elif op == "add_untracked":
                (repo / f"untracked_{idx}.py").write_text(f"VAL_{idx} = {idx}\n", encoding="utf-8")
            elif op == "add_binary":
                (repo / f"blob_{idx}.bin").write_bytes(b"\x00\xff\xfe\x80BINARY_BLOB\x00" * 16)
            elif op == "delete_extra" and extra_file.exists():
                extra_file.unlink()

            loc = eng.locate(query="stable_guard", scope="code")
            assert loc["status"] in ("ok", "empty")
            assert loc["freshness"] == "dirty_overlay"

            imp = eng.co_change_impact(target="working_tree")
            assert imp["status"] in ("ok", "empty")
