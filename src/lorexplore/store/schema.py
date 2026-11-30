"""SQLite WAL + FTS5 schema definition, query sanitization, and storage protocol."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any, Protocol

SCHEMA_VERSION = 2
DEFAULT_CACHE_KIB = -64000  # 64 MiB hard page-cache cap (safe on 0-swap hosts)
DEFAULT_MMAP_BYTES = 0  # Disabled to avoid silent cgroup RSS inflation on 0-swap hosts
DEFAULT_WAL_AUTOCHECKPOINT = 1000

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def default_db_path(repo_root: Path) -> Path:
    """Return ~/.cache/lorexplore/<repo_hash>.db (overridable via env)."""
    override = os.environ.get("LOREXPLORE_DB")
    if override:
        return Path(override).expanduser().resolve()
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    repo_hash = hashlib.sha256(str(repo_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return cache_home / "lorexplore" / f"{repo_hash}.db"


def sanitize_fts_query(raw: str, *, operator: str = "AND") -> str:
    """Convert arbitrary user/code query text into a safe FTS5 MATCH expression.

    Uses exact matching for short tokens (<=3 chars, e.g., `ast`, `sql`, `jwt`)
    so acronyms do not spuriously prefix-match unrelated words (`ast*` -> `astronomy`).
    """
    tokens = _FTS_TOKEN_RE.findall(raw.strip())
    if not tokens:
        return ""
    seen: set[str] = set()
    parts: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in seen:
            continue
        seen.add(low)
        parts.append(f'"{tok}"*' if len(tok) >= 4 else f'"{tok}"')
        if len(parts) >= 12:
            break
    joiner = " AND " if operator.upper() == "AND" else " OR "
    return joiner.join(parts)


class LoreStore(Protocol):
    """Abstract persistence contract (SQLiteStore in Tier 0; PostgresStore in Tier 2)."""

    def init_schema(self) -> None: ...
    def get_meta(self, key: str, repo_id: str = "default") -> str | None: ...
    def set_meta(self, key: str, value: str, repo_id: str = "default") -> None: ...
    def get_stats(self, repo_id: str = "default") -> dict[str, Any]: ...
    def has_any_files(self, repo_id: str = "default") -> bool: ...
    def list_files(self, repo_id: str = "default") -> list[dict[str, Any]]: ...
    def close(self) -> None: ...


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    repo_id TEXT NOT NULL DEFAULT 'default',
    key     TEXT NOT NULL,
    value   TEXT NOT NULL,
    PRIMARY KEY (repo_id, key)
);

CREATE TABLE IF NOT EXISTS files (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id     TEXT NOT NULL DEFAULT 'default',
    path        TEXT NOT NULL,
    lang        TEXT NOT NULL,
    content_sha TEXT NOT NULL,
    loc         INTEGER NOT NULL DEFAULT 0,
    pagerank    REAL NOT NULL DEFAULT 0.0,
    is_test     INTEGER NOT NULL DEFAULT 0,
    UNIQUE (repo_id, path)
);
CREATE INDEX IF NOT EXISTS idx_files_repo_pr ON files(repo_id, pagerank DESC);

CREATE TABLE IF NOT EXISTS symbols (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id     TEXT NOT NULL DEFAULT 'default',
    file_id     INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    file_path   TEXT NOT NULL,
    fqname      TEXT NOT NULL,
    name        TEXT NOT NULL,
    kind        TEXT NOT NULL,
    signature   TEXT NOT NULL,
    doc_summary TEXT NOT NULL DEFAULT '',
    start_line  INTEGER NOT NULL,
    end_line    INTEGER NOT NULL,
    ast_hash    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_symbols_repo_file ON symbols(repo_id, file_path);
CREATE INDEX IF NOT EXISTS idx_symbols_repo_fqname ON symbols(repo_id, fqname);
CREATE INDEX IF NOT EXISTS idx_symbols_repo_name ON symbols(repo_id, name);

CREATE TABLE IF NOT EXISTS code_edges (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id       TEXT NOT NULL DEFAULT 'default',
    src_file_path TEXT NOT NULL,
    src_fqname    TEXT NOT NULL,
    dst_fqname    TEXT NOT NULL,
    kind          TEXT NOT NULL,
    confidence    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_edges_repo_src ON code_edges(repo_id, src_fqname);
CREATE INDEX IF NOT EXISTS idx_edges_repo_src_file ON code_edges(repo_id, src_file_path);
CREATE INDEX IF NOT EXISTS idx_edges_repo_dst ON code_edges(repo_id, dst_fqname);

CREATE TABLE IF NOT EXISTS commits (
    repo_id       TEXT NOT NULL DEFAULT 'default',
    sha           TEXT NOT NULL,
    parent_shas   TEXT NOT NULL DEFAULT '[]',
    author        TEXT NOT NULL,
    ts            INTEGER NOT NULL,
    subject       TEXT NOT NULL,
    body          TEXT NOT NULL DEFAULT '',
    trailers_json TEXT NOT NULL DEFAULT '{}',
    is_merge      INTEGER NOT NULL DEFAULT 0,
    is_fix        INTEGER NOT NULL DEFAULT 0,
    is_revert     INTEGER NOT NULL DEFAULT 0,
    pr_num        INTEGER,
    files_changed INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (repo_id, sha)
);
CREATE INDEX IF NOT EXISTS idx_commits_repo_ts ON commits(repo_id, ts DESC);

CREATE TABLE IF NOT EXISTS commit_files (
    repo_id TEXT NOT NULL DEFAULT 'default',
    sha     TEXT NOT NULL,
    path    TEXT NOT NULL,
    op      TEXT NOT NULL,
    added   INTEGER NOT NULL DEFAULT 0,
    deleted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (repo_id, sha, path),
    FOREIGN KEY (repo_id, sha) REFERENCES commits(repo_id, sha) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_commit_files_repo_path ON commit_files(repo_id, path);

CREATE TABLE IF NOT EXISTS file_renames (
    repo_id  TEXT NOT NULL DEFAULT 'default',
    old_path TEXT NOT NULL,
    new_path TEXT NOT NULL,
    sha      TEXT NOT NULL,
    ts       INTEGER NOT NULL,
    PRIMARY KEY (repo_id, old_path, new_path, sha)
);
CREATE INDEX IF NOT EXISTS idx_renames_new ON file_renames(repo_id, new_path);
CREATE INDEX IF NOT EXISTS idx_renames_old ON file_renames(repo_id, old_path);

CREATE TABLE IF NOT EXISTS commit_symbols (
    repo_id     TEXT NOT NULL DEFAULT 'default',
    sha         TEXT NOT NULL,
    path        TEXT NOT NULL,
    symbol_name TEXT NOT NULL,
    op          TEXT NOT NULL,
    PRIMARY KEY (repo_id, sha, path, symbol_name, op),
    FOREIGN KEY (repo_id, sha) REFERENCES commits(repo_id, sha) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_commit_symbols_name ON commit_symbols(repo_id, symbol_name);
CREATE INDEX IF NOT EXISTS idx_commit_symbols_path ON commit_symbols(repo_id, path);

CREATE TABLE IF NOT EXISTS co_change (
    repo_id       TEXT NOT NULL DEFAULT 'default',
    path_a        TEXT NOT NULL,
    path_b        TEXT NOT NULL,
    co_count      INTEGER NOT NULL DEFAULT 0,
    decayed_score REAL NOT NULL DEFAULT 0.0,
    last_ts       INTEGER NOT NULL,
    PRIMARY KEY (repo_id, path_a, path_b)
);
CREATE INDEX IF NOT EXISTS idx_co_change_a ON co_change(repo_id, path_a, decayed_score DESC);
CREATE INDEX IF NOT EXISTS idx_co_change_b ON co_change(repo_id, path_b, decayed_score DESC);

CREATE TABLE IF NOT EXISTS docs (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id            TEXT NOT NULL DEFAULT 'default',
    path               TEXT NOT NULL,
    doc_type           TEXT NOT NULL,
    title              TEXT NOT NULL,
    status             TEXT NOT NULL DEFAULT 'ACTIVE',
    valid_from_sha     TEXT,
    superseded_by_path TEXT,
    summary            TEXT NOT NULL DEFAULT '',
    body               TEXT NOT NULL DEFAULT '',
    updated_ts         INTEGER NOT NULL DEFAULT 0,
    UNIQUE (repo_id, path)
);
CREATE INDEX IF NOT EXISTS idx_docs_repo_type ON docs(repo_id, doc_type);

CREATE TABLE IF NOT EXISTS doc_links (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    repo_id     TEXT NOT NULL DEFAULT 'default',
    doc_path    TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_ref  TEXT NOT NULL,
    relation    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_doc_links_repo_target ON doc_links(repo_id, target_ref);
CREATE INDEX IF NOT EXISTS idx_doc_links_repo_doc ON doc_links(repo_id, doc_path);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_code USING fts5(
    repo_id UNINDEXED,
    symbol_id UNINDEXED,
    fqname,
    file_path,
    signature,
    doc_summary,
    tokenize='porter unicode61'
);

CREATE VIRTUAL TABLE IF NOT EXISTS fts_history USING fts5(
    repo_id UNINDEXED,
    source_kind UNINDEXED,
    source_id UNINDEXED,
    title,
    body,
    paths,
    tokenize='porter unicode61'
);
"""
