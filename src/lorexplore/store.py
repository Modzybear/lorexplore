"""Storage backend protocol and single-file SQLite WAL + FTS5 implementation.

Every core table carries a `repo_id` namespace so the exact same relational
schema and query contract cleanly promote from Tier 0 (local SQLite WAL) to
Tier 2 (multi-tenant PostgreSQL with Row-Level Security).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from .models import (
    CommitRecord,
    DocLinkRecord,
    DocRecord,
    EdgeRecord,
    FileRecord,
    SymbolRecord,
)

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
        if len(tok) >= 4:
            parts.append(f'"{tok}"*')
        else:
            parts.append(f'"{tok}"')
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


_SCHEMA_SQL = """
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
    op          TEXT NOT NULL, -- ADDED, DELETED, MODIFIED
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


class SQLiteStore:
    """Single-file SQLite WAL + FTS5 implementation of LoreStore."""

    def __init__(self, db_path: Path, *, read_only: bool = False) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only
        self.rebuilt_from_corruption = False
        self._closed = False
        if not read_only:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._open_writable_with_recovery()
        else:
            if not self.db_path.exists():
                raise FileNotFoundError(f"Index database not found: {self.db_path}")
            self.conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True, timeout=10.0)
            self.conn.row_factory = sqlite3.Row
            self._configure_pragmas()

    def _open_writable_with_recovery(self) -> None:
        existed = self.db_path.exists() and self.db_path.stat().st_size > 0
        try:
            self.conn = sqlite3.connect(str(self.db_path), timeout=10.0)
            self.conn.row_factory = sqlite3.Row
            self._configure_pragmas()
            if existed and not self.quick_check():
                raise sqlite3.DatabaseError("PRAGMA quick_check failed")
        except sqlite3.DatabaseError:
            # Derived index is corrupted — rebuild atomically via sibling temp file + os.replace()
            if hasattr(self, "conn"):
                with contextlib.suppress(Exception):
                    self.conn.close()
            self._atomic_rebuild_empty()
            self.rebuilt_from_corruption = True

    def _atomic_rebuild_empty(self) -> None:
        tmp_path = self.db_path.with_name(f"{self.db_path.name}.tmp")
        for p in (tmp_path, Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
            if p.exists():
                p.unlink()
        tmp_conn = sqlite3.connect(str(tmp_path), timeout=10.0)
        try:
            tmp_conn.row_factory = sqlite3.Row
            self._apply_pragmas(tmp_conn, read_only=False)
            self._apply_schema_atomic(tmp_conn)
            qc = tmp_conn.execute("PRAGMA quick_check;").fetchall()
            if len(qc) != 1 or str(qc[0][0]).lower() != "ok":
                raise sqlite3.DatabaseError("Rebuilt temp database failed quick_check")
            tmp_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            tmp_conn.close()

        # Remove stale WAL/SHM sidecars before swapping in the clean DB
        for sidecar in (Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            if sidecar.exists():
                with contextlib.suppress(OSError):
                    sidecar.unlink()
        os.replace(tmp_path, self.db_path)
        for sidecar in (Path(f"{tmp_path}-wal"), Path(f"{tmp_path}-shm")):
            if sidecar.exists():
                with contextlib.suppress(OSError):
                    sidecar.unlink()

        self.conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        self.conn.row_factory = sqlite3.Row
        self._configure_pragmas()

    @staticmethod
    def _apply_pragmas(conn: sqlite3.Connection, *, read_only: bool) -> None:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA busy_timeout = 5000;")
        cur.execute(f"PRAGMA cache_size = {DEFAULT_CACHE_KIB};")
        cur.execute(f"PRAGMA mmap_size = {DEFAULT_MMAP_BYTES};")
        if not read_only:
            cur.execute("PRAGMA journal_mode = WAL;")
            cur.execute("PRAGMA synchronous = NORMAL;")
            cur.execute(f"PRAGMA wal_autocheckpoint = {DEFAULT_WAL_AUTOCHECKPOINT};")
        cur.close()

    def _configure_pragmas(self) -> None:
        self._apply_pragmas(self.conn, read_only=self.read_only)

    def get_user_version(self) -> int:
        row = self.conn.execute("PRAGMA user_version;").fetchone()
        return int(row[0]) if row else 0

    def quick_check(self) -> bool:
        """Fast O(N) B-tree structural validation via PRAGMA quick_check."""
        try:
            rows = self.conn.execute("PRAGMA quick_check;").fetchall()
            return len(rows) == 1 and str(rows[0][0]).lower() == "ok"
        except sqlite3.DatabaseError:
            return False

    def checkpoint_truncate(self) -> tuple[int, int, int] | None:
        """Compact and truncate the WAL file when no readers block it."""
        if self.read_only or self._closed:
            return None
        try:
            row = self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE);").fetchone()
            if row is None:
                return None
            return (int(row[0]), int(row[1]), int(row[2]))
        except sqlite3.OperationalError:
            return None

    @staticmethod
    def _apply_schema_atomic(conn: sqlite3.Connection) -> None:
        """Run schema creation & forward PRAGMA user_version bump inside BEGIN IMMEDIATE."""
        statements = [s.strip() for s in _SCHEMA_SQL.split(";") if s.strip()]
        if conn.in_transaction:
            conn.commit()
        prev_iso = conn.isolation_level
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            for stmt in statements:
                conn.execute(stmt)
            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
            conn.execute(
                "INSERT OR REPLACE INTO meta(repo_id, key, value) VALUES (?, ?, ?)",
                ("default", "schema_version", str(SCHEMA_VERSION)),
            )
            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.isolation_level = prev_iso

    def init_schema(self) -> None:
        if self.read_only:
            return
        if self.get_user_version() >= SCHEMA_VERSION:
            # Ensure tables exist even if user_version was pre-set externally
            tbl = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
            ).fetchone()
            if tbl is not None:
                return
        self._apply_schema_atomic(self.conn)

    def close(self) -> None:
        if self._closed:
            return
        if not self.read_only and not self.conn.in_transaction:
            self.checkpoint_truncate()
        self._closed = True
        self.conn.close()

    def get_meta(self, key: str, repo_id: str = "default") -> str | None:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE repo_id = ? AND key = ?",
            (repo_id, key),
        ).fetchone()
        return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str, repo_id: str = "default") -> None:
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(repo_id, key, value) VALUES (?, ?, ?)",
                (repo_id, key, value),
            )

    # ------------------------------------------------------------------
    # Layer 1: Files, Symbols & Code Edges
    # ------------------------------------------------------------------

    def get_file_hashes(self, repo_id: str = "default") -> dict[str, str]:
        rows = self.conn.execute(
            "SELECT path, content_sha FROM files WHERE repo_id = ?",
            (repo_id,),
        ).fetchall()
        return {str(r["path"]): str(r["content_sha"]) for r in rows}

    def delete_files(self, paths: Sequence[str], repo_id: str = "default") -> None:
        if not paths:
            return
        with self.conn:
            for p in paths:
                self.conn.execute(
                    "DELETE FROM fts_code WHERE repo_id = ? AND file_path = ?",
                    (repo_id, p),
                )
                self.conn.execute(
                    "DELETE FROM code_edges WHERE repo_id = ? AND src_file_path = ?",
                    (repo_id, p),
                )
                self.conn.execute(
                    "DELETE FROM files WHERE repo_id = ? AND path = ?",
                    (repo_id, p),
                )

    def upsert_file_bundle(
        self,
        file_rec: FileRecord,
        symbols: Sequence[SymbolRecord],
        edges: Sequence[EdgeRecord],
        repo_id: str = "default",
    ) -> None:
        in_tx = self.conn.in_transaction
        if not in_tx:
            self.conn.execute("BEGIN")
        try:
            # Remove prior symbols/edges/fts entries for this file
            self.conn.execute(
                "DELETE FROM fts_code WHERE repo_id = ? AND file_path = ?",
                (repo_id, file_rec.path),
            )
            self.conn.execute(
                "DELETE FROM code_edges WHERE repo_id = ? AND src_file_path = ?",
                (repo_id, file_rec.path),
            )
            existing = self.conn.execute(
                "SELECT id FROM files WHERE repo_id = ? AND path = ?",
                (repo_id, file_rec.path),
            ).fetchone()
            if existing:
                file_id = int(existing["id"])
                self.conn.execute(
                    "DELETE FROM symbols WHERE repo_id = ? AND file_id = ?",
                    (repo_id, file_id),
                )
                self.conn.execute(
                    """UPDATE files
                       SET lang = ?, content_sha = ?, loc = ?, is_test = ?
                       WHERE id = ?""",
                    (
                        file_rec.lang,
                        file_rec.content_sha,
                        file_rec.loc,
                        1 if file_rec.is_test else 0,
                        file_id,
                    ),
                )
            else:
                cur = self.conn.execute(
                    """INSERT INTO files(repo_id, path, lang, content_sha, loc, pagerank, is_test)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        repo_id,
                        file_rec.path,
                        file_rec.lang,
                        file_rec.content_sha,
                        file_rec.loc,
                        file_rec.pagerank,
                        1 if file_rec.is_test else 0,
                    ),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite INSERT into files did not yield lastrowid")
                file_id = int(cur.lastrowid)

            for sym in symbols:
                cur = self.conn.execute(
                    """INSERT INTO symbols(
                           repo_id, file_id, file_path, fqname, name, kind,
                           signature, doc_summary, start_line, end_line, ast_hash
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        repo_id,
                        file_id,
                        file_rec.path,
                        sym.fqname,
                        sym.name,
                        sym.kind,
                        sym.signature,
                        sym.doc_summary,
                        sym.start_line,
                        sym.end_line,
                        sym.ast_hash,
                    ),
                )
                if cur.lastrowid is None:
                    raise RuntimeError("SQLite INSERT into symbols did not yield lastrowid")
                sym_id = int(cur.lastrowid)
                self.conn.execute(
                    """INSERT INTO fts_code(repo_id, symbol_id, fqname, file_path, signature, doc_summary)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        repo_id,
                        str(sym_id),
                        sym.fqname,
                        file_rec.path,
                        sym.signature,
                        sym.doc_summary,
                    ),
                )

            if edges:
                self.conn.executemany(
                    """INSERT INTO code_edges(repo_id, src_file_path, src_fqname, dst_fqname, kind, confidence)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    [
                        (repo_id, e.src_file_path, e.src_fqname, e.dst_fqname, e.kind, e.confidence)
                        for e in edges
                    ],
                )
            if not in_tx:
                self.conn.commit()
        except Exception:
            if not in_tx:
                self.conn.rollback()
            raise

    def update_pageranks(self, scores: dict[str, float], repo_id: str = "default") -> None:
        if not scores:
            return
        with self.conn:
            self.conn.executemany(
                "UPDATE files SET pagerank = ? WHERE repo_id = ? AND path = ?",
                [(float(score), repo_id, path) for path, score in scores.items()],
            )

    def has_any_files(self, repo_id: str = "default") -> bool:
        row = self.conn.execute("SELECT 1 FROM files WHERE repo_id = ? LIMIT 1", (repo_id,)).fetchone()
        return row is not None

    def list_files(self, repo_id: str = "default") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT path, lang, content_sha, loc, pagerank, is_test
               FROM files WHERE repo_id = ? ORDER BY pagerank DESC, path ASC""",
            (repo_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_symbols_for_file(self, path: str, repo_id: str = "default") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT id, file_path, fqname, name, kind, signature, doc_summary, start_line, end_line, ast_hash
               FROM symbols WHERE repo_id = ? AND file_path = ? ORDER BY start_line ASC""",
            (repo_id, path),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_symbol_by_ref(self, ref: str, repo_id: str = "default") -> list[dict[str, Any]]:
        """Resolve a symbol by integer id, exact fqname, or short name."""
        if ref.isdigit():
            rows = self.conn.execute(
                """SELECT id, file_path, fqname, name, kind, signature, doc_summary, start_line, end_line
                   FROM symbols WHERE repo_id = ? AND id = ?""",
                (repo_id, int(ref)),
            ).fetchall()
            return [dict(r) for r in rows]
        rows = self.conn.execute(
            """SELECT id, file_path, fqname, name, kind, signature, doc_summary, start_line, end_line
               FROM symbols WHERE repo_id = ? AND (fqname = ? OR name = ?)
               ORDER BY CASE WHEN fqname = ? THEN 0 ELSE 1 END, file_path ASC LIMIT 10""",
            (repo_id, ref, ref, ref),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_edges(self, repo_id: str = "default") -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT src_file_path, src_fqname, dst_fqname, kind, confidence
               FROM code_edges WHERE repo_id = ?""",
            (repo_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_edge_tuples(self, repo_id: str = "default") -> list[tuple[str, str, str, str, str]]:
        """Fast raw-tuple edge fetch avoiding per-row dict allocation."""
        cur = self.conn.cursor()
        cur.row_factory = None
        try:
            return cur.execute(
                """SELECT src_file_path, src_fqname, dst_fqname, kind, confidence
                   FROM code_edges WHERE repo_id = ?""",
                (repo_id,),
            ).fetchall()
        finally:
            cur.close()

    def query_edges_from(
        self, target: str, kinds: Sequence[str] | None = None, repo_id: str = "default"
    ) -> list[dict[str, Any]]:
        sql = """SELECT src_file_path, src_fqname, dst_fqname, kind, confidence
                 FROM code_edges
                 WHERE repo_id = ? AND (src_fqname = ? OR src_file_path = ? OR src_fqname LIKE ?)"""
        params: list[Any] = [repo_id, target, target, f"%.{target}"]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(kinds)
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def query_edges_to(
        self, target: str, kinds: Sequence[str] | None = None, repo_id: str = "default"
    ) -> list[dict[str, Any]]:
        sql = """SELECT src_file_path, src_fqname, dst_fqname, kind, confidence
                 FROM code_edges
                 WHERE repo_id = ? AND (dst_fqname = ? OR dst_fqname LIKE ? OR dst_fqname LIKE ?)"""
        params: list[Any] = [repo_id, target, f"%.{target}", f"{target}.%"]
        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            sql += f" AND kind IN ({placeholders})"
            params.extend(kinds)
        rows = self.conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Layer 2: Commits & Temporal Co-Change Coupling
    # ------------------------------------------------------------------

    def get_known_commit_shas(self, repo_id: str = "default") -> set[str]:
        rows = self.conn.execute("SELECT sha FROM commits WHERE repo_id = ?", (repo_id,)).fetchall()
        return {str(r["sha"]) for r in rows}

    def insert_commits(
        self,
        commits: Sequence[CommitRecord],
        *,
        max_cochange_files: int = 30,
        reference_ts: int | None = None,
        half_life_days: float = 90.0,
        repo_id: str = "default",
    ) -> int:
        if not commits:
            return 0
        now_ts = reference_ts or max(c.ts for c in commits)
        inserted = 0
        with self.conn:
            for c in commits:
                cur = self.conn.execute(
                    """INSERT OR IGNORE INTO commits(
                           repo_id, sha, parent_shas, author, ts, subject, body,
                           trailers_json, is_merge, is_fix, is_revert, pr_num, files_changed
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        repo_id,
                        c.sha,
                        json.dumps(c.parent_shas),
                        c.author,
                        c.ts,
                        c.subject,
                        c.body,
                        json.dumps(c.trailers, sort_keys=True),
                        1 if c.is_merge else 0,
                        1 if c.is_fix else 0,
                        1 if c.is_revert else 0,
                        c.pr_num,
                        len(c.files),
                    ),
                )
                if cur.rowcount == 0:
                    continue
                inserted += 1
                if c.files:
                    self.conn.executemany(
                        """INSERT OR IGNORE INTO commit_files(repo_id, sha, path, op, added, deleted)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        [(repo_id, c.sha, f.path, f.op, f.added, f.deleted) for f in c.files],
                    )
                    renames = [
                        (repo_id, f.old_path, f.path, c.sha, c.ts)
                        for f in c.files
                        if f.old_path and f.old_path != f.path
                    ]
                    if renames:
                        self.conn.executemany(
                            """INSERT OR IGNORE INTO file_renames(repo_id, old_path, new_path, sha, ts)
                               VALUES (?, ?, ?, ?, ?)""",
                            renames,
                        )
                if c.symbols:
                    self.conn.executemany(
                        """INSERT OR IGNORE INTO commit_symbols(repo_id, sha, path, symbol_name, op)
                           VALUES (?, ?, ?, ?, ?)""",
                        [(repo_id, c.sha, s.path, s.symbol_name, s.op) for s in c.symbols],
                    )
                # Index commit narrative + Lore trailers + touched/deleted symbol names into fts_history
                trailer_text = " ".join(f"{k}: {' '.join(v)}" for k, v in c.trailers.items())
                sym_text = " ".join(f"{s.op.lower()}:{s.symbol_name} {s.symbol_name}" for s in c.symbols[:40])
                full_body = "\n".join(part for part in (c.body, trailer_text, sym_text) if part).strip()
                paths_str = " ".join(f.path for f in c.files[:50])
                self.conn.execute(
                    """INSERT INTO fts_history(repo_id, source_kind, source_id, title, body, paths)
                       VALUES (?, 'commit', ?, ?, ?, ?)""",
                    (repo_id, c.sha, c.subject, full_body, paths_str),
                )

                # Update pairwise co-change coupling (skip bulk formatting / initial commits & merges)
                if not c.is_merge and 2 <= len(c.files) <= max_cochange_files:
                    unique_paths = sorted({f.path for f in c.files})
                    age_days = max(0.0, (now_ts - c.ts) / 86400.0)
                    weight = math.exp(-math.log(2.0) * age_days / half_life_days)
                    for i in range(len(unique_paths)):
                        pa = unique_paths[i]
                        for j in range(i + 1, len(unique_paths)):
                            pb = unique_paths[j]
                            self.conn.execute(
                                """INSERT INTO co_change(repo_id, path_a, path_b, co_count, decayed_score, last_ts)
                                   VALUES (?, ?, ?, 1, ?, ?)
                                   ON CONFLICT(repo_id, path_a, path_b) DO UPDATE SET
                                       co_count = co_count + 1,
                                       decayed_score = decayed_score + excluded.decayed_score,
                                       last_ts = MAX(last_ts, excluded.last_ts)""",
                                (repo_id, pa, pb, weight, c.ts),
                            )
        return inserted

    def get_file_churn_stats(
        self, paths: Sequence[str], repo_id: str = "default"
    ) -> dict[str, dict[str, int]]:
        if not paths:
            return {}
        placeholders = ",".join("?" for _ in paths)
        sql = (
            "SELECT cf.path, COUNT(DISTINCT cf.sha) AS commit_count, "  # nosec B608  # noqa: S608
            "SUM(c.is_fix) AS fix_count, SUM(c.is_revert) AS revert_count "
            "FROM commit_files cf "
            "JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha "
            f"WHERE cf.repo_id = ? AND cf.path IN ({placeholders}) "
            "GROUP BY cf.path"
        )
        rows = self.conn.execute(sql, [repo_id, *paths]).fetchall()
        return {
            str(r["path"]): {
                "commits": int(r["commit_count"] or 0),
                "fixes": int(r["fix_count"] or 0),
                "reverts": int(r["revert_count"] or 0),
            }
            for r in rows
        }

    def get_lineage_paths(self, path: str, repo_id: str = "default") -> list[str]:
        """Follow file_renames chain backward and forward so `why` survives `git mv`."""
        seen: list[str] = [path]
        seen_set: set[str] = {path}
        frontier = [path]
        for _ in range(10):
            if not frontier:
                break
            next_frontier: list[str] = []
            for p in frontier:
                rows = self.conn.execute(
                    """SELECT old_path, new_path FROM file_renames
                       WHERE repo_id = ? AND (new_path = ? OR old_path = ?)""",
                    (repo_id, p, p),
                ).fetchall()
                for r in rows:
                    for cand in (str(r["old_path"]), str(r["new_path"])):
                        if cand and cand not in seen_set:
                            seen_set.add(cand)
                            seen.append(cand)
                            next_frontier.append(cand)
            frontier = next_frontier
        return seen

    def get_commits_for_path(
        self, path: str, limit: int = 12, repo_id: str = "default", *, follow_renames: bool = True
    ) -> list[dict[str, Any]]:
        paths = self.get_lineage_paths(path, repo_id) if follow_renames else [path]
        placeholders = ",".join("?" for _ in paths)
        sql = (
            "SELECT c.sha, c.parent_shas, c.author, c.ts, c.subject, c.body, "  # nosec B608  # noqa: S608
            "c.trailers_json, c.is_merge, c.is_fix, c.is_revert, c.pr_num, "
            "c.files_changed, cf.path AS touched_path, cf.op, cf.added, cf.deleted "
            "FROM commit_files cf "
            "JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha "
            f"WHERE cf.repo_id = ? AND cf.path IN ({placeholders}) "
            "GROUP BY c.sha "
            "ORDER BY "
            "CASE WHEN c.trailers_json != '{}' THEN 0 ELSE 1 END, "
            "CASE WHEN c.files_changed <= 30 THEN 0 WHEN cf.op = 'R' THEN 1 ELSE 2 END, "
            "CASE WHEN c.is_revert = 1 OR c.is_fix = 1 THEN 0 ELSE 1 END, "
            "c.ts DESC LIMIT ?"
        )
        rows = self.conn.execute(sql, [repo_id, *paths, limit]).fetchall()
        return [dict(r) for r in rows]

    def get_symbol_changes_for_paths(
        self, paths: Sequence[str], limit: int = 20, repo_id: str = "default"
    ) -> list[dict[str, Any]]:
        if not paths:
            return []
        placeholders = ",".join("?" for _ in paths)
        sql = (
            "SELECT cs.sha, cs.path, cs.symbol_name, cs.op, c.ts, c.subject "  # nosec B608  # noqa: S608
            "FROM commit_symbols cs "
            "JOIN commits c ON c.repo_id = cs.repo_id AND c.sha = cs.sha "
            f"WHERE cs.repo_id = ? AND cs.path IN ({placeholders}) "
            "AND cs.op IN ('ADDED', 'DELETED') "
            "ORDER BY c.ts DESC LIMIT ?"
        )
        rows = self.conn.execute(sql, [repo_id, *paths, limit]).fetchall()
        return [dict(r) for r in rows]

    def get_co_changes(
        self,
        path: str,
        limit: int = 10,
        repo_id: str = "default",
        *,
        only_live: bool = False,
        follow_renames: bool = True,
    ) -> list[dict[str, Any]]:
        paths = self.get_lineage_paths(path, repo_id) if follow_renames else [path]
        path_set = set(paths)
        placeholders = ",".join("?" for _ in paths)
        sql = (
            "SELECT cc.path_a, cc.path_b, cc.co_count, cc.decayed_score, cc.last_ts, "  # nosec B608  # noqa: S608
            "CASE WHEN fa.id IS NOT NULL THEN 1 ELSE 0 END AS a_live, "
            "CASE WHEN fb.id IS NOT NULL THEN 1 ELSE 0 END AS b_live "
            "FROM co_change cc "
            "LEFT JOIN files fa ON fa.repo_id = cc.repo_id AND fa.path = cc.path_a "
            "LEFT JOIN files fb ON fb.repo_id = cc.repo_id AND fb.path = cc.path_b "
            f"WHERE cc.repo_id = ? AND (cc.path_a IN ({placeholders}) OR cc.path_b IN ({placeholders})) "
            "ORDER BY cc.decayed_score DESC, cc.co_count DESC LIMIT ?"
        )
        rows = self.conn.execute(sql, [repo_id, *paths, *paths, limit * 3]).fetchall()

        merged: dict[str, dict[str, Any]] = {}
        for r in rows:
            pa, pb = str(r["path_a"]), str(r["path_b"])
            if pa in path_set and pb not in path_set:
                comp, is_live = pb, bool(r["b_live"])
            elif pb in path_set and pa not in path_set:
                comp, is_live = pa, bool(r["a_live"])
            else:
                continue
            if only_live and not is_live:
                continue
            prev = merged.get(comp)
            if prev is None:
                merged[comp] = {
                    "companion_path": comp,
                    "co_count": int(r["co_count"]),
                    "decayed_score": float(r["decayed_score"]),
                    "last_ts": int(r["last_ts"]),
                    "deleted": not is_live,
                }
            else:
                prev["co_count"] += int(r["co_count"])
                prev["decayed_score"] += float(r["decayed_score"])
                prev["last_ts"] = max(prev["last_ts"], int(r["last_ts"]))

        out = sorted(merged.values(), key=lambda x: (x["decayed_score"], x["co_count"]), reverse=True)
        return out[:limit]

    def get_active_docs_with_links(self, repo_id: str = "default") -> list[dict[str, Any]]:
        """Fetch all ACTIVE docs, their latest commit ts, and file links in 2 bulk SQL queries."""
        docs = self.conn.execute(
            """SELECT d.id, d.path, d.doc_type, d.title, d.status, d.updated_ts,
                      COALESCE(MAX(c.ts), 0) AS doc_last_commit_ts
               FROM docs d
               LEFT JOIN commit_files cf ON cf.repo_id = d.repo_id AND cf.path = d.path
               LEFT JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha
               WHERE d.repo_id = ? AND d.status = 'ACTIVE'
               GROUP BY d.id
               ORDER BY d.path ASC""",
            (repo_id,),
        ).fetchall()
        if not docs:
            return []
        links_by_doc: dict[str, list[str]] = {}
        cur = self.conn.cursor()
        cur.row_factory = None
        try:
            for doc_path, target_ref in cur.execute(
                """SELECT dl.doc_path, dl.target_ref
                   FROM doc_links dl
                   JOIN docs d ON d.repo_id = dl.repo_id AND d.path = dl.doc_path
                   WHERE dl.repo_id = ? AND d.status = 'ACTIVE' AND dl.target_type = 'file'""",
                (repo_id,),
            ).fetchall():
                links_by_doc.setdefault(str(doc_path), []).append(str(target_ref))
        finally:
            cur.close()

        results: list[dict[str, Any]] = []
        for d in docs:
            d_dict = dict(d)
            d_dict["doc_last_commit_ts"] = int(d_dict["doc_last_commit_ts"] or 0)
            d_dict["file_refs"] = links_by_doc.get(str(d_dict["path"]), [])
            results.append(d_dict)
        return results

    def get_commit_timestamps_for_paths(
        self, paths: Sequence[str], repo_id: str = "default"
    ) -> dict[str, list[int]]:
        """Return sorted commit timestamps per path in a single bulk query."""
        unique = sorted(set(paths))
        if not unique:
            return {}
        out: dict[str, list[int]] = {}
        cur = self.conn.cursor()
        cur.row_factory = None
        try:
            # SQLite parameter limit safety: chunk at 500 paths
            for i in range(0, len(unique), 500):
                chunk = unique[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                sql = (
                    "SELECT cf.path, c.ts FROM commit_files cf "  # nosec B608  # noqa: S608
                    "JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha "
                    f"WHERE cf.repo_id = ? AND cf.path IN ({placeholders}) "
                    "ORDER BY cf.path, c.ts ASC"
                )
                rows = cur.execute(sql, [repo_id, *chunk]).fetchall()
                for p, ts in rows:
                    out.setdefault(str(p), []).append(int(ts))
        finally:
            cur.close()
        return out

    def count_commits_after(self, path: str, after_ts: int, repo_id: str = "default") -> int:
        row = self.conn.execute(
            """SELECT COUNT(DISTINCT cf.sha) AS n
               FROM commit_files cf
               JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha
               WHERE cf.repo_id = ? AND cf.path = ? AND c.ts > ?""",
            (repo_id, path, after_ts),
        ).fetchone()
        return int(row["n"] or 0) if row else 0

    def get_live_file_set(self, repo_id: str = "default") -> set[str]:
        rows = self.conn.execute("SELECT path FROM files WHERE repo_id = ?", (repo_id,)).fetchall()
        return {str(r["path"]) for r in rows}

    def get_timeline_commits(
        self,
        *,
        path_prefix: str | None = None,
        since_ts: int | None = None,
        limit: int = 25,
        repo_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Return chronological commits (oldest -> newest) with changed files & symbol changes."""
        params: list[Any] = [repo_id]
        if path_prefix:
            sql = """SELECT DISTINCT c.sha, c.parent_shas, c.author, c.ts, c.subject, c.body,
                            c.trailers_json, c.is_merge, c.is_fix, c.is_revert, c.pr_num, c.files_changed
                     FROM commits c
                     JOIN commit_files cf ON cf.repo_id = c.repo_id AND cf.sha = c.sha
                     WHERE c.repo_id = ? AND (cf.path = ? OR cf.path LIKE ?)"""
            params.extend([path_prefix, f"{path_prefix.rstrip('/')}/%"])
        else:
            sql = """SELECT c.sha, c.parent_shas, c.author, c.ts, c.subject, c.body,
                            c.trailers_json, c.is_merge, c.is_fix, c.is_revert, c.pr_num, c.files_changed
                     FROM commits c
                     WHERE c.repo_id = ?"""
        if since_ts is not None:
            sql += " AND c.ts >= ?"
            params.append(since_ts)
        sql += " ORDER BY c.ts DESC LIMIT ?"
        params.append(limit)
        rows = [dict(r) for r in self.conn.execute(sql, params).fetchall()]
        # Chronological order (oldest -> newest) for narrative reading
        rows.reverse()

        for row in rows:
            sha = str(row["sha"])
            f_rows = self.conn.execute(
                """SELECT path, op, added, deleted FROM commit_files
                   WHERE repo_id = ? AND sha = ? ORDER BY (added + deleted) DESC LIMIT 8""",
                (repo_id, sha),
            ).fetchall()
            row["files"] = [dict(f) for f in f_rows]
            s_rows = self.conn.execute(
                """SELECT path, symbol_name, op FROM commit_symbols
                   WHERE repo_id = ? AND sha = ? AND op IN ('ADDED', 'DELETED') LIMIT 10""",
                (repo_id, sha),
            ).fetchall()
            row["symbol_changes"] = [dict(s) for s in s_rows]
            r_rows = self.conn.execute(
                """SELECT old_path, new_path FROM file_renames
                   WHERE repo_id = ? AND sha = ? LIMIT 6""",
                (repo_id, sha),
            ).fetchall()
            row["renames"] = [dict(rn) for rn in r_rows]
        return rows

    # ------------------------------------------------------------------
    # Layer 3: Institutional Docs & Bi-Temporal ADRs / Plans
    # ------------------------------------------------------------------

    def upsert_docs(
        self,
        docs: Sequence[DocRecord],
        links: Sequence[DocLinkRecord],
        repo_id: str = "default",
    ) -> None:
        with self.conn:
            for d in docs:
                self.conn.execute(
                    "DELETE FROM fts_history WHERE repo_id = ? AND source_kind = 'doc' AND source_id = ?",
                    (repo_id, d.path),
                )
                self.conn.execute(
                    """INSERT INTO docs(
                           repo_id, path, doc_type, title, status, valid_from_sha,
                           superseded_by_path, summary, body, updated_ts
                       ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(repo_id, path) DO UPDATE SET
                           doc_type = excluded.doc_type,
                           title = excluded.title,
                           status = excluded.status,
                           valid_from_sha = COALESCE(excluded.valid_from_sha, docs.valid_from_sha),
                           superseded_by_path = COALESCE(excluded.superseded_by_path, docs.superseded_by_path),
                           summary = excluded.summary,
                           body = excluded.body,
                           updated_ts = excluded.updated_ts""",
                    (
                        repo_id,
                        d.path,
                        d.doc_type,
                        d.title,
                        d.status,
                        d.valid_from_sha,
                        d.superseded_by_path,
                        d.summary,
                        d.body,
                        d.updated_ts,
                    ),
                )
                self.conn.execute(
                    """INSERT INTO fts_history(repo_id, source_kind, source_id, title, body, paths)
                       VALUES (?, 'doc', ?, ?, ?, ?)""",
                    (repo_id, d.path, d.title, f"{d.summary}\n{d.body}", d.path),
                )
                self.conn.execute(
                    "DELETE FROM doc_links WHERE repo_id = ? AND doc_path = ?",
                    (repo_id, d.path),
                )

            if links:
                self.conn.executemany(
                    """INSERT INTO doc_links(repo_id, doc_path, target_type, target_ref, relation)
                       VALUES (?, ?, ?, ?, ?)""",
                    [(repo_id, lk.doc_path, lk.target_type, lk.target_ref, lk.relation) for lk in links],
                )

    def mark_doc_superseded(self, old_path: str, new_path: str, repo_id: str = "default") -> None:
        with self.conn:
            self.conn.execute(
                """UPDATE docs
                   SET status = 'SUPERSEDED', superseded_by_path = ?
                   WHERE repo_id = ? AND path = ?""",
                (new_path, repo_id, old_path),
            )

    def get_docs_for_target(
        self, target: str, limit: int = 8, repo_id: str = "default"
    ) -> list[dict[str, Any]]:
        basename = Path(target).name
        rows = self.conn.execute(
            """SELECT DISTINCT d.id, d.path, d.doc_type, d.title, d.status,
                      d.superseded_by_path, d.summary, d.updated_ts
               FROM docs d
               LEFT JOIN doc_links dl ON dl.repo_id = d.repo_id AND dl.doc_path = d.path
               WHERE d.repo_id = ?
                 AND (
                     d.path = ?
                     OR dl.target_ref = ?
                     OR dl.target_ref = ?
                     OR d.body LIKE ?
                 )
               ORDER BY CASE d.status WHEN 'ACTIVE' THEN 0 WHEN 'DEFERRED' THEN 1 ELSE 2 END,
                        d.path DESC
               LIMIT ?""",
            (repo_id, target, target, basename, f"%{basename}%", limit),
        ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Layer 4: FTS5 Hybrid Search
    # ------------------------------------------------------------------

    def search_fts_code(self, query: str, limit: int = 30, repo_id: str = "default") -> list[dict[str, Any]]:
        fts_and = sanitize_fts_query(query, operator="AND")
        if not fts_and:
            return []
        sql = """SELECT s.id, s.file_path, s.fqname, s.name, s.kind, s.signature,
                        s.doc_summary, s.start_line, s.end_line,
                        f.pagerank, bm25(fts_code, 3.0, 2.0, 2.5, 1.0) AS rank_score
                 FROM fts_code
                 JOIN symbols s ON s.id = CAST(fts_code.symbol_id AS INTEGER)
                 JOIN files f ON f.id = s.file_id
                 WHERE fts_code MATCH ? AND fts_code.repo_id = ?
                 ORDER BY rank_score ASC
                 LIMIT ?"""
        rows = self.conn.execute(sql, (fts_and, repo_id, limit)).fetchall()
        if len(rows) < 3 and " AND " in fts_and:
            fts_or = sanitize_fts_query(query, operator="OR")
            or_rows = self.conn.execute(sql, (fts_or, repo_id, limit)).fetchall()
            seen = {int(r["id"]) for r in rows}
            merged = list(rows)
            for r in or_rows:
                if int(r["id"]) not in seen:
                    merged.append(r)
                    seen.add(int(r["id"]))
                if len(merged) >= limit:
                    break
            rows = merged
        return [dict(r) for r in rows]

    def search_fts_history(
        self,
        query: str,
        *,
        source_kind: str | None = None,
        limit: int = 30,
        repo_id: str = "default",
    ) -> list[dict[str, Any]]:
        fts_and = sanitize_fts_query(query, operator="AND")
        if not fts_and:
            return []

        def _exec(expr: str) -> list[sqlite3.Row]:
            sql = """SELECT source_kind, source_id, title,
                            snippet(fts_history, 4, '[', ']', '...', 24) AS snippet,
                            paths, bm25(fts_history, 3.0, 1.5, 1.0) AS rank_score
                     FROM fts_history
                     WHERE fts_history MATCH ? AND repo_id = ?"""
            params: list[Any] = [expr, repo_id]
            if source_kind:
                sql += " AND source_kind = ?"
                params.append(source_kind)
            sql += " ORDER BY rank_score ASC LIMIT ?"
            params.append(limit)
            return self.conn.execute(sql, params).fetchall()

        rows = _exec(fts_and)
        if len(rows) < 3 and " AND " in fts_and:
            fts_or = sanitize_fts_query(query, operator="OR")
            or_rows = _exec(fts_or)
            seen = {(str(r["source_kind"]), str(r["source_id"])) for r in rows}
            merged = list(rows)
            for r in or_rows:
                key = (str(r["source_kind"]), str(r["source_id"]))
                if key not in seen:
                    merged.append(r)
                    seen.add(key)
                if len(merged) >= limit:
                    break
            rows = merged
        return [dict(r) for r in rows]

    def get_commit_by_sha(self, sha: str, repo_id: str = "default") -> dict[str, Any] | None:
        row = self.conn.execute(
            """SELECT sha, parent_shas, author, ts, subject, body, trailers_json,
                      is_merge, is_fix, is_revert, pr_num, files_changed
               FROM commits WHERE repo_id = ? AND sha = ?""",
            (repo_id, sha),
        ).fetchone()
        return dict(row) if row else None

    def get_doc_by_path(self, path: str, repo_id: str = "default") -> dict[str, Any] | None:
        row = self.conn.execute(
            """SELECT id, path, doc_type, title, status, valid_from_sha,
                      superseded_by_path, summary, updated_ts
               FROM docs WHERE repo_id = ? AND path = ?""",
            (repo_id, path),
        ).fetchone()
        return dict(row) if row else None

    def get_stats(self, repo_id: str = "default") -> dict[str, Any]:
        counts: dict[str, Any] = {}
        stat_queries: tuple[tuple[str, str], ...] = (
            ("files", "SELECT COUNT(*) AS n FROM files WHERE repo_id = ?"),
            ("symbols", "SELECT COUNT(*) AS n FROM symbols WHERE repo_id = ?"),
            ("code_edges", "SELECT COUNT(*) AS n FROM code_edges WHERE repo_id = ?"),
            ("commits", "SELECT COUNT(*) AS n FROM commits WHERE repo_id = ?"),
            ("commit_symbols", "SELECT COUNT(*) AS n FROM commit_symbols WHERE repo_id = ?"),
            ("file_renames", "SELECT COUNT(*) AS n FROM file_renames WHERE repo_id = ?"),
            ("co_change", "SELECT COUNT(*) AS n FROM co_change WHERE repo_id = ?"),
            ("docs", "SELECT COUNT(*) AS n FROM docs WHERE repo_id = ?"),
        )
        for table, sql in stat_queries:
            row = self.conn.execute(sql, (repo_id,)).fetchone()
            counts[table] = int(row["n"]) if row else 0
        counts["last_indexed_sha"] = self.get_meta("last_indexed_sha", repo_id)
        counts["indexed_at_utc"] = self.get_meta("indexed_at_utc", repo_id)
        counts["user_version"] = self.get_user_version()
        counts["db_path"] = str(self.db_path)
        counts["db_size_kb"] = (
            round(self.db_path.stat().st_size / 1024.0, 1) if self.db_path.exists() else 0.0
        )
        return counts
