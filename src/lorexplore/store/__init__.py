"""Storage backend protocol and single-file SQLite WAL + FTS5 implementation.

Every core table carries a `repo_id` namespace so the exact same relational
schema and query contract cleanly promote from Tier 0 (local SQLite WAL) to
Tier 2 (multi-tenant PostgreSQL with Row-Level Security).
"""

from __future__ import annotations

import contextlib
import os
import sqlite3
from pathlib import Path

from .code_mixin import _CodeStoreMixin
from .history_mixin import _HistoryStoreMixin
from .schema import (
    DEFAULT_CACHE_KIB,
    DEFAULT_MMAP_BYTES,
    DEFAULT_WAL_AUTOCHECKPOINT,
    SCHEMA_SQL,
    SCHEMA_VERSION,
    LoreStore,
    default_db_path,
    sanitize_fts_query,
)
from .search_mixin import _SearchStoreMixin

__all__ = [
    "DEFAULT_CACHE_KIB",
    "DEFAULT_MMAP_BYTES",
    "DEFAULT_WAL_AUTOCHECKPOINT",
    "SCHEMA_VERSION",
    "LoreStore",
    "SQLiteStore",
    "default_db_path",
    "sanitize_fts_query",
]


class SQLiteStore(_CodeStoreMixin, _HistoryStoreMixin, _SearchStoreMixin):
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
        statements = [s.strip() for s in SCHEMA_SQL.split(";") if s.strip()]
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
