"""Layer 1 SQLite persistence mixin: files, symbols, code edges, and PageRank."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from typing import Any

from ..models import EdgeRecord, FileRecord, SymbolRecord


class _CodeStoreMixin:
    """File, symbol, and static graph operations backed by `self.conn`."""

    conn: sqlite3.Connection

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

    def _upsert_file_row(self, file_rec: FileRecord, repo_id: str) -> int:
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
            return file_id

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
        return int(cur.lastrowid)

    def _insert_file_symbols(
        self, file_id: int, file_path: str, symbols: Sequence[SymbolRecord], repo_id: str
    ) -> None:
        for sym in symbols:
            cur = self.conn.execute(
                """INSERT INTO symbols(
                       repo_id, file_id, file_path, fqname, name, kind,
                       signature, doc_summary, start_line, end_line, ast_hash
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    repo_id,
                    file_id,
                    file_path,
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
            self.conn.execute(
                """INSERT INTO fts_code(repo_id, symbol_id, fqname, file_path, signature, doc_summary)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (repo_id, str(int(cur.lastrowid)), sym.fqname, file_path, sym.signature, sym.doc_summary),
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
            self.conn.execute(
                "DELETE FROM fts_code WHERE repo_id = ? AND file_path = ?",
                (repo_id, file_rec.path),
            )
            self.conn.execute(
                "DELETE FROM code_edges WHERE repo_id = ? AND src_file_path = ?",
                (repo_id, file_rec.path),
            )
            file_id = self._upsert_file_row(file_rec, repo_id)
            self._insert_file_symbols(file_id, file_rec.path, symbols, repo_id)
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

    def get_live_file_set(self, repo_id: str = "default") -> set[str]:
        rows = self.conn.execute("SELECT path FROM files WHERE repo_id = ?", (repo_id,)).fetchall()
        return {str(r["path"]) for r in rows}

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
               FROM symbols WHERE repo_id = ? AND (fqname = ? OR name = ? OR fqname LIKE ?)
               ORDER BY CASE WHEN fqname = ? THEN 0 WHEN name = ? THEN 1 ELSE 2 END, file_path ASC LIMIT 10""",
            (repo_id, ref, ref, f"%.{ref}", ref, ref),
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
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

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
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]
