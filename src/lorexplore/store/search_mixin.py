"""Layers 3 & 4 SQLite persistence mixin: docs, links, FTS5 search, and stats."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..models import DocLinkRecord, DocRecord
from .schema import sanitize_fts_query


def _merge_or_fallback(
    and_rows: list[sqlite3.Row],
    or_rows: list[sqlite3.Row],
    key_fn: Callable[[sqlite3.Row], Any],
    limit: int,
) -> list[sqlite3.Row]:
    seen = {key_fn(r) for r in and_rows}
    merged = list(and_rows)
    for r in or_rows:
        k = key_fn(r)
        if k not in seen:
            merged.append(r)
            seen.add(k)
        if len(merged) >= limit:
            break
    return merged


class _SearchStoreMixin:
    """Institutional docs, FTS5 code/history search, and index telemetry."""

    conn: sqlite3.Connection
    db_path: Path

    if TYPE_CHECKING:

        def get_meta(self, key: str, repo_id: str = "default") -> str | None: ...
        def get_user_version(self) -> int: ...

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
            or_rows = self.conn.execute(
                sql, (sanitize_fts_query(query, operator="OR"), repo_id, limit)
            ).fetchall()
            rows = _merge_or_fallback(rows, or_rows, lambda r: int(r["id"]), limit)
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
            or_rows = _exec(sanitize_fts_query(query, operator="OR"))
            rows = _merge_or_fallback(
                rows, or_rows, lambda r: (str(r["source_kind"]), str(r["source_id"])), limit
            )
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
