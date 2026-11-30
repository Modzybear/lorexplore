"""Layer 2 SQLite persistence mixin: commits, renames, churn, co-change, and timeline."""

from __future__ import annotations

import json
import math
import sqlite3
from collections.abc import Sequence
from typing import Any

from ..models import CommitRecord


def _merge_cochange_rows(
    rows: Sequence[sqlite3.Row], path_set: set[str], *, only_live: bool, limit: int
) -> list[dict[str, Any]]:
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


class _HistoryStoreMixin:
    """Commit, rename-lineage, temporal co-change, and timeline queries."""

    conn: sqlite3.Connection

    def get_known_commit_shas(self, repo_id: str = "default") -> set[str]:
        rows = self.conn.execute("SELECT sha FROM commits WHERE repo_id = ?", (repo_id,)).fetchall()
        return {str(r["sha"]) for r in rows}

    def _insert_commit_children(self, c: CommitRecord, repo_id: str) -> None:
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
        trailer_text = " ".join(f"{k}: {' '.join(v)}" for k, v in c.trailers.items())
        sym_text = " ".join(f"{s.op.lower()}:{s.symbol_name} {s.symbol_name}" for s in c.symbols[:40])
        full_body = "\n".join(part for part in (c.body, trailer_text, sym_text) if part).strip()
        paths_str = " ".join(f.path for f in c.files[:50])
        self.conn.execute(
            """INSERT INTO fts_history(repo_id, source_kind, source_id, title, body, paths)
               VALUES (?, 'commit', ?, ?, ?, ?)""",
            (repo_id, c.sha, c.subject, full_body, paths_str),
        )

    def _upsert_cochange_pairs(
        self, c: CommitRecord, *, now_ts: int, half_life_days: float, repo_id: str
    ) -> None:
        unique_paths = sorted({f.path for f in c.files})
        age_days = max(0.0, (now_ts - c.ts) / 86400.0)
        weight = math.exp(-math.log(2.0) * age_days / half_life_days)
        pairs = [
            (repo_id, unique_paths[i], unique_paths[j], weight, c.ts)
            for i in range(len(unique_paths))
            for j in range(i + 1, len(unique_paths))
        ]
        if pairs:
            self.conn.executemany(
                """INSERT INTO co_change(repo_id, path_a, path_b, co_count, decayed_score, last_ts)
                   VALUES (?, ?, ?, 1, ?, ?)
                   ON CONFLICT(repo_id, path_a, path_b) DO UPDATE SET
                       co_count = co_count + 1,
                       decayed_score = decayed_score + excluded.decayed_score,
                       last_ts = MAX(last_ts, excluded.last_ts)""",
                pairs,
            )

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
                self._insert_commit_children(c, repo_id)
                if not c.is_merge and 2 <= len(c.files) <= max_cochange_files:
                    self._upsert_cochange_pairs(
                        c, now_ts=now_ts, half_life_days=half_life_days, repo_id=repo_id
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

    def _expand_rename_frontier(
        self, frontier: list[str], seen_set: set[str], seen: list[str], repo_id: str
    ) -> list[str]:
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
        return next_frontier

    def get_lineage_paths(self, path: str, repo_id: str = "default") -> list[str]:
        """Follow file_renames chain backward and forward so `why` survives `git mv`."""
        seen: list[str] = [path]
        seen_set: set[str] = {path}
        frontier = [path]
        for _ in range(10):
            if not frontier:
                break
            frontier = self._expand_rename_frontier(frontier, seen_set, seen, repo_id)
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
        return [dict(r) for r in self.conn.execute(sql, [repo_id, *paths, limit]).fetchall()]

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
        return [dict(r) for r in self.conn.execute(sql, [repo_id, *paths, limit]).fetchall()]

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
        return _merge_cochange_rows(rows, set(paths), only_live=only_live, limit=limit)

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
            for i in range(0, len(unique), 500):
                chunk = unique[i : i + 500]
                placeholders = ",".join("?" for _ in chunk)
                sql = (
                    "SELECT cf.path, c.ts FROM commit_files cf "  # nosec B608  # noqa: S608
                    "JOIN commits c ON c.repo_id = cf.repo_id AND c.sha = cf.sha "
                    f"WHERE cf.repo_id = ? AND cf.path IN ({placeholders}) "
                    "ORDER BY cf.path, c.ts ASC"
                )
                for p, ts in cur.execute(sql, [repo_id, *chunk]).fetchall():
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
        rows.reverse()

        for row in rows:
            sha = str(row["sha"])
            row["files"] = [
                dict(f)
                for f in self.conn.execute(
                    """SELECT path, op, added, deleted FROM commit_files
                       WHERE repo_id = ? AND sha = ? ORDER BY (added + deleted) DESC LIMIT 8""",
                    (repo_id, sha),
                ).fetchall()
            ]
            row["symbol_changes"] = [
                dict(s)
                for s in self.conn.execute(
                    """SELECT path, symbol_name, op FROM commit_symbols
                       WHERE repo_id = ? AND sha = ? AND op IN ('ADDED', 'DELETED') LIMIT 10""",
                    (repo_id, sha),
                ).fetchall()
            ]
            row["renames"] = [
                dict(rn)
                for rn in self.conn.execute(
                    """SELECT old_path, new_path FROM file_renames
                       WHERE repo_id = ? AND sha = ? LIMIT 6""",
                    (repo_id, sha),
                ).fetchall()
            ]
        return rows
