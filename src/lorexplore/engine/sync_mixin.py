"""Incremental indexing, dirty working-tree overlay, and edge-index caching mixin."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from ..docs_miner import mine_docs
from ..git_miner import (
    get_dirty_status,
    get_head_sha,
    get_installed_hooks,
    list_tracked_files,
    mine_commits,
)
from ..models import RequestContext, make_response
from ..pagerank import compute_file_pagerank
from ..parser import IGNORED_DIRS, MAX_PARSE_BYTES, ParsedFile, detect_lang, parse_file
from ..store import SQLiteStore
from .common import _DIRTY_PARSE_CACHE, _DIRTY_PARSE_CACHE_MAX

EdgeTuple = tuple[str, str, str, str, str]


def _index_dst_keys(dst_fq: str, edge: EdgeTuple, in_by_key: dict[str, list[EdgeTuple]]) -> None:
    in_by_key[dst_fq].append(edge)
    for sep in (".", "::"):
        if sep in dst_fq:
            parts = dst_fq.split(sep)
            for i in range(1, len(parts)):
                in_by_key[sep.join(parts[:i])].append(edge)
            in_by_key[parts[-1]].append(edge)
    if "/" in dst_fq:
        in_by_key[dst_fq.rsplit("/", 1)[-1]].append(edge)


class _SyncMixin:
    """Repository discovery, incremental 4-layer sync, and dirty working-tree overlay."""

    repo_root: Path
    read_only: bool
    store: SQLiteStore
    _edge_tuples_cache: dict[str, list[EdgeTuple]]
    _edge_index_cache: dict[str, tuple[dict[str, list[EdgeTuple]], dict[str, list[EdgeTuple]]]]

    def _discover_repo_files(self) -> list[str]:
        tracked = list_tracked_files(self.repo_root)
        if tracked:
            candidates = tracked
        else:
            candidates = [
                str(p.relative_to(self.repo_root))
                for p in self.repo_root.rglob("*")
                if p.is_file() and not any(part in IGNORED_DIRS for part in p.parts)
            ]

        out: list[str] = []
        for rel in candidates:
            if any(part in IGNORED_DIRS for part in Path(rel).parts):
                continue
            if detect_lang(rel) is None:
                continue
            full = self.repo_root / rel
            if full.is_file() and full.stat().st_size <= MAX_PARSE_BYTES:
                out.append(rel)
        return sorted(set(out))

    def _sync_files(
        self, all_paths: list[str], repo_id: str, *, incremental: bool
    ) -> tuple[int, int, list[str], bool]:
        path_set = set(all_paths)
        existing_hashes = self.store.get_file_hashes(repo_id) if incremental else {}
        removed = [p for p in existing_hashes if p not in path_set]
        if removed:
            self.store.delete_files(removed, repo_id)

        files_parsed = 0
        files_skipped = 0
        md_changed = not incremental or any(p.endswith(".md") for p in removed)
        with self.store.conn:
            for rel in all_paths:
                try:
                    content = (self.repo_root / rel).read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                content_sha = hashlib.sha256(content.encode("utf-8", errors="ignore")).hexdigest()[:16]
                if incremental and existing_hashes.get(rel) == content_sha:
                    files_skipped += 1
                    continue
                parsed = parse_file(rel, content)
                self.store.upsert_file_bundle(parsed.file, parsed.symbols, parsed.edges, repo_id)
                files_parsed += 1
                if rel.endswith(".md"):
                    md_changed = True
        return files_parsed, files_skipped, removed, md_changed

    def _reset_commit_tables(self, repo_id: str) -> None:
        with self.store.conn:
            for table in ("commit_symbols", "file_renames", "co_change", "commit_files", "commits"):
                self.store.conn.execute(f"DELETE FROM {table} WHERE repo_id = ?", (repo_id,))  # nosec B608  # noqa: S608
            self.store.conn.execute(
                "DELETE FROM fts_history WHERE repo_id = ? AND source_kind = 'commit'", (repo_id,)
            )

    def _sync_commits(self, repo_id: str, *, incremental: bool, max_cochange_files: int) -> int:
        if not incremental:
            self._reset_commit_tables(repo_id)
        last_sha = self.store.get_meta("last_indexed_sha", repo_id) if incremental else None
        commits = mine_commits(self.repo_root, since_sha=last_sha)
        inserted = self.store.insert_commits(commits, max_cochange_files=max_cochange_files, repo_id=repo_id)
        head_sha = get_head_sha(self.repo_root)
        if head_sha:
            self.store.set_meta("last_indexed_sha", head_sha, repo_id)
        self.store.set_meta("repo_root", str(self.repo_root), repo_id)
        self.store.set_meta("indexed_at_utc", datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), repo_id)
        return inserted

    def _sync_docs(self, all_paths: list[str], repo_id: str) -> tuple[int, int]:
        docs, doc_links, supersessions = mine_docs(self.repo_root, all_paths, set(all_paths))
        self.store.upsert_docs(docs, doc_links, repo_id)
        for old_p, new_p in supersessions:
            self.store.mark_doc_superseded(old_p, new_p, repo_id)
        return len(docs), len(supersessions)

    def sync(
        self,
        ctx: RequestContext | None = None,
        *,
        incremental: bool = True,
        max_cochange_files: int = 30,
    ) -> dict[str, Any]:
        """Build or incrementally refresh the 4-layer SQLite WAL index."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if self.read_only or ctx.read_only:
            return make_response(
                "error", None, error_code="READ_ONLY", hint="Cannot run sync in read-only mode."
            )

        t0 = time.perf_counter()
        repo_id = ctx.repo_id
        all_paths = self._discover_repo_files()
        files_parsed, files_skipped, removed, md_changed = self._sync_files(
            all_paths, repo_id, incremental=incremental
        )

        if files_parsed > 0 or removed or not incremental:
            pr = compute_file_pagerank(self.store.list_files(repo_id), self.store.get_edge_tuples(repo_id))
            self.store.update_pageranks(pr, repo_id)

        commits_inserted = self._sync_commits(
            repo_id, incremental=incremental, max_cochange_files=max_cochange_files
        )
        docs_count, supersessions_count = self._sync_docs(all_paths, repo_id) if md_changed else (0, 0)

        if not incremental:
            self.store.checkpoint_truncate()
        self._edge_tuples_cache.clear()
        self._edge_index_cache.clear()

        stats = self.store.get_stats(repo_id)
        return make_response(
            "ok",
            {
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "incremental": incremental,
                "files_parsed": files_parsed,
                "files_skipped": files_skipped,
                "files_removed": len(removed),
                "commits_inserted": commits_inserted,
                "docs_indexed": docs_count,
                "supersessions_linked": supersessions_count,
                "stats": stats,
            },
            total_matches=stats["files"],
        )

    def _parse_single_dirty(self, rel: str) -> ParsedFile | None:
        if detect_lang(rel) is None:
            return None
        full = self.repo_root / rel
        try:
            st = full.stat()
        except OSError:
            return None
        if not full.is_file() or st.st_size > MAX_PARSE_BYTES:
            return None
        cache_key = (str(full), st.st_mtime_ns, st.st_size)
        cached = _DIRTY_PARSE_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            content = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return None
        parsed = parse_file(rel, content)
        if len(_DIRTY_PARSE_CACHE) >= _DIRTY_PARSE_CACHE_MAX:
            _DIRTY_PARSE_CACHE.clear()
        _DIRTY_PARSE_CACHE[cache_key] = parsed
        return parsed

    def _dirty_overlay(
        self, *, parse_files: bool = True
    ) -> tuple[Literal["clean", "dirty_overlay"], list[str], dict[str, ParsedFile], set[str]]:
        modified, deleted = get_dirty_status(self.repo_root)
        overlay: dict[str, ParsedFile] = {}
        if parse_files:
            for rel in modified:
                parsed = self._parse_single_dirty(rel)
                if parsed is not None:
                    overlay[rel] = parsed
        dirty_paths = sorted(set(modified) | set(deleted))
        freshness: Literal["clean", "dirty_overlay"] = "dirty_overlay" if dirty_paths else "clean"
        return freshness, dirty_paths, overlay, set(deleted)

    def _get_edge_tuples(self, repo_id: str) -> list[EdgeTuple]:
        cached = self._edge_tuples_cache.get(repo_id)
        if cached is None:
            cached = self.store.get_edge_tuples(repo_id)
            self._edge_tuples_cache[repo_id] = cached
        return cached

    def _get_edge_index(self, repo_id: str) -> tuple[dict[str, list[EdgeTuple]], dict[str, list[EdgeTuple]]]:
        cached = self._edge_index_cache.get(repo_id)
        if cached is not None:
            return cached
        out_by_key: dict[str, list[EdgeTuple]] = defaultdict(list)
        in_by_key: dict[str, list[EdgeTuple]] = defaultdict(list)
        for edge in self._get_edge_tuples(repo_id):
            src_file, src_fq, dst_fq, _kind, _conf = edge
            out_by_key[src_fq].append(edge)
            if src_file != src_fq:
                out_by_key[src_file].append(edge)
            if "." in src_fq:
                out_by_key[src_fq.rsplit(".", 1)[-1]].append(edge)
            _index_dst_keys(dst_fq, edge, in_by_key)
        res = (out_by_key, in_by_key)
        self._edge_index_cache[repo_id] = res
        return res

    def _ensure_synced(self, ctx: RequestContext) -> None:
        if self.read_only or ctx.read_only:
            return
        if not self.store.has_any_files(ctx.repo_id):
            self.sync(ctx, incremental=False)

    def repo_status(self, ctx: RequestContext | None = None) -> dict[str, Any]:
        """Return index stats plus live HEAD staleness, dirty count, and git hook diagnostics."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        stats = self.store.get_stats(ctx.repo_id)
        head_sha = get_head_sha(self.repo_root)
        indexed_sha = stats.get("last_indexed_sha")
        index_stale = bool(head_sha and indexed_sha != head_sha)
        modified, deleted = get_dirty_status(self.repo_root)
        dirty_paths = sorted(set(modified) | set(deleted))
        hooks = get_installed_hooks(self.repo_root)
        freshness: Literal["clean", "dirty_overlay"] = "dirty_overlay" if dirty_paths else "clean"
        payload = {
            **stats,
            "repo": str(self.repo_root),
            "head_sha": head_sha,
            "index_stale": index_stale,
            "dirty_files": len(dirty_paths),
            "hooks_installed": hooks,
        }
        return make_response("ok", payload, freshness=freshness, dirty_paths=dirty_paths)
