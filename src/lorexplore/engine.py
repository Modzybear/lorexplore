"""High-level LoreEngine orchestrating incremental sync, dirty-tree overlay,
and all 8 progressive-disclosure codebase intelligence tools.
"""

from __future__ import annotations

import fnmatch
import json
import re
import time
from bisect import bisect_right
from collections import defaultdict, deque
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from .docs_miner import mine_docs
from .git_miner import (
    extract_diff_summary,
    get_dirty_status,
    get_head_sha,
    list_tracked_files,
    mine_commits,
)
from .models import (
    DocLinkRecord,
    DocRecord,
    RequestContext,
    estimate_tokens,
    make_response,
)
from .pagerank import compute_file_pagerank
from .parser import (
    IGNORED_DIRS,
    MAX_PARSE_BYTES,
    ParsedFile,
    detect_lang,
    parse_file,
    render_skeleton,
)
from .store import SQLiteStore, default_db_path


def _fmt_date(ts: int) -> str:
    if not ts:
        return "unknown"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")


def _parse_since_ts(since: str | None) -> int | None:
    if not since:
        return None
    s = since.strip()
    if s.isdigit():
        return int(s)
    # Relative shorthand: e.g., 7d, 30d, 12w
    m = re.match(r"^(\d+)([dwm])$", s.lower())
    if m:
        n = int(m.group(1))
        mult = {"d": 86400, "w": 7 * 86400, "m": 30 * 86400}[m.group(2)]
        return int(time.time()) - n * mult
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp())
    except ValueError:
        return None


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "decision"


_DIRTY_PARSE_CACHE: dict[tuple[str, int, int], ParsedFile] = {}
_DIRTY_PARSE_CACHE_MAX = 128


class LoreEngine:
    """Repo-agnostic local-first codebase intelligence & git archaeology engine."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        db_path: str | Path | None = None,
        read_only: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.db_path = Path(db_path).expanduser().resolve() if db_path else default_db_path(self.repo_root)
        self.read_only = read_only
        self.store = SQLiteStore(self.db_path, read_only=read_only)
        self._edge_tuples_cache: dict[str, list[tuple[str, str, str, str, str]]] = {}
        self._edge_index_cache: dict[
            str,
            tuple[
                dict[str, list[tuple[str, str, str, str, str]]],
                dict[str, list[tuple[str, str, str, str, str]]],
            ],
        ] = {}
        if not read_only:
            self.store.init_schema()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> LoreEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Indexing & Incremental Sync
    # ------------------------------------------------------------------

    def _discover_repo_files(self) -> list[str]:
        tracked = list_tracked_files(self.repo_root)
        if tracked:
            candidates = tracked
        else:
            candidates = []
            for p in self.repo_root.rglob("*"):
                if any(part in IGNORED_DIRS for part in p.parts):
                    continue
                if p.is_file():
                    candidates.append(str(p.relative_to(self.repo_root)))

        out: list[str] = []
        for rel in candidates:
            parts = Path(rel).parts
            if any(part in IGNORED_DIRS for part in parts):
                continue
            if detect_lang(rel) is None:
                continue
            full = self.repo_root / rel
            if full.is_file() and full.stat().st_size <= MAX_PARSE_BYTES:
                out.append(rel)
        return sorted(set(out))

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
                "error",
                None,
                error_code="READ_ONLY",
                hint="Cannot run sync in read-only mode.",
            )

        t0 = time.perf_counter()
        repo_id = ctx.repo_id
        all_paths = self._discover_repo_files()
        path_set = set(all_paths)
        existing_hashes = self.store.get_file_hashes(repo_id) if incremental else {}

        # Remove deleted files
        removed = [p for p in existing_hashes if p not in path_set]
        if removed:
            self.store.delete_files(removed, repo_id)

        import hashlib

        files_parsed = 0
        files_skipped = 0
        md_changed = not incremental or any(p.endswith(".md") for p in removed)
        with self.store.conn:
            for rel in all_paths:
                full = self.repo_root / rel
                try:
                    content = full.read_text(encoding="utf-8", errors="ignore")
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

        # Recompute global Personalized PageRank when any file changed (or full sync)
        if files_parsed > 0 or removed or not incremental:
            files = self.store.list_files(repo_id)
            edges = self.store.get_edge_tuples(repo_id)
            pr = compute_file_pagerank(files, edges)
            self.store.update_pageranks(pr, repo_id)

        # Mine non-squashed git commits incrementally (full sync resets temporal tables cleanly)
        if not incremental:
            with self.store.conn:
                self.store.conn.execute("DELETE FROM commit_symbols WHERE repo_id = ?", (repo_id,))
                self.store.conn.execute("DELETE FROM file_renames WHERE repo_id = ?", (repo_id,))
                self.store.conn.execute("DELETE FROM co_change WHERE repo_id = ?", (repo_id,))
                self.store.conn.execute("DELETE FROM commit_files WHERE repo_id = ?", (repo_id,))
                self.store.conn.execute("DELETE FROM commits WHERE repo_id = ?", (repo_id,))
                self.store.conn.execute(
                    "DELETE FROM fts_history WHERE repo_id = ? AND source_kind = 'commit'", (repo_id,)
                )
        last_sha = self.store.get_meta("last_indexed_sha", repo_id) if incremental else None
        commits = mine_commits(self.repo_root, since_sha=last_sha)
        commits_inserted = self.store.insert_commits(
            commits,
            max_cochange_files=max_cochange_files,
            repo_id=repo_id,
        )
        head_sha = get_head_sha(self.repo_root)
        if head_sha:
            self.store.set_meta("last_indexed_sha", head_sha, repo_id)
        self.store.set_meta("repo_root", str(self.repo_root), repo_id)
        self.store.set_meta(
            "indexed_at_utc",
            datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            repo_id,
        )

        # Mine institutional docs & bi-temporal supersessions only when markdown changed
        docs_count = 0
        supersessions_count = 0
        if md_changed:
            docs, doc_links, supersessions = mine_docs(self.repo_root, all_paths, path_set)
            self.store.upsert_docs(docs, doc_links, repo_id)
            for old_p, new_p in supersessions:
                self.store.mark_doc_superseded(old_p, new_p, repo_id)
            docs_count = len(docs)
            supersessions_count = len(supersessions)

        if not incremental:
            self.store.checkpoint_truncate()
        self._edge_tuples_cache.clear()
        self._edge_index_cache.clear()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        stats = self.store.get_stats(repo_id)
        return make_response(
            "ok",
            {
                "elapsed_ms": elapsed_ms,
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

    # ------------------------------------------------------------------
    # Dirty Working-Tree Overlay (Anti-Stale-Miss Guarantee)
    # ------------------------------------------------------------------

    def _dirty_overlay(
        self, *, parse_files: bool = True
    ) -> tuple[Literal["clean", "dirty_overlay"], list[str], dict[str, ParsedFile], set[str]]:
        modified, deleted = get_dirty_status(self.repo_root)
        overlay: dict[str, ParsedFile] = {}
        if parse_files:
            for rel in modified:
                if detect_lang(rel) is None:
                    continue
                full = self.repo_root / rel
                try:
                    st = full.stat()
                except OSError:
                    continue
                if not full.is_file() or st.st_size > MAX_PARSE_BYTES:
                    continue
                cache_key = (str(full), st.st_mtime_ns, st.st_size)
                cached = _DIRTY_PARSE_CACHE.get(cache_key)
                if cached is not None:
                    overlay[rel] = cached
                    continue
                try:
                    content = full.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                parsed = parse_file(rel, content)
                if len(_DIRTY_PARSE_CACHE) >= _DIRTY_PARSE_CACHE_MAX:
                    _DIRTY_PARSE_CACHE.clear()
                _DIRTY_PARSE_CACHE[cache_key] = parsed
                overlay[rel] = parsed
        dirty_paths = sorted(set(modified) | set(deleted))
        freshness: Literal["clean", "dirty_overlay"] = "dirty_overlay" if dirty_paths else "clean"
        return freshness, dirty_paths, overlay, set(deleted)

    def _get_edge_tuples(self, repo_id: str) -> list[tuple[str, str, str, str, str]]:
        cached = self._edge_tuples_cache.get(repo_id)
        if cached is None:
            cached = self.store.get_edge_tuples(repo_id)
            self._edge_tuples_cache[repo_id] = cached
        return cached

    def _get_edge_index(
        self, repo_id: str
    ) -> tuple[
        dict[str, list[tuple[str, str, str, str, str]]],
        dict[str, list[tuple[str, str, str, str, str]]],
    ]:
        cached = self._edge_index_cache.get(repo_id)
        if cached is not None:
            return cached
        all_edges = self._get_edge_tuples(repo_id)
        out_by_key: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
        in_by_key: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
        for edge in all_edges:
            src_file, src_fq, dst_fq, _kind, _conf = edge
            out_by_key[src_fq].append(edge)
            if src_file != src_fq:
                out_by_key[src_file].append(edge)
            if "." in src_fq:
                out_by_key[src_fq.rsplit(".", 1)[-1]].append(edge)
            in_by_key[dst_fq].append(edge)
            if "." in dst_fq:
                parts = dst_fq.split(".")
                for i in range(1, len(parts)):
                    in_by_key[".".join(parts[:i])].append(edge)
                in_by_key[parts[-1]].append(edge)
            if "::" in dst_fq:
                parts = dst_fq.split("::")
                for i in range(1, len(parts)):
                    in_by_key["::".join(parts[:i])].append(edge)
                in_by_key[parts[-1]].append(edge)
            if "/" in dst_fq:
                in_by_key[dst_fq.rsplit("/", 1)[-1]].append(edge)
        res = (out_by_key, in_by_key)
        self._edge_index_cache[repo_id] = res
        return res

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

    def _ensure_synced(self, ctx: RequestContext) -> None:
        if self.read_only or ctx.read_only:
            return
        if not self.store.has_any_files(ctx.repo_id):
            self.sync(ctx, incremental=False)

    # ------------------------------------------------------------------
    # Tool 1: repo_map
    # ------------------------------------------------------------------

    def repo_map(
        self,
        ctx: RequestContext | None = None,
        *,
        focus_paths: Sequence[str] | None = None,
        query: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Aider-style Personalized PageRank skeleton map budgeted to max_tokens."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, deleted = self._dirty_overlay(parse_files=False)
        dirty_set = set(dirty_paths) - deleted

        files = [f for f in self.store.list_files(ctx.repo_id) if f["path"] not in deleted]
        if not files:
            return make_response(
                "empty",
                {"files": [], "markdown": ""},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No indexed files found. Run `lxp sync` first.",
            )

        # Compute Personalized PageRank if focus_paths or query is supplied
        seed_weights: dict[str, float] = {}
        if focus_paths:
            for fp in focus_paths:
                for f in files:
                    if f["path"] == fp or f["path"].startswith(fp.rstrip("/") + "/") or fp in f["path"]:
                        seed_weights[f["path"]] = seed_weights.get(f["path"], 0.0) + 5.0
        if query:
            for hit in self.store.search_fts_code(query, limit=25, repo_id=ctx.repo_id):
                p = str(hit["file_path"])
                seed_weights[p] = seed_weights.get(p, 0.0) + 3.0
            for hit in self.store.search_fts_history(query, limit=15, repo_id=ctx.repo_id):
                for p in str(hit.get("paths", "")).split():
                    if p:
                        seed_weights[p] = seed_weights.get(p, 0.0) + 1.5

        if seed_weights:
            edges = self._get_edge_tuples(ctx.repo_id)
            pr_scores = compute_file_pagerank(files, edges, seed_weights=seed_weights, iterations=12)
            ranked = sorted(files, key=lambda f: pr_scores.get(f["path"], 0.0), reverse=True)
        else:
            pr_scores = {f["path"]: float(f["pagerank"]) for f in files}
            ranked = files

        # Binary-like greedy fill strictly within max_tokens
        selected_files: list[dict[str, Any]] = []
        md_lines: list[str] = ["# Repository Map (Personalized PageRank)"]
        used_tokens = estimate_tokens(md_lines[0])
        truncated = False

        for f in ranked:
            path = str(f["path"])
            parsed_dirty = self._parse_single_dirty(path) if path in dirty_set else None
            syms: list[dict[str, Any]]
            if parsed_dirty is not None:
                syms = [
                    {
                        "name": s.name,
                        "kind": s.kind,
                        "signature": s.signature,
                        "start_line": s.start_line,
                    }
                    for s in parsed_dirty.symbols
                    if s.kind != "module"
                ]
            else:
                syms = [
                    s for s in self.store.get_symbols_for_file(path, ctx.repo_id) if s["kind"] != "module"
                ]

            top_syms = syms[:6]
            block_lines = [f"- **{path}** (`{f['lang']}`, {f['loc']} LOC, pr={pr_scores.get(path, 0.0):.4f})"]
            for s in top_syms:
                block_lines.append(f"  - L{s['start_line']}: `{str(s['signature'])[:95]}`")
            block_text = "\n".join(block_lines)
            cost = estimate_tokens(block_text)
            if used_tokens + cost > max_tokens and selected_files:
                truncated = True
                break
            used_tokens += cost
            md_lines.append(block_text)
            selected_files.append(
                {
                    "path": path,
                    "lang": f["lang"],
                    "loc": f["loc"],
                    "pagerank": round(pr_scores.get(path, 0.0), 5),
                    "dirty": path in dirty_set,
                    "top_symbols": [
                        {"line": s["start_line"], "signature": str(s["signature"])[:95]} for s in top_syms
                    ],
                }
            )

        return make_response(
            "ok",
            {"files": selected_files, "markdown": "\n".join(md_lines)},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(ranked),
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
        )

    # ------------------------------------------------------------------
    # Tool 2: locate
    # ------------------------------------------------------------------

    def locate(
        self,
        ctx: RequestContext | None = None,
        *,
        query: str,
        scope: str = "all",
        max_tokens: int = 800,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """Unified RRF progressive-disclosure search across code, history, and docs."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if not query or not query.strip():
            return make_response(
                "error",
                None,
                error_code="EMPTY_QUERY",
                hint="Provide a non-empty search query.",
            )
        if scope not in ("all", "code", "history", "docs"):
            return make_response(
                "error",
                None,
                error_code="INVALID_SCOPE",
                hint="scope must be one of: all, code, history, docs",
            )

        self._ensure_synced(ctx)
        freshness, dirty_paths, overlay, deleted = self._dirty_overlay()
        offset = int(cursor) if (cursor and cursor.isdigit()) else 0
        q_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9_]+", query) if len(t) >= 2]

        candidates: list[dict[str, Any]] = []

        # 1) Code symbols (SQLite FTS5 + RRF with PageRank + dirty-tree overlay)
        if scope in ("all", "code"):
            raw_code = self.store.search_fts_code(query, limit=40, repo_id=ctx.repo_id)
            # Filter out files replaced by dirty overlay or deleted
            filtered_code = [
                r for r in raw_code if r["file_path"] not in deleted and r["file_path"] not in overlay
            ]
            # Add live dirty-tree symbol matches so uncommitted edits are always found!
            for rel, parsed in overlay.items():
                for s in parsed.symbols:
                    hay = f"{s.fqname} {s.file_path} {s.signature} {s.doc_summary}".lower()
                    if any(tok in hay for tok in q_tokens):
                        filtered_code.append(
                            {
                                "id": f"dirty:{rel}:{s.start_line}",
                                "file_path": rel,
                                "fqname": s.fqname,
                                "name": s.name,
                                "kind": s.kind,
                                "signature": s.signature,
                                "doc_summary": s.doc_summary,
                                "start_line": s.start_line,
                                "end_line": s.end_line,
                                "pagerank": 0.05,
                                "rank_score": -10.0,
                                "dirty": True,
                            }
                        )

            # RRF combining FTS rank order + PageRank order
            by_pr = sorted(filtered_code, key=lambda r: float(r.get("pagerank", 0.0)), reverse=True)
            pr_rank = {str(r["fqname"]): i + 1 for i, r in enumerate(by_pr)}
            paths_to_stat = list({str(r["file_path"]) for r in filtered_code})
            churn = self.store.get_file_churn_stats(paths_to_stat, ctx.repo_id)

            per_file_count: dict[str, int] = {}
            for i, r in enumerate(filtered_code):
                fp = str(r["file_path"])
                # Cap repeated hits from the same file (especially Markdown headings) for result diversity
                max_per_file = 1 if r["kind"] == "section" else 2
                if per_file_count.get(fp, 0) >= max_per_file:
                    continue
                per_file_count[fp] = per_file_count.get(fp, 0) + 1

                rrf = (1.0 / (60.0 + i + 1)) + 0.5 * (1.0 / (60.0 + pr_rank.get(str(r["fqname"]), 50)))
                if r["kind"] == "section":
                    rrf *= 0.65  # Prefer actual code symbols over markdown headings in code search
                if query.lower() in str(r["name"]).lower():
                    rrf += 0.015
                st = churn.get(fp, {"commits": 0, "fixes": 0, "reverts": 0})
                candidates.append(
                    {
                        "score": rrf,
                        "kind": "code",
                        "symbol_id": r["id"],
                        "fqname": r["fqname"],
                        "symbol_kind": r["kind"],
                        "location": f"{fp}:{r['start_line']}-{r['end_line']}",
                        "signature": str(r["signature"])[:110],
                        "summary": str(r["doc_summary"])[:120],
                        "hotspot": f"{st['commits']}c/{st['fixes']}f" if st["commits"] else "",
                        "dirty": bool(r.get("dirty", False)),
                    }
                )

        # 2) History (commits) & Docs (ADRs / Plans)
        if scope in ("all", "history", "docs"):
            sk = "commit" if scope == "history" else ("doc" if scope == "docs" else None)
            hist_hits = self.store.search_fts_history(query, source_kind=sk, limit=30, repo_id=ctx.repo_id)
            for i, h in enumerate(hist_hits):
                rrf = 0.9 / (60.0 + i + 1)
                item: dict[str, Any] = {
                    "score": rrf,
                    "kind": h["source_kind"],
                    "id": h["source_id"][:12] if h["source_kind"] == "commit" else h["source_id"],
                    "title": str(h["title"])[:110],
                    "snippet": str(h["snippet"])[:140],
                }
                if h["source_kind"] == "doc":
                    doc = self.store.get_doc_by_path(str(h["source_id"]), ctx.repo_id)
                    if doc:
                        item["doc_status"] = doc["status"]
                        if doc["superseded_by_path"]:
                            item["superseded_by"] = doc["superseded_by_path"]
                        if doc["status"] == "SUPERSEDED":
                            item["score"] *= 0.65
                candidates.append(item)

        candidates.sort(key=lambda x: x["score"], reverse=True)
        total = len(candidates)
        if total == 0:
            return make_response(
                "empty",
                {"hits": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                total_matches=0,
                hint="No matching symbols, commits, or docs found.",
            )

        # Apply cursor + token budget
        hits: list[dict[str, Any]] = []
        used_tokens = 24
        next_cursor: str | None = None
        truncated = False
        for idx in range(offset, total):
            item = dict(candidates[idx])
            item["score"] = round(float(item["score"]), 5)
            cost = estimate_tokens(json.dumps(item))
            if used_tokens + cost > max_tokens and hits:
                truncated = True
                next_cursor = str(idx)
                break
            used_tokens += cost
            hits.append(item)

        return make_response(
            "ok",
            {"hits": hits},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=total,
            next_cursor=next_cursor,
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
        )

    # ------------------------------------------------------------------
    # Tool 3: read_symbol
    # ------------------------------------------------------------------

    def read_symbol(
        self,
        ctx: RequestContext | None = None,
        *,
        targets: Sequence[str],
        mode: str = "skeleton",
        context_lines: int = 0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        """Batch-hydrate exact AST bodies or signature skeletons for symbol IDs or path:start-end."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if not targets:
            return make_response(
                "error",
                None,
                error_code="NO_TARGETS",
                hint="Pass at least one target (symbol_id, fqname, file path, or path:start-end).",
            )
        if mode not in ("skeleton", "body"):
            return make_response(
                "error",
                None,
                error_code="INVALID_MODE",
                hint="mode must be 'skeleton' or 'body'.",
            )

        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        items: list[dict[str, Any]] = []
        used_tokens = 24
        truncated = False

        for raw_target in targets:
            resolved = self._resolve_read_target(raw_target, ctx.repo_id)
            if resolved is None:
                items.append({"target": raw_target, "found": False})
                continue
            rel_path, start_line, end_line, sym_name = resolved
            full = self.repo_root / rel_path
            if not full.is_file():
                items.append({"target": raw_target, "found": False, "path": rel_path})
                continue
            content = full.read_text(encoding="utf-8", errors="ignore")
            lines = content.splitlines()

            if mode == "skeleton" and start_line == 1 and end_line >= len(lines):
                body = render_skeleton(rel_path, content)
            else:
                s_idx = max(0, start_line - 1 - max(0, context_lines))
                e_idx = min(len(lines), end_line + max(0, context_lines))
                sliced = lines[s_idx:e_idx]
                if mode == "skeleton" and len(sliced) > 12:
                    # Compact signature + first docstring lines
                    body = (
                        "\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(sliced[:10]))
                        + f"\n... ({len(sliced) - 10} lines omitted in skeleton mode)"
                    )
                else:
                    body = "\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(sliced))

            entry: dict[str, Any] = {
                "target": raw_target,
                "found": True,
                "path": rel_path,
                "symbol": sym_name,
                "lines": f"{start_line}-{end_line}",
                "mode": mode,
                "content": body,
            }
            cost = estimate_tokens(body) + 20
            if used_tokens + cost > max_tokens:
                if not items:
                    # Trim single oversized item cleanly to budget
                    max_chars = max(200, (max_tokens - used_tokens - 30) * 4)
                    trimmed = body[:max_chars] + "\n... [truncated to max_tokens]"
                    entry["content"] = trimmed
                    items.append(entry)
                    used_tokens += estimate_tokens(trimmed)
                truncated = True
                break
            used_tokens += cost
            items.append(entry)

        found_count = sum(1 for x in items if x.get("found"))
        status: Literal["ok", "empty"] = "ok" if found_count > 0 else "empty"
        return make_response(
            status,
            {"items": items},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=found_count,
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
        )

    def _resolve_read_target(self, raw: str, repo_id: str) -> tuple[str, int, int, str] | None:
        # Format: path:start-end or path:line
        m = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", raw)
        if m and (self.repo_root / m.group(1)).is_file():
            p = m.group(1)
            s = int(m.group(2))
            e = int(m.group(3)) if m.group(3) else s + 25
            return p, s, e, f"{p}:{s}-{e}"
        # Direct file path
        if (self.repo_root / raw).is_file():
            lines = (self.repo_root / raw).read_text(encoding="utf-8", errors="ignore").splitlines()
            return raw, 1, max(1, len(lines)), raw
        # Symbol id / fqname / short name
        syms = self.store.get_symbol_by_ref(raw, repo_id)
        if syms:
            top = syms[0]
            return str(top["file_path"]), int(top["start_line"]), int(top["end_line"]), str(top["fqname"])
        return None

    # ------------------------------------------------------------------
    # Tool 4: trace_graph
    # ------------------------------------------------------------------

    def trace_graph(
        self,
        ctx: RequestContext | None = None,
        *,
        target: str,
        direction: str = "both",
        depth: int = 2,
        max_tokens: int = 1200,
        _skip_overlay: bool = False,
    ) -> dict[str, Any]:
        """Deterministic N-hop traversal over static AST/import/test edges."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if direction not in ("callers", "callees", "both", "tests"):
            return make_response(
                "error",
                None,
                error_code="INVALID_DIRECTION",
                hint="direction must be one of: callers, callees, both, tests",
            )
        depth = max(1, min(4, int(depth)))
        self._ensure_synced(ctx)
        freshness: Literal["clean", "dirty_overlay"]
        dirty_paths: list[str]
        if _skip_overlay:
            freshness, dirty_paths = "clean", []
        else:
            freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        # Normalize target: include language-appropriate module/file stems for polyglot graph lookup
        seeds = [target]
        t_path = Path(target)
        if target.endswith(".py"):
            mod = target[:-3].replace("/", ".")
            if mod.endswith(".__init__"):
                mod = mod[:-9]
            seeds.append(mod)
            seeds.append(t_path.stem)
        elif t_path.suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
            seeds.append(target.rsplit(".", 1)[0])
            seeds.append(t_path.stem)
        elif t_path.suffix == ".go":
            seeds.append(target.rsplit(".", 1)[0])
            if str(t_path.parent) != ".":
                seeds.append(str(t_path.parent).replace("\\", "/"))
                seeds.append(t_path.parent.name)
            seeds.append(t_path.stem)
        elif t_path.suffix == ".rs":
            rs_parts = list(t_path.with_suffix("").parts)
            if rs_parts and rs_parts[0] == "src":
                rs_parts = rs_parts[1:]
            if rs_parts and rs_parts[-1] in ("mod", "lib"):
                rs_parts = rs_parts[:-1]
            if rs_parts:
                seeds.append("::".join(rs_parts))
                seeds.append("crate::" + "::".join(rs_parts))
            seeds.append(t_path.stem)
        elif t_path.suffix in (".sh", ".bash"):
            seeds.append(t_path.name)
            seeds.append(t_path.stem)

        # Reuse cached in-memory edge adjacency index (invalidated on sync())
        out_by_key, in_by_key = self._get_edge_index(ctx.repo_id)
        want_out = direction in ("callees", "both")

        visited: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        collected: list[dict[str, Any]] = []
        seen_edge: set[tuple[str, str, str, str]] = set()

        while queue:
            node, d = queue.popleft()
            if d >= depth:
                continue
            rows: list[tuple[str, tuple[str, str, str, str, str]]] = []
            if want_out:
                for e in out_by_key.get(node, ()):
                    rows.append(("callee", e))
            if direction in ("callers", "both"):
                for e in in_by_key.get(node, ()):
                    rows.append(("caller", e))
            if direction == "tests":
                for e in in_by_key.get(node, ()):
                    if e[3] in ("TESTS", "IMPORTS") and "test" in e[0].lower():
                        rows.append(("test", e))

            for rel_dir, (src_file, src_fq, dst_fq, kind, conf) in rows:
                sig = (rel_dir, src_fq, dst_fq, kind)
                if sig in seen_edge:
                    continue
                seen_edge.add(sig)
                collected.append(
                    {
                        "hop": d + 1,
                        "direction": rel_dir,
                        "src_file": src_file,
                        "src": src_fq,
                        "dst": dst_fq,
                        "kind": kind,
                        "confidence": conf,
                    }
                )
                nxt = dst_fq if rel_dir == "callee" else src_fq
                if nxt not in visited and len(visited) < 200:
                    visited.add(nxt)
                    queue.append((nxt, d + 1))

        # Prioritize EXTRACTED edges & lower hops
        collected.sort(key=lambda r: (r["hop"], 0 if r["confidence"] == "EXTRACTED" else 1, r["src"]))
        if not collected:
            return make_response(
                "empty",
                {"target": target, "edges": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No static edges found for this target. Try `co_change_impact` for temporal/runtime coupling.",
            )

        edges_out: list[dict[str, Any]] = []
        used_tokens = 30
        truncated = False
        for edge_item in collected:
            cost = estimate_tokens(json.dumps(edge_item))
            if used_tokens + cost > max_tokens and edges_out:
                truncated = True
                break
            used_tokens += cost
            edges_out.append(edge_item)

        return make_response(
            "ok",
            {"target": target, "direction": direction, "depth": depth, "edges": edges_out},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(collected),
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
        )

    # ------------------------------------------------------------------
    # Tool 5: explain_why
    # ------------------------------------------------------------------

    def explain_why(
        self,
        ctx: RequestContext | None = None,
        *,
        target: str,
        line_range: str | None = None,
        max_commits: int = 8,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Core git-archaeology narrative card: Lore commits, ADRs/Plans & co-changed companions."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        # Resolve target to file path (accepting symbol names too)
        target_path = target
        if not (self.repo_root / target_path).exists():
            syms = self.store.get_symbol_by_ref(target, ctx.repo_id)
            if syms:
                target_path = str(syms[0]["file_path"])

        lineage = self.store.get_lineage_paths(target_path, ctx.repo_id)
        raw_commits = self.store.get_commits_for_path(
            target_path, limit=max_commits, repo_id=ctx.repo_id, follow_renames=True
        )
        symbol_changes = self.store.get_symbol_changes_for_paths(lineage, limit=12, repo_id=ctx.repo_id)
        docs = self.store.get_docs_for_target(target_path, limit=6, repo_id=ctx.repo_id)
        companions = self.store.get_co_changes(
            target_path, limit=8, repo_id=ctx.repo_id, only_live=False, follow_renames=True
        )

        if not raw_commits and not docs and not companions:
            return make_response(
                "empty",
                {
                    "target": target_path,
                    "lineage": lineage,
                    "commits": [],
                    "symbol_changes": [],
                    "docs": [],
                    "co_changes": [],
                },
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No git commits, ADRs, or co-change records found for this target.",
            )

        commits_out: list[dict[str, Any]] = []
        used_tokens = 40
        truncated = False

        for c in raw_commits:
            trailers = json.loads(c["trailers_json"] or "{}")
            badges: list[str] = []
            if c["is_revert"]:
                badges.append("REVERT")
            if c["is_fix"]:
                badges.append("FIX")
            if c["is_merge"]:
                badges.append("MERGE")
            if trailers:
                badges.append("LORE")
            entry: dict[str, Any] = {
                "sha": str(c["sha"])[:8],
                "date": _fmt_date(int(c["ts"])),
                "author": c["author"],
                "subject": c["subject"],
                "diff": f"+{c['added']}/-{c['deleted']}",
                "badges": badges,
            }
            if c["pr_num"]:
                entry["pr"] = c["pr_num"]
            if trailers:
                entry["lore_trailers"] = trailers
            elif c["body"]:
                first_para = c["body"].strip().split("\n\n")[0].replace("\n", " ")[:220]
                if first_para and first_para != c["subject"]:
                    entry["note"] = first_para

            cost = estimate_tokens(json.dumps(entry))
            if used_tokens + cost > int(max_tokens * 0.6) and commits_out:
                truncated = True
                break
            used_tokens += cost
            commits_out.append(entry)

        docs_out: list[dict[str, Any]] = []
        for d in docs:
            d_entry: dict[str, Any] = {
                "path": d["path"],
                "type": d["doc_type"],
                "title": d["title"],
                "status": d["status"],
                "summary": str(d["summary"])[:180],
            }
            if d["superseded_by_path"]:
                d_entry["superseded_by"] = d["superseded_by_path"]
            cost = estimate_tokens(json.dumps(d_entry))
            if used_tokens + cost > int(max_tokens * 0.85) and docs_out:
                truncated = True
                break
            used_tokens += cost
            docs_out.append(d_entry)

        companions_out: list[dict[str, Any]] = []
        for cc in companions:
            cc_entry: dict[str, Any] = {
                "path": cc["companion_path"],
                "co_count": cc["co_count"],
                "decayed_score": round(float(cc["decayed_score"]), 3),
                "last_co_change": _fmt_date(int(cc["last_ts"])),
            }
            if cc.get("deleted"):
                cc_entry["deleted"] = True
            cost = estimate_tokens(json.dumps(cc_entry))
            if used_tokens + cost > max_tokens and companions_out:
                truncated = True
                break
            used_tokens += cost
            companions_out.append(cc_entry)

        sym_out = [
            {
                "sha": str(sc["sha"])[:8],
                "date": _fmt_date(int(sc["ts"])),
                "op": sc["op"],
                "symbol": sc["symbol_name"],
                "path": sc["path"],
            }
            for sc in symbol_changes[:8]
        ]

        return make_response(
            "ok",
            {
                "target": target_path,
                "lineage": lineage,
                "line_range": line_range,
                "commits": commits_out,
                "symbol_changes": sym_out,
                "docs": docs_out,
                "co_changes": companions_out,
            },
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(raw_commits) + len(docs) + len(companions),
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
        )

    # ------------------------------------------------------------------
    # Tool 6: co_change_impact
    # ------------------------------------------------------------------

    def co_change_impact(
        self,
        ctx: RequestContext | None = None,
        *,
        target: str = "working_tree",
        depth: int = 2,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Unify static AST blast radius with historical temporal co-change coupling."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        if target == "working_tree":
            seed_paths = list(dirty_paths)
            if not seed_paths:
                return make_response(
                    "empty",
                    {"targets": [], "static_dependents": [], "temporal_companions": [], "linked_docs": []},
                    freshness=freshness,
                    dirty_paths=dirty_paths,
                    hint="Working tree is clean. Pass a specific file path or symbol to inspect blast radius.",
                )
        else:
            seed_paths = [t.strip() for t in target.split(",") if t.strip()]

        static_deps: dict[str, dict[str, Any]] = {}
        temporal: dict[str, dict[str, Any]] = {}
        linked_docs: dict[str, dict[str, Any]] = {}

        for sp in seed_paths:
            # 1) Static callers & tests
            tr = self.trace_graph(
                ctx, target=sp, direction="callers", depth=depth, max_tokens=600, _skip_overlay=True
            )
            for e in (tr.get("data") or {}).get("edges", []):
                src_f = str(e["src_file"])
                if src_f == sp:
                    continue
                if src_f not in static_deps:
                    static_deps[src_f] = {
                        "path": src_f,
                        "hop": e["hop"],
                        "kind": e["kind"],
                        "confidence": e["confidence"],
                        "via": e["src"],
                    }

            # 2) Temporal co-change coupling (live files only so deleted ghosts never pollute blast radius!)
            for cc in self.store.get_co_changes(
                sp, limit=12, repo_id=ctx.repo_id, only_live=True, follow_renames=True
            ):
                comp = str(cc["companion_path"])
                if comp in seed_paths:
                    continue
                prev = temporal.get(comp)
                score = float(cc["decayed_score"])
                if prev is None or score > prev["decayed_score"]:
                    temporal[comp] = {
                        "path": comp,
                        "co_count": int(cc["co_count"]),
                        "decayed_score": round(score, 3),
                        "last_co_change": _fmt_date(int(cc["last_ts"])),
                        "coupled_with": sp,
                        "implicit_only": comp not in static_deps,
                    }

            # 3) Linked Plans / ADRs
            for d in self.store.get_docs_for_target(sp, limit=5, repo_id=ctx.repo_id):
                linked_docs[d["path"]] = {
                    "path": d["path"],
                    "title": d["title"],
                    "status": d["status"],
                    "superseded_by": d["superseded_by_path"],
                }

        static_list = sorted(static_deps.values(), key=lambda x: (x["hop"], x["path"]))
        temporal_list = sorted(temporal.values(), key=lambda x: x["decayed_score"], reverse=True)
        docs_list = list(linked_docs.values())

        # Enforce token budget across sections
        used = 40
        truncated = False
        s_out: list[dict[str, Any]] = []
        t_out: list[dict[str, Any]] = []
        d_out: list[dict[str, Any]] = []

        for item in temporal_list:
            c = estimate_tokens(json.dumps(item))
            if used + c > int(max_tokens * 0.5) and t_out:
                truncated = True
                break
            used += c
            t_out.append(item)

        for item in static_list:
            c = estimate_tokens(json.dumps(item))
            if used + c > int(max_tokens * 0.8) and s_out:
                truncated = True
                break
            used += c
            s_out.append(item)

        for item in docs_list:
            c = estimate_tokens(json.dumps(item))
            if used + c > max_tokens and d_out:
                truncated = True
                break
            used += c
            d_out.append(item)

        total = len(static_list) + len(temporal_list) + len(docs_list)
        status: Literal["ok", "empty"] = "ok" if total > 0 else "empty"
        return make_response(
            status,
            {
                "targets": seed_paths,
                "temporal_companions": t_out,
                "static_dependents": s_out,
                "linked_docs": d_out,
            },
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=total,
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Tool 7: search_history
    # ------------------------------------------------------------------

    def search_history(
        self,
        ctx: RequestContext | None = None,
        *,
        query: str,
        path_glob: str | None = None,
        only_fixes_or_reverts: bool = False,
        since: str | None = None,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Dedicated FTS5 search over commits, Lore trailers, and ADRs/Plans."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if not query or not query.strip():
            return make_response(
                "error",
                None,
                error_code="EMPTY_QUERY",
                hint="Provide a non-empty history search query.",
            )
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)
        since_ts = _parse_since_ts(since)

        raw_hits = self.store.search_fts_history(query, limit=60, repo_id=ctx.repo_id)
        results: list[dict[str, Any]] = []

        for h in raw_hits:
            paths = str(h.get("paths", "")).split()
            if path_glob and not any(fnmatch.fnmatch(p, path_glob) for p in paths):
                continue

            if h["source_kind"] == "commit":
                c = self.store.get_commit_by_sha(str(h["source_id"]), ctx.repo_id)
                if not c:
                    continue
                if only_fixes_or_reverts and not (c["is_fix"] or c["is_revert"]):
                    continue
                if since_ts and int(c["ts"]) < since_ts:
                    continue
                trailers = json.loads(c["trailers_json"] or "{}")
                entry: dict[str, Any] = {
                    "kind": "commit",
                    "sha": str(c["sha"])[:8],
                    "date": _fmt_date(int(c["ts"])),
                    "subject": c["subject"],
                    "snippet": h["snippet"],
                    "files": paths[:6],
                }
                if c["is_fix"]:
                    entry["is_fix"] = True
                if c["is_revert"]:
                    entry["is_revert"] = True
                if trailers:
                    entry["lore_trailers"] = trailers
                results.append(entry)
            else:
                if only_fixes_or_reverts:
                    continue
                d = self.store.get_doc_by_path(str(h["source_id"]), ctx.repo_id)
                if d and since_ts and int(d["updated_ts"]) < since_ts:
                    continue
                entry = {
                    "kind": "doc",
                    "path": h["source_id"],
                    "title": h["title"],
                    "status": d["status"] if d else "ACTIVE",
                    "snippet": h["snippet"],
                }
                if d and d["superseded_by_path"]:
                    entry["superseded_by"] = d["superseded_by_path"]
                results.append(entry)

        if not results:
            return make_response(
                "empty",
                {"matches": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No matching commits or ADRs found for the given filters.",
            )

        out: list[dict[str, Any]] = []
        used = 24
        truncated = False
        for item in results:
            tok_cost = estimate_tokens(json.dumps(item))
            if used + tok_cost > max_tokens and out:
                truncated = True
                break
            used += tok_cost
            out.append(item)

        return make_response(
            "ok",
            {"matches": out},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(results),
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Tool 8: record_decision
    # ------------------------------------------------------------------

    def record_decision(
        self,
        ctx: RequestContext | None = None,
        *,
        title: str,
        rationale: str,
        affected_targets: Sequence[str],
        rejected_alternatives: Sequence[str] | None = None,
        supersedes_path: str | None = None,
        write_adr_file: bool = False,
    ) -> dict[str, Any]:
        """Persist a bi-temporal architectural decision & emit a Lore trailer block."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if self.read_only or ctx.read_only:
            return make_response(
                "error",
                None,
                error_code="READ_ONLY",
                hint="record_decision is disabled in read-only mode.",
            )
        if not title.strip() or not rationale.strip():
            return make_response(
                "error",
                None,
                error_code="INVALID_INPUT",
                hint="title and rationale are required.",
            )

        now_ts = int(time.time())
        date_str = _fmt_date(now_ts)
        slug = _slugify(title)
        rel_path = f".lore/decisions/{date_str}-{slug}.md"
        head_sha = get_head_sha(self.repo_root)

        rejected = [r.strip() for r in (rejected_alternatives or []) if r.strip()]
        targets = [t.strip() for t in affected_targets if t.strip()]

        md_lines = [
            f"# {title.strip()}",
            "",
            "**Status:** ACTIVE",
            f"**Date:** {date_str}",
            f"**Author:** {ctx.actor}",
        ]
        if supersedes_path:
            md_lines.append(f"**Supersedes:** `{supersedes_path}`")
        md_lines.extend(["", "## Rationale", rationale.strip(), ""])
        if rejected:
            md_lines.append("## Rejected Alternatives")
            md_lines.extend(f"- {r}" for r in rejected)
            md_lines.append("")
        if targets:
            md_lines.append("## Affected Targets")
            md_lines.extend(f"- `{t}`" for t in targets)
            md_lines.append("")
        body_md = "\n".join(md_lines)

        if write_adr_file:
            full = self.repo_root / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(body_md, encoding="utf-8")

        doc = DocRecord(
            path=rel_path,
            doc_type="decision",
            title=title.strip(),
            status="ACTIVE",
            valid_from_sha=head_sha,
            summary=rationale.strip()[:280],
            body=body_md,
            updated_ts=now_ts,
        )
        links = [
            DocLinkRecord(
                doc_path=rel_path,
                target_type="file",
                target_ref=t,
                relation="SPECIFIES",
            )
            for t in targets
        ]
        if supersedes_path:
            links.append(
                DocLinkRecord(
                    doc_path=rel_path,
                    target_type="doc",
                    target_ref=supersedes_path,
                    relation="SUPERSEDES",
                )
            )

        self.store.upsert_docs([doc], links, ctx.repo_id)
        if supersedes_path:
            self.store.mark_doc_superseded(supersedes_path, rel_path, ctx.repo_id)

        # Build ready-to-paste Lore git commit trailers
        trailer_lines = [f"Directive: {title.strip()} — {rationale.strip().splitlines()[0][:160]}"]
        for r in rejected:
            trailer_lines.append(f"Rejected: {r}")
        if supersedes_path:
            trailer_lines.append(f"Supersedes: {supersedes_path}")

        return make_response(
            "ok",
            {
                "decision_path": rel_path,
                "wrote_file": write_adr_file,
                "superseded": supersedes_path,
                "lore_trailers": "\n".join(trailer_lines),
            },
            total_matches=1,
        )

    # ------------------------------------------------------------------
    # Tool 9: audit_stale_docs (Lore-inspired doc/ADR drift detector)
    # ------------------------------------------------------------------

    def audit_stale_docs(
        self,
        ctx: RequestContext | None = None,
        *,
        min_churn: int = 3,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Flag ACTIVE Plans/ADRs whose referenced code was deleted or heavily refactored."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, deleted = self._dirty_overlay(parse_files=False)

        live_files = self.store.get_live_file_set(ctx.repo_id) - deleted
        live_basenames: dict[str, list[str]] = {}
        for lf in live_files:
            live_basenames.setdefault(Path(lf).name, []).append(lf)

        active_docs = self.store.get_active_docs_with_links(ctx.repo_id)

        # Pass 1: resolve all referenced paths so we fetch commit timestamps in ONE bulk SQL query
        resolved_docs: list[tuple[dict[str, Any], int, list[str], list[str]]] = []
        paths_to_check: list[str] = []
        for d in active_docs:
            refs = d["file_refs"]
            if not refs:
                continue
            doc_ts = int(d["doc_last_commit_ts"] or d["updated_ts"] or 0)
            missing_refs: list[str] = []
            resolved_refs: list[str] = []
            for ref in refs:
                resolved: str | None = None
                if ref in live_files:
                    resolved = ref
                elif "/" not in ref and ref in live_basenames:
                    resolved = live_basenames[ref][0]
                elif "/" in ref:
                    matches = [lf for lf in live_files if lf.endswith("/" + ref)]
                    if matches:
                        resolved = matches[0]
                    else:
                        missing_refs.append(ref)
                        continue
                else:
                    missing_refs.append(ref)
                    continue
                if resolved:
                    resolved_refs.append(resolved)
                    if doc_ts > 0:
                        paths_to_check.append(resolved)
            resolved_docs.append((d, doc_ts, missing_refs, resolved_refs))

        commit_ts_map = self.store.get_commit_timestamps_for_paths(paths_to_check, ctx.repo_id)
        flagged: list[dict[str, Any]] = []

        for d, doc_ts, missing_refs, resolved_refs in resolved_docs:
            churned_refs: list[dict[str, Any]] = []
            if doc_ts > 0:
                for resolved in resolved_refs:
                    ts_list = commit_ts_map.get(resolved)
                    if ts_list:
                        post_commits = len(ts_list) - bisect_right(ts_list, doc_ts)
                        if post_commits >= min_churn:
                            churned_refs.append({"path": resolved, "commits_since_doc": post_commits})

            if not missing_refs and not churned_refs:
                continue

            total_post_churn = sum(c["commits_since_doc"] for c in churned_refs)
            severity = "HIGH" if missing_refs or total_post_churn >= 10 else "MEDIUM"

            flagged.append(
                {
                    "path": d["path"],
                    "doc_type": d["doc_type"],
                    "title": d["title"],
                    "doc_last_commit": _fmt_date(doc_ts),
                    "severity": severity,
                    "missing_refs": missing_refs[:8],
                    "churned_refs": sorted(churned_refs, key=lambda x: x["commits_since_doc"], reverse=True)[
                        :6
                    ],
                    "_rank": (0 if severity == "HIGH" else 1, -len(missing_refs), -total_post_churn),
                }
            )

        flagged.sort(key=lambda x: x["_rank"])
        if not flagged:
            return make_response(
                "empty",
                {"stale_docs": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No stale ACTIVE docs/plans detected.",
            )

        out: list[dict[str, Any]] = []
        used = 30
        truncated = False
        for item in flagged:
            clean = {k: v for k, v in item.items() if k != "_rank"}
            cost = estimate_tokens(json.dumps(clean))
            if used + cost > max_tokens and out:
                truncated = True
                break
            used += cost
            out.append(clean)

        return make_response(
            "ok",
            {"stale_docs": out},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(flagged),
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Lifecycle Feature A: draft_lore (Pre-commit Lore trailer drafter)
    # ------------------------------------------------------------------

    def draft_lore(
        self,
        ctx: RequestContext | None = None,
        *,
        staged: bool = True,
        commit_sha: str | None = None,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """Inspect staged/working-tree/commit diff and emit a Lore trailer draft + LLM context packet."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        changed_paths, sym_changes, diff_stat = extract_diff_summary(
            self.repo_root, staged=staged, commit_sha=commit_sha
        )
        if not changed_paths:
            mode_desc = (
                f"commit {commit_sha}" if commit_sha else ("staged diff" if staged else "working-tree diff")
            )
            return make_response(
                "empty",
                {"changed_files": [], "lore_template": ""},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint=f"No changes found in {mode_desc}. Stage changes or pass --working-tree / --commit <sha>.",
            )

        changed_set = set(changed_paths)
        linked_plans: list[str] = []
        prior_directives: list[str] = []
        missed_companions: list[dict[str, Any]] = []
        seen_plans: set[str] = set()
        seen_dirs: set[str] = set()
        seen_comp: set[str] = set()

        for p in changed_paths[:20]:
            # Surface linked active plans/ADRs
            for d in self.store.get_docs_for_target(p, limit=4, repo_id=ctx.repo_id):
                if d["status"] == "ACTIVE" and d["path"] not in seen_plans:
                    seen_plans.add(d["path"])
                    linked_plans.append(f"{d['path']} ({d['title'][:80]})")
            # Surface prior Lore directives on touched files so new commits don't violate invariants
            for c in self.store.get_commits_for_path(p, limit=5, repo_id=ctx.repo_id):
                tr = json.loads(c["trailers_json"] or "{}")
                for d_val in tr.get("Directive", []):
                    if d_val not in seen_dirs:
                        seen_dirs.add(d_val)
                        prior_directives.append(f"[{str(c['sha'])[:8]}] {d_val}")
            # Flag strongly co-changed companions that were NOT included in this diff
            for cc in self.store.get_co_changes(p, limit=6, repo_id=ctx.repo_id, only_live=True):
                comp = str(cc["companion_path"])
                if comp not in changed_set and comp not in seen_comp and float(cc["decayed_score"]) >= 0.8:
                    seen_comp.add(comp)
                    missed_companions.append(
                        {
                            "path": comp,
                            "coupled_with": p,
                            "co_count": cc["co_count"],
                            "decayed_score": round(float(cc["decayed_score"]), 2),
                        }
                    )

        added_syms = [s.symbol_name for s in sym_changes if s.op == "ADDED"][:10]
        deleted_syms = [s.symbol_name for s in sym_changes if s.op == "DELETED"][:10]
        modified_syms = [s.symbol_name for s in sym_changes if s.op == "MODIFIED"][:10]

        # Build ready-to-edit Lore trailer skeleton
        plan_hint = "Plan XX"
        for lp in linked_plans:
            pm = re.search(r"plan(\d+)", lp, re.IGNORECASE)
            if pm:
                plan_hint = f"Plan {pm.group(1)}"
                break

        sym_summary_bits: list[str] = []
        if added_syms:
            sym_summary_bits.append(f"added {', '.join(added_syms[:4])}")
        if deleted_syms:
            sym_summary_bits.append(f"removed {', '.join(deleted_syms[:4])}")
        if modified_syms and not sym_summary_bits:
            sym_summary_bits.append(f"updated {', '.join(modified_syms[:4])}")
        sym_hint = "; ".join(sym_summary_bits) or f"updated {len(changed_paths)} file(s)"

        lore_template = "\n".join(
            [
                f"Plan: {plan_hint}",
                f"Directive: <state durable invariant for {sym_hint}>",
                "Rejected: <alternative approach considered and why it was rejected>",
                "Verified-By: <test command or live verification>",
            ]
        )

        payload = {
            "source": commit_sha or ("staged" if staged else "working_tree"),
            "changed_files": changed_paths[:30],
            "diff_stat": diff_stat[:800],
            "symbols_added": added_syms,
            "symbols_deleted": deleted_syms,
            "symbols_modified": modified_syms,
            "linked_active_plans": linked_plans[:6],
            "prior_directives_to_respect": prior_directives[:6],
            "untouched_co_change_companions": missed_companions[:8],
            "lore_template": lore_template,
        }
        est = estimate_tokens(json.dumps(payload))
        return make_response(
            "ok",
            payload,
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=est > max_tokens,
            total_matches=len(changed_paths),
            budget_tokens=max_tokens,
            estimated_tokens=est,
        )

    # ------------------------------------------------------------------
    # Lifecycle Feature B: build_timeline (Chronological narrative feed)
    # ------------------------------------------------------------------

    def build_timeline(
        self,
        ctx: RequestContext | None = None,
        *,
        target: str | None = None,
        since: str | None = None,
        max_commits: int = 25,
        max_tokens: int = 1800,
    ) -> dict[str, Any]:
        """Chronological SHA-anchored narrative feed for onboarding, milestones, or LLM synthesis."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        self._ensure_synced(ctx)
        freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)
        since_ts = _parse_since_ts(since)

        raw = self.store.get_timeline_commits(
            path_prefix=target,
            since_ts=since_ts,
            limit=max(1, min(100, int(max_commits))),
            repo_id=ctx.repo_id,
        )
        if not raw:
            return make_response(
                "empty",
                {"target": target or "*", "since": since, "events": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No commits found for the given target/time window.",
            )

        events: list[dict[str, Any]] = []
        used = 40
        truncated = False
        for c in raw:
            trailers = json.loads(c["trailers_json"] or "{}")
            badges: list[str] = []
            if c["is_merge"]:
                badges.append("MERGE")
            if c["is_revert"]:
                badges.append("REVERT")
            if c["is_fix"]:
                badges.append("FIX")
            if trailers:
                badges.append("LORE")

            ev: dict[str, Any] = {
                "sha": str(c["sha"])[:8],
                "date": _fmt_date(int(c["ts"])),
                "author": c["author"],
                "subject": c["subject"],
                "files_changed": int(c["files_changed"]),
                "top_files": [f["path"] for f in c["files"][:5]],
                "badges": badges,
            }
            if c["pr_num"]:
                ev["pr"] = c["pr_num"]
            if trailers:
                ev["lore_trailers"] = trailers
            if c["renames"]:
                ev["renames"] = [f"{r['old_path']} -> {r['new_path']}" for r in c["renames"][:4]]
            if c["symbol_changes"]:
                ev["symbol_changes"] = [f"{s['op']}:{s['symbol_name']}" for s in c["symbol_changes"][:6]]

            cost = estimate_tokens(json.dumps(ev))
            if used + cost > max_tokens and events:
                truncated = True
                break
            used += cost
            events.append(ev)

        return make_response(
            "ok",
            {
                "target": target or "*",
                "since": since,
                "date_range": f"{events[0]['date']} .. {events[-1]['date']}" if events else "",
                "events": events,
            },
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=len(raw),
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Lifecycle Feature C: import_prs (Offline PR review snapshot import)
    # ------------------------------------------------------------------

    def import_prs(
        self,
        ctx: RequestContext | None = None,
        *,
        json_path: str | Path,
    ) -> dict[str, Any]:
        """Import offline GitHub PR metadata/reviews JSON (e.g., `gh pr list --json ...`) into SQLite."""
        ctx = ctx or RequestContext(read_only=self.read_only)
        if self.read_only or ctx.read_only:
            return make_response(
                "error",
                None,
                error_code="READ_ONLY",
                hint="import_prs requires write access to the SQLite index.",
            )

        p = Path(json_path).expanduser().resolve()
        if not p.is_file():
            return make_response(
                "error", None, error_code="FILE_NOT_FOUND", hint=f"PR JSON file not found: {p}"
            )
        try:
            raw_items = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            return make_response(
                "error", None, error_code="INVALID_JSON", hint=f"Could not parse JSON: {exc}"
            )
        if isinstance(raw_items, dict):
            raw_items = [raw_items]
        if not isinstance(raw_items, list):
            return make_response(
                "error", None, error_code="INVALID_SCHEMA", hint="Expected JSON list or object of PRs."
            )

        docs: list[DocRecord] = []
        links: list[DocLinkRecord] = []
        for item in raw_items:
            if not isinstance(item, dict) or "number" not in item:
                continue
            num = int(item["number"])
            title = str(item.get("title") or f"PR #{num}").strip()
            body = str(item.get("body") or "").strip()
            state = str(item.get("state") or "MERGED").upper()
            status = "ACTIVE" if state in ("MERGED", "OPEN") else "SUPERSEDED"

            review_chunks: list[str] = []
            for key in ("reviews", "comments"):
                for r in item.get(key) or []:
                    if isinstance(r, dict) and r.get("body"):
                        author = (r.get("author") or {}).get("login") or r.get("user") or "reviewer"
                        review_chunks.append(f"[{author}] {str(r['body']).strip()[:400]}")

            full_body = "\n\n".join(x for x in [body, *review_chunks] if x)
            doc_path = f"pr/#{num}"
            updated_ts = _parse_since_ts(str(item.get("mergedAt") or item.get("updatedAt") or "")) or int(
                time.time()
            )

            docs.append(
                DocRecord(
                    path=doc_path,
                    doc_type="pr_review",
                    title=f"PR #{num}: {title}"[:180],
                    status=status,
                    summary=(body.splitlines()[0] if body else title)[:260],
                    body=full_body[:30_000],
                    updated_ts=updated_ts,
                )
            )
            for f in item.get("files") or []:
                fpath = f.get("path") if isinstance(f, dict) else str(f)
                if fpath:
                    links.append(
                        DocLinkRecord(
                            doc_path=doc_path,
                            target_type="file",
                            target_ref=str(fpath),
                            relation="REFERENCES",
                        )
                    )

        if not docs:
            return make_response(
                "empty", {"imported": 0}, hint="No valid PR objects with 'number' field found in JSON."
            )

        self.store.upsert_docs(docs, links, ctx.repo_id)
        return make_response(
            "ok",
            {"imported": len(docs), "file_links": len(links), "source": str(p)},
            total_matches=len(docs),
        )
