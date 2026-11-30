"""Structural code query tools: repo_map, locate, read_symbol, and trace_graph."""

from __future__ import annotations

import json
import re
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..models import RequestContext, estimate_tokens, make_response
from ..pagerank import compute_file_pagerank
from ..parser import ParsedFile, render_skeleton
from ..store import SQLiteStore
from .common import normalize_graph_seeds, pack_within_budget
from .sync_mixin import EdgeTuple


class _CodeQueryMixin:
    """Progressive-disclosure structural queries over code, symbols, and call graphs."""

    repo_root: Path
    read_only: bool
    store: SQLiteStore

    if TYPE_CHECKING:

        def _ensure_synced(self, ctx: RequestContext) -> None: ...
        def _dirty_overlay(
            self, *, parse_files: bool = True
        ) -> tuple[Literal["clean", "dirty_overlay"], list[str], dict[str, ParsedFile], set[str]]: ...
        def _parse_single_dirty(self, rel: str) -> ParsedFile | None: ...
        def _get_edge_tuples(self, repo_id: str) -> list[EdgeTuple]: ...
        def _get_edge_index(
            self, repo_id: str
        ) -> tuple[dict[str, list[EdgeTuple]], dict[str, list[EdgeTuple]]]: ...

    # ------------------------------------------------------------------
    # Tool 1: repo_map
    # ------------------------------------------------------------------

    def _seed_focus_paths(
        self, files: list[dict[str, Any]], focus_paths: Sequence[str], seed_weights: dict[str, float]
    ) -> None:
        for fp in focus_paths:
            prefix = fp.rstrip("/") + "/"
            for f in files:
                path = str(f["path"])
                if path == fp or path.startswith(prefix) or fp in path:
                    seed_weights[path] = seed_weights.get(path, 0.0) + 5.0

    def _compute_map_seeds(
        self,
        files: list[dict[str, Any]],
        focus_paths: Sequence[str] | None,
        query: str | None,
        repo_id: str,
    ) -> dict[str, float]:
        seed_weights: dict[str, float] = {}
        if focus_paths:
            self._seed_focus_paths(files, focus_paths, seed_weights)
        if query:
            for hit in self.store.search_fts_code(query, limit=25, repo_id=repo_id):
                p = str(hit["file_path"])
                seed_weights[p] = seed_weights.get(p, 0.0) + 3.0
            for hit in self.store.search_fts_history(query, limit=15, repo_id=repo_id):
                for p in str(hit.get("paths", "")).split():
                    seed_weights[p] = seed_weights.get(p, 0.0) + 1.5
        return seed_weights

    def _symbols_for_map(self, path: str, dirty_set: set[str], repo_id: str) -> list[dict[str, Any]]:
        parsed_dirty = self._parse_single_dirty(path) if path in dirty_set else None
        if parsed_dirty is not None:
            return [
                {"name": s.name, "kind": s.kind, "signature": s.signature, "start_line": s.start_line}
                for s in parsed_dirty.symbols
                if s.kind != "module"
            ]
        return [s for s in self.store.get_symbols_for_file(path, repo_id) if s["kind"] != "module"]

    def repo_map(
        self,
        ctx: RequestContext | None = None,
        *,
        focus_paths: Sequence[str] | None = None,
        query: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Personalized PageRank skeleton map budgeted to max_tokens."""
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

        seed_weights = self._compute_map_seeds(files, focus_paths, query, ctx.repo_id)
        if seed_weights:
            pr_scores = compute_file_pagerank(
                files, self._get_edge_tuples(ctx.repo_id), seed_weights=seed_weights, iterations=12
            )
            ranked = sorted(files, key=lambda f: pr_scores.get(f["path"], 0.0), reverse=True)
        else:
            pr_scores = {f["path"]: float(f["pagerank"]) for f in files}
            ranked = files

        selected_files: list[dict[str, Any]] = []
        md_lines: list[str] = ["# Repository Map (Personalized PageRank)"]
        used_tokens = estimate_tokens(md_lines[0])
        truncated = False

        for f in ranked:
            path = str(f["path"])
            top_syms = self._symbols_for_map(path, dirty_set, ctx.repo_id)[:6]
            block_lines = [f"- **{path}** (`{f['lang']}`, {f['loc']} LOC, pr={pr_scores.get(path, 0.0):.4f})"]
            block_lines.extend(f"  - L{s['start_line']}: `{str(s['signature'])[:95]}`" for s in top_syms)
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

    def _dirty_code_matches(
        self, overlay: dict[str, ParsedFile], q_tokens: list[str]
    ) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = []
        for rel, parsed in overlay.items():
            for s in parsed.symbols:
                hay = f"{s.fqname} {s.file_path} {s.signature} {s.doc_summary}".lower()
                if any(tok in hay for tok in q_tokens):
                    matches.append(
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
        return matches

    def _collect_code_candidates(
        self,
        query: str,
        q_tokens: list[str],
        overlay: dict[str, ParsedFile],
        deleted: set[str],
        repo_id: str,
    ) -> list[dict[str, Any]]:
        raw_code = self.store.search_fts_code(query, limit=40, repo_id=repo_id)
        filtered = [r for r in raw_code if r["file_path"] not in deleted and r["file_path"] not in overlay]
        filtered.extend(self._dirty_code_matches(overlay, q_tokens))

        by_pr = sorted(filtered, key=lambda r: float(r.get("pagerank", 0.0)), reverse=True)
        pr_rank = {str(r["fqname"]): i + 1 for i, r in enumerate(by_pr)}
        churn = self.store.get_file_churn_stats(list({str(r["file_path"]) for r in filtered}), repo_id)

        out: list[dict[str, Any]] = []
        per_file_count: dict[str, int] = {}
        q_low = query.lower()
        for i, r in enumerate(filtered):
            fp = str(r["file_path"])
            if per_file_count.get(fp, 0) >= (1 if r["kind"] == "section" else 2):
                continue
            per_file_count[fp] = per_file_count.get(fp, 0) + 1
            rrf = (1.0 / (60.0 + i + 1)) + 0.5 * (1.0 / (60.0 + pr_rank.get(str(r["fqname"]), 50)))
            if r["kind"] == "section":
                rrf *= 0.65
            if q_low in str(r["name"]).lower():
                rrf += 0.015
            st = churn.get(fp, {"commits": 0, "fixes": 0, "reverts": 0})
            out.append(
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
        return out

    def _enrich_doc_candidate(self, item: dict[str, Any], doc_path: str, repo_id: str) -> None:
        doc = self.store.get_doc_by_path(doc_path, repo_id)
        if not doc:
            return
        item["doc_status"] = doc["status"]
        if doc["superseded_by_path"]:
            item["superseded_by"] = doc["superseded_by_path"]
        if doc["status"] == "SUPERSEDED":
            item["score"] *= 0.65

    def _collect_history_candidates(self, query: str, scope: str, repo_id: str) -> list[dict[str, Any]]:
        sk = "commit" if scope == "history" else ("doc" if scope == "docs" else None)
        out: list[dict[str, Any]] = []
        for i, h in enumerate(
            self.store.search_fts_history(query, source_kind=sk, limit=30, repo_id=repo_id)
        ):
            item: dict[str, Any] = {
                "score": 0.9 / (60.0 + i + 1),
                "kind": h["source_kind"],
                "id": h["source_id"][:12] if h["source_kind"] == "commit" else h["source_id"],
                "title": str(h["title"])[:110],
                "snippet": str(h["snippet"])[:140],
            }
            if h["source_kind"] == "doc":
                self._enrich_doc_candidate(item, str(h["source_id"]), repo_id)
            out.append(item)
        return out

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
                "error", None, error_code="EMPTY_QUERY", hint="Provide a non-empty search query."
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
        if scope in ("all", "code"):
            candidates.extend(self._collect_code_candidates(query, q_tokens, overlay, deleted, ctx.repo_id))
        if scope in ("all", "history", "docs"):
            candidates.extend(self._collect_history_candidates(query, scope, ctx.repo_id))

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

    def _match_symbol_in_file(
        self, rel_path: str, sym_ref: str, repo_id: str
    ) -> tuple[str, int, int, str] | None:
        parsed = self._parse_single_dirty(rel_path)
        candidates: list[dict[str, Any]]
        if parsed is not None:
            candidates = [
                {
                    "file_path": rel_path,
                    "fqname": s.fqname,
                    "name": s.name,
                    "start_line": s.start_line,
                    "end_line": s.end_line,
                }
                for s in parsed.symbols
            ]
        else:
            candidates = self.store.get_symbols_for_file(rel_path, repo_id)
        suffix = f".{sym_ref}"
        for sym in candidates:
            fq = str(sym["fqname"])
            if fq == sym_ref or str(sym["name"]) == sym_ref or fq.endswith(suffix):
                return str(sym["file_path"]), int(sym["start_line"]), int(sym["end_line"]), fq
        return None

    def _resolve_file_symbol_target(self, raw: str, repo_id: str) -> tuple[str, int, int, str] | None:
        m = re.match(r"^(.+?)::?([A-Za-z_][A-Za-z0-9_.]*)$", raw)
        if not m:
            return None
        rel_path = m.group(1).replace("\\", "/").lstrip("./")
        sym_ref = m.group(2)
        if not rel_path or not (self.repo_root / rel_path).is_file():
            return None
        return self._match_symbol_in_file(rel_path, sym_ref, repo_id)

    def _resolve_read_target(self, raw: str, repo_id: str) -> tuple[str, int, int, str] | None:
        m = re.match(r"^(.+?):(\d+)(?:-(\d+))?$", raw)
        if m and (self.repo_root / m.group(1)).is_file():
            p = m.group(1)
            s = int(m.group(2))
            e = int(m.group(3)) if m.group(3) else s + 25
            return p, s, e, f"{p}:{s}-{e}"
        if (self.repo_root / raw).is_file():
            lines = (self.repo_root / raw).read_text(encoding="utf-8", errors="ignore").splitlines()
            return raw, 1, max(1, len(lines)), raw
        file_sym = self._resolve_file_symbol_target(raw, repo_id)
        if file_sym is not None:
            return file_sym
        syms = self.store.get_symbol_by_ref(raw, repo_id)
        if syms:
            top = syms[0]
            return str(top["file_path"]), int(top["start_line"]), int(top["end_line"]), str(top["fqname"])
        return None

    def _render_target_slice(
        self, rel_path: str, content: str, start_line: int, end_line: int, mode: str, context_lines: int
    ) -> str:
        lines = content.splitlines()
        if mode == "skeleton" and start_line == 1 and end_line >= len(lines):
            return render_skeleton(rel_path, content)
        s_idx = max(0, start_line - 1 - max(0, context_lines))
        e_idx = min(len(lines), end_line + max(0, context_lines))
        sliced = lines[s_idx:e_idx]
        if mode == "skeleton" and len(sliced) > 12:
            return (
                "\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(sliced[:10]))
                + f"\n... ({len(sliced) - 10} lines omitted in skeleton mode)"
            )
        return "\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(sliced))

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
                "error", None, error_code="INVALID_MODE", hint="mode must be 'skeleton' or 'body'."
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
            body = self._render_target_slice(
                rel_path,
                full.read_text(encoding="utf-8", errors="ignore"),
                start_line,
                end_line,
                mode,
                context_lines,
            )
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
        miss_hint: str | None = None
        if status == "empty":
            missed = ", ".join(str(x["target"]) for x in items[:4])
            miss_hint = (
                f"Target(s) not found: {missed}. "
                "Use path, path:start-end, path:symbol, path::Class.method, fqname, or symbol ID "
                "(or run locate first)."
            )
        return make_response(
            status,
            {"items": items},
            freshness=freshness,
            dirty_paths=dirty_paths,
            truncated=truncated,
            total_matches=found_count,
            budget_tokens=max_tokens,
            estimated_tokens=used_tokens,
            hint=miss_hint,
        )

    # ------------------------------------------------------------------
    # Tool 4: trace_graph
    # ------------------------------------------------------------------

    def _expand_graph_node(
        self,
        node: str,
        direction: str,
        out_by_key: dict[str, list[EdgeTuple]],
        in_by_key: dict[str, list[EdgeTuple]],
    ) -> list[tuple[str, EdgeTuple]]:
        rows: list[tuple[str, EdgeTuple]] = []
        if direction in ("callees", "both"):
            rows.extend(("callee", e) for e in out_by_key.get(node, ()))
        if direction in ("callers", "both"):
            rows.extend(("caller", e) for e in in_by_key.get(node, ()))
        if direction == "tests":
            rows.extend(
                ("test", e)
                for e in in_by_key.get(node, ())
                if e[3] in ("TESTS", "IMPORTS") and "test" in e[0].lower()
            )
        return rows

    def _record_bfs_step(
        self,
        rows: list[tuple[str, EdgeTuple]],
        depth_hop: int,
        seen_edge: set[tuple[str, str, str, str]],
        visited: set[str],
        queue: deque[tuple[str, int]],
        collected: list[dict[str, Any]],
    ) -> None:
        for rel_dir, (src_file, src_fq, dst_fq, kind, conf) in rows:
            sig = (rel_dir, src_fq, dst_fq, kind)
            if sig in seen_edge:
                continue
            seen_edge.add(sig)
            collected.append(
                {
                    "hop": depth_hop,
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
                queue.append((nxt, depth_hop))

    def _bfs_graph_edges(
        self, seeds: list[str], direction: str, depth: int, repo_id: str
    ) -> list[dict[str, Any]]:
        out_by_key, in_by_key = self._get_edge_index(repo_id)
        visited: set[str] = set(seeds)
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        collected: list[dict[str, Any]] = []
        seen_edge: set[tuple[str, str, str, str]] = set()

        while queue:
            node, d = queue.popleft()
            if d >= depth:
                continue
            rows = self._expand_graph_node(node, direction, out_by_key, in_by_key)
            self._record_bfs_step(rows, d + 1, seen_edge, visited, queue, collected)

        collected.sort(key=lambda r: (r["hop"], 0 if r["confidence"] == "EXTRACTED" else 1, r["src"]))
        return collected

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
        if _skip_overlay:
            freshness: Literal["clean", "dirty_overlay"] = "clean"
            dirty_paths: list[str] = []
        else:
            freshness, dirty_paths, _overlay, _deleted = self._dirty_overlay(parse_files=False)

        collected = self._bfs_graph_edges(normalize_graph_seeds(target), direction, depth, ctx.repo_id)
        if not collected:
            return make_response(
                "empty",
                {"target": target, "edges": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No static edges found for this target. Try `co_change_impact` for temporal/runtime coupling.",
            )

        edges_out, used_tokens, truncated = pack_within_budget(
            collected, used_tokens=30, max_tokens=max_tokens
        )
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
