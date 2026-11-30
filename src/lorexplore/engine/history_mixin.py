"""Git-archaeology & temporal query tools: explain_why, co_change_impact, search_history, build_timeline."""

from __future__ import annotations

import fnmatch
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..models import RequestContext, make_response
from ..parser import ParsedFile
from ..store import SQLiteStore
from .common import commit_badges, fmt_date, pack_within_budget, parse_since_ts


def _format_why_commit(c: dict[str, Any]) -> dict[str, Any]:
    trailers = json.loads(c["trailers_json"] or "{}")
    entry: dict[str, Any] = {
        "sha": str(c["sha"])[:8],
        "date": fmt_date(int(c["ts"])),
        "author": c["author"],
        "subject": c["subject"],
        "diff": f"+{c['added']}/-{c['deleted']}",
        "badges": commit_badges(c, trailers),
    }
    if c["pr_num"]:
        entry["pr"] = c["pr_num"]
    if trailers:
        entry["lore_trailers"] = trailers
    elif c["body"]:
        first_para = c["body"].strip().split("\n\n")[0].replace("\n", " ")[:220]
        if first_para and first_para != c["subject"]:
            entry["note"] = first_para
    return entry


def _format_why_doc(d: dict[str, Any]) -> dict[str, Any]:
    d_entry: dict[str, Any] = {
        "path": d["path"],
        "type": d["doc_type"],
        "title": d["title"],
        "status": d["status"],
        "summary": str(d["summary"])[:180],
    }
    if d["superseded_by_path"]:
        d_entry["superseded_by"] = d["superseded_by_path"]
    return d_entry


def _format_why_companion(cc: dict[str, Any]) -> dict[str, Any]:
    cc_entry: dict[str, Any] = {
        "path": cc["companion_path"],
        "co_count": cc["co_count"],
        "decayed_score": round(float(cc["decayed_score"]), 3),
        "last_co_change": fmt_date(int(cc["last_ts"])),
    }
    if cc.get("deleted"):
        cc_entry["deleted"] = True
    return cc_entry


def _format_timeline_event(c: dict[str, Any]) -> dict[str, Any]:
    trailers = json.loads(c["trailers_json"] or "{}")
    ev: dict[str, Any] = {
        "sha": str(c["sha"])[:8],
        "date": fmt_date(int(c["ts"])),
        "author": c["author"],
        "subject": c["subject"],
        "files_changed": int(c["files_changed"]),
        "top_files": [f["path"] for f in c["files"][:5]],
        "badges": commit_badges(c, trailers, merge_first=True),
    }
    if c["pr_num"]:
        ev["pr"] = c["pr_num"]
    if trailers:
        ev["lore_trailers"] = trailers
    if c["renames"]:
        ev["renames"] = [f"{r['old_path']} -> {r['new_path']}" for r in c["renames"][:4]]
    if c["symbol_changes"]:
        ev["symbol_changes"] = [f"{s['op']}:{s['symbol_name']}" for s in c["symbol_changes"][:6]]
    return ev


class _HistoryQueryMixin:
    """Git narrative, temporal blast-radius, history FTS5, and timeline queries."""

    repo_root: Path
    read_only: bool
    store: SQLiteStore

    if TYPE_CHECKING:

        def _ensure_synced(self, ctx: RequestContext) -> None: ...
        def _dirty_overlay(
            self, *, parse_files: bool = True
        ) -> tuple[Literal["clean", "dirty_overlay"], list[str], dict[str, ParsedFile], set[str]]: ...
        def trace_graph(
            self,
            ctx: RequestContext | None = None,
            *,
            target: str,
            direction: str = "both",
            depth: int = 2,
            max_tokens: int = 1200,
            _skip_overlay: bool = False,
        ) -> dict[str, Any]: ...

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

        commits_out, used, tr1 = pack_within_budget(
            (_format_why_commit(c) for c in raw_commits), used_tokens=40, max_tokens=int(max_tokens * 0.6)
        )
        docs_out, used, tr2 = pack_within_budget(
            (_format_why_doc(d) for d in docs), used_tokens=used, max_tokens=int(max_tokens * 0.85)
        )
        companions_out, used, tr3 = pack_within_budget(
            (_format_why_companion(cc) for cc in companions), used_tokens=used, max_tokens=max_tokens
        )
        sym_out = [
            {
                "sha": str(sc["sha"])[:8],
                "date": fmt_date(int(sc["ts"])),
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
            truncated=tr1 or tr2 or tr3,
            total_matches=len(raw_commits) + len(docs) + len(companions),
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Tool 6: co_change_impact
    # ------------------------------------------------------------------

    def _collect_impact_for_seed(
        self,
        ctx: RequestContext,
        sp: str,
        seed_set: set[str],
        depth: int,
        static_deps: dict[str, dict[str, Any]],
        temporal: dict[str, dict[str, Any]],
        linked_docs: dict[str, dict[str, Any]],
    ) -> None:
        tr = self.trace_graph(
            ctx, target=sp, direction="callers", depth=depth, max_tokens=600, _skip_overlay=True
        )
        for e in (tr.get("data") or {}).get("edges", []):
            src_f = str(e["src_file"])
            if src_f != sp and src_f not in static_deps:
                static_deps[src_f] = {
                    "path": src_f,
                    "hop": e["hop"],
                    "kind": e["kind"],
                    "confidence": e["confidence"],
                    "via": e["src"],
                }

        for cc in self.store.get_co_changes(
            sp, limit=12, repo_id=ctx.repo_id, only_live=True, follow_renames=True
        ):
            comp = str(cc["companion_path"])
            if comp in seed_set:
                continue
            score = float(cc["decayed_score"])
            prev = temporal.get(comp)
            if prev is None or score > prev["decayed_score"]:
                temporal[comp] = {
                    "path": comp,
                    "co_count": int(cc["co_count"]),
                    "decayed_score": round(score, 3),
                    "last_co_change": fmt_date(int(cc["last_ts"])),
                    "coupled_with": sp,
                    "implicit_only": comp not in static_deps,
                }

        for d in self.store.get_docs_for_target(sp, limit=5, repo_id=ctx.repo_id):
            linked_docs[d["path"]] = {
                "path": d["path"],
                "title": d["title"],
                "status": d["status"],
                "superseded_by": d["superseded_by_path"],
            }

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
        seed_set = set(seed_paths)
        for sp in seed_paths:
            self._collect_impact_for_seed(ctx, sp, seed_set, depth, static_deps, temporal, linked_docs)

        static_list = sorted(static_deps.values(), key=lambda x: (x["hop"], x["path"]))
        temporal_list = sorted(temporal.values(), key=lambda x: x["decayed_score"], reverse=True)
        docs_list = list(linked_docs.values())

        t_out, used, tr1 = pack_within_budget(temporal_list, used_tokens=40, max_tokens=int(max_tokens * 0.5))
        s_out, used, tr2 = pack_within_budget(static_list, used_tokens=used, max_tokens=int(max_tokens * 0.8))
        d_out, used, tr3 = pack_within_budget(docs_list, used_tokens=used, max_tokens=max_tokens)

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
            truncated=tr1 or tr2 or tr3,
            total_matches=total,
            budget_tokens=max_tokens,
            estimated_tokens=used,
        )

    # ------------------------------------------------------------------
    # Tool 7: search_history
    # ------------------------------------------------------------------

    def _hydrate_commit_hit(
        self,
        h: dict[str, Any],
        paths: list[str],
        *,
        only_fixes_or_reverts: bool,
        since_ts: int | None,
        repo_id: str,
    ) -> dict[str, Any] | None:
        c = self.store.get_commit_by_sha(str(h["source_id"]), repo_id)
        if not c or (only_fixes_or_reverts and not (c["is_fix"] or c["is_revert"])):
            return None
        if since_ts and int(c["ts"]) < since_ts:
            return None
        trailers = json.loads(c["trailers_json"] or "{}")
        entry: dict[str, Any] = {
            "kind": "commit",
            "sha": str(c["sha"])[:8],
            "date": fmt_date(int(c["ts"])),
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
        return entry

    def _hydrate_history_hit(
        self,
        h: dict[str, Any],
        *,
        path_glob: str | None,
        only_fixes_or_reverts: bool,
        since_ts: int | None,
        repo_id: str,
    ) -> dict[str, Any] | None:
        paths = str(h.get("paths", "")).split()
        if path_glob and not any(fnmatch.fnmatch(p, path_glob) for p in paths):
            return None
        if h["source_kind"] == "commit":
            return self._hydrate_commit_hit(
                h, paths, only_fixes_or_reverts=only_fixes_or_reverts, since_ts=since_ts, repo_id=repo_id
            )
        if only_fixes_or_reverts:
            return None
        d = self.store.get_doc_by_path(str(h["source_id"]), repo_id)
        if d and since_ts and int(d["updated_ts"]) < since_ts:
            return None
        entry: dict[str, Any] = {
            "kind": "doc",
            "path": h["source_id"],
            "title": h["title"],
            "status": d["status"] if d else "ACTIVE",
            "snippet": h["snippet"],
        }
        if d and d["superseded_by_path"]:
            entry["superseded_by"] = d["superseded_by_path"]
        return entry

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
        since_ts = parse_since_ts(since)

        raw_hits = self.store.search_fts_history(query, limit=60, repo_id=ctx.repo_id)
        results = [
            item
            for h in raw_hits
            if (
                item := self._hydrate_history_hit(
                    h,
                    path_glob=path_glob,
                    only_fixes_or_reverts=only_fixes_or_reverts,
                    since_ts=since_ts,
                    repo_id=ctx.repo_id,
                )
            )
            is not None
        ]
        if not results:
            return make_response(
                "empty",
                {"matches": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No matching commits or ADRs found for the given filters.",
            )

        out, used, truncated = pack_within_budget(results, used_tokens=24, max_tokens=max_tokens)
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
    # Tool 9 (Lifecycle): build_timeline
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

        raw = self.store.get_timeline_commits(
            path_prefix=target,
            since_ts=parse_since_ts(since),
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

        events, used, truncated = pack_within_budget(
            (_format_timeline_event(c) for c in raw), used_tokens=40, max_tokens=max_tokens
        )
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
