"""Governance & lifecycle tools: record_decision, audit_stale_docs, draft_lore, import_prs."""

from __future__ import annotations

import json
import re
import time
from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..git_miner import extract_diff_summary, get_head_sha, resolve_commit_sha
from ..models import (
    CommitSymbolRecord,
    DocLinkRecord,
    DocRecord,
    RequestContext,
    estimate_tokens,
    make_response,
)
from ..parser import ParsedFile, is_test_path
from ..store import SQLiteStore
from .common import fmt_date, pack_within_budget, parse_since_ts, slugify

_TEST_BOILERPLATE_NAMES = frozenset(
    {"setUp", "tearDown", "setUpClass", "tearDownClass", "setUpModule", "tearDownModule"}
)
_TEST_BOILERPLATE_PREFIXES = ("test_", "_make_", "_build_", "_mock_", "_fake_")


def _is_test_boilerplate(name: str) -> bool:
    return name in _TEST_BOILERPLATE_NAMES or name.startswith(_TEST_BOILERPLATE_PREFIXES)


def _dedupe_ordered(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _select_draft_symbols(
    sym_changes: Sequence[CommitSymbolRecord], op: str, *, limit: int = 10
) -> list[str]:
    """Prioritize production symbols ahead of tests and filter test boilerplate."""
    matching = [s for s in sym_changes if s.op == op]
    prod = _dedupe_ordered([s.symbol_name for s in matching if not is_test_path(s.path)])
    tests_clean = _dedupe_ordered(
        [s.symbol_name for s in matching if is_test_path(s.path) and not _is_test_boilerplate(s.symbol_name)]
    )
    if prod:
        test_cap = min(2, max(0, limit - len(prod)))
        return _dedupe_ordered(prod[:limit] + tests_clean[:test_cap])[:limit]
    if tests_clean:
        return tests_clean[:limit]
    return _dedupe_ordered([s.symbol_name for s in matching])[:limit]


def _empty_draft_hint(*, staged: bool, commit_sha: str | None) -> str:
    if commit_sha:
        return f"No file changes found in commit {commit_sha}."
    if staged:
        return "No staged changes found. Stage changes or pass --working-tree / --commit <sha>."
    return "No uncommitted working-tree changes found. Make edits or pass --commit <sha>."


def _resolve_doc_ref(ref: str, live_files: set[str], live_basenames: dict[str, list[str]]) -> str | None:
    if ref in live_files:
        return ref
    if "/" not in ref and ref in live_basenames:
        return live_basenames[ref][0]
    if "/" in ref:
        matches = [lf for lf in live_files if lf.endswith("/" + ref)]
        if matches:
            return matches[0]
    return None


def _evaluate_doc_drift(
    doc: dict[str, Any],
    doc_ts: int,
    missing_refs: list[str],
    resolved_refs: list[str],
    commit_ts_map: dict[str, list[int]],
    min_churn: int,
) -> dict[str, Any] | None:
    churned_refs: list[dict[str, Any]] = []
    if doc_ts > 0:
        for resolved in resolved_refs:
            ts_list = commit_ts_map.get(resolved)
            if not ts_list:
                continue
            post_commits = len(ts_list) - bisect_right(ts_list, doc_ts)
            if post_commits >= min_churn:
                churned_refs.append({"path": resolved, "commits_since_doc": post_commits})

    if not missing_refs and not churned_refs:
        return None
    total_post_churn = sum(c["commits_since_doc"] for c in churned_refs)
    severity = "HIGH" if missing_refs or total_post_churn >= 10 else "MEDIUM"
    return {
        "path": doc["path"],
        "doc_type": doc["doc_type"],
        "title": doc["title"],
        "doc_last_commit": fmt_date(doc_ts),
        "severity": severity,
        "missing_refs": missing_refs[:8],
        "churned_refs": sorted(churned_refs, key=lambda x: x["commits_since_doc"], reverse=True)[:6],
        "_rank": (0 if severity == "HIGH" else 1, -len(missing_refs), -total_post_churn),
    }


def _collect_pr_reviews(item: dict[str, Any]) -> list[str]:
    review_chunks: list[str] = []
    for key in ("reviews", "comments"):
        for r in item.get(key) or []:
            if isinstance(r, dict) and r.get("body"):
                author = (r.get("author") or {}).get("login") or r.get("user") or "reviewer"
                review_chunks.append(f"[{author}] {str(r['body']).strip()[:400]}")
    return review_chunks


def _parse_pr_record(item: Any) -> tuple[DocRecord, list[DocLinkRecord]] | None:
    if not isinstance(item, dict) or "number" not in item:
        return None
    num = int(item["number"])
    title = str(item.get("title") or f"PR #{num}").strip()
    body = str(item.get("body") or "").strip()
    state = str(item.get("state") or "MERGED").upper()
    status = "ACTIVE" if state in ("MERGED", "OPEN") else "SUPERSEDED"
    full_body = "\n\n".join(x for x in [body, *_collect_pr_reviews(item)] if x)
    doc_path = f"pr/#{num}"
    updated_ts = parse_since_ts(str(item.get("mergedAt") or item.get("updatedAt") or "")) or int(time.time())
    doc = DocRecord(
        path=doc_path,
        doc_type="pr_review",
        title=f"PR #{num}: {title}"[:180],
        status=status,
        summary=(body.splitlines()[0] if body else title)[:260],
        body=full_body[:30_000],
        updated_ts=updated_ts,
    )
    links = [
        DocLinkRecord(doc_path=doc_path, target_type="file", target_ref=str(fpath), relation="REFERENCES")
        for f in (item.get("files") or [])
        if (fpath := (f.get("path") if isinstance(f, dict) else str(f)))
    ]
    return doc, links


class _GovernanceMixin:
    """Decision recording, stale doc auditing, Lore drafting, and offline PR import."""

    repo_root: Path
    read_only: bool
    store: SQLiteStore

    if TYPE_CHECKING:

        def _ensure_synced(self, ctx: RequestContext) -> None: ...
        def _dirty_overlay(
            self, *, parse_files: bool = True
        ) -> tuple[Literal["clean", "dirty_overlay"], list[str], dict[str, ParsedFile], set[str]]: ...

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
                "error", None, error_code="READ_ONLY", hint="record_decision is disabled in read-only mode."
            )
        if not title.strip() or not rationale.strip():
            return make_response(
                "error", None, error_code="INVALID_INPUT", hint="title and rationale are required."
            )

        now_ts = int(time.time())
        date_str = fmt_date(now_ts)
        rel_path = f".lore/decisions/{date_str}-{slugify(title)}.md"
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
            md_lines.extend(["## Rejected Alternatives", *(f"- {r}" for r in rejected), ""])
        if targets:
            md_lines.extend(["## Affected Targets", *(f"- `{t}`" for t in targets), ""])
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
            valid_from_sha=get_head_sha(self.repo_root),
            summary=rationale.strip()[:280],
            body=body_md,
            updated_ts=now_ts,
        )
        links = [
            DocLinkRecord(doc_path=rel_path, target_type="file", target_ref=t, relation="SPECIFIES")
            for t in targets
        ]
        if supersedes_path:
            links.append(
                DocLinkRecord(
                    doc_path=rel_path, target_type="doc", target_ref=supersedes_path, relation="SUPERSEDES"
                )
            )
        self.store.upsert_docs([doc], links, ctx.repo_id)
        if supersedes_path:
            self.store.mark_doc_superseded(supersedes_path, rel_path, ctx.repo_id)

        trailer_lines = [f"Directive: {title.strip()} — {rationale.strip().splitlines()[0][:160]}"]
        trailer_lines.extend(f"Rejected: {r}" for r in rejected)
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
    # Tool 10: audit_stale_docs
    # ------------------------------------------------------------------

    def _resolve_active_doc_refs(
        self,
        repo_id: str,
        live_files: set[str],
        live_basenames: dict[str, list[str]],
    ) -> tuple[list[tuple[dict[str, Any], int, list[str], list[str]]], list[str]]:
        resolved_docs: list[tuple[dict[str, Any], int, list[str], list[str]]] = []
        paths_to_check: list[str] = []
        for d in self.store.get_active_docs_with_links(repo_id):
            if not d["file_refs"]:
                continue
            doc_ts = int(d["doc_last_commit_ts"] or d["updated_ts"] or 0)
            missing_refs: list[str] = []
            resolved_refs: list[str] = []
            for ref in d["file_refs"]:
                resolved = _resolve_doc_ref(ref, live_files, live_basenames)
                if resolved is None:
                    missing_refs.append(ref)
                    continue
                resolved_refs.append(resolved)
                if doc_ts > 0:
                    paths_to_check.append(resolved)
            resolved_docs.append((d, doc_ts, missing_refs, resolved_refs))
        return resolved_docs, paths_to_check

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

        resolved_docs, paths_to_check = self._resolve_active_doc_refs(ctx.repo_id, live_files, live_basenames)
        commit_ts_map = self.store.get_commit_timestamps_for_paths(paths_to_check, ctx.repo_id)
        flagged = [
            entry
            for d, doc_ts, missing_refs, resolved_refs in resolved_docs
            if (
                entry := _evaluate_doc_drift(d, doc_ts, missing_refs, resolved_refs, commit_ts_map, min_churn)
            )
            is not None
        ]
        flagged.sort(key=lambda x: x["_rank"])
        if not flagged:
            return make_response(
                "empty",
                {"stale_docs": []},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint="No stale ACTIVE docs/plans detected.",
            )

        clean_items = [{k: v for k, v in item.items() if k != "_rank"} for item in flagged]
        out, used, truncated = pack_within_budget(clean_items, used_tokens=30, max_tokens=max_tokens)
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
    # Lifecycle: draft_lore
    # ------------------------------------------------------------------

    def _collect_path_directives(
        self, path: str, repo_id: str, seen_dirs: set[str], *, exclude_sha: str | None = None
    ) -> list[str]:
        found: list[str] = []
        for c in self.store.get_commits_for_path(path, limit=5, repo_id=repo_id):
            sha = str(c["sha"])
            if exclude_sha and (sha == exclude_sha or sha.startswith(exclude_sha)):
                continue
            tr = json.loads(c["trailers_json"] or "{}")
            for d_val in tr.get("Directive", []):
                if d_val not in seen_dirs:
                    seen_dirs.add(d_val)
                    found.append(f"[{sha[:8]}] {d_val}")
        return found

    def _collect_missed_companions(
        self, path: str, changed_set: set[str], seen_comp: set[str], repo_id: str
    ) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for cc in self.store.get_co_changes(path, limit=6, repo_id=repo_id, only_live=True):
            comp = str(cc["companion_path"])
            if comp in changed_set or comp in seen_comp or float(cc["decayed_score"]) < 0.8:
                continue
            seen_comp.add(comp)
            found.append(
                {
                    "path": comp,
                    "coupled_with": path,
                    "co_count": cc["co_count"],
                    "decayed_score": round(float(cc["decayed_score"]), 2),
                }
            )
        return found

    def _collect_lore_context(
        self, changed_paths: list[str], repo_id: str, *, exclude_sha: str | None = None
    ) -> tuple[list[str], list[str], list[dict[str, Any]]]:
        changed_set = set(changed_paths)
        linked_plans: list[str] = []
        prior_directives: list[str] = []
        missed_companions: list[dict[str, Any]] = []
        seen_plans: set[str] = set()
        seen_dirs: set[str] = set()
        seen_comp: set[str] = set()

        for p in changed_paths[:20]:
            for d in self.store.get_docs_for_target(p, limit=4, repo_id=repo_id):
                if d["status"] == "ACTIVE" and d["path"] not in seen_plans:
                    seen_plans.add(d["path"])
                    linked_plans.append(f"{d['path']} ({d['title'][:80]})")
            prior_directives.extend(
                self._collect_path_directives(p, repo_id, seen_dirs, exclude_sha=exclude_sha)
            )
            missed_companions.extend(self._collect_missed_companions(p, changed_set, seen_comp, repo_id))
        return linked_plans, prior_directives, missed_companions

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
            return make_response(
                "empty",
                {"changed_files": [], "lore_template": ""},
                freshness=freshness,
                dirty_paths=dirty_paths,
                hint=_empty_draft_hint(staged=staged, commit_sha=commit_sha),
            )

        resolved_exclude = (
            resolve_commit_sha(self.repo_root, commit_sha) or commit_sha if commit_sha else None
        )
        linked_plans, prior_directives, missed_companions = self._collect_lore_context(
            changed_paths, ctx.repo_id, exclude_sha=resolved_exclude
        )
        added_syms = _select_draft_symbols(sym_changes, "ADDED", limit=10)
        deleted_syms = _select_draft_symbols(sym_changes, "DELETED", limit=10)
        modified_syms = _select_draft_symbols(sym_changes, "MODIFIED", limit=10)

        plan_hint = next(
            (f"Plan {pm.group(1)}" for lp in linked_plans if (pm := re.search(r"plan(\d+)", lp, re.I))),
            "Plan XX",
        )
        sym_bits: list[str] = []
        if added_syms:
            sym_bits.append(f"added {', '.join(added_syms[:4])}")
        if deleted_syms:
            sym_bits.append(f"removed {', '.join(deleted_syms[:4])}")
        if modified_syms and not sym_bits:
            sym_bits.append(f"updated {', '.join(modified_syms[:4])}")
        sym_hint = "; ".join(sym_bits) or f"updated {len(changed_paths)} file(s)"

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
    # Lifecycle: import_prs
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
            parsed = _parse_pr_record(item)
            if parsed is not None:
                docs.append(parsed[0])
                links.extend(parsed[1])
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
