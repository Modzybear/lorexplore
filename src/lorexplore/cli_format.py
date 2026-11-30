"""Markdown renderers for lorexplore CLI commands (stdlib-only, zero heavy imports)."""

from __future__ import annotations

from typing import Any


def meta_footer(res: dict[str, Any]) -> str:
    bits = [f"freshness={res.get('freshness', 'clean')}"]
    if res.get("estimated_tokens") is not None:
        bits.append(f"~{res['estimated_tokens']}/{res.get('budget_tokens')} tok")
    if res.get("truncated"):
        bits.append(f"truncated (total={res.get('total_matches')})")
    if res.get("next_cursor"):
        bits.append(f"next_cursor={res['next_cursor']}")
    return f"\n_[{', '.join(bits)}]_"


def fmt_sync(res: dict[str, Any]) -> str:
    d = res["data"]
    st = d["stats"]
    return (
        f"Synced in {d['elapsed_ms']} ms (incremental={d['incremental']}): "
        f"parsed={d['files_parsed']}, skipped={d['files_skipped']}, removed={d['files_removed']}, "
        f"new_commits={d['commits_inserted']}, docs={d['docs_indexed']}, supersessions={d['supersessions_linked']}\n"
        f"Totals: files={st['files']}, symbols={st['symbols']}, edges={st['code_edges']}, "
        f"commits={st['commits']}, co_change={st['co_change']}, docs={st['docs']} "
        f"({st['db_size_kb']} KB @ {st['db_path']})"
    )


def fmt_locate(query: str, scope: str, res: dict[str, Any]) -> str:
    lines = [f"# Locate: `{query}` ({scope})"]
    for h in res["data"]["hits"]:
        if h["kind"] == "code":
            hot = f" [{h['hotspot']}]" if h.get("hotspot") else ""
            dirty = " *DIRTY*" if h.get("dirty") else ""
            lines.append(f"- `[code]` **{h['location']}** — `{h['signature']}`{hot}{dirty}")
        elif h["kind"] == "doc":
            st = h.get("doc_status", "ACTIVE")
            sup = f" -> SUPERSEDED BY `{h['superseded_by']}`" if h.get("superseded_by") else ""
            lines.append(f"- `[doc:{st}]` **{h['id']}** — {h['title']}{sup}")
        else:
            lines.append(f"- `[commit]` **{h['id']}** — {h['title']}")
    return "\n".join(lines) + meta_footer(res)


def fmt_read(res: dict[str, Any]) -> str:
    blocks = []
    for it in res["data"]["items"]:
        if not it.get("found"):
            blocks.append(f"## {it['target']} — NOT FOUND")
        else:
            blocks.append(f"## {it['path']} ({it['lines']}, {it['mode']})\n```\n{it['content']}\n```")
    return "\n\n".join(blocks) + meta_footer(res)


def fmt_trace(target: str, direction: str, depth: int, res: dict[str, Any]) -> str:
    lines = [f"# Trace Graph: `{target}` ({direction}, depth={depth})"]
    for e in res["data"]["edges"]:
        lines.append(
            f"- hop {e['hop']} `[{e['direction']}|{e['kind']}|{e['confidence']}]` "
            f"`{e['src']}` -> `{e['dst']}` ({e['src_file']})"
        )
    return "\n".join(lines) + meta_footer(res)


def _fmt_why_commits(commits: list[dict[str, Any]]) -> list[str]:
    lines = ["\n## Key Commits & Lore"]
    for c in commits:
        b = f" `[{','.join(c['badges'])}]`" if c["badges"] else ""
        pr = f" (PR #{c['pr']})" if c.get("pr") else ""
        lines.append(f"- `{c['sha']}` {c['date']} — **{c['subject']}**{pr} ({c['diff']}){b}")
        for k, vals in c.get("lore_trailers", {}).items():
            lines.extend(f"  - **{k}:** {v}" for v in vals)
        if c.get("note"):
            lines.append(f"  - _{c['note']}_")
    return lines


def _fmt_why_docs(docs: list[dict[str, Any]]) -> list[str]:
    lines = ["\n## Linked Plans & ADRs"]
    for doc in docs:
        sup = f" -> SUPERSEDED BY `{doc['superseded_by']}`" if doc.get("superseded_by") else ""
        lines.append(f"- `[{doc['status']}]` **{doc['path']}** — {doc['title']}{sup}")
    return lines


def _fmt_why_cochanges(co_changes: list[dict[str, Any]]) -> list[str]:
    lines = ["\n## Top Co-Changed Companion Files"]
    for cc in co_changes:
        del_tag = " `[deleted]`" if cc.get("deleted") else ""
        lines.append(
            f"- `{cc['path']}` ({cc['co_count']}x together, decayed={cc['decayed_score']}, last={cc['last_co_change']}){del_tag}"
        )
    return lines


def fmt_why(res: dict[str, Any]) -> str:
    d = res["data"]
    lines = [f"# Why: `{d['target']}`"]
    lineage = d.get("lineage") or []
    if len(lineage) > 1:
        lines.append(f"_Rename lineage: {' <- '.join(f'`{p}`' for p in lineage)}_")
    if d["commits"]:
        lines.extend(_fmt_why_commits(d["commits"]))
    if d.get("symbol_changes"):
        lines.append("\n## Recent Symbol Additions / Deletions")
        lines.extend(
            f"- `{sc['sha']}` {sc['date']} `[{sc['op']}]` `{sc['symbol']}` ({sc['path']})"
            for sc in d["symbol_changes"]
        )
    if d["docs"]:
        lines.extend(_fmt_why_docs(d["docs"]))
    if d["co_changes"]:
        lines.extend(_fmt_why_cochanges(d["co_changes"]))
    return "\n".join(lines) + meta_footer(res)


def fmt_impact(res: dict[str, Any]) -> str:
    d = res["data"]
    lines = [f"# Blast Radius & Co-Change Impact: `{', '.join(d['targets'])}`"]
    if d["temporal_companions"]:
        lines.append("\n## Temporal Co-Change Companions (Implicit & Cross-Layer)")
        for cc in d["temporal_companions"]:
            tag = " *(implicit — no static import!)*" if cc.get("implicit_only") else ""
            lines.append(
                f"- `{cc['path']}` ({cc['co_count']}x, decayed={cc['decayed_score']}, last={cc['last_co_change']}){tag}"
            )
    if d["static_dependents"]:
        lines.append("\n## Static AST Dependents")
        lines.extend(
            f"- hop {sd['hop']} `[{sd['kind']}|{sd['confidence']}]` `{sd['path']}` (via `{sd['via']}`)"
            for sd in d["static_dependents"]
        )
    if d["linked_docs"]:
        lines.append("\n## Linked Specs & ADRs")
        lines.extend(f"- `[{doc['status']}]` `{doc['path']}` — {doc['title']}" for doc in d["linked_docs"])
    return "\n".join(lines) + meta_footer(res)


def fmt_history(query: str, res: dict[str, Any]) -> str:
    lines = [f"# History Search: `{query}`"]
    for m in res["data"]["matches"]:
        if m["kind"] == "commit":
            flags = [lbl for k, lbl in (("is_revert", "REVERT"), ("is_fix", "FIX")) if m.get(k)]
            badge = f" `[{','.join(flags)}]`" if flags else ""
            lines.append(f"- `[commit]` `{m['sha']}` {m['date']} — **{m['subject']}**{badge}")
        else:
            sup = f" -> SUPERSEDED BY `{m['superseded_by']}`" if m.get("superseded_by") else ""
            lines.append(f"- `[doc:{m['status']}]` **{m['path']}** — {m['title']}{sup}")
        if m.get("snippet"):
            lines.append(f"  - {m['snippet']}")
    return "\n".join(lines) + meta_footer(res)


def fmt_stale(min_churn: int, res: dict[str, Any]) -> str:
    lines = [f"# Stale Docs & Plan Drift Audit (min_churn={min_churn})"]
    for d in res["data"]["stale_docs"]:
        lines.append(
            f"- `[{d['severity']}]` **{d['path']}** (doc updated {d['doc_last_commit']}) — {d['title']}"
        )
        if d["missing_refs"]:
            lines.append(f"  - Missing/deleted refs: {', '.join(f'`{m}`' for m in d['missing_refs'])}")
        if d["churned_refs"]:
            churn_s = ", ".join(
                f"`{c['path']}` (+{c['commits_since_doc']} commits)" for c in d["churned_refs"]
            )
            lines.append(f"  - Churned since doc: {churn_s}")
    return "\n".join(lines) + meta_footer(res)


def fmt_draft_lore(res: dict[str, Any]) -> str:
    d = res["data"]
    lines = [f"# Lore Draft ({d['source']}, {len(d['changed_files'])} files)"]
    for key, label in (
        ("symbols_added", "Added symbols"),
        ("symbols_deleted", "Deleted symbols"),
        ("symbols_modified", "Modified symbols"),
    ):
        if d[key]:
            lines.append(f"- **{label}:** {', '.join(f'`{s}`' for s in d[key])}")
    if d["linked_active_plans"]:
        lines.extend(["\n## Linked Active Plans", *(f"- {p}" for p in d["linked_active_plans"])])
    if d["prior_directives_to_respect"]:
        lines.extend(
            ["\n## Prior Lore Directives to Respect", *(f"- {dr}" for dr in d["prior_directives_to_respect"])]
        )
    if d["untouched_co_change_companions"]:
        lines.append("\n## Untouched Co-Change Companions (Verify If Needed)")
        lines.extend(
            f"- `{cc['path']}` (coupled {cc['co_count']}x with `{cc['coupled_with']}`, score={cc['decayed_score']})"
            for cc in d["untouched_co_change_companions"]
        )
    lines.append(f"\n## Suggested Lore Trailer Template\n```text\n{d['lore_template']}\n```")
    return "\n".join(lines) + meta_footer(res)


def fmt_timeline(res: dict[str, Any]) -> str:
    d = res["data"]
    lines = [f"# Development Timeline (`{d['target']}`, {d['date_range']})"]
    for ev in d["events"]:
        b = f" `[{','.join(ev['badges'])}]`" if ev["badges"] else ""
        pr = f" (PR #{ev['pr']})" if ev.get("pr") else ""
        lines.append(f"- `{ev['sha']}` {ev['date']} — **{ev['subject']}**{pr} ({ev['files_changed']}f){b}")
        for k, vals in (ev.get("lore_trailers") or {}).items():
            lines.extend(f"  - **{k}:** {v}" for v in vals)
        if ev.get("renames"):
            lines.append(f"  - Renames: {', '.join(ev['renames'])}")
        if ev.get("symbol_changes"):
            lines.append(f"  - Symbols: {', '.join(ev['symbol_changes'])}")
    return "\n".join(lines) + meta_footer(res)
