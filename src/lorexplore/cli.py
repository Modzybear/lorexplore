"""1:1 CLI parity for lorexplore (`lorexplore` / `lxp`).

Tier-0 import boundary: keep top-level imports restricted to `click` and stdlib
so `lxp --help`, `lxp --version`, `--json` piping, and synchronous `post-commit`
hooks stay under the 50 ms cold-start budget. Heavy modules (`mcp`, `LoreEngine`)
are imported strictly on demand via `LazyGroup` and function-scoped imports.
"""

from __future__ import annotations

import importlib
import json
import stat
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click

from . import __version__

if TYPE_CHECKING:
    from .engine import LoreEngine
    from .models import RequestContext


class LazyGroup(click.Group):
    """Click Group that defers importing heavy subcommands (e.g., `serve`) until invoked."""

    def __init__(
        self,
        *args: Any,
        lazy_subcommands: dict[str, tuple[str, str]] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        # Mapping: cmd_name -> ("pkg.module:attr_name", "short help text")
        self.lazy_subcommands: dict[str, tuple[str, str]] = lazy_subcommands or {}

    def list_commands(self, ctx: click.Context) -> list[str]:
        base = super().list_commands(ctx)
        return sorted(set(base) | set(self.lazy_subcommands))

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name in self.lazy_subcommands:
            import_path, _ = self.lazy_subcommands[cmd_name]
            mod_name, attr_name = import_path.split(":", 1)
            mod = importlib.import_module(mod_name)
            cmd = getattr(mod, attr_name)
            if not isinstance(cmd, click.Command):
                raise TypeError(f"Lazy command {import_path!r} is not a click.Command")
            return cmd
        return super().get_command(ctx, cmd_name)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        """Render help text without eagerly importing lazy_subcommands."""
        commands: list[tuple[str, str]] = []
        for subcommand in self.list_commands(ctx):
            if subcommand in self.lazy_subcommands:
                _, short_help = self.lazy_subcommands[subcommand]
                commands.append((subcommand, short_help))
                continue
            cmd = super().get_command(ctx, subcommand)
            if cmd is None or cmd.hidden:
                continue
            commands.append((subcommand, cmd.get_short_help_str(limit=formatter.width)))

        if commands:
            limit = formatter.width - 6 - max(len(c[0]) for c in commands)
            rows: list[tuple[str, str]] = []
            for subcommand, help_str in commands:
                if len(help_str) > limit > 3:
                    help_str = help_str[: limit - 3] + "..."
                rows.append((subcommand, help_str))
            with formatter.section("Commands"):
                formatter.write_dl(rows)


def _emit(res: dict[str, Any], as_json: bool, markdown_renderer: Any = None) -> None:
    if as_json:
        click.echo(json.dumps(res, indent=2))
        return
    status = res.get("status")
    if status == "error":
        click.echo(f"ERROR [{res.get('error_code')}]: {res.get('hint', '')}", err=True)
        sys.exit(1)
    if status == "empty":
        click.echo(f"(empty) {res.get('hint', 'No results.')}")
        return
    if markdown_renderer is not None:
        click.echo(markdown_renderer(res))
    else:
        click.echo(json.dumps(res, indent=2))


def _meta_footer(res: dict[str, Any]) -> str:
    bits = [f"freshness={res.get('freshness', 'clean')}"]
    if res.get("estimated_tokens") is not None:
        bits.append(f"~{res['estimated_tokens']}/{res.get('budget_tokens')} tok")
    if res.get("truncated"):
        bits.append(f"truncated (total={res.get('total_matches')})")
    if res.get("next_cursor"):
        bits.append(f"next_cursor={res['next_cursor']}")
    return f"\n_[{', '.join(bits)}]_"


@click.group(
    cls=LazyGroup,
    lazy_subcommands={
        "serve": (
            "lorexplore.mcp_server:serve_command",
            "Start the progressive-disclosure MCP server (official mcp SDK).",
        ),
    },
)
@click.version_option(version=__version__, prog_name="lorexplore")
@click.option("--repo", default=".", type=click.Path(file_okay=False), help="Target repository root")
@click.option("--db", default=None, type=click.Path(dir_okay=False), help="Custom SQLite DB path")
@click.option("--json", "as_json", is_flag=True, help="Emit compact structured JSON")
@click.option("--read-only", is_flag=True, help="Open DB strictly read-only")
@click.pass_context
def main(ctx: click.Context, repo: str, db: str | None, as_json: bool, read_only: bool) -> None:
    """lorexplore (lxp) — Local-first codebase intelligence & git archaeology CLI."""
    ctx.ensure_object(dict)
    ctx.obj["repo"] = str(Path(repo).expanduser().resolve())
    ctx.obj["db"] = db
    ctx.obj["as_json"] = as_json
    ctx.obj["read_only"] = read_only


def _open_engine(ctx: click.Context) -> tuple[LoreEngine, RequestContext]:
    from .engine import LoreEngine
    from .models import RequestContext

    ro = bool(ctx.obj["read_only"])
    eng = LoreEngine(ctx.obj["repo"], db_path=ctx.obj["db"], read_only=ro)
    return eng, RequestContext(actor="cli", read_only=ro)


@main.command()
@click.option("--full", is_flag=True, help="Force full re-index instead of incremental sync")
@click.option(
    "--max-cochange-files", default=30, show_default=True, help="Skip bulk commits > N files from co-change"
)
@click.option("--quiet", is_flag=True, help="Suppress output (for git hooks)")
@click.pass_context
def sync(ctx: click.Context, full: bool, max_cochange_files: int, quiet: bool) -> None:
    """Build or incrementally refresh the SQLite WAL + FTS5 index."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.sync(rctx, incremental=not full, max_cochange_files=max_cochange_files)
    if quiet:
        return

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        st = d["stats"]
        return (
            f"Synced in {d['elapsed_ms']} ms (incremental={d['incremental']}): "
            f"parsed={d['files_parsed']}, skipped={d['files_skipped']}, removed={d['files_removed']}, "
            f"new_commits={d['commits_inserted']}, docs={d['docs_indexed']}, supersessions={d['supersessions_linked']}\n"
            f"Totals: files={st['files']}, symbols={st['symbols']}, edges={st['code_edges']}, "
            f"commits={st['commits']}, co_change={st['co_change']}, docs={st['docs']} "
            f"({st['db_size_kb']} KB @ {st['db_path']})"
        )

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show index health, stats, and DB location."""
    eng, rctx = _open_engine(ctx)
    with eng:
        stats = eng.store.get_stats(rctx.repo_id)
    if ctx.obj["as_json"]:
        click.echo(json.dumps(stats, indent=2))
        return
    click.echo(
        f"lorexplore index @ {stats['db_path']} ({stats['db_size_kb']} KB)\n"
        f"  HEAD indexed : {stats['last_indexed_sha'] or 'never'}\n"
        f"  Updated UTC  : {stats['indexed_at_utc'] or 'never'}\n"
        f"  Counts       : files={stats['files']}, symbols={stats['symbols']}, "
        f"edges={stats['code_edges']}, commits={stats['commits']}, "
        f"co_change={stats['co_change']}, docs={stats['docs']}"
    )


@main.command("map")
@click.option(
    "--focus", "focus_paths", multiple=True, help="Path prefix(es) to boost via Personalized PageRank"
)
@click.option("--query", default=None, help="Optional topic query to seed PageRank")
@click.option("--max-tokens", default=1024, show_default=True)
@click.pass_context
def cmd_map(ctx: click.Context, focus_paths: tuple[str, ...], query: str | None, max_tokens: int) -> None:
    """Generate a Personalized PageRank skeleton map of the repository."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.repo_map(rctx, focus_paths=list(focus_paths) or None, query=query, max_tokens=max_tokens)
    _emit(res, ctx.obj["as_json"], lambda r: r["data"]["markdown"] + _meta_footer(r))


@main.command()
@click.argument("query")
@click.option(
    "--scope", type=click.Choice(["all", "code", "history", "docs"]), default="all", show_default=True
)
@click.option("--max-tokens", default=800, show_default=True)
@click.option("--cursor", default=None)
@click.pass_context
def locate(ctx: click.Context, query: str, scope: str, max_tokens: int, cursor: str | None) -> None:
    """Unified progressive-disclosure search across symbols, commits, and ADRs."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.locate(rctx, query=query, scope=scope, max_tokens=max_tokens, cursor=cursor)

    def _fmt(r: dict[str, Any]) -> str:
        lines = [f"# Locate: `{query}` ({scope})"]
        for h in r["data"]["hits"]:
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
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.argument("targets", nargs=-1, required=True)
@click.option("--mode", type=click.Choice(["skeleton", "body"]), default="skeleton", show_default=True)
@click.option("--context", "context_lines", default=0, show_default=True)
@click.option("--max-tokens", default=2000, show_default=True)
@click.pass_context
def read(
    ctx: click.Context, targets: tuple[str, ...], mode: str, context_lines: int, max_tokens: int
) -> None:
    """Batch-read AST skeletons or exact symbol/line-range bodies."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.read_symbol(
            rctx,
            targets=list(targets),
            mode=mode,
            context_lines=context_lines,
            max_tokens=max_tokens,
        )

    def _fmt(r: dict[str, Any]) -> str:
        blocks = []
        for it in r["data"]["items"]:
            if not it.get("found"):
                blocks.append(f"## {it['target']} — NOT FOUND")
                continue
            blocks.append(f"## {it['path']} ({it['lines']}, {it['mode']})\n```\n{it['content']}\n```")
        return "\n\n".join(blocks) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.argument("target")
@click.option(
    "--direction",
    type=click.Choice(["callers", "callees", "both", "tests"]),
    default="both",
    show_default=True,
)
@click.option("--depth", default=2, show_default=True)
@click.option("--max-tokens", default=1200, show_default=True)
@click.pass_context
def trace(ctx: click.Context, target: str, direction: str, depth: int, max_tokens: int) -> None:
    """Trace N-hop static callers, callees, imports, or tests."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.trace_graph(rctx, target=target, direction=direction, depth=depth, max_tokens=max_tokens)

    def _fmt(r: dict[str, Any]) -> str:
        lines = [f"# Trace Graph: `{target}` ({direction}, depth={depth})"]
        for e in r["data"]["edges"]:
            lines.append(
                f"- hop {e['hop']} `[{e['direction']}|{e['kind']}|{e['confidence']}]` "
                f"`{e['src']}` -> `{e['dst']}` ({e['src_file']})"
            )
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.argument("target")
@click.option("--max-commits", default=8, show_default=True)
@click.option("--max-tokens", default=1500, show_default=True)
@click.pass_context
def why(ctx: click.Context, target: str, max_commits: int, max_tokens: int) -> None:
    """Git archaeology narrative card: commits, Lore trailers, ADRs/Plans, and co-changed files."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.explain_why(rctx, target=target, max_commits=max_commits, max_tokens=max_tokens)

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        lines = [f"# Why: `{d['target']}`"]
        lineage = d.get("lineage") or []
        if len(lineage) > 1:
            lines.append(f"_Rename lineage: {' <- '.join(f'`{p}`' for p in lineage)}_")
        if d["commits"]:
            lines.append("\n## Key Commits & Lore")
            for c in d["commits"]:
                b = f" `[{','.join(c['badges'])}]`" if c["badges"] else ""
                pr = f" (PR #{c['pr']})" if c.get("pr") else ""
                lines.append(f"- `{c['sha']}` {c['date']} — **{c['subject']}**{pr} ({c['diff']}){b}")
                for k, vals in c.get("lore_trailers", {}).items():
                    for v in vals:
                        lines.append(f"  - **{k}:** {v}")
                if c.get("note"):
                    lines.append(f"  - _{c['note']}_")
        if d.get("symbol_changes"):
            lines.append("\n## Recent Symbol Additions / Deletions")
            for sc in d["symbol_changes"]:
                lines.append(f"- `{sc['sha']}` {sc['date']} `[{sc['op']}]` `{sc['symbol']}` ({sc['path']})")
        if d["docs"]:
            lines.append("\n## Linked Plans & ADRs")
            for doc in d["docs"]:
                sup = f" -> SUPERSEDED BY `{doc['superseded_by']}`" if doc.get("superseded_by") else ""
                lines.append(f"- `[{doc['status']}]` **{doc['path']}** — {doc['title']}{sup}")
        if d["co_changes"]:
            lines.append("\n## Top Co-Changed Companion Files")
            for cc in d["co_changes"]:
                del_tag = " `[deleted]`" if cc.get("deleted") else ""
                lines.append(
                    f"- `{cc['path']}` ({cc['co_count']}x together, decayed={cc['decayed_score']}, last={cc['last_co_change']}){del_tag}"
                )
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.argument("target", default="working_tree")
@click.option("--depth", default=2, show_default=True)
@click.option("--max-tokens", default=1500, show_default=True)
@click.pass_context
def impact(ctx: click.Context, target: str, depth: int, max_tokens: int) -> None:
    """Unified static blast radius + historical temporal co-change coupling."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.co_change_impact(rctx, target=target, depth=depth, max_tokens=max_tokens)

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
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
            for sd in d["static_dependents"]:
                lines.append(
                    f"- hop {sd['hop']} `[{sd['kind']}|{sd['confidence']}]` `{sd['path']}` (via `{sd['via']}`)"
                )
        if d["linked_docs"]:
            lines.append("\n## Linked Specs & ADRs")
            for doc in d["linked_docs"]:
                lines.append(f"- `[{doc['status']}]` `{doc['path']}` — {doc['title']}")
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.argument("query")
@click.option("--path", "path_glob", default=None, help="Optional glob filter on changed file paths")
@click.option("--fixes-only", is_flag=True, help="Restrict to fix/revert commits")
@click.option("--since", default=None, help="ISO date or shorthand (e.g., 30d, 12w)")
@click.option("--max-tokens", default=1200, show_default=True)
@click.pass_context
def history(
    ctx: click.Context,
    query: str,
    path_glob: str | None,
    fixes_only: bool,
    since: str | None,
    max_tokens: int,
) -> None:
    """Search commits, Lore trailers, and ADRs/Plans via FTS5."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.search_history(
            rctx,
            query=query,
            path_glob=path_glob,
            only_fixes_or_reverts=fixes_only,
            since=since,
            max_tokens=max_tokens,
        )

    def _fmt(r: dict[str, Any]) -> str:
        lines = [f"# History Search: `{query}`"]
        for m in r["data"]["matches"]:
            if m["kind"] == "commit":
                flags = []
                if m.get("is_revert"):
                    flags.append("REVERT")
                if m.get("is_fix"):
                    flags.append("FIX")
                badge = f" `[{','.join(flags)}]`" if flags else ""
                lines.append(f"- `[commit]` `{m['sha']}` {m['date']} — **{m['subject']}**{badge}")
                if m.get("snippet"):
                    lines.append(f"  - {m['snippet']}")
            else:
                sup = f" -> SUPERSEDED BY `{m['superseded_by']}`" if m.get("superseded_by") else ""
                lines.append(f"- `[doc:{m['status']}]` **{m['path']}** — {m['title']}{sup}")
                if m.get("snippet"):
                    lines.append(f"  - {m['snippet']}")
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.option(
    "--min-churn",
    default=3,
    show_default=True,
    help="Minimum post-doc commits on a referenced file to flag drift",
)
@click.option("--max-tokens", default=1500, show_default=True)
@click.pass_context
def stale(ctx: click.Context, min_churn: int, max_tokens: int) -> None:
    """Audit ACTIVE Plans/ADRs for deleted file references or heavy post-doc code churn."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.audit_stale_docs(rctx, min_churn=min_churn, max_tokens=max_tokens)

    def _fmt(r: dict[str, Any]) -> str:
        lines = [f"# Stale Docs & Plan Drift Audit (min_churn={min_churn})"]
        for d in r["data"]["stale_docs"]:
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
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command("draft-lore")
@click.option(
    "--working-tree", is_flag=True, help="Inspect full working-tree diff vs HEAD instead of staged diff"
)
@click.option(
    "--commit", "commit_sha", default=None, help="Inspect a specific commit SHA instead of staged diff"
)
@click.option("--max-tokens", default=1200, show_default=True)
@click.pass_context
def draft_lore(ctx: click.Context, working_tree: bool, commit_sha: str | None, max_tokens: int) -> None:
    """Draft Lore commit trailers + pre-commit invariant/co-change checklist from a diff."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.draft_lore(
            rctx,
            staged=not working_tree,
            commit_sha=commit_sha,
            max_tokens=max_tokens,
        )

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        lines = [f"# Lore Draft ({d['source']}, {len(d['changed_files'])} files)"]
        if d["symbols_added"]:
            lines.append(f"- **Added symbols:** {', '.join(f'`{s}`' for s in d['symbols_added'])}")
        if d["symbols_deleted"]:
            lines.append(f"- **Deleted symbols:** {', '.join(f'`{s}`' for s in d['symbols_deleted'])}")
        if d["symbols_modified"]:
            lines.append(f"- **Modified symbols:** {', '.join(f'`{s}`' for s in d['symbols_modified'])}")
        if d["linked_active_plans"]:
            lines.append("\n## Linked Active Plans")
            lines.extend(f"- {p}" for p in d["linked_active_plans"])
        if d["prior_directives_to_respect"]:
            lines.append("\n## Prior Lore Directives to Respect")
            lines.extend(f"- {dr}" for dr in d["prior_directives_to_respect"])
        if d["untouched_co_change_companions"]:
            lines.append("\n## Untouched Co-Change Companions (Verify If Needed)")
            for cc in d["untouched_co_change_companions"]:
                lines.append(
                    f"- `{cc['path']}` (coupled {cc['co_count']}x with `{cc['coupled_with']}`, score={cc['decayed_score']})"
                )
        lines.append(f"\n## Suggested Lore Trailer Template\n```text\n{d['lore_template']}\n```")
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.option("--target", default=None, help="Optional file or directory prefix to scope the timeline")
@click.option("--since", default=None, help="Start window (ISO date or shorthand e.g. 14d, 30d, 12w)")
@click.option("--max-commits", default=25, show_default=True)
@click.option("--max-tokens", default=1800, show_default=True)
@click.pass_context
def timeline(
    ctx: click.Context, target: str | None, since: str | None, max_commits: int, max_tokens: int
) -> None:
    """Chronological SHA-anchored narrative feed for onboarding or milestone synthesis."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.build_timeline(
            rctx, target=target, since=since, max_commits=max_commits, max_tokens=max_tokens
        )

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        lines = [f"# Development Timeline (`{d['target']}`, {d['date_range']})"]
        for ev in d["events"]:
            b = f" `[{','.join(ev['badges'])}]`" if ev["badges"] else ""
            pr = f" (PR #{ev['pr']})" if ev.get("pr") else ""
            lines.append(
                f"- `{ev['sha']}` {ev['date']} — **{ev['subject']}**{pr} ({ev['files_changed']}f){b}"
            )
            if ev.get("lore_trailers"):
                for k, vals in ev["lore_trailers"].items():
                    for v in vals:
                        lines.append(f"  - **{k}:** {v}")
            if ev.get("renames"):
                lines.append(f"  - Renames: {', '.join(ev['renames'])}")
            if ev.get("symbol_changes"):
                lines.append(f"  - Symbols: {', '.join(ev['symbol_changes'])}")
        return "\n".join(lines) + _meta_footer(r)

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command("import-prs")
@click.argument("json_file", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def import_prs(ctx: click.Context, json_file: str) -> None:
    """Import offline GitHub PR & review thread JSON (from `gh pr list --json ...`)."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.import_prs(rctx, json_path=json_file)

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        return f"Imported {d['imported']} PR record(s) with {d['file_links']} file link(s) from {d['source']}"

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command()
@click.option("--title", required=True, help="Short decision title")
@click.option("--rationale", required=True, help="Why this decision was made")
@click.option("--target", "targets", multiple=True, required=True, help="Affected file/symbol path(s)")
@click.option("--rejected", multiple=True, help="Rejected alternative(s)")
@click.option(
    "--supersedes", "supersedes_path", default=None, help="Prior ADR/plan path superseded by this decision"
)
@click.option("--write-file", is_flag=True, help="Also write Markdown ADR under .lore/decisions/")
@click.pass_context
def decide(
    ctx: click.Context,
    title: str,
    rationale: str,
    targets: tuple[str, ...],
    rejected: tuple[str, ...],
    supersedes_path: str | None,
    write_file: bool,
) -> None:
    """Record a bi-temporal decision & print ready-to-paste Lore trailers."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.record_decision(
            rctx,
            title=title,
            rationale=rationale,
            affected_targets=list(targets),
            rejected_alternatives=list(rejected) or None,
            supersedes_path=supersedes_path,
            write_adr_file=write_file,
        )

    def _fmt(r: dict[str, Any]) -> str:
        d = r["data"]
        return (
            f"Recorded decision: {d['decision_path']} (wrote_file={d['wrote_file']})\n\n"
            f"Paste into your git commit message:\n```\n{d['lore_trailers']}\n```"
        )

    _emit(res, ctx.obj["as_json"], _fmt)


@main.command("install-hooks")
@click.option(
    "--async",
    "async_mode",
    is_flag=True,
    help="Run sync detached in background via nohup (for very large monorepos); default is synchronous with `|| true`.",
)
@click.pass_context
def install_hooks(ctx: click.Context, async_mode: bool) -> None:
    """Install portable POSIX git hooks for automatic incremental sync on commit/merge/checkout."""
    repo = Path(ctx.obj["repo"])
    hooks_dir = repo / ".git" / "hooks"
    if not hooks_dir.is_dir():
        click.echo(f"ERROR: Not a git repository with .git/hooks: {repo}", err=True)
        sys.exit(1)

    lxp_bin = Path(sys.argv[0]).resolve()
    start_marker = "# lorexplore-incremental-sync"
    end_marker = "# end-lorexplore-incremental-sync"
    if async_mode:
        cmd = f'nohup "{lxp_bin}" --repo "{repo}" sync --quiet </dev/null >/dev/null 2>&1 &'
    else:
        cmd = f'"{lxp_bin}" --repo "{repo}" sync --quiet >/dev/null 2>&1 || true'
    block = f"{start_marker}\n{cmd}\n{end_marker}\n"

    updated: list[str] = []
    for hook_name in ("post-commit", "post-merge", "post-checkout"):
        hook_path = hooks_dir / hook_name
        if hook_path.exists():
            content = hook_path.read_text(encoding="utf-8", errors="ignore")
            if start_marker in content:
                lines = content.splitlines(keepends=True)
                new_lines: list[str] = []
                skipping = False
                for ln in lines:
                    if ln.strip() == start_marker:
                        skipping = True
                        continue
                    if skipping:
                        if ln.strip() == end_marker:
                            skipping = False
                            continue
                        # Legacy single-line hook without end_marker
                        if "sync --quiet" in ln:
                            skipping = False
                            continue
                    new_lines.append(ln)
                base = "".join(new_lines).rstrip()
                hook_path.write_text((base + "\n\n" if base else "#!/bin/sh\n\n") + block, encoding="utf-8")
            else:
                hook_path.write_text(content.rstrip() + "\n\n" + block, encoding="utf-8")
        else:
            hook_path.write_text("#!/bin/sh\n\n" + block, encoding="utf-8")
        hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        updated.append(hook_name)

    mode_label = "async (nohup)" if async_mode else "sync (|| true)"
    click.echo(f"Installed lorexplore incremental hooks [{mode_label}]: {', '.join(updated)}")
