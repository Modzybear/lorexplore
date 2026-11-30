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
from .cli_format import (
    fmt_draft_lore,
    fmt_history,
    fmt_impact,
    fmt_locate,
    fmt_read,
    fmt_stale,
    fmt_sync,
    fmt_timeline,
    fmt_trace,
    fmt_why,
    meta_footer,
)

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
                commands.append((subcommand, self.lazy_subcommands[subcommand][1]))
                continue
            cmd = super().get_command(ctx, subcommand)
            if cmd is not None and not cmd.hidden:
                commands.append((subcommand, cmd.get_short_help_str(limit=formatter.width)))

        if commands:
            limit = formatter.width - 6 - max(len(c[0]) for c in commands)
            rows = [
                (name, (help_str[: limit - 3] + "...") if len(help_str) > limit > 3 else help_str)
                for name, help_str in commands
            ]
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
    click.echo(markdown_renderer(res) if markdown_renderer is not None else json.dumps(res, indent=2))


@click.group(
    cls=LazyGroup,
    lazy_subcommands={
        "init-skill": (
            "lorexplore.skill_init:init_skill_command",
            "Install the portable lorexplore agent skill (SKILL.md) for coding agents.",
        ),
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
    ctx.obj["repo_explicit"] = ctx.get_parameter_source("repo") == click.core.ParameterSource.COMMANDLINE
    ctx.obj["db"] = db
    ctx.obj["as_json"] = as_json
    ctx.obj["read_only"] = read_only


def _open_engine(ctx: click.Context) -> tuple[LoreEngine, RequestContext]:
    from .engine import LoreEngine
    from .models import RequestContext

    ro = bool(ctx.obj["read_only"])
    return LoreEngine(ctx.obj["repo"], db_path=ctx.obj["db"], read_only=ro), RequestContext(
        actor="cli", read_only=ro
    )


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
    if not quiet:
        _emit(res, ctx.obj["as_json"], fmt_sync)


@main.command()
@click.pass_context
def status(ctx: click.Context) -> None:
    """Show index health, staleness, hooks, stats, and DB location."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.repo_status(rctx)
    stats = res["data"]
    if ctx.obj["as_json"]:
        click.echo(json.dumps(stats, indent=2))
        return
    stale_note = " [STALE — run `lxp sync`]" if stats["index_stale"] else ""
    hooks = stats["hooks_installed"]
    hooks_note = ", ".join(hooks) if hooks else "none (run `lxp install-hooks`)"
    click.echo(
        f"lorexplore index @ {stats['db_path']} ({stats['db_size_kb']} KB)\n"
        f"  HEAD indexed : {stats['last_indexed_sha'] or 'never'}{stale_note}\n"
        f"  HEAD live    : {stats['head_sha'] or 'none'} (dirty={stats['dirty_files']})\n"
        f"  Git hooks    : {hooks_note}\n"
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
    _emit(res, ctx.obj["as_json"], lambda r: r["data"]["markdown"] + meta_footer(r))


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
    _emit(res, ctx.obj["as_json"], lambda r: fmt_locate(query, scope, r))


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
            rctx, targets=list(targets), mode=mode, context_lines=context_lines, max_tokens=max_tokens
        )
    _emit(res, ctx.obj["as_json"], fmt_read)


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
    _emit(res, ctx.obj["as_json"], lambda r: fmt_trace(target, direction, depth, r))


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
    _emit(res, ctx.obj["as_json"], fmt_why)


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
    _emit(res, ctx.obj["as_json"], fmt_impact)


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
    _emit(res, ctx.obj["as_json"], lambda r: fmt_history(query, r))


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
    _emit(res, ctx.obj["as_json"], lambda r: fmt_stale(min_churn, r))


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
        res = eng.draft_lore(rctx, staged=not working_tree, commit_sha=commit_sha, max_tokens=max_tokens)
    _emit(res, ctx.obj["as_json"], fmt_draft_lore)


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
    _emit(res, ctx.obj["as_json"], fmt_timeline)


@main.command("import-prs")
@click.argument("json_file", type=click.Path(exists=True, dir_okay=False))
@click.pass_context
def import_prs(ctx: click.Context, json_file: str) -> None:
    """Import offline GitHub PR & review thread JSON (from `gh pr list --json ...`)."""
    eng, rctx = _open_engine(ctx)
    with eng:
        res = eng.import_prs(rctx, json_path=json_file)
    _emit(
        res,
        ctx.obj["as_json"],
        lambda r: (
            f"Imported {r['data']['imported']} PR record(s) with "
            f"{r['data']['file_links']} file link(s) from {r['data']['source']}"
        ),
    )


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
    _emit(
        res,
        ctx.obj["as_json"],
        lambda r: (
            f"Recorded decision: {r['data']['decision_path']} (wrote_file={r['data']['wrote_file']})\n\n"
            f"Paste into your git commit message:\n```\n{r['data']['lore_trailers']}\n```"
        ),
    )


def _strip_existing_hook_block(content: str, start_marker: str, end_marker: str) -> str:
    has_end_marker = end_marker in content
    new_lines: list[str] = []
    skipping = False
    for ln in content.splitlines(keepends=True):
        stripped = ln.strip()
        if stripped == start_marker:
            skipping = True
            continue
        if stripped == end_marker:
            skipping = False
            continue
        if skipping:
            if not has_end_marker and "sync --quiet" in ln:
                skipping = False
            continue
        new_lines.append(ln)
    return "".join(new_lines).rstrip()


def _upsert_hook_file(hook_path: Path, start_marker: str, end_marker: str, block: str) -> None:
    if not hook_path.exists():
        hook_path.write_text("#!/bin/sh\n\n" + block, encoding="utf-8")
    else:
        content = hook_path.read_text(encoding="utf-8", errors="ignore")
        if start_marker in content or end_marker in content:
            base = _strip_existing_hook_block(content, start_marker, end_marker)
            prefix = base + "\n\n" if base else "#!/bin/sh\n\n"
            hook_path.write_text(prefix + block, encoding="utf-8")
        else:
            hook_path.write_text(content.rstrip() + "\n\n" + block, encoding="utf-8")
    hook_path.chmod(hook_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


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
    from .git_miner import get_git_hooks_dir

    repo = Path(ctx.obj["repo"])
    hooks_dir = get_git_hooks_dir(repo)
    if hooks_dir is None:
        click.echo(f"ERROR: Not a git repository: {repo}", err=True)
        sys.exit(1)
    hooks_dir.mkdir(parents=True, exist_ok=True)

    lxp_bin = Path(sys.argv[0]).resolve()
    start_marker = "# lorexplore-incremental-sync"
    end_marker = "# end-lorexplore-incremental-sync"
    resolve_repo_line = f'_lxp_repo="$(git rev-parse --show-toplevel 2>/dev/null || printf \'%s\' "{repo}")"'
    cmd = (
        f'nohup "{lxp_bin}" --repo "$_lxp_repo" sync --quiet </dev/null >/dev/null 2>&1 &'
        if async_mode
        else f'"{lxp_bin}" --repo "$_lxp_repo" sync --quiet >/dev/null 2>&1 || true'
    )
    block = f"{start_marker}\n{resolve_repo_line}\n{cmd}\n{end_marker}\n"
    updated = ["post-commit", "post-merge", "post-checkout"]
    for hook_name in updated:
        _upsert_hook_file(hooks_dir / hook_name, start_marker, end_marker, block)

    mode_label = "async (nohup)" if async_mode else "sync (|| true)"
    click.echo(f"Installed lorexplore incremental hooks [{mode_label}]: {', '.join(updated)}")
