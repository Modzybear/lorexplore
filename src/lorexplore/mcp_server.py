"""Progressive-disclosure MCP server for lorexplore (official MIT `mcp` 2.3+ SDK).

Supports zero-daemon `stdio` (default, zero network sockets) and stateless local
`streamable-http` bound to 127.0.0.1 with DNS-rebinding Host/Origin enforcement.
In `--read-only` mode, `record_decision` is omitted (9 read-only tools vs 10).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, cast

import click
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from . import __version__
from .engine import LoreEngine
from .models import RequestContext

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def build_transport_security(host: str = "127.0.0.1", port: int = 8770) -> TransportSecuritySettings:
    """Build strict Host/Origin DNS-rebinding guards for local Streamable HTTP."""
    bare = host.strip("[]")
    if host in _LOOPBACK_HOSTS or bare in _LOOPBACK_HOSTS:
        hosts = sorted(
            {
                f"{host}:{port}",
                host,
                f"127.0.0.1:{port}",
                "127.0.0.1",
                f"localhost:{port}",
                "localhost",
                f"[::1]:{port}",
                "[::1]",
            }
        )
        origins = sorted(
            {
                f"http://{host}:{port}",
                f"http://127.0.0.1:{port}",
                f"http://localhost:{port}",
                f"http://[::1]:{port}",
            }
        )
    else:
        hosts = [f"{host}:{port}", host]
        origins = [f"http://{host}:{port}", f"https://{host}:{port}"]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


def create_mcp_server(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    read_only: bool = False,
    repo_id: str = "default",
) -> MCPServer:
    """Create a configured official `MCPServer` bound to a repository."""
    mcp = MCPServer(
        name="lorexplore",
        title="lorexplore",
        version=__version__,
        instructions=(
            "Local-first codebase intelligence & git narrative server. "
            "Use repo_map or locate first (never dump whole files), read_symbol to hydrate "
            "exact skeletons/bodies, explain_why for git archaeology & ADRs, and "
            "co_change_impact before editing files."
        ),
    )

    def _run(fn_name: str, **kwargs: Any) -> dict[str, Any]:
        # Always open, materialize result, and close SQLite connection synchronously
        # so no read transaction is ever held open across async MCP yields.
        ctx = RequestContext(repo_id=repo_id, actor="mcp", read_only=read_only)
        with LoreEngine(repo_root, db_path=db_path, read_only=read_only) as eng:
            return cast(dict[str, Any], getattr(eng, fn_name)(ctx, **kwargs))

    @mcp.tool()
    def repo_map(
        focus_paths: list[str] | None = None,
        query: str | None = None,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        """Personalized PageRank skeleton map of top files & signatures for turn-1 orientation.
        Example: repo_map(focus_paths=["src/auth"], max_tokens=1024)
        """
        return _run("repo_map", focus_paths=focus_paths, query=query, max_tokens=max_tokens)

    @mcp.tool()
    def locate(
        query: str,
        scope: str = "all",
        max_tokens: int = 800,
        cursor: str | None = None,
    ) -> dict[str, Any]:
        """RRF search across code symbols, git commits, and ADRs/Plans. scope: all|code|history|docs.
        Example: locate(query="token_bucket", scope="all", max_tokens=800)
        """
        return _run("locate", query=query, scope=scope, max_tokens=max_tokens, cursor=cursor)

    @mcp.tool()
    def read_symbol(
        targets: list[str],
        mode: str = "skeleton",
        context_lines: int = 0,
        max_tokens: int = 2000,
    ) -> dict[str, Any]:
        """Batch-read AST skeletons or exact bodies for symbol IDs, fqnames, paths, or path:start-end.
        Example: read_symbol(targets=["src/auth/policy.py"], mode="skeleton")
        """
        return _run(
            "read_symbol",
            targets=targets,
            mode=mode,
            context_lines=context_lines,
            max_tokens=max_tokens,
        )

    @mcp.tool()
    def trace_graph(
        target: str,
        direction: str = "both",
        depth: int = 2,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """N-hop static AST/import/test graph traversal labeled EXTRACTED vs HEURISTIC.
        direction: callers|callees|both|tests. Example: trace_graph(target="src/auth/policy.py", direction="callers")
        """
        return _run("trace_graph", target=target, direction=direction, depth=depth, max_tokens=max_tokens)

    @mcp.tool()
    def explain_why(
        target: str,
        line_range: str | None = None,
        max_commits: int = 8,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Git archaeology narrative card: Lore commits, fixes/reverts, linked ADRs/Plans (with supersession warnings), and top co-changed files.
        Example: explain_why(target="src/auth/policy.py")
        """
        return _run(
            "explain_why",
            target=target,
            line_range=line_range,
            max_commits=max_commits,
            max_tokens=max_tokens,
        )

    @mcp.tool()
    def co_change_impact(
        target: str = "working_tree",
        depth: int = 2,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Unified pre-edit blast radius: static AST callers + time-decayed git co-change coupling + linked Plans/ADRs.
        Example: co_change_impact(target="working_tree") or co_change_impact(target="src/api/server.py")
        """
        return _run("co_change_impact", target=target, depth=depth, max_tokens=max_tokens)

    @mcp.tool()
    def search_history(
        query: str,
        path_glob: str | None = None,
        only_fixes_or_reverts: bool = False,
        since: str | None = None,
        max_tokens: int = 1200,
    ) -> dict[str, Any]:
        """FTS5 search across non-squashed commits, Lore trailers, and Plans/ADRs.
        Example: search_history(query="TOKEN_TTL", only_fixes_or_reverts=True)
        """
        return _run(
            "search_history",
            query=query,
            path_glob=path_glob,
            only_fixes_or_reverts=only_fixes_or_reverts,
            since=since,
            max_tokens=max_tokens,
        )

    @mcp.tool()
    def audit_stale_docs(
        min_churn: int = 3,
        max_tokens: int = 1500,
    ) -> dict[str, Any]:
        """Flag ACTIVE Plans/ADRs whose referenced files were deleted or heavily churned since the doc was last updated.
        Example: audit_stale_docs(min_churn=3, max_tokens=1500)
        """
        return _run("audit_stale_docs", min_churn=min_churn, max_tokens=max_tokens)

    @mcp.tool()
    def build_timeline(
        target: str | None = None,
        since: str | None = None,
        max_commits: int = 25,
        max_tokens: int = 1800,
    ) -> dict[str, Any]:
        """Chronological SHA-anchored narrative feed (commits, PRs, Lore trailers, renames, symbol changes) for onboarding or milestone synthesis.
        Example: build_timeline(target="src/auth", since="30d")
        """
        return _run(
            "build_timeline",
            target=target,
            since=since,
            max_commits=max_commits,
            max_tokens=max_tokens,
        )

    if not read_only:

        @mcp.tool()
        def record_decision(
            title: str,
            rationale: str,
            affected_targets: list[str],
            rejected_alternatives: list[str] | None = None,
            supersedes_path: str | None = None,
            write_adr_file: bool = False,
        ) -> dict[str, Any]:
            """Record a bi-temporal architectural decision in SQLite (and optionally .lore/decisions/) and emit Lore git trailers."""
            return _run(
                "record_decision",
                title=title,
                rationale=rationale,
                affected_targets=affected_targets,
                rejected_alternatives=rejected_alternatives,
                supersedes_path=supersedes_path,
                write_adr_file=write_adr_file,
            )

    return mcp


def run_mcp_server(
    mcp: MCPServer,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8770,
) -> None:
    """Run an `MCPServer` over stdio (default) or stateless hardened Streamable HTTP."""
    if transport == "streamable-http":
        mcp.run(
            transport="streamable-http",
            host=host,
            port=port,
            stateless_http=True,
            transport_security=build_transport_security(host, port),
        )
    else:
        mcp.run(transport="stdio")


@click.command("serve")
@click.option(
    "--transport", type=click.Choice(["stdio", "streamable-http"]), default="stdio", show_default=True
)
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8770, show_default=True)
@click.pass_context
def serve_command(ctx: click.Context, transport: str, host: str, port: int) -> None:
    """Start the progressive-disclosure MCP server (official mcp SDK)."""
    mcp = create_mcp_server(ctx.obj["repo"], db_path=ctx.obj["db"], read_only=ctx.obj["read_only"])
    run_mcp_server(mcp, transport=transport, host=host, port=port)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the lorexplore MCP server (official mcp SDK).")
    parser.add_argument("--repo", default=".", help="Path to target git repository (default: .)")
    parser.add_argument("--db", default=None, help="Optional custom SQLite DB path")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for streamable-http")
    parser.add_argument("--port", type=int, default=8770, help="Bind port for streamable-http")
    parser.add_argument("--read-only", action="store_true", help="Disable record_decision & DB writes")
    args = parser.parse_args(argv)

    mcp = create_mcp_server(args.repo, db_path=args.db, read_only=args.read_only)
    run_mcp_server(mcp, transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
