# lorexplore (`lxp`)

Local-first codebase intelligence, git archaeology, temporal co-change coupling, and progressive-disclosure MCP/CLI engine.

Single SQLite WAL + FTS5 index per repository. Zero cloud services, zero LLM API calls required for indexing or retrieval, bounded token budgets, and real-time dirty working-tree overlay.

> **Status:** Alpha (`0.1.0a1`). CLI flags and MCP tool schemas may evolve before `0.1.0`.

## Why

Static AST search alone misses *why* code exists and which files silently break together. `lorexplore` joins four local layers into one queryable index:

1. **Structural AST & Call Graph:** Python stdlib `ast` (with error-tolerant `tree-sitter-python` fallback) + offline official Tree-sitter grammars for TypeScript/TSX, JavaScript, Go, Rust, and Bash.
2. **Git Archaeology & Temporal Coupling:** Non-squashed commit mining, Lore commit trailers (`Plan:`, `Directive:`, `Rejected:`), rename lineage (`git mv`), symbol-level diff tracking (`-U0`), and 90-day time-decayed co-change coupling (excluding bulk `>30`-file sweeps).
3. **Bi-Temporal Docs & ADRs:** Indexes Plans/ADRs/runbooks, resolves `Supersedes:` chains, and flags drifted docs whose referenced files were deleted or heavily churned.
4. **FTS5 + Personalized PageRank:** Acronym-safe BM25 + RRF search with live dirty working-tree overlay.

## Install

```bash
# Run without installing (alpha pre-release)
uvx --prerelease=allow lorexplore --help

# Or install locally from source
uv pip install -e ".[dev]"
```

## Quickstart

```bash
# 1. Build local index (~/.cache/lorexplore/<repo_hash>.db)
lxp sync

# 2. Keep index fresh automatically on commit, merge, and checkout
lxp install-hooks

# 3. Progressive-disclosure queries (add --json for machine output)
lxp map --focus src/auth --max-tokens 1024
lxp locate "token_bucket"
lxp read src/auth/policy.py --mode skeleton
lxp trace src/auth/policy.py --direction callers
lxp why src/auth/policy.py
lxp impact working_tree
lxp history "TOKEN_TTL" --fixes-only
lxp stale
lxp timeline --target src/auth --since 30d
lxp draft-lore
```

## MCP Server

Runs on the official MIT `mcp` SDK (`MCPServer`). Defaults to zero-socket `stdio`; `--read-only` opens SQLite read-only and omits `record_decision`.

```bash
# Recommended for IDE / agent clients
lxp --repo /path/to/repo --read-only serve

# Optional localhost-only stateless Streamable HTTP (DNS-rebinding protected)
lxp --repo /path/to/repo --read-only serve --transport streamable-http --host 127.0.0.1 --port 8770
```

### Tool Surface

| Tool | Purpose | Read-Only |
| :--- | :--- | :---: |
| `repo_map` | Personalized PageRank file/signature skeleton map | Yes |
| `locate` | RRF search across symbols, commits, and ADRs | Yes |
| `read_symbol` | Batch AST skeletons or exact line/symbol bodies | Yes |
| `trace_graph` | N-hop static callers, callees, imports, and tests | Yes |
| `explain_why` | Commits, Lore trailers, rename lineage, ADRs, and co-changes | Yes |
| `co_change_impact` | Pre-edit blast radius (static callers + temporal co-change) | Yes |
| `search_history` | FTS5 search over commits, Lore trailers, and ADRs | Yes |
| `audit_stale_docs` | Flags active docs with deleted or heavily churned file refs | Yes |
| `build_timeline` | Chronological SHA-anchored feed for onboarding or synthesis | Yes |
| `record_decision` | Records a bi-temporal decision and emits Lore trailers | No |

## Lore Commit Trailers

`lorexplore` indexes structured commit trailers automatically:

```text
Plan: Plan 02
Directive: Enforce token_bucket bounds; never re-enable legacy fixed fallback.
Rejected: Unbounded burst quota.
```

Generate a pre-commit draft from your staged diff with `lxp draft-lore`.

## Optional Extras

- **`lorexplore[polyglot]`**: Opt-in `tree-sitter-language-pack` for long-tail languages beyond the 6 offline core grammars.
- **`eval` dependency group**: Offline agentic evaluation & Pareto prompt optimization (`Inspect AI`, `DSPy` + `GEPA`, local SQLite `MLflow`).

## License

Dual-licensed under [MIT](LICENSES/MIT.txt) or [Apache-2.0](LICENSES/Apache-2.0.txt) (`MIT OR Apache-2.0`).
