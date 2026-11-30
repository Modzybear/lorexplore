---
name: lorexplore
description: >-
  Use lorexplore (MCP or `lxp` CLI) for progressive-disclosure codebase
  orientation, git archaeology (`why`, `history`, `timeline`), pre-edit blast
  radius (`impact`, `trace`), and pre-commit/pre-push Lore trailer checks
  (`impact working_tree`, `draft-lore`, `stale`). Activate when exploring a
  repository, investigating why code exists, assessing change impact, or
  preparing commits and pull requests.
---

# lorexplore Workflow

Use `lorexplore` (`lxp`) to orient in bounded token hops, respect historical invariants before editing, and verify co-change companions and Lore trailers before committing.

## MCP vs. CLI Routing

- **Prefer MCP tools** (`repo_map`, `locate`, `read_symbol`, `trace_graph`, `explain_why`, `co_change_impact`, `search_history`, `audit_stale_docs`, `build_timeline`) when the connected `lorexplore` MCP server is serving the **current** repository.
- **Fall back to CLI** (`lxp --repo <repo_root> <cmd>`) when:
  - A global MCP server is pinned to a different repository, or
  - Running CLI-only commands (`status`, `sync`, `install-hooks`, `draft-lore`, `decide`, `init-skill`).
- **Verify index availability:** If a repository is not yet indexed, run:
  ```bash
  lxp --repo <repo_root> sync
  lxp --repo <repo_root> install-hooks
  ```

## 1. Orient Without Dumping Full Files

Progress from coarse maps to exact slices:

1. **Map top files & signatures:**
   - MCP: `repo_map(focus_paths=["src/"], max_tokens=1024)`
   - CLI: `lxp --repo <root> map --focus src/ --max-tokens 1024`
2. **Search across code, commits, and docs:**
   - MCP: `locate(query="<symbol or concept>", scope="all", max_tokens=800)`
   - CLI: `lxp --repo <root> locate "<symbol or concept>" --scope all`
3. **Read skeletons first, then targeted bodies:**
   - MCP: `read_symbol(targets=["path/to/file.py"], mode="skeleton")`
   - CLI: `lxp --repo <root> read path/to/file.py --mode skeleton`
   - Hydrate only the required symbol or line range (`path/to/file.py:40-95 --mode body`).
4. **Trace callers, callees, or tests:**
   - MCP: `trace_graph(target="path/to/file.py", direction="both", depth=2)`
   - CLI: `lxp --repo <root> trace path/to/file.py --direction both --depth 2`

## 2. Check History & Blast Radius Before Editing

Before modifying non-trivial code, check *why* it exists and *what* moves with it:

1. **Read git archaeology, Lore trailers, rename lineage, and linked ADRs:**
   - MCP: `explain_why(target="path/to/file.py")`
   - CLI: `lxp --repo <root> why path/to/file.py`
   - Honor any `Directive:` invariants and avoid re-introducing `Rejected:` approaches.
2. **Check static callers and temporal co-change companions:**
   - MCP: `co_change_impact(target="path/to/file.py")`
   - CLI: `lxp --repo <root> impact path/to/file.py`
3. **Investigate regressions, deleted symbols, or recent milestones:**
   - MCP: `search_history(query="<term>", only_fixes_or_reverts=True)` / `build_timeline(target="src/", since="30d")`
   - CLI: `lxp --repo <root> history "<term>" --fixes-only` / `lxp --repo <root> timeline --target src/ --since 30d`

## 3. Pre-Commit & Pre-Push Verification

Before committing or pushing a branch:

1. **Check blast radius of uncommitted edits:**
   - MCP: `co_change_impact(target="working_tree")`
   - CLI: `lxp --repo <root> impact working_tree`
   - Verify whether any flagged callers or high-coupling companion files (tests, configs, docs, sibling modules) also need updates.
2. **Draft Lore trailers and review missed companions / prior directives:**
   - Before staging: `lxp --repo <root> draft-lore --working-tree`
   - After staging: `lxp --repo <root> draft-lore`
   - Attach relevant trailers to non-trivial commits:
     ```text
     Plan: <plan-id-if-applicable>
     Directive: <durable invariant introduced or preserved>
     Rejected: <alternative considered and why it was rejected>
     Verified-By: <test or verification command>
     ```
3. **Check for drifted active docs or ADRs:**
   - MCP: `audit_stale_docs()`
   - CLI: `lxp --repo <root> stale`

## 4. Recording Architectural Decisions

- For durable design decisions, include `Directive:` and `Rejected:` trailers in the commit message (or run `lxp --repo <root> decide --title ... --rationale ... --target ...`).
- Preserve commit-by-commit archaeology when merging PRs (prefer standard merge commits over squash merges) so Lore trailers and co-change coupling remain accurate.
