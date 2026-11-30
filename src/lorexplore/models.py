"""Core domain models and universal progressive-disclosure response envelope."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

StatusType = Literal["ok", "empty", "error"]
FreshnessType = Literal["clean", "dirty_overlay"]


@dataclass(frozen=True)
class RequestContext:
    """Tenant/repo & authorization scope threaded through every engine call.

    In Tier 0 (local SQLite), actor defaults to 'local'.
    In Tier 2 (enterprise Postgres + OIDC), actor and allowed_repos map directly
    to verified IdP claims and PostgreSQL Row-Level Security (RLS) policies.
    """

    repo_id: str = "default"
    actor: str = "local"
    read_only: bool = False


@dataclass
class FileRecord:
    path: str
    lang: str
    content_sha: str
    loc: int = 0
    pagerank: float = 0.0
    is_test: bool = False


@dataclass
class SymbolRecord:
    file_path: str
    fqname: str
    name: str
    kind: str  # module, class, function, method, constant, section
    signature: str
    doc_summary: str
    start_line: int
    end_line: int
    ast_hash: str
    symbol_id: int | None = None


@dataclass
class EdgeRecord:
    src_fqname: str
    src_file_path: str
    dst_fqname: str
    kind: str  # CALLS, IMPORTS, INHERITS, TESTS
    confidence: str  # EXTRACTED, HEURISTIC, LSP


@dataclass
class CommitFileRecord:
    path: str
    op: str  # A, M, D, R
    added: int = 0
    deleted: int = 0
    old_path: str | None = None


@dataclass
class CommitSymbolRecord:
    path: str
    symbol_name: str
    op: str  # ADDED, DELETED, MODIFIED


@dataclass
class CommitRecord:
    sha: str
    parent_shas: list[str]
    author: str
    ts: int
    subject: str
    body: str
    trailers: dict[str, list[str]] = field(default_factory=dict)
    is_merge: bool = False
    is_fix: bool = False
    is_revert: bool = False
    pr_num: int | None = None
    files: list[CommitFileRecord] = field(default_factory=list)
    symbols: list[CommitSymbolRecord] = field(default_factory=list)


@dataclass
class DocRecord:
    path: str
    doc_type: str  # plan, adr, agents_md, skill, rfc, readme, decision
    title: str
    status: str = "ACTIVE"  # ACTIVE, DEFERRED, SUPERSEDED, DRAFT
    valid_from_sha: str | None = None
    superseded_by_path: str | None = None
    summary: str = ""
    body: str = ""
    updated_ts: int = 0
    doc_id: int | None = None


@dataclass
class DocLinkRecord:
    doc_path: str
    target_type: str  # file, symbol, commit, doc
    target_ref: str
    relation: str  # SPECIFIES, SUPERSEDES, REFERENCES


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token for code & markdown)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def make_response(
    status: StatusType,
    data: Any,
    *,
    freshness: FreshnessType = "clean",
    dirty_paths: Sequence[str] = (),
    truncated: bool = False,
    total_matches: int = 0,
    next_cursor: str | None = None,
    error_code: str | None = None,
    hint: str | None = None,
    budget_tokens: int | None = None,
    estimated_tokens: int | None = None,
) -> dict[str, Any]:
    """Build the standardized 3-way progressive-disclosure envelope."""
    payload: dict[str, Any] = {
        "status": status,
        "freshness": freshness,
        "total_matches": total_matches,
        "truncated": truncated,
        "next_cursor": next_cursor,
        "data": data,
    }
    if dirty_paths:
        payload["dirty_paths"] = list(dirty_paths[:20])
    if budget_tokens is not None:
        payload["budget_tokens"] = budget_tokens
    if estimated_tokens is not None:
        payload["estimated_tokens"] = estimated_tokens
    if error_code is not None:
        payload["error_code"] = error_code
    if hint is not None:
        payload["hint"] = hint
    return payload
