"""Institutional docs, implementation plans & bi-temporal ADR supersession miner."""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

from .models import DocLinkRecord, DocRecord

_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)
_STATUS_RE = re.compile(r"^\*\*Status:\*\*\s*(.+?)\s*$|^Status:\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)
_SUPERSEDES_RE = re.compile(
    r"(?:supersedes|replaces)\s*:?\s*([A-Za-z0-9_./ -]+?)(?:\n|$|\)|,)", re.IGNORECASE
)
_SUPERSEDED_BY_RE = re.compile(r"superseded\s+by\s*:?\s*([A-Za-z0-9_./ -]+?)(?:\n|$|\)|,)", re.IGNORECASE)
_FILE_REF_RE = re.compile(r"`([A-Za-z0-9_./-]+\.(?:py|sh|md|yml|yaml|json|toml|ts|tsx|js|rs|go|sql))`")
_PLAN_NUM_RE = re.compile(r"(?:^|[^a-z0-9])plan[_\s-]*0?(\d{1,3})(?:[^0-9]|$)", re.IGNORECASE)


def classify_doc_type(rel_path: str) -> str | None:
    low = rel_path.lower()
    name = Path(low).name
    if not low.endswith(".md"):
        return None
    if name in ("agents.md", "gemini.md", "claude.md"):
        return "agents_md"
    if name == "skill.md":
        return "skill"
    if name == "readme.md":
        return "readme"
    if "/adr/" in low or low.startswith("adr/") or name.startswith("adr-") or name.startswith("adr_"):
        return "adr"
    if ".lore/decisions/" in low:
        return "decision"
    if "implementation_plans/" in low or "/plans/" in low or name.startswith("plan"):
        return "plan"
    if "/rfc/" in low or name.startswith("rfc"):
        return "rfc"
    if low.startswith("docs/"):
        return "doc"
    return None


def _detect_status(text: str) -> str:
    m = _STATUS_RE.search(text[:2500])
    raw = (m.group(1) or m.group(2)) if m else ""
    low = raw.lower()
    if "supersed" in low or "deprecated" in low or "obsolete" in low:
        return "SUPERSEDED"
    if _SUPERSEDED_BY_RE.search(text[:2000]):
        return "SUPERSEDED"
    if "approved" in low or "active" in low or "implemented" in low or "live" in low:
        return "ACTIVE"
    if "defer" in low:
        return "DEFERRED"
    if "draft" in low or "proposed" in low:
        return "DRAFT"
    return "ACTIVE"


def _extract_summary(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("---") or s.startswith("|") or s.startswith("```"):
            continue
        if s.startswith("**Status:") or s.startswith("**Date:"):
            continue
        lines.append(s)
        if len(" ".join(lines)) >= 240:
            break
    return " ".join(lines)[:280]


def mine_docs(
    repo_root: Path,
    candidate_paths: Sequence[str],
    known_files: set[str],
) -> tuple[list[DocRecord], list[DocLinkRecord], list[tuple[str, str]]]:
    """Parse institutional Markdown docs and extract bi-temporal supersession links.

    Returns (docs, doc_links, supersessions[(old_doc_path, new_doc_path)]).
    """
    docs: list[DocRecord] = []
    links: list[DocLinkRecord] = []
    supersessions: list[tuple[str, str]] = []

    # Map plan numbers (e.g., '26') -> doc paths for resolving "supersedes Plan 20"
    plan_index: dict[str, list[str]] = {}
    doc_paths: list[str] = []
    for rel in candidate_paths:
        dtype = classify_doc_type(rel)
        if dtype is None:
            continue
        doc_paths.append(rel)
        pm = _PLAN_NUM_RE.search(Path(rel).name)
        if pm:
            plan_index.setdefault(pm.group(1), []).append(rel)

    doc_path_set = set(doc_paths)
    basename_to_path: dict[str, str] = {Path(p).name: p for p in doc_paths}

    for rel in sorted(doc_paths):
        full = repo_root / rel
        if not full.is_file():
            continue
        try:
            text = full.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(text) > 512 * 1024:
            text = text[: 512 * 1024]

        dtype = classify_doc_type(rel) or "doc"
        tm = _TITLE_RE.search(text[:1500])
        title = tm.group(1).strip() if tm else Path(rel).stem
        status = _detect_status(text)
        summary = _extract_summary(text)
        updated_ts = int(full.stat().st_mtime)

        superseded_by_path: str | None = None
        sb = _SUPERSEDED_BY_RE.search(text[:2500])
        if sb:
            ref = sb.group(1).strip().strip("`")
            if ref in doc_path_set:
                superseded_by_path = ref
            elif ref in basename_to_path:
                superseded_by_path = basename_to_path[ref]
            else:
                pm = _PLAN_NUM_RE.search(ref)
                if pm and pm.group(1) in plan_index:
                    superseded_by_path = plan_index[pm.group(1)][0]

        docs.append(
            DocRecord(
                path=rel,
                doc_type=dtype,
                title=title[:180],
                status=status,
                superseded_by_path=superseded_by_path,
                summary=summary,
                body=text[:40_000],  # Bounded for FTS5 indexing
                updated_ts=updated_ts,
            )
        )

        # Extract "Supersedes: ..." bi-temporal links
        for sm in _SUPERSEDES_RE.finditer(text[:3000]):
            ref = sm.group(1).strip().strip("`")
            old_targets: list[str] = []
            if ref in doc_path_set:
                old_targets.append(ref)
            elif ref in basename_to_path:
                old_targets.append(basename_to_path[ref])
            else:
                pm = _PLAN_NUM_RE.search(ref)
                if pm and pm.group(1) in plan_index:
                    old_targets.extend(plan_index[pm.group(1)])
            for old_p in old_targets:
                if old_p != rel:
                    supersessions.append((old_p, rel))
                    links.append(
                        DocLinkRecord(
                            doc_path=rel,
                            target_type="doc",
                            target_ref=old_p,
                            relation="SUPERSEDES",
                        )
                    )

        # Extract referenced code/config files (including repo-relative paths that may have been deleted!)
        seen_refs: set[str] = set()
        for fm in _FILE_REF_RE.finditer(text):
            ref = fm.group(1).strip()
            if ref == rel or ref in seen_refs:
                continue
            # Exclude absolute OS paths & URLs when extracting repo-relative doc references
            looks_like_repo_path = "/" in ref and not ref.startswith(
                ("http", "/tmp", "/home", "/usr", "/etc", "/var")  # nosec B108  # noqa: S108
            )
            if (
                ref in known_files
                or looks_like_repo_path
                or any(f.endswith("/" + ref) or f == ref for f in known_files)
            ):
                seen_refs.add(ref)
                links.append(
                    DocLinkRecord(
                        doc_path=rel,
                        target_type="file",
                        target_ref=ref,
                        relation="SPECIFIES" if dtype in ("plan", "adr", "decision") else "REFERENCES",
                    )
                )
            if len(seen_refs) >= 60:
                break

    return docs, links, supersessions
