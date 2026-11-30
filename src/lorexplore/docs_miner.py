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
    if "/adr/" in low or low.startswith("adr/") or name.startswith(("adr-", "adr_")):
        return "adr"
    if ".lore/decisions/" in low:
        return "decision"
    if "implementation_plans/" in low or "/plans/" in low or name.startswith("plan"):
        return "plan"
    if "/rfc/" in low or name.startswith("rfc"):
        return "rfc"
    return "doc" if low.startswith("docs/") else None


def _detect_status(text: str) -> str:
    m = _STATUS_RE.search(text[:2500])
    low = ((m.group(1) or m.group(2)) if m else "").lower()
    if any(k in low for k in ("supersed", "deprecated", "obsolete")) or _SUPERSEDED_BY_RE.search(text[:2000]):
        return "SUPERSEDED"
    if any(k in low for k in ("approved", "active", "implemented", "live")):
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
        if not s or s.startswith(("#", "---", "|", "```", "**Status:", "**Date:")):
            continue
        lines.append(s)
        if len(" ".join(lines)) >= 240:
            break
    return " ".join(lines)[:280]


def _resolve_doc_targets(
    ref: str,
    doc_path_set: set[str],
    basename_to_path: dict[str, str],
    plan_index: dict[str, list[str]],
) -> list[str]:
    cleaned = ref.strip().strip("`")
    if cleaned in doc_path_set:
        return [cleaned]
    if cleaned in basename_to_path:
        return [basename_to_path[cleaned]]
    pm = _PLAN_NUM_RE.search(cleaned)
    if pm and pm.group(1) in plan_index:
        return list(plan_index[pm.group(1)])
    return []


def _extract_supersessions(
    rel: str,
    text: str,
    doc_path_set: set[str],
    basename_to_path: dict[str, str],
    plan_index: dict[str, list[str]],
) -> tuple[list[tuple[str, str]], list[DocLinkRecord]]:
    supersessions: list[tuple[str, str]] = []
    links: list[DocLinkRecord] = []
    for sm in _SUPERSEDES_RE.finditer(text[:3000]):
        for old_p in _resolve_doc_targets(sm.group(1), doc_path_set, basename_to_path, plan_index):
            if old_p != rel:
                supersessions.append((old_p, rel))
                links.append(
                    DocLinkRecord(doc_path=rel, target_type="doc", target_ref=old_p, relation="SUPERSEDES")
                )
    return supersessions, links


def _extract_file_links(rel: str, dtype: str, text: str, known_files: set[str]) -> list[DocLinkRecord]:
    links: list[DocLinkRecord] = []
    seen_refs: set[str] = set()
    relation = "SPECIFIES" if dtype in ("plan", "adr", "decision") else "REFERENCES"
    for fm in _FILE_REF_RE.finditer(text):
        ref = fm.group(1).strip()
        if ref == rel or ref in seen_refs:
            continue
        looks_like_repo_path = "/" in ref and not ref.startswith(
            ("http", "/tmp", "/home", "/usr", "/etc", "/var")  # nosec B108  # noqa: S108
        )
        if (
            ref in known_files
            or looks_like_repo_path
            or any(f.endswith("/" + ref) or f == ref for f in known_files)
        ):
            seen_refs.add(ref)
            links.append(DocLinkRecord(doc_path=rel, target_type="file", target_ref=ref, relation=relation))
        if len(seen_refs) >= 60:
            break
    return links


def _mine_single_doc(
    repo_root: Path,
    rel: str,
    doc_path_set: set[str],
    basename_to_path: dict[str, str],
    plan_index: dict[str, list[str]],
    known_files: set[str],
) -> tuple[DocRecord, list[DocLinkRecord], list[tuple[str, str]]] | None:
    full = repo_root / rel
    if not full.is_file():
        return None
    try:
        text = full.read_text(encoding="utf-8", errors="ignore")[: 512 * 1024]
    except OSError:
        return None

    dtype = classify_doc_type(rel) or "doc"
    tm = _TITLE_RE.search(text[:1500])
    sb = _SUPERSEDED_BY_RE.search(text[:2500])
    sup_targets = _resolve_doc_targets(sb.group(1), doc_path_set, basename_to_path, plan_index) if sb else []
    record = DocRecord(
        path=rel,
        doc_type=dtype,
        title=(tm.group(1).strip() if tm else Path(rel).stem)[:180],
        status=_detect_status(text),
        superseded_by_path=sup_targets[0] if sup_targets else None,
        summary=_extract_summary(text),
        body=text[:40_000],
        updated_ts=int(full.stat().st_mtime),
    )
    doc_sups, sup_links = _extract_supersessions(rel, text, doc_path_set, basename_to_path, plan_index)
    file_links = _extract_file_links(rel, dtype, text, known_files)
    return record, [*sup_links, *file_links], doc_sups


def mine_docs(
    repo_root: Path,
    candidate_paths: Sequence[str],
    known_files: set[str],
) -> tuple[list[DocRecord], list[DocLinkRecord], list[tuple[str, str]]]:
    """Parse institutional Markdown docs and extract bi-temporal supersession links.

    Returns (docs, doc_links, supersessions[(old_doc_path, new_doc_path)]).
    """
    plan_index: dict[str, list[str]] = {}
    doc_paths: list[str] = []
    for rel in candidate_paths:
        if classify_doc_type(rel) is None:
            continue
        doc_paths.append(rel)
        pm = _PLAN_NUM_RE.search(Path(rel).name)
        if pm:
            plan_index.setdefault(pm.group(1), []).append(rel)

    doc_path_set = set(doc_paths)
    basename_to_path = {Path(p).name: p for p in doc_paths}
    docs: list[DocRecord] = []
    links: list[DocLinkRecord] = []
    supersessions: list[tuple[str, str]] = []

    for rel in sorted(doc_paths):
        mined = _mine_single_doc(repo_root, rel, doc_path_set, basename_to_path, plan_index, known_files)
        if mined is None:
            continue
        rec, doc_links, doc_sups = mined
        docs.append(rec)
        links.extend(doc_links)
        supersessions.extend(doc_sups)

    return docs, links, supersessions
