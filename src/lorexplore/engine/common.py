"""Shared helpers for LoreEngine: dates, token-budget packing, graph seeds, and badges."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..models import estimate_tokens
from ..parser import ParsedFile

_DIRTY_PARSE_CACHE: dict[tuple[str, int, int], ParsedFile] = {}
_DIRTY_PARSE_CACHE_MAX = 128


def fmt_date(ts: int) -> str:
    if not ts:
        return "unknown"
    return datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")


def parse_since_ts(since: str | None) -> int | None:
    if not since:
        return None
    s = since.strip()
    if s.isdigit():
        return int(s)
    m = re.match(r"^(\d+)([dwm])$", s.lower())
    if m:
        n = int(m.group(1))
        mult = {"d": 86400, "w": 7 * 86400, "m": 30 * 86400}[m.group(2)]
        return int(time.time()) - n * mult
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        return int(dt.timestamp())
    except ValueError:
        return None


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:48] or "decision"


def commit_badges(c: dict[str, Any], trailers: dict[str, Any], *, merge_first: bool = False) -> list[str]:
    badges: list[str] = []
    if merge_first and c.get("is_merge"):
        badges.append("MERGE")
    if c.get("is_revert"):
        badges.append("REVERT")
    if c.get("is_fix"):
        badges.append("FIX")
    if not merge_first and c.get("is_merge"):
        badges.append("MERGE")
    if trailers:
        badges.append("LORE")
    return badges


def pack_within_budget(
    items: Iterable[dict[str, Any]],
    *,
    used_tokens: int,
    max_tokens: int,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Greedily pack JSON-serializable dicts while keeping at least one item."""
    out: list[dict[str, Any]] = []
    truncated = False
    for item in items:
        cost = estimate_tokens(json.dumps(item))
        if used_tokens + cost > max_tokens and out:
            truncated = True
            break
        used_tokens += cost
        out.append(item)
    return out, used_tokens, truncated


def _rust_seeds(t_path: Path) -> list[str]:
    parts = list(t_path.with_suffix("").parts)
    if parts and parts[0] == "src":
        parts = parts[1:]
    if parts and parts[-1] in ("mod", "lib"):
        parts = parts[:-1]
    seeds: list[str] = []
    if parts:
        joined = "::".join(parts)
        seeds.extend([joined, f"crate::{joined}"])
    seeds.append(t_path.stem)
    return seeds


def normalize_graph_seeds(target: str) -> list[str]:
    """Expand a file/symbol target into language-appropriate graph lookup keys."""
    seeds = [target]
    t_path = Path(target)
    suffix = t_path.suffix
    if target.endswith(".py"):
        mod = target[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        seeds.extend([mod, t_path.stem])
    elif suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
        seeds.extend([target.rsplit(".", 1)[0], t_path.stem])
    elif suffix == ".go":
        seeds.append(target.rsplit(".", 1)[0])
        if str(t_path.parent) != ".":
            seeds.extend([str(t_path.parent).replace("\\", "/"), t_path.parent.name])
        seeds.append(t_path.stem)
    elif suffix == ".rs":
        seeds.extend(_rust_seeds(t_path))
    elif suffix in (".sh", ".bash"):
        seeds.extend([t_path.name, t_path.stem])
    return seeds
