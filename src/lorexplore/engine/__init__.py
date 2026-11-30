"""High-level LoreEngine orchestrating incremental sync, dirty-tree overlay,
and all progressive-disclosure codebase intelligence tools.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..store import SQLiteStore, default_db_path
from .code_mixin import _CodeQueryMixin
from .common import _DIRTY_PARSE_CACHE, fmt_date, parse_since_ts, slugify
from .governance_mixin import _GovernanceMixin
from .history_mixin import _HistoryQueryMixin
from .sync_mixin import EdgeTuple, _SyncMixin

__all__ = [
    "_DIRTY_PARSE_CACHE",
    "LoreEngine",
    "fmt_date",
    "parse_since_ts",
    "slugify",
]


class LoreEngine(_SyncMixin, _CodeQueryMixin, _HistoryQueryMixin, _GovernanceMixin):
    """Repo-agnostic local-first codebase intelligence & git archaeology engine."""

    def __init__(
        self,
        repo_root: str | Path,
        *,
        db_path: str | Path | None = None,
        read_only: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.db_path = Path(db_path).expanduser().resolve() if db_path else default_db_path(self.repo_root)
        self.read_only = read_only
        self.store = SQLiteStore(self.db_path, read_only=read_only)
        self._edge_tuples_cache: dict[str, list[EdgeTuple]] = {}
        self._edge_index_cache: dict[str, tuple[dict[str, list[EdgeTuple]], dict[str, list[EdgeTuple]]]] = {}
        if not read_only:
            self.store.init_schema()

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> LoreEngine:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
