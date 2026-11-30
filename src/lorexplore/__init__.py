"""lorexplore — Local-first codebase intelligence & git narrative engine."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import Any

__all__ = ["LoreEngine", "RequestContext", "__version__"]


def _resolve_version() -> str:
    try:
        return _dist_version("lorexplore")
    except PackageNotFoundError:
        return "0.0.0.dev0"


__version__: str = _resolve_version()


def __getattr__(name: str) -> Any:
    """Lazy package exports (PEP 562) to preserve <50 ms CLI & hook cold starts."""
    if name == "LoreEngine":
        from .engine import LoreEngine

        return LoreEngine
    if name == "RequestContext":
        from .models import RequestContext

        return RequestContext
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
