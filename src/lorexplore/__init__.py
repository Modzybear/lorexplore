"""lorexplore — Local-first codebase intelligence & git narrative engine."""

from __future__ import annotations

from typing import Any

__all__ = ["LoreEngine", "RequestContext", "__version__"]
__version__ = "0.1.0a1"


def __getattr__(name: str) -> Any:
    """Lazy package exports (PEP 562) to preserve <50 ms CLI & hook cold starts."""
    if name == "LoreEngine":
        from .engine import LoreEngine

        return LoreEngine
    if name == "RequestContext":
        from .models import RequestContext

        return RequestContext
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
