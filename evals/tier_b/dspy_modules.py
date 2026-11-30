"""Optional DSPy 3.2+ & dspy.GEPA prompt-evolution modules for lorexplore Tier B.

Design invariants:
  1. Lazy-imports `dspy` and `gepa` strictly on demand (zero core dependency).
  2. Enforces Python < 3.15 guard before invoking `dspy.GEPA` (`gepa` requires <3.15).
  3. Declares THREE strictly distinct `dspy.Signature` subclasses
     (`RepoExpertSignature`, `DraftLoreSignature`, `TimelineNarratorSignature`)
     to avoid DSPy issue #9974 cross-stage reflective feedback contamination.
  4. Feeds deterministic verifiable critiques from `metrics.verify_grounded_citations`
     into GEPA rather than ungrounded LLM-judge scalar guesses.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .metrics import (
    build_gepa_feedback,
    load_repo_ground_truth,
    verify_grounded_citations,
)


def assert_gepa_python_supported() -> None:
    """Guard against DSPy silently substituting an inert GEPA class on Python 3.15+."""
    if sys.version_info >= (3, 15):
        raise RuntimeError(
            "dspy.GEPA requires Python < 3.15 (`gepa` wheel constraint). "
            "Run the optional `[eval]` environment on Python 3.11-3.14."
        )


def build_dspy_modules() -> dict[str, Any]:
    """Instantiate the three distinct DSPy module classes lazily when `[eval]` is installed."""
    try:
        import dspy
    except ImportError as exc:
        raise ImportError(
            "Optional `[eval]` dependencies are not installed. "
            "Run `uv sync --group eval` (Python 3.11-3.14) to enable DSPy + GEPA."
        ) from exc

    # Distinct Signature subclasses per stage to prevent DSPy #9974 attribution bleed
    class RepoExpertSignature(dspy.Signature):  # type: ignore[misc]
        """Answer repository archaeology questions using lorexplore MCP tools with verbatim file:line & SHA citations."""

        question: str = dspy.InputField(desc="Engineering or git archaeology question about the repository")
        tool_observations: str = dspy.InputField(
            desc="Bounded progressive-disclosure outputs from lorexplore"
        )
        grounded_answer: str = dspy.OutputField(
            desc="Concise answer citing only verified file paths and commit SHAs"
        )

    class DraftLoreSignature(dspy.Signature):  # type: ignore[misc]
        """Synthesize concise, non-redundant Lore commit trailers from a `lxp draft-lore --json` diff packet."""

        diff_packet_json: str = dspy.InputField(desc="Structured JSON output from `lxp draft-lore --json`")
        lore_trailers: str = dspy.OutputField(desc="Concise Plan:, Directive:, and Rejected: git trailers")

    class TimelineNarratorSignature(dspy.Signature):  # type: ignore[misc]
        """Produce a strictly SHA-anchored onboarding/milestone brief from `lxp timeline --json`."""

        timeline_json: str = dspy.InputField(
            desc="Chronological SHA-anchored feed from `lxp timeline --json`"
        )
        narrative_brief: str = dspy.OutputField(
            desc="Milestone narrative citing only verified commit SHAs and paths"
        )

    class RepoExpertModule(dspy.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.ChainOfThought(RepoExpertSignature)

        def forward(self, question: str, tool_observations: str) -> Any:
            return self.predict(question=question, tool_observations=tool_observations)

    class DraftLoreModule(dspy.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.Predict(DraftLoreSignature)

        def forward(self, diff_packet_json: str) -> Any:
            return self.predict(diff_packet_json=diff_packet_json)

    class TimelineNarratorModule(dspy.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.predict = dspy.ChainOfThought(TimelineNarratorSignature)

        def forward(self, timeline_json: str) -> Any:
            return self.predict(timeline_json=timeline_json)

    return {
        "RepoExpertSignature": RepoExpertSignature,
        "DraftLoreSignature": DraftLoreSignature,
        "TimelineNarratorSignature": TimelineNarratorSignature,
        "RepoExpertModule": RepoExpertModule,
        "DraftLoreModule": DraftLoreModule,
        "TimelineNarratorModule": TimelineNarratorModule,
    }


def build_gepa_metric(
    repo_root: str | Path,
    *,
    db_path: str | Path | None = None,
    token_budget: int = 2500,
    tool_call_budget: int = 4,
) -> Callable[..., dict[str, Any]]:
    """Build a deterministic GEPA feedback metric verifying citations against LoreEngine."""
    known_paths, known_shas = load_repo_ground_truth(repo_root, db_path=db_path)

    def _metric(
        example: Any,
        pred: Any,
        trace: Any = None,
        pred_name: str | None = None,
        pred_trace: Any = None,
    ) -> dict[str, Any]:
        _ = (trace, pred_name, pred_trace)
        text = str(
            getattr(pred, "grounded_answer", "")
            or getattr(pred, "narrative_brief", "")
            or getattr(pred, "lore_trailers", "")
            or pred
        )
        expected_paths = list(getattr(example, "expected_paths", ()) or ())
        expected_shas = list(getattr(example, "expected_shas", ()) or ())
        total_tokens = int(getattr(pred, "total_tokens", len(text) // 4))
        tool_calls = int(getattr(pred, "tool_calls", 2))

        gscore = verify_grounded_citations(
            text,
            known_paths=known_paths,
            known_shas=known_shas,
            expected_paths=expected_paths,
            expected_shas=expected_shas,
        )
        composite, feedback = build_gepa_feedback(
            gscore,
            total_tokens=total_tokens,
            tool_calls=tool_calls,
            token_budget=token_budget,
            tool_call_budget=tool_call_budget,
        )
        return {
            "score": composite,
            "feedback": feedback,
            "grounding": gscore.to_dict(),
        }

    return _metric
