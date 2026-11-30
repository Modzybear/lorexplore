"""Deterministic citation/SHA verifier, GEPA textual feedback, and Pareto frontier engine.

Scores any agentic synthesis response (RepoExpert, DraftLore, TimelineNarrator)
against ground-truth repository state inside `LoreEngine` with $0.00 LLM judge cost,
emitting rich verifiable textual critiques for `dspy.GEPA` reflective evolution.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lorexplore.engine import LoreEngine

# Match repo-relative file paths (optionally with `:line` or `:start-end` / `#L10`)
_FILE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.[A-Za-z0-9]{1,8})(?::\d+(?:-\d+)?)?"
)
# Match backticked 7-40 char hex SHAs (including all-digit SHAs like `37524172`)
_BACKTICK_SHA_RE = re.compile(r"`([0-9a-f]{7,40})`")
# Match standalone unbackticked 7-40 char lowercase hex commit SHAs
_SHA_RE = re.compile(r"(?<![A-Fa-f0-9])([0-9a-f]{7,40})(?![A-Fa-f0-9])")


@dataclass(frozen=True)
class GroundingScore:
    citation_precision: float
    citation_recall: float
    citation_f1: float
    hallucinated_sha_rate: float
    hallucinated_path_rate: float
    grounded_paths: list[str] = field(default_factory=list)
    hallucinated_paths: list[str] = field(default_factory=list)
    grounded_shas: list[str] = field(default_factory=list)
    hallucinated_shas: list[str] = field(default_factory=list)
    missing_expected: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ParetoCandidate:
    run_id: str
    label: str
    retrieval_mode: str
    citation_f1: float
    total_tokens: int
    tool_calls: int
    wall_ms: float = 0.0
    hallucinated_sha_rate: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CrossRepoSplit:
    """Strict 3-way cross-repo split preventing GEPA prompt memorization."""

    train_repos: tuple[str, ...]
    val_repos: tuple[str, ...]
    blind_heldout_repos: tuple[str, ...]


class BudgetExceededError(RuntimeError):
    """Raised when an offline Tier B run exceeds its hard `--max-cost-usd` cap."""


class BudgetGuard:
    """Hard USD cost ceiling protecting API budgets during offline Tier B runs."""

    def __init__(self, max_cost_usd: float) -> None:
        if max_cost_usd < 0.0:
            raise ValueError("max_cost_usd must be >= 0.0")
        self.max_cost_usd = float(max_cost_usd)
        self.spent_usd = 0.0

    def record(self, delta_usd: float) -> None:
        if delta_usd < 0.0:
            raise ValueError("delta_usd must be >= 0.0")
        if self.spent_usd + delta_usd > self.max_cost_usd + 1e-12:
            raise BudgetExceededError(
                f"Tier B cost cap exceeded: spent=${self.spent_usd:.4f} + "
                f"${delta_usd:.4f} > max=${self.max_cost_usd:.4f}"
            )
        self.spent_usd += delta_usd


def validate_cross_repo_split(split: CrossRepoSplit) -> None:
    """Ensure train, validation, and blind held-out repositories are non-empty and disjoint."""
    if not split.train_repos or not split.val_repos or not split.blind_heldout_repos:
        raise ValueError("All three cross-repo splits (train, val, blind_heldout) must be non-empty.")

    def _norm_set(items: Sequence[str]) -> set[str]:
        return {str(Path(p).expanduser().resolve()) if "/" in p else p.strip().lower() for p in items}

    tr = _norm_set(split.train_repos)
    va = _norm_set(split.val_repos)
    bl = _norm_set(split.blind_heldout_repos)
    if tr & va:
        raise ValueError(f"Data leakage between train and val repos: {sorted(tr & va)}")
    if tr & bl:
        raise ValueError(f"Data leakage between train and blind_heldout repos: {sorted(tr & bl)}")
    if va & bl:
        raise ValueError(f"Data leakage between val and blind_heldout repos: {sorted(va & bl)}")


def extract_cited_paths(text: str) -> list[str]:
    """Extract unique cited repo-relative file paths from Markdown/prose output."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in _FILE_PATH_RE.finditer(text):
        p = m.group(1).strip().lstrip("./")
        if p.startswith(("http://", "https://")) or "://" in p:
            continue
        if p not in seen_set:
            seen_set.add(p)
            seen.append(p)
    return seen


def extract_cited_shas(text: str) -> list[str]:
    """Extract unique 7-40 char hex commit SHAs (backticked unconditionally; mixed hex in prose)."""
    seen: list[str] = []
    seen_set: set[str] = set()
    for m in _BACKTICK_SHA_RE.finditer(text):
        tok = m.group(1).lower()
        if tok not in seen_set:
            seen_set.add(tok)
            seen.append(tok)
    for m in _SHA_RE.finditer(text):
        tok = m.group(1).lower()
        # In unbackticked prose, require at least one digit AND one a-f letter to skip English/numbers
        if tok.isdigit() or tok.isalpha():
            continue
        if tok not in seen_set:
            seen_set.add(tok)
            seen.append(tok)
    return seen


def load_repo_ground_truth(
    repo_root: str | Path, *, db_path: str | Path | None = None
) -> tuple[set[str], set[str]]:
    """Load all known live + historical file paths and commit SHAs from LoreEngine."""
    with LoreEngine(repo_root, db_path=db_path, read_only=True) as eng:
        known_paths = set(eng.store.get_live_file_set())
        cur = eng.store.conn.cursor()
        cur.row_factory = None
        try:
            for (p,) in cur.execute("SELECT DISTINCT path FROM commit_files").fetchall():
                known_paths.add(str(p))
            for (p,) in cur.execute("SELECT DISTINCT path FROM docs").fetchall():
                known_paths.add(str(p))
        finally:
            cur.close()
        known_shas = eng.store.get_known_commit_shas()
    return known_paths, known_shas


def _sha_exists(candidate_sha: str, known_shas: set[str]) -> bool:
    low = candidate_sha.lower()
    return any(full.startswith(low) for full in known_shas)


def _score_expected_recall(
    expected_paths: Sequence[str],
    expected_shas: Sequence[str],
    grounded_paths: list[str],
    grounded_shas: list[str],
    total_grounded: int,
) -> tuple[float, list[str]]:
    missing: list[str] = []
    matched = 0
    for ep in expected_paths:
        if ep in grounded_paths:
            matched += 1
        else:
            missing.append(ep)
    for es in expected_shas:
        es_low = es.lower()
        if any(gs.startswith(es_low) or es_low.startswith(gs) for gs in grounded_shas):
            matched += 1
        else:
            missing.append(es)
    expected_total = len(expected_paths) + len(expected_shas)
    if expected_total > 0:
        return matched / expected_total, missing
    return (1.0 if total_grounded > 0 else 0.0), missing


def verify_grounded_citations(
    response_text: str,
    *,
    known_paths: set[str],
    known_shas: set[str],
    expected_paths: Sequence[str] = (),
    expected_shas: Sequence[str] = (),
) -> GroundingScore:
    """Deterministically score citation precision, recall, F1, and hallucination rates."""
    cited_paths = extract_cited_paths(response_text)
    cited_shas = extract_cited_shas(response_text)

    grounded_paths = [p for p in cited_paths if p in known_paths]
    hallucinated_paths = [p for p in cited_paths if p not in known_paths]
    grounded_shas = [s for s in cited_shas if _sha_exists(s, known_shas)]
    hallucinated_shas = [s for s in cited_shas if not _sha_exists(s, known_shas)]

    total_cited = len(cited_paths) + len(cited_shas)
    total_grounded = len(grounded_paths) + len(grounded_shas)
    if total_cited > 0:
        precision = total_grounded / total_cited
    else:
        precision = 1.0 if (not expected_paths and not expected_shas) else 0.0

    recall, missing = _score_expected_recall(
        expected_paths, expected_shas, grounded_paths, grounded_shas, total_grounded
    )
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    hall_sha_rate = (len(hallucinated_shas) / len(cited_shas)) if cited_shas else 0.0
    hall_path_rate = (len(hallucinated_paths) / len(cited_paths)) if cited_paths else 0.0

    return GroundingScore(
        citation_precision=round(precision, 4),
        citation_recall=round(recall, 4),
        citation_f1=round(f1, 4),
        hallucinated_sha_rate=round(hall_sha_rate, 4),
        hallucinated_path_rate=round(hall_path_rate, 4),
        grounded_paths=grounded_paths,
        hallucinated_paths=hallucinated_paths,
        grounded_shas=grounded_shas,
        hallucinated_shas=hallucinated_shas,
        missing_expected=missing,
    )


def build_gepa_feedback(
    score: GroundingScore,
    *,
    total_tokens: int,
    tool_calls: int,
    token_budget: int = 2500,
    tool_call_budget: int = 4,
) -> tuple[float, str]:
    """Compute scalar Pareto-friendly score + actionable textual diagnostics for GEPA."""
    critiques: list[str] = []
    if score.hallucinated_shas:
        critiques.append(
            f"Hallucinated commit SHA(s) not present in repo history: {score.hallucinated_shas}. "
            "Only cite SHAs returned verbatim by explain_why, search_history, or build_timeline."
        )
    if score.hallucinated_paths:
        critiques.append(
            f"Hallucinated file path(s) not present in repo: {score.hallucinated_paths}. "
            "Verify paths via locate or repo_map before citing."
        )
    if score.missing_expected:
        critiques.append(
            f"Missed ground-truth citation(s): {score.missing_expected}. "
            "Inspect co_change_impact or explain_why to capture coupled files and Lore commits."
        )
    if tool_calls > tool_call_budget:
        critiques.append(
            f"Excess tool round-trips ({tool_calls} > target {tool_call_budget}): "
            "batch targets in read_symbol and orient with repo_map/locate first."
        )
    if total_tokens > token_budget:
        critiques.append(
            f"Token burn exceeded budget ({total_tokens} > {token_budget}): "
            "request mode='skeleton' before mode='body' and pass explicit max_tokens."
        )

    # Penalize hallucinations and excess token/tool burn gently around Citation F1
    token_penalty = max(0.0, (total_tokens - token_budget) / max(1, token_budget)) * 0.15
    tool_penalty = max(0.0, (tool_calls - tool_call_budget) / max(1, tool_call_budget)) * 0.10
    hall_penalty = (score.hallucinated_sha_rate + score.hallucinated_path_rate) * 0.25
    composite = max(0.0, min(1.0, score.citation_f1 - token_penalty - tool_penalty - hall_penalty))

    feedback = (
        "All citations verified grounded within token and tool-call budgets."
        if not critiques
        else " ".join(critiques)
    )
    return round(composite, 4), feedback


def compute_pareto_frontier(candidates: Sequence[ParetoCandidate]) -> list[ParetoCandidate]:
    """Return non-dominated candidates maximizing citation_f1 and minimizing (total_tokens, tool_calls)."""
    frontier: list[ParetoCandidate] = []
    for cand in candidates:
        dominated = False
        for other in candidates:
            if other is cand:
                continue
            at_least_as_good = (
                other.citation_f1 >= cand.citation_f1
                and other.total_tokens <= cand.total_tokens
                and other.tool_calls <= cand.tool_calls
            )
            strictly_better = (
                other.citation_f1 > cand.citation_f1
                or other.total_tokens < cand.total_tokens
                or other.tool_calls < cand.tool_calls
            )
            if at_least_as_good and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(cand)
    return sorted(frontier, key=lambda c: (-c.citation_f1, c.total_tokens, c.tool_calls))


def render_pareto_markdown(candidates: Sequence[ParetoCandidate], frontier: Sequence[ParetoCandidate]) -> str:
    """Render a concise GitHub Markdown Pareto comparison table."""
    frontier_ids = {c.run_id for c in frontier}
    lines = [
        "# lorexplore Tier B Pareto Frontier (Citation F1 vs. Tokens & Tool Calls)",
        "",
        "| Run | Mode | Citation F1 | Total Tokens | Tool Calls | Halluc. SHA | Pareto |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :---: |",
    ]
    for c in sorted(candidates, key=lambda x: (-x.citation_f1, x.total_tokens)):
        star = "**FRONTIER**" if c.run_id in frontier_ids else "dominated"
        lines.append(
            f"| `{c.label}` | `{c.retrieval_mode}` | {c.citation_f1:.4f} | "
            f"{c.total_tokens} | {c.tool_calls} | {c.hallucinated_sha_rate * 100:.1f}% | {star} |"
        )
    return "\n".join(lines) + "\n"
