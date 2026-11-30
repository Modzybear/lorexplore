"""Zero-API-spend unit & dry-run tests for Gate 3 Tier B grounding & Pareto harness."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_TOOLS_ROOT = Path(__file__).resolve().parents[1]
if str(_TOOLS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TOOLS_ROOT))

from evals.tier_b.dspy_modules import build_gepa_metric  # noqa: E402
from evals.tier_b.metrics import (  # noqa: E402
    BudgetExceededError,
    BudgetGuard,
    CrossRepoSplit,
    ParetoCandidate,
    build_gepa_feedback,
    compute_pareto_frontier,
    render_pareto_markdown,
    validate_cross_repo_split,
    verify_grounded_citations,
)
from evals.tier_b.run_tier_b import (  # noqa: E402
    log_candidates_to_local_store,
    run_dry_pareto_benchmark,
)
from lorexplore.engine import LoreEngine  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=TierB Bot",
            "-c",
            "user.email=tierb@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


@pytest.fixture()
def tier_b_repo(tmp_path: Path) -> tuple[Path, Path, str]:
    repo = tmp_path / "tier_b_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    (repo / "src").mkdir()
    (repo / "src" / "guard.py").write_text(
        "def check_quota(count: int) -> bool:\n    return count <= 50\n", encoding="utf-8"
    )
    (repo / "ops").mkdir()
    (repo / "ops" / "limits.yml").write_text("cap: 50\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "feat: add bounded quota guard and limits\n\nDirective: Never exceed 50 request quota.",
    )
    sha = _git(repo, "rev-parse", "--short=8", "HEAD")

    db = tmp_path / "tier_b.db"
    with LoreEngine(repo, db_path=db) as eng:
        eng.sync(incremental=False)
    return repo, db, sha


def test_grounded_citation_verifier_and_gepa_feedback(tier_b_repo: tuple[Path, Path, str]) -> None:
    _repo, _db, sha = tier_b_repo
    known_paths = {"src/guard.py", "ops/limits.yml"}
    known_shas = {sha + "0123456789abcdef"}

    # Clean fully-grounded answer
    good = verify_grounded_citations(
        f"See `src/guard.py:1-2` and `ops/limits.yml` introduced in `{sha}`.",
        known_paths=known_paths,
        known_shas=known_shas,
        expected_paths=["src/guard.py", "ops/limits.yml"],
        expected_shas=[sha],
    )
    assert good.citation_f1 == 1.0
    assert good.hallucinated_sha_rate == 0.0
    assert good.hallucinated_path_rate == 0.0
    score_good, fb_good = build_gepa_feedback(good, total_tokens=800, tool_calls=2)
    assert score_good == 1.0
    assert "verified grounded" in fb_good

    # Hallucinated SHA + hallucinated path + missing companion + excess tool burn
    bad = verify_grounded_citations(
        "Check `src/guard.py` and fake `src/invented.py` from commit `dead1234`.",
        known_paths=known_paths,
        known_shas=known_shas,
        expected_paths=["src/guard.py", "ops/limits.yml"],
        expected_shas=[sha],
    )
    assert bad.hallucinated_sha_rate == 1.0
    assert bad.hallucinated_path_rate == 0.5
    assert "ops/limits.yml" in bad.missing_expected
    score_bad, fb_bad = build_gepa_feedback(bad, total_tokens=5000, tool_calls=9)
    assert score_bad < score_good
    assert "Hallucinated commit SHA" in fb_bad
    assert "Hallucinated file path" in fb_bad
    assert "Excess tool round-trips" in fb_bad


def test_pareto_frontier_dominance_and_cross_repo_split_guard() -> None:
    cands = [
        ParetoCandidate("r1", "lxp_high_acc", "lorexplore_mcp", 0.95, 1400, 3),
        ParetoCandidate("r2", "lxp_lean", "lorexplore_mcp", 0.85, 600, 1),
        ParetoCandidate("r3", "bare_dominated", "bare_shell", 0.70, 4500, 8),
    ]
    frontier = compute_pareto_frontier(cands)
    ids = [c.run_id for c in frontier]
    assert ids == ["r1", "r2"]
    assert "r3" not in ids
    md = render_pareto_markdown(cands, frontier)
    assert "**FRONTIER**" in md and "dominated" in md

    # Disjoint 3-way split passes
    validate_cross_repo_split(
        CrossRepoSplit(
            train_repos=("repo-a", "repo-b"),
            val_repos=("repo-c",),
            blind_heldout_repos=("repo-d",),
        )
    )
    # Overlapping split must raise ValueError (prevents prompt memorization)
    with pytest.raises(ValueError, match="Data leakage"):
        validate_cross_repo_split(
            CrossRepoSplit(
                train_repos=("repo-a", "repo-b"),
                val_repos=("repo-b",),
                blind_heldout_repos=("repo-d",),
            )
        )


def test_budget_guard_enforces_hard_usd_cap() -> None:
    guard = BudgetGuard(max_cost_usd=0.25)
    guard.record(0.10)
    guard.record(0.15)
    with pytest.raises(BudgetExceededError):
        guard.record(0.01)


def test_gepa_metric_and_dry_pareto_runner_end_to_end(
    tier_b_repo: tuple[Path, Path, str], tmp_path: Path
) -> None:
    repo, db, sha = tier_b_repo
    metric = build_gepa_metric(repo, db_path=db)
    ex = SimpleNamespace(expected_paths=["src/guard.py"], expected_shas=[sha])
    pred = SimpleNamespace(
        grounded_answer=f"Grounded in `src/guard.py` via `{sha}`.", total_tokens=500, tool_calls=2
    )
    out = metric(ex, pred)
    assert out["score"] == 1.0
    assert out["grounding"]["hallucinated_sha_rate"] == 0.0

    candidates, frontier = run_dry_pareto_benchmark(repo, target_path="src/guard.py", db_path=db)
    assert len(candidates) == 3
    assert any(c.retrieval_mode == "lorexplore_mcp" for c in frontier)
    assert all(c.run_id != "dry-bare-shell" for c in frontier)

    out_dir = tmp_path / "tier_b_out"
    storage = log_candidates_to_local_store(candidates, artifact_dir=out_dir, mlflow_db=out_dir / "mlflow.db")
    jsonl_p = Path(storage["jsonl"])
    assert jsonl_p.is_file()
    rows = [json.loads(line) for line in jsonl_p.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
