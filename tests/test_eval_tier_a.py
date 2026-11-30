"""Portable, zero-API-spend Tier A evaluation CI regression tests for lorexplore."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

# Allow importing `evals.tier_a` cleanly from `tools/lorexplore/`
_EVALS_ROOT = Path(__file__).resolve().parents[1]
if str(_EVALS_ROOT) not in sys.path:
    sys.path.insert(0, str(_EVALS_ROOT))

from evals.tier_a import (  # noqa: E402
    EvalCase,
    check_thresholds,
    evaluate_suite,
    load_eval_cases,
    render_markdown,
)
from lorexplore.engine import LoreEngine  # noqa: E402


def _git(repo: Path, *args: str, date_iso: str | None = None) -> None:
    import os

    env = dict(os.environ)
    if date_iso:
        env["GIT_AUTHOR_DATE"] = date_iso
        env["GIT_COMMITTER_DATE"] = date_iso
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Eval Bot",
            "-c",
            "user.email=eval@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )


@pytest.fixture()
def eval_fixture_repo(tmp_path: Path) -> tuple[Path, Path]:
    """Build a deterministic multi-bucket Git repository & indexed SQLite DB."""
    repo = tmp_path / "fixture_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    # Commit 1: Core engine + config + decoy docs + Plan 01
    (repo / "core").mkdir()
    (repo / "core" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "core" / "limiter.py").write_text(
        '''"""Core bounded rate limiter."""

MAX_BURST = 100.0


def evaluate_rate_guard(tokens: float) -> bool:
    """Reject requests exceeding burst budget."""
    return tokens <= MAX_BURST


def legacy_basic_fallback() -> bool:
    """Deprecated fallback slated for deletion."""
    return True
''',
        encoding="utf-8",
    )
    (repo / "core" / "jwt_auth.py").write_text(
        '''"""JSON Web Token (JWT) session validator."""


def verify_jwt_scope(scope: str) -> str:
    return "READ" if scope else "NONE"
''',
        encoding="utf-8",
    )
    (repo / "core" / "regex_helper.py").write_text(
        '''"""Regular expression compiler helper utilities."""


def compile_regex_pattern(pat: str) -> str:
    return pat
''',
        encoding="utf-8",
    )
    (repo / "ops").mkdir()
    (repo / "ops" / "policy.yml").write_text("mode: token_bucket\nmax_burst: 100\n", encoding="utf-8")
    (repo / "docs").mkdir()
    (repo / "docs" / "astronomy_notes.md").write_text(
        "# Astronomy Notes\n\nUnrelated astronomy reference notes.\n", encoding="utf-8"
    )
    (repo / "docs" / "plan01_rate_guard.md").write_text(
        "# Plan 01: Rate Guard\n\n**Status:** ACTIVE\n\nGoverns `core/limiter.py` and `ops/policy.yml`.\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "feat: initial rate guard, jwt auth, and plan01",
        date_iso="2026-11-20T10:00:00Z",
    )

    # Commit 2: Coupled change to core/limiter.py + ops/policy.yml + tests + Lore trailers
    (repo / "tests").mkdir()
    (repo / "tests" / "test_limiter.py").write_text(
        """from core.limiter import evaluate_rate_guard


def test_ast_purity_check():
    assert evaluate_rate_guard(10.0) is True
""",
        encoding="utf-8",
    )
    (repo / "core" / "old_companion.py").write_text("FLAG = 1\n", encoding="utf-8")
    (repo / "core" / "limiter.py").write_text(
        '''"""Core bounded rate limiter (token_bucket)."""

MAX_BURST = 75.0


def evaluate_rate_guard(tokens: float) -> bool:
    """Reject requests exceeding burst budget."""
    return tokens <= MAX_BURST


def legacy_basic_fallback() -> bool:
    """Deprecated fallback slated for deletion."""
    return True
''',
        encoding="utf-8",
    )
    (repo / "ops" / "policy.yml").write_text("mode: token_bucket\nmax_burst: 75\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(
        repo,
        "commit",
        "-m",
        "fix(limiter): tighten MAX_BURST for token_bucket (#42)\n\n"
        "Plan: Plan 01\n"
        "Directive: Always enforce token_bucket burst limit; never re-enable legacy basic fallback.\n"
        "Rejected: Unbounded burst quota.",
        date_iso="2026-11-21T10:00:00Z",
    )

    # Commit 3: Delete legacy_basic_fallback & old_companion.py under a vague commit message
    (repo / "core" / "limiter.py").write_text(
        '''"""Core bounded rate limiter (token_bucket)."""

MAX_BURST = 75.0


def evaluate_rate_guard(tokens: float) -> bool:
    """Reject requests exceeding burst budget."""
    return tokens <= MAX_BURST
''',
        encoding="utf-8",
    )
    (repo / "core" / "old_companion.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "chore: routine cleanup", date_iso="2026-11-22T10:00:00Z")

    # Commit 4: Rename core/limiter.py -> core/limiter_v2.py (causes Plan 01 drift + rename lineage)
    _git(repo, "mv", "core/limiter.py", "core/limiter_v2.py")
    (repo / "tests" / "test_limiter.py").write_text(
        """from core.limiter_v2 import evaluate_rate_guard


def test_ast_purity_check():
    assert evaluate_rate_guard(10.0) is True
""",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(
        repo,
        "commit",
        "-m",
        "refactor: rename core/limiter.py to core/limiter_v2.py",
        date_iso="2026-11-23T10:00:00Z",
    )

    db = tmp_path / "eval_fixture.db"
    with LoreEngine(repo, db_path=db) as eng:
        res = eng.sync(incremental=False)
        assert res["status"] == "ok"

    return repo, db


def test_portable_tier_a_regression_gate(eval_fixture_repo: tuple[Path, Path], tmp_path: Path) -> None:
    repo, db = eval_fixture_repo
    dataset_file = tmp_path / "portable_golden.jsonl"
    cases_raw = [
        {
            "id": "p-01",
            "bucket": "symbol_pinpoint",
            "tool": "locate",
            "params": {"query": "ast purity", "scope": "code", "max_tokens": 800},
            "expected_any": ["test_ast_purity_check"],
            "must_not_match": ["astronomy"],
        },
        {
            "id": "p-02",
            "bucket": "symbol_pinpoint",
            "tool": "locate",
            "params": {"query": "jwt scope", "scope": "code", "max_tokens": 800},
            "expected_any": ["verify_jwt_scope", "core/jwt_auth.py"],
            "must_not_match": ["regex_helper"],
        },
        {
            "id": "p-03",
            "bucket": "symbol_pinpoint",
            "tool": "locate",
            "params": {"query": "evaluate_rate_guard", "scope": "code", "max_tokens": 800},
            "expected_any": ["core/limiter_v2.py"],
        },
        {
            "id": "p-04",
            "bucket": "git_archaeology",
            "tool": "search_history",
            "params": {"query": "token_bucket", "only_fixes_or_reverts": True, "max_tokens": 1200},
            "expected_any": ["tighten MAX_BURST"],
        },
        {
            "id": "p-05",
            "bucket": "git_archaeology",
            "tool": "search_history",
            "params": {"query": "legacy_basic_fallback", "max_tokens": 1200},
            "expected_any": ["chore: routine cleanup"],
        },
        {
            "id": "p-06",
            "bucket": "refactor_lineage",
            "tool": "explain_why",
            "params": {"target": "core/limiter_v2.py", "max_commits": 8, "max_tokens": 1500},
            "expected_any": ["tighten MAX_BURST"],
            "expected_lineage": ["core/limiter_v2.py", "core/limiter.py"],
            "require_lore_trailer": "Directive",
        },
        {
            "id": "p-07",
            "bucket": "blast_radius",
            "tool": "co_change_impact",
            "params": {"target": "core/limiter_v2.py", "depth": 2, "max_tokens": 1500},
            "expected_any": ["ops/policy.yml"],
            "expected_all": ["ops/policy.yml", "tests/test_limiter.py"],
            "must_not_match": ["core/old_companion.py"],
        },
        {
            "id": "p-08",
            "bucket": "blast_radius",
            "tool": "trace_graph",
            "params": {"target": "core/limiter_v2.py", "direction": "tests", "depth": 2, "max_tokens": 1200},
            "expected_any": ["tests/test_limiter.py"],
        },
        {
            "id": "p-09",
            "bucket": "stale_audit",
            "tool": "audit_stale_docs",
            "params": {"min_churn": 1, "max_tokens": 1500},
            "expected_any": ["docs/plan01_rate_guard.md"],
            "expected_all": ["core/limiter.py"],
        },
        {
            "id": "p-10",
            "bucket": "stale_audit",
            "tool": "build_timeline",
            "params": {"target": "core/", "max_commits": 10, "max_tokens": 1800},
            "expected_any": ["initial rate guard"],
            "expected_all": ["initial rate guard", "tighten MAX_BURST", "rename core/limiter.py"],
            "require_lore_trailer": "Directive",
        },
        {
            "id": "p-11",
            "bucket": "stale_audit",
            "tool": "repo_map",
            "params": {"focus_paths": ["core/"], "max_tokens": 600},
            "expected_any": ["core/"],
        },
    ]
    dataset_file.write_text("\n".join(json.dumps(c) for c in cases_raw) + "\n", encoding="utf-8")

    cases = load_eval_cases(dataset_file)
    report = evaluate_suite(repo, cases, db_path=db, read_only=True, trials=3, dataset_label="portable")

    # Dedicated `perf-and-mem-gate` enforces strict 50 ms p95 on uninstrumented POSIX runs;
    # Windows `git.exe` spawn and coverage tracing (sys.gettrace or PEP 669 sys.monitoring)
    # add ~25-40 ms per query on CI VMs.
    cov_active = sys.gettrace() is not None or (
        hasattr(sys, "monitoring") and sys.monitoring.get_tool(sys.monitoring.COVERAGE_ID) is not None
    )
    max_p95_ms = 120.0 if (sys.platform == "win32" or cov_active) else 50.0
    violations = check_thresholds(
        report,
        min_hit1=0.90,
        min_mrr=0.95,
        min_recall5=0.95,
        max_decoy_rate=0.0,
        max_p95_ms=max_p95_ms,
        max_rss_mb=150.0,
    )
    assert violations == [], f"Tier A regression violations: {violations}\n{render_markdown(report)}"
    assert report.decoy_leakage_rate == 0.0
    assert report.budget_compliance_rate == 1.0
    assert "# lorexplore Tier A Deterministic Eval" in render_markdown(report)


def test_tier_a_gate_catches_decoy_leak_and_missed_target(eval_fixture_repo: tuple[Path, Path]) -> None:
    repo, db = eval_fixture_repo
    failing_cases = [
        EvalCase(
            id="neg-01",
            bucket="symbol_pinpoint",
            tool="locate",
            params={"query": "evaluate_rate_guard", "scope": "code"},
            expected_any=["completely_nonexistent_symbol_xyz"],
            must_not_match=["limiter_v2.py"],  # Deliberately triggers decoy leak
        )
    ]
    report = evaluate_suite(repo, failing_cases, db_path=db, read_only=True, trials=1)
    violations = check_thresholds(report, min_hit1=0.85, min_mrr=0.90, max_decoy_rate=0.0)
    assert any("Hit@1" in v for v in violations)
    assert any("Decoy-Leakage" in v for v in violations)
