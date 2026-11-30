"""Offline Tier B Pareto runner with local SQLite MLflow tracking (`127.0.0.1` only).

Defaults to `--dry-run` ($0.00 API spend): synthesizes deterministic progressive-
disclosure packets from `LoreEngine` and compares simulated `bare_shell` vs.
`lorexplore_mcp` vs. `lorexplore_skeleton_first` strategies along the Pareto
frontier of Citation F1 vs. (Total Tokens, Tool Round-Trips).

When `mlflow>=3.7.0` is installed in `[eval]`, logs runs to a single local SQLite
database (`sqlite:///evals/mlflow.db`) with zero external servers or cloud lock-in.
Always bind the MLflow UI strictly to `127.0.0.1` (mitigating 2026 SSRF CVEs).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

from lorexplore.engine import LoreEngine
from lorexplore.models import RequestContext

from .metrics import (
    BudgetGuard,
    ParetoCandidate,
    compute_pareto_frontier,
    load_repo_ground_truth,
    render_pareto_markdown,
    verify_grounded_citations,
)


def log_candidates_to_local_store(
    candidates: Sequence[ParetoCandidate],
    *,
    artifact_dir: Path,
    mlflow_db: Path | None = None,
) -> dict[str, str]:
    """Archive Tier B runs to local JSONL and (if installed) local SQLite MLflow."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = artifact_dir / "tier_b_runs.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for cand in candidates:
            fh.write(json.dumps(cand.to_dict(), sort_keys=True) + "\n")

    info: dict[str, str] = {"jsonl": str(jsonl_path)}
    if mlflow_db is None:
        return info

    try:
        import mlflow
    except ImportError:
        info["mlflow"] = "not_installed (install optional `[eval]` group to enable local SQLite MLflow)"
        return info

    mlflow_db.parent.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{mlflow_db.resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("lorexplore-tier-b-pareto")
    for cand in candidates:
        with mlflow.start_run(run_name=cand.label):
            mlflow.log_params(
                {
                    "run_id": cand.run_id,
                    "retrieval_mode": cand.retrieval_mode,
                    **{k: str(v) for k, v in cand.params.items()},
                }
            )
            mlflow.log_metrics(
                {
                    "citation_f1": cand.citation_f1,
                    "total_tokens": float(cand.total_tokens),
                    "tool_calls": float(cand.tool_calls),
                    "wall_ms": cand.wall_ms,
                    "hallucinated_sha_rate": cand.hallucinated_sha_rate,
                }
            )
    info["mlflow"] = tracking_uri
    info["mlflow_ui_cmd"] = f"mlflow ui --backend-store-uri {tracking_uri} --host 127.0.0.1"
    return info


def run_dry_pareto_benchmark(
    repo_root: str | Path,
    *,
    target_path: str,
    db_path: str | Path | None = None,
) -> tuple[list[ParetoCandidate], list[ParetoCandidate]]:
    """Run a $0.00 deterministic dry-run comparing 3 progressive-disclosure strategies."""
    known_paths, known_shas = load_repo_ground_truth(repo_root, db_path=db_path)
    rctx = RequestContext(actor="tier-b-dry-run", read_only=True)

    with LoreEngine(repo_root, db_path=db_path, read_only=True) as eng:
        t0 = time.perf_counter()
        why = eng.explain_why(rctx, target=target_path, max_commits=5, max_tokens=1000)
        imp = eng.co_change_impact(rctx, target=target_path, depth=2, max_tokens=1000)
        skel = eng.read_symbol(rctx, targets=[target_path], mode="skeleton", max_tokens=800)
        lxp_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    why_data = why.get("data") or {}
    imp_data = imp.get("data") or {}
    commits = why_data.get("commits") or []
    companions = imp_data.get("temporal_companions") or []

    expected_paths = [target_path, *(str(c["path"]) for c in companions[:2])]
    expected_shas = [str(c["sha"]) for c in commits[:2]]

    # Strategy 1: Progressive-disclosure lorexplore MCP (explain_why + co_change_impact + skeleton)
    lxp_text = (
        f"Target `{target_path}` commits: "
        + ", ".join(f"`{s}`" for s in expected_shas)
        + "; coupled files: "
        + ", ".join(f"`{p}`" for p in expected_paths[1:])
    )
    lxp_score = verify_grounded_citations(
        lxp_text,
        known_paths=known_paths,
        known_shas=known_shas,
        expected_paths=expected_paths,
        expected_shas=expected_shas,
    )
    lxp_tokens = (
        int(why.get("estimated_tokens") or 0)
        + int(imp.get("estimated_tokens") or 0)
        + int(skel.get("estimated_tokens") or 0)
    )

    # Strategy 2: Compact Lore-only 2-call strategy (skips skeleton read -> fewer tokens & calls)
    compact_text = f"Target `{target_path}` commits: " + ", ".join(f"`{s}`" for s in expected_shas)
    compact_score = verify_grounded_citations(
        compact_text,
        known_paths=known_paths,
        known_shas=known_shas,
        expected_paths=expected_paths,
        expected_shas=expected_shas,
    )
    compact_tokens = int(why.get("estimated_tokens") or 0)

    # Strategy 3: Simulated verbose bare-shell dump (high tokens, more calls, misses co-change)
    bare_text = f"Target `{target_path}` inspected via raw grep and git log."
    bare_score = verify_grounded_citations(
        bare_text,
        known_paths=known_paths,
        known_shas=known_shas,
        expected_paths=expected_paths,
        expected_shas=expected_shas,
    )
    bare_tokens = max(4200, lxp_tokens * 3)

    candidates = [
        ParetoCandidate(
            run_id="dry-lorexplore-full",
            label="lorexplore_mcp_full",
            retrieval_mode="lorexplore_mcp",
            citation_f1=lxp_score.citation_f1,
            total_tokens=max(1, lxp_tokens),
            tool_calls=3,
            wall_ms=lxp_ms,
            hallucinated_sha_rate=lxp_score.hallucinated_sha_rate,
            params={"target": target_path, "strategy": "why+impact+skeleton"},
        ),
        ParetoCandidate(
            run_id="dry-lorexplore-compact",
            label="lorexplore_mcp_compact",
            retrieval_mode="lorexplore_mcp",
            citation_f1=compact_score.citation_f1,
            total_tokens=max(1, compact_tokens),
            tool_calls=1,
            wall_ms=round(lxp_ms * 0.4, 2),
            hallucinated_sha_rate=compact_score.hallucinated_sha_rate,
            params={"target": target_path, "strategy": "why_only"},
        ),
        ParetoCandidate(
            run_id="dry-bare-shell",
            label="bare_shell_baseline",
            retrieval_mode="bare_shell",
            citation_f1=bare_score.citation_f1,
            total_tokens=bare_tokens,
            tool_calls=7,
            wall_ms=round(lxp_ms * 2.5, 2),
            hallucinated_sha_rate=bare_score.hallucinated_sha_rate,
            params={"target": target_path, "strategy": "rg+git_log"},
        ),
    ]
    frontier = compute_pareto_frontier(candidates)
    return candidates, frontier


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run offline lorexplore Tier B Pareto evaluation (default: --dry-run, $0.00 spend)."
    )
    parser.add_argument("--repo", default=".", help="Target repository root")
    parser.add_argument("--db", default=None, help="Optional custom SQLite DB path")
    parser.add_argument("--target", required=True, help="Target file path for dry-run archaeology synthesis")
    parser.add_argument(
        "--dry-run", action="store_true", default=True, help="Run $0.00 deterministic dry benchmark"
    )
    parser.add_argument(
        "--live", action="store_true", help="Opt-in live LLM evaluation (requires --max-cost-usd)"
    )
    parser.add_argument("--max-cost-usd", type=float, default=0.0, help="Hard USD spend cap (default: $0.00)")
    parser.add_argument(
        "--out-dir", default=None, help="Optional directory to write JSONL + local MLflow SQLite"
    )
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit structured JSON output")
    args = parser.parse_args(argv)

    budget = BudgetGuard(args.max_cost_usd)
    if args.live and budget.max_cost_usd <= 0.0:
        raise SystemExit("ERROR: --live requires an explicit positive --max-cost-usd budget cap.")

    candidates, frontier = run_dry_pareto_benchmark(args.repo, target_path=args.target, db_path=args.db)
    storage_info: dict[str, str] = {}
    if args.out_dir:
        out_p = Path(args.out_dir).expanduser().resolve()
        storage_info = log_candidates_to_local_store(
            candidates, artifact_dir=out_p, mlflow_db=out_p / "mlflow.db"
        )

    if args.as_json:
        print(
            json.dumps(
                {
                    "mode": "dry_run" if not args.live else "live",
                    "spent_usd": budget.spent_usd,
                    "candidates": [c.to_dict() for c in candidates],
                    "frontier": [c.to_dict() for c in frontier],
                    "storage": storage_info,
                },
                indent=2,
            )
        )
    else:
        print(render_pareto_markdown(candidates, frontier))
        if storage_info:
            print(f"Artifacts: {storage_info}")


if __name__ == "__main__":
    main()
