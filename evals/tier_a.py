"""Tier A deterministic retrieval & regression evaluation harness ($0.00, PR-CI safe).

Evaluates `lorexplore` across 5 core buckets without any LLM API spend:
  1. symbol_pinpoint   - exact symbol/guard retrieval & acronym decoy resistance
  2. git_archaeology   - commit/Lore trailer search, fix filters, deleted symbols
  3. refactor_lineage  - `git mv` rename chains & deleted companion exclusion
  4. blast_radius      - implicit temporal co-change & static AST caller graphs
  5. stale_audit       - stale Plan/ADR drift, chronological timeline, repo maps

Metrics:
  - Hit@1, Hit@3, MRR (Mean Reciprocal Rank), Recall@5
  - Decoy-Leakage Rate (0.0% target on `must_not_match`)
  - Median & p95 Query Latency (ms, warmed 3-trial median smoothing)
  - Peak RSS (MB, via `resource.getrusage`)
  - Mean Response Tokens & Budget Compliance Rate
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from lorexplore.engine import LoreEngine
from lorexplore.models import RequestContext

_resource: Any = None
try:
    import resource as _resource
except ImportError:  # Windows has no POSIX `resource` module
    _resource = None


@dataclass(frozen=True)
class EvalCase:
    id: str
    bucket: str
    tool: str
    params: dict[str, Any] = field(default_factory=dict)
    expected_any: list[str] = field(default_factory=list)
    expected_all: list[str] = field(default_factory=list)
    must_not_match: list[str] = field(default_factory=list)
    expected_lineage: list[str] = field(default_factory=list)
    require_lore_trailer: str | None = None
    top_k: int = 5
    description: str = ""


@dataclass
class CaseResult:
    id: str
    bucket: str
    tool: str
    status: str
    hit_at_1: bool
    hit_at_3: bool
    reciprocal_rank: float
    recall_at_k: float
    decoy_leaked: bool
    leaked_decoys: list[str]
    lineage_ok: bool
    lore_ok: bool
    budget_ok: bool
    estimated_tokens: int
    budget_tokens: int
    median_ms: float
    top_candidates: list[str]
    failure_reasons: list[str] = field(default_factory=list)


@dataclass
class SuiteReport:
    dataset: str
    repo_root: str
    total_cases: int
    hit_at_1: float
    hit_at_3: float
    mrr: float
    recall_at_5: float
    decoy_leakage_rate: float
    budget_compliance_rate: float
    median_latency_ms: float
    p95_latency_ms: float
    peak_rss_mb: float
    mean_tokens: float
    bucket_summary: dict[str, dict[str, Any]]
    cases: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_eval_cases(dataset_path: Path) -> list[EvalCase]:
    """Load EvalCase entries from a JSONL file (ignoring blank & `#` comment lines)."""
    cases: list[EvalCase] = []
    for lineno, raw in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        if "id" not in obj or "bucket" not in obj or "tool" not in obj:
            raise ValueError(f"{dataset_path}:{lineno}: missing required fields (id, bucket, tool)")
        cases.append(
            EvalCase(
                id=str(obj["id"]),
                bucket=str(obj["bucket"]),
                tool=str(obj["tool"]),
                params=dict(obj.get("params") or {}),
                expected_any=[str(x) for x in obj.get("expected_any", [])],
                expected_all=[str(x) for x in obj.get("expected_all", [])],
                must_not_match=[str(x) for x in obj.get("must_not_match", [])],
                expected_lineage=[str(x) for x in obj.get("expected_lineage", [])],
                require_lore_trailer=obj.get("require_lore_trailer"),
                top_k=int(obj.get("top_k", 5)),
                description=str(obj.get("description", "")),
            )
        )
    return cases


def extract_ranked_candidates(tool: str, res: dict[str, Any]) -> list[str]:
    """Extract deterministic ranked candidate strings from a lorexplore tool response."""
    data = res.get("data")
    if not isinstance(data, dict):
        return []

    if tool == "locate":
        return [
            " | ".join(
                str(p)
                for p in (
                    h.get("kind", ""),
                    h.get("location", ""),
                    h.get("id", ""),
                    h.get("fqname", ""),
                    h.get("title", ""),
                )
                if p
            )
            for h in data.get("hits", [])
        ]

    if tool == "search_history":
        return [
            " | ".join(
                str(p)
                for p in (
                    m.get("kind", ""),
                    m.get("sha", ""),
                    m.get("path", ""),
                    m.get("subject", ""),
                    m.get("title", ""),
                )
                if p
            )
            for m in data.get("matches", [])
        ]

    if tool == "explain_why":
        out: list[str] = []
        for c in data.get("commits", []):
            trailers = json.dumps(c.get("lore_trailers", {}), sort_keys=True)
            out.append(f"commit | {c.get('sha', '')} | {c.get('subject', '')} | {trailers}")
        for d in data.get("docs", []):
            out.append(f"doc | {d.get('status', '')} | {d.get('path', '')} | {d.get('title', '')}")
        for sc in data.get("symbol_changes", []):
            out.append(f"sym | {sc.get('op', '')} | {sc.get('symbol', '')} | {sc.get('path', '')}")
        for cc in data.get("co_changes", []):
            out.append(f"cochange | {cc.get('path', '')}")
        return out

    if tool == "co_change_impact":
        out = []
        for t in data.get("temporal_companions", []):
            out.append(f"temporal | {t.get('path', '')}")
        for s in data.get("static_dependents", []):
            out.append(f"static | {s.get('path', '')} | via={s.get('via', '')}")
        for d in data.get("linked_docs", []):
            out.append(f"doc | {d.get('path', '')} | {d.get('title', '')}")
        return out

    if tool == "trace_graph":
        return [
            f"{e.get('direction', '')} | {e.get('kind', '')} | {e.get('src_file', '')} | {e.get('src', '')} -> {e.get('dst', '')}"
            for e in data.get("edges", [])
        ]

    if tool == "audit_stale_docs":
        return [
            f"{d.get('severity', '')} | {d.get('path', '')} | missing={','.join(d.get('missing_refs', []))}"
            for d in data.get("stale_docs", [])
        ]

    if tool == "build_timeline":
        return [
            f"{ev.get('sha', '')} | {ev.get('date', '')} | {ev.get('subject', '')} | {json.dumps(ev.get('lore_trailers', {}), sort_keys=True)}"
            for ev in data.get("events", [])
        ]

    if tool == "repo_map":
        return [f"{f.get('path', '')} | pr={f.get('pagerank', '')}" for f in data.get("files", [])]

    return []


def _get_peak_rss_mb() -> float:
    if _resource is None:
        return 0.0
    usage = float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(usage / (1024.0 * 1024.0), 2)
    return round(usage / 1024.0, 2)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(ordered[lo], 2)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 2)


def _matches_any(candidate: str, patterns: Sequence[str]) -> bool:
    low = candidate.lower()
    return any(p.lower() in low for p in patterns)


def evaluate_suite(
    repo_root: str | Path,
    cases: Sequence[EvalCase],
    *,
    db_path: str | Path | None = None,
    read_only: bool = True,
    trials: int = 3,
    dataset_label: str = "inline",
) -> SuiteReport:
    """Run all EvalCase queries against LoreEngine and compute IR + perf metrics."""
    rctx = RequestContext(actor="eval-tier-a", read_only=read_only)
    results: list[CaseResult] = []
    latencies_ms: list[float] = []

    with LoreEngine(repo_root, db_path=db_path, read_only=read_only) as eng:
        for case in cases:
            fn = getattr(eng, case.tool)
            # Warm-up pass (populates SQLite page cache cleanly)
            res = fn(rctx, **case.params)

            # Timed passes with median smoothing
            trial_times: list[float] = []
            for _ in range(max(1, trials)):
                t0 = time.perf_counter()
                res = fn(rctx, **case.params)
                trial_times.append((time.perf_counter() - t0) * 1000.0)
            med_ms = round(statistics.median(trial_times), 2)
            latencies_ms.append(med_ms)

            candidates = extract_ranked_candidates(case.tool, res)
            top_window = candidates[: max(case.top_k, 5)]
            data = res.get("data") or {}

            # Primary expected set for Hit@1, Hit@3, MRR
            primary_patterns = case.expected_any or case.expected_all
            first_rank: int | None = None
            if primary_patterns:
                for idx, cand in enumerate(candidates, start=1):
                    if _matches_any(cand, primary_patterns):
                        first_rank = idx
                        break
                hit1 = first_rank == 1
                hit3 = first_rank is not None and first_rank <= 3
                rr = (1.0 / first_rank) if first_rank is not None else 0.0
            else:
                # If only structural assertions (e.g., lineage/lore), score ok on status=="ok"
                hit1 = res.get("status") == "ok"
                hit3 = hit1
                rr = 1.0 if hit1 else 0.0

            # Recall@K over expected_all (or expected_any if expected_all omitted)
            recall_targets = case.expected_all or case.expected_any
            if recall_targets:
                if case.expected_all:
                    found_count = sum(
                        1 for pat in recall_targets if any(pat.lower() in c.lower() for c in top_window)
                    )
                    recall_k = found_count / len(recall_targets)
                else:
                    recall_k = 1.0 if any(_matches_any(c, recall_targets) for c in top_window) else 0.0
            else:
                recall_k = 1.0 if res.get("status") == "ok" else 0.0

            # Decoy leakage check across top-K window (strictly 0% target)
            leaked: list[str] = []
            for decoy in case.must_not_match:
                if any(decoy.lower() in c.lower() for c in top_window):
                    leaked.append(decoy)
            decoy_leaked = len(leaked) > 0

            # Optional lineage verification (for `explain_why` rename chains)
            lineage_ok = True
            if case.expected_lineage:
                lineage_list = [str(p) for p in data.get("lineage", [])]
                lineage_ok = all(exp in lineage_list for exp in case.expected_lineage)

            # Optional Lore trailer verification
            lore_ok = True
            if case.require_lore_trailer:
                key = case.require_lore_trailer
                items = data.get("commits") or data.get("events") or []
                lore_ok = any(key in (it.get("lore_trailers") or {}) for it in items)

            # Token budget compliance (allow 8% headroom for rounding/footer)
            est_tok = int(res.get("estimated_tokens") or 0)
            budget_tok = int(res.get("budget_tokens") or 0)
            budget_ok = True if budget_tok <= 0 else (est_tok <= int(budget_tok * 1.08) + 15)

            reasons: list[str] = []
            if res.get("status") != "ok":
                reasons.append(f"status={res.get('status')} ({res.get('error_code')})")
            if not hit3:
                reasons.append(f"missed top-3 for {primary_patterns}")
            if recall_k < 1.0:
                reasons.append(f"recall@{case.top_k}={recall_k:.2f}")
            if decoy_leaked:
                reasons.append(f"decoy_leaked={leaked}")
            if not lineage_ok:
                reasons.append(f"missing lineage {case.expected_lineage} in {data.get('lineage')}")
            if not lore_ok:
                reasons.append(f"missing lore trailer {case.require_lore_trailer!r}")
            if not budget_ok:
                reasons.append(f"token_budget_exceeded ({est_tok} > {budget_tok})")

            results.append(
                CaseResult(
                    id=case.id,
                    bucket=case.bucket,
                    tool=case.tool,
                    status=str(res.get("status", "unknown")),
                    hit_at_1=hit1,
                    hit_at_3=hit3,
                    reciprocal_rank=round(rr, 4),
                    recall_at_k=round(recall_k, 4),
                    decoy_leaked=decoy_leaked,
                    leaked_decoys=leaked,
                    lineage_ok=lineage_ok,
                    lore_ok=lore_ok,
                    budget_ok=budget_ok,
                    estimated_tokens=est_tok,
                    budget_tokens=budget_tok,
                    median_ms=med_ms,
                    top_candidates=top_window[:3],
                    failure_reasons=reasons,
                )
            )

    n = max(1, len(results))
    decoy_cases = [r for r, c in zip(results, cases, strict=True) if c.must_not_match]
    decoy_rate = sum(1 for r in decoy_cases if r.decoy_leaked) / len(decoy_cases) if decoy_cases else 0.0

    # Per-bucket rollups
    buckets: dict[str, list[CaseResult]] = {}
    for r in results:
        buckets.setdefault(r.bucket, []).append(r)
    bucket_summary: dict[str, dict[str, Any]] = {}
    for bname, items in sorted(buckets.items()):
        bn = len(items)
        bucket_summary[bname] = {
            "cases": bn,
            "hit_at_1": round(sum(1 for x in items if x.hit_at_1) / bn, 4),
            "hit_at_3": round(sum(1 for x in items if x.hit_at_3) / bn, 4),
            "mrr": round(sum(x.reciprocal_rank for x in items) / bn, 4),
            "recall_at_5": round(sum(x.recall_at_k for x in items) / bn, 4),
            "decoy_leaks": sum(1 for x in items if x.decoy_leaked),
            "median_ms": round(statistics.median(x.median_ms for x in items), 2),
        }

    return SuiteReport(
        dataset=dataset_label,
        repo_root=str(Path(repo_root).resolve()),
        total_cases=len(results),
        hit_at_1=round(sum(1 for r in results if r.hit_at_1) / n, 4),
        hit_at_3=round(sum(1 for r in results if r.hit_at_3) / n, 4),
        mrr=round(sum(r.reciprocal_rank for r in results) / n, 4),
        recall_at_5=round(sum(r.recall_at_k for r in results) / n, 4),
        decoy_leakage_rate=round(decoy_rate, 4),
        budget_compliance_rate=round(sum(1 for r in results if r.budget_ok) / n, 4),
        median_latency_ms=round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        p95_latency_ms=_percentile(latencies_ms, 95.0),
        peak_rss_mb=_get_peak_rss_mb(),
        mean_tokens=round(sum(r.estimated_tokens for r in results) / n, 1),
        bucket_summary=bucket_summary,
        cases=results,
    )


def render_markdown(report: SuiteReport) -> str:
    """Render a concise GitHub Markdown summary (suitable for $GITHUB_STEP_SUMMARY)."""
    lines = [
        f"# lorexplore Tier A Deterministic Eval (`{report.dataset}`)",
        "",
        "| Metric | Measured | Gate Target |",
        "| :--- | ---: | :--- |",
        f"| **Cases** | {report.total_cases} | >= 20 |",
        f"| **Hit@1** | {report.hit_at_1 * 100:.1f}% | >= 85.0% |",
        f"| **Hit@3** | {report.hit_at_3 * 100:.1f}% | >= 95.0% |",
        f"| **MRR** | {report.mrr:.4f} | >= 0.9000 |",
        f"| **Recall@5** | {report.recall_at_5 * 100:.1f}% | >= 95.0% |",
        f"| **Decoy-Leakage Rate** | {report.decoy_leakage_rate * 100:.1f}% | 0.0% |",
        f"| **Budget Compliance** | {report.budget_compliance_rate * 100:.1f}% | 100.0% |",
        f"| **Median Query Latency** | {report.median_latency_ms:.2f} ms | <= 25.0 ms |",
        f"| **p95 Query Latency** | {report.p95_latency_ms:.2f} ms | <= 50.0 ms |",
        f"| **Peak RSS** | {report.peak_rss_mb:.1f} MB | <= 150.0 MB |",
        f"| **Mean Response Tokens** | {report.mean_tokens:.1f} tok | bounded |",
        "",
        "## Per-Bucket Breakdown",
        "",
        "| Bucket | Cases | Hit@1 | Hit@3 | MRR | Recall@5 | Decoy Leaks | Median ms |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for bname, b in report.bucket_summary.items():
        lines.append(
            f"| `{bname}` | {b['cases']} | {b['hit_at_1'] * 100:.1f}% | {b['hit_at_3'] * 100:.1f}% | "
            f"{b['mrr']:.4f} | {b['recall_at_5'] * 100:.1f}% | {b['decoy_leaks']} | {b['median_ms']:.2f} |"
        )

    failures = [c for c in report.cases if c.failure_reasons]
    if failures:
        lines.append("\n## Flagged / Failed Cases")
        for f in failures:
            lines.append(f"- `{f.id}` (`{f.bucket}` / `{f.tool}`): {'; '.join(f.failure_reasons)}")
    else:
        lines.append("\nAll cases cleared every structural, accuracy, decoy, and budget check.")
    return "\n".join(lines) + "\n"


def check_thresholds(
    report: SuiteReport,
    *,
    min_hit1: float = 0.85,
    min_mrr: float = 0.90,
    min_recall5: float = 0.95,
    max_decoy_rate: float = 0.0,
    max_p95_ms: float = 50.0,
    max_rss_mb: float = 150.0,
) -> list[str]:
    """Return list of threshold violations (empty means CI gate passed)."""
    violations: list[str] = []
    if report.hit_at_1 < min_hit1:
        violations.append(f"Hit@1 {report.hit_at_1:.3f} < {min_hit1:.3f}")
    if report.mrr < min_mrr:
        violations.append(f"MRR {report.mrr:.3f} < {min_mrr:.3f}")
    if report.recall_at_5 < min_recall5:
        violations.append(f"Recall@5 {report.recall_at_5:.3f} < {min_recall5:.3f}")
    if report.decoy_leakage_rate > max_decoy_rate:
        violations.append(f"Decoy-Leakage {report.decoy_leakage_rate:.3f} > {max_decoy_rate:.3f}")
    if report.p95_latency_ms > max_p95_ms:
        violations.append(f"p95 latency {report.p95_latency_ms:.2f} ms > {max_p95_ms:.2f} ms")
    if report.peak_rss_mb > max_rss_mb:
        violations.append(f"Peak RSS {report.peak_rss_mb:.1f} MB > {max_rss_mb:.1f} MB")
    for c in report.cases:
        if not c.lineage_ok:
            violations.append(f"{c.id}: rename lineage check failed")
        if not c.lore_ok:
            violations.append(f"{c.id}: required Lore trailer missing")
        if not c.budget_ok:
            violations.append(f"{c.id}: token budget exceeded ({c.estimated_tokens} > {c.budget_tokens})")
    return violations


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run lorexplore Tier A deterministic eval suite.")
    parser.add_argument("--repo", default=".", help="Target repository root")
    parser.add_argument("--db", default=None, help="Optional custom SQLite DB path")
    parser.add_argument("--dataset", required=True, help="Path to JSONL golden eval dataset")
    parser.add_argument("--trials", type=int, default=3, help="Timed trials per case (median smoothed)")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--markdown-out", default=None, help="Optional path to write Markdown summary")
    parser.add_argument("--fail-on-regression", action="store_true", help="Exit 1 if any gate fails")
    parser.add_argument("--min-hit1", type=float, default=0.85)
    parser.add_argument("--min-mrr", type=float, default=0.90)
    parser.add_argument("--min-recall5", type=float, default=0.95)
    parser.add_argument("--max-decoy-rate", type=float, default=0.0)
    parser.add_argument("--max-p95-ms", type=float, default=50.0)
    parser.add_argument("--max-rss-mb", type=float, default=150.0)
    args = parser.parse_args(argv)

    dataset_path = Path(args.dataset).expanduser().resolve()
    cases = load_eval_cases(dataset_path)
    report = evaluate_suite(
        args.repo,
        cases,
        db_path=args.db,
        read_only=True,
        trials=args.trials,
        dataset_label=dataset_path.name,
    )

    md = render_markdown(report)
    if args.markdown_out:
        Path(args.markdown_out).write_text(md, encoding="utf-8")

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(md)

    if args.fail_on_regression:
        violations = check_thresholds(
            report,
            min_hit1=args.min_hit1,
            min_mrr=args.min_mrr,
            min_recall5=args.min_recall5,
            max_decoy_rate=args.max_decoy_rate,
            max_p95_ms=args.max_p95_ms,
            max_rss_mb=args.max_rss_mb,
        )
        if violations:
            print("REGRESSION GATE FAILED:", file=sys.stderr)
            for v in violations:
                print(f"  - {v}", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
