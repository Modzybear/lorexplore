"""Optional Inspect AI (MIT, UK AISI) sandboxed evaluation task for lorexplore Tier B.

Lazy-imports `inspect_ai` strictly when invoked via `inspect eval evals/tier_b/inspect_task.py`
so core `lorexplore` carries zero dependency on Inspect AI.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .metrics import load_repo_ground_truth, verify_grounded_citations


def build_inspect_task(
    repo_root: str | Path,
    dataset_path: str | Path,
    *,
    db_path: str | Path | None = None,
) -> Any:
    """Create a reproducible Inspect AI Task scored deterministically against LoreEngine."""
    try:
        from inspect_ai import Task
        from inspect_ai.dataset import MemoryDataset, Sample
        from inspect_ai.scorer import Score, accuracy, scorer
        from inspect_ai.solver import generate
    except ImportError as exc:
        raise ImportError(
            "Inspect AI is not installed. Run `uv sync --group eval` to run Tier B Inspect tasks."
        ) from exc

    known_paths, known_shas = load_repo_ground_truth(repo_root, db_path=db_path)
    raw_lines = Path(dataset_path).read_text(encoding="utf-8").splitlines()
    samples: list[Any] = []
    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        item = json.loads(line)
        samples.append(
            Sample(
                id=str(item["id"]),
                input=str(item.get("question") or item.get("description") or item["id"]),
                target=json.dumps(
                    {
                        "expected_paths": item.get("expected_paths", []),
                        "expected_shas": item.get("expected_shas", []),
                    }
                ),
                metadata={"bucket": item.get("bucket", "general")},
            )
        )

    @scorer(metrics=[accuracy()])  # type: ignore[untyped-decorator]
    def grounded_citation_scorer() -> Any:
        async def _score(state: Any, target: Any) -> Any:
            expected = json.loads(target.text)
            gscore = verify_grounded_citations(
                str(state.output.completion or ""),
                known_paths=known_paths,
                known_shas=known_shas,
                expected_paths=expected.get("expected_paths", []),
                expected_shas=expected.get("expected_shas", []),
            )
            return Score(
                value=gscore.citation_f1,
                answer=str(state.output.completion or "")[:400],
                explanation=(
                    f"precision={gscore.citation_precision}, recall={gscore.citation_recall}, "
                    f"hall_sha={gscore.hallucinated_sha_rate}, hall_path={gscore.hallucinated_path_rate}"
                ),
                metadata=gscore.to_dict(),
            )

        return _score

    return Task(
        dataset=MemoryDataset(samples=samples, name="lorexplore-tier-b"),
        solver=[generate()],
        scorer=grounded_citation_scorer(),
    )
