"""Aider-style Personalized PageRank over the repository dependency graph."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _module_candidates(rel_path: str) -> list[str]:
    p = Path(rel_path)
    stem_no_ext = rel_path.rsplit(".", 1)[0] if "." in p.name else rel_path
    if p.suffix == ".py":
        parts = list(p.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        mod = ".".join(parts) if parts else p.stem
        cands = [mod, rel_path]
        if parts:
            cands.append(parts[-1])
        return [c for c in cands if c]
    if p.suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
        cands = [rel_path, stem_no_ext, p.stem]
        if p.stem == "index" and str(p.parent) != ".":
            cands.append(str(p.parent).replace("\\", "/"))
        return [c for c in cands if c]
    if p.suffix == ".go":
        parent = str(p.parent).replace("\\", "/")
        cands = [rel_path, stem_no_ext, p.stem]
        if parent and parent != ".":
            cands.append(parent)
            cands.append(p.parent.name)
        return [c for c in cands if c]
    if p.suffix == ".rs":
        mod_parts = list(p.with_suffix("").parts)
        if mod_parts and mod_parts[0] == "src":
            mod_parts = mod_parts[1:]
        if mod_parts and mod_parts[-1] in ("mod", "lib"):
            mod_parts = mod_parts[:-1]
        cands = [rel_path, stem_no_ext, p.stem]
        if mod_parts:
            cands.append("::".join(mod_parts))
            cands.append("crate::" + "::".join(mod_parts))
        return [c for c in cands if c]
    return [rel_path, p.name]


def compute_file_pagerank(
    files: Sequence[Mapping[str, Any]],
    edges: Sequence[Any],
    *,
    seed_weights: dict[str, float] | None = None,
    damping: float = 0.85,
    iterations: int = 25,
) -> dict[str, float]:
    """Compute global or query-seeded Personalized PageRank over repo files."""
    all_paths = [str(f["path"]) for f in files]
    if not all_paths:
        return {}

    path_set = set(all_paths)
    # Map module names & symbol prefixes -> owning file path
    mod_to_path: dict[str, str] = {}
    for p in all_paths:
        for cand in _module_candidates(p):
            # Prefer non-test files on ambiguous short names
            if cand not in mod_to_path or "/tests/" in mod_to_path[cand]:
                mod_to_path[cand] = p

    # Build weighted directed file graph (caching dst_fq -> dst_path resolution)
    out_edges: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    dst_cache: dict[str, str | None] = {}
    for e in edges:
        if isinstance(e, tuple):
            src, _src_fq, dst_fq, kind, confidence = e
        else:
            src = str(e.get("src_file_path", ""))
            dst_fq = str(e.get("dst_fqname", ""))
            kind = str(e.get("kind", ""))
            confidence = str(e.get("confidence", ""))
        if src not in path_set or not dst_fq:
            continue
        if dst_fq in dst_cache:
            dst_path = dst_cache[dst_fq]
        else:
            dst_path = mod_to_path.get(dst_fq)
            if dst_path is None:
                for sep in (".", "::", "/"):
                    if sep not in dst_fq:
                        continue
                    parts = dst_fq.split(sep)
                    for i in range(len(parts) - 1, 0, -1):
                        prefix = sep.join(parts[:i])
                        dst_path = mod_to_path.get(prefix)
                        if dst_path is not None:
                            break
                    # Also check trailing segment (e.g., Go module path `github.com/org/repo/pkg/risk`)
                    if dst_path is None and sep == "/":
                        dst_path = mod_to_path.get(parts[-1])
                    if dst_path is not None:
                        break
            dst_cache[dst_fq] = dst_path
        if dst_path and dst_path != src:
            w = 1.5 if kind == "IMPORTS" else 1.0
            if confidence == "HEURISTIC":
                w *= 0.5
            out_edges[src][dst_path] += w

    n = len(all_paths)
    if seed_weights:
        total_seed = sum(v for k, v in seed_weights.items() if k in path_set and v > 0)
        if total_seed > 0:
            personalization = {p: (seed_weights.get(p, 0.0) / total_seed) for p in all_paths}
        else:
            personalization = {p: 1.0 / n for p in all_paths}
    else:
        # Slight prior penalty for test files in global structural centrality
        raw_p = {str(f["path"]): (0.35 if f.get("is_test") else 1.0) for f in files}
        s = sum(raw_p.values()) or 1.0
        personalization = {p: raw_p[p] / s for p in all_paths}

    rank = dict(personalization)
    out_totals = {u: sum(nbrs.values()) for u, nbrs in out_edges.items()}

    for _ in range(iterations):
        new_rank = {p: (1.0 - damping) * personalization[p] for p in all_paths}
        dangling_mass = 0.0
        for u in all_paths:
            total_w = out_totals.get(u, 0.0)
            if total_w <= 0.0:
                dangling_mass += rank[u]
            else:
                share = damping * rank[u] / total_w
                for v, w in out_edges[u].items():
                    new_rank[v] += share * w
        if dangling_mass > 0.0:
            for p in all_paths:
                new_rank[p] += damping * dangling_mass * personalization[p]
        rank = new_rank

    return rank
