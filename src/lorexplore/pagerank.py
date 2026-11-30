"""Personalized PageRank over the repository dependency graph."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _py_candidates(p: Path, rel_path: str) -> list[str]:
    parts = list(p.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    mod = ".".join(parts) if parts else p.stem
    cands = [mod, rel_path]
    if parts:
        cands.append(parts[-1])
    return [c for c in cands if c]


def _js_candidates(p: Path, rel_path: str, stem_no_ext: str) -> list[str]:
    cands = [rel_path, stem_no_ext, p.stem]
    if p.stem == "index" and str(p.parent) != ".":
        cands.append(str(p.parent).replace("\\", "/"))
    return [c for c in cands if c]


def _go_candidates(p: Path, rel_path: str, stem_no_ext: str) -> list[str]:
    parent = str(p.parent).replace("\\", "/")
    cands = [rel_path, stem_no_ext, p.stem]
    if parent and parent != ".":
        cands.extend([parent, p.parent.name])
    return [c for c in cands if c]


def _rust_candidates(p: Path, rel_path: str, stem_no_ext: str) -> list[str]:
    mod_parts = list(p.with_suffix("").parts)
    if mod_parts and mod_parts[0] == "src":
        mod_parts = mod_parts[1:]
    if mod_parts and mod_parts[-1] in ("mod", "lib"):
        mod_parts = mod_parts[:-1]
    cands = [rel_path, stem_no_ext, p.stem]
    if mod_parts:
        joined = "::".join(mod_parts)
        cands.extend([joined, f"crate::{joined}"])
    return [c for c in cands if c]


def _module_candidates(rel_path: str) -> list[str]:
    p = Path(rel_path)
    stem_no_ext = rel_path.rsplit(".", 1)[0] if "." in p.name else rel_path
    if p.suffix == ".py":
        return _py_candidates(p, rel_path)
    if p.suffix in (".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"):
        return _js_candidates(p, rel_path, stem_no_ext)
    if p.suffix == ".go":
        return _go_candidates(p, rel_path, stem_no_ext)
    if p.suffix == ".rs":
        return _rust_candidates(p, rel_path, stem_no_ext)
    return [rel_path, p.name]


def _resolve_dst_path(dst_fq: str, mod_to_path: dict[str, str]) -> str | None:
    dst_path = mod_to_path.get(dst_fq)
    if dst_path is not None:
        return dst_path
    for sep in (".", "::", "/"):
        if sep not in dst_fq:
            continue
        parts = dst_fq.split(sep)
        for i in range(len(parts) - 1, 0, -1):
            found = mod_to_path.get(sep.join(parts[:i]))
            if found is not None:
                return found
        if sep == "/":
            found = mod_to_path.get(parts[-1])
            if found is not None:
                return found
    return None


def _unpack_edge(edge: Any) -> tuple[str, str, str, str]:
    if isinstance(edge, tuple):
        src, _src_fq, dst_fq, kind, confidence = edge
        return str(src), str(dst_fq), str(kind), str(confidence)
    return (
        str(edge.get("src_file_path", "")),
        str(edge.get("dst_fqname", "")),
        str(edge.get("kind", "")),
        str(edge.get("confidence", "")),
    )


def _build_mod_map(all_paths: list[str]) -> dict[str, str]:
    mod_to_path: dict[str, str] = {}
    for p in all_paths:
        for cand in _module_candidates(p):
            if cand not in mod_to_path or "/tests/" in mod_to_path[cand]:
                mod_to_path[cand] = p
    return mod_to_path


def _build_file_graph(all_paths: list[str], edges: Sequence[Any]) -> dict[str, dict[str, float]]:
    path_set = set(all_paths)
    mod_to_path = _build_mod_map(all_paths)
    out_edges: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    dst_cache: dict[str, str | None] = {}
    for edge in edges:
        src, dst_fq, kind, confidence = _unpack_edge(edge)
        if src not in path_set or not dst_fq:
            continue
        if dst_fq not in dst_cache:
            dst_cache[dst_fq] = _resolve_dst_path(dst_fq, mod_to_path)
        dst_path = dst_cache[dst_fq]
        if dst_path and dst_path != src:
            w = 1.5 if kind == "IMPORTS" else 1.0
            if confidence == "HEURISTIC":
                w *= 0.5
            out_edges[src][dst_path] += w
    return out_edges


def _build_personalization(
    files: Sequence[Mapping[str, Any]], all_paths: list[str], seed_weights: dict[str, float] | None
) -> dict[str, float]:
    if seed_weights:
        path_set = set(all_paths)
        total_seed = sum(v for k, v in seed_weights.items() if k in path_set and v > 0)
        if total_seed > 0:
            return {p: seed_weights.get(p, 0.0) / total_seed for p in all_paths}
        return {p: 1.0 / len(all_paths) for p in all_paths}
    raw_p = {str(f["path"]): (0.35 if f.get("is_test") else 1.0) for f in files}
    total = sum(raw_p.values()) or 1.0
    return {p: raw_p[p] / total for p in all_paths}


def _pagerank_step(
    all_paths: list[str],
    rank: dict[str, float],
    personalization: dict[str, float],
    out_edges: dict[str, dict[str, float]],
    out_totals: dict[str, float],
    damping: float,
) -> dict[str, float]:
    new_rank = {p: (1.0 - damping) * personalization[p] for p in all_paths}
    dangling_mass = 0.0
    for u in all_paths:
        total_w = out_totals.get(u, 0.0)
        if total_w <= 0.0:
            dangling_mass += rank[u]
            continue
        share = damping * rank[u] / total_w
        for v, w in out_edges[u].items():
            new_rank[v] += share * w
    if dangling_mass > 0.0:
        for p in all_paths:
            new_rank[p] += damping * dangling_mass * personalization[p]
    return new_rank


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
    out_edges = _build_file_graph(all_paths, edges)
    personalization = _build_personalization(files, all_paths, seed_weights)
    rank = dict(personalization)
    out_totals = {u: sum(nbrs.values()) for u, nbrs in out_edges.items()}
    for _ in range(iterations):
        rank = _pagerank_step(all_paths, rank, personalization, out_edges, out_totals, damping)
    return rank
