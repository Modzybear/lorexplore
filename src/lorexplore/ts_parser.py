"""Offline 6-language Tree-sitter AST parser & call/import extractor.

Uses the 6 standalone official MIT grammar wheels (`tree-sitter` + Python,
TypeScript/TSX, JavaScript, Go, Rust, Bash) with zero runtime binary downloads.
Reuses one `Parser` and precompiled `Query` per language, slices UTF-8 bytes
directly, and releases each syntax tree immediately to keep RSS <= 150 MB.
"""

from __future__ import annotations

import hashlib
import importlib
import posixpath
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import EdgeRecord, FileRecord, SymbolRecord
from .ts_queries import COMMON_CALL_NOISE, DEF_CAPTURE_MAP, GRAMMAR_LOADERS, TS_LANG_MAP, TS_QUERIES

_GO_RECEIVER_RE = re.compile(r"^func\s*\(\s*[A-Za-z0-9_]+\s+\*?([A-Za-z0-9_]+)")
_IMPORT_BINDING_RE = re.compile(r"\b(?:import|as)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_BRACE_BINDINGS_RE = re.compile(r"\{([^}]+)\}")
_PY_IMPORT_RE = re.compile(r"(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))")

_RUNTIME_CACHE: dict[str, tuple[Any, Any] | None] = {}


@dataclass
class _TSParseState:
    grammar: str
    rel_path: str
    src_bytes: bytes
    lines: list[str]
    is_test: bool
    symbols: list[SymbolRecord] = field(default_factory=list)
    edges: list[EdgeRecord] = field(default_factory=list)
    containers: list[tuple[int, int, str]] = field(default_factory=list)
    def_entries: list[tuple[str, str, int, int, bytes]] = field(default_factory=list)
    raw_calls: list[tuple[int, str, bytes]] = field(default_factory=list)
    import_map: dict[str, str] = field(default_factory=dict)
    seen_imports: set[str] = field(default_factory=set)
    seen_inherits: set[tuple[str, str]] = field(default_factory=set)
    seen_def_keys: set[tuple[str, int]] = field(default_factory=set)

    def node_text(self, node: Any) -> str:
        return self.src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()

    def add_import_edge(self, dst: str) -> None:
        if dst and dst not in self.seen_imports:
            self.seen_imports.add(dst)
            self.edges.append(
                EdgeRecord(
                    src_fqname=self.rel_path,
                    src_file_path=self.rel_path,
                    dst_fqname=dst,
                    kind="IMPORTS",
                    confidence="EXTRACTED",
                )
            )


def _sha256_short_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _first_node(cap: dict[str, list[Any]], key: str) -> Any | None:
    nodes = cap.get(key)
    return nodes[0] if nodes else None


def _load_ts_language(grammar: str) -> Any | None:
    """Load a Tree-sitter Language capsule strictly from installed offline wheels."""
    try:
        import tree_sitter as ts
    except ImportError:
        return None

    spec = GRAMMAR_LOADERS.get(grammar)
    if spec is not None:
        mod_name, fn_name = spec
        try:
            mod = importlib.import_module(mod_name)
            lang_ctor: Any = ts.Language
            return lang_ctor(getattr(mod, fn_name)())
        except ImportError:
            pass

    # Optional opt-in `[polyglot]` fallback (never imported/required by core)
    try:
        pack = importlib.import_module("tree_sitter_language_pack")
        return pack.get_language(grammar)
    except Exception:
        return None


def get_ts_runtime(lang: str) -> tuple[Any, Any] | None:
    """Return cached `(Parser, Query)` for a language, or None if unavailable."""
    grammar = TS_LANG_MAP.get(lang)
    if not grammar or grammar not in TS_QUERIES:
        return None
    if grammar in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[grammar]
    ts_lang = _load_ts_language(grammar)
    if ts_lang is None:
        _RUNTIME_CACHE[grammar] = None
        return None
    import tree_sitter as ts

    runtime = (ts.Parser(ts_lang), ts.Query(ts_lang, TS_QUERIES[grammar]))
    _RUNTIME_CACHE[grammar] = runtime
    return runtime


def is_treesitter_available(lang: str) -> bool:
    """Check whether a compiled Tree-sitter grammar is ready for `lang`."""
    return get_ts_runtime(lang) is not None


def _leading_doc_comment(lines: list[str], start_line: int) -> str:
    """Extract a concise single-line doc comment immediately preceding `start_line` (1-based)."""
    idx = start_line - 2
    collected: list[str] = []
    while idx >= 0 and len(collected) < 4:
        raw = lines[idx].strip()
        if not raw:
            if collected:
                break
            idx -= 1
            continue
        if raw.startswith(("//", "/*", "*", "*/", "#")):
            cleaned = raw.lstrip("/*# ").rstrip("*/ ").strip()
            if cleaned:
                collected.append(cleaned)
            idx -= 1
            continue
        break
    if not collected:
        return ""
    collected.reverse()
    return " ".join(collected)[:180]


def _clean_signature(node_bytes: bytes) -> str:
    head = node_bytes[:240].decode("utf-8", errors="replace")
    first_line = head.splitlines()[0].strip() if head else ""
    if "{" in first_line:
        first_line = first_line.split("{", 1)[0].strip()
    return first_line[:140]


def _resolve_relative_import(rel_path: str, raw_target: str) -> str:
    cleaned = raw_target.strip().strip("'\"`")
    if not cleaned:
        return ""
    if cleaned.startswith("."):
        base_dir = posixpath.dirname(rel_path.replace("\\", "/"))
        joined = (
            posixpath.normpath(posixpath.join(base_dir, cleaned)) if base_dir else posixpath.normpath(cleaned)
        )
        return joined.lstrip("./")
    return cleaned


def _parse_js_brace_item(part: str, resolved_mod: str, bindings: dict[str, str]) -> None:
    if not part:
        return
    if " as " in part:
        orig, alias = [x.strip() for x in part.split(" as ", 1)]
        if alias:
            bindings[alias] = f"{resolved_mod}.{orig}"
    else:
        bindings[part] = f"{resolved_mod}.{part}"


def _extract_js_import_bindings(stmt_text: str, resolved_mod: str) -> dict[str, str]:
    bindings: dict[str, str] = {}
    for bm in _BRACE_BINDINGS_RE.finditer(stmt_text):
        for item in bm.group(1).split(","):
            _parse_js_brace_item(item.strip(), resolved_mod, bindings)
    for im in _IMPORT_BINDING_RE.finditer(stmt_text):
        ident = im.group(1)
        if ident not in ("type", "from", "default"):
            bindings.setdefault(ident, resolved_mod)
    return bindings


def _extract_rust_use_brace(prefix: str, inside: str) -> tuple[list[str], dict[str, str]]:
    targets: list[str] = []
    bindings: dict[str, str] = {}
    for name in (item.strip() for item in inside.split(",")):
        if not name or name == "*":
            continue
        if " as " in name:
            orig, alias = [x.strip() for x in name.split(" as ", 1)]
            full = f"{prefix}::{orig}" if prefix else orig
            targets.append(full)
            bindings[alias] = full
        elif name == "self" and prefix:
            targets.append(prefix)
            bindings[prefix.split("::")[-1]] = prefix
        elif name != "self":
            full = f"{prefix}::{name}" if prefix else name
            targets.append(full)
            bindings[name] = full
    return targets, bindings


def _extract_rust_use_targets(arg_text: str) -> tuple[list[str], dict[str, str]]:
    cleaned = arg_text.strip().rstrip(";").strip()
    if not cleaned:
        return [], {}
    if "{" in cleaned and "}" in cleaned:
        prefix = cleaned.split("{", 1)[0].rstrip(":").strip()
        inside = cleaned.split("{", 1)[1].rsplit("}", 1)[0]
        return _extract_rust_use_brace(prefix, inside)
    if " as " in cleaned:
        orig, alias = [x.strip() for x in cleaned.split(" as ", 1)]
        return [orig], {alias: orig}
    tail = cleaned.split("::")[-1]
    bindings = {tail: cleaned} if tail and tail != "*" else {}
    return [cleaned], bindings


def _enclosing_symbol(line: int, spans: list[tuple[int, int, str]], default_fq: str) -> str:
    best_fq = default_fq
    best_span = 10**9
    for start, end, fq in spans:
        if start <= line <= end and (end - start) < best_span:
            best_span = end - start
            best_fq = fq
    return best_fq


def _handle_def_capture(captures: dict[str, list[Any]], state: _TSParseState) -> bool:
    for whole_k, name_k, sym_kind in DEF_CAPTURE_MAP:
        whole_node = _first_node(captures, whole_k)
        name_node = _first_node(captures, name_k)
        if whole_node is None or name_node is None:
            continue
        name = state.node_text(name_node)
        start_l = whole_node.start_point[0] + 1
        end_l = whole_node.end_point[0] + 1
        key = (name, start_l)
        if name and key not in state.seen_def_keys:
            state.seen_def_keys.add(key)
            node_bytes = state.src_bytes[whole_node.start_byte : whole_node.end_byte]
            if sym_kind in ("class", "impl"):
                state.containers.append((start_l, end_l, name))
            if sym_kind != "impl":
                state.def_entries.append((sym_kind, name, start_l, end_l, node_bytes))
        return True
    return False


def _handle_import_capture(captures: dict[str, list[Any]], state: _TSParseState) -> bool:
    imp_stmt = _first_node(captures, "import.stmt")
    if imp_stmt is None:
        return False
    imp_src = _first_node(captures, "import.source")
    stmt_text = state.node_text(imp_stmt)
    if state.grammar == "python":
        m = _PY_IMPORT_RE.search(stmt_text)
        if m:
            state.add_import_edge((m.group(1) or m.group(2) or "").strip())
        return True
    if imp_src is None:
        return True
    src_text = state.node_text(imp_src)
    if state.grammar in ("typescript", "tsx", "javascript"):
        resolved = _resolve_relative_import(state.rel_path, src_text)
        if resolved:
            state.import_map.update(_extract_js_import_bindings(stmt_text, resolved))
            state.add_import_edge(resolved)
    elif state.grammar == "go":
        pkg_path = src_text.strip('"')
        if pkg_path:
            state.import_map[pkg_path.rsplit("/", 1)[-1]] = pkg_path
            state.add_import_edge(pkg_path)
    elif state.grammar == "rust":
        targets, bindings = _extract_rust_use_targets(src_text)
        state.import_map.update(bindings)
        for tgt in targets:
            state.add_import_edge(tgt)
    return True


def _handle_inherit_capture(captures: dict[str, list[Any]], state: _TSParseState) -> bool:
    inh_target = _first_node(captures, "inherit.target")
    if inh_target is None:
        return False
    base_name = state.node_text(inh_target).split("<", 1)[0].strip()
    if not base_name:
        return True
    line = inh_target.start_point[0] + 1
    owner = next(
        (f"{state.rel_path}::{cname}" for cs, ce, cname in state.containers if cs <= line <= ce),
        state.rel_path,
    )
    resolved_base = state.import_map.get(base_name, base_name)
    if (owner, resolved_base) not in state.seen_inherits:
        state.seen_inherits.add((owner, resolved_base))
        state.edges.append(
            EdgeRecord(
                src_fqname=owner,
                src_file_path=state.rel_path,
                dst_fqname=resolved_base,
                kind="INHERITS",
                confidence="EXTRACTED",
            )
        )
    return True


def _find_container(start_l: int, containers: list[tuple[int, int, str]]) -> str | None:
    return next((cname for cs, ce, cname in containers if cs < start_l <= ce), None)


def _resolve_symbol_fqname(
    grammar: str,
    rel_path: str,
    sym_kind: str,
    name: str,
    start_l: int,
    sig: str,
    containers: list[tuple[int, int, str]],
) -> tuple[str, str]:
    if grammar == "go" and sym_kind == "method":
        rm = _GO_RECEIVER_RE.match(sig)
        if rm:
            return f"{rel_path}::{rm.group(1)}.{name}", sym_kind
    elif grammar == "rust" and sym_kind == "function":
        cname = _find_container(start_l, containers)
        if cname:
            return f"{rel_path}::{cname}::{name}", "method"
    elif grammar in ("typescript", "tsx", "javascript") and sym_kind == "method":
        cname = _find_container(start_l, containers)
        if cname:
            return f"{rel_path}::{cname}.{name}", sym_kind
    return f"{rel_path}::{name}", sym_kind


def _materialize_symbols(state: _TSParseState) -> tuple[dict[str, str], list[tuple[int, int, str]]]:
    local_symbols: dict[str, str] = {}
    spans: list[tuple[int, int, str]] = []
    for sym_kind, name, start_l, end_l, node_bytes in state.def_entries:
        sig = _clean_signature(node_bytes)
        fq, actual_kind = _resolve_symbol_fqname(
            state.grammar, state.rel_path, sym_kind, name, start_l, sig, state.containers
        )
        local_symbols.setdefault(name, fq)
        spans.append((start_l, end_l, fq))
        state.symbols.append(
            SymbolRecord(
                file_path=state.rel_path,
                fqname=fq,
                name=name,
                kind=actual_kind,
                signature=sig or f"{actual_kind} {name}",
                doc_summary=_leading_doc_comment(state.lines, start_l),
                start_line=start_l,
                end_line=end_l,
                ast_hash=_sha256_short_bytes(node_bytes),
            )
        )
    return local_symbols, spans


def _resolve_bash_call(
    raw_callee: str,
    full_bytes: bytes,
    state: _TSParseState,
    local_symbols: dict[str, str],
) -> tuple[str | None, str]:
    if raw_callee in ("source", "."):
        parts = full_bytes.decode("utf-8", errors="replace").strip().split()
        if len(parts) >= 2:
            state.add_import_edge(_resolve_relative_import(state.rel_path, parts[1]))
        return None, "EXTRACTED"
    if raw_callee in COMMON_CALL_NOISE or raw_callee.startswith("$"):
        return None, "HEURISTIC"
    if raw_callee in local_symbols:
        return local_symbols[raw_callee], "EXTRACTED"
    if raw_callee.startswith(("./", "../")):
        return _resolve_relative_import(state.rel_path, raw_callee), "EXTRACTED"
    return None, "HEURISTIC"


def _resolve_rust_call(callee: str, import_map: dict[str, str]) -> tuple[str | None, str]:
    head, tail = callee.split("::", 1)
    if tail in COMMON_CALL_NOISE:
        return None, "HEURISTIC"
    if head in import_map:
        return f"{import_map[head]}::{tail}", "EXTRACTED"
    return callee, "EXTRACTED" if head in ("self", "Self", "crate") else "HEURISTIC"


def _resolve_dotted_call(
    callee: str, import_map: dict[str, str], local_symbols: dict[str, str]
) -> tuple[str | None, str]:
    parts = callee.split(".")
    base, attr = parts[0], parts[-1]
    if base in COMMON_CALL_NOISE or attr in COMMON_CALL_NOISE:
        return None, "HEURISTIC"
    if base in import_map:
        return f"{import_map[base]}.{attr}", "EXTRACTED"
    if base in ("this", "self"):
        return local_symbols.get(attr, attr), "EXTRACTED" if attr in local_symbols else "HEURISTIC"
    return (attr, "HEURISTIC") if len(attr) > 2 else (None, "HEURISTIC")


def _resolve_code_call(
    callee: str, import_map: dict[str, str], local_symbols: dict[str, str]
) -> tuple[str | None, str]:
    if "::" in callee:
        return _resolve_rust_call(callee, import_map)
    if "." in callee:
        return _resolve_dotted_call(callee, import_map, local_symbols)
    if callee in COMMON_CALL_NOISE or len(callee) <= 2:
        return None, "HEURISTIC"
    if callee in import_map:
        return import_map[callee], "EXTRACTED"
    if callee in local_symbols:
        return local_symbols[callee], "EXTRACTED"
    return callee, "HEURISTIC"


def _emit_call_edges(
    state: _TSParseState, local_symbols: dict[str, str], spans: list[tuple[int, int, str]]
) -> None:
    edge_kind = "TESTS" if state.is_test else "CALLS"
    seen_calls: set[tuple[str, str, str]] = set()
    for line, raw_callee, full_bytes in state.raw_calls:
        callee = raw_callee.strip()
        if not callee or "\n" in callee or len(callee) > 120:
            continue
        if state.grammar == "bash":
            call_dst, conf = _resolve_bash_call(callee, full_bytes, state, local_symbols)
        else:
            call_dst, conf = _resolve_code_call(callee, state.import_map, local_symbols)
        src_fq = _enclosing_symbol(line, spans, state.rel_path)
        sig_key = (src_fq, call_dst or "", edge_kind)
        if call_dst and call_dst != src_fq and sig_key not in seen_calls:
            seen_calls.add(sig_key)
            state.edges.append(
                EdgeRecord(
                    src_fqname=src_fq,
                    src_file_path=state.rel_path,
                    dst_fqname=call_dst,
                    kind=edge_kind,
                    confidence=conf,
                )
            )


def parse_with_treesitter(
    rel_path: str, content: str, file_rec: FileRecord
) -> tuple[list[SymbolRecord], list[EdgeRecord]] | None:
    """Parse `content` via compiled Tree-sitter grammar; returns None if unavailable."""
    grammar = TS_LANG_MAP.get(file_rec.lang)
    runtime = get_ts_runtime(file_rec.lang) if grammar else None
    if not grammar or runtime is None:
        return None

    import tree_sitter as ts

    parser, query = runtime
    src_bytes = content.encode("utf-8", errors="replace")
    lines = content.splitlines()
    tree = parser.parse(src_bytes)
    try:
        state = _TSParseState(
            grammar=grammar,
            rel_path=rel_path,
            src_bytes=src_bytes,
            lines=lines,
            is_test=file_rec.is_test,
        )
        state.symbols.append(
            SymbolRecord(
                file_path=rel_path,
                fqname=rel_path,
                name=Path(rel_path).stem,
                kind="module",
                signature=f"module {rel_path}",
                doc_summary=_leading_doc_comment(lines, 2)
                if lines and lines[0].startswith(("//", "/*", "#"))
                else "",
                start_line=1,
                end_line=max(1, len(lines)),
                ast_hash=_sha256_short_bytes(src_bytes[:2048]),
            )
        )
        for _pat_idx, captures in ts.QueryCursor(query).matches(tree.root_node):
            if _handle_def_capture(captures, state):
                continue
            if _handle_import_capture(captures, state):
                continue
            if _handle_inherit_capture(captures, state):
                continue
            call_expr = _first_node(captures, "call.expr")
            call_tgt = _first_node(captures, "call.target")
            if call_expr is not None and call_tgt is not None:
                state.raw_calls.append(
                    (
                        call_expr.start_point[0] + 1,
                        state.node_text(call_tgt),
                        src_bytes[call_expr.start_byte : call_expr.end_byte],
                    )
                )

        local_symbols, spans = _materialize_symbols(state)
        _emit_call_edges(state, local_symbols, spans)
        return state.symbols, state.edges
    finally:
        del tree
