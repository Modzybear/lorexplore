"""Offline 6-language Tree-sitter AST parser & call/import extractor.

Uses the 6 standalone official MIT grammar wheels (`tree-sitter` + Python,
TypeScript/TSX, JavaScript, Go, Rust, Bash) with zero runtime binary downloads.
Reuses one `Parser` and precompiled `Query` per language, slices UTF-8 bytes
directly, and releases each syntax tree immediately to keep RSS <= 150 MB.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
from pathlib import Path
from typing import Any

from .models import EdgeRecord, FileRecord, SymbolRecord

# Map `lorexplore` normalized language tags -> Tree-sitter grammar keys
_TS_LANG_MAP: dict[str, str] = {
    "typescript": "typescript",
    "tsx": "tsx",
    "javascript": "javascript",
    "go": "go",
    "rust": "rust",
    "shell": "bash",
    "bash": "bash",
    "python": "python",
}

_TS_QUERIES: dict[str, str] = {
    "typescript": """
        (function_declaration name: (identifier) @def.func.name) @def.func
        (class_declaration name: (type_identifier) @def.class.name) @def.class
        (interface_declaration name: (type_identifier) @def.interface.name) @def.interface
        (type_alias_declaration name: (type_identifier) @def.type.name) @def.type
        (enum_declaration name: (identifier) @def.enum.name) @def.enum
        (method_definition name: (property_identifier) @def.method.name) @def.method
        (variable_declarator name: (identifier) @def.arrow.name value: [(arrow_function) (function_expression)]) @def.arrow
        (import_statement source: (string) @import.source) @import.stmt
        (export_statement source: (string) @import.source) @import.stmt
        (extends_clause value: (_) @inherit.target) @inherit.stmt
        (call_expression function: (_) @call.target) @call.expr
    """,
    "tsx": """
        (function_declaration name: (identifier) @def.func.name) @def.func
        (class_declaration name: (type_identifier) @def.class.name) @def.class
        (interface_declaration name: (type_identifier) @def.interface.name) @def.interface
        (type_alias_declaration name: (type_identifier) @def.type.name) @def.type
        (enum_declaration name: (identifier) @def.enum.name) @def.enum
        (method_definition name: (property_identifier) @def.method.name) @def.method
        (variable_declarator name: (identifier) @def.arrow.name value: [(arrow_function) (function_expression)]) @def.arrow
        (import_statement source: (string) @import.source) @import.stmt
        (export_statement source: (string) @import.source) @import.stmt
        (extends_clause value: (_) @inherit.target) @inherit.stmt
        (call_expression function: (_) @call.target) @call.expr
    """,
    "javascript": """
        (function_declaration name: (identifier) @def.func.name) @def.func
        (class_declaration name: (identifier) @def.class.name) @def.class
        (method_definition name: (property_identifier) @def.method.name) @def.method
        (variable_declarator name: (identifier) @def.arrow.name value: [(arrow_function) (function_expression)]) @def.arrow
        (import_statement source: (string) @import.source) @import.stmt
        (export_statement source: (string) @import.source) @import.stmt
        (class_heritage (identifier) @inherit.target) @inherit.stmt
        (call_expression function: (_) @call.target) @call.expr
    """,
    "go": """
        (function_declaration name: (identifier) @def.func.name) @def.func
        (method_declaration name: (field_identifier) @def.method.name) @def.method
        (type_spec name: (type_identifier) @def.type.name) @def.type
        (import_spec path: (interpreted_string_literal) @import.source) @import.stmt
        (call_expression function: (_) @call.target) @call.expr
    """,
    "rust": """
        (function_item name: (identifier) @def.func.name) @def.func
        (struct_item name: (type_identifier) @def.struct.name) @def.struct
        (enum_item name: (type_identifier) @def.enum.name) @def.enum
        (trait_item name: (type_identifier) @def.trait.name) @def.trait
        (impl_item type: (_) @def.impl.name) @def.impl
        (use_declaration argument: (_) @import.source) @import.stmt
        (call_expression function: (_) @call.target) @call.expr
    """,
    "bash": """
        (function_definition name: (word) @def.func.name) @def.func
        (command name: (command_name) @call.target) @call.expr
    """,
    "python": """
        (function_definition name: (identifier) @def.func.name) @def.func
        (class_definition name: (identifier) @def.class.name) @def.class
        (import_statement) @import.stmt
        (import_from_statement) @import.stmt
    """,
}

_COMMON_CALL_NOISE: frozenset[str] = frozenset(
    {
        # JS/TS
        "log",
        "warn",
        "error",
        "info",
        "debug",
        "push",
        "pop",
        "shift",
        "unshift",
        "map",
        "filter",
        "reduce",
        "forEach",
        "slice",
        "splice",
        "join",
        "split",
        "trim",
        "includes",
        "indexOf",
        "replace",
        "match",
        "keys",
        "values",
        "entries",
        "toString",
        "valueOf",
        "parse",
        "stringify",
        "resolve",
        "reject",
        "then",
        "catch",
        "require",
        "setTimeout",
        "clearTimeout",
        "setInterval",
        "Object",
        "Array",
        "String",
        "Number",
        "Boolean",
        "Promise",
        "Error",
        "Math",
        "Date",
        "JSON",
        "console",
        # Go
        "len",
        "cap",
        "make",
        "new",
        "append",
        "copy",
        "delete",
        "close",
        "panic",
        "recover",
        "Sprintf",
        "Printf",
        "Println",
        "Errorf",
        "Fatalf",
        "Fatal",
        # Rust
        "Some",
        "None",
        "Ok",
        "Err",
        "unwrap",
        "expect",
        "clone",
        "to_string",
        "to_owned",
        "into",
        "from",
        "iter",
        "into_iter",
        "collect",
        "is_empty",
        "as_str",
        "default",
        "insert",
        "get",
        "remove",
        "contains",
        "unwrap_or",
        # Bash builtins & coreutils
        "echo",
        "printf",
        "local",
        "export",
        "readonly",
        "unset",
        "set",
        "shopt",
        "return",
        "exit",
        "true",
        "false",
        "test",
        "[",
        "[[",
        "cd",
        "pwd",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "ls",
        "cat",
        "grep",
        "egrep",
        "fgrep",
        "sed",
        "awk",
        "cut",
        "sort",
        "uniq",
        "head",
        "tail",
        "wc",
        "tr",
        "find",
        "xargs",
        "chmod",
        "chown",
        "touch",
        "date",
        "sleep",
        "basename",
        "dirname",
        "realpath",
        "readlink",
        "mktemp",
        "which",
        "command",
        "type",
        "eval",
        "exec",
        "trap",
        "wait",
        "kill",
        "env",
        "tee",
        "curl",
        "jq",
    }
)

_GO_RECEIVER_RE = re.compile(r"^func\s*\(\s*[A-Za-z0-9_]+\s+\*?([A-Za-z0-9_]+)")
_IMPORT_BINDING_RE = re.compile(r"\b(?:import|as)\s+([A-Za-z_$][A-Za-z0-9_$]*)")
_BRACE_BINDINGS_RE = re.compile(r"\{([^}]+)\}")

# Reusable per-language `(Parser, Query)` cache (initialized lazily on demand)
_RUNTIME_CACHE: dict[str, tuple[Any, Any] | None] = {}


def _sha256_short_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _load_ts_language(grammar: str) -> Any | None:
    """Load a Tree-sitter Language capsule strictly from installed offline wheels."""
    try:
        import tree_sitter as ts
    except ImportError:
        return None

    try:
        if grammar == "typescript":
            import tree_sitter_typescript

            return ts.Language(tree_sitter_typescript.language_typescript())
        if grammar == "tsx":
            import tree_sitter_typescript

            return ts.Language(tree_sitter_typescript.language_tsx())
        if grammar == "javascript":
            import tree_sitter_javascript

            return ts.Language(tree_sitter_javascript.language())
        if grammar == "go":
            import tree_sitter_go

            return ts.Language(tree_sitter_go.language())
        if grammar == "rust":
            import tree_sitter_rust

            return ts.Language(tree_sitter_rust.language())
        if grammar == "bash":
            import tree_sitter_bash

            return ts.Language(tree_sitter_bash.language())
        if grammar == "python":
            import tree_sitter_python

            return ts.Language(tree_sitter_python.language())
    except ImportError:
        pass

    # Optional opt-in `[polyglot]` fallback (never imported/required by core)
    try:
        from tree_sitter_language_pack import get_language

        return get_language(grammar)
    except Exception:
        return None


def get_ts_runtime(lang: str) -> tuple[Any, Any] | None:
    """Return cached `(Parser, Query)` for a language, or None if unavailable."""
    grammar = _TS_LANG_MAP.get(lang)
    if not grammar or grammar not in _TS_QUERIES:
        return None
    if grammar in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[grammar]
    ts_lang = _load_ts_language(grammar)
    if ts_lang is None:
        _RUNTIME_CACHE[grammar] = None
        return None
    import tree_sitter as ts

    parser = ts.Parser(ts_lang)
    query = ts.Query(ts_lang, _TS_QUERIES[grammar])
    runtime = (parser, query)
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
    """Build a compact single-line signature from the opening of a definition node."""
    head = node_bytes[:240].decode("utf-8", errors="replace")
    first_line = head.splitlines()[0].strip() if head else ""
    if "{" in first_line:
        first_line = first_line.split("{", 1)[0].strip()
    return first_line[:140]


def _resolve_relative_import(rel_path: str, raw_target: str) -> str:
    """Resolve JS/TS/Bash relative paths (`./foo`, `../bar`) to canonical repo-relative POSIX paths."""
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


def _extract_js_import_bindings(stmt_text: str, resolved_mod: str) -> dict[str, str]:
    """Map imported JS/TS identifiers (`import { a as b } from './mod'`) -> `mod.a`."""
    bindings: dict[str, str] = {}
    for bm in _BRACE_BINDINGS_RE.finditer(stmt_text):
        for item in bm.group(1).split(","):
            part = item.strip()
            if not part:
                continue
            if " as " in part:
                orig, alias = [x.strip() for x in part.split(" as ", 1)]
                if alias:
                    bindings[alias] = f"{resolved_mod}.{orig}"
            else:
                bindings[part] = f"{resolved_mod}.{part}"
    for im in _IMPORT_BINDING_RE.finditer(stmt_text):
        ident = im.group(1)
        if ident not in ("type", "from", "default"):
            bindings.setdefault(ident, resolved_mod)
    return bindings


def _extract_rust_use_targets(arg_text: str) -> tuple[list[str], dict[str, str]]:
    """Expand simple Rust `use crate::foo::{bar, baz};` into targets and local bindings."""
    cleaned = arg_text.strip().rstrip(";").strip()
    if not cleaned:
        return [], {}
    targets: list[str] = []
    bindings: dict[str, str] = {}
    if "{" in cleaned and "}" in cleaned:
        prefix = cleaned.split("{", 1)[0].rstrip(":").strip()
        inside = cleaned.split("{", 1)[1].rsplit("}", 1)[0]
        for item in inside.split(","):
            name = item.strip()
            if not name or name == "*":
                continue
            if " as " in name:
                orig, alias = [x.strip() for x in name.split(" as ", 1)]
                full = f"{prefix}::{orig}" if prefix else orig
                targets.append(full)
                bindings[alias] = full
            elif name == "self":
                if prefix:
                    targets.append(prefix)
                    bindings[prefix.split("::")[-1]] = prefix
            else:
                full = f"{prefix}::{name}" if prefix else name
                targets.append(full)
                bindings[name] = full
    else:
        if " as " in cleaned:
            orig, alias = [x.strip() for x in cleaned.split(" as ", 1)]
            targets.append(orig)
            bindings[alias] = orig
        else:
            targets.append(cleaned)
            tail = cleaned.split("::")[-1]
            if tail and tail != "*":
                bindings[tail] = cleaned
    return targets, bindings


def _enclosing_symbol(line: int, spans: list[tuple[int, int, str]], default_fq: str) -> str:
    """Find the narrowest symbol fqname containing `line` (1-based)."""
    best_fq = default_fq
    best_span = 10**9
    for start, end, fq in spans:
        if start <= line <= end:
            width = end - start
            if width < best_span:
                best_span = width
                best_fq = fq
    return best_fq


def parse_with_treesitter(
    rel_path: str, content: str, file_rec: FileRecord
) -> tuple[list[SymbolRecord], list[EdgeRecord]] | None:
    """Parse `content` via compiled Tree-sitter grammar; returns None if unavailable."""
    grammar = _TS_LANG_MAP.get(file_rec.lang)
    if not grammar:
        return None
    runtime = get_ts_runtime(file_rec.lang)
    if runtime is None:
        return None

    import tree_sitter as ts

    parser, query = runtime
    src_bytes = content.encode("utf-8", errors="replace")
    lines = content.splitlines()
    tree = parser.parse(src_bytes)
    try:
        cursor = ts.QueryCursor(query)
        matches = cursor.matches(tree.root_node)

        symbols: list[SymbolRecord] = []
        edges: list[EdgeRecord] = []

        # Module-level anchor symbol
        mod_fq = rel_path
        symbols.append(
            SymbolRecord(
                file_path=rel_path,
                fqname=mod_fq,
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

        # Pass 1: collect definitions, containers (classes/impls), imports, inheritance, and raw calls
        containers: list[tuple[int, int, str]] = []  # (start_line, end_line, container_name)
        def_entries: list[tuple[str, str, int, int, bytes]] = []  # (kind, name, start, end, node_bytes)
        raw_calls: list[tuple[int, str, bytes]] = []  # (line, raw_callee, full_stmt_bytes)
        import_map: dict[str, str] = {}
        seen_imports: set[str] = set()
        seen_inherits: set[tuple[str, str]] = set()
        seen_def_keys: set[tuple[str, int]] = set()

        def _first_node(cap: dict[str, list[Any]], key: str) -> Any | None:
            nodes = cap.get(key)
            return nodes[0] if nodes else None

        def _text(node: Any) -> str:
            return src_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()

        def_capture_map = (
            ("def.class", "def.class.name", "class"),
            ("def.interface", "def.interface.name", "interface"),
            ("def.struct", "def.struct.name", "struct"),
            ("def.enum", "def.enum.name", "enum"),
            ("def.trait", "def.trait.name", "trait"),
            ("def.type", "def.type.name", "type"),
            ("def.impl", "def.impl.name", "impl"),
            ("def.func", "def.func.name", "function"),
            ("def.method", "def.method.name", "method"),
            ("def.arrow", "def.arrow.name", "function"),
        )

        for _pat_idx, captures in matches:
            # 1a. Definitions
            matched_def = False
            for whole_k, name_k, sym_kind in def_capture_map:
                whole_node = _first_node(captures, whole_k)
                name_node = _first_node(captures, name_k)
                if whole_node is None or name_node is None:
                    continue
                matched_def = True
                name = _text(name_node)
                if not name:
                    break
                start_l = whole_node.start_point[0] + 1
                end_l = whole_node.end_point[0] + 1
                key = (name, start_l)
                if key in seen_def_keys:
                    break
                seen_def_keys.add(key)
                node_bytes = src_bytes[whole_node.start_byte : whole_node.end_byte]
                if sym_kind in ("class", "impl"):
                    containers.append((start_l, end_l, name))
                if sym_kind != "impl":
                    def_entries.append((sym_kind, name, start_l, end_l, node_bytes))
                break
            if matched_def:
                continue

            # 1b. Imports
            imp_stmt = _first_node(captures, "import.stmt")
            if imp_stmt is not None:
                imp_src = _first_node(captures, "import.source")
                stmt_text = _text(imp_stmt)
                if grammar in ("typescript", "tsx", "javascript") and imp_src is not None:
                    resolved = _resolve_relative_import(rel_path, _text(imp_src))
                    if resolved:
                        import_map.update(_extract_js_import_bindings(stmt_text, resolved))
                        if resolved not in seen_imports:
                            seen_imports.add(resolved)
                            edges.append(
                                EdgeRecord(
                                    src_fqname=mod_fq,
                                    src_file_path=rel_path,
                                    dst_fqname=resolved,
                                    kind="IMPORTS",
                                    confidence="EXTRACTED",
                                )
                            )
                elif grammar == "go" and imp_src is not None:
                    pkg_path = _text(imp_src).strip('"')
                    if pkg_path:
                        pkg_alias = pkg_path.rsplit("/", 1)[-1]
                        import_map[pkg_alias] = pkg_path
                        if pkg_path not in seen_imports:
                            seen_imports.add(pkg_path)
                            edges.append(
                                EdgeRecord(
                                    src_fqname=mod_fq,
                                    src_file_path=rel_path,
                                    dst_fqname=pkg_path,
                                    kind="IMPORTS",
                                    confidence="EXTRACTED",
                                )
                            )
                elif grammar == "rust" and imp_src is not None:
                    targets, bindings = _extract_rust_use_targets(_text(imp_src))
                    import_map.update(bindings)
                    for tgt in targets:
                        if tgt not in seen_imports:
                            seen_imports.add(tgt)
                            edges.append(
                                EdgeRecord(
                                    src_fqname=mod_fq,
                                    src_file_path=rel_path,
                                    dst_fqname=tgt,
                                    kind="IMPORTS",
                                    confidence="EXTRACTED",
                                )
                            )
                elif grammar == "python":
                    # Best-effort fallback import extraction for broken-syntax Python files
                    m = re.search(
                        r"(?:from\s+([A-Za-z0-9_.]+)\s+import|import\s+([A-Za-z0-9_.]+))", stmt_text
                    )
                    if m:
                        tgt = (m.group(1) or m.group(2) or "").strip()
                        if tgt and tgt not in seen_imports:
                            seen_imports.add(tgt)
                            edges.append(
                                EdgeRecord(
                                    src_fqname=mod_fq,
                                    src_file_path=rel_path,
                                    dst_fqname=tgt,
                                    kind="IMPORTS",
                                    confidence="EXTRACTED",
                                )
                            )
                continue

            # 1c. Inheritance (TS/JS extends)
            inh_target = _first_node(captures, "inherit.target")
            if inh_target is not None:
                base_name = _text(inh_target).split("<", 1)[0].strip()
                if base_name:
                    line = inh_target.start_point[0] + 1
                    owner = mod_fq
                    for cs, ce, cname in containers:
                        if cs <= line <= ce:
                            owner = f"{rel_path}::{cname}"
                            break
                    resolved_base = import_map.get(base_name, base_name)
                    if (owner, resolved_base) not in seen_inherits:
                        seen_inherits.add((owner, resolved_base))
                        edges.append(
                            EdgeRecord(
                                src_fqname=owner,
                                src_file_path=rel_path,
                                dst_fqname=resolved_base,
                                kind="INHERITS",
                                confidence="EXTRACTED",
                            )
                        )
                continue

            # 1d. Calls / Bash commands
            call_expr = _first_node(captures, "call.expr")
            call_tgt = _first_node(captures, "call.target")
            if call_expr is not None and call_tgt is not None:
                raw_calls.append(
                    (
                        call_expr.start_point[0] + 1,
                        _text(call_tgt),
                        src_bytes[call_expr.start_byte : call_expr.end_byte],
                    )
                )

        # Pass 2: materialize scoped SymbolRecords and symbol span index
        local_symbols: dict[str, str] = {}
        spans: list[tuple[int, int, str]] = []
        for sym_kind, name, start_l, end_l, node_bytes in def_entries:
            sig = _clean_signature(node_bytes)
            fq = f"{rel_path}::{name}"
            actual_kind = sym_kind

            if grammar == "go" and sym_kind == "method":
                rm = _GO_RECEIVER_RE.match(sig)
                if rm:
                    fq = f"{rel_path}::{rm.group(1)}.{name}"
            elif grammar == "rust" and sym_kind == "function":
                for cs, ce, cname in containers:
                    if cs < start_l <= ce:
                        fq = f"{rel_path}::{cname}::{name}"
                        actual_kind = "method"
                        break
            elif grammar in ("typescript", "tsx", "javascript") and sym_kind == "method":
                for cs, ce, cname in containers:
                    if cs < start_l <= ce:
                        fq = f"{rel_path}::{cname}.{name}"
                        break

            local_symbols.setdefault(name, fq)
            spans.append((start_l, end_l, fq))
            symbols.append(
                SymbolRecord(
                    file_path=rel_path,
                    fqname=fq,
                    name=name,
                    kind=actual_kind,
                    signature=sig or f"{actual_kind} {name}",
                    doc_summary=_leading_doc_comment(lines, start_l),
                    start_line=start_l,
                    end_line=end_l,
                    ast_hash=_sha256_short_bytes(node_bytes),
                )
            )

        # Pass 3: resolve call/import edges with enclosing symbol provenance
        edge_kind = "TESTS" if file_rec.is_test else "CALLS"
        seen_calls: set[tuple[str, str, str]] = set()
        for line, raw_callee, full_bytes in raw_calls:
            if not raw_callee:
                continue
            if grammar == "bash":
                # Handle `source ./lib.sh` and `. ./lib.sh` as EXTRACTED IMPORTS!
                if raw_callee in ("source", "."):
                    cmd_text = full_bytes.decode("utf-8", errors="replace").strip()
                    parts = cmd_text.split()
                    if len(parts) >= 2:
                        target_sh = _resolve_relative_import(rel_path, parts[1])
                        if target_sh and target_sh not in seen_imports:
                            seen_imports.add(target_sh)
                            edges.append(
                                EdgeRecord(
                                    src_fqname=mod_fq,
                                    src_file_path=rel_path,
                                    dst_fqname=target_sh,
                                    kind="IMPORTS",
                                    confidence="EXTRACTED",
                                )
                            )
                    continue
                if raw_callee in _COMMON_CALL_NOISE or raw_callee.startswith("$"):
                    continue
                src_fq = _enclosing_symbol(line, spans, mod_fq)
                if raw_callee in local_symbols:
                    dst = local_symbols[raw_callee]
                    conf = "EXTRACTED"
                elif raw_callee.startswith(("./", "../")):
                    dst = _resolve_relative_import(rel_path, raw_callee)
                    conf = "EXTRACTED"
                else:
                    continue
                sig_key = (src_fq, dst, edge_kind)
                if dst != src_fq and sig_key not in seen_calls:
                    seen_calls.add(sig_key)
                    edges.append(
                        EdgeRecord(
                            src_fqname=src_fq,
                            src_file_path=rel_path,
                            dst_fqname=dst,
                            kind=edge_kind,
                            confidence=conf,
                        )
                    )
                continue

            # JS / TS / Go / Rust call target normalization
            callee = raw_callee.strip()
            if not callee or "\n" in callee or len(callee) > 120:
                continue
            src_fq = _enclosing_symbol(line, spans, mod_fq)
            call_dst: str | None = None
            conf = "HEURISTIC"

            if "::" in callee:
                # Rust path call e.g. `risk::evaluate_guard` or `Self::new`
                head, tail = callee.split("::", 1)
                if tail in _COMMON_CALL_NOISE:
                    continue
                if head in import_map:
                    call_dst = f"{import_map[head]}::{tail}"
                    conf = "EXTRACTED"
                elif head in ("self", "Self", "crate"):
                    call_dst = callee
                    conf = "EXTRACTED"
                else:
                    call_dst = callee
                    conf = "HEURISTIC"
            elif "." in callee:
                # Member/package call e.g. `risk.Evaluate` or `this.validate`
                parts = callee.split(".")
                base, attr = parts[0], parts[-1]
                if base in _COMMON_CALL_NOISE or attr in _COMMON_CALL_NOISE:
                    continue
                if base in import_map:
                    call_dst = f"{import_map[base]}.{attr}"
                    conf = "EXTRACTED"
                elif base in ("this", "self"):
                    call_dst = local_symbols.get(attr, attr)
                    conf = "EXTRACTED" if attr in local_symbols else "HEURISTIC"
                elif len(attr) > 2:
                    call_dst = attr
                    conf = "HEURISTIC"
            else:
                if callee in _COMMON_CALL_NOISE or len(callee) <= 2:
                    continue
                if callee in import_map:
                    call_dst = import_map[callee]
                    conf = "EXTRACTED"
                elif callee in local_symbols:
                    call_dst = local_symbols[callee]
                    conf = "EXTRACTED"
                else:
                    call_dst = callee
                    conf = "HEURISTIC"

            if call_dst and call_dst != src_fq:
                sig_key = (src_fq, call_dst, edge_kind)
                if sig_key not in seen_calls:
                    seen_calls.add(sig_key)
                    edges.append(
                        EdgeRecord(
                            src_fqname=src_fq,
                            src_file_path=rel_path,
                            dst_fqname=call_dst,
                            kind=edge_kind,
                            confidence=conf,
                        )
                    )

        return symbols, edges
    finally:
        # Release syntax tree explicitly so C heap stays bounded under 150 MB
        del tree
