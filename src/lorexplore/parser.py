"""Deterministic structural parser & AST skeletonizer.

Uses Python's built-in `ast` module for exact Python symbols, signatures,
docstrings, imports, inheritance, and call edges (EXTRACTED vs HEURISTIC),
paired with lightweight structural extractors for Markdown, Shell, JS/TS,
Go, Rust, YAML, and SQL. Designed with a clean plug-in seam for Tree-sitter
grammars in Phase 2.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .models import EdgeRecord, FileRecord, SymbolRecord

EXT_LANG_MAP: dict[str, str] = {
    ".py": "python",
    ".md": "markdown",
    ".sh": "shell",
    ".bash": "shell",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".rs": "rust",
    ".go": "go",
    ".sql": "sql",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
    ".toml": "toml",
}

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        ".venv-agent",
        "venv",
        "node_modules",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "dist",
        "build",
        ".tox",
        "htmlcov",
        "logs",
        ".next",
        "target",
    }
)

MAX_PARSE_BYTES = 512 * 1024  # Skip huge generated/minified blobs > 512 KiB


@dataclass
class ParsedFile:
    file: FileRecord
    symbols: list[SymbolRecord] = field(default_factory=list)
    edges: list[EdgeRecord] = field(default_factory=list)


def detect_lang(rel_path: str) -> str | None:
    p = Path(rel_path)
    if p.name in ("Dockerfile", "Makefile", "Tiltfile"):
        return p.name.lower()
    return EXT_LANG_MAP.get(p.suffix.lower())


def is_test_path(rel_path: str) -> bool:
    low = rel_path.lower()
    parts = Path(low).parts
    name = Path(low).name
    return (
        "tests" in parts
        or "test" in parts
        or "__tests__" in parts
        or name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", "_test.rs"))
        or ".spec." in name
        or ".test." in name
    )


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _first_doc_line(doc: str | None) -> str:
    if not doc:
        return ""
    for line in doc.strip().splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned[:180]
    return ""


def _module_fqname(rel_path: str) -> str:
    p = Path(rel_path)
    if p.suffix == ".py":
        parts = list(p.with_suffix("").parts)
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts) if parts else p.stem
    return rel_path


def _format_py_args(args: ast.arguments) -> str:
    parts: list[str] = []
    all_pos = list(args.posonlyargs) + list(args.args)
    defaults_offset = len(all_pos) - len(args.defaults)
    for idx, arg in enumerate(all_pos):
        seg = arg.arg
        if arg.annotation is not None:
            with contextlib.suppress(Exception):
                seg += f": {ast.unparse(arg.annotation)}"
        if idx >= defaults_offset:
            seg += "=..."
        parts.append(seg)
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    elif args.kwonlyargs:
        parts.append("*")
    for arg, default in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        seg = arg.arg
        if arg.annotation is not None:
            with contextlib.suppress(Exception):
                seg += f": {ast.unparse(arg.annotation)}"
        if default is not None:
            seg += "=..."
        parts.append(seg)
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _format_py_func_sig(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    ret = ""
    if node.returns is not None:
        with contextlib.suppress(Exception):
            ret = f" -> {ast.unparse(node.returns)}"
    return f"{prefix}{node.name}({_format_py_args(node.args)}){ret}"


def _resolve_attr_call(
    base: str, attr: str, import_map: dict[str, str], class_fqname: str | None
) -> tuple[str | None, str]:
    if base == "self" and class_fqname:
        return f"{class_fqname}.{attr}", "EXTRACTED"
    if base in import_map:
        return f"{import_map[base]}.{attr}", "EXTRACTED"
    if len(attr) > 2 and attr not in _COMMON_METHOD_NOISE:
        return attr, "HEURISTIC"
    return None, "HEURISTIC"


def _resolve_call_target(
    func: ast.expr,
    local_symbols: set[str],
    import_map: dict[str, str],
    class_fqname: str | None,
) -> tuple[str | None, str]:
    if isinstance(func, ast.Name):
        name = func.id
        if name in import_map:
            return import_map[name], "EXTRACTED"
        if name in local_symbols:
            return name, "EXTRACTED"
        if len(name) > 2 and name not in _PY_BUILTINS:
            return name, "HEURISTIC"
        return None, "HEURISTIC"
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return _resolve_attr_call(func.value.id, func.attr, import_map, class_fqname)
    return None, "HEURISTIC"


def _extract_calls_from_node(
    node: ast.AST,
    src_fqname: str,
    src_file_path: str,
    local_symbols: set[str],
    import_map: dict[str, str],
    is_test: bool,
    class_fqname: str | None = None,
) -> list[EdgeRecord]:
    edges: list[EdgeRecord] = []
    seen: set[tuple[str, str]] = set()
    edge_kind = "TESTS" if is_test else "CALLS"

    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        dst, conf = _resolve_call_target(child.func, local_symbols, import_map, class_fqname)
        if dst and dst != src_fqname and (dst, edge_kind) not in seen:
            seen.add((dst, edge_kind))
            edges.append(
                EdgeRecord(
                    src_fqname=src_fqname,
                    src_file_path=src_file_path,
                    dst_fqname=dst,
                    kind=edge_kind,
                    confidence=conf,
                )
            )
    return edges


_PY_BUILTINS = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "bytes",
        "chr",
        "dict",
        "dir",
        "enumerate",
        "filter",
        "float",
        "frozenset",
        "getattr",
        "hasattr",
        "hash",
        "int",
        "isinstance",
        "issubclass",
        "iter",
        "len",
        "list",
        "map",
        "max",
        "min",
        "next",
        "object",
        "open",
        "ord",
        "pow",
        "print",
        "range",
        "repr",
        "reversed",
        "round",
        "set",
        "setattr",
        "slice",
        "sorted",
        "str",
        "sum",
        "super",
        "tuple",
        "type",
        "vars",
        "zip",
    }
)
_COMMON_METHOD_NOISE = frozenset(
    {
        "get",
        "set",
        "append",
        "extend",
        "items",
        "keys",
        "values",
        "update",
        "strip",
        "split",
        "join",
        "lower",
        "upper",
        "replace",
        "startswith",
        "endswith",
        "format",
        "encode",
        "decode",
        "read",
        "write",
        "close",
        "info",
        "debug",
        "warning",
        "error",
        "exception",
        "pop",
        "add",
        "copy",
    }
)


def _collect_import_from(
    node: ast.ImportFrom,
    mod_fq: str,
    import_map: dict[str, str],
    add_imp: Callable[[str], None],
) -> None:
    base_mod = node.module or ""
    if node.level > 0:
        pkg_parts = mod_fq.split(".")[: -node.level]
        base_mod = ".".join([*pkg_parts, base_mod]).strip(".")
    for alias in node.names:
        if alias.name == "*":
            add_imp(base_mod)
            continue
        target = f"{base_mod}.{alias.name}" if base_mod else alias.name
        import_map[alias.asname or alias.name] = target
        add_imp(target)


def _collect_python_imports(
    tree: ast.Module, mod_fq: str, rel_path: str
) -> tuple[dict[str, str], list[EdgeRecord]]:
    import_map: dict[str, str] = {}
    edges: list[EdgeRecord] = []
    seen_imports: set[str] = set()

    def _add_imp(dst: str) -> None:
        if dst and dst not in seen_imports:
            seen_imports.add(dst)
            edges.append(
                EdgeRecord(
                    src_fqname=mod_fq,
                    src_file_path=rel_path,
                    dst_fqname=dst,
                    kind="IMPORTS",
                    confidence="EXTRACTED",
                )
            )

    for walk_node in ast.walk(tree):
        if isinstance(walk_node, ast.Import):
            for alias in walk_node.names:
                import_map[alias.asname or alias.name.split(".")[0]] = alias.name
                _add_imp(alias.name)
        elif isinstance(walk_node, ast.ImportFrom):
            _collect_import_from(walk_node, mod_fq, import_map, _add_imp)
    return import_map, edges


def _extract_python_func(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    fq: str,
    kind: str,
    rel_path: str,
    lines: list[str],
    local_symbols: set[str],
    import_map: dict[str, str],
    is_test: bool,
    class_fqname: str | None = None,
) -> tuple[SymbolRecord, list[EdgeRecord]]:
    start = node.lineno
    end = getattr(node, "end_lineno", start) or start
    src_slice = "\n".join(lines[start - 1 : end])
    sym = SymbolRecord(
        file_path=rel_path,
        fqname=fq,
        name=node.name,
        kind=kind,
        signature=_format_py_func_sig(node),
        doc_summary=_first_doc_line(ast.get_docstring(node)),
        start_line=start,
        end_line=end,
        ast_hash=_sha256_short(src_slice),
    )
    edges = _extract_calls_from_node(
        node, fq, rel_path, local_symbols, import_map, is_test, class_fqname=class_fqname
    )
    return sym, edges


def _extract_python_class(
    node: ast.ClassDef,
    *,
    mod_fq: str,
    rel_path: str,
    lines: list[str],
    local_symbols: set[str],
    import_map: dict[str, str],
    is_test: bool,
) -> tuple[list[SymbolRecord], list[EdgeRecord]]:
    cls_fq = f"{mod_fq}.{node.name}"
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    base_names: list[str] = []
    for b in node.bases:
        try:
            b_str = ast.unparse(b)
        except Exception:
            b_str = ""
        if b_str:
            base_names.append(b_str)
            edges.append(
                EdgeRecord(
                    src_fqname=cls_fq,
                    src_file_path=rel_path,
                    dst_fqname=import_map.get(b_str, b_str),
                    kind="INHERITS",
                    confidence="EXTRACTED",
                )
            )
    bases_str = f"({', '.join(base_names)})" if base_names else ""
    start = node.lineno
    end = getattr(node, "end_lineno", start) or start
    symbols.append(
        SymbolRecord(
            file_path=rel_path,
            fqname=cls_fq,
            name=node.name,
            kind="class",
            signature=f"class {node.name}{bases_str}",
            doc_summary=_first_doc_line(ast.get_docstring(node)),
            start_line=start,
            end_line=end,
            ast_hash=_sha256_short("\n".join(lines[start - 1 : end])),
        )
    )
    for item in node.body:
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            m_sym, m_edges = _extract_python_func(
                item,
                fq=f"{cls_fq}.{item.name}",
                kind="method",
                rel_path=rel_path,
                lines=lines,
                local_symbols=local_symbols,
                import_map=import_map,
                is_test=is_test,
                class_fqname=cls_fq,
            )
            symbols.append(m_sym)
            edges.extend(m_edges)
    return symbols, edges


def _extract_python_constant(
    node: ast.Assign, mod_fq: str, rel_path: str, lines: list[str]
) -> SymbolRecord | None:
    if len(node.targets) != 1:
        return None
    tgt = node.targets[0]
    if not (isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 3):
        return None
    start = node.lineno
    end = getattr(node, "end_lineno", start) or start
    line_preview = lines[start - 1].strip()[:120] if start - 1 < len(lines) else tgt.id
    return SymbolRecord(
        file_path=rel_path,
        fqname=f"{mod_fq}.{tgt.id}",
        name=tgt.id,
        kind="constant",
        signature=line_preview,
        doc_summary="",
        start_line=start,
        end_line=end,
        ast_hash=_sha256_short(line_preview),
    )


def _parse_python(rel_path: str, content: str, file_rec: FileRecord) -> ParsedFile:
    parsed = ParsedFile(file=file_rec)
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        from .ts_parser import parse_with_treesitter

        ts_res = parse_with_treesitter(rel_path, content, file_rec)
        if ts_res is not None:
            parsed.symbols, parsed.edges = ts_res
        return parsed

    mod_fq = _module_fqname(rel_path)
    lines = content.splitlines()
    parsed.symbols.append(
        SymbolRecord(
            file_path=rel_path,
            fqname=mod_fq,
            name=Path(rel_path).stem,
            kind="module",
            signature=f"module {mod_fq}",
            doc_summary=_first_doc_line(ast.get_docstring(tree)),
            start_line=1,
            end_line=max(1, len(lines)),
            ast_hash=_sha256_short(content[:2048]),
        )
    )

    local_symbols = {
        stmt.name
        for stmt in tree.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    }
    import_map, imp_edges = _collect_python_imports(tree, mod_fq, rel_path)
    parsed.edges.extend(imp_edges)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sym, edges = _extract_python_func(
                node,
                fq=f"{mod_fq}.{node.name}",
                kind="function",
                rel_path=rel_path,
                lines=lines,
                local_symbols=local_symbols,
                import_map=import_map,
                is_test=file_rec.is_test,
            )
            parsed.symbols.append(sym)
            parsed.edges.extend(edges)
        elif isinstance(node, ast.ClassDef):
            c_syms, c_edges = _extract_python_class(
                node,
                mod_fq=mod_fq,
                rel_path=rel_path,
                lines=lines,
                local_symbols=local_symbols,
                import_map=import_map,
                is_test=file_rec.is_test,
            )
            parsed.symbols.extend(c_syms)
            parsed.edges.extend(c_edges)
        elif isinstance(node, ast.Assign):
            const_sym = _extract_python_constant(node, mod_fq, rel_path, lines)
            if const_sym is not None:
                parsed.symbols.append(const_sym)
    return parsed


_MD_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_SHELL_FUNC_RE = re.compile(r"^(?:function\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*\)\s*\{?")
_JS_DEF_RE = re.compile(
    r"^(?:export\s+)?(?:default\s+)?(?:async\s+)?(function|class|interface|type|const)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)
_RUST_DEF_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_GO_DEF_RE = re.compile(r"^(func|type)\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)")


def _parse_markdown_sections(rel_path: str, lines: list[str]) -> list[SymbolRecord]:
    headings: list[tuple[int, str]] = []
    for idx, line in enumerate(lines, start=1):
        m = _MD_HEADING_RE.match(line)
        if m:
            headings.append((idx, m.group(2).strip()))
    symbols: list[SymbolRecord] = []
    for i, (start, title) in enumerate(headings):
        end = headings[i + 1][0] - 1 if i + 1 < len(headings) else max(start, len(lines))
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:48]
        symbols.append(
            SymbolRecord(
                file_path=rel_path,
                fqname=f"{rel_path}#{slug}",
                name=title[:80],
                kind="section",
                signature=lines[start - 1].strip()[:120],
                doc_summary="",
                start_line=start,
                end_line=end,
                ast_hash=_sha256_short(lines[start - 1]),
            )
        )
    return symbols


def _parse_generic(rel_path: str, content: str, file_rec: FileRecord) -> ParsedFile:
    parsed = ParsedFile(file=file_rec)
    lines = content.splitlines()
    lang = file_rec.lang
    if lang == "markdown":
        parsed.symbols.extend(_parse_markdown_sections(rel_path, lines))
        return parsed

    pattern = {
        "shell": _SHELL_FUNC_RE,
        "javascript": _JS_DEF_RE,
        "typescript": _JS_DEF_RE,
        "rust": _RUST_DEF_RE,
        "go": _GO_DEF_RE,
    }.get(lang)
    if not pattern:
        return parsed
    for idx, line in enumerate(lines, start=1):
        m = pattern.match(line.strip())
        if not m:
            continue
        name = m.group(m.lastindex or 1)
        kind = m.group(1) if (m.lastindex or 1) >= 2 else "function"
        parsed.symbols.append(
            SymbolRecord(
                file_path=rel_path,
                fqname=f"{rel_path}::{name}",
                name=name,
                kind=kind,
                signature=line.strip()[:140],
                doc_summary="",
                start_line=idx,
                end_line=min(len(lines), idx + 20),
                ast_hash=_sha256_short(line),
            )
        )
    return parsed


_TS_SUPPORTED_LANGS = frozenset({"typescript", "tsx", "javascript", "go", "rust", "shell"})


def parse_file(rel_path: str, content: str) -> ParsedFile:
    """Parse source text into FileRecord, SymbolRecords, and EdgeRecords."""
    lang = detect_lang(rel_path) or "text"
    lines = content.splitlines()
    file_rec = FileRecord(
        path=rel_path,
        lang=lang,
        content_sha=_sha256_short(content),
        loc=len(lines),
        is_test=is_test_path(rel_path),
    )
    if lang == "python":
        return _parse_python(rel_path, content, file_rec)
    if lang in _TS_SUPPORTED_LANGS:
        from .ts_parser import parse_with_treesitter

        ts_res = parse_with_treesitter(rel_path, content, file_rec)
        if ts_res is not None:
            return ParsedFile(file=file_rec, symbols=ts_res[0], edges=ts_res[1])
    return _parse_generic(rel_path, content, file_rec)


def _render_py_class_skeleton(node: ast.ClassDef) -> list[str]:
    bases = ""
    if node.bases:
        with contextlib.suppress(Exception):
            bases = "(" + ", ".join(ast.unparse(b) for b in node.bases) + ")"
    lines = [f"L{node.lineno}: class {node.name}{bases}:"]
    doc = _first_doc_line(ast.get_docstring(node))
    if doc:
        lines.append(f'    """{doc}"""')
    lines.extend(
        f"    L{item.lineno}: {_format_py_func_sig(item)}: ..."
        for item in node.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    return lines


def _render_py_node_skeleton(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        lines = [f"L{node.lineno}: {_format_py_func_sig(node)}:"]
        doc = _first_doc_line(ast.get_docstring(node))
        if doc:
            lines.append(f'    """{doc}"""')
        lines.append("    ...")
        return lines
    if isinstance(node, ast.ClassDef):
        return _render_py_class_skeleton(node)
    if isinstance(node, ast.Assign) and len(node.targets) == 1:
        tgt = node.targets[0]
        if isinstance(tgt, ast.Name) and tgt.id.isupper() and len(tgt.id) >= 3:
            return [f"L{node.lineno}: {tgt.id} = ..."]
    return []


def render_skeleton(rel_path: str, content: str) -> str:
    """Render an ultra-compact signature + docstring skeleton (~70% token savings)."""
    lang = detect_lang(rel_path) or "text"
    if lang != "python":
        parsed = parse_file(rel_path, content)
        if not parsed.symbols:
            return "\n".join(content.splitlines()[:25])
        return "\n".join(f"L{s.start_line}: {s.signature}" for s in parsed.symbols)

    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError:
        return "\n".join(content.splitlines()[:30])

    out: list[str] = []
    mod_doc = _first_doc_line(ast.get_docstring(tree))
    if mod_doc:
        out.append(f'"""{mod_doc}"""')
    for node in tree.body:
        out.extend(_render_py_node_skeleton(node))
    return "\n".join(out)
