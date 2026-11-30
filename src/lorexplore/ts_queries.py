"""Tree-sitter S-expression queries, language dispatch table, and call-noise filters."""

from __future__ import annotations

TS_LANG_MAP: dict[str, str] = {
    "typescript": "typescript",
    "tsx": "tsx",
    "javascript": "javascript",
    "go": "go",
    "rust": "rust",
    "shell": "bash",
    "bash": "bash",
    "python": "python",
}

GRAMMAR_LOADERS: dict[str, tuple[str, str]] = {
    "typescript": ("tree_sitter_typescript", "language_typescript"),
    "tsx": ("tree_sitter_typescript", "language_tsx"),
    "javascript": ("tree_sitter_javascript", "language"),
    "go": ("tree_sitter_go", "language"),
    "rust": ("tree_sitter_rust", "language"),
    "bash": ("tree_sitter_bash", "language"),
    "python": ("tree_sitter_python", "language"),
}

DEF_CAPTURE_MAP: tuple[tuple[str, str, str], ...] = (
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

TS_QUERIES: dict[str, str] = {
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

COMMON_CALL_NOISE: frozenset[str] = frozenset(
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
