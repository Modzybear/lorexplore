"""Gate 2 Phase 2 tests: offline 6-language Tree-sitter parser & polyglot graph."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from lorexplore.engine import LoreEngine
from lorexplore.parser import parse_file, render_skeleton
from lorexplore.ts_parser import is_treesitter_available


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Polyglot Test",
            "-c",
            "user.email=polyglot@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_all_six_core_treesitter_grammars_loaded_offline() -> None:
    for lang in ("python", "typescript", "tsx", "javascript", "go", "rust", "shell"):
        assert is_treesitter_available(lang), f"Tree-sitter grammar missing for {lang}"


def test_typescript_and_tsx_symbols_imports_inheritance_and_calls() -> None:
    ts_code = """// Bounded rate-limit interface
export interface RateLimits {
  maxBurst: number;
}

export type Mode = "token" | "fixed";

export class BasePolicy {
  check(val: number): boolean {
    return val >= 0;
  }
}

import { recordAudit } from "./audit";

export class TokenPolicy extends BasePolicy {
  evaluate(val: number): boolean {
    recordAudit(val);
    return this.check(val);
  }
}

export const formatAlert = (msg: string): string => {
  return msg.trim();
};
"""
    parsed = parse_file("src/policy.ts", ts_code)
    names = {s.name: s for s in parsed.symbols}
    assert "RateLimits" in names and names["RateLimits"].kind == "interface"
    assert "Mode" in names and names["Mode"].kind == "type"
    assert "TokenPolicy" in names and names["TokenPolicy"].kind == "class"
    assert "evaluate" in names and names["evaluate"].fqname == "src/policy.ts::TokenPolicy.evaluate"
    assert "formatAlert" in names and names["formatAlert"].kind == "function"
    # Exact AST line bounds (not regex +20 fallback)
    assert names["RateLimits"].start_line == 2
    assert names["RateLimits"].end_line == 4
    assert "Bounded rate-limit" in names["RateLimits"].doc_summary

    edge_tuples = {(e.kind, e.dst_fqname, e.confidence) for e in parsed.edges}
    assert ("IMPORTS", "src/audit", "EXTRACTED") in edge_tuples
    assert ("INHERITS", "BasePolicy", "EXTRACTED") in edge_tuples
    assert any(
        e.kind == "CALLS" and "recordAudit" in e.dst_fqname and e.confidence == "EXTRACTED"
        for e in parsed.edges
    )

    tsx_code = """import { TokenPolicy } from "./policy";
export function StatusBanner({ value }: { value: number }) {
  const p = new TokenPolicy();
  return <div>{p.evaluate(value)}</div>;
}
"""
    tsx_parsed = parse_file("src/StatusBanner.tsx", tsx_code)
    assert any(s.name == "StatusBanner" for s in tsx_parsed.symbols)
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "src/policy" for e in tsx_parsed.edges)


def test_javascript_go_rust_and_bash_ast_extraction() -> None:
    js_code = """import { computeQuota } from "./quota.js";
export class Executor {
  run(req) {
    return computeQuota(req);
  }
}
"""
    js_parsed = parse_file("web/executor.js", js_code)
    assert any(s.fqname == "web/executor.js::Executor.run" for s in js_parsed.symbols)
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "web/quota.js" for e in js_parsed.edges)
    assert any(e.kind == "CALLS" and "computeQuota" in e.dst_fqname for e in js_parsed.edges)

    go_code = """package limiter

import (
    "fmt"
    "myorg/repo/pkg/limits"
)

// Guard enforces bounded request quotas.
type Guard struct {
    MaxBurst float64
}

func (g *Guard) Evaluate(count float64) bool {
    _ = fmt.Sprintf("%.2f", count)
    return limits.CheckBound(count, g.MaxBurst)
}
"""
    go_parsed = parse_file("pkg/limiter/guard.go", go_code)
    go_names = {s.name: s for s in go_parsed.symbols}
    assert "Guard" in go_names and go_names["Guard"].kind == "type"
    assert "Evaluate" in go_names and go_names["Evaluate"].fqname == "pkg/limiter/guard.go::Guard.Evaluate"
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "myorg/repo/pkg/limits" for e in go_parsed.edges)
    assert any(
        e.kind == "CALLS" and e.dst_fqname == "myorg/repo/pkg/limits.CheckBound" for e in go_parsed.edges
    )

    rs_code = """use crate::limits::{check_bound, MaxQuota};

/// Core Rust quota envelope.
pub struct QuotaEngine {
    pub limit: MaxQuota,
}

impl QuotaEngine {
    pub fn evaluate(&self, count: f64) -> bool {
        check_bound(count)
    }
}
"""
    rs_parsed = parse_file("src/engine.rs", rs_code)
    rs_names = {s.name: s for s in rs_parsed.symbols}
    assert "QuotaEngine" in rs_names and rs_names["QuotaEngine"].kind == "struct"
    assert "evaluate" in rs_names and rs_names["evaluate"].fqname == "src/engine.rs::QuotaEngine::evaluate"
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "crate::limits::check_bound" for e in rs_parsed.edges)
    assert any(e.kind == "CALLS" and e.dst_fqname == "crate::limits::check_bound" for e in rs_parsed.edges)

    sh_code = """#!/bin/sh
source ./lib/common.sh

# Run pre-flight health check
run_health_check() {
    verify_socket
    echo "ok"
}

verify_socket() {
    true
}
"""
    sh_parsed = parse_file("scripts/health.sh", sh_code)
    sh_names = {s.name: s for s in sh_parsed.symbols}
    assert "run_health_check" in sh_names and "verify_socket" in sh_names
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "scripts/lib/common.sh" for e in sh_parsed.edges)
    assert any(
        e.kind == "CALLS"
        and e.dst_fqname == "scripts/health.sh::verify_socket"
        and e.confidence == "EXTRACTED"
        for e in sh_parsed.edges
    )


def test_python_syntax_error_falls_back_to_treesitter_python() -> None:
    broken_py = """import os

def intact_guard(x: int) -> bool:
    return x > 0

def half_written_function(a, b
    return a + b
"""
    parsed = parse_file("broken_dirty.py", broken_py)
    names = {s.name for s in parsed.symbols}
    assert "intact_guard" in names
    assert any(e.kind == "IMPORTS" and e.dst_fqname == "os" for e in parsed.edges)


def test_polyglot_repo_end_to_end_sync_trace_and_skeleton(tmp_path: Path) -> None:
    repo = tmp_path / "polyglot_repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")

    (repo / "src").mkdir()
    (repo / "src" / "policy.ts").write_text(
        "export function checkBound(x: number): boolean {\n  return x >= -50;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "policy.test.ts").write_text(
        'import { checkBound } from "./policy";\nexport function testBound() {\n  return checkBound(-10);\n}\n',
        encoding="utf-8",
    )
    (repo / "pkg" / "risk").mkdir(parents=True)
    (repo / "pkg" / "risk" / "limits.go").write_text(
        "package risk\n\nfunc CheckLimit(v float64) bool {\n\treturn v > 0\n}\n",
        encoding="utf-8",
    )
    (repo / "pkg" / "risk" / "limits_test.go").write_text(
        "package risk\n\nfunc TestCheckLimit() {\n\tCheckLimit(5.0)\n}\n",
        encoding="utf-8",
    )
    (repo / "crates").mkdir()
    (repo / "crates" / "guard.rs").write_text(
        "pub fn enforce_cap(v: f64) -> bool {\n    v >= -100.0\n}\n",
        encoding="utf-8",
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "feat: initial polyglot TS/Go/Rust repo")

    db = tmp_path / "polyglot.db"
    with LoreEngine(repo, db_path=db) as eng:
        sync_res = eng.sync(incremental=False)
        assert sync_res["status"] == "ok"
        assert sync_res["data"]["stats"]["files"] == 5

        # Cross-file TypeScript test trace
        tr = eng.trace_graph(target="src/policy.ts", direction="tests", depth=2)
        assert tr["status"] == "ok"
        assert any(e["src_file"] == "src/policy.test.ts" for e in tr["data"]["edges"])

        # Go test discovery via *_test.go
        loc = eng.locate(query="CheckLimit", scope="code")
        assert loc["status"] == "ok"
        assert any("pkg/risk/limits.go" in h["location"] for h in loc["data"]["hits"])

        # Compact skeleton rendering for Rust
        skel = render_skeleton("crates/guard.rs", (repo / "crates" / "guard.rs").read_text(encoding="utf-8"))
        assert "enforce_cap" in skel


def test_cli_still_defers_treesitter_imports() -> None:
    code = (
        "import sys; "
        "from click.testing import CliRunner; "
        "from lorexplore.cli import main; "
        "r = CliRunner().invoke(main, ['--help']); "
        "assert r.exit_code == 0; "
        "assert 'tree_sitter' not in sys.modules, 'tree_sitter eagerly imported!'; "
        "assert 'lorexplore.ts_parser' not in sys.modules, 'ts_parser eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
