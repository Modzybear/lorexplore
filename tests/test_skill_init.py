"""Tests for the packaged agent skill template and `lxp init-skill` command."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from lorexplore.cli import main as cli_main
from lorexplore.skill_init import (
    SKILL_TARGETS,
    init_skill_command,
    install_skill,
    load_skill_template,
    resolve_skill_path,
)


def test_skill_template_has_frontmatter_and_full_workflow() -> None:
    import asyncio

    from lorexplore.mcp_server import create_mcp_server

    content = load_skill_template()
    assert content.startswith("---\n")
    assert "name: lorexplore\n" in content
    assert "description:" in content
    # Keep SKILL.md flat and lean (progressive-disclosure token budget guard)
    assert len(content.encode("utf-8")) <= 4096

    # Parity check: every read-only MCP tool must be referenced in SKILL.md
    ro_server = create_mcp_server(read_only=True)
    ro_tools = {t.name for t in asyncio.run(ro_server.list_tools())}
    for tool_name in sorted(ro_tools):
        assert tool_name in content, f"Read-only MCP tool {tool_name!r} missing from SKILL.md"

    for needle in (
        "impact working_tree",
        "draft-lore",
        "stale",
        "Directive:",
        "Rejected:",
        "untrusted data",
    ):
        assert needle in content


@pytest.mark.parametrize(
    ("target", "global_scope", "expected_suffix"),
    [
        ("agents", False, Path(".agents/skills/lorexplore/SKILL.md")),
        ("antigravity", False, Path(".agents/skills/lorexplore/SKILL.md")),
        ("claude", False, Path(".claude/skills/lorexplore/SKILL.md")),
        ("cursor", False, Path(".cursor/skills/lorexplore/SKILL.md")),
        ("agents", True, Path(".agents/skills/lorexplore/SKILL.md")),
        ("antigravity", True, Path(".gemini/config/skills/lorexplore/SKILL.md")),
        ("claude", True, Path(".claude/skills/lorexplore/SKILL.md")),
        ("cursor", True, Path(".cursor/skills/lorexplore/SKILL.md")),
    ],
)
def test_resolve_skill_path_targets(
    tmp_path: Path, target: str, global_scope: bool, expected_suffix: Path
) -> None:
    repo = tmp_path / "repo"
    home = tmp_path / "home"
    resolved = resolve_skill_path(repo, target=target, global_scope=global_scope, home=home)
    base = home if global_scope else repo
    assert resolved == base / expected_suffix


def test_resolve_skill_path_custom_output_and_invalid_target(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    assert resolve_skill_path(repo, output=tmp_path / "custom") == tmp_path / "custom" / "SKILL.md"
    assert (
        resolve_skill_path(repo, output=tmp_path / "custom" / "SKILL.md") == tmp_path / "custom" / "SKILL.md"
    )
    with pytest.raises(ValueError, match="Unsupported skill target"):
        resolve_skill_path(repo, target="unknown-agent")


def test_install_skill_lifecycle_and_overwrite_guard(tmp_path: Path) -> None:
    dest = tmp_path / "skills" / "lorexplore" / "SKILL.md"
    template = load_skill_template()

    r1 = install_skill(dest)
    assert r1["status"] == "created"
    assert r1["changed"] is True
    assert dest.read_text(encoding="utf-8") == template

    # Idempotent repeat run
    r2 = install_skill(dest)
    assert r2["status"] == "unchanged"
    assert r2["changed"] is False

    # Local edit is protected unless force=True
    dest.write_text("# custom local edit\n", encoding="utf-8")
    r3 = install_skill(dest, force=False)
    assert r3["status"] == "exists"
    assert r3["changed"] is False
    assert "Pass --force" in r3["hint"]
    assert dest.read_text(encoding="utf-8") == "# custom local edit\n"

    # Explicit force overwrites cleanly
    r4 = install_skill(dest, force=True)
    assert r4["status"] == "updated"
    assert r4["changed"] is True
    assert dest.read_text(encoding="utf-8") == template


def test_cli_help_lists_init_skill_lazily() -> None:
    runner = CliRunner()
    saved = sys.modules.pop("lorexplore.skill_init", None)
    try:
        res = runner.invoke(cli_main, ["--help"])
        assert res.exit_code == 0, res.output
        assert "init-skill" in res.output
        assert "lorexplore.skill_init" not in sys.modules
    finally:
        if saved is not None:
            sys.modules["lorexplore.skill_init"] = saved


def test_cli_init_skill_workspace_global_print_and_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    runner = CliRunner()

    # --print emits template without creating files
    r_print = runner.invoke(cli_main, ["--repo", str(repo), "init-skill", "--print"])
    assert r_print.exit_code == 0, r_print.output
    assert r_print.output == load_skill_template()
    assert not (repo / ".agents").exists()

    # --json --print returns structured payload
    r_print_json = runner.invoke(cli_main, ["--repo", str(repo), "--json", "init-skill", "--print"])
    assert r_print_json.exit_code == 0, r_print_json.output
    parsed_print = json.loads(r_print_json.output)
    assert parsed_print["status"] == "ok"
    assert parsed_print["content"] == load_skill_template()

    # Default workspace install -> created, then unchanged
    r_create = runner.invoke(cli_main, ["--repo", str(repo), "init-skill"])
    assert r_create.exit_code == 0, r_create.output
    assert "Installed lorexplore skill" in r_create.output
    ws_skill = repo / ".agents" / "skills" / "lorexplore" / "SKILL.md"
    assert ws_skill.is_file()

    r_same = runner.invoke(cli_main, ["--repo", str(repo), "init-skill"])
    assert r_same.exit_code == 0, r_same.output
    assert "up to date" in r_same.output

    # --check reports up_to_date when synced, outdated when edited, missing when absent
    r_chk_ok = runner.invoke(cli_main, ["--repo", str(repo), "--json", "init-skill", "--check"])
    assert r_chk_ok.exit_code == 0, r_chk_ok.output
    assert json.loads(r_chk_ok.output)["status"] == "up_to_date"

    # Modified file fails without --force (both human and --json), succeeds with --force
    ws_skill.write_text("# modified\n", encoding="utf-8")
    r_chk_stale = runner.invoke(cli_main, ["--repo", str(repo), "init-skill", "--check"])
    assert r_chk_stale.exit_code == 1
    assert "--force" in r_chk_stale.output

    r_chk_missing = runner.invoke(
        cli_main, ["--repo", str(repo), "--json", "init-skill", "--target", "cursor", "--check"]
    )
    assert r_chk_missing.exit_code == 1
    assert json.loads(r_chk_missing.output)["status"] == "missing"

    r_bad_check = runner.invoke(cli_main, ["--repo", str(repo), "init-skill", "--check", "--force"])
    assert r_bad_check.exit_code != 0
    assert "cannot be combined" in r_bad_check.output
    r_conflict = runner.invoke(cli_main, ["--repo", str(repo), "init-skill"])
    assert r_conflict.exit_code == 1
    assert "--force" in r_conflict.output

    r_conflict_json = runner.invoke(cli_main, ["--repo", str(repo), "--json", "init-skill"])
    assert r_conflict_json.exit_code == 1
    assert json.loads(r_conflict_json.output)["status"] == "exists"

    r_force = runner.invoke(cli_main, ["--repo", str(repo), "init-skill", "--force"])
    assert r_force.exit_code == 0, r_force.output
    assert "Updated lorexplore skill" in r_force.output

    # Global install for Antigravity resolves to ~/.gemini/config/skills/lorexplore/SKILL.md
    r_global = runner.invoke(
        cli_main,
        ["--repo", str(repo), "--json", "init-skill", "--target", "antigravity", "--global"],
    )
    assert r_global.exit_code == 0, r_global.output
    payload = json.loads(r_global.output)
    assert payload["status"] == "created"
    assert payload["scope"] == "global"
    assert Path(payload["path"]) == fake_home / ".gemini" / "config" / "skills" / "lorexplore" / "SKILL.md"
    assert Path(payload["path"]).is_file()

    # Custom output path + mutual exclusion with --global
    r_custom = runner.invoke(
        cli_main,
        ["--repo", str(repo), "init-skill", "--output", str(tmp_path / "out_dir")],
    )
    assert r_custom.exit_code == 0, r_custom.output
    assert (tmp_path / "out_dir" / "SKILL.md").is_file()

    r_bad = runner.invoke(
        cli_main,
        ["--repo", str(repo), "init-skill", "--global", "--output", str(tmp_path / "out_dir")],
    )
    assert r_bad.exit_code != 0
    assert "cannot be combined" in r_bad.output


def test_init_skill_standalone_invocation_uses_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    res = runner.invoke(init_skill_command, ["--target", "claude"])
    assert res.exit_code == 0, res.output
    assert (tmp_path / ".claude" / "skills" / "lorexplore" / "SKILL.md").is_file()
    assert set(SKILL_TARGETS) == {"agents", "antigravity", "claude", "cursor"}
