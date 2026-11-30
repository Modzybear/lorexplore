"""Install the portable lorexplore agent skill (`SKILL.md`) for coding agents."""

from __future__ import annotations

import json
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import click

SKILL_TARGETS: tuple[str, ...] = ("agents", "antigravity", "claude", "cursor")

_WORKSPACE_REL_PATHS: dict[str, Path] = {
    "agents": Path(".agents/skills/lorexplore/SKILL.md"),
    "antigravity": Path(".agents/skills/lorexplore/SKILL.md"),
    "claude": Path(".claude/skills/lorexplore/SKILL.md"),
    "cursor": Path(".cursor/skills/lorexplore/SKILL.md"),
}

_GLOBAL_REL_PATHS: dict[str, Path] = {
    "agents": Path(".agents/skills/lorexplore/SKILL.md"),
    "antigravity": Path(".gemini/config/skills/lorexplore/SKILL.md"),
    "claude": Path(".claude/skills/lorexplore/SKILL.md"),
    "cursor": Path(".cursor/skills/lorexplore/SKILL.md"),
}


def load_skill_template() -> str:
    """Load the canonical packaged `SKILL.md` template."""
    return resources.files("lorexplore").joinpath("templates/SKILL.md").read_text(encoding="utf-8")


def resolve_skill_path(
    repo_root: Path,
    *,
    target: str = "agents",
    global_scope: bool = False,
    output: Path | None = None,
    home: Path | None = None,
) -> Path:
    """Resolve the destination `SKILL.md` path for a target agent or custom output path."""
    if output is not None:
        resolved = output.expanduser()
        return resolved if resolved.name == "SKILL.md" else resolved / "SKILL.md"
    if target not in _WORKSPACE_REL_PATHS:
        supported = ", ".join(SKILL_TARGETS)
        raise ValueError(f"Unsupported skill target {target!r}. Expected one of: {supported}")
    if global_scope:
        base_home = (home if home is not None else Path.home()).expanduser()
        return base_home / _GLOBAL_REL_PATHS[target]
    return repo_root / _WORKSPACE_REL_PATHS[target]


def install_skill(dest: Path, *, force: bool = False) -> dict[str, Any]:
    """Write the packaged `SKILL.md` to `dest` with overwrite protection."""
    content = load_skill_template()
    existed = dest.exists()
    if existed:
        existing = dest.read_text(encoding="utf-8", errors="ignore")
        if existing == content:
            return {
                "status": "unchanged",
                "path": str(dest),
                "bytes": len(content.encode("utf-8")),
                "changed": False,
            }
        if not force:
            return {
                "status": "exists",
                "path": str(dest),
                "bytes": len(existing.encode("utf-8")),
                "changed": False,
                "hint": f"Skill already exists at {dest} with local changes. Pass --force to overwrite.",
            }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return {
        "status": "updated" if existed else "created",
        "path": str(dest),
        "bytes": len(content.encode("utf-8")),
        "changed": True,
    }


def check_skill(dest: Path) -> dict[str, Any]:
    """Compare an installed `SKILL.md` against the packaged template without writing."""
    expected = load_skill_template()
    if not dest.is_file():
        return {
            "status": "missing",
            "path": str(dest),
            "up_to_date": False,
            "hint": f"Skill not installed at {dest}. Run `lxp init-skill` to install.",
        }
    current = dest.read_text(encoding="utf-8", errors="ignore")
    if current == expected:
        return {
            "status": "up_to_date",
            "path": str(dest),
            "bytes": len(expected.encode("utf-8")),
            "up_to_date": True,
        }
    return {
        "status": "outdated",
        "path": str(dest),
        "bytes": len(current.encode("utf-8")),
        "up_to_date": False,
        "hint": f"Skill at {dest} differs from the packaged template. Run `lxp init-skill --force` to refresh.",
    }


def _emit_skill_result(res: dict[str, Any], *, as_json: bool) -> None:
    failing = res["status"] in ("exists", "missing", "outdated")
    if as_json:
        click.echo(json.dumps(res, indent=2))
        if failing:
            sys.exit(1)
        return
    status = res["status"]
    if failing:
        click.echo(f"ERROR: {res['hint']}", err=True)
        sys.exit(1)
    if status in ("unchanged", "up_to_date"):
        click.echo(f"lorexplore skill is up to date: {res['path']}")
        return
    verb = "Updated" if status == "updated" else "Installed"
    click.echo(f"{verb} lorexplore skill: {res['path']} ({res['bytes']} bytes)")


def _validate_init_skill_flags(
    *, output: Path | None, global_scope: bool, check_only: bool, print_only: bool, force: bool
) -> None:
    if output is not None and global_scope:
        raise click.UsageError("--output cannot be combined with --global.")
    if check_only and (print_only or force):
        raise click.UsageError("--check cannot be combined with --print or --force.")


def _emit_printed_skill(*, target: str, as_json: bool) -> None:
    content = load_skill_template()
    if as_json:
        click.echo(json.dumps({"status": "ok", "target": target, "content": content}, indent=2))
    else:
        click.echo(content, nl=False)


@click.command("init-skill")
@click.option(
    "--target",
    type=click.Choice(SKILL_TARGETS),
    default="agents",
    show_default=True,
    help="Agent skill convention to target (agents, antigravity, claude, cursor).",
)
@click.option(
    "--global",
    "global_scope",
    is_flag=True,
    help="Install to user-global skill directory instead of the repository.",
)
@click.option(
    "-o",
    "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Custom output directory or SKILL.md path (cannot be combined with --global).",
)
@click.option("--force", is_flag=True, help="Overwrite an existing modified SKILL.md.")
@click.option(
    "--check", "check_only", is_flag=True, help="Exit 0 if installed SKILL.md matches template, else 1."
)
@click.option("--print", "print_only", is_flag=True, help="Print SKILL.md to stdout without writing.")
@click.pass_context
def init_skill_command(
    ctx: click.Context,
    target: str,
    global_scope: bool,
    output: Path | None,
    force: bool,
    check_only: bool,
    print_only: bool,
) -> None:
    """Install the portable lorexplore agent skill (SKILL.md) for coding agents."""
    _validate_init_skill_flags(
        output=output, global_scope=global_scope, check_only=check_only, print_only=print_only, force=force
    )
    ctx_obj = ctx.obj if isinstance(ctx.obj, dict) else {}
    as_json = bool(ctx_obj.get("as_json", False))
    if print_only:
        _emit_printed_skill(target=target, as_json=as_json)
        return

    repo_root = Path(ctx_obj["repo"]) if "repo" in ctx_obj else Path.cwd()
    dest = resolve_skill_path(repo_root, target=target, global_scope=global_scope, output=output)
    res = check_skill(dest) if check_only else install_skill(dest, force=force)
    res["target"] = target
    res["scope"] = "custom" if output is not None else ("global" if global_scope else "workspace")
    _emit_skill_result(res, as_json=as_json)
