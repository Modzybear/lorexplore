"""Unit & Git-integration tests for automated PEP 440 release version calculation."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# Allow importing scripts/compute_next_version.py directly during test runs.
_SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import compute_next_version as cnv  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test User",
            "-c",
            "user.email=test@example.com",
            *args,
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return proc.stdout.strip()


def _commit(repo: Path, filename: str, content: str, message: str) -> None:
    (repo / filename).write_text(content, encoding="utf-8")
    _git(repo, "add", filename)
    _git(repo, "commit", "-m", message)


def test_parse_tag_and_ordering() -> None:
    tags = ["v0.1.0", "v0.1.0a2", "v0.1.0rc1", "v0.1.0a10", "v0.1.0b1", "v0.1.0a1", "not-a-tag"]
    parsed = [v for t in tags if (v := cnv.parse_tag(t)) is not None]
    ordered = [v.tag for v in sorted(parsed, key=lambda v: v.sort_key())]
    assert ordered == ["v0.1.0a1", "v0.1.0a2", "v0.1.0a10", "v0.1.0b1", "v0.1.0rc1", "v0.1.0"]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        (["docs: update readme", "chore(deps): bump ruff", "test: add fuzz case"], "none"),
        (["refactor: simplify helpers"], "none"),
        (["fix: handle empty index"], "patch"),
        (["perf(sqlite): avoid full scan"], "patch"),
        (["fix: typo", "feat(mcp): add timeline tool"], "minor"),
        (["feat!: rename CLI option"], "major"),
        (["refactor: drop legacy hook\n\nBREAKING CHANGE: requires Python 3.11+"], "major"),
    ],
)
def test_classify_commits(messages: list[str], expected: str) -> None:
    assert cnv.classify_commits(messages) == expected


def test_auto_lifecycle_alpha_beta_rc_stable() -> None:
    # 1. No tags yet -> cuts initial v0.1.0a1
    p1 = cnv.compute_next_version(None, "minor", "auto")
    assert p1.should_release is True
    assert p1.next_version == cnv.Version(0, 1, 0, "a", 1)

    # 2. Docs-only merge after v0.1.0a1 -> skips publishing
    v_a1 = cnv.Version(0, 1, 0, "a", 1)
    p_skip = cnv.compute_next_version(v_a1, "none", "auto")
    assert p_skip.should_release is False
    assert p_skip.reason == "no_releasing_commits"

    # 3. Feature merge after v0.1.0a1 -> v0.1.0a2
    p_a2 = cnv.compute_next_version(v_a1, "minor", "auto")
    assert p_a2.should_release is True
    assert p_a2.next_version == cnv.Version(0, 1, 0, "a", 2)

    # 4. Promote alpha -> beta (even on already-tagged HEAD)
    v_a2 = cnv.Version(0, 1, 0, "a", 2)
    p_b1 = cnv.compute_next_version(v_a2, "none", "beta", head_already_tagged=True)
    assert p_b1.should_release is True
    assert p_b1.next_version == cnv.Version(0, 1, 0, "b", 1)

    # 5. Fix merge during beta -> v0.1.0b2
    v_b1 = cnv.Version(0, 1, 0, "b", 1)
    p_b2 = cnv.compute_next_version(v_b1, "patch", "auto")
    assert p_b2.next_version == cnv.Version(0, 1, 0, "b", 2)

    # 6. Promote beta -> stable -> v0.1.0
    v_b2 = cnv.Version(0, 1, 0, "b", 2)
    p_stable = cnv.compute_next_version(v_b2, "none", "stable")
    assert p_stable.next_version == cnv.Version(0, 1, 0)
    assert p_stable.next_version is not None
    assert p_stable.next_version.is_prerelease is False

    # 7. Stable 0.x SemVer auto-bumps (breaking in 0.x bumps minor, not 1.0)
    v_010 = cnv.Version(0, 1, 0)
    assert cnv.compute_next_version(v_010, "patch", "auto").next_version == cnv.Version(0, 1, 1)
    assert cnv.compute_next_version(v_010, "minor", "auto").next_version == cnv.Version(0, 2, 0)
    assert cnv.compute_next_version(v_010, "major", "auto").next_version == cnv.Version(0, 2, 0)

    # 8. Explicit major promotion -> 1.0.0; breaking after 1.0.0 -> 2.0.0
    p_100 = cnv.compute_next_version(v_010, "none", "major")
    assert p_100.next_version == cnv.Version(1, 0, 0)
    assert cnv.compute_next_version(cnv.Version(1, 0, 0), "major", "auto").next_version == cnv.Version(
        2, 0, 0
    )


def test_plan_release_from_real_git_repo(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-b", "main")
    _commit(tmp_path, "a.py", "x = 1\n", "feat: initial package setup")

    # Initial untagged repo cuts v0.1.0a1
    plan1 = cnv.plan_release_from_repo(tmp_path, promote="auto")
    assert plan1.should_release is True
    assert plan1.next_version is not None
    assert plan1.next_version.tag == "v0.1.0a1"

    # Tag HEAD -> auto run is idempotent and skips
    _git(tmp_path, "tag", "v0.1.0a1")
    plan_dup = cnv.plan_release_from_repo(tmp_path, promote="auto")
    assert plan_dup.should_release is False
    assert plan_dup.reason == "head_already_tagged"

    # Docs-only commit -> skips
    _commit(tmp_path, "README.md", "# Docs\n", "docs: clarify install steps")
    plan_docs = cnv.plan_release_from_repo(tmp_path, promote="auto")
    assert plan_docs.should_release is False
    assert plan_docs.reason == "no_releasing_commits"

    # Feature commit on feature branch merged via --no-ff (merge commit!) -> cuts v0.1.0a2
    _git(tmp_path, "checkout", "-b", "feat/cool")
    _commit(tmp_path, "b.py", "y = 2\n", "fix: resolve edge case")
    _git(tmp_path, "checkout", "main")
    _git(tmp_path, "merge", "--no-ff", "feat/cool", "-m", "Merge pull request #2 from user/feat/cool")

    plan2 = cnv.plan_release_from_repo(tmp_path, promote="auto")
    assert plan2.should_release is True
    assert plan2.next_version is not None
    assert plan2.next_version.tag == "v0.1.0a2"

    # Verify CLI --github-output formatting
    gh_out = tmp_path / "gh_output.txt"
    rc = cnv.main(["--repo", str(tmp_path), "--promote", "auto", "--github-output", str(gh_out)])
    assert rc == 0
    text = gh_out.read_text(encoding="utf-8")
    assert "should_release=true" in text
    assert "next_tag=v0.1.0a2" in text
    assert "next_version=0.1.0a2" in text
    assert "prerelease=true" in text
