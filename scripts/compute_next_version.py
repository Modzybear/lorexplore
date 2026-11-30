"""Compute the next PEP 440 release tag from Git history and Conventional Commits.

Used by `.github/workflows/release.yml` on merges to `main` and manual
`workflow_dispatch` channel promotions (`alpha` -> `beta` -> `rc` -> `stable`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

PromoteMode = Literal["auto", "alpha", "beta", "rc", "stable", "patch", "minor", "major"]
BumpLevel = Literal["none", "patch", "minor", "major"]
PreStage = Literal["a", "b", "rc"]

_TAG_RE = re.compile(r"^v(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")
_HEADER_RE = re.compile(r"^([a-z]+)(?:\([^)]+\))?(!)?:\s+.+")
_BREAKING_FOOTER_RE = re.compile(r"(?m)^BREAKING[ -]CHANGE:\s+")

_STAGE_RANK: dict[PreStage | None, int] = {"a": 0, "b": 1, "rc": 2, None: 3}


@dataclass(frozen=True, order=False)
class Version:
    """Parsed PEP 440 release version (`major.minor.patch[{a|b|rc}N]`)."""

    major: int
    minor: int
    patch: int
    pre_stage: PreStage | None = None
    pre_num: int | None = None

    @property
    def is_prerelease(self) -> bool:
        return self.pre_stage is not None

    @property
    def pep440(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        if self.pre_stage is not None and self.pre_num is not None:
            return f"{base}{self.pre_stage}{self.pre_num}"
        return base

    @property
    def tag(self) -> str:
        return f"v{self.pep440}"

    def sort_key(self) -> tuple[int, int, int, int, int]:
        return (
            self.major,
            self.minor,
            self.patch,
            _STAGE_RANK[self.pre_stage],
            self.pre_num or 0,
        )


@dataclass(frozen=True)
class ReleasePlan:
    """Decision output for CI release automation."""

    should_release: bool
    reason: str
    latest_tag: str | None = None
    next_version: Version | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "should_release": self.should_release,
            "reason": self.reason,
            "latest_tag": self.latest_tag or "",
            "next_tag": self.next_version.tag if self.next_version else "",
            "next_version": self.next_version.pep440 if self.next_version else "",
            "prerelease": self.next_version.is_prerelease if self.next_version else False,
        }


def parse_tag(tag: str) -> Version | None:
    """Parse a `vX.Y.Z[{a|b|rc}N]` tag into a Version, or return None."""
    m = _TAG_RE.match(tag.strip())
    if not m:
        return None
    major, minor, patch, stage_raw, pre_raw = m.groups()
    pre_stage: PreStage | None = None
    pre_num: int | None = None
    if stage_raw is not None and pre_raw is not None:
        if stage_raw == "a":
            pre_stage = "a"
        elif stage_raw == "b":
            pre_stage = "b"
        elif stage_raw == "rc":
            pre_stage = "rc"
        pre_num = int(pre_raw)
    return Version(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        pre_stage=pre_stage,
        pre_num=pre_num,
    )


def classify_commits(messages: list[str]) -> BumpLevel:
    """Determine the highest SemVer bump warranted by Conventional Commit messages."""
    rank = {"none": 0, "patch": 1, "minor": 2, "major": 3}
    highest: BumpLevel = "none"

    for raw in messages:
        msg = raw.strip()
        if not msg:
            continue
        lines = msg.splitlines()
        subject = lines[0].strip()
        body = "\n".join(lines[1:])

        m = _HEADER_RE.match(subject)
        commit_bump: BumpLevel = "none"
        if _BREAKING_FOOTER_RE.search(body):
            commit_bump = "major"
        elif m:
            ctype, bang = m.group(1), m.group(2)
            if bang == "!":
                commit_bump = "major"
            elif ctype == "feat":
                commit_bump = "minor"
            elif ctype in {"fix", "perf"}:
                commit_bump = "patch"

        if rank[commit_bump] > rank[highest]:
            highest = commit_bump

    return highest


def _compute_auto_version(
    latest: Version | None, bump: BumpLevel, *, head_already_tagged: bool
) -> ReleasePlan:
    latest_tag = latest.tag if latest else None
    if head_already_tagged:
        return ReleasePlan(False, "head_already_tagged", latest_tag=latest_tag)
    if latest is None:
        return ReleasePlan(True, "initial_alpha", next_version=Version(0, 1, 0, "a", 1))
    if bump == "none":
        return ReleasePlan(False, "no_releasing_commits", latest_tag=latest_tag)
    if latest.is_prerelease:
        nxt = Version(latest.major, latest.minor, latest.patch, latest.pre_stage, (latest.pre_num or 0) + 1)
        return ReleasePlan(True, f"auto_prerelease_{bump}", latest_tag=latest_tag, next_version=nxt)
    if bump == "major":
        nxt = Version(0, latest.minor + 1, 0) if latest.major == 0 else Version(latest.major + 1, 0, 0)
    elif bump == "minor":
        nxt = Version(latest.major, latest.minor + 1, 0)
    else:
        nxt = Version(latest.major, latest.minor, latest.patch + 1)
    return ReleasePlan(True, f"auto_stable_{bump}", latest_tag=latest_tag, next_version=nxt)


def _compute_prerelease_promotion(latest: Version | None, promote: PromoteMode) -> ReleasePlan:
    latest_tag = latest.tag if latest else None
    target_stage: PreStage = "a" if promote == "alpha" else ("b" if promote == "beta" else "rc")
    if latest is None:
        nxt = Version(0, 1, 0, target_stage, 1)
    elif not latest.is_prerelease:
        nxt = Version(latest.major, latest.minor + 1, 0, target_stage, 1)
    elif latest.pre_stage == target_stage:
        nxt = Version(latest.major, latest.minor, latest.patch, target_stage, (latest.pre_num or 0) + 1)
    elif _STAGE_RANK[target_stage] > _STAGE_RANK[latest.pre_stage]:
        nxt = Version(latest.major, latest.minor, latest.patch, target_stage, 1)
    else:
        nxt = Version(latest.major, latest.minor + 1, 0, target_stage, 1)
    return ReleasePlan(True, f"promote_{promote}", latest_tag=latest_tag, next_version=nxt)


def _compute_stable_promotion(latest: Version | None, bump: BumpLevel, promote: PromoteMode) -> ReleasePlan:
    latest_tag = latest.tag if latest else None
    if promote == "stable":
        if latest is None:
            nxt = Version(0, 1, 0)
        elif latest.is_prerelease:
            nxt = Version(latest.major, latest.minor, latest.patch)
        elif bump == "major" and latest.major > 0:
            nxt = Version(latest.major + 1, 0, 0)
        elif bump in {"minor", "major"}:
            nxt = Version(latest.major, latest.minor + 1, 0)
        else:
            nxt = Version(latest.major, latest.minor, latest.patch + 1)
        return ReleasePlan(True, "promote_stable", latest_tag=latest_tag, next_version=nxt)

    base = latest or Version(0, 0, 0)
    if promote == "patch":
        nxt = Version(base.major, base.minor, base.patch + 1)
    elif promote == "minor":
        nxt = Version(base.major, base.minor + 1, 0)
    else:
        nxt = Version(base.major + 1, 0, 0)
    return ReleasePlan(True, f"promote_{promote}", latest_tag=latest_tag, next_version=nxt)


def compute_next_version(
    latest: Version | None,
    bump: BumpLevel,
    promote: PromoteMode = "auto",
    *,
    head_already_tagged: bool = False,
) -> ReleasePlan:
    """Pure state-machine computing the next release version."""
    if promote == "auto":
        return _compute_auto_version(latest, bump, head_already_tagged=head_already_tagged)
    if promote in {"alpha", "beta", "rc"}:
        return _compute_prerelease_promotion(latest, promote)
    return _compute_stable_promotion(latest, bump, promote)


def _clean_git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _run_git(repo: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=_clean_git_env(),
    )
    return proc.stdout


def plan_release_from_repo(repo: Path, promote: PromoteMode = "auto") -> ReleasePlan:
    """Inspect a Git repository and compute its next ReleasePlan."""
    raw_tags = _run_git(repo, ["tag", "--list", "v*"]).splitlines()
    parsed = [v for t in raw_tags if (v := parse_tag(t)) is not None]
    latest = max(parsed, key=lambda v: v.sort_key()) if parsed else None

    head_tags = [
        t for t in _run_git(repo, ["tag", "--points-at", "HEAD", "--list", "v*"]).splitlines() if parse_tag(t)
    ]
    head_already_tagged = bool(head_tags)

    rev_range = f"{latest.tag}..HEAD" if latest else "HEAD"
    raw_log = _run_git(repo, ["log", "--no-merges", "--format=%s%n%b%x1e", rev_range])
    messages = [chunk.strip() for chunk in raw_log.split("\x1e") if chunk.strip()]
    bump = classify_commits(messages)

    plan = compute_next_version(
        latest=latest,
        bump=bump,
        promote=promote,
        head_already_tagged=head_already_tagged,
    )
    if plan.should_release and plan.next_version and plan.next_version.tag in set(raw_tags):
        return ReleasePlan(False, "tag_already_exists", latest_tag=plan.latest_tag)
    return plan


def _write_github_output(path: Path, plan: ReleasePlan) -> None:
    data = plan.to_dict()
    lines = [
        f"should_release={'true' if data['should_release'] else 'false'}",
        f"reason={data['reason']}",
        f"latest_tag={data['latest_tag']}",
        f"next_tag={data['next_tag']}",
        f"next_version={data['next_version']}",
        f"prerelease={'true' if data['prerelease'] else 'false'}",
    ]
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute next PEP 440 release tag.")
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Path to the target Git repository.",
    )
    parser.add_argument(
        "--promote",
        choices=("auto", "alpha", "beta", "rc", "stable", "patch", "minor", "major"),
        default="auto",
        help="Release promotion mode (default: auto).",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Optional $GITHUB_OUTPUT file path to append step outputs.",
    )
    args = parser.parse_args(argv)
    plan = plan_release_from_repo(args.repo.resolve(), promote=args.promote)
    if args.github_output is not None:
        _write_github_output(args.github_output, plan)
    print(json.dumps(plan.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
