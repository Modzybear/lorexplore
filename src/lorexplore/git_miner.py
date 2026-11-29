"""Incremental non-squashed git archaeology & dirty-working-tree miner."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .models import CommitFileRecord, CommitRecord, CommitSymbolRecord

_REC_SEP = "\x1e"
_FIELD_SEP = "\x1f"

# Git injects these into hook environments; strip them so `git -C <other_repo>`
# is never silently redirected to a parent repo, worktree, or submodule.
_GIT_ENV_STRIP_KEYS = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    }
)

_LORE_TRAILER_KEYS = {
    "directive",
    "rejected",
    "plan",
    "fixes",
    "constraint",
    "supersedes",
    "decision",
    "verified-by",
    "scope",
}
_TRAILER_RE = re.compile(r"^([A-Za-z][A-Za-z0-9_-]{1,32}):\s+(.+?)\s*$")
_PR_NUM_RE = re.compile(r"(?:Merge pull request #(\d+)|\(#(\d+)\))")
_FIX_RE = re.compile(r"\b(?:fix|fixes|fixed|bug|hotfix|patch|regression)\b", re.IGNORECASE)
_REVERT_RE = re.compile(r"^revert\b|\breverted\b", re.IGNORECASE)
_RENAME_BRACE_RE = re.compile(r"(.*)\{([^{}]*?)\s*=>\s*([^{}]*?)\}(.*)")
_DIFF_FILE_RE = re.compile(r"^\+\+\+ b/(.+)$")
_DIFF_DEL_FILE_RE = re.compile(r"^--- a/(.+)$")
_HUNK_CTX_RE = re.compile(
    r"^@@ [^@]+ @@\s*(?:async\s+)?(?:def|class|function|fn|func|struct|trait|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_DEF_LINE_RE = re.compile(
    r"^([+-])\s*(?:export\s+)?(?:default\s+)?(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?"
    r"(?:def|class|function|fn|func|struct|trait|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def _sanitized_git_env() -> dict[str, str]:
    """Return a child process environment with inherited GIT_* overrides stripped."""
    return {k: v for k, v in os.environ.items() if k not in _GIT_ENV_STRIP_KEYS}


def _normalize_posix_path(path: str) -> str:
    """Normalize a repository-relative path to canonical POSIX `/` form."""
    norm = path.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    return norm


def _run_git_proc(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_sanitized_git_env(),
        check=False,
    )


def _run_git(repo_root: Path, args: list[str], *, check: bool = True) -> str:
    proc = _run_git_proc(repo_root, args)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr.strip()}")
    return proc.stdout


def is_git_repo(repo_root: Path) -> bool:
    proc = _run_git_proc(repo_root, ["rev-parse", "--is-inside-work-tree"])
    return proc.returncode == 0 and proc.stdout.strip() == "true"


def get_head_sha(repo_root: Path) -> str | None:
    proc = _run_git_proc(repo_root, ["rev-parse", "HEAD"])
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def get_dirty_status(repo_root: Path) -> tuple[list[str], list[str]]:
    """Return (modified_or_untracked_paths, deleted_paths) in a single git subprocess."""
    proc = _run_git_proc(repo_root, ["status", "--porcelain=v1", "-unormal", "-z"])
    if proc.returncode != 0 or not proc.stdout:
        return [], []
    out = proc.stdout
    modified: list[str] = []
    deleted: list[str] = []
    tokens = out.split("\x00")
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        xy = entry[:2]
        raw_path = _normalize_posix_path(entry[3:])
        # For renames/copies in porcelain -z, the next NUL token is the original source path
        if ("R" in xy or "C" in xy) and i < len(tokens):
            old_path = _normalize_posix_path(tokens[i])
            i += 1
            if old_path and not (repo_root / old_path).exists():
                deleted.append(old_path)
        if "D" in xy and not (repo_root / raw_path).exists():
            deleted.append(raw_path)
        else:
            modified.append(raw_path)
    return sorted(set(modified)), sorted(set(deleted))


def list_tracked_files(repo_root: Path) -> list[str]:
    """Return tracked files via NUL-delimited `git ls-files -z`."""
    if is_git_repo(repo_root):
        out = _run_git(repo_root, ["ls-files", "-z"], check=False)
        if out:
            return [_normalize_posix_path(p) for p in out.split("\x00") if p]
    return []


def parse_lore_trailers(body: str) -> dict[str, list[str]]:
    """Extract Lore protocol trailers (Directive:, Rejected:, Plan:, etc.)."""
    trailers: dict[str, list[str]] = {}
    for line in body.splitlines():
        m = _TRAILER_RE.match(line.strip())
        if not m:
            continue
        key = m.group(1)
        val = m.group(2).strip()
        if key.lower() in _LORE_TRAILER_KEYS:
            canonical = key[0].upper() + key[1:]
            trailers.setdefault(canonical, []).append(val)
    return trailers


def _normalize_numstat_path(raw: str) -> tuple[str, str, str | None]:
    """Normalize git numstat path (including rename syntax) -> (new_path, op, old_path)."""
    if " => " not in raw:
        return raw.strip(), "M", None
    m = _RENAME_BRACE_RE.match(raw)
    if m:
        prefix, old_seg, new_seg, suffix = m.groups()
        old_path = (prefix + old_seg + suffix).replace("//", "/").strip("/")
        new_path = (prefix + new_seg + suffix).replace("//", "/").strip("/")
        return new_path, "R", old_path
    parts = raw.split(" => ", 1)
    return parts[1].strip(), "R", parts[0].strip()


def _mine_commit_symbols(repo_root: Path, shas: list[str]) -> dict[str, list[CommitSymbolRecord]]:
    """Extract added, deleted, and modified function/class definitions from zero-context diffs.

    Runs in a single batched `git show` call so indexing stays fast and catches
    symbol deletions/refactors even when commit messages are vague.
    """
    if not shas:
        return {}
    out: dict[str, list[CommitSymbolRecord]] = {}
    batch_size = 80
    for idx in range(0, len(shas), batch_size):
        batch = shas[idx : idx + batch_size]
        raw = _run_git(
            repo_root,
            [
                "show",
                "--no-ext-diff",
                "-U0",
                "--no-color",
                f"--pretty=format:{_REC_SEP}%H{_FIELD_SEP}",
                *batch,
            ],
            check=False,
        )
        for chunk in raw.split(_REC_SEP):
            if not chunk.strip() or _FIELD_SEP not in chunk:
                continue
            sha, diff_body = chunk.split(_FIELD_SEP, 1)
            sha = sha.strip()
            cur_path = ""
            del_path = ""
            added_syms: set[tuple[str, str]] = set()
            deleted_syms: set[tuple[str, str]] = set()
            modified_syms: set[tuple[str, str]] = set()

            for line in diff_body.splitlines():
                if line.startswith("--- a/"):
                    m_del = _DIFF_DEL_FILE_RE.match(line)
                    del_path = m_del.group(1).strip() if m_del else ""
                    continue
                if line.startswith("+++ "):
                    if line == "+++ /dev/null":
                        cur_path = del_path
                    else:
                        m_add = _DIFF_FILE_RE.match(line)
                        cur_path = m_add.group(1).strip() if m_add else ""
                    continue
                if not cur_path:
                    continue
                if line.startswith("@@ "):
                    hm = _HUNK_CTX_RE.match(line)
                    if hm:
                        modified_syms.add((cur_path, hm.group(1)))
                    continue
                if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
                    dm = _DEF_LINE_RE.match(line)
                    if dm:
                        sign, sym = dm.group(1), dm.group(2)
                        if sign == "+":
                            added_syms.add((cur_path, sym))
                        else:
                            deleted_syms.add((cur_path, sym))

            # If a symbol was both removed & added in the same file, classify as MODIFIED (signature refactor)
            both = added_syms & deleted_syms
            records: list[CommitSymbolRecord] = []
            for p, s in sorted(added_syms - both):
                records.append(CommitSymbolRecord(path=p, symbol_name=s, op="ADDED"))
            for p, s in sorted(deleted_syms - both):
                records.append(CommitSymbolRecord(path=p, symbol_name=s, op="DELETED"))
            for p, s in sorted((modified_syms | both) - (added_syms - both) - (deleted_syms - both)):
                records.append(CommitSymbolRecord(path=p, symbol_name=s, op="MODIFIED"))
            if records:
                out[sha] = records[:80]  # Bound per-commit symbol rows
    return out


def mine_commits(
    repo_root: Path,
    since_sha: str | None = None,
    *,
    max_symbol_diff_files: int = 30,
) -> list[CommitRecord]:
    """Walk non-squashed commits from `since_sha..HEAD` (or full HEAD history)."""
    if not is_git_repo(repo_root):
        return []
    head = get_head_sha(repo_root)
    if not head:
        return []
    if since_sha and since_sha == head:
        return []

    rev_range = f"{since_sha}..HEAD" if since_sha else "HEAD"
    fmt = _REC_SEP + _FIELD_SEP.join(["%H", "%P", "%an", "%at", "%s", "%b"]) + _FIELD_SEP
    # Check if since_sha is still an ancestor; if rebased/force-pushed, fall back to HEAD
    if since_sha:
        anc = _run_git_proc(repo_root, ["merge-base", "--is-ancestor", since_sha, "HEAD"])
        if anc.returncode != 0:
            rev_range = "HEAD"

    out = _run_git(
        repo_root,
        ["log", rev_range, "-M", "--numstat", "-z", f"--pretty=format:{fmt}"],
        check=False,
    )
    if not out:
        return []

    records: list[CommitRecord] = []
    for chunk in out.split(_REC_SEP):
        if not chunk.strip("\x00\r\n "):
            continue
        fields = chunk.split(_FIELD_SEP)
        if len(fields) < 7:
            continue
        sha = fields[0].strip()
        parents = [p for p in fields[1].strip().split() if p]
        author = fields[2].strip()
        try:
            ts = int(fields[3].strip())
        except ValueError:
            ts = 0
        subject = fields[4].strip()
        body = fields[5].strip()
        numstat_block = fields[6]

        files: list[CommitFileRecord] = []
        tokens = numstat_block.lstrip("\r\n").split("\x00")
        idx_tok = 0
        while idx_tok < len(tokens):
            tok = tokens[idx_tok]
            idx_tok += 1
            if not tok or "\t" not in tok:
                continue
            parts = tok.split("\t", 2)
            if len(parts) < 3:
                continue
            add_s, del_s, raw_path = parts[0].lstrip("\r\n"), parts[1], parts[2]
            added = int(add_s) if add_s.isdigit() else 0
            deleted = int(del_s) if del_s.isdigit() else 0
            if raw_path == "":
                # In `git log -M --numstat -z`, renames/copies emit `add\tdel\t\x00old\x00new\x00`
                if idx_tok + 1 >= len(tokens):
                    continue
                old_path: str | None = _normalize_posix_path(tokens[idx_tok])
                path = _normalize_posix_path(tokens[idx_tok + 1])
                idx_tok += 2
                op = "R"
            else:
                path = _normalize_posix_path(raw_path)
                old_path = None
                op = "M"
                if added > 0 and deleted == 0:
                    op = "A"
                elif deleted > 0 and added == 0:
                    op = "D"
            if path:
                files.append(
                    CommitFileRecord(path=path, op=op, added=added, deleted=deleted, old_path=old_path)
                )

        pr_num: int | None = None
        pm = _PR_NUM_RE.search(subject)
        if pm:
            pr_num = int(pm.group(1) or pm.group(2))

        trailers = parse_lore_trailers(body)
        is_merge = len(parents) > 1
        is_revert = bool(_REVERT_RE.search(subject))
        is_fix = bool(_FIX_RE.search(subject)) or ("Fixes" in trailers)

        records.append(
            CommitRecord(
                sha=sha,
                parent_shas=parents,
                author=author,
                ts=ts,
                subject=subject,
                body=body,
                trailers=trailers,
                is_merge=is_merge,
                is_fix=is_fix,
                is_revert=is_revert,
                pr_num=pr_num,
                files=files,
            )
        )

    # Batch-extract symbol-level diff changes for non-merge, non-bulk commits
    eligible_shas = [r.sha for r in records if not r.is_merge and 1 <= len(r.files) <= max_symbol_diff_files]
    sym_map = _mine_commit_symbols(repo_root, eligible_shas)
    for r in records:
        if r.sha in sym_map:
            r.symbols = sym_map[r.sha]

    return records


def extract_diff_summary(
    repo_root: Path,
    *,
    staged: bool = True,
    commit_sha: str | None = None,
) -> tuple[list[str], list[CommitSymbolRecord], str]:
    """Inspect a staged diff, working-tree diff, or single commit for `draft_lore`.

    Returns (changed_paths, symbol_changes, compact_diff_stat).
    """
    if not is_git_repo(repo_root):
        return [], [], ""

    if commit_sha:
        stat_out = _run_git(repo_root, ["show", "--stat", "--format=", commit_sha], check=False)
        raw_diff = _run_git(
            repo_root,
            ["show", "--no-ext-diff", "-U0", "--no-color", "--format=", commit_sha],
            check=False,
        )
    elif staged:
        stat_out = _run_git(repo_root, ["diff", "--cached", "--stat"], check=False)
        raw_diff = _run_git(
            repo_root,
            ["diff", "--cached", "--no-ext-diff", "-U0", "--no-color"],
            check=False,
        )
    else:
        stat_out = _run_git(repo_root, ["diff", "HEAD", "--stat"], check=False)
        raw_diff = _run_git(
            repo_root,
            ["diff", "HEAD", "--no-ext-diff", "-U0", "--no-color"],
            check=False,
        )

    if not raw_diff.strip():
        return [], [], ""

    cur_path = ""
    del_path = ""
    touched_paths: list[str] = []
    seen_paths: set[str] = set()
    added_syms: set[tuple[str, str]] = set()
    deleted_syms: set[tuple[str, str]] = set()
    modified_syms: set[tuple[str, str]] = set()

    for line in raw_diff.splitlines():
        if line.startswith("--- a/"):
            m_del = _DIFF_DEL_FILE_RE.match(line)
            del_path = m_del.group(1).strip() if m_del else ""
            continue
        if line.startswith("+++ "):
            if line == "+++ /dev/null":
                cur_path = del_path
            else:
                m_add = _DIFF_FILE_RE.match(line)
                cur_path = m_add.group(1).strip() if m_add else ""
            if cur_path and cur_path not in seen_paths:
                seen_paths.add(cur_path)
                touched_paths.append(cur_path)
            continue
        if not cur_path:
            continue
        if line.startswith("@@ "):
            hm = _HUNK_CTX_RE.match(line)
            if hm:
                modified_syms.add((cur_path, hm.group(1)))
            continue
        if line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
            dm = _DEF_LINE_RE.match(line)
            if dm:
                sign, sym = dm.group(1), dm.group(2)
                if sign == "+":
                    added_syms.add((cur_path, sym))
                else:
                    deleted_syms.add((cur_path, sym))

    both = added_syms & deleted_syms
    sym_records: list[CommitSymbolRecord] = []
    for p, s in sorted(added_syms - both):
        sym_records.append(CommitSymbolRecord(path=p, symbol_name=s, op="ADDED"))
    for p, s in sorted(deleted_syms - both):
        sym_records.append(CommitSymbolRecord(path=p, symbol_name=s, op="DELETED"))
    for p, s in sorted((modified_syms | both) - (added_syms - both) - (deleted_syms - both)):
        sym_records.append(CommitSymbolRecord(path=p, symbol_name=s, op="MODIFIED"))

    return touched_paths, sym_records[:60], stat_out.strip()
