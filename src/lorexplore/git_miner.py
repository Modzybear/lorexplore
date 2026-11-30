"""Incremental non-squashed git archaeology & dirty-working-tree miner."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from .models import CommitFileRecord, CommitRecord, CommitSymbolRecord
from .parser import is_test_path

_REC_SEP = "\x1e"
_FIELD_SEP = "\x1f"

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
    return proc.stdout.strip() or None


def resolve_commit_sha(repo_root: Path, rev: str) -> str | None:
    """Resolve a git commit ref or short SHA to its canonical 40-char SHA."""
    proc = _run_git_proc(repo_root, ["rev-parse", "--verify", f"{rev}^{{commit}}"])
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() or None


_LORE_HOOK_NAMES: tuple[str, ...] = ("post-commit", "post-merge", "post-checkout")
_LORE_HOOK_MARKER = "# lorexplore-incremental-sync"


def get_git_hooks_dir(repo_root: Path) -> Path | None:
    """Resolve the active git hooks directory (supports linked worktrees and core.hooksPath)."""
    if not is_git_repo(repo_root):
        return None
    proc = _run_git_proc(repo_root, ["rev-parse", "--git-path", "hooks"])
    if proc.returncode != 0:
        return None
    raw = proc.stdout.strip()
    if not raw:
        return None
    hooks_path = Path(raw)
    return hooks_path if hooks_path.is_absolute() else (repo_root / hooks_path).resolve()


def get_installed_hooks(repo_root: Path) -> list[str]:
    """Return the subset of lorexplore lifecycle hooks currently installed in `repo_root`."""
    hooks_dir = get_git_hooks_dir(repo_root)
    if hooks_dir is None or not hooks_dir.is_dir():
        return []
    installed: list[str] = []
    for name in _LORE_HOOK_NAMES:
        hook_file = hooks_dir / name
        if hook_file.is_file() and _LORE_HOOK_MARKER in hook_file.read_text(
            encoding="utf-8", errors="ignore"
        ):
            installed.append(name)
    return installed


def _record_dirty_entry(
    repo_root: Path,
    xy: str,
    raw_path: str,
    old_path: str | None,
    modified: list[str],
    deleted: list[str],
) -> None:
    if old_path and not (repo_root / old_path).exists():
        deleted.append(old_path)
    if "D" in xy and not (repo_root / raw_path).exists():
        deleted.append(raw_path)
    else:
        modified.append(raw_path)


def get_dirty_status(repo_root: Path) -> tuple[list[str], list[str]]:
    """Return (modified_or_untracked_paths, deleted_paths) in a single git subprocess."""
    proc = _run_git_proc(repo_root, ["status", "--porcelain=v1", "-unormal", "-z"])
    if proc.returncode != 0 or not proc.stdout:
        return [], []
    modified: list[str] = []
    deleted: list[str] = []
    tokens = proc.stdout.split("\x00")
    i = 0
    while i < len(tokens):
        entry = tokens[i]
        i += 1
        if len(entry) < 4:
            continue
        xy = entry[:2]
        raw_path = _normalize_posix_path(entry[3:])
        old_path: str | None = None
        if ("R" in xy or "C" in xy) and i < len(tokens):
            old_path = _normalize_posix_path(tokens[i])
            i += 1
        _record_dirty_entry(repo_root, xy, raw_path, old_path, modified, deleted)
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
        key, val = m.group(1), m.group(2).strip()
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


def _parse_diff_header(line: str, cur_path: str, del_path: str) -> tuple[str, str, bool]:
    if line.startswith("--- a/"):
        m_del = _DIFF_DEL_FILE_RE.match(line)
        return cur_path, (m_del.group(1).strip() if m_del else ""), True
    if line.startswith("+++ "):
        if line == "+++ /dev/null":
            return del_path, del_path, True
        m_add = _DIFF_FILE_RE.match(line)
        return (m_add.group(1).strip() if m_add else ""), del_path, True
    return cur_path, del_path, False


def _apply_diff_content_line(
    line: str,
    cur_path: str,
    added_syms: set[tuple[str, str]],
    deleted_syms: set[tuple[str, str]],
    modified_syms: set[tuple[str, str]],
) -> None:
    if line.startswith("@@ "):
        hm = _HUNK_CTX_RE.match(line)
        if hm:
            modified_syms.add((cur_path, hm.group(1)))
    elif line.startswith(("+", "-")) and not line.startswith(("+++", "---")):
        dm = _DEF_LINE_RE.match(line)
        if dm:
            (added_syms if dm.group(1) == "+" else deleted_syms).add((cur_path, dm.group(2)))


def _parse_unified_diff_symbols(
    diff_body: str, *, limit: int = 80
) -> tuple[list[str], list[CommitSymbolRecord]]:
    """Extract touched file paths and ADDED/DELETED/MODIFIED symbols from `-U0` diff text."""
    cur_path = ""
    del_path = ""
    touched_paths: list[str] = []
    seen_paths: set[str] = set()
    added_syms: set[tuple[str, str]] = set()
    deleted_syms: set[tuple[str, str]] = set()
    modified_syms: set[tuple[str, str]] = set()

    for line in diff_body.splitlines():
        cur_path, del_path, is_hdr = _parse_diff_header(line, cur_path, del_path)
        if is_hdr:
            if line.startswith("+++ ") and cur_path and cur_path not in seen_paths:
                seen_paths.add(cur_path)
                touched_paths.append(cur_path)
            continue
        if cur_path:
            _apply_diff_content_line(line, cur_path, added_syms, deleted_syms, modified_syms)

    both = added_syms & deleted_syms
    pure_added = added_syms - both
    pure_deleted = deleted_syms - both
    mod_only = (modified_syms | both) - pure_added - pure_deleted

    def _sym_rank(item: tuple[str, str]) -> tuple[bool, str, str]:
        return (is_test_path(item[0]), item[0], item[1])

    records = [
        *(
            CommitSymbolRecord(path=p, symbol_name=s, op="ADDED")
            for p, s in sorted(pure_added, key=_sym_rank)
        ),
        *(
            CommitSymbolRecord(path=p, symbol_name=s, op="DELETED")
            for p, s in sorted(pure_deleted, key=_sym_rank)
        ),
        *(
            CommitSymbolRecord(path=p, symbol_name=s, op="MODIFIED")
            for p, s in sorted(mod_only, key=_sym_rank)
        ),
    ]
    return touched_paths, records[:limit]


def _mine_commit_symbols(repo_root: Path, shas: list[str]) -> dict[str, list[CommitSymbolRecord]]:
    """Extract added, deleted, and modified function/class definitions from zero-context diffs."""
    if not shas:
        return {}
    out: dict[str, list[CommitSymbolRecord]] = {}
    for idx in range(0, len(shas), 80):
        batch = shas[idx : idx + 80]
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
            _paths, records = _parse_unified_diff_symbols(diff_body, limit=80)
            if records:
                out[sha.strip()] = records
    return out


def _infer_file_op(added: int, deleted: int) -> str:
    if added > 0 and deleted == 0:
        return "A"
    if deleted > 0 and added == 0:
        return "D"
    return "M"


def _parse_numstat_token(tok: str, tokens: list[str], idx: int) -> tuple[CommitFileRecord | None, int]:
    parts = tok.split("\t", 2)
    if len(parts) < 3:
        return None, idx
    add_s, del_s, raw_path = parts[0].lstrip("\r\n"), parts[1], parts[2]
    added = int(add_s) if add_s.isdigit() else 0
    deleted = int(del_s) if del_s.isdigit() else 0
    if raw_path == "":
        if idx + 1 >= len(tokens):
            return None, idx
        old_path: str | None = _normalize_posix_path(tokens[idx])
        path = _normalize_posix_path(tokens[idx + 1])
        idx += 2
        op = "R"
    else:
        path, old_path, op = _normalize_posix_path(raw_path), None, _infer_file_op(added, deleted)
    rec = (
        CommitFileRecord(path=path, op=op, added=added, deleted=deleted, old_path=old_path) if path else None
    )
    return rec, idx


def _parse_numstat_files(numstat_block: str) -> list[CommitFileRecord]:
    files: list[CommitFileRecord] = []
    tokens = numstat_block.lstrip("\r\n").split("\x00")
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        idx += 1
        if "\t" not in tok:
            continue
        rec, idx = _parse_numstat_token(tok, tokens, idx)
        if rec is not None:
            files.append(rec)
    return files


def _parse_log_chunk(chunk: str) -> CommitRecord | None:
    if not chunk.strip("\x00\r\n "):
        return None
    fields = chunk.split(_FIELD_SEP)
    if len(fields) < 7:
        return None
    sha = fields[0].strip()
    parents = [p for p in fields[1].strip().split() if p]
    try:
        ts = int(fields[3].strip())
    except ValueError:
        ts = 0
    subject = fields[4].strip()
    body = fields[5].strip()
    pm = _PR_NUM_RE.search(subject)
    trailers = parse_lore_trailers(body)
    return CommitRecord(
        sha=sha,
        parent_shas=parents,
        author=fields[2].strip(),
        ts=ts,
        subject=subject,
        body=body,
        trailers=trailers,
        is_merge=len(parents) > 1,
        is_fix=bool(_FIX_RE.search(subject)) or ("Fixes" in trailers),
        is_revert=bool(_REVERT_RE.search(subject)),
        pr_num=int(pm.group(1) or pm.group(2)) if pm else None,
        files=_parse_numstat_files(fields[6]),
    )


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
    if not head or (since_sha and since_sha == head):
        return []

    rev_range = f"{since_sha}..HEAD" if since_sha else "HEAD"
    if (
        since_sha
        and _run_git_proc(repo_root, ["merge-base", "--is-ancestor", since_sha, "HEAD"]).returncode != 0
    ):
        rev_range = "HEAD"

    fmt = _REC_SEP + _FIELD_SEP.join(["%H", "%P", "%an", "%at", "%s", "%b"]) + _FIELD_SEP
    out = _run_git(
        repo_root,
        ["log", rev_range, "-M", "--numstat", "-z", f"--pretty=format:{fmt}"],
        check=False,
    )
    if not out:
        return []

    records = [rec for chunk in out.split(_REC_SEP) if (rec := _parse_log_chunk(chunk)) is not None]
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
    """Inspect a staged diff, working-tree diff, or single commit for `draft_lore`."""
    if not is_git_repo(repo_root):
        return [], [], ""

    if commit_sha:
        stat_args = ["show", "--stat", "--format=", commit_sha]
        diff_args = ["show", "--no-ext-diff", "-U0", "--no-color", "--format=", commit_sha]
    elif staged:
        stat_args = ["diff", "--cached", "--stat"]
        diff_args = ["diff", "--cached", "--no-ext-diff", "-U0", "--no-color"]
    else:
        stat_args = ["diff", "HEAD", "--stat"]
        diff_args = ["diff", "HEAD", "--no-ext-diff", "-U0", "--no-color"]

    stat_out = _run_git(repo_root, stat_args, check=False)
    raw_diff = _run_git(repo_root, diff_args, check=False)
    if not raw_diff.strip():
        return [], [], ""

    touched_paths, sym_records = _parse_unified_diff_symbols(raw_diff, limit=60)
    return touched_paths, sym_records, stat_out.strip()
