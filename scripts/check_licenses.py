"""Offline transitive runtime license allowlist audit for lorexplore.

Reads `[project].dependencies` directly from `pyproject.toml` via stdlib `tomllib`,
walks the full transitive runtime dependency graph in the active environment
(excluding optional dev/eval extras), and exits 1 if any runtime package carries
a copyleft (GPL/AGPL/LGPL), non-OSI (ELv2/SSPL), proprietary, or unknown license.
"""

from __future__ import annotations

import importlib.metadata as md
import re
import sys
import tomllib
from collections import deque
from pathlib import Path

_ALLOWED_TOKENS = (
    "MIT",
    "APACHE-2.0",
    "APACHE 2.0",
    "APACHE SOFTWARE LICENSE",
    "BSD-2-CLAUSE",
    "BSD-3-CLAUSE",
    "BSD LICENSE",
    "ISC",
    "PSF-2.0",
    "PYTHON SOFTWARE FOUNDATION",
    "0BSD",
    "UNLICENSE",
    "MPL-2.0",
)

_FORBIDDEN_RE = re.compile(
    r"\b(?:AGPL|GPL|LGPL|SSPL|ELV2|ELASTIC LICENSE|PROPRIETARY|COMMERCIAL)\b",
    re.IGNORECASE,
)

_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.-]+)")


def _meta_get(dist: md.Distribution, key: str) -> str | None:
    vals = dist.metadata.get_all(key)
    if not vals:
        return None
    return str(vals[0]).strip()


def _extract_license(dist: md.Distribution) -> str:
    expr = _meta_get(dist, "License-Expression")
    if expr:
        return expr
    lic = _meta_get(dist, "License")
    if lic and lic.upper() != "UNKNOWN":
        first_line = lic.splitlines()[0].strip()
        if len(first_line) <= 100:
            return first_line
    classifiers = [
        str(c).split("::")[-1].strip()
        for c in (dist.metadata.get_all("Classifier") or [])
        if str(c).startswith("License ::")
    ]
    if classifiers:
        return " / ".join(classifiers)
    return "UNKNOWN"


def _is_permissive(license_str: str) -> bool:
    if _FORBIDDEN_RE.search(license_str):
        return False
    upper = license_str.upper()
    return any(tok in upper for tok in _ALLOWED_TOKENS)


def _extract_req_name(req: str) -> str | None:
    if "extra ==" in req or "extra==" in req:
        return None
    # Evaluate PEP 508 environment markers accurately when `packaging` is installed
    try:
        from packaging.requirements import Requirement

        parsed = Requirement(req)
        if parsed.marker is not None and not parsed.marker.evaluate():
            return None
        return parsed.name
    except Exception:
        if "sys_platform ==" in req and sys.platform not in req:
            return None
        if "platform_system ==" in req and "Windows" in req and sys.platform != "win32":
            return None
        if 'python_version < "3.11"' in req or "python_version < '3.11'" in req:
            return None
        m = _REQ_NAME_RE.match(req)
        return m.group(1) if m else None


def audit_runtime_licenses(
    pyproject_path: Path,
) -> tuple[list[tuple[str, str, str, bool]], list[str]]:
    """Audit direct & transitive runtime dependencies declared in `pyproject.toml`."""
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project", {})
    direct_reqs: list[str] = list(project.get("dependencies", []))
    root_name = str(project.get("name", "lorexplore"))
    root_ver = str(project.get("version", "0.0.0"))
    root_lic = str(project.get("license", "UNKNOWN"))

    rows: list[tuple[str, str, str, bool]] = [(root_name, root_ver, root_lic, _is_permissive(root_lic))]
    violations: list[str] = []
    if not _is_permissive(root_lic):
        violations.append(f"{root_name}=={root_ver}: disallowed root license {root_lic!r}")

    visited: set[str] = {root_name.lower().replace("_", "-")}
    queue: deque[str] = deque()
    for req in direct_reqs:
        dep = _extract_req_name(req)
        if dep:
            queue.append(dep)

    while queue:
        pkg = queue.popleft()
        norm = pkg.lower().replace("_", "-")
        if norm in visited:
            continue
        visited.add(norm)
        try:
            dist = md.distribution(pkg)
        except md.PackageNotFoundError:
            violations.append(f"{pkg}: package not installed in active environment")
            continue

        lic = _extract_license(dist)
        ok = _is_permissive(lic)
        dist_name = _meta_get(dist, "Name") or pkg
        rows.append((dist_name, dist.version, lic, ok))
        if not ok:
            violations.append(f"{dist_name}=={dist.version}: disallowed/unknown license {lic!r}")

        for req in dist.requires or []:
            dep = _extract_req_name(req)
            if dep and dep.lower().replace("_", "-") not in visited:
                queue.append(dep)

    return sorted(rows, key=lambda r: r[0].lower()), violations


def main() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    rows, violations = audit_runtime_licenses(pyproject)
    print(f"Audited {len(rows)} runtime package(s) in lorexplore dependency closure:\n")
    print("| Package | Version | License | Status |")
    print("| :--- | :--- | :--- | :---: |")
    for name, ver, lic, ok in rows:
        print(f"| `{name}` | `{ver}` | {lic} | {'PASS' if ok else 'FAIL'} |")
    if violations:
        print("\nLICENSE AUDIT FAILED:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        sys.exit(1)
    print("\nAll runtime dependencies cleared permissive license allowlist.")


if __name__ == "__main__":
    main()
