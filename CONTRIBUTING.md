# Contributing to lorexplore

## Local Setup

```bash
uv sync --group dev
uv run lxp sync
uv run lxp install-hooks
```

## Verification Gates

Every pull request must pass:

```bash
uv run ruff check src tests evals scripts
uv run ruff format --check src tests evals scripts
uv run complexipy
uv run mypy --config-file pyproject.toml -n auto src evals scripts
uv run bandit -c pyproject.toml -r src scripts -q
uv run python scripts/check_licenses.py
uv run pytest --cov=lorexplore --cov-branch --cov-fail-under=90 tests/
```

## Conventions

- **Commits:** Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`). Include Lore trailers (`Directive:`, `Rejected:`) for architectural decisions.
- **Dependencies:** Core runtime dependencies must use strictly permissive OSI licenses (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `PSF-2.0`). `scripts/check_licenses.py` enforces this in CI.
- **Merges:** Prefer standard merge commits over squash merges to preserve commit-level development archaeology.
- **Releases:** Merges to `main` containing `feat:`, `fix:`, `perf:`, or breaking (`!:`) commits automatically build, publish to PyPI via OIDC Trusted Publishing, and tag a GitHub Release (`docs:`, `test:`, `chore:`, `ci:` merges skip publishing). Use the **Release** workflow's manual dispatch (`alpha` / `beta` / `rc` / `stable` / `major`) to promote channels.
- **Licensing:** Contributions are licensed under `Apache-2.0`.
