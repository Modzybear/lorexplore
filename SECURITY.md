# Security Policy

## Supported Versions

`lorexplore` is currently pre-1.0 (`0.1.x`). Security fixes are applied to the
latest minor release on `main`.

## Local-First Security Model

- **Default MCP Transport (`stdio`):** Exposes zero network sockets.
- **Streamable HTTP (`--transport streamable-http`):** Runs statelessly and
  binds to `127.0.0.1` by default with `TransportSecuritySettings` DNS-rebinding
  `Host` (`421`) and `Origin` (`403`) validation enabled. Never expose the local
  MCP HTTP port to untrusted networks without an authenticating reverse proxy.
- **Read-Only Mode (`--read-only`):** Opens SQLite with `mode=ro` URI semantics
  and omits mutation tools (`record_decision`) from the MCP tool surface.
- **Subprocess Safety:** All `git` plumbing calls invoke `subprocess.run(..., shell=False)`
  with sanitized `GIT_*` environment variables and `-c core.quotePath=false -z`.

## Reporting a Vulnerability

Please open a private GitHub Security Advisory on the repository rather than
filing a public issue. Include reproduction steps, affected version, and OS.
