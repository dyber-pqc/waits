# Security policy

## Reporting a vulnerability

Please report security problems privately through GitHub:
https://github.com/dyber-pqc/waits/security/advisories/new (the repository's **Security** tab, **Report a
vulnerability**). Please don't open a public issue for a security problem.

Include what you found, how to reproduce it, and the Waits version (the About button, bottom left).
You'll get an acknowledgement within a few days. Fixes ship in a new release, and reporters are credited unless
they'd rather not be.

## Supported versions

Security fixes go into the latest release only.

## What Waits protects

Waits runs a web server on your own computer that only its own window should be able to use:

- It listens on `127.0.0.1` only. It refuses a non-loopback `Host` (DNS rebinding) and a cross-site `Origin`.
- Every `/api` call needs a token made fresh at each launch. The Terminal's WebSocket needs the same token.
- The OpenAI-compatible endpoint (`/v1`) needs its own serve key and can't start model downloads.
- API keys for hosted models are encrypted with Windows DPAPI (on Linux, kept in a file only your user can read) and
  never sent back to the page or saved in workflows.
- Agents have no file or shell tools, and their web fetcher refuses private and local addresses.
- Models load with `trust_remote_code=False`.

Reports that bypass any of these are especially welcome.

## Automated checks

Every change runs CodeQL, Bandit, pip-audit and the security test suite (`tests/test_security.py`,
`tests/test_connections.py`, `tests/test_terminal.py`). Dependabot keeps pinned packages and Actions current,
and OpenSSF Scorecard grades the repository's supply-chain practices. Releases built by the Release workflow are audited before packaging,
and their provenance can be checked with `gh attestation verify Waits-win64.zip --repo dyber-pqc/waits`.
