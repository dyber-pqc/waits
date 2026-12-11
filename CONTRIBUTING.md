# Contributing to Waits

Thanks for helping. Bug reports and ideas are welcome as GitHub issues. Please report security problems privately
instead; see [SECURITY.md](SECURITY.md).

## Contribution terms

Waits is offered under the AGPL-3.0 and under commercial licenses (see [LICENSING.md](LICENSING.md)). To keep that
possible, every contribution has to be licensable both ways. By opening a pull request, you confirm that:

1. You wrote the contribution, or otherwise have the right to submit it.
2. You license it to Dyber and to everyone under the AGPL-3.0, and you also grant Dyber a perpetual, worldwide,
   royalty-free, irrevocable license to use, change, sublicense and distribute it under other licenses, including
   commercial ones.
3. You keep the copyright in your contribution.

## Before you open a pull request

- Run the quick checks: `tests\test_security.py`, `tests\test_connections.py` and `tests\test_terminal.py`.
- Keep the security model intact: loopback-only server, the per-launch token, no file or shell tools for agents.
- Pin any new dependency to an exact version in `requirements.txt`.
