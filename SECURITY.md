# Security policy

## Reporting a vulnerability

Report a vulnerability privately through GitHub private vulnerability
reporting: open the
[advisory form](https://github.com/brianleach/flywheel/security/advisories/new),
or go to the repository's Security tab and choose "Report a vulnerability".

Do not open a public issue or pull request for a suspected vulnerability.

A useful report names the affected commit, the config or command that
triggers the problem, and what an attacker gains from it.

## Disclosure

Keep the report private until a fix is on `main`. The advisory is published
once the fix has landed.

## Supported versions

Only the latest commit on `main` gets security fixes. There are no release
branches.

## What counts

- A remote call that goes out while `data_policy: local-only` is set.
- A model server reachable on anything other than 127.0.0.1.
- A secret value written to a config, a log or the run registry.
