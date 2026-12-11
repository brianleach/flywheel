# OpenSSF Scorecard baseline: brianleach/flywheel

| | |
|---|---|
| Aggregate score | **3.1 / 10** |
| Scorecard version | v5.7.0 (d7552fb) |
| Commit scanned | `11355faf355c877e423d653d2f3506ef05b8bbee` (main) |
| Date | 2026-12-11 |
| Raw output | `.scorecard/baseline.json` |

Command, with the token passed inline from the existing gh login and never
written to disk:

```bash
GITHUB_AUTH_TOKEN=$(gh auth token) scorecard --repo=github.com/brianleach/flywheel \
  --format=json --show-details -o .scorecard/baseline.json
```

## All checks

A score of `?` means Scorecard had nothing to measure. Those checks are left
out of the aggregate.

| Check | Score | Risk | Reason |
|---|---|---|---|
| Binary-Artifacts | 10 | High | no binaries found in the repo |
| Branch-Protection | 0 | High | branch protection not enabled on development/release branches |
| CI-Tests | ? (no data) | Low | no pull request found |
| CII-Best-Practices | 0 | Low | no effort to earn an OpenSSF best practices badge detected |
| Code-Review | 0 | High | Found 0/30 approved changesets -- score normalized to 0 |
| Contributors | 0 | Low | project has 0 contributing companies or organizations -- score normalized to 0 |
| Dangerous-Workflow | 10 | Critical | no dangerous workflow patterns detected |
| Dependency-Update-Tool | 0 | High | no update tool detected |
| Fuzzing | 0 | Medium | project is not fuzzed |
| License | 10 | Low | license file detected |
| Maintained | 0 | High | project was created within the last 90 days. Please review its contents carefully |
| Packaging | ? (no data) | Medium | packaging workflow not detected |
| Pinned-Dependencies | 0 | Medium | dependency not pinned by hash detected -- score normalized to 0 |
| SAST | 0 | Medium | no SAST tool detected |
| Security-Policy | 0 | Medium | security policy file not detected |
| Signed-Releases | ? (no data) | High | no releases found |
| Token-Permissions | 0 | High | detected GitHub workflow tokens with excessive permissions |
| Vulnerabilities | 10 | High | 0 existing vulnerabilities detected |

No check errored or came back inconclusive because of token scope. The gh
token has `repo` scope and admin access, so Branch-Protection is a real 0:
`gh api repos/brianleach/flywheel/branches/main/protection` returns "Branch
not protected" and the repo has no rulesets. The three `?` results (CI-Tests,
Packaging, Signed-Releases) mean "no pull requests, no publishing workflow,
no releases yet", not a permissions problem.

Already at 10, nothing to do: Binary-Artifacts, Dangerous-Workflow, License
(MIT detected), Vulnerabilities.

## Fix now

Failing checks that file changes in this repo can fix, ordered by risk, then
effort.

| # | Check | Risk | Effort | Fix |
|---|---|---|---|---|
| 1 | Token-Permissions | High | one block | `.github/workflows/ci.yml` has no top-level `permissions:`, so the workflow token gets the repo default. Add `permissions: contents: read`. |
| 2 | Dependency-Update-Tool | High | one new file | Add `.github/dependabot.yml` for the two ecosystems in use: `uv` (pyproject.toml and uv.lock) and `github-actions`. |
| 3 | Pinned-Dependencies | Medium | two lines | `actions/checkout@v4` and `astral-sh/setup-uv@v6` are pinned to moving tags. Pin each to the commit the tag points at today, with the version in a trailing comment. |
| 4 | Security-Policy | Medium | one new file | Add a short `SECURITY.md` that points to GitHub private vulnerability reporting. |
| 5 | SAST | Medium | one new workflow | Not applied in this pass: it is outside the agreed list of fixes. Scorecard looks for `github/codeql-action` in a workflow, or for CodeQL runs on merged pull requests. See "Needs me" for the settings-only route. |

Fixes 1 to 4 are applied on this branch, one commit per check. Newer majors
exist for both actions (checkout v7, setup-uv v10). The pins stay on the
majors the workflow already uses so CI behavior does not change; Dependabot
will propose the upgrades.

## Needs me

GitHub settings and release work. None of this was done.

1. **Enable private vulnerability reporting, before merging this branch.**
   It is off today (`gh api repos/brianleach/flywheel/private-vulnerability-reporting`
   returns `{"enabled":false}`), and the new SECURITY.md links to the
   advisory form, which returns 404 until it is on.
   - Settings > Advanced Security > Private vulnerability reporting > Enable.
   - Or: `gh api -X PUT repos/brianleach/flywheel/private-vulnerability-reporting`
2. **Branch-Protection (High, 0).** Scoring is tiered, and a tier must be
   complete before the next one counts.
   - Settings > Rules > Rulesets > New ruleset > New branch ruleset.
   - Name it, set Enforcement status to Active, and under Target branches
     choose "Include default branch". Leave the bypass list empty.
   - Tier 1, worth 3/10 and free for a solo repo: tick "Restrict deletions"
     and "Block force pushes".
   - Optional, and it changes the daily flow because direct pushes to main
     stop working: tick "Require a pull request before merging" with 0
     required approvals, and "Require status checks to pass" with
     `check (ubuntu-latest)` and `check (macos-latest)` plus "Require
     branches to be up to date before merging".
   - Tier 2 also needs one approving review from someone else, so a solo
     repo tops out at about 4/10 here. See the next section.
3. **SAST (Medium, 0), settings-only route.** Settings > Advanced Security >
   Code scanning > CodeQL analysis > Set up > Default. Scorecard credits it
   once pull requests that ran CodeQL have merged.
4. **Signed-Releases (High, no data).** There are no releases, so this does
   not count against the score yet. From the first release on:
   - Build the artifacts with `uv build`.
   - Sign them and attach the signature files to the GitHub release next to
     the artifacts. A Sigstore bundle named `*.sigstore.json` (for example
     from `cosign sign-blob --bundle`) scores 8/10. SLSA provenance named
     `*.intoto.jsonl` (for example from the slsa-github-generator generic
     workflow) scores 10/10.
   - A release with artifacts and no signature scores 0, so set this up in
     the same change that cuts the first release.
5. **Nothing to do, they resolve on their own:**
   - Maintained (High, 0): Scorecard gives 0 to any repo under 90 days old.
     The repo was created on 2026-12-06, so this starts scoring on
     2027-03-06. One commit a week over the previous 90 days gets a 10.
   - CI-Tests (Low, no data): scores once pull requests merge with CI
     having run on them. The pull request for this branch would be the first.
   - Packaging (Medium, no data): only applies if flywheel is published as
     a package.

## Structural for a solo repo

These stay low with one maintainer.

| Check | Risk | Why it stays low | Worth chasing? |
|---|---|---|---|
| Code-Review | High | Needs an approving review from a second person on recent changes. GitHub does not let an author approve their own pull request. | No. |
| Branch-Protection, tiers 2 to 5 | High | Tier 2 needs 1 required reviewer, tier 4 needs 2 plus code owners. | No. Take tier 1 and stop. |
| Contributors | Low | Needs contributors from 3 or more companies, each with 5 of the last 30 commits. | No. |
| Fuzzing | Medium | Scorecard only detects OSS-Fuzz, ClusterFuzzLite, and a few language-specific fuzzers. Python property tests are not on the list. | No. A pipeline orchestrator with config-file inputs is a poor fuzzing target. |
| CII-Best-Practices | Low | A self-certification questionnaire at bestpractices.dev. "In progress" scores 2, "passing" scores 5, and gold needs more than one developer. | Not now. It is paperwork, and its weight is low. Revisit if other people start depending on flywheel. |

With these at or near 0, the aggregate cannot reach 10 for a solo repo no
matter what else is fixed.

## Before and after

Scorecard scores a GitHub repo from its default branch and the GitHub API, so
the fixes on this branch do not show in a GitHub scan until the branch is
merged. The "after" column is a local directory scan of this branch at
`cf60378`, saved as `.scorecard/after-local.json`. Local mode
runs only the file-based checks.

```bash
# From a clean export of HEAD. Scanning the working directory itself fails on
# the ignored .venv symlinks ("path escapes from parent").
git archive HEAD | tar -x -C "$EXPORT_DIR" && cd "$EXPORT_DIR"
scorecard --local=. --format=json --show-details -o after-local.json
```

| Check | Baseline (GitHub) | After (local) | Status |
|---|---|---|---|
| Binary-Artifacts | 10 | 10 | No change. |
| Branch-Protection | 0 | not run | GitHub only. No change expected from this branch. |
| CI-Tests | ? | not run | GitHub only. Expected to start scoring after the first merged pull request. |
| CII-Best-Practices | 0 | not run | GitHub only. No change expected from this branch. |
| Code-Review | 0 | not run | GitHub only. No change expected from this branch. |
| Contributors | 0 | not run | GitHub only. No change expected from this branch. |
| Dangerous-Workflow | 10 | 10 | No change. |
| Dependency-Update-Tool | 0 | 10 | Confirmed locally. Shows on GitHub after merge. |
| Fuzzing | 0 | 0 | No change. |
| License | 10 | 9 | No change. Local mode cannot use GitHub license detection, so it reports 9. GitHub stays at 10. |
| Maintained | 0 | not run | GitHub only. No change expected from this branch. |
| Packaging | ? | ? | No change. |
| Pinned-Dependencies | 0 | 10 | Confirmed locally. Shows on GitHub after merge. |
| SAST | 0 | 0 | No change. |
| Security-Policy | 0 | 10 | Confirmed locally. Shows on GitHub after merge. |
| Signed-Releases | ? | not run | GitHub only. No change expected from this branch. |
| Token-Permissions | 0 | 10 | Confirmed locally. Shows on GitHub after merge. |
| Vulnerabilities | 10 | 10 | No change. |

Aggregate:

- Baseline on GitHub: **3.1**.
- Expected on GitHub after merge: **about 5.8**. This is an estimate, not a
  measured score. It applies the four confirmed check scores to the baseline
  using Scorecard's risk weights (Critical 10, High 7.5, Medium 5, Low 2.5),
  which reproduce both the 3.1 baseline and the local aggregate.
- The local scan reports 8.4. That is not the new score: it covers 10 of
  the 18 checks and leaves out every GitHub-side check that scores 0.

Still at 0 after merge until the steps in "Needs me" are done, or by design:
Branch-Protection, Maintained (until 2027-03-06), SAST, Code-Review,
Contributors, Fuzzing, CII-Best-Practices.
