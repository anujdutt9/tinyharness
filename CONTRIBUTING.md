# Contributing to TinyHarness

## Name branches and pull requests

Use `<type>/<short-kebab-case-topic>` for a branch and
`<type>: <imperative summary>` for its pull request title. Use the same type in
both places. Choose it by the primary outcome for the reader. Supporting tests,
docs, and fixes can go in a feature PR.

| Type | Use for | Branch example |
|---|---|---|
| `feat` | A new capability | `feat/telemetry-and-reliability` |
| `fix` | A behavior correction | `fix/retry-timeouts` |
| `docs` | Documentation only | `docs/local-model-setup` |
| `refactor` | Internal restructuring | `refactor/session-storage` |
| `test` | Test coverage only | `test/session-resume` |
| `chore` | Maintainer tooling or dependencies | `chore/update-ci-tools` |
| `release` | A version cut | `release/v0.2.0` |

Keep the topic stable if the PR gains an issue or roadmap number. Put those
references in the PR body. For a release use `release: publish vX.Y.Z`.

## Describe the pull request

Use the [pull request template](.github/PULL_REQUEST_TEMPLATE.md) in this order.

1. **Summary** covers the problem, what changed, and why it matters.
2. **Verification** lists what ran and the results. Include skips, meaningful
   warnings, and what remains unverified. Link to evidence and commands for
   user-visible changes.
3. **Rollout** states defaults, compatibility or migration effects, and how users
   enable or override the behavior. Use a short sentence for changes that require
   no user action.

For screenshots, capture a verified run using synthetic inputs and omit account
details, credentials, and private paths. Link the checked-in image and the evidence
that backs it up. In backend docs, record the tested version, setup, and scope.

Use a short description for a small change. Write for a reviewer who has not read
the original issue or development chat.

## Write release notes

[CHANGELOG.md](CHANGELOG.md) is the source for release notes. During development,
add user-visible changes under `## Unreleased`. Use the relevant Keep a Changelog
sections in this order and omit empty ones.

- **Added** for new capabilities.
- **Changed** for behavior or default changes.
- **Deprecated** for features scheduled for removal.
- **Removed** for features that are gone.
- **Fixed** for corrected behavior.
- **Security** for security fixes. Describe the user impact and upgrade guidance.

Write each bullet in terms of what users can do or what now works. Name commands,
flags, and settings where readers need them. Call out compatibility changes
prominently and give migration steps. Link to reproducible evidence where it
helps users evaluate a change. Leave internal-only changes in the PR description.

For a release, use a `release/vX.Y.Z` branch. Bump `__version__` in
`tinyharness/version.py`, move the accumulated entries to
`## [X.Y.Z] - YYYY-MM-DD` using the release date, and add a fresh
`## Unreleased` above them. The release title is `tinyharness vX.Y.Z`. Use the
version's changelog section as the release body and resolve repository links
against the release tag. The matching `vX.Y.Z` tag triggers the existing release
workflow after the release change merges.
