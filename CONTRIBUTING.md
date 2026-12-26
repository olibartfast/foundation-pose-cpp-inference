# Contributing

This repository uses trunk-based development (TBD): `main` is the single trunk and should stay releasable. Changes land in small, verified batches, either directly on trunk where repository policy permits or through short-lived change branches and review. Do not add a long-lived `develop` branch or use a shared feature branch as an integration line.

## Branch and release contract

| Ref | Base | Purpose | Required destinations |
| --- | --- | --- | --- |
| `main` (trunk) | Existing primary history | Always-releasable integration line; source of fixes and releases | Receives small, verified changes; release tags identify released commits |
| `change/<slug>` (short-lived) | Current verified `origin/main` | One small change for review, CI, or isolation; owned by one developer, pair, or one developer and their agents | Integrated into `main`, then deleted |
| `fix/<slug>` (short-lived) | Verified `origin/main`; an affected release tag/branch only when the bug cannot be reproduced on trunk | Minimal production repair | Trunk first, then cherry-picked to affected `release/<version>` branch/tag; branch-first fixes must be backported immediately |
| `release/<version>` (optional, short-lived) | Chosen tested `main` commit (may be behind `main` HEAD) | Release stabilization, version metadata, documentation, and backported fixes; no ongoing feature work | Tag on the tested commit; receives selected fixes via cherry-pick from trunk; deleted after support ends, once an immutable tag exists |

## Short-lived change lifecycle

1. **Sync from verified trunk.**
   ```bash
   git fetch origin --prune
   git switch -c change/<slug> origin/main
   ```
   Do not base new work on a stale local branch or an unverified HEAD.

2. **Keep the change small.** One scoped change per branch, owned by one developer/pair or one developer plus their agents. Keep branches to hours or at most a couple of days, including review time. Split larger features into slices that can each land safely on trunk. Never merge an in-progress change branch into another change branch or directly into a release branch.

3. **Verify before landing.** Run the checks relevant to the change; for code changes, at minimum:
   ```bash
   cmake --preset default && cmake --build build
   cmake --build build --target run_tests
   pre-commit run --all-files   # clang-format + cppcheck
   ```
   Run `clang-tidy` where configured and include both disabled and enabled paths when changing flagged behavior. The GitHub Actions workflow (`.github/workflows/ci.yml`) runs configure/build/`ctest` and Python syntax checks, but local verification remains the quality gate; do not bypass failing checks or hooks.

4. **Re-sync if the branch lives beyond a day.** Bring in the current `origin/main`, resolve conflicts file by file, and rerun affected checks. Do not merge another in-progress branch to pick up its work.

5. **Integrate through the approved path.** Push only the explicit short-lived branch ref when authorized, open a pull request when review is required, and review the full diff against current trunk. The repository currently has no branch protection (unavailable on the current GitHub plan for this private repository); the CI workflow reports checks but does not enforce merges, so direct integration into `main` is allowed only after the same local verification. Keep one small change per trunk commit (prefer squash-merging PRs) and respect any future merge-queue or required-check policy.

6. **Validate trunk, then clean up.** Confirm the resulting trunk commit is green; if trunk breaks, fix it or use `git revert` on the offending commit rather than stacking unrelated work. Delete the change branch after confirmed integration and authorized cleanup; start follow-up work from a fresh branch off current trunk.

## Incomplete work: flags and abstraction

When a feature cannot land safely in one short-lived change, land small slices behind an inactive feature flag or branch by abstraction with the default path safe and deployable. Give each flag an owner, rollout plan, and removal condition; test both states. Remove the flag and dead path through a normal trunk change once rollout completes or is abandoned. No feature-flag framework exists in this repository yet; do not introduce one ad hoc without recording its lifecycle and cleanup owner in the change description.

## Releases from trunk

- Choose and record the exact **tested `main` commit** for the release; do not assume latest `HEAD` is the release commit.
- Run release verification on that commit, then tag it according to repository policy. There are no release tags yet; when establishing a version convention, use immutable tags (for example `vMAJOR.MINOR.PATCH`) and never move or overwrite a published tag. Publishing tags or triggering deployment requires explicit authorization.
- For high-cadence delivery, fix defects on trunk and roll forward. Use `git revert` or a disabled feature flag for a quick rollback, then land the correction through the normal small-change path.
- To patch an older deployed version, create `release/<version>` retroactively from its release tag or trusted commit and apply the trunk-first fix flow below. Do not branch a hotfix from unverified trunk HEAD.

## Optional release branch

1. Confirm release scope, version, and chosen tested trunk commit. Cut `release/<version>` just in time from that commit; it may be behind `main` HEAD or created retroactively from a trusted tag/commit.
2. Freeze feature scope on the release branch. Allow only stabilization fixes, release metadata, documentation, and required backports. Continue normal feature work on trunk.
3. Reproduce and fix production bugs **on trunk first** with a regression test, verify the fix on trunk, then cherry-pick the exact commit(s) to `release/<version>` and rerun release-branch checks. Record what was cherry-picked and who approved it.
4. If a defect genuinely cannot be reproduced on trunk, fixing on the release branch is an exception: validate it there, backport the repair to trunk immediately, and record the risk or deferred propagation.
5. Tag the tested release commit, integrate through the release process, and validate the deployed result separately from the tag/merge. Do not merge `release/<version>` back into `main`.
6. Keep the release branch only while that version is supported or in production. Before deleting it, ensure an immutable tag exists at the released commit and all supported fixes exist in trunk or are properly backported; never lose the only record of a patch.

## Production fixes and patches

- If production deploys from trunk: fix on trunk through the normal small-change path, validate, then deploy or roll forward. Use `git revert` for a bad trunk commit.
- If production runs a release branch or tag: fix on trunk first when the defect exists there, cherry-pick the exact fix to the affected release branch (or a retroactively created branch from the tag), validate both targets, tag the patch release, and update the backport record.
- Never rewrite shared trunk or release history with force-push, and never move a published release tag. Use `git branch -d` only after confirming integration; if it refuses, inspect why instead of escalating to `-D`.
- Use `git merge-base --is-ancestor <source-tip> <destination>` to verify ordinary merges; for squash/rebase/cherry-pick integrations, verify exact commit IDs, patch equivalence (`git cherry -v <destination> <source>`), and rerun tests on the destination.

## Parallel agents and worktrees

When multiple agents or worktrees run in parallel, each gets its own short-lived branch and obeys the single-owner rule. Integrate one change at a time, re-sync the others with current trunk, and remove merged or abandoned worktrees promptly.
