# Development Guide: `.github/scripts`

Python automation scripts that support CI/CD workflows for the ROCm Libraries
monorepo. This guide covers setup, the script inventory, how to run tests, and
script-specific guidance for contributors.

---

## Setup

Many Linux distributions manage the system Python through the OS package manager
and reject `pip install` without `--break-system-packages`. Use a venv instead:

```bash
# One-time setup
python3 -m venv ~/.venv/rocm-scripts
source ~/.venv/rocm-scripts/bin/activate
pip install -r .github/requirements.txt
```

Or without activating:

```bash
python3 -m venv /tmp/rocm-scripts-venv
/tmp/rocm-scripts-venv/bin/pip install -r .github/requirements.txt
```

No build step is required. All scripts are plain Python 3.12 and import only
from the standard library plus the packages above.

---

## Directory Layout

> Keep this tree and the [Workflow → Script Reference](#workflow--script-reference)
> table up to date when adding, removing, or renaming scripts.

```
.github/
├── scripts/
│   ├── DEVELOPMENT.md                  ← this file
│   │
│   ├── # Shared libraries
│   ├── ci_utils.py                     ← retry, path matching, GITHUB_OUTPUT helpers
│   ├── config_loader.py                ← loads/validates repos-config.json
│   ├── github_cli_client.py            ← GitHub REST API wrapper (reads GH_TOKEN)
│   ├── mirror_git.py                   ← shared clone, stage, commit, and push operations
│   ├── mirror_state.py                 ← durable per-destination state branch
│   ├── repo_config_model.py            ← Pydantic model for repos-config.json entries
│   ├── verified_mirror.py              ← tree observation and cursor transitions
│   │
│   ├── # Mirror sync (monorepo → sub-repos)
│   ├── pr_detect_changed_subtrees.py   ← changed subtrees + destination matrix
│   ├── pr_merge_sync_patches.py        ← generate patch + push one destination
│   ├── pr_merge_sync_push_range.py     ← plan and run ordered destination queues
│   ├── pr_merge_sync_reconcile.py      ← bootstrap, retry, or explicitly repair state
│   │
│   ├── # TheRock / multi-arch CI
│   ├── component_ci.py                 ← per-component CI trigger flags
│   ├── check_wheel_freshness.py        ← fail CI if nightly wheels are stale
│   │
│   ├── # PR automation
│   ├── pr_category_label.py            ← add/remove category labels from changed paths
│   ├── apply-labels.py                 ← apply labels to a PR via GitHub API
│   ├── collect-labels.py               ← collect labels from a source repo
│   ├── import_subrepo_prs.py           ← import sub-repo PRs into the monorepo
│   ├── notify_teams.py                 ← route CI failure alerts to MS Teams channels
│   │
│   ├── # Repo maintenance
│   ├── get_changed_projects.py         ← git-diff → validated changed project list
│   │
│   └── tests/
│       ├── test_github_cli_client.py
│       ├── test_mirror_state.py
│       ├── test_pr_detect_changed_subtrees.py
│       ├── test_pr_merge_sync_patches.py
│       ├── test_pr_merge_sync_push_range.py
│       ├── test_pr_merge_sync_reconcile.py
│       └── test_verified_mirror.py
│
├── repos-config.json                   ← subtree → sub-repo mapping (read by config_loader)
└── requirements.txt                    ← pydantic, pytest, requests
```

---

## Workflow → Script Reference

> Keep this table up to date when workflows are added or scripts are moved.

| Workflow file | Script(s) invoked |
|---|---|
| `pr-merge-sync-patches.yml` | `pr_merge_sync_push_range.py`, `pr_detect_changed_subtrees.py`, `pr_merge_sync_patches.py`, `mirror_git.py`, `mirror_state.py`, `verified_mirror.py` |
| `pr-merge-sync-patches-manual.yml` | `pr_detect_changed_subtrees.py`, `pr_merge_sync_patches.py`, `mirror_git.py` |
| `pr-merge-sync-reconcile.yml` | `pr_merge_sync_reconcile.py`, `pr_merge_sync_push_range.py`, `mirror_git.py`, `mirror_state.py`, `verified_mirror.py` |
| `component-ci.yml` | `component_ci.py` |
| `component-ci-hipdnn-superbuild.yml` | `check_wheel_freshness.py` |
| `labeler.yml` / `pr-org-label.yml` | `apply-labels.py`, `collect-labels.py`, `pr_category_label.py` |
| `pr-import.yml` / `multiple_pr_import.yml` | `import_subrepo_prs.py` |

---

## Running the Tests

Tests live in `.github/scripts/tests/` and use `unittest`, runnable via
`pytest` with no extra configuration. Run from the `scripts/` directory:

```bash
# Run the full suite
cd .github/scripts
pytest . -v

# Without an activated venv (substitute your venv path)
/tmp/rocm-scripts-venv/bin/pytest . -v

# Run one file
pytest tests/test_pr_merge_sync_patches.py -v
```

Each test file puts `.github/scripts/` on `sys.path` itself, so `pytest .`
works locally without any extra setup.

On pull-request and push events, the `pre-commit` workflow runs the seven mirror
test modules whenever a change touches the mirror scripts, their tests,
repository configuration, dependencies, any mirror workflow, or
`pre-commit.yml` itself. Run the same scoped suite locally before pushing so
failures do not wait for CI.

### Test conventions

- File naming: use `test_<script_stem>.py` for new files. Pre-existing files use
  `<script_stem>_test.py`; leave them as-is when making unrelated changes.
- Keep tests free of real network calls. `GitHubCLIClient` is the only class
  that makes HTTP requests — replace it with a `MagicMock` or a hand-written
  stub in every test that reaches it.
- Use `tempfile.TemporaryDirectory` for any test that needs real filesystem or
  git operations.
- Follow the import pattern used by the existing test files:

```python
import sys, os, unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.fspath(Path(__file__).parent.parent))
import my_script as sut   # "system under test"
```

---

## TDD Approach for Bug Fixes

When fixing a bug in an existing script:

1. **Write a failing test first.** The test should assert the *desired* behavior
   against the current (unfixed) code — it will fail.
2. **Fix the production code** until the test passes.
3. **Run the full suite** to confirm nothing regressed.

Tests that document *current* buggy behavior (written before the fix) should
use `@pytest.mark.xfail(strict=True)` so the suite stays green until the bug
is fixed, at which point the mark is simply removed. The `reason` string should:
- Describe what is currently broken
- Reference the relevant issue or PR

```python
@pytest.mark.xfail(reason="BUG: <description of what currently happens>, see ALMIOPEN-XXXX", strict=True)
def test_some_buggy_behavior(self):
    result = sut.some_function(...)
    assert result == CORRECT_VALUE  # the value it SHOULD produce
```

---

## Adding a CI Job for Script Tests

Add a lightweight job to `pre-commit.yml` or a new `scripts-unit-tests.yml`:

```yaml
- name: Run script unit tests
  run: |
    pip install -r .github/requirements.txt
    pytest .github/scripts/tests/ -v
```

---

## Script-Specific Guidance

### Mirror Sync — push ranges, PR detection, and patch application

`pr_merge_sync_push_range.py` drives the automatic `develop` workflow. Planning
runs in a small serialized queue and resolves the current `develop` tip only
after entering that queue, so a surviving plan absorbs replaced push events and
stale reruns. It persists the expected destination ranges as a workflow
artifact, then recovers each queue from that manifest and the completed worker
results. A missing, unreadable, failed, or cancelled worker retains its planned
start; only one explicitly successful worker advances to the planned tip.
Matrix jobs use short display names, run under destination-specific concurrency,
and synchronize commits oldest-first. Destinations with
`verify_tree_parity: true` read their cursor from a dedicated
`rocm-libraries-mirror-state` branch after bootstrap. The worker advances that
cursor only after the destination root tree equals the authoritative source
subtree tree. Before a verified state exists, the planner emits an explicit
bootstrap worker using the destination's legacy checkpoint; it catches up any
pending source work, proves exact parity, and writes the first durable cursor.
A blocked or unreadable verified state emits a failing destination worker rather
than silently disappearing from a green workflow. `fail-fast: false` allows
legacy mirrors to continue. Scheduled or manual reconciliation retries blocked
state from its previous verified cursor.
`pr_detect_changed_subtrees.py` rejects an unmerged manual-rerun input before
it emits the one-worker-per-destination matrix. A merged pull request with no
auto-push destination remains a valid empty plan. The manual workflow uses the
automatic workflow's per-destination concurrency group, so automatic and manual
publication cannot race and one failed manual target cannot cancel another.

The planner supports one-commit squash merges into `develop`. It requires each
first-parent source commit to map exactly to one merged pull request and rejects
multi-commit rebase merges rather than skipping or guessing their identity. If
repository settings permit rebase merges, affected destinations fail closed.
Repository policy must disable that merge strategy or add explicit support.

Automatic and manual workers intentionally share a destination concurrency
group to prevent simultaneous publication. GitHub may replace a pending worker
in that group even with `cancel-in-progress: false`. The automatic planner
recovers a replaced automatic worker from its persisted plan. A replaced manual
run remains visibly cancelled and can be rerun; a running worker is not cancelled.

### Blast radius

The mirror tooling remains generic shared infrastructure. Configuration enables
automatic subtree pushes for 22 destinations, but currently opts only
`projects/composablekernel` into durable tree verification. Other destinations
retain their legacy queues and can adopt verified state after their owners
coordinate repair and establish an exact baseline. CK state or reconciliation
failure never suppresses another destination's plan.

Manual reruns also discover every affected auto-push destination. Their matrix
workers are independent and capped at 20 concurrent jobs, so destinations that
were previously hidden behind an earlier serial failure may now publish or fail
visibly. The aggregate workflow may remain red after another destination fails
even when CK succeeds.

`pr_detect_changed_subtrees.py` retains its newline-delimited `subtrees` output
for documentation preview and other existing consumers. Its `matrix` output is
additive. Invalid or stale destination names passed directly to
`pr_merge_sync_patches.py` fail before any target is published instead of being
silently ignored.

The nested hipCCL scaffold and `ROCm/rocm-systems` contain separate copies of
some scripts. They do not import or execute this repository's copies and must be
updated independently if they adopt these behaviors.

**Never test changes to these scripts by merging to `develop`** — use the
approaches below.

#### Dry-run (read-only, uses real GitHub API)

All three scripts accept `--dry-run --debug`. In this mode every step runs
except writing to `GITHUB_OUTPUT` or pushing to a sub-repo. A `GH_TOKEN` with
read-only PR access is sufficient.

```bash
export GH_TOKEN=<your-personal-access-token>

# Detect changed subtrees for a previously merged PR
python .github/scripts/pr_detect_changed_subtrees.py \
  --repo ROCm/rocm-libraries \
  --pr <pr-number> \
  --require-auto-push \
  --dry-run --debug

# Simulate one destination's patch-and-push cycle without pushing
python .github/scripts/pr_merge_sync_patches.py \
  --repo ROCm/rocm-libraries \
  --pr <pr-number> \
  --subtrees "projects/rocblas" \
  --dry-run --debug

# Simulate an automatic push containing one or more merged PRs
python .github/scripts/pr_merge_sync_push_range.py \
  --repo ROCm/rocm-libraries \
  --before <push-before-sha> \
  --after <push-after-sha> \
  --dry-run --debug

# Inspect CK bootstrap, reconciliation, or an explicit repair without writing
python .github/scripts/pr_merge_sync_reconcile.py \
  --repo ROCm/rocm-libraries \
  --subtree projects/composablekernel \
  --source-tip <develop-sha> \
  --dry-run --debug
```

Use an already-merged PR or pushed range. The commits must be available in the
local clone so real patches can be generated without modifying a mirror.

#### Local bare-repo harness (no GitHub token needed)

For git-level bugs (staging, patch application, push reliability):

```bash
# Create a fake bare "sub-repo" target
git init --bare /tmp/test-subrepo.git
git clone /tmp/test-subrepo.git /tmp/test-subrepo-seed
git -C /tmp/test-subrepo-seed commit --allow-empty -m "initial"
git -C /tmp/test-subrepo-seed push origin main
rm -rf /tmp/test-subrepo-seed

# Generate a patch from a real or test commit
MERGE_SHA=$(git rev-parse HEAD)
git format-patch -1 "$MERGE_SHA" --relative=projects/mylib \
  --output /tmp/mylib.patch

# Apply manually to inspect behavior
git clone /tmp/test-subrepo.git /tmp/test-apply
git -C /tmp/test-apply apply /tmp/mylib.patch
```

#### Verified CK reconciliation

`pr-merge-sync-reconcile.yml` runs daily for configured verified destinations.
An authorized manual dispatch can select one destination, but the workflow never
exposes authoritative tree repair. The CLI retains an explicit `--repair-tree`
plus `--repair-reason` path for a CK-approved operator credential; do not wire it
to Actions until a protected environment requires CK-owner approval. Bootstrap
records a healthy cursor only from exact tree equality; a mismatch without a
prior cursor requires that controlled repair path.

State is stored at `.rocm-libraries/mirror-state.json` on the destination's
parentless `rocm-libraries-mirror-state` branch; the branch contains only state
history, not a copy of destination source. Before rollout, the destination owner
must protect this branch from force-push and deletion and restrict writes to the
mirroring App and designated administrators. State reads independently prove
that the stored source cursor, source tree, mirror commit, and mirror tree still
match before trusting the cursor.

A target push precedes parity verification, and parity verification precedes the
state write. If the state write fails, the old cursor remains authoritative and
exact provenance makes the retry idempotent. State-branch pushes may trigger
repository workflows whose branch filters include all branches; destination
owners should exclude the state branch from product builds.

#### Manual workflow re-trigger (nearest thing to a staging run)

1. Open **Actions → Manual Patch Rerun → Run workflow**
2. Enter the PR number of a previously merged PR that touched your subtree
3. The workflow uses real credentials and pushes to the real sub-repo

> ⚠️ Only use this for PRs whose changes were already intended to land.

#### PR checklist for mirror-sync fixes

- [ ] Root cause described in the PR body
- [ ] Fix is in the smallest possible function
- [ ] Unit test in `tests/` reproduces the bug before the fix and passes after
- [ ] `pytest .github/scripts/tests/ -v` passes locally
- [ ] `--dry-run --debug` smoke test passes against a real merged PR number
- [ ] PR references the issue being fixed (link or description in PR body)

---

### PR Automation — `pr_category_label.py`, `apply-labels.py`, `collect-labels.py`

These scripts apply category labels to PRs based on changed file paths.
`apply-labels.py` and `collect-labels.py` use raw `requests` calls rather than
`GitHubCLIClient`. They have no unit tests yet; if you change them, add tests
before merging.

---

### Notifications — `notify_teams.py`

Routes CI failure alerts to the correct Microsoft Teams channel. Webhook URLs
are stored as repository secrets and are not accessible in dry-run/local
testing. The routing logic (PR title tag matching, component-name fallback) is
pure Python and is independently testable without a live webhook.

In `therock-multi-arch-ci.yml`, build and test jobs run inside TheRock's
reusable workflows, so the `notify_teams_on_failure` job calls this script once
with `--failed-jobs-from-run`. The script lists the failed `Linux::`/`Windows::`
jobs of the run attempt (skipping `(xfail)` jobs), downloads each job log with
`gh api`, cuts it at the first `##[error]` line, strips timestamps, ANSI
escapes and the runner's `##[group]Run …` step headers, routes test jobs by job
name and build jobs by `--component-name`,
sends one notification per job, and exits 1 if any notification failed. The
job is `continue-on-error`, so a notifier failure never blocks a PR. It runs
only for `pull_request` events: the Teams flow looks up every message by its
`**PR #<n>:**` line and rejects messages without one. The notify step is
skipped when neither webhook secret is set (fork and Dependabot PRs), which
is checked directly instead of inferring it from the PR head being a fork.

To debug this mode locally against a real run, point it at that run and use
`--dry-run` (requires an authenticated `gh` or `GH_TOKEN`):

```bash
GITHUB_REPOSITORY=ROCm/rocm-libraries GITHUB_RUN_ID=<run-id> GITHUB_RUN_ATTEMPT=1 \
python .github/scripts/notify_teams.py \
  --failed-jobs-from-run \
  --webhook-urls '{"miopen": "https://placeholder"}' \
  --pr-number 123 \
  --pr-title "[miopen] Fix something" \
  --component-name projects/miopen \
  --dry-run
```

Use `--dry-run` to exercise the routing logic locally without sending a
notification:

```bash
python .github/scripts/notify_teams.py \
  --failure-stage test \
  --log-path ./test_output.log \
  --webhook-urls '{"miopen": "https://placeholder"}' \
  --pr-number 123 \
  --pr-title "[miopen] Fix something" \
  --component-name miopen \
  --dry-run
```

Sample logs for local runs live in `test/team_notification_fixtures/`.
