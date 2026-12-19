<!-- Copyright (c) Advanced Micro Devices, Inc., or its affiliates. -->
<!-- SPDX-License-Identifier: MIT -->

# XT-NNN: <title>

- Lane: <lane>
- Severity: <Critical|High|Medium|Low>
- Reachable via frontend / shim / Python: <which, or N>
- Status: <OPEN|FIXED@<head>|UNCONFIRMED|PENDING-DEVICE|UNVERIFIED|DISMISSED|MERGED:<XT-NNN>>

A draft in `lanes/<lane>/drafts/<draft>.md` uses this layout with `<draft>` in place of `XT-NNN`.

## Summary

<Two or three sentences: what goes wrong, under what condition.>

## Entry point

<The frontend, shim or Python call or sequence that triggers it.>

## Reproduction

In the commands, `lane-dir` is the lane project, `install-prefix` the hipDNN install, `build-dir` the build output and `exe` the test executable.

```bash
# exact commands, from a clean shell
build-lane.sh <lane-dir> <install-prefix> <build-dir>
<build-dir>/<lane>/bin/<exe> --gtest_filter='Issue_<lane>_<nn>_<slug>*'
```

## Expected vs observed

- Expected: <behavior>, defined by <doc path and section, header comment, or cudnn-frontend path @ tag>.
- Observed: <result, error text, crash signature or hang>.

## Severity reason

<One line: the impact that sets the severity; an unreachable finding is capped at Medium.>

## Test

`<lane-dir>/<file>`, test `Issue_<lane>_<nn>_<slug>`. It asserts the correct behavior, so it fails
at the pinned head. Crash: death test or subprocess check. Hang: a watchdog or deadline inside the test that fails when hit (harness timeout yields ERROR, which is never promoted).

## Evidence

- Head: <sha>
- Arch: <gfx942|gfx950|host>
- Log: <path under the run directory>

## Dedup check

- Sources searched: `known-blackbox.md`, `LEDGER.md`, the knowledge base, open GitHub issues and PRs.
- Result: <no match | matches <ref>: how this differs (symptom, entry point, op or severity)>.

## Introduced

<`<sha> (#<PR>)` or `unknown: <reason>`; `n/a` in a general sweep.>

## Critical review

- Verdict: <confirmed|adjusted|dismissed|merged>
- Component: <hipdnn-frontend|hipdnn-backend|hipdnn-sdk|hipdnn-python|miopen-provider|hip-kernel-provider|hipblaslt-provider|delegated-library|docs|other>
- API use: <valid|invalid|extreme>
- Reason: <code-verified root cause, decline feasibility, and severity calibration>
