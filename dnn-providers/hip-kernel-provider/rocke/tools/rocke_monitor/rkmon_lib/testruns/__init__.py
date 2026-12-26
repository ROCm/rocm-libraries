# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Test runs: the monitor's own runs of a repository's tests, apart from its GitHub CI (the test runs design).

A context (review, nightly, weekly) asks a plan hook for its jobs; each job is placed on a runner (an environment on a
backend), run by one job script, and judged by one function. The modules, primitives first:
- settings.py: the feature's settings, read in one place, with their defaults.
- formats.py: the formats and editions of every file the hooks and the monitor exchange.
- plans.py: the plan's contract: job fields, exit-code tables, run names, the order of jobs, refused plans.
- outcome.py: a job's verdict, the test counts, and `outcome(run)`, the one answer every view reads.
- preflight.py: the built-in preflight and the ownership walk; standard library only, so it runs on a node alone.
- envs.py: environments, their components and capabilities, their coherence, and the pin ledger.
- place.py: requirements matched to runners' capabilities, fan-out by target, and the can't-run-here moves.
- hooks.py: hook references, the slot invocation of a hook, and the plan as `rk tests plan` shows it.
- trees.py: the trees hooks and jobs read, made from the clone as it is: a commit's files, the merge commit, the
  shallow repository a job runs in.
- cases.py: the tests a job's output lists, from its JUnit files or its results file; standard library only, so the
  job script runs it on the node to pick the tests its flaky rerun reruns.
- script.py: the one job-script writer, with each component kind's activation piece, the time-out watch and the
  flaky rerun.
- backends/: the backend contract, its registry, and the `local` backend.
- results.py: a job's results and its flaky rerun's, the test history and flake record, `base`, comparisons,
  reproduce blocks and the failure stack.
- runs.py: a run's record and its advance: submit, poll, collect, judge, retry, move, record; a run that reproduces
  one test.
- source.py: test runs as a test results source (rkmon_lib/test_results.py): each check of a head's newest run.
- commands.py: `rk tests <verb>`.
- plugin.py: what the feature adds at the core's extension points (rkmon_lib/extensions.py), the only way the core
  reaches it: the core never imports this package.
"""
