# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Test runs as a plug-in: what the feature adds at the core's extension points (rkmon_lib/extensions.py). The core
loads it; nothing in the core imports it. Loading it imports no other module of the feature: each entry imports what
it runs when it is called.

- COMMAND: the `rk` command, `tests`.
- HELP: its section of `rk --help`.
- JOB_KIND: the detached job kind of the `local` backend's jobs (`testruns`, backends/local.py).
- SOURCE_NAME: the test results source's name in the setting `test_results` (`test_runs`).
- `add_arguments(parser)`: the arguments of `rk tests` (a verb of commands.VERBS, its words, --context, --pr).
- `run(args, cfg, store) -> int`: `rk tests <verb>` (commands.main).
- `results(cfg, store, head, base_ref) -> {check: Result}`: the test results source's answer (source.results).
- `register()`: adds the command COMMAND, the job kind JOB_KIND (a PR-code kind) and the test results source
  (`results`, as SOURCE_NAME).
"""

from __future__ import annotations

from .. import extensions, test_results

COMMAND = "tests"
JOB_KIND = "testruns"
SOURCE_NAME = "test_runs"
HELP = """\
Test runs (the monitor's own runs of the repository's tests, off unless the settings turn them on; rkmon_lib/testruns/):
  tests plan --context review|nightly|weekly [--pr N]   the context's plan as its plan hook gives it, and the
                       runner each run would take, or why none can: for review, PR N merged with the base branch as
                       the clone has them (nothing is fetched); for nightly and weekly, the base branch's tip
  tests pins           each environment component's pins: the active one, the candidate, the runs that cite it
  tests set-pin ENV COMPONENT VALUE   record VALUE as the candidate pin of COMPONENT in environment ENV
  tests approve-pin ENV | tests decline-pin ENV   make ENV's candidate pins active, or drop them
  tests repro RUN-ID TEST   rerun TEST of run RUN-ID on the runner it ran on, with the same commits and pins and the
                       jobs it needs, in the foreground until it ends; then its failure stack and reproduce blocks
"""


def add_arguments(parser) -> None:
    """The arguments of `rk tests`: see the module's docstring."""
    from . import commands, settings

    parser.add_argument("verb", choices=tuple(commands.VERBS))
    parser.add_argument(
        "words",
        nargs="*",
        help="the verb's words: ENV, COMPONENT, VALUE, or RUN-ID TEST",
    )
    parser.add_argument("--context", default=None, choices=tuple(settings.CONTEXTS))
    parser.add_argument("--pr", type=int, default=None)


def run(args, cfg, store) -> int:
    """`rk tests <verb>`: see the module's docstring."""
    from . import commands

    return commands.main(args, cfg, store)


def results(cfg, store, head: str, base_ref: str) -> dict:
    """The test results source's answer: see the module's docstring."""
    from . import source

    return source.results(cfg, store, head, base_ref)


def register() -> None:
    """Add the feature's entries: see the module's docstring."""
    extensions.add("commands", COMMAND, extensions.Command(HELP, add_arguments, run))
    extensions.add("job_kinds", JOB_KIND, extensions.JobKind(pr_code=True))
    extensions.add("sources", SOURCE_NAME, test_results.Source(results))
