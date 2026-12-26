# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The core's extension points: the registries through which an optional feature plugs into the monitor. The core
never imports a feature; it reads these registries, and a feature fills them when its plug-in is loaded. With no
plug-in, every registry is empty and the monitor runs as it would without the feature's code.

- POINTS: each extension point -> the part of the core that owns and reads it:
  `gates` (the merge queue's gate registry), `rows` (the review pipeline's row providers), `cards` (the dashboards'
  card providers), `needs_you` (the report's Needs-you providers), `tick_steps` (the full tick's steps and the schedule
  module's timers), `commands` (the `rk` dispatcher), `retention` (upkeep's kept folders), `routes` (the team web
  service), `write_commands` (the outward table and the write broker), `job_kinds` (jobs and slots), `sources` (the
  test results interface's sources, rkmon_lib/test_results.py).
- TYPES: each point whose reader is in place -> the type of its entries: `commands` Command, `job_kinds` JobKind,
  `sources` Source. A point gets its type when it gets its reader; until then nothing can be added to it.
- PLUGIN_MODULE: the module name that makes a subpackage of rkmon_lib a plug-in (`rkmon_lib/<package>/plugin.py`); its
  `register()` adds the plug-in's entries with `add`. A plug-in imports no more than its entries' names and types
  need when it loads; each entry imports what it runs when it is called, so loading costs every `rk` command little.
- Command(help, add_arguments, run): an `rk` command: HELP, its section of `rk --help` (a title line, then a line per
  form, indented as the help's other sections are); `add_arguments(parser)` adds its arguments to its argparse
  parser; `run(args, cfg, store) -> int` runs it and gives its exit code.
- JobKind(pr_code): a detached job kind (rkmon_lib/jobs.py); PR_CODE true when its jobs build or run a PR's code, so
  `jobs.kill` frees the PR runners' slots they took.
- Source(results): a test results source (rkmon_lib/test_results.py): `results(cfg, store, head, base_ref) -> {check:
  test_results.Result}`, each check it has an answer for, for HEAD tested against BASE_REF.
- `add(point, name, entry)`: register ENTRY as NAME at POINT. ValueError for a point not in POINTS, a point with no
  type in TYPES yet (no reader), an entry that is not of the point's type, and a name the point already has.
- `remove(point, name)`: drop NAME from POINT, if it is there (for tests that register an entry of their own).
- `entries(point) -> dict`: POINT's entries, name -> entry, in the order they were added, after `load`. ValueError for
  a point not in POINTS.
- `load() -> tuple`: import each plug-in module of rkmon_lib's subpackages, in name order, and call its `register()`;
  once per process (a second call loads nothing more). The packages loaded, by name. A plug-in that fails to load
  (its import or its `register()` raises) adds nothing, keeps nothing it added before it failed, and is named in one
  line on stderr ("rk: the plug-in rkmon_lib/<package> did not load (<error>); rk runs without it"); the rest load.
- `help_text() -> str`: each registered command's HELP, in name order, a blank line before each; "" with none.
"""

from __future__ import annotations

import importlib
import pathlib
import sys
from typing import Callable, NamedTuple

POINTS = {
    "gates": "the merge queue's gate registry",
    "rows": "the review pipeline's row providers",
    "cards": "the dashboards' card providers",
    "needs_you": "the report's Needs-you providers",
    "tick_steps": "the full tick's steps and the schedule module's timers",
    "commands": "the rk dispatcher",
    "retention": "upkeep's kept folders",
    "routes": "the team web service's routes",
    "write_commands": "the outward table and the write broker",
    "job_kinds": "jobs and slots",
    "sources": "the test results interface's sources (rkmon_lib/test_results.py)",
}
PLUGIN_MODULE = "plugin"


class Command(NamedTuple):
    help: str
    add_arguments: Callable
    run: Callable


class JobKind(NamedTuple):
    pr_code: bool


class Source(NamedTuple):
    results: Callable


TYPES = {"commands": Command, "job_kinds": JobKind, "sources": Source}


_REGISTRY: dict[str, dict] = {point: {} for point in POINTS}
_LOADED: list[str] = []
_STARTED = [False]


def _point(point: str) -> dict:
    if point not in POINTS:
        raise ValueError(
            f"{point!r} is no extension point (one of {', '.join(POINTS)})"
        )
    return _REGISTRY[point]


def add(point: str, name: str, entry) -> None:
    """Register ENTRY as NAME at POINT: see the module's docstring."""
    at = _point(point)
    kind = TYPES.get(point)
    if kind is None:
        raise ValueError(
            f"the extension point {point} has no reader yet; nothing can be added to it"
        )
    if not isinstance(entry, kind):
        raise ValueError(
            f"an entry of the extension point {point} is a {kind.__name__}, not {type(entry).__name__}"
        )
    if name in at:
        raise ValueError(f"the extension point {point} already has {name!r}")
    at[name] = entry


def remove(point: str, name: str) -> None:
    """Drop NAME from POINT, if it is there."""
    _point(point).pop(name, None)


def load() -> tuple:
    """Load every plug-in once: see the module's docstring."""
    if not _STARTED[0]:
        _STARTED[0] = True
        here = pathlib.Path(__file__).resolve().parent
        for module in sorted(here.glob(f"*/{PLUGIN_MODULE}.py")):
            package = module.parent.name
            before = {point: dict(at) for point, at in _REGISTRY.items()}
            try:
                importlib.import_module(
                    f"{__package__}.{package}.{PLUGIN_MODULE}"
                ).register()
            except Exception as exc:  # one plug-in's failure leaves rk running
                for point, at in before.items():
                    _REGISTRY[point].clear()
                    _REGISTRY[point].update(at)
                why = f"{type(exc).__name__}: {exc}".splitlines()[0]
                print(
                    f"rk: the plug-in rkmon_lib/{package} did not load ({why}); rk runs without it",
                    file=sys.stderr,
                )
                continue
            _LOADED.append(package)
    return tuple(_LOADED)


def entries(point: str) -> dict:
    """POINT's entries, after `load`: see the module's docstring."""
    at = _point(point)
    load()
    return dict(at)


def help_text() -> str:
    """Each registered command's help section: see the module's docstring."""
    commands = entries("commands")
    return "".join(f"\n{commands[name].help.rstrip()}\n" for name in sorted(commands))
