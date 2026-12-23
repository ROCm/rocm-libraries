#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What would the staging branch's CI reject? A forecast before a push.

A pull request that changes rocKE runs the ``rocke-*`` pre-commit hooks, and
the standard tier of the installed CTest entries in four shards on Linux gfx942
and on Windows gfx110X, among them ``rocke_entry_time_check``
(``check_entry_times.py check``). Most red runs on the staging branch are that
check's bookkeeping: a shard over its budget, or an entry that selects more
tests than its recorded time covers. This tool runs, against a provider install
of the branch, what can be run here, and says for each failure whether this
branch introduced it or the base already has it, and what to run to fix it.

What it runs:

- the ``rocke-*`` hooks of ``.pre-commit-config.yaml`` on the change against
  the base: through ``pre-commit run <hook> --from-ref BASE --to-ref HEAD`` (as
  CI runs them) when the work tree is clean, ``--files <changed files>`` when it
  is not, and the hooks' own commands when pre-commit is not installed. The
  report says which (``--no-hooks`` skips them);
- the installed ``rocke_entry_time_check`` entry's command, as CTest registers
  it, judging the source tree's ``tools/entry_times.json`` (so a fix shows
  without a re-install), its ``FAIL`` lines parsed into typed findings
  (:func:`parse_check_output`). The check must run in the install's own
  environment, which is why it is run, not imported;
- with ``--run-standard``, the installed standard-tier entries on this machine.

Base and head. The base is the merge base of ``HEAD`` with ``--base REF``;
without it, with the base branch of the branch's open pull request (``gh pr
view``, on the branch's remote), else with its upstream branch unless that is
the branch's own copy on its remote (after ``git push -u``: comparing the
branch with itself would find nothing); else the forecast asks for ``--base``
(exit status 2). The report and ``--json`` say which base and how it was
chosen. Each finding is *introduced* by this branch or *already on the base*:

- with ``--base-install DIR``, a provider install of the base, exactly: the
  check runs there too, with that install's own times, and a finding is on the
  base when the base has it at least as badly (a shard as slow, an entry
  selecting as many tests);
- without it, approximately, and the report says so: the check runs a second
  time on the branch's install with the base's ``entry_times.json``, which
  settles the shard projections; an entry's own finding (it grew, it has no
  time, its timeout) counts as introduced when the change touches the entry:
  a changed line of a CMake or category YAML file names it (its
  registration), or the change edits a file its selected test files import, per
  ``rocke.tests.entry_selection`` and ``rocke.tests.import_closure``. A test
  count that grows through a data file the tests read, or a module loaded by a
  computed name, is not seen; give ``--base-install`` to judge it exactly;
- a branch with no change against its base has only base findings.

An install must be of the tree it judges: one whose staged Python files (the
rocke package, the tests, the tools) differ from the work tree, lack a test
file the change adds or hold one it deletes, is refused (exit status 2), as
its test counts are another tree's; so is a ``--base-install`` that does not
match the base commit the same way.

Hook failures count as introduced: the hooks run on the change only.

The exit status is 1 when a finding is introduced (with ``--strict``, when there
is any finding), else 0; 2 when the forecast cannot run.

Fixes. Each finding prints the commands that fix it. ``--fix`` applies one kind
to the introduced findings (``--include-base`` adds the base's, the fix list
after a staging merge; ``--entry`` narrows it to named entries), then runs the
check again and reports what is left:

- ``--fix scale``: an entry that outgrew its recorded count gets its recorded
  seconds scaled by the count growth and its count set to what it selects,
  under a ``sources`` text that says it is an estimate, not a measurement.
  Written with ``check_entry_times.py``'s own code, so the file keeps its
  format. A CI log replaces the estimate (``record-ci``);
- ``--fix local-run``: runs the named entries (by default the grown and
  untimed ones) from the install with ``ctest -V`` into a log file, and
  records them with ``check_entry_times.py record --column <this system>
  --entry ...`` under a source that says it is a local run on this machine.

Every report also says what it cannot forecast: device results on the CI
targets this machine lacks, behaviour on Windows (the entries the change
touches that Windows runs), the compiler build CI loads, and time on the CI
runners.

Run from anywhere in the checkout, against an install of the branch::

    python ci_forecast.py --install <prefix> [--base REF] [--base-install DIR]
        [--run-standard] [--fix scale|local-run] [--json FILE]

``--install`` takes the install prefix or its ``bin/hip_kernel_provider``.

Record times from the logs of a CI run of a pull request (the Linux gfx94X and
Windows gfx110X ``Test hipkernelprovider`` shard jobs; downloads are kept in
``--logs-dir`` and a re-run fetches only what is missing)::

    python ci_forecast.py record-ci (--pr N | --run ID...) [--entry NAME...]
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from pickle import PicklingError

ROCKE_DIR = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROCKE_DIR / "tools"
# A source checkout keeps the rocke package beside this tool's tree.
_SOURCE_PACKAGE_ROOT = ROCKE_DIR / "platform" / "python"
if _SOURCE_PACKAGE_ROOT.is_dir() and str(_SOURCE_PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(_SOURCE_PACKAGE_ROOT))

__all__ = [
    "CI_DEVICE_TARGETS",
    "Classified",
    "Finding",
    "RockeLogFilter",
    "classify",
    "entry_names_in_lines",
    "fix_commands",
    "installed_to_source",
    "parse_check_output",
    "registration_lines",
    "render_report",
    "scaled_entry_times",
]

CHECK_ENTRY = "rocke_entry_time_check"
PROVIDER_CTEST_DIR = Path("bin") / "hip_kernel_provider"
HOOK_PREFIX = "rocke-"
INTRODUCED = "introduced"
ON_BASE = "base"
# The device targets the pull-request CI runs the standard tier on.
CI_DEVICE_TARGETS = (("gfx942", "Linux"), ("gfx110X", "Windows"))
# The ctest -V prefix of an entry's output line.
_CTEST_PREFIX = re.compile(r"^\d+: ")
# The FAIL texts of check_entry_times.py, one pattern per kind of finding.
_FAIL_PATTERNS = (
    (
        "grown_entry",
        re.compile(
            r"^(?P<column>\w+): (?P<entry>\S+) selects (?P<collected>\d+) tests, its "
            r"recorded time covers (?P<recorded>\d+);"
        ),
    ),
    (
        "untimed_entry",
        re.compile(r"^(?P<column>\w+): (?P<entry>\S+) has no time in the data"),
    ),
    (
        "entry_over_budget",
        re.compile(
            r"^(?P<column>\w+) (?P<tier>\w+) shard (?P<shard>\d+) of \d+: "
            r"(?P<entry>\S+) alone takes (?P<seconds>[\d.]+) s, over the"
        ),
    ),
    (
        "shard_over_limit",
        re.compile(
            r"^(?P<column>\w+) (?P<tier>\w+) shard (?P<shard>\d+) of \d+ takes "
            r"(?P<seconds>[\d.]+) s, over the"
        ),
    ),
    (
        "timeout_over_cap",
        re.compile(r"^(?P<tier>\w+): (?P<entry>\S+) has CTest TIMEOUT"),
    ),
    (
        "item_over_budget",
        re.compile(
            r"^(?P<column>\w+) (?P<tier>\w+): (?P<entry>rocke_\S+) (takes|test)"
        ),
    ),
    ("gpu_entry_in_tier", re.compile(r"^(?P<tier>\w+): (?P<entry>\S+) uses the GPU")),
    (
        "ceiling_holds_nothing",
        re.compile(r"^(?P<column>\w+) (?P<tier>\w+): ceiling "),
    ),
)
_PROJECTION = re.compile(r"^\w+ \w+ \(\d+ shard\(s\)\)")
_NOTE = re.compile(r"^(not projected per shard|growth not judged)")


@dataclasses.dataclass(frozen=True)
class Finding:
    """One thing CI would reject. ``key`` identifies it across base and head;
    ``text`` is the line the check, hook or run printed."""

    kind: str
    key: str
    text: str
    column: str | None = None
    tier: str | None = None
    entry: str | None = None
    shard: int | None = None
    seconds: float | None = None
    collected: int | None = None
    recorded: int | None = None


@dataclasses.dataclass(frozen=True)
class Classified:
    """A :class:`Finding` and whether this branch introduced it (``origin``),
    with how that was decided (``basis``)."""

    finding: Finding
    origin: str
    basis: str


@dataclasses.dataclass(frozen=True)
class CheckOutput:
    """What one run of ``check_entry_times.py check`` printed: its findings,
    the per-tier projection lines and its notes."""

    findings: tuple[Finding, ...]
    projections: tuple[str, ...]
    notes: tuple[str, ...]


def _finding_from_fail(text: str) -> Finding:
    for kind, pattern in _FAIL_PATTERNS:
        match = pattern.match(text)
        if match is None:
            continue
        fields = match.groupdict()
        entry = fields.get("entry")
        shard = int(fields["shard"]) if fields.get("shard") else None
        key = ":".join(
            str(part)
            for part in (kind, fields.get("column"), fields.get("tier"), shard, entry)
            if part is not None
        )
        return Finding(
            kind=kind,
            key=key,
            text=text,
            column=fields.get("column"),
            tier=fields.get("tier"),
            entry=entry,
            shard=shard,
            seconds=float(fields["seconds"]) if fields.get("seconds") else None,
            collected=int(fields["collected"]) if fields.get("collected") else None,
            recorded=int(fields["recorded"]) if fields.get("recorded") else None,
        )
    return Finding(kind="other", key=f"other:{text}", text=text)


def parse_check_output(text: str) -> CheckOutput:
    """The findings, projections and notes in the output of
    ``check_entry_times.py check``, bare or as ``ctest -V`` prints it."""
    findings, projections, notes = [], [], []
    for raw in text.splitlines():
        line = _CTEST_PREFIX.sub("", raw.rstrip())
        if line.startswith("FAIL "):
            findings.append(_finding_from_fail(line[len("FAIL ") :]))
        elif _PROJECTION.match(line):
            projections.append(line)
        elif _NOTE.match(line):
            notes.append(line)
    return CheckOutput(tuple(findings), tuple(projections), tuple(notes))


def _base_has_it(finding: Finding, base: Mapping[str, Finding]) -> str | None:
    """Why ``finding`` is already on the base (``base``: its findings by key),
    or ``None`` when the head has it and the base has not, or (a test count)
    has it less. A time over its limit on the base is the base's even when the
    head's is larger; the difference is in the reason."""
    other = base.get(finding.key)
    if other is None:
        return None
    if finding.collected is not None and other.collected is not None:
        if finding.collected > other.collected:
            return None
        return f"the base selects {other.collected} tests too"
    if finding.seconds is not None and other.seconds is not None:
        # Over its limit on the base too: the base's, however much the
        # branch adds (the check prints whole seconds, so a fraction of a
        # second can round to one more).
        delta = finding.seconds - other.seconds
        worse = (
            f"; the head projects {finding.seconds:g} s, {delta:+.1f} s"
            if delta > 0
            else ""
        )
        return f"the base is over its limit too, at {other.seconds:g} s{worse}"
    return "the base has it"


def classify(
    head: Iterable[Finding],
    base: Iterable[Finding] | None,
    mode: str,
    touched: Mapping[str, str] | None = None,
) -> list[Classified]:
    """Each finding of ``head`` as introduced or already on the base.

    ``mode`` says what ``base`` is: ``"same"``, the branch has no change
    against its base (every finding is the base's); ``"base-install"``, the
    findings of the base's own install; ``"approximate"``, the findings of the
    branch's install judged with the base's recorded times, where an entry's
    own finding is introduced when ``touched`` (entry -> why) names the
    entry."""
    if mode not in ("same", "base-install", "approximate"):
        raise ValueError(
            f"classify failed - mode={mode!r}, expected same, base-install or "
            "approximate"
        )
    by_key = {finding.key: finding for finding in base or ()}
    touched = touched or {}
    found = []
    for finding in head:
        if mode == "same":
            found.append(
                Classified(
                    finding, ON_BASE, "the branch has no change against its base"
                )
            )
            continue
        on_base = _base_has_it(finding, by_key)
        if mode == "base-install":
            if on_base:
                found.append(Classified(finding, ON_BASE, f"base install: {on_base}"))
            else:
                found.append(
                    Classified(finding, INTRODUCED, "base install: not on the base")
                )
            continue
        # Approximate: a projection is settled by the base's times; an entry's
        # own finding by whether the change touches the entry.
        if finding.entry is not None and finding.kind != "entry_over_budget":
            why = touched.get(finding.entry)
            if why:
                found.append(Classified(finding, INTRODUCED, f"approximate: {why}"))
            elif finding.kind == "grown_entry" or on_base:
                found.append(
                    Classified(
                        finding,
                        ON_BASE,
                        "approximate: the change touches neither its registration "
                        "nor a file its tests import",
                    )
                )
            else:
                found.append(
                    Classified(
                        finding,
                        INTRODUCED,
                        "approximate: not there with the base's recorded times",
                    )
                )
        elif on_base:
            found.append(
                Classified(
                    finding, ON_BASE, f"approximate, with the base's times: {on_base}"
                )
            )
        else:
            found.append(
                Classified(
                    finding,
                    INTRODUCED,
                    "approximate: not there, or less, with the base's recorded times",
                )
            )
    return found


# --- what the change touches -------------------------------------------------


def _git(repo: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def entry_names_in_lines(names: Iterable[str], lines: Iterable[str]) -> dict[str, str]:
    """The entry ``names`` that the changed diff ``lines`` mention, each with
    the first such line: a change to the entry's registration."""
    lines = list(lines)
    found = {}
    for name in names:
        pattern = re.compile(rf"(?<![\w]){re.escape(name)}(?![\w])")
        for line in lines:
            if pattern.search(line):
                found[name] = f"the diff changes its registration ({line.strip()[:80]})"
                break
    return found


def installed_to_source(installed: str, rocke_dir: Path) -> Path | None:
    """The source file of an installed test file, given as a path relative to
    the install's CTest directory (``tests/library/tests/x.py``), or ``None``.
    The install puts library tests under ``tests/library`` and platform tests
    under ``tests``; a test staged from elsewhere is not found."""
    parts = Path(installed).parts
    if parts[:1] == ("tests",):
        parts = parts[1:]
    rest = Path(*parts) if parts else None
    if rest is None:
        return None
    for candidate in (rocke_dir / rest, rocke_dir / "platform" / "tests" / rest):
        if candidate.is_file():
            return candidate.resolve()
    return None


def _closure_files(script: str) -> frozenset[str]:
    """Every file ``script`` (a source test file or conftest) can import, as
    resolved paths. Runs in a worker process."""
    from rocke.tests.import_closure import script_import_closure

    roots = [_SOURCE_PACKAGE_ROOT, ROCKE_DIR / "library"]
    try:
        files = script_import_closure(Path(script), roots).files
    except (SyntaxError, ImportError, OSError):
        files = frozenset({Path(script).resolve()})
    return frozenset(str(path) for path in files)


def _selected_source_files(entry: Mapping, rocke_dir: Path) -> set[Path]:
    """The source test files (and the conftest.py files above them) an
    installed pytest entry selects, by ``rocke.tests.entry_selection``."""
    from rocke.tests.entry_selection import (
        SourceLayout,
        arguments_after_interpreter,
        runs_pytest,
        selected_test_files,
    )

    command = list(entry.get("command", ()))
    if not command or not runs_pytest(command):
        return set()
    properties = {p["name"]: p["value"] for p in entry.get("properties", [])}
    directory = properties.get("WORKING_DIRECTORY")
    if not directory:
        return set()
    installed = selected_test_files(
        arguments_after_interpreter(command), SourceLayout(), f"{directory}/"
    )
    sources = set()
    for path in installed:
        try:
            relative = path.relative_to(Path(directory).resolve()).as_posix()
        except ValueError:
            continue
        source = installed_to_source(relative, rocke_dir)
        if source is None:
            continue
        sources.add(source)
        for parent in source.parents:
            if parent == rocke_dir or rocke_dir not in parent.parents:
                break
            conftest = parent / "conftest.py"
            if conftest.is_file():
                sources.add(conftest.resolve())
    return sources


# The start method of the closure workers; None is the platform's default.
# Windows and macOS spawn their workers, Linux forks them.
_WORKER_CONTEXT = None


def _closures_of(
    scripts: Sequence[str], *, serial_fallback: bool = True
) -> list[frozenset[str]]:
    """:func:`_closure_files` of each script, in worker processes.

    A spawned worker unpickles the function by importing this module by name,
    with the ``sys.path`` its parent had when it started; a module loaded by
    its path (as its test loads it) is not on it. So this file's directory is
    on ``sys.path`` while the pool runs. If the pool still cannot run (the
    module was loaded under another name, or workers cannot start), the
    closures are computed here, one by one."""
    here = str(Path(__file__).resolve().parent)
    added = here not in sys.path
    if added:
        sys.path.insert(0, here)
    try:
        with ProcessPoolExecutor(
            max_workers=min(len(scripts), os.cpu_count() or 1),
            mp_context=_WORKER_CONTEXT,
        ) as pool:
            return list(pool.map(_closure_files, scripts))
    except (BrokenProcessPool, ImportError, AttributeError, PicklingError, OSError):
        if not serial_fallback:
            raise
        return [_closure_files(script) for script in scripts]
    finally:
        if added:
            with contextlib.suppress(ValueError):
                sys.path.remove(here)


def touched_entries(
    listing: Sequence[Mapping],
    names: Iterable[str],
    changed: Iterable[Path],
    diff_lines: Sequence[str],
    rocke_dir: Path = ROCKE_DIR,
) -> dict[str, str]:
    """Which of the entries ``names`` the change touches, each with why: its
    registration (a changed diff line names it), a selected test file, or a
    file one of them imports. ``changed`` are resolved paths."""
    names = sorted(set(names))
    touched = entry_names_in_lines(names, diff_lines)
    changed = {path.resolve() for path in changed}
    by_name = {entry["name"]: entry for entry in listing}
    selected = {
        name: _selected_source_files(by_name[name], rocke_dir)
        for name in names
        if name not in touched and name in by_name
    }
    for name, files in selected.items():
        hit = sorted(files & changed)
        if hit:
            touched[name] = f"the change edits its test file {hit[0].name}"
            continue
        # A test file moved into the entry's list changes a line naming the
        # file, not the entry (the file itself is unchanged).
        listed = entry_names_in_lines(sorted({path.name for path in files}), diff_lines)
        if listed:
            file_name, why = min(listed.items())
            touched[name] = why.replace(
                "its registration", f"the registration of {file_name}"
            )
    scripts = sorted(
        {
            str(path)
            for name, files in selected.items()
            if name not in touched
            for path in files
        }
    )
    if scripts and changed:
        closures = dict(zip(scripts, _closures_of(scripts)))
        changed_text = {str(path) for path in changed}
        for name, files in selected.items():
            if name in touched:
                continue
            reached = (
                set().union(*(closures[str(path)] for path in files))
                if files
                else set()
            )
            hit = sorted(reached & changed_text)
            if hit:
                touched[name] = (
                    f"the change edits {Path(hit[0]).name}, which its tests import"
                )
    return touched


def new_entries(repo: Path, base: str, names: Iterable[str]) -> dict[str, str]:
    """The entry ``names`` the rocKE tree at ``base`` never spells, each with
    why: entries the change adds, also when it adds them under a computed name
    no registration line spells (a new platform pytest group). An entry whose
    name the base builds the same way counts as new too, which errs towards
    introduced."""
    names = sorted(set(names))
    if not names:
        return {}
    rocke = ROCKE_DIR.relative_to(repo).as_posix()
    patterns = [argument for name in names for argument in ("-e", name)]
    result = subprocess.run(
        ["git", "-C", str(repo), "grep", "-h", "-o", "-w", "-F", *patterns, base]
        + ["--", rocke],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode not in (0, 1):  # 1: no match
        raise RuntimeError(
            f"ci_forecast failed - git grep at {base} returncode={result.returncode}: "
            f"{result.stderr.strip()}"
        )
    spelled = set(result.stdout.split())
    return {
        name: f"a new entry: the base {base[:11]} never names it"
        for name in names
        if name not in spelled
    }


# --- running the check, the hooks and the entries ----------------------------


def _installed_sources(relative: str) -> list[str]:
    """The source paths (relative to ``rocke/``) an installed file (relative
    to the install's CTest directory) may be a copy of."""
    parts = Path(relative).parts
    if parts[:1] == ("rocke",):
        return [Path("platform", "python", *parts).as_posix()]
    if parts[:1] == ("tests",) and len(parts) > 1:
        rest = Path(*parts[1:])
        return [rest.as_posix(), (Path("platform", "tests") / rest).as_posix()]
    return []


def _installed_path(source: str) -> str | None:
    """Where the install stages a source path relative to ``rocke/``, as a
    path relative to its CTest directory, or None when it does not."""
    if source.startswith("library/"):
        return f"tests/{source}"
    if source.startswith("platform/tests/"):
        return f"tests/{source[len('platform/tests/') :]}"
    if source.startswith("tools/"):
        return f"tests/{source}"
    if source.startswith("platform/python/rocke/"):
        return source[len("platform/python/") :]
    return None


def stale_install(
    ctest_dir: Path,
    read,
    added: Iterable[str] = (),
    what: str = "the source tree",
    removed: Iterable[str] = (),
) -> list[str]:
    """Why the install in ``ctest_dir`` was not built from ``what``: each
    installed Python file of the rocke package or the tests whose source
    (``read``: path relative to ``rocke/`` -> bytes, or None when absent)
    holds other bytes, each ``added`` test file (relative to ``rocke/``) the
    install lacks, and each ``removed`` Python file (a file ``what`` does not
    have) the install holds. Empty when it matches. A staged file with no
    source (generated, or copied from elsewhere) is not judged otherwise."""
    found = []
    for source in removed:
        installed = _installed_path(source)
        if source.endswith(".py") and installed and (ctest_dir / installed).is_file():
            found.append(f"{installed} is in the install, not in {what}")
    for directory in ("rocke", "tests"):
        for path in sorted((ctest_dir / directory).rglob("*.py")):
            relative = path.relative_to(ctest_dir).as_posix()
            sources = [s for s in map(read, _installed_sources(relative)) if s]
            if sources and path.read_bytes() not in sources:
                found.append(f"{relative} differs from {what}")
    for source in added:
        name = Path(source).name
        installed = _installed_path(source)
        if not (name.startswith("test_") and name.endswith(".py")) or not installed:
            continue
        if source.startswith(("platform/python/", "tools/")):
            continue
        if not (ctest_dir / installed).is_file():
            found.append(f"{source} of {what} is not in the install")
    return found


def _require_current(install: Path, ctest_dir: Path, stale: Sequence[str]) -> None:
    if stale:
        shown = "\n  ".join(stale[:10])
        more = f"\n  ... and {len(stale) - 10} more" if len(stale) > 10 else ""
        raise RuntimeError(
            f"ci_forecast failed - install={install} ({ctest_dir}) was not built "
            f"from the tree it is to judge:\n  {shown}{more}\nexpected an install "
            "of it; build and install it again"
        )


def _git_reader(repo: Path, commit: str, rocke_prefix: str):
    """``read`` for :func:`stale_install`: a file of ``rocke/`` at ``commit``."""
    process = subprocess.Popen(
        ["git", "-C", str(repo), "cat-file", "--batch"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    def read(relative: str) -> bytes | None:
        process.stdin.write(f"{commit}:{rocke_prefix}{relative}\n".encode())
        process.stdin.flush()
        header = process.stdout.readline().split()
        if len(header) != 3:  # "<object> missing"
            return None
        data = process.stdout.read(int(header[2]) + 1)[:-1]
        return data if header[1] == b"blob" else None

    return read, process


def _ctest_dir(install: Path) -> Path:
    """The provider's CTest directory of ``install`` (its prefix, or the
    directory itself)."""
    for candidate in (install / PROVIDER_CTEST_DIR, install):
        if (candidate / "CTestTestfile.cmake").is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"ci_forecast failed - install={install}, expected a provider install "
        f"prefix or its {PROVIDER_CTEST_DIR.as_posix()} with a CTestTestfile.cmake"
    )


def _environment(scratch: Path) -> dict[str, str]:
    from rocke.tests.ctest_listing import python_on_path_environment

    environment = python_on_path_environment(scratch)
    for name in ("GTEST_SHARD_INDEX", "GTEST_TOTAL_SHARDS"):
        environment.pop(name, None)
    return environment


def _listing(ctest_dir: Path, environment: Mapping[str, str]) -> list[dict]:
    from rocke.tests.ctest_listing import list_ctest_entries

    return list_ctest_entries(ctest_dir, env=environment)


def run_check(
    listing: Sequence[Mapping],
    entry_times: Path | None,
    environment: Mapping[str, str],
) -> CheckOutput:
    """Run the installed check entry's command, as CTest registers it in
    ``listing``, judging ``entry_times`` (``None``: the install's own copy)."""
    [entry] = [entry for entry in listing if entry["name"] == CHECK_ENTRY] or [None]
    if entry is None:
        raise RuntimeError(
            f"ci_forecast failed - the install registers no {CHECK_ENTRY}, expected "
            "a provider install with rocKE's tests"
        )
    properties = {p["name"]: p["value"] for p in entry.get("properties", [])}
    command = list(entry["command"])
    if entry_times is not None:
        command[2:2] = ["--entry-times", str(entry_times)]
    run_environment = dict(environment)
    for assignment in properties.get("ENVIRONMENT", ()):
        name, _, value = assignment.partition("=")
        run_environment[name] = value
    result = subprocess.run(
        command,
        cwd=properties.get("WORKING_DIRECTORY"),
        env=run_environment,
        capture_output=True,
        text=True,
        check=False,
    )
    output = parse_check_output(result.stdout)
    if result.returncode not in (0, 1) or (
        result.returncode == 1 and not output.findings
    ):
        tail = "\n".join((result.stdout + result.stderr).strip().splitlines()[-20:])
        raise RuntimeError(
            f"ci_forecast failed - {CHECK_ENTRY} returncode={result.returncode}, "
            f"expected 0, or 1 with FAIL lines; its last lines:\n{tail}"
        )
    return output


@dataclasses.dataclass(frozen=True)
class HookRun:
    """How the hooks ran (``how``) and each failure as a finding."""

    how: str
    ran: tuple[str, ...]
    failures: tuple[Finding, ...]


def _rocke_hooks(repo: Path):
    from precommit_hooks import load_local_hooks

    return [
        hook
        for hook in load_local_hooks(repo / ".pre-commit-config.yaml")
        if hook.hook_id.startswith(HOOK_PREFIX)
    ]


def run_hooks(repo: Path, base: str, changed: Sequence[str], clean: bool) -> HookRun:
    """Run each ``rocke-*`` hook that takes a changed path (repo-relative)."""
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    hooks = [hook for hook in _rocke_hooks(repo) if any(hook.takes(p) for p in changed)]
    if not hooks:
        return HookRun("no rocke-* hook takes a changed file", (), ())
    existing = [path for path in changed if (repo / path).exists()]
    pre_commit = shutil.which("pre-commit")
    if pre_commit and clean:
        how = f"pre-commit run <hook> --from-ref {base[:11]} --to-ref HEAD"
    elif pre_commit:
        how = (
            "pre-commit run <hook> --files <changed files> (the work tree has changes)"
        )
    else:
        how = "the hooks' own commands (pre-commit is not installed)"
    failures = []
    for hook in hooks:
        if pre_commit and clean:
            command = [
                pre_commit,
                "run",
                hook.hook_id,
                "--from-ref",
                base,
                "--to-ref",
                "HEAD",
            ]
        elif pre_commit:
            command = [pre_commit, "run", hook.hook_id, "--files", *existing]
        else:
            entry = shlex.split(hook.entry)
            if entry[:1] == ["python"]:
                entry[0] = sys.executable
            taken = [path for path in existing if hook.takes(path)]
            command = [*entry, *hook.args, *(taken if hook.pass_filenames else ())]
        result = subprocess.run(
            command, cwd=repo, capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            tail = (result.stdout + result.stderr).strip().splitlines()[-8:]
            failures.append(
                Finding(
                    kind="hook_failed",
                    key=f"hook_failed:{hook.hook_id}",
                    text=f"{hook.hook_id} fails: " + " | ".join(tail),
                    entry=None,
                )
            )
    return HookRun(how, tuple(hook.hook_id for hook in hooks), tuple(failures))


# ctest lists a failed entry as "<number> - <name> (<status>)", its labels after.
_CTEST_FAILED = re.compile(r"^\s*\d+ - (\S+) \(([^)]+)\)")


def failed_ctest_entries(output: str) -> dict[str, str]:
    """The entries ``ctest`` lists under "The following tests FAILED", each
    with its status."""
    failed, listing = {}, False
    for line in output.splitlines():
        if line.startswith("The following tests FAILED"):
            listing = True
        elif listing:
            match = _CTEST_FAILED.match(line)
            if match:
                failed[match.group(1)] = match.group(2)
            elif line.strip():
                listing = False
    return failed


def run_ctest(
    ctest_dir: Path,
    arguments: Sequence[str],
    log: Path,
    environment: Mapping[str, str],
) -> tuple[int, str]:
    """Run ``ctest`` in ``ctest_dir`` with ``arguments`` into ``log``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as stream:
        status = subprocess.run(
            ["ctest", *arguments],
            cwd=ctest_dir,
            env=dict(environment),
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode
    return status, log.read_text(encoding="utf-8", errors="replace")


def _standard_failures(
    ctest_dir: Path, log: Path, jobs: int, environment
) -> list[Finding]:
    _, output = run_ctest(
        ctest_dir,
        ["-L", "^standard$", "-LE", "ex_gpu", "-R", "^rocke_", "-j", str(jobs)],
        log,
        environment,
    )
    return [
        Finding(
            kind="standard_entry_failed",
            key=f"standard_entry_failed:{name}",
            text=f"{name} {status} on this machine (log: {log})",
            entry=name,
        )
        for name, status in sorted(failed_ctest_entries(output).items())
    ]


# --- fixes -------------------------------------------------------------------


def _load_checker():
    from rocke.tests.source_modules import load_entry_time_check

    checker = load_entry_time_check(TOOLS_DIR)
    if checker is None:
        raise RuntimeError(
            f"ci_forecast failed - {TOOLS_DIR / 'check_entry_times.py'} is absent, "
            "expected the source checkout's check"
        )
    return checker


def scale_source(column: str, head: str, today: datetime.date) -> str:
    """The ``sources`` text of times ``--fix scale`` estimated."""
    system = column.capitalize()
    return (
        f"{system}: the recorded seconds of each entry scaled by its test-count "
        f"growth to the tests it selects at {head}, {today.isoformat()} (an "
        "estimate, not a measurement; replace it from the first CI run of these "
        "tests)"
    )


def scaled_entry_times(
    entry_times: Mapping,
    column: str,
    growth: Mapping[str, tuple[int, int]],
    source: str,
    recorded_sources,
) -> dict:
    """``entry_times`` with each entry of ``growth`` (entry -> (recorded count,
    collected count)) in ``column`` scaled: its seconds times collected over
    recorded, rounded to 0.01 s, its count the collected one, its time under
    ``source`` (by the check's ``recorded_sources``), and no longer in
    ``tests_measured``, as its new tests were not measured. Other columns and
    entries are left as they are."""
    updated = json.loads(json.dumps(entry_times))
    data = updated[column]
    seconds = data["seconds"]
    counts = data.setdefault("test_counts", {})
    for name, (recorded, collected) in growth.items():
        if name not in seconds or recorded <= 0 or collected <= recorded:
            raise ValueError(
                f"scaled_entry_times failed - {column}: {name} recorded={recorded}, "
                f"collected={collected}, seconds={seconds.get(name)}, expected a "
                "timed entry that selects more tests than its count"
            )
        seconds[name] = round(seconds[name] * collected / recorded, 2)
        counts[name] = collected
    data["sources"] = recorded_sources(data.get("sources", {}), source, growth)
    data["test_counts"] = dict(sorted(counts.items()))
    if "tests_measured" in data:
        data["tests_measured"] = [n for n in data["tests_measured"] if n not in growth]
    return updated


def fix_scale(findings: Sequence[Finding], entry_times: Path, head: str) -> list[str]:
    """Apply ``--fix scale`` to the grown entries among ``findings``."""
    checker = _load_checker()
    grown = [f for f in findings if f.kind == "grown_entry"]
    if not grown:
        return ["scale: no entry outgrew its recorded count"]
    data = checker.load_entry_times(entry_times)
    by_column: dict[str, dict[str, tuple[int, int]]] = {}
    for finding in grown:
        by_column.setdefault(finding.column, {})[finding.entry] = (
            finding.recorded,
            finding.collected,
        )
    applied = []
    for column, growth in by_column.items():
        before = dict(data[column]["seconds"])
        data = scaled_entry_times(
            data,
            column,
            growth,
            scale_source(column, head, datetime.date.today()),
            checker.recorded_sources,
        )
        applied += [
            f"scale: {column} {name} {before[name]:.2f} s -> "
            f"{data[column]['seconds'][name]:.2f} s, {old} -> {new} tests"
            for name, (old, new) in sorted(growth.items())
        ]
    checker._write_entry_times(data, entry_times)
    return applied


def local_source(column: str, arches: Sequence[str], head: str, today) -> str:
    """The ``sources`` text of times ``--fix local-run`` measured here."""
    host = "/".join(arches) or "no-GPU"
    return (
        f"{column.capitalize()} local run on a {host} host, not a CI runner, at "
        f"{head}, {today.isoformat()}: ctest -V of the installed entries, whole and "
        "unsharded (replace it from the first CI run of these tests)"
    )


def fix_local_run(
    names: Sequence[str],
    ctest_dir: Path,
    entry_times: Path,
    column: str,
    source: str,
    log_dir: Path,
    environment,
    accept_drops: bool = False,
) -> list[str]:
    """Apply ``--fix local-run``: run ``names`` with ``ctest -V`` into one log
    and record them from it (``accept_drops``: with ``--accept-drops``)."""
    if not names:
        return ["local-run: no entry to run"]
    log = log_dir / "local-run.log"
    pattern = "^(" + "|".join(re.escape(name) for name in names) + ")$"
    jobs = str(min(len(names), os.cpu_count() or 1))
    _, output = run_ctest(
        ctest_dir, ["-V", "-R", pattern, "-j", jobs], log, environment
    )
    failed = failed_ctest_entries(output)
    passed = [name for name in names if name not in failed]
    applied = [
        f"local-run: {name} {failed[name]} (not recorded)" for name in sorted(failed)
    ]
    if not passed:
        return applied + [f"local-run: nothing passed to record (log: {log})"]
    command = [
        sys.executable,
        str(TOOLS_DIR / "check_entry_times.py"),
        "--entry-times",
        str(entry_times),
        "record",
        "--column",
        column,
        "--source",
        source,
        *(argument for name in passed for argument in ("--entry", name)),
        *(["--accept-drops"] if accept_drops else []),
        str(log),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    # The record's summary line, or the last line of its refusal.
    lines = (result.stdout + result.stderr).strip().splitlines() or ["no output"]
    applied.append(f"local-run: {lines[-1]} (log: {log})")
    return applied


# --- the report ----------------------------------------------------------------


def _relative(path: Path, repo: Path) -> str:
    try:
        return path.resolve().relative_to(repo).as_posix()
    except ValueError:
        return str(path)


def fix_commands(finding: Finding, tool: str, install: str) -> list[str]:
    """The commands that fix ``finding``; ``tool`` is how to call this script
    and ``install`` the install argument it was given."""
    forecast = f"python {tool} --install {install}"
    entry = finding.entry
    if finding.kind == "grown_entry":
        return [
            f"estimate now:  {forecast} --fix scale --entry {entry}",
            f"or time here:  {forecast} --fix local-run --entry {entry}",
            f"after CI ran:  python {tool} record-ci --pr <number> --entry {entry}",
        ]
    if finding.kind == "untimed_entry":
        return [
            f"time here:     {forecast} --fix local-run --entry {entry}",
            f"after CI ran:  python {tool} record-ci --pr <number> --entry {entry}",
        ]
    if finding.kind in ("shard_over_limit", "entry_over_budget"):
        return [
            (
                "make the shard's largest entries cheaper, or move tests to the "
                "comprehensive tier (rocke/TESTING.md, Budgets); no command does it"
            )
        ]
    if finding.kind == "timeout_over_cap":
        return [
            (
                f"give {entry} the limit of its class in "
                "platform/tests/cmake/TestTimeouts.cmake"
            )
        ]
    if finding.kind == "hook_failed":
        hook = finding.key.split(":", 1)[1]
        return [f"pre-commit run {hook} --from-ref <base> --to-ref HEAD"]
    if finding.kind == "standard_entry_failed":
        return [f"ctest -V -R '^{entry}$' in the install's bin/hip_kernel_provider"]
    return []


def fix_list(
    findings: Sequence[Finding], tool: str, install: str, on_base: bool
) -> list[str]:
    """The commands that fix ``findings`` together, one line each: the
    re-record choices for the grown and untimed entries, then each other
    finding's own fix. ``on_base`` adds ``--include-base``, as ``--fix`` takes
    the introduced findings only by default."""
    forecast = f"python {tool} --install {install}"
    scope = " --include-base" if on_base else ""
    grown = sorted({f.entry for f in findings if f.kind == "grown_entry"})
    untimed = sorted({f.entry for f in findings if f.kind == "untimed_entry"})
    timed = grown + untimed
    lines = []
    if grown:
        entries = " ".join(f"--entry {name}" for name in grown)
        lines.append(f"estimate now: {forecast} --fix scale{scope} {entries}")
    if timed:
        entries = " ".join(f"--entry {name}" for name in timed)
        lines.append(f"or time here: {forecast} --fix local-run{scope} {entries}")
        lines.append(f"after CI ran: python {tool} record-ci --pr <number> {entries}")
    for finding in findings:
        if finding.kind not in ("grown_entry", "untimed_entry"):
            lines += fix_commands(finding, tool, install)
    return list(dict.fromkeys(lines))


def _finding_record(item: Classified, tool: str, install: str) -> dict:
    record = {
        k: v for k, v in dataclasses.asdict(item.finding).items() if v is not None
    }
    record["origin"] = item.origin
    record["basis"] = item.basis
    record["fix"] = fix_commands(item.finding, tool, install)
    return record


def render_report(
    classified: Sequence[Classified],
    cannot: Sequence[str],
    header: Sequence[str],
    tool: str,
    install: str,
) -> str:
    """The human report: a header, then introduced findings with their fixes,
    the base's findings, and what the forecast cannot see."""
    lines = list(header)
    for origin, title in (
        (INTRODUCED, "Introduced by this branch"),
        (ON_BASE, "Already on the base"),
    ):
        items = [item for item in classified if item.origin == origin]
        lines += ["", f"== {title}: {len(items)}"]
        for item in items:
            lines.append(f"- [{item.finding.kind}] {item.finding.text}")
            lines.append(f"    why: {item.basis}")
        fixes = fix_list(
            [item.finding for item in items], tool, install, origin == ON_BASE
        )
        if fixes:
            lines.append("  fix list:")
            lines += [f"    {command}" for command in fixes]
    lines += ["", "== Cannot forecast"]
    lines += [f"- {text}" for text in cannot]
    return "\n".join(lines)


def _gpu_arches() -> list[str]:
    tool = shutil.which("rocm_agent_enumerator")
    if tool is None:
        return []
    try:
        listed = subprocess.run(
            [tool], capture_output=True, text=True, check=False, timeout=60
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    return sorted(
        {
            line.strip()
            for line in listed.splitlines()
            if line.strip() not in ("", "gfx000")
        }
    )


def cannot_forecast(
    arches: Sequence[str],
    touched: Mapping[str, str],
    windows: Mapping,
    host_column: str,
) -> list[str]:
    """What the forecast cannot see on this machine. ``touched`` are the
    entries the change touches; ``windows`` the windows column of the times."""
    present = ", ".join(arches) or "no GPU"
    lacking = [
        f"{target} ({system})"
        for target, system in CI_DEVICE_TARGETS
        if target not in arches
    ]
    found = []
    if lacking:
        found.append(
            "device results of the GPU entries on "
            + ", ".join(lacking)
            + f": this machine has {present}, so those entries skip or run on "
            "another target here"
        )
    if host_column != "windows":
        seconds = windows.get("seconds", {})
        counts = windows.get("test_counts", {})
        listed = [
            f"{name} ({seconds[name]:.1f} s"
            + (f", {counts[name]} tests" if name in counts else ", no count")
            + ")"
            for name in sorted(touched)
            if name in seconds
        ]
        untimed = sorted(name for name in touched if name not in seconds)
        text = (
            "Windows (registration, behaviour and the Windows check of the windows "
            "column, which a Linux host cannot judge)"
        )
        if listed:
            text += "; touched entries Windows runs: " + ", ".join(listed)
        if untimed:
            text += "; touched entries without a Windows time: " + ", ".join(untimed)
        found.append(text)
    found.append(
        "the compiler build the CI jobs load (TheRock's): this forecast used this "
        "install's toolchain"
    )
    found.append(
        "time on the CI runners: the check projects the recorded CI times; a "
        "local or scaled time is an estimate"
    )
    return found


# --- the forecast ----------------------------------------------------------------


def _changed_paths(repo: Path, base: str) -> tuple[list[str], bool]:
    """The repo-relative paths the work tree changes against ``base`` (with
    untracked files), and whether the work tree is clean against HEAD."""
    changed = set(_git(repo, "diff", "--name-only", base).split())
    untracked = set(_git(repo, "ls-files", "--others", "--exclude-standard").split())
    clean = not _git(repo, "status", "--porcelain", "--untracked-files=no").strip()
    return sorted(changed | untracked), clean and not untracked


# The files that register CTest entries and their labels: the CMake files and
# the provider's category YAML. A test file that names an entry does not.
_REGISTRATION_FILE = re.compile(r"(\.cmake|CMakeLists\.txt|\.ya?ml)$")


def registration_lines(diff: str) -> list[str]:
    """The added and removed lines of the registration files in ``diff``
    (``git diff`` output)."""
    lines, registering = [], False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            registering = bool(_REGISTRATION_FILE.search(line.split(" b/")[-1]))
        elif registering and line[:1] in "+-" and not line.startswith(("+++", "---")):
            lines.append(line[1:])
    return lines


def _diff_lines(repo: Path, base: str) -> list[str]:
    provider = ROCKE_DIR.parent.relative_to(repo).as_posix()
    return registration_lines(_git(repo, "diff", "-U0", base, "--", provider))


def _git_or_none(repo: Path, *arguments: str) -> str | None:
    try:
        return _git(repo, *arguments).strip() or None
    except subprocess.CalledProcessError:
        return None


def _pull_request_base(repo: Path, gh: Sequence[str]) -> tuple[str, str] | None:
    """``(base branch, pull request number)`` of the open pull request of
    the checked-out branch, as ``gh`` (a command) reports it, or None."""
    try:
        result = subprocess.run(
            [*gh, "pr", "view", "--json", "baseRefName,number,state"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    try:
        viewed = json.loads(result.stdout)
    except ValueError:
        return None
    if viewed.get("state") != "OPEN" or not viewed.get("baseRefName"):
        return None
    return viewed["baseRefName"], str(viewed.get("number", "?"))


def resolve_base(
    repo: Path, explicit: str | None, gh: Sequence[str] | None
) -> tuple[str, str, str]:
    """``(base commit, base ref, how it was chosen)``: ``explicit``
    (``--base``); else the base branch of the branch's open pull request
    (``gh``, a command, or None when there is none) on the branch's remote;
    else its upstream, unless the upstream is the branch's own copy on a
    remote (pushed with ``-u``), which would compare the branch with itself.
    The commit is the merge base of HEAD and the ref. Raises RuntimeError
    when none applies."""
    if explicit:
        ref, how = explicit, "--base"
    else:
        branch = _git_or_none(repo, "symbolic-ref", "--short", "-q", "HEAD")
        remote = (
            _git_or_none(repo, "config", f"branch.{branch}.remote") if branch else None
        )
        merge = (
            _git_or_none(repo, "config", f"branch.{branch}.merge") if branch else None
        )
        ref = how = None
        upstream = "not set"
        found = _pull_request_base(repo, gh) if gh and branch else None
        if found is not None:
            name, number = found
            ref = f"{remote if remote and remote != '.' else 'origin'}/{name}"
            if _git_or_none(repo, "rev-parse", "--verify", "-q", ref) is None:
                raise RuntimeError(
                    f"ci_forecast failed - the base {ref} of pull request #{number} "
                    "is not in this clone, expected it fetched (git fetch) or --base REF"
                )
            how = f"the base branch of pull request #{number} (gh)"
        elif branch and merge:
            own = merge.removeprefix("refs/heads/") == branch and remote != "."
            if own:
                upstream = "the branch's own copy on its remote"
            else:
                ref = _git_or_none(repo, "rev-parse", "--abbrev-ref", "@{upstream}")
                how = "the upstream branch"
                upstream = "not found"
        if ref is None:
            raise RuntimeError(
                "ci_forecast failed - no base to compare with: no open pull request "
                f"found (gh), and the upstream is {upstream}, expected --base REF (the branch the pull request targets, "
                "e.g. --base origin/<target branch>)"
            )
    sha = _git(repo, "merge-base", "HEAD", ref).strip()
    return sha, ref, how


def forecast(arguments: argparse.Namespace) -> int:
    created: list[Path] = []
    try:
        return _forecast(arguments, created)
    except BaseException:
        # Interrupted or failed: the scratch directory this run made goes.
        for path in created:
            shutil.rmtree(path, ignore_errors=True)
        raise


def _forecast(arguments: argparse.Namespace, created: list[Path]) -> int:
    started = time.monotonic()
    repo = Path(_git(ROCKE_DIR, "rev-parse", "--show-toplevel").strip()).resolve()
    tool = _relative(Path(__file__), repo)
    install_text = str(arguments.install)
    ctest_dir = _ctest_dir(arguments.install)
    gh = shutil.which("gh")
    base_sha, base_ref, base_how = resolve_base(
        repo, arguments.base, [gh] if gh else None
    )
    head_sha = _git(repo, "rev-parse", "HEAD").strip()
    changed, clean = _changed_paths(repo, base_sha)
    rocke_prefix = ROCKE_DIR.relative_to(repo).as_posix() + "/"
    rocke_changed = [path for path in changed if path.startswith(rocke_prefix)]
    entry_times = arguments.entry_times.resolve()
    # An install of another tree would be judged as this one's: refuse it.
    added = set(
        _git(repo, "diff", "--name-only", "--diff-filter=A", base_sha).split()
    ) | set(_git(repo, "ls-files", "--others", "--exclude-standard").split())
    added = [p[len(rocke_prefix) :] for p in added if p.startswith(rocke_prefix)]
    removed = [
        p[len(rocke_prefix) :]
        for p in _git(repo, "diff", "--name-only", "--diff-filter=D", base_sha).split()
        if p.startswith(rocke_prefix)
    ]
    _require_current(
        arguments.install,
        ctest_dir,
        stale_install(
            ctest_dir,
            lambda relative: (
                (ROCKE_DIR / relative).read_bytes()
                if (ROCKE_DIR / relative).is_file()
                else None
            ),
            added,
            "the work tree",
            removed,
        ),
    )
    if arguments.base_install is not None:
        read, reader = _git_reader(repo, base_sha, rocke_prefix)
        try:
            base_ctest = _ctest_dir(arguments.base_install)
            _require_current(
                arguments.base_install,
                base_ctest,
                stale_install(
                    base_ctest, read, removed, f"the base {base_sha[:11]}", added
                ),
            )
        finally:
            reader.stdin.close()
            reader.wait()
    scratch = Path(tempfile.mkdtemp(prefix="rocke-ci-forecast-"))
    created.append(scratch)
    environment = _environment(scratch)
    listing = _listing(ctest_dir, environment)
    if arguments.base_install is not None:
        mode = "base-install"
    elif base_sha == head_sha and not rocke_changed:
        mode = "same"
    else:
        mode = "approximate"
    base_listing = None
    base_times = None
    if mode == "base-install":
        base_ctest_dir = _ctest_dir(arguments.base_install)
        base_listing = _listing(base_ctest_dir, environment)
    elif mode == "approximate":
        # The base's own times, wherever --entry-times points for the head.
        relative_times = (TOOLS_DIR / "entry_times.json").relative_to(repo).as_posix()
        base_times = scratch / "base_entry_times.json"
        base_times.write_text(
            _git(repo, "show", f"{base_sha}:{relative_times}"), encoding="utf-8"
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        head_run = pool.submit(run_check, listing, entry_times, environment)
        base_run = None
        if mode == "base-install":
            base_run = pool.submit(run_check, base_listing, None, environment)
        elif mode == "approximate":
            base_run = pool.submit(run_check, listing, base_times, environment)
        head_check = head_run.result()
        base_check = base_run.result() if base_run else None

    head_findings = list(head_check.findings)
    base_findings = list(base_check.findings) if base_check else []
    if arguments.run_standard:
        log = scratch / "standard-head.log"
        failures = _standard_failures(ctest_dir, log, arguments.jobs, environment)
        head_findings += failures
        if mode == "base-install" and failures:
            names = [f.entry for f in failures]
            pattern = "^(" + "|".join(re.escape(n) for n in names) + ")$"
            _, output = run_ctest(
                _ctest_dir(arguments.base_install),
                ["-R", pattern, "-j", str(arguments.jobs)],
                scratch / "standard-base.log",
                environment,
            )
            base_findings += [
                Finding(
                    "standard_entry_failed", f"standard_entry_failed:{n}", n, entry=n
                )
                for n in failed_ctest_entries(output)
            ]

    hooks = None
    if not arguments.no_hooks and changed:
        hooks = run_hooks(repo, base_sha, changed, clean)

    names = {f.entry for f in head_findings if f.entry}
    if mode == "approximate":
        touched = touched_entries(
            listing,
            names,
            [repo / path for path in changed],
            _diff_lines(repo, base_sha),
        )
        # An untimed entry the base does not have is the change's, whether
        # or not a changed line spells its name.
        untimed = {f.entry for f in head_findings if f.kind == "untimed_entry"}
        touched = {**new_entries(repo, base_sha, untimed - set(touched)), **touched}
    else:
        touched = {}
    classified = classify(head_findings, base_findings, mode, touched)
    if hooks is not None:
        classified += [
            Classified(f, INTRODUCED, "hooks run on the change only")
            for f in hooks.failures
        ]

    applied = []
    if arguments.fix:
        wanted = [
            item.finding
            for item in classified
            if (item.origin == INTRODUCED or arguments.include_base)
            and (not arguments.entries or item.finding.entry in arguments.entries)
        ]
        column = _host_column()
        if arguments.fix == "scale":
            applied = fix_scale(wanted, entry_times, head_sha[:11])
        else:
            local_names = sorted(
                set(arguments.entries or ())
                | {
                    f.entry
                    for f in wanted
                    if f.kind in ("grown_entry", "untimed_entry")
                }
            )
            applied = fix_local_run(
                local_names,
                ctest_dir,
                entry_times,
                column,
                local_source(
                    column, _gpu_arches(), head_sha[:11], datetime.date.today()
                ),
                arguments.logs_dir or scratch,
                environment,
                arguments.accept_drops,
            )
        after = run_check(listing, entry_times, environment)
        kept = {f.key for f in after.findings} | {
            f.key for f in head_findings if f.kind not in _CHECK_KINDS
        }
        classified = [item for item in classified if item.finding.key in kept]
        new = [
            f
            for f in after.findings
            if f.key not in {i.finding.key for i in classified}
        ]
        classified += classify(new, base_findings, mode, touched)
        head_check = after

    all_touched = dict(touched)
    if mode == "approximate":
        direct_names = [
            entry["name"] for entry in listing if entry["name"].startswith("rocke_")
        ]
        all_touched.update(
            {
                name: why
                for name, why in entry_names_in_lines(
                    direct_names, _diff_lines(repo, base_sha)
                ).items()
            }
        )
    windows = json.loads(entry_times.read_text(encoding="utf-8")).get("windows", {})
    cannot = cannot_forecast(_gpu_arches(), all_touched, windows, _host_column())

    introduced = [item for item in classified if item.origin == INTRODUCED]
    status = 1 if introduced or (arguments.strict and classified) else 0
    mode_text = {
        "same": "the branch has no change against its base",
        "base-install": f"exact, against the base install {arguments.base_install}",
        "approximate": (
            "approximate: the base's recorded times on this install, and the "
            "entries the change touches (give --base-install to judge exactly)"
        ),
    }[mode]
    header = [
        f"CI forecast for {head_sha[:11]} against base {base_sha[:11]} ({len(changed)} changed files)",
        f"base: {base_ref} at {base_sha[:11]}, chosen by {base_how}",
        f"install: {ctest_dir}",
        f"base comparison: {mode_text}",
        "hooks: "
        + (
            "not run (--no-hooks)"
            if arguments.no_hooks
            else (
                "no changed files"
                if hooks is None
                else f"{hooks.how}; ran {', '.join(hooks.ran) or 'none'}: "
                + (f"{len(hooks.failures)} failed" if hooks.failures else "all passed")
            )
        ),
        "standard tier on this machine: "
        + ("run" if arguments.run_standard else "not run (--run-standard runs it)"),
        *(
            f"projection (head): {line}"
            for line in head_check.projections
            if "not checked" not in line
        ),
        *(
            f"projection (base): {line}"
            for line in (base_check.projections if base_check else ())
            if "not checked" not in line
        ),
        *(f"note: {line}" for line in head_check.notes),
        *(f"applied: {line}" for line in applied),
    ]
    print(render_report(classified, cannot, header, tool, install_text))
    print(f"\nforecast took {time.monotonic() - started:.0f} s; exit status {status}")
    if arguments.json is not None:
        report = {
            "head": head_sha,
            "base": base_sha,
            "base_ref": base_ref,
            "base_chosen_by": base_how,
            "base_comparison": mode,
            "install": str(ctest_dir),
            "hooks": (
                None if hooks is None else {"how": hooks.how, "ran": list(hooks.ran)}
            ),
            "projections": {
                "head": list(head_check.projections),
                "base": list(base_check.projections) if base_check else [],
            },
            "introduced": [_finding_record(i, tool, install_text) for i in introduced],
            "already_on_base": [
                _finding_record(i, tool, install_text)
                for i in classified
                if i.origin == ON_BASE
            ],
            "cannot_forecast": cannot,
            "applied": applied,
            "exit_status": status,
        }
        arguments.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if arguments.logs_dir is None and not arguments.run_standard:
        shutil.rmtree(scratch, ignore_errors=True)
    return status


_CHECK_KINDS = frozenset(kind for kind, _ in _FAIL_PATTERNS) | {"other"}


def _host_column() -> str:
    return "windows" if sys.platform == "win32" else "linux"


# --- record-ci -----------------------------------------------------------------

_SHARD_JOB = re.compile(
    r"^(?P<system>Linux|Windows)::.*Test hipkernelprovider \(shard "
    r"(?P<index>\d+)/(?P<count>\d+)\) \((?P<family>[^)]+)\)"
)
# The families whose logs the columns hold: Linux gfx942, Windows gfx110X.
_COLUMN_FAMILIES = {"linux": "gfx94X", "windows": "gfx110X"}
_CI_WORKFLOW = "TheRock Multi-Arch CI"
_DOWNLOAD_ATTEMPTS = 5
_CHUNK_BYTES = 8 << 20
# A log comes in up to this many ranged segments, fetched in parallel.
_SEGMENTS = 32
_SEGMENT_BYTES = 16 << 20
_CTEST_START = re.compile(r"\bStart +(\d+): (\S+)")
_CTEST_RESULT = re.compile(r"\d+/\d+ Test +#\d+: ")
_CTEST_NUMBER = re.compile(r"(?:^|\s)(\d+): ")


@dataclasses.dataclass(frozen=True)
class ShardJob:
    """One ``Test hipkernelprovider`` shard job of a CI run."""

    run: int
    job: int
    column: str
    index: int
    count: int
    conclusion: str


def shard_jobs(run: int, jobs: Iterable[Mapping]) -> list[ShardJob]:
    """The hipkernelprovider shard jobs among ``gh run view --json jobs``
    jobs whose family a column holds, that ran to an end."""
    found = []
    for job in jobs:
        match = _SHARD_JOB.match(job.get("name", ""))
        if match is None:
            continue
        column = match["system"].lower()
        if not match["family"].startswith(_COLUMN_FAMILIES[column]):
            continue
        if job.get("conclusion") not in ("success", "failure"):
            continue
        found.append(
            ShardJob(
                run,
                int(job["databaseId"]),
                column,
                int(match["index"]),
                int(match["count"]),
                job["conclusion"],
            )
        )
    return found


def _gh(*arguments: str) -> str:
    return subprocess.run(
        ["gh", *arguments], check=True, capture_output=True, text=True
    ).stdout


def _runs_of_pr(pr: int, repo_name: str) -> list[int]:
    head = _gh(
        "pr",
        "view",
        str(pr),
        "--repo",
        repo_name,
        "--json",
        "headRefOid",
        "--jq",
        ".headRefOid",
    ).strip()
    listed = json.loads(
        _gh(
            "run",
            "list",
            "--repo",
            repo_name,
            "--commit",
            head,
            "--workflow",
            _CI_WORKFLOW,
            "--json",
            "databaseId,status",
            "--limit",
            "20",
        )
    )
    return [run["databaseId"] for run in listed if run["status"] == "completed"]


class RockeLogFilter:
    """Keeps, line by line, what ``check_entry_times.py record`` reads of a
    CI job's ``ctest -V`` log: the start and result lines of every entry, and
    the output lines of the ``rocke_*`` entries (by the number ctest prints
    before each line). A shard job's log holds every test of the provider and
    runs to gigabytes; the kept part is a small share of it."""

    def __init__(self, numbers: Iterable[str] = ()) -> None:
        self.numbers = set(numbers)

    def keeps(self, line: str) -> bool:
        started = _CTEST_START.search(line)
        if started is not None:
            if started.group(2).startswith("rocke_"):
                self.numbers.add(started.group(1))
            return True
        if _CTEST_RESULT.search(line):
            return True
        numbered = _CTEST_NUMBER.search(line)
        return numbered is not None and numbered.group(1) in self.numbers


def _log_url(job: int, repo_name: str, token: str) -> str:
    """Where the job's log is: the API answers with a redirect to storage."""

    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *arguments, **keywords):
            return None

    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo_name}/actions/jobs/{job}/logs",
        headers={"Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=60):
            pass
    except urllib.error.HTTPError as error:
        if error.code in (301, 302, 303, 307) and error.headers.get("Location"):
            return error.headers["Location"]
        raise
    raise RuntimeError(
        f"record-ci failed - job={job}, expected a redirect to the job's log"
    )


def _get(url: str, start: int, end: int):
    """A ranged GET of bytes ``start`` to ``end`` (exclusive) of ``url``."""
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
    return urllib.request.urlopen(request, timeout=120)


def _log_size(url: str) -> int:
    with _get(url, 0, 1) as response:
        return int(response.headers["Content-Range"].rpartition("/")[2])


def _fetch_segment(resolve, path: Path, start: int, end: int) -> bool:
    """Bytes ``start`` to ``end`` of the log into ``path``, resuming from what
    ``path`` holds. ``resolve`` gives a fresh log URL (a stored one expires)."""
    for attempt in range(_DOWNLOAD_ATTEMPTS):
        have = path.stat().st_size if path.is_file() else 0
        if have >= end - start:
            return True
        try:
            with _get(resolve(), start + have, end) as response, path.open("ab") as out:
                if response.status != 206:
                    raise OSError(f"status {response.status}, expected 206")
                while chunk := response.read(_CHUNK_BYTES):
                    out.write(chunk)
        except (OSError, urllib.error.URLError, RuntimeError) as error:
            print(
                f"{path.name}: attempt {attempt + 1} stopped at byte {start + have} "
                f"({error}); resuming",
                file=sys.stderr,
            )
            time.sleep(5 * (attempt + 1))
    return path.is_file() and path.stat().st_size >= end - start


class LogAbsent(Exception):
    """A job's log does not exist (HTTP 404): the job left none, for example
    a runner that died. Fetching again cannot help."""


def _download(job: ShardJob, repo_name: str, logs_dir: Path, token: str) -> Path | None:
    """The kept part (:class:`RockeLogFilter`) of the job's log in
    ``logs_dir``. A shard job's log runs to gigabytes and one stream of it is
    slow, so the log comes in ranged segments, in parallel, each resumed from
    what an earlier run left; the segments are filtered once all are in and
    then removed. A log already kept is not fetched again. Raises
    :class:`LogAbsent` when the job has no log."""
    log = logs_dir / f"run-{job.run}-job-{job.job}.log"
    if log.is_file():
        return log
    parts = logs_dir / f"run-{job.run}-job-{job.job}.parts"
    parts.mkdir(exist_ok=True)

    def resolve() -> str:
        return _log_url(job.job, repo_name, token)

    try:
        total = _log_size(resolve())
    except urllib.error.HTTPError as error:
        if error.code != 404:
            print(f"job {job.job}: log size unknown ({error})", file=sys.stderr)
            return None
        shutil.rmtree(parts, ignore_errors=True)
        raise LogAbsent(f"job {job.job} has no log ({error})") from error
    except (OSError, urllib.error.URLError, RuntimeError) as error:
        print(f"job {job.job}: log size unknown ({error})", file=sys.stderr)
        return None
    size = max(_SEGMENT_BYTES, -(-total // _SEGMENTS))
    segments = [
        (parts / f"{start:012d}", start, min(start + size, total))
        for start in range(0, total, size)
    ]
    with ThreadPoolExecutor(max_workers=_SEGMENTS) as pool:
        done = list(pool.map(lambda s: _fetch_segment(resolve, *s), segments))
    if not all(done):
        return None
    kept = RockeLogFilter()
    partial = log.with_suffix(".part")
    with partial.open("wb") as out:
        rest = b""
        for path, _, _ in segments:
            with path.open("rb") as stream:
                while chunk := stream.read(_CHUNK_BYTES):
                    lines = (rest + chunk).split(b"\n")
                    rest = lines.pop()
                    out.writelines(
                        line + b"\n"
                        for line in lines
                        if kept.keeps(line.decode("utf-8", errors="replace"))
                    )
        if rest and kept.keeps(rest.decode("utf-8", errors="replace")):
            out.write(rest + b"\n")
    partial.replace(log)
    shutil.rmtree(parts, ignore_errors=True)
    return log


def record_ci(arguments: argparse.Namespace) -> int:
    runs = list(arguments.runs or ())
    if arguments.pr is not None:
        runs += _runs_of_pr(arguments.pr, arguments.repo)
    if not runs:
        print("record-ci: no completed CI run found", file=sys.stderr)
        return 2
    logs_dir = arguments.logs_dir or Path(tempfile.gettempdir()) / "rocke-ci-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    token = _gh("auth", "token").strip()
    jobs: list[ShardJob] = []
    heads = {}
    for run in runs:
        viewed = json.loads(
            _gh(
                "run",
                "view",
                str(run),
                "--repo",
                arguments.repo,
                "--json",
                "jobs,headSha,createdAt",
            )
        )
        heads[run] = (viewed["headSha"][:11], viewed["createdAt"][:10])
        jobs += shard_jobs(run, viewed["jobs"])
    columns = (
        [arguments.column] if arguments.column else sorted({job.column for job in jobs})
    )
    status = 0
    for column in columns:
        chosen = [job for job in jobs if job.column == column]
        if not chosen:
            print(f"record-ci: no {column} shard job in runs {runs}")
            continue

        def fetch(job: ShardJob) -> Path | LogAbsent | None:
            try:
                return _download(job, arguments.repo, logs_dir, token)
            except LogAbsent as error:
                return error

        with ThreadPoolExecutor(max_workers=4) as pool:
            logs = list(pool.map(fetch, chosen))
        got = [(job, log) for job, log in zip(chosen, logs) if isinstance(log, Path)]
        missing = [job.job for job, log in zip(chosen, logs) if log is None]
        absent = [
            job.job for job, log in zip(chosen, logs) if isinstance(log, LogAbsent)
        ]
        if absent:
            print(
                f"record-ci: {column} jobs {absent} have no log (HTTP 404: the job "
                "left none, e.g. its runner died); their shards are not recorded, "
                "and a re-run of this command cannot fetch them"
            )
        if missing:
            print(
                f"record-ci: {column} jobs {missing} not downloaded; re-run to resume"
            )
        if not got:
            status = 1
            continue
        family = _COLUMN_FAMILIES[column]
        described = "; ".join(
            f"run {run} at {heads[run][0]}, {heads[run][1]} (jobs "
            + ", ".join(str(job.job) for job, _ in got if job.run == run)
            + ")"
            for run in sorted({job.run for job, _ in got})
        )
        shards = sorted({job.index for job, _ in got})
        source = (
            f"{column.capitalize()} {family} hipkernelprovider shards "
            f"{','.join(map(str, shards))} of {_CI_WORKFLOW}: {described}"
        )
        command = [
            sys.executable,
            str(TOOLS_DIR / "check_entry_times.py"),
            "--entry-times",
            str(arguments.entry_times),
            "record",
            "--column",
            column,
            "--source",
            source,
            *(a for name in arguments.entries or () for a in ("--entry", name)),
            *(["--accept-drops"] if arguments.accept_drops else []),
            *(str(log) for _, log in got),
        ]
        print("record-ci: " + shlex.join(command[1:4] + command[4:9]) + " ...")
        if arguments.dry_run:
            continue
        result = subprocess.run(command, check=False, capture_output=True, text=True)
        # The record's summary line, or the last line of its refusal.
        lines = (result.stdout + result.stderr).strip().splitlines() or ["no output"]
        print(f"record-ci: {column}: {lines[-1]}")
        status = status or result.returncode
    return status


_COMMANDS = ("forecast", "record-ci")


def parse_arguments(argv: Sequence[str]) -> argparse.Namespace:
    """The command line: ``forecast`` (the default, so it may be left out)
    or ``record-ci``, with its options. ``--help`` alone lists both."""
    argv = list(argv)
    if argv[:1] not in ([c] for c in _COMMANDS) and argv not in (["-h"], ["--help"]):
        argv = ["forecast", *argv]
    parser = argparse.ArgumentParser(
        prog="ci_forecast.py",
        description=__doc__.split("\n\n")[0],
        epilog="forecast is the default command: `ci_forecast.py --install P` "
        "runs `ci_forecast.py forecast --install P`. `ci_forecast.py forecast "
        "--help` and `ci_forecast.py record-ci --help` list their options.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("forecast", help="the forecast (the default)")
    run.add_argument(
        "--install", type=Path, required=True, help="the branch's provider install"
    )
    run.add_argument(
        "--base",
        help="the base: the merge base of HEAD with this ref (default: with the "
        "target branch of the branch's open pull request, else with its upstream "
        "when that is not its own pushed copy)",
    )
    run.add_argument("--base-install", type=Path, help="a provider install of the base")
    run.add_argument("--entry-times", type=Path, default=TOOLS_DIR / "entry_times.json")
    run.add_argument(
        "--no-hooks", action="store_true", help="do not run the rocke-* hooks"
    )
    run.add_argument(
        "--run-standard", action="store_true", help="run the installed standard tier"
    )
    run.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 1))
    run.add_argument("--fix", choices=("scale", "local-run"))
    run.add_argument(
        "--include-base", action="store_true", help="--fix the base's findings too"
    )
    run.add_argument("--entry", dest="entries", action="append", metavar="NAME")
    run.add_argument("--logs-dir", type=Path, help="keep the logs of local runs here")
    run.add_argument(
        "--accept-drops",
        action="store_true",
        help="--fix local-run: record a time below half its previous one too",
    )
    run.add_argument("--strict", action="store_true", help="exit 1 on any finding")
    run.add_argument("--json", type=Path, help="write the report as JSON here")
    run.set_defaults(run=forecast)

    record = commands.add_parser("record-ci", help="record times from a CI run's logs")
    source = record.add_mutually_exclusive_group(required=True)
    source.add_argument("--pr", type=int, help="the pull request whose CI runs to read")
    source.add_argument(
        "--run", dest="runs", type=int, action="append", help="a CI run id"
    )
    record.add_argument("--repo", default="ROCm/rocm-libraries")
    record.add_argument("--column", choices=("linux", "windows"))
    record.add_argument("--entry", dest="entries", action="append", metavar="NAME")
    record.add_argument("--accept-drops", action="store_true")
    record.add_argument(
        "--logs-dir", type=Path, help="where downloads are kept (resumable)"
    )
    record.add_argument(
        "--entry-times", type=Path, default=TOOLS_DIR / "entry_times.json"
    )
    record.add_argument(
        "--dry-run", action="store_true", help="download, do not record"
    )
    record.set_defaults(run=record_ci)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = parse_arguments(sys.argv[1:] if argv is None else argv)
    try:
        return arguments.run(arguments)
    except (
        RuntimeError,
        FileNotFoundError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(error, file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
