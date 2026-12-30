#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""One command for a conv developer: run the registered conv tests on this
machine's GPUs, say what passed, what this machine could not prove, and print
a block to paste into the pull request.

Usage (from ``library/``)::

    python tests/conv_check.py smoke              # a minute: host subset + one case per family
    python tests/conv_check.py gate               # what a PR should pass locally
    python tests/conv_check.py full               # everything, exhaustive included, compiles cold
    python tests/conv_check.py gate --changed     # only what the diff against upstream affects
    python tests/conv_check.py gate --devices 2,3 --out <dir>
    python tests/conv_check.py gate --list        # the plan, without running it

It keeps no test list. The CTest registration of this source tree is listed
by a configure-only step (a second or two, nothing is built), each conv
entry's pytest command is mapped back to its source files with its own
``-m``, ``-k`` and ``--deselect`` filters (``tests/_conv_check_plan.py``),
and ``tests/conv_check_scope.json`` says which files are conv files and what
``smoke`` runs. Every entry's selection is collected once, in parallel, and a
test two entries select runs once, in the entry of the lower tier.

The tests of GPU entries run in one pytest process per device, the items
split by the shard plugin (``ROCKE_TEST_SHARD``, ``rocke.tests.ctest_shard``),
so no single file bounds the wall time. Host entries run at the same time on
the CPUs, in the worker processes of ``rocke.tests.ctest_workers``
(``--jobs``), and wait on no GPU.

What a run writes (``--out``, default a new temporary directory, printed):
the per-process logs, the raw run records (``rocke.tests.run_records``), test
durations, ``summary.json`` and ``attestation.md``. The exit status is 0 only
when no test failed and no skip was unexpected (``--allow-unexpected-skips``
relaxes the second; ``tests/_conv_check_report.py`` says which skips are
expected).

The ISA and object-inspection cases, the per-instance static check (L1) among
them, read code objects with ``llvm-objdump``, ``llvm-readelf`` and ``llc``.
When PATH lacks them (the CI-matched venv does), the runner looks where they
predictably are (beside the loaded COMGR, ``$ROCM_PATH``, ``/opt/rocm``) and
puts that folder on the PATH of the test processes and the health diff,
saying so; found nowhere, the run goes on, and its verdict and attestation
say that those checks did NOT run (GREEN with warnings at best), and the fix.

The preflight names the loaded compiler (LLVM version and commit) and says
whether it is the build the kernel health budgets are blessed for (the
CI-matched one, ``tools/setup_dev_env.py``); under another compiler the
per-instance budget check runs with the strict rule.

``gate`` and ``full`` also run ``conv_health diff --base BASE --changed-only``
(BASE: ``--base``, else the target of the branch's open pull request, else
its upstream when that is not its own pushed copy; with none, the run stops
and asks for it; ``--no-health-diff`` skips the diff): the
static health findings of the instances whose IR the change touched, kept in
the run folder (``health/diff.md``, ``health/diff.json``) and counted in the
attestation. They do not change the verdict; the L1 budget test does. With
``--changed``, the ids of the touched instances also select the per-instance
cases of L1 and L3 (``ROCKE_CONV_HEALTH_IDS``, ``ROCKE_CONV_INSTANCE_IDS``).

``--cache DIR`` exports ``ROCKE_HSACO_CACHE=DIR`` to the test processes and
loads ``rocke.tests.hsaco_cache_report`` in them; the summary counts the hits
and misses (``full`` always compiles cold). ``--forecast --install PREFIX
[--base-install PREFIX]`` runs ``rocke/tools/ci_forecast.py`` against a
provider install of this tree while the tests run; a finding the change
introduces makes the verdict RED, and so does a forecast asked for that
could not run.

Each of these tools (the kernel health, the code-object cache, the CI
forecast, the coverage map that counts the launched instances) lands on its
own. In a tree without one, the preflight and the attestation say that it is
not in this tree and the run goes on without it; nothing else changes.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import itertools
import json
import os
import platform as host_platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_LIBRARY = Path(__file__).resolve().parents[1]
_ROCKE = _LIBRARY.parent
_PLATFORM_PYTHON = _ROCKE / "platform" / "python"
for _root in (_LIBRARY, _PLATFORM_PYTHON):
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

from rocke.tests.ctest_listing import (  # noqa: E402 - source bootstrap above
    PROVIDER_CTEST_SUBDIR,
    configure_installed_ctest,
    list_ctest_entries,
    list_installed_ctest_entries,
)
from rocke.tests.entry_selection import InstallLayout, SourceLayout  # noqa: E402
from rocke.tests.host_cpus import available_cpus  # noqa: E402
from rocke.tests.lanes import TICKET as TICKET_LANE  # noqa: E402
from rocke.tests.lanes import lanes_waited_for  # noqa: E402
from rocke.tests.run_records import RECORDS_DIR_ENV, read_run_records  # noqa: E402
from tests._conv_check_plan import (  # noqa: E402
    SIZES,
    TIERS,
    Entry,
    OtherEntry,
    affected_files,
    changed_paths,
    conv_entries,
    conv_files,
    deduplicate,
    entries_for_size,
    group_key,
    load_scope,
    matches_prefix,
    restrict_entries,
)
from tests._conv_check_report import (  # noqa: E402
    FAILED_STATES,
    UNEXPECTED_SKIPS,
    UNREGISTERED,
    attestation,
    compiler_note,
    entry_counts,
    file_flags,
    health_findings,
    outcomes,
    skip_groups,
)
from tests._conv_check_timing import TIMES_DIR_ENV  # noqa: E402

_ROOTS = {"library": _LIBRARY, "platform": _ROCKE / "platform"}
_TOOLS = ("llvm-objdump", "llvm-readelf", "llc")
_INSTANCE_LISTS = _LIBRARY / "dispatch" / "grouped_convolution_instances"
_REFERENCE_BUNDLES = _LIBRARY / "tests" / "reference_bundles" / "conv"
_FORECAST_TOOL = _ROCKE / "tools" / "ci_forecast.py"
_CACHE_ENV = "ROCKE_HSACO_CACHE"
# Compile caches a cold run must not read.
_CACHE_ENVS = (_CACHE_ENV, "ROCKE_BWD_HSACO_CACHE", "AMD_COMGR_CACHE_DIR")
_NO_TESTS = 5  # pytest: nothing collected or selected
_PLUGINS = "rocke.tests.run_records,_conv_check_timing"
_CACHE_PLUGIN = "rocke.tests.hsaco_cache_report"
_CACHE_STATS_ENV = "ROCKE_HSACO_CACHE_STATS_DIR"
# The per-instance tests (L3 numeric, L1 health) and the variables that select
# their instances.
_INSTANCE_TESTS = {
    "library/tests/test_conv_instance_numeric.py": "ROCKE_CONV_INSTANCE_IDS",
    "library/tests/test_conv_instance_health.py": "ROCKE_CONV_HEALTH_IDS",
}
_HEALTH = [sys.executable, "-m", "benchmarks.common.conv_health"]
# The tools this runner calls, each by the files it needs; a tool lands on its
# own, and a tree without one runs without it (``_absent_tools``).
_TOOL_FILES = {
    "kernel health": (_LIBRARY / "benchmarks" / "common" / "conv_health",),
    "code-object cache": (
        _PLATFORM_PYTHON / "rocke" / "runtime" / "hsaco_cache.py",
        _PLATFORM_PYTHON / "rocke" / "tests" / "hsaco_cache_report.py",
    ),
    "CI forecast": (_FORECAST_TOOL,),
    "coverage map": (_LIBRARY / "tests" / "conv_coverage.py",),
}
# What a run does without each.
_WITHOUT = {
    "kernel health": "no compiler verdict, no health diff, per-instance cases "
    "not narrowed",
    "code-object cache": "--cache caches and counts nothing",
    "CI forecast": "--forecast cannot run",
    "coverage map": "the launched catalog instances are not counted",
}
# The loaded compiler and the health budgets' verdict on it.
_COMPILER_PROBE = """
import json
from benchmarks.common.conv_health import collect, rules
compiler = collect.compiler_identity()
budgets = rules.budgets_for(rules.load_budgets(), compiler)
print(json.dumps({
    "llvm_version": (compiler or {}).get("llvm_version"),
    "commit": ((compiler or {}).get("llvm_commit") or "")[:12] or None,
    "key": budgets.key,
    "blessed": budgets.known,
    "blessed_for": sorted(rules.load_budgets().get("compilers", {})),
    "fix": rules.CI_COMPILER_COMMAND,
}))
"""


# ------------------------------------------------------------------ helpers


def _absent_tools() -> dict[str, str]:
    """The tools of ``_TOOL_FILES`` not in this tree: name -> the first of
    its files that is missing (rocke-relative)."""
    absent = {}
    for name, files in _TOOL_FILES.items():
        missing = [f for f in files if not f.exists()]
        if missing:
            absent[name] = missing[0].relative_to(_ROCKE).as_posix()
    return absent


def _not_in_tree(absent: dict[str, str], name: str) -> str:
    return f"not run: {absent[name]} ({name}) is not in this tree"


def _say(text: str = "") -> None:
    print(text, flush=True)


def _git(*arguments: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(_ROCKE), *arguments],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _child_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """This process's environment for a pytest child: this tree's packages
    first on PYTHONPATH (the tests directory last, for the timing plugin), no
    inherited shard, addopts or plugins."""
    environment = dict(os.environ)
    for name in ("ROCKE_TEST_SHARD", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        environment.pop(name, None)
    paths = [str(_PLATFORM_PYTHON), str(_LIBRARY)]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    paths.append(str(_LIBRARY / "tests"))
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    environment.update(extra or {})
    return environment


def _python(code: str, environment: dict[str, str], timeout: float = 120) -> str:
    try:
        return subprocess.run(
            [sys.executable, "-c", code],
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


# ------------------------------------------------------------------ LLVM tools

# The file of the COMGR a child process loads, whose ROCm has the LLVM tools
# that match its compiler.
_COMGR_PROBE = """
from rocke.runtime import comgr
info = comgr.loaded_compiler_info()
print((info and (info.comgr_path or info.requested_comgr)) or "")
"""


def llvm_tool_folders(comgr: str, rocm_path: str | None) -> list[tuple[Path, str]]:
    """Where the LLVM tools predictably are, in the order they are tried,
    each with where it comes from: beside the loaded COMGR (its ROCm's
    ``lib/llvm/bin``; the CI-matched venv's ROCm has them there, off PATH),
    then ``$ROCM_PATH`` and ``/opt/rocm``."""
    roots: list[tuple[Path, str]] = []
    if comgr:
        # <rocm>/lib/libamd_comgr.so (Linux), <rocm>/bin/amd_comgr*.dll (Windows)
        roots.append(
            (Path(comgr).resolve().parent.parent, "the ROCm of the loaded COMGR")
        )
    if rocm_path:
        roots.append((Path(rocm_path), "$ROCM_PATH"))
    if os.name == "posix":
        roots.append((Path("/opt/rocm"), "/opt/rocm"))
    return [
        (root / sub / "bin", how)
        for root, how in roots
        for sub in (Path("lib") / "llvm", Path("llvm"))
    ]


def locate_llvm_tools(
    tools: tuple[str, ...], folders: list[tuple[Path, str]], which=shutil.which
) -> tuple[list[str], Path | None, str]:
    """The tools not on PATH, and the first of ``folders`` that has every
    one of them with where it comes from (None and "" when none has)."""
    missing = [tool for tool in tools if which(tool) is None]
    if missing:
        for folder, how in folders:
            if all(which(tool, path=str(folder)) for tool in missing):
                return missing, folder, how
    return missing, None, ""


def put_llvm_tools_on_path() -> dict:
    """Find the LLVM tools that are not on PATH (:func:`locate_llvm_tools`)
    and append their folder to this process's PATH, which every test process
    and the health diff inherit. What was done, for the preflight."""
    if all(shutil.which(tool) for tool in _TOOLS):
        return {"missing": [], "folder": None}
    comgr = _python(_COMGR_PROBE, _child_environment())
    folders = llvm_tool_folders(comgr, os.environ.get("ROCM_PATH"))
    missing, folder, how = locate_llvm_tools(_TOOLS, folders)
    if folder is not None:
        os.environ["PATH"] = os.environ.get("PATH", "") + os.pathsep + str(folder)
    return {
        "missing": missing,
        "folder": str(folder) if folder else None,
        "how": how,
        "searched": ["PATH"] + [str(f) for f, _ in folders],
    }


# ------------------------------------------------------------------ preflight


def _resolve_devices(spec: str) -> list[str]:
    spec = spec.strip()
    if spec == "none":
        return []
    if spec != "auto":
        if "," in spec:
            return [d.strip() for d in spec.split(",") if d.strip()]
        return [str(i) for i in range(int(spec))]
    visible = os.environ.get("HIP_VISIBLE_DEVICES", "").strip()
    if visible:
        return [d.strip() for d in visible.split(",") if d.strip()]
    count = _python(
        "from rocke.runtime.hip_module import get_device_count as c; print(c())",
        _child_environment(),
    )
    return [str(i) for i in range(int(count))] if count.isdigit() else []


def _device_arches(devices: list[str]) -> dict[str, str]:
    code = "from rocke.tests.gpu import probe_device_arch as p; print(p()[0] or '')"
    with concurrent.futures.ThreadPoolExecutor(max(1, len(devices))) as pool:
        arches = pool.map(
            lambda d: _python(code, _child_environment({"HIP_VISIBLE_DEVICES": d})),
            devices,
        )
        return dict(zip(devices, arches))


def _families(arch: str) -> dict[str, list[str]]:
    """Direction -> the conv algorithms the shipped instance lists of
    ``arch`` launch."""
    families = {}
    for path in sorted(_INSTANCE_LISTS.glob(f"{arch}_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        algorithms = Counter(
            record.get("algorithm", "implicit_gemm") for record in data["instances"]
        )
        families[data["direction"]] = sorted(algorithms)
    return families


def preflight(
    devices: list[str], cache: str | None, size: str, located: dict | None = None
) -> dict:
    """What this machine can prove, before anything runs. ``located``: what
    :func:`put_llvm_tools_on_path` did."""
    arches = _device_arches(devices) if devices else {}
    local = sorted({a for a in arches.values() if a})
    tools = {}
    for tool in _TOOLS:
        found = shutil.which(tool)
        hint = ""
        if found is None:
            rocm = os.environ.get("ROCM_PATH", "")
            candidate = Path(rocm) / "lib" / "llvm" / "bin" if rocm else None
            if candidate is not None and (candidate / tool).exists():
                hint = f"export PATH={candidate}{os.pathsep}$PATH"
            else:
                hint = (
                    "put the LLVM bin folder of your ROCm (<rocm>/lib/llvm/bin) "
                    "on PATH and run again"
                )
        tools[tool] = {"path": found, "fix": hint}
    try:
        import importlib.util

        engine_modules = importlib.util.find_spec("rocke_engine") is not None
    except (ImportError, ValueError):
        engine_modules = False
    try:
        from rocke.core.native_engine import native_lowering_available

        shared_engine = bool(native_lowering_available())
    except Exception:  # noqa: BLE001 - a broken engine is reported as absent
        shared_engine = False
    bundles = {}
    for arch in local:
        pointers = sorted((_REFERENCE_BUNDLES / arch).glob("*.tar.gz.dvc"))
        bundles[arch] = {
            "published": [p.name.removesuffix(".tar.gz.dvc") for p in pointers],
            "installed": [
                p.name.removesuffix(".tar.gz.dvc")
                for p in pointers
                if p.with_suffix("").exists()
            ],
        }
    absent = _absent_tools()
    compiler = None
    if "kernel health" not in absent:
        try:
            compiler = json.loads(_python(_COMPILER_PROBE, _child_environment()))
        except ValueError:
            compiler = None
    caches = {name: os.environ.get(name, "") for name in _CACHE_ENVS}
    if cache:
        caches[_CACHE_ENV] = cache
    if size == "full":
        caches = {name: "" for name in caches}
    return {
        "devices": arches,
        "arches": local,
        "families": {arch: _families(arch) for arch in local},
        "tools": tools,
        "engine_modules": engine_modules,
        "shared_engine": shared_engine,
        "compiler": compiler,
        "reference_bundles": bundles,
        "caches": caches,
        "absent_tools": absent,
        "tools_located": located or {"missing": [], "folder": None},
    }


def _print_preflight(pre: dict, entries: list[Entry]) -> None:
    _say("== preflight ==")
    if pre["devices"]:
        per_arch = Counter(pre["devices"].values())
        _say(
            "GPUs: "
            + ", ".join(f"{a or 'unknown'} x{n}" for a, n in sorted(per_arch.items()))
            + f" (devices {','.join(pre['devices'])})"
        )
    else:
        _say("GPUs: none; GPU entries will not run")
    for arch, families in pre["families"].items():
        _say(f"conv families {arch} launches (shipped instance lists):")
        for direction, algorithms in families.items():
            _say(f"  {direction}: {', '.join(algorithms)}")
        if not families:
            _say("  none: no instance list for this arch")
    missing = [tool for tool, found in pre["tools"].items() if not found["path"]]
    if missing:
        requiring = sorted(
            {
                e.name
                for e in entries
                if ("ROCKE_REQUIRE_COMPILER_TOOLS", "1") in e.environment
            }
        )
        searched = pre.get("tools_located", {}).get("searched") or ["PATH"]
        _say(f"tools: MISSING {', '.join(missing)} (searched {', '.join(searched)})")
        _say(
            "  the per-instance static checks (L1) and the other ISA and "
            "object-inspection cases will NOT run: they skip as build-variant"
            + (
                f"; these entries require the tools and FAIL instead: {', '.join(requiring)}"
                if requiring
                else ""
            )
        )
        _say(f"  fix: {pre['tools'][missing[0]]['fix']}")
    else:
        located = pre.get("tools_located", {})
        if located.get("folder"):
            _say(
                f"tools: {', '.join(located['missing'])} not on PATH; found in "
                f"{located['folder']} ({located['how']}), put on the PATH of the "
                "test processes and of the health diff"
            )
        else:
            _say(f"tools: {', '.join(_TOOLS)} on PATH")
    _say(
        "C++ engine: Python modules "
        + ("importable" if pre["engine_modules"] else "NOT importable")
        + ", shared librocke "
        + ("found" if pre["shared_engine"] else "NOT found")
        + (
            ""
            if pre["engine_modules"] and pre["shared_engine"]
            else " (byte-identity and C++/Python differential cases skip; build "
            "with ROCKE_BUILD_PYBIND=ON to run them)"
        )
    )
    tools_absent = pre.get("absent_tools", {})
    if "kernel health" in tools_absent:
        _say(
            f"compiler: not named ({tools_absent['kernel health']} is not in this tree)"
        )
    else:
        _say("compiler: " + compiler_note(pre["compiler"]))
    if pre["compiler"] and not pre["compiler"]["blessed"]:
        _say(
            "  the per-instance budget check (L1) runs with the strict rule and fails "
            "for the instances that carry an allowance, and what this run measures "
            "is not CI's compiler's; the budgets are blessed for "
            + (", ".join(pre["compiler"]["blessed_for"]) or "no compiler")
        )
        _say(
            f"  fix: `{pre['compiler']['fix']}` from rocke/ and run under the "
            'environment it makes (BUILDING.md, "CI-matched environment")'
        )
    for arch, bundle in pre["reference_bundles"].items():
        absent = sorted(set(bundle["published"]) - set(bundle["installed"]))
        _say(
            f"pinned conv references {arch}: "
            + (
                f"{', '.join(bundle['installed'])} installed"
                if bundle["installed"]
                else "none installed"
            )
            + (f"; missing {', '.join(absent)} (dvc pull)" if absent else "")
        )
    caches = {k: v for k, v in pre["caches"].items() if v}
    _say(
        "compile cache: "
        + (", ".join(f"{k}={v}" for k, v in caches.items()) if caches else "none set")
    )
    for name, path in tools_absent.items():
        _say(f"not in this tree: {name} ({path}): {_WITHOUT[name]}")


# ------------------------------------------------------------------ registration


def registration(
    scratch: Path, scope
) -> tuple[list[Entry], list[OtherEntry], set[str], str]:
    """The conv entries of this source tree's registration, the conv files and
    a note on the labels."""
    build, ctest_dir = configure_installed_ctest(
        scratch, f"-DROCKE_INSTALL_PROVIDER_CTEST_SUBDIR={PROVIDER_CTEST_SUBDIR}"
    )
    installed = list_installed_ctest_entries(ctest_dir, scratch)
    build_tree = list_ctest_entries(build)
    layout = InstallLayout.of_build_tree(build)
    listed = [(e, layout, f"bin/{PROVIDER_CTEST_SUBDIR}/") for e in installed]
    listed += [(e, SourceLayout(), "") for e in build_tree]
    note = "labels: registration and provider categories"
    try:
        from rocke.tests.provider_categories import provider_category_labels

        labels = provider_category_labels([e["name"] for e, _, _ in listed], scratch)
    except BaseException as error:  # the helper skips through pytest
        if isinstance(error, KeyboardInterrupt):
            raise
        labels = {}
        note = f"labels: registration only (provider categories unavailable: {error})"
    conv = conv_files(_ROCKE, scope)
    entries, others = conv_entries(listed, labels, conv, scope, _ROCKE)
    return entries, others, conv, note


# ------------------------------------------------------------------ processes


@dataclass
class _Process:
    label: str
    command: list[str]
    cwd: Path
    environment: dict[str, str]
    log: Path
    code: int | None = None
    seconds: float = 0.0


# The child processes running now, and whether the run was interrupted (no
# process starts after that).
_CHILDREN: set[subprocess.Popen] = set()
_CHILDREN_LOCK = threading.Lock()
_STOPPING = threading.Event()
# A signal the handler met while this thread was spawning a child (it holds
# the lock then, and a handler waiting for it would wait for itself): the
# handler leaves it for ``_run`` to act on once the child is registered (per
# thread: the handler runs on the main thread, and so does that ``_run``).
_SPAWNING = threading.local()
_INTERRUPTED = 130  # the exit status of a process that did not start


def _run(process: _Process, timeout: float | None = None) -> _Process:
    started = time.monotonic()
    with process.log.open("w", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(process.command) + "\n")
        stream.flush()
        child = None
        _SPAWNING.active = True  # before the lock, and cleared after it
        try:
            with _CHILDREN_LOCK:
                if not _STOPPING.is_set():
                    # Its own process group, so that what it starts (worker
                    # processes, compile pools) ends with it.
                    child = subprocess.Popen(
                        process.command,
                        cwd=str(process.cwd),
                        env=process.environment,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        **({"start_new_session": True} if os.name == "posix" else {}),
                    )
                    _CHILDREN.add(child)
        finally:
            _SPAWNING.active = False
            deferred = getattr(_SPAWNING, "deferred", None)
            if deferred is not None:  # the child, if any, is registered
                _SPAWNING.deferred = None
                _stop_children(deferred)
        if child is None:
            stream.write("\nnot started: the run was interrupted\n")
            process.code = _INTERRUPTED
        else:
            try:
                process.code = child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _signal_group(child, _KILL)
                child.wait()
                stream.write(f"\nTIMEOUT after {timeout:g} s\n")
                process.code = 124
            finally:
                with _CHILDREN_LOCK:
                    _CHILDREN.discard(child)
                # What it left running (a pool of a test that a time limit
                # ended) belongs to no one now.
                _signal_group(child, _KILL)
    process.seconds = time.monotonic() - started
    return process


_KILL = getattr(signal, "SIGKILL", signal.SIGTERM)


def _signal_group(child: subprocess.Popen, number: int) -> None:
    """Send ``number`` to ``child``'s process group (POSIX), else to it."""
    try:
        if os.name == "posix":
            os.killpg(child.pid, number)
        elif child.poll() is None:
            child.kill() if number == _KILL else child.terminate()
    except (ProcessLookupError, PermissionError):
        pass


def _stop_children(signum: int, frame=None) -> None:
    """Signal handler (SIGINT, SIGTERM): end every child process of the run
    with what it started, and start no other; then interrupt the run (no
    verdict is written)."""
    if getattr(_SPAWNING, "active", False):
        # Raised inside the spawn, this would leave a child that is started
        # but not yet registered running, and the lock is held by this very
        # thread: no new process starts from now on, and ``_run`` stops the
        # others when it is out of the spawn.
        _STOPPING.set()
        _SPAWNING.deferred = signum
        return
    with _CHILDREN_LOCK:
        _STOPPING.set()
        children = list(_CHILDREN)
    for child in children:
        _signal_group(child, signal.SIGTERM)
    for child in children:
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        _signal_group(child, _KILL)
    raise KeyboardInterrupt(signum)


def _root_relative(entry: Entry, node_id: str) -> str:
    return node_id.split("/", 1)[1]


def _pytest_selection_arguments(entry: Entry) -> list[str]:
    arguments = list(entry.options)
    if entry.marker:
        arguments += ["-m", entry.marker]
    if entry.keyword:
        arguments += ["-k", entry.keyword]
    for node in entry.deselect:
        arguments += ["--deselect", _root_relative(entry, node)]
    return arguments + [_root_relative(entry, t) for t in entry.targets]


def _to_node_id(file: str, node: str) -> str:
    path = Path(file)
    try:
        relative = path.resolve().relative_to(_ROCKE.resolve()).as_posix()
    except ValueError:
        relative = path.as_posix()
    return f"{relative}::{node}" if node else relative


@dataclass
class _Collected:
    selected: list[str] = field(default_factory=list)
    universe: set[str] = field(default_factory=set)
    deselected: dict[str, str] = field(default_factory=dict)  # node id -> reason
    broken: list[str] = field(default_factory=list)
    code: int = 0
    log: str = ""


def collect(
    entries: list[Entry],
    out: Path,
    device: str | None,
    environment_extra: dict[str, str] | None = None,
) -> dict:
    """Each entry's selection, collected in its own pytest process (all at
    once), from the run records. ``environment_extra`` is what the run
    exports too (the instance id files of ``--changed``)."""
    extra = {
        **(environment_extra or {}),
        RECORDS_DIR_ENV: "",
        "PYTEST_PLUGINS": "rocke.tests.run_records",
    }
    if device is not None:
        extra["HIP_VISIBLE_DEVICES"] = device
    processes = []
    for index, entry in enumerate(entries):
        records = out / "collect" / f"{index:02d}-{entry.name}-{entry.root}"
        records.mkdir(parents=True, exist_ok=True)
        environment = _child_environment(
            {**extra, RECORDS_DIR_ENV: str(records), **dict(entry.environment)}
        )
        command = [sys.executable, "-m", "pytest", "--collect-only", "-q"]
        command += ["-p", "no:cacheprovider", *_pytest_selection_arguments(entry)]
        processes.append(
            _Process(
                f"collect {entry.name}",
                command,
                _ROOTS[entry.root],
                environment,
                records.with_suffix(".log"),
            )
        )
    with concurrent.futures.ThreadPoolExecutor(max(1, len(processes))) as pool:
        list(pool.map(lambda p: _run(p, timeout=900), processes))
    collected = {}
    for entry, process in zip(entries, processes):
        records = process.log.with_suffix("")
        result = _Collected(code=process.code or 0, log=str(process.log))
        deselected: dict[str, str] = {}
        order: list[str] = []
        for record in read_run_records(records):
            node_id = _to_node_id(record.file, record.node)
            if record.event == "collected":
                order.append(node_id)
            elif record.event == "deselected":
                deselected[node_id] = record.reason
            elif record.event == "collect_error":
                result.broken.append(node_id)
        result.universe = set(order)
        result.selected = [n for n in dict.fromkeys(order) if n not in deselected]
        result.deselected = deselected
        collected[(entry.name, entry.root)] = result
    return collected


def _closures(files: set[str]) -> dict[str, set[str] | None]:
    """Each test file's import closure, rocke-relative (in parallel); None
    for one that cannot be read."""
    roots = [_LIBRARY, _PLATFORM_PYTHON, _LIBRARY / "tests"]
    ordered = sorted(files)
    with concurrent.futures.ProcessPoolExecutor(min(32, available_cpus())) as pool:
        return dict(pool.map(_closure_job, ordered, [roots] * len(ordered)))


def _shared_sources(out: Path, scope, entries: list[Entry]) -> set[str]:
    """What a run imports besides its test files: the conftests that govern
    a conv test file (rocke-relative) and a script under ``out`` that
    imports every pytest plugin the run loads (the entries' ``-p`` ones and
    this runner's), so their import closures can be read."""
    names = set(_PLUGINS.split(","))
    if "code-object cache" not in _absent_tools():
        names.add(_CACHE_PLUGIN)
    for entry in entries:
        options = list(entry.options)
        names.update(
            value
            for option, value in itertools.pairwise(options)
            if option == "-p" and not value.startswith("no:")
        )
    script = out / "changed" / "pytest_plugins.py"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(
        "".join(f"import {name}\n" for name in sorted(names)), encoding="utf-8"
    )
    files = {file for entry in entries for file in entry.files}
    conftests = set()
    for root in scope.roots:
        for path in (_ROCKE / root).rglob("conftest.py"):
            folder = path.parent.relative_to(_ROCKE).as_posix() + "/"
            if any(file.startswith(folder) for file in files):
                conftests.add(path.relative_to(_ROCKE).as_posix())
    return conftests | {str(script)}


def _closure_job(file: str, roots: list[Path]) -> tuple[str, set[str] | None]:
    """``file``'s import closure, or None when it cannot be read (the file,
    or a module it imports, does not compile)."""
    from rocke.tests.import_closure import script_import_closure

    try:
        closure = script_import_closure(_ROCKE / file, roots)
    except Exception:  # noqa: BLE001 - any failure leaves the closure unknown
        return file, None
    found = set()
    for path in closure.files:
        try:
            found.add(path.relative_to(_ROCKE.resolve()).as_posix())
        except ValueError:
            continue
    return file, found


# ------------------------------------------------------------------ main


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("size", choices=SIZES)
    parser.add_argument(
        "--devices",
        default="auto",
        help="auto (HIP_VISIBLE_DEVICES, else every GPU), a count N, a list a,b,c, or none",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="worker processes for host tests (default: min(48, available CPUs))",
    )
    parser.add_argument(
        "--out", default=None, help="run folder (default: a new temp dir)"
    )
    parser.add_argument(
        "--changed",
        nargs="?",
        const="",
        default=None,
        metavar="BASE",
        help="only the tests the diff against BASE affects (default BASE: as "
        "--base resolves it)",
    )
    parser.add_argument(
        "--base",
        default=None,
        help="the base the change is measured against (--changed, the health "
        "diff); default: the merge-base with the target branch of this "
        "branch's open pull request (gh), else with its upstream when that is "
        "not its own remote copy",
    )
    parser.add_argument(
        "--cache",
        default=None,
        help=f"export {_CACHE_ENV}=DIR to the tests (ignored when the "
        "code-object cache is not in this tree)",
    )
    parser.add_argument(
        "--no-health-diff",
        action="store_true",
        help="gate, full: do not run the kernel health diff against the base",
    )
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="run tools/ci_forecast.py (when it is in this tree) against "
        "--install; introduced findings fail the run, and so does a forecast "
        "that cannot run",
    )
    parser.add_argument(
        "--install", default=None, help="the forecast: a provider install of this tree"
    )
    parser.add_argument(
        "--base-install",
        default=None,
        help="the forecast: a provider install of the base (exact base findings)",
    )
    parser.add_argument("--allow-unexpected-skips", action="store_true")
    parser.add_argument(
        "--list", action="store_true", help="print the plan, run nothing"
    )
    return parser


_NAME_THE_BASE = "name the base, e.g. --base origin/develop"


def _pull_request_target() -> str | None:
    """The branch the open pull request of HEAD's branch targets (``gh pr
    view``), or None: no ``gh``, no open pull request, or no answer."""
    gh = shutil.which("gh")
    if gh is None:
        return None
    try:
        answer = subprocess.run(
            [gh, "pr", "view", "--json", "baseRefName,state"],
            cwd=str(_ROCKE),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        data = json.loads(answer.stdout) if answer.returncode == 0 else {}
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not isinstance(data, dict) or data.get("state") != "OPEN":
        return None
    return data.get("baseRefName") or None


def resolve_base(requested: str | None) -> tuple[str | None, str]:
    """The base a change is measured against, as a commit (so the attestation
    names a fixed point), and how it was chosen; or None and why not.

    ``requested`` wins. Else the merge-base of HEAD with ``origin/<target>``,
    the target branch of the branch's open pull request; else with its
    upstream, unless the upstream is the branch's own remote copy (after
    ``git push -u`` it is, and a branch measured against its own pushed
    copy shows only what is not pushed yet). Nothing else is guessed."""
    if requested:
        commit = _git("rev-parse", "--verify", f"{requested}^{{commit}}")
        return commit or requested, f"{requested}, as named"
    target = _pull_request_target()
    if target:
        reference = f"origin/{target}"
        base = _git("merge-base", "HEAD", reference)
        if not base:
            return None, (
                f"no merge-base of HEAD and {reference}, the target of this "
                f"branch's pull request (fetch it); or {_NAME_THE_BASE}"
            )
        return (
            base,
            f"the merge-base with {reference}, this branch's pull request target",
        )
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    if not upstream:
        return (
            None,
            f"this branch has no open pull request and no upstream; {_NAME_THE_BASE}",
        )
    merge = _git("config", f"branch.{branch}.merge").removeprefix("refs/heads/")
    remote = _git("config", f"branch.{branch}.remote")
    if merge == branch and remote not in ("", "."):
        return None, (
            f"the upstream {upstream} is this branch's own remote copy, not "
            f"its base, and no open pull request names one; {_NAME_THE_BASE}"
        )
    base = _git("merge-base", "HEAD", upstream)
    if not base:
        return None, f"no merge-base of HEAD and {upstream}; {_NAME_THE_BASE}"
    return base, f"the merge-base with the upstream {upstream}"


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.monotonic()
    # The revision the tests run on, read before they start: one committed
    # or checked out during the run is not what they tested.
    revision = {
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", ".")),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
    }
    out = (
        Path(args.out)
        if args.out
        else Path(tempfile.mkdtemp(prefix="rocke-conv-check-"))
    )
    if out.is_dir() and any(out.iterdir()):
        # Every record, log and counter under it would be read as this run's.
        raise SystemExit(
            f"conv_check: the run folder {out} is not empty; name a new or empty one"
        )
    out.mkdir(parents=True, exist_ok=True)
    _say(f"conv_check {args.size}: run folder {out}")
    absent = _absent_tools()
    # The health diff runs in gate and full when its tool is in this tree.
    wants_health = args.size != "smoke" and not (args.no_health_diff or args.list)
    findings = wants_health and "kernel health" not in absent
    # The base, when the run measures a change: --changed, the health diff,
    # the forecast (which would otherwise take its own default).
    base, base_note = None, ""
    if args.changed is not None or (args.forecast and not args.list) or findings:
        base, base_note = resolve_base(args.changed or args.base)
        if base is None:
            raise SystemExit(
                f"conv_check {args.size}: no base to measure the change against: "
                f"{base_note}"
                + (
                    " (or --no-health-diff)"
                    if findings and args.changed is None
                    else ""
                )
            )
        if base == revision["commit"]:
            if not args.base and not args.changed:
                # Chosen, not named: the default found no change to measure.
                raise SystemExit(
                    f"conv_check {args.size}: the base resolved to HEAD itself "
                    f"({base_note}), so the health diff and --changed would "
                    "compare this tree with itself"
                    + (
                        " and see only its uncommitted edits"
                        if revision["dirty"]
                        else ""
                    )
                    + "; name the base the change is measured against, e.g. "
                    "--base origin/<target branch>"
                )
            base_note += (
                ", which is HEAD itself: only uncommitted edits are measured"
                if revision["dirty"]
                else ", which is HEAD itself with no uncommitted edit: there is "
                "no change to measure"
            )
        _say(f"base: {base[:12]}, {base_note}")
    if args.size == "full" and args.cache:
        _say("full compiles cold: --cache is ignored")
        args.cache = None
    if args.cache and "code-object cache" in absent:
        _say(
            f"--cache is ignored: {absent['code-object cache']} (code-object cache) "
            "is not in this tree"
        )
        args.cache = None
    scope = load_scope()
    devices = _resolve_devices(args.devices)
    entries, others, conv, label_note = registration(out / "registration", scope)
    pre = preflight(devices, args.cache, args.size, put_llvm_tools_on_path())
    _print_preflight(pre, entries)

    not_proven: list[str] = []
    selection_note = f"{args.size}: registered conv entries"
    planned = entries_for_size(entries, args.size)
    if args.size == "smoke":
        smoke_files = {p.split("::", 1)[0] for p in scope.smoke_prefixes}
        planned = restrict_entries(planned, smoke_files)
        selection_note = "smoke: the gate selection cut to conv_check_scope.json smoke"
    if args.changed is not None:
        changed = changed_paths(base, _ROCKE)
        shared_sources = _shared_sources(out, scope, planned)
        closures = (
            _closures(conv | shared_sources)
            if any(p.endswith(".py") for p in changed)
            else {}
        )
        shared = set().union(*(closures.get(s) or () for s in shared_sources))
        affected, unmapped = affected_files(
            changed, conv, {t: closures.get(t) or set() for t in conv}, _ROCKE, shared
        )
        # A file whose imports cannot be read (a syntax error) hides what it
        # reaches: nothing can be left out on its account.
        unmapped += [
            f"{file} (its imports cannot be read)"
            for file, closure in sorted(closures.items())
            if closure is None
        ]
        if unmapped:
            shown = ", ".join(unmapped[:5]) + (" ..." if len(unmapped) > 5 else "")
            _say(
                f"--changed: {len(unmapped)} changed file(s) cannot be mapped to tests "
                f"({shown}); running the whole {args.size} selection"
            )
            selection_note += f"; --changed {base[:12]} fell back to all ({shown})"
        else:
            planned = restrict_entries(planned, affected)
            _say(
                f"--changed: {len(changed)} changed file(s) affect {len(affected)} conv test file(s)"
            )
            selection_note += f"; only tests the diff against {base[:12]} affects"
            not_proven.append(
                f"tests the change does not reach through imports (--changed {base[:12]})"
            )

    (out / "logs").mkdir(parents=True, exist_ok=True)
    health = None
    touched = None  # the ids of the instances the change touched, when known
    narrow = args.changed is not None and any(
        file in entry.files for entry in planned for file in _INSTANCE_TESTS
    )
    if "kernel health" in absent and (wants_health or narrow):
        _say("\n== kernel health ==")
        health = {"ran": False, "note": _not_in_tree(absent, "kernel health")}
        _say(_health_text(health, touched))
    elif findings or narrow:
        _say("\n== kernel health ==")
        health, touched = health_diff(out, base, findings)
        if not findings:
            health = {"ran": False, "note": "not run (--no-health-diff or --list)"}
        _say(_health_text(health, touched))
    instance_extra: dict[str, str] = {}
    if narrow and touched is not None:
        ids_file = out / "health" / "touched.txt"
        instance_extra = {name: str(ids_file) for name in _INSTANCE_TESTS.values()}
        selection_note += (
            f"; per-instance L1 and L3: the {len(touched)} catalog instance(s) "
            "whose IR the change touched"
            if touched
            else "; per-instance L1 and L3: none (the change touched no catalog "
            "instance's IR)"
        )
    elif narrow:
        selection_note += (
            "; per-instance L1 and L3: every instance (changed ids unknown"
            + (
                f": {absent['kernel health']} is not in this tree)"
                if "kernel health" in absent
                else ")"
            )
        )

    unselected_files = sorted(
        conv - set().union(*(e.files for e in entries)) if entries else conv
    )
    # A file with a pending record is known to be registered elsewhere or
    # later (a conditional entry, a lane); one without is a gap.
    unregistered = [f for f in unselected_files if f not in _pending_files()]
    unselected_files = [f for f in unselected_files if f not in unregistered]
    gpu_available = bool(devices) and bool(pre["arches"])
    if not gpu_available:
        skipped_gpu = sorted({e.name for e in planned if e.gpu})
        planned = [e for e in planned if not e.gpu]
        if skipped_gpu:
            not_proven.append(f"GPU entries (no GPU here): {', '.join(skipped_gpu)}")

    _say(f"\n== plan ({label_note}) ==")
    for file in unregistered:
        _say(f"!!! {file}: {UNREGISTERED}")
    collected = collect(planned, out, devices[0] if devices else None, instance_extra)
    selections = {key: c.selected for key, c in collected.items()}
    if args.size == "smoke":
        selections = {
            key: [n for n in nodes if matches_prefix(n, scope.smoke_prefixes)]
            for key, nodes in selections.items()
        }
    kept, dropped = deduplicate(selections, planned)
    entry_of = {node: key[0] for key, nodes in kept.items() for node in nodes}
    for entry in sorted(planned, key=lambda e: (e.gpu, e.name)):
        key = (entry.name, entry.root)
        result = collected[key]
        _say(
            f"  {'gpu ' if entry.gpu else 'host'} {entry.tier or '-':13} {entry.name}"
            f" [{entry.root}]: {len(kept[key])} tests"
            + (f" ({dropped[key]} run by another entry)" if dropped[key] else "")
            + (
                f"; COLLECTION FAILED rc={result.code}, see {result.log}"
                if result.code not in (0, _NO_TESTS)
                else ""
            )
        )
    natives = sorted(
        o.name for o in others if args.size == "full" or o.tier in TIERS[:2]
    )
    if natives:
        not_proven.append(
            f"{len(natives)} native conv programs (not pytest; run them with "
            f"`ctest -R conv` in a provider build): {', '.join(natives)}"
        )
    if args.size == "full":
        universe = set().union(*(c.universe for c in collected.values()))
        unselected = sorted(
            universe - set().union(*(c.selected for c in collected.values()))
        )
        if unselected:
            not_proven.append(
                f"{len(unselected)} tests no entry selects (a registration gap), "
                f"e.g. {', '.join(unselected[:3])}"
            )
    for file in unselected_files:
        not_proven.append(
            f"{file}: no registered entry selects it in this configuration"
        )
    if args.list:
        for item in not_proven:
            _say(f"not proven: {item}")
        return 0

    # Group the entries that can share processes; GPU groups go to devices.
    groups: dict[tuple, list[str]] = defaultdict(list)
    group_entry: dict[tuple, Entry] = {}
    for entry in planned:
        key = group_key(entry)
        groups[key] += kept[(entry.name, entry.root)]
        group_entry.setdefault(key, entry)
    groups = {k: v for k, v in groups.items() if v}
    jobs = args.jobs or min(48, available_cpus())
    records = out / "records"
    times = out / "times"
    logs = out / "logs"
    for directory in (records, times, logs, out / "nodeids"):
        directory.mkdir(parents=True, exist_ok=True)
    base_extra = {
        **instance_extra,
        RECORDS_DIR_ENV: str(records),
        TIMES_DIR_ENV: str(times),
        "PYTEST_PLUGINS": _PLUGINS,
    }
    cache_extra = {}
    if args.cache:
        cache_extra = {
            _CACHE_ENV: args.cache,
            _CACHE_STATS_ENV: str(out / "hsaco_cache"),
            "PYTEST_PLUGINS": f"{_PLUGINS},{_CACHE_PLUGIN}",
        }

    host_processes: list[_Process] = []
    gpu_queues: dict[str, list[_Process]] = {d: [] for d in devices}
    for index, (key, nodes) in enumerate(
        sorted(groups.items(), key=lambda kv: (kv[0][1], -len(kv[1])))
    ):
        entry = group_entry[key]
        node_file = out / "nodeids" / f"group-{index:02d}.txt"
        node_file.write_text(
            "\n".join(_root_relative(entry, n) for n in nodes) + "\n", encoding="utf-8"
        )
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            *entry.options,
        ]
        environment_extra = {**base_extra, **cache_extra, **dict(entry.environment)}
        if not entry.gpu:
            # Host groups run side by side and their test costs differ by
            # orders of magnitude, so each may use every job, two tests per
            # worker at least; a small group finishes early and frees its CPUs.
            workers = max(1, min(jobs, len(nodes) // 2))
            command += [
                "-p",
                "rocke.tests.ctest_workers",
                "--rocke-workers",
                str(workers),
            ]
            if devices:
                environment_extra["HIP_VISIBLE_DEVICES"] = devices[0]
            host_processes.append(
                _Process(
                    f"host group {index} ({workers} workers, {len(nodes)} tests)",
                    command + [f"@{node_file}"],
                    _ROOTS[entry.root],
                    _environment_for(environment_extra, args.size),
                    logs / f"group-{index:02d}-host.log",
                )
            )
            continue
        for shard, device in enumerate(devices):
            shard_extra = {
                **environment_extra,
                "HIP_VISIBLE_DEVICES": device,
                "ROCKE_TEST_SHARD": f"{shard}/{len(devices)}",
            }
            gpu_queues[device].append(
                _Process(
                    f"gpu group {index} shard {shard}/{len(devices)} on device {device}",
                    command + [f"@{node_file}"],
                    _ROOTS[entry.root],
                    _environment_for(shard_extra, args.size),
                    logs / f"group-{index:02d}-gpu-shard{shard}.log",
                )
            )

    total = sum(len(v) for v in groups.values())
    _say(
        f"\n== run: {total} tests; {len(host_processes)} host process(es) with "
        f"{jobs} workers, {sum(len(q) for q in gpu_queues.values())} GPU process(es) "
        f"on {len(devices)} device(s) =="
    )
    forecast: dict | None = None
    forecast_thread = None
    if args.forecast:
        forecast_result: dict = {}
        forecast_thread = threading.Thread(
            target=lambda: forecast_result.update(
                _forecast(out, args.install, args.base_install, base)
            )
        )
        forecast_thread.start()
    finished: list[_Process] = []
    lock = threading.Lock()

    def run_queue(queue: list[_Process]) -> None:
        for process in queue:
            _run(process)
            with lock:
                finished.append(process)
                _say(
                    f"  done rc={process.code} {process.seconds:7.1f}s {process.label}"
                )

    run_started = time.monotonic()
    threads = [
        threading.Thread(target=run_queue, args=([p],)) for p in host_processes
    ] + [
        threading.Thread(target=run_queue, args=(q,)) for q in gpu_queues.values() if q
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    run_wall = time.monotonic() - run_started
    if forecast_thread is not None:
        forecast_thread.join()
        forecast = forecast_result

    # Outcomes.
    selected = [n for nodes in groups.values() for n in nodes]
    results = outcomes(read_run_records(records), _to_node_id, selected)
    seconds, ended_in = test_seconds(times)
    local = pre["arches"]
    patterns = scope.expected_skip_patterns(pre)
    skip_results = results
    if instance_extra and not touched:
        # The change touched no instance: the per-instance cases have none
        # to run (an empty parameter set skips), as they should.
        idle = idle_instance_skips(results)
        skip_results = {n: o for n, o in results.items() if n not in idle}
        if idle:
            not_proven.append(
                f"{len(idle)} per-instance case(s) with no instance to run: the "
                "change touched no catalog instance's IR"
            )
    groups_of_skips = skip_groups(skip_results, local, patterns)
    counts = entry_counts(results, entry_of)
    planned_files = set().union(*(e.files for e in planned)) if planned else set()
    flags = file_flags(results, planned_files, local, patterns)
    if instance_extra and not touched:
        # The change touched no instance: these select nothing, as they should.
        for flag in ("no tests", "all skipped"):
            flags[flag] = [f for f in flags[flag] if f not in _INSTANCE_TESTS]
    # The tests a process was running when it ended first: among the
    # unfinished ones they are the cause, the others never started.
    failures = [
        {
            "node_id": n,
            "state": (
                "ended its process (time limit or crash)" if n in ended_in else o.state
            ),
            "entry": entry_of.get(n, "?"),
        }
        for n, o in sorted(
            results.items(), key=lambda kv: (kv[0] not in ended_in, kv[0])
        )
        if o.state in FAILED_STATES
    ]
    broken_processes = [
        {"label": p.label, "code": p.code, "log": str(p.log)}
        for p in finished
        if p.code not in (0, 1, _NO_TESTS)
    ]
    for key, result in collected.items():
        if result.code not in (0, _NO_TESTS):
            broken_processes.append(
                {"label": f"collect {key[0]}", "code": result.code, "log": result.log}
            )
    totals = Counter(o.state for o in results.values())
    # Distinct tests the entries' filters leave out: one an entry deselects
    # and another runs is not counted.
    universe = set().union(*(c.universe for c in collected.values()))
    chosen = set().union(*(c.selected for c in collected.values()))
    totals["deselected"] = len(universe - chosen)
    exhaustive_left = len(
        {
            node
            for c in collected.values()
            for node, reason in c.deselected.items()
            if _deselected_as_exhaustive(reason)
        }
        - chosen
    )
    if args.size != "full" and exhaustive_left:
        not_proven.append(
            f"{exhaustive_left} exhaustive tests the selected entries deselect "
            "(run `conv_check.py full`)"
        )
    if args.size != "full":
        comprehensive_only = sorted(
            {
                e.name
                for e in entries
                if e.tier not in ("quick", "standard", "comprehensive")
            }
        )
        if comprehensive_only:
            not_proven.append(
                f"entries no CI tier runs: {', '.join(comprehensive_only)}"
            )
    by_class: dict[str, list[dict]] = defaultdict(list)
    for group in groups_of_skips:
        if group["expected"]:
            by_class[group["group"]].append(group)
    for name, members in sorted(by_class.items()):
        members.sort(key=lambda g: -g["count"])
        not_proven.append(
            f"{sum(g['count'] for g in members)} tests skipped as {name}, e.g. "
            f"{members[0]['reason'][:140]!r}"
            + (f" and {len(members) - 1} other reasons" if len(members) > 1 else "")
        )
    if flags["needs another arch"]:
        not_proven.append(
            f"{len(flags['needs another arch'])} files whose every selected test "
            "needs another GPU arch (listed in summary.json)"
        )
    for flag in ("no tests", "all skipped"):
        for file in flags[flag]:
            not_proven.append(f"{file}: {flag.upper()}")
    if args.size == "smoke":
        for case in scope.smoke_numeric:
            if case.arches and not set(case.arches) & set(local):
                not_proven.append(
                    f"smoke family {case.family}: needs {', '.join(case.arches)}"
                )
        covered = {
            a
            for case in scope.smoke_numeric
            if set(case.arches) & set(local)
            for a in case.algorithms
        }
        for arch in local:
            for direction, algorithms in pre["families"].get(arch, {}).items():
                uncovered = [a for a in algorithms if a not in covered]
                if uncovered:
                    not_proven.append(
                        f"{arch} {direction} families with no smoke case: {', '.join(uncovered)} (run gate)"
                    )
    if not pre["engine_modules"]:
        not_proven.append(
            "C++ engine Python modules not importable: byte-identity and differential cases"
        )

    if pre["compiler"] and not pre["compiler"]["blessed"]:
        not_proven.append(
            "the health budgets under the compiler they are blessed for (this run: "
            f"{compiler_note(pre['compiler'])}; `{pre['compiler']['fix']}`)"
        )
    # smoke runs no per-instance case: there is nothing to count.
    launched = (
        None
        if "coverage map" in absent or args.size == "smoke"
        else _instances_launched(records, local, not_proven)
    )
    cache = _cache_totals(out / "hsaco_cache") if args.cache else None
    unexpected = [g for g in groups_of_skips if not g["expected"]]
    static = static_checks_not_run(results, pre)
    flagged = flags["no tests"] or flags["all skipped"] or unregistered or static
    failed = bool(failures or broken_processes)
    forecast_red = bool(forecast and forecast.get("ran") and forecast["introduced"])
    forecast_missing = bool(forecast is not None and not forecast.get("ran"))
    # A forecast asked for and not given is a check that did not run.
    verdict = (
        "RED"
        if failed
        or forecast_red
        or forecast_missing
        or (unexpected and not args.allow_unexpected_skips)
        else ("GREEN" if not unexpected and not flagged else "GREEN with warnings")
    )
    per_entry = {}
    for entry in planned:
        key = (entry.name, entry.root)
        c = counts.get(entry.name, Counter())
        per_entry.setdefault(
            entry.name,
            {
                "tier": entry.tier,
                "gpu": entry.gpu,
                "duplicates": 0,
                "deselected": 0,
                "seconds": 0.0,
                **{s: 0 for s in ("passed", "failed", "error", "skipped")},
            },
        )
        row = per_entry[entry.name]
        row["duplicates"] += dropped.get(key, 0)
        row["deselected"] += len(collected[key].deselected)
    for name, c in counts.items():
        if name in per_entry:
            for state, count in c.items():
                per_entry[name][state] = per_entry[name].get(state, 0) + count
    for node, s in seconds.items():
        if entry_of.get(node) in per_entry:
            per_entry[entry_of[node]]["seconds"] += s
    for row in per_entry.values():
        row["seconds"] = round(row["seconds"], 1)

    gpus = Counter(a or "unknown" for a in pre["devices"].values())
    summary = {
        "size": args.size,
        "verdict": verdict,
        **revision,
        "base": {"commit": base, "how": base_note} if base else None,
        "date": datetime.date.today().isoformat(),
        "platform": {
            "host": f"{host_platform.system()} {host_platform.machine()}",
            "gpus": dict(gpus),
            "devices": pre["devices"],
            # Unnamed without the kernel health tool, which names it.
            **({} if "kernel health" in absent else {"compiler": pre["compiler"]}),
        },
        "preflight": pre,
        "selection": selection_note,
        "totals": dict(totals),
        "per_entry": per_entry,
        "failures": failures,
        "broken_processes": broken_processes,
        "skip_groups": groups_of_skips,
        "file_flags": flags,
        "not_proven": not_proven,
        "unregistered_files": unregistered,
        "static_checks_not_run": static,
        "instances_launched": launched,
        "instances_launched_note": (
            "not counted: smoke runs no per-instance check (gate does)"
            if args.size == "smoke"
            else None
        ),
        "health_diff": health,
        "changed_instances": (
            {"count": len(touched), "ids_file": str(out / "health" / "touched.txt")}
            if touched is not None
            else None
        ),
        "cache": cache,
        "forecast": forecast,
        "absent_tools": {name: absent[name] for name in sorted(absent)},
        "durations": {
            "wall_s": round(time.monotonic() - started, 1),
            "run_wall_s": round(run_wall, 1),
            "process_sum_s": round(sum(p.seconds for p in finished), 1),
            "test_sum_s": round(sum(seconds.values()), 1),
            "processes": [
                {
                    "label": p.label,
                    "code": p.code,
                    "seconds": round(p.seconds, 1),
                    "log": str(p.log),
                }
                for p in finished
            ],
        },
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8"
    )
    block = attestation(summary)
    (out / "attestation.md").write_text(block + "\n", encoding="utf-8")

    _say("\n== result ==")
    _say(f"tests: {dict(totals)}")
    _say(
        f"wall {summary['durations']['wall_s']:.0f} s (tests {run_wall:.0f} s); "
        f"sum of process times {summary['durations']['process_sum_s']:.0f} s"
    )
    for failure in failures[:50]:
        _say(f"FAILED {failure['node_id']} ({failure['state']}, {failure['entry']})")
    for broken in broken_processes:
        _say(f"PROCESS FAILED rc={broken['code']} {broken['label']}: {broken['log']}")
    for group in groups_of_skips:
        tag = "expected" if group["expected"] else "UNEXPECTED"
        _say(
            f"skip {tag:10} {group['count']:5} [{group['group']}] {group['reason'][:150]}"
        )
        if not group["expected"] and group["examples"]:
            _say(f"     e.g. {group['examples'][0]}")
    if unexpected:
        _say(
            UNEXPECTED_SKIPS
            + (" (this run allows them)" if args.allow_unexpected_skips else "")
        )
    for flag in ("no tests", "all skipped"):
        for file in flags[flag]:
            _say(f"!!! {flag.upper()}: {file}")
    for file in unregistered:
        _say(f"!!! {file}: {UNREGISTERED}")
    if static:
        _say(f"!!! {static['text']}")
        _say(f"    fix: {static['fix']}")
    regressions = [
        f"{f['name']} {f['count']}"
        for f in (health or {}).get("findings", ())
        if f["class"] == "regression"
    ]
    if regressions:
        _say(
            f"!!! KERNEL HEALTH REGRESSIONS: {', '.join(regressions)} "
            f"(see {health['markdown']})"
        )
    if forecast_red:
        _say(
            f"!!! CI FORECAST: {forecast['introduced']} finding(s) introduced "
            f"(see {forecast['log']})"
        )
    if forecast_missing:
        _say(f"!!! CI FORECAST did not run: {forecast['note']}")
    if cache:
        _say(
            f"compile cache: {cache['hits']} hits, {cache['misses']} misses of "
            f"{cache['requests']} requests in {cache['processes']} process(es)"
        )
    _say(f"\nsummary: {out / 'summary.json'}\n")
    _say(block)
    return 1 if verdict == "RED" else 0


def test_seconds(times: Path) -> tuple[dict[str, float], set[str]]:
    """From the timing plugin's files (one per pytest process): each test's
    seconds, and the tests a process started and never finished, the one
    it was running when it ended."""
    seconds: dict[str, float] = defaultdict(float)
    ended_in: set[str] = set()
    for path in times.glob("*.jsonl"):
        started: list[str] = []
        finished: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            node = _to_node_id(row["file"], row["node"])
            if row.get("started"):
                started.append(node)
            else:
                finished.add(node)
                seconds[node] += row["seconds"]
        ended_in.update(node for node in started if node not in finished)
    return seconds, ended_in


# The per-instance static check (L1): its cases read code objects with the
# LLVM tools.
_STATIC_CHECK = "library/tests/test_conv_instance_health.py"


def static_checks_not_run(results: dict, pre: dict) -> dict | None:
    """When LLVM tools are missing and tests skipped for it: how many, how
    many of them are per-instance static checks (L1), and the fix; else
    None. The run does not prove what they check, whatever else passed."""
    missing = [tool for tool, found in pre["tools"].items() if not found["path"]]
    if not missing:
        return None
    skipped = [
        node
        for node, outcome in results.items()
        if outcome.state == "skipped" and any(t in outcome.reason for t in missing)
    ]
    if not skipped:
        return None
    instances = sum(node.startswith(_STATIC_CHECK + "::") for node in skipped)
    searched = pre.get("tools_located", {}).get("searched") or ["PATH"]
    return {
        "missing": missing,
        "skipped": len(skipped),
        "per_instance": instances,
        "text": (
            f"static checks did NOT run: {len(skipped)} tests skipped because "
            f"{', '.join(missing)} cannot be found"
            + (
                f", {instances} of them the per-instance static checks (L1)"
                if instances
                else ""
            )
            + f" (searched {', '.join(searched)})"
        ),
        "fix": pre["tools"][missing[0]]["fix"],
    }


def idle_instance_skips(results: dict) -> set[str]:
    """The skipped cases of the per-instance tests: with no instance selected
    (a change that touched none), they are the empty parameter sets."""
    return {
        node
        for node, outcome in results.items()
        if outcome.state == "skipped" and node.split("::", 1)[0] in _INSTANCE_TESTS
    }


def _deselected_as_exhaustive(reason: str) -> bool:
    """Whether a deselection reason says the exhaustive marker removed the
    test (the run records declare the marker's lane then)."""
    try:
        return TICKET_LANE in lanes_waited_for(reason)
    except ValueError:
        return False


def _environment_for(extra: dict[str, str], size: str) -> dict[str, str]:
    environment = _child_environment(extra)
    if size == "full":
        for name in _CACHE_ENVS:
            environment.pop(name, None)
    return environment


def _forecast(
    out: Path, install: str | None, base_install: str | None, base: str | None
) -> dict:
    """Run ``tools/ci_forecast.py`` against ``install``: how many findings
    the change introduces and how many the base has, and its exit status."""
    absent = _absent_tools()
    if "CI forecast" in absent:
        return {"ran": False, "note": _not_in_tree(absent, "CI forecast")}
    if not install:
        return {
            "ran": False,
            "note": "not run: the forecast needs a provider install of this tree "
            "(build and install the provider, BUILDING.md, then pass --install "
            "<prefix>; --base-install <prefix> of the base judges the base exactly)",
        }
    report = out / "forecast.json"
    command = [sys.executable, str(_FORECAST_TOOL), "--install", install]
    command += ["--json", str(report)]
    if base_install:
        command += ["--base-install", base_install]
    if base:
        command += ["--base", base]
    process = _run(
        _Process(
            "forecast",
            command,
            _ROCKE,
            _child_environment(),
            out / "logs" / "forecast.log",
        )
    )
    try:
        # 0 and 1 are its verdicts; any other status, a forecast that could
        # not run (2: an install of another tree, for one).
        if process.code not in (0, 1):
            raise ValueError(process.code)
        data = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        lines = process.log.read_text(encoding="utf-8", errors="replace").split("\n")
        reason = next((line.strip() for line in reversed(lines) if line.strip()), "")
        return {
            "ran": False,
            "note": f"could not run (exit status {process.code}: {reason}; see "
            f"{process.log}); an install that is not of this work tree is "
            "refused: build and install the provider again (BUILDING.md)",
            "log": str(process.log),
        }
    introduced = data.get("introduced", [])
    return {
        "ran": True,
        "exit_status": data.get("exit_status", process.code),
        "introduced": len(introduced),
        "already_on_base": len(data.get("already_on_base", [])),
        "base_comparison": data.get("base_comparison"),
        "shown": [str(f.get("key") or f.get("text")) for f in introduced[:5]],
        "json": str(report),
        "log": str(process.log),
    }


def health_diff(out: Path, base: str, findings: bool) -> tuple[dict, list[str] | None]:
    """``conv_health diff --changed-only`` against ``base`` into
    ``<out>/health`` (``findings`` False: only ``conv_health changed``):
    the summary of its findings and the ids of the instances whose IR the
    change touched (None when the tool failed)."""
    folder = out / "health"
    folder.mkdir(parents=True, exist_ok=True)
    touched = folder / "touched.txt"
    markdown, document = folder / "diff.md", folder / "diff.json"
    if findings:
        command = [*_HEALTH, "diff", "--base", base, "--changed-only"]
        command += ["--format", "md", "--fail-on", "none", "-o", str(markdown)]
        command += ["--json", str(document), "--touched", str(touched)]
    else:
        command = [*_HEALTH, "changed", "--base", base, "-o", str(touched)]
    process = _run(
        _Process(
            "kernel health",
            command,
            _LIBRARY,
            _child_environment(),
            out / "logs" / "health.log",
        )
    )
    result = {
        "ran": False,
        "base": base,
        "seconds": round(process.seconds, 1),
        "log": str(process.log),
    }
    if process.code != 0 or not touched.is_file():
        try:
            lines = process.log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            lines = ""
        reason = next(
            (line.strip() for line in reversed(lines.split("\n")) if line.strip()), ""
        )
        result["note"] = (
            f"FAILED (exit status {process.code}: {reason[:300]}; see {process.log})"
        )
        return result, None
    ids = [line for line in touched.read_text(encoding="utf-8").split() if line]
    result["touched"] = len(ids)
    if findings:
        result.update(
            ran=True,
            findings=health_findings(json.loads(document.read_text(encoding="utf-8"))),
            markdown=str(markdown),
            json=str(document),
        )
    return result, ids


def _pending_files() -> set[str]:
    """The test files a ``rocke.tests.pending_lanes`` record names."""
    from rocke.tests.pending_lanes import PENDING

    return {record.path for record in PENDING}


def _health_text(health: dict, touched: list[str] | None) -> str:
    if health.get("ran"):
        shown = ", ".join(
            f"{f['name']} {f['count']} ({f['class']})" for f in health["findings"]
        )
        return (
            f"health diff against {health['base'][:12]} ({health['seconds']:.0f} s): "
            f"IR of {health['touched']} catalog instance(s) changed; "
            f"findings: {shown or 'none'}; {health['markdown']}"
        )
    text = f"health diff: {health.get('note', 'not run')}"
    if touched is not None:
        text += f"; IR of {len(touched)} catalog instance(s) changed"
    return text


def _instances_launched(
    records: Path, arches: list[str], not_proven: list[str]
) -> dict | None:
    """Per local arch and direction, ``[launched individually, shipped]``
    catalog instances, from the kernel records of the run (in a child
    process, which has the library's packages first on its path)."""
    code = (
        "import json, sys\n"
        "from tests.conv_coverage import instances_launched\n"
        "print(json.dumps(instances_launched([sys.argv[1]])))\n"
    )
    try:
        found = subprocess.run(
            [sys.executable, "-c", code, str(records)],
            cwd=str(_LIBRARY),
            env=_child_environment(),
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        ).stdout
        launched = json.loads(found)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", "") or str(error)
        not_proven.append(
            "which catalog instances were launched: "
            + (detail.strip().splitlines() or ["unknown error"])[-1]
        )
        return None
    return {arch: launched.get(arch, {}) for arch in arches} or None


def _cache_totals(folder: Path) -> dict:
    """The compile-cache counters every test session of the run wrote."""
    total = Counter()
    for path in folder.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        total.update({k: v for k, v in data.items() if isinstance(v, (int, float))})
    return {
        "requests": int(total["requests"]),
        "hits": int(total["hits"]),
        "misses": int(total["misses"]),
        "compile_s": round(total["compile_seconds"], 1),
        "processes": int(total["processes"]),
        "sessions": len(list(folder.glob("*.json"))),
    }


if __name__ == "__main__":
    for _signal in (signal.SIGINT, signal.SIGTERM):
        signal.signal(_signal, _stop_children)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt as interrupt:
        number = interrupt.args[0] if interrupt.args else signal.SIGINT
        _say(
            "\nconv_check: interrupted; its test processes were stopped and no "
            "verdict was written"
        )
        raise SystemExit(128 + int(number)) from None
