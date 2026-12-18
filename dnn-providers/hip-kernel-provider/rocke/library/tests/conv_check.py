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

``--cache DIR`` exports ``ROCKE_HSACO_CACHE=DIR`` to the test processes (a
compile cache, when the tree has one; ``full`` always compiles cold).
``--forecast`` runs ``rocke/tools/ci_forecast.py --json`` when that tool
exists and carries its verdict into the summary.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import json
import os
import platform as host_platform
import shutil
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
    attestation,
    entry_counts,
    file_flags,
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


# ------------------------------------------------------------------ helpers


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


def preflight(devices: list[str], cache: str | None, size: str) -> dict:
    """What this machine can prove, before anything runs."""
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
                hint = "put the ROCm LLVM bin directory (<rocm>/lib/llvm/bin) on PATH"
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
        "reference_bundles": bundles,
        "caches": caches,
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
        _say(f"tools: MISSING {', '.join(missing)}")
        _say(
            "  ISA and object-inspection cases skip as build-variant"
            + (
                f"; these entries require the tools and FAIL instead: {', '.join(requiring)}"
                if requiring
                else ""
            )
        )
        _say(f"  fix: {pre['tools'][missing[0]]['fix']}")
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


def _run(process: _Process, timeout: float | None = None) -> _Process:
    started = time.monotonic()
    with process.log.open("w", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(process.command) + "\n")
        stream.flush()
        try:
            process.code = subprocess.run(
                process.command,
                cwd=str(process.cwd),
                env=process.environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            stream.write(f"\nTIMEOUT after {timeout:g} s\n")
            process.code = 124
    process.seconds = time.monotonic() - started
    return process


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


def collect(entries: list[Entry], out: Path, device: str | None) -> dict:
    """Each entry's selection, collected in its own pytest process (all at
    once), from the run records."""
    extra = {RECORDS_DIR_ENV: "", "PYTEST_PLUGINS": "rocke.tests.run_records"}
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


def _closures(files: set[str]) -> dict[str, set[str]]:
    """Each test file's import closure, rocke-relative (in parallel)."""
    roots = [_LIBRARY, _PLATFORM_PYTHON, _LIBRARY / "tests"]
    ordered = sorted(files)
    with concurrent.futures.ProcessPoolExecutor(min(32, available_cpus())) as pool:
        return dict(pool.map(_closure_job, ordered, [roots] * len(ordered)))


def _closure_job(file: str, roots: list[Path]) -> tuple[str, set[str]]:
    from rocke.tests.import_closure import script_import_closure

    closure = script_import_closure(_ROCKE / file, roots)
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
        help="only the tests the diff against BASE affects (default BASE: the "
        "merge-base with the upstream branch)",
    )
    parser.add_argument(
        "--cache", default=None, help=f"export {_CACHE_ENV}=DIR to the tests"
    )
    parser.add_argument(
        "--forecast",
        action="store_true",
        help="run tools/ci_forecast.py --json when it exists and record its verdict",
    )
    parser.add_argument("--allow-unexpected-skips", action="store_true")
    parser.add_argument(
        "--list", action="store_true", help="print the plan, run nothing"
    )
    return parser


def _base_for_changed(requested: str) -> str:
    if requested:
        return requested
    upstream = _git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}")
    if not upstream:
        raise SystemExit(
            "--changed: this branch has no upstream; name the base, e.g. "
            "--changed origin/develop"
        )
    base = _git("merge-base", "HEAD", upstream)
    if not base:
        raise SystemExit(f"--changed: no merge-base of HEAD and {upstream}")
    return base


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    started = time.monotonic()
    out = (
        Path(args.out)
        if args.out
        else Path(tempfile.mkdtemp(prefix="rocke-conv-check-"))
    )
    out.mkdir(parents=True, exist_ok=True)
    _say(f"conv_check {args.size}: run folder {out}")
    if args.size == "full" and args.cache:
        _say("full compiles cold: --cache is ignored")
        args.cache = None
    scope = load_scope()
    devices = _resolve_devices(args.devices)
    entries, others, conv, label_note = registration(out / "registration", scope)
    pre = preflight(devices, args.cache, args.size)
    _print_preflight(pre, entries)

    not_proven: list[str] = []
    selection_note = f"{args.size}: registered conv entries"
    planned = entries_for_size(entries, args.size)
    if args.size == "smoke":
        smoke_files = {p.split("::", 1)[0] for p in scope.smoke_prefixes}
        planned = restrict_entries(planned, smoke_files)
        selection_note = "smoke: the gate selection cut to conv_check_scope.json smoke"
    if args.changed is not None:
        base = _base_for_changed(args.changed)
        changed = changed_paths(base, _ROCKE)
        closures = _closures(conv) if any(p.endswith(".py") for p in changed) else {}
        affected, unmapped = affected_files(changed, conv, closures)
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

    unselected_files = sorted(
        conv - set().union(*(e.files for e in entries)) if entries else conv
    )
    gpu_available = bool(devices) and bool(pre["arches"])
    if not gpu_available:
        skipped_gpu = sorted({e.name for e in planned if e.gpu})
        planned = [e for e in planned if not e.gpu]
        if skipped_gpu:
            not_proven.append(f"GPU entries (no GPU here): {', '.join(skipped_gpu)}")

    _say(f"\n== plan ({label_note}) ==")
    collected = collect(planned, out, devices[0] if devices else None)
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
        RECORDS_DIR_ENV: str(records),
        TIMES_DIR_ENV: str(times),
        "PYTEST_PLUGINS": _PLUGINS,
    }
    for name in _CACHE_ENVS:
        base_extra.pop(name, None)
    cache_extra = {_CACHE_ENV: args.cache} if args.cache else {}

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

    # Outcomes.
    selected = [n for nodes in groups.values() for n in nodes]
    results = outcomes(read_run_records(records), _to_node_id, selected)
    seconds: dict[str, float] = defaultdict(float)
    for path in times.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                seconds[_to_node_id(row["file"], row["node"])] += row["seconds"]
    local = pre["arches"]
    patterns = scope.expected_skip_patterns(pre)
    groups_of_skips = skip_groups(results, local, patterns)
    counts = entry_counts(results, entry_of)
    planned_files = set().union(*(e.files for e in planned)) if planned else set()
    flags = file_flags(results, planned_files, local, patterns)
    failures = [
        {"node_id": n, "state": o.state, "entry": entry_of.get(n, "?")}
        for n, o in sorted(results.items())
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

    forecast = None
    if args.forecast:
        forecast = _forecast(out)
    unexpected = [g for g in groups_of_skips if not g["expected"]]
    flagged = flags["no tests"] or flags["all skipped"]
    failed = bool(failures or broken_processes)
    verdict = (
        "RED"
        if failed or (unexpected and not args.allow_unexpected_skips)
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
        "commit": _git("rev-parse", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--", ".")),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "date": datetime.date.today().isoformat(),
        "platform": {
            "host": f"{host_platform.system()} {host_platform.machine()}",
            "gpus": dict(gpus),
            "devices": pre["devices"],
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
        "forecast": forecast,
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
    for flag in ("no tests", "all skipped"):
        for file in flags[flag]:
            _say(f"!!! {flag.upper()}: {file}")
    _say(f"\nsummary: {out / 'summary.json'}\n")
    _say(block)
    return 1 if verdict == "RED" else 0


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


def _forecast(out: Path) -> str:
    if not _FORECAST_TOOL.is_file():
        return "not run: tools/ci_forecast.py is not in this tree"
    report = out / "forecast.json"
    _run(
        _Process(
            "forecast",
            [sys.executable, str(_FORECAST_TOOL), "--json", str(report)],
            _ROCKE,
            _child_environment(),
            out / "logs" / "forecast.log",
        )
    )
    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"no verdict (see {out / 'logs' / 'forecast.log'})"
    verdict = data.get("verdict", "unknown") if isinstance(data, dict) else "unknown"
    return str(verdict)


if __name__ == "__main__":
    raise SystemExit(main())
