# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Which kernels each test built, compiled and launched, for the conv coverage
map (``tests/conv_coverage.py evidence``).

A pytest plugin that ``tests/conftest.py`` registers when
``ROCKE_RUN_RECORDS_DIR`` names a directory, the variable of the run records
(``rocke.tests.run_records``); unset, nothing is imported or patched. Each
process (a pytest process, a worker of ``rocke.tests.ctest_workers``, a process
forked from either) appends JSON lines to a file of its own under
``<ROCKE_RUN_RECORDS_DIR>/conv_kernels/``, a subdirectory so that the run
records' reader, which reads the directory's own ``*.jsonl``, never sees them.

It watches three places, none of which changes what a kernel is:

- **built**: every ``rocke.core.ir.IRBuilder`` (each kernel starts as one). The
  frames that called it say what the kernel is: a conv
  :class:`~kernels.conv.kernel_identity.KernelIdentity` held by any of them
  (an AOT job, a dispatch instance, a packaged spec) names the exact instance;
  else the innermost ``variant`` string of a frame (the direct variant of
  ``select_direct_kernel_builder`` and of most direct tests) names the family,
  which the map checks against its families; else the library ``build_*``
  function and its ``spec`` do. The frames are
  read, never written, and nothing is stored on the kernel, so its IR is the
  same as without the plugin.
- **compiled**: each ``compile_kernel`` call of the test, through the
  watching compiler of ``rocke.helpers.compile.use_compiler``, which hands the
  call on unchanged. Calls on threads the test starts, and in other processes,
  are not seen; their launches still are.
- **launched**: every launch through ``rocke.runtime.hip_module.Runtime``
  (``launch``, ``launch_blocking``, ``launch_kernelparams`` and the launches
  ``prepare_launch`` returns; every launcher of the runtime goes through
  them), named by the kernel name its function handle was looked up by. A
  launch counts once per test and kernel.

Lines (``t`` is the test, ``<file>::<node>`` with the file's absolute path,
"/"-separated; ``""`` outside any test):

- ``{"e": "process", "pid", "os", "host", "commit"}``: first in every file;
- ``{"e": "built", "t", "k", ...}``: ``k`` the kernel name, and what the frames
  said (:func:`describe_build`);
- ``{"e": "compiled", "t", "k", "isa"}`` and ``{"e": "launched", "t", "k",
  "arch"}`` (``arch`` the device's);
- ``{"e": "outcome", "t", "r"}``: how the test ended (``passed``, ``failed``,
  ``skipped``, ``error``).
"""

from __future__ import annotations

import functools
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest

__all__ = [
    "KERNEL_RECORDS_SUBDIR",
    "KernelRecorder",
    "describe_build",
    "register",
]

# The subdirectory of ROCKE_RUN_RECORDS_DIR the plugin writes into.
KERNEL_RECORDS_SUBDIR = "conv_kernels"
_RECORDS_DIR_ENV = "ROCKE_RUN_RECORDS_DIR"
# The Runtime methods that launch a kernel handle (prepare_launch returns a
# launch for later and is wrapped apart).
_LAUNCHES = ("launch", "launch_blocking", "launch_kernelparams")
# Frames of these packages are the test runner's, not the code under test.
_RUNNER_PACKAGES = ("_pytest", "pluggy")


class _Writer:
    """Appends lines to this process's file; a forked child opens its own."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        self._pid = -1
        self._out = None
        self._lock = threading.Lock()
        self._seen: set[tuple[str, str, str]] = set()
        self.test = ""

    def _file(self):
        if self._pid != os.getpid():
            self._pid = os.getpid()
            self._seen = set()
            self._directory.mkdir(parents=True, exist_ok=True)
            name = f"{self._pid}-{uuid.uuid4().hex}.jsonl"
            # Line-buffered: a process a time limit ends keeps what it wrote.
            self._out = (self._directory / name).open(
                "a", encoding="utf-8", buffering=1
            )
            self._out.write(json.dumps(_process_line()) + "\n")
        return self._out

    def write(self, event: str, once: str = "", **fields: Any) -> None:
        """Write one line; with ``once``, only the first of ``(test, event,
        once)``."""
        with self._lock:
            out = self._file()
            if once:
                key = (self.test, event, once)
                if key in self._seen:
                    return
                self._seen.add(key)
            out.write(json.dumps({"e": event, "t": self.test, **fields}) + "\n")


def _process_line() -> dict:
    return {
        "e": "process",
        "pid": os.getpid(),
        "os": sys.platform,
        "host": platform.node(),
        "commit": _commit(),
    }


@functools.cache
def _commit() -> str:
    """The checkout's commit, or "" outside a git checkout."""
    git = shutil.which("git")
    if git is None:
        return ""
    found = subprocess.run(
        [git, "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return found.stdout.strip() if found.returncode == 0 else ""


def _identity_of(value: object):
    """The conv ``KernelIdentity`` ``value`` is or holds, or None."""
    from kernels.conv.kernel_identity import KernelIdentity

    if isinstance(value, KernelIdentity):
        return value
    held = getattr(type(value), "identity", None)
    if held is None:
        return None
    try:
        identity = value.identity
        if callable(identity):
            identity = identity()
    except Exception:  # noqa: BLE001 - a spec that cannot name one names none
        return None
    return identity if isinstance(identity, KernelIdentity) else None


def _spec_dtype(spec: object) -> str:
    """The logical dtype of a kernel spec, as the catalogs spell it."""
    data = getattr(spec, "data", None)
    if getattr(data, "mma_dtype", None) == "tf32":
        return "tf32"
    problem = getattr(spec, "problem", None)
    for owner, name in (
        (spec, "dtype"),
        (data, "dtype_a"),
        (spec, "dtype_a"),
        (problem, "dtype"),
    ):
        value = getattr(owner, name, None)
        if isinstance(value, str):
            return value
    return ""


def _in_package(filename: str, packages: tuple[str, ...]) -> bool:
    parts = Path(filename).parts
    return any(package in parts for package in packages)


def describe_build(frame) -> dict:
    """What the frames from ``frame`` out to the test say the kernel being
    built is: ``identity`` (an instance label), ``algorithm``, ``direction``,
    ``variant`` (unchecked), ``dtype``, ``arch`` and ``builder`` (``<module>:<function>`` of the
    innermost library ``build_*`` function), each only when found."""
    found: dict[str, str] = {}
    while frame is not None:
        code = frame.f_code
        if _in_package(code.co_filename, _RUNNER_PACKAGES):
            break
        local = frame.f_locals
        if "identity" not in found:
            for value in local.values():
                identity = _identity_of(value)
                if identity is not None:
                    found.update(
                        identity=identity.label(),
                        algorithm=identity.algorithm,
                        direction=identity.direction,
                        dtype=identity.dtype_a,
                        arch=identity.arch,
                    )
                    break
        variant = local.get("variant")
        if isinstance(variant, str) and variant:
            found.setdefault("variant", variant)
        if code.co_name.startswith("build_") and _in_package(
            code.co_filename, ("kernels", "builders", "dispatch")
        ):
            path = Path(code.co_filename)
            found.setdefault("builder", f"{path.stem}:{code.co_name}")
            spec = local.get("spec")
            if spec is not None and not found.get("dtype"):
                found["dtype"] = _spec_dtype(spec)
            arch = local.get("arch")
            if isinstance(arch, str) and "arch" not in found:
                found["arch"] = arch
        frame = frame.f_back
    return {key: value for key, value in found.items() if value}


class KernelRecorder:
    """The plugin object: the hooks of one pytest process. Its patches stay
    until :meth:`close` (at the end of the session)."""

    def __init__(self, directory: Path) -> None:
        from rocke.core import ir
        from rocke.runtime import hip_module

        self.writer = _Writer(directory)
        self._function_names: dict[int, str] = {}
        self._device_arch = ""
        self._outcome = "passed"
        self._restore = [
            (ir.IRBuilder, "__init__", ir.IRBuilder.__init__),
            (hip_module.Module, "get_function", hip_module.Module.get_function),
            *(
                (hip_module.Runtime, name, getattr(hip_module.Runtime, name))
                for name in (*_LAUNCHES, "prepare_launch")
            ),
        ]
        self._patch_builder(ir)
        self._patch_launches(hip_module)

    def close(self) -> None:
        """Undo the patches."""
        for owner, name, original in reversed(self._restore):
            setattr(owner, name, original)
        self._restore = []

    # ----- built -----
    def _patch_builder(self, ir) -> None:
        original = ir.IRBuilder.__init__
        writer = self.writer

        @functools.wraps(original)
        def init(builder, kernel_name, *args, **kwargs):
            original(builder, kernel_name, *args, **kwargs)
            try:
                described = describe_build(sys._getframe(1))
            except Exception as error:  # noqa: BLE001 - never fail a build
                described = {"error": repr(error)}
            writer.write("built", once=kernel_name, k=kernel_name, **described)

        ir.IRBuilder.__init__ = init

    # ----- launched -----
    def _patch_launches(self, hip_module) -> None:
        names = self._function_names
        get_function = hip_module.Module.get_function

        @functools.wraps(get_function)
        def named_function(module, name):
            fn = get_function(module, name)
            names[fn.p or 0] = name
            return fn

        hip_module.Module.get_function = named_function
        for name in _LAUNCHES:
            setattr(
                hip_module.Runtime,
                name,
                self._noting(getattr(hip_module.Runtime, name)),
            )
        prepare = hip_module.Runtime.prepare_launch

        @functools.wraps(prepare)
        def prepare_launch(runtime, fn, *args, **kwargs):
            enqueue = prepare(runtime, fn, *args, **kwargs)

            def noted_enqueue():
                self._launched(fn)
                return enqueue()

            return noted_enqueue

        hip_module.Runtime.prepare_launch = prepare_launch

    def _noting(self, launch):
        @functools.wraps(launch)
        def noted(runtime, fn, *args, **kwargs):
            self._launched(fn)
            return launch(runtime, fn, *args, **kwargs)

        return noted

    def _launched(self, fn) -> None:
        name = self._function_names.get(getattr(fn, "p", None) or 0, "")
        if not self._device_arch:
            try:
                from rocke.runtime.hip_module import get_device_arch

                self._device_arch = get_device_arch()
            except Exception:  # noqa: BLE001 - the launch reports HIP's errors
                self._device_arch = "unknown"
        self.writer.write("launched", once=name, k=name, arch=self._device_arch)

    # ----- compiled -----
    def _watching_compiler(self, kernel, /, **options):
        from rocke.helpers.compile import compile_kernel

        artifact = compile_kernel(kernel, **options)
        self.writer.write("compiled", once=kernel.name, k=kernel.name, isa=artifact.isa)
        return artifact

    # ----- hooks -----
    @pytest.hookimpl(hookwrapper=True, tryfirst=True)
    def pytest_runtest_protocol(self, item: pytest.Item):
        self.writer.test = f"{item.path.resolve().as_posix()}::{_node(item)}"
        self._outcome = "passed"
        yield
        self.writer.write("outcome", r=self._outcome)
        self.writer.test = ""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_call(self):
        from rocke.helpers.compile import use_compiler

        with use_compiler(self._watching_compiler):
            yield

    def pytest_unconfigure(self) -> None:
        self.close()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.failed:
            self._outcome = "failed" if report.when == "call" else "error"
        elif report.skipped and self._outcome == "passed":
            self._outcome = "skipped"


def _node(item: pytest.Item) -> str:
    return item.nodeid.partition("::")[2]


def register(config: pytest.Config) -> None:
    """Register the recorder when ``ROCKE_RUN_RECORDS_DIR`` names a directory;
    otherwise do nothing."""
    directory = os.environ.get(_RECORDS_DIR_ENV)
    if not directory or config.pluginmanager.has_plugin("rocke-conv-kernels"):
        return
    # A folder it cannot write would fail the first test that builds a
    # kernel, then end the session: refuse it before any test runs.
    records = Path(directory) / KERNEL_RECORDS_SUBDIR
    try:
        records.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=records):
            pass
    except OSError as error:
        raise pytest.UsageError(
            f"{_RECORDS_DIR_ENV}={directory}: cannot write the kernel records "
            f"there ({error})"
        ) from None
    recorder = KernelRecorder(records)
    config.pluginmanager.register(recorder, "rocke-conv-kernels")
