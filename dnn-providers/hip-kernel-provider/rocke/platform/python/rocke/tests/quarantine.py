# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Skip the tests ``rocke.tests.pending_lanes.QUARANTINED`` holds.

Each pytest root (one of ``pending_lanes.QUARANTINE_TREES``) installs the
quarantine with :func:`register_quarantine`, through
``rocke.tests.pytest_roots.configure_pytest_root``, with its own directory and
that directory's path relative to the rocke directory. Items are matched by
their path below that directory, which the install keeps (``platform/tests``
installs as ``tests``, ``library/tests`` as ``tests/library/tests``)::

    register_quarantine(config, Path(__file__).resolve().parent, "library/tests")

The quarantine's collection hook is a plain one, and pluggy runs every
``tryfirst`` hook first: a root's own ``tryfirst`` marking (the tiling tree's
``gpu`` mark) and selection (the library tree's reference cases and
``ROCKE_TEST_SHARD``) see the items before it does. The ``rocke.tests.ctest_shard``
plugin's selection (``trylast``) comes after it.

A quarantined item is skipped with the reason ``quarantined: <issue>``, so it
stays visible in every report. An entry that names GPU arches skips its item
only when this process's GPU is one of them (``rocke.tests.gpu``), and adds
``on <arch>`` to the reason; one that names compilers skips it only when the
COMGR this process loads runs one of them (``rocke.tests.comgr``), and adds
``with llvm-project <commit>`` (or ``with LLVM <major>``). Each is probed only
when such an entry covers a collected item, after the test modules are
imported, and the compiler before the GPU: probing the GPU loads HIP, which
maps its own COMGR, and a process with a COMGR mapped loads no different one.
A compiler that cannot be identified (no COMGR loads here) is none of the
named ones, so its tests run. An entry past its expiry still holds its test
out until someone re-decides it, and adds ``(expired <date>)`` to the reason,
so every run's report shows that the record is due. ``ROCKE_QUARANTINE=ignore`` runs every
quarantined test, to debug or fix it.
"""

from __future__ import annotations

import datetime
import functools
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import pytest

from .comgr import CompilerBuild, loaded_compiler_build
from .gpu import probe_device_arch
from .pending_lanes import (
    QUARANTINE_SKIP_PREFIX,
    QUARANTINE_TREES,
    QuarantinedTest,
    quarantine_entries,
    quarantined_test,
    utc_today,
)

__all__ = [
    "QUARANTINE_ENV",
    "quarantine_plugin_name",
    "quarantine_skip_reason",
    "register_quarantine",
    "skip_quarantined_items",
]

# Set to "ignore" to run quarantined tests.
QUARANTINE_ENV = "ROCKE_QUARANTINE"

_PLUGIN_NAME_PREFIX = "rocke-quarantine:"


def _require_quarantine_tree(caller: str, tree_path: str) -> None:
    if tree_path not in QUARANTINE_TREES:
        raise ValueError(
            f"{caller} failed - tree_path={tree_path!r}, expected one of "
            f"pending_lanes.QUARANTINE_TREES {QUARANTINE_TREES}"
        )


class _SkipQuarantinedItems:
    """The collection hook that skips the quarantined items of one tree."""

    def __init__(self, tree_root: Path, tree_path: str) -> None:
        self._tree_root = tree_root
        self._tree_path = tree_path

    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        skip_quarantined_items(items, self._tree_root, self._tree_path)


def quarantine_plugin_name(tree_path: str) -> str:
    """The name :func:`register_quarantine` registers the quarantine of the
    tree ``tree_path`` under. A session that collects the tests of several
    roots holds one quarantine per tree, each under its own name."""
    _require_quarantine_tree("quarantine_plugin_name", tree_path)
    return f"{_PLUGIN_NAME_PREFIX}{tree_path}"


def register_quarantine(config: pytest.Config, tree_root: Path, tree_path: str) -> None:
    """Skip the quarantined tests under ``tree_root`` in this pytest session,
    once per tree; ``tree_path`` is ``tree_root`` relative to the rocke
    directory, one of ``pending_lanes.QUARANTINE_TREES``."""
    _require_quarantine_tree("register_quarantine", tree_path)
    plugin_name = quarantine_plugin_name(tree_path)
    if config.pluginmanager.has_plugin(plugin_name):
        return
    config.pluginmanager.register(
        _SkipQuarantinedItems(tree_root, tree_path), plugin_name
    )


def skip_quarantined_items(
    items: Iterable[pytest.Item],
    tree_root: Path,
    tree_path: str,
    *,
    quarantined: Sequence[QuarantinedTest] | None = None,
) -> None:
    """Mark each of ``items`` under ``tree_root`` that a quarantine entry of
    ``quarantined`` (None: the registry) covers to be skipped; ``tree_path``
    is ``tree_root`` relative to the rocke directory. The primitive under
    :func:`register_quarantine`, whose plugin calls it on each collection."""
    _require_quarantine_tree("skip_quarantined_items", tree_path)
    mode = os.environ.get(QUARANTINE_ENV, "")
    if mode not in ("", "ignore"):
        raise ValueError(
            f"skip_quarantined_items failed - {QUARANTINE_ENV}={mode!r}, expected "
            "unset or 'ignore'"
        )
    if mode == "ignore":
        return
    # The quarantined test files of this tree, by their resolved path here.
    files = {
        (tree_root / entry.path.removeprefix(f"{tree_path}/")).resolve(): entry.path
        for entry in quarantine_entries(quarantined)
        if entry.path.startswith(f"{tree_path}/")
    }
    if not files:
        return
    today = utc_today()
    resolved: dict[Path, Path] = {}
    for item in items:
        item_path = Path(item.path)
        if item_path not in resolved:
            resolved[item_path] = item_path.resolve()
        path = files.get(resolved[item_path])
        if path is None:
            continue
        entry = quarantined_test(
            path, item.nodeid.partition("::")[2], quarantined=quarantined
        )
        if entry is None:
            continue
        reason = quarantine_skip_reason(
            entry,
            device_arch=_device_arch,
            compiler_build=_loaded_compiler_build,
            today=today,
        )
        if reason is not None:
            item.add_marker(pytest.mark.skip(reason=reason))


def quarantine_skip_reason(
    entry: QuarantinedTest,
    *,
    device_arch: Callable[[], str | None],
    compiler_build: Callable[[], CompilerBuild],
    today: datetime.date,
) -> str | None:
    """The reason ``entry`` skips the items it covers in this process, or None
    where it does not hold them out. ``device_arch`` (None: no GPU) and
    ``compiler_build`` probe this process; each is called only when ``entry``
    names arches or compilers, the compiler first (see the module docstring).
    An entry whose expiry is before ``today`` still holds them out, and the
    reason says it expired. The decision under :func:`skip_quarantined_items`."""
    build = compiler_build() if entry.compilers else None
    if build is not None and not entry.holds_out_with(build):
        return None
    arch = device_arch() if entry.arches else None
    if not entry.holds_out_on(arch):
        return None
    reason = f"{QUARANTINE_SKIP_PREFIX}{entry.issue}"
    if entry.arches:
        reason += f" on {arch}"
    if build is not None:
        reason += (
            f" with llvm-project {build.llvm_commit}"
            if build.llvm_commit
            else f" with LLVM {build.llvm_major}"
        )
    if entry.expiry_date < today:
        reason += f" (expired {entry.expires})"
    return reason


@functools.cache
def _device_arch() -> str | None:
    """This process's GPU arch, or None without a GPU; probed only when an entry
    that names arches covers a collected item."""
    return probe_device_arch()[0]


@functools.cache
def _loaded_compiler_build() -> CompilerBuild:
    """The compiler this process's COMGR runs; probed only when an entry that
    names compilers covers a collected item."""
    return loaded_compiler_build()
