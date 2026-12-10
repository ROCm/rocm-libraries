################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################

from pathlib import Path

import pytest

from config_helpers import (
    estimateConfigWeight,
    findAvailableArchs,
    findConfigs,
    orderItemsForScheduling,
)

_COMMON_DIR = Path(__file__).parent

# Architectures the YAML configs were parametrized for (set in pytest_generate_tests), so the
# deselection below does not detect them a second time.
_ARCHS_KEY = pytest.StashKey[list]()


def pytest_ignore_collect(collection_path: Path, config: pytest.Config):
    """Filter direct children of common/ based on --build-only / --use-cache mode."""
    if collection_path.parent != _COMMON_DIR:
        return None

    build_only = config.getoption("--build-only", default=False)
    use_cache = config.getoption("--use-cache", default=False)
    name = collection_path.name

    if build_only:
        return name in ("test_config.py", "test_config_run.py")
    if use_cache:
        return name in ("test_config.py", "test_config_build.py")
    return name in ("test_config_build.py", "test_config_run.py")


def pytest_configure(config):
    build_only = config.getoption("--build-only", default=False)
    use_cache = config.getoption("--use-cache", default=False)
    artifact_dir = config.getoption("--artifact-dir", default=None)

    if build_only and use_cache:
        raise pytest.UsageError(
            "Cannot specify both --build-only and --use-cache. Choose one.")

    if (build_only or use_cache) and not artifact_dir:
        raise pytest.UsageError(
            "--artifact-dir is required when using --build-only or --use-cache.")

    if build_only and not config.getoption("--gpu-targets", default=None):
        raise pytest.UsageError(
            "--gpu-targets is required when using --build-only. "
            "Build-only machines typically lack GPUs, so hardware auto-detection "
            "will fail. Provide the target architecture explicitly, e.g. "
            "--gpu-targets gfx942.")


def pytest_generate_tests(metafunc):
    """Parametrize test functions that accept a 'config' fixture.

    Defers findConfigs() to collection time so --gpu-targets is available.
    Gating (which tests actually run) is handled by pytest.skip() inside
    each test function, not here.
    """
    if "config" not in metafunc.fixturenames:
        return
    archs = metafunc.config.stash.get(_ARCHS_KEY, None)
    if archs is None:
        gpu_targets = metafunc.config.getoption("--gpu-targets", default=None)
        archs = findAvailableArchs(gpu_targets)
        metafunc.config.stash[_ARCHS_KEY] = archs
    device_tags = () if metafunc.config.getoption("--build-only", default=False) else None
    configs = findConfigs(availableArchs=archs,
                          deviceTags=device_tags,
                          splitWorlds=not metafunc.config.getoption("--build-only", default=False))
    metafunc.parametrize("config", configs)


def _xdist_worker_count(config: pytest.Config) -> int:
    """Return deterministic xdist worker count across controller and workers."""
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict) and "workercount" in workerinput:
        return max(1, int(workerinput["workercount"]))
    n = config.getoption("numprocesses", default=None)
    return n if isinstance(n, int) and n > 1 else 1


def _extract_dist_from_argv(argv) -> str:
    for i, arg in enumerate(argv):
        if arg.startswith("--dist="):
            return arg.split("=", 1)[1]
        if arg == "--dist" and i + 1 < len(argv):
            return argv[i + 1]
    return ""


def _xdist_dist_mode(config: pytest.Config) -> str:
    """Return active xdist --dist mode on both controller and workers.

    xdist's remote.setup_config() overwrites config.option.dist with 'no' on
    workers, so inspect workerinput['mainargv'] and invocation_params.args.
    """
    dist = config.getoption("dist", default="no") or "no"
    if dist != "no":
        return dist
    workerinput = getattr(config, "workerinput", None)
    if isinstance(workerinput, dict):
        found = _extract_dist_from_argv(workerinput.get("mainargv") or ())
        if found:
            return found
    inv = getattr(config, "invocation_params", None)
    if inv is not None:
        found = _extract_dist_from_argv(getattr(inv, "args", ()) or ())
        if found:
            return found
    return dist


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Deselect arch opt-outs and order common YAML tests for xdist load balance.

    A config opts out of an architecture with a ``skip-<arch>`` mark in its TestParameters, and
    configMarks then also marks it ``skip``. Such a test would only report a skip, but it would still
    be sent to (and counted by) the pytest-xdist scheduler: on gfx942 that is 563 of the 709 common
    tests, which inflates the chunks the default ``load`` scheduler hands out. Deselecting them
    keeps only the configs that run. This reads the marks configMarks already attached; it opens no
    files.

    Runs ``trylast=True`` so ``-m`` and ``-k`` deselection happen first and the
    ``--dist=worksteal`` slice boundaries match the final scheduled item count.
    """
    archs = config.stash.get(_ARCHS_KEY, None)
    if archs:
        optOut = {f"skip-{arch}" for arch in archs}
        keep, drop = [], []
        for item in items:
            names = {m.name for m in item.iter_markers()} if item.path.is_relative_to(_COMMON_DIR) else ()
            (drop if "skip" in names and optOut.issubset(names) else keep).append(item)
        if drop:
            config.hook.pytest_deselected(items=drop)
            items[:] = keep

    common_positions = []
    common_items = []
    for idx, item in enumerate(items):
        callspec = getattr(item, "callspec", None)
        if (
            item.path.is_relative_to(_COMMON_DIR)
            and callspec is not None
            and "config" in callspec.params
        ):
            common_positions.append(idx)
            common_items.append(item)

    if len(common_items) <= 1:
        return

    dist = _xdist_dist_mode(config)
    num_workers = _xdist_worker_count(config)
    reordered = orderItemsForScheduling(
        common_items,
        lambda item: estimateConfigWeight(item.callspec.params["config"]),
        numWorkers=num_workers,
        dist=dist,
    )
    for pos, item in zip(common_positions, reordered):
        items[pos] = item
