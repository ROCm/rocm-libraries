################################################################################
#
# Copyright (C) 2022-2025 Advanced Micro Devices, Inc. All rights reserved.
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

import pytest
import os
import sys

try:
    import xdist  # noqa
except ImportError:
    @pytest.fixture(scope="session")
    def worker_id():
        return None

testdir = os.path.dirname(__file__)
moddir = os.path.dirname(testdir)
rootdir = os.path.dirname(moddir)
if testdir not in sys.path:
    sys.path.insert(0, testdir)
sys.path.append(rootdir)


def pytest_report_header(config):
    # pytest captures the workers' "Launching N threads" lines; show each worker's pool budget.
    import importlib

    # One --tx entry per pytest-xdist worker, after -n auto and --maxprocesses are applied.
    workers = len(getattr(config.option, "tx", None) or []) or 1
    try:
        parallel = importlib.import_module("tensilelite.Common.Parallel")
        return parallel.describePoolSizeBudget(workers)
    except Exception as e:  # a header must never fail the session
        return "TensileLite pool budget: unavailable (%s)" % e


def pytest_addoption(parser):
    parser.addoption("--tensile-options")
    parser.addoption("--global-parameters")
    parser.addoption("--prebuilt-client")
    parser.addoption("--client-lock-scope", choices=("gpu", "worker"), default=None,
        help="Serialize clients per physical GPU (gpu) or per worker (worker, "
             "emulators only). Default: worker under an emulator, else gpu.")
    parser.addoption("--no-common-build", action="store_true")
    parser.addoption("--builddir", "--client-dir")
    parser.addoption("--timing-file", default=None)
    parser.addoption("--client-timeout", type=int, default=0,
        help="Seconds one client run may take before it is killed and its test fails "
             "(Tensile's ClientTimeout). 0, the default, means no limit.")
    parser.addoption("--gpu-targets", default=None,
        help="Semicolon-separated GPU targets (e.g. gfx942). "
             "Overrides hardware auto-detection.")
    parser.addoption("--build-only", action="store_true", default=False,
        help="Run only the build phase (no benchmarking). "
             "Requires --artifact-dir.")
    parser.addoption("--use-cache", action="store_true", default=False,
        help="Run using previously built cache. "
             "Requires --artifact-dir.")
    parser.addoption("--artifact-dir", default=None,
        help="Directory for cross-machine test artifacts. "
             "With --build-only: compressed build outputs are written here. "
             "With --use-cache: previously built artifacts are read from here. "
             "Required when either --build-only or --use-cache is set.")
    parser.addoption("--require-gpu", action="store_true", default=False,
        help="Fail the run up front when hip-python or a GPU is missing, instead of skipping "
             "every gpu-marked unit test (TheRock's standard, comprehensive and full tiers set it)")


def _pin_worker(worker_id):
    """Give pytest-xdist worker ``worker_id`` (``gw0``, ``gw1``, ...) its own GPU or emulator.

    Under the FFM emulator each worker gets its own memfile, ``<HSA_MODEL_MEMFILE>_gw1``.
    Otherwise ``HIP_VISIBLE_DEVICES`` is set to the device ``gpu_detection.pinned_gpu``
    picks, modulo the devices already allowed: with 4 GPUs, workers 0-3 get GPUs 0-3 and
    worker 4 shares GPU 0. A caller that hid every GPU (``HIP_VISIBLE_DEVICES=""``) gets no
    pin, so its GPU tests skip.
    """
    base_memfile = os.environ.get("HSA_MODEL_MEMFILE", "")
    if base_memfile:
        os.environ["HSA_MODEL_MEMFILE"] = f"{base_memfile}_{worker_id}"
        return

    from gpu_detection import pinned_gpu

    pin = pinned_gpu(worker_id)
    if pin is not None:
        os.environ["HIP_VISIBLE_DEVICES"] = pin


@pytest.hookimpl(trylast=True)
def pytest_sessionstart(session):
    """Pin a pytest-xdist worker to its GPU before collection.

    Not in a session fixture: collection must already see the worker's ``HIP_VISIBLE_DEVICES``
    or emulator memfile, because the unit conftest probes the GPU while collecting and HIP
    reads ``HIP_VISIBLE_DEVICES`` only once.

    Not in ``pytest_configure`` either, and ``trylast``: pytest-cov starts a worker's coverage
    in its own ``pytest_sessionstart``, and pinning can import ``tensilelite.ParallelExecution``
    (``pinned_gpu`` asks it for the GPU count). Imported before coverage started, that module's
    import-time lines went unrecorded, and the coverage ratchet failed on
    ``ParallelExecution.py`` (94.48% in the baseline, 86.43% measured).
    """
    if hasattr(session.config, "workerinput"):
        _pin_worker(session.config.workerinput["workerid"])


def pytest_configure(config):
    """Check ``--require-gpu`` in the controller (workers are pinned in ``pytest_sessionstart``).

    ``--require-gpu`` fails the run up front when hip-python or a GPU is missing. It is
    registered here, in the conftest every run under ``Tests`` loads, so the flag works with
    any path argument (``Tests``, ``Tests/unit`` or one file). It is checked only in the
    controller: a usage error raised on a worker becomes an INTERNALERROR that hides the
    message.
    """
    if hasattr(config, "workerinput"):
        return
    if not config.getoption("--require-gpu"):
        return
    from gpu_detection import detect_gpu_target, hip_available

    try:  # first, so a malformed TENSILE_GPU_TARGET is named even without hip-python
        found = detect_gpu_target()
    except Exception as error:
        # Every error, not only the probe's RuntimeError: one that escapes prints a traceback
        # instead of the reason. Other types keep their name, as in Tests/unit/conftest.py.
        detail = (str(error) if isinstance(error, RuntimeError)
                  else f"{type(error).__name__}: {error}")
        raise pytest.UsageError(f"--require-gpu: {detail}") from None
    if not hip_available():
        raise pytest.UsageError(
            "--require-gpu: hip-python is not importable; install requirements-test.txt")
    if found is None:
        raise pytest.UsageError(
            "--require-gpu: HIP reports no GPU (hipErrorNoDevice); check that rocminfo lists "
            "one and that HIP_VISIBLE_DEVICES does not hide it")

@pytest.fixture(scope="session")
def timing_path(pytestconfig, tmpdir_factory):
    userDir = pytestconfig.getoption("--timing-file")
    if userDir is not None:
        return userDir
    return str(tmpdir_factory.mktemp("results") / "timing.csv")

@pytest.fixture(autouse=True)
def incremental_timer(request, worker_lock_instance, timing_path):
    #import pdb
    #pdb.set_trace()
    import datetime
    start = datetime.datetime.now()
    yield
    stop = datetime.datetime.now()

    testtime = stop - start
    with worker_lock_instance:
        with open(timing_path, "a") as f:
            f.write("{},{}\n".format(request.node.name, testtime.total_seconds()))

@pytest.fixture(scope="session")
def builddir(pytestconfig, tmpdir_factory):
    userDir = pytestconfig.getoption("--builddir")
    if userDir is not None:
        return userDir
    return str(tmpdir_factory.mktemp("0_Build"))

@pytest.fixture(scope="session")
def worker_gpu_id(worker_id):
    """
    The GPU token this xdist worker is pinned to via HIP_VISIBLE_DEVICES (see
    gpu_detection.pinned_gpu, which the GPU probe also uses). The token doubles as a
    stable per-physical-GPU key for worker_lock_path. None when there is no xdist
    worker, or under the FFM emulator (each worker gets its own emulator instance).
    """
    from gpu_detection import pinned_gpu

    return pinned_gpu(worker_id)

@pytest.fixture(scope="session")
def worker_lock_path(tmp_path_factory, worker_id, worker_gpu_id, pytestconfig):
    if not worker_id:
        return None
    from client_lock import client_lock_path

    # On real hardware, workers avoid GPU contention only when
    # pytest_sessionstart gave them distinct GPUs; with more workers than
    # GPUs (e.g. one GPU pinned via ROCR_VISIBLE_DEVICES) several workers share
    # one, so the lock is keyed by GPU id.
    return client_lock_path(
        tmp_path_factory.getbasetemp().parent,
        worker_id,
        worker_gpu_id,
        pytestconfig.getoption("--client-lock-scope"),
    )

@pytest.fixture(scope="session", autouse=True)
def _clean_rocisa_collection_cache():
    """Drop empty rocIsa cache entries inserted during collection before tests run."""
    from rocisa_test_state import drop_empty_rocisa_cache_entries

    drop_empty_rocisa_cache_entries()


@pytest.fixture(scope="module", autouse=True)
def _isolate_rocisa_state_module():
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        yield


def _needs_class_rocisa_guard(request):
    if request.cls is not None:
        return True
    item = getattr(request, "_pyfuncitem", None)
    finfo = getattr(item, "_fixtureinfo", None)
    name2defs = getattr(finfo, "name2fixturedefs", None)
    if name2defs is None:
        return True
    return any(
        fd.scope == "class"
        for name in request.fixturenames
        if name != "_isolate_rocisa_state_class"
        for fd in name2defs.get(name, ())
    )


@pytest.fixture(scope="class", autouse=True)
def _isolate_rocisa_state_class(request):
    if not _needs_class_rocisa_guard(request):
        yield
        return
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        yield


@pytest.fixture(autouse=True)
def _isolate_rocisa_state():
    from rocisa_test_state import preserve_rocisa_kernel_state

    with preserve_rocisa_kernel_state():
        yield


@pytest.fixture(autouse=True)
def _restore_valid_parameters_isa():
    """Put ``validParameters["ISA"]`` back after each test.

    ``assignGlobalParameters`` rebinds that entry to the isa map it was given.
    ``test_valid_parameters_structure`` snapshots the static list, whose second
    entry is gfx803. A gfx942 assignment that does not restore leaves the next
    test on this worker comparing against ``(9, 4, *)``.
    """
    from tensilelite.Common.ValidParameters import validParameters

    saved = validParameters.get("ISA")
    saved_isa = None if saved is None else list(saved)
    try:
        yield
    finally:
        if saved_isa is None:
            validParameters.pop("ISA", None)
        else:
            validParameters["ISA"] = saved_isa


@pytest.fixture(autouse=True)
def clear_ffm_memfile_per_test():
   """
   Unlinks the worker's HSA_MODEL_MEMFILE after each test so the next
   tensilelite-client subprocess starts with a fresh FFM emulator backing.
   Helps isolate flakiness caused by residual state in the shared memfile
   between consecutive tests on the same worker.
   """
   yield
   memfile = os.environ.get("HSA_MODEL_MEMFILE")
   if not memfile:
     return
   try:
     os.unlink(memfile)
   except FileNotFoundError:
     pass
   except OSError as e:
     print(f"warn: could not unlink {memfile}: {e}", file=sys.stderr)

@pytest.fixture
def tensile_script_path():
    return os.path.join(moddir, 'bin', 'Tensile')

@pytest.fixture
def worker_lock_instance(worker_lock_path):
    if not worker_lock_path:
        return open(os.devnull)

    import filelock
    return filelock.FileLock(str(worker_lock_path))

@pytest.fixture
def tensile_args(request, pytestconfig, builddir, worker_lock_path):
    from tensile_args import tensileArgs
    world = request.node.get_closest_marker("world")
    return tensileArgs(pytestconfig.getoption, worker_lock_path, world.args if world else None)

def visibleDeviceCount():
    """
    Number of devices HIP will expose to this process.

    detectAvailableGpus() reports the physical count and ignores both variables.
    """
    counts = [
        len([d for d in value.split(",") if d.strip()])
        for value in (os.environ.get("ROCR_VISIBLE_DEVICES"),
                      os.environ.get("HIP_VISIBLE_DEVICES"))
        if value is not None
    ]
    if counts:
        return min(counts)

    from tensilelite.ParallelExecution import detectAvailableGpus
    return detectAvailableGpus()

_UNSET = object()


def commSkipMark(config, devices):
    """Mark to apply to a `comm` test that needs `devices` devices, or None when it can run here."""
    if config.getoption("--build-only", default=False):
        return None

    if hasattr(config, "workerinput"):
        return pytest.mark.skip(
            reason=f"comm tests need {devices} devices; pytest_sessionstart pins each "
                   "xdist worker to one")

    count = visibleDeviceCount()
    if count < devices:
        return pytest.mark.skip(
            reason=f"comm tests need {devices} visible HIP devices, found {count}")
    return None


def dpxSkipMark(config):
    """Mark to apply to a `dpx` test, or None when this machine has a GPU in DPX mode.

    `dpx` tests need the two partitions of one GPU, which can reach each other's memory. Two
    separate cards (SPX) are not enough, so the number of devices is not what is checked; see
    gpu_detection.dpx_pairs.
    """
    if config.getoption("--build-only", default=False):
        return None

    if hasattr(config, "workerinput"):
        return pytest.mark.skip(
            reason="dpx tests need two partitions of one GPU; pytest_sessionstart pins each "
                   "xdist worker to one")

    from gpu_detection import has_dpx
    if not has_dpx():
        return pytest.mark.skip(
            reason="dpx tests need a GPU in DPX mode: two visible HIP devices that are the two "
                   "partitions of one GPU (same PCI domain, bus and device, different function)")
    return None


def pytest_terminal_summary(terminalreporter):
    """Report how many logic-corpus-dependent tests ran in this lane and how many skipped.

    Without this line a lane that lacks the corpus reads as covered as one that
    has it, since these skips look like any other. See ``Tests/unit/logic_corpus.py``.
    """
    outcomes = {}
    for category in ("passed", "failed", "error", "skipped"):
        outcomes[category] = {
            report.nodeid
            for report in terminalreporter.stats.get(category, [])
            if "needs_logic_corpus" in getattr(report, "keywords", {})
        }
    ran = outcomes["passed"] | outcomes["failed"] | outcomes["error"]
    skipped = outcomes["skipped"] - ran
    if not ran and not skipped:
        return
    terminalreporter.write_sep("-", "logic corpus")
    terminalreporter.write_line(
        f"needs_logic_corpus: {len(ran)} ran, {len(skipped)} skipped"
        + (" (corpus not present; set HIPBLASLT_LOGIC_ROOT to point at it)" if skipped else "")
    )


def pytest_collection_modifyitems(config, items):
    """
    Mainly for tests that aren't simple YAML files (including unit tests).
    Adds a mark for the root directory name to each test.

    Also skips `comm` tests unless this process can reach the devices they
    need: the largest world they are marked with, or two.
    """
    commSkips = {}
    dpxSkip = _UNSET

    for item in items:

        relpath = item.fspath.relto(testdir)
        components = relpath.split(os.path.sep)
        # print(f"Items: {item}, Testdir: {testdir}, Components: {components}")
        if len(components) > 0 and len(components[0]) > 0:
            item.add_marker(getattr(pytest.mark, components[0]))

        if item.get_closest_marker("comm"):
            world = item.get_closest_marker("world")
            devices = max(world.args) if world else 2
            if devices not in commSkips:
                commSkips[devices] = commSkipMark(config, devices)
            if commSkips[devices] is not None:
                item.add_marker(commSkips[devices])

        if item.get_closest_marker("dpx"):
            if dpxSkip is _UNSET:
                dpxSkip = dpxSkipMark(config)
            if dpxSkip is not None:
                item.add_marker(dpxSkip)

@pytest.fixture
def useGlobalParameters(tensile_args):
    from tensilelite import Common
    from tensilelite import run
    import argparse

    class gpUpdater:
        def __init__(self, **params):
            self.additionalParams = params

        def __enter__(self):
            argParser = argparse.ArgumentParser()
            run.addCommonArguments(argParser)
            args = argParser.parse_args(tensile_args)

            Common.restoreDefaultGlobalParameters()
            if args.CxxCompiler:
                Common.globalParameters["CxxCompiler"] = args.CxxCompiler
            isa = Common.detectGlobalCurrentISA(args.device)
            Common.assignGlobalParameters({}, isa)

            overrideParameters = run.argUpdatedGlobalParameters(args)
            for key, value in overrideParameters.items():
                Common.globalParameters[key] = value

            for key, value in self.additionalParams.items():
                Common.globalParameters[key] = value

            return Common.globalParameters

        def __exit__(self, exc_type, exc_value, traceback):
            Common.restoreDefaultGlobalParameters()

    return gpUpdater
