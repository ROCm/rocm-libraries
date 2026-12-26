"""pytest configuration and CLI options for store-D unit tests."""

import os
import sys
from copy import deepcopy

import pytest

# characterization/_codegen has no __init__.py, so tests that reuse its
# config_harness (the shared config -> Solution/assembly emit helpers) need the
# directory itself on sys.path to import it bare.
_CODEGEN_DIR = os.path.join(os.path.dirname(__file__), "characterization", "_codegen")
if _CODEGEN_DIR not in sys.path:
    sys.path.insert(0, _CODEGEN_DIR)

_TESTS_DIR = os.path.dirname(os.path.dirname(__file__))
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

_UNIT_DIR = os.path.dirname(os.path.abspath(__file__))
if _UNIT_DIR not in sys.path:
    sys.path.insert(0, _UNIT_DIR)

from gpu_detection import (
    arch_matches,
    check_gpu_marks,
    detect_gpu_target,
    hip_available,
)
from rocisa_test_state import preserve_rocisa_kernel_state

# Importing streamk5_test_helpers pulls in Component -> CustomSchedule, whose
# module-level SWaitCnt() construction touches rocIsa before any ISA is pinned
# and inserts an empty (0, 0, 0) entry via std::map::operator[].
with preserve_rocisa_kernel_state():
    from streamk5_test_helpers import gfx950_rocisa, mock_streamk_writer  # noqa: F401
    from tensilelite.Common.GlobalParameters import defaultSolution
from toolchain_test_helpers import (
    cxx_compiler as _cxx_compiler,
    shared_assembler,
    shared_full_isa_info_map,
    shared_isa_info_map_or_skip,
)

# defaultSolution before any test has changed it: pytest imports this conftest before the test modules.
_PRISTINE_DEFAULT_SOLUTION = deepcopy(dict(defaultSolution))

# Why the GPU probe failed, stored on each gpu test so pytest_runtest_setup fails it.
_GPU_PROBE_ERROR = pytest.StashKey[str]()


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """Skip ``gpu``-marked tests the GPU can't run.

    ``gpu`` = any GPU; ``gpu("gfx950", ...)`` = one of those (``gfx1250`` covers
    ``gfx1250-strict``). One ``gpu`` mark per test, on the param, function, class
    or module, with positional arch strings only (``check_gpu_marks``). A malformed
    mark, or any error while reading the device, fails the test in
    ``pytest_runtest_setup`` below instead of skipping it.
    Runs after ``-m`` deselection, so ``-m "not gpu"`` never probes the GPU.
    """
    probe = None  # (arch or None, error or None), read once for the first gpu test
    for item in items:
        if not str(item.path).startswith(_UNIT_DIR + os.sep):
            continue
        mark = item.get_closest_marker("gpu")
        if mark is None:
            continue
        try:
            check_gpu_marks(item)
        except pytest.UsageError:
            # Not skipped: pytest_runtest_setup below reports it as this test's error.
            continue
        if probe is None:
            # Before the hip-python check, so a malformed TENSILE_GPU_TARGET fails even
            # where hip-python is missing (without hip-python and the variable, this is None).
            try:
                probe = (detect_gpu_target(), None)
            except Exception as error:
                # RuntimeError is the probe's own message. Anything else (e.g. an OSError
                # when the probe's child process cannot start) must also reach the gpu
                # tests: raised here, pytest-xdist reports an INTERNALERROR without the cause.
                probe = (None, str(error) if isinstance(error, RuntimeError)
                         else f"{type(error).__name__}: {error}")
        found, error = probe
        if error is not None:
            item.stash[_GPU_PROBE_ERROR] = error
        elif not hip_available():
            item.add_marker(pytest.mark.skip(reason="needs hip-python"))
        elif found is None:
            item.add_marker(pytest.mark.skip(reason="needs a GPU (none visible to HIP)"))
        elif mark.args and not any(arch_matches(found, a) for a in mark.args):
            item.add_marker(pytest.mark.skip(reason=f"needs {'/'.join(mark.args)}, found {found}"))


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Report a malformed ``gpu`` mark, or a failed GPU probe, as an error of the test.

    If the collection hook raised them instead, pytest-xdist would turn them into an
    INTERNALERROR that hides the message and the test's id.
    """
    if not str(item.path).startswith(_UNIT_DIR + os.sep) or item.get_closest_marker("gpu") is None:
        return
    try:
        check_gpu_marks(item)
    except pytest.UsageError as error:
        pytest.fail(str(error), pytrace=False)
    error = item.stash.get(_GPU_PROBE_ERROR, None)
    if error is not None:
        pytest.fail(f"cannot read the GPU: {error}", pytrace=False)


@pytest.fixture(scope="session", autouse=True)
def _gir_frame_storage_check():
    """Run the unit tests, and the subprocesses they start, with the GIR frame recorder's storage
    check on (Components/GirFrame/Recorder.py) unless TENSILELITE_GIR_FRAME_CHECK is already set.
    A fixture rather than an import-time setting so that, like ``_single_threaded_parallel_map``
    below, it reaches only the tests under ``unit/``."""
    with pytest.MonkeyPatch.context() as patch:
        if "TENSILELITE_GIR_FRAME_CHECK" not in os.environ:
            patch.setenv("TENSILELITE_GIR_FRAME_CHECK", "1")
        yield


@pytest.fixture(scope="session", autouse=True)
def _single_threaded_parallel_map():
    """Run the unit tests' ``ParallelMap``/``ParallelMap2`` calls in-process.

    Why here: ``CPUThreadCount()`` sizes its pool from ``globalParameters["CpuThreads"]``
    (default -1, meaning every CPU the process can see). That is the machine's CPU count,
    not the CI job's CPU allocation, so each pytest/xdist process launches a pool of
    roughly that many workers (96 on a 96-CPU host) for tests that map over one or a few
    items. The pool never speeds those tests up, and it multiplies CPU use by the number
    of xdist workers. A session-scoped autouse fixture in this conftest runs once in every
    process that runs unit tests, each xdist worker included, so no test or CLI flag has to
    opt in.

    Why a fixture and not a ``pytest_configure`` hook: pytest runs a nested conftest's
    ``pytest_configure`` as soon as it imports that conftest during collection, so a run
    that collects all of ``Tests`` (``tox -e py3 -- tensilelite/Tests -m common``) would
    also have set ``CpuThreads`` for the non-unit tests that call ``Tensile`` in-process.
    Autouse fixtures only reach tests under ``unit/``, and the patches are undone when the
    session ends.

    Why both values: ``restoreDefaultGlobalParameters()``, called by the ``Tensile``,
    ``TensileUpdateLibrary`` and ``TensileRetuneLibrary`` entry points the tests exercise,
    clears ``globalParameters`` and refills it from ``defaultGlobalParameters``. Setting
    only the live value is undone by the first such call and the pools come back.
    A test that needs a different value sets it for itself, as several already do. The
    real worker-pool path stays covered by the device-library builds, by the
    subprocess-based ``Tests/common/test_config.py`` runs, and by one small test in
    ``characterization/Parallel``.
    """
    from tensilelite.Common import GlobalParameters

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(GlobalParameters.globalParameters, "CpuThreads", 1)
        patch.setitem(GlobalParameters.defaultGlobalParameters, "CpuThreads", 1)
        yield


@pytest.fixture(scope="session", autouse=True)
def _isolate_helper_kernel_caches(tmp_path_factory):
    """Keep the helper-kernel caches of unit-test builds out of ``~/.tensile``.

    Tests that run the real helper compile would otherwise leave entries in the user's
    home that stay for 30 days: about 15 MB per helper PCH. One directory per session (per
    xdist worker), so those tests still share their entries. A test that needs its own
    cache sets the variables itself.
    """
    cacheRoot = tmp_path_factory.mktemp("tensile_caches")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TENSILE_HELPER_CACHE_DIR", str(cacheRoot / "helper_cache"))
        patch.setenv("TENSILE_HELPER_PCH_DIR", str(cacheRoot / "helper_pch"))
        yield


# Shared toolchain fixtures. Each is one object for the whole run, and the capability
# maps are read-only (see toolchain_test_helpers): a test that needs to change one takes
# a copy with copy_isa_info_map.
@pytest.fixture(scope="session")
def cxx_compiler():
    return _cxx_compiler()


@pytest.fixture(scope="session")
def isa_info_map():
    return shared_full_isa_info_map()


@pytest.fixture(scope="session")
def assembler():
    return shared_assembler()


@pytest.fixture(scope="session")
def gfx90a_iim():
    return shared_isa_info_map_or_skip("gfx90a")


@pytest.fixture(scope="session")
def gfx942_iim():
    return shared_isa_info_map_or_skip("gfx942")


@pytest.fixture(scope="session")
def gfx950_iim():
    return shared_isa_info_map_or_skip("gfx950")


@pytest.fixture(scope="session")
def gfx1250_iim():
    return shared_isa_info_map_or_skip("gfx1250")


def _global_parameters_for(iim):
    """globalParameters, validParameters and defaultSolution set up for one architecture; restores them when closed.

    defaultSolution starts from its state at import, so Solution construction does not depend on
    what an earlier test left in it.
    """
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved = [(params, deepcopy(dict(params))) for params in (globalParameters, validParameters, defaultSolution)]
    defaultSolution.clear()
    defaultSolution.update(deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, iim)
    yield
    for params, snapshot in saved:
        params.clear()
        params.update(snapshot)


@pytest.fixture(scope="module")
def gp_gfx1250(gfx1250_iim):
    """globalParameters, validParameters and defaultSolution set up for gfx1250, for one module; restored afterwards."""
    yield from _global_parameters_for(gfx1250_iim)


@pytest.fixture(scope="module")
def gp_gfx950(gfx950_iim):
    """globalParameters, validParameters and defaultSolution set up for gfx950, for one module; restored afterwards."""
    yield from _global_parameters_for(gfx950_iim)


@pytest.fixture(autouse=True)
def skip_parametrized_if_cli(request):
    """Skip all tests except test_storeD_cli when CLI options (--mn) are provided."""
    if (request.config.getoption("--mn", default=None) is not None
            and request.function.__name__ != "test_storeD_cli"):
        pytest.skip("--mn specified: only test_storeD_cli runs")


def pytest_addoption(parser):
    parser.addoption(
        "--mn", nargs="+", metavar="M,N",
        help="List of M,N pairs to test, e.g. --mn 23,17 32,32 16,16",
    )
    parser.addoption(
        "--mt", nargs="+", metavar="MT0,MT1",
        help="List of MacroTile pairs to test, e.g. --mt 16,16 32,32",
    )
    parser.addoption(
        "--wave-config", nargs="+", metavar="WG0,WG1",
        help="List of MIWaveGroup pairs to test, e.g. --wave-config 1,1 2,2",
    )
    parser.addoption(
        "--dump-asm", action="store_true", default=False,
        help="Dump generated assembly and store module text for each test case",
    )
    parser.addoption(
        "--dump-store-insts", action="store_true", default=False,
        help="Print only the buffer_store_* instructions emitted by the store-D path, "
             "one per line with the preceding comment for context",
    )
    parser.addoption(
        "--asm-output-dir", default=None, metavar="DIR",
        help="Write the full assembled kernel source (.s file) for each CLI test case "
             "to DIR/test_<label>.s for offline inspection",
    )
    parser.addoption(
        "--print-ref", action="store_true", default=False,
        help="Print the reference C matrix alongside the D output (only applies to "
             "random init mode where a reference matrix is available)",
    )
    parser.addoption(
        "--subtile-map", action="store_true", default=False,
        help="Print one value per MMA subtile (0,0) instead of the full matrix — "
             "useful for large tiles where the full print is unwieldy",
    )
    parser.addoption(
        "--init-mode", default="matrix", choices=["matrix", "wave_id", "random"],
        help="Accvgpr initialisation mode for the CLI test: "
             "'matrix' (default) loads a full M×N host matrix; "
             "'wave_id' writes float(wave_id) to every accvgpr (no verification); "
             "'random' loads uniform random values in [-9, 9] per thread per accvgpr (no verification).",
    )
    parser.addoption(
        "--dtype", default="fp32", choices=["fp32", "bf16"],
        help="Output destination data type for the CLI test: "
             "'fp32' (default) or 'bf16' (uses HighPrecisionAccumulate with bf16 conversion).",
    )
