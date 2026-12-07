# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# Pytest root config for the rocKE library test tree. Puts BOTH the library
# source root (rocke/library, exposing `kernels`/`builders`/`dispatch`) and the
# platform Python engine root (rocke/platform/python, exposing `rocke`) on
# sys.path so the attention tests resolve without an external PYTHONPATH. The
# library legally depends on the platform SDK (one-way rule: library -> platform);
# the reverse is forbidden. Paths are derived from this file's location so the
# tree stays copy-able verbatim into another repo.
#
# parents[1] -> rocke/library
# parents[2] -> rocke

import os
import sys
from pathlib import Path

import pytest

_LIBROOT = Path(__file__).resolve().parents[1]  # tests -> rocke/library
# Keep the library packages ahead of the CTest working directory. In the
# standalone install layout that directory is bin/rocke, whose platform
# `dispatch` subpackage would otherwise shadow the library's top-level package.
try:
    sys.path.remove(str(_LIBROOT))
except ValueError:
    pass
sys.path.insert(0, str(_LIBROOT))

_PYROOT = Path(__file__).resolve().parents[2] / "platform" / "python"
if str(_PYROOT) not in sys.path:
    sys.path.insert(0, str(_PYROOT))

# Test support packages are also used by standalone worker subprocesses. Make
# them importable with pytest's importlib mode in both source and install trees,
# after the library packages so tests/dispatch cannot shadow dispatch/.
_TESTROOT = Path(__file__).resolve().parent
if str(_TESTROOT) not in sys.path:
    sys.path.append(str(_TESTROOT))

# The library parity emitters load the platform emitter driver through
# rocke.assets.platform_parity_dir(), and the attention IR parity test the
# platform IR parity harness through rocke.assets.platform_instances_dir(). An
# install has no platform root: it stages
# the platform test payload in tests/, two levels above this tests/library/tests,
# and pytest does not load the platform conftest.py that points the locators
# there, so point them here the same way. Emitter subprocesses inherit the
# setting. In a checkout that directory (rocke/) stages nothing, so this is a
# no-op.
from rocke.tests.staged_payload import point_locators_at_staged_payload

point_locators_at_staged_payload(_TESTROOT.parents[1])

# pytest rewrites asserts only in test modules and conftest files. Every
# operation's pinned GPU tests come from this helper, so register it before a
# test module imports it; otherwise a failed assert shows none of its values.
pytest.register_assert_rewrite("reference_common.pinned_tests")


def pytest_addoption(parser):
    from reference_common.artifact import OPERATIONS

    parser.addoption("--rocke-reference-arch", default=None)
    parser.addoption("--rocke-reference-bundle", type=Path, default=None)
    parser.addoption("--rocke-reference-lock", type=Path, default=None)
    parser.addoption("--rocke-reference-operation", choices=OPERATIONS, default=None)
    parser.addoption("--rocke-reference-variant", default=None)
    parser.addoption(
        "--rocke-exit-77-if-gpu-skipped",
        action="store_true",
        default=False,
        help="exit 77 (CTest SKIP_RETURN_CODE) when every gpu-marked test was "
        "skipped and nothing failed, so a GPU lane without its GPU shows as skipped",
    )
    parser.addoption(
        "--gdn-batch",
        action="store",
        type=int,
        default=None,
        help="run GDN all-candidate numeric coverage for one batch",
    )
    parser.addoption(
        "--gdn-spec-id",
        action="store",
        default=None,
        help="run GDN all-candidate numeric coverage for one stable spec ID",
    )
    parser.addoption(
        "--rocke-seam-arches",
        action="store",
        default=None,
        help=(
            "comma-separated arch list for test_attention_body_seams's "
            "score-hook IR-identity check (default: gfx950,gfx942,gfx1151)"
        ),
    )
    parser.addoption(
        "--rocke-require-hipdnn-assets",
        action="store_true",
        default=False,
        help=(
            "fail, instead of skip, the SDPA tests that read hipDNN's graph "
            "template and golden bundles when those are missing"
        ),
    )
    parser.addoption(
        "--rocke-require-hkp-pack-headers",
        action="store_true",
        default=False,
        help=(
            "fail, instead of skip, the tests that read hip-kernel-provider pack "
            "headers when neither an installed copy nor a checkout has them"
        ),
    )


def pytest_configure(config):
    """Give comgr's code-object cache a directory of this session's own, removed
    at exit (``kernels/common/attention_bwd_comgr.py``; an explicit
    ``AMD_COMGR_CACHE_DIR`` wins, ``ROCKE_BWD_NO_COMGR_PIN=1`` opts out). The
    compiler is the one rocKE's discovery loads; the session does not choose it.

    An import failure of the ``kernels`` package is reported, not raised: the
    tests that need the package fail on it themselves, the others still run
    (the same rule as ``_restore_attention_arch_state`` below). It also
    installs what every rocKE pytest root installs
    (``rocke.tests.pytest_roots``)."""
    from rocke.tests.pytest_roots import configure_pytest_root

    configure_pytest_root(config, _TESTROOT, "library/tests")
    try:
        from kernels.common.attention_bwd_comgr import pin_comgr_cache
    except Exception as exc:  # noqa: BLE001 - see the docstring
        config.issue_config_time_warning(
            pytest.PytestConfigWarning(f"comgr cache not placed: {exc!r}"),
            stacklevel=2,
        )
        return
    pin_comgr_cache()


def pytest_collection_finish(session):
    """``ROCKE_BWD_PREBUILD=1``: compile the selected backward tests' kernels
    once into ``ROCKE_BWD_HSACO_CACHE`` (``tests/_attention_bwd_prebuild.py``)."""
    if os.environ.get("ROCKE_BWD_PREBUILD", "").strip() not in ("", "0"):
        from tests._attention_bwd_prebuild import prebuild_session

        prebuild_session(session)


def pytest_terminal_summary(terminalreporter):
    """With ``ROCKE_BWD_HSACO_CACHE``: one ``bwd-hsaco-cache:`` line of this
    session's disk-cache counters (``misses`` = kernels compiled here)."""
    ac = sys.modules.get("kernels.common.attention_bwd_cache")
    if ac is None or not os.environ.get("ROCKE_BWD_HSACO_CACHE", "").strip():
        return
    stats = ac.env_cache_stats()
    terminalreporter.write_line(
        "bwd-hsaco-cache: " + " ".join(f"{k}={v}" for k, v in stats.items())
    )


@pytest.fixture(autouse=True)
def _restore_attention_arch_state():
    """Undo any write to the process-wide arch memo and its derived cache.

    ``attention_unified._RESOLVED_ATTENTION_ARCH`` memoizes the real device arch
    on first resolve, and a dozen tests pin it directly to exercise a specific
    arch. One that leaves it set -- or cleared -- changes what every later test
    resolves, which surfaces as order-dependent failures on a GPU runner and not
    at all on a CPU one. Restoring it here makes the leak class impossible
    rather than relying on each test's own teardown.

    ``_2D_LAUNCH_META`` and ``_2D_KV_ADDR_LIMITS`` are *cleared*, not restored:
    they are pure memos whose entries are derived from whatever arch was
    resolved when they were computed, so a pinned-gfx942 entry must not be
    served back to a gfx950 test. ``test_attn_k_slice_hd`` and
    ``test_attn_bf16_d128_ring`` clear the launch meta by hand today; this makes
    that unnecessary.

    Deliberately NOT covered here: ``HIPDNN_GFX942_*`` env overrides. An env leak
    belongs to the test that pops them (``monkeypatch.delenv``), not to a blanket
    conftest snapshot -- a snapshot would mask the leak rather than fix it.
    """
    # Looked up, not imported: this fixture runs for every test in the tree,
    # including ones with nothing to do with attention. Forcing the import here
    # would turn any import regression in ``attention_unified`` into a tree-wide
    # setup error. A test that never imported the module cannot have written the
    # memo, and ``None`` is the module's pristine value, so the not-imported
    # branch restores correctly either way.
    _MOD = "kernels.common.attention_unified"
    au = sys.modules.get(_MOD)
    prev = au._RESOLVED_ATTENTION_ARCH if au is not None else None
    try:
        yield
    finally:
        au = sys.modules.get(_MOD)
        if au is not None:
            au._RESOLVED_ATTENTION_ARCH = prev
            au._2D_LAUNCH_META.clear()
            au._2D_KV_ADDR_LIMITS.clear()


def _memo_max(raw) -> int:
    """``ROCKE_BWD_MEMO_MAX``: unset or empty = 8; 0 or less = off."""
    raw = (raw or "").strip()
    if not raw:
        return 8
    try:
        return int(raw)
    except ValueError:
        raise pytest.UsageError(
            f"ROCKE_BWD_MEMO_MAX must be an integer (0 = off), got {raw!r}"
        ) from None


_BWD_MEMO_MAX = _memo_max(os.environ.get("ROCKE_BWD_MEMO_MAX"))
# The attention backward test modules memoize every kernel they build;
# only they are bounded and regrouped below.
_BWD_TEST_PREFIXES = ("test_attention_bwd", "test_attention_dense_bwd")
# Backward module -> its memos, filled at collection. Only modules with
# collected tests are recorded, so a memo must be called only from its own
# module (true today); one imported elsewhere would not be bounded.
_memo_modules: dict = {}


def _is_bwd_test_module(mod) -> bool:
    path = getattr(mod, "__file__", None) or ""
    if not os.path.basename(path).startswith(_BWD_TEST_PREFIXES):
        return False
    # pytest keeps the path it was given; resolve it like _TESTROOT so a
    # symlinked checkout still matches.
    return os.path.dirname(os.path.realpath(path)) == str(_TESTROOT)


def _module_caches(mod) -> list:
    """The ``functools.cache`` / ``lru_cache`` helpers defined in ``mod``."""
    return [
        obj
        for obj in vars(mod).values()
        if getattr(obj, "__module__", None) == mod.__name__
        and callable(getattr(obj, "cache_info", None))
    ]


def _driven_caches(mod) -> list:
    """The memos of ``mod`` and of the modules it names in ``MEMO_MODULES``
    (modules whose tests it calls without collecting them)."""
    fns = _module_caches(mod)
    for other in getattr(mod, "MEMO_MODULES", ()):
        fns += _module_caches(other)
    return fns


def pytest_runtest_teardown(item, nextitem):
    """Bound the backward test modules' kernel memos.

    Those modules wrap kernel build and lowering in an unbounded ``@cache``
    (``kernel_of``, ``ir_of``, ``_kernel``, ...). Every built kernel and its
    ``.ll`` text then stays alive for the life of the process, about 1-5 MB
    per test, so ``pytest -n N`` workers grow by gigabytes and get OOM-killed.
    A memo holding more than ``ROCKE_BWD_MEMO_MAX`` entries
    (default 8; 0 = never bound) is cleared once the last test of a parameter
    set is done, never in the middle of one. :func:`_group_by_parameter_set`
    runs the tests of one parameter set back to back, so most tests of one
    kernel share its build.

    Cost: a kernel is rebuilt when a later parameter set uses it again, for
    example after a test that sweeps every kernel, or in the ``*_sched``
    modules, whose reuse is thousands of tests apart. Measured, one process:
    ``test_attention_bwd_unified.py`` 530 -> 1,066 builds and 76 -> 137 s;
    ``test_attention_bwd_ir.py -k "gfx942 and debug"`` 1,182 -> 1,405 builds
    and 61 -> 128 s. Other test modules are not touched."""
    if getattr(item, "module", None) not in _memo_modules:
        return
    from tests.run_device_shards import shard_key

    if nextitem is not None and shard_key(nextitem) == shard_key(item):
        return
    for fns in _memo_modules.values():
        for fn in fns:
            if fn.cache_info().currsize > _BWD_MEMO_MAX:
                fn.cache_clear()


def _group_by_parameter_set(items: list) -> None:
    """In a backward test module with a kernel memo, run every test of one
    parameter set back to back (the ``ROCKE_TEST_SHARD`` key: module plus
    parameter id), in first-seen order. Each test function otherwise walks
    every kernel in turn, so a bounded memo would rebuild them all for the
    next function. Every other module keeps its order. Also records each
    such module's memos in ``_memo_modules`` for
    :func:`pytest_runtest_teardown`."""
    from tests.run_device_shards import shard_key

    if _BWD_MEMO_MAX <= 0:
        return
    memo, first = {}, {}
    keys = []
    for i, item in enumerate(items):
        mod = getattr(item, "module", None)
        if mod is not None and mod not in memo:
            fns = _driven_caches(mod) if _is_bwd_test_module(mod) else []
            memo[mod] = bool(fns)
            if fns:
                _memo_modules[mod] = fns
        key = shard_key(item) if mod is not None and memo[mod] else item.nodeid
        first.setdefault(key, i)
        keys.append(first[key])
    order = {id(item): k for item, k in zip(items, keys)}
    items.sort(key=lambda item: order[id(item)])


def pytest_sessionstart(session):
    from reference_common.pytest_support import start_reference_session

    start_reference_session(session.config)


def pytest_sessionfinish(session, exitstatus):
    if not session.config.getoption("--rocke-exit-77-if-gpu-skipped"):
        return
    from reference_common.pytest_support import gpu_skipped_exit_status

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    stats = reporter.stats if reporter is not None else {}
    session.exitstatus = gpu_skipped_exit_status(stats, exitstatus)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """``--rocke-reference-arch``: keep that arch's reference cases; then
    ``ROCKE_TEST_SHARD=i[,j...]/n``: keep the items of those shards (see
    ``rocke.tests.ctest_shard``; unset: every item); then group the tests
    of one kernel (:func:`_group_by_parameter_set`). When the run loads the
    ``rocke.tests.ctest_shard`` plugin, the plugin selects the shard after
    this hook; the quarantine (``rocke.tests.quarantine``) skips its tests
    after this hook and before the shard plugin."""
    from reference_common.pytest_support import select_reference_items
    from rocke.tests import ctest_shard
    from tests._affordable_lane import mark_exhaustive_items

    mark_exhaustive_items(items)
    select_reference_items(config, items)
    shard = os.environ.get(ctest_shard.SHARD_ENV, "").strip()
    if shard and not ctest_shard.owns_selection(config):
        ctest_shard.select_items(config, items)
    _group_by_parameter_set(items)
