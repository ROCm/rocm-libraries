# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Shared test setup for what each test needs beyond Python, the operand budget of zero-shot
sizes, and the browser of page tests.

``generator``, ``origami``, ``rocm_origami``, ``browser``, ``shipped_logic`` and ``docs``
identify tests that need rocisa, ``origami-score``, the ``origami`` Python package, a browser,
the shipped logic tree or Sphinx. Tests can declare these markers directly. The shared
``prerequisites`` module also derives them from skip reasons.
``KINTSUGI_TEST_NO_SKIP=1`` fails skips for known prerequisites, ``all`` fails any skip,
and ``KINTSUGI_TEST_REQUIRE`` names the markers a selection must still hold.

Every test runs with a recorded operand budget (``operand_budget``) and with no MX case on
the made-up architecture ``gfxX`` (``synthetic_target_has_no_mx_cases``).

``KINTSUGI_CHROMIUM`` names a Chromium executable, or is exactly ``1`` to ask for the
browser Playwright installed, which is its Chromium if present, else its headless shell. The
browser tests stay skipped while the variable is unset. A named executable that does not
exist is an error, never replaced by another browser. Nothing is resolved, and the
browser variable is never changed, until a browser test asks for the executable.
"""

import functools
import os
import shutil
import sys
from pathlib import Path

import pytest
from tensilelite.Kintsugi.tests import prerequisites

VARIABLE = "KINTSUGI_CHROMIUM"
AUTOMATIC = "1"
# Tests that use a prerequisite without a skip of their own, each as (marker, "file::test").
# They take the marker, and skip without the prerequisite, here.
UNGATED = (
    ("generator", "test_advisor.py::test_finds_the_exact_problem_type_and_its_pool"),
    (
        "generator",
        "test_space_evidence.py"
        "::test_influence_edges_cover_the_launch_couplings_of_the_runtime_graph",
    ),
    ("generator", "test_zeroshot.py::test_mac_thread_tiles_must_be_multiples_of_the_vector_width"),
)


def absent() -> dict:
    """The skip reason of each prerequisite an ungated test can need and this run lacks."""
    reasons = {}
    if not prerequisites.generator_available():
        reasons["generator"] = "requires the TensileLite rocisa module"
    if not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")):
        reasons["origami"] = "set KINTSUGI_SCORER or put origami-score on PATH"
    return reasons


def pytest_configure(config):
    prerequisites.register(config)
    prerequisites.hide_unbuilt_rocisa(config)


def pytest_pycollect_makemodule(module_path, parent):
    if module_path.parent != Path(__file__).parent:
        return None
    return prerequisites.Module.from_parent(parent, path=module_path)


def pytest_collection_modifyitems(items):
    here = Path(__file__).parent
    prerequisites.mark(items, here)
    reasons = absent()
    for item in items:
        if item.path.parent != here:
            continue
        name = f"{item.path.name}::{getattr(item, 'originalname', None) or item.name}"
        for marker, test in UNGATED:
            if name == test:
                item.add_marker(marker)
                if marker in reasons:
                    item.add_marker(pytest.mark.skip(reason=reasons[marker]))


def pytest_collection_finish(session):
    prerequisites.require_groups(session.items)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport():
    outcome = yield
    prerequisites.require(outcome.get_result())


@pytest.fixture(autouse=True)
def operand_budget(monkeypatch):
    """Record a 16 GiB operand budget for the test.

    Zero-shot synthesis assumes no device memory (``shapes.domain``), and the scorer the tests
    run with reports none, so a test that synthesizes needs the recorded setting.
    """
    from kintsugi.advisor.zeroshot import shapes

    monkeypatch.setenv(shapes.MEMORY_SETTING, str(16 << 30))


@pytest.fixture(autouse=True)
def synthetic_target_has_no_mx_cases(monkeypatch):
    """gfxX is a made-up architecture, so the coverage gate has no MX case of it to probe."""
    from kintsugi.advisor.zeroshot import coverage

    monkeypatch.setitem(coverage._MX, "gfxX", {})


@pytest.fixture(autouse=True)
def worker_state_stays_in_its_test(monkeypatch):
    """Put back what a library worker's initializer sets, after a test that ran it in this
    process (a job test's pool of threads does). That is the build-check slots, the job's
    cancellation event and the thread variables. The next test starts in a process no budget
    started. The driver is not imported for it, since a test that never loaded it has no
    event."""
    from kintsugi.advisor.zeroshot import budget

    driver = "kintsugi.advisor.zeroshot.driver"
    event = getattr(sys.modules.get(driver), "_CANCELLED", None)
    monkeypatch.setitem(budget._WORKER, "build_checks", budget._WORKER["build_checks"])
    for name in budget.THREAD_VARIABLES:
        if name in os.environ:
            monkeypatch.setenv(name, os.environ[name])
        else:
            monkeypatch.setenv(name, "")  # recorded as unset, so undone to no variable
            monkeypatch.delenv(name)
    yield
    if driver in sys.modules:
        sys.modules[driver]._CANCELLED = event


def _playwright_executable() -> str:
    """Where Playwright's own Chromium would be. Skips when Playwright is not installed."""
    sync_api = pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    with sync_api.sync_playwright() as playwright:
        return playwright.chromium.executable_path


def installed(locate=_playwright_executable) -> str | None:
    """The Chromium Playwright installed, or its headless shell, if either exists."""
    chromium = Path(locate())
    if chromium.is_file():
        return str(chromium)
    # <cache>/chromium-<rev>/chrome-<platform>/chrome beside
    # <cache>/chromium_headless_shell-<rev>/chrome-headless-shell-<platform>/chrome-headless-shell
    build = chromium.parent.parent.name.replace("chromium-", "chromium_headless_shell-", 1)
    platform = chromium.parent.name.replace("chrome-", "chrome-headless-shell-", 1)
    shell = chromium.parents[2] / build / platform / "chrome-headless-shell"
    return str(shell) if shell.is_file() else None


def resolve(value: str | None, find=installed) -> str:
    """The executable a browser test launches for a value of ``KINTSUGI_CHROMIUM``.

    Unset skips the test. ``1`` uses Playwright's browser, and skips when there is none.
    Any other value is a path, and a path that names no file fails the test.
    """
    if not value:
        pytest.skip(f"optional browser test: set {VARIABLE}")
    if value == AUTOMATIC:
        found = find()
        if found is None:
            pytest.skip(f"{VARIABLE}=1, and Playwright installed no Chromium")
        return found
    if not Path(value).is_file():
        pytest.fail(f"{VARIABLE}={value!r} names no executable file", pytrace=False)
    return value


@functools.cache
def _resolved(value: str) -> str:
    return resolve(value)


def chromium_executable() -> str:
    """The browser for this run, resolved once, on the first browser test that asks."""
    value = os.environ.get(VARIABLE)
    if not value:
        pytest.skip(f"optional browser test: set {VARIABLE}")
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    return _resolved(value)
