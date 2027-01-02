# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The generator session, with its lock, its state and its rejection capture."""

import contextlib
import subprocess
import sys
import threading

import pytest

from ...Common.GlobalParameters import globalParameters
from .. import generator, logic_loader
from ..space import config


def fresh(code):
    """Run ``code`` in a new interpreter, where nothing of the generator is loaded yet."""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


def test_the_module_loads_without_the_generator():
    """A process may share the lock without paying for the generator."""
    loaded = fresh(
        "import sys, tensilelite.Kintsugi.generator\n"
        "print(sorted(name for name in sys.modules if name.split('.')[0] in "
        "('tensilelite', 'rocisa')))"
    )
    assert loaded == str(["tensilelite", "tensilelite.Kintsugi", "tensilelite.Kintsugi.generator"])


def test_a_session_restores_the_generator_state_after_an_error():
    before = dict(globalParameters)
    with pytest.raises(RuntimeError, match="the derivation broke"), generator.generator_state():
        globalParameters["CodeObjectVersion"] = "changed inside the session"
        raise RuntimeError("the derivation broke")
    assert dict(globalParameters) == before


def test_an_activation_waits_for_the_holder_of_the_lock():
    """``space.config`` derives under ``LOCK``, so whoever holds it keeps activations out."""
    entered = threading.Event()

    def activate():
        with config._isolated():
            entered.set()

    worker = threading.Thread(target=activate, daemon=True)
    with generator.LOCK, generator.LOCK:  # re-entrant for its holder
        worker.start()
        assert not entered.wait(0.5)
    assert entered.wait(60)
    worker.join(60)
    assert not worker.is_alive()


def test_an_activation_and_its_toolchain_probe_wait_for_a_session_under_the_lock(monkeypatch):
    """Sessions and probes do not lock; ``space.config`` holds ``LOCK`` around both. A second
    session and an activation's real probe wait for the session that has the lock."""
    from ..space import activate_config
    from .space_cases import FIXTURES

    real, sessions, order, failures = config.toolchain, config.generator_state, [], []
    inside, release, probing = threading.Event(), threading.Event(), threading.Event()
    waiting, entered, lock = threading.Semaphore(0), [], config.LOCK

    class Watched:  # the lock, telling when a contender asks for it
        def __enter__(self):
            waiting.release()
            return lock.__enter__()

        def __exit__(self, *error):
            return lock.__exit__(*error)

    @contextlib.contextmanager
    def session_state():
        entered.append(threading.get_ident())
        with sessions():
            yield

    def gated(arch):
        probing.set()
        found = real(arch)
        order.append("probe")
        return found

    monkeypatch.setattr(config, "LOCK", Watched())
    monkeypatch.setattr(config, "generator_state", session_state)
    monkeypatch.setattr(config, "toolchain", gated)

    def first():
        with generator.LOCK, generator.generator_state():
            inside.set()
            if not release.wait(60):
                failures.append("the holder was never released")
            order.append("first")

    def session():
        with config._isolated():
            order.append("session")

    def activation():
        activate_config(FIXTURES / "config_gfx942.yaml", arch="gfx942", permutations=[0])

    def guarded(run):
        def worker():
            try:
                run()
            except BaseException as error:  # surfaced below
                failures.append(error)

        return worker

    threads = [
        threading.Thread(target=guarded(run), daemon=True) for run in (first, session, activation)
    ]
    started = []
    try:
        threads[0].start()
        started.append(threads[0])
        assert inside.wait(60)
        for thread in threads[1:]:
            thread.start()
            started.append(thread)
        # both contenders ask for the lock, and neither enters a session or probes while the
        # first session has it
        assert waiting.acquire(timeout=60) and waiting.acquire(timeout=60)
        assert not probing.wait(1.0) and entered == [] and order == []
        assert all(thread.is_alive() for thread in threads)
    finally:
        release.set()
        for thread in started:
            thread.join(120)
    assert started == threads and not any(thread.is_alive() for thread in threads)
    assert not failures and probing.is_set() and len(set(entered)) == 2
    assert order[0] == "first" and sorted(order[1:]) == ["probe", "session"]


def test_the_holder_of_the_lock_may_nest_a_session_and_a_probe():
    """Sessions do not lock. Under the caller's ``LOCK`` they nest, around a real probe."""
    import rocisa

    from ...Common.ValidParameters import validParameters

    def state():
        cached = sorted(map(str, rocisa.rocIsa.getInstance().getData()))
        return dict(globalParameters), list(validParameters["ISA"]), cached

    before = state()
    with generator.LOCK, generator.generator_state():
        globalParameters["CodeObjectVersion"] = "set by the outer session"
        outer = state()
        with generator.generator_state():
            assembler, capabilities = logic_loader.toolchain("gfx942")
        assert state() == outer  # the inner session put back what it found
    assert assembler is not None and capabilities
    assert state() == before


def test_the_capture_restores_modules_first_imported_inside_it():
    """A validator loaded during a capture binds the recorder; leaving the capture frees it.

    Checked in a fresh interpreter, because this process has every validator loaded.
    """
    found = fresh(
        "import sys\n"
        "from tensilelite.Kintsugi import generator\n"
        "from tensilelite.SolutionStructs import Utilities\n"
        "real = Utilities.reject\n"
        "late = 'tensilelite.SolutionStructs.Validators.MatrixInstruction'\n"
        "early = late in sys.modules\n"
        "with generator.rejections() as first:\n"
        "    from tensilelite import BenchmarkProblems\n"
        "    sys.modules[late].reject({}, False, 'one')\n"
        "stale = sorted(name for name, module in sys.modules.items()\n"
        "    if name.startswith('tensilelite.') and getattr(module, 'reject', real) is not real)\n"
        "with generator.rejections() as second:\n"
        "    sys.modules[late].reject({}, False, 'two')\n"
        "print([early, stale, first, second])\n"
    )
    assert found == str([False, [], ["one"], ["two"]])


def test_the_names_utilities_import_are_the_same_objects():
    """utilities/kintsugi imports these names."""
    assert config._generator_state is generator.generator_state
    assert config._rejections is generator.rejections
    assert logic_loader._toolchain is logic_loader.toolchain
