# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression tests for rocisa pytest state isolation."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import rocisa

_TEST_DIR = Path(__file__).resolve().parent


def _load_conftest():
    spec = importlib.util.spec_from_file_location("_rocisa_test_conftest", _TEST_DIR / "conftest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _clean_pytest_env():
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    return env


def _run_isolated_pytest(*args):
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-p",
            "no:xdist",
            "-p",
            "no:cacheprovider",
            "-q",
            "--no-header",
            *args,
        ],
        capture_output=True,
        text=True,
        env=_clean_pytest_env(),
    )


def test_preserve_rocisa_kernel_state_restores_pinned_state():
    conftest = _load_conftest()
    ri = conftest._select_isa((9, 4, 2), 64)
    ri.setVgprIdx("saved", 7)
    ri.setVgprMsb(23)
    ri.setForceScaledWMMA(True)
    opts = ri.getOutputOptions()
    opts.outputNoComment = True
    ri.setOutputOptions(opts)

    with conftest._preserve_rocisa_kernel_state():
        conftest._select_isa((12, 5, 0), 32)
        ri.setVgprIdx("leaked", 11)
        ri.setVgprMsb(31)
        ri.setForceScaledWMMA(False)
        inner_opts = ri.getOutputOptions()
        inner_opts.outputNoComment = False
        ri.setOutputOptions(inner_opts)

    kernel = ri.getKernel()
    assert tuple(kernel.isa) == (9, 4, 2)
    assert kernel.wavefrontSize == 64
    assert dict(ri.getVgprIdx()) == {"saved": 7}
    assert ri.getVgprMsb() == 23
    assert ri.getForceScaledWMMA() is True
    assert ri.getOutputOptions().outputNoComment is True


def test_preserve_rocisa_kernel_state_restores_unpinned_kernel():
    conftest = _load_conftest()
    ri = rocisa.rocIsa.getInstance()
    ri.setKernel((0, 0, 0), 0)

    with conftest._preserve_rocisa_kernel_state():
        conftest._select_isa((12, 5, 0), 32)

    kernel = ri.getKernel()
    assert tuple(kernel.isa) == (0, 0, 0)
    assert kernel.wavefrontSize == 0


def test_preserve_rocisa_kernel_state_hygiene_on_capability_cache():
    conftest = _load_conftest()
    ri = rocisa.rocIsa.getInstance()
    ri.setData({})
    ri.setKernel((0, 0, 0), 0)
    assert not ri.isInit()

    # Cold lookup before init() inserts an empty IsaInfo via operator[];
    # teardown must drop it so a later init() actually probes capabilities.
    with conftest._preserve_rocisa_kernel_state():
        ri.setKernel((9, 4, 2), 64)
        assert ri.getAsmCaps() == {}
        assert ri.isInit()

    assert not ri.isInit()
    assert ri.getData() == {}

    # A genuine probe inside the scope is retained, while wiping or replacing
    # pre-existing entries via setData() is undone on exit.
    with conftest._preserve_rocisa_kernel_state():
        conftest._select_isa((9, 4, 2), 64)
        probed_caps = (
            dict(ri.getAsmCaps()),
            dict(ri.getArchCaps()),
            dict(ri.getRegCaps()),
            dict(ri.getAsmBugs()),
        )
        assert probed_caps[0]

    assert any(tuple(k) == (9, 4, 2) for k in ri.getData())

    with conftest._preserve_rocisa_kernel_state():
        ri.setData({})
        assert not ri.isInit()

    ri.setKernel((9, 4, 2), 64)
    assert (
        dict(ri.getAsmCaps()),
        dict(ri.getArchCaps()),
        dict(ri.getRegCaps()),
        dict(ri.getAsmBugs()),
    ) == probed_caps

    key = next(k for k in ri.getData() if tuple(k) == (9, 4, 2))
    with conftest._preserve_rocisa_kernel_state():
        ri.setData({key: rocisa.IsaInfo()})
        ri.setKernel((9, 4, 2), 64)
        assert ri.getAsmCaps() == {}

    ri.setKernel((9, 4, 2), 64)
    assert (
        dict(ri.getAsmCaps()),
        dict(ri.getArchCaps()),
        dict(ri.getRegCaps()),
        dict(ri.getAsmBugs()),
    ) == probed_caps


def test_session_fixture_drops_preexisting_empty_cache_entries():
    script = (
        "import pytest, rocisa\n"
        "ri = rocisa.rocIsa.getInstance()\n"
        "assert ri.getAsmCaps() == {}\n"
        "assert ri.isInit()\n"
        "rc = pytest.main([\n"
        "    '-o', 'addopts=', '-p', 'no:xdist', '-p', 'no:cacheprovider', '-q',\n"
        f"    {str(_TEST_DIR / 'test_code.py') + '::test_signature_metadata_version'!r},\n"
        "])\n"
        "assert rc == 0, rc\n"
        "assert not ri.isInit(), [tuple(k) for k in ri.getData()]\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_clean_pytest_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_collection_does_not_pin_rocisa_kernel():
    script = (
        "import pytest, rocisa\n"
        "rc = pytest.main([\n"
        "    '-o', 'addopts=', '-p', 'no:xdist', '-p', 'no:cacheprovider',\n"
        "    '--collect-only', '-q',\n"
        f"    {str(_TEST_DIR / 'test_container.py')!r},\n"
        f"    {str(_TEST_DIR / 'test_base.py')!r},\n"
        f"    {str(_TEST_DIR / 'test_code.py')!r},\n"
        "])\n"
        "assert rc == 0, rc\n"
        "ri = rocisa.rocIsa.getInstance()\n"
        "k = ri.getKernel()\n"
        "assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0), (tuple(k.isa), k.wavefrontSize)\n"
        "assert not ri.isInit(), list(ri.getData())\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=_clean_pytest_env(),
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_module_fixture_leak_does_not_reach_unpinned_consumer(tmp_path):
    consumer = tmp_path / "test_unpinned_consumer.py"
    consumer.write_text(
        "import rocisa\n"
        "\n"
        "def test_incoming_rocisa_state_is_clean():\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    k = ri.getKernel()\n"
        "    assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0)\n"
        "    assert dict(ri.getVgprIdx()) == {}\n"
        "    assert ri.getVgprMsb() == 0\n"
        "    assert ri.getForceScaledWMMA() is False\n"
        "    assert ri.getOutputOptions().outputNoComment is False\n"
        "    assert all(\n"
        "        v.asmCaps or v.archCaps or v.regCaps or v.asmBugs\n"
        "        for v in ri.getData().values()\n"
        "    )\n"
    )
    res = _run_isolated_pytest(
        f"{_TEST_DIR / 'test_async_store.py'}::test_swaitasynccnt_emits",
        str(consumer),
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "2 passed" in res.stdout, res.stdout + res.stderr


def test_gfx1250_module_does_not_break_macro_inline_in_same_worker():
    # Select only explicit node IDs so Debug coverage builds never execute
    # test_macro_inline.py::test_prnd_generator (deselected in tox.ini).
    res = _run_isolated_pytest(
        f"{_TEST_DIR / 'test_async_store.py'}::test_swaitasynccnt_emits",
        f"{_TEST_DIR / 'test_macro_inline.py'}::test_vmagic_div_algo2",
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "2 passed" in res.stdout, res.stdout + res.stderr
