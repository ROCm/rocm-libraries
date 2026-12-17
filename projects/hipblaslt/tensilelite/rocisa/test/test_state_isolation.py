# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Regression tests for rocisa pytest state isolation."""

import importlib.util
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


def test_collection_does_not_pin_rocisa_kernel():
    script = (
        "import pytest, rocisa\n"
        f"rc = pytest.main(['--collect-only', '-q', {str(_TEST_DIR / 'test_container.py')!r}, "
        f"{str(_TEST_DIR / 'test_base.py')!r}, {str(_TEST_DIR / 'test_code.py')!r}])\n"
        "assert rc == 0, rc\n"
        "k = rocisa.rocIsa.getInstance().getKernel()\n"
        "assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0), (tuple(k.isa), k.wavefrontSize)\n"
    )
    res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


def test_gfx1250_module_does_not_break_macro_inline_in_same_worker():
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--no-header",
            str(_TEST_DIR / "test_async_store.py"),
            str(_TEST_DIR / "test_macro_inline.py"),
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stdout + res.stderr
