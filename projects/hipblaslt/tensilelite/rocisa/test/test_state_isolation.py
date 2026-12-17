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


def test_class_and_function_guards_isolate_sibling_items(tmp_path):
    (tmp_path / "conftest.py").write_text(
        "import importlib.util\n"
        f"spec = importlib.util.spec_from_file_location('_rocisa_conftest', {str(_TEST_DIR / 'conftest.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "_clean_rocisa_collection_cache = mod._clean_rocisa_collection_cache\n"
        "_isolate_rocisa_state_module = mod._isolate_rocisa_state_module\n"
        "_isolate_rocisa_state_class = mod._isolate_rocisa_state_class\n"
        "_isolate_rocisa_state = mod._isolate_rocisa_state\n"
    )
    (tmp_path / "test_siblings.py").write_text(
        "import pytest, rocisa\n"
        "def _dirty(isa, wave, name, msb):\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    ri.setKernel(isa, wave)\n"
        "    _ = ri.getAsmCaps()\n"
        "    ri.setVgprIdx(name, msb)\n"
        "    ri.setVgprMsb(msb)\n"
        "    ri.setForceScaledWMMA(True)\n"
        "    opts = ri.getOutputOptions()\n"
        "    opts.outputNoComment = True\n"
        "    ri.setOutputOptions(opts)\n"
        "def _assert_clean():\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    k = ri.getKernel()\n"
        "    assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0)\n"
        "    assert dict(ri.getVgprIdx()) == {}\n"
        "    assert ri.getVgprMsb() == 0\n"
        "    assert ri.getForceScaledWMMA() is False\n"
        "    assert ri.getOutputOptions().outputNoComment is False\n"
        "    assert not ri.isInit()\n"
        "def test_1_fn_producer():\n"
        "    _dirty((12, 5, 0), 32, 'fn_leak', 7)\n"
        "def test_2_fn_consumer():\n"
        "    _assert_clean()\n"
        "@pytest.fixture(scope='class')\n"
        "def _free_fn_class_fixture():\n"
        "    _dirty((12, 5, 0), 32, 'free_cls_leak', 9)\n"
        "def test_3_free_fn_with_class_fixture(_free_fn_class_fixture):\n"
        "    assert tuple(rocisa.rocIsa.getInstance().getKernel().isa) == (12, 5, 0)\n"
        "def test_4_after_free_fn_class_fixture():\n"
        "    _assert_clean()\n"
        "class Test5ClassProducer:\n"
        "    @pytest.fixture(scope='class', autouse=True)\n"
        "    def _cls_fixture(self):\n"
        "        _dirty((12, 5, 0), 32, 'cls_leak', 11)\n"
        "    def test_in_producer(self):\n"
        "        assert tuple(rocisa.rocIsa.getInstance().getKernel().isa) == (12, 5, 0)\n"
        "class Test6ClassConsumer:\n"
        "    def test_in_consumer(self):\n"
        "        _assert_clean()\n"
    )
    res = _run_isolated_pytest(str(tmp_path / "test_siblings.py"))
    assert res.returncode == 0, res.stdout + res.stderr
    assert "6 passed" in res.stdout, res.stdout + res.stderr


def _make_fake_tool(directory, name="fake_rocm_tool"):
    directory.mkdir(parents=True, exist_ok=True)
    ext = ".cmd" if sys.platform == "win32" else ""
    tool = directory / f"{name}{ext}"
    tool.write_text("@echo off\n" if sys.platform == "win32" else "#!/bin/sh\n")
    if sys.platform != "win32":
        tool.chmod(0o755)
    return tool


def test_rocm_tool_splits_multipath_rocm_path(tmp_path, monkeypatch):
    conftest = _load_conftest()
    tool = _make_fake_tool(tmp_path / "rocm" / "bin")
    monkeypatch.setenv(
        "ROCM_PATH",
        os.pathsep.join([str(tmp_path / "missing"), str(tmp_path / "rocm")]),
    )
    found = conftest._rocm_tool("fake_rocm_tool")
    assert found is not None
    assert Path(found).samefile(tool)


def test_rocm_tool_prefers_llvm_bin_over_bin(tmp_path, monkeypatch):
    conftest = _load_conftest()
    _make_fake_tool(tmp_path / "rocm" / "bin")
    llvm_tool = _make_fake_tool(tmp_path / "rocm" / "lib" / "llvm" / "bin")
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    found = conftest._rocm_tool("fake_rocm_tool")
    assert found is not None
    assert Path(found).samefile(llvm_tool)


def test_rocm_tool_falls_back_to_rocm_sdk_root_when_rocm_path_unset(tmp_path, monkeypatch):
    conftest = _load_conftest()
    sdk_root = tmp_path / "pip_sdk"
    llvm_tool = _make_fake_tool(sdk_root / "lib" / "llvm" / "bin")
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(conftest, "_detect_rocm_sdk_root", lambda: str(sdk_root))
    found = conftest._rocm_tool("fake_rocm_tool")
    assert found is not None
    assert Path(found).samefile(llvm_tool)


def test_detect_rocm_sdk_root_uses_python_module_when_present(tmp_path, monkeypatch):
    conftest = _load_conftest()
    conftest._detect_rocm_sdk_root.cache_clear()
    sdk_root = tmp_path / "_rocm_sdk_devel"
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=f"{sdk_root}\n", stderr="")

    monkeypatch.setattr(conftest.importlib.util, "find_spec", lambda name: object() if name == "rocm_sdk" else None)
    monkeypatch.setattr(conftest.subprocess, "run", fake_run)
    try:
        assert conftest._detect_rocm_sdk_root() == str(sdk_root)
        assert calls == [[sys.executable, "-m", "rocm_sdk", "path", "--root"]]
    finally:
        conftest._detect_rocm_sdk_root.cache_clear()
