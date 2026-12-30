# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Contracts for shared capability data, the skip policy and cache priming."""

import copy
import os
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace

import pytest
import rocisa

import toolchain_test_helpers as helpers
from tensilelite.Common.Architectures import SUPPORTED_ISA
from tensilelite.Common.Types import IsaInfo, IsaVersion
from rocisa_test_state import preserve_rocisa_kernel_state


@pytest.mark.parametrize("arch", ["gfx1200", (12, 0, 0)])
def test_use_isa_reselects_warm_target_and_wavefront(arch, monkeypatch):
    shared = helpers.shared_isa_info_map(arch)
    helpers.shared_isa_info_map("gfx942")

    def unexpected_probe():
        pytest.fail("selecting a warm ISA must not validate or probe the compiler again")

    monkeypatch.setattr(helpers, "cxx_compiler", unexpected_probe)
    ri = helpers.use_isa(arch, 32)
    assert tuple(ri.getKernel().isa) == (12, 0, 0)
    assert ri.getKernel().wavefrontSize == 32
    assert ri.getArchCaps()["NoSDWA"]

    helpers.use_isa("gfx942", 64)
    assert not ri.getArchCaps()["NoSDWA"]
    assert helpers.use_isa(arch, 64) is ri
    assert tuple(ri.getKernel().isa) == (12, 0, 0)
    assert ri.getKernel().wavefrontSize == 64
    assert ri.getArchCaps()["NoSDWA"]
    assert helpers.shared_isa_info_map(arch) is shared


def test_isa_arguments_of_any_form_share_one_map_with_isa_version_keys():
    # A plain tuple equals and hashes like an IsaVersion; the shared map must not
    # take its key type from whichever form reached the cache first.
    for arch in ("gfx1200", (12, 0, 0), IsaVersion(12, 0, 0)):
        assert type(helpers._isa_of(arch)) is IsaVersion
        assert helpers.shared_isa_info_map(arch) is helpers.shared_isa_info_map("gfx1200")
    assert all(type(isa) is IsaVersion for isa in helpers.shared_isa_info_map((12, 0, 0)))


def test_use_isa_state_can_be_restored():
    ri = helpers.use_isa("gfx942", 64)
    ri.setVgprIdx("saved", 7)
    ri.setVgprMsb(23)
    ri.setForceScaledWMMA(True)
    opts = ri.getOutputOptions()
    opts.outputNoComment = True
    ri.setOutputOptions(opts)
    with preserve_rocisa_kernel_state():
        helpers.use_isa("gfx1200", 32)
        ri.setVgprIdx("temporary", 11)
        ri.setVgprMsb(31)
        ri.setForceScaledWMMA(False)
        inner_opts = ri.getOutputOptions()
        inner_opts.outputNoComment = False
        ri.setOutputOptions(inner_opts)

    assert tuple(ri.getKernel().isa) == (9, 4, 2)
    assert ri.getKernel().wavefrontSize == 64
    assert dict(ri.getVgprIdx()) == {"saved": 7}
    assert ri.getVgprMsb() == 23
    assert ri.getForceScaledWMMA()
    assert ri.getOutputOptions().outputNoComment is True


def test_preserve_rocisa_kernel_state_cleans_empty_cache_entries_and_restores_replaced():
    ri = rocisa.rocIsa.getInstance()
    ri.setData({})
    ri.setKernel((0, 0, 0), 0)
    assert not ri.isInit()

    # Cold lookup before init() inserts an empty IsaInfo via operator[];
    # teardown must drop it so a later init() actually probes capabilities.
    with preserve_rocisa_kernel_state():
        ri.setKernel((9, 4, 2), 64)
        assert ri.getAsmCaps() == {}
        assert ri.isInit()

    assert not ri.isInit()
    assert ri.getData() == {}

    # Probed entries are retained, while setData() wipes or replacements of
    # pre-existing entries are undone on exit.
    with preserve_rocisa_kernel_state():
        ri.init((9, 4, 2), helpers.cxx_compiler(), False)
        ri.setKernel((9, 4, 2), 64)
        probed_caps = (
            dict(ri.getAsmCaps()),
            dict(ri.getArchCaps()),
            dict(ri.getRegCaps()),
            dict(ri.getAsmBugs()),
        )
        assert probed_caps[0]

    assert any(tuple(k) == (9, 4, 2) for k in ri.getData())

    with preserve_rocisa_kernel_state():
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
    with preserve_rocisa_kernel_state():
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


def test_conftest_module_guard_isolates_unwrapped_module_fixture(tmp_path):
    tests_dir = Path(__file__).resolve().parents[1]
    (tmp_path / "conftest.py").write_text(
        "import importlib.util\n"
        "from pathlib import Path\n"
        "import sys\n"
        f"sys.path.insert(0, {str(tests_dir)!r})\n"
        f"spec = importlib.util.spec_from_file_location('_root_conftest', {str(tests_dir / 'conftest.py')!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        "_isolate_rocisa_state_module = mod._isolate_rocisa_state_module\n"
        "_isolate_rocisa_state_class = mod._isolate_rocisa_state_class\n"
        "_isolate_rocisa_state = mod._isolate_rocisa_state\n"
    )
    (tmp_path / "test_a_producer.py").write_text(
        "import pytest, rocisa\n"
        "@pytest.fixture(scope='module', autouse=True)\n"
        "def _leak_module_state():\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    ri.setKernel((12, 5, 0), 32)\n"
        "    _ = ri.getAsmCaps()\n"
        "    ri.setVgprIdx('leaked', 9)\n"
        "    ri.setVgprMsb(15)\n"
        "    ri.setForceScaledWMMA(True)\n"
        "    opts = ri.getOutputOptions()\n"
        "    opts.outputNoComment = True\n"
        "    ri.setOutputOptions(opts)\n"
        "def test_producer():\n"
        "    assert tuple(rocisa.rocIsa.getInstance().getKernel().isa) == (12, 5, 0)\n"
    )
    (tmp_path / "test_b_consumer.py").write_text(
        "import rocisa\n"
        "def test_consumer_sees_clean_state():\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    k = ri.getKernel()\n"
        "    assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0)\n"
        "    assert dict(ri.getVgprIdx()) == {}\n"
        "    assert ri.getVgprMsb() == 0\n"
        "    assert ri.getForceScaledWMMA() is False\n"
        "    assert ri.getOutputOptions().outputNoComment is False\n"
        "    assert not ri.isInit()\n"
    )
    (tmp_path / "test_c_classes.py").write_text(
        "import pytest, rocisa\n"
        "def _dirty(name, msb):\n"
        "    ri = rocisa.rocIsa.getInstance()\n"
        "    ri.setKernel((12, 5, 0), 32)\n"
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
        "    _dirty('fn_leaked', 7)\n"
        "def test_2_fn_consumer():\n"
        "    _assert_clean()\n"
        "@pytest.fixture(scope='class')\n"
        "def _free_fn_class_fixture():\n"
        "    _dirty('free_cls_leaked', 9)\n"
        "def test_3_free_fn_with_class_fixture(_free_fn_class_fixture):\n"
        "    assert tuple(rocisa.rocIsa.getInstance().getKernel().isa) == (12, 5, 0)\n"
        "def test_4_after_free_fn_class_fixture():\n"
        "    _assert_clean()\n"
        "class TestClassProducer:\n"
        "    @pytest.fixture(scope='class', autouse=True)\n"
        "    def _leak_class_state(self):\n"
        "        _dirty('cls_leaked', 11)\n"
        "    def test_in_producer_class(self):\n"
        "        assert tuple(rocisa.rocIsa.getInstance().getKernel().isa) == (12, 5, 0)\n"
        "class TestClassConsumer:\n"
        "    def test_sibling_class_sees_clean_state(self):\n"
        "        _assert_clean()\n"
    )
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    res = subprocess.run(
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
            str(tmp_path / "test_a_producer.py"),
            str(tmp_path / "test_b_consumer.py"),
            str(tmp_path / "test_c_classes.py"),
        ],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "8 passed" in res.stdout, res.stdout + res.stderr


def test_unit_conftest_collection_and_unpinned_run_leave_rocisa_cache_clean():
    target = Path(__file__).resolve().parent / "test_subtile_store_cacheline_align.py"
    script = (
        "import pytest, rocisa\n"
        "ri = rocisa.rocIsa.getInstance()\n"
        "assert not ri.isInit()\n"
        "rc = pytest.main([\n"
        "    '-o', 'addopts=', '-p', 'no:cacheprovider',\n"
        f"    '--collect-only', '-q', {str(target)!r},\n"
        "])\n"
        "assert rc == 0, rc\n"
        "assert not ri.isInit(), [tuple(k) for k in ri.getData()]\n"
        "rc = pytest.main([\n"
        "    '-o', 'addopts=', '-p', 'no:cacheprovider',\n"
        f"    '-q', '-k', 'not gfx1250_isa', {str(target)!r},\n"
        "])\n"
        "assert rc == 0, rc\n"
        "assert not ri.isInit(), [tuple(k) for k in ri.getData()]\n"
        "k = ri.getKernel()\n"
        "assert (tuple(k.isa), k.wavefrontSize) == ((0, 0, 0), 0)\n"
    )
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("rocisa_first", [True, False], ids=["rocisa_first", "unit_first"])
def test_mixed_suite_cleans_collection_cache_before_first_item(rocisa_first):
    repo_root = Path(__file__).resolve().parents[3]
    rocisa_item = next(
        (
            candidate
            for candidate in (
                repo_root / "rocisa" / "test" / "test_code.py",
                repo_root / "rocisa_tests" / "test_code.py",
            )
            if candidate.is_file()
        ),
        None,
    )
    unit_item = Path(__file__).resolve().parent / "test_ReuseAcrossPersistent.py"
    if rocisa_item is None:
        pytest.skip("rocisa test suite not present alongside tensilelite/Tests")

    rocisa_node = f"{rocisa_item}::test_signature_metadata_version"
    unit_node = f"{unit_item}::test_rap_is_valid_solution_parameter"
    nodes = [rocisa_node, unit_node] if rocisa_first else [unit_node, rocisa_node]
    expected_first = "test_signature_metadata_version" if rocisa_first else "test_rap_is_valid_solution_parameter"

    script = (
        "import pytest, rocisa\n"
        "from rocisa.base import IsaVersion\n"
        "seen = []\n"
        "class _Recorder:\n"
        "    def pytest_collection_finish(self, session):\n"
        "        # Seed the (0, 0, 0) entry after imports so each order needs its cleanup fixture.\n"
        "        ri = rocisa.rocIsa.getInstance()\n"
        "        data = ri.getData()\n"
        "        data[IsaVersion()] = rocisa.IsaInfo()\n"
        "        ri.setData(data)\n"
        "    def pytest_runtest_call(self, item):\n"
        "        ri = rocisa.rocIsa.getInstance()\n"
        "        empty = [tuple(k) for k, v in ri.getData().items()\n"
        "                 if not (v.asmCaps or v.archCaps or v.regCaps or v.asmBugs)]\n"
        "        seen.append((item.name, empty))\n"
        "rc = pytest.main([\n"
        "    '-o', 'addopts=', '-p', 'no:cacheprovider', '-q',\n"
        f"    {nodes[0]!r},\n"
        f"    {nodes[1]!r},\n"
        "], plugins=[_Recorder()])\n"
        "assert rc == 0, rc\n"
        "assert len(seen) == 2, seen\n"
        f"assert seen[0] == ({expected_first!r}, []), seen\n"
        "assert seen[1][1] == [], seen\n"
    )
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_use_isa_rejects_unknown_arch_without_changing_kernel():
    ri = helpers.use_isa("gfx942", 64)
    with pytest.raises(ValueError, match="Unrecognized gfx architecture"):
        helpers.use_isa("not-an-architecture", 32)
    assert tuple(ri.getKernel().isa) == (9, 4, 2)
    assert ri.getKernel().wavefrontSize == 64


def test_full_map_is_shared_with_single_isa_helpers(isa_info_map):
    assert isa_info_map is helpers.shared_full_isa_info_map()
    assert list(isa_info_map) == SUPPORTED_ISA
    for isa, info in isa_info_map.items():
        assert info is helpers.shared_isa_info_map(isa)[isa]
        with pytest.raises(TypeError, match="read-only"):
            info.asmCaps["SupportedISA"] = False
        with pytest.raises(TypeError, match="read-only"):
            info.archCaps = {}
    with pytest.raises(TypeError, match="read-only"):
        isa_info_map.clear()


@pytest.mark.parametrize(
    "copy_map", [helpers.copy_isa_info_map, lambda iim: pickle.loads(pickle.dumps(iim))]
)
def test_copy_is_mutable_without_changing_shared_map(isa_info_map, copy_map):
    copied = copy_map(isa_info_map)
    isa = SUPPORTED_ISA[0]
    original = dict(isa_info_map[isa].asmCaps)
    copied[isa].asmCaps["SupportedISA"] = "changed"
    copied[isa].archCaps = {}
    copied.pop(isa)
    assert dict(isa_info_map[isa].asmCaps) == original
    assert isa in isa_info_map


def test_prime_is_one_init_many_call(monkeypatch):
    # initMany owns skipping cached ISAs and probing the rest concurrently
    # (rocisa/test/test_asm_caps_init_many.py); the helper must hand it the
    # whole list in one call rather than probing ISAs one at a time.
    calls = []
    ri = SimpleNamespace(
        initMany=lambda *args: calls.append(args),
        init=lambda *args: pytest.fail("ISAs must not be probed one at a time"),
    )
    monkeypatch.setattr(rocisa.rocIsa, "getInstance", lambda: ri)
    isas = [(9, 4, 2), (9, 5, 0)]
    helpers._prime_isa_cache(isas, "/compiler")
    assert calls == [(isas, "/compiler", False)]


def _map_reporting_unsupported(monkeypatch):
    def fake(arch):
        isa = helpers._isa_of(arch)
        return {isa: SimpleNamespace(asmCaps={"SupportedISA": False})}

    monkeypatch.setattr(helpers, "shared_isa_info_map", fake)


@pytest.mark.parametrize("arch", ["gfx90a", "gfx942", "gfx950"])
def test_unsupported_stable_arch_fails_instead_of_skipping(arch, monkeypatch):
    _map_reporting_unsupported(monkeypatch)
    with pytest.raises(pytest.fail.Exception, match=f"does not support {arch}"):
        helpers.shared_isa_info_map_or_skip(arch)


def test_unsupported_newer_arch_skips(monkeypatch):
    _map_reporting_unsupported(monkeypatch)
    with pytest.raises(pytest.skip.Exception, match="does not support gfx1250"):
        helpers.shared_isa_info_map_or_skip("gfx1250")


def test_init_rocisa_probes_with_the_selected_compiler(monkeypatch):
    # rocisa keeps the first probe of an ISA for the whole process, whatever compiler
    # later callers pass. A probe with the amdclang++ on PATH, when that is not the
    # selected one, gave every later test in the worker the PATH compiler's capabilities.
    from gpu_test_helpers import init_rocisa

    probes = []

    class Probe:
        def init(self, isa, compiler):
            probes.append((tuple(isa), compiler))

        def setKernel(self, isa, wavefront):
            pass

    monkeypatch.setattr(helpers, "cxx_compiler", lambda: "/selected/amdclang++")
    monkeypatch.setitem(sys.modules, "rocisa", SimpleNamespace(rocIsa=SimpleNamespace(getInstance=Probe)))
    init_rocisa("gfx1170", 32)
    assert probes == [((11, 7, 0), "/selected/amdclang++")]


def test_compiler_or_skip_skips_without_amdclang(monkeypatch):
    def missing():
        raise FileNotFoundError("amdclang++ is not below the selected ROCm")

    monkeypatch.setattr(helpers, "cxx_compiler", missing)
    with pytest.raises(pytest.skip.Exception, match="amdclang\\+\\+ is unavailable"):
        helpers.cxx_compiler_or_skip()


@pytest.mark.parametrize("arch", ["gfx942", "gfx1250"])
def test_supported_arch_returns_the_shared_map(arch):
    assert helpers.shared_isa_info_map_or_skip(arch) is helpers.shared_isa_info_map(arch)


# The tests below use a hand-built map, so they need neither amdclang++ nor a
# real capability probe.

_KEY = (9, 4, 2)


def _shared_map():
    info = IsaInfo(
        asmCaps={"SupportedISA": True},
        archCaps={"HasWMMA": False},
        regCaps={"MaxVgpr": 256},
        asmBugs={"ExplicitCO": False},
    )
    return helpers._ReadOnlyDict({_KEY: helpers._read_only_isa_info(info)})


def test_shared_map_refuses_changes_and_names_the_copy_helper():
    shared = _shared_map()
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        shared[(1, 2, 3)] = None
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        del shared[_KEY]
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        shared.update({})


def test_shared_isa_info_refuses_attribute_and_capability_changes():
    info = _shared_map()[_KEY]
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        info.asmCaps = {}
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        del info.asmCaps
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        info.asmCaps["SupportedISA"] = False
    with pytest.raises(TypeError, match="copy_isa_info_map"):
        info.archCaps.pop("HasWMMA")


def test_copy_isa_info_map_is_a_plain_mutable_copy():
    shared = _shared_map()
    private = helpers.copy_isa_info_map(shared)

    assert type(private) is dict
    assert type(private[_KEY]) is IsaInfo
    assert type(private[_KEY].asmCaps) is dict

    private[_KEY].asmCaps["SupportedISA"] = False
    private[_KEY].archCaps["HasWMMA"] = True
    private[_KEY] = IsaInfo({}, {}, {}, {})
    assert shared[_KEY].asmCaps == {"SupportedISA": True}
    assert shared[_KEY].archCaps == {"HasWMMA": False}


def test_deepcopy_of_the_shared_map_is_plain_and_mutable():
    shared = _shared_map()
    private = copy.deepcopy(shared)

    assert type(private) is dict
    assert type(private[_KEY]) is IsaInfo
    private[_KEY].regCaps["MaxVgpr"] = 512
    assert shared[_KEY].regCaps == {"MaxVgpr": 256}


def test_shared_map_pickles_to_plain_objects_with_equal_contents():
    shared = _shared_map()
    restored = pickle.loads(pickle.dumps(shared))

    assert type(restored) is dict
    assert type(restored[_KEY]) is IsaInfo
    assert restored[_KEY] == shared[_KEY]
    restored[_KEY].asmCaps["SupportedISA"] = False  # mutable after the round trip


def test_build_toolchain_for_returns_a_private_map(monkeypatch):
    shared = _shared_map()
    monkeypatch.setattr(helpers, "shared_assembler", lambda *a, **k: "assembler")
    monkeypatch.setattr(helpers, "shared_isa_info_map", lambda arch: shared)

    assembler, private = helpers.build_toolchain_for("gfx942")

    assert assembler == "assembler"
    assert private is not shared
    assert type(private[_KEY]) is IsaInfo
    private[_KEY].asmCaps["SupportedISA"] = False
    assert shared[_KEY].asmCaps == {"SupportedISA": True}
