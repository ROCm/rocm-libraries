# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Generated RDNA kernels with the bf16 conversion interleaved, packed with v_perm_b32 and stored
from the high half, against the kernels without.

Each case generates one kernel three ways:
- as it is;
- starved: no free temporaries, so nothing is interleaved. The kernel as it is must be this one
  with instructions in another order (_assert_reordered): the same register counts and LDS size,
  the same instructions, and per buffer the same stores in the same order, each taking its data
  from the same instruction;
- off: PackData_BF16.interleaveOn forced off, the kernel of a target without this path. The kernel
  as it is must be this one with a shorter pack (_assert_shorter_pack): one v_perm_b32 for each
  shift and masked or of two elements, a store of the high half for each shift and store of one
  element, and nothing else changed.
What the conversion computes is checked on values in test_PackData_bf16_interleaved.py.
"""

import os
import re
import sys
from collections import Counter

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_harness import emit_kernels_from_config  # noqa: E402

from tensilelite.Components.GlobalWriteBatch import GlobalWriteBatchWriter  # noqa: E402
from tensilelite.Components.PackData import PackData_BF16  # noqa: E402

pytestmark = pytest.mark.unit

_ARCH = "gfx1151"


def _config(matrixInstruction, storeVectorWidth, useE=False, elementsPerBatch=0, activation=True, sourceSwap=True, **forkOver):
    problem = dict(OperationType="GEMM", DataType="b", DestDataType="b", ComputeDataType="s", HighPrecisionAccumulate=True,
                   TransposeA=True, TransposeB=False, UseBeta=True, Batched=True, UseBias=1, Activation=activation,
                   SupportUserArgs=True, UseScaleAlphaVec=1)
    if activation:
        problem["ActivationType"] = "hipblaslt_all"
    if useE:
        problem.update(UseE=True, Gradient=True)
    fork = dict(MatrixInstruction=[matrixInstruction], PrefetchGlobalRead=[2], PrefetchLocalRead=[0], ClusterLocalRead=[0],
                DepthU=[16], WavefrontSize=[32], LocalReadVectorWidth=[16], ScheduleIterAlg=[3], TransposeLDS=[1],
                LdsPadA=[8], LdsPadB=[8], StaggerU=[0], SourceSwap=[sourceSwap], WorkGroupMapping=[8], StreamK=[0],
                DirectToVgprA=[False], DirectToVgprB=[False], NumElementsPerBatchStore=[elementsPerBatch],
                StoreVectorWidth=[storeVectorWidth], StoreRemapVectorWidth=[0])
    fork["1LDSBuffer"] = [1]
    fork.update({name: [value] for name, value in forkOver.items()})
    final = [{"ProblemSizes": [{"Exact": [96, 80, 1, 64]}]}, {"BiasTypeArgs": ["b"]}]
    if activation:
        final.append({"ActivationArgs": [[{"Enum": "relu"}]]})
    return {
        "GlobalParameters": {"MinimumRequiredVersion": "5.0.0", "CpuThreads": 1},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": [{k: v} for k, v in fork.items()],
            "BenchmarkJoinParameters": None,
            "BenchmarkFinalParameters": final,
        }]],
    }


def _emit(tmp_path, config, how, monkeypatch, arch=_ARCH):
    """The kernel of ``config``: True as it is, "starved" without free temporaries, False with the path off."""
    path = tmp_path / "bf16_store_weave.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    with monkeypatch.context() as patch:
        if how == "starved":
            patch.setattr(GlobalWriteBatchWriter, "_bf16TempsFree", lambda self: False)
        elif not how:
            patch.setattr(PackData_BF16, "interleaveOn", staticmethod(lambda *_: False))
        kernels = emit_kernels_from_config(path, arch=arch, limit=1, canonical=False)
    assert len(kernels) == 1
    _, source, error = kernels[0]
    assert error == 0
    return source


def _instructions(source):
    out = []
    for ln in source.splitlines():
        ln = ln.split("//")[0].strip()
        if ln and not ln.startswith(("/*", ".")) and not ln.endswith(":"):
            out.append(ln)
    return out


def _declared(source):
    return tuple(int(re.search(name + r" (\d+)", source).group(1))
                 for name in ("next_free_vgpr", "next_free_sgpr", "group_segment_fixed_size"))


def _interleaved_conversions(source):
    """Conversions that start next to another one: runs of two or more v_bfe_u32."""
    count = run = 0
    for ln in _instructions(source) + ["end"]:
        if ln.startswith("v_bfe_u32"):
            run += 1
        else:
            count += run if run > 1 else 0
            run = 0
    return count


def _operand(line, index):
    return [op.strip() for op in line.split(None, 1)[1].split(",")][index]


def _register(operand, base):
    """The number of a vector register operand: v33, v[vgprValuC+33] or the first of v[32:33]."""
    m = re.fullmatch(r"v\[vgprValuC\+(\d+)\]", operand)
    if m:
        return base + int(m.group(1))
    m = re.fullmatch(r"v\[?(\d+)(?::\d+\])?", operand)
    return int(m.group(1)) if m else None


def _stores(source):
    """Per buffer, the stores in order: (the store, the mnemonic of the last instruction that wrote its data)."""
    base = int(re.search(r"\.set vgprValuC, (\d+)", source).group(1))
    writer, stores = {}, {}
    for ln in _instructions(source):
        mnemonic, _, rest = ln.partition(" ")
        operands = [op.strip() for op in rest.split(",")]
        if mnemonic.startswith("buffer_store"):
            buffer = re.search(r"sgprSrd(\w+?)\b", ln).group(1)
            stores.setdefault(buffer, []).append((ln, writer.get(_register(operands[0], base))))
        elif mnemonic.startswith("v_"):
            register = _register(operands[0], base)
            if register is not None:
                writer[register] = mnemonic
    return stores


# s_wait_alu and s_delay_alu come from passes over the finished kernel (RDNA 4), by the distance
# between the instructions that write and read a register: a reordering moves them.
_PASSES = ("s_wait_alu", "s_delay_alu")


def _emitted(source):
    return Counter(ln.split()[0] for ln in _instructions(source) if not ln.startswith(_PASSES))


def _assert_reordered(interleaved, sequential):
    """``interleaved`` is ``sequential`` with instructions in another order and the same stores."""
    assert _declared(interleaved) == _declared(sequential)
    assert _emitted(interleaved) == _emitted(sequential)
    a, b = _stores(interleaved), _stores(sequential)
    assert a.keys() == b.keys() and "D" in a
    for buffer in a:
        assert a[buffer] == b[buffer], "stores to %s differ" % buffer


_PACK = ("v_lshrrev_b32", "v_and_or_b32", "v_perm_b32", "buffer_store_b16", "buffer_store_d16_hi_b16")


def _assert_shorter_pack(kernel, off):
    """``kernel`` is ``off`` with v_perm_b32 for each shift and masked or of two elements and a
    store of the high half for each shift and store of one element. Returns (packs, high stores)."""
    assert _declared(kernel) == _declared(off)
    a, b = _emitted(kernel), _emitted(off)
    assert {op: n for op, n in a.items() if op not in _PACK} == {op: n for op, n in b.items() if op not in _PACK}
    perm, high = a["v_perm_b32"] - b["v_perm_b32"], a["buffer_store_d16_hi_b16"] - b["buffer_store_d16_hi_b16"]
    assert perm >= 0 and high >= 0
    assert b["v_and_or_b32"] - a["v_and_or_b32"] == perm
    assert b["buffer_store_b16"] - a["buffer_store_b16"] == high
    assert b["v_lshrrev_b32"] - a["v_lshrrev_b32"] == perm + high
    sa, sb = _stores(kernel), _stores(off)
    assert sa.keys() == sb.keys() and "D" in sa
    for buffer in sa:
        assert len(sa[buffer]) == len(sb[buffer])
        for (store, _), (before, _) in zip(sa[buffer], sb[buffer]):
            # the same data register, address and buffer; only a store of D may take the high half
            assert store.split(None, 1)[1] == before.split(None, 1)[1]
            assert store.split()[0] == before.split()[0] or \
                (buffer == "D" and (before.split()[0], store.split()[0]) == ("buffer_store_b16", "buffer_store_d16_hi_b16"))
    return perm, high


# MatrixInstruction (the last four numbers: blocks per wave in M and N, waves in M and N), StoreVectorWidth
_CASES = {
    "stores_of_1": dict(matrixInstruction=[16, 16, 16, 1, 1, 1, 2, 1, 1], storeVectorWidth=1),
    "stores_of_1_no_source_swap": dict(matrixInstruction=[16, 16, 16, 1, 1, 3, 1, 1, 1], storeVectorWidth=1, sourceSwap=False),
    "stores_of_1_four_waves": dict(matrixInstruction=[16, 16, 16, 1, 1, 3, 2, 2, 2], storeVectorWidth=1),
    "stores_of_2": dict(matrixInstruction=[16, 16, 16, 1, 1, 2, 2, 1, 1], storeVectorWidth=-1),
    "stores_of_4": dict(matrixInstruction=[16, 16, 16, 1, 1, 4, 1, 1, 1], storeVectorWidth=-1),
    "stores_of_8": dict(matrixInstruction=[16, 16, 16, 1, 1, 8, 1, 2, 1], storeVectorWidth=-1),
    "second_output_E": dict(matrixInstruction=[16, 16, 16, 1, 1, 1, 2, 1, 1], storeVectorWidth=1, useE=True),
    "three_elements_per_batch": dict(matrixInstruction=[16, 16, 16, 1, 1, 3, 2, 1, 1], storeVectorWidth=1, elementsPerBatch=3),
    "no_activation": dict(matrixInstruction=[16, 16, 16, 1, 1, 5, 1, 1, 1], storeVectorWidth=1, activation=False),
}


@pytest.fixture(scope="module")
def kernels(tmp_path_factory):
    """Each case generated once per module: (as it is, starved, off)."""
    cache = {}

    def get(case):
        if case not in cache:
            tmp_path = tmp_path_factory.mktemp(case)
            config = _config(**_CASES[case])
            with pytest.MonkeyPatch.context() as monkeypatch:
                cache[case] = tuple(_emit(tmp_path, config, how, monkeypatch) for how in (True, "starved", False))
        return cache[case]
    return get


@pytest.mark.parametrize("case", sorted(_CASES))
def test_interleaved_kernel_is_the_starved_kernel_reordered(kernels, case):
    kernel, starved, _ = kernels(case)
    assert _interleaved_conversions(starved) == 0
    assert _interleaved_conversions(kernel) > 0, "the case does not exercise the interleaved conversion"
    _assert_reordered(kernel, starved)


# packs of two elements and stores of the high half each case is expected to have
@pytest.mark.parametrize("case,packs,highStores", [
    ("stores_of_1", False, True), ("stores_of_1_no_source_swap", False, True), ("stores_of_1_four_waves", False, True),
    ("no_activation", False, True), ("three_elements_per_batch", False, True),
    ("second_output_E", False, False),      # the register is stored again after the conversion: no high half
    ("stores_of_2", True, True), ("stores_of_4", True, True), ("stores_of_8", True, True)])
def test_kernel_is_the_kernel_without_the_path_with_a_shorter_pack(kernels, case, packs, highStores):
    kernel, starved, off = kernels(case)
    assert _interleaved_conversions(off) == 0
    for candidate in (kernel, starved):
        perm, high = _assert_shorter_pack(candidate, off)
        # every case also stores single elements on its edge paths
        assert (perm > 0) == packs and (high > 0) == highStores


def test_a_store_of_one_element_takes_the_high_half_without_a_shift(kernels):
    kernel, _, off = kernels("stores_of_1")
    lines = _instructions(kernel)
    stores = [i for i, ln in enumerate(lines) if ln.startswith("buffer_store_d16_hi_b16")]
    assert stores and all("sgprSrdD" in lines[i] for i in stores)
    # no element stored from its high half was shifted down first
    stored = {_operand(lines[i], 0) for i in stores}
    shifted = {_operand(ln, 0) for ln in lines if ln.startswith("v_lshrrev_b32") and _operand(ln, 1) == "16"}
    assert not stored & shifted


_STARVED = ["stores_of_1", "stores_of_2", "stores_of_4", "second_output_E"]


@pytest.mark.parametrize("case", _STARVED)
def test_a_group_that_loses_the_temporaries_converts_each_element_before_its_store(tmp_path, monkeypatch, kernels, case):
    """A group of stores opens while the temporaries are free. If they are gone when its
    conversion is emitted, every element is converted right before its own store: the same
    instructions and the same stores, with nothing interleaved."""
    monkeypatch.setattr(GlobalWriteBatchWriter, "_bf16BorrowTemps", lambda self: (self.cvtVgprStruct, None))
    lost = _emit(tmp_path, _config(**_CASES[case]), True, monkeypatch)
    _, starved, _ = kernels(case)
    assert _interleaved_conversions(lost) == 0
    _assert_reordered(lost, starved)


# The cases above are RDNA 3.5. RDNA 3 (gfx1100, gfx1170) and RDNA 4 (gfx1200) take other read widths.
_OTHER_RDNA = {"gfx1100": {}, "gfx1170": {"LocalReadVectorWidth": 8}, "gfx1200": {"LocalReadVectorWidth": 8}}


def _emit_three(tmp_path, monkeypatch, arch, case):
    config = _config(**_CASES[case], **_OTHER_RDNA[arch])
    return tuple(_emit(tmp_path, config, how, monkeypatch, arch) for how in (True, "starved", False))


@pytest.mark.parametrize("arch,case", [(arch, case) for arch in ("gfx1100", "gfx1170")
                                       for case in ("stores_of_1", "stores_of_2", "stores_of_4", "second_output_E")]
                                      + [("gfx1200", "stores_of_4")])
def test_other_rdna_targets(tmp_path, monkeypatch, arch, case):
    kernel, starved, off = _emit_three(tmp_path, monkeypatch, arch, case)
    assert _interleaved_conversions(starved) == 0 and _interleaved_conversions(kernel) > 0
    _assert_reordered(kernel, starved)
    perm, high = _assert_shorter_pack(kernel, off)
    assert (perm + high > 0) == (case != "second_output_E")


@pytest.mark.parametrize("case", ["stores_of_1", "second_output_E"])
def test_expert_scheduling_mode_does_not_group_stores(tmp_path, monkeypatch, case):
    """gfx1200 kernels run in expert scheduling mode, where every store waits for the vector writes
    before it: stores of one element are not grouped. They still take the high half."""
    kernel, starved, off = _emit_three(tmp_path, monkeypatch, "gfx1200", case)
    assert _interleaved_conversions(kernel) == 0
    assert [ln.split()[0] for ln in _instructions(kernel)] == [ln.split()[0] for ln in _instructions(starved)]
    perm, high = _assert_shorter_pack(kernel, off)
    assert perm == 0 and (high > 0) == (case == "stores_of_1")


def test_rdna4_scalar_register_waits_cover_the_interleaved_conversion(tmp_path, monkeypatch):
    """On gfx1200 a vector instruction that reads a scalar register a vector instruction wrote needs
    s_wait_alu depctr_va_sdst(0) in between (SgprHazards.py inserts it in the kernel text). The
    interleaved conversion writes two lane masks and then reads them: a wait sits between the last
    compare of a pair and its first select."""
    interleaved, _, _ = _emit_three(tmp_path, monkeypatch, "gfx1200", "stores_of_4")
    lines = [ln.split("//")[0].strip() for ln in interleaved.splitlines()]
    start = _first_interleaved(lines)
    compare_at = next(i for i in range(start, len(lines)) if lines[i].startswith("v_cmp_u_f32"))
    select_at = next(i for i in range(compare_at, len(lines)) if lines[i].startswith("v_cndmask_b32"))
    between = [ln for ln in lines[compare_at:select_at] if ln]
    assert any(ln.startswith("s_wait_alu") and "va_sdst" in ln for ln in between), between


def test_second_output_case_stores_to_two_buffers(kernels):
    """With a second output, the stores that precede the conversion of their element stay ahead of
    a group's D stores. _assert_reordered requires the same sequence per buffer; here: the case
    does store to a buffer besides D, in both kernels."""
    for source in kernels("second_output_E"):
        assert len(_stores(source)) > 1


def _group(lines, mnemonic, size=2, start=0):
    """Index of the first run of at least ``size`` consecutive ``mnemonic`` lines from ``start``."""
    for i in range(start, len(lines) - size + 1):
        if all(lines[i + k].split("//")[0].strip().startswith(mnemonic) for k in range(size)):
            return i
    raise AssertionError("no run of %u %s" % (size, mnemonic))


def _first_interleaved(lines):
    """Index of the first interleaved conversion of the store part of the kernel."""
    return _group(lines, "v_bfe_u32", start=next(i for i, ln in enumerate(lines) if ln.startswith("label_GW_")))
