# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU tests for the iteration count that GlobalSplitU (GSU) splits over its groups.

With contiguous groups (GSUC), a group's first iteration comes from
SizesSum / DepthU. DepthU need not be a power of 2, so a shift by log2(DepthU)
gives the wrong start. The arithmetic tests run the emitted scalar instructions
in Python; the kernel tests check that every load path uses the exact divide.
"""

import re
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config
from gpu_test_helpers import init_rocisa

pytestmark = pytest.mark.unit

TESTS = Path(__file__).parents[1]
U32 = 0xFFFFFFFF


def _run_salu(text, sizes_sum):
    """Execute straight-line scalar code; return (registers, last register written)."""
    regs = {"sgprSizesSum": sizes_sum}
    last = None
    scc = None  # modelled for s_sub_u32, s_cmp_ge_u32 and s_subb_u32 only

    def value(op):
        name = re.fullmatch(r"s\[?(\w+)\]?", op)
        return regs[name[1]] if name else int(op, 0)

    for line in text.splitlines():
        line = re.sub(r"/\*.*?\*/", "", line).split("//")[0].strip()
        if not line:
            continue
        opcode, operands = line.split(None, 1)
        dst, *src = [op.strip() for op in operands.split(",")]
        if opcode == "s_lshr_b64":
            lo, hi = re.fullmatch(r"s\[(\d+):(\d+)\]", dst).groups()
            # The hardware ignores the low bit of a 64-bit operand's register index.
            assert int(lo) % 2 == 0 and src[0] == dst, line
            wide = ((regs[hi] << 32) | regs[lo]) >> value(src[1])
            regs[lo], regs[hi] = wide & U32, wide >> 32
            continue
        a, b = value(src[0]), value(src[1]) if len(src) > 1 else None
        if opcode == "s_cmp_ge_u32":
            scc = value(dst) >= a
            continue
        if opcode == "s_subb_u32":
            assert scc is not None, line
        result = {
            "s_mov_b32": lambda: a,
            "s_add_u32": lambda: a + b,
            "s_sub_u32": lambda: a - b,
            "s_subb_u32": lambda: a - b - scc,
            "s_lshr_b32": lambda: a >> b,
            "s_mul_i32": lambda: a * b,
            "s_mul_hi_u32": lambda: (a * b) >> 32,
        }[opcode]()
        if opcode in ("s_sub_u32", "s_subb_u32"):
            scc = result < 0  # the borrow
        last = re.fullmatch(r"s\[?(\w+)\]?", dst)[1]
        regs[last] = result & U32
    return regs, last


def _sizes(depth_u):
    """K values below, at and above multiples of DepthU."""
    around = [n * depth_u + d for n in (1, 2, 5, 10, 1000) for d in (-1, 0, 1)]
    return [0, 1] + around + [4040, 1 << 24]


def _writer(kernel):
    from rocisa.enum import RegisterType
    from rocisa.label import LabelManager
    from rocisa.register import RegisterPool
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly as KWA

    init_rocisa("gfx1250", 32)
    w = SimpleNamespace(
        vgprPool=RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False, printRP=False),
        sgprPool=RegisterPool(0, RegisterType.Sgpr, defaultPreventOverflow=False, printRP=False),
        labels=LabelManager(),
        db={"AssertOnSgprOverflow": False},
        states=SimpleNamespace(kernel=kernel, regCaps={"MaxSgpr": 106}, overflowedResources=0),
    )
    for name in ("allocTmpSgpr", "gsuMaskHex", "calculateGsuNumIter"):
        setattr(w, name, types.MethodType(getattr(KWA, name), w))
    return w


def _kernel(depth_u, tail_folding=False):
    return {"DepthU": depth_u, "_TailFolding": tail_folding, "ReuseAcrossPersistent": False,
            "WavefrontSize": 32, "ProblemType": {"UseScaleAlphaVec": 0}}


def _num_iter_code(kernel):
    from rocisa.container import ContinuousRegister
    return str(_writer(kernel).calculateGsuNumIter(kernel, "LoopCounterL", ContinuousRegister(16, 2)))


@pytest.mark.parametrize("depth_u", [128, 256, 96, 384, 640])
def test_num_iter_rounds_down(depth_u):
    code = _num_iter_code(_kernel(depth_u))
    for k in _sizes(depth_u):
        regs, _ = _run_salu(code, k)
        assert regs["sgprLoopCounterL"] == k // depth_u, (k, depth_u)


@pytest.mark.parametrize("depth_u", [128, 256])
def test_num_iter_rounds_up_with_tail_folding(depth_u):
    code = _num_iter_code(_kernel(depth_u, tail_folding=True))
    for k in _sizes(depth_u):
        regs, _ = _run_salu(code, k)
        assert regs["sgprLoopCounterL"] == -(-k // depth_u), (k, depth_u)


def test_tail_folding_rejects_non_power_of_2_depth_u():
    with pytest.raises(AssertionError, match="power-of-2 DepthU"):
        _num_iter_code(_kernel(384, tail_folding=True))


@pytest.mark.parametrize("depth_u", [128, 256, 96, 384, 640])
def test_tail_owner_count_rounds_down(depth_u):
    """tailLoopNumIter divides on its own, to pick the group that runs the K tail."""
    from rocisa.container import sgpr
    from tensilelite.Components.GSU import GSUOn

    kernel = _kernel(depth_u)
    code = str(GSUOn().tailLoopNumIter(_writer(kernel), kernel, sgpr("LoopCounterL")))
    divide = re.search(r"^label_GSUC_TL:[^\n]*\n(.*?)^s_and_b32", code, re.M | re.S)
    assert divide, code
    for k in _sizes(depth_u):
        regs, quotient = _run_salu(divide[1], k)
        assert regs[quotient] == k // depth_u, (k, depth_u)


def _emit(tmp_path, fixture, arch, problem=None, **overrides):
    config = yaml.safe_load((TESTS / fixture).read_text())
    config["GlobalParameters"].update(CpuThreads=1, Architecture=arch)
    if problem is not None:
        config["BenchmarkProblems"] = [config["BenchmarkProblems"][problem]]
    for _, group in config["BenchmarkProblems"]:
        group["ForkParameters"] = [
            p for p in group["ForkParameters"] if not overrides.keys() & p.keys()
        ] + [{key: value} for key, value in overrides.items()]
    path = tmp_path / "gsuc.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    kernels = emit_kernels_from_config(path, arch=arch)
    assert kernels
    for name, source, error in kernels:
        assert error == 0
        assert_assembles(source, name)
    return [source for _, source, _ in kernels]


def _assert_exact_divide(source, label):
    """The GSUC block of one load path divides SizesSum by 384 instead of shifting it."""
    block = re.search(r"^label_%s:.*?^label_%s_End:" % (label, label), source, re.M | re.S)
    assert block, label
    assert "STATIC_DIV: divisor=384" in block[0], label
    assert not re.search(r"s_lshr_b32 [^,]+, s\[sgprSizesSum", block[0]), label


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1250-strict"])
@pytest.mark.parametrize("problem,labels", [
    (0, ["TDM_GSUC_A", "TDM_GSUC_B", "GL2PrefetchGSUC"]),
    (1, ["GSUC_A", "GSUC_B", "GSUC_TL"]),
], ids=["tdm", "buffer"])
def test_dense_load_paths_divide_exactly(tmp_path, arch, problem, labels):
    sources = _emit(tmp_path, "common/gemm/gfx12/gsuc_npot_depthu_gfx1250.yaml", arch, problem)
    for source in sources:
        for label in labels:
            _assert_exact_divide(source, label)


# DirectToVgprSparseMetadata selects which function computes the metadata address:
# computeMetaDataSrd when set, otherwise the GSU component's computeLoadSrd.
SPARSE_GSUC = dict(DepthU=[384], GlobalSplitU=[2], GlobalSplitUAlgorithm=["MultipleBuffer"],
                   GlobalSplitUCoalesced=[True])


def test_sparse_metadata_load_divides_exactly(tmp_path):
    sources = _emit(
        tmp_path, "common/sparse/gfx950/spmm_f8.yaml", "gfx950", 0, **SPARSE_GSUC,
        MatrixInstruction=[[16, 16, 128, 1, 1, 1, 1, 2, 2]], PrefetchLocalRead=[1],
        ExpandPointerSwap=[False], StoreRemapVectorWidth=[0],
        LdsPadA=[0], LdsPadB=[0], LdsPadMetadata=[0],
        LdsBlockSizePerPadA=[0], LdsBlockSizePerPadB=[0])
    for source in sources:
        _assert_exact_divide(source, "GSUC_Metadata")


def test_direct_to_vgpr_metadata_load_divides_exactly(tmp_path):
    sources = _emit(
        tmp_path,
        "unit/characterization/_codegen/data/test_data/_designed/gfx942/sparse_dtvsm.yaml",
        "gfx942", 0, **SPARSE_GSUC)
    for source in sources:
        _assert_exact_divide(source, "GSUC_M")
