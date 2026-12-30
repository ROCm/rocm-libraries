# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The complex type contract shared by logic naming and WMMA naming, and the complex WMMA loop code
generation."""

import re
from collections import Counter, namedtuple

import pytest
from types import SimpleNamespace

from rocisa.enum import DataTypeEnum, InstType

from tensilelite import Component  # noqa: F401 - register components before importing their modules
from tensilelite.Common.DataType import DataType
from tensilelite.Common.MatrixInstructionNaming import matrixInstructionTypes
from tensilelite.Components.MAC_F16C import FMA_F16C_HPA
from tensilelite.Components.PackData import PackData_BF16C, PackData_F16C
from tensilelite.Contractions import ProblemType as ClientProblemType
from tensilelite.SolutionStructs.Problem import ProblemType
from tensilelite.SolutionStructs.Solution import _lowPrecisionComplexUnsupportedReason


@pytest.mark.unit
@pytest.mark.parametrize("selector", [0x05040100, 0x07060302, "s0", "v3"])
def test_complex_wmma_permutation_accepts_literal_and_register_selectors(selector):
    """Keep both packed-complex byte selectors usable through the rocISA binding."""
    from copy import deepcopy
    from rocisa.container import sgpr, vgpr
    from rocisa.instruction import VPermB32

    operand = sgpr(0) if selector == "s0" else vgpr(3) if selector == "v3" else selector
    inst = VPermB32(dst=vgpr(0), src0=vgpr(2), src1=vgpr(1), src2=operand)
    expected = f"v_perm_b32 v0, v2, v1, {selector}\n"
    assert str(inst) == expected
    assert str(deepcopy(inst)) == expected


@pytest.mark.parametrize(
    "token,name,real,inst",
    [
        ("CH", "ComplexHalf", "H", InstType.INST_F16),
        ("CBF", "ComplexBFloat16", "B", InstType.INST_BF16),
    ],
)
def test_type_identity_and_real_wmma_input(token, name, real, inst):
    dtype = DataType(token)
    assert dtype.toChar() == token
    assert DataType(token.lower()) == dtype
    assert dtype.toName() == name
    assert dtype.numBytes() == 4
    assert dtype.isComplex() and dtype.isLowPrecisionComplex()
    assert not dtype.isSingleComplex()
    assert dtype.matrixInstructionInputType() == DataType(real)
    assert matrixInstructionTypes(dtype, dtype, DataType("C"), False, 0, False)[:2] == (
        inst, InstType.INST_F32
    )
    assert dtype.value == getattr(DataTypeEnum, name).value


@pytest.mark.parametrize("complex_type,real_type,input_inst,output_inst", [
    ("C", "S", InstType.INST_F32, InstType.INST_F32),
    ("Z", "D", InstType.INST_F64, InstType.INST_F64),
    ("CH", "H", InstType.INST_F16, InstType.INST_F32),
    ("CBF", "B", InstType.INST_BF16, InstType.INST_F32),
])
def test_complex_matrix_instruction_names_keep_real_input_and_accumulator(
        complex_type, real_type, input_inst, output_inst):
    dtype = DataType(complex_type)
    assert dtype.matrixInstructionInputType() == DataType(real_type)
    assert matrixInstructionTypes(dtype, dtype, dtype if complex_type in ("C", "Z")
                                  else DataType("C"), False, 0, False)[:2] == (
        input_inst, output_inst)


@pytest.mark.parametrize("token", ["CHP16", "CBF16", "CB"])
def test_retired_or_ambiguous_tokens_are_not_type_aliases(token):
    with pytest.raises(KeyError):
        DataType(token)


def test_destinations_have_distinct_problem_names():
    names = set()
    for input_type in ("CH", "CBF"):
        for dest_type in (input_type, "C"):
            problem = ProblemType(
                {
                    "OperationType": "GEMM",
                    "DataType": input_type,
                    "DataTypeA": input_type,
                    "DataTypeB": input_type,
                    "MacDataTypeA": input_type,
                    "MacDataTypeB": input_type,
                    "DestDataType": dest_type,
                    "ComputeDataType": "C",
                    "HighPrecisionAccumulate": True,
                    "UseBeta": True,
                },
                printIndexAssignmentInfo=False,
            )
            name = str(problem)
            assert input_type + dest_type + "C_BH" in name
            client = ClientProblemType.FromOriginalState(problem.state)
            assert [value.toChar() for value in (
                client.aType, client.bType, client.cType, client.dType,
                client.alphaType, client.betaType,
                client.computeInputTypeA, client.computeInputTypeB,
            )] == [input_type, input_type, dest_type, dest_type,
                  "C", "C", input_type, input_type]
            assert client.highPrecisionAccumulate is True
            names.add(name)
    assert len(names) == 4


@pytest.mark.parametrize(
    "conj_a,conj_b,negative_terms",
    [
        (False, False, (True, False, False)),
        (False, True, (False, True, False)),
        (True, False, (False, False, True)),
        (True, True, (True, True, True)),
    ],
)
def test_packed_half_mac_selectors_and_conjugation(conj_a, conj_b, negative_terms):
    kernel = {"ProblemType": {"ComplexConjugateA": conj_a,
                              "ComplexConjugateB": conj_b},
              "ThreadTile0": 1, "ThreadTile1": 1}
    writer = SimpleNamespace(states=SimpleNamespace(kernel=kernel))
    lines = [line for line in str(FMA_F16C_HPA()(writer, None, None, 0, 1)).splitlines()
             if line.startswith("v_fma_mix_f32")]
    assert len(lines) == 4
    selectors = ("op_sel:[0,0,0]", "op_sel:[1,1,0]",
                 "op_sel:[0,1,0]", "op_sel:[1,0,0]")
    assert all(selector in line for selector, line in zip(selectors, lines))
    assert ["v[vgprValuC+0]", "v[vgprValuC+0]",
            "v[vgprValuC+1]", "v[vgprValuC+1]"] == [
                line.split(",", 1)[0].split(" ", 1)[1] for line in lines
            ]
    assert tuple("-v[vgprValuA" in line for line in lines[1:]) == negative_terms


@pytest.mark.parametrize("packer,mnemonic", [
    (PackData_F16C, "v_cvt_pk_f16_f32"),
    (PackData_BF16C, "v_cvt_pk_bf16_f32"),
])
def test_complex_pack_compacts_vector_and_edge_stores(packer, mnemonic):
    packed = str(packer()(2, 2, 2, inputPrefix="ValuC+"))
    lines = [line for line in packed.splitlines() if line.startswith(mnemonic)]
    assert len(lines) == 2
    assert "v4, v[vgprValuC+4], v[vgprValuC+5]" in lines[0]
    assert "v5, v[vgprValuC+6], v[vgprValuC+7]" in lines[1]
    edge = str(packer()(1, 2, 2, inputPrefix="ValuC+"))
    assert edge.count(mnemonic) == 1
    assert "v4, v[vgprValuC+4], v[vgprValuC+5]" in edge


def _complex_valu_state(dtype="CH"):
    problem = ProblemType({"OperationType": "GEMM", "DataType": dtype,
                           "DestDataType": dtype, "ComputeDataType": "C",
                           "HighPrecisionAccumulate": True}, False)
    return {"ProblemType": problem, "ISA": (12, 5, 1), "GlobalSplitU": 1,
            "GlobalSplitUAlgorithm": "MultipleBuffer",
            "WorkGroup": [8, 4, 1], "UseSubtileImpl": False,
            "StoreRemapVectorWidth": 0, "TDMInst": 0, "ClusterDim": [1, 1],
            "WavefrontSize": 32, "MatrixInstruction": [],
            "TileProcessingStrategy": "None"}


@pytest.mark.parametrize("state_updates,problem_updates,reason", [
    ({"GlobalSplitU": 2}, {}, "GlobalSplitU"),
    ({"GlobalSplitUAlgorithm": "AtomicDest"}, {}, "GlobalSplitUAlgorithm"),
    ({"TileProcessingStrategy": "StreamK"}, {}, "StreamK"),
    ({"WorkGroup": [8, 4, 2]}, {}, "LocalSplitU"),
    ({"UseSubtileImpl": True}, {}, "UseSubtileImpl"),
    ({"StoreRemapVectorWidth": 2}, {}, "store remap"),
    ({"TDMInst": 3}, {}, "TDM"),
    ({"ClusterDim": [2, 1]}, {}, "cluster"),
    ({}, {"MXBlockA": 32}, "MXBlockA"),
    ({}, {"UseBias": 1}, "UseBias"),
    ({}, {"Sparse": 1}, "Sparse"),
])
def test_unsupported_complex_paths_are_rejected(state_updates, problem_updates, reason):
    state = _complex_valu_state()
    state.update(state_updates)
    state["ProblemType"].state.update(problem_updates)
    assert reason in _lowPrecisionComplexUnsupportedReason(state)


def test_current_valu_scope_and_wmma_wave_gate():
    assert _lowPrecisionComplexUnsupportedReason(_complex_valu_state()) is None
    assert "CBF VALU" in _lowPrecisionComplexUnsupportedReason(
        _complex_valu_state("CBF"))
    wmma = _complex_valu_state("CBF")
    wmma["MatrixInstruction"] = [16, 16, 32, 1, 1, 1, 1, 1, 1]
    assert _lowPrecisionComplexUnsupportedReason(wmma) is None
    wmma["WavefrontSize"] = 64
    assert "WavefrontSize=32" in _lowPrecisionComplexUnsupportedReason(wmma)

@pytest.mark.parametrize("dtype", ["CH", "CBF"])
@pytest.mark.parametrize("same_output", [False, True])
def test_low_precision_complex_suppresses_conversion_helpers(dtype, same_output):
    from tensilelite.KernelHelperNaming import conversionKernelNames, initConversionKernelObjects
    class ConversionState(dict):
        @property
        def state(self):
            return self
    state = ConversionState(_complex_valu_state(dtype))
    state["ProblemType"]["DestDataType"] = DataType(dtype if same_output else "C")
    state["AdaptiveGemmGSUA"] = 0
    state["_GlobalAccumulation"] = "MultipleBuffer"
    state["ActivationFused"] = False
    assert initConversionKernelObjects(state, {}) == []
    assert conversionKernelNames(state) == []


@pytest.mark.parametrize("threads,cluster_barrier,required", [
    (32, True, True), (32, False, False), (128, False, True)])
def test_cluster_sync_keeps_anchor_for_tail_handshake(threads, cluster_barrier, required):
    from tensilelite.KernelWriterModules import syncThreads
    from rocisa.instruction import SBarrier

    kernel = {"NumThreads": threads, "WavefrontSize": 32, "ClusterBarrier": cluster_barrier,
              "_ScheduleIterAlg": 4, "PrefetchGlobalRead": 1}
    module = syncThreads(kernel, {"Waitcnt0Disabled": False}, {"SeparateVscnt": False})
    # Without this anchor, the cluster insertion pass emits the tail wait
    # without its signal. The checked cluster fixtures exercise that handshake.
    assert any(isinstance(item, SBarrier) for item in module.items()) == required


# ---------------------------------------------------------------------------
# Complex WMMA loops: hoisted operand split and accumulator-negate pairs
# ---------------------------------------------------------------------------
#
# Complex WMMA kernels de-interleave every A/B wave-tile operand into planar real
# and imaginary halves: CH/CBF with 16 v_perm_b32 per operand slice, complex fp32
# with v_mov_b32 (described with its tests below). That packing is done
# once per iteration (once per sub-iteration when the main loop is split into
# sub-iterations) and shared by all subtiles, unless the packed operands do
# not fit the VGPR budget, in which case each subtile packs its own copy.
# Subtractions use two consecutive matrix instructions that negate the
# accumulator input (C = X - C ; C = Y - C  ==  C + Y - X); the product to be
# subtracted has to come first. On gfx1250 the first matrix instruction of every
# pair writes a second accumulator and the second one reads it and writes Cr or Ci
# again (R = X - C ; C = Y - R); the decoders follow the sum through it, so the
# arithmetic checks are the same on every target. The tests below generate the
# kernels on the CPU and read the instructions: first the unrolled main loop, then
# every emission of the same code in the kernel.

_PERMS_PER_OPERAND = 16   # 8 real + 8 imaginary registers per packed operand
_RAW_PER_OPERAND = 16     # interleaved [real:16, imag:16] registers of one wave-tile operand
_ACC_REGISTERS = 8        # registers of one real or one imaginary accumulator
# v_perm_b32 selector: bytes 0..3 come from the second source, 4..7 from the first.
_SELECTOR_PART = {0x05040100: "real", 0x07060302: "imag"}
_SIGN_FLIP = 2147516416   # 0x80008000: sign bits of both packed 16-bit halves
_NEG_ACC = "neg_lo:[0,0,1]"
_REUSE_HINTS = {"matrix_a_reuse", "matrix_b_reuse"}
# The scheduler appends "<This is N-cycle>" to instruction comments; the decoders read the
# comments as the kernel writer wrote them.
_CYCLE_NOTE_RE = re.compile(r" <This is \d+-cycle>$", re.M)


def _tail_folded(assembly):
    """Whether the kernel folds its K tail into the unroll loop (TailFolding): it then emits no
    tail loop."""
    return "TailFolding:" in assembly


def _extra_emissions(assembly):
    """Emissions of the loop body besides the main loop: the two no-load loops, and the tail
    loop unless the kernel folds its K tail."""
    return 2 + (not _tail_folded(assembly))


def _kernel_totals(assembly, packs, negating):
    """Whole-kernel (v_perm_b32, accumulator negate) counts from the counts of one emission of the
    loop body: the main loop's iterations and every other emission pack and negate the same."""
    emissions = _main_loop(assembly)[1] + _extra_emissions(assembly)
    return emissions * packs, emissions * negating


_LOOP_RE = re.compile(r"^label_LoopBeginL:\n(.*?)^label_LoopEndL", re.M | re.S)
_LABEL_RE = re.compile(r"^label_\w+:")
_WMMA_RE = re.compile(r"^(v_wmma_\S+) v\[([^\]]+)\], v\[([^\]]+)\], v\[([^\]]+)\], "
                      r"v\[([^\]]+)\]([^/]*)// (.*)$")
_PERM_RE = re.compile(r"^v_perm_b32 v\[([^\]]+)\], v\[([^\]]+)\], v\[([^\]]+)\], (\w+)\s*// (.*)$")
_RAW_RE = re.compile(r"vgprValu([AB])_X\d+_I\d+\+(\d+)\+(\d+)\+(\d+)\+(\d+)(?:-\d+)?")
_ACC_RE = re.compile(r"vgprValuC\+(\d+)(?:-\d+)?:vgprValuC\+\1(?:-\d+)?\+(\d+)")
_NEGATE_RE = re.compile(r"^v_xor_b32 v\[([^\]]+)\], v\[([^\]]+)\], %d\b" % _SIGN_FLIP)
_CONJ_PATTERNS = [(False, False), (False, True), (True, False), (True, True)]
# Destination of any other instruction that writes numbered (pool) registers, printed "vN" or "v[...]";
# stores read their first operand.
_POOL_WRITE_RE = re.compile(r"^(?!\S*_store)\S+ v\[?(\d+(?:-\d+)?(?::\d+(?:-\d+)?)?)\]?,")

# Targets whose complex matrix instructions pass the first sum of every pair through a
# second accumulator (Cr/Ci -> second accumulator -> Cr/Ci); others accumulate in place.
_SECOND_ACC_TARGETS = ("gfx1250",)
_TARGET_RE = re.compile(r'\.amdgcn_target "amdgcn-amd-amdhsa--(gfx\w+?)(?:[:"])')
_INTO_SECOND = ", into the second accumulator"
_FROM_SECOND = ", from the second accumulator"

# One matrix instruction: accumulator operand, accumulated part ("Cr" / "Ci"),
# whether it negates the accumulator input, (A part, B part) and (A wave tile,
# B wave tile) of its operands, the product of the operand signs, the comment.
_Product = namedtuple("_Product", "acc name neg_acc parts tiles sign comment")


def _lowp_wmma_config(dtype, conj_a, conj_b, tiles_a, tiles_b, source_swap=False,
                      tdm=True, expand_pointer_swap=None, arch="gfx1251", cluster=True,
                      prefetch_global_read=1, store_vector_width=1):
    """`tdm=False` drops TDM and the cluster, `cluster=False` only the cluster; `expand_pointer_swap`
    forks that parameter."""
    problem = {
        "OperationType": "GEMM", "DataType": dtype, "DataTypeA": dtype,
        "DataTypeB": dtype, "MacDataTypeA": dtype, "MacDataTypeB": dtype,
        "DestDataType": dtype, "ComputeDataType": "C",
        "HighPrecisionAccumulate": True, "MXBlockA": 0, "MXBlockB": 0,
        "TransposeA": True, "TransposeB": conj_b,
        "ComplexConjugateA": conj_a, "ComplexConjugateB": conj_b,
        "UseBeta": True, "Batched": True,
    }
    fork = [
        {"MatrixInstruction": [[16, 16, 32, 1, 1, tiles_a, tiles_b, 2, 2]]},
        {"TDMInst": [3]}, {"ClusterDim": [[4, 4]]}, {"TDMIterateMode": [-1]}, {"DepthU": [32]},
        {"StaggerU": [0]}, {"ScheduleIterAlg": [4]}, {"PrefetchLocalRead": [1]},
        {"PrefetchGlobalRead": [prefetch_global_read]}, {"GlobalSplitU": [1]},
        {"GlobalReadVectorWidthA": [1]}, {"GlobalReadVectorWidthB": [1]},
        {"StoreVectorWidth": [store_vector_width]}, {"1LDSBuffer": [0]}, {"WavefrontSize": [32]},
        {"AssertSummationElementMultiple": [1]}, {"SourceSwap": [source_swap]},
    ]
    if not tdm:
        fork[1:4] = [{"TDMInst": [0]}]
    elif not cluster:
        del fork[2:4]
    if expand_pointer_swap is not None:
        fork.append({"ExpandPointerSwap": [expand_pointer_swap]})
    sizes = {"BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
             "ForkParameters": fork,
             "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [256, 256, 1, 128]}]}]}
    return {"GlobalParameters": {"Architecture": arch},
            "BenchmarkProblems": [[problem, sizes]]}


def _require_assembler(arch):
    """Skip when the amdclang++ found cannot assemble for `arch`."""
    from toolchain_test_helpers import shared_isa_info_map_or_skip

    shared_isa_info_map_or_skip(arch)


def _emit_one_kernel(config, directory):
    """Emit the kernel of `config` for the architecture it names."""
    import yaml
    from config_harness import emit_kernels_from_config

    arch = config["GlobalParameters"]["Architecture"]
    _require_assembler(arch)
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    # canonical=False keeps the matrix_a_reuse / matrix_b_reuse hints in the text.
    results = emit_kernels_from_config(path, limit=1, arch=arch, canonical=False)
    assert len(results) == 1
    _, assembly, error = results[0]
    return (_CYCLE_NOTE_RE.sub("", assembly) if assembly else assembly), error


@pytest.fixture(scope="module")
def lowp_wmma_kernel(tmp_path_factory):
    """Generate each (type, conjugation, wave tile) kernel once per module."""
    cache = {}

    def generate(dtype, conj_a, conj_b, tiles_a=6, tiles_b=5, source_swap=False):
        key = (dtype, conj_a, conj_b, tiles_a, tiles_b, source_swap)
        if key not in cache:
            cache[key] = _emit_one_kernel(
                _lowp_wmma_config(*key), tmp_path_factory.mktemp("lowp_wmma"))
        return cache[key]

    return generate


def _main_loop(assembly):
    """Return (lines, iterations) of the main loop; it holds two iterations
    when the loop is unrolled for the pointer swap."""
    loops = _LOOP_RE.findall(assembly)
    assert len(loops) == 1
    iterations = 2 if "label_LoopEndL_oddexit:" in assembly else 1
    return loops[0].splitlines(), iterations


def _forget_overwritten(content, line):
    """Drop the tracked content of the registers `line` writes.

    The packed operands stay in pool registers from their split to the last matrix instruction
    that reads them. Any other instruction scheduled in between that writes one of them (a
    temporary of code generated while the register was free) has to fail the decoding.
    """
    written = _POOL_WRITE_RE.match(line)
    if written:
        for register in _registers(written[1]):
            content.pop(register, None)


def _passes_second_accumulator(assembly):
    """Whether the kernel's target passes every complex pair through a second accumulator."""
    target = _TARGET_RE.search(assembly)
    assert target, "the kernel names no target"
    return target[1] in _SECOND_ACC_TARGETS


class _SumFlow:
    """Follows the running sum of each accumulator through the second accumulator.

    With `second_acc`, the first matrix instruction of every pair reads Cr (or Ci) and
    writes the second accumulator, and the matrix instruction right after it reads the
    second accumulator and writes the same Cr (or Ci); nothing else writes the second
    accumulator in between and no label separates the two. Without it, every matrix
    instruction accumulates in place. `wmma` returns the Cr / Ci operand an instruction
    accumulates into and its comment without the note on the second accumulator, so
    the arithmetic checks read a pair as two accumulations into Cr / Ci.
    """

    def __init__(self, second_acc):
        self.second_acc = second_acc
        self.open = None  # (second accumulator, Cr / Ci) between the two instructions of a pair

    def wmma(self, line, acc, acc_in, comment):
        comment = comment.strip()
        if self.open is not None:
            second, target = self.open
            self.open = None
            assert list(_registers(acc_in)) == list(_registers(second)), (
                "does not read the second accumulator the instruction before wrote: " + line)
            assert acc == target, "does not write the sum back into its accumulator: " + line
            assert comment.endswith(_FROM_SECOND), line
            return target, comment[:-len(_FROM_SECOND)]
        assert not comment.endswith(_FROM_SECOND), line
        if not self.second_acc:
            assert acc == acc_in and not comment.endswith(_INTO_SECOND), line
            return acc, comment
        assert comment.endswith(_INTO_SECOND), line
        assert acc_in.startswith("vgprValuC") and not acc.startswith("vgprValuC"), (
            "the first instruction of a pair does not write the second accumulator: " + line)
        self.open = (acc, acc_in)
        return acc_in, comment[:-len(_INTO_SECOND)]

    def other(self, line):
        """Any other line may not separate the two instructions of a pair."""
        if self.open is None:
            return
        assert not _LABEL_RE.match(line), "a label splits a matrix instruction pair: " + line
        written = _POOL_WRITE_RE.match(line)
        if written:
            assert not set(_registers(written[1])) & set(_registers(self.open[0])), (
                "overwrites the second accumulator inside a pair: " + line)

    def close(self):
        assert self.open is None, "a matrix instruction pair is left open"


def _registers(operand):
    """Register numbers of 'v[680-512:687-512]' style operands (MSB offset dropped)."""
    first, _, last = operand.partition(":")
    first, last = (int(text.split("-")[0]) for text in (first, last or first))
    return range(first, last + 1)


def _raw_register(operand):
    """(matrix, wave tile, register in the operand) of an interleaved A/B source."""
    raw = _RAW_RE.fullmatch(operand)
    assert raw, operand
    offset, unroll, inner, register = (int(text) for text in raw.groups()[1:])
    # One iteration per buffer in these kernels: only the wave-tile offset varies.
    assert unroll == inner == 0, operand
    assert offset % _RAW_PER_OPERAND == 0 and register < _RAW_PER_OPERAND, operand
    return raw[1], offset // _RAW_PER_OPERAND, register


def _accumulator(operand, tiles_a, tiles_b):
    """(part, A wave tile, B wave tile) an accumulator operand belongs to.

    Accumulators are laid out real parts first, then imaginary parts, each
    ordered by B wave tile and then A wave tile.
    """
    acc = _ACC_RE.fullmatch(operand)
    assert acc and int(acc[2]) == _ACC_REGISTERS - 1, operand
    index, remainder = divmod(int(acc[1]), _ACC_REGISTERS)
    assert remainder == 0, operand
    imaginary, subtile = divmod(index, tiles_a * tiles_b)
    assert imaginary < 2, operand
    return ("Cr", "Ci")[imaginary], subtile % tiles_a, subtile // tiles_a


def _decode(lines, tiles_a, tiles_b, only_matrix_writes=False, source_swap=False, second_acc=False):
    """Decode the packing and the matrix instructions in program order.

    Returns (products, packs): one _Product per matrix instruction and one
    (matrix, wave tile, part, register) per v_perm_b32.

    Nothing is taken on trust from the comments. A v_perm_b32 is read from its
    operands: the selector says which half it extracts, the two sources have
    to be the raw register pair (2k+1, 2k) of one wave-tile operand, and the
    destination then holds register k of that planar half. The v_perm_b32
    destinations and their sign-flip copies are tracked, so a scratch register
    recycled by a later pack or copy is read with the content it has at that
    point, and a matrix instruction has to read registers 0..7 of one planar
    half, of the A and B wave tiles its accumulator belongs to, A in the first
    source slot and B in the second one (exchanged by SourceSwap). The tracked
    content is dropped at every label, so no packed operand is carried across
    a branch target or from one emission of the loop body into the next.
    `second_acc` says whether every pair passes through the second accumulator
    (see _SumFlow); CH / CBF kernels exist only on gfx1251, which accumulates in place.
    """
    content = {}
    products = []
    packs = []
    flow = _SumFlow(second_acc)
    for line in lines:
        if not line.startswith("v_wmma"):
            flow.other(line)
        if _LABEL_RE.match(line):
            content.clear()
            continue
        if line.startswith("v_perm_b32"):
            perm = _PERM_RE.match(line)
            assert perm, line
            dst, high, low, selector, comment = perm.groups()
            part = _SELECTOR_PART[int(selector, 0)]
            matrix, tile, register = _raw_register(low)
            assert register % 2 == 0, line
            assert _raw_register(high) == (matrix, tile, register + 1), line
            # The comment is only a cross-check of the decoded instruction.
            assert comment.strip() == "pack %s %s[%d:%d]" % (matrix, part, register, register + 1), line
            (target,) = _registers(dst)
            content[target] = (matrix, tile, part, 1, register // 2)
            packs.append((matrix, tile, part, register // 2))
            continue
        negated = _NEGATE_RE.match(line)
        if negated:
            (source,), (target,) = _registers(negated[2]), _registers(negated[1])
            assert source in content, "negates a register that is not packed: " + line
            matrix, tile, part, sign, register = content[source]
            content[target] = (matrix, tile, part, -sign, register)
            continue
        wmma = _WMMA_RE.match(line)
        if not wmma:
            assert not line.startswith("v_wmma"), line
            _forget_overwritten(content, line)
            if only_matrix_writes:
                assert not re.match(r"\S+ v\[vgprValuC", line), (
                    "unexpected accumulator write: " + line)
            continue
        _, acc, src0, src1, acc_in, hints, comment = wmma.groups()
        acc, comment = flow.wmma(line, acc, acc_in, comment)
        name, tile_a, tile_b = _accumulator(acc, tiles_a, tiles_b)
        # Exactly one accumulator negation, behind any operand reuse hint. That
        # is the order of the final kernel text and the one the assembler takes.
        modifiers = hints.split()
        assert set(modifiers) <= _REUSE_HINTS | {_NEG_ACC}, line
        assert len(modifiers) == len(set(modifiers)), line
        assert line.count("neg_lo") == modifiers.count(_NEG_ACC), line
        if _NEG_ACC in modifiers:
            assert modifiers[-1] == _NEG_ACC, line
        parts = {}
        tiles = {}
        slots = []
        sign = 1
        for operand in (src0, src1):
            registers = _registers(operand)
            assert len(registers) == _PERMS_PER_OPERAND // 2, line
            states = [content.get(register) for register in registers]
            assert None not in states, "operand is not packed in this emission: " + line
            assert [state[4] for state in states] == list(range(len(states))), line
            sources = {state[:4] for state in states}
            assert len(sources) == 1, "mixed operand registers: " + line
            matrix, tile, part, operand_sign = sources.pop()
            parts[matrix] = part
            tiles[matrix] = tile
            slots.append(matrix)
            sign *= operand_sign
        # The first source is the A operand and the second one the B operand;
        # SourceSwap exchanges them.
        assert slots == (["B", "A"] if source_swap else ["A", "B"]), line
        # Each subtile multiplies its own A and its own B wave tile.
        assert (tiles["A"], tiles["B"]) == (tile_a, tile_b), line
        products.append(_Product(acc, name, _NEG_ACC in modifiers, (parts["A"], parts["B"]),
                                 (tile_a, tile_b), sign, comment))
    flow.close()
    return products, packs


def _expected_terms(conj_a, conj_b):
    """Signed products of conj?(A) * conj?(B), for the real and the imaginary part."""
    sign_a = -1 if conj_a else 1
    sign_b = -1 if conj_b else 1
    real = {("real", "real"): 1, ("imag", "imag"): -sign_a * sign_b}
    imag = {("imag", "real"): sign_a, ("real", "imag"): sign_b}
    return real, imag


def _assert_complex_products(products, conj_a, conj_b, iterations, tiles_a, tiles_b):
    """Check what every accumulator holds after `iterations` emissions, and how it got there."""
    terms = dict(zip(("Cr", "Ci"), _expected_terms(conj_a, conj_b)))
    negating = "Cr" if conj_a == conj_b else "Ci"
    by_acc = {}
    for product in products:
        by_acc.setdefault(product.acc, []).append(product)
    # One real and one imaginary accumulator for every (A, B) wave-tile pair.
    assert sorted((writes[0].name, writes[0].tiles) for writes in by_acc.values()) == sorted(
        (name, (tile_a, tile_b)) for name in terms for tile_a in range(tiles_a) for tile_b in range(tiles_b))
    for acc, writes in by_acc.items():
        name = writes[0].name
        expected = terms[name]
        assert len(writes) == 2 * iterations, acc
        # Symbolic evaluation: C = P - C flips everything accumulated so far.
        carried = 1
        total = dict.fromkeys(expected, 0)
        for product in writes:
            assert product.parts in expected, (acc, product.comment)
            assert product.comment.startswith(name + " "), (acc, product.comment)
            # Exactly one of the two parts subtracts through the accumulator.
            assert product.neg_acc == (name == negating), (acc, product.comment)
            if product.neg_acc:
                carried = -carried
                total = {key: -value for key, value in total.items()}
            total[product.parts] += product.sign
        assert carried == 1, acc
        assert total == {key: iterations * value for key, value in expected.items()}, acc
        # The two writes of one emission are adjacent on this accumulator, so
        # a negate pair is never split by a plain accumulation and never left
        # half-open. Its first instruction multiplies the subtracted product.
        for first, second in zip(writes[0::2], writes[1::2]):
            assert {first.parts, second.parts} == set(expected), acc
            if first.neg_acc:
                assert first.sign == second.sign == 1, acc
                assert (expected[first.parts], expected[second.parts]) == (-1, 1), (
                    acc, first.comment, second.comment)
                assert re.fullmatch(r"%s = A[ri]\*B[ri] - %s" % (name, name), first.comment), first.comment


def _assert_packs(packs, tiles_a, tiles_b, copies_a, copies_b):
    """Every register of every planar half is packed `copies` times, and nothing else is."""
    expected = Counter()
    for matrix, tiles, copies in (("A", tiles_a, copies_a), ("B", tiles_b, copies_b)):
        for tile in range(tiles):
            for part in _SELECTOR_PART.values():
                for register in range(_PERMS_PER_OPERAND // 2):
                    expected[(matrix, tile, part, register)] = copies
    assert Counter(packs) == expected


def _operand_negations(lines):
    return sum(1 for line in lines if _NEGATE_RE.match(line))


def _assert_whole_kernel(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted):
    """Apply the main-loop rules to every emission of the loop body in the kernel.

    Returns (v_perm_b32 count, accumulator-negating instruction count).
    """
    lines = assembly.splitlines()
    subtiles = tiles_a * tiles_b
    emissions = _main_loop(assembly)[1] + _extra_emissions(assembly)
    products, packs = _decode(lines, tiles_a, tiles_b)
    assert sum(line.startswith("v_wmma") for line in lines) == len(products) == emissions * 4 * subtiles
    assert sum(line.startswith("v_perm_b32") for line in lines) == len(packs)
    # Hoisted: one packed copy per operand and emission. Otherwise every
    # subtile packs its own copy of the A and of the B operand it reads.
    _assert_packs(packs, tiles_a, tiles_b,
                  emissions * (1 if hoisted else tiles_b), emissions * (1 if hoisted else tiles_a))
    negating = sum(product.neg_acc for product in products)
    assert sum("neg_lo" in line for line in lines) == negating == emissions * 2 * subtiles
    # Only CC negates operands (Ai and Ar for the imaginary part). Hoisted,
    # each A operand keeps one copy per negated part; otherwise every subtile
    # negates once per negative product.
    both = conj_a and conj_b
    negations = (tiles_a if hoisted else subtiles) * 2 * both
    assert _operand_negations(lines) == emissions * (_PERMS_PER_OPERAND // 2) * negations
    _assert_complex_products(products, conj_a, conj_b, emissions, tiles_a, tiles_b)
    return len(packs), negating


@pytest.mark.parametrize("dtype", ["CH", "CBF"])
def test_wmma_main_loop_packs_each_operand_once(lowp_wmma_kernel, dtype):
    tiles_a, tiles_b = 6, 5
    assembly, error = lowp_wmma_kernel(dtype, False, False, tiles_a, tiles_b)
    assert error == 0
    lines, iterations = _main_loop(assembly)
    assert iterations == 2
    products, packs = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True)
    # One packed copy per A and per B wave-tile operand, not one per subtile
    # (2 * 2 * 16 * 30 = 1920 for this tile).
    assert sum(1 for line in lines if line.startswith("v_perm_b32")) == len(packs)
    assert len(packs) == iterations * _PERMS_PER_OPERAND * (tiles_a + tiles_b) == 352
    _assert_packs(packs, tiles_a, tiles_b, iterations, iterations)
    # ... and every subtile reads the copy of its own A and B wave tile
    # (checked per instruction by _decode): each operand part is shared.
    for matrix, tiles, readers in ((0, tiles_a, tiles_b), (1, tiles_b, tiles_a)):
        reads = Counter((product.tiles[matrix], product.parts[matrix]) for product in products)
        assert reads == {(tile, part): iterations * 2 * readers
                         for tile in range(tiles) for part in _SELECTOR_PART.values()}
    # The no-load loops and the tail loop pack the same way.
    assert _assert_whole_kernel(assembly, False, False, tiles_a, tiles_b, hoisted=True) == \
        _kernel_totals(assembly, 176, 60)


def test_wmma_main_loop_packs_per_subtile_when_registers_run_out(lowp_wmma_kernel):
    tiles_a, tiles_b = 8, 5
    assembly, error = lowp_wmma_kernel("CH", False, False, tiles_a, tiles_b)
    # The 256x160 tile has no room to keep 13 packed operands alive; it must
    # generate with the per-subtile packing.
    assert error == 0
    lines, iterations = _main_loop(assembly)
    subtiles = tiles_a * tiles_b
    products, packs = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True)
    assert sum(1 for line in lines if line.startswith("v_perm_b32")) == len(packs)
    assert len(packs) == iterations * 2 * _PERMS_PER_OPERAND * subtiles == 2560
    _assert_packs(packs, tiles_a, tiles_b, iterations * tiles_b, iterations * tiles_a)
    # The accumulator-negate pairs do not depend on the packing mode.
    assert sum(product.neg_acc for product in products) == iterations * 2 * subtiles
    assert _operand_negations(lines) == 0
    _assert_complex_products(products, False, False, iterations, tiles_a, tiles_b)
    assert _assert_whole_kernel(assembly, False, False, tiles_a, tiles_b, hoisted=False) == \
        _kernel_totals(assembly, 1280, 80)


@pytest.mark.parametrize("dtype", ["CH", "CBF"])
@pytest.mark.parametrize("conj_a,conj_b", _CONJ_PATTERNS)
def test_wmma_main_loop_accumulator_negate_pairs(lowp_wmma_kernel, dtype, conj_a, conj_b):
    tiles_a, tiles_b = 6, 5
    subtiles = tiles_a * tiles_b
    assembly, error = lowp_wmma_kernel(dtype, conj_a, conj_b, tiles_a, tiles_b)
    assert error == 0
    lines, iterations = _main_loop(assembly)
    products, _ = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True)
    assert len(products) == iterations * 4 * subtiles

    # Exactly one of the two parts subtracts through the accumulator: the real
    # part when both or neither operand is conjugated, else the imaginary part.
    negating = [product for product in products if product.neg_acc]
    assert len(negating) == iterations * 2 * subtiles
    part = "Cr" if conj_a == conj_b else "Ci"
    assert all(product.name == part and product.comment.startswith(part + " = ")
               for product in negating)
    assert sum(_NEG_ACC in line for line in lines) == len(negating)

    # Only CC negates operands (both imaginary-part products are negative,
    # which a single pair cannot express): one -Ar and one -Ai copy per A operand.
    expected_negations = iterations * _PERMS_PER_OPERAND * tiles_a if conj_a and conj_b else 0
    assert _operand_negations(lines) == expected_negations

    _assert_complex_products(products, conj_a, conj_b, iterations, tiles_a, tiles_b)

    # Every other emission of the loop body follows the same rules.
    assert _assert_whole_kernel(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted=True) == \
        _kernel_totals(assembly, 176, 60)


@pytest.mark.parametrize("conj_a,conj_b,copies", [
    (False, False, 0), (False, True, 0), (True, False, 0), (True, True, 2),
])
def test_wmma_main_loop_register_estimate_counts_negated_operand_copies(
        monkeypatch, tmp_path, conj_a, conj_b, copies):
    """The hoist decision has to count every register the hoist keeps alive,
    including the negated copies each A operand needs when both operands are
    conjugated.

    The estimate is read where it is computed and compared with the registers
    the generated loop body really writes, so the check does not depend on how
    close a particular kernel is to its register limit.
    """
    import tensilelite.KernelWriterAssembly as kernel_writer

    estimate = kernel_writer._complexHoistVgprNeed
    estimates = []

    def recorded(*args):
        estimates.append(estimate(*args))
        return estimates[-1]

    monkeypatch.setattr(kernel_writer, "_complexHoistVgprNeed", recorded)
    tiles_a, tiles_b = 6, 5
    assembly, error = _emit_one_kernel(
        _lowp_wmma_config("CH", conj_a, conj_b, tiles_a, tiles_b), tmp_path)
    assert error == 0
    # The operands are hoisted: the estimate describes the emitted code.
    _assert_whole_kernel(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted=True)
    lines, iterations = _main_loop(assembly)
    _, packs = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True)
    # Hoisted, every v_perm_b32 and every sign flip writes a register that
    # stays checked out until the end of the iteration.
    held, remainder = divmod(len(packs) + _operand_negations(lines), iterations)
    assert remainder == 0
    half = _PERMS_PER_OPERAND // 2
    assert held == (tiles_a + tiles_b) * 2 * half + tiles_a * copies * half
    # One estimate per emission of the loop body, each equal to what is held.
    assert len(estimates) == iterations + _extra_emissions(assembly)
    assert set(estimates) == {held}


def test_wmma_sub_iteration_packs_each_operand_once_per_call(monkeypatch, tmp_path):
    """A main loop split into sub-iterations hoists per sub-iteration.

    Without TDM and the pointer swap the 8x4 wave-tile loop body is emitted as
    four sub-iterations of 4x2 subtiles. Each of them keeps only its own six
    packed operands alive, which fits; twelve (the whole wave tile) would not.
    """
    import tensilelite.KernelWriterAssembly as kernel_writer

    estimate = kernel_writer._complexHoistVgprNeed
    estimates = []

    def recorded(*args):
        estimates.append(estimate(*args))
        return estimates[-1]

    monkeypatch.setattr(kernel_writer, "_complexHoistVgprNeed", recorded)
    tiles_a, tiles_b = 8, 4
    assembly, error = _emit_one_kernel(
        _lowp_wmma_config("CH", False, False, tiles_a, tiles_b, tdm=False,
                          expand_pointer_swap=False), tmp_path)
    assert error == 0
    # The register estimate covers the tiles one call visits: 4 + 2 operands in
    # each sub-iteration of the main loop and of the two no-load loops, all
    # twelve in the tail loop. This check does not depend on how many registers
    # the kernel has left, so a wrong estimate is told apart from a kernel that
    # has run out of registers for the hoist.
    assert sorted(estimates) == 12 * [_PERMS_PER_OPERAND * 6] + [_PERMS_PER_OPERAND * 12]
    lines, iterations = _main_loop(assembly)
    assert iterations == 1
    # The comments of this kernel's loop end in a cycle note.
    lines = [re.sub(r" <This is \d+-cycle>$", "", line) for line in lines]
    products, packs = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True)
    assert len(products) == 4 * tiles_a * tiles_b
    _assert_complex_products(products, False, False, iterations, tiles_a, tiles_b)
    # The four sub-iterations cover (A half) x (B half): every A and every B
    # operand is read by two of them and packed once in each, 4 * 16 * (4 + 2).
    # Per-subtile packing would take 2 * 16 * 32 = 1024 instead.
    # This is the only wave tile of this configuration where the whole-tile
    # estimate does not fit and the per-call one does, and it fits with just 8
    # registers to spare (96 + 16 needed, 120 free). A count of 1024 with the
    # estimates above unchanged means the kernel's own register use leaves less
    # than the hoist headroom, not that the hoist estimate is wrong.
    assert sum(1 for line in lines if line.startswith("v_perm_b32")) == len(packs) == 384
    _assert_packs(packs, tiles_a, tiles_b, 2, 2)


def test_wmma_main_loop_source_swap_exchanges_operand_slots(lowp_wmma_kernel):
    """SourceSwap puts B in the first source slot and A in the second one."""
    tiles_a, tiles_b = 6, 5
    assembly, error = lowp_wmma_kernel("CH", True, True, tiles_a, tiles_b, source_swap=True)
    assert error == 0
    lines, iterations = _main_loop(assembly)
    products, _ = _decode(lines, tiles_a, tiles_b, only_matrix_writes=True, source_swap=True)
    assert len(products) == iterations * 4 * tiles_a * tiles_b
    assert sum(product.neg_acc for product in products) == iterations * 2 * tiles_a * tiles_b
    _assert_complex_products(products, True, True, iterations, tiles_a, tiles_b)


# Complex fp32 (DataType C) takes the same branch with v_wmma_f32_16x16x4_f32. One wave-tile operand is four
# interleaved registers [r0, i0, r1, i1]; v_mov_b32 splits it into two real and two imaginary registers and
# v_add_f32 negates a planar half. The loop body runs DepthU / 4 matrix steps, each one call of the emitter
# with its own operands.
#
# The kernels are generated for gfx1251 and for gfx1250. gfx1251 runs the clustered loop of the CH/CBF
# tests. gfx1250 runs the shape of the complex fp32 solutions in its logic files: TDM without a cluster,
# PrefetchGlobalRead 2 and no pointer swap.
_C32_ARCHS = ["gfx1251", "gfx1250"]
_C32_RAW_PER_OPERAND = 4
_C32_STEPS = 8            # DepthU = 32
_C32_MOV_RE = re.compile(r"^v_mov_b32 v\[?([^\],]+)\]?, v\[(vgprValu[AB]_X\d+[^\]]*)\]\s*// (.*)$")
_C32_NEGATE_RE = re.compile(r"^v_add_f32 v\[?([^\],]+)\]?, -v\[?([^\],]+)\]?, 0\b")
_C32_BUFFER_RE = re.compile(r"vgprValu[AB]_X(\d+)_")
_C32_SKIP_LABEL_RE = re.compile(r"^label_skipCB\w+:")


def _c32_wmma_config(conj_a, conj_b, tiles_a=2, tiles_b=2, arch="gfx1251", library_shape=None):
    """`library_shape` selects the loop shape of the logic files; gfx1250 takes it by default."""
    if library_shape is None:
        library_shape = arch == "gfx1250"
    shape = dict(cluster=False, prefetch_global_read=2, expand_pointer_swap=False,
                 store_vector_width=2) if library_shape else {}
    config = _lowp_wmma_config("C", conj_a, conj_b, tiles_a, tiles_b, arch=arch, **shape)
    problem, sizes = config["BenchmarkProblems"][0]
    for key in ("DataTypeA", "DataTypeB", "MacDataTypeA", "MacDataTypeB",
                "MXBlockA", "MXBlockB"):
        del problem[key]
    problem.update({"DestDataType": "C", "HighPrecisionAccumulate": False})
    sizes["ForkParameters"][0] = {"MatrixInstruction": [[16, 16, 4, 1, 1, tiles_a, tiles_b, 2, 2]]}
    return config


def _c32_wmma_assembly(directory, conj_a, conj_b, tiles_a=2, tiles_b=2, **shape):
    assembly, error = _emit_one_kernel(_c32_wmma_config(conj_a, conj_b, tiles_a, tiles_b, **shape), directory)
    assert error == 0
    assert "v_perm_b32" not in assembly
    return assembly


def _decode_c32(lines, tiles_a, tiles_b, second_acc):
    """Decode the fp32 operand splits and matrix instructions of one loop body in program order.

    Returns (products, splits, negations): one _Product per matrix instruction, one (matrix, wave tile,
    part, register) per v_mov_b32 split and the number of v_add_f32 negations. The register content is
    tracked through the splits and negations, so a matrix instruction has to read both registers of one
    planar half, of the A and the B wave tile its accumulator belongs to and of the same matrix step.
    `second_acc` says whether every pair passes through the second accumulator (see _SumFlow).
    """
    content = {}
    products = []
    splits = []
    negations = 0
    flow = _SumFlow(second_acc)
    for line in lines:
        line = re.sub(r" <This is \d+-cycle>$", "", line)
        if not line.startswith("v_wmma"):
            flow.other(line)
        if _LABEL_RE.match(line):
            # A skipped barrier signal rejoins straight-line code; any other label starts afresh.
            if not _C32_SKIP_LABEL_RE.match(line):
                content.clear()
            continue
        mov = _C32_MOV_RE.match(line)
        if mov:
            raw = _RAW_RE.fullmatch(mov[2])
            assert raw, line
            offset, unroll, inner, register = (int(text) for text in raw.groups()[1:])
            assert unroll == inner == 0 and offset % _C32_RAW_PER_OPERAND == 0, line
            assert register < _C32_RAW_PER_OPERAND, line
            part = ("real", "imag")[register % 2]
            assert mov[3].strip() == "deint %s %s[%d]" % (raw[1], part[:2], register // 2), line
            (target,) = _registers(mov[1])
            step = int(_C32_BUFFER_RE.match(mov[2])[1])
            content[target] = (raw[1], offset // _C32_RAW_PER_OPERAND, part, 1, step, register // 2)
            splits.append((raw[1], offset // _C32_RAW_PER_OPERAND, part, register // 2))
            continue
        assert not line.startswith("v_mov_b32 ") or "vgprValu" not in line, line
        negated = _C32_NEGATE_RE.match(line)
        if negated:
            (source,), (target,) = _registers(negated[2]), _registers(negated[1])
            assert source in content, "negates a register that is not split: " + line
            matrix, tile, part, sign, step, register = content[source]
            content[target] = (matrix, tile, part, -sign, step, register)
            negations += 1
            continue
        wmma = _WMMA_RE.match(line)
        if not wmma:
            assert not line.startswith("v_wmma"), line
            _forget_overwritten(content, line)
            assert not re.match(r"\S+ v\[vgprValuC", line), "unexpected accumulator write: " + line
            continue
        name, acc, src0, src1, acc_in, hints, comment = wmma.groups()
        assert name == "v_wmma_f32_16x16x4_f32", line
        acc, comment = flow.wmma(line, acc, acc_in, comment)
        part_name, tile_a, tile_b = _accumulator(acc, tiles_a, tiles_b)
        modifiers = hints.split()
        assert set(modifiers) <= _REUSE_HINTS | {_NEG_ACC}, line
        assert line.count("neg_lo") == modifiers.count(_NEG_ACC) <= 1, line
        if _NEG_ACC in modifiers:
            assert modifiers[-1] == _NEG_ACC, line
        parts = {}
        tiles = {}
        steps = set()
        sign = 1
        for slot, operand in zip("AB", (src0, src1)):
            states = [content.get(register) for register in _registers(operand)]
            assert len(states) == 2 and None not in states, "operand is not split in this emission: " + line
            assert [state[5] for state in states] == [0, 1], line
            assert len({state[:5] for state in states}) == 1, "mixed operand registers: " + line
            matrix, tile, part, operand_sign, step = states[0][:5]
            assert matrix == slot, line
            parts[matrix] = part
            tiles[matrix] = tile
            steps.add(step)
            sign *= operand_sign
        assert len(steps) == 1, "operands of different matrix steps: " + line
        assert (tiles["A"], tiles["B"]) == (tile_a, tile_b), line
        products.append(_Product(acc, part_name, _NEG_ACC in modifiers, (parts["A"], parts["B"]),
                                 (tile_a, tile_b), sign, comment))
    flow.close()
    return products, splits, negations


def _assert_c32_emission(lines, conj_a, conj_b, tiles_a, tiles_b, hoisted, second_acc):
    """Check the splits, the negations and the signed products of one emission of the loop body.

    Returns (splits, negations, matrix steps). The number of matrix steps is read from the lines: every
    step multiplies four products per subtile.
    """
    subtiles = tiles_a * tiles_b
    products, splits, negations = _decode_c32(lines, tiles_a, tiles_b, second_acc)
    steps, remainder = divmod(len(products), 4 * subtiles)
    assert steps > 0 and remainder == 0
    assert sum(line.startswith("v_wmma") for line in lines) == len(products)
    assert sum(line.startswith("v_mov_b32") for line in lines) == len(splits)
    assert sum(line.startswith("v_add_f32") for line in lines) == negations
    # Hoisted: every operand is split once per matrix step. Otherwise every subtile splits its own copy.
    expected = Counter()
    for matrix, tiles, readers in (("A", tiles_a, tiles_b), ("B", tiles_b, tiles_a)):
        for tile in range(tiles):
            for part in ("real", "imag"):
                for register in range(2):
                    expected[(matrix, tile, part, register)] = steps * (1 if hoisted else readers)
    assert Counter(splits) == expected
    # Only the imaginary part with both operands conjugated negates operands (-Ai and -Ar, two
    # registers each): once per A operand when hoisted, once per subtile otherwise. Every other
    # subtraction goes through the accumulator.
    both = int(conj_a and conj_b)
    assert negations == steps * 2 * 2 * both * (tiles_a if hoisted else subtiles)
    assert sum(product.neg_acc for product in products) == steps * 2 * subtiles
    assert sum("neg_lo" in line for line in lines) == steps * 2 * subtiles
    _assert_complex_products(products, conj_a, conj_b, steps, tiles_a, tiles_b)
    return len(splits), negations, steps


def _assert_c32_main_loop(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted):
    """Check the splits, the negations and the signed products of the main loop."""
    lines, iterations = _main_loop(assembly)
    splits, negations, steps = _assert_c32_emission(lines, conj_a, conj_b, tiles_a, tiles_b, hoisted,
                                                    _passes_second_accumulator(assembly))
    assert steps == iterations * _C32_STEPS
    return splits, negations


def _c32_emissions(assembly):
    """The blocks of the kernel that hold matrix instructions, each from one label to the next.

    The blocks end where the decoder drops the register content it tracks, so a block is one emission
    of the loop body, or the iterations of the main loop.
    """
    blocks = [[]]
    for line in assembly.splitlines():
        if _LABEL_RE.match(line) and not _C32_SKIP_LABEL_RE.match(line):
            blocks.append([])
        blocks[-1].append(line)
    return [block for block in blocks if any(line.startswith("v_wmma") for line in block)]


def _assert_c32_whole_kernel(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted):
    """Apply the main-loop rules to every emission of the loop body: the main loop, the no-load loops
    and the tail loop. Each of them has to take the hoisted form, or each the per-subtile one.

    Returns the matrix steps of each emission.
    """
    blocks = _c32_emissions(assembly)
    tail = not _tail_folded(assembly)
    assert blocks[0][0] == "label_LoopBeginL:"
    assert (blocks[-1][0] == "label_TailLoopBeginL:") == tail
    second_acc = _passes_second_accumulator(assembly)
    counts = [_assert_c32_emission(block, conj_a, conj_b, tiles_a, tiles_b, hoisted, second_acc)
              for block in blocks]
    steps = [count[2] for count in counts]
    # The main loop, at least two no-load loops of one loop body each, and the tail loop (unless
    # the K tail is folded), whose matrix steps are the ones read from its block.
    assert steps[0] == _main_loop(assembly)[1] * _C32_STEPS
    no_load = steps[1:-1] if tail else steps[1:]
    assert len(no_load) >= 2 and set(no_load) == {_C32_STEPS}
    # No matrix instruction, split or negation outside these blocks.
    lines = [re.sub(r" <This is \d+-cycle>$", "", line) for line in assembly.splitlines()]
    assert sum(line.startswith("v_wmma") for line in lines) == sum(steps) * 4 * tiles_a * tiles_b
    assert sum(bool(_C32_MOV_RE.match(line)) for line in lines) == sum(count[0] for count in counts)
    assert sum(line.endswith(("// Ai=-Ai", "// Ar=-Ar")) for line in lines) == sum(count[1] for count in counts)
    return steps


@pytest.mark.parametrize("arch", _C32_ARCHS)
@pytest.mark.parametrize("conj_a,conj_b", _CONJ_PATTERNS)
def test_single_complex_wmma_main_loop_splits_each_operand_once(tmp_path, arch, conj_a, conj_b):
    """DataType C splits each A and B wave-tile operand once per matrix step and subtracts through the
    accumulator."""
    assembly = _c32_wmma_assembly(tmp_path, conj_a, conj_b, arch=arch)
    splits, negations = _assert_c32_main_loop(assembly, conj_a, conj_b, 2, 2, hoisted=True)
    steps = _main_loop(assembly)[1] * _C32_STEPS
    # (2 + 2) operands of four registers in each matrix step; per-subtile splitting takes twice as
    # many on this 2x2 wave tile. With both operands conjugated each of the two A operands keeps a
    # negated copy of both halves.
    assert splits == steps * 16
    assert negations == (steps * 8 if conj_a and conj_b else 0)
    # The no-load loops and the tail loop split and subtract the same way.
    _assert_c32_whole_kernel(assembly, conj_a, conj_b, 2, 2, hoisted=True)


@pytest.mark.parametrize("arch", _C32_ARCHS)
def test_single_complex_wmma_main_loop_splits_per_subtile_when_registers_run_out(monkeypatch, tmp_path, arch):
    """A hoist estimate past the register limit keeps the per-subtile split; the accumulator negate
    does not depend on it."""
    import tensilelite.KernelWriterAssembly as kernel_writer

    monkeypatch.setattr(kernel_writer, "_COMPLEX_HOIST_VGPR_MARGIN", 1 << 20)
    assembly = _c32_wmma_assembly(tmp_path, True, True, arch=arch)
    splits, negations = _assert_c32_main_loop(assembly, True, True, 2, 2, hoisted=False)
    steps = _main_loop(assembly)[1] * _C32_STEPS
    assert (splits, negations) == (steps * 32, steps * 16)
    # Every other emission of the loop body splits per subtile as well.
    _assert_c32_whole_kernel(assembly, True, True, 2, 2, hoisted=False)


@pytest.mark.parametrize("arch", _C32_ARCHS)
def test_single_complex_wmma_library_shape_splits_each_operand_once(tmp_path, arch):
    """The loop shape of the complex fp32 solutions in the logic files, on a 2x1 wave tile: TDM without
    a cluster, PrefetchGlobalRead 2 and no pointer swap."""
    tiles_a, tiles_b = 2, 1
    assembly = _c32_wmma_assembly(tmp_path, False, False, tiles_a, tiles_b, arch=arch, library_shape=True)
    assert _main_loop(assembly)[1] == 1
    splits, negations = _assert_c32_main_loop(assembly, False, False, tiles_a, tiles_b, hoisted=True)
    assert (splits, negations) == (_C32_STEPS * 12, 0)
    # The main loop, the no-load loops (one more with this prefetch) and the tail loop, unless the
    # K tail is folded.
    assert len(_assert_c32_whole_kernel(assembly, False, False, tiles_a, tiles_b, hoisted=True)) == \
        4 + (not _tail_folded(assembly))


@pytest.mark.parametrize("arch", _C32_ARCHS)
@pytest.mark.parametrize("conj_a,conj_b,copies", [
    (False, False, 0), (False, True, 0), (True, False, 0), (True, True, 2),
])
def test_single_complex_wmma_register_estimate_counts_planar_and_negated_copies(
        monkeypatch, tmp_path, arch, conj_a, conj_b, copies):
    """The estimate of one matrix step equals the registers its hoisted splits and negations write."""
    import tensilelite.KernelWriterAssembly as kernel_writer

    estimate = kernel_writer._complexHoistVgprNeed
    calls = []

    def recorded(*args):
        calls.append((args, estimate(*args)))
        return calls[-1][1]

    monkeypatch.setattr(kernel_writer, "_complexHoistVgprNeed", recorded)
    tiles_a, tiles_b = 3, 2
    assembly = _c32_wmma_assembly(tmp_path, conj_a, conj_b, tiles_a, tiles_b, arch=arch)
    splits, negations = _assert_c32_main_loop(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted=True)
    held, remainder = divmod(splits + negations, _main_loop(assembly)[1] * _C32_STEPS)
    assert remainder == 0
    # Two registers per planar half: a real and an imaginary half per operand, `copies` negated
    # halves per A operand.
    assert held == (tiles_a + tiles_b) * 2 * 2 + tiles_a * copies * 2
    assert {args for args, _ in calls} == {(tiles_a, tiles_b, 2, copies)}
    assert {need for _, need in calls} == {held}
    # One estimate per matrix step of every emission of the loop body.
    assert len(calls) == sum(_assert_c32_whole_kernel(assembly, conj_a, conj_b, tiles_a, tiles_b, hoisted=True))


# The operand split and the operand negation know two element layouts. The hoist and the accumulator
# negate take whatever those produce, so a layout they do not know must not reach them.
@pytest.mark.parametrize("regs_a,regs_b,packed,supported", [
    (1, 1, True, True),      # CH / CBF: [real:16, imag:16] in one register
    (2, 2, False, True),     # C: one register per half
    (4, 4, False, False),    # two registers per half
    (4, 4, True, False),
    (2, 4, False, False),
    (4, 2, False, False),
    (2, 2, True, False),
    (1, 1, False, False),
])
def test_complex_wmma_split_supports_only_known_element_layouts(regs_a, regs_b, packed, supported):
    from tensilelite.KernelWriterAssembly import _complexWmmaSplitSupported

    assert _complexWmmaSplitSupported(regs_a, regs_b, packed) is supported


def test_complex_wmma_element_layouts_of_the_data_types():
    """The register counts the emitter passes for each complex type, and which of them are supported."""
    from tensilelite.KernelWriterAssembly import _complexWmmaSplitSupported

    layouts = {token: (DataType(token).numRegisters(), DataType(token).isLowPrecisionComplex())
               for token in ("CH", "CBF", "C", "Z")}
    assert layouts == {"CH": (1, True), "CBF": (1, True), "C": (2, False), "Z": (4, False)}
    assert {token: _complexWmmaSplitSupported(regs, regs, packed)
            for token, (regs, packed) in layouts.items()} == {"CH": True, "CBF": True, "C": True, "Z": False}


@pytest.mark.parametrize("dtype,layout", [("CH", (1, 1, True)), ("C", (2, 2, False))])
def test_complex_wmma_unsupported_element_layout_stops_generation(monkeypatch, tmp_path, capsys, dtype, layout):
    """The emitter asks about the element layout before it splits the first operand and stops the
    generation for a layout that is not supported: neither the hoisted nor the per-subtile split runs."""
    import tensilelite.KernelWriterAssembly as kernel_writer

    asked = []

    def refuse(*args):
        asked.append(args)
        return False

    monkeypatch.setattr(kernel_writer, "_complexWmmaSplitSupported", refuse)
    # Record the comment of every instruction of the two classes the splits are made of. They have
    # other users in the kernel, so the splits are told apart by their comments.
    comments = []

    def recording(instruction):
        def create(*args, **kwargs):
            comments.append(kwargs.get("comment", ""))
            return instruction(*args, **kwargs)
        return create

    monkeypatch.setattr(kernel_writer, "VMovB32", recording(kernel_writer.VMovB32))
    monkeypatch.setattr(kernel_writer, "VPermB32", recording(kernel_writer.VPermB32))
    config = _c32_wmma_config(False, False) if dtype == "C" else _lowp_wmma_config(dtype, False, False, 2, 2)
    with pytest.raises(SystemExit):
        _emit_one_kernel(config, tmp_path)
    assert asked == [layout]
    # The message names the operand types the register counts belong to.
    assert ("Complex WMMA operand split does not support %s/%s operands (%d and %d registers per element)"
            % (DataType(dtype), DataType(dtype), layout[0], layout[1])) in capsys.readouterr().out
    # The kernel was being written when it stopped, and no operand was split.
    assert comments
    assert not [comment for comment in comments if comment.startswith(("deint ", "pack "))]


@pytest.mark.parametrize("mac", ["CH", "CBF"])
def test_complex_wmma_unsupported_mac_layout_rejects_the_solution(monkeypatch, tmp_path, capsys, mac):
    """A complex fp32 problem whose MAC operands are packed 16-bit halves has no operand split. The
    solution is rejected in validation, so the generation of the other solutions goes on."""
    import yaml
    from config_harness import assert_config_rejects

    _require_assembler("gfx1251")
    config = _c32_wmma_config(False, False)
    problem, sizes = config["BenchmarkProblems"][0]
    problem.update({"MacDataTypeA": mac, "MacDataTypeB": mac})
    sizes["ForkParameters"][0] = {"MatrixInstruction": [[16, 16, 32, 1, 1, 2, 2, 2, 2]]}
    config["GlobalParameters"]["PrintSolutionRejectionReason"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    assert_config_rejects(path, "gfx1251", monkeypatch, capsys, [
        "reject: Complex WMMA de-interleave does not support %s/%s MAC operands for DataType %s"
        % (DataType(mac), DataType(mac), DataType("C"))])


def test_vgpr_budget_per_thread_is_one_rule_for_the_overflow_check_and_the_hoist():
    """A WGP of two CUs on WMMA hardware, one CU elsewhere, shared by the threads of the workgroup."""
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    writer = object.__new__(KernelWriterAssembly)
    writer.states = SimpleNamespace(regCaps={"PhysicalMaxVgprCU": 4096 * 32}, asmCaps={"HasWMMA": True})
    assert writer.vgprBudgetPerThread({"NumThreads": 128}) == 2048
    writer.states.asmCaps["HasWMMA"] = False
    assert writer.vgprBudgetPerThread({"NumThreads": 128}) == 1024
