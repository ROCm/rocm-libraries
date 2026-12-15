################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################
"""R9 — pre-shuffled (SwizzleTensor) arms of the subtile emitters, by direct call.

CPU-only characterization of the ``TileInfo.isPreShuffled`` branches that the
config-driven test (``test_mxf4_swizzleb_subtile_char.py``) cannot reach, plus
unit-level pinning of the arithmetic the shipped kernels depend on:

  Kernel.py    TileInfo.isPreShuffled derivation — that it reads
               ``SwizzleTensor{A,B}`` per tensor, is False for the MX scale
               tensors whatever the flag says, and defaults False when the key
               is absent (naming and other partially-built kernel dicts omit it).

  Kernel.py    _emitMultiDUTailSrdRewind's rewind distance. Multi-DU needs
               PrefetchGlobalRead=1 *and* a partial last macro tile, which the
               designed configs do not produce, so the pre-shuffled rewind is
               only reachable by calling it.

  SubtileGREmit.py  _emitGRPtrUpdate_TLU0 and _grComputeOffset_legacy, pinned as
               exact byte counts rather than as the presence of a comment. The
               end-to-end test can only say "B advanced differently from A"; here
               the value itself is checked against depthUBytes * rows-per-block,
               which is the thing that is wrong if B walks off its tile.

pytestmark = pytest.mark.unit. CPU-only; no GPU, no compile, no hardware.
"""

import contextlib

import pytest

from rocisa_test_state import preserve_rocisa_kernel_state

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _pin_rocisa_gfx950():
    """Pin the process-global rocIsa singleton to gfx950 for every test here.

    These mock-writer emits carry no ISA of their own and render through whatever
    arch a prior test left in the singleton; on an xdist worker that previously
    ran a gfx12 emit, ``VAddU32`` renders as ``v_add_nc_u32``. Re-pinning makes
    the instruction forms order-independent.
    """
    from codegen_harness import _init_rocisa_for

    with preserve_rocisa_kernel_state():
        _init_rocisa_for({"ISA": (9, 5, 0), "WavefrontSize": 64})
        yield


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------

class _MockPool:
    """Minimal register pool: hands out ascending indices, ignores check-ins."""

    def __init__(self, start=0):
        self._counter = start

    def size(self):
        return self._counter

    def checkOut(self, n, align=None, tag=None, preventOverflow=True):
        r = self._counter
        self._counter += n
        return r

    def checkIn(self, v):
        pass

    def checkOutAligned(self, n, align, name=None, tag=None, preventOverflow=True):
        r = self._counter
        self._counter += n
        return r


def _make_writer():
    class _S:
        regCaps = {"PhysicalMaxVgpr": 512, "MaxVgpr": 256, "MaxSgpr": 256}
        archCaps = {"LDSBankCount": 32, "LDSBankWidth": 4}
        agprPool = _MockPool()
        vgprPool = _MockPool()

    class _W:
        pass

    w = _W()
    w.states = _S()
    w.vgprPool = _MockPool(100)
    w.sgprPool = _MockPool(50)
    w.agprPool = _MockPool()

    @contextlib.contextmanager
    def _allocTmpSgpr(num, *args, **kwargs):
        class _Res:
            idx = 90
        yield _Res()

    w.allocTmpSgpr = _allocTmpSgpr
    return w


def _kernel(swizzleA=False, swizzleB=False, miwavegroup=(4, 4), depthU=256):
    """MXF4 TN kernel dict, shaped like the shipped MT256x256 swizzled-B solution."""
    return {
        "MacroTileA": 256,
        "MacroTileB": 256,
        "_DepthUA": depthU,
        "_DepthUB": depthU,
        "DepthU": depthU,
        "MIWaveGroup": list(miwavegroup),
        "WavefrontSize": 64,
        "ProblemType": {
            "SwizzleTensorA": swizzleA,
            "SwizzleTensorB": swizzleB,
        },
    }


def _tile(tc, kernel, writer=None):
    from tensilelite.Components.Subtile.Kernel import TileInfo, AB_B4

    return TileInfo(AB_B4, tc, writer or _make_writer(), kernel)


# ---------------------------------------------------------------------------
# 1. TileInfo.isPreShuffled derivation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "swizzleA,swizzleB,expectA,expectB",
    [
        (False, False, False, False),
        (True, False, True, False),
        (False, True, False, True),
        (True, True, True, True),
    ],
    ids=["neither", "A-only", "B-only", "both"],
)
def test_r9_is_pre_shuffled_is_per_tensor(swizzleA, swizzleB, expectA, expectB):
    """Each tensor reads its own SwizzleTensor flag.

    The shipped case swizzles B alone, so a derivation that collapsed the two
    flags into one kernel-wide answer would mis-address A in exactly the
    configuration that ships.
    """
    kernel = _kernel(swizzleA=swizzleA, swizzleB=swizzleB)
    assert _tile("A", kernel).isPreShuffled is expectA
    assert _tile("B", kernel).isPreShuffled is expectB


def test_r9_is_pre_shuffled_defaults_false_when_key_absent():
    """A kernel dict without the SwizzleTensor keys is treated as unshuffled.

    TileInfo is constructed from partially-built kernel dicts in several places
    that never populate the swizzle flags; defaulting to False keeps those on the
    ordinary addressing rather than raising.
    """
    kernel = _kernel()
    kernel["ProblemType"] = {}
    assert _tile("B", kernel).isPreShuffled is False


def test_r9_mx_scale_tensors_are_never_pre_shuffled():
    """Only A and B carry a host-shuffled layout; the MX scale tensors do not.

    MXSA/MXSB derive their ``_tc`` from the same A/B test, so without the
    ``isAB`` guard MXSB would inherit SwizzleTensorB and take B's addressing.
    """
    from tensilelite.Components.Subtile.Kernel import TileInfo, MXSA_B4, MXSB_B4

    kernel = _kernel(swizzleA=True, swizzleB=True)
    kernel["_DepthUMXSA"] = 8
    kernel["_DepthUMXSB"] = 8
    for tc, geometry in (("MXSA", MXSA_B4), ("MXSB", MXSB_B4)):
        ti = TileInfo(geometry, tc, _make_writer(), kernel)
        assert ti.isPreShuffled is False, f"{tc} should never be pre-shuffled"


# ---------------------------------------------------------------------------
# 2. Global-read pointer advance
# ---------------------------------------------------------------------------

def _gr_ptr_update(tile_char, kernel):
    import tensilelite.Components.Subtile.SubtileGREmit as GR
    from tensilelite.Components.Subtile.SubtileGeometry import GRTag_1x2

    writer = _make_writer()
    ti = _tile(tile_char, kernel, writer)
    module = GR._emitGRPtrUpdate_TLU0(GRTag_1x2(), ti.gr, ti, writer, kernel)
    return ti, str(module)


def test_r9_gr_ptr_advance_is_scaled_by_rows_per_block():
    """Pre-shuffled B advances depthUBytes * mmaTileShape[0]; A advances depthUBytes.

    Pinning the arithmetic rather than the comment: one DepthU of pre-shuffled
    data spans all 16 rows of the MFMA tile, so an unscaled advance would re-read
    row 0's K window 16 times.
    """
    kernel = _kernel(swizzleB=True)

    tiB, asmB = _gr_ptr_update("B", kernel)
    expected = int(tiB.depthUBytes) * int(tiB.mmaTileShape[0])
    assert tiB.isPreShuffled is True
    assert f"advance SRD by {expected} bytes" in asmB, (
        f"pre-shuffled B should advance by {expected} bytes, got:\n{asmB}"
    )

    tiA, asmA = _gr_ptr_update("A", kernel)
    assert tiA.isPreShuffled is False
    assert f"advance SRD by {int(tiA.depthUBytes)} bytes" in asmA, (
        f"unshuffled A should advance by depthUBytes alone, got:\n{asmA}"
    )


def test_r9_gr_ptr_advance_is_unchanged_without_swizzle():
    """With no swizzle, B's advance is depthUBytes, exactly as before this work."""
    kernel = _kernel()
    ti, asm = _gr_ptr_update("B", kernel)
    assert f"advance SRD by {int(ti.depthUBytes)} bytes" in asm


# ---------------------------------------------------------------------------
# 3. Row addressing and the aligned-row padding correction
# ---------------------------------------------------------------------------

def _compute_offset(kernel, tc="B"):
    import tensilelite.Components.Subtile.SubtileGREmit as GR
    from rocisa.code import Module

    writer = _make_writer()
    ti = _tile(tc, kernel, writer)
    module = Module("t")
    GR._grComputeOffset_legacy(module, writer, ti, 10, 11, 12)
    return str(module)


def test_r9_pre_shuffled_rows_are_addressed_by_k_subtile_not_stride():
    """Pre-shuffled rows are one K-subtile apart, so StrideB1J does not apply.

    In the shuffled layout consecutive rows of an MFMA tile are packed one
    K-subtile apart, independent of the tensor's leading dimension.
    """
    shuffled = _compute_offset(_kernel(swizzleB=True))
    assert "rowId * subIterKBytes" in shuffled
    assert "rowId * stride" not in shuffled
    # The multiply against the stride SGPR is what the shift replaces.
    assert "v_mul_lo_u32" not in shuffled

    ordinary = _compute_offset(_kernel())
    assert "rowId * stride" in ordinary
    assert "rowId * subIterKBytes" not in ordinary


def test_r9_pre_shuffled_k_step_is_a_pure_row_scaling():
    """The K step is the unit-stride step times the rows of the block, at any DepthU."""
    import tensilelite.Components.Subtile.SubtileGREmit as GR

    for depthU in (256, 512, 1024):
        ti = _tile("B", _kernel(swizzleB=True, depthU=depthU))
        assert GR._preShuffledKStepBytes(ti, 128) == 128 * 16
        assert GR._preShuffledKStepBytes(ti, 384) == 384 * 16


def _k_step_operands(stepBytes, baseSoffset):
    from rocisa.code import Module
    import tensilelite.Components.Subtile.SubtileGREmit as GR

    module = Module("t")
    operands = GR._dtlKStepOperands(module, _make_writer(), "A", stepBytes, baseSoffset)
    return operands, str(module)


@pytest.mark.parametrize("withBase", [False, True], ids=["no_row_soffset", "row_soffset"])
@pytest.mark.parametrize("stepBytes", [0, 2048, 4095])
def test_r9_k_step_up_to_offset12_stays_in_the_immediate(stepBytes, withBase):
    """A step that fits offset12 is emitted exactly as before: immediate, no extra SGPR."""
    from rocisa.container import sgpr

    base = sgpr(7) if withBase else 0
    (offset12, soffset, temp), asm = _k_step_operands(stepBytes, base)
    assert offset12 == stepBytes
    assert str(soffset) == str(base)
    assert temp is None
    assert asm == ""


@pytest.mark.parametrize("stepBytes", [4096, 6144, 14336])
def test_r9_k_step_past_offset12_moves_into_soffset(stepBytes):
    """A step past offset12 leaves the immediate at 0 so m0 does not shift, and rides soffset."""
    (offset12, soffset, temp), asm = _k_step_operands(stepBytes, 0)
    assert offset12 == 0
    assert temp is not None
    assert str(soffset) == f"s{temp}"
    assert f"s_mov_b32 s{temp}, {hex(stepBytes)}" in asm
    assert "s_add_u32" not in asm


def test_r9_k_step_past_offset12_adds_the_row_soffset():
    """The subtile row's own soffset is folded into the same SGPR."""
    from rocisa.container import sgpr

    (offset12, soffset, temp), asm = _k_step_operands(6144, sgpr(7))
    assert offset12 == 0
    assert f"s_mov_b32 s{temp}, {hex(6144)}" in asm
    assert f"s_add_u32 s{temp}, s{temp}, s7" in asm
    assert asm.index("s_mov_b32") < asm.index("s_add_u32")


def test_r9_pre_shuffled_row_stride_does_not_scale_with_depth_u():
    """The pre-shuffled row step is the swizzle sub-block, not the DepthU window.

    The host packs a fixed sub-block of ``mmaTileShape[0]`` rows per K granule,
    so the distance between rows is a property of the data type alone. Scaling it
    by DepthU happens to be correct at DepthU 256 for FP4 and silently reads every
    other sub-block at DepthU 512, which produced wrong results rather than a
    fault. Both DepthUs must emit the same shift.
    """
    import re

    def _shift(depthU):
        asm = _compute_offset(_kernel(swizzleB=True, depthU=depthU))
        m = re.search(r"v_lshlrev_b32 \S+ (\S+), \S+\s+// B: rowId \* subIterKBytes", asm)
        if m is None:
            m = re.search(r"v_lshlrev_b32[^/]*?(0x[0-9a-f]+)[^/]*// B: rowId \* subIterKBytes", asm)
        assert m is not None, asm
        return m.group(1)

    assert _shift(256) == _shift(512)


def test_r9_padding_correction_folds_aligned_rows_and_narrows_for_fp4():
    """The correction masks to a 16-row boundary and halves the result for fp4.

    HBM rows are padded to the aligned block, so the global-read offsets have to
    absorb ``(stride - DepthU)`` per aligned row. fp4 is half a byte per element,
    so the correction is computed in elements and shifted down to bytes; without
    that shift every pre-shuffled offset is doubled.
    """
    import tensilelite.Components.Subtile.SubtileGREmit as GR
    from rocisa.code import Module

    kernel = _kernel(swizzleB=True)
    writer = _make_writer()
    ti = _tile("B", kernel, writer)
    ti.gr.sharedVgprGROffset = [40, 41]

    module = Module("t")
    GR._addPreShuffleCorrectionToGROffsets(module, writer, kernel, ti, 20)
    asm = str(module)

    mask = 0xFFFFFFFF & ~(int(ti.mmaTileShape[0]) - 1)
    assert hex(mask) in asm, f"expected an {hex(mask)} row-alignment mask in:\n{asm}"
    assert "stride - DepthU" in asm
    assert ti.bpe == 0.5, "this test assumes the fp4 tile pair"
    assert "FP4 elements to bytes" in asm

    # Every global-read offset the tile owns is corrected, not just the first.
    for i in (0, 1):
        assert f"pre-shuffled B GR[{i}] correction" in asm


# ---------------------------------------------------------------------------
# 4. Multi-DU tail SRD rewind
# ---------------------------------------------------------------------------

def _rewind_increments(kernel):
    """Return ``{tc: rewind bytes}`` parsed from the emitted cselect comments."""
    import re

    from tensilelite.Components.Subtile.Kernel import _emitMultiDUTailSrdRewind

    writer = _make_writer()
    tiA = _tile("A", kernel, writer)
    tiB = _tile("B", kernel, writer)
    module = _emitMultiDUTailSrdRewind(
        writer, kernel, {"A": 1, "B": 1}, tiA, tiB, None, None, "MainIter")
    found = re.findall(r"// (\w+): rewind = 0 if no main iter else (\d+)", str(module))
    return {tc: int(n) for tc, n in found}


def test_r9_multi_du_rewind_matches_the_pre_shuffled_advance():
    """The tail rewind undoes exactly one prefetch advance, pre-shuffled or not.

    PGR=1 over-advances every GR SRD by one macro-DU before the partial last
    macro tile. The rewind has to use the same row-block scaling the advance used
    or B lands 15 K-windows away from where the tail loop reads it.
    """
    shuffled = _rewind_increments(_kernel(swizzleB=True))
    ti = _tile("B", _kernel(swizzleB=True))
    expected = int(ti.depthUBytes) * int(ti.mmaTileShape[0])

    assert shuffled["B"] == expected, (
        f"pre-shuffled B should rewind {expected} bytes, got {shuffled['B']}"
    )
    assert shuffled["A"] == int(ti.depthUBytes), (
        "A is not pre-shuffled and should rewind depthUBytes alone, got "
        f"{shuffled['A']}"
    )


def test_r9_multi_du_rewind_is_unchanged_without_swizzle():
    """Without a swizzle both SRDs rewind depthUBytes, exactly as before."""
    plain = _rewind_increments(_kernel())
    ti = _tile("B", _kernel())
    assert plain["A"] == plain["B"] == int(ti.depthUBytes)


# ---------------------------------------------------------------------------
# 5. Agreement with the host pre-swizzle layout
# ---------------------------------------------------------------------------

def test_r9_layout_k_matches_the_host_padding_not_swizzle_k():
    """K rounds up to the host's layout granularity, which is below swizzleK.

    The host pads K to a whole operand before reshaping, and that padded K is the
    pre-shuffled 16-row block stride.  swizzleK covers a whole wave and is larger,
    so rounding to it puts every block after the first at the wrong offset for any
    K that lands between the two.
    """
    from tensilelite.Common.DataType import DataType
    from tensilelite.Common.Utilities import swizzleGeometry

    solution = {
        "MIInputPerThreadA": 32,
        "MatrixInstM": 16,
        "MatrixInstN": 16,
        "MatrixInstK": 128,
        "WavefrontSize": 64,
        "ProblemType": {"DataTypeA": DataType("F4")},
    }
    geom = swizzleGeometry(solution, "A")

    assert geom["layoutK"] == 64, geom
    assert geom["swizzleK"] == 128, geom
    # The two disagree, which is the whole point: K=224 pads to 256 either way,
    # but K=320 pads to 320 for the host and 384 for swizzleK.
    assert geom["layoutK"] < geom["swizzleK"]


def test_r9_layout_k_differs_for_the_classic_swizzle_types_too():
    """The two granularities also disagree for gfx942's shipped swizzle types.

    graAddresses must therefore keep aligning the classic path to swizzleK: f16
    would drop from 32 to 8 and read outside the buffer.
    """
    from tensilelite.Common.DataType import DataType
    from tensilelite.Common.Utilities import swizzleGeometry

    def geom(dtype, miInput, miK):
        return swizzleGeometry({
            "MIInputPerThreadA": miInput,
            "MatrixInstM": 16,
            "MatrixInstN": 16,
            "MatrixInstK": miK,
            "WavefrontSize": 64,
            "ProblemType": {"DataTypeA": DataType(dtype)},
        }, "A")

    assert (geom("half", 4, 16)["swizzleK"], geom("half", 4, 16)["layoutK"]) == (32, 8)
    assert (geom("float8", 8, 32)["swizzleK"], geom("float8", 8, 32)["layoutK"]) == (64, 16)


def _streamk_kernel(**kwargs):
    """``_kernel`` plus the markers ``isMxf4SubtilePath`` reads."""
    from tensilelite.Common.DataType import DataType

    kernel = _kernel(**kwargs)
    kernel["MatrixInstM"] = 16
    kernel["MatrixInstN"] = 16
    kernel["UseSubtileImpl"] = True
    kernel["ProblemType"].update({
        "TransposeA": True,
        "TransposeB": False,
        "DataTypeA": DataType("F4"),
        "DataTypeB": DataType("F4"),
        "DestDataType": DataType("bfloat16"),
    })
    return kernel


def test_r9_stream_k_start_offset_scales_by_rows_per_block():
    """A StreamK range that starts mid-tile steps by the pre-shuffled row count.

    The unroll loop advances the SRD by ``rows * DepthU``; a workgroup that starts
    partway through a tile has to use the same scale or it lands 16x too close to
    the tile start.
    """
    from tensilelite.Components.StreamK import StreamK

    kernel = _streamk_kernel(swizzleA=True)

    assert StreamK._preShuffleRows(kernel, "A") == 16
    # B is not swizzled here, and the MX scale buffers never are.
    assert StreamK._preShuffleRows(kernel, "B") == 1
    assert StreamK._preShuffleRows(kernel, "MXSA") == 1
    assert StreamK._preShuffleRows(_streamk_kernel(), "A") == 1


def test_r9_stream_k_start_offset_is_unscaled_off_the_subtile_path():
    """Classic swizzle steps one row per K window, so its start is not scaled.

    gfx942 ships f16 and f8 swizzle-A solutions that are not subtile kernels;
    scaling their StreamK start would move them off their own range.
    """
    from tensilelite.Components.StreamK import StreamK

    for off in ("UseSubtileImpl", "TransposeA", "DataTypeA"):
        kernel = _streamk_kernel(swizzleA=True)
        kernel["ProblemType"].pop(off, None)
        kernel.pop(off, None)
        assert StreamK._preShuffleRows(kernel, "A") == 1, off


def test_r9_padding_correction_halves_the_stride_not_the_product():
    """fp4 narrows the stride before multiplying, so a short K stays negative.

    A K below one DepthU window makes ``stride - DepthU`` negative.  Narrowing the
    product instead would be a logical shift of a two's-complement value, turning
    a small negative step into roughly 2**31 and addressing far out of the tensor.
    """
    import re

    import tensilelite.Components.Subtile.SubtileGREmit as GR
    from rocisa.code import Module

    kernel = _kernel(swizzleB=True)
    writer = _make_writer()
    ti = _tile("B", kernel, writer)
    ti.gr.sharedVgprGROffset = [40]

    module = Module("t")
    GR._addPreShuffleCorrectionToGROffsets(module, writer, kernel, ti, 20)
    asm = str(module)

    narrow = asm.index("FP4 elements to bytes")
    product = asm.index("row padding correction")
    assert narrow < product, f"stride must narrow before the multiply:\n{asm}"
    assert re.search(r"s_lshr_b32[^/]*// FP4 elements to bytes", asm), asm
    assert not re.search(r"v_lshrrev_b32[^/]*// FP4 elements to bytes", asm), asm


def _gateKernel(dtA="F4", dtB=None, dest="bfloat16", mx=True, tn=(True, False), subtile=True):
    """``_streamk_kernel`` with the operand types, scales, layout and output overridden."""
    from tensilelite.Common.DataType import DataType

    kernel = _streamk_kernel(swizzleB=True)
    pt = kernel["ProblemType"]
    pt["DataTypeA"] = DataType(dtA)
    pt["DataTypeB"] = DataType(dtB or dtA)
    pt["DestDataType"] = DataType(dest)
    pt["TransposeA"], pt["TransposeB"] = tn
    if mx:
        pt["MXBlockA"] = pt["MXBlockB"] = 32
    kernel["UseSubtileImpl"] = subtile
    return kernel


def _gateMissing(key, inProblemType):
    kernel = _gateKernel("F8")
    (kernel["ProblemType"] if inProblemType else kernel).pop(key)
    return kernel


def _gateOneScale():
    kernel = _gateKernel("F8")
    kernel["ProblemType"]["MXBlockB"] = 0
    return kernel


def _gateNoProblemType():
    kernel = _gateKernel("F8")
    del kernel["ProblemType"]
    return kernel


@pytest.mark.parametrize(
    "kernel,expected",
    [
        (_gateKernel("F4"), True),
        (_gateKernel("F4", mx=False), True),
        (_gateKernel("F8"), True),
        (_gateKernel("B8"), True),
        (_gateKernel("F8", "B8"), True),
        (_gateKernel("B8", "F8"), True),
        (_gateKernel("F8", mx=False), False),
        (_gateKernel("B8", "F8", mx=False), False),
        (_gateOneScale(), False),
        (_gateMissing("MXBlockA", True), False),
        (_gateKernel("F8", dest="S"), True),
        (_gateKernel("F8", dest="H"), True),
        (_gateKernel("F4", dest="S"), True),
        (_gateKernel("F4", dest="H"), True),
        (_gateKernel("F8", mx=False, dest="S"), False),
        (_gateKernel("F4", "F8"), False),
        (_gateKernel("F8", "F4"), False),
        (_gateKernel("F8N"), False),
        (_gateKernel("B8N"), False),
        (_gateKernel("F8", tn=(False, False)), False),
        (_gateKernel("F8", tn=(True, True)), False),
        (_gateKernel("F8", subtile=False), False),
        (_gateMissing("UseSubtileImpl", False), False),
        (_gateMissing("DataTypeB", True), False),
        (_gateMissing("DestDataType", True), True),
        (_gateMissing("TransposeA", True), False),
        (_gateNoProblemType(), False),
    ],
    ids=[
        "fp4", "fp4-no-scales", "e4m3", "e5m2", "e4m3-x-e5m2", "e5m2-x-e4m3",
        "fp8-no-scales", "mixed-fp8-no-scales", "fp8-one-scale", "fp8-scale-key-absent",
        "fp8-f32-out", "fp8-f16-out", "fp4-f32-out", "fp4-f16-out",
        "fp8-no-scales-f32-out", "fp4-x-fp8", "fp8-x-fp4", "fnuz-e4m3", "fnuz-e5m2",
        "NN", "TT", "no-subtile", "no-subtile-key", "no-dtB", "no-dest-still-in-scope", "no-transA",
        "no-problem-type",
    ],
)
def test_r9_swizzled_tensor_gate_truth_table(kernel, expected):
    """The gate answers "subtile pre-swizzled A or B": fp4, or MX fp8, TN, any output.

    The read is a function of element size and instruction, so MX fp8 shares it
    with fp4 and the output type does not matter. Plain fp8, fnuz fp8, mixed fp4
    and fp8 and other layouts stay on the classic path.
    """
    from tensilelite.Common.Utilities import isSubtileSwizzledTensor

    assert isSubtileSwizzledTensor(kernel) is expected


def test_r9_swizzled_tensor_gate_matches_mxf4_path_on_bf16_fp4():
    """For bf16-out fp4 the gate answers as ``isMxf4SubtilePath``, whatever is missing."""
    from tensilelite.Common.Utilities import isMxf4SubtilePath, isSubtileSwizzledTensor

    kernels = [_streamk_kernel(swizzleA=True), _streamk_kernel(swizzleB=True), _kernel()]
    for off in ("UseSubtileImpl", "TransposeA", "DataTypeA"):
        kernel = _streamk_kernel(swizzleA=True)
        kernel["ProblemType"].pop(off, None)
        kernel.pop(off, None)
        kernels.append(kernel)

    for kernel in kernels:
        assert isSubtileSwizzledTensor(kernel) == isMxf4SubtilePath(kernel)


@pytest.mark.parametrize("dest", ["S", "H"])
def test_r9_swizzled_tensor_gate_is_wider_than_mxf4_path_off_bf16(dest):
    """A non-bf16 fp4 output keeps the swizzled read but leaves the MXF4 store scope."""
    from tensilelite.Common.Utilities import isMxf4SubtilePath, isSubtileSwizzledTensor

    kernel = _gateKernel("F4", dest=dest)
    assert isSubtileSwizzledTensor(kernel)
    assert not isMxf4SubtilePath(kernel)


def test_r9_stream_k_start_offset_scales_for_mx_fp8():
    """MX fp8 shares the pre-shuffled read, so its StreamK start scales the same way."""
    from tensilelite.Common.DataType import DataType
    from tensilelite.Components.StreamK import StreamK

    def fp8Kernel(mx=True, **kwargs):
        kernel = _streamk_kernel(**kwargs)
        pt = kernel["ProblemType"]
        pt["DataTypeA"] = pt["DataTypeB"] = DataType("F8")
        if mx:
            pt["MXBlockA"] = pt["MXBlockB"] = 32
        return kernel

    kernel = fp8Kernel(swizzleA=True)
    assert StreamK._preShuffleRows(kernel, "A") == 16
    assert StreamK._preShuffleRows(kernel, "B") == 1
    assert StreamK._preShuffleRows(kernel, "MXSA") == 1

    kernel = fp8Kernel(swizzleB=True)
    assert StreamK._preShuffleRows(kernel, "B") == kernel["MatrixInstN"]
    assert StreamK._preShuffleRows(kernel, "A") == 1

    assert StreamK._preShuffleRows(fp8Kernel(), "A") == 1
    assert StreamK._preShuffleRows(fp8Kernel(mx=False, swizzleA=True), "A") == 1


_MX_FP8_SWIZZLE_B_CONFIG = """\
GlobalParameters:
  MXScaleFormat: 1
  PrintSolutionRejectionReason: True
BenchmarkProblems:
  -
    - OperationType: GEMM
      DataType: F8
      DestDataType: B
      ComputeDataType: S
      HighPrecisionAccumulate: True
      MXBlockA: 32
      MXBlockB: 32
      TransposeA: True
      TransposeB: False
      UseBeta: True
      Batched: True
      SwizzleTensorB: True
    - InitialSolutionParameters:
      BenchmarkCommonParameters:
        - KernelLanguage: ["Assembly"]
      ForkParameters:
        - MatrixInstruction:
          - [16, 16, 128, 1, 1, 2, 2, 1, 1]
        - DepthU: [%(depthU)d]
        - AssertSummationElementMultiple: [256]
        - PrefetchGlobalRead: [1]
        - PrefetchLocalRead: [1]
        - ScheduleIterAlg: [3]
        - DirectToLds: [1]
        - TransposeLDS: [1]
        - GlobalSplitU: [1]
        - GlobalSplitUAlgorithm: [SingleBuffer]
        - StreamK: [0]
        - StaggerU: [0]
        - InnerUnroll: [1]
        - UseSubtileImpl: [True]
      BenchmarkJoinParameters:
      BenchmarkFinalParameters:
        - ProblemSizes:
          - Exact: [256, 256, 1, 512]
"""


def _deriveMxFp8SwizzleB(depthU, tmp_path, monkeypatch, capsys):
    """Solutions and reject lines from deriving a gfx950 MX fp8 swizzled-B subtile solution."""
    import tensilelite.BenchmarkProblems as benchmarkProblems
    from config_harness import solutions_from_config

    monkeypatch.setattr(benchmarkProblems, "ParallelMap2",
                        lambda function, objects, *_args, **_kwargs: [function(*args) for args in objects])
    config = tmp_path / "mxfp8_swizzleb.yaml"
    config.write_text(_MX_FP8_SWIZZLE_B_CONFIG % {"depthU": depthU})
    solutions = solutions_from_config(str(config), arch="gfx950")
    rejects = [line for line in capsys.readouterr().out.splitlines() if line.startswith("reject:")]
    return solutions, rejects


@pytest.mark.parametrize("depthU", [256, 512, 1024])
def test_r9_mx_fp8_swizzle_has_no_depthu_ceiling_at_derivation(depthU, tmp_path, monkeypatch, capsys):
    """Derivation accepts a swizzled MX fp8 operand at every DepthU.

    A K step past the 12-bit MUBUF immediate rides soffset, so nothing in
    DepthU is rejected on account of the pre-shuffled read.
    """
    solutions, rejects = _deriveMxFp8SwizzleB(depthU, tmp_path, monkeypatch, capsys)
    assert not [line for line in rejects if "doesn't support DepthU" in line]
    assert len(solutions) == 1
