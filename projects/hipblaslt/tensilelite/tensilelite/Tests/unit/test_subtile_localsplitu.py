# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LocalSplitU on the gfx950 subtile path: the geometry split and the gate.

The subtile path is being taught LocalSplitU in stages. Two pieces are in
place, and the rest is fenced off:

  * ``TileInfo`` presents a *per-group* view of K. With LocalSplitU=L the tile
    grids read exactly as they would for an LSU=1 kernel at DepthU/L, because a
    wave group owns ``[g*DepthU/L, (g+1)*DepthU/L)``. The one quantity that
    stays whole-loop is the per-iteration global pointer advance, which steps
    over every group's slice at once -- that is ``loopDepthUBytes``.

  * ``SubtileLdsLayout`` gives each group its own slice of a region, so the
    footprint still spans the loop's whole DepthU and matches an LSU=1 kernel
    at the same DepthU. An LSU-blind layout would instead have multiplied LDS
    by L and priced these solutions out of the device.

  * The MX scale tiles split with the data they scale, so MX block scaling and
    LocalSplitU now derive together. The one exception is dual-period MXFP8,
    where the scale epoch spans several data iterations and so does not line
    up with a group's data slice; validation rejects that, and the arithmetic
    below shows nothing can reach it anyway.

Guarding the geometry separately from the validation rules matters: the rules
move as the stages land, and these grid assertions are what say they are
standing on a correct split.
"""

import copy

import pytest

from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))

# MT64x128, MIWT 2x2, MIWG 2x4 -- small enough that DepthU=512 still fits LDS,
# which is what lets one DepthU be shared by the LSU=1 and LSU=2 arms below.
_MI_SMALL = [16, 16, 128, 1, 1, 2, 2, 2, 4]

# MT32x32, MIWT 2x2, MIWG 1x1. One wave per group, so the workgroup's waves are
# exactly its LocalSplitU groups -- the shape LocalSplitU is for, and small
# enough that even DepthU=1024 at a 4-way split stays inside LDS.
_MI_TINY = [16, 16, 128, 1, 1, 2, 2, 1, 1]


@pytest.fixture(scope="module")
def gfx950_iim():
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Common.Capabilities import makeIsaInfoMap
    from tensilelite.Toolchain.Validators import validateToolchain

    cxx = validateToolchain("amdclang++")
    isa = gfxToIsa("gfx950")
    iim = makeIsaInfoMap([isa], cxx)
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx950")
    return iim


@pytest.fixture(scope="module")
def assembler():
    from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
    from tensilelite.Toolchain.Validators import validateToolchain, ToolchainDefaults

    cxx = validateToolchain("amdclang++")
    bundler = validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER)
    return makeAssemblyToolchain(cxx, bundler, "default").assembler


@pytest.fixture(scope="module")
def _gp_gfx950(gfx950_iim):
    """Assign process-global parameters for gfx950; restore after module."""
    from tensilelite.Common.GlobalParameters import globalParameters, assignGlobalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx950_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


def _make_params(gfx950_iim, depth_u, lsu, data_type="F4", mi=None, pgr=1):
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    isa = gfxToIsa("gfx950")
    mi = mi or _MI_SMALL
    problem_type = {
        "OperationType": "GEMM",
        "DataType": data_type,
        "DestDataType": "b",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,   # TN
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "StridedBatched": True,
        "MXBlockA": 32,
        "MXBlockB": 32,
    }
    work_group = [16, 16, lsu]
    params = {
        "ProblemType": problem_type,
        "ISA": isa,
        "MatrixInstruction": mi,
        "WorkGroup": work_group,
        "WavefrontSize": 64,
        "DepthU": depth_u,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": pgr,
        "PrefetchLocalRead": 0,
        "ScheduleIterAlg": 3,
        "StaggerU": 0,
        "GlobalSplitU": 1,
        "InnerUnroll": 1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": -1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": -1,
        "GlobalReadVectorWidthB": -1,
        "LocalReadVectorWidth": -1,
        "SourceSwap": False,
        "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "DirectToLds": 1,
        "StreamK": 0,
        "PrefetchAcrossPersistent": 0,
        "UseSubtileImpl": True,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 4,
    }
    params.update(matrixInstructionToMIParameters(
        mi, isa, params["WavefrontSize"], problem_type, work_group, gfx950_iim))
    return params


def _solution(gfx950_iim, assembler, depth_u, lsu, **kwargs):
    params = _make_params(gfx950_iim, depth_u, lsu, **kwargs)
    return Solution(params, False, True, False, assembler, gfx950_iim)


def _tile_infos(solution):
    """TileInfo for A and B built straight off a solution state."""
    from tensilelite.Components.Subtile.Kernel import selectABGeometry, TileInfo

    return {tc: TileInfo(selectABGeometry(solution, tc), tc, None, solution)
            for tc in ("A", "B")}


# ---------------------------------------------------------------------------
# MX block scaling with LocalSplitU: accepted, now that the scale tiles split
# with the data they scale.
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lsu", [2, 4])
def test_subtile_accepts_localsplitu_with_mx_scaling(
        _gp_gfx950, gfx950_iim, assembler, capsys, lsu):
    """MX + LocalSplitU derives, and buys its waves without buying LDS.

    The footprint comparison is the load-bearing assertion. Both arms cover the
    same DepthU, so they hold the same operand bytes and the split should be
    close to free; a layout that gave each group a whole region instead of a
    slice of one would still derive and still emit, and would show up only
    here, as a footprint multiplied by the group count. The two are not
    required to be equal because each group's slice is separately rounded up
    to the LDS bank stride.
    """
    # DepthU scales with LSU so the duUnit check
    # (DepthU % (numSubIterK * MatrixInstK * LocalSplitU)) is satisfied and
    # cannot be what decides either arm.
    depthU = 256 * lsu
    split = Solution(_make_params(gfx950_iim, depthU, lsu, mi=_MI_TINY),
                     False, True, True, assembler, gfx950_iim)
    assert split["Valid"], (
        "MX with LocalSplitU=%d was rejected:\n%s" % (lsu, capsys.readouterr().out))

    whole = _solution(gfx950_iim, assembler, depthU, 1, mi=_MI_TINY)
    assert whole["Valid"], "the LocalSplitU=1 control must derive"
    assert split["LdsNumBytes"] < whole["LdsNumBytes"] * lsu
    assert split["NumThreads"] == whole["NumThreads"] * lsu


def test_dual_period_mxfp8_cannot_reach_localsplitu(_gp_gfx950, gfx950_iim, assembler):
    """The one MX path that must not split is already out of reach.

    Dual-period MXFP8 decouples the scale epoch from the loop, so a group's
    scale slice would not line up with its data slice -- ``depthUIteration``
    rejects it for that. Nothing can get there, though: dual-period needs
    DepthU <= SCALE_SWIZZLE_K/2, and splitting needs DepthU >= one subtile K
    unit per group, and those do not overlap. This pins that arithmetic, so
    the reject stays understood as a guard rather than a live path.
    """
    from tensilelite.Components.StreamK import SCALE_SWIZZLE_K
    from tensilelite.SolutionStructs.Solution import subtileNumSubIterK

    sol = _solution(gfx950_iim, assembler, 512, 1, data_type="F8", mi=_MI_TINY, pgr=2)
    assert sol["Valid"] and not sol["_DualPeriodMXFP8"]

    # Largest DepthU that still gives a scale epoch spanning several data
    # iterations, against the smallest that a 2-way split can use.
    dualPeriodMax = SCALE_SWIZZLE_K // 2
    splitMin = subtileNumSubIterK(sol, True) * sol["MatrixInstK"] * 2
    assert splitMin > dualPeriodMax


def test_subtile_accepts_localsplitu_one(_gp_gfx950, gfx950_iim, assembler):
    """Control: the same geometry at LocalSplitU=1 is accepted."""
    assert _solution(gfx950_iim, assembler, 256, 1)["Valid"]


def test_multi_du_per_tensor_depth_is_too_small_to_split(
        _gp_gfx950, gfx950_iim, assembler):
    """Multi-DU drives the per-tensor K extent below what LocalSplitU can split.

    ``duUnit`` runs early, before ``MXScaleFormat`` is known, so it asks for the
    subtile K unit with a *provisional* dual-period answer. ``depthUIteration``
    later revises that answer and sets the per-tensor ``_DepthU{tc}`` the tile
    geometry is actually built from. This config slips through the gap: the
    provisional unit admits DepthU=256 at LocalSplitU=2, but ``_DepthUA`` is
    only 128, so a group would own 64 against an MFMA-K of 128. The K grid
    collapses to zero and ``TileInfo`` divides by it, raising ZeroDivisionError
    out of a validator that no caller is prepared to catch.

    Both arms call the real ``subtileNumSubIterK`` rather than transcribing the
    formula, so the test and the guard cannot drift. The guard itself sits
    behind the MX gate, which rejects first today; this pins the condition it
    exists to catch for when that gate lifts.
    """
    from tensilelite.SolutionStructs.Solution import subtileNumSubIterK

    mi = [16, 16, 128, 1, 1, 2, 4, 2, 4]  # MIWaveTile 2x4, MIWaveGroup 2x4
    sol = _solution(gfx950_iim, assembler, 256, 1, data_type="F8", mi=mi)
    assert sol["Valid"], "the LocalSplitU=1 multi-DU control must be valid"
    assert sol["_DepthUA"] < sol["DepthU"], (
        "this config is only interesting while it is multi-DU; got "
        "_DepthUA=%s against DepthU=%s" % (sol["_DepthUA"], sol["DepthU"]))
    assert not sol["_DualPeriodMXFP8"], (
        "the provisional dual-period answer has to differ from the resolved one "
        "for this config to reach the per-tensor guard at all")

    # What duUnit asked for, before depthUIteration revised dual-period: admits
    # the split.
    provisional = subtileNumSubIterK(sol, True) * sol["MatrixInstK"]
    assert sol["DepthU"] % (provisional * 2) == 0

    # What the geometry is actually built from: does not.
    resolved = subtileNumSubIterK(sol, sol["_DualPeriodMXFP8"]) * sol["MatrixInstK"]
    assert sol["_DepthUA"] % (resolved * 2) != 0


# ---------------------------------------------------------------------------
# The geometry split, asserted directly on TileInfo so it is checked even while
# the gate above keeps these solutions from reaching codegen.
# ---------------------------------------------------------------------------
def _tile_info_at(gfx950_iim, assembler, depth_u, lsu):
    """TileInfos for one derived solution, re-read at a given LocalSplitU.

    Both arms come from the *same* accepted LocalSplitU=1 solution, with only
    ``LocalSplitU`` overridden. That isolates the split: every other input to
    the geometry -- macro tile, MIWaveGroup, _DepthU*, wavefront size -- is
    identical by construction, so a difference between the arms can only be the
    split itself.

    Deriving the LSU=2 arm from its own solution is not an option while the gate
    is in place: a rejected solution stops before assigning MacroTileA.
    """
    params = _make_params(gfx950_iim, depth_u, 1)
    sol = Solution(params, False, True, False, assembler, gfx950_iim)
    assert sol["Valid"], "LocalSplitU=1 control solution must be valid"
    state = dict(sol)
    state["LocalSplitU"] = lsu
    return _tile_infos(state)


def test_tile_grids_are_a_per_group_view_of_k(_gp_gfx950, gfx950_iim, assembler):
    """LocalSplitU=L gives each group 1/L of the K tiles, and all of the free dim.

    Compared against LSU=1 at the *same* DepthU, so the only difference between
    the two arms is the split itself.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        assert two[tc].depthU * 2 == one[tc].depthU
        # K halves...
        assert two[tc].localMMATileGrid[1] * 2 == one[tc].localMMATileGrid[1]
        assert two[tc].globalMMATileGrid[1] * 2 == one[tc].globalMMATileGrid[1]
        # ...while the free dim, which LocalSplitU does not partition, does not.
        assert two[tc].localMMATileGrid[0] == one[tc].localMMATileGrid[0]
        assert two[tc].globalMMATileGrid[0] == one[tc].globalMMATileGrid[0]


def test_global_pointer_advance_stays_whole_loop(_gp_gfx950, gfx950_iim, assembler):
    """depthUBytes is the group's K extent; loopDepthUBytes is the iteration's.

    One loop iteration consumes every group's slice, so the SRD advance must not
    shrink with LocalSplitU -- if it did, iteration n+1 would re-read K that
    iteration n already consumed.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        assert one[tc].loopDepthUBytes == one[tc].depthUBytes
        assert two[tc].loopDepthUBytes == one[tc].loopDepthUBytes
        assert two[tc].depthUBytes * 2 == two[tc].loopDepthUBytes


def test_subiterk_bytes_are_unchanged_by_the_split(_gp_gfx950, gfx950_iim, assembler):
    """A K window is the same size in either arm.

    subIterKBytes divides the group's K extent by the group's window count, and
    LocalSplitU scales both, so the window itself must not move. It is the unit
    the LDS swizzle and the GR block size are built on, so a change here would
    silently relayout LDS rather than split the work.
    """
    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)

    for tc in ("A", "B"):
        # Both halve, which is what makes their ratio holding steady a real
        # claim rather than one that is true because nothing moved.
        assert two[tc].depthUBytes * 2 == one[tc].depthUBytes
        assert two[tc].localSubtileGrid[1] * 2 == one[tc].localSubtileGrid[1]
        assert two[tc].subIterKBytes == one[tc].subIterKBytes


def test_lds_footprint_does_not_grow_with_localsplitu(
        _gp_gfx950, gfx950_iim, assembler):
    """Each group gets a slice of one region, not a region of its own.

    The region spans the loop's whole DepthU either way. Sizing it off the
    per-group grids without re-multiplying by LocalSplitU would under-allocate
    and let group 1 write over group 0; multiplying a region that was already
    whole-DepthU would double LDS and price the solution out of the device.
    """
    from tensilelite.Components.Subtile.SubtileLdsLayout import (
        subtileGroupStride, subtileRegionSize,
    )

    one = _tile_info_at(gfx950_iim, assembler, 512, 1)
    two = _tile_info_at(gfx950_iim, assembler, 512, 2)
    # gfx950: 64 banks x 4 bytes.
    lds_row_bank_size = 64 * 4
    macro_tiles = {"A": 64, "B": 128}

    for tc in ("A", "B"):
        region_one = subtileRegionSize(one[tc], macro_tiles[tc], lds_row_bank_size)
        region_two = subtileRegionSize(two[tc], macro_tiles[tc], lds_row_bank_size)
        assert region_two == region_one

        stride = subtileGroupStride(two[tc], macro_tiles[tc], lds_row_bank_size)
        assert stride * 2 == region_two


# ---------------------------------------------------------------------------
# The epilogue reduction's LDS addressing.
#
# The reduction stages every group's partial tile in LDS and adds them back.
# Which bytes a wave writes, and which it reads, is the whole correctness
# argument: a wave must reduce against the *same* wave of the other groups and
# against nothing else. With more than one wave per group that needs two terms,
# the group's and the wave's-within-the-group, and dropping the second one is
# not a fault -- the kernel builds, runs, and returns wrong numbers, because
# the waves of a group silently share one slab.
#
# These assert the addressing straight off the emitted module, with a stub
# writer, so they hold without a device and without building a library.
# ---------------------------------------------------------------------------
class _StubRegPool:
    """Hands out ascending register numbers and never reuses them."""

    def __init__(self, base):
        self.next = base

    def checkOut(self, n=1, tag="", preventOverflow=False):
        got, self.next = self.next, self.next + n
        return got

    def checkOutAligned(self, n, align, tag="", preventOverflow=False):
        self.next += -self.next % align
        return self.checkOut(n)

    def checkIn(self, *args, **kwargs):
        pass


class _StubWriter:
    """The slice of KernelWriterAssembly that emitLsuTileReduction touches."""

    def __init__(self, num_acc):
        from rocisa.container import accvgpr
        from rocisa.instruction import VAccvgprReadB32, VAccvgprWriteB32

        self._accvgpr = accvgpr
        self._read, self._write = VAccvgprReadB32, VAccvgprWriteB32
        self.vgprPool = _StubRegPool(100)
        self.sgprPool = _StubRegPool(10)
        self.states = type("S", (), {
            "c": type("C", (), {"numVgprValu": num_acc})(),
            "regCaps": {"maxLDSConstOffset": 65535},
            "kernel": {"LdsNumBytes": 163840},
        })()

    def _syncThreads(self, kernel, comment=""):
        from rocisa.code import Module
        return Module("sync")

    def accVgprReadWriteFunction(self, kernel, idx, read):
        return self._read if read else self._write

    def accVgprReadWriteIndex(self, kernel, idx):
        return self._accvgpr(idx)


@pytest.fixture(scope="module")
def _rocisa_gfx950(gfx950_iim):
    """rocisa needs an ISA and a wavefront size before instructions stringify."""
    import shutil

    import rocisa
    from tensilelite.Common.Architectures import gfxToIsa
    from tensilelite.Toolchain.Validators import validateToolchain

    isa = gfxToIsa("gfx950")
    inst = rocisa.rocIsa.getInstance()
    inst.init(tuple(isa), shutil.which(validateToolchain("amdclang++")))
    inst.setKernel(tuple(isa), 64)
    return isa


_WAVE_SIZE = 64
_NUM_ACC = 16          # 16 f32 accumulators per lane
_WAVE_BYTES = _NUM_ACC * 4 * _WAVE_SIZE


# MIWaveTile[1] == 1 never divides, so this is the whole-tile reduction: the
# groups all reduce and store everything.  Tests that want the sliced one, the
# path kernels with a divisible tile actually take, pass _SLICED_MIWT.
_WHOLE_MIWT = (1, 1)
_SLICED_MIWT = (1, 4)


def _reduction_asm(lsu, miwg, num_acc=_NUM_ACC, miwt=_WHOLE_MIWT):
    from tensilelite.Components.Subtile.SubtileLsu import emitLsuTileReduction

    kernel = {
        "LocalSplitU": lsu,
        "MIWaveGroup": list(miwg),
        "MIWaveTile": list(miwt),
        "WavefrontSize": _WAVE_SIZE,
        "ProblemType": {"ComputeDataType": type("T", (), {"isSingle": lambda s: True})()},
    }
    return str(emitLsuTileReduction(_StubWriter(num_acc), kernel))


def _ds_offsets(asm, op):
    return [int(line.split("offset:")[1].split()[0])
            for line in asm.splitlines() if op in line and "offset:" in line]


def _group_stride(asm):
    """Bytes between two groups' slabs.

    The group a read targets is a runtime value, so it rides in the address
    register and the stride is the scalar the register is built from, not a
    DS immediate.
    """
    for line in asm.splitlines():
        if "s_mov_b32" in line and "bytes per group" in line:
            return int(line.split(",")[1].split()[0], 16)
    raise AssertionError("no group stride emitted in:\n" + asm)


@pytest.mark.parametrize("miwg,waves_per_group",
                         [((1, 1), 1), ((1, 2), 2), ((2, 1), 2), ((2, 2), 4)])
def test_reduction_slab_is_per_wave_not_per_group(
        _gp_gfx950, _rocisa_gfx950, miwg, waves_per_group):
    """A group's slab holds every wave in the group, so it scales with the grid.

    Sizing the slab off the group alone -- which is right only at one wave per
    group -- makes the waves of a group overwrite each other, and no other
    assertion here would notice.
    """
    asm = _reduction_asm(2, miwg)
    assert _group_stride(asm) == _WAVE_BYTES * waves_per_group


@pytest.mark.parametrize("miwt", [_WHOLE_MIWT, _SLICED_MIWT])
@pytest.mark.parametrize("miwg", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_reduction_write_address_is_keyed_by_the_whole_wave_id(
        _gp_gfx950, _rocisa_gfx950, miwg, miwt):
    """Every wave in the workgroup gets a distinct slab, numbered by wave id.

    Group g owns the contiguous wave run [g*wavesPerGroup, (g+1)*wavesPerGroup),
    so numbering slabs by the absolute wave id already lands group g's at
    g*groupBytes and the write needs no group term of its own. Shifting Serial
    by more than the wavefront size -- which is what extracting the group id
    does -- is exactly the bug this guards, so the wave-id shifts are checked
    apart from the one the read side legitimately uses for the group id.
    """
    asm = _reduction_asm(2, miwg, miwt=miwt)
    shifts = [(int(line.split(",")[1].strip(), 16), line) for line in asm.splitlines()
              if "v_lshrrev_b32" in line and "vgprSerial" in line]
    assert shifts, "the write address must be derived from Serial"
    wave_id = [s for s, line in shifts if "group id" not in line]
    assert wave_id and set(wave_id) == {_WAVE_SIZE.bit_length() - 1}

    # The group id is the part above the wave id, so its shift spans the whole
    # group. Reusing the wave-id shift here would pair the wrong groups.
    waves_per_group = miwg[0] * miwg[1]
    group_id = [s for s, line in shifts if "group id" in line]
    assert group_id == [(_WAVE_SIZE * waves_per_group).bit_length() - 1]


def test_reduction_reads_this_waves_slot_in_every_group(
        _gp_gfx950, _rocisa_gfx950):
    """Multi-wave groups need the read displaced to the wave's slot in the slab.

    At one wave per group the slot is always 0 and the term is absent, which is
    what keeps the single-wave kernels byte-identical.
    """
    one_wave = _reduction_asm(2, (1, 1))
    four_wave = _reduction_asm(2, (2, 2))

    assert "index within its group" not in one_wave
    assert "index within its group (of 4)" in four_wave
    # The mask has to select the low bits of the wave id -- the group-local
    # part -- and not the group id sitting above them.
    assert "v_and_b32" in four_wave
    masks = [line for line in four_wave.splitlines()
             if "index within its group" in line]
    assert len(masks) == 1 and "0x3" in masks[0]


def test_reduction_slabs_tile_lds_without_overlap(_gp_gfx950, _rocisa_gfx950):
    """Every (group, wave, chunk) lands on its own bytes, and they pack tight.

    Reconstructed from the emitted offsets rather than recomputed from the
    formula, so a change to either the chunking or the slab stride has to keep
    the staging area a partition.
    """
    groups, waves_per_group = 2, 4
    asm = _reduction_asm(groups, (2, 2))
    writes = _ds_offsets(asm, "ds_write")
    reads = _ds_offsets(asm, "ds_read")
    chunk_bytes = writes[1] - writes[0]

    # Chunks tile one wave's slot exactly.
    assert writes == [c * chunk_bytes for c in range(len(writes))]
    assert len(writes) * chunk_bytes == _WAVE_BYTES

    # Reads walk the same chunks. Which group they land in is carried by the
    # address register, so the immediates stay inside one slab.
    assert sorted(set(reads)) == sorted(set(writes))
    assert _group_stride(asm) == _WAVE_BYTES * waves_per_group
    assert max(reads) + chunk_bytes <= _group_stride(asm)


@pytest.mark.parametrize("groups", [2, 4])
def test_reduction_reads_only_the_other_groups(_gp_gfx950, _rocisa_gfx950, groups):
    """A wave holds its own partial already, so it must not read it back.

    The other groups are enumerated by XOR, which covers each exactly once
    because the group count is a power of two and g ^ k != g for k != 0.
    Reading all L groups instead would be correct but would round-trip this
    wave's own accumulators through LDS for nothing.
    """
    asm = _reduction_asm(groups, (1, 1))
    xors = [line for line in asm.splitlines()
            if "v_xor_b32" in line and "away from this one" in line]
    assert len(xors) == groups - 1
    assert sorted(int(line.split(",")[1].strip(), 16) for line in xors) == \
        list(range(1, groups))

    # One read per chunk per other group, and none for the wave's own.
    chunks = len(_ds_offsets(asm, "ds_write"))
    assert len(_ds_offsets(asm, "ds_read")) == chunks * (groups - 1)


def test_reduction_retires_its_loads_without_a_full_drain(_gp_gfx950, _rocisa_gfx950):
    """Loads run ahead of the adds and retire against a staged count.

    Draining to lgkmcnt(0) before every chunk's adds would serialise the
    reduction on LDS latency once per chunk; the only full drains it needs are
    the two that bracket the staging write.
    """
    asm = _reduction_asm(2, (1, 1))
    waits = [int(line.split("lgkmcnt(")[1].split(")")[0])
             for line in asm.splitlines() if "lgkmcnt(" in line]
    assert waits.count(0) <= 2, "only the barriers' drains should be full"
    assert any(w > 0 for w in waits), "the adds must retire against a staged count"


@pytest.mark.parametrize("groups", [2, 4])
def test_sliced_reduction_reads_one_slice_from_every_group(
        _gp_gfx950, _rocisa_gfx950, groups):
    """Slicing turns the read inside out: all L groups, but only 1/L of each.

    The wave cannot keep its own term in registers here the way the whole-tile
    reduction does -- which slice it owns is a runtime value and an accvgpr
    read cannot be indexed at runtime -- so its own group comes back through
    LDS too. That makes the slab an immediate and the slice the address, the
    opposite of the whole-tile path, and it is still fewer reads: L * (C/L)
    against (L-1) * C.
    """
    asm = _reduction_asm(groups, (1, 1), miwt=_SLICED_MIWT)
    writes = _ds_offsets(asm, "ds_write")
    reads = _ds_offsets(asm, "ds_read")
    chunk_bytes = writes[1] - writes[0]
    assert len(reads) == len(writes)

    # Each group's slab appears once per chunk of the slice, and the slabs are
    # a whole wave's worth apart.
    assert sorted(reads) == sorted(g * _WAVE_BYTES + c * chunk_bytes
                                   for g in range(groups)
                                   for c in range(len(writes) // groups))
    assert "bytes per slice" in asm
    assert "away from this one" not in asm, "slicing must not also XOR the groups"


@pytest.mark.parametrize("groups", [2, 4])
def test_sliced_reduction_lands_in_the_leading_accumulators(
        _gp_gfx950, _rocisa_gfx950, groups):
    """The slice has to end up where the store's leading elements read.

    notLocalSplitUGlobalWrite keeps the head of the element list for every
    group, and those elements take the head of the accumulators. Writing the
    sums back to the accumulators the slice came from would leave each group
    storing group 0's rows.
    """
    asm = _reduction_asm(groups, (1, 1), miwt=_SLICED_MIWT)
    written = [int(line.split("acc")[2].split(",")[0])
               for line in asm.splitlines() if "v_accvgpr_write_b32" in line]
    assert written == list(range(_NUM_ACC // groups))


@pytest.mark.parametrize("groups,miwt1,expected", [
    (2, 4, 2), (4, 4, 4), (2, 2, 2),
    # An indivisible tile has no slice to give each group, so those kernels
    # keep the whole-tile reduction and the redundant store rather than losing
    # LocalSplitU.
    (4, 2, 1), (4, 6, 1), (2, 1, 1),
])
def test_store_slices_only_a_tile_that_divides(groups, miwt1, expected):
    from tensilelite.Components.Subtile.SubtileLsu import lsuStoreSliceCols, lsuStoreSlices

    kernel = {"LocalSplitU": groups, "MIWaveTile": [2, miwt1],
              "MatrixInstN": 16, "MatrixInstBN": 1}
    assert lsuStoreSlices(kernel) == expected
    # The displacement is a whole number of N wave tiles, which is the step
    # AsmStoreState gives an element per wave tile (wtStep1).
    assert lsuStoreSliceCols(kernel) == (0 if expected == 1 else (miwt1 // expected) * 16)
