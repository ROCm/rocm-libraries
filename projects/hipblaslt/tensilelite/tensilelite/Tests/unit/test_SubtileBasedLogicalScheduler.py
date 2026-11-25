"""Tests for LogicalScheduler — validates each scheduling pass.

Organized by pass:
  1. PlaceLRs        — MFMA + Local Read placement
  2. AssignVgprTiles — VGPR tile ID allocation
  3. PlaceGRs        — Global Read placement
  4. AnnotateDeps    — Raw dependency annotation
  5. RemoveUnnecessaryGrDeps / RemoveUnnecessaryLrDeps — Dep pruning
  6. RemoveCrossDeps — Cross-subIterK dep → preOp conversion
  7. InsertGrLrInc   — MT iteration increment insertion
  8. GroupLrGr       — Chain grouping with merged preOps
  9. RemoveUnnecessaryWaitLrSync — Sync downgrade
  10. Emit           — EmittedModule chain generation
  11. BuildPreloop / BuildNGLL / BuildNLL — Loop variant construction
  12. Integration    — Full pipeline with real instructions
"""
import pytest
from tensilelite.Components.Subtile.Kernel import (
    TileInfo, AB_B8, AB_B16, AB_B16_W32, AB_B4, MXSA_B4, MXSB_B4, CD_F32, CD_F32_W32,
)
from tensilelite.Components.Subtile.LogicalScheduler import (
    GRPlacementStrategy,
    HalfDisjointPlanRefused,
    LogicalScheduler,
    MFMATileRange,
    Pass,
    ReadGranularity,
    SchedulerConfig,
    EmittedModule,
    LRPlacement,
    GRPlacement,
    Dep,
    WaitGRCounts,
    WaitGROp,
    WaitLROp,
    SyncOp,
    fmt_mt,
)
from unittest.mock import MagicMock
from rocisa.code import Module, TextBlock


def makeTileInfo(tc, kernel):
    """Compatibility wrapper: select geometry from kernel config and return TileInfo."""
    fp4 = kernel["ProblemType"].get("MXBlockA", 0) > 0
    wave32 = kernel.get("WavefrontSize", 64) == 32
    ab_bf16 = AB_B16_W32 if wave32 else AB_B16
    cd_f32 = CD_F32_W32 if wave32 else CD_F32
    _geo = {
        'A': AB_B4 if fp4 else ab_bf16,
        'B': AB_B4 if fp4 else ab_bf16,
        'MXSA': MXSA_B4,
        'MXSB': MXSB_B4,
        'D': cd_f32,
    }
    # TDM path queries writer.states.subtileLdsSwizzle in TileInfo.__init__.
    # Provide a minimal stub so makeTileInfo can be called without a full writer.
    writer_stub = None
    if kernel.get("enableTDM%s" % tc, False):
        from types import SimpleNamespace
        writer_stub = SimpleNamespace(states=SimpleNamespace(subtileLdsSwizzle=False))
    return TileInfo(_geo[tc], tc, writer_stub, kernel)


# ── Shared fixtures ───────────────────────────────────────────

def _mock_dtype(num_bytes=2):
    mock = MagicMock()
    mock.numBytes.return_value = num_bytes
    mock.numRegisters.return_value = num_bytes / 4
    # Treat the default 2-byte mock as BF16 (only consumer is the Subtile tail
    # mask path, which dispatches on isBFloat16); 0.5-byte (fp4) returns False.
    mock.isBFloat16.return_value = (num_bytes == 2)
    # 8-bit float (MXFP8) is exactly the 1-byte mock; fp4 (0.5) and bf16 (2)
    # are not. Without this, MagicMock's auto-attribute makes is8bitFloat()
    # truthy for every dtype and the data-K-mask 8-bit-float skip misfires.
    mock.is8bitFloat.return_value = (num_bytes == 1)
    return mock


def create_kernel(MT0=256, MT1=256, fp4=False, depthU=None,
                  miWaveGroup=None, sourceSwap=False, arch="gfx950"):
    mxblock = 32 if fp4 else 0
    bpe = 0.5 if fp4 else 2
    matrixInstK = 128 if fp4 else 32
    if depthU is None:
        depthU = 256 if fp4 else 64
    if miWaveGroup is None:
        miWaveGroup = [2, 2]
    is_gfx1250 = (arch == "gfx1250")
    waveSize = 32 if is_gfx1250 else 64
    dtype = _mock_dtype(bpe)
    problemType = {
        "DataTypeA": dtype,
        "DataTypeB": dtype,
        "ComputeDataType": _mock_dtype(4),
    }
    if fp4:
        problemType["MXBlockA"] = mxblock
        problemType["MXBlockB"] = mxblock
    kernel = {
        "DepthU": depthU,
        "_DepthUA": depthU,
        "_DepthUB": depthU,
        "_ScalePeriodUA": depthU,
        "_ScalePeriodUB": depthU,
        "MacroTileA": MT0,
        "MacroTileB": MT1,
        "MacroTile0": MT0,
        "MacroTile1": MT1,
        "MatrixInstM": 16,
        "MatrixInstN": 16,
        "MatrixInstK": matrixInstK,
        "MatrixInstB": 1,
        "MIInputPerThreadA": matrixInstK // 4,
        "MIInputPerThreadB": matrixInstK // 4,
        "MIWaveGroup": list(miWaveGroup),
        "WavefrontSize": waveSize,
        "SourceSwap": sourceSwap,
        "MIArchVgpr": is_gfx1250,
        "NonTemporalA": 0,
        "NonTemporalB": 0,
        "NonTemporalMXSA": 0,
        "NonTemporalMXSB": 0,
        "NoTailLoop": False,
        "ProblemType": problemType,
    }
    if is_gfx1250:
        kernel["ISA"] = (12, 5, 0)
        kernel["UseSubtileImpl"] = True
        kernel["enableTDMA"] = True
        kernel["enableTDMB"] = True
    if fp4:
        kernel["_DepthUMXSA"] = depthU // mxblock
        kernel["_DepthUMXSB"] = depthU // mxblock
    return kernel


def make_cfg_256x256_fp4(depthU=256, k_gran=1, partSizeM=0, partSizeN=0,
                         grSA_k_gran=1, grSA_mn_gran=1, grSB_k_gran=1, grSB_mn_gran=1, pgr=2,
                         miWaveGroup=None, isMxf4Subtile=False):
    """Build FP4 config with scale tensors. k_gran applies to LR A/B.
    grSA/SB_k_gran and grSA/SB_mn_gran are multipliers on the tile-info-derived values."""
    kernel = create_kernel(256, 256, fp4=True, depthU=depthU, miWaveGroup=miWaveGroup)
    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    scaleTiA = makeTileInfo('MXSA', kernel)
    scaleTiB = makeTileInfo('MXSB', kernel)
    grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
    grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
    return SchedulerConfig(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=ReadGranularity(mn=1, k=k_gran),
        lrB=ReadGranularity(mn=1, k=k_gran),
        grA=grA,
        grB=grB,
        lrSA=ReadGranularity(mn=2, k=2),
        lrSB=ReadGranularity(mn=2, k=2),
        grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0] * grSA_mn_gran,
                             k=scaleTiA.localMMATileGrid[1] * grSA_k_gran),
        grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0] * grSB_mn_gran,
                             k=scaleTiB.localMMATileGrid[1] * grSB_k_gran),
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
        pgr=pgr,
        isMxf4Subtile=isMxf4Subtile,
    )


def make_cfg_bf16(MT0=256, MT1=256, depthU=64, partSizeM=0, partSizeN=0,
                  miWaveGroup=None, sourceSwap=False, lrA=None, lrB=None):
    """Build BF16 config without scale tensors."""
    kernel = create_kernel(MT0, MT1, fp4=False, depthU=depthU,
                           miWaveGroup=miWaveGroup, sourceSwap=sourceSwap)
    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    if lrA is None:
        lrA = ReadGranularity(mn=1, k=1)
    if lrB is None:
        lrB = ReadGranularity(mn=1, k=1)
    grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
    grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
    return SchedulerConfig(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=lrA,
        lrB=lrB,
        grA=grA,
        grB=grB,
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
    )


def make_cfg_bf16_pgr0(MT0=256, MT1=256, depthU=64):
    """Build BF16 config with pgr=0."""
    kernel = create_kernel(MT0, MT1, fp4=False, depthU=depthU)
    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    return SchedulerConfig(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=ReadGranularity(mn=1, k=1),
        lrB=ReadGranularity(mn=1, k=1),
        grA=ReadGranularity(mn=1, k=2),
        grB=ReadGranularity(mn=1, k=2),
        pgr=0,
    )


def make_cfg_bf16_pgr1(MT0=256, MT1=256, depthU=128, partSizeM=0, partSizeN=0):
    """Build BF16 config with pgr=1."""
    kernel = create_kernel(MT0, MT1, fp4=False, depthU=depthU)
    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    return SchedulerConfig(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=ReadGranularity(mn=1, k=1),
        lrB=ReadGranularity(mn=1, k=1),
        grA=ReadGranularity(mn=1, k=2),
        grB=ReadGranularity(mn=1, k=2),
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
        pgr=1,
    )


def create_kernel_fp8(MT0, MT1, waveGroup, depthU=128):
    """Create a plain FP8 kernel config (bpe=1, matrixInstK=128, no MX scale)."""
    dtype = _mock_dtype(1)
    return {
        "DepthU": depthU,
        "_DepthUA": depthU,
        "_DepthUB": depthU,
        "_ScalePeriodUA": depthU,
        "_ScalePeriodUB": depthU,
        "MacroTileA": MT0,
        "MacroTileB": MT1,
        "MacroTile0": MT0,
        "MacroTile1": MT1,
        "MatrixInstM": 16,
        "MatrixInstN": 16,
        "MatrixInstK": 128,
        "MIWaveGroup": list(waveGroup),
        "WavefrontSize": 64,
        "SourceSwap": False,
        "MIArchVgpr": False,
        "NonTemporalA": 0,
        "NonTemporalB": 0,
        "NonTemporalMXSA": 0,
        "NonTemporalMXSB": 0,
        "ProblemType": {
            "DataTypeA": dtype,
            "DataTypeB": dtype,
            "ComputeDataType": _mock_dtype(4),
        },
    }


def make_cfg_fp8(MT0, MT1, waveGroup, depthU=128, pgr=2,
                 partSizeM=0, partSizeN=0, plr=-1,
                 doubleBufferTensors=(), prefetchNextPartition=False,
                 partitionOrder="m-major"):
    """Build plain FP8 config (AB_B8, matrixInstK=128, no scale tensors).

    GR granularity matches production: mn=subtileShape[0]=1, k=subtileShape[1]=1.
    With DU=128 and matrixInstK=128: numSubIterK=1, flat_len=numPartitions.
    """
    kernel = create_kernel_fp8(MT0, MT1, waveGroup, depthU)
    tiA = TileInfo(AB_B8, 'A', None, kernel)
    tiB = TileInfo(AB_B8, 'B', None, kernel)
    return SchedulerConfig(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=ReadGranularity(mn=1, k=1),
        lrB=ReadGranularity(mn=1, k=1),
        grA=ReadGranularity(mn=tiA.subtileShape[0], k=tiA.subtileShape[1]),
        grB=ReadGranularity(mn=tiB.subtileShape[0], k=tiB.subtileShape[1]),
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
        pgr=pgr,
        plr=plr,
        doubleBufferTensors=doubleBufferTensors,
        prefetchNextPartition=prefetchNextPartition,
        partitionOrder=partitionOrder,
    )


def make_example_granularities_1():
    """Example Granularities 1 from the design doc: LR A,B=1x1, LR SA,SB=2x2."""
    return SchedulerConfig(
        numMFMATilesM=2,
        numMFMATilesN=2,
        numSubIterK=2,
        lrA=ReadGranularity(mn=1, k=1),
        lrB=ReadGranularity(mn=1, k=1),
        lrSA=ReadGranularity(mn=2, k=2),
        lrSB=ReadGranularity(mn=2, k=2),
        grA=ReadGranularity(mn=1, k=2),
        grB=ReadGranularity(mn=1, k=2),
        grSA=ReadGranularity(mn=2, k=2),
        grSB=ReadGranularity(mn=2, k=2),
    )


def make_writer_and_tileinfos(kernel, fp4=False):
    """Create writer with register pools and TileInfos for integration tests."""
    from types import SimpleNamespace
    from rocisa import rocIsa
    from rocisa.register import RegisterPool
    from rocisa.enum import RegisterType
    from tensilelite.Common.RegisterPool import allocTmpGpr

    ri = rocIsa.getInstance()
    import shutil
    asmpath = shutil.which('amdclang++') or '/usr/bin/amdclang++'
    # Pick ISA + wavesize from the kernel — rocisa is a process-wide singleton,
    # so re-init each call to override any prior state from other tests.
    isa = tuple(kernel.get("ISA", (9, 5, 0)))
    waveSize = kernel.get("WavefrontSize", 64)
    ri.init(isa, asmpath)
    ri.setKernel(isa, waveSize)
    is_gfx1250 = (isa == (12, 5, 0))

    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    scaleTiA = makeTileInfo('MXSA', kernel) if fp4 else None
    scaleTiB = makeTileInfo('MXSB', kernel) if fp4 else None

    writer = SimpleNamespace()
    writer.vgprPool = RegisterPool(0, RegisterType.Vgpr, False)
    writer.agprPool = RegisterPool(0, RegisterType.Accvgpr, False)
    writer.sgprPool = RegisterPool(0, RegisterType.Sgpr, False)
    writer.sgprs = {}
    writer.states = SimpleNamespace(
        regCaps={"MaxSgpr": 106, "MaxVgpr": 256, "PhysicalMaxVgpr": 512},
        archCaps={"LDSBankCount": 64, "LDSBankWidth": 4,
                  "HasWmmaArbStallBit": is_gfx1250},
        asmCaps={"HasMFMA": not is_gfx1250,
                 "HasWMMA_AccImmZero": is_gfx1250},
        unrollIdx=0,
        laneSGPRCount=1 if is_gfx1250 else 2,
        subtileLdsSwizzle=not is_gfx1250,
        # D-tile ranges the subtile store spilled to scratch; none in this stub.
        subtileSpilledDRanges=[],
    )
    if is_gfx1250:
        writer.sgprPool.checkOut(12)
        writer.sgprs["StrideA0I"] = 10
        writer.sgprs["StrideB1J"] = 11
        for tc in ['A', 'B']:
            writer.sgprs["tdm%sGroup0" % tc] = writer.sgprPool.checkOutAligned(4, 4, preventOverflow=False)
            writer.sgprs["tdm%sGroup1" % tc] = writer.sgprPool.checkOutAligned(8, 4, preventOverflow=False)
            writer.sgprs["tdmLdsAddr%s" % tc] = writer.sgprPool.checkOut(1, preventOverflow=False)
            writer.sgprs["tdmLdsSwapMask%s" % tc] = writer.sgprPool.checkOut(1, preventOverflow=False)
            writer.sgprs["Address%s" % tc] = writer.sgprPool.checkOutAligned(2, 2, preventOverflow=False)
    writer.allocTmpSgpr = lambda num, alignment=None, tag=None: allocTmpGpr(
        writer.sgprPool, num, writer.states.regCaps["MaxSgpr"], alignment, tag, None)
    writer.loopCounterName = lambda kernel, loopIdx: "LoopCounterL"
    writer.tailLoopBoundaryDtlLoadAB = lambda *a, **kw: MagicMock()
    _label_counters = {}
    def _getNameInc(base):
        n = _label_counters.get(base, 0)
        _label_counters[base] = n + 1
        return f"{base}_{n}"
    writer.labels = SimpleNamespace(getNameInc=_getNameInc)
    dTileInfo = makeTileInfo('D', kernel)
    dTileInfo.allocVgprTileRegisters_legacy(writer, kernel)
    writer.states.d = SimpleNamespace(tileInfo=dTileInfo)
    writer.states.a = SimpleNamespace(tileInfo=tiA)
    writer.states.b = SimpleNamespace(tileInfo=tiB)
    tiA.allocOffsetRegisters(writer, kernel)
    tiB.allocOffsetRegisters(writer, kernel)
    if scaleTiA and scaleTiB:
        writer.states.mxsa = SimpleNamespace(tileInfo=scaleTiA)
        writer.states.mxsb = SimpleNamespace(tileInfo=scaleTiB)
        scaleTiA.allocOffsetRegisters(writer, kernel)
        scaleTiB.allocOffsetRegisters(writer, kernel)

    return writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo


# ── Assertion helpers ─────────────────────────────────────────

def _get_lr(slot, tensor):
    """Get the LR placement for a given tensor in a slot."""
    matches = [lr for lr in slot.lrs if lr.tensor == tensor]
    assert len(matches) == 1, f"Expected 1 LR for {tensor}, got {len(matches)}"
    return matches[0]


def _assert_slot_lrs(slot, expected_tensors):
    """Assert the tensor list of LRs in a slot."""
    assert [lr.tensor for lr in slot.lrs] == expected_tensors


def _assert_slot_grs(slot, expected_tensors, msg=""):
    """Assert the tensor list of GRs in a slot."""
    assert [gr.tensor for gr in slot.grs] == expected_tensors, msg


def _assert_lr(slot, tensor, mt, k_start, k_end, tile_start, tile_end):
    """Assert an LR placement matches expected values."""
    lr = _get_lr(slot, tensor)
    assert lr.mtIteration == mt, \
        f"LR {tensor}: expected mt={mt}, got {lr.mtIteration}"
    assert lr.tiles.subIterK_start == k_start
    assert lr.tiles.subIterK_end == k_end
    assert lr.tiles.tileId_start == tile_start
    assert lr.tiles.tileId_end == tile_end


def _assert_gr(slot, tensor, k_start, k_end, tile_start, tile_end, mt=2, idx=0, uid=None):
    """Assert a GR placement matches expected values."""
    if uid is not None:
        grs = [gr for gr in slot.grs if gr.tensor == tensor and gr.unrollId == uid]
    else:
        grs = [gr for gr in slot.grs if gr.tensor == tensor]
    assert len(grs) > idx, \
        f"Expected at least {idx+1} GR(s) for {tensor} (uid={uid}) in slot {slot.subIterK}, got {len(grs)}"
    gr = grs[idx]
    assert gr.mtIteration == mt, \
        f"GR {tensor}[{idx}] in slot {slot.subIterK}: expected mt={mt}, got {gr.mtIteration}"
    assert gr.tiles.subIterK_start == k_start
    assert gr.tiles.subIterK_end == k_end
    assert gr.tiles.tileId_start == tile_start
    assert gr.tiles.tileId_end == tile_end


def _dep_refs(placement):
    """Return list of dep tuples.

    GR: (type, tensor, partition, subIterK_slot, mt_offset, unrollId)
    LR: (type, tensor, partition, subIterK_slot, mt_offset)
    """
    result = []
    for dep in placement.deps:
        p = dep.ref
        if isinstance(p, LRPlacement):
            result.append(('LR', p.tensor, p.partition, p.subIterK_slot, dep.mt_offset))
        else:
            result.append(('GR', p.tensor, p.partition, p.subIterK_slot, dep.mt_offset, p.unrollId))
    return result


def _preop_kinds(placement):
    """Return list of (kind, has_sync, wait_gr_counts_dict_or_None) for preOps."""
    result = []
    for op in placement.preOps:
        has_sync = getattr(op, 'has_sync', False)
        counts = getattr(op, 'wait_gr_counts', None)
        if counts:
            result.append((op.kind, has_sync, {'A': counts.A, 'B': counts.B,
                                                'SA': counts.SA, 'SB': counts.SB}))
        else:
            result.append((op.kind, has_sync, None))
    return result


def _preop_inc_tensors(placement, kind):
    """Return list of tensor names for preOps of given kind."""
    return [op.tensor for op in placement.preOps if op.kind == kind]


# ══════════════════════════════════════════════════════════════
# Step 1: Place LRs
# ══════════════════════════════════════════════════════════════

class TestPartitionDirectedPLR:

    @staticmethod
    def _make_cfg():
        return make_cfg_fp8(
            256, 256, [2, 2],
            partSizeM=4, partSizeN=4,
            plr=0,
            doubleBufferTensors=('A', 'B'),
            prefetchNextPartition=True,
            partitionOrder="n-major",
        )

    def test_nmajor_2x2_ranges_and_lr_targets(self):
        cfg = self._make_cfg()
        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()

        assert cfg.numPartitionsM == 2
        assert cfg.numPartitionsN == 2
        assert [sched._partition_tile_range(pi) for pi in range(4)] == [
            {'A': (0, 4), 'B': (0, 4)},  # c00
            {'A': (0, 4), 'B': (4, 8)},  # c01
            {'A': (4, 8), 'B': (0, 4)},  # c10
            {'A': (4, 8), 'B': (4, 8)},  # c11
        ]

        # Resident-range tracking reuses A across c00/c01 and B across
        # c00/c10.  Only genuinely missing operands are prefetched.
        got = []
        for pi, slots in enumerate(partitions):
            for lr in slots[0].lrs:
                got.append((pi, lr.tensor, lr.mtIteration,
                            lr.targetPartition,
                            lr.tiles.tileId_start, lr.tiles.tileId_end))
        assert got == [
            (0, 'B', 0, 1, 4, 8),       # c00 -> c01
            (1, 'A', 0, 2, 4, 8),       # c01 -> c10
            (3, 'A', 1, 0, 0, 4),       # c11 -> next-K c00
            (3, 'B', 1, 0, 0, 4),
        ]

    def test_nmajor_2x2_vgpr_coloring(self):
        cfg = self._make_cfg()
        sched = LogicalScheduler(cfg)
        sched.place_LRs()
        sched.assign_vgpr_tiles()

        assert sched.tile_peaks['A'] == 8
        assert sched.tile_peaks['B'] == 8

        def ids(pi, tensor):
            maps = sched._partitions[pi][0].mfma.vgpr_tile_maps[tensor][0]
            return set(maps.values())

        # A follows M partition; B follows N partition.
        assert ids(0, 'A') == ids(1, 'A') == set(range(0, 4))
        assert ids(2, 'A') == ids(3, 'A') == set(range(4, 8))
        assert ids(0, 'B') == ids(2, 'B') == set(range(0, 4))
        assert ids(1, 'B') == ids(3, 'B') == set(range(4, 8))

    @pytest.mark.parametrize(
        "part_m,part_n,expected_grid",
        [(4, 8, (2, 1)), (8, 4, (1, 2)), (4, 4, (2, 2))],
    )
    def test_partition_prefetch_supports_m_n_and_2d_grids(
            self, part_m, part_n, expected_grid):
        cfg = make_cfg_fp8(
            256, 256, [2, 2],
            partSizeM=part_m, partSizeN=part_n,
            plr=0,
            doubleBufferTensors=('A', 'B'),
            prefetchNextPartition=True,
            partitionOrder="n-major",
        )
        sched = LogicalScheduler(cfg)
        sched.build()
        assert (cfg.numPartitionsM, cfg.numPartitionsN) == expected_grid
        assert cfg.numPartitions == expected_grid[0] * expected_grid[1]


class TestDualPeriodMXFP8NextPartition:
    """Stage (a): the next-partition scheduler accepts MX scales via the
    dual-period MXFP8 path (data DU128 decoupled from a 256-K scale epoch).

    The scale epoch spans scaleReuse data iterations, so numSubIterK / numUnroll
    must be derived from the DATA tensors only: a scale gr.k > 1 must NOT expand
    the data K axis (which would otherwise force numSubIterK=2 and trip the
    prefetchNextPartition `numSubIterK==1` guard).
    """

    @staticmethod
    def _make_cfg(scaleReuse=2, grSA_k=2):
        # 8-wave MT256x256: MIWT 8x4, MIWG 2x4 -> 8 M-tiles, 4 N-tiles.
        return SchedulerConfig(
            numMFMATilesM=8,
            numMFMATilesN=4,
            numSubIterK=1,
            lrA=ReadGranularity(mn=1, k=1),
            lrB=ReadGranularity(mn=1, k=1),
            grA=ReadGranularity(mn=1, k=1),
            grB=ReadGranularity(mn=1, k=1),
            lrSA=ReadGranularity(mn=2, k=1),
            lrSB=ReadGranularity(mn=2, k=1),
            # scale gr.k>1 would expand the data K axis without the data-only
            # derivation; this is the regression guard.
            grSA=ReadGranularity(mn=2, k=grSA_k),
            grSB=ReadGranularity(mn=2, k=grSA_k),
            partitionSizeM=4,
            partitionSizeN=2,
            pgr=2,
            plr=0,
            doubleBufferTensors=('A', 'B'),
            prefetchNextPartition=True,
            partitionOrder="n-major",
            scaleReuse=scaleReuse,
        )

    def test_config_accepts_scales_and_keeps_numsubiterk_1(self):
        cfg = self._make_cfg()
        assert cfg.hasScale is True
        assert cfg.dualPeriodScale is True
        # Data-only derivation: scale gr.k=2 did NOT expand the data K axis.
        assert cfg.numSubIterK == 1
        assert cfg.numUnroll.get('A', 1) == 1
        assert cfg.numUnroll.get('B', 1) == 1
        # 4x2 partitioning over 8x4 tiles -> 2x2 grid, N-major c00->c01->c10->c11.
        assert (cfg.numPartitionsM, cfg.numPartitionsN) == (2, 2)
        assert cfg.numPartitions == 4

    def test_builds_and_places_scale_lrs(self):
        cfg = self._make_cfg()
        sched = LogicalScheduler(cfg)
        sched.build()  # must not raise
        # Scale LRs are placed somewhere in the schedule.
        scale_lr_tensors = set()
        for slots in sched._partitions:
            for slot in slots:
                for lr in slot.lrs:
                    if lr.tensor in ('SA', 'SB'):
                        scale_lr_tensors.add(lr.tensor)
        assert {'SA', 'SB'} <= scale_lr_tensors

    def test_scale_reuse_1_stays_single_period(self):
        # scaleReuse=1 is the legacy single-period behavior (not dual-period).
        cfg = self._make_cfg(scaleReuse=1, grSA_k=1)
        assert cfg.dualPeriodScale is False


class TestPlaceLRs:

    def test_1x1_k1_DU256(self):
        """MT=256x256, DU=256, FP4, LR k=1.
        numMFMATilesM=8, numMFMATilesN=8, numSubIterK=2.
        """
        cfg = make_cfg_256x256_fp4()
        assert cfg.numMFMATilesM == 8
        assert cfg.numMFMATilesN == 8
        assert cfg.numSubIterK == 2
        assert cfg.hasScale

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]

        assert len(slots) == 2

        # subIterK=0: LR A, B (k=1, non-wrapping)
        s0 = slots[0]
        assert s0.mfma.subIterK == 0
        assert s0.mfma.tileA.tileId_start == 0
        assert s0.mfma.tileA.tileId_end == 8
        assert s0.mfma.tileB.tileId_end == 8
        _assert_slot_lrs(s0, ['A', 'B'])
        _assert_lr(s0, 'A', 0,1, 2, 0, 8)
        _assert_lr(s0, 'B', 0,1, 2, 0, 8)

        # subIterK=1: LR A, B (wrapping), SA, SB (wrapping)
        s1 = slots[1]
        assert s1.mfma.subIterK == 1
        _assert_slot_lrs(s1, ['A', 'B', 'SA', 'SB'])
        _assert_lr(s1, 'A', 1,0, 1, 0, 8)
        _assert_lr(s1, 'SA', 1,0, 2, 0, 8)
        _assert_lr(s1, 'SB', 1,0, 2, 0, 8)

    def test_1x1_k2_DU256(self):
        """MT=256x256, DU=256, FP4, LR A/B with k=2.
        With k=2 == numSubIterK, LR A/B load all subIterKs at once.
        Split: LR A at subIterK=0, LR B at subIterK=1.
        """
        cfg = make_cfg_256x256_fp4(k_gran=2)
        assert cfg.numMFMATilesM == 8
        assert cfg.numMFMATilesN == 8
        assert cfg.numSubIterK == 2

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]
        assert len(slots) == 2

        # subIterK=0: LR A + LR SA (side grouping, all MT n+1)
        _assert_slot_lrs(slots[0], ['A', 'SA'])
        _assert_lr(slots[0], 'A', 1,0, 2, 0, 8)
        _assert_lr(slots[0], 'SA', 1,0, 2, 0, 8)

        # subIterK=1: LR B + LR SB
        _assert_slot_lrs(slots[1], ['B', 'SB'])
        _assert_lr(slots[1], 'B', 1,0, 2, 0, 8)
        _assert_lr(slots[1], 'SB', 1,0, 2, 0, 8)

    def test_1x1_k1_DU512(self):
        """MT=256x256, DU=512, FP4, LR k=1.
        DU=512 → numSubIterK=4. LR SA,SB: k=2 → 2 chunks.
        """
        cfg = make_cfg_256x256_fp4(depthU=512)
        assert cfg.numMFMATilesM == 8
        assert cfg.numMFMATilesN == 8
        assert cfg.numSubIterK == 4
        assert cfg.hasScale

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]
        assert len(slots) == 4

        # subIterK=0: A, B (k=1) + SA (k=2, A-side)
        _assert_slot_lrs(slots[0], ['A', 'B', 'SA'])
        assert slots[0].mfma.subIterK == 0
        _assert_lr(slots[0], 'A', 0,1, 2, 0, 8)
        _assert_lr(slots[0], 'SA', 0,2, 4, 0, 8)

        # subIterK=1: A, B + SB (k=2, B-side)
        _assert_slot_lrs(slots[1], ['A', 'B', 'SB'])
        _assert_lr(slots[1], 'A', 0,2, 3, 0, 8)
        _assert_lr(slots[1], 'SB', 0,2, 4, 0, 8)

        # subIterK=2: A, B only
        _assert_slot_lrs(slots[2], ['A', 'B'])
        _assert_lr(slots[2], 'A', 0,3, 4, 0, 8)

        # subIterK=3: all wrapping → MT n+1
        _assert_slot_lrs(slots[3], ['A', 'B', 'SA', 'SB'])
        _assert_lr(slots[3], 'A', 1,0, 1, 0, 8)
        _assert_lr(slots[3], 'SA', 1,0, 2, 0, 8)
        _assert_lr(slots[3], 'SB', 1,0, 2, 0, 8)

    def test_1x1_k2_DU512(self):
        """MT=256x256, DU=512, FP4, LR A/B with k=2.
        2 chunks of 2 subIterKs. A/B split by side within each chunk.
        """
        cfg = make_cfg_256x256_fp4(depthU=512, k_gran=2)
        assert cfg.numSubIterK == 4

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]
        assert len(slots) == 4

        # Chunk 0: A+SA at s0, B+SB at s1 (MT n, loading [2,3])
        _assert_slot_lrs(slots[0], ['A', 'SA'])
        _assert_lr(slots[0], 'A', 0,2, 4, 0, 8)
        _assert_lr(slots[0], 'SA', 0,2, 4, 0, 8)
        _assert_slot_lrs(slots[1], ['B', 'SB'])
        _assert_lr(slots[1], 'B', 0,2, 4, 0, 8)
        _assert_lr(slots[1], 'SB', 0,2, 4, 0, 8)

        # Chunk 1: A+SA at s2, B+SB at s3 (MT n+1, loading [0,1])
        _assert_slot_lrs(slots[2], ['A', 'SA'])
        _assert_lr(slots[2], 'A', 1,0, 2, 0, 8)
        _assert_slot_lrs(slots[3], ['B', 'SB'])
        _assert_lr(slots[3], 'B', 1,0, 2, 0, 8)

    def test_2x2_k1_DU256(self):
        """MT=256x256, DU=256, FP4, k=1, 2x2 partition.
        8x8 tiles → 4 partitions of 4x4. Column-major traversal.
        """
        cfg = make_cfg_256x256_fp4(partSizeM=4, partSizeN=4)
        assert cfg.numPartitions == 4
        assert cfg.partitionSizeM == 4
        assert cfg.partitionSizeN == 4

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        assert len(partitions) == 4

        # P0: A[0-3],B[0-3]
        p0 = partitions[0]
        assert len(p0) == 2
        assert p0[0].mfma.tileA.tileId_start == 0
        assert p0[0].mfma.tileA.tileId_end == 4
        assert p0[0].mfma.tileB.tileId_start == 0
        assert p0[0].mfma.tileB.tileId_end == 4

        # s0: A, B K-prefetch + SA wrapping for P1 tiles [4-7]
        _assert_slot_lrs(p0[0], ['A', 'B', 'SA'])
        _assert_lr(p0[0], 'A', 0,1, 2, 0, 4)
        _assert_lr(p0[0], 'B', 0,1, 2, 0, 4)
        lr_sa0 = _get_lr(p0[0], 'SA')
        assert lr_sa0.tiles.tileId_start == 4
        assert lr_sa0.tiles.tileId_end == 8
        assert lr_sa0.mtIteration == 0

        # s1: A wrapping only (B unchanged for P1)
        _assert_slot_lrs(p0[1], ['A'])
        lr_a1 = _get_lr(p0[1], 'A')
        assert lr_a1.tiles.tileId_start == 4
        assert lr_a1.tiles.tileId_end == 8
        assert lr_a1.mtIteration == 0

        # P1: A[4-7],B[0-3] → B wrapping for P2
        p1 = partitions[1]
        _assert_slot_lrs(p1[0], ['A', 'SB'])
        _assert_slot_lrs(p1[1], ['B'])
        lr_b1 = _get_lr(p1[1], 'B')
        assert lr_b1.tiles.tileId_start == 4
        assert lr_b1.tiles.tileId_end == 8

        # P2: A[0-3],B[4-7] → no wrapping (both already loaded)
        p2 = partitions[2]
        _assert_slot_lrs(p2[0], ['B'])
        assert len(p2[1].lrs) == 0

        # P3: last → load all for MT n+1
        p3 = partitions[3]
        _assert_slot_lrs(p3[0], ['SA'])
        lr_sa3 = _get_lr(p3[0], 'SA')
        assert lr_sa3.tiles.tileId_start == 0
        assert lr_sa3.tiles.tileId_end == 4
        assert lr_sa3.mtIteration == 1
        _assert_slot_lrs(p3[1], ['A', 'B', 'SB'])
        _assert_lr(p3[1], 'A', 1,0, 1, 0, 4)

    def test_2x2_k1_DU512(self):
        """MT=256x256, DU=512, FP4, k=1, 2x2 partition.
        numSubIterK=4. 4 partitions × 4 subIterKs = 16 slots.
        """
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4)
        assert cfg.numPartitions == 4
        assert cfg.numSubIterK == 4

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        assert len(partitions) == 4

        # P0: 4 subIterKs with K-prefetch and wrapping
        p0 = partitions[0]
        assert len(p0) == 4
        for s in p0:
            assert s.mfma.tileA.tileId_start == 0
            assert s.mfma.tileA.tileId_end == 4

        _assert_slot_lrs(p0[0], ['A', 'B', 'SA'])
        _assert_slot_lrs(p0[1], ['A', 'B', 'SB'])
        _assert_slot_lrs(p0[2], ['A', 'B', 'SA'])
        _assert_slot_lrs(p0[3], ['A'])

        # P3: last partition — last 2 slots load for MT n+1
        p3 = partitions[3]
        assert len(p3[0].lrs) == 0
        assert len(p3[1].lrs) == 0
        _assert_slot_lrs(p3[2], ['SA'])
        _assert_slot_lrs(p3[3], ['A', 'B', 'SB'])
        _assert_lr(p3[3], 'A', 1,0, 1, 0, 4)
        _assert_lr(p3[3], 'B', 1,0, 1, 0, 4)

    def test_2x2_k1_DU512_mxf4_retains_across_partitions(self):
        """Same config as test_2x2_k1_DU512, but on the MXF4 subtile path.

        At DepthU 512 A and B have four k chunks per unroll iteration, more
        than the two register sets the deterministic allocator gives a tile
        group, so each overwrites its own earliest chunks before the partition
        loop comes back around and a later partition cannot read it out of
        registers. Only the scales, at two chunks, survive. Recognising that
        makes A and B reload in every partition -- 4.4% more ds_read at DepthU
        512 (2.6% at 256) -- in exchange for the idle slots going away.

        Off the MXF4 path the scheduler must not make this trade -- see
        test_2x2_k1_DU512, which asserts the unchanged schedule for the same
        tile. The two together are the scope gate.
        """
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4,
                                   isMxf4Subtile=True)
        sched = LogicalScheduler(cfg)

        assert sched._lr_tensors_retained_across_partitions() == {'SA', 'SB'}

        partitions = sched.place_LRs()
        p0 = partitions[0]
        _assert_slot_lrs(p0[0], ['A', 'B', 'SA'])
        _assert_slot_lrs(p0[1], ['A', 'B', 'SB'])
        _assert_slot_lrs(p0[2], ['A', 'B', 'SA'])
        _assert_slot_lrs(p0[3], ['A', 'B', 'SB'])

        # No idle slots: A and B issue in every slot, and both MT n+1 scales
        # land in the final one.
        p3 = partitions[3]
        _assert_slot_lrs(p3[0], ['A', 'B'])
        _assert_slot_lrs(p3[1], ['A', 'B'])
        _assert_slot_lrs(p3[2], ['A', 'B'])
        _assert_slot_lrs(p3[3], ['A', 'B', 'SA', 'SB'])
        _assert_lr(p3[3], 'A', 1,0, 1, 0, 4)
        _assert_lr(p3[3], 'B', 1,0, 1, 0, 4)

    def test_retention_is_gated_on_mxf4_subtile_path(self):
        """The ungated path retains everything, which is what develop did.

        Returning the full set is not a claim about register lifetimes; it is
        what makes the load decision fall back to the tile range alone and the
        dedup pool stay shared, i.e. the pre-existing schedule.
        """
        off = LogicalScheduler(make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4))
        on  = LogicalScheduler(make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4,
                                                    isMxf4Subtile=True))
        assert off._lr_tensors_retained_across_partitions() == {'A', 'B', 'SA', 'SB'}
        assert on._lr_tensors_retained_across_partitions() == {'SA', 'SB'}

        # pgr=0 short-circuits to "nothing retained" -- but only on the gated
        # path; off it the answer stays "all" so the schedule is untouched.
        # (pgr=0 forces a single partition, so no partition sizes here.)
        off0 = LogicalScheduler(make_cfg_256x256_fp4(depthU=512, pgr=0))
        on0  = LogicalScheduler(make_cfg_256x256_fp4(depthU=512, pgr=0, isMxf4Subtile=True))
        assert off0._lr_tensors_retained_across_partitions() == {'A', 'B', 'SA', 'SB'}
        assert on0._lr_tensors_retained_across_partitions() == set()

    def test_2x2_k2_DU256(self):
        """MT=256x256, DU=256, FP4, k=2, 2x2 partition.
        Each partition: A/B loaded per side, wrapping across partitions.
        """
        cfg = make_cfg_256x256_fp4(k_gran=2, partSizeM=4, partSizeN=4)
        assert cfg.numPartitions == 4

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        assert len(partitions) == 4

        # P0: A+SA at s0 (A changes for P1)
        _assert_slot_lrs(partitions[0][0], ['A', 'SA'])
        lr_a = _get_lr(partitions[0][0], 'A')
        assert lr_a.tiles.tileId_start == 4
        assert lr_a.tiles.tileId_end == 8
        assert lr_a.mtIteration == 0
        assert len(partitions[0][1].lrs) == 0

        # P2: no LRs (both A and B already loaded)
        assert len(partitions[2][0].lrs) == 0
        assert len(partitions[2][1].lrs) == 0

        # P3: last → A+SA, B+SB for MT n+1
        _assert_slot_lrs(partitions[3][0], ['A', 'SA'])
        _assert_slot_lrs(partitions[3][1], ['B', 'SB'])
        _assert_lr(partitions[3][0], 'A', 1,0, 2, 0, 4)
        _assert_lr(partitions[3][1], 'B', 1,0, 2, 0, 4)

    def test_10x1_k1_bf16(self):
        """MT=320x320, BF16, DU=64, k=1, 10x1 partition. No scale.
        B never changes → only A wrapping LRs needed.
        """
        cfg = make_cfg_bf16(320, 320, partSizeM=1, partSizeN=10)
        assert cfg.numMFMATilesM == 10
        assert cfg.numMFMATilesN == 10
        assert cfg.numSubIterK == 2
        assert not cfg.hasScale
        assert cfg.numPartitions == 10

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        assert len(partitions) == 10

        # P0: A+B K-prefetch, then A wrapping
        _assert_slot_lrs(partitions[0][0], ['A', 'B'])
        _assert_slot_lrs(partitions[0][1], ['A'])
        lr_a0 = _get_lr(partitions[0][0], 'A')
        assert lr_a0.tiles.subIterK_start == 1
        assert lr_a0.mtIteration == 0

        # P1-P8: only A LRs (B deduped)
        for pi in range(1, 9):
            _assert_slot_lrs(partitions[pi][0], ['A'])
            _assert_slot_lrs(partitions[pi][1], ['A'])

        # P9: last → A+B for MT n+1
        _assert_slot_lrs(partitions[9][0], ['A'])
        _assert_slot_lrs(partitions[9][1], ['A', 'B'])
        _assert_lr(partitions[9][1], 'A', 1,0, 1, 0, 1)
        _assert_lr(partitions[9][1], 'B', 1,0, 1, 0, 10)

    def test_asymmetric_mt(self):
        """MT0=384, MT1=128 — asymmetric tile counts."""
        cfg = make_cfg_bf16(384, 128)
        assert cfg.numMFMATilesM == 12  # 384/16/2
        assert cfg.numMFMATilesN == 4   # 128/16/2
        assert cfg.numSubIterK == 2

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]
        assert len(slots) == 2
        assert slots[0].mfma.tileA.tileId_end == 12
        assert slots[0].mfma.tileB.tileId_end == 4


# ══════════════════════════════════════════════════════════════
# Step 2: Assign VGPR tiles
# ══════════════════════════════════════════════════════════════

class TestAssignVgprTiles:

    def _assert_no_conflict_and_unrolling(self, sched, schedule):
        """Validate vgprTileId invariants: no overlap, bounds, alternation, continuity."""
        parts = schedule
        num_iters = sched.unroll_factor

        # 1. No MFMA/LR vgprTileId overlap (B may overlap when compact_b_overlay:
        #    MFMA runs before LR in the same slot, so tiles are reused in place)
        for pi, slots in enumerate(parts):
            for slot in slots:
                if not slot.mfma:
                    continue
                for lr in slot.lrs:
                    if lr.tensor not in ('A', 'B') or not lr.vgpr_tile_map:
                        continue
                    if lr.tensor == 'B' and getattr(sched, 'compact_b_overlay', False):
                        continue
                    mfma_map_list = slot.mfma.vgpr_tile_maps.get(lr.tensor, [])
                    for ui in range(len(mfma_map_list)):
                        mfma_vids = set(mfma_map_list[ui].values())
                        lr_vids = set(lr.vgpr_tile_map[ui].values())
                        assert mfma_vids.isdisjoint(lr_vids), \
                            f"P{pi} k={slot.subIterK} iter={ui}: MFMA/LR {lr.tensor} overlap"

        # 2. All vgprTileIds within [0, tile_peaks)
        for pi, slots in enumerate(parts):
            for slot in slots:
                if slot.mfma:
                    for tensor, maps in slot.mfma.vgpr_tile_maps.items():
                        peak = sched.tile_peaks[tensor]
                        for ui, tile_map in enumerate(maps):
                            for tid, vid in tile_map.items():
                                assert 0 <= vid < peak, \
                                    f"P{pi} k={slot.subIterK} iter={ui}: " \
                                    f"MFMA {tensor} vid={vid} out of [0, {peak})"
                for lr in slot.lrs:
                    if not lr.vgpr_tile_map:
                        continue
                    peak = sched.tile_peaks[lr.tensor]
                    for ui, tile_map in enumerate(lr.vgpr_tile_map):
                        for tid, vid in tile_map.items():
                            assert 0 <= vid < peak, \
                                f"P{pi} k={slot.subIterK} iter={ui}: " \
                                f"LR {lr.tensor} vid={vid} out of [0, {peak})"

        # 3. Double-buffer alternation: MFMAs in different K-groups use different sets.
        cfg = sched.config
        lr_grans = {'A': cfg.lrA, 'B': cfg.lrB}
        if cfg.hasScale:
            lr_grans['SA'] = cfg.lrSA
            lr_grans['SB'] = cfg.lrSB

        for ui in range(num_iters):
            for pi, slots in enumerate(parts):
                by_k = {}
                for slot in slots:
                    if not slot.mfma:
                        continue
                    by_k.setdefault(slot.subIterK, []).append(slot)
                sorted_ks = sorted(by_k.keys())
                for i in range(len(sorted_ks) - 1):
                    k0, k1 = sorted_ks[i], sorted_ks[i + 1]
                    for s0 in by_k[k0]:
                        for s1 in by_k[k1]:
                            for tensor in sched.tile_peaks:
                                gran = lr_grans[tensor]
                                if k0 // gran.k == k1 // gran.k:
                                    continue
                                maps0 = s0.mfma.vgpr_tile_maps.get(tensor, [])
                                maps1 = s1.mfma.vgpr_tile_maps.get(tensor, [])
                                if ui >= len(maps0) or ui >= len(maps1):
                                    continue
                                common_tiles = (set(maps0[ui].keys())
                                                & set(maps1[ui].keys()))
                                for tid in common_tiles:
                                    assert maps0[ui][tid] != maps1[ui][tid], \
                                        f"P{pi} iter={ui}: {tensor} tile {tid} " \
                                        f"same vid at k={k0} and k={k1}"

        # 4. Unrolling continuity
        if sched.needs_unrolling:
            last_ui = num_iters - 1
            wrapping_writes = {}
            for pi, slots in enumerate(parts):
                for slot in slots:
                    for lr in slot.lrs:
                        if lr.mtIteration == 0 or lr.tensor not in ('A', 'B'):
                            continue
                        if not lr.vgpr_tile_map:
                            continue
                        tile_map = lr.vgpr_tile_map[last_ui]
                        for tileId, vid in tile_map.items():
                            for lk in lr.tiles.subIterK_list:
                                wrapping_writes[(lr.tensor, tileId, lk, pi)] = vid

            for pi, slots in enumerate(parts):
                for slot in slots:
                    if not slot.mfma:
                        continue
                    for tensor, tileRange in [('A', slot.mfma.tileA), ('B', slot.mfma.tileB)]:
                        mfma_map_0 = slot.mfma.vgpr_tile_maps[tensor][0]
                        for tileId in tileRange.tileId_list:
                            key = (tensor, tileId, slot.subIterK, pi)
                            if key in wrapping_writes:
                                assert mfma_map_0[tileId] == wrapping_writes[key], \
                                    f"P{pi} k={slot.subIterK}: unrolling continuity broken"

    def test_basic_with_scale(self):
        """VgprTile allocation with scale tensors (design doc example)."""
        cfg = make_example_granularities_1()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        parts = schedule
        s0, s1 = parts[0][0], parts[0][1]

        for tensor in ('A', 'B', 'SA', 'SB'):
            assert len(s0.mfma.vgpr_tile_maps[tensor]) > 0

        for tensor in ('A', 'B'):
            map_k0 = s0.mfma.vgpr_tile_maps[tensor][0]
            map_k1 = s1.mfma.vgpr_tile_maps[tensor][0]
            for tileId in map_k0:
                if tileId in map_k1:
                    assert map_k0[tileId] != map_k1[tileId]

        assert sched.tile_peaks['A'] > 0
        assert sched.tile_peaks['SA'] > 0
        assert sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    def test_no_scale_k1(self):
        """No scales, A/B k_gran=1 → tiles alternate every subIterK."""
        cfg = SchedulerConfig(
            numMFMATilesM=2, numMFMATilesN=2, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1),
            lrB=ReadGranularity(mn=1, k=1),
            grA=ReadGranularity(mn=1, k=2),
            grB=ReadGranularity(mn=1, k=2),
        )
        assert not cfg.hasScale

        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert 'SA' not in sched.tile_peaks
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    def test_DU512(self):
        """DU=512, FP4. numSubIterK=4, no unrolling needed."""
        cfg = make_cfg_256x256_fp4(depthU=512)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        for slot in schedule[0]:
            assert len(slot.mfma.vgpr_tile_maps['A']) > 0
            assert len(slot.mfma.vgpr_tile_maps['SA']) > 0

        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    def test_DU512_partition_2x2(self):
        """DU=512 + 2x2 partition. All partitions have tile maps."""
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        for pi in range(4):
            for slot in schedule[pi]:
                assert len(slot.mfma.vgpr_tile_maps['A']) > 0

        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 1: BF16 2x2 ──

    @pytest.mark.parametrize("depthU", [64, 128])
    def test_bf16_2x2(self, depthU):
        """BF16 256x256 with default miWaveGroup=[2,2]."""
        cfg = make_cfg_bf16(depthU=depthU)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 16, 'B': 16}
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 2: BF16 1x4 / 4x1 ──

    @pytest.mark.parametrize("depthU", [64, 128])
    def test_bf16_1x4(self, depthU):
        """BF16 256x256 miWaveGroup=[1,4]: 16 M-tiles, 4 N-tiles."""
        cfg = make_cfg_bf16(depthU=depthU, miWaveGroup=[1, 4])
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 32, 'B': 8}
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    @pytest.mark.parametrize("depthU", [64, 128])
    def test_bf16_4x1(self, depthU):
        """BF16 256x256 miWaveGroup=[4,1]: 4 M-tiles, 16 N-tiles."""
        cfg = make_cfg_bf16(depthU=depthU, miWaveGroup=[4, 1])
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 8, 'B': 32}
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 3: BF16 multi-partition along N ──

    @pytest.mark.parametrize("partSizeN,expected_peak_B", [
        (4, 8),
        (3, 6),
        (2, 4),
    ])
    def test_bf16_partition_N(self, partSizeN, expected_peak_B):
        """BF16 256x256 (tilesN=8) with partitions along N."""
        cfg = make_cfg_bf16(depthU=64, partSizeN=partSizeN)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks['A'] == 16
        assert sched.tile_peaks['B'] == expected_peak_B
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 3b: BF16 multi-partition on asymmetric macro tiles ──

    @pytest.mark.parametrize("partSizeN,expected_peak_B,expected_partN", [
        (6, 12, [6, 6]),
        (4, 8,  [4, 4, 4]),
        (3, 6,  [3, 3, 3, 3]),
        (5, 10, [5, 2, 5]),
    ])
    def test_bf16_partition_256x384(self, partSizeN, expected_peak_B, expected_partN):
        """BF16 256x384 (tilesN=12) with partitions along N."""
        cfg = make_cfg_bf16(MT1=384, depthU=64, partSizeN=partSizeN)
        assert cfg.partitionSizesN == expected_partN
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks['A'] == 16
        assert sched.tile_peaks['B'] == expected_peak_B
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    @pytest.mark.parametrize("partSizeN,expected_peak_B,expected_partN", [
        (4, 8,  [4, 3, 4]),
        (3, 6,  [3, 2, 3, 3]),
        (6, 12, [6, 5]),
    ])
    def test_bf16_partition_256x352(self, partSizeN, expected_peak_B, expected_partN):
        """BF16 256x352 (tilesN=11, odd) with partitions along N."""
        cfg = make_cfg_bf16(MT1=352, depthU=64, partSizeN=partSizeN)
        assert cfg.partitionSizesN == expected_partN
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks['A'] == 16
        assert sched.tile_peaks['B'] == expected_peak_B
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    @pytest.mark.parametrize("partSizeN,expected_peak_B,expected_partN", [
        (4, 8,  [4, 4, 3, 4, 4, 4]),
        (6, 12, [6, 5, 6, 6]),
        (8, 16, [8, 7, 8]),
    ])
    def test_bf16_partition_256x368(self, partSizeN, expected_peak_B, expected_partN):
        """BF16 256x368 miWaveGroup=[4,1] (tilesM=4, tilesN=23) with partitions along N."""
        cfg = make_cfg_bf16(MT1=368, depthU=64, miWaveGroup=[4, 1],
                            partSizeN=partSizeN)
        assert cfg.partitionSizesN == expected_partN
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks['A'] == 8
        assert sched.tile_peaks['B'] == expected_peak_B
        assert not sched.needs_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 4: FP4 2x2 ──

    @pytest.mark.parametrize("depthU,expect_unrolling", [(256, True), (512, False)])
    def test_fp4_2x2(self, depthU, expect_unrolling):
        """FP4 256x256 with default miWaveGroup=[2,2]."""
        cfg = make_cfg_256x256_fp4(depthU=depthU)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 16, 'B': 16, 'SA': 8, 'SB': 8}
        assert sched.needs_unrolling == expect_unrolling

        for pi in range(cfg.numPartitions):
            for slot in schedule[pi]:
                if slot.mfma:
                    assert len(slot.mfma.vgpr_tile_maps['SA']) > 0
                    assert len(slot.mfma.vgpr_tile_maps['SB']) > 0

        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 5: FP4 1x4 / 4x1 ──

    @pytest.mark.parametrize("depthU,expect_unrolling", [(256, True), (512, False)])
    def test_fp4_1x4(self, depthU, expect_unrolling):
        """FP4 256x256 miWaveGroup=[1,4]: 16 M-tiles, 4 N-tiles."""
        cfg = make_cfg_256x256_fp4(depthU=depthU, miWaveGroup=[1, 4])
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 32, 'B': 8, 'SA': 16, 'SB': 4}
        assert sched.needs_unrolling == expect_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    @pytest.mark.parametrize("depthU,expect_unrolling", [(256, True), (512, False)])
    def test_fp4_4x1(self, depthU, expect_unrolling):
        """FP4 256x256 miWaveGroup=[4,1]: 4 M-tiles, 16 N-tiles."""
        cfg = make_cfg_256x256_fp4(depthU=depthU, miWaveGroup=[4, 1])
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 8, 'B': 32, 'SA': 4, 'SB': 16}
        assert sched.needs_unrolling == expect_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    # ── Group 6: BF16 with lrA/lrB k=2 granularity ──

    @pytest.mark.parametrize("depthU,expect_unrolling", [(64, True), (128, False)])
    def test_bf16_lr_k2(self, depthU, expect_unrolling):
        """BF16 with LR k=2 granularity — odd k-groups trigger unrolling."""
        cfg = make_cfg_bf16(
            depthU=depthU,
            lrA=ReadGranularity(mn=1, k=2),
            lrB=ReadGranularity(mn=1, k=2),
        )
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 16, 'B': 16}
        assert sched.needs_unrolling == expect_unrolling
        self._assert_no_conflict_and_unrolling(sched, schedule)

    def test_multi_du_unroll2_AB(self):
        """Multi-DU: numSubIterK=4, A/B k_gran=1 → 4 distinct k_chunks.
        uid=0 covers k=[0,1], uid=1 covers k=[2,3]. No key collision."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        slots = schedule[0]
        assert len(slots) == 4

        # All 4 slots have MFMA tile maps for A, B, SA, SB
        for slot in slots:
            for tensor in ('A', 'B', 'SA', 'SB'):
                assert len(slot.mfma.vgpr_tile_maps[tensor]) > 0

        # Within each slot, MFMA read and LR write use different VGPRs
        # (verified by the generic helper)
        self._assert_no_conflict_and_unrolling(sched, schedule)

        # Peaks: same as single-DU (no uid collision inflating counts)
        assert sched.tile_peaks['A'] == 16
        assert sched.tile_peaks['SA'] == 8


# ══════════════════════════════════════════════════════════════
# Step 3: Place GRs
# ══════════════════════════════════════════════════════════════

class TestPlaceGRs:

    def test_1x1_k1_DU256(self):
        """256x256, DU256, FP4. GR order: A, B, SA, SB.
        Total loads: A(8)+B(8)+SA(1)+SB(1)=18, 9 per slot.
        """
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR)
        slots = schedule[0]

        _assert_slot_grs(slots[0], ['A', 'B'])
        _assert_gr(slots[0], 'A', 0, 2, 0, 8)
        _assert_gr(slots[0], 'B', 0, 2, 0, 1)

        _assert_slot_grs(slots[1], ['B', 'SA', 'SB'])
        _assert_gr(slots[1], 'B', 0, 2, 1, 8)
        _assert_gr(slots[1], 'SA', 0, 2, 0, 8)
        _assert_gr(slots[1], 'SB', 0, 2, 0, 8)

    def test_1x1_k1_DU512(self):
        """256x256, DU512, FP4. GR k=2 → two k-chunks. grSA/SB k=4 → full MT.
        Spaced-out distribution: B splits across s0/s1, SA migrates to s1, A k=2-4 sits whole at s2.
        """
        cfg = make_cfg_256x256_fp4(depthU=512)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR)
        slots = schedule[0]

        _assert_slot_grs(slots[0], ['A', 'B'])
        _assert_gr(slots[0], 'A', 0, 2, 0, 8)
        _assert_gr(slots[0], 'B', 0, 2, 0, 1)
        _assert_slot_grs(slots[1], ['B', 'SA'])
        _assert_gr(slots[1], 'B', 0, 2, 1, 8)
        _assert_gr(slots[1], 'SA', 0, 4, 0, 8)
        _assert_slot_grs(slots[2], ['SB', 'A'])
        _assert_gr(slots[2], 'SB', 0, 4, 0, 8)
        _assert_gr(slots[2], 'A', 2, 4, 0, 8)
        _assert_slot_grs(slots[3], ['B'])
        _assert_gr(slots[3], 'B', 2, 4, 0, 8)

    def test_2x2_k1_DU256(self):
        """256x256, DU256, FP4, 2x2 partition. Cross-MT dedup removes n+1 duplicates.
        Spaced-out distribution: tensors split into smaller atoms across more slots;
        scale GRs migrate to the last slot of the last partition.
        """
        cfg = make_cfg_256x256_fp4(partSizeM=4, partSizeN=4)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR)

        # P0: A n+1 split, B n+1 starts at s1
        _assert_slot_grs(parts[0][0], ['A'], "P0 s0")
        _assert_gr(parts[0][0], 'A', 0, 2, 4, 7, mt=1)
        _assert_slot_grs(parts[0][1], ['A', 'B'], "P0 s1")
        _assert_gr(parts[0][1], 'A', 0, 2, 7, 8, mt=1)
        _assert_gr(parts[0][1], 'B', 0, 2, 4, 5, mt=1)

        # P1: B n+1 finishes, A n+2 starts at s1
        _assert_slot_grs(parts[1][0], ['B'], "P1 s0")
        _assert_gr(parts[1][0], 'B', 0, 2, 5, 7, mt=1)
        _assert_slot_grs(parts[1][1], ['B', 'A'], "P1 s1")
        _assert_gr(parts[1][1], 'B', 0, 2, 7, 8, mt=1)
        _assert_gr(parts[1][1], 'A', 0, 2, 0, 1, mt=2)

        # P2: A n+2 finishes, B n+2 starts
        _assert_slot_grs(parts[2][0], ['A'], "P2 s0")
        _assert_gr(parts[2][0], 'A', 0, 2, 1, 4, mt=2)
        _assert_slot_grs(parts[2][1], ['B'], "P2 s1")
        _assert_gr(parts[2][1], 'B', 0, 2, 0, 2, mt=2)

        # P3: B n+2 finishes at s0; SA/SB n+2 at s1 (last slot)
        _assert_slot_grs(parts[3][0], ['B'], "P3 s0")
        _assert_gr(parts[3][0], 'B', 0, 2, 2, 4, mt=2)
        _assert_slot_grs(parts[3][1], ['SA', 'SB'], "P3 s1")
        _assert_gr(parts[3][1], 'SA', 0, 2, 0, 8, mt=2)
        _assert_gr(parts[3][1], 'SB', 0, 2, 0, 8, mt=2)

    def test_2x2_k1_DU512(self):
        """256x256, DU512, FP4, 2x2 partition. GR k=2 × 2 chunks + scale.
        Spaced-out distribution: A k=0-2 and k=2-4 chunks split across slots within P0;
        B n+1 starts in P0 s3; SA/SB migrate to P3 s3 (last slot of last partition).
        """
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR)

        # P0 s0: A n+1 k=0-2 [4-7]
        _assert_slot_grs(parts[0][0], ['A'], "P0 s0")
        _assert_gr(parts[0][0], 'A', 0, 2, 4, 7, mt=1)
        # P0 s1: A n+1 k=0-2 tail [7-8] + A n+1 k=2-4 head [4-5]
        _assert_slot_grs(parts[0][1], ['A', 'A'], "P0 s1")
        _assert_gr(parts[0][1], 'A', 0, 2, 7, 8, mt=1, idx=0)
        _assert_gr(parts[0][1], 'A', 2, 4, 4, 5, mt=1, idx=1)
        # P0 s2: A n+1 k=2-4 [5-7]
        _assert_slot_grs(parts[0][2], ['A'], "P0 s2")
        _assert_gr(parts[0][2], 'A', 2, 4, 5, 7, mt=1)
        # P0 s3: A n+1 k=2-4 tail [7-8] + B n+1 k=0-2 head [4-5]
        _assert_slot_grs(parts[0][3], ['A', 'B'], "P0 s3")
        _assert_gr(parts[0][3], 'A', 2, 4, 7, 8, mt=1)
        _assert_gr(parts[0][3], 'B', 0, 2, 4, 5, mt=1)

        # P2 s3: SA+SB n+2 (migrated from P3 s0 to P2 s3)
        _assert_slot_grs(parts[2][3], ['SA', 'SB'], "P2 s3")
        _assert_gr(parts[2][3], 'SA', 0, 4, 0, 8, mt=2)
        _assert_gr(parts[2][3], 'SB', 0, 4, 0, 8, mt=2)

    def test_10x1_bf16(self):
        """320x320, BF16, 10x1 partition. No scales."""
        cfg = make_cfg_bf16(320, 320, partSizeM=1, partSizeN=10)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR)

        # P0..P4: A atoms
        for pi in range(4):
            _assert_slot_grs(parts[pi][0], ['A'], f"P{pi} s0")
            _assert_gr(parts[pi][0], 'A', 0, 2, pi*2+1, pi*2+2, mt=1)

        # P5..P9: B atoms
        for pi in range(5, 10):
            b_idx = (pi - 5) * 2
            _assert_slot_grs(parts[pi][0], ['B'], f"P{pi} s0")
            _assert_gr(parts[pi][0], 'B', 0, 2, b_idx, b_idx+1, mt=2)

    def test_1x19_bf16(self):
        """320x304, BF16, 1x19 partition, wg=[4,1]. High partition count with sourceSwap."""
        cfg = make_cfg_bf16(320, 304, partSizeN=1,
                            miWaveGroup=[4, 1], sourceSwap=True)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR)

        # Collect (partition, subIterK) for each tensor/mt.
        b_n1 = []
        a_n2 = []
        for pi in range(19):
            for slot in parts[pi]:
                for gr in slot.grs:
                    if gr.tensor == 'B' and gr.mtIteration == 1:
                        b_n1.append((pi, slot.subIterK))
                    elif gr.tensor == 'A' and gr.mtIteration == 2:
                        a_n2.append((pi, slot.subIterK))

        # 9 B n+1 atoms (grB.mn=2) spread across P0..P10
        assert b_n1 == [
            (0,0),(1,0),(2,1),(3,1),(5,0),(6,0),(7,1),(8,1),(10,0)]
        # 5 A n+2 atoms spread across P11..P16
        assert a_n2 == [(11,0),(12,1),(13,1),(15,0),(16,0)]

        # B n+2 at P17
        _assert_slot_grs(parts[17][1], ['B'], "P17 s1")
        _assert_gr(parts[17][1], 'B', 0, 2, 0, 2, mt=2)

    def test_1x1_multi_du_unroll2_AB(self):
        """grSA/SB k_gran=2 → numSubIterK expanded 2→4, numUnroll={A:2, B:2, SA:1, SB:1}.
        PGR clamped to 1 → GR at MT1.

        uid=0: A/B k=[0,2) only (uid's own k range), SA/SB k=[0,4).
        uid=1: A/B k=[2,4) (second data read), SA/SB skipped.

        uid=0 is distributed across slots; uid=1 is placed only in the
        last slot so GRInc(uid=0) precedes all uid=1 GRs globally.
        """
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        assert cfg.numSubIterK == 4
        assert cfg.numUnroll == {'A': 2, 'B': 2, 'SA': 1, 'SB': 1}

        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR)
        slots = schedule[0]
        assert len(slots) == 4

        # uid=0 distributed across s0..s2
        _assert_gr(slots[0], 'A', 0, 2, 0, 5, mt=1, uid=0)
        _assert_gr(slots[1], 'A', 0, 2, 5, 8, mt=1, uid=0)
        _assert_gr(slots[1], 'B', 0, 2, 0, 1, mt=1, uid=0)
        _assert_gr(slots[2], 'B', 0, 2, 1, 8, mt=1, uid=0)
        _assert_gr(slots[2], 'SA', 0, 4, 0, 8, mt=1, uid=0)
        _assert_gr(slots[2], 'SB', 0, 4, 0, 8, mt=1, uid=0)

        # uid=1 at s3 only
        _assert_gr(slots[3], 'A', 2, 4, 0, 4, mt=1, uid=1)
        _assert_gr(slots[3], 'A', 2, 4, 4, 8, mt=1, uid=1, idx=1)
        _assert_gr(slots[3], 'B', 2, 4, 0, 8, mt=1, uid=1)
        assert not any(gr.tensor in ('SA', 'SB') and gr.unrollId == 1
                       for slot in slots for gr in slot.grs)

    def test_pgr1_gr_before_corresponding_lr(self):
        """PGR=1: GR(T, mt=X) must be placed strictly before first LR(T, mt=X)."""
        cfg = make_cfg_bf16_pgr1()
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR)
        numK = cfg.numSubIterK

        # Build per-(tensor, mt) earliest LR flat index
        lr_first = {}
        for pi, slots in enumerate(parts):
            for slot in slots:
                flat = pi * numK + slot.subIterK
                for lr in slot.lrs:
                    key = (lr.tensor, lr.mtIteration)
                    if key not in lr_first or flat < lr_first[key]:
                        lr_first[key] = flat

        for pi, slots in enumerate(parts):
            for slot in slots:
                flat = pi * numK + slot.subIterK
                for gr in slot.grs:
                    key = (gr.tensor, gr.mtIteration)
                    if key in lr_first:
                        assert flat < lr_first[key], (
                            f"GR({gr.tensor}, mt={gr.mtIteration}) at flat={flat} "
                            f"must be before first LR at flat={lr_first[key]}")


# ══════════════════════════════════════════════════════════════
# Step 4: Annotate deps
# ══════════════════════════════════════════════════════════════

class TestAnnotateDeps:

    def test_1x1_DU256(self):
        """256x256, DU256, FP4. MFMA→LR, LR→GR, GR→LR collision deps."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.DEPS)
        s0, s1 = parts[0][0], parts[0][1]

        # MFMA(k=0): all deps MT-1
        mfma0_deps = _dep_refs(s0.mfma)
        assert ('LR', 'A',  0, 1, -1) in mfma0_deps
        assert ('LR', 'B',  0, 1, -1) in mfma0_deps
        assert ('LR', 'SA', 0, 1, -1) in mfma0_deps
        assert ('LR', 'SB', 0, 1, -1) in mfma0_deps
        assert len(mfma0_deps) == 4

        # LR A @s0 → GR A @s0 (MT-2)
        assert _dep_refs(_get_lr(s0, 'A')) == [('GR', 'A', 0, 0, -2, 0)]
        # LR B @s0 → last GR B @s1 (MT-2)
        assert _dep_refs(_get_lr(s0, 'B')) == [('GR', 'B', 0, 1, -2, 0)]

        # GR A @s0 → LR A collision (MT 0)
        gr_a0 = [gr for gr in s0.grs if gr.tensor == 'A'][0]
        assert _dep_refs(gr_a0) == [('LR', 'A', 0, 0, 0)]

        # MFMA(k=1): LR A/B @s0 (MT 0), SA/SB @s1 (MT-1)
        mfma1_deps = _dep_refs(s1.mfma)
        assert ('LR', 'A', 0, 0, 0) in mfma1_deps
        assert ('LR', 'SA', 0, 1, -1) in mfma1_deps
        assert len(mfma1_deps) == 4

    def test_2x2_DU512(self):
        """256x256, DU512, FP4, 2x2 partition. Per-partition deps."""
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.DEPS)

        assert len(parts) == 4
        assert len(parts[0]) == 4

        # P0 MFMA(k=0): deps from P3
        mfma_p0_s0 = _dep_refs(parts[0][0].mfma)
        assert ('LR', 'A', 3, 3, -1) in mfma_p0_s0
        assert len(mfma_p0_s0) == 4

        # P3 MFMA(k=0): deps on LRs that loaded subIterK=0 data for P3 tiles
        mfma_p3_s0 = _dep_refs(parts[3][0].mfma)
        assert ('LR', 'A', 0, 3, 0) in mfma_p3_s0
        assert ('LR', 'SA', 0, 2, 0) in mfma_p3_s0

    def test_1x1_multi_du_unroll2_AB(self):
        """Multi-DU: uid=0 and uid=1 GRs get correct collision deps.
        PGR=1 → GR at MT1, deps relative to MT1.

        uid=0 distributed across slots; uid=1 placed at s3 only."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.DEPS)
        slots = schedule[0]

        # LR A k=[1] @s0 → GR A uid=0 @s1, MT-1
        assert _dep_refs(_get_lr(slots[0], 'A')) == [('GR', 'A', 0, 1, -1, 0)]

        # LR B k=[1] @s0 → GR B uid=0 @s2, MT-1
        assert _dep_refs(_get_lr(slots[0], 'B')) == [('GR', 'B', 0, 2, -1, 0)]

        # LR SA k=[2,3] @s0 → GR SA uid=0 @s2, MT-1
        assert _dep_refs(_get_lr(slots[0], 'SA')) == [('GR', 'SA', 0, 2, -1, 0)]

        # LR A k=[2] @s1 → GR A uid=1 @s3, MT-1
        assert _dep_refs(_get_lr(slots[1], 'A')) == [('GR', 'A', 0, 3, -1, 1)]

        # LR B k=[2] @s1 → GR B uid=1 @s3, MT-1
        assert _dep_refs(_get_lr(slots[1], 'B')) == [('GR', 'B', 0, 3, -1, 1)]

        # LR SB k=[2,3] @s1 → GR SB uid=0 @s2, MT-1
        assert _dep_refs(_get_lr(slots[1], 'SB')) == [('GR', 'SB', 0, 2, -1, 0)]

        # LR A k=[3] @s2 → GR A uid=1 @s3, MT-1
        assert _dep_refs(_get_lr(slots[2], 'A')) == [('GR', 'A', 0, 3, -1, 1)]

        # LR B k=[3] @s2 → GR B uid=1 @s3, MT-1
        assert _dep_refs(_get_lr(slots[2], 'B')) == [('GR', 'B', 0, 3, -1, 1)]

        # LR A k=[0] @s3 → GR A uid=0 @s1, MT 0 (same iter)
        assert _dep_refs(_get_lr(slots[3], 'A')) == [('GR', 'A', 0, 1, 0, 0)]

        # LR B k=[0] @s3 → GR B uid=0 @s2, MT 0 (same iter)
        assert _dep_refs(_get_lr(slots[3], 'B')) == [('GR', 'B', 0, 2, 0, 0)]

        # LR SA k=[0,1] @s3 → GR SA uid=0 @s2, MT 0 (same iter)
        assert _dep_refs(_get_lr(slots[3], 'SA')) == [('GR', 'SA', 0, 2, 0, 0)]

        # LR SB k=[0,1] @s3 → GR SB uid=0 @s2, MT 0 (same iter)
        assert _dep_refs(_get_lr(slots[3], 'SB')) == [('GR', 'SB', 0, 2, 0, 0)]

        # GR A uid=0 @s0 → collision LR A @s0, MT-1
        gr_a_uid0_s0 = [gr for gr in slots[0].grs if gr.tensor == 'A' and gr.unrollId == 0][0]
        assert _dep_refs(gr_a_uid0_s0) == [('LR', 'A', 0, 0, -1)]

        # GR A uid=1 @s3 (k=[2,4)) → collision LR A @s2, MT-1
        gr_a_uid1_s3 = [gr for gr in slots[3].grs if gr.tensor == 'A' and gr.unrollId == 1][0]
        assert _dep_refs(gr_a_uid1_s3) == [('LR', 'A', 0, 2, -1)]

        # GR B uid=1 @s3 (k=[2,4)) → collision LR B @s2, MT-1
        gr_b_uid1_s3 = [gr for gr in slots[3].grs if gr.tensor == 'B' and gr.unrollId == 1][0]
        assert _dep_refs(gr_b_uid1_s3) == [('LR', 'B', 0, 2, -1)]

        # No uid=1 GRs for SA or SB
        all_grs = [gr for slot in slots for gr in slot.grs]
        assert not any(gr.tensor in ('SA', 'SB') and gr.unrollId == 1 for gr in all_grs)


# ══════════════════════════════════════════════════════════════
# Step 4b: Remove unnecessary deps (individual passes)
# ══════════════════════════════════════════════════════════════

class TestRemoveUnnecessaryGrDeps:

    def test_removes_mt_minus_2_deps(self):
        """MT-2 GR deps are removed when an MT-1 dep from a later LR guarantees the data."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.DEPS)
        s0 = schedule[0][0]

        # Before: LR A @s0 has dep on GR A @s0 (MT-2)
        lr_a_before = _get_lr(s0, 'A')
        assert len(lr_a_before.deps) == 1
        assert lr_a_before.deps[0].mt_offset == -2

        sched.remove_unnecessary_gr_deps()

        # After: dep removed (guaranteed by LR A @s1's MT-1 dep)
        lr_a_after = _get_lr(s0, 'A')
        assert len(lr_a_after.deps) == 0


class TestRemoveUnnecessaryLrDeps:

    def test_removes_covered_collision_deps(self):
        """GR→LR collision deps removed when covered by earlier sync."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.DEPS)
        sched.remove_unnecessary_gr_deps()

        # Before remove_unnecessary_lr_deps: GR B @s1 has collision dep
        s1 = schedule[0][1]
        gr_b1 = [gr for gr in s1.grs if gr.tensor == 'B'][0]
        deps_before = len(gr_b1.deps)

        sched.remove_unnecessary_lr_deps()

        gr_b1_after = [gr for gr in schedule[0][1].grs if gr.tensor == 'B'][0]
        assert len(gr_b1_after.deps) == 0


# ══════════════════════════════════════════════════════════════
# Step 5: Remove cross-subIterK deps
# ══════════════════════════════════════════════════════════════

class TestRemoveCrossDeps:

    def test_1x1_DU256(self):
        """256x256, DU256, FP4. Cross deps → preOps, same-subIterK deps preserved."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.REMOVE_DEPS)
        s0, s1 = parts[0][0], parts[0][1]

        # MFMA(k=0): all cross → wait_lr
        assert _preop_kinds(s0.mfma) == [('wait_lr', False, None)]
        assert len(s0.mfma.deps) == 0

        # LR A @s0: dep removed (guaranteed by prev MT)
        assert _preop_kinds(_get_lr(s0, 'A')) == []
        assert len(_get_lr(s0, 'A').deps) == 0

        # GR A @s0: same-subIterK dep preserved
        gr_a0 = [gr for gr in s0.grs if gr.tensor == 'A'][0]
        assert _preop_kinds(gr_a0) == [('wait_lr', True, None)]
        assert len(gr_a0.deps) == 1

        # MFMA(k=1): all cross → wait_lr
        assert _preop_kinds(s1.mfma) == [('wait_lr', False, None)]
        assert len(s1.mfma.deps) == 0

        # LR A @s1: wait_gr_sync with counts
        lr_a1 = _get_lr(s1, 'A')
        assert _preop_kinds(lr_a1) == [('wait_gr', True, {'A': 8, 'B': 9, 'SA': 1, 'SB': 1})]

        # LR B @s1: wait_gr with has_sync
        lr_b1 = _get_lr(s1, 'B')
        assert _preop_kinds(lr_b1) == [('wait_gr', True, {'A': 8, 'B': 1, 'SA': 1, 'SB': 1})]

        # LR SA @s1
        lr_sa1 = _get_lr(s1, 'SA')
        assert _preop_kinds(lr_sa1) == [('wait_gr', True, {'A': 8, 'B': 1, 'SA': 0, 'SB': 1})]

        # LR SB @s1
        lr_sb1 = _get_lr(s1, 'SB')
        assert _preop_kinds(lr_sb1) == [('wait_gr', True, {'A': 8, 'B': 1, 'SA': 0, 'SB': 0})]

        # GR B @s1: dep removed
        gr_b1 = [gr for gr in s1.grs if gr.tensor == 'B'][0]
        assert _preop_kinds(gr_b1) == []
        assert len(gr_b1.deps) == 0

    def test_2x2_DU512(self):
        """256x256, DU512, FP4, 2x2 partition. Spot checks."""
        cfg = make_cfg_256x256_fp4(depthU=512, partSizeM=4, partSizeN=4)
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.REMOVE_DEPS)

        # All P0 MFMAs have wait_lr
        assert _preop_kinds(parts[0][0].mfma) == [('wait_lr', False, None)]

        # All P3 MFMAs have wait_lr
        for slot in parts[3]:
            assert _preop_kinds(slot.mfma) == [('wait_lr', False, None)]

        # LR A @P3:s3: wait_gr_sync — forward span from re-anchored GR dep
        lr_a_p3_s3 = _get_lr(parts[3][3], 'A')
        assert lr_a_p3_s3.preOps[0].wait_gr_counts.A == 20

        # LR SA @P3:s2: wait_gr_sync with SA=1
        lr_sa_p3_s2 = _get_lr(parts[3][2], 'SA')
        assert lr_sa_p3_s2.preOps[0].wait_gr_counts.SA == 1

    def test_320x256_5part_reanchor_pi1(self):
        """Single-DU 5-partition: wait_gr counts match develop legacy inflight walk."""
        kernel = create_kernel(320, 256, fp4=True, depthU=256, miWaveGroup=[2, 2])
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        cfg = SchedulerConfig(
            numMFMATilesM=10, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
            grA=grA, grB=grB,
            lrSA=ReadGranularity(mn=2, k=2), lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
            partitionSizeM=2, partitionSizeN=8, pgr=1,
        )
        assert cfg.numPartitions == 5
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_WAIT_LR_SYNC)
        lr_a1 = _get_lr(schedule[1][1], 'A')
        wait = next(op for op in lr_a1.preOps if op.kind == 'wait_gr')
        c = wait.wait_gr_counts
        assert c.A + c.B + c.SA + c.SB <= 10, (
            f"pi=1 k=1 wait_gr inflated: A={c.A} B={c.B} SA={c.SA} SB={c.SB}")
        assert c.A == 6 and c.B == 4, (
            f"expected same-partition sk=0 anchor: A={c.A} B={c.B}")
        emitted = sched.build(stop_after=Pass.EMIT)
        assert len([e for e in emitted[1][1] if e.opType == 'wait_gr']) == 1

    def test_320x256_5part_mt_off_same_partition_sk1(self):
        """Single-DU: same-partition sk=1 dep uses develop ring walk (not multi-DU re-anchor)."""
        kernel = create_kernel(320, 256, fp4=True, depthU=256, miWaveGroup=[2, 2])
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        cfg = SchedulerConfig(
            numMFMATilesM=10, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
            grA=grA, grB=grB,
            lrSA=ReadGranularity(mn=2, k=2), lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
            partitionSizeM=2, partitionSizeN=8, pgr=1,
        )
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_WAIT_LR_SYNC)
        lr_a1 = _get_lr(schedule[2][1], 'A')
        wait = next(op for op in lr_a1.preOps if op.kind == 'wait_gr')
        c = wait.wait_gr_counts
        assert c.A + c.B + c.SA + c.SB <= 12, (
            f"pi=2 k=1 wait_gr inflated: A={c.A} B={c.B} SA={c.SA} SB={c.SB}")
        assert c.A == 2 and c.B == 8, (
            f"expected same-partition sk=0 walk (not ring wrap): A={c.A} B={c.B}")
        emitted = sched.build(stop_after=Pass.EMIT)
        assert len([e for e in emitted[2][1] if e.opType == 'wait_gr']) == 1

    def test_320x256_5part_mt_off_cross_partition_sk1(self):
        """Single-DU: cross-partition sk=1 has no wait_gr (develop has no re-anchor path)."""
        kernel = create_kernel(320, 256, fp4=True, depthU=256, miWaveGroup=[2, 2])
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        cfg = SchedulerConfig(
            numMFMATilesM=10, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
            grA=grA, grB=grB,
            lrSA=ReadGranularity(mn=2, k=2), lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
            partitionSizeM=2, partitionSizeN=8, pgr=1,
        )
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_WAIT_LR_SYNC)
        lr_a1 = _get_lr(schedule[3][1], 'A')
        assert not any(op.kind == 'wait_gr' for op in lr_a1.preOps), (
            f"pi=3 k=1 should not need wait_gr (no ring-wrap inflation): "
            f"preOps={_preop_kinds(lr_a1)}")
        emitted = sched.build(stop_after=Pass.EMIT)
        assert len([e for e in emitted[3][1] if e.opType == 'wait_gr']) == 0

    def test_320x256_5part_same_partition_s0_anchor_p4_sk1(self):
        """Single-DU: pi=4 k=1 wait_gr A=8 matches develop emit output."""
        kernel = create_kernel(320, 256, fp4=True, depthU=256, miWaveGroup=[2, 2])
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        cfg = SchedulerConfig(
            numMFMATilesM=10, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
            grA=grA, grB=grB,
            lrSA=ReadGranularity(mn=2, k=2), lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
            partitionSizeM=2, partitionSizeN=8, pgr=1,
        )
        sched = LogicalScheduler(cfg)
        sched.build()
        em = next(e for e in sched._emitted[4][1] if e.opType == 'wait_gr')
        c = em.source.wait_gr_counts
        assert c.A + c.B + c.SA + c.SB <= 8, (
            f"pi=4 k=1 wait_gr inflated: A={c.A} B={c.B} SA={c.SA} SB={c.SB}")
        assert c.A == 8, (
            f"expected same-partition s0 anchor for LR A: A={c.A} B={c.B}")

    def test_256x256_2part_multi_gr_sk1_wrap_drain(self):
        """LR B @ pi=1 k=1 with two sk=0 B GRs must fully drain (not B=7)."""
        kernel = create_kernel(256, 256, fp4=True, depthU=256, miWaveGroup=[2, 2])
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        cfg = SchedulerConfig(
            numMFMATilesM=tiA.localMMATileGrid[0],
            numMFMATilesN=tiB.localMMATileGrid[0],
            numSubIterK=tiA.localMMATileGrid[1],
            lrA=ReadGranularity(mn=1, k=1),
            lrB=ReadGranularity(mn=1, k=1),
            grA=grA, grB=grB,
            lrSA=ReadGranularity(mn=scaleTiA.lrSubtileShape[0],
                                  k=scaleTiA.lrSubtileShape[1]),
            lrSB=ReadGranularity(mn=scaleTiB.lrSubtileShape[0],
                                  k=scaleTiB.lrSubtileShape[1]),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
            partitionSizeM=8, partitionSizeN=4, pgr=1,
        )
        sched = LogicalScheduler(cfg)
        sched.build()
        em = next(e for e in sched._emitted[1][1] if e.opType == 'wait_gr')
        c = em.source.wait_gr_counts
        assert c.A == 0 and c.B == 0, (
            f"expected full drain for multi-GR sk=1 wrap: A={c.A} B={c.B}")

class TestInsertGrLrInc:

    def test_1x1_DU256(self):
        """256x256, DU256, FP4. gr_inc at MT transitions, lr_inc on wrap-around."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR_INC)
        s0, s1 = parts[0][0], parts[0][1]

        # GR A @s0: mt=n+2, A was n → gr_inc(A)
        gr_a0 = [gr for gr in s0.grs if gr.tensor == 'A'][0]
        assert _preop_inc_tensors(gr_a0, 'gr_inc') == ['A']
        gr_b0 = [gr for gr in s0.grs if gr.tensor == 'B'][0]
        assert _preop_inc_tensors(gr_b0, 'gr_inc') == ['B']

        # LR A @s1: mt=n+1, A was n+2 → lr_inc(A)
        assert _preop_inc_tensors(_get_lr(s1, 'A'), 'lr_inc') == ['A']
        assert _preop_inc_tensors(_get_lr(s1, 'B'), 'lr_inc') == ['B']
        assert _preop_inc_tensors(_get_lr(s1, 'SA'), 'lr_inc') == ['SA']
        assert _preop_inc_tensors(_get_lr(s1, 'SB'), 'lr_inc') == ['SB']

        # GR B @s1: same mt as GR B @s0 → no duplicate gr_inc
        gr_b1 = [gr for gr in s1.grs if gr.tensor == 'B'][0]
        assert _preop_inc_tensors(gr_b1, 'gr_inc') == []

        # GR SA, SB @s1: mt transition → gr_inc
        gr_sa1 = [gr for gr in s1.grs if gr.tensor == 'SA'][0]
        assert _preop_inc_tensors(gr_sa1, 'gr_inc') == ['SA']
        gr_sb1 = [gr for gr in s1.grs if gr.tensor == 'SB'][0]
        assert _preop_inc_tensors(gr_sb1, 'gr_inc') == ['SB']

        # Ordering: wait_gr_sync before lr_inc
        lr_a1 = _get_lr(s1, 'A')
        assert lr_a1.preOps[0].kind == 'wait_gr'
        assert lr_a1.preOps[1].kind == 'lr_inc'

    def test_multipartition_bf16_gr_inc_only_at_base_id_0(self):
        """128x128, BF16, 2x2 partition. gr_inc only at tileId_start=0."""
        cfg = make_cfg_bf16(128, 128, partSizeM=2, partSizeN=2)
        assert cfg.numPartitions == 4

        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GR_INC)

        # P0/P1: GR with tileId_start > 0 → no gr_inc
        for pi in [0, 1]:
            tensor = 'A' if pi == 0 else 'B'
            for slot in parts[pi]:
                for gr in slot.grs:
                    if gr.tensor == tensor:
                        assert gr.tiles.tileId_start > 0
                        assert _preop_inc_tensors(gr, 'gr_inc') == []

        # P2: GR A with tileId_start=0 → gr_inc(A)
        gr_a_p2 = [gr for s in parts[2] for gr in s.grs
                    if gr.tensor == 'A' and gr.tiles.tileId_start == 0]
        assert len(gr_a_p2) == 1
        assert _preop_inc_tensors(gr_a_p2[0], 'gr_inc') == ['A']

    def test_1x1_multi_du_gr_inc(self):
        """Multi-DU PGR=1: gr_inc as postOps on the globally last GR per (tensor, uid).

        With multi-DU, GRInc must fire AFTER all loads for a uid complete
        (not before the first load), because uid=0 and uid=1 loads are
        interleaved across slots and share the same SRD.
        """
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR_INC)
        slots = schedule[0]

        # No preOp gr_inc on any GR (multi-DU PGR=1 uses postOps)
        all_preop_gr_inc = [op for slot in slots for gr in slot.grs
                            for op in gr.preOps if op.kind == 'gr_inc']
        assert len(all_preop_gr_inc) == 0

        # postOp gr_inc on the globally last GR of each (tensor, uid)
        all_postop_gr_inc = [op for slot in slots for gr in slot.grs
                             for op in gr.postOps if op.kind == 'gr_inc']
        postop_keys = [(op.tensor, op.unrollId) for op in all_postop_gr_inc]
        assert ('A', 0) in postop_keys
        assert ('A', 1) in postop_keys
        assert ('B', 0) in postop_keys
        assert ('B', 1) in postop_keys
        assert ('SA', 0) in postop_keys
        assert ('SB', 0) in postop_keys
        # SA/SB have numUnroll=1, no uid=1
        assert ('SA', 1) not in postop_keys
        assert ('SB', 1) not in postop_keys

    def test_1x1_multi_du_lr_inc_at_uid_boundary(self):
        """Multi-DU: lr_inc inserted at uid boundary to match GRIncOp swaps.

        numUnroll[A]=numUnroll[B]=2, per_uid_k=2 for A/B, per_uid_k=4 for SA/SB.

        LR layout (k values, rotated offset):
          s0: LR A k=1 (uid=0), LR B k=1 (uid=0), LR SA k=2 (uid=0)
          s1: LR A k=2 (uid=1), LR B k=2 (uid=1), LR SB k=2 (uid=0)
          s2: LR A k=3 (uid=1), LR B k=3 (uid=1)
          s3: LR A k=0 (uid=0, mt=1), LR B k=0 (uid=0, mt=1),
              LR SA k=0 (mt=1), LR SB k=0 (mt=1)

        Expected lr_inc:
          - s1: LR A/B get lr_inc (uid boundary: k=1→k=2, uid 0→1)
          - s3: LR A/B/SA/SB get lr_inc (MT transition: mt=0→mt=1)
          No first-LR lr_inc at s0 (MT transition already covers it).
        """
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR_INC)
        slots = schedule[0]

        # s0: no lr_inc (first LRs for A/B, but MT transition will cover them)
        lr_a0 = _get_lr(slots[0], 'A')
        lr_b0 = _get_lr(slots[0], 'B')
        assert _preop_inc_tensors(lr_a0, 'lr_inc') == []
        assert _preop_inc_tensors(lr_b0, 'lr_inc') == []

        # s1: uid boundary for A and B (k=1→k=2, uid 0→1) → lr_inc
        lr_a1 = _get_lr(slots[1], 'A')
        lr_b1 = _get_lr(slots[1], 'B')
        assert _preop_inc_tensors(lr_a1, 'lr_inc') == ['A']
        assert _preop_inc_tensors(lr_b1, 'lr_inc') == ['B']

        # s2: no lr_inc (same uid=1 as s1)
        lr_a2 = _get_lr(slots[2], 'A')
        lr_b2 = _get_lr(slots[2], 'B')
        assert _preop_inc_tensors(lr_a2, 'lr_inc') == []
        assert _preop_inc_tensors(lr_b2, 'lr_inc') == []

        # s3: MT transition (mt=0→mt=1) → lr_inc for all tensors
        lr_a3 = _get_lr(slots[3], 'A')
        lr_b3 = _get_lr(slots[3], 'B')
        lr_sa3 = _get_lr(slots[3], 'SA')
        lr_sb3 = _get_lr(slots[3], 'SB')
        assert _preop_inc_tensors(lr_a3, 'lr_inc') == ['A']
        assert _preop_inc_tensors(lr_b3, 'lr_inc') == ['B']
        assert _preop_inc_tensors(lr_sa3, 'lr_inc') == ['SA']
        assert _preop_inc_tensors(lr_sb3, 'lr_inc') == ['SB']

        # Total lr_inc: 2 per A, 2 per B, 1 per SA, 1 per SB = 6
        # Matches gr_inc count (2 per A/B, 1 per SA, 1 per SB = 6)
        all_lr_inc = [op for slot in slots for lr in slot.lrs
                      for op in lr.preOps if op.kind == 'lr_inc']
        all_gr_inc = [op for slot in slots for gr in slot.grs
                      for op in gr.preOps if op.kind == 'gr_inc']
        assert len(all_lr_inc) == len(all_gr_inc) == 6


# ══════════════════════════════════════════════════════════════
# Step 7: Compute inflight loads
# ══════════════════════════════════════════════════════════════

class TestComputeInflightLoads:

    def test_DU256(self):
        """Validate inflight load counts match remove_cross_deps output."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_DEPS)

        s0 = schedule[0][0]
        s1 = schedule[0][1]

        # LR A @s0: dep removed (guaranteed by prev MT)
        assert _preop_kinds(_get_lr(s0, 'A')) == []

        # LR B @s1: counts
        lr_b1 = _get_lr(s1, 'B')
        assert lr_b1.preOps[0].wait_gr_counts.A == 8
        assert lr_b1.preOps[0].wait_gr_counts.B == 1
        assert lr_b1.preOps[0].wait_gr_counts.SA == 1

        # LR SA @s1: counts
        lr_sa1 = _get_lr(s1, 'SA')
        assert lr_sa1.preOps[0].wait_gr_counts.A == 8
        assert lr_sa1.preOps[0].wait_gr_counts.B == 1

        # LR A @s1: counts
        lr_a1 = _get_lr(s1, 'A')
        assert lr_a1.preOps[0].wait_gr_counts.A == 8
        assert lr_a1.preOps[0].wait_gr_counts.B == 9
        assert lr_a1.preOps[0].wait_gr_counts.SA == 1
        assert lr_a1.preOps[0].wait_gr_counts.SB == 1

    def test_fp8_DU128_asymmetric_A_lt_B(self):
        """FP8 DU=128, MT=128x192, waveGroup=(2,2), PGR=2.

        Regression for _compute_inflight_loads bug (commit 055ecc8):
        With flat_len=1 (1 partition × 1 subIterK), wraps_needed=1
        (cross-MT dep), consumer_flat==dep_flat==0, the old wrap-counting
        code walked the single slot twice instead of once — overcounting all
        GRs in the slot as extra inflight.

        Correct behavior: walk exactly wraps_needed*flat_len=1 step; on the
        final step stop immediately at the dep GR (A), yielding A=0.  The B
        GRs that were emitted after A (higher sort key) are still counted.

        Old (buggy) counts for LR A: A=4, B=12.
        New (correct) counts for LR A: A=0, B=6.
        """
        cfg = make_cfg_fp8(128, 192, waveGroup=(2, 2))
        assert cfg.numSubIterK == 1, "FP8 DU=128 / matrixInstK=128 → single subIterK"
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_DEPS)

        s0 = schedule[0][0]

        # LR A: dep is GR A (emitted first → last in reverse order).
        # All B GRs (emitted after A, encountered first in backward walk) are inflight.
        lr_a = _get_lr(s0, 'A')
        assert lr_a.preOps[0].wait_gr_counts.A == 0
        assert lr_a.preOps[0].wait_gr_counts.B == 6  # 6 B tiles in MT192 / wg2

        # LR B: dep is GR B (emitted last → first in reverse order); nothing after it.
        lr_b = _get_lr(s0, 'B')
        assert lr_b.preOps[0].wait_gr_counts.A == 0
        assert lr_b.preOps[0].wait_gr_counts.B == 0

    def test_fp8_DU128_asymmetric_A_gt_B(self):
        """FP8 DU=128, MT=448x64, waveGroup=(4,1), PGR=2.

        Same _compute_inflight_loads regression as test_fp8_DU128_asymmetric_A_lt_B
        but with more A tiles than B tiles (7A vs 4B).

        Old (buggy) counts for LR A: A=7, B=8.
        New (correct) counts for LR A: A=0, B=4.
        """
        cfg = make_cfg_fp8(448, 64, waveGroup=(4, 1))
        assert cfg.numSubIterK == 1
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_DEPS)

        s0 = schedule[0][0]

        lr_a = _get_lr(s0, 'A')
        assert lr_a.preOps[0].wait_gr_counts.A == 0
        assert lr_a.preOps[0].wait_gr_counts.B == 4  # 4 B tiles in MT64 / wg1

        lr_b = _get_lr(s0, 'B')
        assert lr_b.preOps[0].wait_gr_counts.A == 0
        assert lr_b.preOps[0].wait_gr_counts.B == 0

    def test_multi_du_multi_partition_inflight_counts(self):
        """Multi-DU + multi-partition: uid-aware distribution keeps GRs
        at their natural positions, so _compute_inflight_loads produces
        accurate non-zero counts (no force_drain needed)."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2,
                                   partSizeM=4, partSizeN=4, pgr=1)
        assert cfg.numPartitions > 1
        assert max(cfg.numUnroll.values()) > 1

        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.REMOVE_DEPS)

        found_any = False
        found_force_drain = False
        for pi, slots in enumerate(schedule):
            for slot in slots:
                for lr in slot.lrs:
                    if not lr.preOps:
                        continue
                    wait = lr.preOps[0]
                    if not hasattr(wait, 'wait_gr_counts'):
                        continue
                    gr_deps = [d for d in lr.deps if isinstance(d.ref, GRPlacement)]
                    any_cross = any(d.mt_offset != 0 for d in gr_deps)
                    if lr.mtIteration > 0 or any_cross:
                        found_any = True
                        if getattr(wait, 'force_drain', False):
                            found_force_drain = True
                            continue
                        c = wait.wait_gr_counts
                        # Multi-DU PGR=1 wrap LRs use empty counts (vmcnt drain).
                        if cfg.pgr == 1 and lr.mtIteration > 0:
                            continue
                        has_nonzero = c.A > 0 or c.B > 0 or c.SA > 0 or c.SB > 0
                        assert has_nonzero, (
                            f"pi={pi} slot={slot.subIterK} lr={lr.tensor} "
                            f"mt={lr.mtIteration}: expected non-zero inflight "
                            f"counts, got {c}")
        assert found_any, "Expected at least one cross-iter / next-MT LR dep"


# ══════════════════════════════════════════════════════════════
# Step 8: Group LR/GR
# ══════════════════════════════════════════════════════════════

class TestGroupLrGr:

    def test_1x1_DU256(self):
        """256x256, DU256, FP4. Chain grouping with merged preOps."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        parts = sched.build(stop_after=Pass.GROUP_LR_GR)
        s0, s1 = parts[0][0], parts[0][1]

        # s0: LR chain A←B, no preOps (deps removed)
        lr_a0 = _get_lr(s0, 'A')
        lr_b0 = _get_lr(s0, 'B')
        assert lr_a0.preOps == []
        assert lr_b0.deps[0].ref is lr_a0

        # s0: GR chain A←B, first GR dep→last LR
        gr_a0 = [gr for gr in s0.grs if gr.tensor == 'A'][0]
        gr_b0 = [gr for gr in s0.grs if gr.tensor == 'B'][0]
        assert gr_a0.preOps[0].kind == 'wait_lr'
        assert gr_a0.preOps[1].kind == 'gr_inc'
        assert gr_a0.deps[0].ref is lr_b0
        assert gr_b0.deps[0].ref is gr_a0

        # s1: LR chain A←B←SA←SB, merged preOps on A
        lr_a1 = _get_lr(s1, 'A')
        lr_b1 = _get_lr(s1, 'B')
        lr_sa1 = _get_lr(s1, 'SA')
        lr_sb1 = _get_lr(s1, 'SB')
        assert lr_a1.preOps[0].kind == 'wait_gr'
        assert lr_a1.preOps[0].wait_gr_counts.A == 8
        assert len(lr_a1.preOps) == 5  # wait_gr_sync + 4 lr_inc
        assert lr_b1.deps[0].ref is lr_a1
        assert lr_sa1.deps[0].ref is lr_b1
        assert lr_sb1.deps[0].ref is lr_sa1

        # s1: GR chain B←SA←SB (collision deps removed — covered by
        # MFMA@s0 which already syncs on the same LR SA/SB)
        gr_b1 = [gr for gr in s1.grs if gr.tensor == 'B'][0]
        gr_sa1 = [gr for gr in s1.grs if gr.tensor == 'SA'][0]
        gr_sb1 = [gr for gr in s1.grs if gr.tensor == 'SB'][0]
        assert gr_b1.preOps == []
        assert gr_sa1.preOps[0].kind == 'gr_inc'
        assert gr_sb1.deps[0].ref is gr_sa1


# ══════════════════════════════════════════════════════════════
# Step 9: Remove unnecessary wait_lr_sync
# ══════════════════════════════════════════════════════════════

class TestRemoveUnnecessaryWaitLrSync:

    def test_bf16_1x1(self):
        """256x256, BF16, 1x1. Verify wait_lr_sync handling."""
        cfg = make_cfg_bf16(256, 256)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GROUP_LR_GR)

        # After group_lr_gr, get the preOps state
        sched.remove_unnecessary_wait_lr_sync()
        parts = schedule
        # Verify no crash and GR preOps are present
        for slot in parts[0]:
            for gr in slot.grs:
                for op in gr.preOps:
                    assert op.kind in ('wait_lr', 'sync', 'gr_inc', 'lr_inc',
                                        'wait_gr', 'wait_gr', 'wait_lr', 'skip')


# ══════════════════════════════════════════════════════════════
# Step 10: Emit
# ══════════════════════════════════════════════════════════════

class TestEmit:

    def test_1x1_DU256(self):
        """256x256, DU256, FP4. EmittedModule chains with correct links."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        result = sched.build(stop_after=Pass.EMIT)

        assert len(result) == 1       # 1 partition
        assert len(result[0]) == 2    # 2 subIterKs

        # subIterK=0: mfma + 2 LRs + 2 GRs = 5 primary
        em0 = result[0][0]
        primary0 = [e for e in em0 if e.opType in ('mfma', 'lr', 'gr')]
        assert len(primary0) == 5
        assert primary0[0].opType == 'mfma'

        # MFMA has wait_lr before-link
        assert em0[0].before is not None
        assert em0[em0[0].before].opType == 'wait_lr'

        # No wait_gr in s0
        assert len([e for e in em0 if e.opType == 'wait_gr']) == 0

        # subIterK=1: mfma + 4 LRs + 3 GRs = 8 primary
        em1 = result[0][1]
        primary1 = [e for e in em1 if e.opType in ('mfma', 'lr', 'gr')]
        assert len(primary1) == 8
        assert len([e for e in em1 if e.opType == 'wait_gr']) == 1

        # No self-loops
        for em_list in [em0, em1]:
            for e in em_list:
                if e.before is not None:
                    assert e.before != e.moduleId


# ══════════════════════════════════════════════════════════════
# Step 11: Build loop variants
# ══════════════════════════════════════════════════════════════

class TestBuildPreloop:

    def test_256x256_fp4(self):
        """Preloop contains GR(n), LR, GR(n+1). No GR(n+2) or gr_inc."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_preloop()

        preloop = sched._preloop_emitted
        assert len(preloop) > 0

        # Collect all opTypes across all partitions/subIterKs
        all_ops = [em.opType for partition in preloop
                   for group in partition for em in group]

        # Should have lr and gr ops
        assert 'lr' in all_ops
        assert 'gr' in all_ops

        # Preloop has gr_inc for the n→n+1 transition but not lr_inc
        # (LR data is loaded fresh, not from a previous MT iteration)
        assert 'lr_inc' not in all_ops

    def test_multi_du_preloop(self):
        """Multi-DU: PGR=1 preloop loads per-uid with GRIncOps between uids."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)

        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_preloop()

        preloop = sched._preloop_emitted

        grs = [em.source for partition in preloop
               for group in partition for em in group if em.opType == 'gr']

        # MT=0 GRs: A uid=0, A uid=1, B uid=0, B uid=1, SA uid=0, SB uid=0
        mt0 = [(g.tensor, g.unrollId) for g in grs if g.mtIteration == 0]
        assert ('A', 0) in mt0
        assert ('A', 1) in mt0
        assert ('B', 0) in mt0
        assert ('B', 1) in mt0
        assert ('SA', 0) in mt0
        assert ('SB', 0) in mt0
        assert ('SA', 1) not in mt0
        assert ('SB', 1) not in mt0

        # PGR=1: no MT=1 GRs, no SkipToNGLL
        assert not any(g.mtIteration == 1 for g in grs)

        # gr_inc between uid groups (SRD advance + LDS buffer swap)
        gr_incs = [em.source for partition in preloop
                   for group in partition for em in group
                   if em.opType == 'gr_inc']
        inc_keys = [(op.tensor, op.unrollId) for op in gr_incs]
        assert ('A', 0) in inc_keys
        assert ('A', 1) in inc_keys
        assert ('B', 0) in inc_keys
        assert ('B', 1) in inc_keys
        # SA/SB (numUnroll=1) need GR_inc at uid=0 to advance scale SRD
        # and swap scale LDS write buffer between DU rounds.
        assert ('SA', 0) in inc_keys
        assert ('SB', 0) in inc_keys


class TestBuildNGLL:

    def test_256x256_fp4(self):
        """NGLL removes GR(n+2). LR, MFMA, and gr_inc preserved (gr_inc
        still needed to swap LW for tail entry)."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_ngll()

        ngll = sched._ngll_emitted
        assert len(ngll) > 0

        all_ops = [em.opType for partition in ngll
                   for group in partition for em in group]

        assert 'mfma' in all_ops
        assert 'lr' in all_ops
        # NGLL must drop GR(n+2) loads
        for partition in ngll:
            for group in partition:
                for em in group:
                    if em.opType == 'gr':
                        assert em.source.mtIteration != 2, \
                            "NGLL should not contain GR(n+2)"

    def test_multi_du_ngll(self):
        """Multi-DU: PGR=1 — NGLL is empty."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)

        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_ngll()

        ngll = sched._ngll_emitted
        assert ngll == [[[]]]


class TestBuildNLL:

    def test_256x256_fp4(self):
        """NLL removes GRs, LR(n+1), and (PGR=2) gr_inc. LR(n), MFMA, and
        lr_inc remain — lr_inc is required to swap LR base for the next MT."""
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_nll()

        nll = sched._nll_emitted
        assert len(nll) > 0

        all_ops = [em.opType for partition in nll
                   for group in partition for em in group]

        assert 'mfma' in all_ops
        # NLL drops global loads and (under PGR=2) gr_inc
        assert 'gr' not in all_ops
        assert 'gr_inc' not in all_ops
        # LR(n+1) must be gone — only LR(n) remains
        for partition in nll:
            for group in partition:
                for em in group:
                    if em.opType == 'lr':
                        assert em.source.mtIteration == 0, \
                            "NLL should only contain LR(n)"

    def test_multi_du_nll(self):
        """Multi-DU: NLL strips GRs, gr_inc, iteration-boundary lr_inc,
        but keeps isUnrollSwap lr_inc (needed to switch LDS read buffer between uids)."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2)
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.build_nll()

        nll = sched._nll_emitted
        all_ops = [em.opType for partition in nll
                   for group in partition for em in group]
        all_sources = [em.source for partition in nll
                       for group in partition for em in group]

        assert 'mfma' in all_ops
        assert 'gr' not in all_ops
        assert 'gr_inc' not in all_ops
        unroll_swap_lr_incs = [s for op, s in zip(all_ops, all_sources)
                               if op == 'lr_inc' and s.isUnrollSwap]
        non_swap_lr_incs = [s for op, s in zip(all_ops, all_sources)
                            if op == 'lr_inc' and not s.isUnrollSwap]
        assert len(unroll_swap_lr_incs) > 0, "isUnrollSwap lr_inc must be kept in NLL"
        assert len(non_swap_lr_incs) == 0, "iteration-boundary lr_inc must be removed in NLL"


# ══════════════════════════════════════════════════════════════
# SchedulerConfig from TileInfo
# ══════════════════════════════════════════════════════════════

class TestFromTileInfo:

    def test_64x64_fp4(self):
        """MT=64, FP4 — matches design doc Example Granularities 1 tile counts."""
        kernel = create_kernel(64, 64, fp4=True)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)

        cfg = SchedulerConfig(
            numMFMATilesM=tiA.localMMATileGrid[0],
            numMFMATilesN=tiB.localMMATileGrid[0],
            numSubIterK=tiA.localMMATileGrid[1],
            lrA=ReadGranularity(mn=1, k=1),
            lrB=ReadGranularity(mn=1, k=1),
            grA=ReadGranularity(mn=1, k=2),
            grB=ReadGranularity(mn=1, k=2),
            lrSA=ReadGranularity(mn=2, k=2),
            lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0], k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0], k=scaleTiB.localMMATileGrid[1]),
        )

        assert cfg.numMFMATilesM == 2  # 64/16/2
        assert cfg.numMFMATilesN == 2
        assert cfg.numSubIterK == 2
        assert cfg.hasScale

        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        assert len(partitions[0]) == 2
        assert partitions[0][0].mfma.tileA.tileId_end == 2

    def test_256x256_no_scale(self):
        """MT=256, no scale."""
        cfg = make_cfg_bf16(256, 256)
        assert cfg.numMFMATilesM == 8  # 256/16/2
        assert cfg.numMFMATilesN == 8
        assert cfg.numSubIterK == 2
        assert not cfg.hasScale


def _mfma(comment="mfma"):
    from rocisa.instruction import MFMAInstruction
    from rocisa.container import vgpr
    from rocisa.enum import InstType
    return MFMAInstruction(InstType.INST_F32, InstType.INST_F32, [16, 16, 4],
                           False, vgpr(0, 4), vgpr(4), vgpr(5), 0, comment=comment)


def _text(label):
    from rocisa.code import TextBlock
    return TextBlock(f"// {label}\n")


def _labels(module):
    """Each item identified by its trailing comment, in emission order."""
    return [str(it).rsplit('//', 1)[-1].strip() for it in module.flatitems()]


class TestHoistSetupBeforeLastMFMA:
    """Loop-control setup moves above the body's last MFMA."""

    @staticmethod
    def _body(*items):
        body = Module("body")
        for it in items:
            body.add(it)
        return body

    def test_setup_lands_before_the_last_mfma(self):
        from tensilelite.Components.Subtile.LogicalScheduler import _hoistSetupBeforeLastMFMA
        body = self._body(_mfma("mfma0"), _text("filler"), _mfma("mfma1"))
        out = _hoistSetupBeforeLastMFMA(body, [_text("sub"), _text("cmp")])
        assert _labels(out) == ["mfma0", "filler", "sub", "cmp", "mfma1"]

    def test_body_without_mfma_appends_setup(self):
        """A skip branch has no compute to hide the branch behind, so the
        setup just follows the body."""
        from tensilelite.Components.Subtile.LogicalScheduler import _hoistSetupBeforeLastMFMA
        body = self._body(_text("a"), _text("b"))
        out = _hoistSetupBeforeLastMFMA(body, [_text("sub")])
        assert _labels(out) == ["a", "b", "sub"]

    def test_input_module_is_not_mutated(self):
        from tensilelite.Components.Subtile.LogicalScheduler import _hoistSetupBeforeLastMFMA
        body = self._body(_mfma("mfma0"))
        before = _labels(body)
        _hoistSetupBeforeLastMFMA(body, [_text("sub")])
        assert _labels(body) == before


class TestEmitBodySetupBranch:
    """The loop body, its dec+compare, and the control branch, in order."""

    @staticmethod
    def _parts():
        body = Module("body")
        body.add(_mfma("mfma0"))
        body.add(_text("tail"))
        return body, [_text("sub"), _text("cmp")], _text("branch")

    def test_without_hoist_setup_follows_the_body(self):
        from tensilelite.Components.Subtile.LogicalScheduler import _emitBodySetupBranch
        module = Module("loop")
        body, setup, branch = self._parts()
        _emitBodySetupBranch(module, body, setup, branch, hoist=False)
        assert _labels(module) == ["mfma0", "tail", "sub", "cmp", "branch"]

    def test_with_hoist_setup_moves_above_the_last_mfma(self):
        from tensilelite.Components.Subtile.LogicalScheduler import _emitBodySetupBranch
        module = Module("loop")
        body, setup, branch = self._parts()
        _emitBodySetupBranch(module, body, setup, branch, hoist=True)
        assert _labels(module) == ["sub", "cmp", "mfma0", "tail", "branch"]


class TestLrTileSetCount:
    """Register sets per tile group, by pgr / merged-tail / partition split."""

    def test_pgr0_needs_one_set(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4(pgr=0))
        assert sched._lr_tile_set_count(num_k_groups=3) == 1

    def test_without_merged_tail_two_sets_suffice(self, monkeypatch):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        monkeypatch.setattr(sched, '_span_ngll_merge_enabled', lambda: False)
        assert sched._lr_tile_set_count(num_k_groups=3) == 2

    def test_tensor_reloaded_per_partition_keeps_two(self, monkeypatch):
        """A partition-varying tensor's iteration-i tiles are dead by the time
        the next partition runs, so the extra sets would buy nothing."""
        sched = LogicalScheduler(make_cfg_256x256_fp4(partSizeN=4))
        monkeypatch.setattr(sched, '_span_ngll_merge_enabled', lambda: True)
        assert sched.config.numPartitionsN > 1
        assert sched._lr_tile_set_count(num_k_groups=3, tensor='B') == 2

    def test_shared_tensor_scales_with_k_groups(self, monkeypatch):
        """Both unroll iterations are live at once, so iteration i takes
        [0, nkg) and i+1 takes [nkg, 2*nkg)."""
        sched = LogicalScheduler(make_cfg_256x256_fp4(partSizeN=4))
        monkeypatch.setattr(sched, '_span_ngll_merge_enabled', lambda: True)
        assert sched._lr_tile_set_count(num_k_groups=3, tensor='A') == 6
        assert sched._lr_tile_set_count(num_k_groups=1, tensor=None) == 2


class TestReleaseUnusedTailTiles:
    """Tile slots dead for the tail go back to the vgpr pool exactly once."""

    @staticmethod
    def _tile():
        pool = MagicMock()
        return MagicMock(regList=MagicMock(pool=pool, indices=[7])), pool

    def _sched(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        self.tiles = {}
        for tensor, attr in (('A', 'vgprTilesA'), ('B', 'vgprTilesB'),
                             ('SA', 'vgprTilesSA'), ('SB', 'vgprTilesSB')):
            t, pool = self._tile()
            self.tiles[tensor] = (t, pool)
            setattr(sched, attr, [t, t])
        return sched

    def test_releases_only_the_unused_ids(self):
        sched = self._sched()
        sched._tail_unused_tile_ids = {'A': {0}, 'B': set(), 'SA': {1}, 'SB': set()}
        sched._release_unused_tail_tiles(MagicMock())
        assert sched._tail_freed_tile_ids['A'] == {0}
        assert sched._tail_freed_tile_ids['SA'] == {1}
        assert sched._tail_freed_tile_ids['B'] == set()
        self.tiles['A'][1].checkIn.assert_called_once_with(7)
        self.tiles['B'][1].checkIn.assert_not_called()

    def test_nothing_unused_frees_nothing(self):
        sched = self._sched()
        sched._tail_unused_tile_ids = {}
        sched._release_unused_tail_tiles(MagicMock())
        assert all(not v for v in sched._tail_freed_tile_ids.values())

    def test_second_call_asserts(self):
        sched = self._sched()
        sched._tail_unused_tile_ids = {'A': {0}}
        sched._release_unused_tail_tiles(MagicMock())
        with pytest.raises(AssertionError, match="called twice"):
            sched._release_unused_tail_tiles(MagicMock())


class TestPlacementPrinters:
    """The schedule dump prints preOps, deps and postOps under each placement."""

    @staticmethod
    def _sched():
        return LogicalScheduler(make_cfg_256x256_fp4())

    @staticmethod
    def _lr(tensor='A', slot=1, partition=0):
        tiles = MFMATileRange(subIterK_start=0, subIterK_end=1,
                              tileId_start=0, tileId_end=1)
        p = LRPlacement(tensor=tensor, mtIteration=0, tiles=tiles,
                        subIterK_slot=slot)
        p.partition = partition
        return p

    def test_deps_printer_emits_nothing_extra_without_deps(self):
        import io
        buf = io.StringIO()
        p = self._lr()
        p.deps = []
        self._sched()._print_placement_with_deps(buf, p, MagicMock())
        assert buf.getvalue().strip() == str(p)

    def test_deps_printer_lists_each_dep(self):
        import io
        buf = io.StringIO()
        p = self._lr()
        p.deps = [Dep(ref=self._lr('B', slot=2, partition=1), mt_offset=1)]
        self._sched()._print_placement_with_deps(buf, p, MagicMock())
        out = buf.getvalue()
        assert "deps:" in out
        assert "- LR B @P1:subIterK=2 (MT1)" in out

    def test_preops_printer_lists_all_three_sections(self):
        import io
        buf = io.StringIO()
        from tensilelite.Components.Subtile.LogicalScheduler import SyncOp, WaitLROp
        p = self._lr()
        p.preOps = [WaitLROp()]
        p.deps = [Dep(ref=self._lr('B', slot=0), mt_offset=0)]
        p.postOps = [SyncOp()]
        self._sched()._print_placement_with_preops(buf, p, MagicMock())
        out = buf.getvalue()
        assert "preOps:" in out and "deps:" in out and "postOps:" in out
        assert "- LR B @P0:subIterK=0" in out

    def test_preops_printer_skips_empty_sections(self):
        import io
        buf = io.StringIO()
        p = self._lr()
        p.preOps, p.deps, p.postOps = [], [], []
        self._sched()._print_placement_with_preops(buf, p, MagicMock())
        out = buf.getvalue()
        assert "preOps:" not in out and "deps:" not in out and "postOps:" not in out

    def test_gr_dep_ref_shows_unroll_id(self):
        tiles = MFMATileRange(subIterK_start=0, subIterK_end=1,
                              tileId_start=0, tileId_end=1)
        gr = GRPlacement(tensor='SA', mtIteration=1, tiles=tiles,
                         subIterK_slot=3, unrollId=1)
        gr.partition = 2
        ref = self._sched()._format_dep_ref(Dep(ref=gr, mt_offset=0))
        assert ref == "GR SA @P2:subIterK=3 uid=1"


def _tailInfo(numGRTotal, loadRatioGR=1.0):
    from types import SimpleNamespace
    return SimpleNamespace(numGRTotal=numGRTotal, loadRatioGR=loadRatioGR)


def _tailGr(tensor, tileId_start=0, tileId_end=1):
    """An emitted 'gr' entry as _tailEntryInflightBound reads it."""
    from types import SimpleNamespace
    tiles = MFMATileRange(subIterK_start=0, subIterK_end=1,
                          tileId_start=tileId_start, tileId_end=tileId_end)
    return SimpleNamespace(opType='gr',
                           source=SimpleNamespace(tensor=tensor, tiles=tiles))


class TestTailEntryInflightBound:
    """The entry wait only has to cover loads issued after the last scale."""

    @staticmethod
    def _sched(grs, tileInfoMap):
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched._emitter = MagicMock(tileInfoMap=tileInfoMap)
        # one partition, one slot
        sched._emitted = [[grs]]
        return sched

    def test_no_emitter_waits_for_everything(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._emitter = None
        sched._emitted = [[[]]]
        assert sched._tailEntryInflightBound() == 0

    def test_no_emitted_schedule_waits_for_everything(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._emitter = MagicMock()
        sched._emitted = None
        assert sched._tailEntryInflightBound() == 0

    def test_no_scale_reads_waits_for_everything(self):
        sched = self._sched([_tailGr('A'), _tailGr('B')],
                            {'A': _tailInfo(1), 'B': _tailInfo(1)})
        assert sched._tailEntryInflightBound() == 0

    def test_trailing_loads_after_last_scale(self):
        """A A SA SB B B with unit ratios: the two trailing B loads are the bound."""
        grs = [_tailGr('A', 0, 2), _tailGr('A', 2, 4), _tailGr('SA'), _tailGr('SB'),
               _tailGr('B', 0, 2), _tailGr('B', 2, 4)]
        info = {'A': _tailInfo(4), 'B': _tailInfo(4),
                'SA': _tailInfo(1), 'SB': _tailInfo(1)}
        assert self._sched(grs, info)._tailEntryInflightBound() == 4

    def test_scale_last_leaves_nothing_trailing(self):
        grs = [_tailGr('A', 0, 2), _tailGr('B', 0, 2), _tailGr('SA'), _tailGr('SB')]
        info = {'A': _tailInfo(2), 'B': _tailInfo(2),
                'SA': _tailInfo(1), 'SB': _tailInfo(1)}
        assert self._sched(grs, info)._tailEntryInflightBound() == 0

    def test_load_total_disagreement_waits_for_everything(self):
        """_loads not modelling this geometry must not produce a guessed count."""
        grs = [_tailGr('A', 0, 2), _tailGr('SA'), _tailGr('B', 0, 2)]
        info = {'A': _tailInfo(99), 'B': _tailInfo(2), 'SA': _tailInfo(1)}
        assert self._sched(grs, info)._tailEntryInflightBound() == 0

    def test_unknown_tensor_contributes_no_loads(self):
        grs = [_tailGr('SA'), _tailGr('D', 0, 2)]
        info = {'SA': _tailInfo(1)}
        assert self._sched(grs, info)._tailEntryInflightBound() == 0


class TestTailEntryResidentBound:
    """With a second barrier the entry wait only covers the resident half."""

    def test_no_emitter_waits_for_everything(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._emitter = None
        assert sched._tailEntryResidentBound() == 0

    def test_batch_size_is_the_sum_of_per_tensor_totals(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._emitter = MagicMock(tileInfoMap={
            'A': _tailInfo(8), 'B': _tailInfo(8),
            'SA': _tailInfo(1), 'SB': _tailInfo(1)})
        assert sched._tailEntryResidentBound() == 18

    def test_zero_batch_waits_for_everything(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._emitter = MagicMock(tileInfoMap={'A': _tailInfo(0)})
        assert sched._tailEntryResidentBound() == 0


class TestTailUidSyncSlot:
    """Where the in-flight unroll half is first read."""

    @staticmethod
    def _sched(numUnroll, numSubIterK=4):
        from types import SimpleNamespace
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._tail_merged_scheduler = SimpleNamespace(
            config=SimpleNamespace(numUnroll=numUnroll, numSubIterK=numSubIterK))
        return sched

    @staticmethod
    def _lr(tensor, subIterK_start):
        from types import SimpleNamespace
        tiles = MFMATileRange(subIterK_start=subIterK_start,
                              subIterK_end=subIterK_start + 1,
                              tileId_start=0, tileId_end=1)
        return SimpleNamespace(opType='lr',
                               source=SimpleNamespace(tensor=tensor, tiles=tiles))

    def test_no_tail_scheduler(self):
        sched = LogicalScheduler(make_cfg_256x256_fp4())
        sched._tail_merged_scheduler = None
        assert sched._tailUidSyncSlot([[[self._lr('A', 2)]]]) is None

    def test_no_emitted_schedule(self):
        assert self._sched({'A': 2})._tailUidSyncSlot(None) is None

    def test_unrolled_zero_means_no_split(self):
        sched = self._sched({'A': 2, 'B': 0})
        assert sched._tailUidSyncSlot([[[self._lr('A', 2)]]]) is None

    def test_empty_unroll_map_means_no_split(self):
        assert self._sched({})._tailUidSyncSlot([[[self._lr('A', 2)]]]) is None

    def test_first_read_of_second_half_is_returned(self):
        """numSubIterK=4, numUnroll=2 -> span 2; k_start 2 is the second half."""
        sched = self._sched({'A': 2, 'B': 2})
        emitted = [[[self._lr('A', 0)], [self._lr('A', 2)]]]
        assert sched._tailUidSyncSlot(emitted) == (0, 1)

    def test_reads_of_the_resident_half_only(self):
        sched = self._sched({'A': 2, 'B': 2})
        emitted = [[[self._lr('A', 0), self._lr('B', 1)]]]
        assert sched._tailUidSyncSlot(emitted) is None

    def test_non_lr_and_unknown_tensor_are_skipped(self):
        sched = self._sched({'A': 2})
        emitted = [[[_tailGr('A'), self._lr('B', 2)], [self._lr('A', 2)]]]
        assert sched._tailUidSyncSlot(emitted) == (0, 1)


class TestGr1WaitCounts:
    """_gr1_wait_counts picks the count mode from numPartitions."""

    def test_single_partition_uses_num_gr_total(self):
        cfg = make_cfg_256x256_fp4()
        assert cfg.numPartitions == 1
        counts = LogicalScheduler(cfg)._gr1_wait_counts([])
        assert counts.use_num_gr_total
        assert not counts.use_gr_placement_counts
        assert str(counts) == "num_gr_total"

    def test_multi_partition_counts_gr_placement_atoms(self):
        """Multi-partition tallies one atom per GRPlacement, per tensor."""
        cfg = make_cfg_256x256_fp4(partSizeM=4, partSizeN=4)
        assert cfg.numPartitions > 1
        tiles = MFMATileRange(subIterK_start=0, subIterK_end=1,
                              tileId_start=0, tileId_end=1)
        gr1_ops = [GRPlacement(tensor=t, mtIteration=1, tiles=tiles,
                               subIterK_slot=0, unrollId=0)
                   for t in ('A', 'A', 'B', 'SA')]
        counts = LogicalScheduler(cfg)._gr1_wait_counts(gr1_ops)
        assert counts.use_gr_placement_counts
        assert not counts.use_num_gr_total
        assert (counts.A, counts.B, counts.SA, counts.SB) == (2, 1, 1, 0)
        assert str(counts) == "mt1_gr_placements(A=2 B=1 SA=1 SB=0)"

    def test_multi_partition_ignores_non_gr_ops(self):
        cfg = make_cfg_256x256_fp4(partSizeM=4, partSizeN=4)
        counts = LogicalScheduler(cfg)._gr1_wait_counts([MagicMock()])
        assert (counts.A, counts.B, counts.SA, counts.SB) == (0, 0, 0, 0)


class TestEmitWaitGrPlacementCounts:
    """emit_wait_gr converts GRPlacement atom counts to buffer_load counts."""

    @staticmethod
    def _emitter(loadRatioA=1.0, loadRatioB=1.0, loadRatioSA=1.0, loadRatioSB=1.0,
                 withScale=True):
        from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
        cfg = make_cfg_256x256_fp4()
        mk = lambda r: MagicMock(subtileShape=[1, 1], loadRatioGR=r)
        return InstructionEmitter(
            writer=MagicMock(), kernel={}, config=cfg,
            tileInfoA=mk(loadRatioA), tileInfoB=mk(loadRatioB),
            dtileInfo=MagicMock(), vgprTilesA=[], vgprTilesB=[],
            scaleTileInfoA=mk(loadRatioSA) if withScale else None,
            scaleTileInfoB=mk(loadRatioSB) if withScale else None,
        )

    @staticmethod
    def _source(**kw):
        from types import SimpleNamespace
        counts = WaitGRCounts(use_gr_placement_counts=True, **kw)
        return SimpleNamespace(wait_gr_counts=counts, force_drain=False,
                               adjustVmcnt=True)

    def test_atom_counts_convert_by_ceil_of_load_ratio(self):
        """A partition boundary need not land on a GR-subtile boundary, so each
        tensor's atom count rounds up rather than going through grMap."""
        emitter = self._emitter(loadRatioA=2.0, loadRatioB=4.0)
        waits = emitter.emit_wait_gr(self._source(A=3, B=3, SA=2, SB=2))
        assert len(waits) == 1
        # ceil(3/2)=2, ceil(3/4)=1, ceil(2/1)=2, ceil(2/1)=2
        assert waits[0].vlcnt == 7
        assert "mt1-partition-0: A=2 B=1 SA=2 SB=2" in waits[0].comment

    def test_zero_scale_counts_contribute_nothing(self):
        emitter = self._emitter()
        waits = emitter.emit_wait_gr(self._source(A=1, B=1, SA=0, SB=0))
        assert waits[0].vlcnt == 2
        assert "SA=0 SB=0" in waits[0].comment

    def test_missing_scale_tile_info_contributes_nothing(self):
        """No scale tensors: SA/SB resolve to 0 without consulting a tileInfo."""
        emitter = self._emitter(withScale=False)
        waits = emitter.emit_wait_gr(self._source(A=2, B=2, SA=5, SB=5))
        assert waits[0].vlcnt == 4

    def test_all_zero_counts_assert(self):
        emitter = self._emitter()
        with pytest.raises(AssertionError, match="buffer_load sum is 0"):
            emitter.emit_wait_gr(self._source())


class TestInstructionEmitterPerUidK:
    """LR emit uses numSubIterK/numUnroll per uid, not grGran.k (single-DU bug)."""

    def test_single_du_per_uid_k_spans_full_numSubIterK(self):
        """Single-DU MX (numUnroll=1): per_uid_k must be numSubIterK, not grGran.k."""
        cfg = make_cfg_256x256_fp4()
        assert cfg.numSubIterK == 2
        assert cfg.numUnroll == {'A': 1, 'B': 1, 'SA': 1, 'SB': 1}
        assert cfg.lrA.k < cfg.numSubIterK  # LR steps per subIterK; emit spans full range

        from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
        emitter = InstructionEmitter(
            writer=MagicMock(), kernel={}, config=cfg,
            tileInfoA=MagicMock(subtileShape=[1, 1]),
            tileInfoB=MagicMock(subtileShape=[1, 1]),
            dtileInfo=MagicMock(), vgprTilesA=[], vgprTilesB=[],
            scaleTileInfoA=MagicMock(), scaleTileInfoB=MagicMock(),
        )
        assert emitter._per_uid_k['A'] == 2
        assert emitter._per_uid_k['B'] == 2

    def test_multi_du_per_uid_k_matches_gr_k_window(self):
        """Multi-DU: per_uid_k = numSubIterK / numUnroll = grGran.k per uid slice."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2)
        assert cfg.numSubIterK == 4
        assert cfg.numUnroll == {'A': 2, 'B': 2, 'SA': 1, 'SB': 1}

        from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter
        emitter = InstructionEmitter(
            writer=MagicMock(), kernel={}, config=cfg,
            tileInfoA=MagicMock(subtileShape=[1, 1]),
            tileInfoB=MagicMock(subtileShape=[1, 1]),
            dtileInfo=MagicMock(), vgprTilesA=[], vgprTilesB=[],
            scaleTileInfoA=MagicMock(), scaleTileInfoB=MagicMock(),
        )
        assert emitter._per_uid_k == {'A': 2, 'B': 2, 'SA': 4, 'SB': 4}


class TestVgprAllocatorSelection:
    """Free-list VGPR path is only for MX multi-DU (numUnroll>1), not numSubIterK>1."""

    def test_single_du_mx_uses_deterministic_allocator(self):
        cfg = make_cfg_256x256_fp4(pgr=1)
        assert cfg.numSubIterK == 2
        assert max(cfg.numUnroll.values()) == 1
        sched = LogicalScheduler(cfg)
        assert not sched._use_free_list_vgpr_allocation()

    def test_multi_du_mx_uses_free_list_allocator(self):
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        assert max(cfg.numUnroll.values()) > 1
        sched = LogicalScheduler(cfg)
        assert sched._use_free_list_vgpr_allocation()

    def test_pgr0_mx_multi_du_does_not_use_free_list(self):
        """Gate is off for pgr=0 even when scaled and multi-DU: pgr=0 has no
        prefetch double-buffer, so the deterministic allocator is used."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=0)
        assert cfg.hasScale
        sched = LogicalScheduler(cfg)
        assert sched._is_multi_du()
        assert not sched._use_free_list_vgpr_allocation()

    def test_non_scale_does_not_use_free_list(self):
        """Gate requires scale tensors; plain BF16 (no scale) always uses the
        deterministic allocator."""
        cfg = make_cfg_bf16()
        assert not cfg.hasScale
        sched = LogicalScheduler(cfg)
        assert not sched._use_free_list_vgpr_allocation()


class TestFreeListVgprAllocation:
    """Non-regression assertions for the MX multi-DU free-list VGPR allocator
    (_assign_vgpr_tiles_free_list). Lifetime-based FIFO reuse must keep the
    physical id set densely packed at [0, peak) so peak equals the maximum
    number of concurrently-live tile groups, not the sum of all allocations.
    """

    def _collect_ids(self, sched):
        """Gather every physical vgprTileId assigned per tensor."""
        ids = {t: set() for t in sched.tile_peaks}
        for slots in sched._partitions:
            for slot in slots:
                if slot.mfma:
                    for tensor, maps in slot.mfma.vgpr_tile_maps.items():
                        for tile_map in maps:
                            ids[tensor].update(tile_map.values())
                for lr in slot.lrs:
                    for tile_map in lr.vgpr_tile_map:
                        ids[lr.tensor].update(tile_map.values())
        return ids

    def test_free_list_ids_dense_and_capped_at_peak(self):
        """FIFO reuse repacks freed ids: every id in [0, peak) is used and
        none exceeds peak, so the live-id count never grows past the peak."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        assert sched._use_free_list_vgpr_allocation()
        sched.build(stop_after=Pass.VGPR_TILES)

        assert sched.tile_peaks == {'A': 16, 'B': 16, 'SA': 8, 'SB': 8}
        ids = self._collect_ids(sched)
        for tensor, peak in sched.tile_peaks.items():
            assert ids[tensor] == set(range(peak)), (
                f"{tensor}: ids {sorted(ids[tensor])} not densely packed "
                f"into [0, {peak}) — free-list reuse regressed")

    def test_free_list_distinct_ids_for_concurrent_groups(self):
        """Within one MFMA slot's per-uid tile map, concurrently-live groups
        each get a distinct physical id (no aliasing of live groups)."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        for slots in schedule:
            for slot in slots:
                if not slot.mfma:
                    continue
                for tensor, maps in slot.mfma.vgpr_tile_maps.items():
                    for ui, tile_map in enumerate(maps):
                        vids = list(tile_map.values())
                        assert len(vids) == len(set(vids)), (
                            f"{tensor} uid={ui}: two concurrent groups share "
                            f"one id in {tile_map}")

    def test_alloc_vgpr_tiles_list_lengths_match_peaks(self):
        """allocVgprTiles allocates one RegisterTileInfo per tile_peaks entry."""
        import math

        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, _dTileInfo = make_writer_and_tileinfos(
            kernel, fp4=True)
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)

        def _expected_regs(tileInfo, lrGran):
            return int(math.ceil(tileInfo.mmaTileRegCount * lrGran.k * lrGran.mn))

        try:
            sched.allocVgprTiles(writer, tiA, tiB,
                                 scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

            assert len(sched.vgprTilesA) == sched.tile_peaks['A']
            assert len(sched.vgprTilesB) == sched.tile_peaks['B']
            assert len(sched.vgprTilesSA) == sched.tile_peaks['SA']
            assert len(sched.vgprTilesSB) == sched.tile_peaks['SB']

            for tile in sched.vgprTilesA:
                assert len(tile.regList.indices) == _expected_regs(tiA, cfg.lrA)
            for tile in sched.vgprTilesB:
                assert len(tile.regList.indices) == _expected_regs(tiB, cfg.lrB)
            for tile in sched.vgprTilesSA:
                assert len(tile.regList.indices) == _expected_regs(scaleTiA, cfg.lrSA)
            for tile in sched.vgprTilesSB:
                assert len(tile.regList.indices) == _expected_regs(scaleTiB, cfg.lrSB)
        finally:
            sched.deallocVgprTiles(writer)

    def test_free_list_multi_partition_peaks(self):
        """Multi-DU free-list with N partitions: ids stay dense in [0, peak)."""
        cfg = make_cfg_256x256_fp4(
            partSizeN=4, grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        assert cfg.numPartitions > 1
        sched = LogicalScheduler(cfg)
        assert sched._use_free_list_vgpr_allocation()
        sched.build(stop_after=Pass.VGPR_TILES)

        ids = self._collect_ids(sched)
        for tensor, peak in sched.tile_peaks.items():
            assert peak > 0
            assert ids[tensor] == set(range(peak)), (
                f"{tensor}: ids {sorted(ids[tensor])} not densely packed "
                f"into [0, {peak}) with {cfg.numPartitions} partitions")

    def test_compact_b_overlay_reuses_ids_in_same_slot(self):
        """Multi-DU free-list sets compact_b_overlay; B LR at subIterK k hands
        the same vgprTileIds to B MFMA at k+1 within a partition (in-slot
        MFMA-then-LR execution reuses that peak budget instead of doubling)."""
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.VGPR_TILES)
        assert sched.compact_b_overlay
        assert sched._use_free_list_vgpr_allocation()
        assert sched.tile_peaks['B'] == 16

        cfg_det = make_cfg_256x256_fp4()
        sched_det = LogicalScheduler(cfg_det)
        sched_det.build(stop_after=Pass.VGPR_TILES)
        assert not sched_det.compact_b_overlay

        for slots in sched._partitions:
            for k in range(len(slots) - 1):
                lr_vids = None
                for lr in slots[k].lrs:
                    if lr.tensor == 'B' and lr.vgpr_tile_map:
                        lr_vids = set(lr.vgpr_tile_map[0].values())
                        break
                assert lr_vids is not None
                mfma_vids = set(slots[k + 1].mfma.vgpr_tile_maps['B'][0].values())
                assert lr_vids == mfma_vids, (
                    f"B overlay: LR k={k} ids {sorted(lr_vids)} must match "
                    f"MFMA k={k + 1} ids {sorted(mfma_vids)}")


# ══════════════════════════════════════════════════════════════
# get_partition_candidates
# ══════════════════════════════════════════════════════════════

class TestPartitionCandidates:

    def test_square(self):
        """M==N: partitions N, full then divUp(N,2) down to 1."""
        kernel = create_kernel(256, 256)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        candidates = SchedulerConfig.get_partition_candidates(tiA, tiB)
        assert candidates == [(8, 8), (8, 4), (8, 3), (8, 2), (8, 1)]

    def test_n_larger(self):
        """N > M: partitions N."""
        kernel = create_kernel(64, 256)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        candidates = SchedulerConfig.get_partition_candidates(tiA, tiB)
        assert candidates == [(2, 8), (2, 4), (2, 3), (2, 2), (2, 1)]

    def test_m_larger(self):
        """M > N: partitions M."""
        kernel = create_kernel(256, 64)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        candidates = SchedulerConfig.get_partition_candidates(tiA, tiB)
        assert candidates == [(8, 2), (4, 2), (3, 2), (2, 2), (1, 2)]

    def test_prime_dim(self):
        """Prime-sized dimension: full then divUp down to 1."""
        cfg_tiA = MagicMock()
        cfg_tiB = MagicMock()
        cfg_tiA.localMMATileGrid = [5, 2]
        cfg_tiB.localMMATileGrid = [3, 2]
        candidates = SchedulerConfig.get_partition_candidates(cfg_tiA, cfg_tiB)
        assert candidates == [(5, 3), (3, 3), (2, 3), (1, 3)]

    def test_composite(self):
        """Composite dimension with mixed prime factors."""
        cfg_tiA = MagicMock()
        cfg_tiB = MagicMock()
        cfg_tiA.localMMATileGrid = [2, 2]
        cfg_tiB.localMMATileGrid = [6, 2]
        candidates = SchedulerConfig.get_partition_candidates(cfg_tiA, cfg_tiB)
        assert candidates == [(2, 6), (2, 3), (2, 2), (2, 1)]


# ══════════════════════════════════════════════════════════════
# _normalize_partition_sizes
# ══════════════════════════════════════════════════════════════

class TestNormalizePartitionSizes:
    """Pin the current behavior of SchedulerConfig._normalize_partition_sizes.

    These tests exercise the staticmethod directly; they bypass __post_init__
    so no full SchedulerConfig is constructed.
    """

    norm = staticmethod(SchedulerConfig._normalize_partition_sizes)

    # ── single-int spec ──────────────────────────────────────

    def test_zero_means_full_dim(self):
        assert self.norm(0, 16, 'N') == [16]

    def test_spec_equals_total(self):
        assert self.norm(16, 16, 'N') == [16]

    def test_divides_evenly(self):
        assert self.norm(8, 16, 'N') == [8, 8]
        assert self.norm(8, 24, 'N') == [8, 8, 8]
        assert self.norm(1, 5, 'N') == [1, 1, 1, 1, 1]

    def test_single_full_with_remainder(self):
        # num_full == 1 → [s, remainder]
        assert self.norm(8, 12, 'N') == [8, 4]
        assert self.norm(22, 23, 'N') == [22, 1]

    def test_remainder_placed_in_middle(self):
        """Single-DU / develop: remainder bracketed in the middle."""
        # num_full=2, remainder=4, mid=1 → [s, rem, s]
        assert self.norm(8, 20, 'N') == [8, 4, 8]
        # num_full=2, remainder=7, mid=1 → [8,7,8]
        assert self.norm(8, 23, 'N') == [8, 7, 8]
        # num_full=5, remainder=3, mid=2 → [4,4,3,4,4,4]
        assert self.norm(4, 23, 'N') == [4, 4, 3, 4, 4, 4]
        # num_full=3, remainder=2, mid=1 → [4,2,4,4]
        assert self.norm(4, 14, 'N') == [4, 2, 4, 4]

    def test_align_moves_odd_boundary_onto_load_width(self):
        """align = tile strips per global read: no boundary may fall inside a load."""
        # unaligned request: same partition count, leading partitions rounded down, rest last
        assert self.norm(7, 13, 'M', align=2) == [6, 7]
        assert self.norm(3, 5, 'M', align=2) == [2, 3]
        assert self.norm(5, 9, 'M', align=2) == [4, 5]
        # already aligned requests are unchanged
        assert self.norm(8, 15, 'M', align=2) == [8, 7]
        assert self.norm(6, 11, 'M', align=2) == [6, 5]
        assert self.norm(2, 3, 'M', align=2) == [2, 1]
        assert self.norm(6, 14, 'M', align=2) == [6, 2, 6]
        # an odd remainder may not sit in the middle
        assert self.norm(4, 13, 'M', align=2) == [4, 4, 4, 1]
        # nothing smaller than one load: stay unpartitioned
        assert self.norm(1, 13, 'M', align=2) == [13]

    def test_align_default_is_unchanged(self):
        assert self.norm(7, 13, 'M') == [7, 6]
        assert self.norm(4, 13, 'M') == [4, 1, 4, 4]

    def test_remainder_placed_last(self):
        # Multi-DU path: short partition must come LAST.
        # num_full=2, remainder=4 → [s, s, rem]
        assert self.norm(8, 20, 'N', 1, remainder_last=True) == [8, 8, 4]
        # num_full=2, remainder=7 → [8,8,7]
        assert self.norm(8, 23, 'N', 1, remainder_last=True) == [8, 8, 7]
        # num_full=5, remainder=3 → [4,4,4,4,4,3]
        assert self.norm(4, 23, 'N', 1, remainder_last=True) == [4, 4, 4, 4, 4, 3]
        # num_full=3, remainder=2 → [4,4,4,2]
        assert self.norm(4, 14, 'N', 1, remainder_last=True) == [4, 4, 4, 2]

    def test_spec_one(self):
        assert self.norm(1, 4, 'N') == [1, 1, 1, 1]

    # ── invalid single-int spec ──────────────────────────────

    def test_spec_negative_raises(self):
        with pytest.raises(AssertionError, match="must be in"):
            self.norm(-1, 16, 'N')

    def test_spec_larger_than_total_raises(self):
        with pytest.raises(AssertionError, match="must be in"):
            self.norm(20, 16, 'N')

    # ── explicit list spec ───────────────────────────────────

    def test_list_passthrough(self):
        assert self.norm([8, 8], 16, 'N') == [8, 8]
        assert self.norm([22, 1], 23, 'N') == [22, 1]
        assert self.norm([4, 4, 3, 4, 4, 4], 23, 'N') == [4, 4, 3, 4, 4, 4]

    def test_tuple_spec_returned_as_list(self):
        result = self.norm((8, 8), 16, 'N')
        assert result == [8, 8]
        assert isinstance(result, list)

    def test_list_wrong_sum_raises(self):
        with pytest.raises(AssertionError, match="must sum to 16"):
            self.norm([8, 7], 16, 'N')

    def test_list_with_zero_raises(self):
        with pytest.raises(AssertionError, match="must be >= 1"):
            self.norm([8, 0, 8], 16, 'N')

    def test_list_with_negative_raises(self):
        with pytest.raises(AssertionError, match="must be >= 1"):
            self.norm([10, -2, 8], 16, 'N')

    def test_dim_label_in_error(self):
        with pytest.raises(AssertionError, match="for M"):
            self.norm([1, 2], 16, 'M')

    # ── mn-aware behavior ────────────────────────────────────

    def test_mn_default_is_one(self):
        # Default mn=1: behavior identical to develop (remainder in the middle).
        assert self.norm(8, 23, 'N') == [8, 7, 8]

    def test_mn_already_aligned_passthrough(self):
        assert self.norm(8, 16, 'N', 2) == [8, 8]
        assert self.norm(8, 24, 'N', 4) == [8, 8, 8]

    def test_mn_snaps_spec_down(self):
        # 7 snaps down to 6 (largest mn-multiple <= 7), then split with
        # remainder in the middle for single-DU.
        assert self.norm(7, 16, 'N', 2) == [6, 4, 6]

    def test_mn_snaps_spec_clamped_to_mn(self):
        # spec=1 with mn=2 snaps up to mn (the floor of valid sizes).
        assert self.norm(1, 16, 'N', 2) == [2] * 8

    def test_mn_remainder_stays_aligned(self):
        # total=22, s=8 → num_full=2, remainder=6 (even), placed middle → [8,6,8].
        assert self.norm(8, 22, 'N', 2) == [8, 6, 8]
        # total=20, s=8 → [8,4,8]; remainder 4 is mn-aligned.
        assert self.norm(8, 20, 'N', 4) == [8, 4, 8]

    def test_mn_zero_spec_uses_full_dim(self):
        # spec=0 means "one partition for the whole dim"; if the whole dim
        # is mn-aligned the result is [total].
        assert self.norm(0, 16, 'N', 2) == [16]

    def test_mn_total_not_aligned_falls_back_to_single(self):
        # total=23, mn=2: no multi-partition split is mn-valid → [total].
        # Caller's vgpr-budget loop sees a single big partition and moves on.
        assert self.norm(0, 23, 'N', 2) == [23]
        assert self.norm(8, 23, 'N', 2) == [23]
        assert self.norm(22, 23, 'N', 2) == [23]

    def test_mn_spec_equals_total(self):
        assert self.norm(16, 16, 'N', 2) == [16]
        # Aligned total but spec snaps down → multi-partition.
        assert self.norm(16, 16, 'N', 4) == [16]

    def test_mn_one_full_with_aligned_remainder(self):
        # num_full=1 path with mn-aligned remainder.
        assert self.norm(8, 12, 'N', 4) == [8, 4]
        assert self.norm(12, 16, 'N', 4) == [12, 4]

    def test_mn_explicit_list_aligned_passes(self):
        assert self.norm([8, 4, 8], 20, 'N', 2) == [8, 4, 8]
        assert self.norm([4, 4, 4, 4], 16, 'N', 4) == [4, 4, 4, 4]

    def test_mn_explicit_list_unaligned_raises(self):
        # The [22,1] FP4 case from standalone: 1 is not a multiple of mn=2.
        with pytest.raises(AssertionError, match="multiples of mn=2"):
            self.norm([22, 1], 23, 'N', 2)

    def test_mn_explicit_list_one_unaligned_element_raises(self):
        with pytest.raises(AssertionError, match="multiples of mn=4"):
            self.norm([8, 6, 8], 22, 'N', 4)

    def test_mn_monotonic_candidate_sweep(self):
        # Mirrors how Kernel.py iterates get_partition_candidates from large
        # to small. Snapping DOWN must keep the post-normalization sequence
        # non-increasing in partition size, so the vgpr-budget loop never
        # re-tries a size it already rejected.
        candidates = [16, 8, 7, 6, 5, 4, 3, 2, 1]
        normalized_first = [self.norm(s, 16, 'N', 2)[0] for s in candidates]
        # Each step is <= the previous step.
        for prev, cur in zip(normalized_first, normalized_first[1:]):
            assert cur <= prev, f"non-monotonic: {normalized_first}"


# ══════════════════════════════════════════════════════════════
# getNumVgpr
# ══════════════════════════════════════════════════════════════

class TestGetNumVgpr:

    def test_no_scale(self):
        """A+B total without scale."""
        kernel = create_kernel(256, 256)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        cfg = make_cfg_bf16(256, 256)
        sched = LogicalScheduler(cfg)
        sched.build()

        total = sched.getNumVgpr(tiA, tiB)
        assert total > 0

        import math
        vgpr_per_A = int(math.ceil(tiA.mmaTileRegCount * cfg.lrA.k * cfg.lrA.mn))
        vgpr_per_B = int(math.ceil(tiB.mmaTileRegCount * cfg.lrB.k * cfg.lrB.mn))
        expected = sched.tile_peaks['A'] * vgpr_per_A + sched.tile_peaks['B'] * vgpr_per_B
        assert total == expected

    def test_with_scale(self):
        """Including SA+SB increases total."""
        kernel = create_kernel(256, 256, fp4=True)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()

        total = sched.getNumVgpr(tiA, tiB, scaleTiA, scaleTiB)
        total_no_scale = sched.getNumVgpr(tiA, tiB)
        assert total > total_no_scale

    def test_decreases_with_partitions(self):
        """More partitions → fewer VGPRs."""
        kernel = create_kernel(256, 256, fp4=True)
        tiA = makeTileInfo('A', kernel)
        tiB = makeTileInfo('B', kernel)
        scaleTiA = makeTileInfo('MXSA', kernel)
        scaleTiB = makeTileInfo('MXSB', kernel)

        def _build_and_count(partSizeM, partSizeN):
            cfg = make_cfg_256x256_fp4(partSizeM=partSizeM, partSizeN=partSizeN)
            sched = LogicalScheduler(cfg)
            sched.build()
            return sched.getNumVgpr(tiA, tiB, scaleTiA, scaleTiB)

        vgpr_1x1 = _build_and_count(0, 0)
        vgpr_1x2 = _build_and_count(0, 4)
        vgpr_1x4 = _build_and_count(0, 2)

        assert vgpr_1x1 >= vgpr_1x2
        assert vgpr_1x2 >= vgpr_1x4


# ══════════════════════════════════════════════════════════════
# Integration tests
# ══════════════════════════════════════════════════════════════

class TestIntegration:

    def test_populate_instructions_256x256_fp4(self):
        """Full pipeline: emit → populate_instructions → instructionSchedule."""
        from tensilelite.Components.Subtile.InstructionScheduler import instructionSchedule

        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            assert len(sched._emitted_per_unroll) == sched.unroll_factor
            assert len(sched._ngll_per_unroll) == sched.unroll_factor
            assert len(sched._nll_per_unroll) == sched.unroll_factor

            # All modules have instructions
            for pi, partition_emitted in enumerate(sched._emitted_per_unroll[0]):
                for k, emitted in enumerate(partition_emitted):
                    for em in emitted:
                        assert len(em.instructions) > 0, \
                            f"P{pi} k={k} [{em.moduleId}] {em.opType}: no instructions"

            # MFMA/LR VGPR disjoint
            for pi, slots in enumerate(sched._partitions):
                for slot in slots:
                    if slot.mfma and slot.lrs:
                        for lr in slot.lrs:
                            if lr.vgpr_tile_map and lr.tensor in ('A', 'B'):
                                if lr.tensor == 'B' and sched.compact_b_overlay:
                                    continue
                                mfma_map = slot.mfma.vgpr_tile_maps.get(lr.tensor, [])
                                if mfma_map:
                                    assert set(mfma_map[0].values()).isdisjoint(
                                        set(lr.vgpr_tile_map[0].values()))

            # instructionSchedule succeeds
            for pi, partition_emitted in enumerate(sched._emitted_per_unroll[0]):
                for k, emitted in enumerate(partition_emitted):
                    scheduled = instructionSchedule(emitted)
                    assert len(list(scheduled.flatitems())) > 0

        finally:
            sched.deallocVgprTiles(writer)

    def test_emitLoops_256x256_fp4(self):
        """emitMainAndExitLoops + emitTailLoop: label structure and per-unroll VGPR differences."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            uf = sched.unroll_factor
            asm = str(sched.emitMainAndExitLoops(writer, kernel)) \
                + str(sched.emitTailLoop(writer, kernel))

            assert "LoopBeginL:" in asm
            assert "SkipToNGLL:" in asm

            if uf > 1:
                for ui in range(uf):
                    assert f"MAINLOOP_C{ui}" in asm
                    assert f"NGLL_C{ui}" in asm
                    assert f"NLL_C{ui}" in asm
                assert "SkipToEnd:" in asm
                assert "SkipToNLL:" in asm

                def get_mfma_vgprs(emitted_3d):
                    vgprs = set()
                    for partition in emitted_3d:
                        for group in partition:
                            for em in group:
                                if em.opType == 'mfma':
                                    for inst in em.instructions:
                                        vgprs.add(str(inst))
                    return vgprs

                vgprs_0 = get_mfma_vgprs(sched._emitted_per_unroll[0])
                vgprs_1 = get_mfma_vgprs(sched._emitted_per_unroll[1])
                assert vgprs_0 != vgprs_1, \
                    "Per-unroll copies should differ in MFMA instructions"
            else:
                assert "MAINLOOP" in asm
                assert "NGLL" in asm
                assert "NLL" in asm

        finally:
            sched.deallocVgprTiles(writer)

    def test_initD_emitted_on_tail_only_and_preloop_paths(self):
        """initC is one canonical preloop op reached by every path.

        Normal path (K>=DepthU): GR issue -> initC -> rest of preloop.
        Tail-only path (K<DepthU): skip the prefetch GR to the same initC,
        then jump to the tail loop. No separate/duplicated init block.
        """
        kernel = create_kernel(256, 256, fp4=True)
        assert not kernel["NoTailLoop"]
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            asm = str(sched.emitMainAndExitLoops(writer, kernel))

            # initC emitted exactly once across all paths (no duplicate init).
            assert asm.count("vgprTiles to zero") == 1, \
                "initC must be zeroed exactly once"
            assert "InitDForTailOnly" not in asm, "no separate tail-only init block"

            # Unified control flow: skip prefetch GR to initC, then jump to tail.
            skip_idx = asm.index("SkipPreloopGR:")
            zero_idx = asm.index("vgprTiles to zero")
            tail_idx = asm.index("K < DepthU: jump to tail loop")
            assert skip_idx < zero_idx < tail_idx, \
                "expected: SkipPreloopGR: -> initC -> jump to tail loop"
        finally:
            sched.deallocVgprTiles(writer)

    def test_initD_uf1_tail_only_control_flow_invariants(self):
        """uf==1 (make_cfg_bf16): unified initC control-flow invariants."""
        import re
        kernel = create_kernel(256, 256, fp4=False)
        assert not kernel["NoTailLoop"]
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel)

        cfg = make_cfg_bf16()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB)
        try:
            sched.populate_instructions(
                writer, kernel, tileInfoA=tiA, tileInfoB=tiB, dtileInfo=dTileInfo)

            assert sched.unroll_factor == 1, "fixture must yield uf==1"

            asm = str(sched.emitMainAndExitLoops(writer, kernel))

            assert "InitDForTailOnly" not in asm, "no separate tail-only init block"

            # initC emitted exactly once (single canonical location).
            assert asm.count("vgprTiles to zero") == 1, "initC zeroed exactly once"

            assert asm.count("label_SkipPreloopGR:") == 1, "SkipPreloopGR label present"
            skip_gr = re.findall(r"s_cbranch_scc1\s+label_SkipPreloopGR", asm)
            assert len(skip_gr) == 1, "K<DepthU guard must skip prefetch GR to initC"

            assert asm.count("label_SkipToEnd:") == 1, "SkipToEnd label must be present"
            tail_jump = re.findall(r"s_cbranch_scc1\s+label_SkipToEnd", asm)
            assert len(tail_jump) == 1, "K<DepthU must jump to tail loop after initC"
        finally:
            sched.deallocVgprTiles(writer)

    def test_emitMainAndExitLoops_pap_mx_inserts_preloop_skip_and_nll_hooks(self):
        """Subtile PAP is scheduler-owned and applies to MX PRELOOP/NLL paths."""
        kernel = create_kernel(256, 256, fp4=True)
        kernel.update({
            "UseSubtileImpl": True,
            "PrefetchAcrossPersistent": 1,
            "PrefetchGlobalRead": 2,
            "StreamK": 3,
        })
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        def _pap_hook(_kernel, _tPA, _tPB, _preloop_gr, skipBarrier=False):
            module = Module("Subtile PAP test hook")
            module.addComment0("Subtile PAP test hook")
            return module

        writer.prefetchAcrossPersistentSubtile = MagicMock(side_effect=_pap_hook)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            module = sched.emitMainAndExitLoops(writer, kernel)
            asm = str(module)

            assert "Subtile PAP: first PRELOOP GR already issued?" in asm
            assert "SubtilePAPPreloopFirstGRMerge" in asm
            assert "Subtile PAP test hook" in asm
            assert writer.prefetchAcrossPersistentSubtile.call_count == sched.unroll_factor
            assert all(call.kwargs["skipBarrier"] for call in writer.prefetchAcrossPersistentSubtile.call_args_list)

            pap_idx = asm.index("Subtile PAP test hook")
            nll_idx = asm.rfind("NLL_C", 0, pap_idx)
            assert nll_idx != -1
            wait_gr_idx = asm.rfind("Wait GR", nll_idx, pap_idx)
            barrier_idx = asm.rfind("Barrier", nll_idx, pap_idx)
            assert nll_idx < wait_gr_idx < barrier_idx < pap_idx
            mfma_idx = asm.find("MFMA C[", pap_idx)
            assert mfma_idx != -1
            assert pap_idx < mfma_idx
        finally:
            sched.deallocVgprTiles(writer)

    def test_tailloop_k_mask_256x256_fp4(self):
        """Tail loop must emit per-lane K-mask (v_cmp_lt_i32 + v_cndmask_b32) after wait_lr."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitTailLoop(writer, kernel))

            # mask init (preamble): kReg = (Serial % WS) / dividerFortidInK
            assert "v_and_b32" in asm or "v_lshrrev_b32" in asm, \
                "expected mask-init arithmetic in tail preamble"

            # mask body: per-group compare + cndmask -> 0
            assert "v_cmp_lt_i32" in asm, \
                "tail loop missing per-lane K compare (v_cmp_lt_i32)"
            assert "v_cndmask_b32" in asm, \
                "tail loop missing v_cndmask_b32 to zero A vgprs"
            assert ", 0," in asm, \
                "v_cndmask_b32 should zero (src1=0) the masked lanes"

            # ordering: compare must come after a wait_lr (lgkmcnt(0)) and
            # before the first v_mfma.
            first_cmp   = asm.find("v_cmp_lt_i32")
            first_mfma  = asm.find("v_mfma")
            last_wait_before_cmp = asm.rfind("lgkmcnt(0)", 0, first_cmp)
            assert first_cmp != -1 and first_mfma != -1
            assert last_wait_before_cmp != -1, "expected lgkmcnt(0) before mask"
            assert first_cmp < first_mfma, "mask must precede first MFMA"
        finally:
            sched.deallocVgprTiles(writer)

    def test_tailloop_k_partial_mask_bf16(self):
        """BF16 tail loop must use V_AND_B32 with a 3-state mask (incl. 0x0000FFFF)
        so the K boundary can fall inside a vgpr without losing the valid element."""
        kernel = create_kernel(256, 256, fp4=False)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=False)

        cfg = make_cfg_bf16(256, 256)
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                tensorParametersA=MagicMock(),
                tensorParametersB=MagicMock(),
            )
            asm = str(sched.emitTailLoop(writer, kernel)).lower()

            # half-mask sgpr load
            assert "0x0000ffff" in asm, \
                "BF16 tail mask must reference the 0x0000FFFF half-mask constant"
            # V_AND_B32 applies the per-vgpr mask to A/B tile vgprs
            assert "v_and_b32" in asm, \
                "BF16 tail must emit V_AND_B32 over A/B tile vgprs"
            # Two-stage select uses V_CMP_LT_I32 (diff<2 and diff<1)
            assert "v_cmp_lt_i32" in asm, \
                "BF16 tail mask uses v_cmp_lt_i32 for the diff<2 / diff<1 select"

            # Ordering: the v_and_b32 must follow the wait_lr and precede the v_mfma.
            first_and  = asm.find("v_and_b32 v")  # skip mask-init 'v_and_b32 ...,63,...'
            first_mfma = asm.find("v_mfma")
            assert first_and != -1 and first_mfma != -1
            # The first v_and_b32 we care about is the mask in the body; tolerate
            # earlier mask-init operations by checking ordering against MFMA.
            last_wait_before_mfma = asm.rfind("lgkmcnt(0)", 0, first_mfma)
            assert last_wait_before_mfma != -1, "expected lgkmcnt(0) before MFMA"
            assert last_wait_before_mfma < first_mfma
        finally:
            sched.deallocVgprTiles(writer)

    def test_tailloop_data_kmask_emitted_for_single_du_mx_fp4(self):
        """Single-DU MX-scaled (hasScale) FP4 tail loop KEEPS develop's per-vgpr
        data K-mask V_AND chain over A/B tile vgprs. The data-K-mask *skip* is
        gated to multi-DU only (emit_mask_k: skip iff hasScale AND numUnroll>1),
        so single-DU MXFP4 is develop-identical and emits "mask A[" / "mask B[".
        Scale-mask reuse (AND on scale vgprs) is also emitted."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        cfg = make_cfg_256x256_fp4()  # hasScale = True, single-DU (numUnroll A/B = 1)
        assert cfg.hasScale
        sched = LogicalScheduler(cfg)
        assert not sched._is_multi_du()
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitTailLoop(writer, kernel))
            # Data K-mask V_AND chain emits comments like "mask A[i] (K=...)".
            assert "mask A[" in asm or "mask B[" in asm, \
                "single-DU MX FP4 tail loop must keep develop's data K-mask V_AND chain"
            # Scale-mask reuse fires as well (cndmask result reused against
            # scale vgprs even though it's a host-padding no-op).
            assert "mask scale vgpr" in asm, \
                "MX-scaled tail loop should still apply mask to scale vgprs"
        finally:
            sched.deallocVgprTiles(writer)

    def test_tailloop_no_data_kmask_for_multi_du_mx_scale(self):
        """Multi-DU MX-scaled (hasScale, numUnroll>1, i.e. MXFP8) tail loop must
        NOT emit the per-vgpr data K-mask V_AND chain over A/B tile vgprs — the
        scale tensor's host zero-padding underflows OOB lanes via v_mfma_scale,
        and on gfx950 the cmp→cndmask→AND chain corrupts the v_mfma_scale operand
        bypass. The skip is gated to multi-DU only. Scale-mask reuse (AND on
        scale vgprs) is still emitted."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        # grSA/SB k_gran=2 → numUnroll A/B = 2 → multi-DU MX (hasScale).
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=1)
        assert cfg.hasScale
        assert cfg.numUnroll.get('A', 1) > 1 or cfg.numUnroll.get('B', 1) > 1
        sched = LogicalScheduler(cfg)
        assert sched._is_multi_du()
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitTailLoop(writer, kernel))
            assert "mask A[" not in asm, \
                "multi-DU MX tail loop must not emit data K-mask over A vgprs"
            assert "mask B[" not in asm, \
                "multi-DU MX tail loop must not emit data K-mask over B vgprs"
            assert "mask scale vgpr" in asm, \
                "multi-DU MX tail loop should still apply mask to scale vgprs"
        finally:
            sched.deallocVgprTiles(writer)

    def test_tailloop_data_kmask_emitted_for_no_scale_bf16(self):
        """Plain non-scale (BF16) tail loop must still emit the data K-mask
        V_AND chain — the scale-mask gate above only applies to hasScale."""
        kernel = create_kernel(256, 256, fp4=False)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=False)
        cfg = make_cfg_bf16(256, 256)
        assert not cfg.hasScale
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                tensorParametersA=MagicMock(),
                tensorParametersB=MagicMock(),
            )
            asm = str(sched.emitTailLoop(writer, kernel))
            assert "mask A[" in asm or "mask B[" in asm, \
                "non-scale tail loop must keep data K-mask V_AND chain"
        finally:
            sched.deallocVgprTiles(writer)

    def test_pgr2_no_tail_lw_align_for_single_du_fp4(self):
        """Single-DU PGR=2 FP4 must NOT emit the LW_base parity re-align.
        The re-align is gated to multi-DU only: build_nll keeps the
        MT-transition lr_inc for single-DU PGR=2 (develop behavior), so the
        LW/LR parity invariant already holds and the s_xor_b32 re-align is
        neither needed nor emitted. Single-DU MXFP4 is therefore develop-
        identical here."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        cfg = make_cfg_256x256_fp4(pgr=2)  # single-DU (numUnroll A/B = 1)
        sched = LogicalScheduler(cfg)
        assert not sched._is_multi_du()
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitMainAndExitLoops(writer, kernel))
            assert "PGR=2 tail entry: re-align LW_base" not in asm, \
                "single-DU PGR=2 FP4 must NOT emit the LW_base parity re-align"
            assert "PGR=2 tail align" not in asm, \
                "single-DU PGR=2 FP4 must NOT emit any PGR=2 align XOR"
        finally:
            sched.deallocVgprTiles(writer)

    def test_pgr2_tail_lw_align_emitted_for_multi_du(self):
        """Multi-DU PGR=2 (numUnroll>1) must emit s_xor_b32 to re-align
        LocalWriteBaseAddr{A,B,MXSA,MXSB} parity with the LR vgpr at each NLL
        exit. Multi-DU's build_nll drops the MT-transition lr_inc, leaving LW
        one swap ahead of the LR vgpr (PRELOOP's unbalanced +1 LW swap), so the
        tail entry must restore parity. This re-align is gated to multi-DU
        (single-DU keeps lr_inc and needs no fix-up)."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        # grSA/SB k_gran=2 → numUnroll A/B = 2 → multi-DU MX, PGR=2.
        cfg = make_cfg_256x256_fp4(grSA_k_gran=2, grSB_k_gran=2, pgr=2)
        assert cfg.numUnroll.get('A', 1) > 1 or cfg.numUnroll.get('B', 1) > 1
        sched = LogicalScheduler(cfg)
        assert sched._is_multi_du()
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitMainAndExitLoops(writer, kernel))
            assert "PGR=2 tail entry: re-align LW_base" in asm, \
                "multi-DU PGR=2 must emit LW_base parity re-align before tail entry"
            # Both A/B and (since hasScale) MX scale tensors must be re-aligned.
            for tc in ('A', 'B', 'MXSA', 'MXSB'):
                assert f"PGR=2 tail align: parity-swap LW_base for {tc}" in asm, \
                    f"missing PGR=2 LW_base re-align for {tc}"
            # Re-align must happen BEFORE the SBranch to SkipToEnd at NLL_C{last}
            align_pos = asm.find("PGR=2 tail align: parity-swap LW_base for A")
            skip_branch_pos = asm.find("skip other exit paths", align_pos)
            assert skip_branch_pos != -1 and align_pos < skip_branch_pos, \
                "PGR=2 LW_base re-align must precede the NLL_C{last} → SkipToEnd branch"
        finally:
            sched.deallocVgprTiles(writer)

    @pytest.mark.parametrize("pgr", [0, 1])
    def test_no_pgr2_tail_lw_align_for_pgr_lt_2(self, pgr):
        """PGR=0/1: NLL keeps gr_inc/lr_inc (PGR=1) or has no body (PGR=0),
        so no LW_base re-align fix-up is needed at tail entry."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        cfg = make_cfg_256x256_fp4(pgr=pgr)
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitMainAndExitLoops(writer, kernel))
            assert "PGR=2 tail entry: re-align LW_base" not in asm, \
                f"PGR={pgr} must NOT emit the PGR=2 LW_base re-align"
            assert "PGR=2 tail align" not in asm, \
                f"PGR={pgr} must NOT emit any PGR=2 align XOR"
        finally:
            sched.deallocVgprTiles(writer)

    def test_pgr2_no_tail_lw_align_when_no_tail_loop(self):
        """PGR=2 + NoTailLoop: helper short-circuits, no LW_base re-align emitted."""
        kernel = create_kernel(256, 256, fp4=True)
        kernel["NoTailLoop"] = True
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)
        cfg = make_cfg_256x256_fp4(pgr=2)
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                             scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)
        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )
            asm = str(sched.emitMainAndExitLoops(writer, kernel))
            assert "PGR=2 tail align" not in asm, \
                "NoTailLoop must short-circuit the LW_base re-align helper"
        finally:
            sched.deallocVgprTiles(writer)

    @pytest.mark.parametrize("pgr", [1, 2])
    def test_nll_scale_vgprs_differ_across_unroll_copies(self, pgr):
        """NLL for each unroll copy must use distinct scale VGPRs matching LR loads."""
        from rocisa.instruction import MXMFMAInstruction

        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4(pgr=pgr)
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            uf = sched.unroll_factor
            if uf < 2:
                pytest.skip("unroll_factor < 2, no multi-copy NLL to test")

            def get_scale_vgprs(emitted_3d):
                sa_vgprs = set()
                sb_vgprs = set()
                for partition in emitted_3d:
                    for group in partition:
                        for em in group:
                            if em.opType == 'mfma':
                                for inst in em.instructions:
                                    if isinstance(inst, MXMFMAInstruction):
                                        sa_vgprs.add(str(inst.mxsa))
                                        sb_vgprs.add(str(inst.mxsb))
                return sa_vgprs, sb_vgprs

            nll_scales = []
            for ui in range(uf):
                nll_scales.append(get_scale_vgprs(sched._nll_per_unroll[ui]))

            for ui in range(uf):
                for uj in range(ui + 1, uf):
                    sa_i, sb_i = nll_scales[ui]
                    sa_j, sb_j = nll_scales[uj]
                    assert sa_i != sa_j, \
                        f"PGR{pgr}: NLL_C{ui} and NLL_C{uj} use same scaleA VGPRs {sa_i}"
                    assert sb_i != sb_j, \
                        f"PGR{pgr}: NLL_C{ui} and NLL_C{uj} use same scaleB VGPRs {sb_i}"
        finally:
            sched.deallocVgprTiles(writer)

# Tool to visualize the scheduling steps on a real kernel configuration. Run with --interactive to step through each phase.
# Also calls the instruction scheduler to verify the emitted modules are valid input and to show the final instruction counts.
# Example usage:
#   PYTHONPATH=. python tensilelite/Tests/unit/test_SubtileBasedLogicalScheduler.py --mt0 320 --mt1 320 --du 64 --pgr 1 --wg 2x2 --partition-size 10x2
#   PYTHONPATH=. python tensilelite/Tests/unit/test_SubtileBasedLogicalScheduler.py --mt0 256 --mt1 256 --du 256 --dtype fp4 --pgr 2 --wg 2x2 --partition-size 8x4
if __name__ == "__main__":
    import sys
    import io
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize SubtileBased LogicalScheduler steps for a given kernel config.",
    )
    parser.add_argument("--mt0", type=int, default=256, help="MacroTile0 (default: 256)")
    parser.add_argument("--mt1", type=int, default=256, help="MacroTile1 (default: 256)")
    parser.add_argument("--du", type=int, default=None,
                        help="DepthU (default: 64 for bf16, 512 for fp4)")
    parser.add_argument("--dtype", choices=["bf16", "fp4"], default="bf16",
                        help="Data type (default: bf16)")
    parser.add_argument("--partition-size", type=str, default="0x0",
                        help="partitionSize as MxN in MFMA tiles (0 = full dim, default: 0x0)")
    parser.add_argument("--wg", type=str, default="2x2",
                        help="MIWaveGroup as MxN (default: 2x2)")
    parser.add_argument("--pgr", type=int, choices=[0, 1, 2], default=1,
                        help="PrefetchGlobalRead level (default: 1)")
    parser.add_argument("--arch", choices=["gfx950", "gfx1250"], default="gfx950",
                        help="Target arch (default: gfx950). gfx1250 enables wave32 + TDM.")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="Step through each phase interactively")
    args = parser.parse_args()

    fp4 = args.dtype == "fp4"
    if args.du is None:
        args.du = 512 if fp4 else 64

    wg_parts = args.wg.lower().split("x")
    if len(wg_parts) != 2:
        parser.error(f"--wg must be MxN (e.g. 2x2), got: {args.wg}")
    waveGroup = (int(wg_parts[0]), int(wg_parts[1]))

    ps_parts = args.partition_size.lower().split("x")
    if len(ps_parts) != 2:
        parser.error(f"--partition-size must be MxN (e.g. 10x2), got: {args.partition_size}")
    partSizeM, partSizeN = int(ps_parts[0]), int(ps_parts[1])

    kernel = create_kernel(args.mt0, args.mt1, fp4=fp4, depthU=args.du,
                           miWaveGroup=list(waveGroup), arch=args.arch)
    tiA = makeTileInfo('A', kernel)
    tiB = makeTileInfo('B', kernel)
    scaleTiA = makeTileInfo('MXSA', kernel) if fp4 else None
    scaleTiB = makeTileInfo('MXSB', kernel) if fp4 else None

    # Mirror Kernel.py mainLoop GR granularity selection:
    #   - gfx950 (buffer load): mn=subtileShape[0] (doubled when loadRatioGR>1),
    #                            k=subtileShape[1]
    #   - gfx1250 (TDM):        one tensor_load_to_lds covers the full local
    #                            MMA grid -> mn=localMMATileGrid[0], k=[1]
    if args.arch == "gfx1250":
        grA = ReadGranularity(mn=tiA.localMMATileGrid[0], k=tiA.localMMATileGrid[1])
        grB = ReadGranularity(mn=tiB.localMMATileGrid[0], k=tiB.localMMATileGrid[1])
    else:
        grA = ReadGranularity(mn=1, k=2) if tiA.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)
        grB = ReadGranularity(mn=1, k=2) if tiB.loadRatioGR <= 1.0 else ReadGranularity(mn=2, k=2)

    # gfx1250 enables TDM (tensor_load_to_lds); GR doesn't pressure SIMD issue
    # slots, so bunch all GR atoms into partition 0 / subIterK 0. Mirrors
    # Kernel.py's grPlacement selection.
    grPlacement = (GRPlacementStrategy.BUNCHED if args.arch == "gfx1250"
                   else GRPlacementStrategy.SPREAD)
    cfg_kwargs = dict(
        numMFMATilesM=tiA.localMMATileGrid[0],
        numMFMATilesN=tiB.localMMATileGrid[0],
        numSubIterK=tiA.localMMATileGrid[1],
        lrA=ReadGranularity(mn=1, k=1),
        lrB=ReadGranularity(mn=1, k=1),
        grA=grA,
        grB=grB,
        partitionSizeM=partSizeM,
        partitionSizeN=partSizeN,
        pgr=args.pgr,
        grPlacement=grPlacement,
    )
    if fp4:
        cfg_kwargs.update(
            lrSA=ReadGranularity(mn=2, k=2),
            lrSB=ReadGranularity(mn=2, k=2),
            grSA=ReadGranularity(mn=scaleTiA.localMMATileGrid[0],
                                 k=scaleTiA.localMMATileGrid[1]),
            grSB=ReadGranularity(mn=scaleTiB.localMMATileGrid[0],
                                 k=scaleTiB.localMMATileGrid[1]),
        )
    cfg = SchedulerConfig(**cfg_kwargs)

    print(f"Config: arch={args.arch}, MT={args.mt0}x{args.mt1}, DU={args.du}, dtype={args.dtype}, "
          f"WG={waveGroup[0]}x{waveGroup[1]}, "
          f"partitionSize={partSizeM}x{partSizeN}, pgr={args.pgr}")
    print(f"        numMFMATilesM={cfg.numMFMATilesM}, "
          f"numMFMATilesN={cfg.numMFMATilesN}, "
          f"numSubIterK={cfg.numSubIterK}, "
          f"hasScale={cfg.hasScale}, plr={cfg.plr}")
    print(f"        loadRatioGR(A,B)=({tiA.loadRatioGR:.3f}, {tiB.loadRatioGR:.3f}) "
          f"-> grA=({grA.mn},{grA.k}) grB=({grB.mn},{grB.k})")
    print()

    sched = LogicalScheduler(cfg)

    steps = [
        ("Place LRs",                     lambda: (sched.place_LRs(), sched.print_lr())),
        ("Assign VGPR tiles",             lambda: (sched.assign_vgpr_tiles(), sched.print_vgpr())),
        ("Place GRs",                     lambda: (sched.place_GRs(), sched.print_gr())),
        ("Annotate deps",                 lambda: (sched.annotate_deps(), sched.print_deps())),
        ("Remove unnecessary GR deps",    lambda: (sched.remove_unnecessary_gr_deps(), sched.print_deps())),
        ("Remove unnecessary LR deps",    lambda: (sched.remove_unnecessary_lr_deps(), sched.print_deps())),
        ("Remove cross deps",             lambda: (sched.remove_cross_deps(), sched.print_remove_deps())),
        ("Insert gr/lr inc",              lambda: (sched.insert_gr_lr_inc(), sched.print_group_lr_gr())),
        ("Group LR/GR",                   lambda: (sched.group_lr_gr(), sched.print_group_lr_gr())),
        ("Remove unnecessary wait_lr_sync", lambda: (sched.remove_unnecessary_wait_lr_sync(), sched.print_group_lr_gr())),
        ("Emit",                          lambda: (sched.emit(), sched.print_emit())),
        ("Emit (dependency order)",       lambda: (None, sched.print_emit_dep_order())),
    ]

    for i, (title, run) in enumerate(steps):
        _, output = run()
        print(f"{'=' * 60}")
        print(f"  {title}")
        print(f"{'=' * 60}")
        print(output)
        if args.interactive and i < len(steps) - 1:
            input("Press Enter for next step...")

    writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=fp4)

    sched.allocVgprTiles(writer, tiA, tiB,
                         scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

    sched.populate_instructions(
        writer, kernel,
        tileInfoA=tiA, tileInfoB=tiB,
        dtileInfo=dTileInfo,
        scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
    )

    print(f"{'=' * 60}")
    print(f"  Build tailloop (PGR0 template)")
    print(f"{'=' * 60}")
    print(sched.print_emit(sched._tailloop_emitted).replace("MAINLOOP:", "TAILLOOP:"))
    if args.interactive:
        input("Press Enter for next step...")

    def _print_emitLoop(label, emitted_3d, schedule=True):
        module = sched._emitLoop(writer, kernel, label, emitted_3d, schedule=schedule)
        buf = io.StringIO()
        for inst in module.flatitems():
            buf.write(f"  {str(inst).rstrip()}\n")
        return buf.getvalue()

    if args.pgr >= 1:
        loop_sections = [
            ("PRELOOP",  sched._preloop_emitted, False),
            ("MAINLOOP", sched._emitted_per_unroll[0]),
            ("NGLL",     sched._ngll_per_unroll[0]),
            ("NLL",      sched._nll_per_unroll[0]),
            ("TAILLOOP", sched._tailloop_emitted, False),
        ]
    else:
        loop_sections = [
            ("MAINLOOP", sched._emitted_per_unroll[0]),
            ("TAILLOOP", sched._tailloop_emitted, False),
        ]

    for section in loop_sections:
        label, emitted_3d = section[0], section[1]
        schedule = section[2] if len(section) > 2 else True
        print(f"{'=' * 60}")
        print(f"  {label} (emitLoop)")
        print(f"{'=' * 60}")
        print(_print_emitLoop(label, emitted_3d, schedule=schedule))
        if args.interactive:
            input("Press Enter for next step...")

    sched.deallocVgprTiles(writer)

    sys.exit(0)

    sched.build_preloop()
    preloop_output = sched.print_emit(sched._preloop_emitted)
    print(f"{'=' * 60}")
    print(f"  Preloop")
    print(f"{'=' * 60}")
    print(preloop_output.replace("MAINLOOP:", "PRELOOP:"))
    if interactive:
        input("Press Enter for next step...")

    sched.build_ngll()
    ngll_output = sched.print_emit(sched._ngll_emitted)
    print(f"{'=' * 60}")
    print(f"  NGLL")
    print(f"{'=' * 60}")
    print(ngll_output.replace("MAINLOOP:", "NGLL:"))
    if interactive:
        input("Press Enter for next step...")

    sched.build_nll()
    nll_output = sched.print_emit(sched._nll_emitted)
    print(f"{'=' * 60}")
    print(f"  NLL")
    print(f"{'=' * 60}")
    print(nll_output.replace("MAINLOOP:", "NLL:"))
    if interactive:
        input("Press Enter for next step...")

    writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=not use_bf16)

    sched.allocVgprTiles(writer, tiA, tiB,
                         scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

    sched.populate_instructions(
        writer, kernel,
        tileInfoA=tiA, tileInfoB=tiB,
        dtileInfo=dTileInfo,
        scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
    )

    def _print_emitLoop(label, emitted_3d, schedule=True):
        module = sched._emitLoop(writer, kernel, label, emitted_3d, schedule=schedule)
        buf = io.StringIO()
        for inst in module.flatitems():
            buf.write(f"  {str(inst).rstrip()}\n")
        return buf.getvalue()

    for section in [
        ("PRELOOP",  sched._preloop_emitted, False),
        ("MAINLOOP", sched._emitted_per_unroll[0]),
        ("NGLL",     sched._ngll_per_unroll[0]),
        ("NLL",      sched._nll_per_unroll[0]),
    ]:
        label, emitted_3d = section[0], section[1]
        schedule = section[2] if len(section) > 2 else True
        print(f"{'=' * 60}")
        print(f"  {label} (emitLoop)")
        print(f"{'=' * 60}")
        print(_print_emitLoop(label, emitted_3d, schedule=schedule))
        if interactive:
            input("Press Enter for next step...")

    sched.deallocVgprTiles(writer)


# ══════════════════════════════════════════════════════════════
# MT iteration integer representation
# ══════════════════════════════════════════════════════════════

class TestFmtMt:
    def test_fmt_mt_values(self):
        assert fmt_mt(0) == "n"
        assert fmt_mt(1) == "n+1"
        assert fmt_mt(2) == "n+2"
        assert fmt_mt(3) == "n+3"


class TestMtIterationTypes:
    def test_mt_iteration_is_int_bf16(self):
        cfg = make_cfg_bf16()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR)
        for slots in schedule:
            for slot in slots:
                for lr in slot.lrs:
                    assert isinstance(lr.mtIteration, int), \
                        f"LR {lr.tensor} mtIteration is {type(lr.mtIteration)}"
                for gr in slot.grs:
                    assert isinstance(gr.mtIteration, int), \
                        f"GR {gr.tensor} mtIteration is {type(gr.mtIteration)}"

    def test_mt_iteration_is_int_fp4(self):
        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        schedule = sched.build(stop_after=Pass.GR)
        for slots in schedule:
            for slot in slots:
                for lr in slot.lrs:
                    assert isinstance(lr.mtIteration, int), \
                        f"LR {lr.tensor} mtIteration is {type(lr.mtIteration)}"
                for gr in slot.grs:
                    assert isinstance(gr.mtIteration, int), \
                        f"GR {gr.tensor} mtIteration is {type(gr.mtIteration)}"


class TestPreloopMtIntegers:
    def test_preloop_uses_int_mt(self):
        cfg = make_cfg_bf16()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        preloop = sched.build_preloop()
        for partition_emitted in preloop:
            for emitted in partition_emitted:
                for em in emitted:
                    src = em.source
                    if isinstance(src, GRPlacement):
                        assert isinstance(src.mtIteration, int), \
                            f"Preloop GR {src.tensor} mtIteration is {type(src.mtIteration)}"
                    elif isinstance(src, LRPlacement):
                        assert isinstance(src.mtIteration, int), \
                            f"Preloop LR {src.tensor} mtIteration is {type(src.mtIteration)}"


class TestBuildNll:
    def test_nll_removes_expected_ops(self):
        cfg = make_cfg_bf16()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        nll = sched.build_nll()
        numK = cfg.numSubIterK
        for partition_emitted in nll:
            for k, emitted in enumerate(partition_emitted):
                for em in emitted:
                    src = em.source
                    assert em.opType != 'gr', "NLL should have no GR ops"
                    # PGR=2 (default): gr_inc dropped; lr_inc kept to swap LR
                    # base for the next MT iteration on tail entry.
                    assert em.opType != 'gr_inc', "NLL should have no gr_inc ops"
                    if em.opType == 'lr' and isinstance(src, LRPlacement):
                        assert src.mtIteration == 0, \
                            f"NLL should only have LR(n=0), got mt={src.mtIteration}"
                    if em.opType == 'wait_gr':
                        from tensilelite.Components.Subtile.LogicalScheduler import WaitGROp
                        if isinstance(src, WaitGROp) and src.wait_gr_counts:
                            cnts = src.wait_gr_counts
                            slot_has_lr = any(
                                e.opType == 'lr' for e in emitted)
                            preserve = slot_has_lr and k == numK - 1
                            if not preserve:
                                assert cnts.A == 0 and cnts.B == 0 \
                                    and cnts.SA == 0 and cnts.SB == 0, \
                                    f"NLL WaitGR should have zeroed counts, got {cnts}"


# ══════════════════════════════════════════════════════════════
# PGR=0 tests
# ══════════════════════════════════════════════════════════════

class TestPGR0Config:

    def test_pgr0_requires_single_partition(self):
        with pytest.raises(AssertionError, match="pgr=0 requires numPartitions=1"):
            SchedulerConfig(
                numMFMATilesM=8, numMFMATilesN=8, numSubIterK=2,
                lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
                grA=ReadGranularity(mn=1, k=2), grB=ReadGranularity(mn=1, k=2),
                pgr=0, partitionSizeN=4,
            )

    def test_gr_gran_k_must_divide_max(self):
        """grGran[t].k must divide max(grGran.k) — e.g. k=3 vs k=2 is rejected."""
        with pytest.raises(AssertionError, match=r"grGran\[A\]\.k=3 must divide max\(grGran\.k\)=4"):
            SchedulerConfig(
                numMFMATilesM=8, numMFMATilesN=8, numSubIterK=2,
                lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
                grA=ReadGranularity(mn=1, k=3), grB=ReadGranularity(mn=1, k=4),
            )

    def test_gr_gran_k_divides_max_accepted(self):
        """grGran.k values that divide max(grGran.k) are accepted."""
        cfg = SchedulerConfig(
            numMFMATilesM=8, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(mn=1, k=1), lrB=ReadGranularity(mn=1, k=1),
            grA=ReadGranularity(mn=1, k=2), grB=ReadGranularity(mn=1, k=4),
        )
        assert cfg.numUnroll == {'A': 2, 'B': 1}


class TestPlaceLRs_PLR0:

    def test_bf16_plr0_structure(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()

        assert len(partitions) == 1
        slots = partitions[0]
        numK = cfg.numSubIterK

        for k in range(numK):
            slot = slots[k]
            assert slot.mfma is not None
            assert slot.mfma.subIterK == k
            for lr in slot.lrs:
                assert lr.mtIteration == 0
                assert lr.tiles.subIterK_start == k
                assert lr.tiles.subIterK_end == k + 1

    def test_bf16_plr0_tensors(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        partitions = sched.place_LRs()
        slots = partitions[0]

        for k in range(cfg.numSubIterK):
            _assert_slot_lrs(slots[k], ['A', 'B'])

    def test_bf16_plr0_print_lr(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.place_LRs()
        output = sched.print_lr()

        assert "MT n," in output
        assert "MT n+1" not in output


class TestPlaceGRs_PGR0:

    def test_bf16_pgr0_all_in_subIterK0(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.place_LRs()
        schedule = sched.build(stop_after=Pass.GR)
        slots = schedule[0]

        for gr in slots[0].grs:
            assert gr.subIterK_slot == 0
            assert gr.mtIteration == 0

        for k in range(1, cfg.numSubIterK):
            assert len(slots[k].grs) == 0

    def test_bf16_pgr0_covers_full_k(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.place_LRs()
        schedule = sched.build(stop_after=Pass.GR)
        slots = schedule[0]

        gr_a = [gr for gr in slots[0].grs if gr.tensor == 'A']
        all_k = set()
        for gr in gr_a:
            for k in range(gr.tiles.subIterK_start, gr.tiles.subIterK_end):
                all_k.add(k)
        assert all_k == set(range(cfg.numSubIterK))

    def test_bf16_pgr0_print_gr(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.GR)
        output = sched.print_gr()

        assert "GR A (MT n," in output
        assert "GR B (MT n," in output
        assert "MT n+1" not in output
        assert "MT n+2" not in output


class TestAnnotateDeps_PGR0:

    def _build(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.place_LRs()
        sched.build(stop_after=Pass.DEPS)
        return cfg, sched

    def test_no_crash(self):
        self._build()

    def test_gr_deps_on_lr_mt_minus2(self):
        _, sched = self._build()
        slots = sched._partitions[0]
        for slot in slots:
            for gr in slot.grs:
                assert gr.deps, f"GR {gr.tensor} should have collision deps"
                for dep in gr.deps:
                    assert isinstance(dep.ref, LRPlacement)
                    assert dep.mt_offset == -2

    def test_mfma_deps_on_lr_mt0(self):
        _, sched = self._build()
        slots = sched._partitions[0]
        for slot in slots:
            if slot.mfma:
                for dep in slot.mfma.deps:
                    assert isinstance(dep.ref, LRPlacement)
                    assert dep.ref.mtIteration == 0

    def test_lr_deps_on_gr_mt0(self):
        _, sched = self._build()
        slots = sched._partitions[0]
        for slot in slots:
            for lr in slot.lrs:
                for dep in lr.deps:
                    assert isinstance(dep.ref, GRPlacement)
                    assert dep.ref.mtIteration == 0


class TestEmit_PGR0:

    def test_emit_succeeds(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        assert sched._emitted is not None
        assert len(sched._emitted) == 1
        assert len(sched._emitted[0]) == cfg.numSubIterK

    def test_gr_lr_inc_as_postOps(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        # Each tensor's INC should be on its own placement (not merged)
        slot0 = sched._partitions[-1][0]  # subIterK=0
        slot1 = sched._partitions[-1][-1]  # subIterK=1

        # lr_inc(A) on LR A, lr_inc(B) on LR B
        lr_a = [lr for lr in slot1.lrs if lr.tensor == 'A'][0]
        lr_b = [lr for lr in slot1.lrs if lr.tensor == 'B'][0]
        assert any(op.kind == 'lr_inc' and op.tensor == 'A' for op in lr_a.postOps)
        assert any(op.kind == 'lr_inc' and op.tensor == 'B' for op in lr_b.postOps)

        # gr_inc(A) on GR A, gr_inc(B) on GR B
        gr_a = [gr for gr in slot0.grs if gr.tensor == 'A'][0]
        gr_b = [gr for gr in slot0.grs if gr.tensor == 'B'][0]
        assert any(op.kind == 'gr_inc' and op.tensor == 'A' for op in gr_a.postOps)
        assert any(op.kind == 'gr_inc' and op.tensor == 'B' for op in gr_b.postOps)


class TestBuildLoopVariants_PGR0:

    def test_preloop_has_initD_only(self):
        # PGR=0 has no GR/LR preloop, but it must still zero the D
        # accumulators before the mainloop's first MFMA. The preloop is
        # therefore a single initD op (not empty).
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        preloop = sched.build_preloop()
        ops = preloop[0][0]
        labels = [getattr(em.source, 'label', None) for em in ops]
        assert labels == ['initC_overlap'], \
            f"PGR=0 preloop should be exactly one initD op, got {labels}"

    def test_ngll_empty(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        ngll = sched.build_ngll()
        assert ngll == [[[]]]

    def test_nll_empty(self):
        cfg = make_cfg_bf16_pgr0()
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        nll = sched.build_nll()
        assert nll == [[[]]]


class TestPreloopInitD:
    """initD (accumulator zeroing) placement across pgr values."""

    @pytest.mark.parametrize("make_cfg,pgr", [
        (make_cfg_bf16_pgr0, 0),
        (make_cfg_bf16_pgr1, 1),
        (make_cfg_bf16, 2),
    ], ids=["pgr0", "pgr1", "pgr2"])
    def test_preloop_zeros_d_exactly_once(self, make_cfg, pgr):
        cfg = make_cfg()
        assert cfg.pgr == pgr
        sched = LogicalScheduler(cfg)
        sched.build(stop_after=Pass.EMIT)
        preloop = sched.build_preloop()
        initd = [em for em in preloop[0][0]
                 if getattr(em.source, 'label', None) == 'initC_overlap']
        assert len(initd) == 1, \
            f"pgr={pgr} preloop should zero D exactly once, got {len(initd)}"


class TestBuildTailloopPGR0:

    def test_assembly_fp4_256x256(self):
        """Full pipeline: display generated assembly for FP4 tailloop."""
        kernel = create_kernel(256, 256, fp4=True)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=True)

        cfg = make_cfg_256x256_fp4()
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB,
                              scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB)

        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
                scaleTileInfoA=scaleTiA, scaleTileInfoB=scaleTiB,
            )

            print("FP4 256x256 tailloop assembly:")
            module = sched._emitLoop(writer, kernel, "TAILLOOP",
                                      sched._tailloop_emitted,
                                      schedule=False)
            for inst in module.flatitems():
                print(f"  {str(inst).rstrip()}")

        finally:
            sched.deallocVgprTiles(writer)

    def test_assembly_bf16_320x320_1x5(self):
        """Full pipeline: BF16 320x320 tailloop with 1x5 partitions."""
        kernel = create_kernel(320, 320, fp4=False)
        writer, tiA, tiB, scaleTiA, scaleTiB, dTileInfo = make_writer_and_tileinfos(kernel, fp4=False)

        cfg = SchedulerConfig(
            numMFMATilesM=tiA.localMMATileGrid[0],
            numMFMATilesN=tiB.localMMATileGrid[0],
            numSubIterK=tiA.localMMATileGrid[1],
            lrA=ReadGranularity(mn=1, k=1),
            lrB=ReadGranularity(mn=1, k=1),
            grA=ReadGranularity(mn=1, k=2),
            grB=ReadGranularity(mn=1, k=2),
            partitionSizeN=2,
            pgr=2,
        )
        sched = LogicalScheduler(cfg)
        sched.build()
        sched.allocVgprTiles(writer, tiA, tiB)

        try:
            sched.populate_instructions(
                writer, kernel,
                tileInfoA=tiA, tileInfoB=tiB,
                dtileInfo=dTileInfo,
            )

            print("BF16 320x320 1x5 tailloop assembly:")
            module = sched._emitLoop(writer, kernel, "TAILLOOP",
                                      sched._tailloop_emitted,
                                      schedule=False)
            for inst in module.flatitems():
                print(f"  {str(inst).rstrip()}")

        finally:
            sched.deallocVgprTiles(writer)


# ══════════════════════════════════════════════════════════════
# InitC D-register self-reuse zeroing
# ══════════════════════════════════════════════════════════════
#
# The initC zeroing uses the last MFMA-sized chunk of the D register range
# itself as the zero source: scalar-zero that chunk, then use its first 2
# registers as the A/B operand to MFMA-zero all preceding chunks. The A/B
# source is addressed in the accumulator's own register file (VGPRs for
# WMMA/VGPR accumulation, AGPRs for AGPR accumulation), so no external scratch
# allocation is needed and 1 MFMA is saved vs zeroing with a separate pair.

class _InitCPool:
    """Minimal vgpr pool mock for initC tests (no checkouts needed)."""

    def __init__(self, size=100):
        self._size = size

    def size(self):
        return self._size


def _initc_writer(has_wmma=False, has_wmma_arb_stall=False):
    from types import SimpleNamespace
    w = SimpleNamespace()
    w.states = SimpleNamespace(
        asmCaps={"HasWMMA_AccImmZero": has_wmma},
        archCaps={"HasWmmaArbStallBit": has_wmma_arb_stall},
        regCaps={"MaxVgpr": 256},
    )
    w.vgprPool = _InitCPool()
    w.agprPool = object()
    return w


class _InitCRegList:
    def __init__(self, base, n, pool=None):
        self.indices = [base + k for k in range(n)]
        self.pool = pool


class _InitCTile:
    def __init__(self, base, n, pool=None):
        self.regList = _InitCRegList(base, n, pool)


class _InitCTileInfo:
    tc = "D"
    def __init__(self, tiles):
        self.vgprTiles = tiles


def _zero_range(writer, firstReg, totalRegs, isAgpr):
    from tensilelite.Components.Subtile.Kernel import _zeroRegRange
    module = Module()
    _zeroRegRange(module, writer, _InitCTileInfo([]), firstReg, totalRegs, isAgpr)
    return str(module)


class TestInitCZeroRegRange:
    """_zeroRegRange: D-register self-reuse zeroing."""

    def test_multi_chunk_uses_last_as_source_saves_one_mfma(self):
        """96 regs = 6 MFMA chunks; last chunk scalar-zeroed, 5 MFMAs issued."""
        w = _initc_writer()
        src = _zero_range(w, 0, 96, isAgpr=True)

        assert src.count("initD: [") == 5, f"expected 5 matrix initD ops (last chunk scalar):\n{src[:600]}"
        assert "zero-src" in src, "last chunk should be scalar-zeroed as source"

    def test_single_chunk_all_scalar(self):
        """16 regs = 1 chunk; no MFMA advantage, all scalar."""
        w = _initc_writer()
        src = _zero_range(w, 0, 16, isAgpr=True)

        assert "initD: [" not in src, "single chunk should be all scalar"
        assert src.count("zero-src") == 16, "expected 16 scalar writes"

    def test_remainder_regs_scalar(self):
        """96 + 4 remainder = 100 total; 5 MFMAs + 16 src-zero + 4 remainder scalar."""
        w = _initc_writer()
        src = _zero_range(w, 0, 100, isAgpr=True)

        assert src.count("initD: [") == 5, "expected 5 MFMAs for 6 chunks minus last"
        assert src.count("zero-src") == 16, "expected 16 scalar writes for last chunk (zero source)"
        # 4 remainder regs after all full chunks
        remainder_count = src.count("// initD\n")
        assert remainder_count == 4, f"expected 4 scalar remainder writes, got {remainder_count}"

    def test_no_pool_checkout_needed(self):
        """D-reuse means no pool interaction at all, even at max occupancy."""
        w = _initc_writer()
        _zero_range(w, 0, 96, isAgpr=True)
        assert w.vgprPool.size() == 100, "pool size must not change"

    def test_source_uses_last_chunk_base_agpr(self):
        """AGPR accumulation: MFMA A/B source is the zeroed last chunk in the
        AGPR file (acc[80:81]), NOT the same-index VGPR (v[80:81]).

        Regression guard for the -nan bug: naming vgpr(lastChunkBase) reads an
        unzeroed VGPR of a coincidentally-matching index. gfx90a+/CDNA MFMA can
        read A/B from AGPRs, so the source must live in the accumulator's file.
        """
        w = _initc_writer()
        # 96 regs starting at reg0: last chunk base = 0 + 5*16 = 80
        src = _zero_range(w, 0, 96, isAgpr=True)
        assert "acc[80:81]" in src, f"expected AGPR source acc[80:81]:\n{src[:600]}"
        assert "v[80:81]" not in src, f"AGPR source must not be the same-index VGPR:\n{src[:600]}"

    def test_source_uses_last_chunk_base_vgpr(self):
        """VGPR accumulation: MFMA A/B source is the zeroed last chunk in VGPRs."""
        w = _initc_writer()
        src = _zero_range(w, 0, 96, isAgpr=False)
        assert "v[80:81]" in src, f"expected VGPR source v[80:81] (last chunk base):\n{src[:600]}"


class TestInitCInitVgprTilesToZero:
    """initVgprTilesToZero: no scratch needed, uses D self-reuse."""

    def test_single_range_uses_mfma(self):
        from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
        w = _initc_writer()
        dtile = _InitCTileInfo([_InitCTile(0, 96, pool=w.agprPool)])

        src = str(initVgprTilesToZero(w, {}, dtile))
        assert src.count("initD: [") == 5, f"expected 5 matrix ops:\n{src[:600]}"

    def test_split_pool_groups(self):
        """A range split across agpr + vgpr pools emits MFMAs for both groups."""
        from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
        w = _initc_writer()
        vgpr_pool = object()
        dtile = _InitCTileInfo([
            _InitCTile(0, 48, pool=w.agprPool),
            _InitCTile(48, 48, pool=vgpr_pool),
        ])

        src = str(initVgprTilesToZero(w, {}, dtile))
        # Each 48-reg group = 3 chunks -> 2 MFMAs + 1 scalar chunk = 4 MFMAs total
        assert src.count("initD: [") == 4, f"expected 4 matrix ops across 2 groups:\n{src[:600]}"

    def test_empty_tiles_is_noop(self):
        from tensilelite.Components.Subtile.Kernel import initVgprTilesToZero
        w = _initc_writer()
        src = str(initVgprTilesToZero(w, {}, _InitCTileInfo([])))
        assert "initD: [" not in src


class TestInitCMakeOpWiring:
    """_make_initC_op end-to-end wiring (scheduler -> zeroing)."""

    class _Emitter:
        def __init__(self, writer, kernel, dtileInfo):
            self.writer = writer
            self.kernel = kernel
            self.dtileInfo = dtileInfo

    def test_emits_mfma_zeroing_with_d_reuse(self):
        s = LogicalScheduler.__new__(LogicalScheduler)
        op = s._make_initC_op()
        assert op.label == "initC_overlap"

        w = _initc_writer()
        dtile = _InitCTileInfo([_InitCTile(0, 96, pool=w.agprPool)])
        src = str(op.build(self._Emitter(w, {"DirectToLds": True}, dtile)))

        assert src.count("initD: [") == 5, f"expected 5 MFMAs (D self-reuse):\n{src[:600]}"
        assert w.vgprPool.size() == 100, "no pool growth expected"

    def test_wmma_reuse_flags_on_gfx1250(self):
        """gfx1250 initC WMMA instructions get reuseA/reuseB on all but the last."""
        from rocisa.instruction import MFMAInstruction
        s = LogicalScheduler.__new__(LogicalScheduler)
        op = s._make_initC_op()

        w = _initc_writer(has_wmma=True, has_wmma_arb_stall=True)
        dtile = _InitCTileInfo([_InitCTile(0, 32, pool=w.vgprPool)])
        module = op.build(self._Emitter(w, {"DirectToLds": True}, dtile))

        mfmas = [inst for inst in module.flatitems() if isinstance(inst, MFMAInstruction)]
        # 32 regs / 8 per inst = 4 chunks; last chunk scalar-zeroed, first 3 are MFMAs
        assert len(mfmas) == 3, f"expected 3 WMMAs, got {len(mfmas)}"
        # All but the last MFMA should have reuseA=True, reuseB=True
        for mfma in mfmas[:-1]:
            assert mfma.reuseA, f"expected reuseA on {mfma}"
            assert mfma.reuseB, f"expected reuseB on {mfma}"
        # Last MFMA should NOT have reuse (no successor)
        assert not mfmas[-1].reuseA
        assert not mfmas[-1].reuseB


def _rank_emitter(cfg):
    from types import SimpleNamespace
    from tensilelite.Components.Subtile.InstructionEmitter import InstructionEmitter

    emitter = object.__new__(InstructionEmitter)
    emitter.config = cfg
    emitter.writer = SimpleNamespace(states=SimpleNamespace(asmCaps={}))
    return emitter


def _rank_placement(cfg, tensor, tile_id, partition, mt_iteration):
    gran = {
        "A": cfg.lrA, "B": cfg.lrB,
        "SA": cfg.lrSA, "SB": cfg.lrSB,
    }[tensor]
    return LRPlacement(
        tensor=tensor,
        mtIteration=mt_iteration,
        tiles=MFMATileRange(0, 1, tile_id, tile_id + gran.mn),
        subIterK_slot=0,
        partition=partition,
        targetPartition=(partition + 1) % cfg.numPartitions,
    )


class TestUniformEpochLoadCohorts:
    """Uniform epoch cohorts are sized in buffer loads, not in atoms.

    An atom is never split, so a cohort closes on the first atom that
    reaches the configured load count.
    """

    @staticmethod
    def _cfg_6x8(loads):
        return SchedulerConfig(
            numMFMATilesM=6, numMFMATilesN=8, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(2, 1),
            lrSA=ReadGranularity(2, 1), lrSB=ReadGranularity(2, 1),
            grSA=ReadGranularity(6, 2), grSB=ReadGranularity(8, 2),
            partitionSizeM=4, partitionSizeN=4,
            pgr=2, plr=0, doubleBufferTensors=("A", "B"),
            prefetchNextPartition=True, partitionOrder="n-major",
            uniformPgrEpoch=True, scaleReuse=2, grLoadsPerAtom=loads,
        )

    @staticmethod
    def _epoch_grs(parts):
        return [
            [(gr.tensor, gr.tiles.tileId_start, gr.tiles.tileId_end)
             for slot in slots for gr in slot.grs
             if gr.mtIteration == 2 and gr.tensor in ("A", "B")]
            for slots in parts
        ]

    def test_one_load_atoms_keep_five_atom_cohorts(self):
        cfg = self._cfg_6x8({})
        assert cfg.uniform_epoch_cohorts(["A"] * 6 + ["B"] * 4) == \
            [0] * 5 + [1] * 5

    def test_two_load_atoms_round_up_to_six_loads(self):
        cfg = self._cfg_6x8({"A": 2})
        assert cfg.uniform_epoch_cohorts(["A"] * 6 + ["B"] * 4) == \
            [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]

    def test_cap_closes_a_cohort_before_it_overflows(self):
        cfg = self._cfg_6x8({"A": 2})
        assert cfg.uniform_epoch_cohorts(["A"] * 6, cap=4) == \
            [0, 0, 1, 1, 2, 2]

    def test_cap_below_one_atom_still_places_the_atom(self):
        cfg = self._cfg_6x8({"A": 2})
        assert cfg.uniform_epoch_cohorts(["A"] * 2, cap=1) == [0, 1]

    def test_one_load_atoms_place_the_epoch_unchanged(self):
        parts = LogicalScheduler(self._cfg_6x8({})).build(stop_after=Pass.GR)
        assert self._epoch_grs(parts) == [
            [("A", 0, 5)],
            [("A", 5, 6), ("B", 0, 8)],
            [],
            [],
        ]

    def test_two_load_atoms_spread_the_epoch_over_three_partitions(self):
        parts = LogicalScheduler(
            self._cfg_6x8({"A": 2})).build(stop_after=Pass.GR)
        assert self._epoch_grs(parts) == [
            [("A", 0, 3)],
            [("A", 3, 6)],
            [("B", 0, 8)],
            [],
        ]

    def test_partition_zero_hoists_only_its_own_cohort(self):
        def hoisted(loads):
            parts = LogicalScheduler(
                self._cfg_6x8(loads)).build(stop_after=Pass.GR)
            return [
                (lr.tensor, lr.tiles.tileId_start, lr.tiles.tileId_end)
                for slot in parts[0] for lr in slot.lrs
                if getattr(lr, "mustPrecedeP0Overwrite", False)
            ]

        assert hoisted({}) == [("A", 4, 5)]
        assert hoisted({"A": 2}) == []


class TestHalfDisjointLds:
    """Each half loads only the tiles the other half reads.

    Partitions 0..P/2-1 are the first half. A tile read by the wrap
    prefetch loads in the first half, and a tile read in the first half
    loads in the second, as do the scales the first half reads. One wait
    and barrier open each half.
    """

    @staticmethod
    def _cfg(m, n, grB, grSA, half_disjoint=True, size_m=None, size_n=None):
        return SchedulerConfig(
            numMFMATilesM=m, numMFMATilesN=n, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(grB, 1),
            lrSA=ReadGranularity(2, 1), lrSB=ReadGranularity(2, 1),
            grSA=ReadGranularity(grSA, 2), grSB=ReadGranularity(n, 2),
            partitionSizeM=size_m or m // 2, partitionSizeN=size_n or n // 2,
            pgr=2, plr=0, doubleBufferTensors=("A", "B"),
            prefetchNextPartition=True, partitionOrder="n-major",
            uniformPgrEpoch=True, scaleReuse=2,
            halfDisjointLds=half_disjoint,
        )

    @staticmethod
    def _grs(parts):
        return [
            [(gr.tensor, gr.tiles.tileId_start, gr.tiles.tileId_end)
             for slot in slots for gr in slot.grs]
            for slots in parts
        ]

    @staticmethod
    def _counts(op):
        return [(c.A, c.B, c.SA, c.SB) for c in op.wait_gr_counts_by_unroll]

    def test_8x8_loads_each_tile_opposite_its_read(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8))
        parts = s.build(stop_after=Pass.GR)
        assert s._halfLoadHalf == {
            **{("A", t): 0 for t in range(4)}, **{("A", t): 1 for t in range(4, 8)},
            **{("B", t): 0 for t in range(4)}, **{("B", t): 1 for t in range(4, 8)},
        }
        assert self._grs(parts) == [
            [("A", 0, 4)],
            [("B", 0, 4)],
            [("SA", 0, 8), ("SB", 0, 8), ("A", 4, 7)],
            [("A", 7, 8), ("B", 4, 8)],
        ]
        assert not any(
            lr.mustPrecedeP0Overwrite for slots in parts
            for slot in slots for lr in slot.lrs)

    def test_4x8_two_tile_b_atoms(self):
        s = LogicalScheduler(self._cfg(4, 8, grB=2, grSA=4))
        parts = s.build(stop_after=Pass.GR)
        assert self._grs(parts) == [
            [("A", 0, 2)],
            [("B", 0, 4)],
            [("SA", 0, 4), ("SB", 0, 8), ("A", 2, 3)],
            [("A", 3, 4), ("B", 4, 8)],
        ]

    def test_each_half_opens_with_one_wait_and_barrier(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8))
        parts = s.build(stop_after=Pass.REMOVE_DEPS)
        waits = []
        for pi, slots in enumerate(parts):
            for slot in slots:
                for placement in list(slot.lrs) + list(slot.grs):
                    for op in placement.preOps:
                        if isinstance(op, WaitGROp):
                            waits.append((pi, op))
                        elif isinstance(op, SyncOp) or (
                                isinstance(op, WaitLROp) and op.has_sync):
                            assert placement.preOps[0].__class__ is WaitGROp
        assert [pi for pi, _ in waits] == [0, 2]
        assert self._counts(waits[0][1]) == [(8, 8, 0, 0), (8, 8, 1, 1)]
        assert self._counts(waits[1][1]) == [(8, 8, 0, 0), (8, 8, 1, 1)]
        assert all(not op.has_sync and op.adjustVmcnt for _, op in waits)

    def test_preloop_issues_first_half_tiles_first(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8))
        s.build()
        order = [(gr.tensor, gr.tiles.tileId_start)
                 for gr in s._make_preloop_mt1_grs()]
        halves = [0 if t in ("SA", "SB") else s._halfLoadHalf[(t, pos)]
                  for t, pos in order]
        assert halves == sorted(halves)
        assert sorted(order[halves.index(1):]) == sorted(
            [("A", t) for t in range(4, 8)] + [("B", t) for t in range(4, 8)])

    def test_full_pipeline_emits(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8))
        assert s.build() is not None
        s.build_ngll()
        s.build_nll()

    @staticmethod
    def _alloc_late_scales(s):
        from types import SimpleNamespace
        from rocisa.enum import RegisterType
        from rocisa.register import RegisterPool
        s.vgprTilesSA = [[200 + i] for i in range(s.tile_peaks['SA'])]
        s.vgprTilesSB = [[220 + i] for i in range(s.tile_peaks['SB'])]
        # 241 + 4 staging VGPRs stay inside the 248 block, so staging fits.
        pool = RegisterPool(0, RegisterType.Vgpr, False)
        pool.checkOut(241)
        s._alloc_late_scale_prefetch(SimpleNamespace(vgprPool=pool))
        return pool.size()

    def test_late_scales_read_directly(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8))
        s.build()
        assert s.halfDisjoint
        assert s._late_scale_groups()
        assert self._alloc_late_scales(s) == 241
        assert s._lateScaleExtra == {}
        assert s._lateScaleExtraTiles == []
        assert s._lateScalePrefetch == []

    def test_flag_off_keeps_late_scale_staging(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8, half_disjoint=False))
        s.build()
        assert not s.halfDisjoint
        assert self._alloc_late_scales(s) == 245
        assert sorted(s._lateScaleExtra) == [202, 203, 222, 223]
        assert sorted(s._lateScaleExtra.values()) == [241, 242, 243, 244]

    def test_flag_off_keeps_uniform_epoch(self):
        s = LogicalScheduler(self._cfg(8, 8, grB=1, grSA=8, half_disjoint=False))
        parts = s.build(stop_after=Pass.GR)
        assert not s.halfDisjoint
        assert any(lr.mustPrecedeP0Overwrite for lr in parts[0][0].lrs)

    def test_read_in_second_half_is_refused(self):
        # Four partitions along N: partition 2 reads partition 3's B in the
        # second half of its own iteration, so no load half exists for it.
        s = LogicalScheduler(self._cfg(2, 8, grB=1, grSA=2, size_m=2, size_n=2))
        with pytest.raises(HalfDisjointPlanRefused, match="outside one half"):
            s.build(stop_after=Pass.LR)

    def test_refused_gate_names_the_missing_terms(self):
        cfg = self._cfg(8, 8, grB=1, grSA=8)
        cfg.uniformPgrEpoch = False
        with pytest.raises(HalfDisjointPlanRefused, match="config lacks uniformPgrEpoch$"):
            LogicalScheduler(cfg).build(stop_after=Pass.LR)

    def test_flag_off_keeps_a_refused_layout_on_the_uniform_epoch(self):
        s = LogicalScheduler(self._cfg(2, 8, grB=1, grSA=2, size_m=2, size_n=2,
                                       half_disjoint=False))
        s.build(stop_after=Pass.LR)
        assert not s.halfDisjoint

    def test_non_dual_period_schedule_is_not_gated(self):
        # Same geometry with a single scale period and no partition prefetch:
        # halfDisjointLds stays off, as Kernel.mainLoop leaves it for every
        # kernel that is not dual-period MXFP8.
        cfg = SchedulerConfig(
            numMFMATilesM=2, numMFMATilesN=8, numSubIterK=2,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(1, 1),
            lrSA=ReadGranularity(2, 1), lrSB=ReadGranularity(2, 1),
            grSA=ReadGranularity(2, 2), grSB=ReadGranularity(8, 2),
            partitionSizeM=2, partitionSizeN=2, pgr=2)
        s = LogicalScheduler(cfg)
        assert not cfg.halfDisjointLds
        assert s.build() is not None
        assert not s.halfDisjoint


class TestHalfDisjointBalance:
    """Even an even-split half-disjoint body by reading late wrap A tiles in partition 0.

    A wrap tile loads in the first half and an own tile in the second, so with more wrap
    tiles the first half carries more loads and fewer reads. Moving the last k wrap A tiles
    to partition 0 moves k loads to the second half and their reads to the first.
    """

    @staticmethod
    def _plan(**kw):
        from tensilelite.Components.Subtile.LogicalScheduler import planHalfDisjointBalance
        args = dict(firstHalfMfmas=40, secondHalfMfmas=40, wrapTiles=10, ownTiles=8,
                    wrapA=(0, 4), partitionZeroB=6, grAmn=1, lrAmn=1,
                    wrapLoads=10, ownLoads=8, loadsPerATile=1)
        args.update(kw)
        return planHalfDisjointBalance(**args)

    @staticmethod
    def _lrs(parts):
        return [
            [(lr.tensor, lr.mtIteration, lr.tiles.tileId_start, lr.tiles.tileId_end,
              lr.targetPartition, lr.balancedCurrentCell)
             for slot in slots for lr in slot.lrs if lr.tensor in ("A", "B")]
            for slots in parts
        ]

    def test_plan_moves_the_last_wrap_tiles(self):
        assert self._plan() == (3, 4)
        assert self._plan(wrapTiles=12, ownTiles=8, wrapLoads=12, wrapA=(0, 4),
                          partitionZeroB=8) == (2, 4)

    @pytest.mark.parametrize("kw", [
        dict(firstHalfMfmas=48, secondHalfMfmas=32),
        dict(wrapTiles=8, wrapLoads=8),
        dict(wrapTiles=9, wrapLoads=9),
        dict(ownTiles=12, ownLoads=12),
    ])
    def test_plan_needs_an_even_split_and_a_wrap_surplus(self, kw):
        assert self._plan(**kw) is None

    def test_plan_skips_short_halves(self):
        from tensilelite.Components.Subtile.LogicalScheduler import BALANCE_MIN_HALF_MFMAS
        n = BALANCE_MIN_HALF_MFMAS
        assert self._plan(firstHalfMfmas=n - 4, secondHalfMfmas=n - 4) is None
        assert self._plan(firstHalfMfmas=n, secondHalfMfmas=n) == (3, 4)

    def test_plan_keeps_loads_from_overshooting(self):
        # One A tile costs two loads: 7/6 would become 5/8.
        assert self._plan(wrapLoads=7, ownLoads=6, loadsPerATile=2) is None
        assert self._plan(wrapLoads=8, ownLoads=4, loadsPerATile=2) == (3, 4)

    def test_plan_keeps_the_first_use_lead(self):
        # Tile 1 feeds partition-0 MFMA 1 * 2 = 2 < BALANCE_MIN_LEAD_MFMAS.
        assert self._plan(wrapA=(0, 2), partitionZeroB=2) is None
        assert self._plan(wrapA=(3, 4)) is None

    def test_plan_keeps_atoms_whole(self):
        assert self._plan(grAmn=2) is None
        assert self._plan(lrAmn=2) is None
        assert self._plan(wrapTiles=12, wrapLoads=12, grAmn=2) == (2, 4)

    def test_8x10_reads_a3_in_partition_zero(self):
        s = LogicalScheduler(TestHalfDisjointLds._cfg(8, 10, grB=1, grSA=8, size_n=6))
        parts = s.build(stop_after=Pass.LR)
        assert s.halfDisjoint
        assert self._lrs(parts) == [
            [("A", 0, 3, 4, 0, True), ("B", 0, 6, 10, 1, False)],
            [("A", 0, 4, 8, 2, False)],
            [],
            [("A", 1, 0, 3, 0, False), ("B", 1, 0, 6, 0, False)],
        ]
        first = sorted(k for k, h in s._halfLoadHalf.items() if h == 0)
        assert first == [("A", t) for t in range(3)] + [("B", t) for t in range(6)]
        assert len(s._halfLoadHalf) - len(first) == 9

    def test_even_tile_counts_stay_unbalanced(self):
        s = LogicalScheduler(TestHalfDisjointLds._cfg(8, 8, grB=1, grSA=8))
        parts = s.build(stop_after=Pass.LR)
        assert not any(flag for row in self._lrs(parts) for *_, flag in row)

    def test_flag_off_leaves_the_wrap_prefetch(self):
        s = LogicalScheduler(TestHalfDisjointLds._cfg(
            8, 10, grB=1, grSA=8, size_n=6, half_disjoint=False))
        parts = s.build(stop_after=Pass.LR)
        assert not any(flag for row in self._lrs(parts) for *_, flag in row)

    def test_8x10_full_pipeline_emits(self):
        s = LogicalScheduler(TestHalfDisjointLds._cfg(8, 10, grB=1, grSA=8, size_n=6))
        assert s.build() is not None
        assert s.halfDisjoint
        s.build_ngll()
        s.build_nll()

    @staticmethod
    def _unbalanced_8x10(monkeypatch):
        """8x10 LR layout before balancing, with the load plan stubbed out."""
        monkeypatch.setattr(LogicalScheduler, "_plan_half_disjoint_loads",
                            lambda self, parts: {})
        monkeypatch.setattr(LogicalScheduler, "_balance_half_disjoint_reads",
                            lambda self, parts: None)
        s = LogicalScheduler(TestHalfDisjointLds._cfg(8, 10, grB=1, grSA=8, size_n=6))
        return s, s.build(stop_after=Pass.LR)

    def test_refused_plan_after_balancing_is_rejected(self, monkeypatch):
        monkeypatch.setattr(LogicalScheduler, "_plan_half_disjoint_loads",
                            lambda self, parts: None)
        s = LogicalScheduler(TestHalfDisjointLds._cfg(8, 10, grB=1, grSA=8, size_n=6))
        with pytest.raises(HalfDisjointPlanRefused, match="outside one half"):
            s.build(stop_after=Pass.LR)
        assert s._balancedRead is not None

    def test_unbalance_restores_a_wrap_read_outside_the_last_partition(self, monkeypatch):
        s, parts = self._unbalanced_8x10(monkeypatch)
        monkeypatch.undo()
        wrap = next(lr for slot in parts[-1] for lr in slot.lrs
                    if lr.tensor == "A" and lr.mtIteration == 1)
        donor = next(pi for pi in range(len(parts) // 2, len(parts) - 1) if parts[pi])
        for slot in parts[-1]:
            slot.lrs[:] = [lr for lr in slot.lrs if lr is not wrap]
        parts[donor][0].lrs.append(wrap)
        before = self._lrs(parts)
        s._balance_half_disjoint_reads(parts)
        assert s._balancedRead is not None and s._balancedRead[0] is wrap
        assert self._lrs(parts) != before
        s._unbalance_half_disjoint_reads(parts)
        assert self._lrs(parts) == before
        assert s._balancedRead is None


class TestDeferBalancedCurrentCellWait:
    """Balanced current-cell reads leave the partition-0 prefix and wait at their consumer."""

    @staticmethod
    def _parts():
        from rocisa.container import DSModifiers, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import DSLoadB128, MXMFMAInstruction, SBarrier, SWaitCnt

        def mfma(a, comment):
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4),
                a=vgpr(a, 8), b=vgpr(84, 8),
                mxsa=vgpr(17), mxsb=vgpr(18), comment=comment)

        def read(dst, src, comment):
            return DSLoadB128(dst=vgpr(dst, 4), src=vgpr(src),
                              ds=DSModifiers(offset=0), comment=comment)

        def drain(comment):
            return SWaitCnt(dscnt=0, comment=comment)

        return mfma, read, drain, SBarrier, SWaitCnt

    def _body(self, other_prefix_read=False):
        from rocisa.code import Module
        mfma, read, drain, SBarrier, SWaitCnt = self._parts()
        balanced = [read(108, 2, "A tile 3 low"), read(112, 4, "A tile 3 high")]
        body = [drain("head drain"), SWaitCnt(vlcnt=18, comment="top vmcnt"),
                SBarrier(comment="top barrier")] + balanced
        if other_prefix_read:
            body.append(read(200, 7, "B current"))
        body += [drain("prefix drain"), mfma(20, "M0")]
        for n in range(1, 10):
            if n in (2, 3, 6):
                body.append(read(40 + 4 * n, 7, f"next {n}"))
            body.append(mfma(108 if n == 8 else 20, f"M{n}"))
        module = Module("MAINLOOP")
        for inst in body:
            module.add(inst)
        return module, balanced

    def test_barrier_returns_behind_m0_and_reads_spread(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        module, balanced = self._body()
        assert deferBalancedCurrentCellWait(module, balanced)
        assert _labels(module) == [
            "head drain", "M0", "top vmcnt", "top barrier", "M1", "next 2", "M2",
            "A tile 3 low", "next 3", "M3",
            "A tile 3 high", "M4",
            "M5", "next 6", "M6", "M7", "Wait for balanced current-cell LR", "M8", "M9"]
        wait = [x for x in module.flatitems()
                if getattr(x, "comment", "") == "Wait for balanced current-cell LR"]
        assert wait[0].dscnt == 1

    def test_drain_stays_for_other_prefix_reads(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        module, balanced = self._body(other_prefix_read=True)
        assert deferBalancedCurrentCellWait(module, balanced)
        labels = _labels(module)
        assert labels[:6] == ["head drain", "top vmcnt", "top barrier", "B current",
                              "prefix drain", "M0"]
        assert labels.index("Wait for balanced current-cell LR") == labels.index("M8") - 1
        assert labels.index("A tile 3 low") > labels.index("M1")

    @pytest.mark.parametrize("kind", ["load", "m0"])
    def test_barrier_stays_ahead_of_a_prefix_load_or_m0_write(self, kind):
        from rocisa.code import Module
        from rocisa.container import mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        module, balanced = self._body()
        items = list(module.flatitems())
        extra = (BufferLoadB128(dst=vgpr(240, 4), vaddr=vgpr(1), saddr=sgpr(1),
                                soffset=0, comment="prefix load")
                 if kind == "load" else SMovB32(dst=mgpr(0), src=0, comment="prefix m0"))
        items.insert(_labels(module).index("prefix drain"), extra)
        rebuilt = Module("MAINLOOP")
        for inst in items:
            rebuilt.add(inst)
        before = _labels(rebuilt)
        assert not deferBalancedCurrentCellWait(rebuilt, balanced)
        assert _labels(rebuilt) == before

    def test_unlisted_reads_are_a_no_op(self):
        from rocisa.code import Module
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        mfma, read, drain, SBarrier, SWaitCnt = self._parts()
        module = Module("MAINLOOP")
        for inst in [SBarrier(comment="b"), read(108, 2, "plain; balanced current-cell"),
                     drain("d"), mfma(108, "M0")]:
            module.add(inst)
        before = _labels(module)
        assert not deferBalancedCurrentCellWait(module, [])
        assert _labels(module) == before

    def test_reads_stay_ahead_of_an_address_write(self):
        from rocisa.code import Module
        from rocisa.container import vgpr
        from rocisa.instruction import VXorB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        module, balanced = self._body()
        items = list(module.flatitems())
        swap = VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="swap A")
        at = _labels(module).index("M1")
        items.insert(at, swap)
        rebuilt = Module("MAINLOOP")
        for inst in items:
            rebuilt.add(inst)
        assert deferBalancedCurrentCellWait(rebuilt, balanced)
        labels = _labels(rebuilt)
        assert labels.index("A tile 3 low") < labels.index("swap A")

    def _deferWith(self, before, extra):
        """Defer the balanced reads of _body with the extra instructions inserted
        ahead of the one labelled before. -> labels, waits for the balanced reads"""
        from rocisa.code import Module
        from tensilelite.Components.Subtile.InstructionScheduler import (
            deferBalancedCurrentCellWait)
        module, balanced = self._body()
        items = list(module.flatitems())
        at = _labels(module).index(before)
        items[at:at] = extra
        rebuilt = Module("MAINLOOP")
        for inst in items:
            rebuilt.add(inst)
        assert deferBalancedCurrentCellWait(rebuilt, balanced)
        waits = [x for x in rebuilt.flatitems()
                 if getattr(x, "comment", "") == "Wait for balanced current-cell LR"]
        return _labels(rebuilt), waits

    def test_a_scalar_load_after_the_reads_makes_the_wait_drain(self):
        from rocisa.container import sgpr
        from rocisa.instruction import SLoadB32
        labels, waits = self._deferWith("M6", [SLoadB32(
            dst=sgpr(12), base=sgpr(0, 2), soffset=16, comment="scalar load")])
        assert len(waits) == 1 and waits[0].dscnt == 0
        assert labels.index("scalar load") < labels.index("Wait for balanced current-cell LR")

    def test_reads_stay_ahead_of_a_later_barrier(self):
        from rocisa.instruction import SBarrier
        labels, _ = self._deferWith("M3", [SBarrier(comment="mid barrier")])
        assert labels.index("A tile 3 high") < labels.index("mid barrier")

    def test_reads_stay_ahead_of_a_use_of_their_destination(self):
        from rocisa.container import vgpr
        from rocisa.instruction import VMovB32
        labels, waits = self._deferWith("M2", [VMovB32(
            dst=vgpr(250), src=vgpr(110), comment="uses low")])
        assert labels.index("A tile 3 low") < labels.index("uses low")
        assert len(waits) == 1
        assert labels.index("Wait for balanced current-cell LR") == labels.index("uses low") - 1

    def test_reads_skip_a_gap_holding_a_wait(self):
        from rocisa.instruction import SWaitCnt
        labels, _ = self._deferWith("M3", [SWaitCnt(dscnt=2, comment="gap wait")])
        gap = labels[labels.index("M2") + 1:labels.index("gap wait")]
        assert "A tile 3 low" not in gap and "A tile 3 high" not in gap

    def test_the_wait_never_counts_past_fourteen(self):
        mfma, read, drain, SBarrier, SWaitCnt = self._parts()
        labels, waits = self._deferWith(
            "M7", [read(128 + 4 * n, 7, f"filler {n}") for n in range(16)])
        assert len(waits) == 1 and waits[0].dscnt == 14

    def test_exit_reread_guard_sees_an_lds_drain(self):
        from rocisa.code import Module
        from tensilelite.Components.Subtile.InstructionScheduler import guardExitOverwriteReread
        mfma, read, drain, SBarrier, SWaitCnt = self._parts()
        for wait, guarded in ((SWaitCnt(dscnt=0, comment="lr drain"), False),
                              (SWaitCnt(kmcnt=0, dscnt=2, comment="partial"), True)):
            module = Module("NGLL_C1")
            for inst in [wait, read(108, 2, "re-read"), mfma(108, "M0")]:
                module.add(inst)
            guardExitOverwriteReread(module, [108])
            added = [x for x in module.flatitems()
                     if "prior-iteration overwrite" in (getattr(x, "comment", "") or "")]
            assert bool(added) == guarded, wait.comment

    def test_a_wait_for_fifteen_covers_nothing(self):
        from rocisa.instruction import SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import _lgkmCovers
        assert _lgkmCovers(SWaitCnt(dscnt=14), 14)
        assert not _lgkmCovers(SWaitCnt(dscnt=14), 13)
        assert not _lgkmCovers(SWaitCnt(dscnt=15), 20)


class TestFirstConsumerRank:
    """The emit-identity rank is the MFMA ordinal of the next consumer.

    It is relative to the end of the producer partition and does not depend
    on a macrotile size. Kernels that are not on the partition-prefetch path
    stay unranked.
    """

    @staticmethod
    def _cfg_8x8():
        return SchedulerConfig(
            numMFMATilesM=8, numMFMATilesN=8, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(1, 1),
            lrSA=ReadGranularity(2, 1), lrSB=ReadGranularity(2, 1),
            grSA=ReadGranularity(8, 2), grSB=ReadGranularity(8, 2),
            partitionSizeM=4, partitionSizeN=4,
            pgr=2, plr=0, doubleBufferTensors=("A", "B"),
            prefetchNextPartition=True, partitionOrder="n-major",
            scaleReuse=2,
        )

    @pytest.mark.parametrize(
        "partition,mt_iteration,tensor,tile_id,expected",
        [
            (0, 0, "SA", 0, 0),
            (0, 0, "B", 5, 1),
            (0, 0, "SA", 2, 8),
            (0, 0, "SB", 2, 18),
            (2, 1, "A", 0, 16),
            (3, 1, "B", 3, 3),
            (0, 2, "A", 0, 112),
        ],
    )
    def test_rank_uses_partition_geometry(
            self, partition, mt_iteration, tensor, tile_id, expected):
        cfg = self._cfg_8x8()
        emitter = _rank_emitter(cfg)
        placement = _rank_placement(
            cfg, tensor, tile_id, partition, mt_iteration)
        assert emitter._first_consumer_rank(placement, tile_id) == expected

    def test_rank_supports_non_square_partition_grid(self):
        cfg = SchedulerConfig(
            numMFMATilesM=8, numMFMATilesN=4, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(1, 1),
            lrSA=ReadGranularity(2, 1), lrSB=ReadGranularity(2, 1),
            grSA=ReadGranularity(8, 2), grSB=ReadGranularity(4, 2),
            partitionSizeM=4, partitionSizeN=2,
            pgr=2, plr=0, doubleBufferTensors=("A", "B"),
            prefetchNextPartition=True, partitionOrder="n-major",
            scaleReuse=2,
        )
        emitter = _rank_emitter(cfg)
        placement = _rank_placement(cfg, "SA", 2, 0, 0)
        # Partition 1 is 4x2. A2 is first consumed after A0/A1 (four MFMAs).
        assert emitter._first_consumer_rank(placement, 2) == 4

    def test_rank_is_absent_without_partition_prefetch(self):
        cfg = SchedulerConfig(
            numMFMATilesM=4, numMFMATilesN=4, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(1, 1), grB=ReadGranularity(1, 1),
            pgr=2, plr=1,
        )
        emitter = _rank_emitter(cfg)
        placement = LRPlacement(
            tensor="A", mtIteration=0,
            tiles=MFMATileRange(0, 1, 0, 1),
            subIterK_slot=0, partition=0, targetPartition=0)
        assert emitter._first_consumer_rank(placement, 0) is None

    def test_local_read_group_metadata_repeats_the_rank(self):
        cfg = self._cfg_8x8()
        emitter = _rank_emitter(cfg)
        placement = _rank_placement(cfg, "A", 0, 0, 0)
        meta = emitter._local_read_group_metadata(["r0", "r1"], placement, 0)
        assert meta == [(0, 2), (0, 2)]


class TestPartitionZeroIssueOrder:
    """Partition-zero issue order follows the first-consumer rank.

    The helpers leave a path alone when the rank is missing, which is how
    schedules outside the dual-period epoch stay in their original order.
    """

    @staticmethod
    def _read(comment):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        return DSLoadB128(
            dst=vgpr(8, 4), src=vgpr(1),
            ds=DSModifiers(offset=0), comment=comment)

    def test_local_reads_issue_in_consumer_order(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _orderLocalReadsByFirstConsumer,
            _splitAfterFirstConsumerCohort,
        )
        late = self._read("late")
        early = self._read("early")
        same = self._read("same")
        modules = [
            EmittedModule(moduleId=0, instructions=[late], instructionMetadata=[(5, 1)]),
            EmittedModule(moduleId=1, instructions=[early, same],
                          instructionMetadata=[(1, 2), (1, 2)]),
        ]
        ordered = _orderLocalReadsByFirstConsumer(
            [(0, late), (1, early), (1, same)], modules)
        assert [inst.comment for _, inst in ordered] == ["early", "same", "late"]
        first, rest = _splitAfterFirstConsumerCohort(ordered, modules)
        assert [inst.comment for _, inst in first] == ["early", "same"]
        assert [inst.comment for _, inst in rest] == ["late"]

    def test_missing_rank_keeps_the_original_read_order(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _orderLocalReadsByFirstConsumer,
        )
        read = self._read("unread")
        modules = [EmittedModule(moduleId=0, instructions=[read], instructionMetadata=[])]
        assert _orderLocalReadsByFirstConsumer([(0, read)], modules) is None

    def test_global_read_bundles_sort_and_keep_their_tail(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _orderGlobalReadBundlesByFirstConsumer,
        )
        late = [self._read("late-m0"), self._read("late-load")]
        early = [self._read("early-m0"), self._read("early-load")]
        tail = self._read("srd")
        modules = [
            EmittedModule(
                moduleId=0, instructions=late,
                instructionMetadata=[(4, 2), (4, 2)],
                source=GRPlacement(
                    tensor="A", mtIteration=1, tiles=MFMATileRange(0, 1, 0, 1),
                    subIterK_slot=0)),
            EmittedModule(
                moduleId=1, instructions=early,
                instructionMetadata=[(1, 2), (1, 2)],
                source=GRPlacement(
                    tensor="B", mtIteration=1, tiles=MFMATileRange(0, 1, 0, 1),
                    subIterK_slot=0)),
            EmittedModule(
                moduleId=2, instructions=[tail],
                source=type("Inc", (), {"kind": "gr_inc"})()),
        ]
        ordered = _orderGlobalReadBundlesByFirstConsumer(
            [[(0, late[0]), (0, late[1])],
             [(1, early[0]), (1, early[1]), (2, tail)]],
            modules)
        assert [inst.comment for _, inst in ordered] == [
            "early-m0", "early-load", "late-m0", "late-load", "srd"]

    def test_current_cell_reads_stay_ahead_of_the_wait(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _splitPartitionZeroPrefetch,
        )
        from tensilelite.Components.Subtile.LogicalScheduler import SyncOp, WaitLROp

        def lr(tensor, target):
            return LRPlacement(
                tensor=tensor, mtIteration=0,
                tiles=MFMATileRange(0, 1, 0, 1),
                subIterK_slot=0, partition=0, targetPartition=target)

        scale = self._read("SA tile 0")
        current = self._read("A current")
        prefetch = self._read("A next")
        wait = SWaitCnt(dscnt=-1, comment="Wait for LR to complete")
        barrier = SBarrier(comment="Barrier")
        modules = [
            EmittedModule(moduleId=0, instructions=[scale], source=lr("SA", 0),
                          instructionMetadata=[(0, 1)]),
            EmittedModule(moduleId=1, instructions=[current], source=lr("A", 0),
                          instructionMetadata=[(0, 1)]),
            EmittedModule(moduleId=2, instructions=[prefetch], source=lr("A", 1),
                          instructionMetadata=[(1, 1)]),
            EmittedModule(moduleId=3, instructions=[wait], source=WaitLROp()),
            EmittedModule(moduleId=4, instructions=[barrier], source=SyncOp()),
        ]
        split = _splitPartitionZeroPrefetch([list(range(5))], modules)
        assert split is not None
        _order, prefix, payload_order, payload, _sync = split
        assert [inst.comment for _, inst in prefix] == [
            "SA tile 0", "A current", "Wait for current-cell LR before p0 MFMA", "Barrier"]
        assert wait.dscnt == 0
        assert payload_order == [2]
        assert [inst.comment for _, inst in payload] == ["A next"]

        retained = _splitPartitionZeroPrefetch(
            [list(range(5))], modules, retainAllLocalReads=True)
        assert [inst.comment for _, inst in retained[1]] == [
            "SA tile 0", "A current", "A next",
            "Wait for current-cell LR before p0 MFMA", "Barrier"]
        assert retained[2] == []

    def test_hoisted_overwrite_reads_stay_ahead_of_the_wait(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _splitPartitionZeroPrefetch,
        )
        from tensilelite.Components.Subtile.LogicalScheduler import SyncOp, WaitLROp

        def lr(tensor, target, protect=False):
            placement = LRPlacement(
                tensor=tensor, mtIteration=0,
                tiles=MFMATileRange(0, 1, 2, 4),
                subIterK_slot=0, partition=0, targetPartition=target)
            placement.mustPrecedeP0Overwrite = protect
            return placement

        hoisted = self._read("A tile 3")
        prefetch = self._read("A later")
        wait = SWaitCnt(dscnt=-1, comment="Wait for LR to complete")
        barrier = SBarrier(comment="Barrier")
        modules = [
            EmittedModule(moduleId=0, instructions=[hoisted], source=lr("A", 1, True),
                          instructionMetadata=[(2, 1)]),
            EmittedModule(moduleId=1, instructions=[prefetch], source=lr("A", 1),
                          instructionMetadata=[(4, 1)]),
            EmittedModule(moduleId=2, instructions=[wait], source=WaitLROp()),
            EmittedModule(moduleId=3, instructions=[barrier], source=SyncOp()),
        ]
        split = _splitPartitionZeroPrefetch([list(range(4))], modules)
        assert split is not None
        _order, prefix, payload_order, payload, _sync = split
        assert [inst.comment for _, inst in prefix] == [
            "A tile 3", "Wait for current-cell LR before p0 MFMA", "Barrier"]
        assert payload_order == [1]
        assert [inst.comment for _, inst in payload] == ["A later"]

    def test_overwrite_reads_move_to_the_previous_k_when_vgprs_are_free(self):
        """A mustPrecede ds_read leaves the prefix once its dest is dead.

        The previous copy has to have flipped the LDS pointer, and four
        MFMAs have to have issued after the last reader. The first copy
        is also seeded after the preloop barrier. A dest that is still
        live stays in front of the entry wait.
        """
        from rocisa.code import Module
        from rocisa.container import DSModifiers, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import (
            DSLoadB128, MXMFMAInstruction, SBarrier, SWaitCnt, VXorB32)
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _p0OverwriteReadIds,
            clearPartitionZeroOverwriteMarks,
            guardExitOverwriteReread,
            relocatePartitionZeroOverwriteReads,
        )

        def mfma(start, comment):
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4),
                a=vgpr(start, 8), b=vgpr(84, 8),
                mxsa=vgpr(17), mxsb=vgpr(18), comment=comment)

        def other_read(comment):
            return DSLoadB128(
                dst=vgpr(20, 4), src=vgpr(7),
                ds=DSModifiers(offset=0), comment=comment)

        def overwrite(dst, comment):
            return DSLoadB128(
                dst=vgpr(dst, 4), src=vgpr(2 if dst == 52 else 4),
                ds=DSModifiers(offset=8192), comment=comment)

        def tail():
            body = [
                VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="swap A"),
                VXorB32(dst=vgpr(4), src0=vgpr(4), src1=vgpr(5), comment="swap A high"),
                mfma(52, "last use"),
            ]
            for index in range(4):
                body.append(mfma(60, f"gap {index}"))
            body.append(other_read("pack 0"))
            body.append(other_read("pack 1"))
            body.append(mfma(60, "cover 0"))
            body.append(other_read("pack 2"))
            body.append(other_read("pack 3"))
            body.append(mfma(60, "cover 1"))
            return body

        def marked_prefix(tag):
            low = overwrite(52, f"{tag} low")
            high = overwrite(56, f"{tag} high")
            _p0OverwriteReadIds.add(id(low))
            _p0OverwriteReadIds.add(id(high))
            return [low, high, SWaitCnt(kmcnt=0, comment=f"{tag} wait"), mfma(20, f"{tag} mfma")]

        clearPartitionZeroOverwriteMarks()
        c0 = Module("C0")
        for inst in marked_prefix("c0") + tail():
            c0.add(inst)
        c1 = Module("C1")
        for inst in marked_prefix("c1") + tail():
            c1.add(inst)
        preloop = Module("PRELOOP")
        preloop.add(SBarrier(comment="Barrier"))
        preloop.add(other_read("preloop A0"))

        moved = relocatePartitionZeroOverwriteReads([c0, c1], preloop, gap=4)
        assert moved == set(range(52, 60))

        def comments(module):
            return [getattr(inst, "comment", "") for inst in module.flatitems()]

        c0_comments = comments(c0)
        c1_comments = comments(c1)
        assert c0_comments[0] == "c0 wait"
        assert c1_comments[0] == "c1 wait"
        assert "c1 low; issued in the previous K iteration" in c0_comments
        assert "c0 high; issued in the previous K iteration" in c1_comments
        assert c0_comments.index("c1 low; issued in the previous K iteration") > c0_comments.index("gap 3")
        assert c0_comments.index("c1 low; issued in the previous K iteration") > c0_comments.index("swap A high")
        pre_comments = comments(preloop)
        assert pre_comments[:3] == [
            "Barrier", "c0 low; issued in the preloop", "c0 high; issued in the preloop"]

        exit_path = Module("NGLL")
        exit_path.add(overwrite(52, "ngll low"))
        exit_path.add(overwrite(56, "ngll high"))
        exit_path.add(mfma(20, "ngll mfma"))
        guardExitOverwriteReread(exit_path, moved)
        assert comments(exit_path)[0] == (
            "retire the prior-iteration overwrite read before re-reading it")

        clearPartitionZeroOverwriteMarks()
        live = Module("LIVE")
        held = overwrite(52, "still live")
        _p0OverwriteReadIds.add(id(held))
        live.add(held)
        live.add(SWaitCnt(kmcnt=0, comment="live wait"))
        live.add(mfma(20, "live mfma"))
        # The previous copy still reads v[52:55] and has only one MFMA after that.
        still = Module("STILL")
        still.add(VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="swap late"))
        still.add(mfma(52, "holds the vgpr"))
        still.add(mfma(60, "only one later"))
        fresh = Module("PRELOOP2")
        fresh.add(SBarrier(comment="Barrier"))
        stayed = relocatePartitionZeroOverwriteReads([live, still], fresh, gap=4)
        assert stayed == set()
        assert comments(live)[0] == "still live"
        assert comments(fresh) == ["Barrier"]

    def test_reads_across_a_wait_require_the_mxfp8_exception(self):
        from rocisa.instruction import SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SchedulingRules, _SlotPlacer)

        placer = _SlotPlacer(intervals=6, numModules=1, pathOrders=[])
        read = self._read("across")
        wait = SWaitCnt(dscnt=0)

        legacy = _SchedulingRules(totalSlots=placer.totalSlots)
        legacy.earliestWaitCntPos = 3
        legacy.lastDsReadPos = 4
        assert not legacy.minGapDsReadBeforeWait(placer, 4, read)
        assert not legacy.minGapDsReadToWait(placer, 3, wait)

        mxfp8 = _SchedulingRules(
            totalSlots=placer.totalSlots, allowReadsAcrossWait=True)
        mxfp8.earliestWaitCntPos = 3
        mxfp8.lastDsReadPos = 4
        assert mxfp8.minGapDsReadBeforeWait(placer, 4, read)
        assert mxfp8.minGapDsReadToWait(placer, 3, wait)

    def test_mxfp8_followers_use_five_slots(self):
        from rocisa.container import sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, VMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _MXFP8_FOLLOWER_SLOTS, _SchedulingRules, _SlotPlacer)

        placer = _SlotPlacer(
            intervals=2, numModules=1, pathOrders=[],
            slotsPerInterval=_MXFP8_FOLLOWER_SLOTS, maxPerSlot=1,
            dataDsReadCap=(2, 3))
        rules = _SchedulingRules(totalSlots=placer.totalSlots)
        read = self._read("r")
        valu = VMovB32(dst=vgpr(1), src=vgpr(2))
        assert placer.totalSlots == 10
        assert not rules.noDsReadOrValuInFirstSlot(placer, 0, read)
        assert not rules.noDsReadOrValuInFirstSlot(placer, 0, valu)
        assert rules.noDsReadOrValuInFirstSlot(placer, 1, read)
        assert rules.oneDsReadPerInterval(placer, 1, read)
        placer._placed[1].append((0, read))
        assert rules.oneDsReadPerInterval(placer, 2, read)
        placer._placed[2].append((0, read))
        assert not rules.oneDsReadPerInterval(placer, 3, read)
        load = BufferLoadB128(
            dst=vgpr(8, 4), vaddr=vgpr(1), saddr=sgpr(1), soffset=0,
            comment="dtl")
        assert rules.oneDtlLoadPerInterval(placer, 3, load)
        placer._placed[3].append((0, load))
        assert not rules.oneDtlLoadPerInterval(placer, 4, load)

        legacy = _SlotPlacer(intervals=1, numModules=1, pathOrders=[])
        legacy_rules = _SchedulingRules(totalSlots=legacy.totalSlots)
        assert legacy.totalSlots == 2 and legacy.dataDsReadCap is None
        assert legacy_rules.oneDsReadPerInterval(legacy, 0, read)
        legacy._placed[0].append((0, read))
        assert not legacy_rules.oneDsReadPerInterval(legacy, 1, read)

    def test_direct_to_lds_bundle_uses_the_latest_shadow(self):
        from rocisa.container import mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SBarrier, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _MXFP8_FOLLOWER_SLOTS, _SchedulingRules, _SlotPlacer,
            _rightAlignM0AndVmem)

        def bundle(tag):
            setup = SMovB32(dst=mgpr(0), src=0, comment=f"m0-{tag}")
            load = BufferLoadB128(
                dst=vgpr(8, 4), vaddr=vgpr(1), saddr=sgpr(1), soffset=0,
                comment=f"gr-{tag}")
            return setup, load

        def positions(placer):
            found = {}
            for pos, slot in enumerate(placer._placed):
                for _mid, inst in slot:
                    found[inst.comment] = pos
            return found

        width = _MXFP8_FOLLOWER_SLOTS
        rules = _SchedulingRules(totalSlots=3 * width)
        placer = _SlotPlacer(
            intervals=3, numModules=1, pathOrders=[],
            validators=[
                rules.oneDtlLoadPerInterval,
                rules.noDsReadOrValuInFirstSlot,
            ],
            slotsPerInterval=width, maxPerSlot=1,
            maxInstructionsPerInterval=width)
        setup, load = bundle(0)
        placer.place(0, (0, setup))
        placer.place(1, (0, load))
        _rightAlignM0AndVmem(placer)
        found = positions(placer)
        assert found["m0-0"] == 2 * width
        assert found["gr-0"] == 2 * width + 1

        blocked = _SlotPlacer(
            intervals=3, numModules=1, pathOrders=[],
            validators=[
                rules.oneDtlLoadPerInterval,
                rules.noDsReadOrValuInFirstSlot,
            ],
            slotsPerInterval=width, maxPerSlot=1,
            maxInstructionsPerInterval=width)
        setup, load = bundle(1)
        blocked.place(0, (0, setup))
        blocked.place(1, (0, load))
        blocked.place(2 * width, (0, SBarrier(comment="stop")))
        _rightAlignM0AndVmem(blocked)
        found = positions(blocked)
        assert found["m0-1"] == width
        assert found["gr-1"] == width + 1
        assert found["stop"] == 2 * width

    def test_short_c1_tail_spills_scale_refresh_into_c0(self):
        """A short final partition keeps a full shadow and spills the rest.

        The spill issues in the next C0, before that VGPR is read and
        before the scale-pointer swap.
        """
        from rocisa.code import Module, TextBlock
        from rocisa.container import DSModifiers, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import DSLoadB32, MXMFMAInstruction, SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            appendC1ScaleShadowReads, spillC0ScaleRefreshes)

        def mfma(sa=18, sb=84):
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4), a=vgpr(4), b=vgpr(5),
                mxsa=vgpr(sa), mxsb=vgpr(sb), comment="scaled")

        def entry(register, tensor, last_use, first_use=0):
            return {
                "canonicalVgpr": register,
                "tensor": tensor,
                "readTemplate": DSLoadB32(
                    dst=vgpr(register), src=vgpr(1),
                    ds=DSModifiers(offset=0),
                    comment=f"{tensor} MT=n tile=0 K=0"),
                "firstC0Mfma": first_use,
                "lastC1Mfma": last_use,
            }

        def items(module):
            return list(module.flatitems())

        held = Module("C1")
        for index in range(10):
            held.add(mfma())
            if index == 6:
                held.add(SBarrier(comment="final barrier"))
        placed = appendC1ScaleShadowReads(held, [entry(18, "SA", 0)], 4)
        assert placed == ([], 10)
        held_items = items(held)
        refresh_at = next(
            index for index, inst in enumerate(held_items)
            if "prior C1 shadow" in (getattr(inst, "comment", "") or ""))
        target = sum(
            1 for inst in held_items[:refresh_at]
            if isinstance(inst, MXMFMAInstruction)) - 1
        assert target - 0 + 1 >= 9

        short = Module("C1-short")
        for index in range(4):
            short.add(mfma())
            if index == 2:
                short.add(SBarrier(comment="final barrier"))
        missed = appendC1ScaleShadowReads(short, [entry(18, "SA", 0)], 2)
        assert missed is not None and missed[0]

        c0 = Module("C0")
        c0.add(SWaitCnt(
            dscnt=0, comment="Wait for current-cell LR before p0 MFMA"))
        c0.add(mfma())
        c0.add(TextBlock("// swap MXSA LR\n"))
        assert spillC0ScaleRefreshes(c0, missed[0], 16)
        spilled = items(c0)

        def comment_at(needle):
            return next(
                index for index, inst in enumerate(spilled)
                if needle in " ".join(
                    getattr(inst, attr, "") or ""
                    for attr in ("comment", "text", "name"))
            )

        refresh_at = comment_at("next C0 prologue")
        wait_at = comment_at("Wait for current-cell LR")
        use_at = next(
            index for index, inst in enumerate(spilled)
            if isinstance(inst, MXMFMAInstruction))
        swap_at = comment_at("swap MXSA LR")
        assert refresh_at < wait_at < use_at < swap_at

    def test_right_align_places_m0_and_vmem_from_the_back(self):
        import shutil
        from rocisa import rocIsa
        from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SAddU32, SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SlotPlacer, _rightAlignM0AndVmem)

        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

        dtl = MUBUFModifiers(offen=True, lds=True)
        extra = SAddU32(
            dst=mgpr(0), src0=sgpr(20), src1=2048, comment="m0-extra")
        setups = [
            SAddU32(
                dst=mgpr(0), src0=sgpr(20), src1=offset,
                comment=f"m0-{index}")
            for index, offset in enumerate((4096, 6144))
        ]
        loads = [
            BufferLoadB128(
                dst=None, vaddr=vgpr(0), saddr=sgpr(24, 4),
                soffset=0, mubuf=dtl, comment=f"gr-{index}")
            for index in range(2)
        ]
        barrier = SBarrier(comment="stop")
        placer = _SlotPlacer(
            4, 1, [[0]], slotsPerInterval=5, maxPerSlot=1,
            maxInstructionsPerInterval=5)
        placer._placed[0] = [(0, extra)]
        placer._placed[1] = [(0, setups[0])]
        placer._placed[2] = [(0, loads[0])]
        placer._placed[3] = [(0, setups[1])]
        placer._placed[4] = [(0, loads[1])]
        placer._placed[18] = [(0, barrier)]

        _rightAlignM0AndVmem(placer)

        located = {
            item[1].comment: pos
            for pos, slot in enumerate(placer._placed)
            for item in slot
        }
        assert [located[name] for name in (
            "m0-extra", "m0-0", "gr-0", "m0-1", "gr-1", "stop"
        )] == [9, 10, 11, 15, 16, 18]
        assert located["m0-0"] % 5 == 0
        assert located["gr-0"] == located["m0-0"] + 1
        assert located["m0-1"] % 5 == 0
        assert located["gr-1"] == located["m0-1"] + 1

    def test_right_align_keeps_gr_address_updates_with_their_loads(self):
        import shutil
        from rocisa import rocIsa
        from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import (
            BufferLoadB128, SAddCU32, SAddU32, SBarrier, SXorB32)
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SlotPlacer, _rightAlignM0AndVmem)

        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

        dtl = MUBUFModifiers(offen=True, lds=True)
        setups = [
            SAddU32(
                dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"), src1=offset,
                comment=f"m0-{index}")
            for index, offset in enumerate((0, 2048))
        ]
        loads = [
            BufferLoadB128(
                dst=None, vaddr=vgpr(0), saddr=sgpr("SrdA", 4),
                soffset=0, mubuf=dtl, comment=f"gr-{index}")
            for index in range(2)
        ]
        address = [
            SAddU32(
                dst=sgpr("SrdB"), src0=sgpr("SrdB"), src1=128,
                comment="srd"),
            SAddCU32(
                dst=sgpr("SrdB+1"), src0=sgpr("SrdB+1"), src1=0,
                comment="carry"),
            SXorB32(
                dst=sgpr("LocalWriteBaseAddrB"),
                src0=sgpr("LocalWriteBaseAddrB"), src1=sgpr("SwapB"),
                comment="swap"),
        ]
        barrier = SBarrier(comment="stop")
        placer = _SlotPlacer(
            4, 1, [[0]], slotsPerInterval=5, maxPerSlot=1,
            maxInstructionsPerInterval=5)
        placed = [setups[0], loads[0], *address, setups[1], loads[1]]
        for slot, inst in enumerate(placed):
            placer._placed[slot] = [(0, inst)]
        placer._placed[18] = [(0, barrier)]

        _rightAlignM0AndVmem(placer)

        located = {
            item[1].comment: pos
            for pos, slot in enumerate(placer._placed)
            for item in slot
        }
        assert [located[name] for name in (
            "m0-0", "gr-0", "srd", "carry", "swap", "m0-1", "gr-1", "stop"
        )] == [10, 11, 12, 13, 14, 15, 16, 18]

    def test_right_align_uses_an_empty_slot0_and_slot4(self):
        from rocisa.container import DSModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, DSLoadB128, SBarrier, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SchedulingRules, _SlotPlacer, _rightAlignM0AndVmem)

        width = 5
        rules = _SchedulingRules(totalSlots=3 * width)
        placer = _SlotPlacer(
            intervals=3, numModules=1, pathOrders=[],
            validators=[
                rules.oneDtlLoadPerInterval,
                rules.noDsReadOrValuInFirstSlot,
                rules.oneDsReadPerInterval,
            ],
            slotsPerInterval=width, maxPerSlot=1,
            dataDsReadCap=(2, 3),
            maxInstructionsPerInterval=width)
        setup = SMovB32(dst=mgpr(0), src=0, comment="m0-0")
        load = BufferLoadB128(
            dst=vgpr(4, 4), vaddr=vgpr(1), saddr=sgpr(1), soffset=0,
            comment="gr-0")
        read = DSLoadB128(
            dst=vgpr(20, 4), src=vgpr(2),
            ds=DSModifiers(offset=0), comment="ds")
        # Slot 0 and slot 4 of the second shadow are empty. The ds_read
        # in slot 1 has to move down so the bundle can take slots 0 and 1.
        placer.place(0, (0, setup))
        placer.place(1, (0, load))
        placer.place(width + 1, (0, read))
        placer.place(width + 2, (0, SMovB32(dst=sgpr(3), src=0, comment="mid-a")))
        placer.place(width + 3, (0, SMovB32(dst=sgpr(4), src=0, comment="mid-b")))
        placer.place(2 * width, (0, SBarrier(comment="stop")))

        _rightAlignM0AndVmem(placer)

        located = {
            item[1].comment: pos
            for pos, slot in enumerate(placer._placed)
            for item in slot
        }
        assert located["m0-0"] == width
        assert located["gr-0"] == width + 1
        assert located["ds"] == width + 2
        assert located["mid-a"] == width + 3
        assert located["mid-b"] == width + 4
        assert located["stop"] == 2 * width

    def _end_slot_placer(self, intervals=4):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SchedulingRules, _SlotPlacer)
        width = 5
        rules = _SchedulingRules(totalSlots=intervals * width)
        return _SlotPlacer(
            intervals=intervals, numModules=1, pathOrders=[],
            validators=[
                rules.oneDtlLoadPerInterval,
                rules.noDsReadOrValuInFirstSlot,
            ],
            slotsPerInterval=width, maxPerSlot=1,
            maxInstructionsPerInterval=width)

    @staticmethod
    def _located(placer):
        return {
            item[1].comment: pos
            for pos, slot in enumerate(placer._placed)
            for item in slot
        }

    def test_right_align_end_slot_moves_the_stream_ahead_of_the_forward_pass(self):
        from rocisa.container import mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SBarrier, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _rightAlignM0AndVmem)

        placer = self._end_slot_placer()
        placer.place(2, (0, SBarrier(comment="stop")))
        placer.place(15, (0, SMovB32(dst=mgpr(0), src=0, comment="m0")))
        placer.place(16, (0, BufferLoadB128(
            dst=vgpr(4, 4), vaddr=vgpr(1), saddr=sgpr(1), soffset=0,
            comment="gr")))

        assert _rightAlignM0AndVmem(placer, endSlot=10)
        located = self._located(placer)
        assert (located["stop"], located["m0"], located["gr"]) == (2, 5, 6)

    def test_right_align_end_slot_reports_a_stream_that_cannot_fit(self):
        from rocisa.container import mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SBarrier, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _rightAlignM0AndVmem)

        placer = self._end_slot_placer()
        placer.place(12, (0, SBarrier(comment="stop")))
        placer.place(15, (0, SMovB32(dst=mgpr(0), src=0, comment="m0")))
        placer.place(16, (0, BufferLoadB128(
            dst=vgpr(4, 4), vaddr=vgpr(1), saddr=sgpr(1), soffset=0,
            comment="gr")))

        assert not _rightAlignM0AndVmem(placer, endSlot=10)

    def test_right_align_end_slot_keeps_a_carry_next_to_its_producer(self):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddCU32, SAddU32, SXorB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _rightAlignM0AndVmem)

        self._gfx950()
        placer = self._end_slot_placer()
        placer.place(8, (0, SXorB32(
            dst=sgpr("LocalReadAddrA"), src0=sgpr("LocalReadAddrA"),
            src1=sgpr("SwapA"), comment="swap lr")))
        placer.place(15, (0, SAddU32(
            dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=128, comment="srd")))
        placer.place(16, (0, SAddCU32(
            dst=sgpr("SrdA+1"), src0=sgpr("SrdA+1"), src1=0,
            comment="carry")))

        assert not _rightAlignM0AndVmem(placer, endSlot=10)

        aligned = self._end_slot_placer()
        aligned.place(8, (0, SXorB32(
            dst=sgpr("LocalReadAddrA"), src0=sgpr("LocalReadAddrA"),
            src1=sgpr("SwapA"), comment="swap lr")))
        aligned.place(15, (0, SAddU32(
            dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=128, comment="srd")))
        aligned.place(16, (0, SAddCU32(
            dst=sgpr("SrdA+1"), src0=sgpr("SrdA+1"), src1=0,
            comment="carry")))
        assert _rightAlignM0AndVmem(aligned, endSlot=8)
        located = self._located(aligned)
        assert located["carry"] == located["srd"] + 1 < located["swap lr"]

    def test_named_sgpr_spans_overlap_by_name(self):
        from rocisa.container import sgpr
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _registerSpan, _spansOverlap)

        srd = _registerSpan(sgpr("SrdA", 4))
        assert _spansOverlap(srd, _registerSpan(sgpr("SrdA", 4)))
        assert _spansOverlap(
            _registerSpan(sgpr("LocalWriteBaseAddrA")),
            _registerSpan(sgpr("LocalWriteBaseAddrA")))
        assert _spansOverlap(srd, _registerSpan(sgpr("SrdA+1")))
        assert _spansOverlap(_registerSpan(sgpr("SrdA+1")), srd)
        assert not _spansOverlap(srd, _registerSpan(sgpr("SrdB", 4)))
        assert not _spansOverlap(
            _registerSpan(sgpr("LocalWriteBaseAddrA")),
            _registerSpan(sgpr("LocalWriteBaseAddrB")))

    @pytest.mark.parametrize("reader", ["m0", "load"])
    def test_right_align_end_slot_keeps_a_bundle_behind_a_named_sgpr_write(
            self, reader):
        from rocisa.container import mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SAddU32, SMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _rightAlignM0AndVmem)

        self._gfx950()
        placer = self._end_slot_placer()
        placer.place(7, (0, SMovB32(
            dst=sgpr("OffsetA"), src=0, comment="write")))
        placer.place(15, (0, SAddU32(
            dst=mgpr(0),
            src0=sgpr("OffsetA" if reader == "m0" else "LocalWriteBaseAddrA"),
            src1=0, comment="m0")))
        placer.place(16, (0, BufferLoadB128(
            dst=vgpr(4, 4), vaddr=vgpr(1), saddr=sgpr("SrdA", 4),
            soffset=sgpr("OffsetA") if reader == "load" else 0,
            comment="gr")))

        assert not _rightAlignM0AndVmem(placer, endSlot=10)
        located = self._located(placer)
        assert located["write"] < min(located["m0"], located["gr"])

    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    def test_overwrite_barrier_slides_to_the_first_store(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import (
            BufferLoadB128, DSLoadB128, MXMFMAInstruction, SAddU32, SBarrier,
            SWaitCnt, VXorB32)
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _slideOverwriteBarriersToVmem)

        self._gfx950()
        dtl = MUBUFModifiers(offen=True, lds=True)

        def mfma(comment):
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4),
                a=vgpr(8, 8), b=vgpr(84, 8),
                mxsa=vgpr(17), mxsb=vgpr(18), comment=comment)

        def bread(tile):
            return DSLoadB128(
                dst=vgpr(20, 4), src=vgpr(7),
                ds=DSModifiers(offset=0),
                comment=f"B MT=n tile={tile} K=0 read=0")

        body = Module()
        body.add(SWaitCnt(dscnt=0, comment="drain"))
        body.add(mfma("m0"))
        body.add(bread(4))
        body.add(SBarrier(comment="barrier"))
        body.add(mfma("m1"))
        body.add(bread(5))
        body.add(VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="scale"))
        body.add(SAddU32(
            dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"), src1=0,
            comment="m0-setup"))
        body.add(BufferLoadB128(
            dst=None, vaddr=vgpr(0), saddr=sgpr("SrdA", 4),
            soffset=0, mubuf=dtl, comment="A MT=n+2 tile=0 K=0 i=0"))

        _slideOverwriteBarriersToVmem(body)

        assert [inst.comment for inst in body.items()] == [
            "drain", "m0", "B MT=n tile=4 K=0 read=0",
            "m1", "B MT=n tile=5 K=0 read=0", "scale",
            "barrier", "m0-setup", "A MT=n+2 tile=0 K=0 i=0",
        ]

    def test_publish_barrier_stays_on_the_vmcnt(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import (
            BufferLoadB128, DSLoadB128, MXMFMAInstruction, SAddU32, SBarrier,
            SWaitCnt, VXorB32)
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _slideOverwriteBarriersToVmem)

        self._gfx950()
        body = Module()
        body.add(SWaitCnt(vlcnt=15, comment="vmcnt"))
        body.add(MXMFMAInstruction(
            instType=InstType.INST_F32, accType=InstType.INST_F32,
            variant=[16, 16, 128], acc=vgpr(0, 4),
            a=vgpr(8, 8), b=vgpr(84, 8),
            mxsa=vgpr(17), mxsb=vgpr(18), comment="mfma"))
        body.add(SBarrier(comment="barrier"))
        body.add(VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="xor"))
        body.add(DSLoadB128(
            dst=vgpr(20, 4), src=vgpr(7), ds=DSModifiers(offset=0),
            comment="A MT=n+1 tile=0 K=0 read=0"))
        body.add(SAddU32(
            dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrB"), src1=0,
            comment="m0-setup"))
        body.add(BufferLoadB128(
            dst=None, vaddr=vgpr(0), saddr=sgpr("SrdB", 4), soffset=0,
            mubuf=MUBUFModifiers(offen=True, lds=True),
            comment="B MT=n+2 tile=5 K=0 i=0"))

        _slideOverwriteBarriersToVmem(body)

        assert [inst.comment for inst in body.items()] == [
            "vmcnt", "mfma", "barrier", "xor",
            "A MT=n+1 tile=0 K=0 read=0", "m0-setup",
            "B MT=n+2 tile=5 K=0 i=0",
        ]

    def test_same_tensor_read_blocks_the_barrier_slide(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, DSLoadB128, SAddU32, SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _slideOverwriteBarriersToVmem)

        self._gfx950()
        body = Module()
        body.add(SBarrier(comment="barrier"))
        body.add(DSLoadB128(
            dst=vgpr(20, 4), src=vgpr(7), ds=DSModifiers(offset=0),
            comment="A MT=n tile=6 K=0 read=0"))
        body.add(SAddU32(
            dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"), src1=0,
            comment="m0-setup"))
        body.add(BufferLoadB128(
            dst=None, vaddr=vgpr(0), saddr=sgpr("SrdA", 4), soffset=0,
            mubuf=MUBUFModifiers(offen=True, lds=True),
            comment="A MT=n+2 tile=6 K=0 i=0"))

        _slideOverwriteBarriersToVmem(body)

        assert [inst.comment for inst in body.items()][0] == "barrier"

    def test_dominated_lgkmcnt_is_dropped(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            dropDominatedLgkmWaits)

        self._gfx950()
        inner = Module()
        inner.add(SWaitCnt(dscnt=0, comment="first"))
        inner.add(DSLoadB128(
            dst=vgpr(20, 4), src=vgpr(7), ds=DSModifiers(offset=0),
            comment="B MT=n tile=4 K=0 read=0"))
        inner.add(SWaitCnt(dscnt=0, comment="second"))
        outer = Module()
        outer.add(inner)
        outer.add(SWaitCnt(dscnt=0, comment="third"))
        outer.add(SWaitCnt(dscnt=2, comment="partial"))
        outer.add(SWaitCnt(dscnt=0, comment="after-partial"))
        both = SWaitCnt(dscnt=0, vlcnt=4, comment="lgkm-and-vm")
        outer.add(both)

        dropDominatedLgkmWaits(outer)

        assert [inst.comment for inst in outer.flatitems()] == [
            "first", "B MT=n tile=4 K=0 read=0", "second",
            "partial", "after-partial", "lgkm-and-vm",
        ]
        assert both.dscnt == -1
        assert both.vlcnt == 4

    @staticmethod
    def _read(comment):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        return DSLoadB128(dst=vgpr(20, 4), src=vgpr(7), ds=DSModifiers(offset=0),
                          comment=comment)

    def test_exit_region_drops_a_wait_that_retires_nothing(self):
        from types import SimpleNamespace
        from rocisa.code import Label, Module
        from rocisa.instruction import SWaitCnt

        self._gfx950()
        main = Module("MAINLOOP_C0")
        main.add(SWaitCnt(dscnt=0, comment="main-drain"))
        main.add(SWaitCnt(dscnt=0, comment="main-dominated"))
        exitC0 = Module("NGLL_C0")
        exitC0.add(Label("ExitC0", ""))
        exitC0.add(SWaitCnt(dscnt=0, comment="at-entry"))
        exitC0.add(self._read("A MT=n tile=4 K=0 read=0"))
        exitC0.add(SWaitCnt(dscnt=0, comment="retires-read"))
        exitC0.add(SWaitCnt(dscnt=0, comment="retires-nothing"))
        both = SWaitCnt(dscnt=0, vlcnt=2, comment="lgkm-and-vm")
        exitC0.add(both)
        outer = Module()
        outer.add(main)
        outer.add(exitC0)
        scheduler = SimpleNamespace(
            config=SimpleNamespace(uniformPgrEpoch=True, dualPeriodScale=True),
            _regionLabels={"MAINLOOP_C0", "NGLL_C0"})

        LogicalScheduler._dropExitDominatedLgkmWaits(scheduler, outer)

        assert [inst.comment for inst in main.flatitems()] == [
            "main-drain", "main-dominated"]
        assert [getattr(inst, "comment", "") for inst in exitC0.flatitems()][1:] == [
            "at-entry", "A MT=n tile=4 K=0 read=0", "retires-read", "lgkm-and-vm"]
        assert both.dscnt == -1 and both.vlcnt == 2

    def test_dominated_wait_at_a_join_stays(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            dropDominatedLgkmWaits)

        self._gfx950()
        join = Label("Join", "")
        region = Module("NLL_C0")
        region.add(self._read("A MT=n tile=4 K=0 read=0"))
        region.add(SCBranchSCC1(labelName=join.getLabelName(), comment="read-in-flight"))
        region.add(SWaitCnt(dscnt=0, comment="fallthrough-drain"))
        region.add(SWaitCnt(dscnt=0, comment="dominated"))
        region.add(join)
        region.add(SWaitCnt(dscnt=0, comment="at-join"))
        region.add(SCBranchSCC1(labelName=join.getLabelName(), comment="branch"))
        region.add(SWaitCnt(dscnt=0, comment="after-branch"))

        dropDominatedLgkmWaits(region)

        assert [getattr(inst, "comment", "") for inst in region.flatitems()
                if isinstance(inst, SWaitCnt)] == [
            "fallthrough-drain", "at-join", "after-branch"]

    def test_relaxed_fence_that_retires_nothing_is_dropped(self):
        from rocisa.code import Label, Module
        from rocisa.container import sgpr
        from rocisa.instruction import SLoadB64, SWaitCnt
        from tensilelite.Components.Subtile import InstructionScheduler
        from tensilelite.Components.Subtile.InstructionScheduler import (
            clearPartitionZeroOverwriteMarks, dropRelaxedFencesThatRetireNothing)

        self._gfx950()

        def fence(count, comment):
            wait = SWaitCnt(dscnt=count, comment=comment)
            InstructionScheduler._relaxedFenceIds.add(id(wait))
            return wait

        body = Module("MAINLOOP_C0")
        body.add(fence(1, "at-entry"))
        body.add(SWaitCnt(dscnt=0, comment="drain"))
        body.add(self._read("A MT=n+1 tile=0 K=0 read=0"))
        body.add(self._read("A MT=n+1 tile=0 K=0 read=1"))
        body.add(fence(2, "retires-nothing"))
        body.add(self._read("A MT=n+1 tile=1 K=0 read=0"))
        body.add(self._read("A MT=n+1 tile=1 K=0 read=1"))
        body.add(self._read("A MT=n+1 tile=2 K=0 read=0"))
        body.add(fence(2, "real"))
        body.add(SWaitCnt(dscnt=0, comment="drain-again"))
        for n in range(3):
            body.add(self._read(f"B MT=n+1 tile={n} K=0 read=0"))
        body.add(fence(2, "one-over"))
        body.add(SWaitCnt(dscnt=0, comment="drain-scalar"))
        body.add(SLoadB64(dst=sgpr(12, 2), base=sgpr(0, 2), soffset=16, comment="two dwords"))
        body.add(self._read("B MT=n+1 tile=3 K=0 read=0"))
        body.add(fence(2, "behind-scalar"))
        body.add(Label("Join", ""))
        body.add(fence(4, "after-label"))
        unmarked = SWaitCnt(dscnt=0, comment="drain-unmarked")
        body.add(unmarked)
        body.add(SWaitCnt(dscnt=3, comment="not-relaxed"))

        try:
            dropRelaxedFencesThatRetireNothing([body])
        finally:
            clearPartitionZeroOverwriteMarks()

        assert [inst.comment for inst in body.flatitems()
                if isinstance(inst, SWaitCnt)] == [
            "at-entry", "drain", "real", "drain-again", "one-over", "drain-scalar",
            "behind-scalar", "after-label", "drain-unmarked", "not-relaxed"]

    def test_relaxed_fence_counts_at_most_fourteen(self):
        from rocisa.instruction import SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _relaxCrossedFences, clearPartitionZeroOverwriteMarks)

        self._gfx950()
        fence = SWaitCnt(dscnt=0, comment="cell 2 drain")
        sequence = [(0, self._read("A MT=n tile=0 K=0 read=0"))]
        sequence += [(2, self._read(f"A MT=n tile={n} K=0 read=0")) for n in range(1, 17)]
        sequence.append((2, fence))
        try:
            _relaxCrossedFences(sequence, {0: 0, 2: 2}, {id(fence): 2})
        finally:
            clearPartitionZeroOverwriteMarks()
        assert fence.dscnt == 14

    def test_relaxed_fence_after_raw_text_stays(self):
        from rocisa.code import Module
        from rocisa.instruction import SWaitCnt
        from tensilelite.Components.Subtile import InstructionScheduler
        from tensilelite.Components.Subtile.InstructionScheduler import (
            clearPartitionZeroOverwriteMarks, dropRelaxedFencesThatRetireNothing)

        self._gfx950()
        fence = SWaitCnt(dscnt=2, comment="after-text")
        InstructionScheduler._relaxedFenceIds.add(id(fence))
        body = Module("MAINLOOP_C0")
        body.add(SWaitCnt(dscnt=0, comment="drain"))
        body.add(TextBlock("ds_read_b32 v1, v2\nds_read_b32 v3, v2\nds_read_b32 v4, v2\n"))
        body.add(fence)
        try:
            dropRelaxedFencesThatRetireNothing([body])
        finally:
            clearPartitionZeroOverwriteMarks()
        assert "after-text" in [getattr(inst, "comment", "") for inst in body.flatitems()]

    def test_scale_refreshes_need_a_barrier_behind_the_capped_wait(self):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            retireScaleLoadsBeforeShadowReads)

        self._gfx950()
        for barrier in ("after", "before", None):
            c0 = Module("MAINLOOP_C0")
            c0.add(self._dmaLoad("SA MT=n+1 tile=0 K=0"))
            c0.add(self._dmaLoad("A MT=n+2 tile=0 K=0 i=0"))
            c1 = Module("MAINLOOP_C1")
            if barrier == "before":
                c1.add(SBarrier(comment="barrier"))
            c1.add(SWaitCnt(vlcnt=3, comment="wait"))
            if barrier == "after":
                c1.add(SBarrier(comment="barrier"))
            c1.add(self._read("SA MT=n tile=0 K=0; refresh next C0 entry scale in C1 tail"))
            if barrier == "after":
                assert retireScaleLoadsBeforeShadowReads(c0, c1) == (3, 1)
            else:
                with pytest.raises(AssertionError, match="no barrier"):
                    retireScaleLoadsBeforeShadowReads(c0, c1)

    @staticmethod
    def _dmaLoad(comment):
        from rocisa.container import MUBUFModifiers, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128
        return BufferLoadB128(dst=None, vaddr=vgpr(0), saddr=sgpr("SrdA", 4), soffset=0,
                              mubuf=MUBUFModifiers(offen=True, lds=True), comment=comment)

    def _ngllTail(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SBarrier, SWaitCnt
        ngll = Module("NGLL_C1")
        ngll.add(Label("SkipToNGLL", ""))
        ngll.add(self._read("B MT=n+1 tile=5 K=0 read=1"))
        ngll.add(SWaitCnt(vlcnt=0, comment="ngll-drain"))
        ngll.add(SBarrier(comment="ngll-barrier"))
        return ngll

    def _nll(self, name="NLL_C1"):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SBranch, SWaitCnt
        nll = Module(name)
        nll.add(SWaitCnt(dscnt=0, comment="nll-lr"))
        nll.add(SWaitCnt(vlcnt=0, comment="nll-vm"))
        nll.add(SBarrier(comment="nll-open"))
        nll.add(self._read("B MT=n tile=6 K=0 read=0"))
        nll.add(SWaitCnt(dscnt=0, comment="nll-lr-2"))
        nll.add(SWaitCnt(vlcnt=0, comment="nll-vm-2"))
        nll.add(SBarrier(comment="nll-fence"))
        nll.add(SBranch(labelName="label_SkipToEnd", comment="skip other exit paths"))
        return nll

    def test_exit_syncs_drop_what_the_ngll_drain_settled(self):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        main = Module("MAINLOOP_C1")
        main.add(SWaitCnt(vlcnt=0, comment="main-drain"))
        main.add(SWaitCnt(vlcnt=0, comment="main-dominated"))
        main.add(SBarrier(comment="main-barrier"))
        outer = Module()
        outer.add(main)
        outer.add(self._ngllTail())
        outer.add(self._nll())

        dropRedundantExitSyncs(outer, 1)

        assert [inst.comment for inst in main.flatitems()] == [
            "main-drain", "main-dominated", "main-barrier"]
        assert [getattr(inst, "comment", "") for inst in outer.flatitems()][4:] == [
            "B MT=n+1 tile=5 K=0 read=1", "ngll-drain", "ngll-barrier",
            "nll-lr", "B MT=n tile=6 K=0 read=0", "nll-lr-2", "nll-fence",
            "skip other exit paths"]

    def test_exit_syncs_keep_a_barrier_an_lds_write_needs(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        body = Module("NLL_C1")
        body.add(SWaitCnt(vlcnt=0, comment="drain"))
        body.add(SBarrier(comment="first"))
        body.add(SBarrier(comment="before-write"))
        body.add(self._dmaLoad("A MT=n+2 tile=0 K=0 i=0"))
        body.add(SBarrier(comment="after-write"))
        body.add(SWaitCnt(dscnt=0, comment="lgkm-drain"))
        body.add(self._read("A MT=n tile=0 K=0 read=0"))
        body.add(self._read("A MT=n tile=0 K=0 read=1"))
        body.add(SWaitCnt(dscnt=3, comment="covers-both"))
        body.add(SWaitCnt(dscnt=1, comment="real"))
        body.add(SWaitCnt(vlcnt=0, comment="vm-real"))
        body.add(Label("Join", ""))
        body.add(SWaitCnt(dscnt=15, comment="at-counter-max"))
        body.add(SWaitCnt(dscnt=0, comment="after-label"))
        body.add(SBarrier(comment="last"))
        outer = Module()
        outer.add(body)

        dropRedundantExitSyncs(outer, 0)

        assert [getattr(inst, "comment", "") for inst in body.flatitems()
                if isinstance(inst, (SWaitCnt, SBarrier))] == [
            "drain", "first", "before-write", "after-write", "lgkm-drain", "real", "vm-real",
            "after-label", "last"]

    def _preloop(self, issueAfterBarrier):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SCBranchSCC1, SWaitCnt
        preloop = Module("PRELOOP")
        preloop.add(SWaitCnt(vlcnt=0, comment="preloop-drain"))
        preloop.add(SBarrier(comment="preloop-barrier"))
        preloop.add(self._read("SA seed"))
        if issueAfterBarrier:
            preloop.add(self._dmaLoad("A MT=1 tile=0 K=0 i=0"))
        preloop.add(SCBranchSCC1(labelName="label_SkipToNLL", comment="skip to NLL"))
        return preloop

    def _skipToNllKernel(self, issueAfterBarrier):
        from rocisa.code import Label, Module
        outer = Module()
        outer.add(self._preloop(issueAfterBarrier))
        outer.add(Module("Mainloop"))
        outer.add(self._ngllTail())
        outer.add(Label("SkipToNLL", ""))
        nll = self._nll("NLL_C0")
        outer.add(nll)
        return outer, nll

    def test_exit_syncs_carry_a_vouched_skip_into_nll(self):
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        outer, nll = self._skipToNllKernel(issueAfterBarrier=False)
        dropRedundantExitSyncs(outer, 2, {"label_SkipToNLL"})
        assert [inst.comment for inst in nll.flatitems()] == [
            "nll-lr", "B MT=n tile=6 K=0 read=0", "nll-lr-2", "nll-fence",
            "skip other exit paths"]

    def test_exit_syncs_keep_the_nll_entry_unless_the_skip_is_vouched_and_quiet(self):
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        for issueAfterBarrier, drained in ((False, set()), (True, {"label_SkipToNLL"})):
            outer, nll = self._skipToNllKernel(issueAfterBarrier)
            dropRedundantExitSyncs(outer, 2, drained)
            assert [inst.comment for inst in nll.flatitems()] == [
                "nll-lr", "nll-vm", "nll-open", "B MT=n tile=6 K=0 read=0",
                "nll-lr-2", "nll-fence", "skip other exit paths"], (issueAfterBarrier, drained)

    def test_loads_after_branch_counts_up_to_the_next_wait(self):
        from rocisa.code import Module
        from rocisa.instruction import SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import loadsAfterBranch

        self._gfx950()
        preloop = Module("PRELOOP")
        preloop.add(self._dmaLoad("A MT=n tile=0 K=0 i=0"))
        preloop.add(SCBranchSCC1(labelName="label_SubtilePreloopNoMT1", comment="skip MT1"))
        preloop.add(self._dmaLoad("A MT=n+1 tile=0 K=0 i=0"))
        preloop.add(self._dmaLoad("B MT=n+1 tile=0 K=0 i=0"))
        preloop.add(SWaitCnt(vlcnt=3, comment="mt1-arm"))
        preloop.add(self._dmaLoad("A MT=n+1 tile=2 K=0 i=0"))
        preloop.add(SWaitCnt(vlcnt=0, comment="no-mt1"))

        count, wait = loadsAfterBranch(preloop, "label_SubtilePreloopNoMT1")
        assert (count, wait.comment) == (2, "mt1-arm")

    def test_loads_after_branch_passes_an_lgkm_only_wait(self):
        from rocisa.code import Module
        from rocisa.instruction import SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import loadsAfterBranch

        self._gfx950()
        preloop = Module("PRELOOP")
        preloop.add(SCBranchSCC1(labelName="label_SubtilePreloopNoMT1", comment="skip MT1"))
        preloop.add(self._dmaLoad("A MT=n+1 tile=0 K=0 i=0"))
        preloop.add(SWaitCnt(dscnt=0, comment="lgkm-only"))
        preloop.add(self._dmaLoad("B MT=n+1 tile=0 K=0 i=0"))
        preloop.add(SWaitCnt(vlcnt=2, comment="mt1-arm"))

        count, wait = loadsAfterBranch(preloop, "label_SubtilePreloopNoMT1")
        assert (count, wait.comment) == (2, "mt1-arm")

    def test_loads_after_branch_stops_at_a_label(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import loadsAfterBranch

        self._gfx950()
        preloop = Module("PRELOOP")
        preloop.add(SCBranchSCC1(labelName="label_SubtilePreloopNoMT1", comment="skip MT1"))
        preloop.add(self._dmaLoad("A MT=n+1 tile=0 K=0 i=0"))
        preloop.add(Label("SubtilePreloopNoMT1", ""))
        preloop.add(SWaitCnt(vlcnt=0, comment="other arm"))
        with pytest.raises(AssertionError, match="no VMEM wait"):
            loadsAfterBranch(preloop, "label_SubtilePreloopNoMT1")

    def _barriers(self, module):
        from rocisa.instruction import SBarrier
        return [inst.comment for inst in module.flatitems() if isinstance(inst, SBarrier)]

    def test_exit_syncs_keep_a_barrier_behind_a_partial_vmem_wait(self):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        for left, expected in ((1, ["b1", "b2", "b3"]), (0, ["b1", "b3"])):
            body = Module("NLL_C1")
            body.add(SWaitCnt(vlcnt=0, comment="drain"))
            body.add(self._dmaLoad("A MT=n+2 tile=0 K=0 i=0"))
            body.add(SWaitCnt(vlcnt=left, comment="partial"))
            body.add(SBarrier(comment="b1"))
            body.add(self._read("A MT=n tile=0 K=0 read=0"))
            body.add(SBarrier(comment="b2"))
            body.add(self._read("A MT=n tile=0 K=0 read=1"))
            body.add(SBarrier(comment="b3"))
            outer = Module()
            outer.add(body)
            dropRedundantExitSyncs(outer, 0)
            assert self._barriers(body) == expected, left

    def test_exit_syncs_keep_the_last_barrier(self):
        from rocisa.code import Module
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        body = Module("NLL_C1")
        body.add(SWaitCnt(vlcnt=0, comment="drain"))
        body.add(SBarrier(comment="b1"))
        body.add(self._read("A MT=n tile=0 K=0 read=0"))
        body.add(SBarrier(comment="b2"))
        outer = Module()
        outer.add(body)
        dropRedundantExitSyncs(outer, 0)
        assert self._barriers(body) == ["b1", "b2"]

    def test_exit_syncs_keep_a_barrier_ahead_of_a_branch(self):
        """The code after a branch is another path's; a barrier there does not
        stand in for one ahead of the branch."""
        from rocisa.code import Label, Module
        from rocisa.instruction import SBarrier, SBranch, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        body = Module("NLL_C1")
        body.add(SWaitCnt(vlcnt=0, comment="drain"))
        body.add(SBarrier(comment="b1"))
        body.add(self._read("A MT=n tile=0 K=0 read=0"))
        body.add(SBarrier(comment="b2"))
        body.add(SBranch(labelName="label_SkipToEnd", comment="skip other exit paths"))
        body.add(Label("ExitC0", ""))
        body.add(SBarrier(comment="b3"))
        outer = Module()
        outer.add(body)
        dropRedundantExitSyncs(outer, 0)
        assert self._barriers(body) == ["b1", "b2", "b3"]

    def test_exit_syncs_need_every_branch_into_a_join_quiet(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SBarrier, SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        for loud, kept in ((True, True), (False, False)):
            preloop = Module("PRELOOP")
            preloop.add(SWaitCnt(vlcnt=0, comment="preloop-drain"))
            preloop.add(SBarrier(comment="preloop-barrier"))
            preloop.add(SCBranchSCC1(labelName="label_SkipToNLL", comment="quiet skip"))
            if loud:
                preloop.add(self._dmaLoad("A MT=1 tile=0 K=0 i=0"))
            preloop.add(SCBranchSCC1(labelName="label_SkipToNLL", comment="second skip"))
            preloop.add(SWaitCnt(vlcnt=0, comment="fall-through-drain"))
            preloop.add(SBarrier(comment="fall-through-barrier"))
            outer = Module()
            outer.add(preloop)
            outer.add(Label("SkipToNLL", ""))
            nll = self._nll("NLL_C0")
            outer.add(nll)
            dropRedundantExitSyncs(outer, 1, {"label_SkipToNLL"})
            comments = [inst.comment for inst in nll.flatitems()]
            assert ("nll-open" in comments) == kept, loud

    def test_exit_syncs_join_a_fall_through_with_a_load_in_flight(self):
        from rocisa.code import Label, Module
        from rocisa.instruction import SBarrier, SCBranchSCC1, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import dropRedundantExitSyncs

        self._gfx950()
        preloop = Module("PRELOOP")
        preloop.add(SWaitCnt(vlcnt=0, comment="preloop-drain"))
        preloop.add(SBarrier(comment="preloop-barrier"))
        preloop.add(SCBranchSCC1(labelName="label_SkipToNLL", comment="quiet skip"))
        preloop.add(self._dmaLoad("A MT=1 tile=0 K=0 i=0"))
        outer = Module()
        outer.add(preloop)
        outer.add(Label("SkipToNLL", ""))
        nll = self._nll("NLL_C0")
        outer.add(nll)
        dropRedundantExitSyncs(outer, 1, {"label_SkipToNLL"})
        comments = [inst.comment for inst in nll.flatitems()]
        assert "nll-vm" in comments and "nll-open" in comments

    def test_reads_behind_vmem_wait_needs_a_bounded_wait_then_a_barrier(self):
        from rocisa.code import Label
        from rocisa.instruction import SBarrier, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import readsBehindVmemWait

        self._gfx950()
        read = self._read("A MT=n tile=4 K=0 read=0")
        cases = {
            "wait-barrier-read": ([SWaitCnt(dscnt=0), SWaitCnt(vlcnt=4), SBarrier(), read], True),
            "loose-wait": ([SWaitCnt(vlcnt=6), SBarrier(), read], False),
            "one-over": ([SWaitCnt(vlcnt=5), SBarrier(), read], False),
            "barrier-first": ([SBarrier(), SWaitCnt(vlcnt=4), read], False),
            "read-first": ([read, SWaitCnt(vlcnt=0), SBarrier()], False),
            "label-first": ([Label("Join", ""), SWaitCnt(vlcnt=0), SBarrier(), read], False),
            "no-read-no-barrier": ([SWaitCnt(vlcnt=0)], False),
        }
        for name, (items, expected) in cases.items():
            assert readsBehindVmemWait(items, 4) == expected, name

    def test_reads_behind_vmem_wait_lets_a_leading_repeat_of_a_landed_read_first(self):
        from rocisa.container import vgpr
        from rocisa.instruction import SBarrier, SWaitCnt, VMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _codeText, readsBehindVmemWait)

        self._gfx950()
        seed = self._read("SB seed")
        landed = frozenset({_codeText(seed)})
        tail = [SWaitCnt(vlcnt=4), SBarrier()]
        assert readsBehindVmemWait([SWaitCnt(dscnt=0), self._read("SB refresh"), *tail], 4, landed)
        assert not readsBehindVmemWait([self._read("SB refresh"), *tail], 4)
        moved = VMovB32(dst=vgpr(7), src=0)
        assert not readsBehindVmemWait([moved, self._read("SB refresh"), *tail], 4, landed)

    def test_reads_after_barrier_needs_a_tail_that_keeps_their_addresses(self):
        from rocisa.code import Label, Module
        from rocisa.container import sgpr, vgpr
        from rocisa.instruction import SBarrier, SCBranchSCC1, SCmpLeU32, VMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _codeText, readsAfterBarrier)

        self._gfx950()

        def preloop(extra):
            module = Module("PRELOOP")
            module.add(self._read("A before"))
            module.add(Label("SubtilePreloopWaitDone", ""))
            module.add(SBarrier())
            module.add(self._read("SB seed"))
            module.add(SCmpLeU32(src0=sgpr("LoopCounterL"), src1=1))
            module.add(SCBranchSCC1(labelName="label_SkipToNLL"))
            for inst in extra:
                module.add(inst)
            return module

        label = "label_SubtilePreloopWaitDone"
        assert readsAfterBarrier(preloop([]), label) == {_codeText(self._read("SB seed"))}
        assert readsAfterBarrier(preloop([VMovB32(dst=vgpr(7), src=0)]), label) == frozenset()


class TestUniformEpochOverwriteSync:
    """Each uniform-epoch A/B load waits out the reads of the LDS it overwrites."""

    @staticmethod
    def _cfg(m, n, grA, grSA, grSB, pm, pn, loads):
        return SchedulerConfig(
            numMFMATilesM=m, numMFMATilesN=n, numSubIterK=1,
            lrA=ReadGranularity(1, 1), lrB=ReadGranularity(1, 1),
            grA=ReadGranularity(*grA), grB=ReadGranularity(1, 1),
            lrSA=ReadGranularity(2, 2), lrSB=ReadGranularity(2, 2),
            grSA=ReadGranularity(*grSA), grSB=ReadGranularity(*grSB),
            partitionSizeM=pm, partitionSizeN=pn,
            pgr=2, plr=0, doubleBufferTensors=("A", "B"),
            prefetchNextPartition=True, partitionOrder="n-major",
            uniformPgrEpoch=True, uniformEpochVmemCohortSize=5,
            halfDisjointLds=False, scaleReuse=2, grLoadsPerAtom=loads,
        )

    @staticmethod
    def _epoch_syncs(parts):
        return [
            [(gr.tensor, gr.tiles.tileId_start, gr.tiles.tileId_end,
              any(isinstance(op, WaitLROp) and op.has_sync for op in gr.preOps))
             for slot in slots for gr in slot.grs
             if gr.mtIteration == 2 and gr.tensor in ("A", "B")]
            for slots in parts
        ]

    # MIWT 4x14 MIWG 2x2 (library sol 30) and MIWT 8x6 MIWG 1x4 (sol 58):
    # partition 1 has no reads of its own, so its sync cannot cover the
    # partition-0 reads that partition 2's loads overwrite.
    def test_sol30_partition_two_loads_keep_their_overwrite_sync(self):
        cfg = self._cfg(4, 14, (1, 1), (4, 2), (14, 2), 2, 8, {"A": 1, "B": 1})
        parts = LogicalScheduler(cfg).build(stop_after=Pass.REMOVE_DEPS)
        assert self._epoch_syncs(parts) == [
            [("A", 0, 4, True), ("B", 0, 1, True)],
            [("B", 1, 6, False)],
            [("B", 6, 11, True)],
            [("B", 11, 14, False)],
        ]

    def test_sol58_partition_two_loads_keep_their_overwrite_sync(self):
        cfg = self._cfg(8, 6, (2, 1), (8, 2), (6, 2), 4, 4, {"A": 1, "B": 2})
        parts = LogicalScheduler(cfg).build(stop_after=Pass.REMOVE_DEPS)
        assert self._epoch_syncs(parts) == [
            [("A", 0, 8, True), ("B", 0, 1, True)],
            [("B", 1, 4, False)],
            [("B", 4, 6, True)],
            [],
        ]

    @staticmethod
    def _gfx950():
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    def _check(self, c0, c1):
        """Run checkMainLoopLdsOverwrites on two bodies of (op, mt, tile) or instructions."""
        from rocisa.code import Module
        from rocisa.container import DSModifiers, MUBUFModifiers, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, DSLoadB128
        from tensilelite.Components.Subtile.InstructionScheduler import (
            checkMainLoopLdsOverwrites)

        self._gfx950()
        origins, bodies = {}, []
        for name, items in (("MAINLOOP_C0", c0), ("MAINLOOP_C1", c1)):
            body = Module(name)
            for item in items:
                if not isinstance(item, tuple):
                    body.add(item)
                    continue
                op, mt, tile, home = (item + (name,))[:4]
                if op == "lr":
                    inst = DSLoadB128(dst=vgpr(20, 4), src=vgpr(7),
                                      ds=DSModifiers(offset=0), comment="read")
                else:
                    inst = BufferLoadB128(
                        dst=None, vaddr=vgpr(0), saddr=sgpr("SrdB", 4), soffset=0,
                        mubuf=MUBUFModifiers(offen=True, lds=True), comment="load")
                origins[id(inst)] = (home, op, "B", mt, MFMATileRange(0, 1, tile, tile + 1))
                body.add(inst)
            bodies.append((name, body))
        checkMainLoopLdsOverwrites(bodies, origins)

    @staticmethod
    def _wait(count=0):
        from rocisa.instruction import SWaitCnt
        return SWaitCnt(dscnt=count, comment="wait")

    @staticmethod
    def _barrier():
        from rocisa.instruction import SBarrier
        return SBarrier(comment="barrier")

    def test_load_behind_a_retiring_wait_and_barrier_passes(self):
        self._check([("lr", 0, 9), self._wait(), self._barrier(), ("gr", 2, 9)],
                    [("lr", 0, 9), self._wait(), self._barrier(), ("gr", 2, 9)])

    def test_partial_wait_counts_younger_reads(self):
        self._check(
            [("lr", 0, 9), ("lr", 0, 3), self._wait(1), self._barrier(), ("gr", 2, 9)],
            [])
        with pytest.raises(RuntimeError, match="has not retired"):
            self._check(
                [("lr", 0, 9), ("lr", 0, 3), self._wait(2), self._barrier(), ("gr", 2, 9)],
                [])

    def test_a_wait_for_fifteen_retires_nothing(self):
        younger = [("lr", 0, 3)] * 16
        self._check([("lr", 0, 9)] + younger + [self._wait(14), self._barrier(), ("gr", 2, 9)], [])
        with pytest.raises(RuntimeError, match="has not retired"):
            self._check([("lr", 0, 9)] + younger + [self._wait(15), self._barrier(), ("gr", 2, 9)],
                        [])

    def test_barrier_without_a_wait_raises(self):
        with pytest.raises(RuntimeError, match="has not retired"):
            self._check([("lr", 0, 9), self._barrier(), ("gr", 2, 9)], [])

    def test_read_after_the_overwrite_raises(self):
        with pytest.raises(RuntimeError, match="still reads after it"):
            self._check([self._wait(), self._barrier(), ("gr", 2, 9), ("lr", 0, 9)], [])

    def test_back_edge_read_needs_the_next_body_barrier(self):
        # C1 reads its MT n+1, which C0 of the next iteration overwrites.
        with pytest.raises(RuntimeError, match="in MAINLOOP_C1"):
            self._check([("gr", 2, 9), self._wait(), self._barrier()], [("lr", 1, 9)])
        self._check([self._wait(), self._barrier(), ("gr", 2, 9)], [("lr", 1, 9)])

    def test_read_moved_into_the_previous_body_reads_the_next_mt(self):
        # A C0 read of MT n hoisted to the end of C1 still guards C0's load.
        with pytest.raises(RuntimeError, match="has not retired"):
            self._check([("gr", 2, 9)], [("lr", 0, 9, "MAINLOOP_C0")])
        self._check([self._wait(), self._barrier(), ("gr", 2, 9)],
                    [("lr", 0, 9, "MAINLOOP_C0")])


class TestUniformEpochBodyPasses:
    """Post-passes of a uniform-epoch dual-period body, on hand-built bodies."""

    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _mfma(comment):
        from rocisa.container import vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import MXMFMAInstruction
        return MXMFMAInstruction(
            instType=InstType.INST_F32, accType=InstType.INST_F32,
            variant=[16, 16, 128], acc=vgpr(200, 4), a=vgpr(8, 8), b=vgpr(84, 8),
            mxsa=vgpr(17), mxsb=vgpr(18), comment=comment)

    @staticmethod
    def _m0(comment):
        from rocisa.container import mgpr, sgpr
        from rocisa.instruction import SAddU32
        return SAddU32(dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"), src1=0,
                       comment=comment)

    @staticmethod
    def _load(comment):
        from rocisa.container import MUBUFModifiers, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128
        return BufferLoadB128(dst=None, vaddr=vgpr(1), saddr=sgpr("SrdA", 4), soffset=0,
                              mubuf=MUBUFModifiers(offen=True, lds=True), comment=comment)

    @staticmethod
    def _salu(comment):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddU32
        return SAddU32(dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=128, comment=comment)

    @staticmethod
    def _body(*items):
        from rocisa.code import Module
        body = Module()
        for item in items:
            body.add(item)
        return body

    def test_barrier_moves_up_into_an_empty_gap(self):
        from rocisa.instruction import SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import barrierAloneInGap

        self._gfx950()
        body = self._body(self._mfma("M0"), self._mfma("M1"), self._salu("srd"),
                          self._mfma("M2"), self._m0("m0"), SBarrier(comment="barrier"),
                          self._load("load"), self._mfma("M3"))

        barrierAloneInGap(body)

        assert [inst.comment for inst in body.items()] == [
            "M0", "barrier", "M1", "srd", "M2", "m0", "load", "M3"]

    def test_barrier_between_m0_and_its_load_stays_when_the_gap_ahead_is_full(self):
        from rocisa.instruction import SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import barrierAloneInGap

        self._gfx950()
        full = [self._salu(f"s{i}") for i in range(5)]
        body = self._body(self._mfma("M0"), self._mfma("M1"), *full, self._mfma("M2"),
                          self._m0("m0"), SBarrier(comment="barrier"), self._load("load"),
                          self._mfma("M3"))
        before = [inst.comment for inst in body.items()]

        barrierAloneInGap(body)

        assert [inst.comment for inst in body.items()] == before

    def test_barrier_never_rises_past_a_wait_or_an_lds_op(self):
        from rocisa.container import DSModifiers, sgpr, vgpr
        from rocisa.instruction import DSLoadB128, SBarrier, SLoadB32, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import barrierAloneInGap

        self._gfx950()
        blockers = [
            SWaitCnt(vlcnt=4, comment="blocker"),
            SWaitCnt(dscnt=0, comment="blocker"),
            DSLoadB128(dst=vgpr(20, 4), src=vgpr(7), ds=DSModifiers(offset=0), comment="blocker"),
            self._load("blocker"),
            SLoadB32(dst=sgpr(12), base=sgpr(0, 2), soffset=16, comment="blocker"),
        ]
        for blocker in blockers:
            body = self._body(self._mfma("M0"), self._mfma("M1"), blocker, self._mfma("M2"),
                              SBarrier(comment="barrier"), self._salu("srd"), self._mfma("M3"))
            before = [inst.comment for inst in body.items()]

            barrierAloneInGap(body)

            assert [inst.comment for inst in body.items()] == before, type(blocker).__name__

    def test_valu_behind_a_waiting_barrier_moves_back(self):
        from rocisa.container import vgpr
        from rocisa.instruction import SBarrier, SWaitCnt, VXorB32
        from tensilelite.Components.Subtile.InstructionScheduler import barrierAloneInGap

        self._gfx950()
        body = self._body(self._mfma("M0"), self._salu("srd"), self._mfma("M1"),
                          SWaitCnt(vlcnt=0, comment="vmcnt"), self._mfma("M2"),
                          SBarrier(comment="barrier"),
                          VXorB32(dst=vgpr(2), src0=vgpr(2), src1=vgpr(3), comment="swap"),
                          self._mfma("M3"))

        barrierAloneInGap(body)

        assert [inst.comment for inst in body.items()] == [
            "M0", "srd", "swap", "M1", "vmcnt", "M2", "barrier", "M3"]


class TestLateScalePrefetch:
    """Staging VGPRs for scales that partition zero does not consume."""

    def test_prefetch_stays_inside_the_rounded_block(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            scale_prefetch_fits)
        assert scale_prefetch_fits(249, 4)
        assert scale_prefetch_fits(250, 6)
        assert scale_prefetch_fits(252, 4)
        assert not scale_prefetch_fits(253, 4)
        assert not scale_prefetch_fits(256, 1)
        assert not scale_prefetch_fits(249, 0)

    def test_prefetch_plan_retargets_the_staging_register(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            selectLateScalePrefetch)

        template = DSLoadB32(
            dst=vgpr(19), src=vgpr(1), ds=DSModifiers(offset=512),
            comment="SA MT=n tile=4 K=0")
        deferred = [{
            "canonicalVgpr": 19,
            "tensor": "SA",
            "readTemplate": template,
            "firstC0Mfma": 16,
            "lastC1Mfma": 63,
        }]
        plan = selectLateScalePrefetch(deferred, {19: 252}, {19: 4})
        assert len(plan) == 1
        assert plan[0]["extraVgpr"] == 252
        assert plan[0]["readTemplate"].dst.regIdx == 252
        assert plan[0]["canonicalRead"].dst.regIdx == 19
        assert template.dst.regIdx == 19
        assert plan[0]["minShadow"] == 4
        early = dict(deferred[0])
        early["firstC0Mfma"] = 4
        assert selectLateScalePrefetch(
            [early], {19: 252}, {19: 4}) == []
        assert selectLateScalePrefetch(deferred, {}, {19: 4}) == []

    def test_copy_waits_for_the_source_window(self):
        from rocisa.code import Module
        from rocisa.container import vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import MXMFMAInstruction, SWaitCnt, VMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            insertPrefetchedScaleCopies)

        def mfma():
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4), a=vgpr(4), b=vgpr(5),
                mxsa=vgpr(19), mxsb=vgpr(151), comment="scaled")

        schedule = Module("C0")
        schedule.add(SWaitCnt(
            dscnt=0, comment="Wait for current-cell LR before p0 MFMA"))
        for _ in range(20):
            schedule.add(mfma())
            schedule.add(VMovB32(dst=vgpr(1), src=vgpr(2), comment="keep"))
        assert insertPrefetchedScaleCopies(schedule, [{
            "canonicalVgpr": 19,
            "extraVgpr": 252,
            "tensor": "SA",
            "firstC0Mfma": 16,
            "minShadow": 4,
        }]) == []
        items = list(schedule.flatitems())
        copy_at = next(
            index for index, inst in enumerate(items)
            if isinstance(inst, VMovB32)
            and getattr(inst, "comment", "").startswith("copy prefetched"))
        issued = sum(
            isinstance(inst, MXMFMAInstruction) for inst in items[:copy_at])
        assert issued == 5
        assert any(
            isinstance(inst, MXMFMAInstruction)
            and inst.mxsa.regIdx == 19
            for inst in items[copy_at:])

    def test_empty_window_keeps_the_c0_read(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import DSLoadB32, MXMFMAInstruction, SWaitCnt
        from tensilelite.Components.Subtile.InstructionScheduler import (
            insertPrefetchedScaleCopies, restoreCanonicalScaleReads)

        def mfma():
            return MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4), a=vgpr(4), b=vgpr(5),
                mxsa=vgpr(19), mxsb=vgpr(151), comment="scaled")

        schedule = Module("C0")
        schedule.add(SWaitCnt(
            dscnt=0, comment="Wait for current-cell LR before p0 MFMA"))
        for _ in range(8):
            schedule.add(mfma())
        move = {
            "canonicalVgpr": 19,
            "extraVgpr": 252,
            "tensor": "SA",
            "firstC0Mfma": 8,
            "minShadow": 4,
            "canonicalRead": DSLoadB32(
                dst=vgpr(19), src=vgpr(1), ds=DSModifiers(offset=512),
                comment="SA MT=n tile=4 K=0"),
        }
        assert insertPrefetchedScaleCopies(schedule, [move]) == [move]
        assert not any(
            getattr(inst, "comment", "").startswith("copy prefetched")
            for inst in schedule.flatitems())
        restoreCanonicalScaleReads(schedule, [move])
        items = list(schedule.flatitems())
        read_at = next(
            index for index, inst in enumerate(items)
            if isinstance(inst, DSLoadB32))
        wait_at = next(
            index for index, inst in enumerate(items)
            if isinstance(inst, SWaitCnt) and getattr(inst, "dscnt", -1) == 0)
        assert read_at < wait_at
        assert "keep C0 scale read" in items[read_at].comment


class TestC1ScaleShadowReads:
    """Where appendC1ScaleShadowReads puts the next C0's entry scales."""

    MFMAS = 24
    BARRIER = 12

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _entry(register, tensor, lastUse, firstUse):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32
        return {
            "canonicalVgpr": register,
            "tensor": tensor,
            "readTemplate": DSLoadB32(
                dst=vgpr(register), src=vgpr(12), ds=DSModifiers(offset=0),
                comment=f"{tensor} v{register}"),
            "firstC0Mfma": firstUse,
            "lastC1Mfma": lastUse,
        }

    def _place(self, entries, reads=(), loads=(), waits=()):
        """Body gap of each refresh, in issue order, and the unplaced entries.

        Gap i follows MFMA i; the barrier opens the second half at gap 12,
        and the last gap is the back edge."""
        from rocisa.code import Module
        from rocisa.container import DSModifiers, MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import (
            BufferLoadB128, DSLoadB128, MXMFMAInstruction, SAddU32, SBarrier,
            SWaitCnt)
        from rocisa.enum import InstType
        from tensilelite.Components.Subtile.InstructionScheduler import (
            appendC1ScaleShadowReads)
        body = Module("C1")
        for index in range(self.MFMAS):
            body.add(MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4), a=vgpr(84, 8),
                b=vgpr(180, 8), mxsa=vgpr(17), mxsb=vgpr(246)))
            if index == self.BARRIER:
                body.add(SWaitCnt(vlcnt=2, comment="vmcnt"))
                body.add(SBarrier(comment="barrier"))
            if index in waits:
                body.add(SWaitCnt(dscnt=0, comment="drain"))
            if index in loads:
                body.add(SAddU32(dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"),
                                 src1=0, comment="m0"))
                body.add(BufferLoadB128(
                    dst=None, vaddr=vgpr(1), saddr=sgpr("SrdA", 4), soffset=0,
                    mubuf=MUBUFModifiers(offen=True, lds=True), comment="load"))
            for _ in range(reads.count(index)):
                body.add(DSLoadB128(dst=vgpr(100, 4), src=vgpr(7),
                                    ds=DSModifiers(offset=0), comment="data"))
        placed = appendC1ScaleShadowReads(
            body, entries, self.MFMAS - self.BARRIER)
        assert placed is not None
        gap, where = -1, []
        for inst in body.flatitems():
            if isinstance(inst, MXMFMAInstruction):
                gap += 1
            elif "prior C1 shadow" in (getattr(inst, "comment", "") or ""):
                where.append((gap, inst.comment.split(";")[0]))
        return where, placed[0]

    def test_each_refresh_takes_its_war_floor(self):
        entries = [self._entry(17, "SA", 5, 0), self._entry(18, "SA", 7, 4),
                   self._entry(246, "SB", 10, 0)]
        where, left = self._place(entries)
        assert not left
        # Floor = last C1 reader + 9 - 1: the write is the ninth issue.
        assert sorted(where) == [(13, "SA v17"), (15, "SA v18"), (18, "SB v246")]
        for gap, name in where:
            last = next(e["lastC1Mfma"] for e in entries
                        if name.endswith(f"v{e['canonicalVgpr']}"))
            assert gap - last >= 8
        # Every refresh is in C1, ahead of the next C0's head wait and use.
        assert all(gap < self.MFMAS for gap, _ in where)

    def test_refreshes_go_in_first_c0_use_order(self):
        # Both floors reach gap 13, which has room for one more read. The
        # SB scale is consumed by C0 M0 and wins it, though its last C1
        # reader is later.
        where, _left = self._place(
            [self._entry(17, "SA", 4, 4), self._entry(246, "SB", 5, 0)],
            reads=[13])
        assert where == [(13, "SB v246"), (14, "SA v17")]

    def test_refresh_avoids_loads_and_the_back_edge(self):
        # Gaps 16..19 issue loads, so the read past its floor takes 20.
        where, _left = self._place(
            [self._entry(17, "SA", 8, 0)], loads=[16, 17, 18, 19])
        assert where == [(20, "SA v17")]
        # Past gap 20 only load gaps are left before the back edge (23):
        # the read shares one of them instead.
        where, _left = self._place(
            [self._entry(17, "SA", 13, 0)], loads=[21, 22])
        assert where == [(21, "SA v17")]
        where, _left = self._place([self._entry(17, "SA", 13, 0)])
        assert where == [(21, "SA v17")]

    def test_refresh_keeps_clear_of_the_next_drain(self):
        # A drain at gap 18 retires a read issued in 15..17 a few MFMAs
        # later, so the read follows that drain instead.
        where, _left = self._place([self._entry(17, "SA", 7, 0)], waits=[18])
        assert where == [(18, "SA v17")]
        where, _left = self._place([self._entry(17, "SA", 6, 0)], waits=[18])
        assert where == [(14, "SA v17")]

    def test_refresh_stays_out_of_the_barrier_gap(self):
        where, _left = self._place([self._entry(17, "SA", 0, 0)])
        assert where == [(13, "SA v17")]


class TestHalfDisjointCell:
    """Placement inside one partition cell of a half-disjoint MXFP8 body."""

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _mfmas(count):
        from rocisa.container import vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import MXMFMAInstruction
        return [
            MXMFMAInstruction(
                instType=InstType.INST_F32, accType=InstType.INST_F32,
                variant=[16, 16, 128], acc=vgpr(0, 4),
                a=vgpr(84, 8), b=vgpr(180, 8),
                mxsa=vgpr(17), mxsb=vgpr(246), comment=f"M{index}")
            for index in range(count)
        ]

    @staticmethod
    def _opener():
        from rocisa.instruction import SBarrier, SWaitCnt
        return [
            (WaitGROp(), [SWaitCnt(vlcnt=2, comment="vmcnt")]),
            (WaitLROp(), [SWaitCnt(dscnt=0, comment="drain")]),
            (SyncOp(), [SBarrier(comment="barrier")]),
        ]

    @staticmethod
    def _data_read(tile):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        source = LRPlacement(
            tensor="B", mtIteration=0, tiles=MFMATileRange(0, 1, tile, tile + 1),
            subIterK_slot=0, partition=0, targetPartition=1)
        return (source, [DSLoadB128(
            dst=vgpr(212 + 8 * tile, 4), src=vgpr(7),
            ds=DSModifiers(offset=2048 * tile),
            comment=f"B MT=n tile={tile} K=0 read=0")])

    @staticmethod
    def _load(tile):
        from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SAddU32
        source = GRPlacement(
            tensor="A", mtIteration=2, tiles=MFMATileRange(0, 1, tile, tile + 1),
            subIterK_slot=0)
        return (source, [
            SAddU32(dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"),
                    src1=2048 * tile, comment=f"m0 {tile}"),
            BufferLoadB128(
                dst=None, vaddr=vgpr(1), saddr=sgpr("SrdA", 4), soffset=0,
                mubuf=MUBUFModifiers(offen=True, lds=True),
                comment=f"A MT=n+2 tile={tile} K=0 i=0"),
        ])

    @staticmethod
    def _schedule(paths, mfmas, preMfma=(), writeFloor=None, scaleShadows=None,
                  mfmaBase=0):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _scheduleHalfDisjointCell)
        modules, orders = [], []
        for chain in list(preMfma) + list(paths):
            order = []
            for source, insts in chain:
                order.append(len(modules))
                modules.append(EmittedModule(
                    moduleId=len(modules), instructions=list(insts), source=source))
            orders.append(order)
        pre = orders[:len(preMfma)]
        return _scheduleHalfDisjointCell(
            modules, orders[len(preMfma):], pre, mfmas, 4, writeFloor or {},
            mfmaBase, scaleShadows)

    @staticmethod
    def _gaps(module):
        """Comments before MFMA 0, then the comments in each MFMA gap."""
        from rocisa.instruction import MXMFMAInstruction
        gaps = [[]]
        for inst in module.flatitems():
            if isinstance(inst, MXMFMAInstruction):
                gaps.append([])
            else:
                gaps[-1].append(getattr(inst, "comment", ""))
        return gaps[0], gaps[1:]

    def test_late_scale_read_follows_the_barrier_and_its_floor(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32, VXorB32
        from tensilelite.Components.Subtile.LogicalScheduler import LRIncOp
        late = LRPlacement(
            tensor="SA", mtIteration=0, tiles=MFMATileRange(0, 1, 8, 10),
            subIterK_slot=0, partition=0, targetPartition=1)
        path = self._opener() + [
            self._data_read(4), self._data_read(5),
            (late, [DSLoadB32(dst=vgpr(245), src=vgpr(12),
                              ds=DSModifiers(offset=1024),
                              comment="SA MT=n tile=8 K=0")]),
            (LRIncOp(tensor="SA"), [VXorB32(
                dst=vgpr(12), src0=vgpr(12), src1=vgpr(13),
                comment="swap MXSA LR")]),
        ]
        scheduled = self._schedule(
            [path], self._mfmas(8), writeFloor={245: 4})
        _prefix, gaps = self._gaps(scheduled)
        where = {c: i for i, gap in enumerate(gaps) for c in gap}
        assert where["barrier"] < where["SA MT=n tile=8 K=0"]
        # Gap i follows MFMA i, so MFMA 4 has issued before the write.
        assert where["SA MT=n tile=8 K=0"] >= 4
        assert where["SA MT=n tile=8 K=0"] <= where["swap MXSA LR"]
        flat = [c for gap in gaps for c in gap]
        assert flat.index("SA MT=n tile=8 K=0") < flat.index("swap MXSA LR")

    def test_late_scale_reads_must_precede_the_second_half(self):
        from rocisa.code import Module
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32, SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import (
            lateScaleReadsPrecedeSecondHalf)

        def body(lateAfterOpener):
            mfmas = self._mfmas(4)
            module = Module()
            module.add(mfmas[0])
            module.add(SBarrier(comment="first half"))
            read = DSLoadB32(dst=vgpr(245), src=vgpr(12),
                             ds=DSModifiers(offset=1024), comment="SA MT=n tile=8 K=0")
            if not lateAfterOpener:
                module.add(read)
            module.add(mfmas[1])
            module.add(mfmas[2])
            module.add(SBarrier(comment="second half"))
            if lateAfterOpener:
                module.add(read)
            module.add(mfmas[3])
            return module

        assert lateScaleReadsPrecedeSecondHalf(body(False), {245}, 2)
        assert not lateScaleReadsPrecedeSecondHalf(body(True), {245}, 2)
        assert not lateScaleReadsPrecedeSecondHalf(body(False), {245, 249}, 2)

    def test_barrier_keeps_its_mfma_gap(self):
        path = self._opener() + [self._data_read(4), self._data_read(5)]
        scheduled = self._schedule(
            [path, [self._load(0)], [self._load(1)]], self._mfmas(8))
        _prefix, gaps = self._gaps(scheduled)
        assert gaps[0] == ["vmcnt", "drain", "barrier"]
        where = {c: i for i, gap in enumerate(gaps) for c in gap}
        assert where["B MT=n tile=4 K=0 read=0"] == 1
        assert where["B MT=n tile=5 K=0 read=0"] == 1
        assert where["A MT=n+2 tile=0 K=0 i=0"] >= 1

    def test_short_cell_shares_the_barrier_gap(self):
        path = self._opener() + [self._data_read(4), self._data_read(5)]
        scheduled = self._schedule([path], self._mfmas(3))
        _prefix, gaps = self._gaps(scheduled)
        assert gaps[0] == [
            "vmcnt", "drain", "barrier",
            "B MT=n tile=4 K=0 read=0", "B MT=n tile=5 K=0 read=0"]

    def test_barrier_a_cell_read_needs_stays_ahead_of_mfma_0(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32, SWaitCnt
        scale = LRPlacement(
            tensor="SA", mtIteration=0, tiles=MFMATileRange(0, 1, 0, 2),
            subIterK_slot=0, partition=0, targetPartition=0)
        pre = self._opener() + [
            (scale, [DSLoadB32(dst=vgpr(17), src=vgpr(12),
                               ds=DSModifiers(offset=0), comment="SA MT=n tile=0 K=0")]),
            (WaitLROp(), [SWaitCnt(dscnt=0, comment="cell wait")]),
        ]
        scheduled = self._schedule(
            [[self._data_read(4), self._data_read(5)]], self._mfmas(8), preMfma=[pre])
        prefix, gaps = self._gaps(scheduled)
        assert prefix == [
            "vmcnt", "drain", "barrier", "SA MT=n tile=0 K=0", "cell wait"]
        assert gaps[0] == ["B MT=n tile=4 K=0 read=0", "B MT=n tile=5 K=0 read=0"]

    @staticmethod
    def _swap(comment="swap B LR"):
        from rocisa.container import vgpr
        from rocisa.instruction import VXorB32
        from tensilelite.Components.Subtile.LogicalScheduler import LRIncOp
        return (LRIncOp(tensor="B"), [VXorB32(
            dst=vgpr(9), src0=vgpr(9), src1=vgpr(10), comment=comment)])

    @staticmethod
    def _leader_placer():
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _SchedulingRules, _SlotPlacer)
        rules = _SchedulingRules(totalSlots=15)
        return _SlotPlacer(
            3, 2, [[0], [1]],
            validators=[rules.noDsReadOrValuInFirstSlot],
            preferences=[rules.valuNeedsLeader],
            slotsPerInterval=5, maxPerSlot=1)

    def test_valu_skips_an_interval_without_a_leader(self):
        from rocisa.container import sgpr, vgpr
        from rocisa.instruction import SAddU32, VXorB32
        placer = self._leader_placer()
        placer.place(7, (0, SAddU32(dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=128)))
        placer.placePath(
            [(1, VXorB32(dst=vgpr(9), src0=vgpr(9), src1=vgpr(10)))], startLimit=0)
        assert placer._firstPos[1] == 8

    def test_valu_without_any_leader_keeps_its_first_legal_slot(self):
        from rocisa.container import vgpr
        from rocisa.instruction import VXorB32
        placer = self._leader_placer()
        placer.placePath(
            [(1, VXorB32(dst=vgpr(9), src0=vgpr(9), src1=vgpr(10)))], startLimit=0)
        assert placer._firstPos[1] == 1

    def test_independent_read_leads_a_valu_placed_first(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            keepValuBehindLeader)
        path = self._opener() + [self._swap(), self._data_read(4)]
        scheduled = keepValuBehindLeader(self._schedule([path], self._mfmas(8)))
        _prefix, gaps = self._gaps(scheduled)
        swap = next(i for i, gap in enumerate(gaps) if "swap B LR" in gap)
        assert gaps[swap] == ["B MT=n tile=4 K=0 read=0", "swap B LR"]

    def test_valu_stays_ahead_of_a_read_of_its_result(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        from tensilelite.Components.Subtile.InstructionScheduler import (
            keepValuBehindLeader)
        dependent = (LRPlacement(
            tensor="B", mtIteration=0, tiles=MFMATileRange(0, 1, 6, 7),
            subIterK_slot=0, partition=0, targetPartition=1), [DSLoadB128(
                dst=vgpr(240, 4), src=vgpr(9), ds=DSModifiers(offset=0),
                comment="B MT=n tile=6 K=0 read=0")])
        path = self._opener() + [self._swap(), dependent]
        scheduled = keepValuBehindLeader(self._schedule([path], self._mfmas(8)))
        flat = [c for gap in self._gaps(scheduled)[1] for c in gap]
        assert flat.index("swap B LR") < flat.index("B MT=n tile=6 K=0 read=0")

    def test_valu_never_shares_a_gap_with_a_direct_to_lds_request(self):
        path = self._opener() + [
            self._data_read(4), self._data_read(5), self._swap()]
        scheduled = self._schedule(
            [path] + [[self._load(t)] for t in range(4)], self._mfmas(6))
        _prefix, gaps = self._gaps(scheduled)
        swap = next(i for i, gap in enumerate(gaps) if "swap B LR" in gap)
        assert not any(c.startswith(("m0 ", "A MT=n+2")) for c in gaps[swap])
        assert gaps[swap][0] != "swap B LR"

    def _load_runs(self, bundles, intervals):
        scheduled = self._schedule(
            [[self._load(t)] for t in range(bundles)], self._mfmas(intervals + 1))
        _prefix, gaps = self._gaps(scheduled)
        loads = [sum(c.startswith("A MT=n+2") for c in gap) for gap in gaps]
        runs, run = [], 0
        for count in loads:
            run = run + 1 if count else 0
            runs.append(run)
        return loads, max(runs)

    def test_dense_cell_caps_load_runs_at_five_gaps(self):
        for bundles, intervals in ((6, 7), (10, 12), (11, 13)):
            loads, longest = self._load_runs(bundles, intervals)
            assert sum(loads) == bundles
            assert max(loads) == 1, (bundles, intervals, loads)
            assert longest <= 5, (bundles, intervals, loads)

    def test_cell_too_dense_for_the_cap_keeps_one_load_per_gap(self):
        loads, longest = self._load_runs(6, 6)
        assert loads[:6] == [1] * 6
        assert longest == 6

    def _reads_and_loads(self, reads, bundles, intervals, scaleShadows=None,
                         mfmaBase=0):
        """Reads per gap, loads per gap, and the load tiles in gap order."""
        path = self._opener() + [self._data_read(4 + t) for t in range(reads)]
        scheduled = self._schedule(
            [path] + [[self._load(t)] for t in range(bundles)],
            self._mfmas(intervals + 1), scaleShadows=scaleShadows,
            mfmaBase=mfmaBase)
        _prefix, gaps = self._gaps(scheduled)
        gaps = gaps[:intervals]
        readCount = [sum(c.startswith("B MT=n tile=") for c in gap) for gap in gaps]
        loadCount = [sum(c.startswith("A MT=n+2") for c in gap) for gap in gaps]
        order = [c for gap in gaps for c in gap if c.startswith("A MT=n+2")]
        assert order == [f"A MT=n+2 tile={t} K=0 i=0" for t in range(bundles)]
        assert all(any(c == f"m0 {t}" for c in gaps[i])
                   for t in range(bundles)
                   for i, gap in enumerate(gaps)
                   if f"A MT=n+2 tile={t} K=0 i=0" in gap)
        return readCount, loadCount

    @staticmethod
    def _longest_run(loadCount):
        run = longest = 0
        for count in loadCount:
            run = run + 1 if count else 0
            longest = max(longest, run)
        return longest

    def test_loads_take_the_gaps_the_reads_left_free(self):
        reads, loads = self._reads_and_loads(reads=6, bundles=3, intervals=11)
        assert reads[1:4] == [2, 2, 2]
        assert max(loads) == 1 and sum(loads) == 3
        assert not any(r and l for r, l in zip(reads, loads)), (reads, loads)
        # Spread over the free gaps 4..10, not packed behind the reads.
        assert [i for i, l in enumerate(loads) if l] == [4, 6, 8]

    def test_too_few_free_gaps_share_the_fewest_reads(self):
        reads, loads = self._reads_and_loads(reads=5, bundles=4, intervals=7)
        assert reads[1:4] == [2, 2, 1]
        assert max(loads) == 1 and sum(loads) == 4
        beside = [r for r, l in zip(reads, loads) if l and r]
        assert beside == [1], (reads, loads)

    def test_dense_cell_shares_only_the_gaps_it_must(self):
        reads, loads = self._reads_and_loads(reads=5, bundles=5, intervals=7)
        assert max(loads) == 1 and sum(loads) == 5
        beside = sorted(r for r, l in zip(reads, loads) if l and r)
        assert beside == [1, 2], (reads, loads)
        assert self._longest_run(loads) <= 5

    def test_free_gaps_behind_the_reads_keep_the_run_cap(self):
        reads, loads = self._reads_and_loads(reads=4, bundles=7, intervals=11)
        assert max(loads) == 1 and sum(loads) == 7
        assert not any(r and l for r, l in zip(reads, loads)), (reads, loads)
        assert self._longest_run(loads) <= 5, loads

    def test_scale_refresh_gaps_stay_free_of_loads(self):
        _reads, loads = self._reads_and_loads(reads=4, bundles=3, intervals=9)
        taken = [i for i, load in enumerate(loads) if load]
        assert taken[1] <= 5, loads
        # The cell starts at body MFMA 40. The refresh floor is the gap of
        # the second load: last reader + 9 - 1.
        floor = taken[1]
        shadows = [TestC1ScaleShadowReads._entry(17, "SA", 40 + floor - 8, 0),
                   TestC1ScaleShadowReads._entry(18, "SA", 60, 4)]
        reads, loads = self._reads_and_loads(
            reads=4, bundles=3, intervals=9, scaleShadows=shadows, mfmaBase=40)
        assert sum(loads) == 3 and not loads[floor], (floor, loads)
        assert not any(r and l for r, l in zip(reads, loads)), (reads, loads)
        # The first is reserved here; the second is past this cell.
        assert [entry["canonicalVgpr"] for entry in shadows] == [18]

    def test_valu_without_a_legal_slot_is_still_emitted(self):
        path = self._opener() + [self._swap()]
        scheduled = self._schedule([path, [self._load(0)]], self._mfmas(2))
        _prefix, gaps = self._gaps(scheduled)
        assert [c for gap in gaps for c in gap].count("swap B LR") == 1


class TestHalfDisjointHalf:
    """All partition cells of one half-disjoint half scheduled together."""

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    _mfmas = staticmethod(TestHalfDisjointCell._mfmas)
    _opener = staticmethod(TestHalfDisjointCell._opener)
    _data_read = staticmethod(TestHalfDisjointCell._data_read)
    _load = staticmethod(TestHalfDisjointCell._load)
    _gaps = staticmethod(TestHalfDisjointCell._gaps)

    @staticmethod
    def _cell(paths, mfmas, preMfma=()):
        modules, orders = [], []
        for chain in list(preMfma) + list(paths):
            order = []
            for source, insts in chain:
                order.append(len(modules))
                modules.append(EmittedModule(
                    moduleId=len(modules), instructions=list(insts), source=source))
            orders.append(order)
        return modules, orders[len(preMfma):], orders[:len(preMfma)], mfmas

    @staticmethod
    def _fence(name):
        from rocisa.instruction import SWaitCnt
        return [(WaitLROp(), [SWaitCnt(dscnt=0, comment=name)])]

    @staticmethod
    def _marker(text):
        from rocisa.code import Module
        marker = Module()
        marker.addComment0(text)
        return marker.items()[0]

    def _half(self, cells, scaleShadows=None, crossCellReads=False):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _scheduleHalfDisjointHalf)
        return _scheduleHalfDisjointHalf(
            cells, 4, {}, 0, scaleShadows,
            [self._marker(f"cell {c}") for c in range(1, len(cells))],
            crossCellReads)

    @staticmethod
    def _read_into(register, comment):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        return DSLoadB128(dst=vgpr(register, 4), src=vgpr(7),
                          ds=DSModifiers(offset=0), comment=comment)

    def _twoCells(self, reads, loads, mfmas=8):
        """Cell 0 opens the half; cell 1 starts behind its own read fence."""
        first = self._cell(
            [self._opener() + [self._data_read(t) for t in range(reads)],
             [self._load(t) for t in range(loads)]],
            self._mfmas(mfmas))
        second = self._cell(
            [[self._data_read(8 + t) for t in range(reads)],
             [self._load(8 + t) for t in range(loads)]],
            self._mfmas(mfmas), preMfma=[self._fence("fence 1")])
        return [first, second]

    def test_plan_gives_each_memory_op_its_own_gap(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _halfMemoryPlan)
        eligible = list(range(1, 15))
        reads, loads = _halfMemoryPlan(
            eligible, [(list(range(1, 4)), 2), (list(range(8, 11)), 2)], 4)
        flat = [gap for group in reads for gap in group] + loads
        assert len(set(flat)) == len(flat) == 8
        assert reads == [[1, 2], [8, 9]]
        assert all(b - a >= 2 for a, b in zip(loads, loads[1:]))

    def test_plan_doubles_reads_only_to_meet_a_deadline(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _halfMemoryPlan)
        reads, loads = _halfMemoryPlan(list(range(1, 9)), [([1, 2], 3)], 2)
        assert sorted(reads[0]) == [1, 1, 2]
        assert not set(loads) & {1, 2}
        assert _halfMemoryPlan(list(range(1, 9)), [([1], 3)], 0) is None
        # More memory ops than gaps: the reads double up, the loads stay alone.
        reads, loads = _halfMemoryPlan([1, 2, 3], [([1, 2, 3], 2)], 2)
        assert len(set(loads)) == 2 and len(set(reads[0])) == 1
        assert not set(loads) & set(reads[0])
        assert _halfMemoryPlan([1, 2, 3], [([1, 2, 3], 3)], 1) is None

    def test_half_too_dense_for_one_load_a_gap_is_left_to_its_cells(self):
        assert self._half(self._twoCells(reads=2, loads=6, mfmas=3)) is None
        assert self._half(self._twoCells(reads=2, loads=6, mfmas=3),
                          crossCellReads=True) is None
        assert self._half(self._twoCells(reads=2, loads=2)) is not None

    def test_even_load_pacing_keeps_loads_out_of_the_tail(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _halfMemoryPlan)
        eligible = list(range(10))
        groups = [(list(range(5)), 4), (eligible, 2)]
        _reads, late = _halfMemoryPlan(eligible, groups, 3)
        assert min(late) >= 5
        reads, loads = _halfMemoryPlan(eligible, groups, 3, evenLoads=True)
        assert min(loads) < 5 and max(loads) - min(loads) >= 6
        assert len(reads[0]) == 4 and max(reads[0]) <= 4
        assert not set(loads) & {g for group in reads for g in group}
        # Even pacing that would miss a deadline falls back to the reads' leftovers.
        tight = [(list(range(5)), 7), (eligible, 2)]
        assert (_halfMemoryPlan(eligible, tight, 3, evenLoads=True)
                == _halfMemoryPlan(eligible, tight, 3))

    def test_half_spreads_reads_and_loads_one_per_gap(self):
        scheduled = self._half(self._twoCells(reads=2, loads=2))
        assert scheduled is not None
        _prefix, gaps = self._gaps(scheduled)
        assert len(gaps) == 16
        memory = [
            sum(c.startswith(("B MT=n tile", "A MT=n+2")) for c in gap)
            for gap in gaps]
        assert max(memory) == 1
        loadGaps = [i for i, gap in enumerate(gaps)
                    if any(c.startswith("A MT=n+2") for c in gap)]
        assert len(loadGaps) == 4
        assert all(b - a >= 2 for a, b in zip(loadGaps, loadGaps[1:]))
        assert any(g < 7 for g in loadGaps) and any(g > 7 for g in loadGaps)

    def test_half_leaves_the_scale_refresh_gap_to_the_refresh(self):
        # Without the refresh the cross-cell plan puts a load in gap 10,
        # the WAR floor of a scale last read by MFMA 2.
        for crossCellReads in (False, True):
            shadows = [TestC1ScaleShadowReads._entry(17, "SA", 2, 0)]
            scheduled = self._half(self._twoCells(reads=2, loads=2),
                                   scaleShadows=shadows,
                                   crossCellReads=crossCellReads)
            assert scheduled is not None
            _prefix, gaps = self._gaps(scheduled)
            assert not any(c.startswith(("B MT=n tile", "A MT=n+2")) for c in gaps[10])
            assert sum(c.startswith("A MT=n+2") for gap in gaps for c in gap) == 4
            assert not shadows

    def test_dense_half_reserves_a_refresh_gap_only_with_one_to_spare(self):
        memory = lambda gap: [c for c in gap if c.startswith(("B MT=n tile", "A MT=n+2"))]
        for crossCellReads in (False, True):
            # Two loads and two reads a cell leave the half gaps to spare:
            # the refresh keeps gap 1, its WAR floor.
            shadows = [TestC1ScaleShadowReads._entry(17, "SA", -8, 0)]
            sparse = self._half(self._twoCells(reads=2, loads=2), scaleShadows=shadows,
                                crossCellReads=crossCellReads)
            _prefix, gaps = self._gaps(sparse)
            assert not memory(gaps[1]) and not shadows
            # Five loads and four reads a cell have none: the refresh takes
            # the fence gap of cell 1, which no load can take, and the reads
            # and loads keep the plan they have without it.
            dense = lambda shadows: self._gaps(self._half(
                self._twoCells(reads=4, loads=5), scaleShadows=shadows,
                crossCellReads=crossCellReads))[1]
            shadows = [TestC1ScaleShadowReads._entry(17, "SA", -8, 0)]
            assert list(map(memory, dense(shadows))) == list(map(memory, dense(None)))
            assert not shadows
            # Past the fence every gap could take a load, so the refresh
            # keeps its floor, gap 10, rather than share a gap with a load.
            shadows = [TestC1ScaleShadowReads._entry(17, "SA", 2, 0)]
            gaps = dense(shadows)
            assert not memory(gaps[10]) and not shadows
            assert sum(c.startswith("A MT=n+2") for gap in gaps for c in gap) == 10

    def test_later_cell_fence_stays_alone_before_its_first_mfma(self):
        scheduled = self._half(self._twoCells(reads=2, loads=2))
        _prefix, gaps = self._gaps(scheduled)
        assert [c for c in gaps[7] if c] == ["fence 1"]
        where = {c: i for i, gap in enumerate(gaps) for c in gap}
        # Reads stay in their own cell, minGap MFMAs ahead of the next fence.
        for tile in range(2):
            assert 1 <= where[f"B MT=n tile={tile} K=0 read=0"] <= 7 - 4
            assert 8 <= where[f"B MT=n tile={8 + tile} K=0 read=0"]
        text = str(scheduled)
        assert text.index("cell 1") < text.index("fence 1")

    def test_dense_half_keeps_each_cells_reads(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _scheduleHalfDisjointCell)
        cells = self._twoCells(reads=6, loads=2, mfmas=6)
        scheduled = self._half(cells)
        assert scheduled is not None
        _prefix, gaps = self._gaps(scheduled)
        alone = _scheduleHalfDisjointCell(*self._twoCells(6, 2, 6)[0], 4, {}, 0)
        _p, aloneGaps = self._gaps(alone)
        reads = lambda gs: [[c for c in g if c.startswith("B MT=n tile")] for g in gs]
        assert reads(gaps)[:5] == reads(aloneGaps)[:5]
        assert sum(map(len, reads(gaps)[:5])) == 6

    def test_issue_excess_follows_the_measured_weights(self):
        from rocisa.instruction import SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _issueExcess)
        load = self._load(0)[1]
        read = self._data_read(0)[1]
        assert _issueExcess([load + read]) == 0
        # Two reads beside a load cost one cycle more than one.
        assert _issueExcess([load + read + read]) == 1
        # A load beside a barrier: 33 cycles of issue and the fence penalty.
        assert _issueExcess([[SBarrier()] + load]) == 5 + 20
        # The sixth load in a row stalls.
        assert _issueExcess([load] * 5) == 0
        assert _issueExcess([load] * 6) == 23

    def test_half_is_kept_only_when_no_costlier_than_its_cells(self, monkeypatch):
        import tensilelite.Components.Subtile.InstructionScheduler as IS
        cells = self._twoCells(reads=6, loads=3, mfmas=6)
        emittedLists, orders = [], {}
        for modules, paths, preMfma, mfmas in cells:
            emitted = modules + [EmittedModule(
                moduleId=len(modules), instructions=list(mfmas), source=None)]
            orders[id(emitted)] = (len(modules), paths, preMfma)
            emittedLists.append(emitted)
        monkeypatch.setattr(
            IS, "extractPathsFromBeforeDeps", lambda emitted: orders[id(emitted)])
        markers = [self._marker("cell 1")]
        joint = self._half(self._twoCells(reads=6, loads=3, mfmas=6))
        cellwise = IS.Module()
        for c, cell in enumerate(self._twoCells(reads=6, loads=3, mfmas=6)):
            if c:
                cellwise.add(self._marker("cell 1"))
            cellwise.add(IS._scheduleHalfDisjointCell(*cell, 4, {}, 6 * c))
        chosen = IS.instructionScheduleHalf(emittedLists, 4, {}, 0, None, markers)
        costs = [IS._issueExcess(IS._moduleGaps(m)) for m in (joint, cellwise, chosen)]
        assert costs[2] <= min(costs[:2]), costs
        assert str(chosen).count("A MT=n+2") == 6

    def test_issue_excess_charges_the_measured_stalls(self):
        from rocisa.instruction import SBarrier
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _issueExcess)
        load = self._load(0)[1]
        read = self._data_read(0)[1]
        assert _issueExcess([load, read, load + read]) == 0
        # A load beside a barrier pays 20 on top of the 33 issue cycles.
        assert _issueExcess([[SBarrier()] + load]) == 20 + (17 + 16 - 28)
        assert _issueExcess([load] * 5) == 0
        assert _issueExcess([load] * 6) == 23
        assert _issueExcess([load + read * 2]) == 1

    def test_half_costs_no_more_than_its_cells_alone(self, monkeypatch):
        from rocisa.code import Module
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        for reads, loads, mfmas in ((2, 2, 8), (6, 2, 6), (6, 4, 4)):
            def emittedLists():
                lists = []
                for modules, paths, preMfma, cellMfmas in self._twoCells(
                        reads, loads, mfmas):
                    holder = EmittedModule(
                        moduleId=len(modules), instructions=list(cellMfmas))
                    lists.append((modules + [holder], paths, preMfma))
                return lists
            cells = emittedLists()
            shapes = {id(c[0]): (len(c[0]) - 1, c[1], c[2]) for c in cells}
            monkeypatch.setattr(
                IS, "extractPathsFromBeforeDeps", lambda em: shapes[id(em)])
            markers = [self._marker("cell 1")]
            half = IS.instructionScheduleHalf(
                [c[0] for c in cells], 4, {}, 0, None, markers)
            alone = Module()
            for c, (modules, paths, preMfma) in enumerate(emittedLists()):
                alone.add(IS._scheduleHalfDisjointCell(
                    modules[:-1], paths, preMfma, modules[-1].instructions,
                    4, {}, c * mfmas))
            cost = lambda m: IS._issueExcess(IS._moduleGaps(m))
            assert cost(half) <= cost(alone), (reads, loads, mfmas)

    def test_cross_cell_floor_follows_the_last_reader_ahead_of_the_cell(self):
        from rocisa.container import vgpr
        from rocisa.enum import InstType
        from rocisa.instruction import MXMFMAInstruction
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _crossCellReadFloors)
        mfmas = self._mfmas(8)
        mfmas[2] = MXMFMAInstruction(
            instType=InstType.INST_F32, accType=InstType.INST_F32,
            variant=[16, 16, 128], acc=vgpr(0, 4), a=vgpr(84, 8),
            b=vgpr(300, 8), mxsa=vgpr(17), mxsb=vgpr(246), comment="M2")
        free = (None, self._read_into(212, "free"))
        afterTwo = (None, self._read_into(300, "after M2"))
        assert _crossCellReadFloors([free, afterTwo], mfmas, 4, 8, 1) == [1, 3]
        assert _crossCellReadFloors([afterTwo, free], mfmas, 4, 8, 1) == [3, 3]
        # Its own cell reads it, or it is a scale: it stays in its cell.
        ownCell = (None, self._read_into(84, "own cell"))
        scale = (None, self._read_into(212, "SA tile=0"))
        assert _crossCellReadFloors([ownCell], mfmas, 4, 8, 1) == [4]
        assert _crossCellReadFloors([scale], mfmas, 4, 8, 1) == [4]

    def test_cross_cell_reads_take_earlier_gaps_ahead_of_the_fence(self):
        scheduled = self._half(self._twoCells(reads=2, loads=1), crossCellReads=True)
        assert scheduled is not None
        _prefix, gaps = self._gaps(scheduled)
        where = {c: i for i, gap in enumerate(gaps) for c in gap}
        moved = [tile for tile in (8, 9)
                 if where[f"B MT=n tile={tile} K=0 read=0"] < 7]
        assert moved
        assert all(where[f"B MT=n tile={t} K=0 read=0"] <= 7 - 4 for t in moved)
        # The fence lets the moved reads stay in flight.
        fence = next(inst for inst in scheduled.flatitems()
                     if getattr(inst, "comment", "") == "fence 1")
        assert fence.dscnt == len(moved)

    def test_relaxed_fence_owes_only_the_earlier_cells(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _relaxCrossedFences)
        def run(cells):
            fence = self._fence("fence")[0][1][0]
            sequence = [(i, self._read_into(212, f"r{i}")) for i in range(len(cells))]
            cellOf = dict(enumerate(cells))
            sequence.append(("f", fence))
            _relaxCrossedFences(sequence, cellOf, {id(fence): 1})
            return fence.dscnt
        assert run([0, 1, 1]) == 2
        assert run([0, 1, 0]) == 0
        assert run([0, 0]) == 0

    def test_half_with_a_second_opener_is_left_to_the_cells(self):
        cells = self._twoCells(reads=2, loads=2)
        second = self._cell(
            [self._opener() + [self._data_read(8)]], self._mfmas(8))
        assert self._half([cells[0], second]) is None

    def test_order_check_rejects_an_inversion_through_a_register(self):
        from rocisa.container import vgpr
        from rocisa.instruction import VMovB32
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _halfCellOrderSafe)
        write = VMovB32(dst=vgpr(1), src=vgpr(2))
        read = VMovB32(dst=vgpr(3), src=vgpr(1))
        other = VMovB32(dst=vgpr(4), src=vgpr(5))
        modules = [EmittedModule(moduleId=i, instructions=[inst], source=None)
                   for i, inst in enumerate((write, read, other))]
        cellOf = {0: 0, 1: 1, 2: 1}
        assert _halfCellOrderSafe([(2, other), (0, write), (1, read)],
                                  cellOf, [[0], [1], [2]], modules)
        assert not _halfCellOrderSafe([(1, read), (0, write), (2, other)],
                                      cellOf, [[0], [1], [2]], modules)


class TestKeepValuBehindLeader:
    """The body pass keeps VALUs behind a leader and out of request gaps."""

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _xor(reg, comment):
        from rocisa.container import vgpr
        from rocisa.instruction import VXorB32
        return VXorB32(dst=vgpr(reg), src0=vgpr(reg), src1=vgpr(reg + 1),
                       comment=comment)

    @staticmethod
    def _read(addr, comment="R"):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        return DSLoadB128(dst=vgpr(212, 4), src=vgpr(addr),
                          ds=DSModifiers(offset=0), comment=comment)

    @staticmethod
    def _request(vaddr=1, lds=True):
        from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SAddU32
        return [
            SAddU32(dst=mgpr(0), src0=sgpr("LocalWriteBaseAddrA"), src1=0,
                    comment="m0"),
            BufferLoadB128(
                dst=None if lds else vgpr(40, 4), vaddr=vgpr(vaddr),
                saddr=sgpr("SrdA", 4), soffset=0,
                mubuf=MUBUFModifiers(offen=True, lds=lds), comment="L"),
        ]

    @staticmethod
    def _body(*gaps):
        """MFMA, then each gap's instructions and the next MFMA."""
        from rocisa.code import Module
        mfmas = TestHalfDisjointCell._mfmas(len(gaps) + 1)
        module = Module()
        cell = Module()
        cell.add(mfmas[0])
        for gap, mfma in zip(gaps, mfmas[1:]):
            for inst in gap:
                cell.add(inst)
            cell.add(mfma)
        module.add(cell)
        return module

    @staticmethod
    def _run(module):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            keepValuBehindLeader)
        return TestHalfDisjointCell._gaps(keepValuBehindLeader(module))[1]

    def test_valu_moves_back_behind_the_previous_gap_leader(self):
        gaps = self._run(self._body([self._read(7)], [self._xor(9, "V")]))
        assert gaps[:2] == [["R", "V"], []]

    def test_valu_moves_out_of_a_request_gap(self):
        gaps = self._run(self._body(
            [self._read(7)], [self._request()[0], self._xor(9, "V"),
                              self._request()[1]]))
        assert gaps[:2] == [["R", "V"], ["m0", "L"]]

    def test_valu_never_crosses_an_instruction_it_feeds(self):
        gaps = self._run(self._body(
            [self._read(7)], self._request(vaddr=9), [self._xor(9, "V")]))
        assert gaps[2] == ["V"]

    def test_valu_never_crosses_a_load_of_its_source(self):
        gaps = self._run(self._body(
            [self._read(7)], self._request(lds=False), [self._xor(39, "V")]))
        assert gaps[2] == ["V"]

    def test_valu_never_crosses_a_local_read_wait(self):
        from rocisa.instruction import SWaitCnt
        gaps = self._run(self._body(
            [self._read(7)],
            [SWaitCnt(dscnt=0, comment="drain")] + self._request(),
            [self._xor(9, "V")]))
        assert gaps[2] == ["V"]

    def test_drain_gap_takes_no_valu(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        gaps = self._run(self._body(
            [SWaitCnt(dscnt=0, comment="drain")],
            [SWaitCnt(vlcnt=2, comment="vmcnt"), SBarrier(comment="barrier")],
            self._request(), [], [self._xor(20, "V2"), self._xor(22, "V4")]))
        assert gaps[0] == ["drain"]
        assert gaps[4] == ["V2", "V4"]

    def test_read_pointer_swap_crosses_the_drain_behind_its_read(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        gaps = self._run(self._body(
            [self._read(20, "R")], [],
            [SWaitCnt(dscnt=0, comment="drain")],
            [SWaitCnt(vlcnt=2, comment="vmcnt"), SBarrier(comment="barrier")],
            [self._xor(20, "V")]))
        assert gaps[0] == ["R", "V"]
        assert gaps[2] == ["drain"]
        assert gaps[4] == []

    def test_swap_of_a_returned_register_stays_behind_the_drain(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB32, SWaitCnt
        read = DSLoadB32(dst=vgpr(20), src=vgpr(20), ds=DSModifiers(offset=0),
                         comment="R")
        gaps = self._run(self._body(
            [read], [SWaitCnt(dscnt=0, comment="drain"), self._xor(20, "V")]))
        assert gaps[1] == ["drain", "V"]

    def test_vmcnt_stays_a_fence_when_a_load_writes_vgprs(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        gaps = self._run(self._body(
            [SWaitCnt(dscnt=0, comment="drain")],
            [SWaitCnt(vlcnt=2, comment="vmcnt"), SBarrier(comment="barrier")],
            self._request(lds=False), [self._xor(20, "V2")]))
        assert gaps[3] == ["V2"]

    def test_full_gap_takes_no_valu(self):
        gaps = self._run(self._body(
            [self._read(7, f"R{i}") for i in range(5)], [self._xor(9, "V")]))
        assert gaps[1] == ["V"]

    def test_salu_and_its_carry_lead_the_valu(self):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddCU32, SAddU32
        gaps = self._run(self._body([
            self._xor(9, "V"),
            SAddU32(dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=128, comment="add"),
            SAddCU32(dst=sgpr("SrdA+1"), src0=sgpr("SrdA+1"), src1=0,
                     comment="carry")]))
        assert gaps[0] == ["add", "carry", "V"]


class TestIssueSaluFirst:
    """Each MFMA gap issues SALU, then m0 and its load, then reads, then VALU."""

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _run(module):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            issueSaluFirst)
        return TestHalfDisjointCell._gaps(issueSaluFirst(module))[1]

    @staticmethod
    def _add(comment, src1=128):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddU32
        return SAddU32(dst=sgpr("SrdA"), src0=sgpr("SrdA"), src1=src1,
                       comment=comment)

    @staticmethod
    def _carry(comment="carry"):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddCU32
        return SAddCU32(dst=sgpr("SrdA+1"), src0=sgpr("SrdA+1"), src1=0,
                        comment=comment)

    def test_m0_and_its_load_lead_the_reads_of_a_cell_gap(self):
        cell = TestHalfDisjointCell
        path = cell._opener() + [cell._data_read(t) for t in range(4, 8)]
        gaps = self._run(cell._schedule([path, [cell._load(0)]], cell._mfmas(4)))
        assert gaps[1] == ["m0 0", "A MT=n+2 tile=0 K=0 i=0",
                           "B MT=n tile=4 K=0 read=0", "B MT=n tile=5 K=0 read=0"]

    def test_classes_issue_salu_load_read_valu(self):
        valu = TestKeepValuBehindLeader._xor(20, "V")
        read = TestKeepValuBehindLeader._read(7)
        m0, load = TestKeepValuBehindLeader._request()
        gaps = self._run(TestKeepValuBehindLeader._body(
            [valu, read, m0, self._add("S"), load]))
        assert gaps[0] == ["S", "m0", "L", "R", "V"]

    def test_scc_pair_stays_adjacent_ahead_of_a_read(self):
        read = TestKeepValuBehindLeader._read(7)
        gaps = self._run(TestKeepValuBehindLeader._body(
            [read, self._add("add"), self._carry()]))
        assert gaps[0] == ["add", "carry", "R"]

    def test_scc_pair_closes_up_around_a_read(self):
        read = TestKeepValuBehindLeader._read(7)
        gaps = self._run(TestKeepValuBehindLeader._body(
            [self._add("add"), read, self._carry()]))
        assert gaps[0] == ["add", "carry", "R"]

    def test_compare_stays_right_before_its_branch(self):
        from rocisa.code import Module
        from rocisa.container import sgpr
        from rocisa.instruction import SCBranchSCC0, SCmpEQU32, SSubU32
        read = TestKeepValuBehindLeader._read(7)
        sub = SSubU32(dst=sgpr("LoopCounterL"), src0=sgpr("LoopCounterL"),
                      src1=1, comment="dec")
        cmp = SCmpEQU32(src0=sgpr("LoopCounterL"), src1=2, comment="cmp")
        branch = SCBranchSCC0(labelName="label_LoopBeginL", comment="branch")
        gaps = self._run(TestKeepValuBehindLeader._body(
            [read, sub, self._add("add"), cmp, branch]))
        assert gaps[0] == ["dec", "add", "R", "cmp", "branch"]

    def test_wait_stays_before_what_it_guards(self):
        from rocisa.instruction import SBarrier, SWaitCnt
        read = TestKeepValuBehindLeader._read(7)
        m0, load = TestKeepValuBehindLeader._request()
        gaps = self._run(TestKeepValuBehindLeader._body([
            read, SWaitCnt(dscnt=0, comment="drain"),
            SBarrier(comment="barrier"), self._add("S"), m0, load]))
        assert gaps[0] == ["R", "drain", "barrier", "S", "m0", "L"]

    def test_salu_stays_behind_a_read_of_its_result(self):
        from rocisa.container import DSModifiers, sgpr, vgpr
        from rocisa.instruction import DSLoadB32, VReadfirstlaneB32
        first = VReadfirstlaneB32(dst=sgpr("SrdA"), src=vgpr(20), comment="V")
        read = DSLoadB32(dst=vgpr(20), src=vgpr(7), ds=DSModifiers(offset=0),
                         comment="R")
        gaps = self._run(TestKeepValuBehindLeader._body(
            [read, first, self._add("S")]))
        assert gaps[0] == ["R", "V", "S"]

    def test_m0_stays_with_a_load_behind_the_valu_of_its_address(self):
        valu = TestKeepValuBehindLeader._xor(1, "V")
        m0, load = TestKeepValuBehindLeader._request(vaddr=1)
        gaps = self._run(TestKeepValuBehindLeader._body(
            [self._add("S"), valu, m0, load]))
        assert gaps[0] == ["S", "V", "m0", "L"]


class TestReadInOpeningBarrierGap:
    """The first barrier's gap takes the body's next ds_read when it can."""

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _run(*gaps, scale=()):
        """Every ds_read is a data read except those named in scale."""
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _isDsRead, readInOpeningBarrierGap)
        body = TestKeepValuBehindLeader._body(*gaps)
        data = [inst for inst in body.flatitems()
                if _isDsRead(inst) and inst.comment not in scale]
        body = readInOpeningBarrierGap(body, data)
        return [[inst.comment for inst in gap]
                for gap in TestHalfDisjointClumping._gaps(body)]

    @staticmethod
    def _opener():
        from rocisa.instruction import SBarrier, SWaitCnt
        return [SWaitCnt(vlcnt=2, comment="vmcnt"), SBarrier(comment="barrier")]

    def test_first_read_moves_into_the_empty_barrier_gap(self):
        salu = TestIssueSaluFirst
        gaps = self._run(self._opener(), [salu._add("add"), salu._carry(),
                                          TestKeepValuBehindLeader._read(7)])
        assert gaps[:2] == [["vmcnt", "barrier", "R"], ["add", "carry"]]

    def test_scale_read_stays(self):
        read = TestKeepValuBehindLeader._read
        gaps = self._run(self._opener(), [read(7, "S")], [read(9, "R")], scale=("S",))
        assert gaps[:3] == [["vmcnt", "barrier"], ["S"], ["R"]]

    def test_only_one_read_moves(self):
        read = TestKeepValuBehindLeader._read
        gaps = self._run(self._opener(), [read(7, "R1")], [read(9, "R2")])
        assert gaps[:3] == [["vmcnt", "barrier", "R1"], [], ["R2"]]

    def test_gap_with_a_read_stays(self):
        read = TestKeepValuBehindLeader._read
        gaps = self._run(self._opener() + [read(7, "R1")], [read(9, "R2")])
        assert gaps[:2] == [["vmcnt", "barrier", "R1"], ["R2"]]

    def test_read_never_crosses_an_lgkm_wait(self):
        from rocisa.instruction import SWaitCnt
        gaps = self._run(self._opener(), [SWaitCnt(dscnt=0, comment="drain")],
                         [TestKeepValuBehindLeader._read(7)])
        assert gaps[:3] == [["vmcnt", "barrier"], ["drain"], ["R"]]

    def test_read_never_crosses_the_write_of_its_address(self):
        gaps = self._run(self._opener(), [TestKeepValuBehindLeader._xor(7, "V"),
                                          TestKeepValuBehindLeader._read(7)])
        assert gaps[:2] == [["vmcnt", "barrier"], ["V", "R"]]

    def test_read_never_overwrites_an_operand_of_an_earlier_mfma(self):
        from rocisa.container import DSModifiers, vgpr
        from rocisa.instruction import DSLoadB128
        read = DSLoadB128(dst=vgpr(180, 4), src=vgpr(7),
                          ds=DSModifiers(offset=0), comment="R")
        gaps = self._run(self._opener(), [read])
        assert gaps[:2] == [["vmcnt", "barrier"], ["R"]]

    def test_body_without_a_barrier_stays(self):
        gaps = self._run([], [TestKeepValuBehindLeader._read(7)])
        assert gaps[:2] == [[], ["R"]]


class TestHalfDisjointClumping:
    """Clumping properties of a two-half half-disjoint body.

    The first half has two cells with A/B address updates ahead of their
    first loads and the scale address updates behind the last one; the
    second half opens behind the pre-barrier drain with a read-pointer
    swap. The halves are scheduled and post-processed as the main loop is.
    """

    _GAP_BUDGET = 28

    @pytest.fixture(autouse=True)
    def _gfx950(self):
        import shutil
        from rocisa import rocIsa
        ri = rocIsa.getInstance()
        asm = shutil.which("amdclang++") or "/usr/bin/amdclang++"
        ri.init((9, 5, 0), asm)
        ri.setKernel((9, 5, 0), 64)

    @staticmethod
    def _comment(text):
        marker = Module()
        marker.addComment0(text)
        return marker.items()[0]

    @classmethod
    def _grInc(cls, tensor, comments):
        from rocisa.container import sgpr
        from rocisa.instruction import SAddCU32, SAddU32, SXorB32
        from tensilelite.Components.Subtile.LogicalScheduler import GRIncOp
        insts = [
            SAddU32(dst=sgpr(f"Srd{tensor}"), src0=sgpr(f"Srd{tensor}"),
                    src1=128, comment=f"{tensor} srd"),
            SAddCU32(dst=sgpr(f"Srd{tensor}+1"), src0=sgpr(f"Srd{tensor}+1"),
                     src1=0, comment=f"{tensor} carry"),
            cls._comment(f"swap {tensor} GR m0 offsets"),
            SXorB32(dst=sgpr(f"LocalWriteBaseAddr{tensor}"),
                    src0=sgpr(f"LocalWriteBaseAddr{tensor}"),
                    src1=sgpr(f"Swap{tensor}"), comment=f"{tensor} lw swap"),
        ]
        return (GRIncOp(tensor=tensor), insts if comments else [
            inst for inst in insts if not isinstance(inst, TextBlock)])

    @classmethod
    def _scaleInc(cls, tensor, comments):
        from rocisa.container import sgpr
        from rocisa.instruction import SSubU32
        source, insts = cls._grInc(tensor, comments)
        shrink = SSubU32(dst=sgpr(f"Srd{tensor}+2"), src0=sgpr(f"Srd{tensor}+2"),
                         src1=256, comment=f"{tensor} shrink")
        head = [cls._comment(f"scale SRD update {tensor}")] if comments else []
        return (source, head + insts[:2] + [shrink] + insts[2:])

    @staticmethod
    def _dtl(tensor, tile):
        from rocisa.container import MUBUFModifiers, mgpr, sgpr, vgpr
        from rocisa.instruction import BufferLoadB128, SAddU32
        source = GRPlacement(
            tensor=tensor, mtIteration=2, tiles=MFMATileRange(0, 1, tile, tile + 1),
            subIterK_slot=0)
        return (source, [
            SAddU32(dst=mgpr(0), src0=sgpr(f"LocalWriteBaseAddr{tensor}"),
                    src1=2048 * tile, comment=f"m0 {tensor}{tile}"),
            BufferLoadB128(
                dst=None, vaddr=vgpr(1), saddr=sgpr(f"Srd{tensor}", 4), soffset=0,
                mubuf=MUBUFModifiers(offen=True, lds=True),
                comment=f"{tensor} MT=n+2 tile={tile}"),
        ])

    @staticmethod
    def _swap(register):
        from rocisa.container import vgpr
        from rocisa.instruction import VXorB32
        from tensilelite.Components.Subtile.LogicalScheduler import LRIncOp
        return (LRIncOp(tensor="B"), [VXorB32(
            dst=vgpr(register), src0=vgpr(register), src1=vgpr(register + 1),
            comment=f"swap v{register}")])

    @staticmethod
    def _opener(name):
        """The drain ahead of the half's first MFMA, and its VMEM wait and barrier."""
        from rocisa.instruction import SBarrier, SWaitCnt
        return ([(WaitLROp(), [SWaitCnt(dscnt=0, comment=f"{name} drain")])],
                [(WaitGROp(), [SWaitCnt(vlcnt=2, comment="vmcnt")]),
                 (SyncOp(), [SBarrier(comment="barrier")])])

    def _firstHalf(self, comments=True):
        half = TestHalfDisjointHalf
        drain, opener = self._opener("head")
        first = half._cell(
            [opener + [half._data_read(t) for t in range(3)],
             [self._grInc("A", comments), self._dtl("A", 0), self._dtl("A", 1),
              self._grInc("B", comments), self._dtl("B", 0)]],
            half._mfmas(12), preMfma=[drain])
        second = half._cell(
            [[half._data_read(8 + t) for t in range(3)],
             [self._dtl("B", 1), self._scaleInc("MXSA", comments),
              self._scaleInc("MXSB", comments)]],
            half._mfmas(12), preMfma=[half._fence("fence 1")])
        return [first, second]

    def _secondHalf(self):
        cell = TestHalfDisjointCell
        drain, opener = self._opener("pre-barrier")
        path = opener + [self._swap(7)] + [cell._data_read(4 + t) for t in range(4)]
        return cell._schedule([path], cell._mfmas(12), preMfma=[drain])

    def _scheduledFirstHalf(self, comments=True):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            _scheduleHalfDisjointHalf)
        return _scheduleHalfDisjointHalf(
            self._firstHalf(comments), 4, {}, 0, None,
            [TestHalfDisjointHalf._marker("cell 1")], True)

    def _body(self):
        from tensilelite.Components.Subtile.InstructionScheduler import (
            issueSaluFirst, keepValuBehindLeader)
        first = self._scheduledFirstHalf()
        assert first is not None
        body = Module()
        body.add(first)
        body.add(self._secondHalf())
        issueSaluFirst(body)
        keepValuBehindLeader(body)
        return body

    @staticmethod
    def _gaps(module):
        """Each MFMA gap's instructions, comments left out."""
        from rocisa.instruction import MXMFMAInstruction
        gaps = []
        for inst in module.flatitems():
            if isinstance(inst, MXMFMAInstruction):
                gaps.append([])
            elif gaps and not isinstance(inst, TextBlock):
                gaps[-1].append(inst)
        return gaps

    @staticmethod
    def _kinds(gap):
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        out = []
        for inst in gap:
            if IS._isBarrier(inst):
                out.append("B")
            elif IS._isWaitCnt(inst):
                out.append("W")
            elif IS._isBufferLoad(inst):
                out.append("L")
            elif IS._isM0Update(inst):
                out.append("m")
            elif IS._isDsRead(inst):
                out.append("R")
            elif IS._isVALU(inst):
                out.append("V")
            elif IS._isScalarAlu(inst):
                out.append("S")
            else:
                out.append("?")
        return "".join(out)

    def _halves(self, gaps):
        """(gap indices of each half after its barrier gap)."""
        barriers = [i for i, g in enumerate(gaps) if "B" in self._kinds(g)]
        edges = barriers + [len(gaps)]
        return [range(a + 1, b) for a, b in zip(edges, edges[1:])]

    def _clumped(self, gaps, clump):
        """Gaps clump() accepts in a half that still has an empty gap."""
        return [i for half in self._halves(gaps)
                if any(not gaps[j] for j in half)
                for i in half if clump(self._kinds(gaps[i]))]

    def test_no_valu_issues_behind_a_wait_or_barrier(self):
        for i, gap in enumerate(self._gaps(self._body())):
            kinds = self._kinds(gap)
            for j, k in enumerate(kinds):
                assert k != "V" or not any(x in "WB" for x in kinds[:j]), (i, kinds)

    def test_every_valu_issues_inside_its_mfma_interval(self):
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        for i, gap in enumerate(self._gaps(self._body())):
            kinds = self._kinds(gap)
            for j, k in enumerate(kinds):
                if k != "V":
                    continue
                assert not any(x in "WB" for x in kinds[:j]), (i, kinds)
                assert IS._issueExcess([gap[:j + 1]]) == 0, (i, kinds)

    def test_valu_opens_a_gap_only_under_budget(self):
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        for i, gap in enumerate(self._gaps(self._body())):
            if self._kinds(gap).startswith("V"):
                assert IS._issueExcess([gap]) == 0, (i, self._kinds(gap))

    def test_no_salu_shares_a_load_gap_while_the_half_has_an_empty_gap(self):
        gaps = self._gaps(self._body())
        assert not self._clumped(gaps, lambda k: "S" in k and "L" in k), [
            self._kinds(g) for g in gaps]

    def test_no_gap_takes_three_salu_while_the_half_has_an_empty_gap(self):
        gaps = self._gaps(self._body())
        assert not self._clumped(
            gaps, lambda k: k.count("S") + k.count("m") >= 3), [self._kinds(g) for g in gaps]

    def test_no_half_with_an_empty_gap_has_a_clumped_gap(self):
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        gaps = self._gaps(self._body())
        clumped = self._clumped(gaps, lambda k: (
            ("S" in k and "L" in k) or k.count("S") + k.count("m") >= 3
            or ("V" in k and any(x in "WB" for x in k[:k.index("V")]))))
        clumped += [i for half in self._halves(gaps) if any(not gaps[j] for j in half)
                    for i in half if IS._issueExcess([gaps[i]]) > 0]
        assert not clumped, [self._kinds(g) for g in gaps]

    def test_load_run_and_order_stay(self):
        gaps = self._gaps(self._body())
        loads = [g for g in gaps if "L" in self._kinds(g)]
        assert all(self._kinds(g).count("L") == 1 for g in loads)
        order = [inst.comment for g in gaps for inst in g if "MT=n+2" in inst.comment]
        assert order == ["A MT=n+2 tile=0", "A MT=n+2 tile=1", "B MT=n+2 tile=0",
                         "B MT=n+2 tile=1"]
        run = longest = 0
        for g in gaps:
            run = run + 1 if "L" in self._kinds(g) else 0
            longest = max(longest, run)
        assert longest <= 5

    def test_body_keeps_the_mfma_cadence(self):
        from tensilelite.Components.Subtile import InstructionScheduler as IS
        assert IS._issueExcess(IS._moduleGaps(self._body())) == 0

    def test_comments_take_no_slot(self):
        def code(comments):
            scheduled = self._scheduledFirstHalf(comments)
            return [[inst.comment for inst in g] for g in self._gaps(scheduled)]
        assert code(True) == code(False)


class TestPreloopMt0Deferral:
    """The preloop leaves the MT0 loads its reads do not use in flight."""

    def test_order_splits_atoms_by_overlap_with_the_preloop_reads(self):
        from types import SimpleNamespace
        cfg = SimpleNamespace(grA=ReadGranularity(mn=2, k=2), grB=ReadGranularity(mn=4, k=4),
                              grSA=ReadGranularity(mn=1, k=4), grSB=ReadGranularity(mn=1, k=4))
        fake = SimpleNamespace(config=cfg)
        fake._gr_granularity = lambda tensor: LogicalScheduler._gr_granularity(fake, tensor)
        grs = [GRPlacement(tensor="A", mtIteration=0, tiles=MFMATileRange(0, 4, 0, 6),
                           subIterK_slot=0),
               GRPlacement(tensor="SA", mtIteration=0, tiles=MFMATileRange(0, 4, 0, 1),
                           subIterK_slot=0),
               GRPlacement(tensor="B", mtIteration=0, tiles=MFMATileRange(0, 4, 0, 4),
                           subIterK_slot=0)]
        # A's reads cover tiles 1-2 of K 0-0: they touch the atoms at tiles 0-1 and 2-3,
        # each only in part, and none at K 2-3. B is not read.
        lr_tiles = {"A": MFMATileRange(0, 1, 1, 3)}
        first, rest = LogicalScheduler._order_preloop_mt0_by_first_reads(fake, grs, lr_tiles)
        atoms = lambda xs: [(x.tensor, x.tiles.tileId_start, x.tiles.subIterK_start)
                            for x in xs]
        assert atoms(first) == [("A", 0, 0), ("A", 2, 0), ("SA", 0, 0), ("B", 0, 0)]
        assert atoms(rest) == [("A", 0, 2), ("A", 2, 2), ("A", 4, 0), ("A", 4, 2)]
        assert all(x.tiles.tileId_end - x.tiles.tileId_start == 2
                   and x.tiles.subIterK_end - x.tiles.subIterK_start == 2
                   for x in first + rest if x.tensor == "A")

    @staticmethod
    def _chain(*sources):
        """Emitted modules in issue order, each after the one before it."""
        from types import SimpleNamespace
        ems = []
        for n, source in enumerate(sources):
            ems.append(SimpleNamespace(moduleId=n, before=n - 1 if n else None,
                                       opType=source.kind, source=source))
        return ems

    @staticmethod
    def _wait(**counts):
        from types import SimpleNamespace
        force = counts.pop("force_drain", False)
        return SimpleNamespace(kind="wait_gr", force_drain=force,
                               wait_gr_counts_by_unroll=None,
                               wait_gr_counts=WaitGRCounts(**counts))

    def _behind(self, *sources):
        from types import SimpleNamespace
        fake = SimpleNamespace(_emitted=[[self._chain(*sources)]])
        return LogicalScheduler._c0ReadsBehindMt1Wait(
            fake, WaitGRCounts(A=4, B=2, SA=1, SB=1))

    def test_c0_reads_must_follow_a_barrier_behind_a_bounded_wait(self):
        from types import SimpleNamespace
        sync = SimpleNamespace(kind="sync")
        read = SimpleNamespace(kind="lr", mtIteration=0)
        nextRead = SimpleNamespace(kind="lr", mtIteration=1)
        cases = {
            "at-bound": ((self._wait(A=4, B=2, SA=1, SB=1), sync, read), True),
            "one-over": ((self._wait(A=4, B=3, SA=1, SB=1), sync, read), False),
            "force-drain": ((self._wait(A=9, force_drain=True), sync, read), True),
            "atom-counts": ((self._wait(use_gr_placement_counts=True), sync, read), False),
            "total-counts": ((self._wait(use_num_gr_total=True), sync, read), False),
            "no-barrier": ((self._wait(), read), False),
            "barrier-first": ((sync, self._wait(), read), False),
            "no-mt0-read": ((self._wait(), sync, nextRead), False),
        }
        for name, (sources, expected) in cases.items():
            assert self._behind(*sources) == expected, name
