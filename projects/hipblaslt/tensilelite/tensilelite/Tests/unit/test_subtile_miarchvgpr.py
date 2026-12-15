# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""AIHPBLAS-6231: MFMA and the store must share the leased D accumulators."""

from pathlib import Path
import re
from types import SimpleNamespace

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config
from test_streamk_partials_staging import _partials_block
from rocisa.enum import RegisterType
from rocisa.register import RegisterPool
from tensilelite.Common.DataType import DataType
from tensilelite.Components.Subtile.Kernel import CD_F32, CDTileGeometry, TileInfo
from tensilelite.KernelWriterModules import accToArchMapper, mapAcctoArchRegs

pytestmark = pytest.mark.unit
_CONFIG = Path(__file__).resolve().parents[1] / "common/gemm/gfx950/subtile_mxfp8_miarchvgpr.yaml"


@pytest.mark.parametrize("arch_vgpr", [False, True])
def test_d_tile_reserves_its_mfma_register_file(arch_vgpr):
    writer = SimpleNamespace(
        vgprPool=RegisterPool(0, RegisterType.Vgpr, defaultPreventOverflow=False),
        agprPool=RegisterPool(0, RegisterType.Accvgpr, defaultPreventOverflow=False),
        states=SimpleNamespace(regCaps={"PhysicalMaxVgpr": 512, "MaxVgpr": 256},
                               subtileSpilledDRanges=[]),
    )
    tile = object.__new__(TileInfo)
    tile.geometry = CD_F32
    tile.localMMATileGrid = [2, 2]
    tile.mmaTileRegCount = 4
    tile.allocVgprTileRegisters_legacy(writer, {"MIArchVgpr": arch_vgpr})
    pool = writer.vgprPool if arch_vgpr else writer.agprPool
    indices = []
    for slot in tile.vgprTiles:
        assert slot.regList.pool is pool
        assert slot.regList.is_vgpr == arch_vgpr
        indices.extend(slot.regList.indices)
    # A scratch lease must never reuse any live accumulator.
    scratch = pool.checkOutAligned(4, 4, tag="scratch")
    assert not set(indices) & set(range(scratch, scratch + 4))
    pool.checkIn(scratch)
    for slot in tile.vgprTiles:
        pool.checkIn(slot.regList.indices[0])


@pytest.mark.parametrize("write", [False, True])
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("base", [None, 20])
@pytest.mark.parametrize("source_swap", [False, True])
def test_arch_accumulator_mapping_uses_persistent_base(write, compact, base, source_swap):
    kernel = {
        "MatrixInstM": 16, "MatrixInstN": 16, "MatrixInstBM": 1, "MatrixInstBN": 1,
        "WavefrontSize": 64, "VectorWidthA": 1, "VectorWidthB": 1,
        "MIWaveTile": [2, 2], "MIRegPerOut": 1, "SourceSwap": source_swap,
        "MIArchVgpr": True, "CompactLoopStore": compact,
        "ProblemType": {"DataType": DataType("F8")},
    }
    module = mapAcctoArchRegs(kernel, write=write, spilledVgprBase=base)
    mapping, _ = accToArchMapper(kernel)
    for src_idx, dest_idx in mapping.items():
        instruction = module.items()[dest_idx]
        accumulator = instruction.dst if write else instruction.srcs[0]
        expected = f"v{base + src_idx}" if base is not None else f"v[vgprValuC+{src_idx}]"
        assert str(accumulator) == expected


@pytest.mark.parametrize("plsin", [False, True])
@pytest.mark.parametrize("mi", [
    [16, 16, 128, 1, 1, 2, 2, 2, 1],
    [16, 16, 128, 1, 1, 2, 4, 2, 1],
    [16, 16, 128, 1, 1, 4, 4, 2, 2],
], ids=["repro", "partials-overlap", "woven-store"])
def test_repro_mfma_and_store_use_leased_accumulators(plsin, mi, monkeypatch, tmp_path):
    leases = []
    original = TileInfo.allocVgprTileRegisters_legacy

    def capture(tile, writer, kernel):
        original(tile, writer, kernel)
        if isinstance(tile.geometry, CDTileGeometry):
            assert kernel["MIArchVgpr"]
            registers = set()
            for slot in tile.vgprTiles:
                assert slot.regList.pool is writer.vgprPool
                registers.update(slot.regList.indices)
            leases.append(registers)

    monkeypatch.setattr(TileInfo, "allocVgprTileRegisters_legacy", capture)
    config = yaml.safe_load(_CONFIG.read_text())
    for option in config["BenchmarkProblems"][0][1]["ForkParameters"]:
        if "PostLoopStoreInNll" in option:
            option["PostLoopStoreInNll"] = [plsin]
        if "MatrixInstruction" in option:
            option["MatrixInstruction"] = [mi]
    path = tmp_path / "repro.yaml"
    path.write_text(yaml.safe_dump(config))
    results = emit_kernels_from_config(path, limit=1, arch="gfx950", canonical=False,
                                      expected_fork_count=1)
    assert len(results) == len(leases) == 1
    for (name, assembly, error), registers in zip(results, leases):
        assert error == 0, (name, error)
        mfma = re.findall(r"^v_mfma_scale_\S+ v\[(\d+):(\d+)\]", assembly, re.M)
        assert mfma, name
        for lo, hi in mfma:
            assert set(range(int(lo), int(hi) + 1)) <= registers
        copies = re.findall(r"^v_mov_b32 .*?, v(\d+)\s+// copy MI out reg to vreg", assembly, re.M)
        assert copies, name
        assert set(map(int, copies)) <= registers
        staged, sources, stored, sets = _partials_block(assembly)
        assert {kind for kind, _ in sources} == {"v"}
        assert {reg for _, reg in sources} == registers
        assert len(sources) == len(registers)
        assert not registers.intersection(staged), "partials staging overwrote live D"
        assert stored and set(stored) <= set(staged)
        assert sets[:1] == [0], "partials staging must use absolute pool indices"
        assert_assembles(assembly, name)
