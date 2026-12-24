# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""WTCB must keep each WMMA operand paired with the scales of its own rows."""

import re

import pytest

import test_b_priority_wave_layout as wave_layout
from test_segment_interleave_policy import _check_split_mxsa_addresses, _execute_scale_addresses

pytestmark = pytest.mark.unit
_gp_gfx1250 = wave_layout._gp_gfx1250
derive = wave_layout.derive


@pytest.mark.parametrize("dtype,block,scale", [("F8", 32, "E8"), ("F4", 32, "E8"),
                                              ("F4", 16, "F8"), ("F8", 128, "E8"),
                                              ("F4", 128, "E8")])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("half_plr", [0, 1, 2, 3])
def test_b_priority_mx_derivation(derive, dtype, block, scale, source_swap, half_plr):
    sol, out = derive(SourceSwap=source_swap, HalfPLR=half_plr,
                      ProblemType={"DataType": dtype, "DestDataType": "S",
                                   "MXBlockA": block, "MXBlockB": block,
                                   "DataTypeMXSA": scale, "DataTypeMXSB": scale})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"] and not sol["_WaveTileContiguousA"]
    offsets = sol["LDSSegInterleaveOffsets"]
    assert offsets["pairedBuffers"] and not offsets.get("aBaseline") and not offsets.get("bBaseline")
    assert offsets["pairedUsedBytes"] <= sol["LdsNumBytes"] <= sol["MaxLDS"]
    if offsets.get("mxsSplitA"):
        _check_split_mxsa_addresses(sol)


@pytest.mark.parametrize("tile,width,padded,valid", [(6, 1, False, True), (6, 1, True, False),
                                                    (8, 2, True, True), (8, 4, True, True)])
def test_b_priority_mx_padding_phase(derive, tile, width, padded, valid):
    sol, out = derive(mi=[16, 16, 128, 1, 1, 2, tile, 2, 2], VectorWidthB=width,
                      LdsPadMXSB=16 if padded else 0, LdsBlockSizePerPadMXSB=256 if padded else 0,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"] is valid, out
    assert sol["_WaveTileContiguousB"]
    if not valid:
        assert "_WaveTileContiguousB: unsupported read/store layout or padding phase" in out


def test_b_priority_keeps_2d_b_scales_on_existing_mapping(derive):
    problem = {"MXBlockA": 128, "MXBlockB": 128, "MXBlockFreeB": 128}
    forced, out = derive(ProblemType=problem)
    assert not forced["Valid"] and "requires 1D B scales" in out
    sol, out = derive(LDSSegmentInterleave=1, ProblemType=problem)
    assert sol["Valid"], out
    assert not sol["_WaveTileContiguousB"]


@pytest.mark.parametrize("wta,expected_a", [(2, False), (4, True)])
def test_mx_b_rotate_preserves_explicit_request(derive, wta, expected_a):
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, 8, 2, 2], VectorWidthB=4,
                      LDSSegmentInterleave=1, LDSSegmentBRotate=1,
                      ProblemType={"MXBlockA": 32, "MXBlockB": 32})
    assert sol["Valid"], out
    assert sol["LDSSegmentBRotate"] == 1
    assert sol["_WaveTileContiguousA"] is expected_a
    assert not sol["_WaveTileContiguousB"]


@pytest.mark.parametrize("tile,width,half_plr", [(7, 1, 1), (8, 2, 2)])
def test_loop_model_matches_contiguous_b_and_scale_reads(derive, assembler, tile, width, half_plr):
    """Both schedulers must read the same B columns and scales, including odd tiles and TileSpan."""
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    def reads(loop_model):
        sol, out = derive(mi=[16, 16, 128, 1, 1, 2, tile, 2, 2], VectorWidthB=width,
                          UseLoopModel=loop_model, HalfPLR=half_plr, MXScaleFormat="InMemorySwizzle",
                          ProblemType={"DestDataType": "S", "MXBlockA": 32, "MXBlockB": 32,
                                       "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"})
        assert sol["Valid"], out
        assert sol["_WaveTileContiguousB"]
        assert sol["_HalfPLR"] == (0 if loop_model else half_plr)
        kernel, = generateKernelObjectsFromSolutions([sol])
        name, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()),
                                             kernel, canonical=False)
        assert error == 0, name
        # Scheduling can repeat a load. Compare the address windows and byte offsets it touches.
        loads = set(re.findall(r"^(ds_load_\w+) .*?vgprLocalReadAddr(MXSB|B)(?:\+(\d+))?\] offset:(\d+)",
                               source, re.M))
        assert {tc for _, tc, _, _ in loads} == {"B", "MXSB"}
        return loads

    assert reads(True) == reads(False)


@pytest.mark.parametrize("wta,tile,width,requested_pad,interval", [
    (2, 6, 1, 0, 0), (2, 6, 2, 0, 0), (2, 7, 1, 0, 0), (2, 8, 2, 0, 0), (2, 8, 4, 16, 256),
    (2, 16, 8, -1, -1),  # Auto padding is active for all three scale configurations.
    (4, 8, 2, 0, 0),     # Two A vector groups with interleaved MXSA reads.
])
@pytest.mark.parametrize("source_swap", [False, True])
@pytest.mark.parametrize("dtype,block", [("F8", 32), ("F4", 32), ("F4", 16)])
def test_b_priority_mx_emitted_addresses(derive, assembler, monkeypatch,
                                        wta, tile, width, requested_pad, interval, source_swap, dtype, block):
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LraTileAssignment import LraTileAssignmentMFMA
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    init, loads = {tc: {} for tc in ("MXSA", "MXSB")}, {}
    original_assignment = LraTileAssignmentMFMA.__call__

    def assignment(self, writer, kernel, tp):
        result = original_assignment(self, writer, kernel, tp)
        if tp["tensorChar"] in init:
            init[tp["tensorChar"]].setdefault("assignment", str(result))
        return result

    monkeypatch.setattr(LraTileAssignmentMFMA, "__call__", assignment)
    methods = ("lraFinalOffset", "lraDeclareAddresses", "lraSwapAddressesForDTLPad")
    for method in methods:
        original = getattr(KernelWriterAssembly, method)

        def address(self, kernel, *args, _original=original, _method=method, **kwargs):
            result = _original(self, kernel, *args, **kwargs)
            tp = next((a for a in args if isinstance(a, dict) and "tensorChar" in a), {})
            if tp.get("tensorChar") in init:
                init[tp["tensorChar"]].setdefault(_method, str(result))
            return result

        monkeypatch.setattr(KernelWriterAssembly, method, address)
    original_read = LocalReadMFMA.localReadMX

    def read(self, writer, kernel, buffer_idx, iui, epsi, tp):
        result = original_read(self, writer, kernel, buffer_idx, iui, epsi, tp)
        if not writer.states.inTailLoop and not tp["localReadSwapByteOffset"]:
            loads.setdefault((tp["tensorChar"], tp["localReadOffset"]), str(result[0]))
        return result

    monkeypatch.setattr(LocalReadMFMA, "localReadMX", read)
    sol, out = derive(mi=[16, 16, 128, 1, 1, wta, tile, 2, 2], VectorWidthB=width,
                      SourceSwap=source_swap,
                      LdsPadMXSB=requested_pad, LdsBlockSizePerPadMXSB=interval,
                      ProblemType={"DataType": dtype, "DestDataType": "S",
                                   "MXBlockA": block, "MXBlockB": block,
                                   "DataTypeMXSA": "F8" if block == 16 else "E8",
                                   "DataTypeMXSB": "F8" if block == 16 else "E8"})
    assert sol["Valid"], out
    assert sol["_WaveTileContiguousB"]
    if requested_pad == -1:
        assert (sol["LdsPadMXSB"], sol["LdsBlockSizePerPadMXSB"]) == (16, 256)
    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name
    offsets = sol["LDSSegInterleaveOffsets"]
    scale_bytes = 128 // block
    assert {tc for tc, _ in loads} == set(init)
    for idx, tc in enumerate(("MXSA", "MXSB")):
        source = "\n".join(init[tc][key] for key in ("assignment", *methods))
        lane_regs = [_execute_scale_addresses(source, serial)[0] for serial in range(128)]
        _, normalize = _execute_scale_addresses(source, 0)
        vw, wt = sol["VectorWidth" + tc], sol["MIWaveTile"][idx]
        paired = wt // vw % 2 == 0
        split = tc == "MXSA" and offsets.get("mxsSplitA", False)
        half_rows = sol["MacroTile%u" % idx] // 2
        pad, pad_block = sol["LdsPad" + tc], sol["LdsBlockSizePerPad" + tc]
        tp = writer.tPA["MX"] if idx == 0 else writer.tPB["MX"]
        for (load_tc, k_offset), module in loads.items():
            if load_tc != tc:
                continue
            by_register = {}
            for line in module.splitlines():
                if not line.startswith("ds_load_"):
                    continue
                bits, dest, addr, immediate = re.search(
                    r"ds_load_b(\d+) (v\[[^]]+\]), (v\[[^]]+\]) offset:(\d+)", line).groups()
                first = dest[2:-1].split(":")[0]
                match = re.fullmatch(r"v\[vgprValuMXS[AB]_X\d+_I\d+(?:\+(\d+))?\]",
                                     normalize(f"v[{first}]"))
                assert match, dest
                register = int(match[1] or 0)
                for dword in range(int(bits) // 32):
                    assert register + dword not in by_register
                    by_register[register + dword] = normalize(addr), int(immediate) + 4 * dword
            assert len(by_register) == wt * scale_bytes // 4 // (2 if paired else 1)
            for logical_tile in range(wt):
                register, selector = writer.mxsTileSpanScaleSel(kernel, tp, logical_tile)
                assert selector == (logical_tile // vw % 2 if paired else 0)
                for wave in range(4):
                    for lane in range(16):
                        regs = lane_regs[wave * 32 + lane + selector * 16]
                        # N-first waves. A retains interleaved tiles; B owns a contiguous N half.
                        row = lane * vw + logical_tile % vw
                        row += ((wave // 2 + 2 * (logical_tile // vw)) * 16 * vw if idx == 0
                                else (wave % 2) * half_rows + (logical_tile // vw) * 16 * vw)
                        component, local_row = divmod(row, half_rows) if split else (0, row)
                        for dword in range(scale_bytes // 4):
                            addr, immediate = by_register[register * scale_bytes // 4 + dword]
                            raw = k_offset + local_row * scale_bytes + 4 * dword
                            padded_raw = raw + (raw // pad_block * pad if pad_block else 0)
                            for phase in (0, 1):
                                actual = regs[addr]
                                if phase:
                                    actual ^= regs[f"v[vgprLocalReadSwapAddr{tc}]"]
                                actual += immediate
                                expected = offsets["ldsBase" + tc] + padded_raw
                                expected += component * offsets.get("mxsaStrideBytes", 0)
                                expected += phase * offsets["bufferStride" + tc]
                                assert actual == expected, (tc, wave, lane, logical_tile, k_offset, phase)
                                assert actual + 4 <= sol["LdsNumBytes"]
