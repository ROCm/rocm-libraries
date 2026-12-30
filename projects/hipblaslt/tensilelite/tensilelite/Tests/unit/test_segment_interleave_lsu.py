# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""LDSSegmentInterleave with LocalSplitU>1 on 4-wave kernels.

MIWaveGroup [2,1]/[1,2] pair with LSU=2 and [1,1] with LSU=4, so NumWaves stays 4 and
the TDM write keeps two components per operand. Only the read side changes: every LSU
group reads its own K slice out of the same interleaved components.
"""

import re

import pytest

from tensilelite.SolutionStructs.segment_interleave import (
    _footprint, _tensor_footprint, evaluate, num_components, paired_buffer_layout_reason,
    paired_buffer_reason, read_immediate_component_reach)
from test_segment_interleave import _vw8_state
from test_segment_interleave_policy import derive  # noqa: F401
from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401

pytestmark = pytest.mark.unit


def _lsu_state(wg, lsu, tile, vw, **ovr):
    ovr.setdefault("PrefetchGlobalRead", 2)
    ovr.setdefault("LDSSegmentInterleave", 1)
    return _vw8_state(NumWaves=wg[0] * wg[1] * lsu, MIWaveGroup=list(wg), LocalSplitU=lsu,
                      MIWaveTile=list(tile), VectorWidthA=vw[0], VectorWidthB=vw[1], **ovr)


# ---- evaluate() oracle ----

@pytest.mark.parametrize("wg,tile,shared", [((2, 1), (4, 8), "bBaseline"),
                                            ((1, 2), (8, 4), "aBaseline")])
def test_lsu2_half_wave_group_keeps_one_operand_whole(wg, tile, shared):
    r = evaluate(_lsu_state(wg, 2, tile, (4, 4)))
    assert r["applicable"] is True, r["reason"]
    assert r["offsets"].get(shared) is True
    assert r == evaluate(_lsu_state((wg[0] * 2, wg[1]) if wg[0] > 1 else (wg[0], wg[1] * 2), 1,
                                    (tile[0] // 2, tile[1]) if wg[0] > 1 else (tile[0], tile[1] // 2),
                                    (2, 4) if wg[0] > 1 else (4, 2)))


@pytest.mark.parametrize("tile,vw,reach", [((4, 4), (2, 2), (1, 1)),
                                           ((8, 4), (4, 2), (1, 1)),
                                           ((8, 8), (2, 2), (1, 1)),
                                           ((8, 8), (1, 1), (1, 1))])
def test_lsu4_single_wave_splits_both_operands(tile, vw, reach):
    state = _lsu_state((1, 1), 4, tile, vw, LdsPadA=0, LdsPadB=0)
    r = evaluate(state)
    assert r["applicable"] is True, r["reason"]
    assert r["reason"].startswith("whole-wave")
    assert not r["offsets"].get("aBaseline") and not r["offsets"].get("bBaseline")
    state.update(LDSSegmentInterleave=1, LDSSegInterleaveOffsets=r["offsets"])
    assert (read_immediate_component_reach(state, "A"),
            read_immediate_component_reach(state, "B")) == reach


@pytest.mark.parametrize("vw", [(4, 2), (2, 4)])
def test_lsu4_vidx_group_straddling_components_rejects(vw):
    r = evaluate(_lsu_state((1, 1), 4, (4, 4), vw))
    assert r["applicable"] is False and "straddles" in r["reason"]


@pytest.mark.parametrize("wg,lsu", [((2, 2), 2), ((2, 1), 4), ((1, 1), 2), ((4, 1), 2)])
def test_lsu_needs_four_waves(wg, lsu):
    r = evaluate(_lsu_state(wg, lsu, (4, 4), (4, 4)))
    assert r["applicable"] is False and "needs 4 waves" in r["reason"]


@pytest.mark.parametrize("ovr,reason", [
    (dict(TDMSplit=1), "TDMSplit"),
    (dict(TileProcessingStrategy="StreamK"), "persistent"),
    (dict(TileProcessingStrategy="DataParallel"), "persistent"),
])
def test_lsu_out_of_scope_rejects(ovr, reason):
    r = evaluate(_lsu_state((2, 1), 2, (4, 8), (4, 4), **ovr))
    assert r["applicable"] is False and "LocalSplitU>1" in r["reason"] and reason in r["reason"]


def test_lsu_keeps_two_components():
    for wg, lsu in (((2, 1), 2), ((1, 2), 2), ((1, 1), 4)):
        assert num_components(_lsu_state(wg, lsu, (4, 4), (2, 2))) == 2


def test_lsu_split_operand_reaches_through_wave_register():
    # [2,1]: one wave reads one A component, so the jump rides segWaveByteOff, not immediates.
    state = _lsu_state((2, 1), 2, (4, 8), (4, 4))
    state.update(LDSSegmentInterleave=1, LDSSegInterleaveOffsets=evaluate(state)["offsets"])
    assert read_immediate_component_reach(state, "A") == 0
    assert read_immediate_component_reach(state, "B") == 0


def test_paired_buffers_allow_lsu():
    state = dict(LDSSegmentInterleave=1, NumLdsBlk=2, PrefetchGlobalRead=2, WavefrontSize=32,
                 LocalSplitU=4, NumWaveSplitK=1)
    state["1LDSBuffer"] = 0
    assert "LocalSplitU" not in str(paired_buffer_reason(state))
    state["NumWaveSplitK"] = 2
    assert "split-K" in str(paired_buffer_reason(state))


# ---- real gfx1250 Solution derivation ----

_BF16 = {"DataType": "B", "DestDataType": "B", "ComputeDataType": "s"}
_MXF8 = {"DataType": "F8", "DestDataType": "s", "MXBlockA": 32, "MXBlockB": 32}
_NO_PAD = dict(LdsPadA=0, LdsPadB=0, LdsBlockSizePerPadA=0, LdsBlockSizePerPadB=0,
               TDMIterateMode=0)

_LSU_CONFIGS = {
    "1x2_lsu2": dict(mi=[16, 16, 32, 1, 1, 8, 4, 1, 2], WorkGroup=[16, 16, 2],
                     VectorWidthA=4, VectorWidthB=4, DepthU=128),
    "2x1_lsu2": dict(mi=[16, 16, 32, 1, 1, 4, 8, 2, 1], WorkGroup=[16, 16, 2],
                     VectorWidthA=4, VectorWidthB=4, DepthU=128),
    "1x1_lsu4": dict(mi=[16, 16, 32, 1, 1, 4, 4, 1, 1], WorkGroup=[16, 16, 4],
                     VectorWidthA=2, VectorWidthB=2, DepthU=128),
    "1x1_lsu4_rect": dict(mi=[16, 16, 32, 1, 1, 8, 4, 1, 1], WorkGroup=[16, 16, 4],
                          VectorWidthA=4, VectorWidthB=2, DepthU=128),
    "1x2_lsu2_paired": dict(mi=[16, 16, 32, 1, 1, 8, 4, 1, 2], WorkGroup=[16, 16, 2],
                            VectorWidthA=4, VectorWidthB=4, DepthU=256, **_NO_PAD),
    "2x1_lsu2_paired": dict(mi=[16, 16, 32, 1, 1, 4, 8, 2, 1], WorkGroup=[16, 16, 2],
                            VectorWidthA=4, VectorWidthB=4, DepthU=256, **_NO_PAD),
    "1x1_lsu4_paired": dict(mi=[16, 16, 32, 1, 1, 4, 4, 1, 1], WorkGroup=[16, 16, 4],
                            VectorWidthA=2, VectorWidthB=2, DepthU=512, **_NO_PAD),
    "mx_1x2_lsu2": dict(mi=[16, 16, 128, 1, 1, 8, 4, 1, 2], WorkGroup=[16, 16, 2],
                        VectorWidthA=8, VectorWidthB=4, DepthU=256, ProblemType=_MXF8),
    "mx_2x1_lsu2": dict(mi=[16, 16, 128, 1, 1, 4, 8, 2, 1], WorkGroup=[16, 16, 2],
                        VectorWidthA=4, VectorWidthB=8, DepthU=256, ProblemType=_MXF8),
    "mx_1x2_lsu2_paired": dict(mi=[16, 16, 128, 1, 1, 8, 4, 1, 2], WorkGroup=[16, 16, 2],
                               VectorWidthA=8, VectorWidthB=4, DepthU=512, ProblemType=_MXF8),
    "mx_2x1_lsu2_paired": dict(mi=[16, 16, 128, 1, 1, 4, 8, 2, 1], WorkGroup=[16, 16, 2],
                               VectorWidthA=4, VectorWidthB=8, DepthU=512, ProblemType=_MXF8),
    "mx_1x1_lsu4": dict(mi=[16, 16, 128, 1, 1, 4, 4, 1, 1], WorkGroup=[16, 16, 4],
                        VectorWidthA=2, VectorWidthB=2, DepthU=512, ProblemType=_MXF8),
}
_MX_CONFIGS = sorted(name for name in _LSU_CONFIGS if name.startswith("mx_"))


def _derive_lsu(derive, mode, name, **overrides):
    params = dict(_LSU_CONFIGS[name], **overrides)
    return derive(mode, HalfPLR=0, ProblemType=params.pop("ProblemType", _BF16), **params)


@pytest.mark.parametrize("name", sorted(_LSU_CONFIGS))
def test_lsu_solution_resolves_interleave(derive, name):
    sol, out = _derive_lsu(derive, 1, name)
    assert sol["Valid"], out
    assert sol["LocalSplitU"] > 1 and sol["NumWaves"] == 4
    assert sol["LDSSegmentInterleave"] == 1 and sol["LDSSegmentBRotate"] == 0
    assert bool(sol["LDSSegInterleaveOffsets"].get("pairedBuffers")) is name.endswith("_paired")


@pytest.mark.parametrize("name", ["1x2_lsu2", "1x1_lsu4"])
def test_lsu_waves_reach_stinkytofu(derive, assembler, monkeypatch, name):
    # sol["NumWaves"] is NumThreads // WavefrontSize and counts the LSU slices whatever the
    # KernelWriter sends. StinkyTofu derives its own wave count from the module options as
    # WaveGroup0 * WaveGroup1 * LocalSplitU, so that is what has to reach it: with
    # MIWaveGroup [1,1] and LSU=4 the wave group alone reads as one wave.
    import rocisa
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    sol, out = _derive_lsu(derive, 1, name)
    assert sol["Valid"] and sol["NumWaves"] == 4, out

    sent = []
    convert = rocisa.toStinkyTofuModule

    def record(*args, **kwargs):
        sent.append(dict(kwargs["options"]))
        return convert(*args, **kwargs)
    monkeypatch.setattr(rocisa, "toStinkyTofuModule", record)

    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    emitted, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, emitted

    assert len(sent) == 1
    options = sent[0]
    assert options["LocalSplitU"] == sol["LocalSplitU"]
    waves = options["WaveGroup0"] * options["WaveGroup1"] * max(1, options["LocalSplitU"])
    assert waves == sol["NumWaves"] == 4


@pytest.mark.parametrize("name,fold_tail", [("mx_1x2_lsu2", True), ("mx_2x1_lsu2", True), ("1x2_lsu2", False)])
def test_streamk_lsu_kernels_fit_the_sgpr_budget(derive, assembler, monkeypatch, name, fold_tail):
    """The tail-folded MXFP8 kernels fit only without LSUTailLoopOffset and the stagger-only registers;
    a kernel that keeps its tail loop still has to define the offset, or it does not assemble."""
    import importlib
    from codegen_harness import emit_one_kernel
    from config_harness import assert_assembles
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    if not fold_tail:
        monkeypatch.setattr(importlib.import_module("tensilelite.SolutionStructs.Solution"),
                            "tailFoldable", lambda state: False)
    sol, out = _derive_lsu(derive, 0, name, StreamK=3, GlobalSplitU=0)
    assert sol["Valid"], out
    assert sol["TileProcessingStrategy"] == "StreamK" and bool(sol["NoTailLoop"]) is fold_tail
    kernel, = generateKernelObjectsFromSolutions([sol])
    base, source, error = emit_one_kernel(KernelWriterAssembly(assembler, DebugConfig()), kernel, canonical=False)
    assert error == 0, base
    assert_assembles(source, base)


@pytest.mark.parametrize("mi,lsu", [([16, 16, 32, 1, 1, 4, 4, 2, 2], 2),
                                    ([16, 16, 32, 1, 1, 4, 4, 2, 1], 4)])
def test_lsu_forced_on_eight_waves_rejects(derive, mi, lsu):
    sol, out = derive(1, mi=mi, WorkGroup=[16, 16, lsu], VectorWidthA=4, VectorWidthB=4,
                      DepthU=128, HalfPLR=0, ProblemType=_BF16)
    assert not sol["Valid"]
    assert "needs 4 waves" in out


# ---- read addresses: LSI=1 reads the element LSI=0 reads, at its interleaved address ----

def _run_lanes(source, lanes=128):
    """Execute the LocalReadAddr setup VALU/SALU code for every lane of the workgroup."""
    def normalized(operand):
        operand = re.sub(r"-(?:256|512|768)(?=[+:\]])", "", operand)
        return re.sub(r"((?:\+\d+)+)\]",
                      lambda m: f"+{sum(map(int, m[1].split('+')[1:]))}]",
                      operand).replace("+0]", "]")

    regs = {}

    def value(operand):
        if "vgprSerial" in operand:
            return list(range(lanes))
        if operand in regs:
            return regs[operand]
        return [int(operand, 0)] * lanes

    binary = {
        "v_and_b32": lambda a, b: a & b, "s_and_b32": lambda a, b: a & b,
        "v_or_b32": lambda a, b: a | b, "s_or_b32": lambda a, b: a | b,
        "v_xor_b32": lambda a, b: a ^ b, "s_xor_b32": lambda a, b: a ^ b,
        "v_lshrrev_b32": lambda a, b: b >> a, "s_lshr_b32": lambda a, b: a >> b,
        "v_lshlrev_b32": lambda a, b: b << a, "s_lshl_b32": lambda a, b: a << b,
        "v_add_u32": lambda a, b: a + b, "v_add_nc_u32": lambda a, b: a + b,
        "v_add_co_u32": lambda a, b: a + b, "s_add_u32": lambda a, b: a + b,
        "s_add_i32": lambda a, b: a + b,
        "v_sub_u32": lambda a, b: a - b, "v_sub_nc_u32": lambda a, b: a - b,
        "s_sub_u32": lambda a, b: a - b,
        "v_mul_lo_u32": lambda a, b: a * b, "s_mul_i32": lambda a, b: a * b,
        "v_mul_u32_u24": lambda a, b: (a & 0xffffff) * (b & 0xffffff),
    }
    for line in source.splitlines():
        code = line.partition("//")[0].strip()
        if not code or code.startswith("/*") or code.endswith(":"):
            continue
        op, *args = map(normalized, code.replace(",", " ").split())
        if op in ("s_set_vgpr_msb", "s_nop"):
            continue
        dst, *src = args
        if op in ("v_add_co_u32", "v_sub_co_u32"):
            src = src[1:]
        vals = [value(s) for s in src]
        if op in ("s_mov_b32", "v_mov_b32"):
            out = vals[0]
        elif op == "v_readfirstlane_b32":
            out = [vals[0][lane & ~31] for lane in range(lanes)]
        elif op in binary:
            out = [binary[op](a, b) for a, b in zip(*vals)]
        elif op == "v_lshl_add_u32":
            out = [(a << b) + c for a, b, c in zip(*vals)]
        elif op == "v_add_lshl_u32":
            out = [(a + b) << c for a, b, c in zip(*vals)]
        elif op == "v_lshl_or_b32":
            out = [(a << b) | c for a, b, c in zip(*vals)]
        elif op == "v_and_or_b32":
            out = [(a & b) | c for a, b, c in zip(*vals)]
        elif op in ("v_mad_u32_u24", "v_mad_u64_u32"):
            out = [(a & 0xffffff) * (b & 0xffffff) + c for a, b, c in zip(*vals)]
        elif op == "v_bfe_u32":
            out = [(a >> b) & ((1 << c) - 1) for a, b, c in zip(*vals)]
        else:
            pytest.fail(f"Unsupported LocalReadAddr instruction: {line}")
        regs[dst] = [x & 0xffffffff for x in out]
    return regs, normalized


def _emit_read_addresses(sol, assembler, monkeypatch, tensors=("A", "B")):
    """Per ds_load of `tensors` (in emit order): destination and the LDS byte address of every lane."""
    from codegen_harness import emit_one_kernel
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LraTileAssignment import LraTileAssignmentMFMA
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    init, loads = {}, []

    def hook(cls, method, record):
        original = getattr(cls, method)

        def wrapped(self, *args, _original=original, **kwargs):
            result = _original(self, *args, **kwargs)
            tp = next((a for a in args if isinstance(a, dict) and "tensorChar" in a), {})
            if tp.get("tensorChar") in tensors:
                record(tp["tensorChar"], result)
            return result
        monkeypatch.setattr(cls, method, wrapped)

    hook(LraTileAssignmentMFMA, "__call__",
         lambda tc, r: init.setdefault((tc, 0), str(r)))
    for order, method in enumerate(("lraFinalOffset", "lraDeclareAddresses"), 1):
        hook(KernelWriterAssembly, method,
             lambda tc, r, _order=order: init.setdefault((tc, _order), str(r)))
    hook(LocalReadMFMA, "__call__", lambda tc, r: loads.append((tc, str(r[0]))))

    kernel, = generateKernelObjectsFromSolutions([sol])
    writer = KernelWriterAssembly(assembler, DebugConfig())
    name, _, error = emit_one_kernel(writer, kernel, canonical=False)
    assert error == 0, name

    reads = []
    for tc in tensors:
        source = "\n".join(init[(tc, order)] for order in range(3))
        regs, normalized = _run_lanes(source)
        for loadTc, module in loads:
            if loadTc != tc:
                continue
            for line in module.splitlines():
                if not line.startswith("ds_load_"):
                    continue
                m = re.search(r" (v\[[^]]+\]), (v\[[^]]+\])(?: offset:(\d+))?", line)
                dest, addr, imm = normalized(m[1]), normalized(m[2]), int(m[3] or 0)
                if not dest.startswith("v[vgprValu%s" % tc):
                    continue
                reads.append((tc, dest, [a + imm for a in regs[addr]]))
    return reads


def _bpe(sol, tc):
    return int(sol["ProblemType"]["DataType"].numBytes())


def _padded(sol, tc, x):
    blk, pad = sol["LdsBlockSizePerPad%s" % tc], int(sol["LdsPad%s" % tc] * _bpe(sol, tc))
    return x + (x // blk) * pad if blk and pad else x


def _unpadded(sol, tc, y):
    blk, pad = sol["LdsBlockSizePerPad%s" % tc], int(sol["LdsPad%s" % tc] * _bpe(sol, tc))
    if not (blk and pad):
        return y
    assert y % (blk + pad) < blk, "baseline read lands in LDS padding"
    return y - (y // (blk + pad)) * pad


def _interleaved_address(base, sol, tc, address):
    """Map a baseline (LSI=0) A/B LDS address to the interleaved layout of `sol`."""
    rowBytes = sol["DepthU"] * _bpe(sol, tc)
    x = _unpadded(base, tc, address - base["LdsOffset%s" % tc])
    row, k = divmod(x, rowBytes)
    o = sol["LDSSegInterleaveOffsets"]
    whole = o.get("aBaseline" if tc == "A" else "bBaseline", False)
    compRows = sol["MacroTile%u" % (0 if tc == "A" else 1)] // (1 if whole else 2)
    comp, row = divmod(row, compRows)
    stride = o.get("readStrideBytes" + tc, o["writeStrideBytes"])
    return (o.get("ldsBase" + tc, sol["LdsOffset%s" % tc]) + comp * stride
            + _padded(sol, tc, row * rowBytes + k))


@pytest.mark.parametrize("name", sorted(_LSU_CONFIGS))
def test_lsu_local_reads_hit_the_interleaved_element(derive, assembler, monkeypatch, name):
    base, out = _derive_lsu(derive, 0, name)
    assert base["Valid"] and base["LDSSegmentInterleave"] == 0, out
    sol, out = _derive_lsu(derive, 1, name)
    assert sol["Valid"] and sol["LDSSegmentInterleave"] == 1, out

    baseReads = _emit_read_addresses(base, assembler, monkeypatch)
    monkeypatch.undo()
    reads = _emit_read_addresses(sol, assembler, monkeypatch)
    assert reads and len(reads) == len(baseReads)
    o = sol["LDSSegInterleaveOffsets"]
    stride = {tc: o.get("readStrideBytes" + tc, o["writeStrideBytes"]) for tc in "AB"}
    components = {"A": set(), "B": set()}
    for (tc, dest, lanes), (baseTc, baseDest, baseLanes) in zip(reads, baseReads):
        assert (tc, dest) == (baseTc, baseDest)
        expected = [_interleaved_address(base, sol, tc, a) for a in baseLanes]
        assert lanes == expected, (tc, dest)
        base_tc = o.get("ldsBase" + tc, sol["LdsOffset%s" % tc])
        components[tc].update((a - base_tc) // stride[tc] for a in lanes)
    for tc in "AB":
        if not o.get("aBaseline" if tc == "A" else "bBaseline"):
            assert components[tc] == {0, 1}, tc
    # Each LSU group reads a distinct K slice: some wave pairs differ only by lsu id.
    lsu = sol["LocalSplitU"]
    waves = sol["MIWaveGroup"][0] * sol["MIWaveGroup"][1]
    kSlice = sol["DepthU"] // lsu * _bpe(sol, "A")
    tc, _, lanes = baseReads[0]
    first, other = (_unpadded(base, tc, lanes[w * 32] - base["LdsOffset%s" % tc]) for w in (0, waves))
    assert other - first == kSlice


# ---- MX scales: whole scale blocks after the interleaved A/B components ----

def _buffer_regions(sol):
    """(start, end, name) of every A/B component and scale block in one LDS buffer."""
    state, o = dict(sol._state), sol["LDSSegInterleaveOffsets"]
    regions = []
    for tc in ("A", "B"):
        whole = o.get("aBaseline" if tc == "A" else "bBaseline", False)
        size = _tensor_footprint(state, tc) if whole else _footprint(state, tc)
        for comp in range(1 if whole else 2):
            start = o.get("ldsBase" + tc, sol["LdsOffsetA"]) + comp * o["writeStrideBytes"]
            regions.append((start, start + size, "%s%d" % (tc, comp)))
    for tc in ("MXSA", "MXSB"):
        start = o["ldsBase" + tc]
        regions.append((start, start + int(sol["LdsNumElementsAligned" + tc]), tc))
    return sorted(regions)


@pytest.mark.parametrize("name", _MX_CONFIGS)
def test_lsu_mx_scales_follow_the_interleaved_operands(derive, name):
    sol, out = _derive_lsu(derive, 1, name)
    assert sol["Valid"] and sol["LDSSegmentInterleave"] == 1, out
    o = sol["LDSSegInterleaveOffsets"]
    if o.get("pairedBuffers"):
        assert paired_buffer_layout_reason(dict(sol._state), o) is None
        return
    regions = _buffer_regions(sol)
    for left, right in zip(regions, regions[1:]):
        assert left[1] <= right[0], (left, right)
    assert [name for _, _, name in regions[-2:]] == ["MXSA", "MXSB"]


@pytest.mark.parametrize("name", _MX_CONFIGS)
def test_lsu_mx_scale_reads_keep_their_offset_from_the_scale_base(derive, assembler, monkeypatch,
                                                                  name):
    base, out = _derive_lsu(derive, 0, name)
    assert base["Valid"] and base["LDSSegmentInterleave"] == 0, out
    sol, out = _derive_lsu(derive, 1, name)
    assert sol["Valid"] and sol["LDSSegmentInterleave"] == 1, out

    scales = ("MXSA", "MXSB")
    baseReads = _emit_read_addresses(base, assembler, monkeypatch, scales)
    monkeypatch.undo()
    reads = _emit_read_addresses(sol, assembler, monkeypatch, scales)
    assert {tc for tc, _, _ in reads} == set(scales) and len(reads) == len(baseReads)
    o = sol["LDSSegInterleaveOffsets"]
    for (tc, dest, lanes), (baseTc, baseDest, baseLanes) in zip(reads, baseReads):
        assert (tc, dest) == (baseTc, baseDest)
        assert ([a - o["ldsBase" + tc] for a in lanes]
                == [a - base["LdsOffset" + tc] for a in baseLanes]), (tc, dest)
