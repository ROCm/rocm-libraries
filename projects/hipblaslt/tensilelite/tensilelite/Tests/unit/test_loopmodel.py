# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The LoopModel: theta construction, the LoopIR it decodes to, and the registers it derives.

Covers `tensilelite.LoopModel` (theta, decoder, loopir, geometry, adapter, checks) and
`tensilelite.Components.LoopModel` (Order, Registers).  A test may lower to GIR to read a derived
fact back, but what it asserts belongs to the model; `test_gir.py` owns the lowering itself.
"""

import pytest
from tensilelite.LoopModel import build_S, derive_S
from tensilelite.LoopModel import adapter
import tensilelite.Components.LoopModel.Theta  # installs solution-fact resolution
from tensilelite.LoopModel import quantities
from tensilelite.LoopModel.skeleton import decode_theta
from tensilelite.LoopModel.loopir import GLOBAL, REGISTER, SHARED, Axis
from tensilelite.LoopModel.theta import Global, Shared, Trajectory
from tensilelite.Lowering import lower_to_gir
from tensilelite.Lowering.gir.passes import pipeline, run_pipeline
from tensilelite.LoopModel.geometry import presence_axes
from dataclasses import fields
import inspect
import subprocess
import sys
import tensilelite.LoopModel.loopir as loopir
from tensilelite.LoopModel.loopir.functional import _memo_by_node
import ast
from pathlib import Path
from types import SimpleNamespace
import weakref


# Real MXFP8 16x16x128 geometry (fp8, 1B): wave M/N-fan = 8 MI, TDMSplit region 2 -> in-region fan
# 4, substep = DepthU/MI_K = 2.
MXFP8_GEOM = {
    "MatrixInstruction": [16, 16, 128, 1], "DepthU": 256, "ElemBytes": 1,
    "MIWaveTile": [8, 8],
    "GlobalReadVectorWidthA": 64, "GlobalReadVectorWidthB": 64, "LocalReadVectorWidth": 16,
}


SCENARIOS = {
    "baseline": ("Baseline (all defaults: TDM A+B, PGR2, PLR1, no split)", {}),
    # Reduced MT-region split ONLY (no register partition): A/B each split into 2 storage-
    # disjoint regions.  NOT the two-rate [4,2] -- that needs the real geometry (mxfp8_derive).
    "our_split": ("Reduced region split (A0/A1 x B0/B1) -- MT-region only, no register partition",
                  {"TDMSplit": True, "MIWaveTile": [2, 2]}),
    # Groups split each eight-tile M unit 4+4; lo pipelines at W=2 and hi reuses W=1.
    "mxfp8_derive": ("MXFP8 16x16x128 split M-unit groups: S_reg(A)=[lo:2,hi:1] "
                     "(fp A=192,B=256)",
                     {**MXFP8_GEOM, "TDMSplit": [2, 2],
                      "VgprPartitionA": 2, "VgprReuseStrategyA": 1}),
    # --- LoopOrder: axis-word over {K,M,N} ---------------------------------------
    "order_knm": ("LoopOrder='KNM' -- swap M/N blocks",
                  {"TDMSplit": [2, 2], "MIWaveTile": [2, 2], "LoopOrder": "KNM"}),
    "order_mnk": ("LoopOrder='MNK' -- M-outer, K-inner",
                  {"TDMSplit": [2, 2], "MIWaveTile": [2, 2], "LoopOrder": "MNK"}),
    "order_interleave": ("LoopOrder='KMKNMN' -- interleaved regions (split not contiguous with inner)",
                         {"TDMSplit": [2, 2], "MIWaveTile": [2, 2], "LoopOrder": "KMKNMN"}),
    # --- TDMSplit DU (shared K) axis: symmetric + asymmetric residual ------------
    "du_sym": ("TDMSplit DU symmetric [1,1,2,2] -> shared K_Split=2",
               {"TDMSplit": [1, 1, 2, 2]}),
    "du_asym": ("TDMSplit DU asymmetric [1,1,2,1] (2|1) -> K residual on A's copy hop",
                {"TDMSplit": [1, 1, 2, 1]}),
    # --- VGPR reuse: partition + strategy on real geometry -----------------------
    "reg_min_vgpr": ("VgprPartition=2 strategy=1 (min-VGPR: lo unroll, hi in-place)",
                     {**MXFP8_GEOM, "TDMSplit": [2, 2], "VgprPartitionA": 2, "VgprReuseStrategyA": 1}),
    "reg_max_sched": ("VgprPartition=2 strategy=0 (max-sched: both parts unroll W=R)",
                      {**MXFP8_GEOM, "TDMSplit": [2, 2], "VgprPartitionA": 2, "VgprReuseStrategyA": 0}),
    "plr2": ("Deeper local prefetch (PLR=2)", {"PrefetchLocalRead": 2}),
    "halfplr_a": ("HalfPLR on A (masked fan depth)",
                  {"TDMSplit": True, "MIWaveTile": [2, 2], "HalfPLR": 1, "_HalfPLR": 1}),
    "dtv": ("DirectToVgpr A+B (one-hop, VMEM path)", {"DirectToVgprA": True, "DirectToVgprB": True}),
    "padded": ("LDS padding on A",
               {"TDMSplit": True, "MIWaveTile": [2, 2],
                "LdsPadA": 8, "LdsBlockSizePerPad": 128}),
    "1lds": ("Single LDS buffer", {"TDMSplit": True, "MIWaveTile": [2, 2], "1LDSBuffer": 1}),
    "waveseparate": ("Wave-separated global read",
                     {"TDMSplit": True, "MIWaveTile": [2, 2],
                      "WaveSeparateGlobalReadA": 1}),
    # --- MX scenarios: MXSA/MXSB paths + the TDMFuse enum patterns ---------
    "mx_nofuse": ("MX scales present, no fusion (4 separate TDM streams: A,B,MXSA,MXSB) -- one "
                  "wave, since a fuse IS the wave selection",
                  {"TDMSplit": True, "MIWaveTile": [2, 2],
                   "MXBlockA": 32, "MXBlockB": 32, "TDMFuse": 0, "NumWaves": 1}),
    "mx_fuse_ab": ("MX + fuse A/B data (scales separate) [TDMFuse=0]",
                   {"TDMSplit": True, "MIWaveTile": [2, 2],
                    "MXBlockA": 32, "MXBlockB": 32, "TDMFuse": 0, "NumWaves": 4}),
    "mx_fuse_amx": ("MX + fuse {A,MXSA,MXSB} whole (A unsplit), B split [TDMFuse=2, TDMSplit=[1,2]]",
                    {"TDMSplit": [1, 2], "MXBlockA": 32, "MXBlockB": 32, "TDMFuse": 2, "NumWaves": 4}),
    # THE HETEROGENEOUS Phi : "a partition may mix a per-region-paired group with a whole-operand
    # (unsplit) group in the same Phi".
    "mx_fuse_ab_split": ("MX_AB + TDMSplit[2,2]: {A0,B0} and {A1,B1} paired by region index, "
                         "{MXSA,MXSB} whole [TDMFuse=0]",
                         {"TDMSplit": [2, 2], "MIWaveTile": [2, 2],
                          "MXBlockA": 32, "MXBlockB": 32, "TDMFuse": 0, "NumWaves": 4}),
    "mx_fuse_paired": ("MX + paired {A,MXSA},{MXSB,B} [TDMFuse=1]",
                       {"TDMSplit": True, "MIWaveTile": [2, 2],
                        "MXBlockA": 32, "MXBlockB": 32, "TDMFuse": 1, "NumWaves": 4}),
    "mx_fuse_nomx": ("TDMFuse=2 but NO MX present -> should warn + fall back",
                     {"TDMSplit": True, "MIWaveTile": [2, 2], "TDMFuse": 2, "NumWaves": 4}),
}


# ------------------------------------------------------------------------------------------------
# Theta: what the schedule derives, and the LoopIR it decodes to
# ------------------------------------------------------------------------------------------------



_RAW_PARAMS_TO_THETA = adapter.params_to_theta


def mi_inputs(kernel):
    """Add what a Solution derives about read COUNTS, so a fixture counts reads like a real kernel.

    `MIInputPerThread*` is M (or N) x K x B / wavefront, then `// MXBlock * (32 // MatrixInstM)`
    for a scale.  `ReadInstructions` is resolved here too, because a fixture handed straight to
    `params_to_theta` never passes through the `kernel_to_params` that would resolve it.
    """
    mi, wave = kernel["MatrixInstruction"], kernel.get("WavefrontSize") or 32
    pt = kernel.get("ProblemType", {})
    out = {"MIInputPerThreadA": mi[0] * mi[2] * mi[3] // wave,
           "MIInputPerThreadB": mi[1] * mi[2] * mi[3] // wave}
    for tc, mn in (("A", mi[0]), ("B", mi[1])):
        block = pt.get("MXBlock%s" % tc)
        if block:
            out["MIInputPerThreadMXS%s" % tc] = out["MIInputPerThread%s" % tc] // block * (32 // mn)
    merged = {**kernel, **out}
    # A scale's read width is kernel-wide, an input's is per-operand -- LraTileAssignment's rule.
    reads = {}
    for tc, per_thread in out.items():
        name = tc[len("MIInputPerThread"):]
        key = "LocalReadVectorWidthMXS" if "MXS" in name else "LocalReadVectorWidth%s" % name
        lrvw = int(merged.get(key) or merged.get("LocalReadVectorWidth") or 0)
        if lrvw > 0 and per_thread >= lrvw and not per_thread % lrvw:
            reads[name] = per_thread // lrvw
    return {**merged, "ReadInstructions": {**(kernel.get("ReadInstructions") or {}), **reads}}


def _stated_loopmodel_registers(kernel) -> bool:
    """True when the kernel states a VgprGroup or VgprAlloc, as Solution's owner does."""
    return any(
        kernel.get(name) not in (None, -1)
        for side in ("A", "B")
        for name in ("VgprGroup" + side, "VgprAlloc" + side)
    )


def assign_calculated_registers(kernel):
    """Write ``Registers.calculate`` and the stated-register no-load flag.

    Production sets that flag in ``Solution`` after its guard. Tests that stop
    at ``Registers.calculate`` still need the flag, because a stated ring is
    what used to set it.
    """
    from tensilelite.Components.LoopModel import Registers
    from tensilelite.SolutionStructs.Solution import Solution as _Sol

    stated = _stated_loopmodel_registers(kernel)
    _Sol.assignLoopModelRegisters(kernel, Registers.calculate(kernel))
    if stated:
        kernel["SuppressNoLoadLoop"] = True
    return kernel


def calculate_registers(kernel):
    """Apply the Solution-owned LoopModel register derivation to a test kernel."""
    from tensilelite.Components.LoopModel import Order

    calculated = dict(adapter.DEFAULTS)
    calculated.update(kernel)
    kernel = calculated
    kernel["UseLoopModel"] = True
    mi = kernel["MatrixInstruction"]
    kernel.setdefault("MatrixInstK", mi[2])
    if "MIWaveTile" not in kernel:
        kernel["MIWaveTile"] = [mi[5], mi[6]]
    kernel.setdefault("MIWaveTileA", kernel["MIWaveTile"][0])
    kernel.setdefault("MIWaveTileB", kernel["MIWaveTile"][1])
    kernel.setdefault("LoopIters", int(kernel["DepthU"]) // int(kernel["MatrixInstK"]))
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    return assign_calculated_registers(kernel)


def _calculated_theta(params, *, validate_register_depths=True):
    if validate_register_depths:
        params = calculate_registers(params)
    return _RAW_PARAMS_TO_THETA(
        params,
        validate_register_depths=validate_register_depths,
    )


@pytest.fixture(autouse=True)
def _calculated_adapter(monkeypatch):
    monkeypatch.setattr(adapter, "params_to_theta", _calculated_theta)


class Space:
    GLOBAL = GLOBAL
    SHARED = SHARED
    REGISTER = REGISTER


def build_gir(theta):
    decoded = decode_theta(theta)
    program = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(program, passes=pipeline())
    return program


# --------------------------------------------------------------------------- helpers
# A bf16 NT KMN kernel matching Tests/common/gemm/gfx12/loopmodel_bf16_gfx1250.yaml:
# MI 16x16x32, DepthU 64 => S=2 K-substeps, PGR2 (copy off=2), PLR1 (read off=1).
BF16_NT_KMN = {
    "MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 1, 1],
    "MIWaveTile": [2, 2], "MIWaveGroup": [1, 1],
    "MIBlock": [16, 16, 32, 1, 1, 1, 1, 1],
    "DepthU": 64, "WavefrontSize": 32,
    "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1, "HalfPLR": 0, "_HalfPLR": 0,
    "ProblemType": {"DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
                    "TransposeA": False, "TransposeB": True},
    "LoopOrder": "KMN", "NumLdsBlk": 2, "1LDSBuffer": -1,
    "DirectToVgprA": False, "DirectToVgprB": False,
    "GlobalReadVectorWidthA": 8, "GlobalReadVectorWidthB": 8,
    "LocalReadVectorWidth": 8, "LocalReadVectorWidthA": 8, "LocalReadVectorWidthB": 8,
    "InnerUnroll": 1, "VgprPartition": 1,
}


# Same kernel with PrefetchLocalRead=0: NO register read-ahead (dr=0).  This collapses the
# software-pipeline read stage and exercises the single-buffer drain path -- the shape that
# regressed repeatedly during Phase 3h (register depth, sigma_c copy order, drain read-ptr swaps).
BF16_NT_KMN_PLR0 = {**BF16_NT_KMN, "PrefetchLocalRead": 0}


def theta(params):
    """Build theta, re-deriving the read counts from whatever shape the caller ended up with.

    Applied on every call because a test typically spreads a base fixture and then overrides
    MatrixInstruction or a read width -- which would otherwise keep the base's count.
    """
    if params.get("MatrixInstruction"):
        params = mi_inputs(params)
    return adapter.params_to_theta(calculate_registers(params))


def _theta(params):
    """`params_to_theta`, plus a compatibility shim for the scenarios' `VgprPartition*` /
    `VgprReuseStrategy*` keys.
    """
    import dataclasses as _dc
    from tensilelite.LoopModel.theta import group_labels
    params = dict(params)
    parts = {nm: int(params.pop("VgprPartition" + nm, 1) or 1) for nm in ("A", "B")}
    strat = {nm: int(params.pop("VgprReuseStrategy" + nm, 0) or 0) for nm in ("A", "B")}
    th = _calculated_theta(params)
    for nm in ("A", "B"):
        n = parts[nm]
        if n <= 1:
            continue
        labels = group_labels(n)
        st = strat[nm]
        pol = {g: ("unroll" if st == 0 else
                   "inplace" if st == 2 else
                   ("overlap" if i == 0 else "inplace"))
               for i, g in enumerate(labels)}
        op = th.op(nm)
        op.fragment = _dc.replace(
            op.fragment, parts=n, labels=labels, group_policy=pol, ring_depths=None)
    return th


@pytest.mark.parametrize("pgr", [1, 2, 3])
def test_counted_loop_exit_translates_the_drain_frame_once(pgr):
    """The exit converts each T-relative drain frame without losing its final steady copy."""
    from tensilelite.Lowering.gir.analysis import AnalysisManager
    from tensilelite.Lowering.gir.analyses.frame_hazards import FrameHazards, RAW
    from tensilelite.Lowering.gir.analyses.frame_map import FrameMap
    from tensilelite.Lowering.gir.edge_state import Advance
    from tensilelite.Lowering.gir.emit_plan import plan_program
    from tensilelite.Lowering.gir.frame_contract import build_contract

    program = build_gir(_theta(dict(BF16_NT_KMN, PrefetchGlobalRead=pgr)))
    frames = AnalysisManager().get(FrameMap(), program)
    rings = {
        gen.id: gen.ring for gen in program.gens.values()
    }
    latch_attrs = program.edge_attrs[("steady", "steady")]
    exit_attrs = program.edge_attrs[("steady", "drain0")]
    advances = {
        gen.id: transfer.delta
        for gen, transfer in latch_attrs.transfers.items()
        if isinstance(transfer, Advance)
    }
    exit_delta = {
        gen.id: transfer.delta % max(1, gen.ring)
        for gen, transfer in exit_attrs.transfers.items()
        if isinstance(transfer, Advance)
    }

    exits = 0
    for frame in frames.frames("steady"):
        for label, successor in frames.successors(("steady", frame)):
            if label != "drain0":
                continue
            exits += 1
            for gen_id, ring in rings.items():
                assert successor.of(gen_id) == (frame.of(gen_id) + exit_delta[gen_id]) % ring
    assert exits == len(frames.frames("steady"))

    plans = plan_program(program)
    steady = plans["steady"][0].action_id
    drain = plans["drain0"][0].action_id
    transfers = {(edge.dst, edge.src, edge.gen, edge.value)
                 for edge in build_contract(program).edges if edge.relative}
    assert {(steady, steady, gen_id, advances[gen_id] % ring)
            for gen_id, ring in rings.items()} <= transfers
    drain_basis = -sum(
        block.block_role.kind.name == "DRAIN"
        for block in program.blocks.values()
    )
    assert {
        (
            drain,
            steady,
            gen_id,
            (exit_delta[gen_id] - drain_basis) % ring,
        )
        for gen_id, ring in rings.items()
    } <= transfers

    drain_raw = [
        hazard for hazard in AnalysisManager().get(FrameHazards(), program)
        if hazard.kind == RAW
        and hazard.producer.block == "steady"
        and hazard.consumer.block == "drain0"
    ]
    assert drain_raw
    nearest = [hazard for hazard in drain_raw if hazard.gap == 1]
    assert {hazard.producer.operand for hazard in nearest} == {"A", "B"}


def test_readahead_prologue_empty_without_dr():
    """dr=0 (no PLR) -> no read-ahead prologue for any operand."""
    from tensilelite.LoopModel.quantities import QuantityTable
    th = _theta(BF16_NT_KMN_PLR0)
    assert QuantityTable(th).preloaded_tiles(th.op("A"), 0) == []


def test_plr0_reuses_one_rotation_unit():
    """Without read-ahead, each unit is consumed before the same W=1 slot is refilled."""
    th = _theta(BF16_NT_KMN_PLR0)
    r = derive_S(th)
    S = r[0] if isinstance(r, tuple) else r
    assert S.get("A", "g0") == 1
    assert S.get("B", "g0") == 1


def test_dr_g_anchors_from_the_floor():
    """Anchor the derivation itself, so a future rewrite cannot silently change WHICH operand
    keeps its look-ahead.
    """
    from tensilelite.LoopModel.quantities import QuantityTable
    def dr_of(order, dr=1, wt=(2, 2)):
        th = _theta({"MIWaveTile": list(wt), "LoopOrder": order, "PrefetchLocalRead": dr})
        table = QuantityTable(th)
        return {op.name: table.realized_lead(op, dr)
                for op in th.operands if op.movements and op.movements[-1].dst == Space.REGISTER}
    for order in ("KMN", "KNM", "MNK", "MKN", "NMK", "NKM"):
        assert dr_of(order) == {"A": 1, "B": 1}, f"{order}: PLR must be honoured for both operands"
    # W=2 stores two complete rotation units, so PLR2 is the exact capacity of this point.
    assert dr_of("KMN", dr=2) == {"A": 2, "B": 2}
    # PLR=0 means no read-ahead was requested at all
    assert dr_of("KMN", dr=0) == {"A": 0, "B": 0}


def test_broadcast_fan_ignores_a_degenerate_mode():
    """the term-(ii) predicate says the qualifying outer mode must have extent > 1. No
 PARAMETER config can exercise that clause -- `translate` drops degenerate modes, so a theta built
 from params never carries an extent-1 inner mode -- which is exactly why it needs a direct
 test: a mutation deleting the clause passes the whole matrix otherwise.

 A hand-built theta can carry one, so the clause is a real guard, not decoration: without it a
 broadcast mode that re-traverses NOTHING would zero `dr_g` and cost the operand its
 look-ahead."""
    from tensilelite.LoopModel.geometry import broadcast_width
    import dataclasses
    th = _theta({"MIWaveTile": [2, 2], "LoopOrder": "KMN"})
    A = th.op("A")
    assert broadcast_width(th, A) == 1, "KMN baseline should have no term (ii)"
    outermost = th.inner_axes()[0]
    # splice in a mode OUTSIDE the whole the axes it varies over set: a new loop order entry, declared on A's fragment
    # as an axis A is constant over (that declaration is what `geometry.broadcast_axes` reads).
    deg = dataclasses.replace(outermost, name="degenerate", extent=1)
    A.fragment = dataclasses.replace(
        A.fragment, broadcast_axes=tuple(A.fragment.broadcast_axes) + ("degenerate",))
    # theta's nest is fixed at construction, so a different nest means a different theta
    th1 = dataclasses.replace(th, ord=(deg,) + tuple(th.ord))
    assert broadcast_width(th1, A) == 1, \
        "an extent-1 broadcast mode re-traverses nothing and must NOT fire term (ii)"
    th2 = dataclasses.replace(th, ord=(dataclasses.replace(deg, extent=2),) + tuple(th.ord))
    assert broadcast_width(th2, A) == 2, \
        "an extent-2 broadcast mode outer to all of pres(A) MUST fire term (ii)"


# ===========================================================================
# Per-operand S_shared / off  (LDSBufferA|B, PrefetchGlobalReadA|B, PrefetchLocalReadA|B)
# ===========================================================================
def test_shared_depth_is_the_buffer_count_not_the_prefetch_depth():
    """S_shared must come from the operand's LDS BUFFER COUNT, never from `delta`."""
    for pgr in (1, 2):
        th = _theta({"MIWaveTile": [2, 2], "DepthU": 64, "PrefetchGlobalRead": pgr,
                     "LoopOrder": "KMN"})
        for nm in ("A", "B"):
            assert quantities.lds_buffers(th, th.op(nm)) == 2, \
                f"PGR={pgr}: S_shared must be the NumLdsBlk=2 preset, not delta={pgr}"


@pytest.mark.parametrize("key,base", [("LDSBuffer", None),
                                      ("PrefetchGlobalRead", None),
                                      ("PrefetchLocalRead", None)])
def test_per_operand_override_defaults_to_the_preset(key, base):
    """`-1` (the default) must reproduce the whole-kernel preset exactly, so adding these knobs
    changes nothing for a caller that does not set them."""
    p = {"MIWaveTile": [2, 2], "DepthU": 64, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
         "LoopOrder": "KMN"}
    ref = _theta(p)
    got = _theta(dict(p, **{key + "A": -1, key + "B": -1}))
    assert [quantities.lds_buffers(got, got.op(n)) for n in "AB"] == \
           [quantities.lds_buffers(ref, ref.op(n)) for n in "AB"]
    assert got.movement_offsets() == ref.movement_offsets()


def test_lds_buffers_above_the_allocation_is_rejected():
    """Unlike the VGPR side, the LDS allocation is
    sized by Solution.py against MaxLDS -- asking for a deeper ring than it reserved is an
    out-of-bounds LDS write, so it must be refused rather than silently emitted."""
    with pytest.raises(RuntimeError, match="exceeds the kernel's allocated NumLdsBlk"):
        _theta({"MIWaveTile": [2, 2], "DepthU": 64, "PrefetchGlobalRead": 2,
                "LoopOrder": "KMN", "NumLdsBlk": 2, "LDSBufferA": 3})


def test_dtv_operand_has_no_shared_ring_depth():
    """A direct global-to-register trajectory has no shared depth."""
    from tensilelite.LoopModel.quantities import build_S
    th = _theta({"MIWaveTile": [2, 2], "DepthU": 64, "LoopOrder": "KMN", "DirectToVgprA": True})
    A = th.op("A")
    assert A.trajectory.shared is None
    with pytest.raises(RuntimeError, match="no shared placement"):
        quantities.lds_buffers(th, A)
    depths, _minimum = build_S(th)
    assert depths.shared("A") is None
    assert depths.shared("B") == 2


def test_chunk_reach_is_the_distance_over_the_span():
    """`X = floor((span - 1 + distance) / span)`, over the ONE distance the level defines.

    `distance = internal_PLR * group_prefetch_unit * carrier_walk_step`; capacity/staging cap the
    selected PLR rather than silently saturating this physical conversion.
    """
    from tensilelite.LoopModel import geometry
    th = adapter.params_to_theta(dict(
        MatrixInstruction=[16, 16, 32, 1], MIWaveTile=[2, 2], DepthU=64, ElemBytes=2,
        LoopOrder="KMN", PrefetchGlobalRead=2, PrefetchLocalRead=1))
    A = next(o for o in th.operands if o.name == "A")
    level = geometry.readahead_level(th)
    assert level[0] == "Ki", level         # KMN: the outermost non-region inner axis
    n_s = level[1]                              # the level's own extent, 2 here
    assert quantities.chunks_crossed(th, A, 0) == 0, "no read-ahead -> no crossing"
    for dr in range(1, n_s + 1):
        assert quantities.chunks_crossed(th, A, dr) == 1, f"dr={dr} must reach exactly one chunk"
    assert quantities.prefetch_distance_for(th, A, n_s + 1) \
        == (n_s + 1) * geometry.group_prefetch_unit_tiles(th, A)
    assert quantities.chunks_crossed(th, A, n_s + 1) == 2, \
        "the raw physical distance crosses two chunks; the table caps the lead before emission"


def _p212_theta(name="baseline"):
    _d, params = SCENARIOS[name]
    return adapter.params_to_theta(params)


def test_presence_is_a_PER_HOP_fact_and_bulk_ness_IS_presence():
    """line 71 defines bulk-ness AS the axes it varies over: an inner axis a coarse copy spans in ONE
 instruction is not one the copy varies over. So the same operand has two the axes it varies over sets -- the
 bulk copy's and the per-lane read's -- and asking without a hop must keep answering the DATA
 question the derived families (`summation_axes`, `free_axes`) are defined on."""
    th = _p212_theta()
    for op in th.operands:
        if not op.movements:
            continue
        copy_hop = op.movements[0]
        assert copy_hop.is_bulk, "this fixture's first hop should be the bulk global->shared copy"
        # the BULK copy spans every inner axis in one instruction => present on none of them
        assert presence_axes(th, op, copy_hop) == [], op.name
        # the per-lane read varies over exactly what the DATA does
        read_hop = op.movements[-1]
        assert not read_hop.is_bulk
        assert ([m.name for m in presence_axes(th, op, read_hop)]
                == [m.name for m in presence_axes(th, op)] != []), op.name


def test_a_SPLIT_tile_brings_the_region_axis_BACK_into_the_copy_hops_presence():
    """One instruction PER REGION, so the copy is present on the region mode and
 sits one level deeper. This is the fact `emit._region_mode_of` now reads instead of testing
 `op.split` and scanning `op.region_modes` itself."""
    th = _p212_theta("our_split")
    seen = 0
    for op in th.operands:
        if not op.movements or not op.region_axes:
            continue
        seen += 1
        assert op.split > 1
        assert [m.name for m in presence_axes(th, op, op.movements[0])] == [op.region_axes[0]], op.name
    assert seen >= 2, "the split scenario should split at least two operands"


def test_buffer_depths_are_owned_by_placements():
    th = _p212_theta()
    depths, _minimum = build_S(th)
    for operand in th.operands:
        if operand.is_output:
            continue
        assert depths.groups_of(operand.name) == operand.fragment.ring_depths
        assert depths.shared(operand.name) == operand.trajectory.shared.ring_depth


def test_shared_and_register_depths_have_separate_accessors():
    th = _p212_theta()
    depths, _minimum = build_S(th)
    operand = next(item for item in th.operands if not item.is_output)
    group = operand.fragment.groups()[0]
    assert depths.get(operand.name, group) == operand.fragment.ring_depths[group]
    assert depths.shared(operand.name) == operand.trajectory.shared.ring_depth
    assert "shared" not in depths.groups_of(operand.name)


def test_an_operand_BROADCAST_over_the_reduction_does_not_pay_for_it():
    """`free_tiles x k_tiles` multiplies in the THETA-level reduction extent unconditionally, so
 the accumulator -- absent from the reduction by definition -- was counted
 `k_tiles` times over. Presence-derived, with no role test, it is not."""
    from tensilelite.LoopModel import geometry
    th = _p212_theta()
    k = geometry.k_tiles(th)
    assert k > 1, "this fixture must have >1 reduction substep or the bug is invisible"
    for op in th.operands:
        pt = geometry.presence_tiles(th, op)
        assert pt == geometry.free_tiles(th, op) * geometry.summation_tiles(th, op), op.name
        assert geometry.operand_buffer_regs(th, op) == pt * geometry.frag_regs(th, op), op.name
        if op.is_output:                       # broadcast over the reduction: no k factor
            assert geometry.summation_tiles(th, op) == 1
            assert pt == geometry.free_tiles(th, op)
            assert geometry.operand_buffer_regs(th, op) * k \
                == geometry.free_tiles(th, op) * k * geometry.frag_regs(th, op), \
                "the old formula should be exactly k_tiles too big"
        else:                                  # present on the reduction: unchanged
            assert geometry.summation_tiles(th, op) == k
            assert geometry.operand_buffer_regs(th, op) \
                == geometry.free_tiles(th, op) * k * geometry.frag_regs(th, op)


def test_a_sense_that_CONTRADICTS_the_path_is_an_error_not_a_silent_pick():
    """NEGATIVE CONTROL for the cross-check: `is_output` and the hop direction are two statements
    of the same fact, and disagreement is the confusion this function exists to end."""
    import copy as _copy
    rev = _copy.deepcopy(_p212_theta())
    out = next(o for o in rev.operands if o.is_output)
    out.trajectory = Trajectory(Global(), Shared())
    with pytest.raises(RuntimeError, match="runs the other way"):
        rev.__post_init__()


def test_per_hop_presence_REPRODUCES_the_two_hand_rolled_expressions_it_replaced():
    """The equivalence that makes axis 1 a refactor rather than a change, over EVERY scenario."""

    def bulk(op):
        return next((h for h in (op.movements or ()) if h.is_bulk), None)

    def old_mode(th, ops):
        inner = {m.name for m in th.inner_axes()}
        return next((rm for o in ops for rm in o.region_axes if rm in inner), None)

    def new_mode(th, ops):
        for o in ops:
            h = bulk(o)
            m = next((x.name for x in presence_axes(th, o, h)), None) if h else None
            if m:
                return m
        return None

    checked = 0
    for key, (_desc, params) in SCENARIOS.items():
        th = adapter.params_to_theta(params)
        for op in th.operands:
            if not op.movements:
                continue
            checked += 1
            h = bulk(op)
            note = next((m.name for m in presence_axes(th, op, h)), None) if h else None
            assert note == (None if op.split <= 1 else old_mode(th, [op])), \
                f"{key}/{op.name}: the per-region NOTE must be unchanged"
        byname = {o.name: o for o in th.operands}
        fused = {t for g in th.fused_copy_groups for t in g}
        groups = [tuple(g) for g in th.fused_copy_groups]
        groups += [(o.name,) for o in th.operands if bulk(o) and o.name not in fused]
        for g in groups:
            ops = [byname[n] for n in g if n in byname and bulk(byname[n])]
            if not ops:
                continue
            nregions = max((max(1, o.split) for o in ops), default=1)
            if nregions > 1:                       # the ONLY case the caller uses the mode in
                assert new_mode(th, ops) == old_mode(th, ops), \
                    f"{key}/{g}: a USED region mode changed -- this is not a refactor any more"
    assert checked > 40, f"only {checked} op-classes checked; the scenario sweep is not running"


def test_TDMSplit_gate_accepts_the_MT_half_and_refuses_the_DU_half():
    """The MT half splits a FREE axis and is orthogonal to the tail; the DU half splits the
    shared K axis, which is the axis the tail loop also shrinks.  So the gate is on the DU
    factors, not on TDMSplit being set at all.
    """
    def du_of(ts):
        v = [2, 2] if ts is True else list(ts)
        v = v + [1] * (4 - len(v))
        return max(1, int(v[2])), max(1, int(v[3]))

    for accepted in (True, [2, 2], [2, 2, 1, 1], [4, 2, 1, 1], [1, 1], [1, 1, 1, 1]):
        assert du_of(accepted) == (1, 1), f"{accepted} should be MT-only"
    for refused in ([1, 1, 2, 1], [1, 1, 1, 2], [2, 2, 2, 2], [1, 1, 4, 2]):
        assert du_of(refused) != (1, 1), f"{refused} splits DU and must be refused"

    # and the legacy bool the user asked to test with really is the MT-only [2,2,1,1]
    th = adapter.params_to_theta({**BF16_NT_KMN, "TDMSplit": True})
    assert [o.split for o in th.operands if o.movements] == [2, 2]
    assert all(len(o.region_axes) == 1 for o in th.operands if o.movements), \
        "MT split puts ONE region axis on each operand -- its own free axis"


class _Bytes2:
    def numBytes(self):
        return 2


def _kernel(**over):
    k = {"MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 1, 1], "DepthU": 64,
         "MIWaveTileA": 2, "MIWaveTileB": 2, "ProblemType": {"DataType": _Bytes2()},
         "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1, "NumWaves": 1,
         "enableTDMA": 1, "enableTDMB": 1, "NumLdsBlk": 2, "LoopOrder": "KMN"}
    k.update(over)
    return k


def _regions_from_kernel(**over):
    """kernel dict -> theta -> GIR, the way kernel generation actually goes."""
    from tensilelite.LoopModel import adapter
    prog = build_gir(adapter.params_to_theta(adapter.kernel_to_params(_kernel(**over))))
    return prog.meta.get("unit_regions", {})


def test_the_bridge_CARRIES_TDMSplit_through_to_theta():
    """A split Solution must produce a split theta."""
    assert _regions_from_kernel(TDMSplitA=1, TDMSplitB=1) == {("A",): 2, ("B",): 2}
    assert _regions_from_kernel(TDMSplitA=0, TDMSplitB=0) == {("A",): 1, ("B",): 1}
    assert _regions_from_kernel() == {("A",): 1, ("B",): 1}      # absent == unsplit


def test_a_split_kernel_reaches_EMIT_as_one_copy_per_region_with_a_walk():
    """The end-to-end region-walk property, entered from a KERNEL and not from a params dict."""
    from tensilelite.LoopModel import adapter
    from tensilelite.Lowering.gir.emit_plan import plan_block
    prog = build_gir(adapter.params_to_theta(
        adapter.kernel_to_params(_kernel(TDMSplitA=1, TDMSplitB=1))))
    acts = plan_block(prog, "steady")
    copies = [a for a in acts if a.kind == "tensor_load"]
    incs = [a for a in acts if a.kind == "region_inc"]
    assert len(copies) == 4, "2 operands x 2 regions, one copy Move each"
    assert all(a.at["regions"] == 2 for a in copies)
    assert sorted(a.at["region"] for a in copies) == [0, 0, 1, 1]
    assert len(incs) == 4, "one step out and one step back, per operand"
    assert sum(a.at["steps"] for a in incs) == 0, "the walk must close"


def test_the_CHUNK_advance_is_INVARIANT_under_region_splitting():
    """Splitting a tile changes how many LOADS deliver a chunk, never how the chunk pointer moves.
    `GrIncrementRegions` derived the peel's chunk from the POSITIONAL INDEX of the copy among that
    operand's peel copies -- sound while one copy is one chunk, off by `nregions` once it is not.
    """
    from tensilelite.LoopModel import adapter
    from tensilelite.Lowering.gir.emit_plan import plan_block

    def advances(split, **over):
        prog = build_gir(adapter.params_to_theta(
            adapter.kernel_to_params(_kernel(TDMSplit=split, **over))))
        # `to_chunk` is absent on the advance an exit pin asks for: that one is a STEP past
        # whatever arrived, so it names no destination.  It is still one DepthU stride.
        return {lab: [(a.at["unit"], a.at["chunks"], a.at.get("to_chunk"))
                      for a in plan_block(prog, lab) if a.kind == "gr_inc"]
                for lab in prog.blocks}

    for pgr in (1, 2):
        for plr in (0, 1):
            split, plain = (advances(True, PrefetchGlobalRead=pgr, PrefetchLocalRead=plr),
                            advances(False, PrefetchGlobalRead=pgr, PrefetchLocalRead=plr))
            # COMPARED AS A MULTISET PER BLOCK, not as a sequence.
            for lab in set(split) | set(plain):
                assert sorted(split.get(lab, []), key=str) == sorted(plain.get(lab, []), key=str), \
                    f"PGR{pgr} PLR{plr} {lab}: split changed the chunk walk\n{split}\n{plain}"
            assert all(c == 1 for acts in split.values() for _u, c, _t in acts), \
                "every advance is exactly one DepthU stride -- the only thing tdmIncrementGir emits"


class _Bytes1:
    def numBytes(self):
        return 1


def _mxf8_kernel(order, split):
    """The triage Solution, as a kernel dict: MT64x64x256, MI 16x16x128, MXBlock 32, fused TDM.
    MIWaveGroup IS [2,2], MATCHING `NumWaves: 4` AND THE DOCSTRING ().
    """
    return {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2], "DepthU": 256,
            "MIWaveTileA": 2, "MIWaveTileB": 2, "MatrixInstK": 128,
            "ProblemType": {"DataType": _Bytes1(), "MXBlockA": 32, "MXBlockB": 32},
            "PrefetchGlobalRead": 1, "PrefetchLocalRead": 1, "NumWaves": 4,
            "enableTDMA": 1, "enableTDMB": 1, "NumLdsBlk": 2, "LoopOrder": order,
            "TDMSplitA": split, "TDMSplitB": split, "TDMFuse": 0,
            "VectorWidthA": 2, "VectorWidthB": 2,
            "LocalReadVectorWidthMXS": 8,
            "UnrollMajorLDSMXSA": 1, "UnrollMajorLDSMXSB": 1}


def _two_tile_fold():
    """The scale read's supplied coverage: `carrier(t) = t // 2`, `slot(t) = t % 2`."""
    from tensilelite.LoopModel.geometry import TransferCoverage
    tile = Axis("tile", 0)
    return TransferCoverage(
        carrier=tile // 2,
        slot=tile % 2,
    )


def _quantum_violations(order, split):
    from tensilelite.LoopModel import adapter
    from tensilelite.Lowering.gir.emit_plan import plan_block
    from tensilelite.Lowering.gir.coverage import plan_coverage
    q = {"MXSA": _two_tile_fold(), "MXSB": _two_tile_fold()}
    prog = build_gir(adapter.params_to_theta(
        adapter.kernel_to_params(_mxf8_kernel(order, split),
                                 target={"ReadCoverage": q})))
    out = []
    for name in prog.blocks:                       # `blocks` is keyed BY NAME; iterating gives keys
        acts = plan_block(prog, name)
        if acts:
            out += ["%s: %s" % (name, v)
                    for v in plan_coverage(acts, lambda op: q.get(op)).violations]
    return out


def test_the_quantum_check_still_reports_a_REGISTER_straddle():
    """The half of a straddle that is NOT repairable by a union, and so must still be a violation.
    the union answers the LDS half -- one instruction, several source buffers, name them all.
    """
    from tensilelite.Lowering.gir.emit_plan import EmitAction
    from tensilelite.Lowering.gir.coverage import plan_coverage

    def _acts(reg_bufs):
        return [EmitAction(kind="ds_load",
                           at={"tc": "MXSA", "tile": t, "tile_flat": t, "k": 0, "k_flat": 0,
                               "reg_buf": reg_bufs[t], "token_ids": (1,),
                               "region": 0, "regions": 1})
                for t in range(2)]

    q = lambda op: _two_tile_fold() if op == "MXSA" else None
    assert not plan_coverage(_acts([0, 0]), q).violations, \
        "one register generation is a legal merge; the check must stay quiet"
    v = plan_coverage(_acts([0, 1]), q).violations
    assert v, "two register generations under one instruction is ill-formed; the check must report it"
    assert any("REGISTER" in str(x) for x in v), f"the violation must name the register half: {v}"


def test_the_quantum_check_is_clean_on_every_cell():
    """Generation-uniformity holds across the sweep, which is what the check buys."""
    # This order puts the MXS carrier axis on the rotation-unit boundary, so its 2-tile fold must
    # be narrowed before L3 can emit it. Both MT split spellings expose the same missing narrowing.
    bad = {}
    for order in ("KMN", "KMKNMN", "KMNKMN", "KMNMNK"):
        for split in (1, 2):
            v = _quantum_violations(order, split)
            if v:
                bad[(order, split)] = v
    assert not bad, "the merged movement must be generation-uniform; got %r" % (bad,)


def test_absorbing_the_spanned_axis_removes_the_straddle_on_the_shipping_path():
    """the actual repair: the axis one instruction SPANS leaves the read hop's geometry."""
    from tensilelite.LoopModel import geometry
    from tensilelite.LoopModel import adapter
    from tensilelite.Lowering.gir.emit_plan import plan_block
    target = {"ReadVectorElems": {"MXSA": 8, "MXSB": 8},
              "ReadCoverage": {"MXSA": _two_tile_fold(), "MXSB": _two_tile_fold()}}
    for order in ("KMN", "KMKNMN", "KMNKMN", "KMNMNK"):
        for split in (1, 2):
            k = _mxf8_kernel(order, split)
            th = adapter.params_to_theta(adapter.kernel_to_params(k, target=target))
            mxsa = next(o for o in th.operands if o.name == "MXSA")
            hop = next(h for h in mxsa.movements if not h.is_bulk)
            if split == 1:                     # an MT split is what makes Mo exist at all
                assert geometry.coverage_axes(th, mxsa, hop.coverage) == {"Mo"}, \
                    f"{order}: the 2-tile load spans the real factorized Mo axis"
                assert "Mo" not in {
                    axis.name for axis in presence_axes(th, mxsa, hop=hop)
                }, \
                    "a spanned axis is ABSENT from that hop's presence "
            prog = build_gir(th)
            n = {}
            for name in prog.blocks:
                for a in plan_block(prog, name):
                    if a.kind == "ds_load":
                        n[a.at["tc"]] = n.get(a.at["tc"], 0) + 1
            # one act per instruction: MXSA's acts are now HALF A's, matching the b64 coverage
            assert n.get("MXSA", 0) * 2 == n.get("A", 0) or split == 2, \
                f"{order} split{split}: MXSA acts {n} should be half A's once the axis is absorbed"


def test_an_explicit_W_outside_the_band_is_CLAMPED_not_rejected():
    """/ the repair rule : `multibuffer` REPAIRS an out-of-band width, it does not refuse
    the point.
    """
    from tensilelite.LoopModel import build_S
    for want, why in ((1, "below the floor -> clamped UP to L_war"),
                      (99, "above R -> clamped DOWN to R")):
        th = _theta(dict(BF16_NT_KMN))
        A = th.op("A")
        g = A.fragment.groups()[0]
        A.fragment.group_policy = {"*": want}
        S, _floor = build_S(th)                      # must not raise
        got = S.get("A", g)
        assert 1 <= got <= 2, f"W={want} ({why}): clamped to {got}, outside the derived band"
    # and the clamp really is a clamp, not a pass-through
    th = _theta(dict(BF16_NT_KMN))
    th.op("A").fragment.group_policy = {"*": 99}
    S, _ = build_S(th)
    assert S.get("A", th.op("A").fragment.groups()[0]) != 99, \
        "an out-of-band width must be repaired, not honoured verbatim"


# =========================================================================== rho as the agent map
def _rho_sweep_configs():
    """(params, label) over the axes rho is derived from, RESTRICTED TO REALIZABLE POINTS."""
    import itertools
    base, out = {}, []                                  # {} == the `baseline` scenario's defaults
    for o, s, w, wr, ph, rh in itertools.product(
            ["KMN", "KNM", "MKN", "MNK", "NKM", "NMK"],
            [[1, 1, 1, 1], [2, 1, 1, 1], [1, 2, 1, 1], [2, 2, 1, 1]],
            [1, 2, 4], [[0, 0], [1, 1], [2, 2]],
            [{}, {"A": 2}, {"B": 2}], [{}, {"A": 2}, {"B": 2}]):
        need = (s[0] // max(1, wr[0] or s[0])) * (s[1] // max(1, wr[1] or s[1]))
        if need > w:
            continue
        p = dict(base)
        p.update(LoopOrder=o, TDMSplit=s, NumWaves=w,
                 TDMSplitWaveRegions=wr, ReadInstances=ph, ReadAgentGroup=rh)
        out.append((p, f"{o} split={s} waves={w} wr={wr} phi={ph} rho={rh}"))
    return out


def test_agent_assignment_is_consistent_across_the_matrix():
    from tensilelite.LoopModel import checks
    cfgs = _rho_sweep_configs()
    assert len(cfgs) > 500, "sweep collapsed to %d configs -- the filter is too strong" % len(cfgs)
    bad = []
    for params, label in cfgs:
        try:
            th = adapter.params_to_theta(params)
        except Exception:
            continue
        for v in checks.agent_assignment_consistency(th):
            bad.append("%s: %s" % (label, v))
    assert not bad, "agent assignment disagrees on %d point(s):\n  %s" % (
        len(bad), "\n  ".join(bad[:8]))


def test_subwave_distribution_is_not_a_synchronization_scope():
    cfgs = _rho_sweep_configs()
    checked = 0
    for params, label in cfgs:
        if not params.get("ReadAgentGroup"):
            continue
        try:
            th = adapter.params_to_theta(params)
        except Exception:
            continue
        sub = th.agent_assignment.assignments_at("subwave")
        if not sub:
            continue
        checked += 1
        served = th.agent_assignment.served_axes()
        for r in sub:
            assert r.axis not in served or any(
                w.axis == r.axis for w in th.agent_assignment.coarser_than("wave")), (
                "%s: sub-wave mode %r leaked into served_modes()" % (label, r.axis))
        assert served == set(th.wave_served_axes()), label
    assert checked, "no config produced a subwave assignment"


def _expected_agent_facts(params):
    """Independent wave-region alias and sub-wave coverage facts from raw params."""
    ts = params.get("TDMSplit", [1, 1, 1, 1])
    if isinstance(ts, bool):
        ts = [2, 2] if ts else [1, 1]
    ts = list(ts) + [1] * (4 - len(ts))
    aMT, bMT = max(1, ts[0]), max(1, ts[1])
    wr = list(params.get("TDMSplitWaveRegions", []) or []) + [0, 0]
    waveA = max(1, min(aMT, int(wr[0]) or aMT))
    waveB = max(1, min(bMT, int(wr[1]) or bMT))
    # A cut is agent-relative once more than one agent executes the read.  Whether the tiles
    # actually straddle is `ceil(free_tiles / split) % (VW * WG)`, which these params do not
    # state -- with no MIWaveTile the layout takes its conservative arm, so this sweep pins
    # that arm and the alignment term is exercised by the shape tests instead.
    waves = max(1, int(params.get("NumWaves", 1) or 1))
    relative = set()
    if waveA < aMT or (aMT > 1 and waves > 1):
        relative.update(("A", "MXSA"))
    if waveB < bMT or (bMT > 1 and waves > 1):
        relative.update(("B", "MXSB"))
    spans = {n: int(v or 0) for n, v in (params.get("ReadAgentGroup", {}) or {}).items() if int(v or 0) > 1}
    return relative, spans


def test_tdmsplit_wave_layout_marks_region_aliasing_without_specializing_the_axis():
    """Wave placement affects region aliasing, while TDMSplit axes remain coordinates."""
    cfgs = _rho_sweep_configs()
    saw_relative = saw_span = 0
    bad = []
    for params, label in cfgs:
        try:
            th = adapter.params_to_theta(params)
        except Exception:
            continue
        want_relative, want_spans = _expected_agent_facts(params)
        if want_relative:
            saw_relative += 1
        if want_spans:
            saw_span += 1
        if th.wave_served_axes():
            bad.append("%s: TDMSplit axis was wave-specialized: %s"
                       % (label, sorted(th.wave_served_axes())))
        for op in th.operands:
            want = want_spans.get(op.name, 0)
            shared = op.trajectory.shared
            read = op.trajectory.fragment_fill
            if shared is not None and shared.regions.wave_relative != (op.name in want_relative):
                bad.append("%s: %s wave_relative %s != oracle %s"
                           % (label, op.name, shared.regions.wave_relative,
                              op.name in want_relative))
            if read is not None and int(read.agent_group_size or 0) != want:
                bad.append("%s: %s agent_group_size %s != oracle %s"
                           % (label, op.name, read.agent_group_size, want))
    assert saw_relative > 50 and saw_span > 50, \
        "oracle never exercised: relative=%d span=%d" % (saw_relative, saw_span)
    assert not bad, "agent facts diverge from the oracle on %d point(s):\n  %s" % (
        len(bad), "\n  ".join(bad[:8]))


def test_agent_assignment_deduplicates_subwave_coverage_without_absorbing_split_axes():
    """Shared sub-wave coverage is deduplicated without absorbing TDMSplit axes."""
    th = adapter.params_to_theta({"MIWaveTile": [2, 2],
                                  "TDMSplit": [2, 2, 1, 1], "NumWaves": 4,
                                  "TDMSplitWaveRegions": [1, 1],
                                  "ReadAgentGroup": {"A": 2, "MXSA": 2}})
    axes = [r.axis for r in th.agent_assignment.axis_assignments if r.role == "read"]
    assert len(axes) == len(set(axes)), "axis assigned twice: %r" % (axes,)
    assert "Mo" not in axes and "No" not in axes, \
        "TDMSplit is coordinate geometry, not an agent assignment"


def test_agent_assignment_carries_copy_shares_for_every_fusion():
    from tensilelite.LoopModel import adapter

    class _B1:
        def numBytes(self): return 1

    def shares(fuse, num_waves=4):
        k = {"MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 2, 2], "DepthU": 64,
             "MIWaveTileA": 2, "MIWaveTileB": 2, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1,
             "ProblemType": {"DataType": _B1(), "MXBlockA": 32, "MXBlockB": 32},
             "NumWaves": num_waves, "enableTDMA": 1, "enableTDMB": 1, "NumLdsBlk": 2,
             "LoopOrder": "KMN", "TDMFuse": fuse}
        th = adapter.params_to_theta(adapter.kernel_to_params(k))
        return {n: th.agent_assignment.copy_agent_count(n) for n in ("A", "B", "MXSA", "MXSB")}

    # one wave: no set to select between, so every operand keeps the only agent
    assert shares(0, num_waves=1) == {"A": 1, "B": 1, "MXSA": 1, "MXSB": 1}
    assert shares(0) == {"A": 2, "B": 2, "MXSA": 2, "MXSB": 2}   # parity, even
    assert shares(1) == {"A": 2, "B": 2, "MXSA": 2, "MXSB": 2}   # parity, even, crossed
    # the two that miscompared: shares [2,1,1] on the group, every wave on the lone operand
    assert shares(2) == {"A": 2, "B": 4, "MXSA": 1, "MXSB": 1}
    assert shares(3) == {"A": 4, "B": 2, "MXSA": 1, "MXSB": 1}

    # single agent: no partition to state, and the accessor's default is the unspecialized answer
    assert not [r for r in adapter.params_to_theta(adapter.kernel_to_params(
        {"MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 2, 2], "DepthU": 64, "MIWaveTileA": 2,
         "MIWaveTileB": 2, "ProblemType": {"DataType": _B1()}, "PrefetchGlobalRead": 2,
         "PrefetchLocalRead": 1, "NumWaves": 1, "enableTDMA": 1, "enableTDMB": 1,
         "NumLdsBlk": 2, "LoopOrder": "KMN", "TDMFuse": 0})).agent_assignment.axis_assignments if r.role == "copy"]


def test_read_assignment_queries_exclude_copy_entries():
    from tensilelite.LoopModel.theta import AgentAssignment, AgentAxisAssignment
    assignment = AgentAssignment(axis_assignments=(
        AgentAxisAssignment("Mi", "wave", 2, ("A", "read")),
        AgentAxisAssignment("Mi", "wave", 2, ("A", "copy"), role="copy"),
        AgentAxisAssignment("Mi", "wave", 1, ("MXSA", "copy"), role="copy"),
    ))
    assert assignment.group_size_over({"Mi"}, "wave") == 2
    assert [item.extent for item in assignment.assignments_at("wave")] == [2]
    assert assignment.served_axes() == {"Mi"}
    assert (assignment.copy_agent_count("A"), assignment.copy_agent_count("MXSA")) == (2, 1)
    assert assignment.copy_agent_count("nobody") == 1


def test_subwave_assignment_and_wave_relative_regions_are_independent():
    th = adapter.params_to_theta({"MIWaveTile": [2, 2],
                                  "TDMSplit": [2, 2, 1, 1], "NumWaves": 4,
                                  "TDMSplitWaveRegions": [1, 1], "ReadAgentGroup": {"A": 2}})
    a = th.op("A")
    read = a.trajectory.fragment_fill
    assert read.agent_group_size == \
        th.agent_assignment.group_size_over({a.free_mode}, level="subwave") == 2
    assert a.trajectory.shared.regions.wave_relative
    assert not (set(a.region_axes) & th.agent_assignment.served_axes())
    assert set(a.region_axes) <= {axis.name for axis in th.inner_axes()}


@pytest.mark.parametrize("order,plr,expect", [
    # K-innermost: the shipping surface.  A tile's own sequence is k0,k0,..,k1,k1,.. -- sequential
    # runs, so the group is refillable in place and the floor is 1.  Unchanged by.
    ("KMN", 0, {"A": (1, 1), "B": (1, 1)}),
    ("KMN", 1, {"A": (2, 1), "B": (2, 1)}),
    # Whole-set residency is represented by the unit's tile size, not by inflating W.
    ("MKN", 0, {"A": (1, 1), "B": (1, 1)}),
])
def test_the_live_peak_is_measured_per_name_not_per_collapsed_ring(order, plr, expect):
    """requires the peak "per **name**, not per rotation ring" -- "a direct live-range walk on
 the joint `(free-tile, rotation-slot)` name space". Projecting the free tile modes away makes
 two values that live in DIFFERENT names look like they compete for one."""
    th = adapter.params_to_theta({"MIWaveTile": [4, 4], "PrefetchLocalRead": plr,
                                    "PrefetchGlobalRead": 2, "LoopOrder": order})
    for name, (l_pf, l_war) in expect.items():
        op = th.op(name)
        g = op.fragment.groups()[0]
        assert quantities.group_live_peak(th, op, g, post_war=False) == l_pf, (order, name)
        assert quantities.group_live_peak(th, op, g) == l_war, (order, name)


def test_the_prefetch_lead_in_is_applied_in_the_names_own_sequence():
    """The trap that made the first attempt at the joint-space walk wrong, pinned."""
    th = adapter.params_to_theta({"MIWaveTile": [4, 4], "PrefetchLocalRead": 1,
                                    "PrefetchGlobalRead": 2, "LoopOrder": "KMN"})
    op = th.op("A")
    g = op.fragment.groups()[0]
    l_pf = quantities.group_live_peak(th, op, g, post_war=False)
    l_war = quantities.group_live_peak(th, op, g)
    assert (l_pf, l_war) == (2, 1), "prefetch lead-in lost: L_pf must be dr_g+1 above L_war"


def test_the_per_name_floor_is_never_above_the_collapsed_one():
    """SAFETY ARGUMENT for the joint-space walk, kept executable.  It may only REMOVE pessimism: if the
    per-name floor were ever ABOVE the old collapsed one, some already-shipped kernel would have
    been running below its true floor -- a the register-width floor race, not a footprint win.  Swept 630 groups
    when the change landed; this pins a representative slice so a future edit to the walk cannot
    quietly cross that line."""
    import itertools
    for order, plr, mt in itertools.product(("KMN", "KNM", "MNK", "NMK", "MKN", "NKM"),
                                            (0, 1, 2), ([2, 2], [4, 4], [4, 2])):
        try:
            th = adapter.params_to_theta({"MIWaveTile": mt, "PrefetchLocalRead": plr,
                                          "PrefetchGlobalRead": 2, "LoopOrder": order})
        except RuntimeError as e:
            if "gives S" not in str(e):
                raise
            continue                      # no schedulable S here; there is no floor to compare
        for name in ("A", "B"):
            op = th.op(name)
            for g in op.fragment.groups():
                l_war = quantities.group_live_peak(th, op, g)
                l_pf = quantities.group_live_peak(th, op, g, post_war=False)
                assert 1 <= l_war <= l_pf, (order, plr, mt, name, g, l_war, l_pf)


@pytest.mark.parametrize("mi_k,kext", [(32, 2), (16, 4)])
def test_whole_set_residency_grows_the_unit_not_the_width_floor(mi_k, kext):
    """A full inner K sweep is represented in unit size while L_floor remains one unit."""
    from tensilelite.LoopModel import geometry
    th = adapter.params_to_theta({"MIWaveTile": [4, 4], "DepthU": 64,
                                    "MatrixInstruction": [16, 16, mi_k, 1, 1, 4, 4, 2, 2],
                                    "PrefetchLocalRead": 0, "PrefetchGlobalRead": 2,
                                    "LoopOrder": "MNK"})
    assert next(
        int(m.extent.constant_value)
        for m in th.inner_axes()
        if m.name == "Ki"
    ) == kext
    a, b = th.op("A"), th.op("B")
    assert quantities.group_live_peak(th, a, a.fragment.groups()[0]) == 1
    assert quantities.group_live_peak(th, b, b.fragment.groups()[0]) == 1
    assert geometry.group_rotation_unit_tiles(th, a) == kext
    assert geometry.group_rotation_unit_tiles(th, b) == 4 * kext


def test_mkn_whole_set_operand_uses_a_larger_unit_not_a_larger_floor():
    from tensilelite.LoopModel import geometry
    th = adapter.params_to_theta({"MIWaveTile": [4, 4], "PrefetchLocalRead": 0,
                                    "PrefetchGlobalRead": 2, "LoopOrder": "MKN"})
    la = quantities.group_live_peak(th, th.op("A"), th.op("A").fragment.groups()[0])
    lb = quantities.group_live_peak(th, th.op("B"), th.op("B").fragment.groups()[0])
    assert (la, lb) == (1, 1)
    assert geometry.group_rotation_unit_tiles(th, th.op("B")) \
        > geometry.group_rotation_unit_tiles(th, th.op("A"))


def test_the_walk_satisfies_every_closed_fact_the_paper_commits_to():
    """Unit widths are monotonic in read-ahead and have a one-unit no-prefetch floor."""
    import itertools
    checked = dr0 = 0
    for order, plr, mt, du, mik in itertools.product(
            ("KMN", "KNM", "MNK", "NMK", "MKN", "NKM"), (0, 1, 2),
            ([2, 2], [4, 4], [4, 2]), (64, 128), (16, 32)):
        try:
            th = adapter.params_to_theta({
                "MIWaveTile": mt, "DepthU": du, "PrefetchLocalRead": plr, "PrefetchGlobalRead": 2,
                "MatrixInstruction": [16, 16, mik, 1, 1, mt[0], mt[1], 2, 2], "LoopOrder": order})
        except RuntimeError as e:
            if "gives S" not in str(e):
                raise
            continue                      # no schedulable S here; there is no walk to check
        for nm in ("A", "B"):
            op = th.op(nm)
            dr = quantities.requested_read_ahead(th, op)
            for g in op.fragment.groups():
                l_pf = quantities.group_live_peak(th, op, g, post_war=False)
                checked += 1
                prev = quantities.group_live_peak(
                    th, op, g, post_war=False, off=max(0, dr - 1)
                )
                assert l_pf >= max(1, prev), ("read-ahead folds", order, plr, nm, l_pf, prev, dr)
                if dr == 0:
                    dr0 += 1
                    assert l_pf == 1, ("dr_g=0 floor", order, mt, nm, l_pf)
    assert checked > 400 and dr0 > 100, (checked, dr0)


@pytest.mark.parametrize("split", [1, 2, 4])
@pytest.mark.parametrize("wave_regions", [1, 2])
def test_tdmsplit_is_an_exact_wave_tile_axis_factorization(split, wave_regions):
    wt = 8
    th = adapter.params_to_theta({
        "MIWaveTile": [wt, wt], "TDMSplit": [split, split, 1, 1],
        "TDMSplitWaveRegions": [min(split, wave_regions)] * 2,
    })
    extents = {
        axis.name: int(axis.extent.constant_value)
        for axis in th.inner_axes()
    }
    assert extents.get("Mo", 1) * extents.get("Mi", 1) == wt
    assert extents.get("No", 1) * extents.get("Ni", 1) == wt


@pytest.mark.parametrize("order,broadcast_outer_op", [
    ("KMN", None),   # K outermost of the inner nest -> neither operand is broadcast-outer
    ("KNM", None),
    ("NKM", "A"),    # A is broadcast over Ni, the OUTERMOST inner mode: every A name is
    ("NMK", "A"),    # consumed once per N pass, so it is live for the WHOLE trip
    ("MKN", "B"),    # mirror: B broadcast over Mi
    ("MNK", "B"),
])
def test_plr_is_honoured_on_every_loop_order(order, broadcast_outer_op):
    """`PrefetchLocalRead` is a PARAMETER and the register width is DERIVED, so the two must be
    made to agree by deriving the schedule -- never by quietly lowering PLR.
    """
    from tensilelite.LoopModel.geometry import reloads_whole_set
    from tensilelite.LoopModel.quantities import QuantityTable, derive_S

    th = _theta({**BF16_NT_KMN, "LoopOrder": order})
    assert QuantityTable(th, derive_S(th)).refusals() == (), \
        f"{order}: PLR must be honoured on every order now"

    got = {op.name for op in th.operands
           if not op.is_output and reloads_whole_set(th, op)}
    want = {broadcast_outer_op} if broadcast_outer_op else set()
    assert got == want, f"{order}: broadcast-outer operands {got}, expected {want}"


def test_the_plr_state_is_named_in_the_geometry_dump():
    """The dump exposes P, U and requested/cap/realized internal PLR."""
    from tensilelite.LoopModel import render

    for order in ("KMN", "NKM", "MKN"):
        txt = render.render_geometry(_theta({**BF16_NT_KMN, "LoopOrder": order}))
        assert "prefetch_shortfall" not in txt, f"{order}: unexpected downgrade"
        assert "is satisfied" in txt, f"{order}: the dump must state the request is satisfied"
        assert "P(original/region/group)" in txt
        assert "PLR(request/cap/realized)" in txt


# ------------------------------------------------------------------------------------------------
# LoopIR core: spaces, transfers, presence, and the canonical nest
# ------------------------------------------------------------------------------------------------


def _transfer(local_tile, source, destination, where=loopir.TRUE, effect=None):
    return loopir.Transfer(
        local_tile,
        source,
        destination,
        loopir.Effect(
            local_tile if effect is None else effect,
            where,
        ),
    )


def _lower_theta(theta):
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir
    from tensilelite.Lowering.gir.passes import pipeline as gir_pipeline
    from tensilelite.Lowering.gir.passes import run_pipeline

    decoded = decode_theta(theta)
    assert not validate_loopir(decoded.program, decoded.profile)
    program = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(program, passes=gir_pipeline())
    return decoded, program


def test_loopir_import_is_theta_independent():
    script = """
import sys
import tensilelite.LoopModel.loopir
forbidden = (
    'tensilelite.LoopModel.theta',
    'tensilelite.LoopModel.decoder',
    'tensilelite.LoopModel.emit',
    'tensilelite.LoopModel.ir',
    'tensilelite.LoopModel.quantities',
)
loaded = tuple(name for name in forbidden if name in sys.modules)
raise SystemExit(repr(loaded) if loaded else 0)
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_public_functional_api_contains_primitives_not_decoder_policy():
    for name in (
        "rewrite",
        "replace",
        "insert",
        "append",
        "substitute_operation",
        "rewrite_operation",
        "defer",
        "hoist",
        "unroll",
        "pipeline",
    ):
        assert hasattr(loopir, name)
    for name in (
        "resolve_constant_loop_conditions",
        "move_guarded_operations_to_end",
        "unroll_and_sort_operation_runs",
        "rewrite_last_let",
        "append_region",
        "simplify_guards",
    ):
        assert not hasattr(loopir, name)
    assert not any(name.startswith("_") for name in loopir.__all__)


def test_decoder_names_issue_policies_and_unbound_placement_is_zero():
    from tensilelite.LoopModel.decoder import (
        ThetaEmitter, _group_when_named, _slot_when_bound)
    from tensilelite.LoopModel.loopir import Axis
    from tensilelite.LoopModel.loopir.expr import Expr

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "TDMSplit": [1, 1, 1, 1],
        "NumWaves": 1,
    }
    theta = adapter.params_to_theta(params)
    assert {op.name: op.kind for op in theta.operands}["A"] == "mma"
    assert theta.op("C").kind == "output"
    bundle = ThetaEmitter(theta).emit()
    assert bundle.policies == (
        "CopyOrder", "ReadIssueOrder", "ReadGuards", "LeafAxis", "CompletionClasses")

    class _OneGroup:
        fragment = type("F", (), {"groups": staticmethod(lambda: ("g0",))})()

    assert _group_when_named(theta, _OneGroup(), {}) == 0
    axis = Axis("Mi", 4)
    assert _slot_when_bound(Expr("axis", (axis,)), {}) == 0
    assert _slot_when_bound(Expr("axis", (axis,)), {"Mi": 3}) == 3


def test_scheduling_primitives_target_explicit_ast_nodes():
    program, _wave, load0, load1, reads = _g3_program()
    root = program.body
    assert loopir.defer(program, root, (load0,)).body == (
        root[0],
        load1,
        *reads,
        load0,
    )

    program, _wave, load0, load1, reads = _g3_program()
    root = program.body
    assert loopir.hoist(program, root, (reads[-1],)).body == (
        reads[-1],
        root[0],
        load0,
        load1,
        *reads[:-1],
    )

    axis = loopir.Axis("shape", 2)
    loop = loopir.Loop(axis, 0, 2, (reads[0],))
    program = loopir.Program(
        (),
        (*program.axes, axis),
        program.operands,
        (loop,),
        program.agents,
    )
    loopir.unroll(program, loop)
    assert tuple(
        node.value.constant_value
        for node in program.body
        if isinstance(node, loopir.Let)
    ) == (0, 1)


def _g3_program():
    wave = loopir.Axis("wave", 2)
    tile = loopir.Axis("tile", 3)
    a = loopir.Operand("A", (tile,))
    copy = loopir.CompletionClass("copy", loopir.WAVE)
    read = loopir.CompletionClass("read", loopir.WAVE)

    load0 = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(
            a[tile],
            loopir.GLOBAL,
            loopir.SHARED,
            2 * tile + wave < 3,
            effect=a[wave, tile],
        ),),
        copy,
    )
    load1 = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(
            a[tile],
            loopir.GLOBAL,
            loopir.SHARED,
            2 * tile + wave >= 3,
            effect=a[wave, tile],
        ),),
        copy,
    )
    reads = tuple(
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(
                a[index],
                loopir.SHARED,
                loopir.REGISTER,
                effect=a[wave, index],
            ),),
            read,
        )
        for index in range(3)
    )
    program = loopir.Program(
        (),
        (tile,),
        (a,),
        (
            loopir.Region(loopir.STEADY),
            load0,
            load1,
            *reads,
        ),
        ((wave, loopir.WAVE),),
    )
    return program, wave, load0, load1, reads


def _raw_points(program, complete_operation, issue_operation):
    relation = next((
        dependence
        for dependence in loopir.dependences(program)
        if dependence.kind is loopir.RAW
        and dependence.complete.operation is complete_operation
        and dependence.issue.operation is issue_operation
        and dependence.complete.level is loopir.SHARED
        and dependence.issue.level is loopir.SHARED
    ), None)
    return loopir.dependence_points(relation) if relation is not None else ()


def test_expression_analysis_is_stored_on_immutable_values():
    from copy import deepcopy
    import pickle
    from tensilelite.LoopModel.loopir.semantics import _affine

    x = loopir.Axis("x", 4)
    y = loopir.Axis("y", 2)
    trip = loopir.Param("T")
    expression = 2 * x + y + trip
    predicate = (expression >= 1) & (x < y + 2)

    assert expression.free_axes() is expression._free_axes
    assert expression.free_params() is expression._free_params
    assert predicate.free_axes() is predicate._free_axes
    assert predicate.free_params() is predicate._free_params
    assert _affine(expression) is None
    assert expression._affine_computed
    affine = 2 * x + y + 3
    assert loopir.expr_equivalent(affine, y + 3 + 2 * x)
    assert affine._equivalence_key is not None
    copied_x, copied_y, copied_affine = deepcopy((x, y, affine))
    assert loopir.expr_equivalent(
        copied_affine,
        2 * copied_x + copied_y + 3,
    )
    pickled_x, pickled_y, pickled_affine = pickle.loads(
        pickle.dumps((x, y, affine))
    )
    assert loopir.expr_equivalent(
        pickled_affine,
        2 * pickled_x + pickled_y + 3,
    )


def test_g3_tensor_load_dependencies_are_exact_per_wave():
    program, wave, load0, load1, reads = _g3_program()

    assert {
        value for complete, _issue in _raw_points(program, load0, reads[0])
        for axis, value in complete.agents if axis is wave
    } == {0, 1}
    assert not _raw_points(program, load1, reads[0])

    assert {
        value for complete, _issue in _raw_points(program, load0, reads[1])
        for axis, value in complete.agents if axis is wave
    } == {0}
    assert {
        value for complete, _issue in _raw_points(program, load1, reads[1])
        for axis, value in complete.agents if axis is wave
    } == {1}

    assert not _raw_points(program, load0, reads[2])
    assert {
        value for complete, _issue in _raw_points(program, load1, reads[2])
        for axis, value in complete.agents if axis is wave
    } == {0, 1}


def test_dependence_repr_does_not_embed_program_subtrees():
    program, _wave, _load0, _load1, _reads = _g3_program()
    assert max(
        len(repr(dependence))
        for dependence in loopir.dependences(program)
    ) < 4096


def test_loopir_render_is_local_first_effect_last_with_named_axes():
    program, _wave, _load0, _load1, _reads = _g3_program()
    text = loopir.render(program)
    assert text.index("local=A[tile=0:3]") < text.index(
        "effect=A[wave=wave, tile=0:3]"
    )
    assert text.index("register=A[tile=0]") < text.index(
        "effect=A[wave=wave, tile=0]"
    )
    assert "case " not in text


def test_loopir_render_prints_an_unbound_axis_as_its_full_range():
    from tensilelite.LoopModel.skeleton import decode_theta

    text = loopir.render(decode_theta(theta(BF16_NT_KMN)).program)

    # One tensor_load moves the whole tile: no Loop or Let binds Ki / Mi.
    assert "tensor_load local=A[iter=0, Ki=0:2, Mi=0:2]" in text
    # Inside `for Ki, Mi` the same coordinates are single values.
    assert "read(A[iter=iter, Ki=Ki, Mi=Mi]@register" in text


@pytest.mark.parametrize("persistent", [False, True])
def test_every_runtime_axis_an_operation_reads_is_bound(persistent):
    from tensilelite.LoopModel.skeleton import decode_theta

    params = calculate_registers(
        {**mi_inputs(BF16_NT_KMN), "Persistent": persistent}
    )
    program = decode_theta(_RAW_PARAMS_TO_THETA(params)).program

    checked = 0
    for occurrence in loopir.occurrences(program):
        if not isinstance(occurrence.node, (loopir.Movement, loopir.Compute)):
            continue
        bound = {axis for axis, _lo, _hi in occurrence.domains}
        bound.update(axis for axis, _value in occurrence.bindings)
        for tile in loopir.operation_tiles(occurrence.node):
            for expression in tile.indices:
                for axis in expression.free_axes():
                    if axis.extent.free_params():
                        assert axis in bound, loopir.render(program)
                        checked += 1
    assert checked


def test_ordinary_schedule_keeps_guards_without_switches():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta

    decoded = decode_theta(adapter.params_to_theta({
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "LoopOrder": "KMN",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
    }))
    nodes = tuple(loopir.walk(decoded.program))
    assert any(isinstance(node, loopir.Cond) for node in nodes)
    assert not any(isinstance(node, loopir.Switch) for node in nodes)


def test_loopir_dependence_vocabulary_is_raw_and_war_only():
    assert tuple(kind.name for kind in loopir.DependenceKind) == ("RAW", "WAR")
    assert not hasattr(loopir, "WAW")


def test_new_loopir_checker_rejects_reordered_phase_markers():
    from tensilelite.LoopModel.checks import validate_loopir

    tile = loopir.Axis("tile", 1)
    operand = loopir.Operand("A", (tile,))
    move = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(operand[tile], loopir.GLOBAL, loopir.SHARED),),
        loopir.CompletionClass("copy", loopir.WAVE),
    )
    program = loopir.Program(
        (),
        (tile,),
        (operand,),
        (
            loopir.Region(loopir.STEADY),
            move,
            loopir.Region(loopir.PROLOGUE),
            move,
        ),
    )
    assert any(
        "out of order" in error
        for error in validate_loopir(program)
    )


def test_loopir_checker_rejects_noncovering_tensorload_effects():
    from tensilelite.LoopModel.checks import validate_loopir

    tile = loopir.Axis("tile", 2)
    operand = loopir.Operand("A", (tile,))
    copies = tuple(
        loopir.Movement(
            loopir.TENSOR_LOAD,
            (_transfer(
                operand[tile],
                loopir.GLOBAL,
                loopir.SHARED,
                where=tile == 0,
            ),),
            loopir.CompletionClass(f"copy{region}", loopir.WAVE),
        )
        for region in range(2)
    )
    program = loopir.Program((), (tile,), (operand,), copies)
    assert any(
        "not a disjoint cover" in error
        for error in validate_loopir(program)
    )


def test_wave_sensitive_effect_has_sixteen_points_but_local_tile_has_eight():
    wave = loopir.Axis("wave", 2)
    tile = loopir.Axis("tile", 8)
    a = loopir.Operand("A", (tile,))
    movement = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(
            a[tile],
            loopir.GLOBAL,
            loopir.SHARED,
            effect=a[wave, tile],
        ),),
        loopir.CompletionClass("copy", loopir.WAVE),
    )
    program = loopir.Program(
        (), (tile,), (a,), (movement,), ((wave, loopir.WAVE),)
    )
    write = next(
        effect for effect in loopir.effects(program)
        if effect.kind is loopir.WRITE
    )
    assert len(loopir.effect_points(write)) == 16
    assert len({
        point.tile[-1] for point in loopir.effect_points(write)
    }) == 8
    assert len(movement.transfers[0].local_tile.indices) == 1
    assert len(movement.effect_for(0).tile.indices) == 2


def test_ds_load_reads_effect_tile_and_writes_wave_local_tile():
    wave = loopir.Axis("wave", 2)
    tile = loopir.Axis("tile", 8)
    a = loopir.Operand("A", (tile,))
    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(
            a[tile],
            loopir.SHARED,
            loopir.REGISTER,
            effect=a[wave, tile],
        ),),
        loopir.CompletionClass("read", loopir.WAVE),
    )
    program = loopir.Program(
        (), (tile,), (a,), (read,), ((wave, loopir.WAVE),)
    )
    source, destination = loopir.effects(program)
    assert source.kind is loopir.READ
    assert destination.kind is loopir.WRITE
    assert len(loopir.effect_points(source)) == 16
    assert len(loopir.effect_points(destination)) == 8
    assert loopir.effect_domain(source).agent_axes == ((wave, loopir.WAVE),)
    assert loopir.effect_domain(destination).agent_axes == ()


def test_declared_wave_is_not_implicitly_added_to_wave_invariant_effect():
    wave = loopir.Axis("wave", 4)
    tile = loopir.Axis("tile", 8)
    a = loopir.Operand("A", (tile,))
    movement = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[tile], loopir.GLOBAL, loopir.SHARED),),
        loopir.CompletionClass("copy", loopir.WAVE),
    )
    program = loopir.Program(
        (), (tile,), (a,), (movement,), ((wave, loopir.WAVE),)
    )
    write = next(
        effect for effect in loopir.effects(program)
        if effect.kind is loopir.WRITE
    )
    assert loopir.effect_domain(write).agent_axes == ()
    assert len(loopir.effect_points(write)) == 8


def test_g3_finite_wave_tile_intersection_remains_exact_with_runtime_loop():
    trip = loopir.Param("T")
    iteration = loopir.Axis("iter", trip)
    wave = loopir.Axis("wave", 2)
    tile = loopir.Axis("tile", 3)
    a = loopir.Operand("A", (iteration, tile))
    copy = loopir.CompletionClass("copy", loopir.WAVE)
    read = loopir.CompletionClass("read", loopir.WAVE)
    loads = tuple(
        loopir.Movement(
            loopir.TENSOR_LOAD,
            (_transfer(
                a[iteration, tile],
                loopir.GLOBAL,
                loopir.SHARED,
                (2 * tile + wave < 3) if region == 0
                else (2 * tile + wave >= 3),
                effect=a[wave, iteration, tile],
            ),),
            copy,
        )
        for region in range(2)
    )
    reads = tuple(
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(
                a[iteration, index],
                loopir.SHARED,
                loopir.REGISTER,
                effect=a[wave, iteration, index],
            ),),
            read,
        )
        for index in range(3)
    )
    program = loopir.Program(
        (trip,),
        (iteration, tile),
        (a,),
        (
            loopir.Region(loopir.STEADY),
            loopir.Loop(iteration, 0, trip, (*loads, *reads)),
        ),
        ((wave, loopir.WAVE),),
    )
    shared_raw = tuple(
        dependence for dependence in loopir.dependences(program)
        if dependence.kind is loopir.RAW
        and dependence.complete.level is loopir.SHARED
        and dependence.issue.level is loopir.SHARED
    )
    assert {
        (dependence.complete.operation, dependence.issue.operation)
        for dependence in shared_raw
    } == {
        (loads[0], reads[0]),
        (loads[0], reads[1]),
        (loads[1], reads[1]),
        (loads[1], reads[2]),
    }


def test_free_axis_is_a_bulk_local_effect_domain_not_an_issue_loop():
    program, _wave, load0, _load1, _reads = _g3_program()
    write = next(
        effect for effect in loopir.effects(program)
        if effect.operation is load0
        and effect.kind is loopir.WRITE
        and effect.level is loopir.SHARED
    )
    domain = loopir.effect_domain(write)
    assert tuple(axis.name for axis in domain.local_axes) == ("tile",)
    assert len(loopir.effect_points(write)) == 3


def test_dependence_is_minimal_and_kind_is_derived():
    assert tuple(field.name for field in fields(loopir.Effect)) == (
        "tile",
        "where",
    )
    assert tuple(field.name for field in fields(loopir.Dependence)) == (
        "complete",
        "issue",
        "domain",
    )
    program, _wave, load0, _load1, reads = _g3_program()
    assert all(
        isinstance(effect, loopir.EffectInstance)
        for effect in loopir.effects(program)
    )
    dependence = next(
        value for value in loopir.dependences(program)
        if value.complete.operation is load0
        and value.issue.operation is reads[0]
        and value.complete.level is loopir.SHARED
        and value.issue.level is loopir.SHARED
    )
    assert dependence.kind is loopir.RAW


def test_completion_wait_is_coalesced_across_ordered_serial_switch_cases():
    index = loopir.Axis("index", 2)
    tile = loopir.Axis("tile", 1)
    a = loopir.Operand("A", (tile,))
    copy_completion = loopir.CompletionClass("copy", loopir.WAVE)
    read_completion = loopir.CompletionClass("read", loopir.WAVE)
    copy = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[0], loopir.GLOBAL, loopir.SHARED),),
        copy_completion,
    )
    reads = tuple(
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(a[0], loopir.SHARED, loopir.REGISTER),),
            read_completion,
        )
        for _case in range(2)
    )
    program = loopir.Program(
        (),
        (index, tile),
        (a,),
        (
            loopir.Region(loopir.STEADY),
            copy,
            loopir.Loop(
                index,
                0,
                index.extent,
                (loopir.Switch(
                    index,
                    ((0, (reads[0],)), (1, (reads[1],))),
                ),),
            ),
        ),
    )

    required = tuple(
        dependence
        for dependence in loopir.required_dependences(program)
        if dependence.kind is loopir.RAW
        and dependence.complete.operation is copy
    )
    assert len(required) == 1
    assert required[0].issue.operation is reads[0]


def test_completion_wait_is_not_coalesced_across_conditional_arms():
    selector = loopir.Param("selector")
    index = loopir.Axis("index", 1)
    a = loopir.Operand("A", (index,))
    copy_completion = loopir.CompletionClass("copy", loopir.WAVE)
    read_completion = loopir.CompletionClass("read", loopir.WAVE)
    copy = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[index], loopir.GLOBAL, loopir.SHARED),),
        copy_completion,
    )
    reads = tuple(
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(a[index], loopir.SHARED, loopir.REGISTER),),
            read_completion,
        )
        for _arm in range(2)
    )
    program = loopir.Program(
        (selector,),
        (index,),
        (a,),
        (
            loopir.Region(loopir.STEADY),
            copy,
            loopir.Cond(selector == 0, (reads[0],), (reads[1],)),
        ),
    )

    required = tuple(
        dependence
        for dependence in loopir.required_dependences(program)
        if dependence.kind is loopir.RAW
        and dependence.complete.operation is copy
    )
    assert {dependence.issue.operation for dependence in required} == set(reads)


def test_program_bodies_hold_loopir_nodes_and_region_is_only_a_marker():
    program, _wave, _load0, _load1, _reads = _g3_program()
    assert all(isinstance(node, loopir.LoopIR) for node in program.body)
    marker = program.body[0]
    assert isinstance(marker, loopir.Region)
    assert tuple(field.name for field in fields(marker)) == ("tag",)


def test_movement_transfer_has_explicit_effect_and_local_tiles():
    _program, _wave, load0, _load1, _reads = _g3_program()
    transfer = load0.transfers[0]
    assert loopir.expr_equivalent(
        transfer.local_tile.indices[0],
        loopir.as_expr(_program.axes[0]),
    )
    assert load0.effect_for(0).tile.indices[0].free_axes() == frozenset((_wave,))
    assert not hasattr(transfer, "source_tile")
    assert not hasattr(transfer, "destination_tile")


def test_operation_api_has_checked_ds_load_and_implicit_serial_loops():
    tile = loopir.Axis("tile", 2)
    a = loopir.Operand("A", (tile,))
    b = loopir.Operand("B", (tile,))
    completion = loopir.CompletionClass("read", loopir.WAVE)
    assert issubclass(loopir.DS_LOAD, loopir.MovementOp)
    assert issubclass(loopir.WMMA, loopir.ComputeOp)

    with pytest.raises(loopir.IRTypeError, match="SHARED->REGISTER"):
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(a[tile], loopir.GLOBAL, loopir.SHARED),),
            completion,
        )
    independent = loopir.Movement(
        loopir.TENSOR_LOAD,
        (
            _transfer(a[tile], loopir.GLOBAL, loopir.SHARED),
            _transfer(
                b[tile],
                loopir.GLOBAL,
                loopir.SHARED,
                tile == 0,
            ),
        ),
        completion,
    )
    assert len(independent.transfers) == 2

    common_effect = loopir.Effect(a[tile], tile >= 0)
    common = loopir.Movement(
        loopir.DS_LOAD,
        (loopir.Transfer(a[tile], loopir.SHARED, loopir.REGISTER),),
        completion,
        effect=common_effect,
    )
    assert common.effect_for(0) is common_effect
    assert common.tile_for_endpoint(0, source=True) is common_effect.tile
    assert loopir.expr_equivalent(
        common.tile_for_endpoint(0, source=False).indices[0],
        a[tile].indices[0],
    )

    with pytest.raises(loopir.IRTypeError, match="needs an Effect"):
        loopir.Movement(
            loopir.DS_LOAD,
            (loopir.Transfer(a[tile], loopir.SHARED, loopir.REGISTER),),
            completion,
        )
    with pytest.raises(loopir.IRTypeError, match="not both"):
        loopir.Movement(
            loopir.DS_LOAD,
            (_transfer(a[tile], loopir.SHARED, loopir.REGISTER),),
            completion,
            effect=loopir.Effect(a[tile]),
        )

    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(a[tile], loopir.SHARED, loopir.REGISTER),),
        completion,
    )
    loop = loopir.Loop(tile, (read,))
    assert not hasattr(loop, "binding")
    for removed in ("LOCAL_READ", "MATRIX", "ELEMENTWISE", "SERIAL"):
        assert not hasattr(loopir, removed)

    wave = loopir.Axis("wave", 2)
    with pytest.raises(loopir.IRTypeError, match="cannot be bound by Loop"):
        loopir.Program(
            (),
            (tile,),
            (a,),
            (loopir.Loop(wave, (read,)),),
            ((wave, loopir.WAVE),),
        )


def test_rewrite_mutates_the_program_in_place():
    program, _wave, load0, _load1, _reads = _g3_program()
    rewritten = loopir.rewrite(
        program,
        lambda node: () if node is load0 else node,
    )
    assert rewritten is program
    assert load0 not in tuple(loopir.walk(rewritten))
    assert rewritten.check() is rewritten


def test_program_body_check_can_be_deferred_explicitly():
    program, _wave, _load0, _load1, _reads = _g3_program()
    tile = program.axes[0]
    undeclared = loopir.Operand("undeclared", (tile,))
    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(
            undeclared[tile],
            loopir.SHARED,
            loopir.REGISTER,
        ),),
        loopir.CompletionClass("read", loopir.WAVE),
    )

    with pytest.raises(loopir.IRTypeError, match="undeclared operand"):
        program.with_body((read,))
    unchecked = program.with_body((read,), check=False)
    assert unchecked.body == (read,)
    with pytest.raises(loopir.IRTypeError, match="undeclared operand"):
        unchecked.check()


def test_tensorload_partition_mutates_generic_structure():
    wave = loopir.Axis("wave", 2)
    tile = loopir.Axis("tile", 3)
    a = loopir.Operand("A", (tile,))
    copy = loopir.CompletionClass("copy", loopir.WAVE)
    load = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(
            a[tile],
            loopir.GLOBAL,
            loopir.SHARED,
            effect=a[wave, tile],
        ),),
        copy,
    )
    program = loopir.Program(
        (),
        (tile,),
        (a,),
        (load,),
        ((wave, loopir.WAVE),),
    )
    partitioned = loopir.partition_movement(
        program,
        load,
        (2 * tile + wave < 3, 2 * tile + wave >= 3),
        (copy, copy),
    )
    assert partitioned is program
    parts = tuple(
        node for node in loopir.walk(partitioned)
        if isinstance(node, loopir.Movement)
    )
    assert len(parts) == 2
    points = []
    for part in parts:
        write = next(
            effect for effect in loopir.effects(partitioned)
            if effect.operation is part
            and effect.kind is loopir.WRITE
            and effect.level is loopir.SHARED
        )
        points.append({
            (tuple(value for _axis, value in point.agents), point.tile)
            for point in loopir.effect_points(write)
        })
    assert not points[0] & points[1]
    assert len(points[0] | points[1]) == 6


def test_fuse_combines_transfers_but_not_domains():
    tile_a = loopir.Axis("tile_a", 2)
    tile_b = loopir.Axis("tile_b", 1)
    a = loopir.Operand("A", (tile_a,))
    b = loopir.Operand("B", (tile_b,))
    copy = loopir.CompletionClass("copy", loopir.WAVE)
    load_a = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[tile_a], loopir.GLOBAL, loopir.SHARED),),
        copy,
    )
    load_b = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(b[tile_b], loopir.GLOBAL, loopir.SHARED),),
        copy,
    )
    program = loopir.Program((), (tile_a, tile_b), (a, b), (load_a, load_b))
    fused = loopir.fuse_movements(program, (load_a, load_b), copy)
    operation = tuple(loopir.walk(fused))[0]
    assert isinstance(operation, loopir.Movement)
    assert tuple(
        transfer.local_tile.operand.name for transfer in operation.transfers
    ) == (
        "A",
        "B",
    )
    write_domains = tuple(
        tuple(axis.name for axis in loopir.effect_domain(effect).local_axes)
        for effect in loopir.effects(fused)
        if effect.kind is loopir.WRITE
    )
    assert write_domains == (("tile_a",), ("tile_b",))


def test_pipeline_mutates_composition_of_ordinary_nodes_and_markers():
    trip = loopir.Param("T")
    iteration = loopir.Axis("iter", trip)
    tile = loopir.Axis("tile", 1)
    a = loopir.Operand("A", (iteration, tile))
    copy = loopir.CompletionClass("copy", loopir.WAVE)
    load = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[iteration, tile], loopir.GLOBAL, loopir.SHARED),),
        copy,
    )
    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(a[iteration, tile], loopir.SHARED, loopir.REGISTER),),
        loopir.IMMEDIATE,
    )
    main = loopir.Loop(iteration, 0, trip, (load, read))
    program = loopir.Program((trip,), (iteration, tile), (a,), (main,))
    pipelined = loopir.pipeline(program, main, ((load, 1),))

    assert pipelined is program
    guard = pipelined.body[0]
    assert isinstance(guard, loopir.Cond)
    assert tuple(
        node.tag for node in guard.then_body if isinstance(node, loopir.Region)
    ) == (loopir.PROLOGUE, loopir.STEADY, loopir.DRAIN)
    assert isinstance(guard.else_body[0], loopir.Region)
    assert guard.else_body[0].tag is loopir.SHORT
    assert not hasattr(loopir, "Peel")


def test_removed_first_attempt_values_are_not_public():
    for name in (
        "Placement",
        "Ref",
        "AgentPoint",
        "AgentSet",
        "Wait",
        "Sync",
        "TileFootprint",
        "TileAccess",
        "EffectDomain",
        "EffectPoint",
        "ScheduleIR",
    ):
        assert not hasattr(loopir, name)


def test_lowering_directly_converts_order_without_schedule_policy():
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir
    from tensilelite.Lowering.gir.nodes import Move

    program, _wave, load0, load1, reads = _g3_program()
    gir = lower_to_gir(program)
    operations = [
        operation
        for block in gir.blocks.values()
        for operation in block.body
    ]
    assert all(isinstance(operation, Move) for operation in operations)
    assert tuple(operation.unit for operation in operations) == (
        ("A",),
        ("A",),
        (),
        (),
        (),
    )

    source = inspect.getsource(__import__(
        "tensilelite.Lowering.loopir_to_gir",
        fromlist=("lower_to_gir",),
    ))
    assert "LoopModel.geometry" not in source
    assert "LoopModel.quantities" not in source
    assert "TDMSplit" not in source
    assert "TDMFuse" not in source


def test_stored_effect_change_removes_derived_edge_and_lowered_dependency():
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir
    from tensilelite.Lowering.gir.nodes import Move

    tile = loopir.Axis("tile", 2)
    a = loopir.Operand("A", (tile,))
    copy = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(a[0], loopir.GLOBAL, loopir.SHARED),),
        loopir.CompletionClass("copy", loopir.WAVE),
    )
    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(a[0], loopir.SHARED, loopir.REGISTER),),
        loopir.CompletionClass("read", loopir.WAVE),
    )
    program = loopir.Program((), (tile,), (a,), (copy, read))
    assert any(
        edge.kind is loopir.RAW
        and edge.complete.operation is copy
        and edge.issue.operation is read
        for edge in loopir.dependences(program)
    )
    lowered = lower_to_gir(program)
    moves = tuple(
        operation
        for block in lowered.blocks.values()
        for operation in block.body
        if isinstance(operation, Move)
    )
    assert moves[1].deps

    unrelated = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(
            a[0],
            loopir.SHARED,
            loopir.REGISTER,
            effect=a[1],
        ),),
        loopir.CompletionClass("read", loopir.WAVE),
    )
    changed = loopir.Program((), (tile,), (a,), (copy, unrelated))
    assert not any(
        edge.kind is loopir.RAW
        and edge.complete.operation is copy
        and edge.issue.operation is unrelated
        for edge in loopir.dependences(changed)
    )
    changed_moves = tuple(
        operation
        for block in lower_to_gir(changed).blocks.values()
        for operation in block.body
        if isinstance(operation, Move)
    )
    assert not changed_moves[1].deps


def test_theta_pipeline_builds_valid_loopir_gir():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir
    from tensilelite.Lowering.gir import check_plan
    from tensilelite.Lowering.gir.passes import pipeline as gir_pipeline
    from tensilelite.Lowering.gir.passes import run_pipeline

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
    }
    theta = adapter.params_to_theta(params)
    decoded = decode_theta(theta)
    assert not validate_loopir(decoded.program, decoded.profile)
    derived = loopir.dependences(decoded.program)
    required = loopir.required_dependences(decoded.program)
    assert derived and required
    actual = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(actual, passes=gir_pipeline())
    assert not check_plan(actual)


def test_dependency_free_lowering_preserves_emitted_gir():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.gir.passes import pipeline as gir_pipeline
    from tensilelite.Lowering.gir.passes import run_pipeline
    from tensilelite.Lowering.gir.render import render_gir
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "LoopOrder": "KMN",
    }
    unchecked = decode_theta(adapter.params_to_theta(params))
    without_dependencies = lower_to_gir(
        unchecked.program,
        unchecked.profile,
        include_dependencies=False,
    )

    checked = decode_theta(adapter.params_to_theta(params))
    with_dependencies = lower_to_gir(checked.program, checked.profile)
    for block in with_dependencies.blocks.values():
        for operation in block.body:
            if hasattr(operation, "deps"):
                operation.deps = ()

    run_pipeline(
        with_dependencies,
        passes=gir_pipeline(),
        verify=False,
    )
    run_pipeline(
        without_dependencies,
        passes=gir_pipeline(),
        verify=False,
    )
    assert render_gir(with_dependencies) == render_gir(
        without_dependencies
    )


def test_target_lowering_uses_direct_ledger_not_symbolic_oracle(monkeypatch):
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    import tensilelite.Lowering.loopir_to_gir as lowering

    decoded = decode_theta(adapter.params_to_theta({
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "LoopOrder": "KMN",
    }))
    monkeypatch.setattr(
        lowering,
        "dependences",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("symbolic dependence oracle ran")
        ),
    )
    ledger = lowering._build_dependency_ledger(
        decoded.program,
        decoded.profile,
    )
    ledger_rows = sum(
        len(records)
        for records in ledger.values()
    )
    assert 0 < ledger_rows < 32
    assert lowering.lower_to_gir(decoded.program, decoded.profile).blocks


def test_wave_is_a_program_agent_not_a_loop_or_program_axis():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta

    decoded = decode_theta(adapter.params_to_theta({
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "NumWaves": 4,
    }))
    assert tuple(
        (axis.name, scope)
        for axis, scope in decoded.program.agents
    ) == (("wave", loopir.WAVE),)
    assert all(axis.name != "wave" for axis in decoded.program.axes)
    assert all(
        node.axis.name != "wave"
        for node in loopir.walk(decoded.program)
        if isinstance(node, loopir.Loop)
    )


def test_runtime_iter_is_projected_to_generation_phase_not_discarded():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir
    from tensilelite.Lowering.gir.nodes import Move, RelativePhase

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
    }
    decoded = decode_theta(adapter.params_to_theta(params))
    gir = lower_to_gir(decoded.program, decoded.profile)
    steady_copies = [
        operation
        for operation in gir.blocks["steady"].body
        if isinstance(operation, Move)
        and operation.dsts
        and operation.dsts[0].tile.space == "shared"
    ]
    assert steady_copies
    assert all(
        isinstance(operation.dsts[0].phase, RelativePhase)
        and operation.dsts[0].phase.delta == 1
        for operation in steady_copies
    )
    assert all(
        axis != "iter"
        for operation in steady_copies
        for axis, _value in operation.dsts[0].tile.coord
    )


def test_post_finalize_read_retiming_requires_profile_refinalization():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir

    decoded = decode_theta(adapter.params_to_theta({
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "LoopOrder": "KMN",
    }))
    read = next(
        operation for operation in loopir.operations(decoded.program)
        if isinstance(operation, loopir.Movement)
        and operation.op is loopir.DS_LOAD
    )
    retimed = loopir.rewrite_operation(
        decoded.program,
        read,
        lambda operation: loopir.substitute_operation(
            operation,
            {
                axis: 0
                for axis in operation.transfers[0].local_tile.operand.axes
            },
        ),
    )
    errors = validate_loopir(retimed, decoded.profile)
    assert any("re-finalize" in error for error in errors)
    with pytest.raises(RuntimeError, match="re-finalize"):
        lower_to_gir(retimed, decoded.profile)


@pytest.mark.parametrize("order", ("KMN", "KNM", "MKN", "MNK", "NKM", "NMK"))
def test_all_basic_loop_orders_lower_to_valid_gir(order):
    from tensilelite.LoopModel import adapter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": order,
    }
    theta = adapter.params_to_theta(params)
    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


def test_tdmsplit_tdmfuse_multiwave_program_lowers_to_valid_gir():
    from tensilelite.LoopModel import adapter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "TDMSplit": [2, 2, 1, 1],
        "TDMSplitWaveRegions": [1, 1],
        "NumWaves": 4,
        "TDMFuse": 0,
    }
    theta = adapter.params_to_theta(params)
    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


def test_decoder_wires_odd_read_groups_into_tensorload_effects():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.decoder import ThetaEmitter

    params = {
        "MIWaveTile": [6, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 6, 2, 2, 1],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "TDMSplit": [2, 1, 1, 1],
        "TDMSplitWaveRegions": [2, 1],
        "NumWaves": 2,
        "VectorWidthA": 2,
        "VectorWidthB": 2,
    }
    emitter = ThetaEmitter(adapter.params_to_theta(params))
    program = loopir.Program(
        tuple(emitter.params),
        tuple(emitter.axes),
        tuple(emitter.operands.values()),
        emitter.emit_copy_nest(),
        emitter.agents,
    )
    writes = tuple(
        effect
        for effect in loopir.effects(program)
        if effect.kind is loopir.WRITE
        and effect.level is loopir.SHARED
        and effect.tile.operand.name == "A"
    )
    assert len(writes) == 2
    points = [
        {
            point.tile
            for point in loopir.effect_points(
                effect,
                {program.params[0]: 1},
            )
        }
        for effect in writes
    ]
    assert all(len(region) == 6 for region in points)
    assert points[0].isdisjoint(points[1])
    # (wave, iter, Ki, Mo, Mi) -- Ki is in the walk at extent 1, so it is always 0.
    assert (0, 0, 0, 0, 2) in points[0]
    assert (1, 0, 0, 0, 2) in points[1]
    assert (0, 0, 0, 1, 0) in points[0]
    assert (1, 0, 0, 1, 0) in points[1]


def test_whole_vector_single_wave_keeps_every_tdmsplit_region_live():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.decoder import ThetaEmitter
    from tensilelite.LoopModel.skeleton import decode_theta

    params = {
        "MIWaveTile": [4, 4],
        "MatrixInstruction": [16, 16, 128, 1, 1, 4, 4, 1, 1],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "TDMSplit": [2, 1, 2, 1],
        "NumWaves": 1,
        "VectorWidthA": 4,
        "VectorWidthB": 4,
    }
    emitter = ThetaEmitter(adapter.params_to_theta(params))
    program = loopir.Program(
        tuple(emitter.params),
        tuple(emitter.axes),
        tuple(emitter.operands.values()),
        emitter.emit_copy_nest(),
        emitter.agents,
    )
    assert not validate_loopir(program)
    writes = tuple(
        effect
        for effect in loopir.effects(program)
        if effect.kind is loopir.WRITE
        and effect.level is loopir.SHARED
        and effect.tile.operand.name == "A"
    )
    assert len(writes) == 4
    assert all(
        loopir.effect_points(effect, {program.params[0]: 1})
        for effect in writes
    )
    finalized = decode_theta(adapter.params_to_theta(params)).program
    copies = {
        operation._identity
        for operation in loopir.operations(finalized)
        if isinstance(operation, loopir.Movement)
        and operation.op is loopir.TENSOR_LOAD
        and any(
            transfer.local_tile.operand.name == "A"
            for transfer in operation.transfers
        )
    }
    served = {
        dependence.complete.operation._identity
        for dependence in loopir.required_dependences(finalized)
        if dependence.kind is loopir.RAW
        and dependence.complete.tile.operand.name == "A"
        and isinstance(dependence.complete.operation, loopir.Movement)
        and dependence.complete.operation.op is loopir.TENSOR_LOAD
    }
    assert copies <= served


@pytest.mark.parametrize(
    "width,expected",
    (
        (8, {(0, 0): 0, (1, 0): 1}),
        (4, {(0, 0): 0, (1, 0): 0, (0, 1): 1, (1, 1): 1}),
    ),
)
def test_vector_width_changes_the_explicit_tdmsplit_effect(width, expected):
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.decoder import ThetaEmitter

    emitter = ThetaEmitter(adapter.params_to_theta({
        "MIWaveTile": [8, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 8, 2, 2, 1],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMN",
        "TDMSplit": [2, 1, 1, 1],
        "NumWaves": 2,
        "VectorWidthA": width,
        "VectorWidthB": 2,
    }))
    program = loopir.Program(
        tuple(emitter.params),
        tuple(emitter.axes),
        tuple(emitter.operands.values()),
        emitter.emit_copy_nest(),
        emitter.agents,
    )
    copies = tuple(
        operation for operation in loopir.operations(program)
        if isinstance(operation, loopir.Movement)
        and operation.op is loopir.TENSOR_LOAD
        and operation.transfers[0].local_tile.operand.name == "A"
    )
    expression = copies[0].effect_for(0).where.lhs
    axes = {axis.name: axis for axis in (*program.axes, *(
        axis for axis, _scope in program.agents
    ))}
    for (wave, split), region in expected.items():
        assert expression.evaluate({
            axes["wave"]: wave,
            axes["iter"]: 0,
            axes["Ki"]: 0,
            axes["Mo"]: split,
            axes["Mi"]: 0,
        }) == region


def test_cached_loopir_text_keeps_target_prefetch_and_vgpr_header():
    from types import SimpleNamespace

    import tensilelite.KernelWriter  # installs the solution-name hook
    from tensilelite.Components.LoopModel.Program import loopModelIrTextCached
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.LoopModel.quantities import build_S

    theta = adapter.params_to_theta({
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 1, 1],
        "DepthU": 128,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "LoopOrder": "KMN",
    })
    depths, _minimum = build_S(theta)
    decoded = decode_theta(theta)
    writer = SimpleNamespace(
        states=SimpleNamespace(kernelName="diagnostic"),
        _loopModelThetaCache=("diagnostic", (theta, depths)),
        _loopModelMainloopCache=("diagnostic", decoded.program),
    )
    text = loopModelIrTextCached(writer)
    assert "# LoopModel geometry" in text
    assert "operand role" in text
    assert "register_depths:" in text
    assert "vgpr read_mode" in text
    assert "derived_dependences:" in text
    assert "\nprogram shape=" in text


def test_two_chunk_global_prefetch_lowers_to_valid_gir():
    point = theta(dict(BF16_NT_KMN_PLR0))
    _decoded, actual = _lower_theta(point)
    assert actual.blocks


def test_nested_local_and_global_prefetch_lower_to_valid_gir():
    point = theta(dict(BF16_NT_KMN))
    _decoded, actual = _lower_theta(point)
    assert actual.blocks


@pytest.mark.parametrize("split,waves", ((False, 1), (True, 4)))
@pytest.mark.parametrize("order", ("KMN", "KNM", "MKN", "MNK", "NKM", "NMK"))
@pytest.mark.parametrize("pgr", (1, 2))
@pytest.mark.parametrize("plr", (0, 1))
def test_prefetch_split_and_loop_order_gir_matrix(
    split, waves, order, pgr, plr
):
    from tensilelite.LoopModel import adapter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "LoopOrder": order,
        "PrefetchGlobalRead": pgr,
        "PrefetchLocalRead": plr,
        "NumWaves": waves,
    }
    if split:
        params.update({
            "TDMSplit": [2, 2, 1, 1],
            "TDMSplitWaveRegions": [1, 1],
            "TDMFuse": 0,
        })
    point = adapter.params_to_theta(params)
    _decoded, actual = _lower_theta(point)
    assert actual.blocks


@pytest.mark.parametrize(
    "ring_overrides,expected_copies",
    (
        ({"VgprGroupA": 2, "VgprAllocA": 3}, 3),
        ({
            "VgprGroupB": 1,
            "VgprAllocB": 6,
            "PrefetchLocalReadA": 1,
            # One K step a trip leaves B one unit to run ahead over.
            "PrefetchLocalReadB": 1,
        }, 6),
    ),
)
def test_physical_register_ring_projection_is_materialized_in_loopir(
    ring_overrides, expected_copies
):
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.LoopModel.quantities import build_S
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "LoopOrder": "KMN",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 2,
        "NumWaves": 1,
        **ring_overrides,
    }
    point = adapter.params_to_theta(params)
    depths, _minimum = build_S(point)
    copies = quantities.ring_trip_copies(point, depths)
    assert copies == expected_copies

    decoded = decode_theta(point)
    copy_steps = tuple(
        node for node in loopir.walk(decoded.program)
        if isinstance(node, loopir.Let)
        and node.axis.name == "_steady_copy"
    )
    # The projection is the set of copy COORDINATES, not a node count: the same copy may be
    # named at several points once a region rolls or unrolls, and that is not a model fact.
    assert tuple(
        dict.fromkeys(step.value.constant_value for step in copy_steps)
    ) == tuple(range(expected_copies))
    assert "loop_copies" not in inspect.signature(lower_to_gir).parameters
    _decoded, actual = _lower_theta(point)
    assert actual.blocks


def test_ds_load_coverage_is_a_local_transfer_set():
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir

    iteration = loopir.Param("T")
    tile = loopir.Axis("tile", 4)
    operand = loopir.Operand("A", (tile,))
    read = loopir.Movement(
        loopir.DS_LOAD,
        (
            _transfer(
                operand[tile - tile % 2],
                loopir.SHARED,
                loopir.REGISTER,
            ),
            _transfer(
                operand[tile - tile % 2 + 1],
                loopir.SHARED,
                loopir.REGISTER,
            ),
        ),
        loopir.CompletionClass("read", loopir.WAVE),
    )
    program = loopir.Program(
        (iteration,),
        (tile,),
        (operand,),
        (
            loopir.Region(loopir.STEADY),
            loopir.Loop(
                tile,
                0,
                tile.extent,
                (loopir.Cond(tile % 2 == 0, (read,), ()),),
            ),
        ),
    )
    writes = tuple(
        effect for effect in loopir.effects(program)
        if effect.operation is read
        and effect.kind is loopir.WRITE
    )
    assert len(writes) == 2
    assert all(not loopir.effect_domain(write).local_axes for write in writes)
    assert {
        point.tile
        for write in writes
        for point in loopir.effect_points(write)
    } == {(0,), (1,), (2,), (3,)}
    lowered = lower_to_gir(program)
    assert lowered.meta.get("read_fold", {}) == {}
    assert lowered.meta.get("coverage_axes", {}) == {}


def test_mx_read_order_is_explicit_in_loopir_and_lowers_to_valid_gir():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "LoopOrder": "MKN",
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMFuse": 0,
    }
    theta = adapter.params_to_theta(params)
    decoded = decode_theta(theta)
    compute = next(
        operation for operation in loopir.operations(decoded.program)
        if isinstance(operation, loopir.Compute)
    )
    assert tuple(
        tile.operand.name for tile in compute.reads
    ) == ("A", "B", "MXSA", "MXSB")

    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


def test_mixed_tdmsplit_fused_copy_covers_the_peer_axis_logically():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "LoopOrder": "MKN",
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMSplit": (1, 2, 2, 1),
        "TDMSplitWaveRegions": (1, 1),
        "TDMFuse": 0,
    }
    theta = adapter.params_to_theta(params)
    decoded = decode_theta(theta)
    fused = next(
        operation for operation in loopir.operations(decoded.program)
        if isinstance(operation, loopir.Movement)
        and operation.op is loopir.TENSOR_LOAD
        and tuple(dict.fromkeys(
            transfer.local_tile.operand.name
            for transfer in operation.transfers
        )) == ("A", "B")
    )
    b_transfers = tuple(
        transfer for transfer in fused.transfers
        if transfer.local_tile.operand.name == "B"
    )
    transfer_b = b_transfers[0]
    k_split = next(
        index for index, axis in enumerate(transfer_b.local_tile.operand.axes)
        if axis.name == "Ko"
    )
    assert {
        transfer.local_tile.indices[k_split].constant_value
        for transfer in b_transfers
    } == {0, 1}
    assert all("bulk" not in axis.name for axis in decoded.program.axes)

    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


@pytest.mark.parametrize(
    "order,prefetch,split",
    (
        ("MKN", 1, None),
        ("KMN", 2, None),
        ("KMNMKN", 1, (2, 1, 1, 2)),
    ),
)
def test_target_coverage_inplace_read_order_lowers_to_valid_gir(
    order, prefetch, split
):
    from tensilelite.LoopModel import adapter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": prefetch,
        "LoopOrder": order,
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMFuse": 0,
        "ReadVectorElems": {"MXSA": 8, "MXSB": 8},
        "ReadInstances": {"MXSA": 2, "MXSB": 2},
        "ReadAgentGroup": {"MXSA": 0, "MXSB": 0},
    }
    if split is not None:
        params.update({
            "TDMSplit": split,
            "TDMSplitWaveRegions": (1, 1),
        })
    theta = adapter.params_to_theta(params)
    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


def test_fused_mixed_coverage_drain_order_lowers_to_valid_gir():
    from tensilelite.LoopModel import adapter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "LoopOrder": "MNKMNK",
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMFuse": 2,
        "TDMSplit": (2, 2, 1, 1),
        "TDMSplitWaveRegions": (2, 2),
        "ReadVectorElems": {"MXSA": 4, "MXSB": 4},
        "ReadInstances": {"MXSA": 2, "MXSB": 2},
        "ReadAgentGroup": {"MXSA": 2, "MXSB": 2},
    }
    theta = adapter.params_to_theta(params)
    _decoded, actual = _lower_theta(theta)
    assert actual.blocks


def test_multi_axis_tensorload_regions_are_explicit_effect_partitions():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.decoder import ThetaEmitter

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMNMKN",
        "NumWaves": 4,
        "TDMSplit": (2, 2, 2, 2),
        "TDMSplitWaveRegions": (1, 1),
    }
    emitter = ThetaEmitter(adapter.params_to_theta(params))
    body = emitter.emit_copy_nest()
    program = loopir.Program(
        tuple(emitter.params),
        tuple(emitter.axes),
        tuple(emitter.operands.values()),
        body,
        emitter.agents,
    )
    copies = tuple(
        operation for operation in loopir.operations(program)
        if isinstance(operation, loopir.Movement)
        and operation.op is loopir.TENSOR_LOAD
    )
    assert len(copies) == 4
    assert not any(
        isinstance(node, loopir.Switch)
        for node in loopir.walk(program)
    )
    for region, copy in enumerate(copies):
        assert {
            copy.effect_for(index).where.rhs.constant_value
            for index in range(len(copy.transfers))
        } == {region}


def test_split_axis_without_retiming_lowers_as_an_expression():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.Lowering.loopir_to_gir import lower_to_gir

    decoded = decode_theta(adapter.params_to_theta({
        "MIWaveTile": [4, 4],
        "MatrixInstruction": [16, 16, 128, 1, 1, 4, 4, 2, 2],
        "DepthU": 256,
        "ElemBytes": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 0,
        "LoopOrder": "KMNMKN",
        "NumWaves": 4,
        "TDMSplit": (2, 2, 2, 2),
        "TDMSplitWaveRegions": (1, 1),
    }))
    assert not validate_loopir(decoded.program, decoded.profile)
    assert lower_to_gir(decoded.program, decoded.profile).blocks


def test_backward_same_iteration_relation_is_kept_conservatively():
    iteration = loopir.Axis("iteration", 2)
    operand = loopir.Operand("A", (iteration,))
    copy = loopir.Movement(
        loopir.TENSOR_LOAD,
        (_transfer(
            operand[iteration],
            loopir.GLOBAL,
            loopir.SHARED,
        ),),
        loopir.CompletionClass("copy", loopir.WAVE),
    )
    read = loopir.Movement(
        loopir.DS_LOAD,
        (_transfer(
            operand[iteration],
            loopir.SHARED,
            loopir.REGISTER,
        ),),
        loopir.CompletionClass("read", loopir.WAVE),
    )
    program = loopir.Program(
        (),
        (iteration,),
        (operand,),
        (loopir.Loop(
            iteration,
            0,
            iteration.extent,
            (read, copy),
        ),),
    )
    relation = next(
        dependence for dependence in loopir.dependences(program)
        if dependence.kind is loopir.RAW
        and dependence.complete.operation is copy
        and dependence.issue.operation is read
    )
    assert relation.domain.conservative


def test_no_load_loop_is_an_explicit_program_transform():
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.LoopModel.quantities import build_S

    params = {
        "MIWaveTile": [2, 2],
        "MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 2, 2],
        "DepthU": 128,
        "ElemBytes": 1,
        "LoopOrder": "KMN",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 2,
        "VgprGroupA": 2,
        "VgprAllocA": 3,
        "SuppressNoLoadLoop": True,
    }
    point = adapter.params_to_theta(params)
    depths, _minimum = build_S(point)
    decoded = decode_theta(point)
    assert loopir.DRAIN not in {
        region.tag for region in loopir.regions(decoded.program)
    }
    _decoded, actual = _lower_theta(point)
    assert actual.blocks


# --- AB_first (TDMFuse=4): region 0 fused, every later region one member at a time -------------

_AB_FIRST = {"NumWaves": 4, "TDMInst": 3, "MIWaveTile": [2, 2],
             "TDMSplit": [2, 2, 1, 1], "TDMSplitA": 1, "TDMSplitB": 1}


def _abFirstCopySteps(fuse, loopOrder):
    """The movement steps of the A/B unit as `[(region, members)]`."""
    from tensilelite.LoopModel.decoder import ThetaEmitter
    th = theta({**BF16_NT_KMN_PLR0, **_AB_FIRST, "TDMFuse": fuse, "LoopOrder": loopOrder})
    key, members, regions = th.movement_units()[0]
    return [(region, [m.name for m in moving])
            for region, moving in ThetaEmitter(th).copy_steps(key, members, regions)]


def test_ab_first_walk():
    """Both tensors split in two: one cooperative load, then each region 1 on its own."""
    assert _abFirstCopySteps(4, "KMN") == [(0, ["A", "B"]), (1, ["A"]), (1, ["B"])]


def test_ab_first_issues_the_earlier_read_operand_first():
    """Which solo load leads is the loop order's answer, not the table's member order."""
    assert _abFirstCopySteps(4, "KNM") == [(0, ["A", "B"]), (1, ["B"]), (1, ["A"])]


def test_the_default_row_fuses_every_region():
    """The same split under TDMFuse=0 keeps both members on both loads."""
    assert _abFirstCopySteps(0, "KMN") == [(0, ["A", "B"]), (1, ["A", "B"])]


# ------------------------------------------------------------------------------------------------
# Registers: ValuAlloc / VgprGroup and the footprint the writer emits
# ------------------------------------------------------------------------------------------------


pytestmark = pytest.mark.unit


_LEAVES = Path(__file__).resolve().parents[2] / "Lowering" / "leaves.py"


_KERNEL_WRITER_ASSEMBLY = Path(__file__).resolve().parents[2] / "KernelWriterAssembly.py"


_LOOPMODEL_REGISTERS = (Path(__file__).resolve().parents[2]
                        / "Components" / "LoopModel" / "Registers.py")


_LOOPMODEL_QUANTITIES = (
    Path(__file__).resolve().parents[2] / "LoopModel" / "quantities.py"
)

_LOOPMODEL_GEOMETRY = (
    Path(__file__).resolve().parents[2] / "LoopModel" / "geometry.py"
)


def test_quantities_does_not_import_schedule_or_traversal():
    tree = ast.parse(
        _LOOPMODEL_QUANTITIES.read_text(encoding="utf-8"),
        filename=str(_LOOPMODEL_QUANTITIES),
    )
    forbidden = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [
                alias.name for alias in node.names
            ]
        else:
            continue
        forbidden.extend(
            name
            for name in names
            if name.split(".")[-1] in {"schedule", "traversal"}
        )
    assert forbidden == []


def test_legacy_schedule_and_traversal_facades_are_gone():
    import importlib.util

    for name in ("schedule", "traversal"):
        assert importlib.util.find_spec(f"tensilelite.LoopModel.{name}") is None


def test_geometry_contains_no_quantity_or_timeline_policy():
    tree = ast.parse(
        _LOOPMODEL_GEOMETRY.read_text(encoding="utf-8"),
        filename=str(_LOOPMODEL_GEOMETRY),
    )
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
    }
    moved = {
        "chunks_crossed",
        "concurrent_regions",
        "derived_group_reuse_floor",
        "group_live_peak",
        "group_reuse_floor",
        "lds_buffers",
        "prefetch_capacity",
        "prefetch_distance_for",
        "register_reuse_verdict",
        "reload_anchor",
        "reload_positions",
        "requested_read_ahead",
        "resident_free_tiles",
        "ring_positions",
        "ring_trip_copies",
        "ring_turns",
    }
    assert moved.isdisjoint(functions)
    assert not any(
        isinstance(node, (ast.Import, ast.ImportFrom))
        and any(
            alias.name.rsplit(".", 1)[-1] in {
                "quantities", "schedule", "traversal",
            }
            for alias in node.names
        )
        for node in ast.walk(tree)
    )


def _function(path, name, namespace=None):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    method = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    function = ast.FunctionDef(
        name=method.name,
        args=method.args,
        body=method.body,
        decorator_list=[],
        returns=method.returns,
        type_comment=method.type_comment,
    )
    module = ast.Module(body=[function], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = dict(namespace or {})
    exec(compile(module, str(path), "exec"), namespace)
    return namespace[method.name]


def _counts_method():
    return _function(_LOOPMODEL_REGISTERS, "valuRegisterCounts")


def _alloc_kernel(use_loop_model=True, mx=True):
    return {
        "UseLoopModel": use_loop_model,
        "ProblemType": {
            "MXBlockA": 32 if mx else 0,
            "MXBlockB": 32 if mx else 0,
        },
    }


def test_ulm1_reports_value_ring_sizes_for_the_writer():
    counts = _counts_method()(
        _alloc_kernel(),
        {"A": 32, "B": 48, "MXSA": 8, "MXSB": 16},
    )

    assert counts == {"A": 32, "B": 48, "MXSA": 8, "MXSB": 16}


def test_ulm0_has_no_loopmodel_value_ring_sizes():
    assert _counts_method()(
        _alloc_kernel(use_loop_model=False, mx=False),
        {"A": 32, "B": 48},
    ) is None


def test_ulm1_requires_a_count_for_every_present_operand():
    with pytest.raises(RuntimeError, match="B"):
        _counts_method()(_alloc_kernel(mx=False), {"A": 32})


def _buffer_counts(**counts):
    # `numVgprBufferFor` is a free function over a states record, so the stub is plain data.
    return SimpleNamespace(states=SimpleNamespace(**counts))


def test_ulm1_set_table_uses_each_operands_rotation_width():
    # vgprAllocationImplClassic stores one depth per operand.  The .set table
    # reads those fields; it does not take the max across operands.
    writer = _buffer_counts(numVgprBuffer=7, numVgprBufferA=2, numVgprBufferB=3,
                            numVgprBufferMXSA=0, numVgprBufferMXSB=0)
    from tensilelite.KernelWriter import numVgprBufferFor
    count = _function(
        _KERNEL_WRITER_ASSEMBLY,
        "valuBufferCount",
        {"self": writer, "kernel": {"UseLoopModel": True}, "numBi": 7,
         "numVgprBufferFor": numVgprBufferFor},
    )

    assert count("A") == 2
    assert count("B") == 3

    legacy = _buffer_counts(numVgprBuffer=7, numVgprBufferA=0, numVgprBufferB=0,
                            numVgprBufferMXSA=0, numVgprBufferMXSB=0)
    legacy_count = _function(
        _KERNEL_WRITER_ASSEMBLY,
        "valuBufferCount",
        {"self": legacy, "kernel": {"UseLoopModel": False}, "numBi": 7,
         "numVgprBufferFor": numVgprBufferFor},
    )
    assert legacy_count("A") == 7


def _valu_alloc(kernel, tc, bpe):
    from tensilelite.Components.LoopModel import Order, Registers
    from tensilelite.Components.LoopModel.Registers import operandValuPuVaVg

    kernel = dict(kernel)
    kernel.setdefault("UseLoopModel", True)
    if "LoopOrder" not in kernel:
        kernel.setdefault("WmmaOuterOrder", 0)
    kernel.setdefault("PrefetchLocalRead", 0)
    kernel.setdefault("ClusterLocalRead", 0)
    kernel.setdefault(
        "LoopIters",
        int(kernel["DepthU"]) // int(kernel["MatrixInstK"]),
    )
    kernel.setdefault(
        "MIWaveTile",
        [kernel["MIWaveTileA"], kernel["MIWaveTileB"]],
    )
    kernel.setdefault(
        "MatrixInstruction",
        [
            16,
            16,
            kernel["MatrixInstK"],
            1,
            1,
            kernel["MIWaveTileA"],
            kernel["MIWaveTileB"],
            1,
            1,
        ],
    )
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)
    from tensilelite.LoopModel import adapter
    theta = adapter.params_to_theta(
        adapter.kernel_to_params(kernel),
        validate_register_depths=False,
    )
    from tensilelite.LoopModel.quantities import BufferDepths
    depths = BufferDepths(theta)
    writer = SimpleNamespace(states=SimpleNamespace(
        bpr=4, packDTVA=False, convDTVA=False, packDTVB=False, convDTVB=False))
    writer._loopModelThetaCache = (id(kernel), (theta, depths))
    return operandValuPuVaVg(writer, kernel, tc, bpe, bpr=4, pack_a=False, pack_b=False)


def _valu_size(kernel, tc, bpe):
    """`(perBuffer, va)` -- the two terms most tests assert on."""
    alloc = _valu_alloc(kernel, tc, bpe)
    return alloc.perBuffer, alloc.va


def _nmk_kernel():
    # WIO5 = NMK, so both operands' prefetch unit is K.  DepthU 256 / MI K 128 = 2.
    return {
        "WmmaInnerOrder": 5,
        "DepthU": 256,
        "MatrixInstK": 128,
        "MIWaveTileA": 8,
        "MIWaveTileB": 8,
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "VgprGroupA": 1,
        "VgprGroupB": 1,
        "VgprAllocA": 8,
        "VgprAllocB": 2,
        "ClusterLocalReadA": 1,
        "ClusterLocalReadB": 0,
        "PrefetchLocalReadA": 2,
        "PrefetchLocalReadB": 1,
        "TDMSplitA": 0,
        "TDMSplitB": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "ProblemType": {"Sparse": 0},
    }


def test_nmk_va8_is_one_prefetch_unit_times_va():
    # One K-tile is 64 elems * 1 byte / 4 = 16 regs.  PU is 2, VG is 1, VA is 8.
    # 32 * 8 = 256.  The wave-tile block (8 * 16) times VA8 is 1024 and is not used.
    per, va = _valu_size(_nmk_kernel(), "A", 1)

    assert (per, va) == (32, 8)
    assert per * va == 2 * 8 // 1 * 16


def test_nmk_b_clr0_uses_stated_va_not_the_outer_loop():
    per, va = _valu_size(_nmk_kernel(), "B", 1)

    assert (per, va) == (32, 2)
    assert per * va == 64


def test_kmn_a_prefetch_unit_is_m_and_clr0_va_is_plr_plus_one():
    kernel = _nmk_kernel()
    kernel.update(WmmaInnerOrder=1, VgprAllocA=-1, ClusterLocalReadA=0, PrefetchLocalReadA=1)

    per, va = _valu_size(kernel, "A", 1)

    assert (per, va) == (128, 2)
    assert per * va == 8 * 2 // 1 * 16


def test_clr1_without_stated_va_uses_calculated_rotation_depth():
    kernel = _nmk_kernel()
    kernel["VgprAllocA"] = -1

    per, va = _valu_size(kernel, "A", 1)

    assert va == 8
    assert per * va == 256


def test_nmk_clr_split_keeps_k_sized_unit_instead_of_the_whole_rotation_set():
    """MT128x128 MIWT8x2 has A PU=K=2; M is counted by VA, not inside every slot."""
    kernel = _nmk_kernel()
    kernel.update(
        MIWaveTileB=2,
        MIWaveTile=[8, 2],
        MatrixInstruction=[16, 16, 128, 1, 1, 8, 2, 1, 4],
        TDMSplitA=1,
        TDMSplitB=1,
        VgprAllocA=-1,
        VgprAllocB=-1,
        VgprGroupA=-1,
        VgprGroupB=-1,
        ClusterLocalReadA=1,
        ClusterLocalReadB=1,
    )

    per, va = _valu_size(kernel, "A", 1)

    assert (per, va) == (32, 8)
    assert per * va == 256


def test_mkn_tdmsplit_mt_halves_b_prefetch_unit_and_keeps_vg1():
    # MKN: B's prefetch unit is N.  TDMSplit MT already halves it, so HalfPLR's
    # shape is VG1 VA3 PLR2 rather than VG2.
    kernel = _nmk_kernel()
    kernel.update(WmmaInnerOrder=4, TDMSplitB=1, VgprGroupB=1, VgprAllocB=3,
                  ClusterLocalReadB=0, PrefetchLocalReadB=2)

    per, va = _valu_size(kernel, "B", 1)

    assert (per, va) == (64, 3)
    assert per * va == (8 // 2) * 3 // 1 * 16


def test_lowering_folds_the_layout_address_into_the_allocation():
    # The GIR layout address is a rotation block per ring slot.  When the ring
    # repeats the resident set over several prefetch generations it walks past
    # PU * VA / VG, and the generation it repeats is the buffer it reuses.
    fold = _function(_LEAVES, "allocated_valu_offset")

    # NMK VA8: slot stride 128, 8 slots.  The allocation is 8 * 32 = 256, so
    # slot 2 unit 0 is the next generation of buffer 0.
    assert fold(256, 7 * 128 + 7 * 16) == 240
    assert fold(256, 2 * 128 + 0 * 16) == 0
    # NKM: slot stride 128, 2 slots, allocation 4 * 64.  Nothing to fold, and
    # the two Mo halves keep their own registers.
    assert fold(256, 0 * 128 + 7 * 16) == 112
    assert fold(256, 1 * 128 + 7 * 16) == 240
    # A zero span is the non-UseLoopModel path.
    assert fold(0, 7 * 128 + 7 * 16) == 7 * 128 + 7 * 16


def test_lowering_spells_physical_valu_addresses_through_the_x_ring():
    fold = _function(_LEAVES, "allocated_valu_offset")
    symbol = _function(
        _LEAVES,
        "allocated_valu_symbol",
        {"allocated_valu_offset": fold},
    )

    assert symbol("A", 192, 64, 1, 0) == "ValuA_X0_I0"
    assert symbol("A", 192, 64, 1, 64 + 16) == "ValuA_X1_I0+16"
    assert symbol("A", 192, 64, 1, 128 + 48) == "ValuA_X2_I0+48"
    assert symbol("A", 256, 32, 1, 2 * 128) == "ValuA_X0_I0"


def test_halfplr_shape_is_vg2_va3():
    kernel = _nmk_kernel()
    kernel.update(WmmaInnerOrder=1, VgprGroupA=2, VgprAllocA=3, ClusterLocalReadA=0,
                  PrefetchLocalReadA=2)

    per, va = _valu_size(kernel, "A", 1)

    assert (per, va) == (64, 3)
    assert per * va == 8 * 3 // 2 * 16


def test_degenerate_free_axis_keeps_its_own_unit_for_model_and_allocation():
    # WIO6/WOO2 is NKMNKM, so M is innermost and A's buffer holds one Mi tile however
    # degenerate it is; the K generations go to the ring, for the same total.
    kernel = {
        "WmmaInnerOrder": 6,
        "WmmaOuterOrder": 2,
        "DepthU": 256,
        "MatrixInstK": 128,
        "MIWaveTileA": 1,
        "MIWaveTileB": 4,
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "MIInputPerThreadMXSA": 4,
        "MIInputPerThreadMXSB": 4,
        "PrefetchLocalRead": 1,
        "ClusterLocalRead": 1,
        "TDMSplitA": 0,
        "TDMSplitB": 1,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "ProblemType": {"Sparse": 0, "MXBlockA": 32, "MXBlockB": 32},
    }

    assert (_valu_alloc(kernel, "A", 1).perBuffer, _valu_alloc(kernel, "A", 1).va) == (16, 2)
    assert _valu_alloc(kernel, "A", 1).total == 32
    assert _valu_alloc(kernel, "MXSA", None).total == 2


def test_split_mxs_allocation_uses_its_model_footprint():
    kernel = {
        "LoopOrder": "KMKNMN",
        "DepthU": 256,
        "MatrixInstK": 128,
        "MIWaveTileA": 2,
        "MIWaveTileB": 2,
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "MIInputPerThreadMXSA": 4,
        "MIInputPerThreadMXSB": 4,
        "PrefetchLocalRead": 1,
        "ClusterLocalRead": 0,
        "TDMSplitA": 1,
        "TDMSplitB": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "ProblemType": {"Sparse": 0, "MXBlockA": 32, "MXBlockB": 32},
    }

    # Mo advances the ring offset; it does not duplicate the physical PU.
    assert _valu_alloc(kernel, "MXSA", None).total == 4


def test_mab3_distributed_mxsb_uses_covered_unit_and_reduction_ring():
    kernel = {
        "UseLoopModel": True,
        "WmmaInnerOrder": 6,
        "WmmaOuterOrder": 2,
        "DepthU": 256,
        "MatrixInstK": 128,
        "MatrixInstM": 16,
        "MatrixInstN": 16,
        "MatrixInstruction": [16, 16, 128, 1, 1, 1, 4, 1, 4],
        "MIWaveTile": [1, 4],
        "MIWaveTileA": 1,
        "MIWaveTileB": 4,
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "MIInputPerThreadMXSA": 4,
        "MIInputPerThreadMXSB": 4,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "PrefetchLocalReadA": 1,
        "PrefetchLocalReadB": 1,
        "ClusterLocalRead": 1,
        "ClusterLocalReadA": 1,
        "ClusterLocalReadB": 1,
        "VgprGroupA": 1,
        "VgprGroupB": 1,
        "VgprAllocA": 1,
        "VgprAllocB": 4,
        "TDMSplitA": 0,
        "TDMSplitB": 1,
        "TDMFuse": 2,
        "VectorWidthA": 1,
        "VectorWidthB": 1,
        "VectorWidthMXSA": 1,
        "VectorWidthMXSB": 1,
        "LocalReadVectorWidthMXS": 16,
        "ISA": (12, 5, 0),
        "asmCaps": {"HasWMMA_V3": True},
        "MXScaleFormat": "InMemorySwizzle",
        "WavefrontSize": 32,
        "NumWaves": 4,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "ProblemType": {"Sparse": 0, "MXBlockA": 32, "MXBlockB": 32},
    }

    # TileSpan folds the half-wave partner into the SAME register, so one ring slot is
    # MIWaveTileB/VectorWidthMXSB/2 = 2 registers over 2 slots -- not 2 doubled by the agent.
    alloc = _valu_alloc(kernel, "MXSB", None)
    assert (alloc.perBuffer, alloc.va, alloc.total) == (2, 2, 4)


def _f8_split_register_kernel(va_b=3):
    return {
        "UseLoopModel": True,
        "MatrixInstruction": [16, 16, 128, 1, 1, 8, 8, 2, 2],
        "MatrixInstK": 128,
        "DepthU": 256,
        "LoopIters": 2,
        "MIWaveTile": [8, 8],
        "MIWaveTileA": 8,
        "MIWaveTileB": 8,
        "MIInputPerThreadA": 64,
        "MIInputPerThreadB": 64,
        "WmmaInnerOrder": 2,
        "WmmaOuterOrder": 1,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 2,
        "ClusterLocalRead": 0,
        "ClusterLocalReadA": 0,
        "ClusterLocalReadB": 1,
        "VgprGroupA": 1,
        "VgprGroupB": 1,
        "VgprAllocA": 4,
        "VgprAllocB": va_b,
        "TDMSplitA": 1,
        "TDMSplitB": 1,
        "NumWaves": 4,
        "ElemBytes": 1,
        "ProblemType": {"Sparse": 0},
    }


def _f8_split_nkm_register_kernel():
    """The VA3/VA3 NKM shape whose split regions must not alias live inputs."""
    kernel = _f8_split_register_kernel()
    kernel.update(
        MatrixInstruction=[16, 16, 128, 1, 1, 8, 10, 2, 2],
        MIWaveTile=[8, 10],
        MIWaveTileB=10,
        WmmaInnerOrder=6,
        WmmaOuterOrder=2,
        PrefetchLocalRead=3,
        PrefetchLocalReadA=2,
        PrefetchLocalReadB=3,
        ClusterLocalReadA=0,
        ClusterLocalReadB=0,
        VgprAllocA=3,
        VgprAllocB=3,
    )
    return kernel


def test_calculated_f8_split_ring_matches_allocation():
    from tensilelite.Components.LoopModel import Order, Registers
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel.quantities import BufferDepths

    kernel = _f8_split_register_kernel()
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)
    theta = adapter.params_to_theta(kernel)
    depths = BufferDepths(theta)

    assert kernel["VgprAllocA"] == depths.register_buffers("A", "g0") == 4
    assert kernel["VgprAllocB"] == depths.register_buffers("B", "g0") == 3


def test_split_regions_are_flattened_offsets_with_loop_split_refills():
    from tensilelite.Components.LoopModel import Order, Registers
    from tensilelite.LoopModel import adapter
    from tensilelite.LoopModel import geometry
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.LoopModel.quantities import BufferDepths, QuantityTable
    from tensilelite.Lowering import lower_to_gir
    from tensilelite.Lowering.gir.emit_plan import plan_block
    from tensilelite.Lowering.gir.passes import pipeline, run_pipeline
    from tensilelite.Lowering.gir.verify_dataflow import check_plan

    kernel = _f8_split_nkm_register_kernel()
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)
    theta = adapter.params_to_theta(kernel)
    depths = BufferDepths(theta)
    table = QuantityTable(theta, depths)

    expected = {
        "A": (2, 4),
        "B": (3, 10),
    }
    for name, (plr, period) in expected.items():
        operand = theta.op(name)
        assert not hasattr(operand.fragment, "va_includes_regions")
        assert not hasattr(operand.fragment, "va_time_shares_regions")
        assert quantities.requested_read_ahead(theta, operand, depths) == plr
        assert table.selected_lead(operand) == plr
        assert table.realized_lead(operand, plr) == plr
        assert quantities.ring_positions(theta, operand) == period

    a_slot = geometry.ring_slot(theta, theta.op("A"), "g0", 3)
    assert a_slot.evaluate({"Mo": 1, "Ki": 0, "Mi": 0}) == 2
    assert a_slot.evaluate({"Mo": 1, "Ki": 1, "Mi": 0}) == 0
    assert table.refusals() == ()

    decoded = decode_theta(theta)
    split_axes = {
        axis.name
        for bindings in decoded.profile.read_issue_bindings.values()
        for axis, _value in bindings
    }
    assert split_axes == set()
    program = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(program, passes=pipeline())
    assert check_plan(program) == []
    reads = [action for action in plan_block(program, "steady") if action.kind == "read"]
    keys = [(action.at["tc"], action.at["tile_flat"], action.at["k_flat"],
             tuple(action.at.get("issue") or ()))
            for action in reads]
    assert len(keys) == len(set(keys))


def test_register_owner_calculates_all_eight_operand_parameters():
    from tensilelite.Components.LoopModel import Order, Registers

    kernel = _f8_split_register_kernel()
    kernel.update({
        "PrefetchLocalReadA": -1,
        "PrefetchLocalReadB": -1,
        "ClusterLocalReadA": -1,
        "ClusterLocalReadB": -1,
        "VgprGroupA": -1,
        "VgprGroupB": -1,
        "VgprAllocA": -1,
        "VgprAllocB": -1,
    })
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)

    assert all(
        int(kernel[base + side]) >= 0
        for base in (
            "PrefetchLocalRead",
            "ClusterLocalRead",
            "VgprGroup",
            "VgprAlloc",
        )
        for side in ("A", "B")
    )


def test_adapter_rejects_calculated_ring_smaller_than_required_depth():
    from tensilelite.Components.LoopModel import Order, Registers
    from tensilelite.LoopModel import adapter

    kernel = _f8_split_register_kernel(va_b=1)
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)
    with pytest.raises(RuntimeError, match="VgprAllocB=1 cannot hold"):
        adapter.params_to_theta(kernel)


def test_wio1_clr1_va1_holds_its_complete_two_tile_prefetch_unit():
    from tensilelite.Components.LoopModel import Order, Registers
    from tensilelite.LoopModel import adapter

    kernel = _f8_split_register_kernel()
    kernel.update(
        MatrixInstruction=[16, 16, 128, 1, 1, 2, 2, 2, 2],
        MIWaveTile=[2, 2],
        MIWaveTileA=2,
        MIWaveTileB=2,
        DepthU=128,
        LoopIters=1,
        WmmaInnerOrder=1,
        WmmaOuterOrder=0,
        PrefetchLocalRead=2,
        ClusterLocalRead=1,
        ClusterLocalReadA=-1,
        ClusterLocalReadB=-1,
        VgprGroupA=-1,
        VgprGroupB=-1,
        VgprAllocA=-1,
        VgprAllocB=-1,
        TDMSplitA=0,
        TDMSplitB=0,
    )
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelOrder(kernel, Order.calculate(kernel))
    assign_calculated_registers(kernel)

    assert kernel["VgprAllocA"] == 1
    adapter.params_to_theta(kernel)


def test_loop_shape_registry_allows_a_more_specific_plugin():
    from tensilelite.LoopModel.skeleton import LoopShape

    class CustomShape(LoopShape):
        @classmethod
        def matches(cls, _context):
            return True

        def construct(self, program, _phases):
            return program

    token = LoopShape.register(CustomShape, priority=10_000)
    try:
        selected = LoopShape.find(SimpleNamespace(
            bundle=SimpleNamespace(),
        ))
        assert isinstance(selected, CustomShape)
    finally:
        LoopShape.unregister(token)


def test_standard_shape_builds_one_merged_pipeline_structure():
    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    markers = tuple(loopir.regions(decoded.program))
    assert sum(marker.tag is loopir.PROLOGUE for marker in markers) == 1
    assert sum(marker.tag is loopir.STEADY for marker in markers) == 1
    root = decoded.program.body
    if len(root) == 1 and isinstance(root[0], loopir.Cond):
        root = root[0].then_body
        assert tuple(
            node.tag for node in root if isinstance(node, loopir.Region)
        ) == (loopir.PROLOGUE, loopir.STEADY, loopir.DRAIN)
    prologue_end = next(
        index for index, node in enumerate(root)
        if isinstance(node, loopir.Region)
        and node.tag is loopir.STEADY
    )
    prologue_start = next(
        index for index, node in enumerate(root)
        if isinstance(node, loopir.Region)
        and node.tag is loopir.PROLOGUE
    )
    prologue = root[prologue_start + 1:prologue_end]
    prologue_ops = tuple(loopir.operations(
        loopir.Program(
            decoded.program.params,
            decoded.program.axes,
            decoded.program.operands,
            prologue,
            decoded.program.agents,
        )
    ))
    assert any(
        isinstance(operation, loopir.Movement)
        and operation.op is loopir.TENSOR_LOAD
        for operation in prologue_ops
    )
    assert any(
        isinstance(operation, loopir.Movement)
        and operation.op is loopir.DS_LOAD
        for operation in prologue_ops
    )


def test_standard_shape_does_not_call_the_legacy_pipeline_transform(monkeypatch):
    from tensilelite.LoopModel.loopir import functional

    def forbidden(*_args, **_kwargs):
        raise AssertionError("StandardPipelineShape called legacy pipeline()")

    monkeypatch.setattr(functional, "pipeline", forbidden)
    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    assert tuple(loopir.regions(decoded.program))


@pytest.mark.parametrize(
    "buffers,period,copies,stride",
    ((2, 1, 2, 1), (3, 4, 3, 2), (4, 1, 4, 3), (5, 1, 5, 4), (5, 2, 5, 3)),
)
def test_copy_shape_residue_is_generic(buffers, period, copies, stride):
    from math import gcd
    from tensilelite.LoopModel.skeleton import residue_stride

    assert buffers // gcd(buffers, period) == copies
    assert residue_stride(buffers, period) == stride


@pytest.mark.parametrize(
    "buffers,periods", ((9, (8, 2)), (8, (3, 5)), (5, (1, 2, 3, 4)))
)
def test_rings_of_one_depth_name_interchangeable_residues(buffers, periods):
    """One ring depth, several rates: each stride relabels the one cycle, none reshapes it."""
    from math import gcd
    from tensilelite.LoopModel.skeleton import residue_stride

    copies = {buffers // gcd(buffers, period) for period in periods}
    assert copies == {buffers}, "the rates must all close after the same number of copies"
    for period in periods:
        stride = residue_stride(buffers, period)
        assert gcd(stride, buffers) == 1
        assert {stride * copy % buffers for copy in range(buffers)} == set(range(buffers))


@pytest.mark.parametrize("copies", (2, 3, 4, 5))
def test_copy_steady_materializes_requested_copy_count(copies):
    from tensilelite.LoopModel.skeleton import PhaseBuilder

    trips = loopir.Param("T")
    iteration = loopir.Axis("iter", trips)
    program = loopir.Program(
        (trips,),
        (iteration,),
        (),
        (
            loopir.Region(loopir.STEADY),
            loopir.Loop(iteration, 0, trips, ()),
        ),
    )
    phases = PhaseBuilder(SimpleNamespace(read_operands=()))
    copied = phases.copy_steady(program, copies)
    lets = tuple(
        node for node in loopir.walk(copied)
        if isinstance(node, loopir.Let)
        and node.axis.name == "_steady_copy"
    )
    assert len(lets) == copies
    assert {node.value.constant_value for node in lets} == set(range(copies))


def test_five_copy_shape_materializes_a_resolvable_residue_switch():
    point = theta({
        "MatrixInstruction": [16, 16, 128, 1, 1, 4, 4, 2, 2],
        "MIWaveTile": [4, 4],
        "MIWaveTileA": 4,
        "MIWaveTileB": 4,
        "DepthU": 256,
        "ElemBytes": 1,
        "ProblemType": {"DataType": "F8", "MXBlockA": 32, "MXBlockB": 32},
        "MXBlockA": 32,
        "MXBlockB": 32,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "PrefetchLocalReadA": 2,
        "PrefetchLocalReadB": 1,
        "NumWaves": 4,
        "TDMInst": 3,
        "TDMSplitA": 2,
        "TDMSplitB": 2,
        "TDMFuse": 4,
        "VgprAllocA": 10,
        "VgprAllocB": 10,
        "WmmaInnerOrder": 6,
        "WmmaOuterOrder": 3,
        "WmmaFactorM": 4,
        "WmmaFactorN": 2,
        "WmmaFactorK": 2,
        "NumLdsBlk": 2,
    })
    decoded = decode_theta(point)
    copy_axis = next(
        axis for axis in decoded.program.axes
        if axis.name == "_steady_copy"
    )
    assert copy_axis.extent.constant_value == 5
    switches = tuple(
        node for node in loopir.walk(decoded.program)
        if isinstance(node, loopir.Switch)
    )
    assert switches
    assert {len(node.cases) for node in switches} == {5}
    # Ki has extent 1 and no loop, so the selector must not name it. Ko and
    # the steady-copy Let are the bindings lowering can evaluate.
    assert {axis.name for axis in switches[0].expression.free_axes()} == {
        "_steady_copy",
        "Ko",
    }
    assert lower_to_gir(decoded.program, decoded.profile).blocks


def tile_loop_theta(overrides=None, *, pap=True):
    """BF16 theta with a second runtime loop (a tile loop) around the K loop."""

    from dataclasses import replace

    point = theta({**BF16_NT_KMN, **(overrides or {})})
    tile = replace(point.ord[0], name="tile")
    return replace(
        point,
        ord=(tile, *point.ord),
        prefetch_across_persistent=bool(pap),
    )


def test_plain_persistent_loop_adds_persist_axis_and_keeps_outer_loop_unpipelined():
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.loopir import dependences, required_dependences

    plain = _RAW_PARAMS_TO_THETA(calculate_registers({
        **mi_inputs(BF16_NT_KMN),
        "Persistent": True,
    }))
    assert [axis.name for axis in plain.outer_axes()] == ["persist", "iter"]
    assert plain.summation_chunk_name() == "iter"
    assert plain.off_at("A", loopir.TENSOR_LOAD, "iter") == 2
    assert plain.off_at("A", loopir.TENSOR_LOAD, "persist") == 0
    assert plain.suppress_no_load_loop is False

    decoded = decode_theta(plain)
    program = decoded.program
    assert program.shape == "PersistentLoopShape"
    assert [param.name for param in program.params] == ["P", "T"]
    assert [axis.name for axis in program.axes[:2]] == ["persist", "iter"]

    by_name = {operand.name: operand for operand in program.operands}
    assert tuple(axis.name for axis in by_name["A"].axes[:2]) == ("persist", "iter")
    assert tuple(axis.name for axis in by_name["B"].axes[:2]) == ("persist", "iter")
    # Output C is indexed by persist (each tile produces its own output) and
    # reduced over iter (so iter is absent from C).
    assert by_name["C"].axes[0].name == "persist"
    assert "iter" not in {axis.name for axis in by_name["C"].axes}

    # Outer loop is a plain unpipelined Loop over persist, enclosing the
    # pipelined inner K-loop (no outer peel/drain duplication).
    (outer,) = program.body
    assert isinstance(outer, loopir.Loop)
    assert outer.axis.name == "persist"
    assert outer.lo.constant_value == 0
    assert outer.hi.render() == "P"
    (inner_guard,) = outer.body
    assert isinstance(inner_guard, loopir.Cond)
    assert inner_guard.pred.render() == "T >= 2"
    tags = [
        node.tag
        for node in inner_guard.then_body
        if isinstance(node, loopir.Region)
    ]
    assert tags == [loopir.PROLOGUE, loopir.STEADY, loopir.DRAIN]
    assert any(
        isinstance(node, loopir.Region) and node.tag is loopir.SHORT
        for node in inner_guard.else_body
    )

    assert validate_loopir(program, decoded.profile) == []
    assert validate_loopir(program) == []

    # Non-conservative symbolic dependences match the non-persistent GEMM
    # 1-for-1, all at persist distance 0 (no cross-tile logical dependences).
    base_theta = _RAW_PARAMS_TO_THETA(calculate_registers(mi_inputs(BF16_NT_KMN)))
    base = decode_theta(base_theta).program
    base_exact = [
        dep for dep in dependences(base) if not dep.domain.conservative
    ]
    plain_exact = [
        dep for dep in dependences(program) if not dep.domain.conservative
    ]
    assert len(plain_exact) == len(base_exact)
    assert len(required_dependences(program, tuple(plain_exact))) == len(
        required_dependences(base, tuple(base_exact))
    )
    for dep in plain_exact:
        persist_ic = [
            ic.distance
            for ic in dep.domain.iteration_constraints
            if ic.axis.name == "persist"
        ]
        assert persist_ic == [0]


def test_plain_persistent_loop_composes_with_suppress_no_load_loop():
    from tensilelite.LoopModel.checks import validate_loopir

    suppressed = decode_theta(theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "SuppressNoLoadLoop": True,
    }))
    assert suppressed.program.shape == "PersistentLoopShape"
    (outer,) = suppressed.program.body
    assert isinstance(outer, loopir.Loop) and outer.axis.name == "persist"
    tags = [
        node.tag for node in outer.body if isinstance(node, loopir.Region)
    ]
    assert tags == [loopir.PROLOGUE, loopir.STEADY]
    assert validate_loopir(suppressed.program, suppressed.profile) == []
    assert validate_loopir(suppressed.program) == []


def test_plain_persistent_loop_composes_with_copy_steady_and_multiwave():
    from tensilelite.LoopModel.checks import validate_loopir

    # Multi-wave + TDMSplit + copy-loop steady (VA=3 -> copies=3).
    copied = decode_theta(theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "NumWaves": 4,
        "MIWaveTile": [4, 2],
        "VgprAllocA": 3,
        "VgprAllocExplicitA": True,
    }))
    assert copied.program.shape == "PersistentLoopShape"
    (outer,) = copied.program.body
    assert isinstance(outer, loopir.Loop) and outer.axis.name == "persist"
    assert validate_loopir(copied.program, copied.profile) == []


def test_kernel_to_params_maps_persistent_execution_policy():
    from tensilelite.Components.LoopModel.Theta import kernel_to_params

    base = {
        "MatrixInstruction": [16, 16, 64, 1],
        "DepthU": 128,
        "MIWaveTile": [2, 2],
        "LoopOrder": "KMN",
        "ProblemType": {"MXBlockA": 0, "MXBlockB": 0, "Sparse": 0},
    }
    assert kernel_to_params(base)["Persistent"] is False
    assert kernel_to_params({
        **base,
        "TileProcessingStrategy": "DataParallel",
        "WorkAssignment": "StaticGrid",
    })["Persistent"] is True
    assert kernel_to_params({
        **base,
        "TileProcessingStrategy": "StreamK",
        "WorkAssignment": "StaticGrid",
    })["Persistent"] is True


def test_nested_pap_shape_is_selected_by_an_enclosing_runtime_loop():
    assert decode_theta(theta(dict(BF16_NT_KMN))).program.shape \
        == "StandardPipelineShape"
    decoded = decode_theta(tile_loop_theta())
    assert decoded.program.shape == "NestedPapShape"

    def phased(node):
        return isinstance(node, loopir.Cond) and {
            candidate.tag
            for candidate in node.then_body
            if isinstance(candidate, loopir.Region)
        } >= {loopir.PROLOGUE, loopir.STEADY, loopir.DRAIN}

    (outer,) = decoded.program.body
    assert phased(outer)
    tile = next(axis for axis in decoded.program.axes if axis.name == "tile")
    steady = next(
        node for node in outer.then_body if isinstance(node, loopir.Loop))
    drain = next(
        node for node in outer.then_body if isinstance(node, loopir.Let))
    assert steady.axis is tile and drain.axis is tile
    # Outer PROLOGUE holds tile 0's guarded chunk-0 loads.
    outer_prologue_cond = next(
        node for node in outer.then_body if isinstance(node, loopir.Cond))
    cold_loads = [
        node for node in outer_prologue_cond.then_body
        if isinstance(node, loopir.Movement) and node.op is loopir.TENSOR_LOAD
    ]
    assert len(cold_loads) == 2
    for op in cold_loads:
        tile_idx, iter_idx = op.transfers[0].local_tile.indices[:2]
        assert tile_idx.constant_value == 0
        assert iter_idx.constant_value == 0
    for trip in (steady.body, drain.body):
        tags = [
            node.tag for node in loopir.walk(trip)
            if isinstance(node, loopir.Region)
        ]
        assert {loopir.PROLOGUE, loopir.STEADY} <= set(tags)
        assert tags.count(loopir.PROLOGUE) == 1


@pytest.mark.parametrize("pgr", [1, 2])
def test_nested_pap_pipelines_first_chunk_across_tiles(pgr):
    from tensilelite.LoopModel.checks import validate_loopir

    point = _RAW_PARAMS_TO_THETA(calculate_registers({
        **mi_inputs(BF16_NT_KMN),
        "Persistent": True,
        "PrefetchAcrossPersistent": 1,
        "PrefetchGlobalRead": pgr,
    }))
    decoded = decode_theta(point)
    assert decoded.program.shape == "NestedPapShape"
    assert validate_loopir(decoded.program) == []
    assert validate_loopir(decoded.program, decoded.profile) == []

    (outer,) = decoded.program.body
    persist = next(
        axis for axis in decoded.program.axes if axis.name == "persist")
    steady = next(
        node for node in outer.then_body if isinstance(node, loopir.Loop))
    drain = next(
        node for node in outer.then_body if isinstance(node, loopir.Let))
    assert steady.axis is persist and drain.axis is persist

    def inner_region_loads(trip_body, region_tag):
        inner_cond = next(
            node for node in trip_body if isinstance(node, loopir.Cond))
        active = None
        found = []
        for node in inner_cond.then_body:
            if isinstance(node, loopir.Region):
                active = node.tag
                continue
            if active is region_tag:
                for sub in loopir.walk((node,)):
                    if isinstance(sub, loopir.Movement) and sub.op is loopir.TENSOR_LOAD:
                        found.append(sub)
        return found

    # Inner PROLOGUE has no iter=0 tensor_load (only iter=1 for PGR=2).
    for trip in (steady.body, drain.body):
        pro_loads = inner_region_loads(trip, loopir.PROLOGUE)
        expected_iters = [1, 1] if pgr == 2 else []
        assert [
            op.transfers[0].local_tile.indices[1].constant_value
            for op in pro_loads
        ] == expected_iters

    # Outer STEADY's last inner DRAIN step prefetches (persist + 1, iter = 0).
    steady_drain_loads = inner_region_loads(steady.body, loopir.DRAIN)
    assert len(steady_drain_loads) == 2
    for op in steady_drain_loads:
        tile_idx, iter_idx = op.transfers[0].local_tile.indices[:2]
        assert loopir.expr_equivalent(tile_idx, persist + 1)
        assert iter_idx.constant_value == 0

    # Outer DRAIN (last tile) issues no next-tile prefetch in DRAIN or SHORT.
    assert inner_region_loads(drain.body, loopir.DRAIN) == []
    drain_inner_cond = next(
        node for node in drain.body if isinstance(node, loopir.Cond))
    for sub in loopir.walk(drain_inner_cond.else_body):
        if isinstance(sub, loopir.Movement) and sub.op is loopir.TENSOR_LOAD:
            tile_idx = sub.transfers[0].local_tile.indices[0]
            assert loopir.expr_equivalent(tile_idx, persist)


def _rap_section_lets(body, iter_axis):
    """Unwind RAP's nested ``if T > k: at iter=k: ...`` chain into ``(k, Let)`` pairs."""
    out = []
    cur = body
    while True:
        conds = [node for node in cur if isinstance(node, loopir.Cond)]
        if not conds:
            break
        (cond,) = conds
        let = next(
            node for node in cond.then_body
            if isinstance(node, loopir.Let) and node.axis is iter_axis
        )
        out.append((cond.pred.render(), let.value.constant_value, let))
        cur = cond.then_body
    return out


@pytest.mark.parametrize("rap,resident_name,other_name", [(1, "A", "B"), (2, "B", "A")])
@pytest.mark.parametrize("pgr", [1, 2])
def test_rap_loopir_models_two_level_persistent_nest_and_static_k_sections(
    rap, resident_name, other_name, pgr
):
    from tensilelite.LoopModel.checks import validate_loopir
    from tensilelite.LoopModel.loopir import dependences

    k_tiles = 4
    point = _RAW_PARAMS_TO_THETA(calculate_registers({
        **mi_inputs(BF16_NT_KMN),
        "Persistent": True,
        "ReuseAcrossPersistent": rap,
        "RAPNumResidentKTiles": k_tiles,
        "PrefetchGlobalRead": pgr,
    }))
    assert [axis.name for axis in point.outer_axes()] == ["resident", "reuse", "iter"]
    assert point.summation_chunk_name() == "iter"
    assert point.suppress_no_load_loop is True
    assert point.tail_loop is False
    assert point.rap_resident_operands() == (resident_name,)

    decoded = decode_theta(point)
    program = decoded.program
    assert program.shape == "RapLoopShape"
    assert [param.name for param in program.params] == ["G", "U", "T"]
    assert [axis.name for axis in program.axes[:3]] == ["resident", "reuse", "iter"]

    by_name = {operand.name: operand for operand in program.operands}
    # Resident operand is indexed by (resident, iter, ...) -- invariant across reuse.
    assert tuple(axis.name for axis in by_name[resident_name].axes[:2]) == ("resident", "iter")
    assert "reuse" not in {axis.name for axis in by_name[resident_name].axes}
    # Non-resident operand and C vary across both resident and reuse.
    assert tuple(axis.name for axis in by_name[other_name].axes[:3]) == ("resident", "reuse", "iter")
    assert tuple(axis.name for axis in by_name["C"].axes[:2]) == ("resident", "reuse")
    assert "iter" not in {axis.name for axis in by_name["C"].axes}

    # Outer Loop(resident, 0, G) holds fill (at reuse=0) and reuse (for reuse in [1, U)).
    (outer,) = program.body
    assert isinstance(outer, loopir.Loop) and outer.axis.name == "resident"
    assert outer.lo.constant_value == 0 and outer.hi.render() == "G"
    fill, reuse = outer.body
    assert isinstance(fill, loopir.Let) and fill.axis.name == "reuse"
    assert fill.value.constant_value == 0
    assert isinstance(reuse, loopir.Loop) and reuse.axis.name == "reuse"
    assert reuse.lo.constant_value == 1 and reuse.hi.render() == "U"

    iter_axis = next(axis for axis in program.axes if axis.name == "iter")
    # Neither copy keeps a dynamic Loop over iter.
    assert not any(
        isinstance(node, loopir.Loop) and node.axis is iter_axis
        for node in loopir.walk(program)
    )

    for copy_name, copy_body, expected_load_ops in (
        ("fill", fill.body, {resident_name, other_name}),
        ("reuse", reuse.body, {other_name}),
    ):
        tags = [node.tag for node in copy_body if isinstance(node, loopir.Region)]
        assert tags == [loopir.PROLOGUE, loopir.STEADY], copy_name

        # Reuse copy drops all resident operand loads (tensor_load and ds_load),
        # while WMMA still reads the resident operand from registers.
        load_operands = {
            t.local_tile.operand.name
            for node in loopir.walk(copy_body)
            if isinstance(node, loopir.Movement)
            and node.op in (loopir.TENSOR_LOAD, loopir.DS_LOAD)
            for t in node.transfers
        }
        assert load_operands == expected_load_ops, copy_name
        wmma_operands = {
            tile.operand.name
            for node in loopir.walk(copy_body)
            if isinstance(node, loopir.Compute)
            for tile in node.reads
        }
        assert wmma_operands == {resident_name, other_name}, copy_name

        # R static sections with nested early-exit guards T > 0 .. T > R-1.
        steady_idx = next(
            i for i, node in enumerate(copy_body)
            if isinstance(node, loopir.Region) and node.tag is loopir.STEADY
        )
        sections = _rap_section_lets(copy_body[steady_idx + 1:], iter_axis)
        assert [(pred, k) for pred, k, _let in sections] == [
            (f"T > {k}", k) for k in range(k_tiles)
        ], copy_name

        # Dead prefetches (k + PGR >= R) are dropped statically; live ones stay.
        for _pred, k, let in sections:
            sec_loads = [
                node for node in loopir.walk(let.body)
                if isinstance(node, loopir.Movement)
                and node.op is loopir.TENSOR_LOAD
            ]
            if k + pgr >= k_tiles:
                assert sec_loads == [], (copy_name, k, pgr)
            else:
                assert {
                    t.local_tile.operand.name
                    for op in sec_loads for t in op.transfers
                } == expected_load_ops, (copy_name, k, pgr)

        # Last section suppresses cross-k-tile lookahead ds_loads (all guarded by < span).
        _last_pred, _last_k, last_let = sections[-1]
        assert any(
            isinstance(node, loopir.Cond) and "< 4" in node.pred.render()
            for node in loopir.walk(last_let.body)
        ), copy_name

    assert validate_loopir(program, decoded.profile) == []
    assert validate_loopir(program) == []

    # Cross-tile RAW dependence from fill's ds_load of the resident operand to
    # reuse's WMMA is derived automatically (no hand-written dependences).
    cross_raw = [
        dep for dep in dependences(program)
        if dep.kind is loopir.RAW
        and dep.complete.level is loopir.REGISTER
        and dep.complete.tile.operand.name == resident_name
        and any(ax.name == "reuse" for ax, _v in dep.complete.occurrence.bindings)
        and any(ax.name == "reuse" for ax, _lo, _hi in dep.issue.occurrence.domains)
    ]
    assert cross_raw


@pytest.mark.parametrize("rap,resident_pair,other_pair,fuse", [
    (1, {"A", "MXSA"}, {"B", "MXSB"}, 0),
    (1, {"A", "MXSA"}, {"B", "MXSB"}, 1),
    (1, {"A", "MXSA"}, {"B", "MXSB"}, 2),
    (2, {"B", "MXSB"}, {"A", "MXSA"}, 0),
])
def test_rap_loopir_filters_fused_multiwave_mx_loads_in_reuse_copy(
    rap, resident_pair, other_pair, fuse
):
    from tensilelite.LoopModel.checks import validate_loopir

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "ReuseAcrossPersistent": rap,
        "RAPNumResidentKTiles": 3,
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMFuse": fuse,
    })
    assert set(point.rap_resident_operands()) == resident_pair

    decoded = decode_theta(point)
    program = decoded.program
    assert program.shape == "RapLoopShape"
    assert validate_loopir(program, decoded.profile) == []
    assert validate_loopir(program) == []

    (outer,) = program.body
    fill, reuse = outer.body
    reuse_load_ops = {
        t.local_tile.operand.name
        for node in loopir.walk(reuse.body)
        if isinstance(node, loopir.Movement)
        and node.op in (loopir.TENSOR_LOAD, loopir.DS_LOAD)
        for t in node.transfers
    }
    assert reuse_load_ops == other_pair
    fill_load_ops = {
        t.local_tile.operand.name
        for node in loopir.walk(fill.body)
        if isinstance(node, loopir.Movement)
        and node.op in (loopir.TENSOR_LOAD, loopir.DS_LOAD)
        for t in node.transfers
    }
    assert fill_load_ops == resident_pair | other_pair


@pytest.mark.parametrize("overrides", [
    {"PrefetchLocalRead": 0, "RAPNumResidentKTiles": 3},
    {"PrefetchLocalRead": 2, "DepthU": 128, "RAPNumResidentKTiles": 4},
    {"PrefetchGlobalRead": 3, "NumLdsBlk": 3, "RAPNumResidentKTiles": 4},
    {"LoopOrder": "MNK", "RAPNumResidentKTiles": 3},
    # Omitting RAPNumResidentKTiles defaults to PrefetchGlobalRead + 1.
    {"PrefetchGlobalRead": 2},
])
def test_rap_loopir_validates_across_plr_pgr_and_loop_order(overrides):
    from tensilelite.LoopModel.checks import validate_loopir

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "ReuseAcrossPersistent": 1,
        **overrides,
    })
    expected_r = overrides.get("RAPNumResidentKTiles", point.off_at("A", loopir.TENSOR_LOAD, "iter") + 1)
    assert point.rap_resident_ktiles == expected_r
    decoded = decode_theta(point)
    assert decoded.program.shape == "RapLoopShape"
    assert validate_loopir(decoded.program, decoded.profile) == []
    assert validate_loopir(decoded.program) == []


def test_rap_parameter_plumbing_and_validation():
    from tensilelite.Components.LoopModel.Auto import expand
    from tensilelite.Components.LoopModel.Theta import kernel_to_params

    assert {"ReuseAcrossPersistent", "_RAPNumResidentKTiles"} <= expand.TIER0_INPUTS

    base = {
        "MatrixInstruction": [16, 16, 64, 1],
        "DepthU": 128,
        "MIWaveTile": [2, 2],
        "LoopOrder": "KMN",
        "ProblemType": {"DataType": SimpleNamespace(numBytes=lambda: 2)},
        "TileProcessingStrategy": "DataParallel",
        "WorkAssignment": "StaticGrid",
        "ReuseAcrossPersistent": 1,
        "_RAPNumResidentKTiles": 5,
    }
    params = kernel_to_params(base)
    assert params["Persistent"] is True
    assert params["ReuseAcrossPersistent"] == 1
    assert params["RAPNumResidentKTiles"] == 5

    # Non-persistent ignores ReuseAcrossPersistent.
    non_persist = theta({**BF16_NT_KMN, "Persistent": False, "ReuseAcrossPersistent": 1})
    assert non_persist.reuse_across_persistent == 0
    assert non_persist.rap_resident_ktiles == 0

    with pytest.raises(ValueError, match="ReuseAcrossPersistent"):
        theta({**BF16_NT_KMN, "Persistent": True, "ReuseAcrossPersistent": 3})

    with pytest.raises(ValueError, match="RAPNumResidentKTiles"):
        theta({
            **BF16_NT_KMN,
            "Persistent": True,
            "ReuseAcrossPersistent": 1,
            "PrefetchGlobalRead": 2,
            "RAPNumResidentKTiles": 2,
        })

    # Combined PAP + RAP decodes, validates, lowers, and builds a frame contract cleanly.
    from tensilelite.Components.LoopModel.Program import exerciseLoopModelProgram
    from tensilelite.LoopModel.checks import validate_loopir

    for rap in (1, 2):
        for pgr in (1, 2):
            for plr in (0, 1):
                pap_rap = theta({
                    **BF16_NT_KMN,
                    "Persistent": True,
                    "PrefetchAcrossPersistent": 1,
                    "ReuseAcrossPersistent": rap,
                    "PrefetchGlobalRead": pgr,
                    "PrefetchLocalRead": plr,
                    "RAPNumResidentKTiles": 4,
                })
                dec = decode_theta(pap_rap)
                validate_loopir(dec.program, dec.profile)
                ex = exerciseLoopModelProgram(dec.program, dec.profile)
                assert ex.contract.generations
                assert ex.emit_plan["fill_pap_cold_load"]
                assert ex.emit_plan["reuse_pap_cold_load"]
                assert ex.emit_plan["fill_pap_prefetch"]
                assert ex.emit_plan["reuse_pap_prefetch"]


def test_hand_authored_program_gets_profile_without_shape_decoder():
    from tensilelite.LoopModel.decoder import profile_for_program
    from tensilelite.LoopModel.skeleton import decode_theta

    point = theta(dict(BF16_NT_KMN))
    program = decode_theta(point).program
    profile = profile_for_program(point, program)
    profile.validate(program)
    assert profile.theta is point


def test_loopmodel_package_does_not_import_components():
    """``LoopModel/`` builds structure. Solution vocabulary stays in ``Components``."""
    root = Path(__file__).resolve().parents[2] / "LoopModel"
    offenders = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module]
            else:
                continue
            if any("Components" in name for name in modules):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == []


def test_shape_policy_does_not_hide_legacy_decoder_helpers_in_new_modules():
    from tensilelite.LoopModel import decoder, skeleton

    source = "\n".join(
        inspect.getsource(module)
        for module in (decoder, skeleton)
    )
    assert "class _Decoder" not in source
    for legacy in (
        "def _apply_pipelines",
        "def _fill_reads",
        "def _rewrite_last_drain",
        "def _unroll_half_plr_shape",
        "def _schedule_refill_run",
    ):
        assert legacy not in source


class _ScaleType:
    def numBytes(self):
        return 1


def _tile_span_mx_kernel():
    # MI K 128 / MXBlock 32 = 4-element scale tiles.  MIWaveTile 4 / VectorWidthMXSA 2 = 2
    # vectors, and MatrixInstM 16 == WavefrontSize / 2, so gfx1250 InMemorySwizzle pairs them.
    return {
        "ProblemType": {"MXBlockA": 32, "DataTypeMXSA": _ScaleType()},
        "MatrixInstK": 128, "MatrixInstM": 16, "WavefrontSize": 32,
        "LocalReadVectorWidthMXS": 4, "VectorWidthA": 4, "VectorWidthMXSA": 2,
        "MIWaveTile": [4, 4], "ISA": (12, 5, 0), "MXScaleFormat": "InMemorySwizzle",
    }


def test_loop_model_target_pairs_the_scale_tiles_from_the_state_alone():
    # What the LoopModel parameter search builds theta from: the Solution state, the ISA's asmCaps
    # and the TileSpan gate of the LocalRead component a matrix-instruction kernel always has.
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LoopModel.Theta import loopModelTarget

    caps = {"HasWMMA_V3": True}
    kernel = _tile_span_mx_kernel()
    spans = {"MXSA": LocalReadMFMA.getMxsTileSpanInfo(kernel, "MXSA", 0, caps)}
    assert loopModelTarget(kernel, caps, spans) == {
        "ReadVectorElems": {"MXSA": 2},
        "ReadInstances": {"MXSA": 2},
        "ReadAgentGroup": {"MXSA": 2},
        "ReadCoverageStride": {"MXSA": 2},
    }
    unpaired = loopModelTarget(kernel, caps, {})
    assert unpaired["ReadInstances"] == {"MXSA": 1}
    assert unpaired["ReadAgentGroup"] == {"MXSA": 0}


def _local_read_prefetch_state(numBytes=2, **overrides):
    dataType = SimpleNamespace(numBytes=lambda: numBytes, is8bitFloat=lambda: False)
    state = {
        "EnableMatrixInstruction": True, "PrefetchLocalRead": 1, "ClusterLocalRead": 1,
        "LoopIters": 4, "MatrixInstK": 16, "UseF32XEmulation": False,
        "ProblemType": {"Sparse": 0, "DataType": dataType,
                        "DataTypeA": dataType, "DataTypeB": dataType,
                        "MacDataTypeA": dataType, "MacDataTypeB": dataType},
        "LocalReadVectorWidthA": 8, "MIInputPerThreadA": 8,
        "LocalReadVectorWidthB": 8, "MIInputPerThreadB": 8,
    }
    state.update(overrides)
    return state


def test_local_read_prefetch_rejections_are_callable_without_a_solution():
    from tensilelite.SolutionStructs.Validators.LocalReadPrefetch import (
        localReadPrefetchRejections)

    assert list(localReadPrefetchRejections(_local_read_prefetch_state(), False)) == []
    assert list(localReadPrefetchRejections(
        _local_read_prefetch_state(PrefetchLocalRead=0, LocalReadVectorWidthA=4), False)) == []

    (reason, stop), = localReadPrefetchRejections(
        _local_read_prefetch_state(numBytes=1, PrefetchLocalRead=2, ClusterLocalRead=0), False)
    assert stop and "does not support LoopIters>=4" in reason

    # A too narrow stops before B is judged; under WMMA V3 the width rule does not apply.
    (reason, stop), = localReadPrefetchRejections(
        _local_read_prefetch_state(LocalReadVectorWidthA=4, LocalReadVectorWidthB=4), False)
    assert stop and reason.startswith("LocalReadVectorWidthA 4 is less than MIInputA")
    assert list(localReadPrefetchRejections(
        _local_read_prefetch_state(LocalReadVectorWidthA=4), True)) == []

    # The LoopIters rules carry on to B.
    reasons = [stop for _reason, stop in localReadPrefetchRejections(
        _local_read_prefetch_state(LoopIters=3, LocalReadVectorWidthA=16,
                                   LocalReadVectorWidthB=16), False)]
    assert reasons == [False, False]


def _split_state(**overrides):
    state = {"MIWaveTile": [4, 4], "VectorWidthA": 1, "VectorWidthB": 1,
             "MatrixInstruction": [16, 16, 128, 1, 1, 4, 4, 1, 1], "MIWaveGroup": [1, 1],
             "DepthU": 256, "MatrixInstK": 128, "LDSSegmentInterleave": 0, "TDMFuse": 0,
             "ProblemType": {"Sparse": 0, "MXBlockA": 0, "MXBlockB": 0}}
    state.update(overrides)
    return state


def test_tdm_split_rules_are_callable_without_a_solution():
    from tensilelite.SolutionStructs.Validators import TDMSplit as rules

    assert rules.tdmSplitRejection(_split_state()) is None
    assert rules.tdmSplitRejection(_split_state(TDMSplitA=1, TDMSplitB=2)) is None

    odd = rules.waveTileSplitRejection(_split_state(TDMSplitA=1, MIWaveTile=[3, 4]))
    assert odd.startswith("UseLoopModel requires TDMSplit must factorize MIWaveTileA exactly")

    slab = rules.duSplitQuantumRejection(_split_state(TDMSplitB=2, DepthU=128))
    assert slab.startswith("TDMSplitB=2 (DU split by 2) leaves 64 unroll elements")
    assert rules.segmentInterleaveSplitRejection(
        _split_state(TDMSplitA=2, LDSSegmentInterleave=1)).startswith(
            "LDSSegmentInterleave=1 with a DU split (TDMSplitA=2/TDMSplitB=0)")

    # The combined ask answers with Solution's first rejection.
    both = _split_state(TDMSplitA=1, MIWaveTile=[3, 4], TDMSplitB=2, DepthU=128)
    assert rules.tdmSplitRejection(both) == rules.waveTileSplitRejection(both)


def _tdm_split_state(**overrides):
    state = {
        "ProblemType": {"Sparse": 0, "MXBlockA": 0, "MXBlockB": 0},
        "MIWaveTile": [4, 4], "MIWaveGroup": [1, 1],
        "MatrixInstruction": [16, 16, 128, 1, 1, 4, 4, 1, 1],
        "LDSSegmentInterleave": 0, "DepthU": 256, "MatrixInstK": 128, "TDMFuse": 0,
    }
    state.update(overrides)
    return state


def test_tdm_split_rejections_are_callable_without_a_solution():
    from tensilelite.SolutionStructs.Validators.TDMSplit import tdmSplitRejection

    assert tdmSplitRejection(_tdm_split_state()) is None
    assert tdmSplitRejection(_tdm_split_state(TDMSplitA=1, TDMSplitB=2)) is None
    assert tdmSplitRejection(_tdm_split_state(TDMSplitA=1, MIWaveTile=[3, 4])) == (
        "UseLoopModel requires TDMSplit must factorize MIWaveTileA exactly: "
        "extent 3 is not divisible by split 2")
    assert tdmSplitRejection(_tdm_split_state(TDMSplitB=2, DepthU=128)).startswith(
        "TDMSplitB=2 (DU split by 2) leaves 64 unroll elements per storage region")
    assert tdmSplitRejection(_tdm_split_state(TDMSplitB=2, LDSSegmentInterleave=1)).startswith(
        "LDSSegmentInterleave=1 with a DU split (TDMSplitA=0/TDMSplitB=2)")


def test_a_fused_group_may_pair_a_split_member_with_an_unsplit_one(monkeypatch):
    from tensilelite.SolutionStructs.Validators import TDMSplit as validator

    monkeypatch.setattr(validator, "tdmFusedGroups", lambda state: (("A", "B"),))
    assert validator.fusedRegionRejection(_tdm_split_state(TDMSplitA=1)) is None
    assert validator.fusedRegionRejection(_tdm_split_state(TDMSplitA=1, TDMSplitB=2)) is None
    monkeypatch.setattr(validator.TDMSplit, "split_of",
                        lambda state, tc: ({"A": 2, "B": 4}[tc], None))
    assert "DIFFERENT REGION COUNTS (A=2, B=4)" in validator.fusedRegionRejection(
        _tdm_split_state(TDMFuse=1))


def test_node_memo_keeps_the_nodes_it_answered_for():
    """The memo is keyed on ``id``. A rewrite drops nodes while it runs, and a new node at a freed
    address must not take the old answer."""
    class Node:
        pass

    lookup = _memo_by_node(lambda node: object())
    node = Node()
    answer, alive = lookup(node), weakref.ref(node)
    assert lookup(node) is answer
    del node
    assert alive() is not None and lookup(alive()) is answer
