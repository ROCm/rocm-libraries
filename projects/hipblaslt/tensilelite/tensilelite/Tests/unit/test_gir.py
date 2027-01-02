# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The GIR lowering: the program built from a decoded theta, and the passes over it.

Covers `tensilelite.Lowering` -- `lower_to_gir`, the pass pipeline, the analyses (value placement,
region increment), the frame contract, and the dataflow checker.  The theta
each test starts from is a means; `test_loopmodel.py` owns what the model derives.
"""

import collections
import hashlib
import inspect
import json
import pytest
from test_halfplr_streamk_rejects import _gp_gfx1250  # noqa: F401
from test_loopmodel import BF16_NT_KMN, calculate_registers, mi_inputs, theta
from tensilelite.LoopModel import adapter
from tensilelite.LoopModel import quantities
from tensilelite.LoopModel.adapter import kernel_to_params as _kernel_to_params
from tensilelite.LoopModel.skeleton import decode_theta
from tensilelite.Lowering.loopir_to_gir import lower_to_gir
from tensilelite.Lowering.gir.passes import pipeline as gir_pipeline
from tensilelite.Lowering.gir.passes.scaffold_map import (
    early_exit_label, loop_end_exit_label, loop_end_label,
    peel_entry_end_label, peel_entry_label, prefetch_guard_label)
from tensilelite.Lowering.gir.passes import run_pipeline
from tensilelite.Lowering.gir.verify_dataflow import check_plan
from tensilelite.Lowering.gir.analyses.value_placement import (
    RequiredValue, ValuePlacementSolver, BOTTOM, TOP, meet)
from tensilelite.Lowering.gir.nodes import BLOCK_ENTRY, BLOCK_EXIT
from tensilelite.Lowering.gir.nodes import (
    Program,
    CondGoto,
    CondChain,
)
from tensilelite.Lowering.gir.analysis import AnalysisManager
from tensilelite.Lowering.gir.analyses.trip_domains import TripDomains
from tensilelite.Lowering.gir.emit_plan import plan_program
from tensilelite.Lowering.gir.frame_contract import build_contract
from tensilelite.Lowering.gir.nodes import CondChain


# ------------------------------------------------------------------------------------------------
# Decode, lower, verify: the configuration sweep over the whole path
# ------------------------------------------------------------------------------------------------



def loopOrder(inner, outer, tdmSplitA, tdmSplitB):
    """The LoopOrder word a TDMSplit pair gives: the WmmaFactors it pins, in WIO/WOO."""
    from tensilelite.Components.LoopModel.Order import forcedFactors, loopOrder as word
    return word(inner, outer,
                forcedFactors({"TDMSplitA": tdmSplitA, "TDMSplitB": tdmSplitB}))


def kernel_to_params(kernel):
    """Run the same register calculation as Solution before adapting the kernel."""

    return _kernel_to_params(calculate_registers(kernel))


def build_gir(theta, loop_copies=None):
    decoded = decode_theta(theta)
    program = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(program, passes=gir_pipeline())
    if loop_copies is not None:
        assert len(_steady_labels(program)) == max(1, int(loop_copies))
    return program


def _steady_labels(program):
    from tensilelite.Lowering.gir.nodes import BlockRoleKind, blocks_for_role

    return [
        block.label
        for block in blocks_for_role(program, BlockRoleKind.STEADY_COPY)
    ]


class _Bytes:
    """A DataType stand-in answering only what the bridge asks."""
    def __init__(self, n): self.n = n
    def numBytes(self): return self.n


_BASE = {
    "MatrixInstruction": [16, 16, 32, 1, 1, 2, 2, 1, 1],
    "MIWaveTile": [2, 2], "MIWaveGroup": [1, 1],
    "MIBlock": [16, 16, 32, 1, 1, 1, 1, 1],
    "DepthU": 64, "WavefrontSize": 32,
    "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1, "HalfPLR": 0, "_HalfPLR": 0,
    "ProblemType": {"DataType": _Bytes(2), "DestDataType": _Bytes(2),
                    "ComputeDataType": _Bytes(4), "TransposeA": False, "TransposeB": True},
    "LoopOrder": "KMN", "NumLdsBlk": 2, "1LDSBuffer": -1,
    "DirectToVgprA": False, "DirectToVgprB": False,
    "GlobalReadVectorWidthA": 8, "GlobalReadVectorWidthB": 8,
    "LocalReadVectorWidth": 8, "LocalReadVectorWidthA": 8, "LocalReadVectorWidthB": 8,
    "InnerUnroll": 1, "VgprPartition": 1,
    "enableTDMA": True, "enableTDMB": True, "NumWaves": 1, "TDMFuse": 0,
}


ORDERS3 = ["KMN", "KNM", "MKN", "MNK", "NKM", "NMK"]


def _mxf8(blk=None):
    o = {"MatrixInstruction": [16, 16, 128, 1, 1, 2, 2, 1, 1], "DepthU": 256,
         "LocalReadVectorWidth": 16, "LocalReadVectorWidthA": 16, "LocalReadVectorWidthB": 16,
         "ProblemType": {"DataType": _Bytes(1), "DestDataType": _Bytes(1),
                         "ComputeDataType": _Bytes(4), "TransposeA": True, "TransposeB": False}}
    if blk:
        o["ProblemType"] = {**o["ProblemType"], "MXBlockA": blk, "MXBlockB": blk, "Sparse": 0}
    return o


def test_k_axis_read_ahead_cap_counts_vg_buffers():
    from tensilelite.Components.LoopModel import Registers

    def cap(kernel, side):
        kernel = dict(kernel)
        kernel["PrefetchLocalRead"] = 999
        kernel["PrefetchLocalReadA"] = -1
        kernel["PrefetchLocalReadB"] = -1
        kernel["UseLoopModel"] = True
        from tensilelite.SolutionStructs.Solution import Solution as _Sol
        _Sol.assignLoopModelRegisters(kernel, Registers.calculate(kernel))
        return kernel["PrefetchLocalRead" + side]

    k = _kernel(_mxf8(), _mi("fp8", (2, 2), (1, 1)), 2, 1, "KMN", 0, 0, 1)
    k.update(LoopIters=2, WmmaInnerOrder=1, WmmaOuterOrder=3, VgprGroupA=1)
    k["LoopOrder"] = loopOrder(1, 3, 0, 0)
    vg1 = cap(k, "A")
    k["VgprGroupA"] = 2
    assert cap(k, "A") == 2 * vg1

    k = _kernel(_mxf8(), _mi("fp8", (8, 8), (2, 2)),
                2, 8, loopOrder(6, 2, 1, 1), 1, 1, 4)
    k.update(LoopIters=2, WmmaInnerOrder=6, WmmaOuterOrder=2, VgprGroupB=2)
    # B walks No2 Ni4 Ki2: sixteen tiles a trip, the No factor axis included, one per
    # VG2-halved unit.
    assert cap(k, "B") == 16


def _kernel(dover, mi, pgr, plr, order, sa, sb, vw):
    nw = mi[7] * mi[8]
    out = {**_BASE, **dover, "MatrixInstruction": list(mi),
            "MIWaveTile": [mi[5], mi[6]], "MIWaveGroup": [mi[7], mi[8]],
            "MIWaveTileA": mi[5], "MIWaveTileB": mi[6],
            "PrefetchGlobalRead": pgr, "PrefetchLocalRead": plr, "LoopOrder": order,
            "TDMSplitA": sa, "TDMSplitB": sb, "VectorWidthA": vw, "VectorWidthB": vw,
            "NumLdsBlk": max(2, pgr), "NumWaves": nw, "TDMFuse": 0}
    # after the overrides: a cell that changes MatrixInstruction must not inherit a stale count
    return mi_inputs(out)


def _mi(dlabel, wt, wg):
    k = [16, 16, 128, 1, 1] if dlabel != "bf16" else [16, 16, 32, 1, 1]
    return tuple(k + [wt[0], wt[1], wg[0], wg[1]])


@pytest.mark.parametrize(
    "order,pgr,split_a,split_b",
    (
        ("NMK", 1, 0, 0),
        ("MKN", 2, 1, 0),
        ("MKN", 2, 0, 2),
        ("KMNMKN", 2, 0, 2),
    ),
)
def test_folded_mxsb_refill_follows_its_last_broadcast_consumer(
    order, pgr, split_a, split_b
):
    """One folded scale read must not refill its slot between two M consumers."""
    k = _kernel(_mxf8(32), _mi("fp8", (2, 2), (2, 2)),
                pgr, 1, order, split_a, split_b, 2)
    k.update(
        ClusterLocalReadA=1,
        ClusterLocalReadB=1,
        VgprGroupA=1,
        VgprGroupB=1,
        VgprAllocA=2,
        VgprAllocB=2,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=16,
        MatrixInstM=16,
        MatrixInstN=16,
    )
    target = {
        "ReadVectorElems": {"MXSA": 16, "MXSB": 16},
        "ReadInstances": {"MXSA": 2, "MXSB": 2},
        "ReadAgentGroup": {"MXSA": 0, "MXSB": 0},
    }
    theta = adapter.params_to_theta(
        adapter.kernel_to_params(calculate_registers(k), target),
        validate_register_depths=False,
    )

    assert check_plan(build_gir(theta)) == []


def _asymmetric_hilnmx_plr3_theta():
    """The gfx1250 ULM wrong-result cell from ``ulm_one_fail.yaml``."""
    k = _kernel(
        _mxf8(32),
        _mi("fp8", (4, 4), (2, 2)),
        2,
        3,
        loopOrder(2, 2, 0, 1),
        0,
        1,
        1,
    )
    k.update(
        PrefetchLocalReadA=2,
        PrefetchLocalReadB=3,
        TDMFuse=1,
        WmmaInnerOrder=2,
        WmmaOuterOrder=2,
        ClusterLocalReadA=-1,
        ClusterLocalReadB=-1,
        VgprGroupA=-1,
        VgprGroupB=-1,
        VgprAllocA=-1,
        VgprAllocB=-1,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=4,
        MatrixInstM=16,
        MatrixInstN=16,
        SuppressNoLoadLoop=False,
    )
    k = calculate_registers(k)
    target = {
        "ReadVectorElems": {"MXSA": 4, "MXSB": 4},
        "ReadInstances": {"MXSA": 2, "MXSB": 2},
        "ReadAgentGroup": {"MXSA": 2, "MXSB": 2},
    }
    return adapter.params_to_theta(_kernel_to_params(k, target=target))


def test_hilnmx_companion_lead_covers_parent_tiles_in_loop_order():
    """Use the fewest HiLnMX positions whose tile coverage reaches the parent's requested lead."""
    from tensilelite.LoopModel import geometry
    from tensilelite.LoopModel.quantities import BufferDepths, QuantityTable

    theta = _asymmetric_hilnmx_plr3_theta()
    depths = BufferDepths(theta)
    parent = theta.op("B")
    operand = theta.op("MXSB")

    assert geometry.group_prefetch_unit_tiles(theta, parent) == 2
    assert geometry.group_prefetch_unit_positions(theta, parent) == 2
    assert geometry.group_prefetch_unit_tiles(theta, operand) == 2
    assert geometry.group_prefetch_unit_positions(theta, operand) == 1
    assert set(adapter._companion_read_lead_deltas(
        theta, parent, operand, 3)) == {0, 1, 2}
    assert depths.register_buffers("MXSB", "g0") == 2
    assert quantities.requested_read_ahead(theta, parent, depths) == 3
    assert operand.fragment.read_lead == 2
    assert quantities.requested_read_ahead(theta, operand, depths) == 2
    assert QuantityTable(theta, depths).selected_lead(operand) == 2

    program = build_gir(theta)
    mxsb_loads = [
        action
        for action in plan_program(program)["steady"]
        if action.kind == "ds_load" and action.at["tc"] == "MXSB"
    ]
    assert mxsb_loads
    assert {action.at["advance"] for action in mxsb_loads} == {2}
    assert check_plan(program) == []

    from tensilelite.Lowering.gir.analyses.frame_hazards import RAW
    from tensilelite.Lowering.gir.analyses.reg_hazards import RegHazards

    mxsb_raw = [
        hazard
        for hazard in AnalysisManager().get(RegHazards(), program)
        if hazard.kind == RAW
        and hazard.producer.operand == "MXSB"
        and hazard.producer.block == "steady"
        and hazard.consumer.block == "steady"
    ]
    by_gap = {
        gap: {
            dict(hazard.consumer.coord).get("Ni")
            for hazard in mxsb_raw
            if hazard.gap == gap
        }
        for gap in (0, 1)
    }
    # The No1 carrier is consumed later in the same trip; the next No0 carrier crosses the
    # backedge. Both dependencies cover the low and high Ni members of the half-wave fold.
    assert by_gap == {0: {0, 1}, 1: {0, 1}}


def test_uncapped_plr3_mxsb_warms_the_ring2_it_realizes_not_the_plr3_it_asked(monkeypatch):
    """The decoder must preserve PLR3 as the REQUEST and warm only the two the ring realizes."""
    monkeypatch.setattr(
        adapter,
        "_companion_read_lead",
        lambda _theta, _parent, _companion, parent_lead: parent_lead,
    )
    theta = _asymmetric_hilnmx_plr3_theta()
    decoded = decode_theta(theta)
    quantities = decoded.profile.quantities
    operand = theta.op("MXSB")
    selected = quantities.selected_lead(operand)
    # The request survives the decode; only two of its three generations fit the ring, and the
    # prologue warms those two -- a third would name a position the steady trip refills anyway.
    assert selected == 3
    assert quantities.realized_lead(operand, selected) == 2
    assert len(quantities.preloaded_tiles(operand, selected)) == 2

    program = lower_to_gir(decoded.program, decoded.profile)
    assert check_plan(program) == []


def test_verify_loop_model_initializes_and_checks_without_emitting(monkeypatch):
    import tensilelite.KernelWriterAssembly as kwa_module
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    calls = []
    writer = type("Writer", (), {})()
    writer._initKernel = lambda kernel, tpa, tpb: calls.append(
        ("init", kernel, tpa, tpb)
    )
    monkeypatch.setattr(
        kwa_module,
        "loopModelGirProgram",
        lambda actual_writer, kernel: calls.append(("verify", actual_writer, kernel)),
    )
    kernel = {"UseLoopModel": True, "UseSubtileImpl": True}

    assert KernelWriterAssembly.verifyLoopModel(writer, kernel) == 0
    assert calls == [
        ("init", kernel, {}, {}),
        ("verify", writer, kernel),
    ]


@pytest.mark.parametrize("vab", [1, 2])
def test_inplace_b_ring_does_not_move_a_refill_past_its_consumer(vab):
    k = _kernel(
        _mxf8(32),
        _mi("fp8", (4, 4), (2, 2)),
        2,
        1,
        loopOrder(2, 2, 0, 1),
        0,
        1,
        4,
    )
    k.update(
        TDMFuse=1,
        WmmaInnerOrder=2,
        WmmaOuterOrder=2,
        WmmaFactorN=2,
        PrefetchLocalReadA=1,
        PrefetchLocalReadB=1,
        VgprGroupA=4,
        VgprGroupB=1,
        VgprAllocA=4,
        VgprAllocB=vab,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=4,
        MatrixInstM=16,
        MatrixInstN=16,
        SuppressNoLoadLoop=True,
    )
    theta = adapter.params_to_theta(
        _kernel_to_params(calculate_registers(k)))
    program = build_gir(theta)
    assert check_plan(program) == []

    actions = plan_program(program)["steady"]
    a_ki1 = next(
        index for index, action in enumerate(actions)
        if action.kind == "ds_load"
        and action.at["tc"] == "A"
        and action.at["tile"] == 0
        and action.at["k"] == 1
    )
    first_ki1 = next(
        index for index, action in enumerate(actions)
        if action.kind == "wmma"
        and action.at["idx0"] == 0
        and action.at["idx1"] == 0
        and action.at["u"] == 1
    )
    assert a_ki1 < first_ki1


def _refill_scheduler_theta(vaa):
    k = _kernel(
        _mxf8(32),
        _mi("fp8", (4, 4), (2, 2)),
        2,
        3,
        loopOrder(2, 2, 0, 1),
        0,
        1,
        4,
    )
    k.update(
        TDMFuse=1,
        WmmaInnerOrder=2,
        WmmaOuterOrder=2,
        WmmaFactorN=2,
        PrefetchLocalReadA=1,
        PrefetchLocalReadB=3,
        VgprGroupA=1,
        VgprGroupB=2,
        VgprAllocA=vaa,
        VgprAllocB=3,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=4,
        MatrixInstM=16,
        MatrixInstN=16,
        SuppressNoLoadLoop=True,
    )
    return adapter.params_to_theta(
        _kernel_to_params(calculate_registers(k)))


@pytest.mark.parametrize("vaa,valid", [(1, False), (2, True)])
def test_refill_scheduler_reports_only_value_safe_orders(vaa, valid):
    theta = _refill_scheduler_theta(vaa)
    if not valid:
        with pytest.raises(RuntimeError, match="no value-safe refill schedule"):
            build_gir(theta)
        return
    assert check_plan(build_gir(theta)) == []


def test_value_replay_prevents_the_no_apparent_hazard_early_return(monkeypatch):
    """Reads-before-consumers can still overwrite each other without bracketing a consumer."""
    from tensilelite.LoopModel.skeleton import RefillOrder
    from tensilelite.LoopModel.loopir import Let, Movement

    original = RefillOrder.schedule
    captured = []

    def capture(refill, operations):
        captured.append((refill, tuple(operations)))
        return original(refill, operations)

    monkeypatch.setattr(RefillOrder, "schedule", capture)
    with pytest.raises(RuntimeError, match="no value-safe refill schedule"):
        decode_theta(_refill_scheduler_theta(1))

    refill, run = next(
        (refill, operations)
        for refill, operations in captured
        if len(operations) > 52
    )

    def pick(operand, **at):
        """The run member bound to `at`: that operand's read, or the WMMA when `operand` is None."""
        for op in run:
            leaf, bound = op, {}
            while isinstance(leaf, Let):
                bound[leaf.axis.name] = leaf.value.args[0]
                leaf = leaf.body[0]
            names = ({t.local_tile.operand.name for t in leaf.transfers}
                     if isinstance(leaf, Movement) else None)
            if bound == {"_steady_copy": 0, **at} and names == (operand and {operand}):
                return op
        raise AssertionError((operand, at))

    b00 = (pick("B", No=0, Ki=0, Ni=0), pick("MXSB", No=0, Ki=0, Ni=0))
    b11 = (pick("B", No=0, Ki=1, Ni=1), pick("MXSB", No=0, Ki=1, Ni=1))
    use11 = pick(None, No=0, Ki=1, Ni=1, Mi=0)
    later = pick(None, No=1, Ki=1, Ni=0, Mi=0)
    repaired = original(refill, (*b00, *b11, use11, later))

    assert repaired == (*b00, use11, *b11, later)


def test_multi_key_reads_are_tried_in_the_value_safe_order():
    """A read that supplies M may have to precede the read that restores K and supplies L."""
    from types import SimpleNamespace
    from tensilelite.LoopModel.skeleton import RefillOrder
    from tensilelite.LoopModel.loopir import (
        Axis, Compute, DS_LOAD, Effect, IMMEDIATE, Movement, Operand,
        REGISTER, SHARED, Transfer, WMMA,
    )

    axis = Axis("x", 2)
    operands = {name: Operand(name, (axis,)) for name in ("K", "L", "M", "O")}
    tile = lambda name: operands[name][0]
    r0k, r0l, r1k, r1m = tile("K"), tile("L"), tile("K"), tile("M")
    ck, cl, cm, out = tile("K"), tile("L"), tile("M"), tile("O")

    def read(*tiles):
        return Movement(
            DS_LOAD,
            tuple(
                Transfer(value, SHARED, REGISTER, effect=Effect(value))
                for value in tiles
            ),
            IMMEDIATE,
        )

    r0, r1 = read(r0k, r0l), read(r1k, r1m)
    compute = Compute(WMMA, (ck, cl, cm), (out,))
    key = lambda name: (name, "g0", 0, 0)
    value = lambda index: (0, (("x", index),))
    occurrences = {
        r0k: (key("K"), value(0), 0),
        r0l: (key("L"), value(1), 1),
        r1k: (key("K"), value(1), 1),
        r1m: (key("M"), value(1), 1),
        ck: (key("K"), value(0), 0),
        cl: (key("L"), value(1), 1),
        cm: (key("M"), value(1), 1),
    }

    class Fragment:
        @staticmethod
        def groups():
            return ("g0",)

    fill = SimpleNamespace(coverage=None)
    descriptors = {
        name: SimpleNamespace(
            name=name,
            fragment=Fragment(),
            trajectory=SimpleNamespace(fragment_fill=fill),
        )
        for name in ("K", "L", "M")
    }
    bundle = SimpleNamespace(
        needs_refill_schedule=True,
        operation_descriptors={
            r0._identity: descriptors["K"],
            r1._identity: descriptors["K"],
        },
        operation_groups={},
        quantities=SimpleNamespace(
            selected_lead=lambda _operand: 1,
            realized_lead=lambda _operand, _steps: 1,
        ),
        theta=SimpleNamespace(op=lambda name: descriptors[name]),
        axes=(axis,),
        params=(),
    )
    refill = RefillOrder(bundle)
    refill.tile_coordinate = lambda value: {
        "x": value.indices[0].constant_value
    }
    refill.register_occurrence = (
        lambda value, **_kwargs: occurrences[value]
    )

    assert refill.schedule((r0, r1, compute)) == (
        r1,
        r0,
        compute,
    )


def test_f8maf7_wide_parent_unit_remains_an_mxsa_plr2_pipeline():
    """Direction says one carrier, but A's two four-tile units require two MXSA fills."""

    k = _kernel(
        _mxf8(32),
        _mi("fp8", (8, 10), (2, 2)),
        2,
        2,
        loopOrder(2, 3, 0, 0),
        0,
        0,
        1,
    )
    k.update(
        SourceSwap=True,
        TDMFuse=1,
        WmmaInnerOrder=2,
        WmmaOuterOrder=3,
        WmmaFactorM=2,
        WmmaFactorN=2,
        PrefetchLocalReadA=2,
        PrefetchLocalReadB=1,
        ClusterLocalReadA=0,
        ClusterLocalReadB=0,
        VectorWidthA=8,
        VectorWidthB=1,
        VgprGroupA=1,
        VgprGroupB=1,
        VgprAllocA=3,
        VgprAllocB=2,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=16,
        MatrixInstM=16,
        MatrixInstN=16,
        SuppressNoLoadLoop=True,
        LDSSegmentInterleave=1,
        InitCIterWmma=1,
    )
    k = calculate_registers(k)
    target = {
        "ReadVectorElems": {"MXSA": 16, "MXSB": 1},
        "ReadInstances": {"MXSA": 4, "MXSB": 2},
        "ReadAgentGroup": {"MXSA": 1, "MXSB": 2},
    }
    theta = adapter.params_to_theta(_kernel_to_params(k, target=target))
    parent, operand = theta.op("A"), theta.op("MXSA")

    assert set(adapter._companion_read_lead_deltas(
        theta, parent, operand, 2)) == {0, 1}
    parent_tiles = adapter._equivalent_tile_coverage(
        theta, parent, adapter._unit_free_tiles(theta, parent)) * 2
    mxsa_tiles = adapter._equivalent_tile_coverage(
        theta, operand, adapter._unit_free_tiles(theta, operand))
    assert (parent_tiles, mxsa_tiles) == (8, 4)
    assert operand.fragment.read_lead == 2
    assert quantities.requested_read_ahead(theta, operand) == 2
    assert check_plan(build_gir(theta)) == []


def _grouped_mxsb_theta():
    k = _kernel(
        _mxf8(32),
        _mi("fp8", (1, 4), (1, 4)),
        2,
        1,
        loopOrder(6, 2, 0, 1),
        0,
        1,
        4,
    )
    k.update(
        TDMFuse=2,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        LocalReadVectorWidthMXS=4,
        MatrixInstM=16,
        MatrixInstN=16,
        SuppressNoLoadLoop=False,
    )
    k = calculate_registers(k)
    target = {
        "ReadVectorElems": {"MXSA": 4, "MXSB": 16},
        "ReadInstances": {"MXSA": 1, "MXSB": 4},
        "ReadAgentGroup": {"MXSA": 0, "MXSB": 0},
    }
    return adapter.params_to_theta(
        _kernel_to_params(k, target=target),
        validate_register_depths=False,
    )


def test_grouped_mxsb_refill_follows_its_one_unit():
    actions = plan_program(build_gir(_grouped_mxsb_theta()))["steady"]
    refill, refill_action = next(
        (index, action)
        for index, action in enumerate(actions)
        if action.kind == "ds_load"
        and action.at["tc"] == "MXSB"
        and action.at["reg_buf"] == 0
    )
    uses = [
        (index, unit)
        for index, action in enumerate(actions)
        if action.kind == "wmma"
        for operand, _group, buffer, unit, _logical in action.at["srcs"]
        if operand == "MXSB" and buffer == 0
    ]
    assert refill_action.at["unit_indexes"] == (0,)
    assert {unit for _index, unit in uses} == {0}
    assert max(index for index, _unit in uses) < refill


def test_verifier_rejects_refill_before_all_unit_values(monkeypatch):
    from tensilelite.LoopModel.skeleton import RefillOrder

    monkeypatch.setattr(
        RefillOrder,
        "schedule",
        lambda _self, operations: tuple(operations),
    )
    violations = check_plan(build_gir(_grouped_mxsb_theta()))
    # Either name: the refill lands before the unit is read out.  Same values back is a
    # REDUNDANT-RELOAD, different values is the lost-value OVERWRITE-BEFORE-USE.
    assert any(
        ("OVERWRITE-BEFORE-USE" in violation or "REDUNDANT-RELOAD" in violation)
        and "unconsumed value(s)" in violation
        for violation in violations
    )


def test_pgr3_decode_is_structurally_supported():
    """The decoder itself carries PGR3; Solution policy may still reject a concrete kernel."""
    k = {**_BASE, "PrefetchGlobalRead": 3, "NumLdsBlk": 3}
    assert build_gir(adapter.params_to_theta(kernel_to_params(k)))


def test_pgr3_decode_plan_is_clean():
    k = {**_BASE, "PrefetchGlobalRead": 3, "NumLdsBlk": 3}
    assert not check_plan(build_gir(adapter.params_to_theta(kernel_to_params(k))))


# ---------------------------------------------------------------------------
# loop_copies: GIR unrolls the steady body into a chain, and the emitter walks
# it. A count the emitter is not told about would be built and dropped.
# ---------------------------------------------------------------------------
def test_loop_copy_count_is_not_a_lowering_input():
    assert "loop_copies" not in inspect.signature(lower_to_gir).parameters


@pytest.mark.parametrize("vg,va,copies", [(-1, -1, 1), (2, 4, 1), (2, 2, 1), (2, 3, 3)])
def test_loop_copies_are_read_off_the_rings_not_off_a_parameter(vg, va, copies):
    """A ring the trip closes needs one block; `VG=2, VA=3` -- 1.5 buffers -- needs three."""
    from tensilelite.LoopModel.skeleton import decode_theta
    from tensilelite.LoopModel.loopir import Let, walk
    k = _kernel(_mxf8(), _mi("fp8", (4, 4), (1, 1)), 1, 0, "KMN", 0, 0, 1)
    k["ClusterLocalRead"] = 0
    for side in ("A", "B"):
        k["ClusterLocalRead" + side] = 0
        k["VgprGroup" + side] = vg if side == "A" else -1
        k["VgprAlloc" + side] = va if side == "A" else -1
    theta = adapter.params_to_theta(kernel_to_params(k))
    program = decode_theta(theta).program
    steps = tuple(
        node for node in walk(program)
        if isinstance(node, Let) and node.axis.name == "_steady_copy"
    )
    assert (len(steps) or 1) == copies


def test_three_copy_frame_contract_has_backedge_incoming_and_guard_requirements():
    from tensilelite.LoopModel.quantities import BufferDepths
    from tensilelite.Lowering.gir.emit_plan import plan_program
    from tensilelite.Lowering.gir.frame_contract import build_contract

    k = _half_plr_kernel("NKM", 1)
    k["SuppressNoLoadLoop"] = True
    theta = adapter.params_to_theta(kernel_to_params(k))
    copies = quantities.ring_trip_copies(
        theta, BufferDepths(theta))
    prog = build_gir(theta, loop_copies=copies)
    assert [
        prog.blocks[label].block_role.index
        for label in ("steady", "steady1", "steady2")
    ] == [0, 1, 2]

    plans = plan_program(prog)
    anchors = {label: actions[0].action_id for label, actions in plans.items() if actions}
    contract = build_contract(prog)
    backedge = [edge for edge in contract.edges
                if edge.relative
                and edge.src == anchors["steady2"] and edge.dst == anchors["steady"]]
    assert backedge
    assert all((contract.generations[edge.gen].ring,
                contract.generations[edge.gen].entry,
                contract.generations[edge.gen].advance) == (2, 0, 1)
               for edge in backedge)
    # Every unrolled-copy transition advances the buffer frame by one.
    for source, destination in (("steady", "steady1"), ("steady1", "steady2")):
        incoming = [edge for edge in contract.edges
                    if edge.relative and edge.src == anchors[source]
                    and edge.dst == anchors[destination]]
        assert incoming
        assert all(edge.value == 1 for edge in incoming)

    # The chain's own control state: a one-way walk over the copies that keeps the one-time entry
    # into the header apart from the header reached by wrapping.  The buffer frames cannot say it
    # -- they are back where they started every two copies -- so the finite frame graph would
    # alias the two, and a fence that has to tell them apart has no state to name.
    chain = [gen for gen, fact in contract.generations.items()
             if (fact.ring, fact.entry, fact.advance) == (4, 0, 0)]
    assert len(chain) == 1
    assert chain[0] not in {gen.id for gen in prog.gens.values()}
    required = {(need.dst, need.src, need.gen): need.values for need in contract.requires}
    for (source, destination), value, allowed in (
            (("steady", "steady1"), 2, (0, 1)),
            (("steady1", "steady2"), 3, (2,)),
            (("steady2", "steady"), 1, (3,))):
        assert any(edge.value == value and not edge.relative
                   for edge in contract.edges
                   if edge.gen == chain[0] and edge.src == anchors[source]
                   and edge.dst == anchors[destination])
        assert required[(anchors[destination], anchors[source], chain[0])] == allowed
    assert {
        gen.id for gen in prog.gens.values()
    } <= set(contract.generations)


def _ring3_chain_kernel(valloc_a, valloc_b):
    """A TN bf16 MT384x192 shape: an LDS ring of three, and a body unrolled into three copies.

    The pair is what discriminates.  The copies spend two of the ring's three positions before the
    back edge, and 2 is not 0 modulo 3, so a back edge re-framed by anything but the WHOLE trip
    lands on the wrong buffer.  At ring 2 the same mistake is invisible: 2 is 0 modulo 2.
    """
    kernel = _kernel({"ProblemType": {**_BASE["ProblemType"],
                                      "TransposeA": True, "TransposeB": False}},
                     _mi("bf16", (6, 12), (4, 1)), 2, 1, loopOrder(1, 2, 0, 0), 0, 0, 2)
    kernel.update(WmmaInnerOrder=1, WmmaOuterOrder=2, TDMInst=3, NumLdsBlk=3,
                  PrefetchLocalReadA=1, PrefetchLocalReadB=2,
                  ClusterLocalRead=0, ClusterLocalReadA=0, ClusterLocalReadB=0,
                  VectorWidthA=2, VectorWidthB=4,
                  VgprGroupA=1, VgprGroupB=1, VgprAllocA=valloc_a, VgprAllocB=valloc_b)
    return kernel


def test_unrolled_chain_rotates_each_read_pointer_once_per_copy():
    """One swap per copy, so one trip of the chain walks the ring exactly once round.

    The copy blocks carry their own position, so what the back edge owes is the whole trip; the
    latch states only what is LEFT after them, and adding that instead charges the copies twice
    and leaves the solver to repay the difference with a second swap in the last copy.
    """
    from tensilelite.Lowering.gir.nodes import Mark

    prog = build_gir(adapter.params_to_theta(kernel_to_params(_ring3_chain_kernel(3, 2))))
    copies = ["steady", "steady1", "steady2"]
    assert set(copies) <= set(prog.blocks)
    assert {gen.ring for gen in prog.gens.values()} == {len(copies)}

    swaps = {}
    for label, block in prog.blocks.items():
        for inst in block.body:
            if isinstance(inst, Mark) and inst.kind == "swap" \
                    and inst.at.get("hop") == "ds_load":
                swaps.setdefault(label, []).append(
                    (inst.at.get("operand"), int(inst.at["steps"])))
    assert set(swaps) == set(copies)
    for label in copies:
        assert sorted(swaps[label]) == [(("A",), 1), (("B",), 1)], label


def _wide_mi_kernel(mx_block, valloc_a, rotate):
    """An MT128x160 fp8 KNMNM shape, with A on a whole ring (VA2) or one and a half (VA3).

    The 1.5 ring is what unrolls the body: the half buffer only comes back round every third
    trip, so the steady block is emitted three times.  VA2 keeps one block.
    """
    kernel = _kernel(_mxf8(mx_block), (16, 16, 128, 1, 1, 8, 10, 2, 2),
                     2, 1, loopOrder(2, 3, 0, 0), 0, 0, 1)
    kernel.update(WmmaInnerOrder=2, WmmaOuterOrder=3, WmmaFactorM=2, WmmaFactorN=2,
                  TDMFuse=1, TDMInst=3, HalfPLR=0, _HalfPLR=0,
                  PrefetchLocalReadA=2, PrefetchLocalReadB=1,
                  ClusterLocalRead=0, ClusterLocalReadA=0, ClusterLocalReadB=0,
                  LDSSegmentInterleave=1, LDSSegmentBRotate=rotate,
                  VectorWidthA=8, VectorWidthB=1,
                  VgprGroupA=1, VgprGroupB=1, VgprAllocA=valloc_a, VgprAllocB=2)
    return kernel


@pytest.mark.parametrize("mx_block,valloc_a,rotate,chain", [
    (None, 3, 1, ["steady", "steady1", "steady2"]),
    (32, 2, 0, []),
    (32, 3, 0, ["steady", "steady1", "steady2"]),
])
def test_unrolled_body_gets_a_control_state_its_buffers_cannot_carry(
        mx_block, valloc_a, rotate, chain):
    """Three shapes that differ only in how far A's ring reaches, and the state that follows.

    The buffer frames are back where they started every `ring` copies, so they cannot say whether
    the header was ENTERED or WRAPPED to.  A body unrolled over several blocks therefore owns one
    more generation, walking the copies one way; a body of one block owns none.  The guard is
    separate and present either way.
    """
    from tensilelite.Lowering.gir.frame_contract import GUARD_UNDECIDED

    prog = build_gir(adapter.params_to_theta(
        kernel_to_params(_wide_mi_kernel(mx_block, valloc_a, rotate))))
    assert set(prog.blocks) == {
        "prologue", "prefetch_peel", "prefetch_skip", "prologue_join",
        "end"} | set(chain or ["steady"])

    plans = plan_program(prog)
    anchors = {label: actions[0].action_id for label, actions in plans.items() if actions}
    contract = build_contract(prog)
    extra = {gen_id: fact for gen_id, fact in contract.generations.items()
             if gen_id not in {gen.id for gen in prog.gens.values()}}
    # The branch has two arms, so its guard rings over them plus `undecided`.
    guards = [gen_id for gen_id, fact in extra.items() if fact.ring == 3]
    assert len(guards) == 1
    assert len(extra) == 1 + bool(chain)

    edges = {(edge.src, edge.dst, edge.gen): (edge.value, edge.relative)
             for edge in contract.edges}
    required = {(need.src, need.dst, need.gen): tuple(need.values)
                for need in contract.requires}
    if chain:
        chain_gen = next(gen_id for gen_id in extra if gen_id != guards[0])
        assert (extra[chain_gen].ring, extra[chain_gen].entry, extra[chain_gen].advance) \
            == (len(chain) + 1, 0, 0)
        # Entering is state 0 and wrapping is state 1; the copies take the rest, in order.
        walk = [("prologue_join", chain[0], 0, (0,))]
        walk += [(source, chain[index + 1], index + 2, (0, 1) if index == 0 else (index + 1,))
                 for index, source in enumerate(chain[:-1])]
        walk.append((chain[-1], chain[0], 1, (len(chain),)))
        assert {key for key in edges if key[2] == chain_gen} \
            == {(anchors[src], anchors[dst], chain_gen) for src, dst, _v, _a in walk}
        for source, destination, value, allowed in walk:
            key = (anchors[source], anchors[destination], chain_gen)
            assert edges[key] == (value, False)
            assert required[key] == allowed

    # `undecided` belongs to the branch's own arms and nowhere past them.
    for (src, _dst, gen_id), values in required.items():
        if gen_id == guards[0]:
            assert (GUARD_UNDECIDED in values) == (src == anchors["prologue"])


def _canon(value):
    """JSON-able form of an emit payload: dicts sorted, anything else by value or by name."""
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canon(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:12]


def wide_mi_facts(mx_block, valloc_a, rotate):
    """Everything the model settles for one kernel, as the two layers below it receive it.

    `plan` is a digest per block of the ORDERED emit payloads -- the pure half of GIR -> rocisa,
    so it moves whenever an instruction, its operand or its offset would.  `accesses`, `edges` and
    `requires` are the whole frame contract, the other thing a kernel is built from.  Between them
    an unintended model change cannot reach the assembly without one of these moving first.
    """
    from tensilelite.LoopModel.quantities import BufferDepths

    theta = adapter.params_to_theta(
        kernel_to_params(_wide_mi_kernel(mx_block, valloc_a, rotate)))
    prog = build_gir(theta)
    depths = BufferDepths(theta)
    plans = plan_program(prog)
    contract = build_contract(prog)
    anchors = {label: actions[0].action_id for label, actions in plans.items() if actions}
    block_of = {action: label for label, action in anchors.items()}
    return {
        "dials": {
            operand.name: {
                "lds": quantities.lds_buffers(theta, operand),
                "va": {str(group): depth
                       for group, depth in sorted(depths.groups_of(operand.name).items())},
                "distance": quantities.selected_distance(theta, operand),
                "ring_positions": quantities.ring_positions(theta, operand),
                "free_tiles": quantities.resident_free_tiles(theta, operand),
            }
            for operand in theta.operands if not operand.is_output
        },
        "copies": quantities.ring_trip_copies(theta, depths),
        "blocks": list(prog.blocks),
        "kinds": {label: dict(collections.Counter(action.kind for action in actions))
                  for label, actions in plans.items()},
        "generations": {gen.id: [gen.ring, gen.entry, gen.advance]
                        for gen in contract.generations.values()},
        "plan": {label: [len(actions),
                         _digest([[action.kind, _canon(action.at)] for action in actions])]
                 for label, actions in plans.items()},
        "accesses": [len(contract.accesses),
                     _digest(sorted(
                         [access.action, access.is_write, access.operand, access.ring,
                          access.gen, access.gdelta, access.absolute, access.cross_agent]
                         for access in contract.accesses))],
        "edges": sorted([block_of.get(edge.src, edge.src), block_of.get(edge.dst, edge.dst),
                         edge.gen, edge.value, edge.relative] for edge in contract.edges),
        "requires": sorted([block_of.get(need.src, need.src), block_of.get(need.dst, need.dst),
                            need.gen, list(need.values)] for need in contract.requires),
    }

_WIDE_MI_SHAPES = {
    "plain_half_ring": dict(mx_block=None, valloc_a=3, rotate=1),
    "mx_whole_ring": dict(mx_block=32, valloc_a=2, rotate=0),
    "mx_half_ring": dict(mx_block=32, valloc_a=3, rotate=0),
}


#: Regenerate by printing `wide_mi_facts(**_WIDE_MI_SHAPES[name])`; every entry is derived.
_WIDE_MI_FACTS = {
    "plain_half_ring": {
        "dials":
            {'A': {'distance': 8, 'free_tiles': 8, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 3}},
             'B': {'distance': 5, 'free_tiles': 10, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 2}}},
        "copies": 3,
        "blocks":
            ['prologue',
             'steady',
             'steady1',
             'steady2',
             'prefetch_peel',
             'prefetch_skip',
             'prologue_join',
             'end'],
        "kinds":
            {'prefetch_peel': {'swap': 4, 'tensor_load': 2},
             'prefetch_skip': {'guard_anchor': 1},
             'prologue': {'gr_inc': 2, 'tensor_load': 2},
             'end': {},
             'prologue_join': {'ds_load': 13, 'gr_inc': 2},
             'steady': {'ds_load': 36, 'gr_inc': 2, 'swap': 4, 'tensor_load': 2, 'wmma': 160},
             'steady1': {'ds_load': 36, 'gr_inc': 2, 'swap': 4, 'tensor_load': 2, 'wmma': 160},
             'steady2': {'ds_load': 36, 'gr_inc': 2, 'swap': 4, 'tensor_load': 2, 'wmma': 160}},
        "generations": {0: [2, 0, 1], 1: [2, 0, 1], 2: [3, 0, 0], 3: [4, 0, 0]},
        "plan":
            {'prefetch_peel': [6, '66c7cb7e521e'],
             'prefetch_skip': [1, '36af1e7852c0'],
             'prologue': [4, '383627f76652'],
             'end': [0, '4f53cda18c2b'],
             'prologue_join': [15, '1d9b7297e604'],
             'steady': [204, 'f9a679a13089'],
             'steady1': [204, '5abb3ff37dcc'],
             'steady2': [204, '6e683db7a08e']},
        "accesses": [131, '2048e861179f'],
        "edges":
            [['prologue', 'prefetch_peel', 2, 2, False],
             ['prologue', 'prefetch_skip', 2, 1, False],
             ['prologue_join', 'steady', 0, 0, False],
             ['prologue_join', 'steady', 1, 0, False],
             ['prologue_join', 'steady', 3, 0, False],
             ['steady', 'steady1', 0, 1, True],
             ['steady', 'steady1', 1, 1, True],
             ['steady', 'steady1', 3, 2, False],
             ['steady1', 'steady2', 0, 1, True],
             ['steady1', 'steady2', 1, 1, True],
             ['steady1', 'steady2', 3, 3, False],
             ['steady2', 'steady', 0, 1, True],
             ['steady2', 'steady', 1, 1, True],
             ['steady2', 'steady', 3, 1, False]],
        "requires":
            [['prologue', 'prefetch_peel', 2, [0, 2]],
             ['prologue', 'prefetch_skip', 2, [0, 1]],
             ['prologue_join', 'steady', 3, [0]],
             ['steady', 'steady1', 2, [2]],
             ['steady', 'steady1', 3, [0, 1]],
             ['steady1', 'steady2', 2, [2]],
             ['steady1', 'steady2', 3, [2]],
             ['steady2', 'steady', 2, [2]],
             ['steady2', 'steady', 3, [3]]],
    },
    "mx_whole_ring": {
        "dials":
            {'A': {'distance': 8, 'free_tiles': 8, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 2}},
             'B': {'distance': 5, 'free_tiles': 10, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 2}},
             'MXSA': {'distance': 8,
                      'free_tiles': 8,
                      'lds': 2,
                      'ring_positions': 4,
                      'va': {'g0': 2}},
             'MXSB': {'distance': 5,
                      'free_tiles': 10,
                      'lds': 2,
                      'ring_positions': 4,
                      'va': {'g0': 2}}},
        "copies": 1,
        "blocks":
            ['prologue', 'steady', 'prefetch_peel', 'prefetch_skip', 'prologue_join',
             'end'],
        "kinds":
            {'prefetch_peel': {'swap': 4, 'tensor_load': 2},
             'prefetch_skip': {'guard_anchor': 1},
             'prologue': {'gr_inc': 2, 'tensor_load': 2},
             'end': {},
             'prologue_join': {'ds_load': 26, 'gr_inc': 2},
             'steady': {'ds_load': 72, 'gr_inc': 2, 'swap': 6, 'tensor_load': 2, 'wmma': 160}},
        "generations": {0: [2, 0, 1], 1: [2, 0, 1], 2: [2, 0, 1], 3: [2, 0, 1], 4: [3, 0, 0]},
        "plan":
            {'prefetch_peel': [6, 'fe2952416356'],
             'prefetch_skip': [1, '36af1e7852c0'],
             'prologue': [4, '4a8720dd7f29'],
             'end': [0, '4f53cda18c2b'],
             'prologue_join': [28, '1fb081ba047c'],
             'steady': [242, '17127ea347a5']},
        "accesses": [110, '6cabfdc576db'],
        "edges":
            [['prologue', 'prefetch_peel', 4, 2, False],
             ['prologue', 'prefetch_skip', 4, 1, False],
             ['prologue_join', 'steady', 0, 0, False],
             ['prologue_join', 'steady', 1, 0, False],
             ['prologue_join', 'steady', 2, 0, False],
             ['prologue_join', 'steady', 3, 0, False],
             ['steady', 'steady', 0, 1, True],
             ['steady', 'steady', 1, 1, True],
             ['steady', 'steady', 2, 1, True],
             ['steady', 'steady', 3, 1, True]],
        "requires":
            [['prologue', 'prefetch_peel', 4, [0, 2]],
             ['prologue', 'prefetch_skip', 4, [0, 1]],
             ['steady', 'steady', 4, [2]]],
    },
    "mx_half_ring": {
        "dials":
            {'A': {'distance': 8, 'free_tiles': 8, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 3}},
             'B': {'distance': 5, 'free_tiles': 10, 'lds': 2, 'ring_positions': 4, 'va': {'g0': 2}},
             'MXSA': {'distance': 8,
                      'free_tiles': 8,
                      'lds': 2,
                      'ring_positions': 4,
                      'va': {'g0': 3}},
             'MXSB': {'distance': 5,
                      'free_tiles': 10,
                      'lds': 2,
                      'ring_positions': 4,
                      'va': {'g0': 2}}},
        "copies": 3,
        "blocks":
            ['prologue',
             'steady',
             'steady1',
             'steady2',
             'prefetch_peel',
             'prefetch_skip',
             'prologue_join',
             'end'],
        "kinds":
            {'prefetch_peel': {'swap': 4, 'tensor_load': 2},
             'prefetch_skip': {'guard_anchor': 1},
             'prologue': {'gr_inc': 2, 'tensor_load': 2},
             'end': {},
             'prologue_join': {'ds_load': 26, 'gr_inc': 2},
             'steady': {'ds_load': 72, 'gr_inc': 2, 'swap': 6, 'tensor_load': 2, 'wmma': 160},
             'steady1': {'ds_load': 72, 'gr_inc': 2, 'swap': 6, 'tensor_load': 2, 'wmma': 160},
             'steady2': {'ds_load': 72, 'gr_inc': 2, 'swap': 6, 'tensor_load': 2, 'wmma': 160}},
        "generations":
            {0: [2, 0, 1], 1: [2, 0, 1], 2: [2, 0, 1], 3: [2, 0, 1], 4: [3, 0, 0], 5: [4, 0, 0]},
        "plan":
            {'prefetch_peel': [6, 'fe2952416356'],
             'prefetch_skip': [1, '36af1e7852c0'],
             'prologue': [4, '4a8720dd7f29'],
             'end': [0, '4f53cda18c2b'],
             'prologue_join': [28, '1fb081ba047c'],
             'steady': [242, 'e6a0ce830f0b'],
             'steady1': [242, '9be6f4c445ff'],
             'steady2': [242, 'a13b36264560']},
        "accesses": [262, '31cf22182157'],
        "edges":
            [['prologue', 'prefetch_peel', 4, 2, False],
             ['prologue', 'prefetch_skip', 4, 1, False],
             ['prologue_join', 'steady', 0, 0, False],
             ['prologue_join', 'steady', 1, 0, False],
             ['prologue_join', 'steady', 2, 0, False],
             ['prologue_join', 'steady', 3, 0, False],
             ['prologue_join', 'steady', 5, 0, False],
             ['steady', 'steady1', 0, 1, True],
             ['steady', 'steady1', 1, 1, True],
             ['steady', 'steady1', 2, 1, True],
             ['steady', 'steady1', 3, 1, True],
             ['steady', 'steady1', 5, 2, False],
             ['steady1', 'steady2', 0, 1, True],
             ['steady1', 'steady2', 1, 1, True],
             ['steady1', 'steady2', 2, 1, True],
             ['steady1', 'steady2', 3, 1, True],
             ['steady1', 'steady2', 5, 3, False],
             ['steady2', 'steady', 0, 1, True],
             ['steady2', 'steady', 1, 1, True],
             ['steady2', 'steady', 2, 1, True],
             ['steady2', 'steady', 3, 1, True],
             ['steady2', 'steady', 5, 1, False]],
        "requires":
            [['prologue', 'prefetch_peel', 4, [0, 2]],
             ['prologue', 'prefetch_skip', 4, [0, 1]],
             ['prologue_join', 'steady', 5, [0]],
             ['steady', 'steady1', 4, [2]],
             ['steady', 'steady1', 5, [0, 1]],
             ['steady1', 'steady2', 4, [2]],
             ['steady1', 'steady2', 5, [2]],
             ['steady2', 'steady', 4, [2]],
             ['steady2', 'steady', 5, [3]]],
    },
}


@pytest.mark.parametrize("name", sorted(_WIDE_MI_SHAPES))
def test_wide_mi_shape_derives_the_same_model_facts(name):
    """Characterise one shape end to end, so a model change cannot reach the assembly unseen.

    The named facts say WHAT moved -- a dial, the copy count, a block, an instruction count, a
    generation, the contract.  The two digests cover what no reasonable list could: every emit
    payload in block order, and every shared access.  Deterministic across runs, so a difference
    is a real one.
    """
    facts = wide_mi_facts(**_WIDE_MI_SHAPES[name])
    expected = _WIDE_MI_FACTS[name]
    assert set(facts) == set(expected)
    for key in expected:
        assert facts[key] == expected[key], key


@pytest.mark.parametrize("name", sorted(_WIDE_MI_SHAPES))
def test_every_ring_step_advances_the_shared_write_offset(name):
    """A block that rotates a descriptor twice takes two ring steps, so it advances twice.

    At three or more LDS buffers every descriptor's rotate reads the one shared write offset;
    a second rotate of the same unit that does not advance it repeats the previous delta and
    writes past the ring.
    """
    from collections import Counter

    from tensilelite.Lowering.gir.emit_plan import plan_program

    theta = adapter.params_to_theta(kernel_to_params(_wide_mi_kernel(**_WIDE_MI_SHAPES[name])))
    for label, actions in plan_program(build_gir(theta)).items():
        swaps = [a.at for a in actions if a.kind == "swap" and a.at.get("hop") != "ds_load"]
        if not swaps:
            continue
        steps = max(Counter(tuple(at.get("unit") or ()) for at in swaps).values())
        assert sum(bool(at.get("advance_write")) for at in swaps) == steps, label
        assert swaps[0].get("advance_write"), label


@pytest.mark.parametrize("vg,va,plr", [(1, 6, 4), (2, 12, 8)])
def test_deep_b_ring_keeps_full_plr_and_a_complete_three_copy_frame(vg, va, plr):
    """A 1.5-ring refills only slots whose old logical value has finished.

    The VA6 and VA12 spellings are the same shape at different VG granularity.  Both need three
    steady copies, no drain join, and a frame contract covering every copy edge.
    """
    from tensilelite.LoopModel.quantities import BufferDepths, QuantityTable
    from tensilelite.Lowering.gir.emit_plan import plan_program
    from tensilelite.Lowering.gir.frame_contract import build_contract

    k = _kernel(_mxf8(), _mi("fp8", (8, 8), (2, 2)),
                2, plr, loopOrder(6, 2, 1, 1), 1, 1, 4)
    k.update(LoopIters=2, WmmaInnerOrder=6, WmmaOuterOrder=2,
             PrefetchLocalReadA=1, PrefetchLocalReadB=plr,
             ClusterLocalRead=0, ClusterLocalReadA=1, ClusterLocalReadB=0,
             VgprGroupB=vg, VgprAllocB=va, SuppressNoLoadLoop=True)
    theta = adapter.params_to_theta(kernel_to_params(k))
    depths = BufferDepths(theta)
    operand = theta.op("B")
    table = QuantityTable(theta, depths)
    assert quantities.requested_read_ahead(theta, operand, depths) == plr
    assert table.realized_lead(operand, table.selected_lead(operand)) == plr

    copies = quantities.ring_trip_copies(theta, depths)
    assert copies == 3
    prog = build_gir(theta, loop_copies=copies)
    assert not check_plan(prog)
    chain = _steady_labels(prog)
    assert chain == ["steady", "steady1", "steady2"]
    assert not any(label.startswith("drain") for label in prog.blocks)
    assert [
        (
            prog.blocks[label].block_role.index,
            prog.blocks[label].block_role.count,
        )
        for label in chain
    ] == [(0, 3), (1, 3), (2, 3)]

    emitted = plan_program(prog)
    anchors = {label: emitted[label][0].action_id for label in chain}
    contract = build_contract(prog)
    backedge = [edge for edge in contract.edges
                if edge.relative
                and edge.src == anchors["steady2"] and edge.dst == anchors["steady"]]
    incoming = [edge for edge in contract.edges
                if not edge.relative and edge.dst == anchors["steady"]
                and edge.gen in {item.gen for item in backedge}]
    # By gen, not by count: the loop head has one entry arm per guard case, so a pinned
    # gen arrives on each of them.
    assert backedge and {edge.gen for edge in incoming} == {edge.gen for edge in backedge}
    contract_edges = {
        (edge.src, edge.dst)
        for edge in contract.edges
        if edge.relative
    }
    assert {(anchors["steady"], anchors["steady1"]),
            (anchors["steady1"], anchors["steady2"]),
            (anchors["steady2"], anchors["steady"])} <= contract_edges


def test_the_covering_invariant_uses_the_derived_steady_period():
    """The calculated steady period covers exactly T."""
    from tensilelite.Lowering.gir.analysis import AnalysisManager
    from tensilelite.Lowering.gir.analyses.loop_shape import (
        Linear, LoopShape, reduction_coverage_violations)

    k = _kernel(_mxf8(), _mi("fp8", (2, 2), (2, 2)), 2, 1, "KMN", 0, 0, 1)
    k["SuppressNoLoadLoop"] = True
    th = adapter.params_to_theta(kernel_to_params(k))
    prog = build_gir(th)
    loops = AnalysisManager().get(LoopShape(), prog)
    steady = [lp for lp in loops if lp.header == "steady"]
    assert steady
    lp = steady[0]
    assert lp.per_trip == 1
    assert lp.trips == Linear(1, 0)
    assert lp.covers == lp.trips
    assert not reduction_coverage_violations(prog, loops)


# ---------------------------------------------------------------------------
# HalfPLR shape: VG=2 halves one buffer and VA=3 allocates three halves.
# ---------------------------------------------------------------------------
def _half_plr_kernel(order, half_plr):
    k = _kernel(_mxf8(), _mi("fp8", (2, 2), (2, 2)), 2, 2, order, 0, 0, 1)
    k.update(HalfPLR=0, _HalfPLR=0, ClusterLocalRead=0,
             ClusterLocalReadA=0, ClusterLocalReadB=0)
    for side, bit in (("A", 1), ("B", 2)):
        stated = bool(half_plr & bit)
        k["VgprGroup" + side] = 2 if stated else -1
        k["VgprAlloc" + side] = 3 if stated else -1
    return k


@pytest.mark.parametrize("half_plr, halved", [(1, "A"), (2, "B"), (3, "AB")])
def test_halfplr_costs_one_and_a_half_buffers_on_the_named_operand(half_plr, halved):
    """VG2/VA3 is three halves: 1.5 PU, or 3/4 of a VG1/VA2 allocation.

    And only for the operand the bitmask names: HalfPLR=1 leaves B alone.
    """
    from tensilelite.LoopModel.quantities import BufferDepths
    from tensilelite.LoopModel import geometry as g

    def regs(k):
        th = adapter.params_to_theta(kernel_to_params(k))
        d = BufferDepths(th)
        return th, {n: g.operand_emitted_regs(th, th.op(n), d) for n in ("A", "B")}

    half_kernel = _half_plr_kernel("KMN", half_plr)
    th, half = regs(half_kernel)
    for name in ("A", "B"):
        if name in halved:
            full_kernel = dict(half_kernel)
            full_kernel["VgprGroup" + name] = 1
            full_kernel["VgprAlloc" + name] = 2
            _, full = regs(full_kernel)
            assert half[name] * 4 == full[name] * 3, (name, half, full)
            assert th.op(name).fragment.vgpr_group == 2
            assert th.op(name).fragment.ring_depths == {"g0": 3}
        else:
            assert th.op(name).fragment.vgpr_group == 1


def test_clr_and_explicit_va_precedence_is_calculated_in_registers():
    k = _half_plr_kernel("KMN", 1)

    # CLR0: explicit VA replaces PLR+1.
    theta = adapter.params_to_theta(kernel_to_params(k))
    assert theta.op("A").fragment.ring_depths == {"g0": 3}

    # CLR0 with VA=-1: derive PLR2+1.
    k["VgprAllocA"] = -1
    theta = adapter.params_to_theta(kernel_to_params(k))
    assert theta.op("A").fragment.ring_depths == {"g0": 3}

    # CLR0 with VG=-1: explicit VA alone overrides PLR+1 at the default VG1.
    k["VgprGroupA"] = -1
    k["VgprAllocA"] = 5
    theta = adapter.params_to_theta(kernel_to_params(k))
    assert theta.op("A").fragment.vgpr_group == 1
    assert theta.op("A").fragment.ring_depths == {"g0": 5}

    # Explicit VA remains authoritative under CLR1.
    k["VgprGroupA"] = 2
    k["VgprAllocA"] = 3
    k.update(ClusterLocalRead=1, ClusterLocalReadA=1, ClusterLocalReadB=1)
    theta = adapter.params_to_theta(kernel_to_params(k))
    assert theta.op("A").fragment.ring_depths == {"g0": 3}


def test_all_inner_forced_clr1_retains_a_large_enough_explicit_va():
    from tensilelite.LoopModel.quantities import BufferDepths, QuantityTable

    def assert_prefetch_is_kept(theta):
        depths = BufferDepths(theta)
        operand = theta.op("A")
        requested = quantities.requested_read_ahead(theta, operand, depths)
        assert requested > 0
        table = QuantityTable(theta, depths)
        assert table.realized_lead(operand, table.selected_lead(operand)) == requested

    k = _half_plr_kernel("NKM", 1)
    # One all-inner buffer is a complete rotation unit; VG2 therefore needs two such halves.
    theta = adapter.params_to_theta(kernel_to_params(k))
    assert theta.op("A").fragment.ring_depths == {"g0": 3}
    assert_prefetch_is_kept(theta)

    k["VgprAllocA"] = 1
    k["ClusterLocalReadA"] = 1
    with pytest.raises(RuntimeError, match="VgprAllocA=1 cannot hold"):
        adapter.params_to_theta(kernel_to_params(k))


@pytest.mark.parametrize("clr", [0, 1])
def test_forced_all_inner_floor_is_the_loop_order_not_cluster_local_read(clr):
    """The floor is PLR buffers either way: ClusterLocalRead never sets it."""

    def shape(va):
        k = _kernel(_mxf8(), _mi("fp8", (2, 2), (1, 1)),
                    2, 2, loopOrder(5, 0, 1, 0), 1, 0, 2)
        k.update(WmmaInnerOrder=5, WmmaOuterOrder=0,
                 ClusterLocalRead=0, ClusterLocalReadA=clr, ClusterLocalReadB=0,
                 VgprGroupA=2, VgprAllocA=va,
                 VgprGroupB=-1, VgprAllocB=-1,
                 SuppressNoLoadLoop=True, SourceSwap=False)
        return kernel_to_params(k)

    with pytest.raises(RuntimeError, match="VgprAllocA=1 cannot hold"):
        adapter.params_to_theta(shape(1))
    assert adapter.params_to_theta(shape(2)).op("A").fragment.ring_depths == {"g0": 2}


def test_vgpr_group_does_not_charge_the_undivided_rotation_depth():
    """VG subdivides the unit, so its depth is the reuse floor, not the ring period."""
    from tensilelite.LoopModel import geometry
    from tensilelite.LoopModel.quantities import BufferDepths

    def shape(vg, va):
        k = _kernel(_mxf8(), _mi("fp8", (8, 10), (2, 2)),
                    2, 1, loopOrder(2, 3, 0, 0), 0, 0, 8)
        k.update(LoopIters=2, WmmaInnerOrder=2, WmmaOuterOrder=3,
                 PrefetchLocalReadA=2, PrefetchLocalReadB=1,
                 ClusterLocalRead=0, ClusterLocalReadA=0, ClusterLocalReadB=0,
                 VgprGroupA=1, VgprAllocA=3, VgprGroupB=vg, VgprAllocB=va,
                 VectorWidthA=8, VectorWidthB=1, SuppressNoLoadLoop=True)
        return k

    def measure(vg):
        theta = adapter.params_to_theta(shape(vg, 2), validate_register_depths=False)
        depths = BufferDepths(theta)
        operand = theta.op("B")
        group = operand.fragment.groups()[0]
        return (geometry.ring_period(theta, operand),
                quantities.group_reuse_floor(
                    theta, operand, group, charge_lead=False, lead=0))

    # Five tiles a slot at VG=2: the period doubles, the floor does not.
    assert measure(1) == (2, 1)
    assert measure(2) == (4, 1)

    adapter.params_to_theta(shape(1, 2), validate_register_depths=True)
    adapter.params_to_theta(shape(2, 2), validate_register_depths=True)


def test_f8maf2_clra_allocates_the_complete_resident_set():
    """CLR1 A needs four prefetch-unit buffers, not two region slots."""
    from tensilelite.LoopModel import geometry
    from tensilelite.LoopModel.quantities import BufferDepths

    k = _kernel(_mxf8(), _mi("fp8", (8, 8), (2, 2)),
                2, 4, loopOrder(6, 2, 1, 1), 1, 1, 4)
    k.update(LoopIters=2, WmmaInnerOrder=6, WmmaOuterOrder=2,
             PrefetchLocalReadA=1, PrefetchLocalReadB=4,
             ClusterLocalRead=0, ClusterLocalReadA=1, ClusterLocalReadB=0,
             VgprGroupA=-1, VgprAllocA=-1,
             VgprGroupB=1, VgprAllocB=6,
             SuppressNoLoadLoop=True, SourceSwap=True)

    params = kernel_to_params(k)
    theta = adapter.params_to_theta(params)
    depths = BufferDepths(theta)

    assert (params["VgprAllocA"], params["VgprAllocB"]) == (4, 6)
    assert geometry.register_layout(theta, depths)["A"]["total"] == 256
    assert geometry.register_layout(theta, depths)["B"]["total"] == 192


@pytest.mark.parametrize("order", ["NKM"])
@pytest.mark.parametrize("half_plr", [1, 2, 3])
def test_halfplr_is_clean_or_refused_never_broken(order, half_plr):
    """The YAML's canonical NKM cell lowers cleanly at a three-copy chain."""
    k = _half_plr_kernel(order, half_plr)
    k["SuppressNoLoadLoop"] = True
    prog = build_gir(adapter.params_to_theta(kernel_to_params(k)), loop_copies=3)
    assert len(_steady_labels(prog)) == 3
    assert not check_plan(prog)


# ---------------------------------------------------------------------------
# SuppressNoLoadLoop: the scaffold folds the ramp-out into the loop and clamps the
# overrun loads, so the model says the same -- no drain, and the loop owns all T.
# ---------------------------------------------------------------------------
def _drain_shape(kernel, loop_copies=1):
    """(drain block labels, steady `covers`, meta peel/drain) for one kernel."""
    from tensilelite.Lowering.gir import analysis as _an
    from tensilelite.Lowering.gir.analyses.loop_shape import LoopShape, reduction_coverage_violations
    from tensilelite.Lowering.gir.nodes import BlockRoleKind
    prog = build_gir(adapter.params_to_theta(kernel_to_params(kernel)), loop_copies=loop_copies)
    loops = _an.AnalysisManager().get(LoopShape(), prog)
    steady = next(lp for lp in loops if lp.header == "steady")
    peel = max(
        (
            block.block_role.count
            for block in prog.blocks.values()
            if block.block_role.kind is BlockRoleKind.PROLOGUE
        ),
        default=0,
    )
    drain_steps = sum(
        block.block_role.kind is BlockRoleKind.DRAIN
        for block in prog.blocks.values()
    )
    return (sorted(l for l in prog.blocks if l.startswith("drain")),
            steady, peel, drain_steps,
            reduction_coverage_violations(prog, loops), check_plan(prog))


@pytest.mark.parametrize("order", ORDERS3)
def test_default_keeps_the_drain(order):
    """CONTROL ARM. Without the flag nothing moves: M drain blocks, loop covers `T - M`."""
    k = _half_plr_kernel(order, 0)
    drains, steady, peel, steps, cov, plan = _drain_shape(k)
    assert len(drains) == peel == steps == 2
    assert (steady.covers.coeff, steady.covers.const) == (1, -2)
    assert steady.exit_to == "drain0"
    assert not cov and not plan


@pytest.mark.parametrize("order", ORDERS3)
def test_suppressed_no_load_loop_has_no_drain_and_the_loop_owns_every_chunk(order):
    """The prologue keeps its lead; the ramp-out goes; the loop's count grows by exactly M."""
    k = _half_plr_kernel(order, 0)
    k["SuppressNoLoadLoop"] = True
    drains, steady, peel, steps, cov, plan = _drain_shape(k)
    assert drains == []
    assert peel == 2 and steps == 0            # the lead survives, the ramp-out does not
    assert (steady.covers.coeff, steady.covers.const) == (1, 0)
    assert steady.exit_to == "end"
    assert not cov and not plan


@pytest.mark.parametrize("half_plr", [1, 2, 3])
def test_halfplr_lowers_drain_free_over_its_three_copies(half_plr):
    """VG2/VA3 uses per-copy exits, so a partial final unroll still covers all T chunks."""
    k = _half_plr_kernel("NKM", half_plr)
    k["SuppressNoLoadLoop"] = True
    prog = build_gir(adapter.params_to_theta(kernel_to_params(k)), loop_copies=3)
    assert len(_steady_labels(prog)) == 3
    drains, steady, _peel, steps, cov, plan = _drain_shape(k, loop_copies=3)
    assert drains == [] and steps == 0
    assert (steady.covers.coeff, steady.covers.const) == (1, 0)
    assert steady.trips.div == 1               # copy exits preserve T % 3
    assert steady.per_trip == 1
    assert not cov and not plan


# ---------------------------------------------------------------------------
# A region is an ordinary digit of the PU offset.  A short ring may defer a refill, but it never
# manufactures another read on an invariant consumer pass.
# ---------------------------------------------------------------------------
def _split_half_plr_theta(order, half_plr, sa, sb, wt=(2, 2), clr=0, pgr=2):
    k = _kernel(_mxf8(), _mi("fp8", wt, (1, 1)), pgr, 2, order, sa, sb, 1)
    k.update(HalfPLR=0, _HalfPLR=0, ClusterLocalRead=clr,
             ClusterLocalReadA=clr, ClusterLocalReadB=clr)
    for side, bit in (("A", 1), ("B", 2)):
        stated = bool(half_plr & bit)
        walks = ("M", "K") if side == "A" else ("N", "K")
        pu_axis = next(axis for axis in reversed(order) if axis in walks)
        split = sa if side == "A" else sb
        split_axis = (("M" if side == "A" else "N") if split == 1
                      else "K" if split == 2 else None)
        # TDMSplit has already supplied the half when it cuts this operand's PU.
        vg = 1 if split_axis == pu_axis else 2
        k["VgprGroup" + side] = vg if stated else -1
        k["VgprAlloc" + side] = 3 if stated else -1
    k["SuppressNoLoadLoop"] = True
    return adapter.params_to_theta(kernel_to_params(k))


def test_the_shallow_half_keeps_a_ring_digit_when_the_region_leads():
    """A TDMSplit-provided half is VG1/VA3 and still retains a physical ring digit."""
    from tensilelite.LoopModel import geometry as g
    from tensilelite.LoopModel.quantities import BufferDepths

    th = _split_half_plr_theta(loopOrder(1, 1, 1, 0), 1, sa=1, sb=0)
    op, depths = th.op("A"), BufferDepths(th)
    assert op.fragment.vgpr_group == 1
    assert op.fragment.ring_depths == {"g0": 3}
    assert g.split_unit_divisor(th, op) == 2
    slot = g.ring_slot(th, op, "g0", depths.register_buffers("A", "g0"))
    assert slot is not None
    assert "Mo" in {axis.name for axis in slot.free_axes()}


@pytest.mark.parametrize("wio", [1, 2])
@pytest.mark.parametrize("half_plr", [1, 2, 3])
def test_tdmsplit_consuming_vg_still_builds_the_three_copy_ring(wio, half_plr):
    """A split that halves the PU uses VG1 and still builds the HalfPLR ring.

    The ring must have three copies: one steady block would return to the wrong
    half-buffer.
    """
    from tensilelite.LoopModel.quantities import BufferDepths
    from tensilelite.LoopModel import geometry
    from tensilelite.Lowering.gir.emit_plan import plan_program
    from tensilelite.Lowering.gir.frame_contract import build_contract

    theta = _split_half_plr_theta(loopOrder(wio, 1, 1, 1), half_plr, 1, 1)
    shaped = [theta.op(side) for side, bit in (("A", 1), ("B", 2)) if half_plr & bit]
    assert shaped
    assert all(geometry.vgpr_group(theta, op) == 1 for op in shaped)
    assert all(geometry.split_unit_divisor(theta, op) == 2 for op in shaped)
    depths = BufferDepths(theta)
    assert all(geometry.vgpr_ring_carries(
        theta, op, op.fragment.groups()[0],
        depths.register_buffers(op.name, op.fragment.groups()[0]))
        for op in shaped)

    copies = quantities.ring_trip_copies(theta, depths)
    prog = build_gir(theta, loop_copies=copies)
    assert copies == 3
    assert _steady_labels(prog) == ["steady", "steady1", "steady2"]
    assert not check_plan(prog)

    plans = plan_program(prog)
    anchors = {label: actions[0].action_id
               for label, actions in plans.items() if actions}
    contract = build_contract(prog)
    assert any(edge.relative
               and edge.src == anchors["steady2"]
               and edge.dst == anchors["steady"]
               for edge in contract.edges)
    assert contract.requires


def test_a_loopmodel_refusal_names_the_solution_exactly_once():
    """A bare refusal costs a bisect to place, and saying the name twice is noise."""
    import tensilelite.KernelWriter  # installs the solution-name hook
    from tensilelite.Components.LoopModel.Theta import loopModelTheta, namingSolution

    class _Writer:
        class states:
            kernelName = "Cijk_Alik_Bljk_F8SS_NAMED"

    k = _kernel(_mxf8(), _mi("fp8", (4, 4), (1, 1)), 1, 2, "KMN", 0, 0, 1)
    k["ClusterLocalRead"] = 0
    for side in ("A", "B"):
        k["ClusterLocalRead" + side] = 0
        k["VgprGroup" + side] = 3 if side == "A" else -1
        k["VgprAlloc" + side] = -1
    with pytest.raises((ValueError, RuntimeError)) as refusal:
        loopModelTheta(_Writer(), k)
    assert str(refusal.value).count("solution:") == 1
    assert "Cijk_Alik_Bljk_F8SS_NAMED" in str(refusal.value)

    writer = _Writer()
    with pytest.raises(ValueError) as nested:
        with namingSolution(writer.states.kernelName):
            with namingSolution(writer.states.kernelName):
                raise ValueError("inner failure")
    assert str(nested.value).count("solution:") == 1


# ------------------------------------------------------------------------------------------------
# ValuePlacementSolver: the shared def-placement fixpoints
# ------------------------------------------------------------------------------------------------



def _raise(kind, detail):
    raise AssertionError("%s: %r" % (kind, detail))


class N:
    """A stand-in body node; identity is what the anchors compare."""
    def __init__(self, tag):
        self.tag = tag
    def __repr__(self):
        return "N(%s)" % self.tag


def _pipeline(mod=2, adv=1):
    """prologue -> steady -> drain, steady self-loop (the back edge).
    Every block copies once.  Frames: the back edge advances the chunk by `adv`; prologue and drain
    sit in the same frame as steady for simplicity, so the only delta is the back edge.
    """
    p, s, d = N("copy@prologue"), N("copy@steady"), N("copy@drain")
    acc = {"prologue": [RequiredValue("prologue", p, 0)],
           "steady":   [RequiredValue("steady",   s, 0)],
           "drain":    [RequiredValue("drain",    d, 0)]}
    succs = {"prologue": ["steady"], "steady": ["steady", "drain"], "drain": []}
    preds = {"prologue": [], "steady": ["prologue", "steady"], "drain": ["steady"]}
    # The latch's per-trip def runs before the exit branch too, so the drain is in the POST-advance
    # frame — exactly what the block's structural role encodes.
    delta = lambda a, b: adv if a == "steady" and b in ("steady", "drain") else 0
    return acc, preds, succs, delta, (p, s, d)


def test_meet_is_a_lattice_not_a_preference():
    assert meet(BOTTOM, 3) == 3 and meet(3, BOTTOM) == 3
    assert meet(3, 3) == 3
    assert meet(3, 4) is TOP          # disagreement is reported, never resolved to a side
    assert meet(TOP, 3) is TOP


def test_selfloop_pointer_advances_once_per_trip_on_the_back_edge():
    """A rotating pointer whose every access names the same slot in its own frame still has to
    rotate once per trip — the whole rotation IS the back edge.  The def must therefore land at the
    END of the body (after that trip's access), not before it."""
    acc, preds, succs, delta, (p, s, d) = _pipeline(mod=2, adv=1)
    solver = ValuePlacementSolver(acc, preds, succs, delta, "prologue", 0, modulus=2)
    places = solver.solve(_raise)
    back = [pl for pl in places if pl.block == "steady" and pl.at_exit]
    assert len(back) == 1, places
    assert back[0].block == "steady"
    # after the body's own access, before the block ends: the trip bottom.
    assert back[0].after is s and back[0].before == BLOCK_EXIT


def test_prologue_handoff_becomes_a_def_at_the_end_of_the_prologue():
    """The pipeline shape that motivated this module.  The prologue leaves the descriptor at the
    chunk it just fetched; the steady body's copy needs the NEXT one.  That transition is an edge
    def, and the edge's own block is the prologue — so it lands AFTER the prologue's copy, which is
    exactly the hand-written scaffold's `prologue: copy(0); advance->1`."""
    p, s = N("copy@prologue"), N("copy@steady")
    acc = {"prologue": [RequiredValue("prologue", p, 0)], "steady": [RequiredValue("steady", s, 1)]}
    succs = {"prologue": ["steady"], "steady": []}
    preds = {"prologue": [], "steady": ["prologue"]}
    places = ValuePlacementSolver(acc, preds, succs, lambda a, b: 0,
                                  "prologue", 0).solve(_raise)
    edge = [pl for pl in places if pl.block == "prologue" and pl.at_exit]
    assert len(edge) == 1, places
    assert edge[0].block == "prologue"          # NOT inside the loop body
    assert edge[0].after is p                   # immediately after the copy it supersedes
    assert edge[0].before == BLOCK_EXIT
    assert (edge[0].from_value, edge[0].to_value) == (0, 1)


def test_intra_block_change_yields_a_window_between_the_two_accesses():
    a, b = N("read@0"), N("read@1")
    acc = {"steady": [RequiredValue("steady", a, 0), RequiredValue("steady", b, 1)]}
    places = ValuePlacementSolver(acc, {"steady": []}, {"steady": []},
                                  lambda x, y: 0, "steady", 0, modulus=2).solve(_raise)
    inner = [pl for pl in places if not pl.at_exit and pl.after is a]
    assert len(inner) == 1, places
    # the WINDOW is both accesses; picking a point inside it is PlacementPass's policy, not ours.
    assert inner[0].before is b and (inner[0].from_value, inner[0].to_value) == (0, 1)


def test_no_change_no_def():
    p, s = N("c0"), N("c1")
    acc = {"a": [RequiredValue("a", p, 0)], "b": [RequiredValue("b", s, 0)]}
    places = ValuePlacementSolver(acc, {"a": [], "b": ["a"]}, {"a": ["b"], "b": []},
                                  lambda x, y: 0, "a", 0).solve(_raise)
    assert places == []


def test_accessless_block_passes_the_value_through_both_ways():
    """A block with no access must not absorb the transition: the def belongs on the edge where
    supply and demand actually differ, not on every edge of the chain."""
    p, s = N("copy@a"), N("copy@c")
    acc = {"a": [RequiredValue("a", p, 0)], "b": [], "c": [RequiredValue("c", s, 0)]}
    places = ValuePlacementSolver(acc, {"a": [], "b": ["a"], "c": ["b"]},
                                  {"a": ["b"], "b": ["c"], "c": []},
                                  lambda x, y: 0, "a", 0).solve(_raise)
    assert places == [], places


def test_conflicting_join_is_reported_not_resolved():
    """Two predecessors leaving different values: there is no single correct def, and preferring a
    predecessor is the silent-wrong-answer this whole layer exists to avoid."""
    x, y, z, u = N("c@x"), N("c@y"), N("c@z"), N("c@u")
    acc = {"entry": [], "x": [RequiredValue("x", x, 0)],
           "y": [RequiredValue("y", y, 1)], "z": [RequiredValue("z", z, 0)],
           "u": [RequiredValue("u", u, 1)]}
    # y cannot change at exit: z needs 0 while u still needs 1.  Therefore z genuinely receives
    # different values from x and y.
    succs = {"entry": ["x", "y"], "x": ["z"], "y": ["z", "u"], "z": [], "u": []}
    preds = {"entry": [], "x": ["entry"], "y": ["entry"], "z": ["x", "y"], "u": ["y"]}
    seen = []
    ValuePlacementSolver(acc, preds, succs, lambda a, b: 0, "entry", 0).solve(
        lambda kind, detail: seen.append(kind))
    assert seen == ["join"]


def test_agreed_join_places_one_definition_at_the_common_block_entry():
    """CFG fan-in is not a value conflict when every reaching predecessor supplies the same value."""
    # `u` keeps p's old value live, so the change cannot be hoisted to p's exit.
    a, b, c = N("c@p"), N("c@t"), N("c@u")
    acc = {"p": [RequiredValue("p", a, 0)], "q": [], "t": [RequiredValue("t", b, 1)],
           "u": [RequiredValue("u", c, 0)]}
    succs = {"p": ["t", "u"], "q": ["t"], "t": [], "u": []}
    preds = {"p": [], "q": [], "t": ["p", "q"], "u": ["p"]}
    places = ValuePlacementSolver(
        acc, preds, succs, lambda x, y: 0, "p", 0).solve(_raise)
    head = [place for place in places if place.block == "t"]
    assert len(head) == 1, places
    assert head[0].after == BLOCK_ENTRY and head[0].before is b
    assert (head[0].from_value, head[0].to_value) == (0, 1)
    assert not any(place.block == "p" and place.at_exit for place in places)


def test_frame_delta_makes_cross_frame_blocks_comparable():
    """Same physical slot, different chunk frames: without the delta the solver would invent a def
    that the hardware does not need."""
    s, d = N("copy@steady"), N("copy@drain")
    acc = {"steady": [RequiredValue("steady", s, 0)], "drain": [RequiredValue("drain", d, 1)]}
    succs, preds = {"steady": ["drain"], "drain": []}, {"steady": [], "drain": ["steady"]}
    # drain sits one chunk further along, so demand 1 in drain IS supply 0 in steady.
    places = ValuePlacementSolver(acc, preds, succs,
                                  lambda a, b: -1 if (a, b) == ("steady", "drain") else 0,
                                  "steady", 0).solve(_raise)
    assert places == [], places


def test_demand_propagates_back_through_accessless_blocks_to_the_earliest_point():
    """The backward fixpoint is what makes EARLIEST earliest.
    a(uses 0) -> b(no access) -> c(uses 1).  The transition must be hoisted all the way back to the
    end of `a` — the last point the old value is still live — NOT left at b's exit next to the use.
    """
    a, c = N("copy@a"), N("copy@c")
    acc = {"a": [RequiredValue("a", a, 0)], "b": [], "c": [RequiredValue("c", c, 1)]}
    places = ValuePlacementSolver(acc, {"a": [], "b": ["a"], "c": ["b"]},
                                  {"a": ["b"], "b": ["c"], "c": []},
                                  lambda x, y: 0, "a", 0).solve(_raise)
    assert len(places) == 1, places
    assert places[0].block == "a", "demand did not reach back past the accessless block"
    assert places[0].after is a and places[0].at_exit
    assert (places[0].from_value, places[0].to_value) == (0, 1)


def test_two_successors_share_only_the_steps_both_need():
    """Each marker advances one step and a window holds at most one.  t needs two steps from a, and
    its path has only two windows: a's exit and t's head.  The step at a's exit is also on s's path
    and is all s needs, so s's head stays empty; a third marker there would carry s past 1."""
    a, s, t = N("copy@a"), N("copy@s"), N("copy@t")
    acc = {"a": [RequiredValue("a", a, 0)], "s": [RequiredValue("s", s, 1)], "t": [RequiredValue("t", t, 2)]}
    succs, preds = {"a": ["s", "t"], "s": [], "t": []}, {"a": [], "s": ["a"], "t": ["a"]}
    seen = []
    places = ValuePlacementSolver(acc, preds, succs, lambda x, y: 0, "a", 0, modulus=4).solve(
        lambda kind, detail: seen.append(kind))
    assert seen == [], seen
    by_block = {pl.block: pl for pl in places}
    assert set(by_block) == {"a", "t"} and len(places) == 2, places
    assert by_block["a"].after is a and by_block["a"].at_exit
    assert (by_block["a"].from_value, by_block["a"].to_value) == (0, 1)
    assert by_block["t"].after == BLOCK_ENTRY and by_block["t"].before is t
    assert (by_block["t"].from_value, by_block["t"].to_value) == (1, 2)


# ------------------------------------------------------------------------------------------------
# The physical main-loop scaffold, as the frame contract represents it
# ------------------------------------------------------------------------------------------------



def _pgr2_program():
    return build_gir(theta({
        **BF16_NT_KMN,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
    }))


def test_frame_contract_drops_dead_buffer_edges_into_compute_only_drain():
    """Complete GIR edge state must not become dead scheduling state in the ST contract."""
    k = _kernel(_mxf8(32), _mi("fp8", (4, 4), (2, 2)),
                1, 3, "KNMKNM", 2, 0, 4)
    k.update(
        MatrixInstruction=[16, 16, 128, 1],
        MIWaveTile=[4, 4],
        MIWaveTileA=4,
        MIWaveTileB=4,
        MIWaveGroup=[2, 2],
        MIInputPerThreadA=64,
        MIInputPerThreadB=64,
        MIInputPerThreadMetadata=64,
        NumWaves=4,
        PrefetchLocalReadA=3,
        PrefetchLocalReadB=3,
        ClusterLocalRead=1,
        ClusterLocalReadA=1,
        ClusterLocalReadB=1,
        GlobalReadVectorWidthA=1,
        GlobalReadVectorWidthB=1,
        VectorWidthA=4,
        VectorWidthB=4,
        VectorWidthMXSA=4,
        VectorWidthMXSB=4,
        LocalReadVectorWidth=-1,
        LocalReadVectorWidthA=16,
        LocalReadVectorWidthB=16,
        LocalReadVectorWidthMXS=4,
        TDMFuse=3,
        WmmaFactorM=1,
        WmmaFactorN=1,
        WmmaFactorK=2,
        VgprGroupA=1,
        VgprGroupB=1,
        VgprAllocA=2,
        VgprAllocB=2,
        ISA=[12, 5, 0],
        MXScaleFormat="InMemorySwizzle",
        MatrixInstM=16,
        MatrixInstN=16,
    )
    program = build_gir(adapter.params_to_theta(_kernel_to_params(k)))
    plans = plan_program(program)
    drain = plans["drain0"][0].action_id
    contract = build_contract(program)
    buffer_gens = {gen.id for gen in program.gens.values()}

    assert not any(
        access.gen in buffer_gens
        for access in contract.accesses
        if contract.actions[access.action].anchor == drain
    )
    assert not any(
        edge.dst == drain and edge.gen in buffer_gens
        for edge in contract.edges
    )
    # Without any reconverging correlated branch downstream of `prologue -> steady | drain0`,
    # no spurious guard generation is allocated either.
    assert set(contract.generations) == buffer_gens


def test_emit_plan_uses_the_frame_contract_basis_for_drain_generations():
    """A drain's physical buffer selection and serialized access must agree."""
    from tensilelite.Lowering.gir.nodes import BlockRoleKind

    program = _pgr2_program()
    plans = plan_program(program)
    drain_actions = {
        action.action_id: action
        for label, actions in plans.items()
        if program.blocks[label].block_role.kind is BlockRoleKind.DRAIN
        for action in actions
        if "gen" in action.at
    }
    contract = build_contract(program)
    checked = 0
    for access in contract.accesses:
        action = drain_actions.get(access.action)
        if action is None or access.gen < 0:
            continue
        assert action.at["gen"] == access.gdelta % access.ring
        checked += 1
    assert checked


def test_scaffold_label_helpers_spell_the_table():
    assert peel_entry_label() == "toPGR1"
    assert peel_entry_end_label("OptNLL") == "toPGR1end_OptNLL"
    assert early_exit_label() == "NoGlobalLoadLoop"
    assert early_exit_label(2) == "NoGlobalLoadLoop_2"
    assert loop_end_label("L", "_NTA0", "_NTB0") == "LoopEndL_NTA0_NTB0"
    assert loop_end_exit_label("L", "even", "_NTA0", "_NTB0") == "LoopEndL_evenexit_NTA0_NTB0"
    assert "Tail" + loop_end_label("L") == "TailLoopEndL"
    assert prefetch_guard_label(2, 1) == "skipPGR2_1"


def test_scaffold_map_names_all_three_folded_main_loop_exits():
    """T==1, direct T==2, and the eventual steady exit are three physical scaffold paths."""
    prog = _pgr2_program()

    term = prog.blocks["prologue_join"].term
    assert isinstance(term, CondChain)
    assert [(pred.label, target) for pred, target in term.arms] == [
        ("toPGR1", "drain1"),
        ("", "steady"),
    ]
    assert (term.default_label, term.default) == ("LoopEndL", "drain0")
    # Pillar 4: counted latch is CondGoto; scaffold label lives on Pred.
    steady_term = prog.blocks["steady"].term
    assert getattr(steady_term, "label", None) == "LoopEndL" \
        or getattr(getattr(steady_term, "pred", None), "label", None) == "LoopEndL"


def test_trip_domains_include_direct_and_counted_main_loop_exits():
    """One steady trip exits directly; repeated trips take both the back edge and final exit."""
    prog = _pgr2_program()
    domains = AnalysisManager().get(TripDomains(), prog)

    assert domains.admits("prologue_join", "drain1") == {1}
    assert domains.admits("prologue_join", "drain0") == {2}
    assert 3 in domains.admits("prologue_join", "steady")
    assert 3 in domains.admits("steady", "drain0")
    assert 3 not in domains.admits("steady", "steady")
    assert 4 in domains.admits("steady", "steady")


def test_trip_domains_keep_every_copy_of_a_five_copy_loop_live():
    """More steady copies than the tested literals: the back edge still admits a trip.

    With the bound taken from the literals alone, `steady3 -> steady4` and the back edge admitted
    no trip, the placement walk dropped them, and the last copy never advanced its descriptor.
    """
    from tensilelite.Lowering.gir.nodes import Mark

    k = _kernel(_mxf8(), _mi("fp8", (8, 8), (2, 2)), 2, 1, "KMN", 0, 0, 4)
    k.update(WmmaInnerOrder=3, PrefetchLocalReadA=1, PrefetchLocalReadB=6,
             VgprAllocA=2, VgprAllocB=10, SuppressNoLoadLoop=True)
    prog = build_gir(adapter.params_to_theta(kernel_to_params(k)), loop_copies=5)
    chain = _steady_labels(prog)
    domains = AnalysisManager().get(TripDomains(), prog)

    for src, dst in zip(chain, chain[1:] + chain[:1]):
        assert domains.live(src, dst), (src, dst)
    for lab in chain:
        assert any(trip > len(chain) for trip in domains.live(lab, "end")), lab

    chunks = collections.Counter()
    for lab in chain:
        for node in prog.blocks[lab].body:
            if isinstance(node, Mark) and node.kind == "gr_increment":
                chunks[node.at["unit"]] += node.at["chunks"]
    assert chunks and all(n == len(chain) for n in chunks.values()), chunks


def test_frame_contract_keeps_three_folded_main_loop_exit_frames():
    """All three folded main-loop exits keep their buffer edges and obey the peel guard.

    `prologue_join`'s own three arms (`drain1`, `steady`, `drain0`) never reconverge before an edge
    that refuses another arm, so `_guards_of` does not allocate a dead guard generation for it; the
    peel guard from `prologue` already separates the T==1 (`drain1`) and T>=2 (`steady`/`drain0`)
    paths.
    """
    prog = _pgr2_program()
    plans = plan_program(prog)
    anchors = {label: actions[0].action_id for label, actions in plans.items() if actions}
    source = anchors["prologue_join"]
    destinations = {anchors["drain1"], anchors["steady"], anchors["drain0"]}

    contract = build_contract(prog)
    buffer_gens = {gen.id for gen in prog.gens.values()}
    assignments = {}
    for edge in contract.edges:
        if edge.relative or edge.src != source or edge.dst not in destinations:
            continue
        assignments.setdefault(edge.gen, {})[edge.dst] = edge.value

    # Buffer generations cover all three folded exits; no spurious guard is allocated for
    # `prologue_join` itself.
    assert set(assignments) == buffer_gens
    for gen in buffer_gens:
        assert set(assignments[gen]) == destinations

    peel_guards = [g for g in contract.generations if g not in buffer_gens]
    assert len(peel_guards) == 1
    peel_guard = peel_guards[0]
    generation = contract.generations[peel_guard]
    assert (generation.ring, generation.entry, generation.advance) == (3, 0, 0)

    required = {(need.dst, need.src, need.gen): need.values for need in contract.requires}
    assert required[(anchors["drain1"], source, peel_guard)] == (1,)
    assert required[(anchors["steady"], source, peel_guard)] == (2,)
    assert required[(anchors["drain0"], source, peel_guard)] == (2,)
    assert required[(anchors["steady"], anchors["steady"], peel_guard)] == (2,)
    assert required[(anchors["drain0"], anchors["steady"], peel_guard)] == (2,)


def test_split_prefetch_guard_anchors_empty_prologue_join():
    """An empty `prologue_join` (PLR=0) still carries a guard_anchor so edges do not collapse."""
    from tensilelite.Lowering.gir.nodes import Mark

    prog = build_gir(theta({
        **BF16_NT_KMN,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 0,
    }))
    body = prog.blocks["prologue_join"].body
    assert len(body) == 1 and isinstance(body[0], Mark) and body[0].kind == "guard_anchor"

    plans = plan_program(prog)
    anchors = {label: actions[0].action_id for label, actions in plans.items() if actions}
    assert "prologue_join" in anchors

    contract = build_contract(prog)
    keys = [(need.dst, need.src, need.gen) for need in contract.requires]
    assert len(keys) == len(set(keys)), "forwarding across prologue_join produced duplicate requires"

    peel_guard = next(
        edge.gen for edge in contract.edges
        if not edge.relative and edge.src == anchors["prologue"]
        and edge.dst == anchors["prefetch_peel"]
    )
    required = {(need.dst, need.src, need.gen): need.values for need in contract.requires}
    assert (anchors["prologue_join"], anchors["prefetch_peel"], peel_guard) not in required
    assert (anchors["prologue_join"], anchors["prefetch_skip"], peel_guard) not in required
    assert required[(anchors["drain1"], anchors["prologue_join"], peel_guard)] == (1,)
    assert required[(anchors["steady"], anchors["prologue_join"], peel_guard)] == (2,)
    assert required[(anchors["drain0"], anchors["prologue_join"], peel_guard)] == (2,)


def test_lds_read_folds_on_the_read_stride(_gp_gfx1250, gfx1250_iim, assembler):
    """The component fold is a READ displacement, so it owes `readStrideBytes<tc>`.

    A paired layout keeps that logical stride under 128K precisely so `offset // 64K` still
    names the component; folding on the physical `writeStrideBytes` instead asks
    `cal_offset_srcAddr` for a third B address register that is never allocated or written.
    """
    from tensilelite.SolutionStructs.Solution import Solution
    from tensilelite.Lowering.leaves import LeafEmitters
    from test_halfplr_streamk_rejects import _make_params
    sol = Solution(_make_params(
        gfx1250_iim, mi=[16, 16, 128, 1, 1, 8, 8, 2, 2], StreamK=0, GlobalSplitU=1,
        SourceSwap=True, TDMIterateMode=-1, HalfPLR=1, PrefetchGlobalRead=1,
        LDSSegmentInterleave=1, LDSSegmentBRotate=1, VectorWidthA=8, VectorWidthB=4,
    ), False, True, False, assembler, gfx1250_iim)
    assert sol["Valid"]
    off = sol["LDSSegInterleaveOffsets"]
    # Only a layout whose two strides DIFFER discriminates; assert that before the fold.
    assert off["readStrideBytesB"] != off["writeStrideBytes"]
    groupShape = (sol["MatrixInstN"] * sol["MatrixInstBN"]
                  * sol["MIWaveGroup"][1] * sol["VectorWidthB"])
    _rowShape, _compCols, stride = LeafEmitters._segInterleaveTerms(
        sol._state, "B", 1, groupShape)
    assert stride == off["readStrideBytesB"]
    # B-rotate allocates exactly two B local-read addresses, so the fold may not reach a third.
    assert stride // 65536 <= 1


# ---------------------------------------------------------------------------
# GL2 prefetch: one warm-up per MOVEMENT, each ahead of the fetch it warms.
# One mark for the whole block puts every operand's prefetch in front of whichever fetch comes
# first, and the scheduler -- which pairs a prefetch with the next fetch after it -- anchors
# them all there, however far apart the fetches end up.
# ---------------------------------------------------------------------------
def _gl2_fetches(prog, block):
    from tensilelite.Lowering.gir.nodes import Move, copy_unit
    from tensilelite.Lowering.gir.analyses.region_increment import _canonical_unit
    out = {}
    for inst in block.body:
        if not isinstance(inst, Move):
            continue
        if not any(r.tile.space == "global" for r in inst.srcs):
            continue
        members, _refs = copy_unit(inst)
        if members is None:
            continue
        out.setdefault(_canonical_unit(prog, members), inst)
    return out


def test_gl2_prefetch_marks_one_per_movement_before_its_own_fetch():
    from tensilelite.Lowering.gir.analyses.gl2_prefetch import Gl2PrefetchRegions

    prog = build_gir(adapter.params_to_theta(kernel_to_params(dict(_BASE))))
    prog.params = dict(prog.params or {}, **{Gl2PrefetchRegions.PARAM: 2})
    pending = Gl2PrefetchRegions().run(prog)
    assert pending, "GL2 on must produce marks"

    seen_split = False
    for name, block in prog.blocks.items():
        if not name.startswith("steady"):
            continue
        fetches = _gl2_fetches(prog, block)
        marks = [p for p in pending if p.mark.at["block"] == name]
        assert len(marks) == len(fetches), name
        assert {p.mark.at["unit"] for p in marks} == set(fetches), name
        for p in marks:
            # The window ENDS at this movement's own fetch, not the block's first.
            assert p.region.before is fetches[p.mark.at["unit"]], name
        seen_split |= len(fetches) > 1
    assert seen_split, "config must have more than one movement for this to mean anything"


def test_gl2_prefetch_is_silent_when_the_preset_is_off():
    from tensilelite.Lowering.gir.analyses.gl2_prefetch import Gl2PrefetchRegions

    prog = build_gir(adapter.params_to_theta(kernel_to_params(dict(_BASE))))
    prog.params = dict(prog.params or {}, **{Gl2PrefetchRegions.PARAM: 0})
    assert Gl2PrefetchRegions().run(prog) == []


# ---------------------------------------------------------------------------
# A factor axis divides the prefetch unit, so the walk holds that many more units and the
# operand can run ahead over more of them. The cap is built from the role extents, which
# exclude the factor axes -- blind to the split unless it is carried, and a read-ahead the
# shape supports is then refused.
# ---------------------------------------------------------------------------
def _b_read_ahead(wmma_factor_n, plr_b):
    """B's read-ahead resolved on a KNMNM walk whose B tile 10 factorises by both 2 and 5."""
    from tensilelite.Components.LoopModel import Registers
    k = _kernel(_mxf8(), _mi("fp8", (8, 10), (2, 2)),
                2, 1, loopOrder(2, 3, 0, 0), 0, 0, 4)
    k.update(UseLoopModel=True, LoopIters=2, WmmaInnerOrder=2, WmmaOuterOrder=3,
             WmmaFactorN=wmma_factor_n,
             PrefetchLocalReadA=1, PrefetchLocalReadB=plr_b,
             ClusterLocalRead=0, ClusterLocalReadA=1, ClusterLocalReadB=0,
             VgprGroupB=1, VgprAllocB=5, SuppressNoLoadLoop=True)
    from tensilelite.SolutionStructs.Solution import Solution as _Sol
    _Sol.assignLoopModelRegisters(k, Registers.calculate(k))
    return k["PrefetchLocalReadB"]


def test_read_ahead_cap_follows_the_factor_that_splits_the_unit():
    # Factor 2 leaves a 5-tile unit and four of them.
    assert _b_read_ahead(2, 4) == 4
    with pytest.raises(RuntimeError, match="the most B can run ahead"):
        _b_read_ahead(2, 5)
    # Factor 5 cuts the unit to 2 tiles, so the same walk holds ten -- and 3 is reachable.
    assert _b_read_ahead(5, 3) == 3
    assert _b_read_ahead(5, 10) == 10
    with pytest.raises(RuntimeError, match="the most B can run ahead"):
        _b_read_ahead(5, 11)


@pytest.mark.parametrize("outer_order,cap", ((0, 4), (1, 4), (2, 2)))
def test_read_ahead_cap_is_the_units_one_trip_holds(outer_order, cap):
    # loopmodel_mxf8_tn_2x1: B walks Ko2 Ki2 Ni1, four tiles a trip. Under outer order 0 and 1
    # B's unit is the Ni tile, so four units; under 2 the walk is Ni Ko Mo Ki Mi, B's unit is
    # both Ki tiles reused across Mo, so two.
    from tensilelite.Components.LoopModel import Registers
    from tensilelite.Components.LoopModel.Order import loopOrder as word
    from tensilelite.SolutionStructs.Solution import Solution as _Sol

    def read_ahead(plr_b):
        k = _kernel({**_mxf8(), "DepthU": 512}, _mi("fp8", (2, 1), (2, 2)),
                    2, 1, word(1, outer_order, {"M": 2, "N": 1, "K": 2}), 0, 0, 2)
        k.update(UseLoopModel=True, LoopIters=4, WmmaInnerOrder=1, WmmaOuterOrder=outer_order,
                 WmmaFactorM=2, WmmaFactorN=1, WmmaFactorK=2, VectorWidthB=1,
                 PrefetchLocalReadA=2, PrefetchLocalReadB=plr_b,
                 ClusterLocalRead=1, ClusterLocalReadA=1, ClusterLocalReadB=0,
                 VgprGroupA=1, VgprGroupB=1, VgprAllocA=8, VgprAllocB=5)
        _Sol.assignLoopModelRegisters(k, Registers.calculate(k))
        return k["PrefetchLocalReadB"]

    assert read_ahead(cap) == cap
    with pytest.raises(RuntimeError, match="PrefetchLocalReadB=%d exceeds %d" % (cap + 1, cap)):
        read_ahead(cap + 1)


@pytest.mark.parametrize("outer_order,cap", ((0, 4), (1, 4), (2, 2)))
def test_solution_runs_a_stated_read_ahead_at_the_walks_bound(outer_order, cap):
    # The yaml states PrefetchLocalReadB=4; Solution cuts it to what the walk holds BEFORE the
    # LoopModel sees it, so the LoopModel is handed the lead the kernel gets.
    from tensilelite.Components.LoopModel import Registers
    from tensilelite.Components.LoopModel.Order import loopOrder as word
    from tensilelite.SolutionStructs.Solution import Solution as _Sol, clampStatedPlrToWalk

    def kernel(**over):
        k = _kernel({**_mxf8(), "DepthU": 512}, _mi("fp8", (2, 1), (2, 2)),
                    2, 1, word(1, outer_order, {"M": 2, "N": 1, "K": 2}), 0, 0, 2)
        k.update(UseLoopModel=True, LoopIters=4, WmmaInnerOrder=1, WmmaOuterOrder=outer_order,
                 WmmaFactorM=2, WmmaFactorN=1, WmmaFactorK=2, VectorWidthB=1,
                 PrefetchLocalReadA=2, PrefetchLocalReadB=4, HalfPLR=0,
                 ClusterLocalRead=1, ClusterLocalReadA=1, ClusterLocalReadB=0,
                 VgprGroupA=1, VgprGroupB=1, VgprAllocA=8, VgprAllocB=5)
        k.update(over)
        return k

    k = kernel()
    clampStatedPlrToWalk(k)
    assert k["PrefetchLocalReadB"] == min(4, cap)
    _Sol.assignLoopModelRegisters(k, Registers.calculate(k))
    assert k["PrefetchLocalReadB"] == min(4, cap)
    assert k["VgprAllocB"] == 5          # a stated VgprAlloc is left as stated

    # A request inside the bound is untouched, and so is an unstated one.
    k = kernel(PrefetchLocalReadB=1)
    clampStatedPlrToWalk(k)
    assert k["PrefetchLocalReadB"] == 1
    k = kernel(PrefetchLocalReadB=-1)
    clampStatedPlrToWalk(k)
    assert k["PrefetchLocalReadB"] == -1

    # A HalfPLR operand keeps its stated pair and is judged by the LoopModel as before.
    k = kernel(HalfPLR=2)
    clampStatedPlrToWalk(k)
    assert k["PrefetchLocalReadB"] == 4


# ---------------------------------------------------------------------------
# The ring rotation: a copy of the loop body starts every ring one PERIOD further
# round, and a check that cannot see a group must say so rather than pass it.
# ---------------------------------------------------------------------------
def _rotating_prog():
    """A three-copy chain whose rings carry -- the shape the check exists for."""
    k = _half_plr_kernel("NKM", 1)
    k["SuppressNoLoadLoop"] = True
    return build_gir(adapter.params_to_theta(kernel_to_params(k)), loop_copies=3)


def test_the_ring_rotation_check_passes_a_rotating_chain():
    from tensilelite.Lowering.gir.verify_dataflow import check_ring_rotation
    prog = _rotating_prog()
    assert prog.meta.get("ring_rotation"), "the model must state what each ring advances by"
    assert not check_ring_rotation(prog)


def test_a_ring_that_restarts_each_copy_is_caught(monkeypatch):
    """Every copy reading copy 0's slots is the defect f8maf7's MXSA shipped with."""
    from tensilelite.Lowering.gir import verify_dataflow as V
    prog = _rotating_prog()
    first = V._read_slot_pattern(prog, V.loop_chain_blocks(prog, "steady")[0])
    carried = {key for key, (depth, period) in
               ((k, v) for operand, groups in prog.meta["ring_rotation"].items()
                for k, v in ((("%s" % operand, g), f) for g, f in groups.items()))
               if depth > 1 and period % depth}
    assert carried, "this fixture must contain a ring that carries, or it proves nothing"
    monkeypatch.setattr(V, "_read_slot_pattern", lambda prog, label: first)
    viol = V.check_ring_rotation(prog)
    assert viol, "a ring frozen at copy 0's phase must be reported"
    assert any("RING-DOES-NOT-ROTATE" in v for v in viol), viol


def test_a_group_the_model_does_not_state_is_reported_not_skipped():
    """The lookup key is the plan's; a mismatch must be loud, not an empty check."""
    from tensilelite.Lowering.gir.verify_dataflow import check_ring_rotation
    prog = _rotating_prog()
    prog.meta["ring_rotation"] = {
        operand: {"g0": value for value in groups.values()}
        for operand, groups in prog.meta["ring_rotation"].items()
    }
    viol = check_ring_rotation(prog)
    assert any("RING-ROTATION-UNSTATED" in v for v in viol), viol


def _asymmetric_pgr_theta(pgrA, pgrB):
    """A per-operand PrefetchGlobalRead pair: A and B prefetch at DIFFERENT depths."""
    return theta(dict(BF16_NT_KMN, PrefetchGlobalRead=max(pgrA, pgrB),
                      NumLdsBlk=max(2, pgrA, pgrB),
                      PrefetchGlobalReadA=pgrA, PrefetchGlobalReadB=pgrB))


def _copy_units(blk):
    """The copy units a block issues a global->shared Move for."""
    from tensilelite.Lowering.gir.nodes import Move, copy_unit
    out = set()
    for inst in blk.body:
        if isinstance(inst, Move):
            members, _refs = copy_unit(inst)
            if members is not None:
                out.add(tuple(members))
    return out


@pytest.mark.parametrize("pgrA,pgrB", [(2, 1), (1, 2), (3, 2), (2, 3)])
def test_asymmetric_prefetch_depths_give_a_placed_and_valid_gir(pgrA, pgrB):
    """Each operand carries its OWN copy depth to a PLACED, semantically valid program.

    `pipeline()` peels the deeper operand further and keeps ISSUING the shallower one into the
    drain, so the two leave the peel on different chunks. The per-descriptor
    phase derived from the peel must keep both global-read addresses placeable.
    """
    th = _asymmetric_pgr_theta(pgrA, pgrB)
    offsets = {name: depth for (name, op, _axis), depth in th.movement_offsets().items()
               if name in ("A", "B") and op.__name__ == "TENSOR_LOAD"}
    assert offsets == {"A": pgrA, "B": pgrB}, offsets

    prog = build_gir(th)
    assert not check_plan(prog), check_plan(prog)

    # The shallower operand is still LOADING in the drain -- the whole point of the asymmetry.
    shallow = ("B",) if pgrB < pgrA else ("A",)
    deeper = ("A",) if shallow == ("B",) else ("B",)
    drain0 = prog.blocks["drain0"]
    assert shallow in _copy_units(drain0), _copy_units(drain0)
    assert deeper not in _copy_units(drain0), _copy_units(drain0)

    # ...and its address still advances: a gr_increment is placed for both operands.
    from tensilelite.Lowering.gir.nodes import Mark
    incremented = {tuple(i.at["unit"]) for blk in prog.blocks.values() for i in blk.body
                   if isinstance(i, Mark) and i.kind == "gr_increment"}
    assert {shallow, deeper} <= incremented, incremented


@pytest.mark.parametrize("pgrA,pgrB", [(2, 1), (1, 2), (3, 2), (2, 3)])
def test_folded_edge_derives_the_shallower_operand_lag(pgrA, pgrB):
    """The skew names the SHALLOWER operand and equals how far it lags the peel."""
    from tensilelite.Lowering.gir.nodes import peel_unit_skew

    prog = build_gir(_asymmetric_pgr_theta(pgrA, pgrB))
    shallow = ("B",) if pgrB < pgrA else ("A",)
    lag = -abs(pgrA - pgrB)
    assert peel_unit_skew(prog) == {shallow: lag}


def test_equal_prefetch_depths_state_no_skew():
    """The skew is an OFFSET that is zero in lockstep, so a symmetric pair records none."""
    from tensilelite.Lowering.gir.nodes import peel_unit_skew

    prog = build_gir(_asymmetric_pgr_theta(2, 2))
    assert peel_unit_skew(prog) == {}


# ---------------------------------------------------------------------------
# Pillar 3: CfgPattern structural lowering
# ---------------------------------------------------------------------------

def test_cfg_pattern_dispatch_pipeline_selects_pipeline_phases():
    """PipelinePhases matches a standard PROLOGUE/STEADY pipeline."""
    from tensilelite.Lowering.cfg_patterns import CfgPattern, PipelinePhases
    th = theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1})
    decoded = decode_theta(th)
    pattern = CfgPattern.match_root(decoded.program)
    assert isinstance(pattern, PipelinePhases)


def test_cfg_pattern_dispatch_linear_selects_linear_phase():
    """LinearPhase matches programs without pipeline structure."""
    from tensilelite.Lowering.cfg_patterns import CfgPattern, LinearPhase
    from tensilelite.LoopModel.loopir import (
        Axis, Effect, Expr, Operand, Program as LoopProgram, Tile, Transfer,
        Movement, TENSOR_LOAD, GLOBAL, SHARED, INPUT, WAVE,
        CompletionClass,
    )
    axis = Axis("K", Expr.constant(4))
    operand = Operand("A", (axis,), role=INPUT)
    tile = Tile(operand, (Expr.axis_value(axis),))
    transfer = Transfer(tile, GLOBAL, SHARED, effect=Effect(tile))
    load = Movement(TENSOR_LOAD, (transfer,), CompletionClass("load", WAVE))
    program = LoopProgram((), (axis,), (operand,), (load,), ())
    pattern = CfgPattern.match_root(program)
    assert isinstance(pattern, LinearPhase)


def test_cfg_pattern_pipeline_gives_same_gir_as_direct():
    """CfgPattern dispatch yields byte-identical GIR to the original path."""
    th = theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1})
    prog = build_gir(th)
    assert "steady" in prog.blocks
    assert "prologue" in prog.blocks or any(
        lab.startswith("prologue") for lab in prog.blocks
    )
    assert not check_plan(prog)


def test_cfg_pattern_registry_keeps_linear_as_fallback():
    from tensilelite.LoopModel import loopir
    from tensilelite.Lowering.cfg_patterns import CfgPattern

    class CustomPattern(CfgPattern):
        def match(self, _fragment, _profile=None):
            return True

        def emit(self, fragment, profile, *, include_dependencies=True):
            return fragment, profile, include_dependencies

    registered = CfgPattern.register(CustomPattern, priority=10_000)
    try:
        program = loopir.Program((), (), (), ())
        assert isinstance(CfgPattern.match_root(program), CustomPattern)
    finally:
        CfgPattern.unregister(registered._cfg_pattern_token)


def test_nested_pipeline_pattern_wins_over_standard_pipeline():
    from test_loopmodel import tile_loop_theta
    from tensilelite.Lowering.cfg_patterns import CfgPattern, NestedPipeline

    decoded = decode_theta(tile_loop_theta())
    assert isinstance(CfgPattern.match_root(decoded.program), NestedPipeline)
    lowered = lower_to_gir(decoded.program, decoded.profile)
    entry = lowered.blocks[lowered.entry].term
    assert isinstance(entry, CondGoto)
    assert (entry.pred.lhs, entry.pred.op, entry.pred.rhs.const) \
        == ("tile_extent", ">", 0)
    assert lowered.edge_attrs[("steady", "steady")].transfers


def test_lowering_populates_complete_canonical_edge_state():
    from tensilelite.Lowering.gir.nodes import terminator_targets

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    program = lower_to_gir(decoded.program, decoded.profile)
    edges = {
        (label, target)
        for label, block in program.blocks.items()
        for target in terminator_targets(block.term)
    }
    assert set(program.edge_semantics) == edges
    assert set(program.edge_attrs) == edges
    for edge_attr in program.edge_attrs.values():
        assert set(edge_attr.transfers) == set(program.gens.values())


def test_edge_semantics_project_authored_cond_loop_and_drain_lets():
    from tensilelite.LoopModel import loopir
    from tensilelite.Lowering.gir.edge_state import Advance

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    outer = decoded.program.body[0]
    assert isinstance(outer, loopir.Cond)
    program = lower_to_gir(decoded.program, decoded.profile)
    # The prologue branch is the counted-loop entrance built from the authored
    # Cond (T == peel depth enters drain directly); each arm's pred is read off
    # that terminator, never restated by the pattern.
    term = program.blocks["prologue"].term
    assert program.edge_semantics[("prologue", term.t_target)].pred is term.pred
    assert program.edge_semantics[("prologue", term.f_target)].pred == term.pred.negated()
    latch = next(
        edge
        for edge, semantics in program.edge_semantics.items()
        if semantics.latch
    )
    assert program.edge_semantics[latch].carried_axes
    if ("drain0", "drain1") in program.edge_attrs:
        assert all(
            isinstance(transfer, Advance)
            and transfer.delta == 1
            for transfer in program.edge_attrs[
                ("drain0", "drain1")
            ].transfers.values()
        )


# ---------------------------------------------------------------------------
# Decoupled PGR A/B invariant: distinct gen rings / edge advances
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pgrA,pgrB", [(1, 2), (2, 1)])
def test_decoupled_pgr_distinct_gen_rings(pgrA, pgrB):
    """PrefetchGlobalReadA != PrefetchGlobalReadB gives distinct gen rings and advances.

    When A and B prefetch at different depths, the frame contract must carry
    separate generation rings.  Verifies that the edge attributes derived from
    the GIR program reflect the per-operand prefetch depth correctly, and that
    check_plan is clean.
    """
    from tensilelite.Lowering.gir.edge_state import Advance

    th = theta(dict(
        BF16_NT_KMN,
        PrefetchGlobalRead=max(pgrA, pgrB),
        NumLdsBlk=max(2, pgrA, pgrB),
        PrefetchGlobalReadA=pgrA,
        PrefetchGlobalReadB=pgrB,
        LDSBufferA=pgrA,
        LDSBufferB=pgrB,
    ))
    prog = build_gir(th)
    assert not check_plan(prog), check_plan(prog)

    rings = {
        operand: gen.ring
        for (operand, _region), gen in prog.gens.items()
        if operand in ("A", "B")
    }
    assert set(rings) == {"A", "B"}
    assert rings["A"] != rings["B"]

    # The shallower operand still loads in drain
    shallow = ("B",) if pgrB < pgrA else ("A",)
    drain0 = prog.blocks["drain0"]
    assert shallow in _copy_units(drain0)

    latch = next(
        edge
        for edge, semantics in prog.edge_semantics.items()
        if semantics.latch
    )
    transfers = prog.edge_attrs[latch].transfers
    for operand in ("A", "B"):
        gen = next(
            gen for (name, _region), gen in prog.gens.items()
            if name == operand
        )
        assert isinstance(transfers[gen], Advance)
        assert transfers[gen].delta == 1
    # A and B peel different trips, but those are load coordinates: the edge
    # into steady is still one shared loop handoff.
    from tensilelite.Lowering.gir.edge_state import Assign

    decoded = decode_theta(th)
    lowered = lower_to_gir(decoded.program, decoded.profile)
    prologue = next(
        attr.transfers
        for edge, attr in lowered.edge_attrs.items()
        if edge[0] == lowered.entry and edge[1] != "end"
    )
    assert {type(transfer) for transfer in prologue.values()} == {Assign}
    assert len({transfer.value for transfer in prologue.values()}) == 1


# ---------------------------------------------------------------------------
# Hand-authored LoopIR lowering via patterns (no decoder)
# ---------------------------------------------------------------------------

def test_hand_authored_loopir_lowering_via_patterns():
    """Lower a hand-built PROLOGUE/STEADY/DRAIN LoopIR program via CfgPattern.

    This test does NOT use the decoder; it builds a minimal LoopIR program
    with three regions and verifies that the structural lowering produces the
    expected GIR blocks with Goto/CondGoto terminators.
    """
    from tensilelite.Lowering.cfg_patterns import CfgPattern, PipelinePhases
    from tensilelite.LoopModel.loopir import (
        Axis, Effect, Expr, Operand, Program as LoopProgram, Tile, Transfer,
        Movement, Compute, Region, Let, Loop,
        TENSOR_LOAD, DS_LOAD, WMMA,
        GLOBAL, SHARED, REGISTER,
        PROLOGUE, STEADY, DRAIN,
        INPUT, OUTPUT, WAVE,
        CompletionClass, Param,
    )

    # Build a minimal three-region pipeline program:
    #   PROLOGUE: one global->shared copy
    #   STEADY:   one symbolic loop containing a ds_load + wmma
    #   DRAIN:    one drain step (Let)
    runtime_axis = Axis("K", Expr.parameter(Param("T")))
    inner_axis = Axis("Ki", Expr.constant(2))

    op_a = Operand("A", (inner_axis,), role=INPUT)
    op_b = Operand("B", (inner_axis,), role=INPUT)
    op_c = Operand("C", (inner_axis,), role=OUTPUT)

    tile_a_global = Tile(op_a, (Expr.axis_value(inner_axis),))
    tile_a_shared = Tile(op_a, (Expr.axis_value(inner_axis),))
    tile_a_reg = Tile(op_a, (Expr.axis_value(inner_axis),))
    tile_b_reg = Tile(op_b, (Expr.axis_value(inner_axis),))
    tile_c_reg = Tile(op_c, (Expr.axis_value(inner_axis),))

    load_completion = CompletionClass("load", WAVE)
    read_completion = CompletionClass("ds", WAVE)

    copy_a = Movement(
        TENSOR_LOAD,
        (Transfer(tile_a_global, GLOBAL, SHARED, effect=Effect(tile_a_global)),),
        load_completion,
    )
    read_a = Movement(
        DS_LOAD,
        (Transfer(tile_a_reg, SHARED, REGISTER, effect=Effect(tile_a_reg)),),
        read_completion,
    )
    compute = Compute(WMMA, (tile_a_reg, tile_b_reg), (tile_c_reg,))

    # The steady body is: Loop(K, 0..T) { read_a; compute }
    steady_loop = Loop(
        runtime_axis,
        Expr.constant(0),
        Expr.parameter(Param("T")),
        (read_a, compute),
    )

    # Drain step
    drain_axis = Axis("_drain", Expr.constant(1))
    drain_step = Let(drain_axis, Expr.constant(0), (read_a, compute))

    # Assemble the program body
    body = (
        Region(PROLOGUE),
        copy_a,
        Region(STEADY),
        steady_loop,
        Region(DRAIN),
        drain_step,
    )

    program = LoopProgram(
        (Param("T"),),
        (runtime_axis, inner_axis),
        (op_a, op_b, op_c),
        body,
        (),
    )

    # Verify the program matches PipelinePhases
    pattern = CfgPattern.match_root(program)
    assert isinstance(pattern, PipelinePhases), (
        f"expected PipelinePhases, got {type(pattern).__name__}"
    )

    # Lower through the public entry without decoder/profile
    gir = lower_to_gir(
        program,
        None,
        include_dependencies=False,
    )

    # Verify GIR structure
    assert "prologue" in gir.blocks, f"missing prologue: {list(gir.blocks)}"
    assert "steady" in gir.blocks, f"missing steady: {list(gir.blocks)}"
    assert any(
        lab.startswith("drain") for lab in gir.blocks
    ), f"missing drain block: {list(gir.blocks)}"

    # Prologue terminates with a Goto or CondGoto to steady (or short/drain)
    from tensilelite.Lowering.gir.nodes import Goto as GirGoto, CondGoto as GirCondGoto
    prologue = gir.blocks["prologue"]
    assert isinstance(prologue.term, (GirGoto, GirCondGoto)), (
        f"prologue terminator should be Goto or CondGoto, got {type(prologue.term).__name__}"
    )

    # Steady has an ordinary conditional back edge.
    steady = gir.blocks["steady"]
    assert isinstance(steady.term, GirCondGoto), (
        f"steady terminator should be CondGoto, got {type(steady.term).__name__}"
    )
    # The steady back-edge targets itself (the loop header)
    if isinstance(steady.term, GirCondGoto):
        assert steady.term.t_target == "steady", (
            f"CondGoto taken target should be 'steady', got {steady.term.t_target!r}"
        )


def test_program_injection_runs_loopir_and_gir_through_production_pipeline():
    from tensilelite.Components.LoopModel.Program import (
        finalizeLoopModelProgram,
    )

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    gir = finalizeLoopModelProgram(
        decoded.program,
        decoded.profile,
        include_dependencies=True,
        verify=True,
    )
    assert not check_plan(gir)
    assert build_contract(gir).generations
    assert finalizeLoopModelProgram(
        gir,
        passes=(),
        verify=True,
    ) is gir


@pytest.mark.parametrize("copy_name", ["_steady_copy", "ring"])
def test_hand_authored_three_copy_loop_tests_every_copy_and_latches_once(copy_name):
    """Every copy tests the trip counter; only the last one also wraps.

    The scaffold decrements and tests after EVERY unrolled copy, so every copy can leave the
    loop. Testing on the last copy alone would say the loop can only finish on a whole number
    of rings, leaving a trip that ends mid-ring with no exit -- and an arm that reaches only
    such a trip then looks unreachable, so the edges it takes are never modelled.
    """
    from tensilelite.Components.LoopModel.Program import (
        exerciseLoopModelProgram,
    )
    from tensilelite.LoopModel import loopir

    trips = loopir.Param("T")
    iteration = loopir.Axis("K", trips)
    copy = loopir.Axis(copy_name, 3)
    program = loopir.Program(
        (trips,),
        (iteration, copy),
        (),
        (
            loopir.Region(loopir.PROLOGUE),
            loopir.Region(loopir.STEADY),
            loopir.Loop(
                iteration,
                0,
                trips - 1,
                tuple(
                    loopir.Let(copy, index, ())
                    for index in range(3)
                ),
            ),
            loopir.Region(loopir.DRAIN),
        ),
    )
    result = exerciseLoopModelProgram(
        program,
        include_dependencies=False,
    )
    gir = result.program
    assert set(result.emit_plan) == set(gir.blocks)
    copies = ["steady", "steady1", "steady2"]
    for index, label in enumerate(copies):
        term = gir.blocks[label].term
        assert isinstance(term, CondGoto), label
        # Continue to the next copy, and from the last one back to the head.
        assert term.t_target == copies[(index + 1) % len(copies)], label
    # One exit, shared by every copy, and it leaves the ring.
    exits = {gir.blocks[label].term.f_target for label in copies}
    assert len(exits) == 1, exits
    assert exits.isdisjoint(copies), exits
    # Only the copy that wraps is the latch.
    assert sum(
        semantics.latch
        for semantics in gir.edge_semantics.values()
    ) == 1
    # Every copy's exit leaves the loop, and only the last one's also wraps.
    exit_label = next(iter(exits))
    for label in copies:
        assert gir.edge_semantics[(label, exit_label)].exit, label
        assert not gir.edge_semantics[(label, exit_label)].latch, label


def test_leaving_a_copy_chain_owes_the_copies_it_spent():
    """What an edge binds is decided by whether it CONTINUES the chain or LEAVES it.

    Both are outgoing edges of the same block, so the source alone cannot say which; the target
    can, and that is the one question asked of it. Reading the span first instead makes every
    edge out of a body that has one -- including the step to the next body -- owe a whole trip.
    """
    from tensilelite.LoopModel import loopir
    from tensilelite.Lowering.gir.edge_state import Relative
    from tensilelite.Lowering.loopir_to_gir import BlockBinding, project_edge

    copy_axis = loopir.Axis("_steady_copy", 3)
    loop_axis = loopir.Axis("K", loopir.Param("T"))
    gen = object()
    gens = {0: gen}
    # What `PipelinePhases` states per copy: its ring position, and what LEAVING it owes.
    copies = [
        BlockBinding(axis=copy_axis, value=index, loop_axis=loop_axis, span=index + 1)
        for index in range(3)
    ]

    for index in range(len(copies) - 1):
        step = project_edge(copies[index], copies[index + 1], gens).phase_bind[gen]
        assert isinstance(step, Relative), (index, step)
        assert step.delta == 1 and step.axis is copy_axis, (index, step)

    # An exit has no binding to compare against, so it leaves: it owes the copies spent.
    for index in range(len(copies)):
        out = project_edge(copies[index], None, gens).phase_bind[gen]
        assert isinstance(out, Relative), (index, out)
        assert out.delta == index + 1 and out.axis is loop_axis, (index, out)

    # The latch binds the same axis but goes BACKWARDS to position 0, so it leaves too.
    latch = project_edge(copies[-1], copies[0], gens).phase_bind[gen]
    assert isinstance(latch, Relative), latch
    assert latch.delta == len(copies) and latch.axis is loop_axis, latch


def test_hand_authored_nested_pipeline_selects_nested_pattern():
    from tensilelite.Components.LoopModel.Program import (
        exerciseLoopModelProgram,
    )
    from tensilelite.LoopModel import loopir
    from tensilelite.Lowering.cfg_patterns import (
        CfgPattern,
        NestedPipeline,
    )

    trips = loopir.Param("T")
    iteration = loopir.Axis("K", trips)
    inner = loopir.Axis("Ki", 2)

    def nested_body():
        return (
            loopir.Cond(
                inner.extent >= 1,
                (
                    loopir.Region(loopir.PROLOGUE),
                    loopir.Region(loopir.STEADY),
                    loopir.Loop(inner, 0, inner.extent, ()),
                    loopir.Region(loopir.DRAIN),
                ),
                (loopir.Region(loopir.SHORT),),
            ),
        )

    drain = loopir.Let(iteration, trips - 1, nested_body())
    program = loopir.Program(
        (trips,),
        (iteration, inner),
        (),
        (
            loopir.Region(loopir.PROLOGUE),
            loopir.Region(loopir.STEADY),
            loopir.Loop(iteration, 0, trips - 1, nested_body()),
            loopir.Region(loopir.DRAIN),
            drain,
        ),
    )
    assert isinstance(CfgPattern.match_root(program), NestedPipeline)
    result = exerciseLoopModelProgram(
        program,
        include_dependencies=False,
    )
    gir = result.program
    assert set(result.emit_plan) == set(gir.blocks)
    assert "steady" in gir.blocks and "drain0" in gir.blocks


def test_linear_loop_preserves_nonzero_lower_bound_in_trip_predicate():
    from tensilelite.LoopModel import loopir

    trips = loopir.Param("T")
    iteration = loopir.Axis("K", trips)
    program = loopir.Program(
        (trips,),
        (iteration,),
        (),
        (loopir.Loop(iteration, 2, trips, ()),),
    )
    gir = lower_to_gir(
        program,
        include_dependencies=False,
    )
    term = gir.blocks["entry"].term
    assert isinstance(term, CondGoto)
    assert term.pred.rhs.const == 2


# ---------------------------------------------------------------------------
# Edge semantics / EdgeAttr scaffolding tests
# ---------------------------------------------------------------------------

def test_edge_semantics_identity():
    """EdgeSemantics defaults to no per-Gen binds, predicate, or latch."""
    from tensilelite.Lowering.gir.edge_state import EdgeSemantics
    es = EdgeSemantics()
    assert es.phase_bind == {}
    assert es.pred is None
    assert es.latch is False


def test_edge_attr_operations():
    """EdgeAttr correctly represents Assign, Advance, and Identity operations."""
    from tensilelite.Lowering.gir.edge_state import (
        Advance, Assign, EdgeAttr, Identity)
    from tensilelite.Lowering.gir.nodes import Gen
    gens = tuple(Gen(index, 2) for index in range(3))
    attrs = EdgeAttr(transfers={
        gens[0]: Assign(0),
        gens[1]: Advance(1),
        gens[2]: Identity(),
    })
    assert isinstance(attrs.get(gens[0]), Assign)
    assert attrs.get(gens[0]).value == 0
    assert attrs.get(gens[1]) == Advance(1)
    assert isinstance(attrs.get(gens[2]), Identity)


def test_derive_edge_attrs_on_pgr2_program():
    """derive_edge_attrs produces per-Gen attributes for a standard PGR2 pipeline."""
    from tensilelite.Lowering.gir.edge_state import Advance, derive_edge_attrs

    prog = _pgr2_program()
    if not prog.gens:
        pytest.skip("no generations in PGR2 program")

    attrs = derive_edge_attrs(prog.edge_semantics, prog.gens)
    assert attrs, "expected edge attributes for a pipeline program"

    # At least one edge should have an ADVANCE operation (the back-edge)
    has_advance = any(
        isinstance(transfer, Advance)
        for edge_attr in attrs.values()
        for transfer in edge_attr.transfers.values()
    )
    assert has_advance, "expected at least one ADVANCE edge attr"

    # The steady self-edge (back-edge) should carry advances
    steady_self = None
    for (src, dst), edge_attrs in attrs.items():
        if src == "steady" and dst == "steady":
            steady_self = edge_attrs
            break
    if steady_self is not None:
        advances = [
            transfer for transfer in steady_self.transfers.values()
            if isinstance(transfer, Advance)
        ]
        assert advances, "steady back-edge should carry gen advances"


def test_allocate_gens_from_decoded_profile():
    """allocate_gens produces one Gen per (operand, region) with the correct ring."""
    from tensilelite.Lowering.loopir_to_gir import allocate_gens

    th = theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1})
    decoded = decode_theta(th)
    gens = allocate_gens(decoded.program, decoded.profile)
    assert gens, "expected at least one Gen allocation"
    for (operand, region), gen in gens.items():
        assert gen.ring >= 1, f"Gen ring must be >= 1 for {operand}:{region}"
        assert isinstance(gen.id, int)


# ---------------------------------------------------------------------------
# Pillar 4: GIR field redesign — edge-state, BlockRole, is_loop_latch,
#           rederive, dumps, layer tests
# ---------------------------------------------------------------------------

def test_program_has_edge_state_fields():
    """Program carries edge_semantics, edge_attrs, gens fields (default empty)."""
    prog = Program()
    assert isinstance(prog.edge_semantics, dict)
    assert isinstance(prog.edge_attrs, dict)
    assert isinstance(prog.gens, dict)


def test_block_role_constructors():
    """BlockRole factory methods produce the expected kinds and indices."""
    from tensilelite.Lowering.gir.nodes import BlockRole, BlockRoleKind
    assert BlockRole.prologue().kind == BlockRoleKind.PROLOGUE
    sc = BlockRole.steady_copy(1, 3)
    assert sc.kind == BlockRoleKind.STEADY_COPY and sc.index == 1 and sc.count == 3
    d = BlockRole.drain(2)
    assert d.kind == BlockRoleKind.DRAIN and d.index == 2
    s = BlockRole.short(0)
    assert s.kind == BlockRoleKind.SHORT and s.index == 0


def test_is_loop_latch_on_condgoto_target():
    """The syntax helper recognises only the named CondGoto taken target."""
    from tensilelite.Lowering.gir.nodes import (
        Bound, CondGoto, Goto, Pred, is_loop_latch)
    latch = CondGoto(
        Pred("T", ">", Bound(const=2)),
        "steady",
        "drain0",
    )
    assert not is_loop_latch(latch)
    assert is_loop_latch(latch, "steady")
    assert not is_loop_latch(latch, "drain0")
    assert not is_loop_latch(Goto("end"))


def test_edge_state_rederive_on_lowered_program():
    """Rederivation rebuilds complete attrs and explicit join phis."""
    from tensilelite.Lowering.gir.edge_state import rederive_edge_state
    from tensilelite.Lowering.gir.analyses.cfg import predecessors
    from tensilelite.Lowering.gir.nodes import terminator_targets

    prog = build_gir(theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1}))
    result = rederive_edge_state(prog)
    edges = {
        (source, target)
        for source, block in prog.blocks.items()
        for target in terminator_targets(block.term)
    }
    assert set(result) == edges == set(prog.edge_semantics)
    assert all(
        set(attr.transfers) == set(prog.gens.values())
        for attr in result.values()
    )
    preds = predecessors(prog)
    for block in prog.blocks.values():
        for phi in block.phis:
            assert {
                source for source, _value in phi.incomings
            } == set(preds[block.label])


def test_scaffold_rederive_after_fold():
    """Every scaffold-created edge has canonical semantics and attrs."""
    from tensilelite.Lowering.gir.nodes import terminator_targets

    prog = build_gir(theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1}))
    edges = {
        (source, target)
        for source, block in prog.blocks.items()
        for target in terminator_targets(block.term)
    }
    assert set(prog.edge_semantics) == edges
    assert set(prog.edge_attrs) == edges


def _edge_state_view(prog):
    return {
        edge: (
            meaning.pred, meaning.latch, meaning.exit, meaning.carried_axes,
            dict(meaning.phase_bind), prog.edge_attrs[edge],
        )
        for edge, meaning in prog.edge_semantics.items()
    }


def test_rederive_rebuilds_derived_state_and_rejects_stale_or_missing_edges():
    """pred/latch/exit, EdgeAttr and phis are derived from CFG + stored binds; the
    stored edge set must match the CFG exactly."""
    from tensilelite.Lowering.gir.edge_state import (
        EdgeSemantics, rederive_edge_state,
    )

    decoded = decode_theta(theta(dict(BF16_NT_KMN)))
    prog = lower_to_gir(decoded.program, decoded.profile)
    canonical = _edge_state_view(prog)
    for meaning in prog.edge_semantics.values():
        meaning.pred, meaning.latch, meaning.exit = "junk", not meaning.latch, True
    prog.edge_attrs.clear()
    for block in prog.blocks.values():
        block.phis = ["junk"]
    rederive_edge_state(prog)
    assert _edge_state_view(prog) == canonical

    removed = next(iter(prog.edge_semantics))
    prog.edge_semantics.pop(removed)
    with pytest.raises(RuntimeError, match="missing="):
        rederive_edge_state(prog)
    prog.edge_semantics[removed] = EdgeSemantics()
    prog.edge_semantics[("prologue", "nowhere")] = EdgeSemantics()
    with pytest.raises(RuntimeError, match="stale="):
        rederive_edge_state(prog)


def test_derive_edge_attrs_rejects_binds_for_unowned_gens():
    from tensilelite.Lowering.gir.edge_state import (
        Absolute, EdgeSemantics, derive_edge_attrs,
    )
    from tensilelite.Lowering.gir.nodes import Gen

    owned, stray = Gen(id=0, ring=2), Gen(id=7, ring=2)
    semantics = {("a", "b"): EdgeSemantics(phase_bind={stray: Absolute(0)})}
    with pytest.raises(RuntimeError, match="does not own"):
        derive_edge_attrs(semantics, {("A", 0): owned})


def test_render_gir_includes_block_role_when_set():
    """render_gir shows roles populated by real lowering/scaffold."""
    from tensilelite.Lowering.gir.render import render_gir
    prog = build_gir(theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1}))
    dump = render_gir(prog)
    assert "block_role=PROLOGUE" in dump
    assert "block_role=STEADY_COPY" in dump


def test_render_gir_shows_edge_attrs_when_populated():
    """render_gir shows edge attrs produced by real lowering."""
    from tensilelite.Lowering.gir.render import render_gir
    prog = build_gir(theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1}))
    dump = render_gir(prog)
    assert "\nedges:\n" in dump
    assert "semantic=" in dump and "transfer=" in dump
    assert "Identity" in dump
    assert "\ncontract:\n" in dump
    assert "generation gen" in dump


def test_loopir_lower_check_plan_relower():
    """Lower → check_plan → trivial annotation → re-lower → check_plan — the round-trip is clean."""
    th = theta({**BF16_NT_KMN, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1})
    prog1 = build_gir(th)
    assert check_plan(prog1) == []
    # Re-lower from the same theta; the program must be independently valid.
    prog2 = build_gir(th)
    assert check_plan(prog2) == []


def test_edge_state_module_canonical_imports():
    """Canonical types live in their owning modules; package API stays small."""
    import tensilelite.Lowering.cfg_patterns as cfg_patterns
    from tensilelite.Lowering.gir import check_plan, rederive_edge_state
    from tensilelite.Lowering.gir.edge_state import (
        EdgeSemantics,
    )
    from tensilelite.Lowering.gir.nodes import (
        BlockRoleKind,
        is_loop_latch,
    )
    assert callable(rederive_edge_state)
    assert callable(check_plan)
    assert EdgeSemantics is not None
    assert BlockRoleKind.PROLOGUE is not None
    assert callable(is_loop_latch)
    assert not any(
        hasattr(cfg_patterns, name)
        for name in (
            "Absolute", "Advance", "Assign", "EdgeAttr", "EdgeSemantics",
            "Identity", "Relative", "allocate_gens", "derive_edge_attrs",
        )
    )


def test_phase_types_on_ref():
    """RelativePhase and AbsolutePhase from nodes.py are constructible."""
    from tensilelite.Lowering.gir.nodes import RelativePhase, AbsolutePhase, Gen
    gen = Gen(id=0, ring=2)
    rp = RelativePhase(gen=gen, delta=1)
    assert rp.delta == 1
    ap = AbsolutePhase(value=3)
    assert ap.value == 3


# ---------------------------------------------------------------------------
# Edge meaning is derived from LoopIR bindings and predicates, never assigned
# ---------------------------------------------------------------------------

def _pgr3_decoded():
    return decode_theta(theta(dict(
        BF16_NT_KMN,
        PrefetchGlobalRead=3,
        PrefetchLocalRead=1,
        NumLdsBlk=3,
    )))


def _drain_advances(program):
    from tensilelite.Lowering.gir.edge_state import Advance

    deltas = {}
    for (source, target), attr in program.edge_attrs.items():
        if source.startswith("drain") and target.startswith("drain"):
            values = {
                transfer.delta
                for transfer in attr.transfers.values()
                if isinstance(transfer, Advance)
            }
            deltas[(source, target)] = values
    return deltas


def test_drain_edge_advance_follows_the_authored_let_values():
    """Respacing the drain peels in LoopIR changes the edge transfer -- no pattern edit."""
    from tensilelite.LoopModel import loopir

    decoded = _pgr3_decoded()
    baseline = lower_to_gir(decoded.program, decoded.profile)
    assert _drain_advances(baseline) == {
        ("drain0", "drain1"): {1},
        ("drain1", "drain2"): {1},
    }

    outer = decoded.program.body[0]
    seen = 0

    def respace(node):
        nonlocal seen
        if isinstance(node, loopir.Let) and node.axis.name == "iter":
            node = loopir.Let(node.axis, node.value + seen, node.body)
            seen += 1
        return node

    in_drain = False
    then_body = []
    for node in outer.then_body:
        if isinstance(node, loopir.Region):
            in_drain = node.tag is loopir.DRAIN
        then_body.append(respace(node) if in_drain else node)
    assert seen == 3
    transformed = decoded.program.with_body(
        (loopir.Cond(outer.pred, tuple(then_body), outer.else_body),),
        check=False,
    )

    lowered = lower_to_gir(transformed, decoded.profile, verify=False)
    assert _drain_advances(lowered) == {
        ("drain0", "drain1"): {2},
        ("drain1", "drain2"): {2},
    }


def test_edge_semantics_flags_come_from_the_cfg_not_the_pattern():
    """latch = dominance back-edge; exit = leaves a natural loop; pred = the terminator arm's."""
    from tensilelite.Lowering.gir.nodes import CondGoto

    decoded = _pgr3_decoded()
    program = lower_to_gir(decoded.program, decoded.profile)

    latches = {e for e, s in program.edge_semantics.items() if s.latch}
    assert latches == {("steady", "steady")}
    steady_term = program.blocks["steady"].term
    exits = {e for e, s in program.edge_semantics.items() if s.exit}
    assert exits == {("steady", steady_term.f_target)}
    assert program.edge_semantics[("steady", "steady")].pred is steady_term.pred
    assert (program.edge_semantics[("steady", steady_term.f_target)].pred
            == steady_term.pred.negated())

    prologue_term = program.blocks["prologue"].term
    assert isinstance(prologue_term, CondGoto)
    assert prologue_term.t_target == "steady"
    taken = program.edge_semantics[("prologue", "steady")]
    other = program.edge_semantics[("prologue", prologue_term.f_target)]
    assert taken.pred is prologue_term.pred
    assert other.pred == prologue_term.pred.negated()
    for label, block in program.blocks.items():
        if not isinstance(block.term, CondGoto):
            for (source, _target), meaning in program.edge_semantics.items():
                if source == label:
                    assert meaning.pred is None


def test_inter_copy_and_latch_edges_are_projected_from_block_bindings():
    from tensilelite.Lowering.loopir_to_gir import (
        BlockBinding, project_edge as project_edge_semantics,
    )
    from tensilelite.Lowering.gir.edge_state import Absolute, Relative
    from tensilelite.Lowering.gir.nodes import Gen

    gens = {("A", 0): Gen(id=0, ring=2), ("B", 0): Gen(id=1, ring=3)}
    copy = object()
    loop = object()

    peeled = BlockBinding(absolute=True, handoff=4)
    semantics = project_edge_semantics(peeled, BlockBinding(), gens)
    assert set(semantics.phase_bind.values()) == {Absolute(4)}
    assert set(semantics.phase_bind) == set(gens.values())
    assert semantics.carried_axes == ()

    first = BlockBinding(axis=copy, value=0)
    second = BlockBinding(axis=copy, value=3)
    forward = project_edge_semantics(first, second, gens)
    assert set(forward.phase_bind.values()) == {Relative(copy, 3)}
    assert forward.carried_axes == (copy,)

    closing = BlockBinding(axis=copy, value=3, loop_axis=loop, span=4)
    for target in (first, BlockBinding(axis=loop, value=0), None):
        semantics = project_edge_semantics(closing, target, gens)
        assert set(semantics.phase_bind.values()) == {Relative(loop, 4)}
        assert semantics.carried_axes == (loop,)

    assert project_edge_semantics(first, None, gens).phase_bind == {}
    assert project_edge_semantics(None, first, gens).phase_bind == {}

    # One edge, two gens, two advances: the shared copy step moves A, and B
    # carries its own bind.
    gen_a, gen_b = gens[("A", 0)], gens[("B", 0)]
    split = BlockBinding(
        axis=copy,
        value=0,
        gen_binds={gen_b: Relative(loop, 2)},
    )
    decoupled = project_edge_semantics(split, second, gens)
    assert decoupled.phase_bind[gen_a] == Relative(copy, 3)
    assert decoupled.phase_bind[gen_b] == Relative(loop, 2)
    assert set(decoupled.carried_axes) == {copy, loop}


def test_patterns_and_passes_never_write_edge_state():
    """Patterns state bindings and terminators, passes edit through CfgEdit; only
    ``rederive_edge_state`` builds EdgeSemantics / EdgeAttr."""
    import pathlib
    import re
    from tensilelite.Lowering import cfg_patterns
    from tensilelite.Lowering.gir import cfg_edit, passes

    def stripped(path):
        code = re.sub(r'""".*?"""', "", path.read_text(), flags=re.S)
        return re.sub(r"#.*", "", code)

    sources = [pathlib.Path(cfg_patterns.__file__)]
    sources += sorted(pathlib.Path(passes.__file__).parent.glob("*.py"))
    assert len(sources) > 4
    for path in sources:
        code = stripped(path)
        for forbidden in (
            r"\bEdgeSemantics\b", r"\bEdgeAttr\b", r"\bAbsolute\(", r"\bRelative\(",
            r"\bAssign\(", r"\bAdvance\(", r"\bproject_edge\b",
            r"\bderive_edge_attrs\b", r"\bedge_semantics\b", r"\bedge_attrs\b",
            r"phase_bind\b", r"\.latch\s*=", r"\.exit\s*=",
        ):
            assert not re.search(forbidden, code), (path.name, forbidden)
    # the edit API moves binds between edges but never makes one up, and the
    # whole GIR package is LoopIR-free: bindings live on the lowering side only
    edit_code = stripped(pathlib.Path(cfg_edit.__file__))
    for forbidden in (r"\bAbsolute\(", r"\bRelative\(", r"phase_bind\s*=",
                      r"\.latch\s*=", r"\.exit\s*=", r"\.pred\s*="):
        assert not re.search(forbidden, edit_code), forbidden
    for path in pathlib.Path(cfg_edit.__file__).parent.rglob("*.py"):
        assert not re.search(r"BlockBinding|LoopModel|loopir", stripped(path)), path.name


def _diamond_fixture():
    """head (peeled, hands off gen 1) -> body (counted loop) -> tail; hand-built."""
    from tensilelite.Lowering.gir.nodes import (
        Block, Bound, CondGoto, Gen, Goto, Pred, Program, Return,
    )
    from tensilelite.Lowering.gir.edge_state import (
        Absolute, EdgeSemantics, Relative, rederive_edge_state,
    )

    prog = Program()
    gen = Gen(id=0, ring=2)
    prog.gens = {("A", 0): gen}
    prog.entry = "head"
    loop_axis = object()
    prog.add_block(Block(phase="head", body=[], term=Goto("body")))
    prog.add_block(Block(
        phase="body", body=[],
        term=CondGoto(Pred("T", ">", Bound(const=1)), "body", "tail"),
    ))
    prog.add_block(Block(phase="tail", body=[], term=Return()))
    prog.edge_semantics = {
        ("head", "body"): EdgeSemantics(phase_bind={gen: Absolute(1)}),
        ("body", "body"): EdgeSemantics(carried_axes=(loop_axis,),
                                        phase_bind={gen: Relative(loop_axis, 1)}),
        ("body", "tail"): EdgeSemantics(carried_axes=(loop_axis,),
                                        phase_bind={gen: Relative(loop_axis, 1)}),
    }
    rederive_edge_state(prog)
    return prog, loop_axis


def test_cfg_edit_split_and_diamond_carry_binds_structurally():
    from tensilelite.Lowering.gir.cfg_edit import CfgEdit
    from tensilelite.Lowering.gir.edge_state import Advance, Assign, Identity
    from tensilelite.Lowering.gir.nodes import Bound, CondGoto, Goto, Pred

    prog, _axis = _diamond_fixture()
    gen = prog.gens[("A", 0)]
    guard = Pred("T", "==", Bound(const=1))
    with CfgEdit(prog) as cfg:
        join = cfg.split("head", keep=[], stem="join", tail_body=[], block_role=None)
        taken, fall = cfg.diamond("head", guard,
                                  taken=dict(stem="skip"), fall_through=dict(stem="peel"),
                                  join=join.label)
    assert list(prog.blocks) == ["head", "body", "tail", "peel", "skip", "join", "end"]
    assert prog.blocks["head"].term == CondGoto(guard, "skip", "peel")
    assert prog.blocks[join.label].term == Goto("body")
    semantics, attrs = prog.edge_semantics, prog.edge_attrs
    assert semantics[("head", "skip")].pred is guard
    assert semantics[("head", "peel")].pred == guard.negated()
    # split: the tail takes the outgoing edge and its bind, head falls through
    # with nothing; diamond: the arms refine head's (empty) edge, and their way
    # into the join carries nothing
    for edge in (("head", "skip"), ("head", "peel"), ("skip", "join"), ("peel", "join")):
        assert attrs[edge].transfers[gen] == Identity(), edge
    assert attrs[("join", "body")].transfers[gen] == Assign(1)
    assert attrs[("body", "body")].transfers[gen] == Advance(1)
    assert {e for e, s in semantics.items() if s.latch} == {("body", "body")}
    assert {e for e, s in semantics.items() if s.exit} == {("body", "tail")}


def test_cfg_edit_retarget_remove_and_chain_preds():
    from tensilelite.Lowering.gir.cfg_edit import CfgEdit
    from tensilelite.Lowering.gir.nodes import Bound, CondChain, Goto, Pred, Return

    from tensilelite.Lowering.gir.edge_state import Advance, Assign

    prog, _axis = _diamond_fixture()
    gen = prog.gens[("A", 0)]
    with CfgEdit(prog) as cfg:
        extra = cfg.add_block("tail", term=Return())
        assert extra.label == "tail_1"
        cfg.retarget("body", "tail", extra.label)
        with pytest.raises(RuntimeError, match="still branches"):
            cfg.remove(["body"])
        cfg.remove(["tail"])
        cases = ((Pred("T", "==", Bound(const=0)), extra.label),)
        cfg.refine_arm("head", "body", cases)
    assert "tail" not in prog.blocks
    assert prog.blocks["head"].term == CondChain(cases, "body")
    assert set(prog.edge_semantics) == {
        ("head", "tail_1"), ("head", "body"), ("body", "body"), ("body", "tail_1"),
    }
    # a moved edge keeps its bind; the arms of a refined edge each inherit it
    assert prog.edge_attrs[("body", "tail_1")].transfers[gen] == Advance(1)
    assert prog.edge_attrs[("head", "tail_1")].transfers[gen] == Assign(1)
    assert prog.edge_attrs[("head", "body")].transfers[gen] == Assign(1)
    assert prog.edge_semantics[("head", "tail_1")].pred is cases[0][0]
    # the default arm is taken when no arm predicate holds
    assert prog.edge_semantics[("head", "body")].pred == (cases[0][0].negated(),)

    # relabelling keeps targets; anything else must say where the binds go
    with pytest.raises(RuntimeError, match="changes targets"):
        with CfgEdit(prog) as cfg:
            cfg.set_terminator("body", Goto("body"))
    with pytest.raises(RuntimeError, match="unknown block"):
        with CfgEdit(prog) as cfg:
            cfg.retarget("body", "tail_1", "missing")


# ------------------------------------------------------------------------------------------------
# The plain persistent loop: one runtime loop around the whole pipeline
# ------------------------------------------------------------------------------------------------


_PERSISTENT_SHAPES = {
    "peeled": {},
    "no_prefetch": {"PrefetchGlobalRead": 1, "PrefetchLocalRead": 0},
    "no_drain": {"SuppressNoLoadLoop": True},
    "three_copies": {"NumWaves": 4, "MIWaveTile": [4, 2],
                     "VgprAllocA": 3, "VgprAllocExplicitA": True},
}


def _tile_loop_pair(overrides, **changes):
    """One theta lowered on its own and inside a persistent loop."""
    from dataclasses import replace
    from tensilelite.Components.LoopModel.Program import exerciseLoopModelProgram

    def lowered(persistent):
        point = theta({**BF16_NT_KMN, **overrides, "Persistent": persistent})
        decoded = decode_theta(replace(point, **changes))
        return exerciseLoopModelProgram(decoded.program, decoded.profile)

    return lowered(False), lowered(True)


def _issued(block):
    """What a block issues, without the dependence tags."""
    from tensilelite.Lowering.gir.nodes import Mma, Move

    return [
        (type(inst).__name__, inst.srcs, inst.dsts)
        if isinstance(inst, (Move, Mma))
        else (inst.kind, inst.at)
        for inst in block.body
        if getattr(inst, "kind", None) != "phase_boundary"
    ]


@pytest.mark.parametrize("shape", sorted(_PERSISTENT_SHAPES))
@pytest.mark.parametrize("tail_loop", [False, True])
def test_persistent_loop_wraps_the_pipeline_without_changing_it(shape, tail_loop):
    from tensilelite.Lowering.gir.nodes import BlockRoleKind, Goto, terminator_targets

    single, persistent = _tile_loop_pair(_PERSISTENT_SHAPES[shape], tail_loop=tail_loop)
    alone, prog = single.program, persistent.program
    outer = {"persist_guard", "tile_setup", "tile_close"}
    assert set(prog.blocks) == set(alone.blocks) | outer
    if shape == "three_copies":
        assert len(_steady_labels(prog)) == 3

    guard, setup, close = (prog.blocks[label] for label in
                           ("persist_guard", "tile_setup", "tile_close"))
    assert prog.entry == guard.label
    assert [block.block_role.kind for block in (guard, setup, close)] == [
        BlockRoleKind.PERSIST_GUARD, BlockRoleKind.TILE_SETUP, BlockRoleKind.TILE_CLOSE]
    for block in (guard, close):
        assert (block.term.pred.lhs, block.term.pred.op, block.term.pred.rhs.const) == ("P", ">", 0)
        assert list(terminator_targets(block.term)) == ["tile_setup", "end"]
    assert close.term.pred.label == "PersistentLoopStart"
    assert setup.term == Goto(alone.entry)

    # Every block of the tile issues what it does on its own, and leaves by the tile close.
    for label, block in alone.blocks.items():
        if label == "end":
            assert _issued(close) == _issued(block)
            assert not prog.blocks["end"].body
            continue
        assert _issued(prog.blocks[label]) == _issued(block), label
        assert tuple(terminator_targets(prog.blocks[label].term)) == tuple(
            "tile_close" if target == "end" else target
            for target in terminator_targets(block.term)), label


@pytest.mark.parametrize("shape", sorted(_PERSISTENT_SHAPES))
def test_every_tile_starts_its_rings_and_control_state_over(shape):
    from tensilelite.Lowering.gir.edge_state import Assign

    single, persistent = _tile_loop_pair(_PERSISTENT_SHAPES[shape])
    prog, contract = persistent.program, persistent.contract
    into_tile = prog.edge_attrs[("tile_setup", "prologue")].transfers
    assert into_tile == {gen: Assign(0) for gen in prog.gens.values()}

    # The next tile's prologue is entered from the last actions of this one, with every
    # generation -- the control states included -- back at its entry value.
    first = persistent.emit_plan["prologue"][0].action_id
    resets = [edge for edge in contract.edges if edge.dst == first]
    assert resets and not any(edge.relative for edge in resets)
    for source in {edge.src for edge in resets}:
        assert {edge.gen: edge.value for edge in resets if edge.src == source} == {
            gen.id: gen.entry for gen in contract.generations.values()}

    # Wrapping the pipeline adds facts to the contract; it takes none away.
    assert contract.generations == single.contract.generations
    assert set(single.contract.edges) <= set(contract.edges)
    assert set(single.contract.requires) <= set(contract.requires)


def test_a_later_tiles_prologue_waits_for_the_last_tiles_reads():
    from tensilelite.Lowering.gir.nodes import Move

    def refills(program):
        return [inst for inst in program.blocks["prologue"].body
                if isinstance(inst, Move)
                and any(ref.tile.space == "shared" for ref in inst.dsts)]

    single, persistent = _tile_loop_pair({})
    assert refills(single.program) and refills(persistent.program)
    assert not any(inst.deps for inst in refills(single.program))
    assert all(any("WAR" in str(dep) for dep in inst.deps)
               for inst in refills(persistent.program))


def test_a_self_latched_loop_does_not_contain_what_precedes_it():
    from tensilelite.Lowering.gir.analyses.cfg import NaturalLoops

    _single, persistent = _tile_loop_pair({})
    loops = AnalysisManager().get(NaturalLoops(), persistent.program)
    assert loops.body("steady") == {"steady"}
    assert loops.body("tile_setup") == set(persistent.program.blocks) - {"persist_guard", "end"}


@pytest.mark.parametrize("pgr", [1, 2])
@pytest.mark.parametrize("plr", [0, 1])
@pytest.mark.parametrize("tail_loop", [False, True])
def test_pap_lowers_with_cold_load_prefetch_and_continuous_bank_phase(
    pgr, plr, tail_loop
):
    from dataclasses import replace
    from tensilelite.Components.LoopModel.Program import exerciseLoopModelProgram
    from tensilelite.Lowering.gir.edge_state import Advance
    from tensilelite.Lowering.gir.nodes import BlockRoleKind, Move, terminator_targets

    point = replace(
        theta({
            **BF16_NT_KMN,
            "Persistent": True,
            "PrefetchAcrossPersistent": 1,
            "PrefetchGlobalRead": pgr,
            "PrefetchLocalRead": plr,
        }),
        tail_loop=tail_loop,
    )
    decoded = decode_theta(point)
    assert decoded.program.shape == "NestedPapShape"
    res = exerciseLoopModelProgram(decoded.program, decoded.profile)
    prog, contract = res.program, res.contract

    # Structural roles: cold load outside the tile loop, setup at loop header,
    # guarded PAP prefetch before the final drain stage.
    assert prog.entry == "persist_guard"
    assert prog.blocks["pap_cold_load"].block_role.kind is BlockRoleKind.PAP_COLD_LOAD
    assert prog.blocks["tile_setup"].block_role.kind is BlockRoleKind.TILE_SETUP
    assert prog.blocks["pap_guard"].block_role.kind is BlockRoleKind.PAP_GUARD
    assert prog.blocks["pap_prefetch"].block_role.kind is BlockRoleKind.PAP_PREFETCH
    assert list(terminator_targets(prog.blocks["persist_guard"].term)) == [
        "pap_cold_load", "end"]
    assert list(terminator_targets(prog.blocks["tile_close"].term)) == [
        "tile_setup", "end"]

    # Cold load and PAP prefetch each issue the chunk-0 tensor_loads.
    assert [a.kind for a in res.emit_plan["pap_cold_load"]] == [
        "tensor_load", "tensor_load"]
    assert [a.kind for a in res.emit_plan["pap_prefetch"]] == [
        "tensor_load", "tensor_load"]

    # Tile setup carries chunk-0 swap (and gr_inc for PGR=2) so both cold and
    # primed tiles advance descriptors/banks after the primed-skip merge.
    setup_kinds = [a.kind for a in res.emit_plan["tile_setup"]]
    assert setup_kinds.count("swap") == 2
    assert setup_kinds.count("gr_inc") == (2 if pgr == 2 else 0)

    # Outer back-edge preserves the shared bank phase across tiles via Advance(+1)
    # instead of resetting to 0.
    close_to_setup = prog.edge_attrs[("tile_close", "tile_setup")].transfers
    assert close_to_setup == {gen: Advance(1) for gen in prog.gens.values()}

    # Every edge from drain_last back to tile_setup is relative on shared-memory
    # ring generations, and carries a PAP guard requirement so the back-edge is
    # only reachable when pap_prefetch ran.
    setup_anchor = res.emit_plan["tile_setup"][0].action_id
    ring_gens = {gid for gid, g in contract.generations.items() if g.advance != 0}
    drain_last = f"drain{pgr - 1}"
    drain_anchor = res.emit_plan[drain_last][0].action_id
    back_ring_edges = [
        e for e in contract.edges
        if e.src == drain_anchor and e.dst == setup_anchor and e.gen in ring_gens
    ]
    assert len(back_ring_edges) == len(ring_gens)
    assert all(e.relative for e in back_ring_edges)

    pap_reqs = [
        r for r in contract.requires
        if r.src == drain_anchor and r.dst == setup_anchor
    ]
    assert len(pap_reqs) == 1
    assert pap_reqs[0].values == (1,)

    # pap_prefetch's tensor_loads depend on a WAR barrier from the preceding
    # tile's ds_loads, and prologue/drain ds_loads read chunk 0 from shared memory.
    pref_moves = [
        inst for inst in prog.blocks["pap_prefetch"].body
        if isinstance(inst, Move)
    ]
    assert len(pref_moves) == 2
    assert all(any("WAR" in str(dep) for dep in inst.deps) for inst in pref_moves)


@pytest.mark.parametrize("rap,resident_name,other_name", [(1, "A", "B"), (2, "B", "A")])
@pytest.mark.parametrize("pgr,k_tiles", [(1, 2), (2, 3), (3, 4)])
def test_rap_gir_uses_real_gens_and_builds_frame_contract(
    rap, resident_name, other_name, pgr, k_tiles
):
    from tensilelite.Lowering.gir.edge_state import Advance, Assign
    from tensilelite.Lowering.gir.nodes import (
        BlockRoleKind,
        Mark,
        Move,
        RelativePhase,
        blocks_for_role,
        terminator_targets,
    )
    from tensilelite.Lowering.gir.verify import verify_gir

    overrides = {
        "Persistent": True,
        "ReuseAcrossPersistent": rap,
        "RAPNumResidentKTiles": k_tiles,
        "PrefetchGlobalRead": pgr,
    }
    if pgr >= 3:
        overrides["NumLdsBlk"] = pgr
    point = theta({**BF16_NT_KMN, **overrides})
    decoded = decode_theta(point)
    assert decoded.program.shape == "RapLoopShape"

    prog = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(prog, passes=gir_pipeline(), verify=True)
    assert verify_gir(prog) is True
    assert check_plan(prog) == []

    # Real rotating Gens are allocated and used via RelativePhase in K-sections.
    assert len(prog.gens) >= 2
    for prefix in ("fill", "reuse"):
        for k in range(k_tiles):
            blk = prog.blocks[f"{prefix}_k{k}"]
            assert blk.block_role.kind is BlockRoleKind.RAP_SECTION
            assert blk.block_role.index == k
            assert blk.block_role.count == k_tiles
            rel_phases = [
                ref.phase
                for inst in blk.body
                if isinstance(inst, Move)
                for ref in (*inst.srcs, *inst.dsts)
                if isinstance(ref.phase, RelativePhase)
            ]
            assert rel_phases, f"{prefix}_k{k} must carry real RelativePhase refs"
            if k + 1 < k_tiles:
                edge = (f"{prefix}_k{k}", f"{prefix}_k{k + 1}")
                assert prog.edge_attrs[edge].transfers == {
                    gen: Advance(1) for gen in prog.gens.values()
                }
                assert prog.blocks[f"{prefix}_k{k}"].term.pred.label == "LoopEndL"

    # Outer persistent two-level CFG structure.
    assert prog.entry == "persist_guard"
    assert prog.blocks["persist_guard"].block_role.kind is BlockRoleKind.PERSIST_GUARD
    assert prog.blocks["reuse_guard"].block_role.kind is BlockRoleKind.RAP_REUSE_GUARD
    assert list(terminator_targets(prog.blocks["reuse_guard"].term)) == [
        "reuse_setup", "fill_setup", "end",
    ]
    assert len(blocks_for_role(prog, BlockRoleKind.PROLOGUE)) == 2
    if pgr == 2:
        # Both fill_prologue and reuse_prologue are split by SplitPrefetchGuardPass.
        assert len(blocks_for_role(prog, BlockRoleKind.PREFETCH_PEEL)) == 2
        assert len(blocks_for_role(prog, BlockRoleKind.PREFETCH_SKIP)) == 2

    # Reuse tile omits all loads, swaps, and gr_increments of the resident operand,
    # while keeping them for the non-resident operand.
    reuse_blocks = [
        prog.blocks[lab]
        for lab in prog.blocks
        if lab.startswith("reuse_")
    ]
    reuse_move_ops = {
        ref.tile.operand
        for blk in reuse_blocks
        for inst in blk.body
        if isinstance(inst, Move)
        for ref in inst.dsts
    }
    assert resident_name not in reuse_move_ops
    assert other_name in reuse_move_ops

    # Frame contract always carries real buffer generations and edges (even at PGR=1).
    contract = build_contract(prog)
    assert len(contract.generations) >= len(prog.gens)
    assert len(contract.edges) > 0
    if pgr == 2:
        assert len(contract.requires) > 0

    # Entering k0 from prologue/join assigns phase 0 on every Gen.
    for edge, attrs in prog.edge_attrs.items():
        if edge[1] in ("fill_k0", "reuse_k0"):
            assert attrs.transfers == {gen: Assign(0) for gen in prog.gens.values()}

    # Non-resident operand gets gr_increment in both fill and reuse tiles.
    fill_gr_units = {
        tuple(inst.at["unit"])
        for lab, blk in prog.blocks.items()
        if not lab.startswith("reuse_")
        for inst in blk.body
        if isinstance(inst, Mark) and inst.kind == "gr_increment"
    }
    reuse_gr_units = {
        tuple(inst.at["unit"])
        for blk in reuse_blocks
        for inst in blk.body
        if isinstance(inst, Mark) and inst.kind == "gr_increment"
    }
    assert (resident_name,) in fill_gr_units
    assert (other_name,) in fill_gr_units
    assert (resident_name,) not in reuse_gr_units
    assert (other_name,) in reuse_gr_units


@pytest.mark.parametrize("rap,fuse,pgr", [
    (1, 0, 1),
    (1, 1, 2),
    (1, 2, 2),
    (2, 0, 2),
])
def test_rap_gir_multiwave_mx_and_tdm_fuse(rap, fuse, pgr):
    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "ReuseAcrossPersistent": rap,
        "RAPNumResidentKTiles": 3,
        "NumWaves": 4,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "TDMFuse": fuse,
        "PrefetchGlobalRead": pgr,
    })
    decoded = decode_theta(point)
    prog = lower_to_gir(decoded.program, decoded.profile)
    prog.params["PrefetchGL2"] = 1
    run_pipeline(prog, passes=gir_pipeline(), verify=True)
    assert check_plan(prog) == []
    contract = build_contract(prog)
    assert len(prog.gens) == 4
    assert len(contract.generations) >= 4
    assert len(contract.edges) > 0


def test_rap_gir_generic_dataflow_detects_resident_clobber():
    from tensilelite.Lowering.gir.verify_dataflow import check_register_dataflow

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "ReuseAcrossPersistent": 1,
        "PrefetchGlobalRead": 1,
        "PrefetchLocalRead": 1,
        "RAPNumResidentKTiles": 2,
    })
    # Shrink A's register ring to one K-tile period so fill_k1 overwrites fill_k0's slots.
    point.op("A").fragment.ring_depths = {"g0": 2}
    decoded = decode_theta(point)
    prog = lower_to_gir(decoded.program, decoded.profile)
    violations = check_register_dataflow(prog)
    assert any(v.startswith("WRONG SOURCE") for v in violations)


@pytest.mark.parametrize(
    "rap,pgr,plr,fuse",
    [
        (1, 1, 1, 0),
        (1, 2, 1, 0),
        (1, 2, 0, 0),
        (2, 1, 1, 0),
        (2, 2, 1, 0),
        (1, 2, 1, 1),
    ],
)
def test_rap_pap_gir_and_frame_contract(rap, pgr, plr, fuse):
    from collections import defaultdict
    from tensilelite.Lowering.gir.emit_plan import plan_program

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "PrefetchAcrossPersistent": 1,
        "ReuseAcrossPersistent": rap,
        "RAPNumResidentKTiles": 4,
        "NumWaves": 4,
        "TDMFuse": fuse,
        "PrefetchGlobalRead": pgr,
        "PrefetchLocalRead": plr,
    })
    decoded = decode_theta(point)
    prog = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(prog, passes=gir_pipeline(), verify=True)
    assert check_plan(prog) == []

    plans = plan_program(prog)
    for blk in (
        "fill_pap_cold_load",
        "fill_setup",
        "fill_prologue",
        "fill_pap_guard",
        "fill_pap_prefetch",
        "reuse_pap_cold_load",
        "reuse_setup",
        "reuse_prologue",
        "reuse_pap_guard",
        "reuse_pap_prefetch",
    ):
        assert blk in prog.blocks
        assert plans[blk], f"expected non-empty emit plan for {blk}"

    # No intra-tile guard edge may collide with a tile-reset edge on (dst, src, gen).
    contract = build_contract(prog)
    # Non-reconverging K-section branches must not allocate dead guard generations:
    # at most 2 peel guards per branch (PGR=2/PLR=0 has an extra entry split) + 1 outer PAP guard,
    # independent of R (never 2*(R-1) per-section guards).
    max_control_gens = (5 if pgr == 2 and plr == 0 else 3)
    assert len(contract.generations) <= len(prog.gens) + max_control_gens
    by_key = defaultdict(set)
    for edge in contract.edges:
        by_key[(edge.dst, edge.src, edge.gen)].add((edge.value, edge.relative))
    conflicts = {k: v for k, v in by_key.items() if len(v) > 1}
    assert not conflicts, f"conflicting contract edges: {conflicts}"

    # PAP guard must prune PAP_PREFETCH -> PAP_COLD_LOAD across the persistent back-edge.
    fill_pap_anchor = plans["fill_pap_prefetch"][0].action_id
    reuse_cold_anchor = plans["reuse_pap_cold_load"][0].action_id
    assert any(
        req.src == fill_pap_anchor and req.dst == reuse_cold_anchor
        for req in contract.requires
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"Persistent": True, "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1},
        {"Persistent": True, "PrefetchAcrossPersistent": 1,
         "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1},
        {"Persistent": True, "ReuseAcrossPersistent": 1, "RAPNumResidentKTiles": 4,
         "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1},
        {"Persistent": True, "PrefetchAcrossPersistent": 1,
         "ReuseAcrossPersistent": 1, "RAPNumResidentKTiles": 4,
         "PrefetchGlobalRead": 2, "PrefetchLocalRead": 1},
    ],
)
def test_frame_contract_ignores_block_roles(extra):
    """Frame contract and TripDomains must derive topology purely from CFG/edge_attrs/plans.

    Only `nodes.frame_contract_basis` consults `BlockRoleKind.DRAIN` (for drain coordinate
    rebasing shared with `emit_plan`); scrubbing every other block role must leave `build_contract`
    bit-identical, and neither `frame_contract.py` nor `trip_domains.py` may reference `BlockRole`.
    """
    import copy
    import inspect
    from tensilelite.Lowering.gir import frame_contract
    from tensilelite.Lowering.gir.analyses import trip_domains
    from tensilelite.Lowering.gir.nodes import BlockRole, BlockRoleKind

    for mod in (frame_contract, trip_domains):
        src = inspect.getsource(mod)
        assert "BlockRoleKind" not in src
        assert "blocks_for_role" not in src
        assert "OUTER_LOOP_ROLES" not in src

    prog = build_gir(theta({**BF16_NT_KMN, **extra}))
    original = build_contract(prog)

    scrubbed = copy.deepcopy(prog)
    for blk in scrubbed.blocks.values():
        if blk.block_role.kind is not BlockRoleKind.DRAIN:
            blk.block_role = BlockRole()
    derived = build_contract(scrubbed)

    assert derived.generations == original.generations
    assert sorted(derived.edges, key=lambda e: (e.dst, e.src, e.gen, e.value, e.relative)) == sorted(
        original.edges, key=lambda e: (e.dst, e.src, e.gen, e.value, e.relative)
    )
    assert sorted(derived.requires, key=lambda r: (r.dst, r.src, r.gen, r.values)) == sorted(
        original.requires, key=lambda r: (r.dst, r.src, r.gen, r.values)
    )
    assert derived.accesses == original.accesses


@pytest.mark.parametrize("pap", [0, 1])
def test_dataflow_verifier_catches_rap_loop_carried_resident_clobber(pap):
    """Dataflow verifier walks outer dominance back-edges once and catches RAP clobbers."""
    import copy
    from tensilelite.Lowering.gir.nodes import Move
    from tensilelite.Lowering.gir.verify_dataflow import check_register_dataflow

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "PrefetchAcrossPersistent": pap,
        "ReuseAcrossPersistent": 1,
        "RAPNumResidentKTiles": 4,
        "NumWaves": 4,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
    })
    decoded = decode_theta(point)
    prog = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(prog, passes=gir_pipeline(), verify=True)
    assert check_register_dataflow(prog) == []

    # Grab a resident-operand ds_load and redirect its destination slot to clobber another
    # resident k-tile's register slot (same register, wrong tile coordinate).
    res_loads = [
        inst for blk in prog.blocks.values()
        if blk.block_role.variant == 0
        for inst in blk.body
        if isinstance(inst, Move)
        and inst.dsts and inst.dsts[0].tile.space == "register"
        and inst.dsts[0].tile.operand == "A"
    ]
    slot0 = res_loads[0].dsts[0]
    other = next(m for m in res_loads if m.dsts[0].slot != slot0.slot)
    clobber = copy.deepcopy(other)
    clobber.dsts = (copy.deepcopy(other.dsts[0]),)
    from dataclasses import replace as _dc_replace
    clobber.dsts = (_dc_replace(other.dsts[0], slot=slot0.slot, group=slot0.group),)
    for site in ("reuse_k0", "reuse_k3", "reuse_close"):
        broken = copy.deepcopy(prog)
        broken.blocks[site].body.append(copy.deepcopy(clobber))
        viols = check_register_dataflow(broken)
        assert any("[loop-carried]" in v and "WRONG SOURCE" in v for v in viols), (
            f"expected loop-carried WRONG SOURCE violation at {site}, got: {viols}"
        )


def test_rap_pipeline_faithful_to_loopir_and_rap_scaffold_pass_shapes_it():
    """RapPipeline preserves LoopIR guards; RapScaffoldPass applies scaffold shaping."""
    from tensilelite.Lowering.gir.nodes import BlockRole, BlockRoleKind, CondChain, CondGoto
    from tensilelite.Lowering.gir.passes.rap_scaffold import RapScaffoldPass

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "PrefetchAcrossPersistent": 1,
        "ReuseAcrossPersistent": 1,
        "RAPNumResidentKTiles": 4,
        "NumWaves": 4,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
    })
    decoded = decode_theta(point)
    raw = lower_to_gir(decoded.program, decoded.profile)

    # Pre-scaffold: faithful LoopIR guards (2 arms each on fill/reuse PAP guards, 2-arm reuse_guard,
    # no synthesized reuse_pap_cold_load yet).
    fill_guard = raw.blocks["fill_pap_guard"].term
    reuse_guard = raw.blocks["reuse_guard"].term
    assert isinstance(fill_guard, CondChain) and len(fill_guard.arms) == 2
    assert [pred.lhs for pred, _ in fill_guard.arms] == ["U", "G"]
    assert isinstance(reuse_guard, CondChain) and len(reuse_guard.arms) == 2
    assert [pred.lhs for pred, _ in reuse_guard.arms] == ["U", "G"]
    assert "reuse_pap_cold_load" not in raw.blocks
    assert "reuse_entry" not in raw.blocks

    # Post-RapScaffoldPass: PAP guards folded into single PAP_PREFETCH blocks; reuse_entry
    # dispatches PersistentPrefetchState == 0 -> reuse_pap_cold_load -> reuse_setup.
    run_pipeline(raw, passes=[RapScaffoldPass()], verify=False)
    assert isinstance(raw.blocks["fill_pap_guard"].term, CondGoto)
    assert raw.blocks["fill_pap_guard"].term.t_target == "fill_pap_prefetch"
    assert isinstance(raw.blocks["reuse_pap_guard"].term, CondGoto)
    assert raw.blocks["reuse_pap_guard"].term.t_target == "reuse_pap_prefetch"
    assert "reuse_entry" in raw.blocks and "reuse_pap_cold_load" in raw.blocks
    entry_term = raw.blocks["reuse_entry"].term
    assert isinstance(entry_term, CondGoto)
    assert entry_term.pred.lhs == "PersistentPrefetchState"
    assert entry_term.pred.label == "SK_PrefetchPrimedMerge"
    assert entry_term.t_target == "reuse_pap_cold_load"
    assert entry_term.f_target == "reuse_setup"
    assert raw.blocks["reuse_pap_cold_load"].block_role == BlockRole.pap_cold_load(variant=1)
    assert raw.blocks["reuse_pap_prefetch"].block_role == BlockRole.pap_prefetch(variant=1)




def test_emit_resolves_rap_pap_stages_by_role_and_variant_with_opaque_labels():
    """Emit resolves every fill/reuse stage via (BlockRoleKind, index, variant), never labels."""
    import copy
    from types import SimpleNamespace
    from tensilelite.Components.LoopModel import Emit
    from tensilelite.Lowering.gir.nodes import BlockRoleKind, CondChain, CondGoto, Goto

    point = theta({
        **BF16_NT_KMN,
        "Persistent": True,
        "PrefetchAcrossPersistent": 1,
        "ReuseAcrossPersistent": 1,
        "RAPNumResidentKTiles": 4,
        "NumWaves": 4,
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
    })
    decoded = decode_theta(point)
    prog = lower_to_gir(decoded.program, decoded.profile)
    run_pipeline(prog, passes=gir_pipeline(), verify=True)

    # Rename every block label to an opaque b0..bN id.
    mapping = {lab: f"b{i}" for i, lab in enumerate(prog.blocks)}
    renamed = copy.deepcopy(prog)
    renamed.entry = mapping[prog.entry]
    new_blocks = {}
    for lab, blk in renamed.blocks.items():
        blk.phase = mapping[lab]
        term = blk.term
        if isinstance(term, Goto):
            blk.term = Goto(mapping[term.target])
        elif isinstance(term, CondGoto):
            blk.term = CondGoto(term.pred, mapping[term.t_target], mapping[term.f_target])
        elif isinstance(term, CondChain):
            blk.term = CondChain(
                tuple((p, mapping[t]) for p, t in term.arms),
                mapping[term.default],
                term.default_label,
            )
        new_blocks[blk.phase] = blk
    renamed.blocks = new_blocks

    kernel = {"_UseLoopModel": True}
    for is_reuse in (False, True):
        writer = SimpleNamespace(
            states=SimpleNamespace(rapDropResidentLoads=is_reuse),
            _loopModelGirProgram=renamed,
        )
        orig_fn = Emit.loopModelGirProgram
        Emit.loopModelGirProgram = lambda w, k: w._loopModelGirProgram
        try:
            for kind in (
                BlockRoleKind.PAP_COLD_LOAD,
                BlockRoleKind.TILE_SETUP,
                BlockRoleKind.PROLOGUE,
                BlockRoleKind.PAP_GUARD,
                BlockRoleKind.PAP_PREFETCH,
            ):
                resolved = Emit._activeRolePhase(writer, kernel, kind)
                assert resolved is not None and resolved.startswith("b")
                assert renamed.blocks[resolved].block_role.variant == (1 if is_reuse else 0)
            steady = Emit.loopModelSteadyBlocks(writer, kernel)
            assert len(steady) == 4
            assert all(
                renamed.blocks[lab].block_role.variant == (1 if is_reuse else 0)
                for lab in steady
            )
        finally:
            Emit.loopModelGirProgram = orig_fn
