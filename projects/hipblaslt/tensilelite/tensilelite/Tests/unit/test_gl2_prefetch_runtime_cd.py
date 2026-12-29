#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# GL2 prefetch under a runtime ClusterDim [-1, -1] (gfx1250).
#
# One kernel serves every cluster shape the host can launch, so the prologue reads
# the shape from TTMP6 and selects the per-shape prefetch values (last chunk,
# surplus-thread shift, slot count) instead of folding them at compile time.
#
#   - The shape-value plans reproduce every value on every launchable shape.
#   - The geometry and slot budget match the static geometry of each shape.
#   - Each config's runtime kernel generates and assembles (CPU).
#   - On a gfx1250, each config runs at every launchable shape through the
#     test_gl2_prefetch_offset harness: one grid is one cluster, the prologue
#     builds the TTMP6 the hardware would report, and the exported addresses must
#     tile that shape's prefetch footprint exactly as a fixed-ClusterDim kernel's do.
#
# Usage:
#   pytest test_gl2_prefetch_runtime_cd.py -v
################################################################################

import os
import random
import sys
import tempfile
from dataclasses import replace

import pytest

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import tensilelite.Component  # noqa: E402,F401  (Components needs Component imported first)
from tensilelite.Components.GL2Prefetch import (  # noqa: E402
    evalShapeValuePlan, gl2Geometry, planShapeValue, shapeValuePlanCost,
)
from tensilelite.ExecutionPolicy import (  # noqa: E402
    RUNTIME_CLUSTER_MAX_EXTENT, RUNTIME_CLUSTER_MAX_WGS, runtimeClusterShapes,
)

import test_gl2_prefetch_offset as harness  # noqa: E402
from test_gl2_prefetch_offset import GL2Config, _A, _B, _M, _MXSA, _MXSB  # noqa: E402

SHAPES = runtimeClusterShapes()
PERSISTENT_SHAPES = runtimeClusterShapes(persistent=True)

# K-contiguous and swizzled-TDM operands: the layouts whose coalesced extent does
# not depend on the cluster shape. gsu=1 runs the GSU paths with one group, as a
# runtime ClusterDim kernel with PrefetchGL2 always does.
CONFIGS = [
    # one instruction for every shape: shift and clamp only
    GL2Config("rt_ab_ntlu", [_A(False, 256), _B(False, 256)], depth_u=128, gsu=1),
    # MT1024 x 128 threads: 8 instructions at a 1-wide share axis, 1 from 8 peers on
    GL2Config("rt_ab_ntlu_dense", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, gsu=1),
    GL2Config("rt_ab_ntlu_dense_guard", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, gsu=1, pad_guard=1),
    GL2Config("rt_ab_ntlu_ncc2", [_A(False, 384), _B(False, 384)], depth_u=512, gsu=1),
    GL2Config("rt_ab_ntlu_edge", [_A(False, 256), _B(False, 256)], depth_u=128, gsu=1,
              size_i=200, size_j=130),
    GL2Config("rt_ab_ntlu_saddr", [_A(False, 512, bpe=2), _B(False, 256, bpe=2)],
              depth_u=64, num_threads=128, gsu=1, saddr=True, inc64=True),
    GL2Config("rt_ab_swizzled_tdm", [_A(True, 64, swizzled_tdm=True), _B(False, 64, swizzled_tdm=True)],
              depth_u=256, num_threads=64, gsu=1),
    GL2Config("rt_a_sparse_ntlu_meta", [_A(False, 256), _B(False, 256), _M("A", False, 256)],
              depth_u=256, sparse=1, depth_u_metadata=64, gsu=1),
    # TLU: ncc follows the tile extent, so the lane index is split row-inner. MT * bpe a
    # multiple of the chunk (tileStep), and not (A 320 / B 128 bytes per tile row: ceil(nc / nl))
    GL2Config("rt_ab_tlu", [_A(True, 128, bpe=2), _B(True, 384, bpe=2)], depth_u=128, num_threads=128, gsu=1),
    GL2Config("rt_ab_tlu_npot", [_A(True, 160, bpe=2), _B(True, 64, bpe=2)], depth_u=128, num_threads=128, gsu=1),
    GL2Config("rt_ab_tlu_edge", [_A(True, 160, bpe=2), _B(True, 384, bpe=2)], depth_u=128, num_threads=128, gsu=1,
              size_i=200, size_j=130),
    # MX scales: ncc follows the tile extent like TLU (1xK, edge sizes, and a 2D 128x128 block)
    GL2Config("rt_abmx", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, gsu=1),
    GL2Config("rt_mx_edge", [_MXSA(128), _MXSB(64)], depth_u=1024, num_threads=32, mx_block=32, gsu=1,
              size_i=150, size_j=80),
    GL2Config("rt_mx128x128", [_A(True, 128), _B(True, 128), _MXSA(128), _MXSB(128)],
              depth_u=256, mx_block=128, mx_block_free=128, gsu=1, size_i=264, size_j=200),
    # TLU metadata (MetadataLayout=1): ncc follows the tile extent like TLU A/B
    GL2Config("rt_a_sparse_tlu_meta", [_A(True, 256), _B(True, 256), _M("A", True, 256)],
              depth_u=256, sparse=1, depth_u_metadata=64, gsu=1),
    GL2Config("rt_b_sparse_tlu_meta_npot", [_A(False, 384), _B(False, 384), _M("B", True, 384)],
              depth_u=256, sparse=2, depth_u_metadata=96, gsu=1),
    GL2Config("rt_a_sparse_tlu_meta_edge", [_A(True, 256), _B(True, 256), _M("A", True, 256)],
              depth_u=256, num_threads=32, sparse=1, depth_u_metadata=256, gsu=1, size_i=300, size_j=130),
    # Persistent (DataParallel, or StreamK with k_start): power-of-two shapes. The edge sizes
    # leave peers past the tile edge, which are clamped to the edge tile but still prefetch
    # their own share of the cluster's block.
    GL2Config("rt_dp_ntlu", [_A(False, 256), _B(False, 256)], depth_u=128, persistent=True),
    GL2Config("rt_dp_ntlu_edge", [_A(False, 256), _B(False, 256)], depth_u=128, persistent=True,
              size_i=300, size_j=130),
    GL2Config("rt_dp_ntlu_dense_edge", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, persistent=True, size_i=2100, size_j=130),
    GL2Config("rt_dp_ntlu_dense_edge_guard", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, persistent=True, pad_guard=1, size_i=2100, size_j=130),
    GL2Config("rt_dp_ntlu_edge_saddr", [_A(False, 512, bpe=2), _B(False, 256, bpe=2)],
              depth_u=64, num_threads=128, persistent=True, saddr=True, inc64=True, size_i=520, size_j=700),
    GL2Config("rt_dp_swizzled_tdm_edge", [_A(True, 64, swizzled_tdm=True), _B(False, 64, swizzled_tdm=True)],
              depth_u=256, num_threads=64, persistent=True, size_i=130, size_j=70),
    GL2Config("rt_dp_tlu_edge", [_A(True, 160, bpe=2), _B(True, 384, bpe=2)], depth_u=128, num_threads=128,
              persistent=True, size_i=200, size_j=130),
    GL2Config("rt_dp_mx_edge", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, persistent=True, size_i=400, size_j=200),
    GL2Config("rt_dp_mx_edge_tailfold", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, persistent=True, tail_fold=True, size_i=400, size_j=200),
    GL2Config("rt_mx_edge_tailfold", [_A(True, 192), _B(True, 192), _MXSA(192), _MXSB(192)],
              depth_u=256, mx_block=32, tail_fold=True, size_i=400, size_j=200),
    GL2Config("rt_dp_sparse_tlu_meta_edge", [_A(True, 256), _B(True, 256), _M("A", True, 256)],
              depth_u=256, num_threads=32, sparse=1, depth_u_metadata=256, persistent=True,
              size_i=300, size_j=130),
    GL2Config("rt_sk_kstart_edge", [_A(True, 256), _B(False, 256)], persistent=True, k_start=3,
              size_i=300, size_j=130),
    GL2Config("rt_sk_kstart_dense_edge", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, persistent=True, k_start=5, size_i=2100, size_j=130),
    GL2Config("rt_sk_kstart_dense_edge_guard", [_A(False, 1024, bpe=2), _B(False, 128, bpe=2)],
              depth_u=64, num_threads=128, persistent=True, k_start=5, pad_guard=1, size_i=2100, size_j=130),
]


def _runtime(cfg, shape, **kw):
    return replace(cfg, cluster=shape, runtime_cd=True, **kw)


def _shapes(cfg):
    """The shapes the host can launch cfg's runtime kernel with."""
    return PERSISTENT_SHAPES if cfg.persistent else SHAPES


def test_runtime_cluster_shapes():
    """Every [x, y] the host may launch: 2 to 16 workgroups, extents up to 15."""
    assert len(SHAPES) == len(set(SHAPES)) == 47
    assert all(1 <= x <= RUNTIME_CLUSTER_MAX_EXTENT and 1 <= y <= RUNTIME_CLUSTER_MAX_EXTENT
               and 2 <= x * y <= RUNTIME_CLUSTER_MAX_WGS for x, y in SHAPES)
    assert (15, 1) in SHAPES and (1, 15) in SHAPES and (4, 4) in SHAPES and (1, 1) not in SHAPES


def test_persistent_cluster_shapes():
    """A persistent spatial cluster is launched with power-of-two extents only."""
    assert set(PERSISTENT_SHAPES) == {(1, 2), (1, 4), (1, 8), (2, 1), (4, 1), (8, 1), (2, 2), (2, 4),
                                      (4, 2), (4, 4), (2, 8), (8, 2)}
    assert set(PERSISTENT_SHAPES) < set(SHAPES)


def _check_plan(values):
    plan = planShapeValue(values)
    wrong = {cd: (evalShapeValuePlan(plan, *cd), v) for cd, v in values.items()
             if evalShapeValuePlan(plan, *cd) != v}
    assert not wrong, (plan, wrong)
    return plan


@pytest.mark.parametrize("seed", range(20))
def test_shape_value_plan_random(seed):
    """Any function of the shape, of one extent or of both, is reproduced exactly."""
    rng = random.Random(seed)
    kind = seed % 4
    table = [rng.randrange(0, 1 << rng.choice((2, 4, 12))) for _ in range(16)]
    if kind == 0:
        values = {cd: table[cd[seed % 2]] for cd in SHAPES}
    elif kind == 1:
        a, b = rng.randrange(1, 4096), rng.randrange(-8, 4096)
        values = {cd: a * cd[seed % 2] + b for cd in SHAPES}
    elif kind == 2:
        values = {cd: rng.randrange(0, 64) for cd in SHAPES}
    else:
        values = {cd: rng.choice((3, 5)) for cd in SHAPES}
    _check_plan(values)


def test_shape_value_plan_kinds():
    """The cheap forms are found where they apply."""
    assert planShapeValue({cd: 7 for cd in SHAPES}) == ("const", 7)
    assert planShapeValue({cd: 256 * cd[0] - 1 for cd in SHAPES})[:2] == ("affine", 0)
    assert planShapeValue({cd: 3 - min(cd[1], 4) // 2 for cd in SHAPES})[:2] == ("lut", 1)
    assert shapeValuePlanCost(planShapeValue({cd: 256 * cd[1] - 1 for cd in SHAPES})) <= 2


@pytest.mark.parametrize("mt, du, bpe, nt", [
    (256, 64, 2, 256), (256, 128, 1, 256), (1024, 64, 2, 128), (16, 128, 2, 128),
    (512, 32, 2, 256), (1024, 16, 2, 64), (256, 64, 0.5, 128),
])
def test_geometry_values_planned(mt, du, bpe, nt):
    """The prologue's per-shape values for K-contiguous geometry, both tile axes."""
    for tIdx in (0, 1):
        geo = {cd: gl2Geometry(round(du * bpe), mt * cd[tIdx], cd[0] * cd[1] * nt, 256) for cd in SHAPES}
        assert len({g["ncc"] for g in geo.values()}) == 1
        for name in ("nc", "shiftBits", "nl"):
            plan = _check_plan({cd: g[name] - (name == "nc") for cd, g in geo.items()})
            # all one-axis values: at most a 64-bit table (5) or a short compare chain
            assert shapeValuePlanCost(plan) <= 11, (name, plan)


def _init(cfg):
    """Run GL2PrefetchLoad.init on every tensor of cfg like build_kernel does."""
    from tensilelite.KernelWriterAssembly import GL2PrefetchLoad
    harness.init_rocisa(target=harness.TARGET, wavesize=harness.WAVESIZE)
    kernel = harness._make_kernel(cfg)
    w = harness._make_writer(kernel)
    tps = []
    for t in cfg.tensors:
        tp = {"tensorChar": t.tc, "idx": t.idx, "tlu": t.tlu, "bpeGR": t.bpe,
              "ia": t.ia, "isM": t.is_m, "isSwizzledTDM": t.swizzled_tdm}
        if t.swizzled_tdm:
            mi = cfg.matrix_inst_m if t.subtc == "A" else cfg.matrix_inst_n
            tp["swizzleK"] = round(16 / t.bpe) * (harness.WAVESIZE // mi)
            tp["swizzlePadK"] = round(harness.HOST_PAD_K_BYTES / t.bpe)
        GL2PrefetchLoad().init(w, kernel, tp)
        tps.append((t, tp))
    return kernel, tps


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_runtime_geometry_matches_static(cfg):
    """Each shape's geometry is the fixed-ClusterDim geometry, and the budget the most any needs."""
    from tensilelite.KernelWriterAssembly import GL2PrefetchLoad
    kernel, tps = _init(_runtime(cfg, (2, 2)))
    for t, tp in tps:
        assert set(tp["gl2Shapes"]) == set(_shapes(cfg))
        for cd in _shapes(cfg):
            fixed = replace(cfg, cluster=cd)
            assert tp["gl2Shapes"][cd]["nc"] == harness.tensor_dims(t, fixed)[3], (t.tc, cd)
            assert tp["gl2Shapes"][cd]["nl"] == harness.tensor_gl2nl(t, fixed), (t.tc, cd)
        assert tp["gl2nl"] == max(g["nl"] for g in tp["gl2Shapes"].values())
        assert tp["gl2nlMin"] == min(g["nl"] for g in tp["gl2Shapes"].values())
        for name, values in GL2PrefetchLoad.runtimeClusterShapeValues(kernel, tp).items():
            _check_plan(values)
    if all(tp["gl2nl"] == 1 for _, tp in tps):
        # one instruction everywhere: the lead is the longest fixed-ClusterDim lead
        fixedLeads = []
        for cd in _shapes(cfg):
            fixedKernel, fixedTps = _init(replace(cfg, cluster=cd))
            fixedLeads.append(GL2PrefetchLoad.leadCycles(fixedKernel, [tp for _, tp in fixedTps]))
        assert GL2PrefetchLoad.leadCycles(kernel, [tp for _, tp in tps]) == max(fixedLeads)


def test_dense_config_has_padding():
    """The dense config is the one that exercises slot padding and the guard."""
    for name in ("rt_ab_ntlu_dense", "rt_ab_ntlu_dense_guard"):
        cfg = next(c for c in CONFIGS if c.name == name)
        _, tps = _init(_runtime(cfg, (2, 2)))
        a = dict((t.tc, tp) for t, tp in tps)["A"]
        assert a["gl2nl"] > a["gl2nlMin"]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_runtime_codegen(cfg, tmp_path):
    """Generate and assemble the runtime kernel, issueLoad included (CPU)."""
    asm, _, _ = harness.build_kernel(_runtime(cfg, (2, 4)), with_prefetch=True)
    harness._assemble_for_target(asm, str(tmp_path / f"{cfg.name}.o"))
    if cfg.pad_guard:
        assert "s_cselect_b32 exec_lo, -1, 0" in asm and "s_mov_b32 exec_lo, -1" in asm


@pytest.mark.gfx1250
@pytest.mark.skipif(not harness.HAS_GFX1250, reason=f"requires gfx1250, found {harness.GFX_TARGET}")
@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: c.name)
def test_runtime_gl2_prefetch_offset(cfg, tmp_path):
    """The runtime kernel tiles each launchable shape's footprint like a fixed-ClusterDim kernel."""
    errors = []
    for cd in _shapes(cfg):
        errors += [f"{cd}: {e}" for e in harness.run_config(_runtime(cfg, cd), str(tmp_path))]
    assert not errors, f"Config {cfg.name}: " + "; ".join(errors[:12])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
