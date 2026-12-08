# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""probe_runtime_params: loops, kernarg residency, spills, budget and the diff.

Host-only and CPU-only. Every case feeds objdump-format text and metadata
inline, so nothing runs llvm-objdump, comgr or a GPU. Branch targets are
computed from the comment addresses, so each listing states its own layout.
"""

import importlib.util
import sys

from rocke.tests.source_tree import require_dsl_docs


def _load():
    probes = require_dsl_docs() / "optimization" / "utilities" / "tools" / "dsl_probes"
    path = probes / "probe_runtime_params.py"
    spec = importlib.util.spec_from_file_location(
        "rocke_test_probe_runtime_params", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Dataclasses resolve string annotations through sys.modules while the
    # module body runs; unregister afterwards so nothing leaks between tests.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


rp = _load()

# Kernarg dwords at 0x40..0x4f. Only the kernarg segment pointer (s[0:1]) is seeded.
ARGS = [
    rp.KernArg("nq_magic", 0x40, 4),
    rp.KernArg("nq_shift", 0x44, 4),
    rp.KernArg("scale", 0x48, 4),
    rp.KernArg("softcap", 0x4C, 4),
]

# A loop whose SCC branch reads a kernarg-derived compare (nq_magic) and whose
# VCC branch reads a kernarg VGPR copy (scale).
GATES = """
0000000000001000 <k>:
\ts_load_dwordx4 s[8:11], s[0:1], 0x40  // 000000001000: C00A0204 00000040
\ts_mov_b32 s20, 0  // 000000001008: BE940380
\ts_add_i32 s12, s8, 1  // 00000000100C: 810C0808
\ts_cmp_lt_i32 s12, 4  // 000000001010: BF04840C
\tv_mov_b32 v1, s10  // 000000001014: 7E02020A
\tv_cmp_lt_f32 vcc, v1, v2  // 000000001018: 7C880501
\ts_cbranch_vccz 1  // 00000000101C: BF880001
\tv_add_u32 v3, 1, v3  // 000000001020: 68060681
\ts_cbranch_scc1 -7  // 000000001024: BF85FFF9
\ts_endpgm  // 000000001028: BF810000
"""

# A kernarg load inside a loop: s8 is re-read every iteration.
LOAD_IN_LOOP = """
0000000000006000 <k>:
\ts_mov_b32 s20, 0  // 000000006000: BE940380
\ts_load_dword s8, s[0:1], 0x40  // 000000006004: C0020200 00000040
\ts_add_i32 s20, s20, 1  // 000000006008: 81141414
\ts_cmp_lt_i32 s20, 4  // 00000000600C: BF048414
\ts_cbranch_scc1 -4  // 000000006010: BF85FFFC
\ts_endpgm  // 000000006014: BF810000
"""

# SGPR lane spill: v5 holds s8 from the prologue; the loop reads it back.
LANE_SPILL = """
0000000000002000 <k>:
\ts_load_dwordx2 s[8:9], s[0:1], 0x40  // 000000002000: C0060200 00000040
\tv_writelane_b32 v5, s8, 0  // 000000002008: D2890005 00011008
\ts_mov_b32 s12, 0  // 000000002010: BE8C0380
\tv_readlane_b32 s11, v5, 0  // 000000002014: D2880B0B 00010105
\ts_add_i32 s12, s12, 1  // 000000002018: 810C810C
\ts_cmp_lt_i32 s12, 4  // 00000000201C: BF04840C
\ts_cbranch_scc1 -4  // 000000002020: BF85FFFC
\ts_endpgm  // 000000002024: BF810000
"""

# VGPR scratch spill: v4 is stored in the prologue and reloaded in the loop.
SCRATCH_SPILL = """
0000000000003000 <k>:
\ts_load_dwordx2 s[8:9], s[0:1], 0x40  // 000000003000: C0060200 00000040
\tscratch_store_dword off, v4, off offset:8  // 000000003008: DC700008 007C0400
\ts_mov_b32 s12, 0  // 000000003010: BE8C0380
\tscratch_load_dword v4, off, off offset:8  // 000000003014: DC500008 047C0000
\ts_add_i32 s12, s12, 1  // 000000003018: 810C810C
\ts_cmp_lt_i32 s12, 4  // 00000000301C: BF04840C
\ts_cbranch_scc1 -4  // 000000003020: BF85FFFC
\ts_endpgm  // 000000003024: BF810000
"""

# Diff pair. B adds one VALU to the loop body of A; both loops are at trip 8.
DIFF_A = """
0000000000004000 <k>:
\ts_load_dwordx2 s[8:9], s[0:1], 0x40  // 000000004000: C0060200 00000040
\ts_waitcnt lgkmcnt(0)  // 000000004008: BF8CC07F
\ts_mov_b32 s12, 0  // 00000000400C: BE8C0380
\tv_add_u32 v3, 1, v3  // 000000004010: 68060681
\ts_add_i32 s12, s12, 1  // 000000004014: 810C810C
\ts_cmp_lt_i32 s12, 4  // 000000004018: BF04840C
\ts_cbranch_scc1 -4  // 00000000401C: BF85FFFC
\ts_endpgm  // 000000004020: BF810000
"""

DIFF_B = """
0000000000005000 <k>:
\ts_load_dwordx2 s[8:9], s[0:1], 0x40  // 000000005000: C0060200 00000040
\ts_waitcnt lgkmcnt(0)  // 000000005008: BF8CC07F
\ts_mov_b32 s12, 0  // 00000000500C: BE8C0380
\tv_add_u32 v3, 1, v3  // 000000005010: 68060681
\tv_add_u32 v4, 1, v4  // 000000005014: 68080881
\ts_add_i32 s12, s12, 1  // 000000005018: 810C810C
\ts_cmp_lt_i32 s12, 4  // 00000000501C: BF04840C
\ts_cbranch_scc1 -5  // 000000005020: BF85FFFB
\ts_endpgm  // 000000005024: BF810000
"""


def _audit(listing, *, meta=None, args=ARGS, arch="gfx950"):
    return rp.audit_listing(
        "k",
        listing,
        args=args,
        meta=meta or {},
        kernarg_sgpr_base=0,
        arch=arch,
    )


def test_loop_detection_and_depth():
    ka = _audit(GATES)
    assert [lp.label for lp in ka.cfg.loops] == ["L0x100c"]
    (loop,) = ka.cfg.loops
    assert loop.depth == 1 and loop.parent is None
    depth = {i.mnem: i.depth for i in ka.insns}
    assert depth["s_load_dwordx4"] == 0 and depth["s_mov_b32"] == 0
    assert depth["s_add_i32"] == 1 and depth["s_cbranch_scc1"] == 1
    # Without trip counts the impacted tier stays symbolic.
    assert rp.tiers(ka)["impacted"]["weighted_by_class"] is None


def test_kernarg_loads_are_prologue_and_gates_split_scc_from_vcc():
    ka = _audit(GATES)
    res = rp.kernarg_residency(ka)
    # One prologue load covers all four dwords.
    assert all(res[n]["loads"] == 1 and res[n]["loads_in_loop"] == 0 for n in res)
    gates = {
        (e.kind, e.depth): set(e.args)
        for e in ka.taint.events
        if e.kind.startswith("gate_")
    }
    assert gates == {("gate_scc", 1): {"nq_magic"}, ("gate_vcc", 1): {"scale"}}
    assert "divergent-gate" in res["scale"]["residency"]
    assert "VGPR-copy" in res["scale"]["residency"]
    assert "divergent-gate" not in res["nq_magic"]["residency"]
    assert res["nq_shift"]["residency"] == []  # loaded, never used


def test_kernarg_load_inside_loop_is_reported_at_loop_depth():
    ka = _audit(LOAD_IN_LOOP)
    res = rp.kernarg_residency(ka)
    assert res["nq_magic"]["loads"] == 1
    assert res["nq_magic"]["loads_in_loop"] == 1
    assert res["nq_magic"]["load_sites"] == ["0x6004(d1,w1)"]


def test_sgpr_lane_spill_is_classified_with_loop_depth():
    ka = _audit(LANE_SPILL)
    spills = rp.spill_report(ka, rp.register_budget(ka))
    assert spills["sgpr_lane_writes"] == 1
    assert spills["sgpr_lane_write_depth"] == {"0": 1}
    assert spills["sgpr_lane_reads"] == 1
    assert spills["sgpr_lane_read_depth"] == {"1": 1}
    assert spills["sgpr_lane_vgprs"] == [5]
    assert spills["vgpr_scratch_stores"] == 0


def test_vgpr_scratch_spill_is_classified_and_flags_idle_agpr_budget():
    ka = _audit(SCRATCH_SPILL, meta={".vgpr_count": "40", ".agpr_count": "0"})
    spills = rp.spill_report(ka, rp.register_budget(ka))
    assert spills["vgpr_scratch_stores"] == 1 and spills["vgpr_scratch_loads"] == 1
    assert spills["vgpr_scratch_depth"] == {"0": 1, "1": 1}
    assert spills["sgpr_lane_writes"] == 0
    # 40 VGPRs at eight waves leave 24 registers of headroom in the unified file.
    assert spills["scratch_with_idle_agpr_budget"] is True


def test_register_budget_reports_occupancy_step_headroom():
    ka = _audit(
        SCRATCH_SPILL,
        meta={".vgpr_count": "65", ".agpr_count": "0", ".sgpr_count": "20"},
    )
    regs = rp.register_budget(ka)
    # 72 allocated VGPRs cap the kernel at seven waves per SIMD. Eight waves
    # need the file at 64 VGPRs, so eight must go.
    assert regs["occupancy_waves_per_simd"] == 7
    assert regs["headroom_at_occupancy"] == 0
    assert regs["reduction_to_next"] == 8


def test_kernarg_pointer_sgpr_follows_the_user_sgpr_layout():
    # Enabling dispatch_ptr before the kernarg pointer moves the pointer to s[2:3].
    assert rp.user_sgpr_layout(1 << 3) == ([("kernarg_segment_ptr", 0, 2)], 2)
    layout, total = rp.user_sgpr_layout((1 << 1) | (1 << 3))
    assert layout == [("dispatch_ptr", 0, 2), ("kernarg_segment_ptr", 2, 2)]
    assert total == 4


def test_metadata_yaml_yields_kernel_fields_and_arguments():
    notes = """Displaying notes found in: .note
    AMDGPU Metadata:
        ---
amdhsa.target:   amdgcn-amd-amdhsa--gfx950
amdhsa.kernels:
  - .agpr_count:     0
    .args:
      - .address_space:  global
        .name:           out_ptr
        .offset:         0
        .size:           8
        .value_kind:     global_buffer
      - .name:           scale
        .offset:         8
        .size:           4
        .value_kind:     by_value
    .name:           k
    .sgpr_count:     20
    .vgpr_count:     40
"""
    arch, kernels = rp.parse_metadata(notes)
    assert arch == "gfx950"
    (k,) = kernels
    assert k.name == "k" and k.fields[".vgpr_count"] == "40"
    assert [(a.name, a.offset, a.size) for a in k.args] == [
        ("out_ptr", 0, 8),
        ("scale", 8, 4),
    ]


def test_parse_trips_accepts_labels_and_hex_addresses():
    assert rp.parse_trips(["0x4010=8", "L0x5010=3"]) == {"L0x4010": 8, "L0x5010": 3}


def test_three_tier_diff_of_two_synthetic_kernels():
    a = _audit(DIFF_A)
    b = _audit(DIFF_B)
    trips = {"L0x4010": 8, "L0x5010": 8}
    assert rp.tiers(a, trips)["impacted"]["weighted_by_class"]["VALU"] == 8

    dd = rp.diff_audits(a, b, trips)
    # Static: exactly one extra VALU. Per wave: unchanged (the new op is in the loop).
    assert dd["static_delta"]["VALU"] == 1
    assert sum(dd["static_delta"].values()) == 1
    assert set(dd["per_wave_delta"].values()) == {0}
    # Impacted: the loop runs eight times, so eight more VALU issues.
    assert dd["weighted_delta"]["VALU"] == 8
    assert sum(dd["weighted_delta"].values()) == 8
    # Heuristic exposure: the new VALU is outside any memory shadow and MFMA
    # block, so it is one more exposed candidate and no scheduling boundary.
    assert dd["exposure_heuristic_delta"] == {
        "exposed_candidates": 1,
        "scheduling_boundaries": 0,
    }
    assert dd["added_in_b"]["static"] == {"VALU": 1}
    assert dd["added_in_b"]["in_loops"] == {"VALU": 1}
