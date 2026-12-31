# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the minimal standalone AMDGPU .hsaco register report CLI."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest import mock

import pytest

from rocke.assets import dsl_docs_dir


def _script_path() -> Path:
    # Installed tests stage the CLI beside this module; checkouts use dsl_docs.
    staged = Path(__file__).resolve().with_name("reg_report.py")
    if staged.is_file():
        return staged
    candidate = (
        dsl_docs_dir()
        / "optimization"
        / "utilities"
        / "tools"
        / "utils"
        / "reg_report.py"
    )
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(f"reg_report.py not found at {staged} or {candidate}")


@pytest.fixture(scope="module")
def rr() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rocke_reg_report", _script_path())
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_BASE = 0x1600


def _asm(
    lines: list[str],
    *,
    kernel: str = "k",
    sources: dict[int, str] | None = None,
) -> str:
    """Build synthetic llvm-objdump -d -l output matching ROCm's trailing-label format."""
    out = [
        "",
        "kernel.hsaco:\tfile format elf64-amdgpu",
        "",
        f"{_BASE:016x} <{kernel}>:",
    ]
    for i, line in enumerate(lines):
        if sources and i in sources:
            out.append(f"; {sources[i]}")
        label = ""
        if " -> " in line:
            line, target = line.split(" -> ")
            off = 4 * int(target)
            label = f" <{kernel}>" if off == 0 else f" <{kernel}+0x{off:x}>"
        op, _, args = line.partition(" ")
        body = f"\t{op} {args}".rstrip()
        out.append(f"{body} // {_BASE + 4 * i:012X}: 00000000{label}")
    return "\n".join(out) + "\n"


def _meta(**overrides: int) -> dict[str, int]:
    base = {
        "vgpr_count": 32,
        "agpr_count": 0,
        "sgpr_count": 16,
        "vgpr_spill_count": 0,
        "sgpr_spill_count": 0,
        "private_segment_fixed_size": 0,
        "group_segment_fixed_size": 0,
        "max_flat_workgroup_size": 256,
    }
    base.update(overrides)
    return base


def _notes(
    arch: str = "gfx950",
    kernels: list[dict[str, object]] | None = None,
) -> str:
    if kernels is None:
        kernels = [{}]
    lines = ["Displaying notes found in: .note", "amdhsa.kernels:"]
    for idx, k in enumerate(kernels):
        name = k.get("name", f"k{idx}" if len(kernels) > 1 else "k")
        vals: dict[str, object] = {**_meta(), "name": name, "symbol": f"{name}.kd"}
        vals.update(k)
        first = True
        for key, val in vals.items():
            if val is None:
                continue
            prefix = "  - " if first else "    "
            first = False
            lines.append(f"{prefix}.{key}: {val}")
    lines.append(f"amdhsa.target: amdgcn-amd-amdhsa--{arch}")
    lines.append("...")
    return "\n".join(lines) + "\n"


def test_loop_back_edge_keeps_loop_carried_value_live_when_not_read_after_loop(rr):
    # v2 is ONLY read at the loop head (i3), NOT after the loop (i9 reads v0 only).
    # Dropping the back-edge i8 -> i3 drops occupied[6..8] from 2 to 1.
    prog = [
        "v_mov_b32 v0, 1",  # 0 pre-loop value used after loop
        "v_mov_b32 v2, 0",  # 1 initial loop-carried value
        "s_mov_b32 s0, 4",  # 2
        "v_add_f32 v1, v2, v2",  # 3 loop head: reads loop-carried v2
        "v_mov_b32 v3, 7",  # 4 temp inside loop
        "v_add_f32 v2, v1, v3",  # 5 updates v2 for next iteration via back-edge
        "s_sub_i32 s0, s0, 1",  # 6
        "s_cmp_lg_u32 s0, 0",  # 7
        "s_cbranch_scc1 0 -> 3",  # 8 back-edge keeps v2 live at i6..i8
        "v_add_f32 v4, v0, v0",  # 9 uses v0 only (NOT v2)
        "s_endpgm",  # 10
    ]
    res = rr.analyse_liveness(rr.parse_disassembly(_asm(prog), "k"))
    assert res["occupied_counts"] == [1, 2, 2, 2, 3, 3, 2, 2, 2, 1, 0]
    assert (res["peak_total"], res["peak_vgpr"], res["peak_agpr"]) == (3, 3, 0)
    assert res["peak_addr"] == _BASE + 4 * 4


def test_out_of_line_cold_block_and_diamond_branch_require_cfg_edges(rr):
    # Out-of-line cold block placed AFTER s_endpgm: without the forward s_cbranch edge,
    # backward liveness never propagates the cold block's read of v0 back across i1.
    out_of_line = [
        "v_mov_b32 v0, 1",  # 0
        "s_cbranch_scc1 0 -> 4",  # 1 jumps past s_endpgm into cold block
        "v_mov_b32 v6, 0",  # 2 hot path does NOT read v0
        "s_endpgm",  # 3
        "v_mov_b32 v1, 1",  # 4 cold block: v0 live-in + v1 written -> 2
        "v_mov_b32 v2, 2",  # 5 v0,v1 live-in + v2 written -> 3
        "v_mov_b32 v3, 3",  # 6 peak: v0,v1,v2 live-in + v3 written -> 4
        "v_add_f32 v4, v1, v2",  # 7
        "v_fma_f32 v5, v0, v3, v4",  # 8 reads pre-branch v0
        "s_endpgm",  # 9
    ]
    res = rr.analyse_liveness(rr.parse_disassembly(_asm(out_of_line), "k"))
    assert res["peak_total"] == 4
    assert res["peak_addr"] == _BASE + 4 * 6
    assert res["occupied_counts"][1] == 1  # v0 is live across branch for cold block
    assert res["occupied_counts"][2] == 1  # hot path only holds v6

    # Diamond branch: arm A jumps over arm B via unconditional s_branch.
    # Without s_branch, arm B's read of v0 falsely stays live across arm A.
    diamond = [
        "v_mov_b32 v0, 1",  # 0
        "s_cbranch_scc1 0 -> 4",  # 1
        "v_mov_b32 v1, 2",  # 2 arm A: v0 is DEAD here (only v1 held -> 1)
        "s_branch 0 -> 5",  # 3 skips arm B
        "v_add_f32 v1, v0, v0",  # 4 arm B: reads v0
        "v_mov_b32 v2, v1",  # 5 join: reads v1
        "s_endpgm",  # 6
    ]
    dres = rr.analyse_liveness(rr.parse_disassembly(_asm(diamond), "k"))
    assert dres["occupied_counts"][2] == 1


def test_may_defined_seeds_v0_entry_and_ignores_never_written_registers(rr):
    # v0 is seeded as kernel-entry work-item ID: at i0, v0 stays live-out alongside v1 -> 2.
    entry = ["v_mov_b32 v1, v0", "v_add_f32 v2, v1, v0", "s_endpgm"]
    eres = rr.analyse_liveness(rr.parse_disassembly(_asm(entry), "k"))
    assert eres["occupied_counts"] == [2, 2, 0]

    # Reading two never-written registers (v5, v6) is filtered by may-defined:
    # only the defined v1 is counted (1); dropping may-defined would count {v5, v6} = 2.
    undef = ["v_add_f32 v1, v5, v6", "v_mov_b32 v2, v1", "s_endpgm"]
    ures = rr.analyse_liveness(rr.parse_disassembly(_asm(undef), "k"))
    assert ures["occupied_counts"] == [1, 1, 0]


def test_mfma_zero_acc_and_gfx950_scaled_mfma_preserve_all_source_operands(rr):
    setup = [f"v_mov_b32 v{i}, 0" for i in range(20)]
    acc = rr.analyse_liveness(
        rr.parse_disassembly(
            _asm(
                setup
                + [
                    "v_mfma_f32_32x32x8_f16 v[0:15], v[16:17], v[18:19], v[0:15]",
                    "v_mov_b32 v30, v0",
                    "s_endpgm",
                ]
            ),
            "k",
        )
    )
    fresh = rr.analyse_liveness(
        rr.parse_disassembly(
            _asm(
                setup
                + [
                    "v_mfma_f32_32x32x8_f16 v[0:15], v[16:17], v[18:19], 0",
                    "v_mov_b32 v30, v0",
                    "s_endpgm",
                ]
            ),
            "k",
        )
    )
    assert acc["occupied_counts"][20] == 20
    assert acc["peak_total"] == 20
    # Zero-acc kills old v[0:15]; at i20, 4 inputs live-in vs 16 written -> 16.
    assert fresh["occupied_counts"][20] == 16
    assert fresh["peak_total"] == 16

    # gfx950 scaled MFMA with C=0 still reads scale VGPRs v20 and v21 (ops[4:6]).
    scale_prog = [
        *[f"v_mov_b32 v{i}, 0" for i in range(4, 22)],  # 18 regs: v4..v21
        "v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[4:11], v[12:19], 0, v20, v21 op_sel_hi:[0,0,0]",
        "v_mov_b32 v30, v0",
        "s_endpgm",
    ]
    sres = rr.analyse_liveness(rr.parse_disassembly(_asm(scale_prog), "k"))
    assert sres["occupied_counts"][18] == 18


def test_vgpr_and_agpr_ranges_are_counted_separately(rr):
    prog = [
        "v_mov_b32 v0, 0",
        "global_load_dwordx4 v[4:7], v0, s[0:1]",
        "v_mfma_f32_16x16x16_f16 a[0:3], v[4:5], v[6:7], 0",
        "v_accvgpr_read_b32 v1, a0",
        "v_add_f32 v2, v1, v4",
        "s_endpgm",
    ]
    res = rr.analyse_liveness(rr.parse_disassembly(_asm(prog), "k"))
    # At i2 (mfma): live-in is v[4:7] (4 VGPR), live-out is v4 + a[0:3] (1 VGPR, 4 AGPR -> 5).
    assert (res["peak_total"], res["peak_vgpr"], res["peak_agpr"]) == (5, 1, 4)
    assert res["peak_addr"] == _BASE + 4 * 2

    with pytest.raises(rr.ReportError, match="invalid register range"):
        rr.reg_mask("v[7:4]")
    with pytest.raises(rr.ReportError, match="invalid register range"):
        rr.reg_mask("a[510:512]")


@pytest.mark.parametrize(
    ("op", "expected_held_before"),
    [
        ("v_writelane_b32 v1, s0, 0", 2),
        ("v_mov_b32_dpp v1, v2 row_shr:1 row_mask:0xf bank_mask:0xf", 2),
        (
            "v_add_f32_sdwa v1, v2, v2 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE "
            "src0_sel:DWORD src1_sel:DWORD",
            2,
        ),
        ("v_mad_u16 v1, v2, v2, v2 op_sel:[0,0,0,1]", 2),
        ("v_cvt_f16_f32_e32 v1, v2", 2),
        ("v_lshlrev_b16_e32 v1, v2, v2", 2),
        ("v_cvt_pk_fp8_f32 v1, v2, v2", 2),
        ("v_cvt_sr_fp8_f32 v1, v2, v2", 2),
        ("v_cvt_scalef32_pk_fp4_f32 v1, v2, v2, v2", 2),
        ("v_add_f32_e32 v1, v2, v2", 1),
        # Full 32-bit results from narrow sources (destination type decides).
        ("v_cvt_f32_f16_e32 v1, v2", 1),
        ("v_cvt_f32_bf16_e32 v1, v2", 1),
        ("v_pk_add_f16 v1, v2, v2", 1),
        ("v_pk_fma_f16 v1, v2, v2, v2", 1),
        ("v_dot2_f32_f16 v1, v2, v2, v2", 1),
        ("v_cvt_pkrtz_f16_f32 v1, v2, v2", 1),
        ("v_mad_u32_u16 v1, v2, v2, v2", 1),
        ("v_cvt_f32_fp8_e32 v1, v2", 1),
        ("v_cvt_f32_bf8_e32 v1, v2", 1),
        ("v_cvt_scalef32_pk_f16_fp8 v1, v2, v2", 1),
        ("v_cvt_sr_pk_f16_f32 v1, v2, v2, v2", 1),
        # Wide multi-register destinations: v0 is never read, so it stays dead.
        ("v_cvt_pk_f32_fp8_e32 v[0:1], v2", 1),
        ("v_cvt_pk_f32_bf8_e32 v[0:1], v2", 1),
        ("v_cvt_scalef32_2xpk16_fp6_f32 v[0:5], v[2:17], v[2:17], v2", 1),
    ],
)
def test_partial_vs_full_write_liveness(rr, op, expected_held_before):
    prog = [
        "v_mov_b32 v1, 1",
        "v_mov_b32 v2, 2",
        op,
        "v_add_f32 v3, v1, v2",
        "s_endpgm",
    ]
    res = rr.analyse_liveness(rr.parse_disassembly(_asm(prog), "k"))
    assert res["occupied_counts"][1] == expected_held_before


def test_transposed_lds_read_and_packed_op_with_op_sel_are_full_writes(rr):
    tr_prog = [
        "v_mov_b32 v0, 0",
        "v_mov_b32 v1, 0",
        "v_mov_b32 v2, 0",
        "ds_read_b64_tr_b16 v[0:1], v2",
        "v_add_f32 v3, v0, v1",
        "s_endpgm",
    ]
    assert (
        rr.analyse_liveness(rr.parse_disassembly(_asm(tr_prog), "k"))[
            "occupied_counts"
        ][3]
        == 2
    )

    pk_prog = [
        "v_mov_b32 v2, 1",
        "v_mov_b32 v3, 1",
        "v_mov_b32 v4, 1",
        "v_mov_b32 v5, 1",
        "v_pk_add_f32 v[2:3], v[4:5], v[4:5] op_sel:[1,0] op_sel_hi:[1,1]",
        "v_add_f32 v6, v2, v3",
        "s_endpgm",
    ]
    assert (
        rr.analyse_liveness(rr.parse_disassembly(_asm(pk_prog), "k"))[
            "occupied_counts"
        ][3]
        == 2
    )


def test_memory_cmp_indexed_call_and_unknown_ops_liveness_rules(rr):
    # Scalar-dest VALU (v_cmp/v_cmpx), LDS DMA, ds_gws_init, and non-returning DS atomic
    # read their VGPR operands without defining one; returning DS atomic and tbuffer load do.
    assert rr.use_def("v_cmpx_lt_i32_e32", "vcc, v1, v2") == (
        rr.reg_mask("v1, v2"),
        0,
        False,
        False,
    )
    assert rr.use_def("buffer_load_dword", "v1, s[0:3], 0 offen lds") == (
        rr.reg_mask("v1"),
        0,
        False,
        False,
    )
    assert rr.use_def("ds_gws_init", "v0 gds") == (rr.reg_mask("v0"), 0, False, False)
    assert rr.use_def("ds_add_u32", "v1, v2") == (
        rr.reg_mask("v1, v2"),
        0,
        False,
        False,
    )
    assert rr.use_def("ds_add_rtn_u32", "v3, v1, v2") == (
        rr.reg_mask("v1, v2, v3"),
        rr.reg_mask("v3"),
        True,
        False,
    )
    assert rr.use_def(
        "tbuffer_load_format_x",
        "v1, v2, s[0:3], 0 format:[BUF_DATA_FORMAT_32,BUF_NUM_FORMAT_FLOAT] offen",
    ) == (rr.reg_mask("v2"), rr.reg_mask("v1"), False, False)
    assert rr.use_def("global_load_short_d16", "v1, v[2:3], off") == (
        rr.reg_mask("v1, v[2:3]"),
        rr.reg_mask("v1"),
        True,
        False,
    )

    # Relative GPR indexing (s_set_gpr_idx_on) and unrecognized op families are conservative and flagged.
    for op, args in (
        ("s_set_gpr_idx_on", "s0, gpr_idx(SRC0)"),
        ("mystery_op", "v1, v2"),
    ):
        u, _, _, unk = rr.use_def(op, args)
        assert (u, unk) == (rr.ALL_REGS, True)

    # s_swappc keeps fall-through may-defined values across the call and flags unknown_targets.
    call_prog = [
        "v_mov_b32 v1, 1",
        "v_mov_b32 v2, 2",
        "s_swappc_b64 s[30:31], s[4:5]",
        "v_add_f32 v3, v1, v2",
        "s_endpgm",
    ]
    cres = rr.analyse_liveness(rr.parse_disassembly(_asm(call_prog), "k"))
    assert cres["unknown_targets"] == 1
    assert cres["occupied_counts"][2] == 3  # v0 (entry) + v1 + v2 conservative at call
    assert cres["occupied_counts"][3] == 2  # v1, v2 remain may-defined after call


def test_occupancy_ceiling_and_binding_resources_gfx942_and_gfx950(rr):
    # VGPR-bound: 168 VGPR -> 3 waves/SIMD -> 3 wg/CU at wg=256.
    occ = rr.compute_occupancy("gfx950", _meta(vgpr_count=168, sgpr_count=48), 256)
    assert (occ["waves_per_simd"], occ["workgroups_per_cu"], occ["bound_by"]) == (
        3,
        3,
        ["vgpr"],
    )

    # Unified VGPR+AGPR pool: vgpr_count=68 already includes agpr_count=16 (68 -> 72 -> 7 waves/SIMD).
    occ_agpr = rr.compute_occupancy(
        "gfx950", _meta(vgpr_count=68, agpr_count=16, max_flat_workgroup_size=64), 64
    )
    assert (
        occ_agpr["waves_per_simd"],
        occ_agpr["workgroups_per_cu"],
        occ_agpr["bound_by"],
    ) == (7, 28, ["vgpr"])

    # Compiler/hardware LDS boundaries with allocation granules (gfx942: 512 B,
    # gfx950: 1280 B): 40000 B gives 1 wg/CU on gfx942 vs 4 on gfx950.
    occ_942 = rr.compute_occupancy("gfx942", _meta(group_segment_fixed_size=40000), 256)
    occ_950 = rr.compute_occupancy("gfx950", _meta(group_segment_fixed_size=40000), 256)
    assert (occ_942["workgroups_per_cu"], occ_942["bound_by"]) == (1, ["lds"])
    assert (occ_950["workgroups_per_cu"], occ_950["bound_by"]) == (4, ["lds"])
    for lds_b, expected_wgs in ((21504, 3), (21505, 2), (32768, 2), (32769, 1)):
        got = rr.compute_occupancy("gfx942", _meta(group_segment_fixed_size=lds_b), 256)
        assert (got["workgroups_per_cu"], got["bound_by"]) == (expected_wgs, ["lds"])
    for lds_b, expected_wgs in (
        (32000, 5),
        (32001, 4),
        (32768, 4),
        (53760, 3),
        (53761, 2),
        (54613, 2),
    ):
        got = rr.compute_occupancy("gfx950", _meta(group_segment_fixed_size=lds_b), 256)
        assert (got["workgroups_per_cu"], got["bound_by"]) == (expected_wgs, ["lds"])

    # Small workgroup clamped to exact LDS workgroup cap (100000 B -> 1 wg/CU on gfx950).
    occ_small = rr.compute_occupancy(
        "gfx950", _meta(group_segment_fixed_size=100000), 128
    )
    assert (
        occ_small["waves_per_simd"],
        occ_small["workgroups_per_cu"],
        occ_small["bound_by"],
    ) == (1, 1, ["lds"])

    # Exact llc-verified SGPR boundary: 100 SGPRs still allows 8 waves/SIMD; 101 drops to 7.
    occ_s100 = rr.compute_occupancy("gfx950", _meta(sgpr_count=100), 256)
    occ_s101 = rr.compute_occupancy("gfx950", _meta(sgpr_count=101), 256)
    assert (occ_s100["waves_per_simd"], occ_s100["bound_by"]) == (8, [])
    assert (occ_s101["waves_per_simd"], occ_s101["bound_by"]) == (7, ["sgpr"])

    # Tied LDS + VGPR binding (256 VGPR -> 2 waves/SIMD; 60000 B LDS on gfx950 -> 2 wg/CU -> 2 waves/SIMD).
    tied = rr.compute_occupancy(
        "gfx950", _meta(vgpr_count=256, group_segment_fixed_size=60000), 256
    )
    assert tied["bound_by"] == ["lds", "vgpr"]

    # Whole-workgroup packing: wg=768 (12 waves/wg) fits at most 2 wg/CU -> 6 waves/SIMD.
    occ_768 = rr.compute_occupancy("gfx950", _meta(max_flat_workgroup_size=768), 768)
    assert (
        occ_768["waves_per_simd"],
        occ_768["workgroups_per_cu"],
        occ_768["bound_by"],
    ) == (6, 2, ["workgroup"])
    occ_768_lds = rr.compute_occupancy(
        "gfx950", _meta(max_flat_workgroup_size=768, group_segment_fixed_size=8192), 768
    )
    assert (
        occ_768_lds["waves_per_simd"],
        occ_768_lds["workgroups_per_cu"],
        occ_768_lds["bound_by"],
    ) == (6, 2, ["workgroup"])

    # Hardware-maximum occupancy renders "bound by: none (hardware max)".
    hw_meta = _meta(vgpr_count=16, max_flat_workgroup_size=64)
    hw_occ = rr.compute_occupancy("gfx950", hw_meta, 64)
    hw_live = rr.analyse_liveness(
        rr.parse_disassembly(_asm(["v_mov_b32 v1, 1", "s_endpgm"]), "k")
    )
    assert "bound by: none (hardware max)" in rr.format_report(
        "gfx950", "k", hw_meta, hw_occ, hw_live
    )


def test_source_line_attribution_with_partial_write_and_without_debug_info(rr):
    prog = [
        "v_mov_b32 v0, 1",  # 0 killed before peak
        "v_mov_b32 v0, 5",  # 1 reaches peak (kern.py:20)
        "v_writelane_b32 v0, s0, 0",  # 2 partial write: earliest reaching def stays kern.py:20
        "v_mov_b32 v1, 6",  # 3 reaches peak (kern.py:25)
        "v_mov_b32 v2, 7",  # 4 first peak: v0,v1 live-in + v2 written -> 3 (kern.py:30)
        "v_add_f32 v3, v0, v1",  # 5 plateau: v0,v1,v2 live-in -> 3
        "v_add_f32 v4, v3, v2",  # 6
        "s_endpgm",
    ]
    sources = {
        0: "/src/kern.py:10",
        1: "/src/kern.py:20",
        2: "/src/kern.py:22",
        3: "/src/kern.py:25",
        4: "/src/kern.py:30",
        5: "/src/kern.py:40",
    }
    with_dbg = rr.analyse_liveness(
        rr.parse_disassembly(_asm(prog, sources=sources), "k")
    )
    assert with_dbg["has_debug"] is True
    assert with_dbg["peak_source"] == "kern.py:30"
    assert with_dbg["top_sources"] == [
        ("kern.py:20", 1),
        ("kern.py:25", 1),
        ("kern.py:30", 1),
    ]

    # Compiler-generated line 0 clears source attribution rather than attributing to line 0.
    with_line0 = rr.parse_disassembly(
        _asm(prog, sources={0: "/src/kern.py:10", 1: "/src/kern.py:0"}), "k"
    )
    assert with_line0[0].source == "kern.py:10"
    assert with_line0[1].source is None

    no_dbg = rr.analyse_liveness(rr.parse_disassembly(_asm(prog), "k"))
    assert no_dbg["has_debug"] is False
    meta = _meta(vgpr_count=16, max_flat_workgroup_size=64)
    occ = rr.compute_occupancy("gfx950", meta, 64)
    text_no_dbg = rr.format_report("gfx950", "k", meta, occ, no_dbg)
    assert "top source lines at peak:" not in text_no_dbg


def test_clean_cfg_emits_no_warning_and_unknown_op_alone_emits_warning(rr):
    meta = _meta(vgpr_count=16, max_flat_workgroup_size=64)
    occ = rr.compute_occupancy("gfx950", meta, 64)

    clean_live = rr.analyse_liveness(
        rr.parse_disassembly(_asm(["v_mov_b32 v1, 1", "s_endpgm"]), "k")
    )
    clean_text = rr.format_report("gfx950", "k", meta, occ, clean_live)
    assert "warning:" not in clean_text

    # Unmodeled/indexed op alone (0 unknown_targets, 1 unknown_ops) still triggers warning.
    unk_live = rr.analyse_liveness(
        rr.parse_disassembly(
            _asm(["v_mov_b32 v1, 1", "s_set_gpr_idx_on s0, gpr_idx(SRC0)", "s_endpgm"]),
            "k",
        )
    )
    unk_text = rr.format_report("gfx950", "k", meta, occ, unk_live)
    assert (
        "warning: 0 unresolvable control transfer(s), 1 unmodeled/indexed op(s)"
        in unk_text
    )


def test_rocm_path_takes_precedence_over_generic_path(rr, tmp_path, monkeypatch):
    fake_bin = tmp_path / "rocm" / "llvm" / "bin"
    fake_bin.mkdir(parents=True)
    fake_objdump = fake_bin / "llvm-objdump"
    fake_objdump.write_text("#!/bin/sh\n")
    fake_objdump.chmod(0o755)
    monkeypatch.setenv("ROCM_PATH", str(tmp_path / "rocm"))
    monkeypatch.setattr(rr, "ROCM_DEFAULT_ROOT", tmp_path / "no_rocm")
    monkeypatch.setattr(rr.shutil, "which", lambda _name: "/usr/bin/llvm-objdump")
    assert rr.find_tool("llvm-objdump") == str(fake_objdump)


def test_loud_errors_on_bad_inputs_and_missing_tools(rr, tmp_path, monkeypatch, capsys):
    # Offload bundle refused with NOT_YET_IMPLEMENTED.
    bundle = tmp_path / "bundle.hsaco"
    bundle.write_bytes(rr.BUNDLE_MAGIC + b"-hipv4-amdgcn-amd-amdhsa--gfx950")
    assert rr.main([str(bundle)]) == 2
    err = capsys.readouterr().err
    assert "NOT_YET_IMPLEMENTED" in err and "offload bundle" in err

    # Non-ELF and missing file refused.
    bad = tmp_path / "not_elf.hsaco"
    bad.write_bytes(b"plain text")
    assert rr.main([str(bad)]) == 2
    assert "not an ELF" in capsys.readouterr().err
    assert rr.main([str(tmp_path / "missing.hsaco")]) == 2
    assert "file not found" in capsys.readouterr().err

    # Multi-kernel without --kernel refused; with --kernel succeeds; unknown --kernel refused.
    two = _notes("gfx950", [{"name": "kern_a"}, {"name": "kern_b"}])
    with pytest.raises(rr.ReportError, match="2 kernels.*--kernel"):
        rr.parse_notes(two)
    arch, name, _ = rr.parse_notes(two, kernel="kern_b")
    assert (arch, name) == ("gfx950", "kern_b")
    with pytest.raises(rr.ReportError, match="not found"):
        rr.parse_notes(two, kernel="kern_c")

    # Nameless and duplicate kernel entries refused loudly.
    nameless = _notes("gfx950", [{"name": None, "symbol": None}, {"name": "kern_b"}])
    with pytest.raises(rr.ReportError, match="missing .symbol/.name"):
        rr.parse_notes(nameless)
    dup = _notes("gfx950", [{"name": "kern_a"}, {"name": "kern_a"}])
    with pytest.raises(rr.ReportError, match="duplicate kernel 'kern_a'"):
        rr.parse_notes(dup)

    # Unsupported arch, missing/negative metadata, and invalid max_flat_workgroup_size refused.
    for bad_arch in ("gfx1201", "gfx90a", "gfx9-4-generic"):
        with pytest.raises(
            rr.ReportError, match=f"NOT_YET_IMPLEMENTED: unsupported arch '{bad_arch}'"
        ):
            rr.parse_notes(_notes(bad_arch))
    with pytest.raises(
        rr.ReportError, match="NOT_YET_IMPLEMENTED: unsupported arch 'gfx1201'"
    ):
        rr.compute_occupancy("gfx1201", _meta(), 64)
    with pytest.raises(rr.ReportError, match="missing max_flat_workgroup_size"):
        bad_meta = _meta()
        bad_meta.pop("max_flat_workgroup_size")
        rr.compute_occupancy("gfx950", bad_meta, 64)
    with pytest.raises(rr.ReportError, match="missing ELF note fields: vgpr_count"):
        rr.parse_notes(_notes("gfx950", [{"vgpr_count": None}]))
    with pytest.raises(rr.ReportError, match="negative metadata"):
        rr.parse_notes(_notes("gfx950", [{"vgpr_count": -4}]))
    with pytest.raises(rr.ReportError, match="invalid max_flat_workgroup_size"):
        rr.parse_notes(_notes("gfx950", [{"max_flat_workgroup_size": 2048}]))

    # Missing llvm-readelf / llvm-objdump refused loudly.
    monkeypatch.delenv("ROCM_PATH", raising=False)
    monkeypatch.setattr(rr, "ROCM_DEFAULT_ROOT", tmp_path / "no_rocm")
    monkeypatch.setattr(rr.shutil, "which", lambda _name: None)
    for tool in ("llvm-readelf", "llvm-objdump"):
        with pytest.raises(rr.ReportError, match=f"{tool} not found"):
            rr.find_tool(tool)

    # Non-positive --top and out-of-range workgroup_size refused.
    fake_elf = tmp_path / "fake.hsaco"
    fake_elf.write_bytes(rr.ELF_MAGIC + b"\x00" * 32)
    assert rr.main([str(fake_elf), "--top", "0"]) == 2
    assert "--top" in capsys.readouterr().err
    for bad_wg in (0, -64, 512, 4096):
        with pytest.raises(rr.ReportError, match="workgroup_size must be in 1..256"):
            rr.compute_occupancy("gfx950", _meta(max_flat_workgroup_size=256), bad_wg)

    # Subprocess tool failure, missing ELF sections/entries, non-integer metadata,
    # zero/oversized max_flat_workgroup_size, and missing/empty disassembly refused.
    with mock.patch.object(
        rr.subprocess,
        "run",
        side_effect=rr.subprocess.CalledProcessError(
            1, ["/fake/llvm-readelf"], stderr="corrupt ELF"
        ),
    ):
        with pytest.raises(rr.ReportError, match="llvm-readelf failed: corrupt ELF"):
            rr._run(["/fake/llvm-readelf", "--notes", "bad.hsaco"])
    with pytest.raises(rr.ReportError, match="no amdhsa.target"):
        rr.parse_notes("Displaying notes found in: .note\namdhsa.kernels:\n...\n")
    with pytest.raises(rr.ReportError, match="no amdhsa.kernels"):
        rr.parse_notes("amdhsa.target: amdgcn-amd-amdhsa--gfx950\n...\n")
    with pytest.raises(rr.ReportError, match="non-integer metadata"):
        rr.parse_notes(_notes("gfx950", [{"vgpr_count": "not_an_int"}]))
    with pytest.raises(rr.ReportError, match="invalid max_flat_workgroup_size 0"):
        rr.parse_notes(_notes("gfx950", [{"max_flat_workgroup_size": 0}]))
    for bad_max_wg in (0, 2048):
        with pytest.raises(
            rr.ReportError, match=f"invalid max_flat_workgroup_size {bad_max_wg}"
        ):
            rr.compute_occupancy(
                "gfx950", _meta(max_flat_workgroup_size=bad_max_wg), 64
            )
    with pytest.raises(rr.ReportError, match="no kernel entries"):
        rr.parse_notes(_notes("gfx950", []))
    with pytest.raises(rr.ReportError, match="kernel 'missing' not found or empty"):
        rr.parse_disassembly(_asm(["s_endpgm"], kernel="k"), "missing")
    with pytest.raises(rr.ReportError, match="kernel 'k' not found or empty"):
        rr.parse_disassembly(_asm([], kernel="k"), "k")


def test_cli_mocked_pipeline_and_conservative_warning_output(rr, tmp_path, capsys):
    fake_elf = tmp_path / "k.hsaco"
    fake_elf.write_bytes(rr.ELF_MAGIC + b"\x00" * 32)
    notes_txt = _notes(
        "gfx942",
        [
            {
                "name": "my_kern",
                "vgpr_count": 168,
                "agpr_count": 16,
                "group_segment_fixed_size": 1024,
                "max_flat_workgroup_size": 256,
            }
        ],
    )
    disasm_txt = _asm(
        ["v_mov_b32 v1, 1", "s_setpc_b64 s[0:1]"],
        kernel="my_kern",
        sources={0: "/tmp/demo.py:12"},
    )

    def fake_run(argv: list[str]) -> str:
        return notes_txt if "llvm-readelf" in argv[0] else disasm_txt

    with mock.patch.object(
        rr, "find_tool", side_effect=lambda n: f"/fake/{n}"
    ), mock.patch.object(rr, "_run", side_effect=fake_run):
        rc = rr.main([str(fake_elf), "--workgroup-size", "256"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "kernel: my_kern  arch: gfx942" in out
    assert "allocated: VGPR 168 (includes AGPR 16)" in out
    assert "wg_size 256 (override)" in out
    assert (
        "occupancy ceiling (static): 3 wg/CU (3 waves/SIMD, 4 waves/wg)  bound by: vgpr"
        in out
    )
    assert (
        "peak live (static estimate): 2 (2 VGPR, 0 AGPR) at 0x1600 (demo.py:12)" in out
    )
    assert (
        "warning: 1 unresolvable control transfer(s), 0 unmodeled/indexed op(s); "
        "liveness is conservative there" in out
    )
