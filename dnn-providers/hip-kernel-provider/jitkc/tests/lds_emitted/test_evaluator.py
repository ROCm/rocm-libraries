#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests of check_lds_emitted.py's ISA evaluator on hand-written ISA (CPU only, no compiler, no GPU).

  python3 tests/lds_emitted/test_evaluator.py

Each case is a small kernel body in LLVM's listing syntax; the checks are the per-lane LDS addresses the evaluator
reports (a list per lane, or None for "unresolved") and the rows analyze() would print.
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import check_lds_emitted as C  # noqa: E402


def kernel(body):
    lines = ["k:"] + [l.strip() for l in body.strip().splitlines()] + [".Lfunc_end0:"]
    return "\n".join(lines) + "\n"


def addrs(asm, wave=64, workgroup=64, index=0, **kw):
    """Per-lane addresses of the index-th recorded LDS access of wave 0 (first part)."""
    found = C.evaluate(kernel(asm), wave, workgroup, **kw)[0]
    return found[index]["parts"][0][1]


def lanes(fn, wave=64):
    return [fn(l) & 0xFFFFFFFF for l in range(wave)]


class ControlFlow(unittest.TestCase):
    def test_register_reused_across_paths_is_unresolved(self):
        # v1 is lane * 4 on one path and 1 MB on the other: after the join it is neither (a linear walk took the
        # second path's value, an address far outside the allocation)
        asm = """
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 .LBB0_2
            v_lshlrev_b32_e32 v1, 2, v0
            s_branch .LBB0_3
        .LBB0_2:
            v_mov_b32_e32 v1, 0x100000
        .LBB0_3:
            ds_write_b32 v1, v2
            s_endpgm
        """
        self.assertIsNone(addrs(asm))

    def test_register_defined_on_one_path_only_is_unresolved(self):
        asm = """
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 .LBB0_2
            v_lshlrev_b32_e32 v5, 2, v0
        .LBB0_2:
            ds_read_b32 v6, v5
            s_endpgm
        """
        self.assertIsNone(addrs(asm))

    def test_value_equal_on_every_path_is_kept(self):
        asm = """
            v_lshlrev_b32_e32 v1, 3, v0
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 .LBB0_2
            v_mov_b32_e32 v7, 1
            s_branch .LBB0_3
        .LBB0_2:
            v_mov_b32_e32 v7, 2
        .LBB0_3:
            ds_read_b64 v[2:3], v1 offset:16
            s_endpgm
        """
        self.assertEqual(addrs(asm), lanes(lambda l: 8 * l + 16))

    def test_out_of_order_blocks_are_not_loops(self):
        # LLVM places a branch target after the code that jumps back to the join: a backward jump in index order
        # that is no loop (its target does not dominate it)
        asm = """
            v_lshlrev_b32_e32 v1, 2, v0
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 .LBB0_3
        .LBB0_2:
            ds_write_b32 v1, v2
            s_endpgm
        .LBB0_3:
            v_add_nc_u32_e32 v1, 4, v1
            s_branch .LBB0_2
        """
        insts, labels = C.parse_labels(kernel(asm))
        cfg = C.Cfg(insts, labels)
        self.assertEqual(cfg.loops, [])
        self.assertIsNone(addrs(asm, wave=32, workgroup=32))

    def test_loop_variant_register_after_the_loop_is_unresolved(self):
        # v1 starts at lane * 4 and grows by 256 per iteration: inside the loop the first iteration resolves; after
        # it the trip count is unknown
        asm = """
            v_lshlrev_b32_e32 v1, 2, v0
            v_mov_b32_e32 v9, v1
        .LBB0_1:
            ds_write_b32 v1, v2
            v_add_u32_e32 v1, 0x100, v1
            s_add_u32 s6, s6, -1
            s_cmp_lg_u32 s6, 0
            s_cbranch_scc1 .LBB0_1
            ds_read_b32 v3, v1
            ds_read_b32 v4, v9
            s_endpgm
        """
        found = C.evaluate(kernel(asm), 64, 64)[0]
        byi = {f["index"]: f for f in found}
        w, r_var, r_inv = sorted(byi)
        self.assertTrue(byi[w]["in_loop"])
        self.assertEqual(byi[w]["parts"][0][1], lanes(lambda l: 4 * l))
        self.assertIsNone(byi[r_var]["parts"][0][1])
        self.assertEqual(byi[r_inv]["parts"][0][1], lanes(lambda l: 4 * l))

    def test_irreducible_control_flow_is_refused(self):
        asm = """
            s_cbranch_scc1 .LBB0_2
        .LBB0_1:
            s_cbranch_scc0 .LBB0_2
            s_endpgm
        .LBB0_2:
            s_branch .LBB0_1
        """
        insts, labels = C.parse_labels(kernel(asm))
        with self.assertRaises(C.CfgError):
            C.Cfg(insts, labels)


class RangeCheck(unittest.TestCase):
    def test_address_outside_the_allocation_is_an_evaluator_error(self):
        asm = """
            v_lshlrev_b32_e32 v1, 4, v0
            ds_write_b128 v1, v[4:7]
            ds_write_b128 v1, v[4:7] offset:1024
            s_endpgm
        """
        waves = C.evaluate(kernel(asm), 64, 64)
        rows = C.price_rows(waves, C.LDS.load_models(), "gfx942", 1024)
        self.assertEqual(rows[0]["state"], "ok")
        self.assertEqual(rows[0]["cycles"], rows[0]["floor"])
        self.assertTrue(rows[1]["state"].startswith("evaluator error"), rows[1])
        self.assertIsNone(rows[1]["cycles"])


def value(asm, reg, wave=64, **kw):
    """Per-lane value of register `reg` (a VGPR, or an SGPR copied to one) after `asm`, read back as the address of
    a ds_write_b32 at the end (None: unknown)."""
    tail = ""
    if reg.startswith("s"):
        tail = "v_mov_b32_e32 v250, %s\n" % reg
        reg = "v250"
    return addrs(
        asm + "\n" + tail + "ds_write_b32 %s, v251\ns_endpgm" % reg,
        wave=wave,
        workgroup=wave,
        **kw
    )


def scalar(asm, reg, **kw):
    v = value(asm, reg, **kw)
    return None if v is None else v[0]


class Ops(unittest.TestCase):
    """One case per instruction (form) the conv audit found outside the subset."""

    def test_s_cselect_known_and_unknown_scc(self):
        known = "s_mov_b32 s4, 5\ns_cmp_gt_u32 s4, 3\ns_cselect_b32 s5, 0x40, 0x80"
        self.assertEqual(scalar(known, "s5"), 0x40)
        self.assertEqual(
            scalar(known.replace("s_cmp_gt_u32 s4, 3", "s_cmp_lt_u32 s4, 3"), "s5"),
            0x80,
        )
        # SCC unknown: both sides; equal sides are known
        self.assertIsNone(
            scalar("s_cmp_gt_u32 s9, 3\ns_cselect_b32 s5, 0x40, 0x80", "s5")
        )
        self.assertEqual(
            scalar("s_cmp_gt_u32 s9, 3\ns_cselect_b32 s5, 0x40, 0x40", "s5"), 0x40
        )

    def test_s_cselect_b64(self):
        asm = "s_mov_b32 s4, 1\ns_cmp_eq_u32 s4, 1\ns_mov_b64 s[6:7], 0x30\ns_cselect_b64 s[8:9], s[6:7], 0"
        self.assertEqual(scalar(asm, "s8"), 0x30)
        self.assertEqual(scalar(asm, "s9"), 0)

    def test_scc_from_salu_ops(self):
        # s_and_b32 sets SCC = result != 0; s_add_u32 the carry
        self.assertEqual(
            scalar(
                "s_mov_b32 s4, 6\ns_and_b32 s5, s4, 1\ns_cselect_b32 s6, 1, 2", "s6"
            ),
            2,
        )
        self.assertEqual(
            scalar(
                "s_mov_b32 s4, -1\ns_add_u32 s5, s4, 1\ns_cselect_b32 s6, 1, 2", "s6"
            ),
            1,
        )
        # an unmodelled SALU op leaves SCC unknown
        self.assertIsNone(
            scalar(
                "s_mov_b32 s4, 6\ns_cmp_eq_u32 s4, 6\ns_quadmask_b32 s5, s4\ns_cselect_b32 s6, 1, 2",
                "s6",
            )
        )

    def test_v_cndmask(self):
        # VCC from v_cmp: lanes 0..31 (32 > lane)
        e32 = "v_cmp_gt_u32_e32 vcc, 32, v0\nv_cndmask_b32_e32 v1, 0x100, v2, vcc"
        got = value("v_mov_b32_e32 v2, 0x200\n" + e32, "v1")
        self.assertEqual(got, lanes(lambda l: 0x200 if l < 32 else 0x100))
        e64 = "v_cmp_gt_u32_e64 s[2:3], 32, v0\nv_cndmask_b32_e64 v1, 0x100, 0x200, s[2:3]"
        self.assertEqual(value(e64, "v1"), lanes(lambda l: 0x200 if l < 32 else 0x100))
        # wave32: the mask in vcc_lo
        w32 = "v_cmp_gt_u32_e32 vcc_lo, 4, v0\nv_cndmask_b32_e32 v1, 8, 16, vcc_lo"
        self.assertEqual(
            value(w32, "v1", wave=32), lanes(lambda l: 16 if l < 4 else 8, 32)
        )
        # an unknown mask: both sides, unknown where they differ
        self.assertIsNone(
            value(
                "v_cmp_gt_u32_e32 vcc, s9, v0\nv_cndmask_b32_e32 v1, 0x100, 0x200, vcc",
                "v1",
            )
        )
        self.assertEqual(
            value(
                "v_cmp_gt_u32_e32 vcc, s9, v0\nv_cndmask_b32_e32 v1, 0x100, 0x100, vcc",
                "v1",
            ),
            lanes(lambda l: 0x100),
        )

    def test_s_mulk_i32(self):
        self.assertEqual(scalar("s_mov_b32 s4, 7\ns_mulk_i32 s4, 0x60", "s4"), 7 * 0x60)
        self.assertEqual(
            scalar("s_mov_b32 s4, 3\ns_mulk_i32 s4, 0xfff0", "s4"),
            (3 * -16) & 0xFFFFFFFF,
        )

    def test_s_add_co_i32(self):
        self.assertEqual(scalar("s_mov_b32 s4, 40\ns_add_co_i32 s5, s4, 2", "s5"), 42)

    def test_s_abs_i32(self):
        self.assertEqual(scalar("s_mov_b32 s4, -12\ns_abs_i32 s5, s4", "s5"), 12)

    def test_s_bfe_u32(self):
        # source 1: offset in bits [4:0], width in bits [22:16]
        self.assertEqual(
            scalar("s_movk_i32 s4, 0xab\ns_bfe_u32 s5, s4, 0x40004", "s5"), 0xA
        )
        self.assertEqual(
            scalar("s_mov_b32 s4, 0xf0\ns_bfe_i32 s5, s4, 0x40004", "s5"), 0xFFFFFFFF
        )

    def test_s_movk_sign_extends(self):
        self.assertEqual(scalar("s_movk_i32 s4, 0x8000", "s4"), 0xFFFF8000)

    def test_v_bfe_is_ternary(self):
        # v_bfe_u32 takes offset and width as operands (s_bfe_u32 packs them in one)
        self.assertEqual(
            value("v_bfe_u32 v1, v0, 1, 2", "v1"), lanes(lambda l: (l >> 1) & 3)
        )

    def test_v_mul_hi(self):
        self.assertEqual(
            value("v_mul_hi_u32 v1, v0, 0x80000000", "v1"), lanes(lambda l: l >> 1)
        )
        self.assertEqual(
            value("v_mul_hi_i32 v1, v0, -2", "v1"),
            lanes(lambda l: (l * -2) >> 32),
        )

    def test_v_cvt_u32_u16(self):
        asm = "v_or_b32_e32 v2, 0x10000, v0\nv_cvt_u32_u16_e32 v1, v2"
        self.assertEqual(value(asm, "v1"), lanes(lambda l: l))
        # true16 operands (gfx11 +): the low and high halves of a VGPR
        hi = "v_lshlrev_b32_e32 v2, 16, v0\nv_cvt_u32_u16_e32 v1, v2.h"
        self.assertEqual(value(hi, "v1"), lanes(lambda l: l))

    def test_sdwa(self):
        # sources select a word; the destination is padded with zeros
        asm = (
            "v_lshlrev_b32_e32 v2, 16, v0\n"
            "v_mul_u32_u24_sdwa v1, v2, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1 src1_sel:WORD_1"
        )
        self.assertEqual(value(asm, "v1"), lanes(lambda l: l * l))
        # dst_sel WORD_1 keeps the low word (UNUSED_PRESERVE)
        keep = (
            "v_mov_b32_e32 v1, 0x1234\n"
            "v_add_u32_sdwa v1, v0, v0 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:DWORD"
        )
        self.assertEqual(value(keep, "v1"), lanes(lambda l: (2 * l) << 16 | 0x1234))
        # a mov with a byte select
        mov = "v_lshlrev_b32_e32 v2, 8, v0\nv_mov_b32_sdwa v1, v2 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1"
        self.assertEqual(value(mov, "v1"), lanes(lambda l: l))

    def test_v_mul_lo_u16(self):
        self.assertEqual(
            value("v_mul_lo_u16_e32 v1, 0x401, v0", "v1"),
            lanes(lambda l: (0x401 * l) & 0xFFFF),
        )

    def test_v_pk_mov_b32(self):
        asm = (
            "v_mov_b32_e32 v4, 1\nv_mov_b32_e32 v5, 2\nv_mov_b32_e32 v6, 3\nv_mov_b32_e32 v7, 4\n"
            "v_pk_mov_b32 v[2:3], v[4:5], v[6:7] op_sel:[0,1]"
        )
        self.assertEqual(value(asm, "v2"), lanes(lambda l: 1))
        self.assertEqual(value(asm, "v3"), lanes(lambda l: 4))

    def test_unsigned_division_idiom(self):
        # LLVM's 32-bit udiv by a uniform divisor: f32 reciprocal estimate, one refinement, two corrections
        seq = """
            v_cvt_f32_u32_e32 v1, s6
            s_sub_i32 s11, 0, s6
            v_rcp_iflag_f32_e32 v1, v1
            v_mul_f32_e32 v1, 0x4f7ffffe, v1
            v_cvt_u32_f32_e32 v1, v1
            v_readfirstlane_b32 s9, v1
            s_mul_i32 s11, s11, s9
            s_mul_hi_u32 s11, s9, s11
            s_add_i32 s9, s9, s11
            s_mul_hi_u32 s9, s7, s9
            s_mul_i32 s12, s9, s6
            s_add_i32 s8, s9, 1
            s_sub_i32 s7, s7, s12
            s_sub_i32 s11, s7, s6
            s_cmp_ge_u32 s7, s6
            s_cselect_b32 s8, s8, s9
            s_cselect_b32 s7, s11, s7
            s_add_i32 s9, s8, 1
            s_cmp_ge_u32 s7, s6
            s_cselect_b32 s6, s9, s8
        """
        for x, d in (
            (0, 1),
            (100, 7),
            (783, 28),
            (4095, 64),
            (123456789, 1000),
            (0xFFFFFFFF, 3),
        ):
            asm = "s_mov_b32 s6, %d\ns_mov_b32 s7, %d\n%s" % (d, x, seq)
            self.assertEqual(scalar(asm, "s6"), x // d, (x, d))
        self.assertIsNone(scalar("s_mov_b32 s7, 9\n" + seq, "s6"))  # divisor unknown

    def test_scalar_branch_takes_the_known_direction(self):
        asm = """
            s_mov_b32 s4, 0
            s_cmp_eq_u32 s4, 0
            s_cbranch_scc1 .LBB0_2
            v_mov_b32_e32 v1, 0x100000
            s_branch .LBB0_3
        .LBB0_2:
            v_lshlrev_b32_e32 v1, 2, v0
        .LBB0_3:
            ds_write_b32 v1, v2
            s_endpgm
        """
        self.assertEqual(addrs(asm), lanes(lambda l: 4 * l))

    def test_exec_masks_lanes(self):
        # lanes 0..15 take the branch: their store is active, the others inactive; the VALU write inside the
        # branch changes lanes 0..15 only, and the full exec mask is restored after it
        asm = """
            v_lshlrev_b32_e32 v1, 2, v0
            v_cmp_gt_u32_e32 vcc, 16, v0
            s_and_saveexec_b64 s[2:3], vcc
            s_cbranch_execz .LBB0_2
            v_add_u32_e32 v1, 0x400, v1
            ds_write_b32 v1, v3
        .LBB0_2:
            s_or_b64 exec, exec, s[2:3]
            ds_write_b32 v1, v3
            s_endpgm
        """
        found = C.evaluate(kernel(asm), 64, 64)[0]
        self.assertEqual(len(found), 2)
        self.assertEqual(
            found[0]["parts"][0][1],
            [4 * l + 0x400 if l < 16 else None for l in range(64)],
        )
        self.assertEqual(
            found[1]["parts"][0][1], lanes(lambda l: 4 * l + (0x400 if l < 16 else 0))
        )
        self.assertTrue(found[1]["exec_known"])

    def test_unknown_exec_prices_every_lane(self):
        asm = """
            v_lshlrev_b32_e32 v1, 2, v0
            v_cmp_gt_u32_e32 vcc, s9, v0
            s_and_saveexec_b64 s[2:3], vcc
            s_cbranch_execz .LBB0_2
            ds_write_b32 v1, v3
        .LBB0_2:
            s_endpgm
        """
        found = C.evaluate(kernel(asm), 64, 64)[0]
        self.assertEqual(found[0]["parts"][0][1], lanes(lambda l: 4 * l))
        self.assertFalse(found[0]["exec_known"])

    def test_partial_last_wave(self):
        # a 96-lane workgroup: the second wave runs 32 lanes
        found = C.evaluate(
            kernel("v_lshlrev_b32_e32 v1, 2, v0\nds_write_b32 v1, v3\ns_endpgm"), 64, 96
        )
        self.assertEqual(
            found[1][0]["parts"][0][1],
            [4 * (64 + l) if l < 32 else None for l in range(64)],
        )


DIRECTIVES = """
    .amdhsa_user_sgpr_count 2
    .amdhsa_user_sgpr_kernarg_segment_ptr 1
    .amdhsa_system_sgpr_workgroup_id_x 1
    .amdhsa_system_sgpr_workgroup_id_y 0
    .amdhsa_system_sgpr_workgroup_id_z 0
"""
META = {
    "amdhsa": {
        ".args": [
            {".name": "x", ".offset": 0, ".size": 8, ".value_kind": "global_buffer"},
            {".name": "C", ".offset": 8, ".size": 4, ".value_kind": "by_value"},
            {".name": "W", ".offset": 12, ".size": 4, ".value_kind": "by_value"},
            {".offset": 16, ".size": 2, ".value_kind": "hidden_group_size_x"},
        ]
    }
}


class KernelArguments(unittest.TestCase):
    BODY = """
        s_load_dwordx2 s[4:5], s[0:1], 0x8
        s_waitcnt lgkmcnt(0)
        v_mul_lo_u32 v1, v0, s4
        v_add_u32_e32 v1, s5, v1
        v_add_u32_e32 v1, s2, v1
        ds_write_b32 v1, v3
        s_endpgm
    """

    def run_(self, values, wg=None):
        asm = kernel(self.BODY) + DIRECTIVES
        img = C.kernarg_image(META, values) if values else None
        return C.evaluate(asm, 64, 64, kernarg=img, wg=wg)[0][0]["parts"][0][1]

    def test_unbound_is_unresolved(self):
        self.assertIsNone(self.run_({}, (0, 0, 0)))
        self.assertIsNone(self.run_({"C": 8}, (0, 0, 0)))  # W unbound

    def test_bound_arguments_and_workgroup_id(self):
        self.assertEqual(
            self.run_({"C": 8, "W": 4}, (3, 0, 0)), lanes(lambda l: 8 * l + 4 + 3)
        )
        self.assertIsNone(self.run_({"C": 8, "W": 4}))  # workgroup id unknown

    def test_image(self):
        img = C.kernarg_image(META, {"W": 0x01020304, "hidden_group_size_x": 256})
        self.assertEqual([img[12 + b] for b in range(4)], [4, 3, 2, 1])
        self.assertEqual((img[16], img[17]), (0, 1))
        with self.assertRaises(ValueError):
            C.kernarg_image(META, {"nope": 1})

    def test_preloaded_arguments(self):
        asm = (
            kernel("v_mul_lo_u32 v1, v0, s4\nds_write_b32 v1, v3\ns_endpgm")
            + DIRECTIVES.replace("user_sgpr_count 2", "user_sgpr_count 6")
            + "    .amdhsa_user_sgpr_kernarg_preload_length 4\n    .amdhsa_user_sgpr_kernarg_preload_offset 0\n"
        )
        img = C.kernarg_image(META, {"C": 8})
        self.assertEqual(
            C.evaluate(asm, 64, 64, kernarg=img)[0][0]["parts"][0][1],
            lanes(lambda l: 8 * l),
        )


class LdsClasses(unittest.TestCase):
    def cls(self, inst):
        found = C.evaluate(
            kernel("v_lshlrev_b32_e32 v1, 2, v0\n%s\ns_endpgm" % inst), 64, 64
        )[0]
        return found[0]["parts"][0][0]

    def test_d16_reads_are_sub_dword_not_transposing(self):
        self.assertEqual(self.cls("ds_read_u16_d16 v2, v1"), "read_b16")
        self.assertEqual(self.cls("ds_read_u16_d16_hi v2, v1"), "read_b16")
        self.assertEqual(self.cls("ds_read_u8_d16_hi v2, v1"), "read_b8")
        self.assertEqual(self.cls("ds_read_i8_d16 v2, v1"), "read_b8")
        self.assertEqual(self.cls("ds_load_u16_d16_hi v2, v1"), "read_b16")
        self.assertEqual(self.cls("ds_write_b16_d16_hi v1, v2"), "write_b16")
        self.assertEqual(self.cls("ds_write_b8_d16_hi v1, v2"), "write_b8")
        self.assertEqual(self.cls("ds_read_u16 v2, v1"), "read_b16")

    def test_transposing_reads(self):
        self.assertEqual(self.cls("ds_read_b64_tr_b16 v[2:3], v1"), "read_tr16_b64")
        self.assertEqual(self.cls("ds_read_b96_tr_b6 v[2:4], v1"), "read_tr6_b96")


class Iterations(unittest.TestCase):
    # a double-buffered loop: the stage offset toggles 0 / 0x800 each iteration (s_xor), K steps unknown
    RING = """
        v_lshlrev_b32_e32 v1, 4, v0
        s_mov_b32 s8, 0
    .LBB0_1:
        v_add_u32_e32 v2, s8, v1
        ds_write_b128 v2, v[4:7]
        s_xor_b32 s8, s8, 0x800
        s_add_u32 s6, s6, -1
        s_cmp_lg_u32 s6, 0
        s_cbranch_scc1 .LBB0_1
        s_endpgm
    """

    def stages(self, iterations, ring=RING):
        loops = {}
        found = C.evaluate(kernel(ring), 64, 64, iterations, loops=loops)[0]
        return sorted({f["parts"][0][1][0] for f in found}), loops

    def test_first_iteration_only_sees_stage_zero(self):
        st, loops = self.stages(1)
        self.assertEqual(st, [0])
        self.assertEqual([v["complete"] for v in loops.values()], [False])

    def test_iterations_see_every_stage_and_stop_when_they_repeat(self):
        st, loops = self.stages(8)
        self.assertEqual(st, [0, 0x800])
        (lp,) = loops.values()
        self.assertTrue(lp["complete"])
        self.assertEqual(lp["evaluated"], 3)  # stage 0, stage 1, stage 0 again

    def test_more_stages_than_iterations_are_reported_unseen(self):
        ring3 = self.RING.replace("s_xor_b32 s8, s8, 0x800", "s_add_u32 s8, s8, 0x800")
        st, loops = self.stages(2, ring3)
        self.assertEqual(st, [0, 0x800])
        self.assertFalse(list(loops.values())[0]["complete"])

    def test_known_trip_count_exits(self):
        two = self.RING.replace(
            "s_mov_b32 s8, 0", "s_mov_b32 s8, 0\ns_mov_b32 s6, 2"
        ).replace("s_xor_b32 s8, s8, 0x800", "s_add_u32 s8, s8, 0x800")
        st, loops = self.stages(8, two)
        self.assertEqual(st, [0, 0x800])  # two iterations, then the loop exits
        (lp,) = loops.values()
        self.assertTrue(lp["complete"])
        self.assertEqual(lp["evaluated"], 2)

    def test_unknown_exec_lanes_outside_the_allocation_are_masked_off(self):
        # lanes 0..47 of a 192-byte array store under a guard the evaluator cannot decide: the lanes past the end
        # are the ones the guard masks, not an evaluator error
        asm = """
            v_lshlrev_b32_e32 v1, 2, v0
            v_cmp_gt_u32_e32 vcc, s9, v0
            s_and_saveexec_b64 s[2:3], vcc
            ds_write_b32 v1, v3
            s_endpgm
        """
        rows = C.price_rows(
            C.evaluate(kernel(asm), 64, 64), C.LDS.load_models(), "gfx942", 192
        )
        self.assertEqual(rows[0]["state"], "ok")
        self.assertFalse(rows[0]["exec_known"])
        # with exec known, the same lanes are an error
        rows = C.price_rows(
            C.evaluate(
                kernel("v_lshlrev_b32_e32 v1, 2, v0\nds_write_b32 v1, v3\ns_endpgm"),
                64,
                64,
            ),
            C.LDS.load_models(),
            "gfx942",
            192,
        )
        self.assertTrue(rows[0]["state"].startswith("evaluator error"))


class Functions(unittest.TestCase):
    def test_the_kernel_function_is_evaluated_not_a_device_function_before_it(self):
        asm = (
            "helper:\n  v_mov_b32_e32 v1, 0x100000\n  ds_write_b32 v1, v2\n  s_setpc_b64 s[30:31]\n.Lfunc_end0:\n"
            "k:\n  v_lshlrev_b32_e32 v1, 2, v0\n  ds_write_b32 v1, v2\n  s_swappc_b64 s[30:31], s[0:1]\n"
            "  ds_write_b32 v1, v2\n  s_endpgm\n.Lfunc_end1:\n  .amdhsa_kernel k\n"
        )
        found = C.evaluate(asm, 64, 64)[0]
        self.assertEqual(len(found), 2)
        self.assertEqual(found[0]["parts"][0][1], lanes(lambda l: 4 * l))
        self.assertIsNone(
            found[1]["parts"][0][1]
        )  # after the call every register is unknown


class NewClasses(unittest.TestCase):
    """The st64, RDNA b64 pair and sub-dword classes are priced, each with its model entry's label."""

    def rows(self, inst, target):
        asm = "v_lshlrev_b32_e32 v1, 2, v0\n%s\ns_endpgm" % inst
        wave = 32 if target.startswith("gfx1") else 64
        return C.price_rows(
            C.evaluate(kernel(asm), wave, wave), C.LDS.load_models(), target, 65536
        )

    def test_st64_b32_pairs(self):
        for t in ("gfx942", "gfx1201"):
            r = self.rows("ds_read2st64_b32 v[2:3], v1 offset1:1", t)
            self.assertEqual(
                [x["cls"] for x in r], ["read2st64_b32#0", "read2st64_b32#1"]
            )
            self.assertTrue(
                all(
                    x["state"] == "ok" and x["label"].startswith("VERIFIED") for x in r
                ),
                r,
            )
        r = self.rows("ds_write2st64_b32 v1, v2, v3 offset1:1", "gfx90a")
        self.assertEqual(r[0]["state"], "ok")

    def test_write2st64_b64_and_rdna_pairs(self):
        r = self.rows("ds_write2st64_b64 v1, v[2:3], v[4:5] offset1:1", "gfx942")
        self.assertEqual(r[0]["state"], "ok")
        r = self.rows("ds_load_2addr_b64 v[2:5], v1 offset1:1", "gfx1151")
        self.assertEqual([x["cls"] for x in r], ["read2_b64#0", "read2_b64#1"])
        self.assertTrue(all(x["state"] == "ok" for x in r), r)

    def test_sub_dword(self):
        for inst in (
            "ds_read_u8 v2, v1",
            "ds_read_u16_d16_hi v2, v1",
            "ds_write_b8 v1, v2",
            "ds_write_b16 v1, v2",
        ):
            r = self.rows(inst, "gfx942")
            self.assertEqual(r[0]["state"], "ok", inst)
            self.assertTrue(r[0]["label"].startswith("VERIFIED"))
        # an entry the probe could not verify is priced with its UNVERIFIED label
        r = self.rows("ds_store_b8 v1, v2", "gfx1201")
        self.assertEqual(r[0]["state"], "ok")
        self.assertTrue(r[0]["label"].startswith("UNVERIFIED(probe"), r[0]["label"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
