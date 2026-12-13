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


if __name__ == "__main__":
    unittest.main(verbosity=1)
