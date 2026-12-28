#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""check_expert_mode_waits.py on short pieces of assembly."""

import unittest

from check_expert_mode_waits import find_hazards


def fields(*code):
    return sorted(field for _, _, field in find_hazards(list(enumerate(code, 1))))


class Waits(unittest.TestCase):
    def test_missing_waits(self):
        self.assertEqual(
            fields("v_mov_b32_e32 v5, 0", "ds_store_b32 v1, v5", "s_endpgm"),
            ["va_vdst"],
        )
        self.assertEqual(
            fields("v_mov_b32_e32 v0, v5", "ds_load_b32 v5, v1", "s_endpgm"),
            ["va_vdst"],
        )
        self.assertEqual(
            fields("ds_store_b32 v1, v5", "v_mov_b32_e32 v5, 0", "s_endpgm"),
            ["vm_vsrc"],
        )

    def test_waits(self):
        write_read = ("v_mov_b32_e32 v5, 0", "%s", "ds_store_b32 v1, v5", "s_endpgm")
        read_write = ("ds_store_b32 v1, v5", "%s", "v_mov_b32_e32 v5, 0", "s_endpgm")
        for code, wait in (
            (write_read, "s_wait_alu depctr_va_vdst(0)"),
            (read_write, "s_wait_alu depctr_vm_vsrc(0)"),
            (read_write, "s_wait_dscnt 0x0"),
            (read_write, "s_wait_loadcnt_dscnt 0x3f00"),
        ):
            self.assertEqual(fields(*(c.replace("%s", wait) for c in code)), [], wait)
        # the load counter says nothing about an LDS store
        self.assertEqual(
            fields(*(c.replace("%s", "s_wait_loadcnt_dscnt 0x3f") for c in read_write)),
            ["vm_vsrc"],
        )

    def test_prefetch_needs_no_wait(self):
        self.assertEqual(
            fields("global_prefetch_b8 v5, s[0:1]", "v_mov_b32_e32 v5, 0", "s_endpgm"),
            [],
        )

    # On one path the store of v5 has fewer LDS instructions behind it, on the other one fewer
    # memory instructions: the wait covers the first path only.
    def test_paths_differ_in_both_distances(self):
        near = ("ds_store_b32 v1, v5", "ds_store_b32 v1, v6")
        far = ("ds_store_b32 v1, v5",) + 3 * ("global_store_b32 v[2:3], v7, off",)
        for one, other in ((near, far), (far, near)):
            code = (
                "s_cbranch_scc1 .LBB0_2",
                *one,
                "s_branch .LBB0_3",
                ".LBB0_2:",
                *other,
            )
            code += (
                ".LBB0_3:",
                "s_wait_alu depctr_vm_vsrc(2)",
                "v_mov_b32_e32 v5, 0",
                "s_endpgm",
            )
            self.assertEqual(fields(*code), ["vm_vsrc"])


if __name__ == "__main__":
    unittest.main()
