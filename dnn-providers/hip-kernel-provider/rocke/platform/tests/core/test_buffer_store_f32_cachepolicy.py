# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""tile.buffer_store_vN_f32 with a cache policy: builder and LLVM lowering.

``cachepolicy`` is the raw aux immediate of ``llvm.amdgcn.raw.ptr.buffer.store``;
0 (the default) records no attribute, so a plain store lowers as before.
"""

import unittest

from rocke.core.ir import CACHE_STREAM, F32, I32, IRBuilder, PtrType
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.tests.engines import lower_hip_with_both_engines


def _kernel(n: int, cachepolicy: int, loaded: bool = False):
    b = IRBuilder(f"buffer_store_f32_n{n}_cp{cachepolicy}")
    out = b.param("out", PtrType(F32, "global"))
    nbytes = b.param("nbytes", I32)
    rsrc = b.buffer_rsrc(out, nbytes)
    off = b.mul(b.thread_id_x(), b.const_i32(4 * n))
    # A loaded value keeps the HIP text off the zero-vector literal.
    val = (
        b.buffer_load_vN(rsrc, off, b.const_i32(0), F32, n)
        if loaded
        else b.zero_vec_f32(n)
    )
    b.buffer_store_vN_f32(rsrc, off, b.const_i32(0), val, n, cachepolicy=cachepolicy)
    return b.kernel


class TestBufferStoreVNF32CachePolicy(unittest.TestCase):
    def test_lowers_with_the_policy(self):
        for n in (1, 2, 4):
            for cp in (0, CACHE_STREAM):
                with self.subTest(n=n, cachepolicy=cp):
                    ll = lower_kernel_to_llvm(_kernel(n, cp), arch="gfx950")
                    stores = [
                        line
                        for line in ll.splitlines()
                        if "call void @llvm.amdgcn.raw.ptr.buffer.store" in line
                    ]
                    self.assertEqual(len(stores), 1)
                    self.assertTrue(stores[0].endswith(f", i32 {cp})"), stores[0])

    def test_hip_lowering_forwards_the_policy_in_both_engines(self):
        # The builtin's last argument is the same aux immediate; both HIP
        # lowerers must pass it on (a nonzero policy is not a plain store).
        for n in (1, 2, 4):
            for cp in (0, CACHE_STREAM):
                with self.subTest(n=n, cachepolicy=cp):
                    hip = lower_hip_with_both_engines(
                        _kernel(n, cp, loaded=True), "gfx950"
                    )
                    stores = [
                        line
                        for line in hip.splitlines()
                        if "__builtin_amdgcn_raw_buffer_store" in line
                    ]
                    self.assertEqual(len(stores), 1)
                    self.assertIn(f", {cp});", stores[0])

    def test_default_records_no_attribute(self):
        b = IRBuilder("plain")
        out = b.param("out", PtrType(F32, "global"))
        rsrc = b.buffer_rsrc(out, b.param("nbytes", I32))
        b.buffer_store_vN_f32(
            rsrc, b.const_i32(0), b.const_i32(0), b.zero_vec_f32(4), 4
        )
        (op,) = [o for o in b.kernel.body.ops if o.name == "tile.buffer_store_vN_f32"]
        self.assertNotIn("cachepolicy", op.attrs)

    def test_rejects_an_invalid_policy(self):
        for bad in (-1, 32):
            with self.subTest(cachepolicy=bad):
                with self.assertRaises(ValueError):
                    _kernel(4, bad)


if __name__ == "__main__":
    unittest.main()
