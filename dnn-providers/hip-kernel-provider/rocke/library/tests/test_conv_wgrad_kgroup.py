# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for wgrad ``kgroup`` (the M-outer LDS tile's transpose-pack store).

No GPU and no comgr: the loader's stores are replayed on plain integers (every
logical tile element lands exactly once, at its own row and column, and the LDS
write banks of a wave are spread), then the spec gate, the names and the
identity round trip.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from rocke.core.ir import BF16
from rocke.helpers.loads import CoalescedTileLoader


class _Replay:
    """The IRBuilder ops the sync row-mode loader uses, on Python ints.

    ``buffer_load_vN`` returns the logical (row, col) coordinates of the
    ``n`` rows a chunk holds; every LDS store is recorded as written."""

    def __init__(self, tile_cols: int):
        self.tile_cols = tile_cols
        self.stores = []  # (row, col, logical element)

    def const_i32(self, v):
        return int(v)

    add = staticmethod(lambda a, b: a + b)
    mul = staticmethod(lambda a, b: a * b)
    div = staticmethod(lambda a, b: a // b)
    mod = staticmethod(lambda a, b: a % b)
    select = staticmethod(lambda c, a, b: a if c else b)

    def buffer_load_vN(self, rsrc, off_bytes, c0, dtype, n):
        row, col = divmod(off_bytes // 2, self.tile_cols)
        return [(row + i, col) for i in range(n)]

    def vec_extract(self, v, i):
        return v[i]

    def vec_pack(self, parts, elem):
        return list(parts)

    def smem_store_vN(self, smem, idx, value, n):
        row, col = idx
        vals = value if isinstance(value, list) else [value]
        assert len(vals) == n
        for j, v in enumerate(vals):
            self.stores.append((row, col + j, v))


def _replay(loader, tid):
    b = _Replay(loader.tile_cols)
    loader.load(
        b,
        tid=tid,
        smem_dst=None,
        descriptor=lambda b_, r, c: (r * loader.tile_cols + c, None),
        rsrc=object(),
    )
    return b.stores


def _loader(tile_rows, tile_cols, threads, vec, k_group):
    return CoalescedTileLoader(
        tile_rows=tile_rows,
        tile_cols=tile_cols,
        block_size=threads,
        load_vec=vec,
        elem_dtype=BF16,
        vector_axis="row",
        k_group=k_group,
    )


class TestKGroupLoader(unittest.TestCase):
    def test_every_element_lands_once_at_its_own_place(self):
        for tile, threads, vec, g in (
            ((128, 64), 512, 8, 2),
            ((128, 64), 256, 8, 4),
            ((192, 32), 128, 8, 2),
            ((256, 64), 512, 8, 4),
            ((128, 32), 256, 4, 2),
        ):
            with self.subTest(tile=tile, threads=threads, vec=vec, g=g):
                loader = _loader(*tile, threads, vec, g)
                seen = {}
                for tid in range(threads):
                    for row, col, elem in _replay(loader, tid):
                        self.assertEqual(elem, (row, col))
                        self.assertNotIn((row, col), seen)
                        seen[(row, col)] = tid
                self.assertEqual(len(seen), tile[0] * tile[1])

    def test_default_is_the_scatter_store(self):
        loader = _loader(128, 64, 512, 8, 1)
        stores = _replay(loader, 0)
        self.assertEqual(len(stores), 128 * 64 // 512)
        self.assertTrue(all(isinstance(e, tuple) for _, _, e in stores))

    def test_wave_write_banks_are_spread(self):
        # ds_write_b32 of the padded (tile_k + 4)-wide M-outer tile: a wave's 64
        # lanes may share a bank at most twice (the 2 passes a 256 B store needs).
        tile_cols, pad = 64, 4
        stride_words = (tile_cols + pad) // 2
        loader = _loader(128, tile_cols, 512, 8, 2)
        first = {}
        for tid in range(64):
            row, col, _ = _replay(loader, tid)[0]
            first[tid] = (row * stride_words + col // 2) % 32
        counts = {}
        for bank in first.values():
            counts[bank] = counts.get(bank, 0) + 1
        self.assertLessEqual(max(counts.values()), 2)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            _loader(128, 64, 512, 1, 2)  # no vector: nothing to pack
        with self.assertRaises(ValueError):
            _loader(128, 64, 1024, 8, 4)  # groups do not spread over the threads
        with self.assertRaises(ValueError):
            CoalescedTileLoader(
                tile_rows=128,
                tile_cols=64,
                block_size=512,
                load_vec=8,
                elem_dtype=BF16,
                vector_axis="col",
                k_group=2,
            )


def _spec(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm_wgrad import WgradConvSpec

    base = dict(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16"),
        tile_m=128,
        tile_n=128,
        tile_k=64,
        warp_m=2,
        warp_n=4,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=64,
        pipeline="mem",
        epilogue="cshuffle",
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        lds_k_pad=4,
    )
    base.update(kw)
    return WgradConvSpec(**base)


class TestKGroupSpec(unittest.TestCase):
    def test_default_is_off_and_untagged(self):
        spec = _spec()
        self.assertEqual(spec.kgroup, 0)
        self.assertNotIn("kg", spec.kernel_name())

    def test_tag_and_gate(self):
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        spec = _spec(kgroup=2)
        self.assertTrue(spec.kernel_name().endswith("kg2"))
        self.assertTrue(is_valid_wgrad_spec(spec, arch="gfx942")[0])
        # 1024 threads cannot spread a 128x16 tile's groups: refused, not narrowed.
        small = _spec(tile_k=16, warp_m=4, warp_n=4, kgroup=4)
        self.assertFalse(is_valid_wgrad_spec(small, arch="gfx942")[0])
        with self.assertRaises(ValueError):
            _spec(kgroup=3).validate()
        with self.assertRaises(ValueError):
            _spec(kgroup=2, lds_k_outer=True).validate()

    def test_identity_hash_and_label(self):
        from kernels.conv.kernel_identity import KernelIdentity

        base = dict(
            arch="gfx942",
            direction="wgrad",
            algorithm="implicit_gemm",
            dtype_a="bf16",
            dtype_b="bf16",
            dtype_d="bf16",
            tile_m=128,
            tile_n=128,
            tile_k=64,
            warp_m=2,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=16,
            pipeline="mem",
            epilogue="cshuffle",
            wave_size=64,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
        )
        plain = KernelIdentity(**base)
        grouped = replace(plain, kgroup=2)
        self.assertNotEqual(plain.stable_hash(), grouped.stable_hash())
        self.assertNotIn("-kg", plain.label())
        self.assertIn("-kg2-", grouped.label())
        self.assertEqual(KernelIdentity.from_label(grouped.label()), grouped)
        self.assertEqual(KernelIdentity.from_label(plain.label()), plain)


class TestKGroupGrid(unittest.TestCase):
    def _jobs(self, arch, geometries, dtype="bf16"):
        from kernels.conv import aot_jobs as aj
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(arch)
        return list(
            aj._wgrad_jobs(
                arch,
                dtype,
                target.wave_size,
                "mma",
                target,
                aj.CACHE_WGRAD_SPLIT_KS,
                geometries=geometries,
            )
        )

    def _geometry(self, tile_m, tile_n, tile_k, warp_m, warp_n, pipeline, epilogue):
        from kernels.conv import aot_jobs as aj
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx("gfx942")
        atom = target.mma.select_largest_k(
            family="mma", a_dtype="bf16", b_dtype="bf16", c_dtype="fp32", m=16, n=16
        )
        return (tile_m, tile_n, tile_k, warp_m, warp_n, 16, pipeline, epilogue, atom)

    def test_only_gfx942_builds_the_twins(self):
        geometry = self._geometry(128, 128, 64, 2, 4, "mem", "cshuffle")
        self.assertTrue(
            [j for j in self._jobs("gfx942", [geometry]) if j.identity.kgroup]
        )
        self.assertFalse(
            [j for j in self._jobs("gfx950", [geometry]) if j.identity.kgroup]
        )

    def test_the_cover_is_the_measured_one(self):
        from kernels.conv import aot_jobs as aj

        for geometry in (
            self._geometry(128, 128, 64, 2, 4, "mem", "cshuffle"),
            self._geometry(256, 128, 32, 4, 2, "compv4", "default"),
        ):
            jobs = [
                j
                for j in self._jobs("gfx942", [geometry])
                if j.identity.kgroup and aj._spec_is_valid(j, "gfx942", "bf16")
            ]
            self.assertTrue(jobs)
            for j in jobs:
                i = j.identity
                self.assertIn(i.kgroup, aj.CACHE_WGRAD_KGROUPS)
                self.assertEqual((i.vector_size_a, i.vector_size_b), (8, 8))
                self.assertEqual(i.two_stage, i.epilogue == "default")
                self.assertFalse(i.prefetch_addr and i.prefetch_global_regs)
                if i.prefetch_addr:
                    self.assertTrue(i.two_stage)
        # outside the cover: a 64-wide K tile off the cover's tiles, a 32x32 atom
        # and a pipeline the cover leaves out build no twin.
        for geometry in (
            self._geometry(64, 64, 64, 2, 2, "mem", "cshuffle"),
            self._geometry(128, 128, 64, 2, 4, "compv3", "cshuffle"),
        ):
            self.assertFalse(
                [j for j in self._jobs("gfx942", [geometry]) if j.identity.kgroup]
            )

    def test_twins_rebuild_from_their_identity(self):
        from kernels.conv import aot_jobs as aj

        geometry = self._geometry(128, 128, 64, 2, 4, "mem", "cshuffle")
        jobs = [
            j
            for j in self._jobs("gfx942", [geometry])
            if j.identity.kgroup and aj._spec_is_valid(j, "gfx942", "bf16")
        ]
        self.assertTrue(jobs)
        for j in jobs[:6]:
            self.assertEqual(aj.job_for_identity(j.identity).identity, j.identity)


class TestLongReductionRule(unittest.TestCase):
    def _identity(self, **kw):
        from kernels.conv.kernel_identity import KernelIdentity

        base = dict(
            arch="gfx942",
            direction="wgrad",
            algorithm="implicit_gemm",
            dtype_a="bf16",
            dtype_b="bf16",
            dtype_d="bf16",
            tile_m=128,
            tile_n=128,
            tile_k=64,
            warp_m=2,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=16,
            pipeline="mem",
            epilogue="cshuffle",
            wave_size=64,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
        )
        base.update(kw)
        return KernelIdentity(**base)

    def _problem(self, n, ho):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        return ConvProblem(N=n, Hi=ho, Wi=ho, C=64, K=64, Y=3, X=3, pH=1, pW=1)

    def test_single_stage_and_two_stage_limits(self):
        from dispatch import grouped_convolution as gc

        single = self._identity()
        packed_single = self._identity(kgroup=2)
        two_stage = self._identity(
            epilogue="default", two_stage=True, split_k=2, ws_replicas=8
        )
        packed = self._identity(
            epilogue="default", two_stage=True, split_k=2, ws_replicas=8, kgroup=2
        )
        self.assertLess(gc.GFX942_SINGLE_STAGE_NUMERICS_REDUCTION, 73728)
        self.assertLess(gc.GFX942_ACC_F64_REDUCTION, 4718592)
        short = self._problem(8, 64)  # 32768
        long = self._problem(8, 96)  # 73728
        huge = self._problem(8, 768)  # 4718592
        for identity in (single, packed_single):
            self.assertFalse(gc.gfx942_wgrad_refused_on_long_reduction(identity, short))
            self.assertTrue(gc.gfx942_wgrad_refused_on_long_reduction(identity, long))
        # A two-stage kernel, with or without the packed store, gives way to the
        # f64-accumulator kernels on the longest reductions (test_conv_wgrad_acc_f64.py).
        for identity in (two_stage, packed):
            self.assertFalse(gc.gfx942_wgrad_refused_on_long_reduction(identity, long))
            self.assertTrue(gc.gfx942_wgrad_refused_on_long_reduction(identity, huge))


if __name__ == "__main__":
    unittest.main()
