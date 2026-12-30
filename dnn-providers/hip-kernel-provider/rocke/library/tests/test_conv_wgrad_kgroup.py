# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for wgrad ``kgroup`` (the M-outer LDS tile's transpose-pack store).

No GPU and no comgr: the loader's stores are replayed on plain integers (every
logical tile element lands exactly once, at its own row and column, on every
load path, and the LDS write banks of a wave are spread), then the spec gate, the
names and the identity round trip. The long-reduction rule of the gfx942 engine
is test_conv_wgrad_long_reduction.py's.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from rocke.core.ir import BF16
from rocke.helpers.loads import CoalescedTileLoader


class _Replay:
    """The IRBuilder ops the sync row-mode loader uses, on Python ints.

    ``buffer_load_vN`` returns the logical (row, col) coordinates of the
    ``n`` rows a chunk holds, or ``n`` zeros past the buffer (the resource's
    range check); every LDS store is recorded as written."""

    def __init__(self, tile_rows: int, tile_cols: int):
        self.tile_cols = tile_cols
        self.num_bytes = 2 * tile_rows * tile_cols
        self.stores = []  # (row, col, logical element)

    def const_i32(self, v):
        return int(v)

    add = staticmethod(lambda a, b: a + b)
    mul = staticmethod(lambda a, b: a * b)
    div = staticmethod(lambda a, b: a // b)
    mod = staticmethod(lambda a, b: a % b)
    select = staticmethod(lambda c, a, b: a if c else b)

    def buffer_load_vN(self, rsrc, off_bytes, c0, dtype, n):
        if off_bytes >= self.num_bytes:
            return [0] * n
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


def _load(b, loader, tid, descriptor):
    """The plain K loop: load and store in one pass."""
    loader.load(b, tid=tid, smem_dst=None, descriptor=descriptor, rsrc=object())


def _load_global_store_lds(b, loader, tid, descriptor):
    """The ``prefetch_global_regs`` K loop: the next tile staged in registers."""
    staged = loader.load_global(b, tid=tid, descriptor=descriptor, rsrc=object())
    assert not b.stores
    loader.store_lds(b, smem_dst=None, staged=staged)


def _issue_slots_store_lds(b, loader, tid, descriptor):
    """The ``prefetch_addr`` K loop: offsets carried, then the staged store."""
    slots = loader.plan_slots(b, tid=tid)
    offsets = loader.slot_offsets(b, slots=slots, descriptor=descriptor)
    staged = loader.issue_slots(b, rsrc=object(), slots=slots, offsets=offsets)
    assert not b.stores
    loader.store_lds(b, smem_dst=None, staged=staged)


def _fetch_store_fetched(b, loader, tid, descriptor):
    """The wavelet pair."""
    fetched = loader.fetch(b, tid=tid, descriptor=descriptor, rsrc=object())
    assert not b.stores
    loader.store_fetched(b, smem_dst=None, fetched=fetched)


_LOAD_PATHS = (
    _load,
    _load_global_store_lds,
    _issue_slots_store_lds,
    _fetch_store_fetched,
)


def _replay(loader, tid, path=_load, valid=None):
    """The LDS stores thread ``tid`` makes on ``path``; ``valid(row, col)`` is
    the descriptor's in-bounds flag (``None``: a tile fully in bounds)."""
    b = _Replay(loader.tile_rows, loader.tile_cols)
    path(
        b,
        loader,
        tid,
        lambda b_, r, c: (
            r * loader.tile_cols + c,
            None if valid is None else valid(r, c),
        ),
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
    TILES = (
        ((128, 64), 512, 8, 2),
        ((128, 64), 256, 8, 4),
        ((192, 32), 128, 8, 2),
        ((256, 64), 512, 8, 4),
        ((128, 32), 256, 4, 2),
    )

    def test_every_element_lands_once_at_its_own_place(self):
        for tile, threads, vec, g in self.TILES:
            for path in _LOAD_PATHS:
                with self.subTest(
                    tile=tile, threads=threads, vec=vec, g=g, path=path.__name__
                ):
                    loader = _loader(*tile, threads, vec, g)
                    seen = set()
                    for tid in range(threads):
                        for row, col, elem in _replay(loader, tid, path):
                            self.assertEqual(elem, (row, col))
                            self.assertNotIn((row, col), seen)
                            seen.add((row, col))
                    self.assertEqual(len(seen), tile[0] * tile[1])

    def test_invalid_chunks_land_as_zeros_at_their_own_place(self):
        # A reduction tail (the K columns past the slice) and a free-axis overhang
        # (whole row chunks past the tensor): the group a chunk is packed with may
        # be half in bounds, and each element keeps its own flag.
        for tile, threads, vec, g in self.TILES:
            last_col, last_row = tile[1] - g // 2 - 1, tile[0] - vec

            def valid(row, col, last_col=last_col, last_row=last_row):
                return col < last_col and row < last_row

            for path in _LOAD_PATHS:
                with self.subTest(
                    tile=tile, threads=threads, vec=vec, g=g, path=path.__name__
                ):
                    loader = _loader(*tile, threads, vec, g)
                    seen = set()
                    for tid in range(threads):
                        for row, col, elem in _replay(loader, tid, path, valid):
                            self.assertEqual(elem, (row, col) if valid(row, col) else 0)
                            self.assertNotIn((row, col), seen)
                            seen.add((row, col))
                    self.assertEqual(len(seen), tile[0] * tile[1])

    def test_every_path_packs_its_stores(self):
        """One ``k_group``-wide store per row on every path, not ``k_group``
        narrow ones."""
        loader = _loader(128, 64, 512, 8, 2)
        for path in _LOAD_PATHS:
            with self.subTest(path=path.__name__):
                widths = []

                class _Widths(_Replay):
                    def smem_store_vN(self, smem, idx, value, n):
                        widths.append(n)
                        super().smem_store_vN(smem, idx, value, n)

                path(_Widths(128, 64), loader, 0, lambda b_, r, c: (r * 64 + c, None))
                self.assertEqual(widths, [2] * 8)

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

    def test_the_row_stride_keeps_the_packed_stores_aligned(self):
        from kernels.common.conv_implicit_gemm_wgrad import is_valid_wgrad_spec

        for kgroup, pad, aligned in (
            (2, 4, True),
            (4, 4, True),
            (4, None, True),  # the default pad, 8
            (2, 2, True),
            (4, 2, False),
            (2, 1, False),
            (4, 1, False),
        ):
            with self.subTest(kgroup=kgroup, pad=pad):
                # 256 threads: both widths spread evenly over the 128x64 tile.
                spec = _spec(kgroup=kgroup, lds_k_pad=pad, warp_n=2)
                ok, why = is_valid_wgrad_spec(spec, arch="gfx942")
                if aligned:
                    spec.validate()
                    self.assertTrue(ok, why)
                    continue
                self.assertFalse(ok)
                self.assertIn("row stride", why)
                with self.assertRaisesRegex(ValueError, "row stride"):
                    spec.validate()
        # The scatter store has no such constraint.
        self.assertTrue(is_valid_wgrad_spec(_spec(lds_k_pad=1), arch="gfx942")[0])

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


if __name__ == "__main__":
    unittest.main()
