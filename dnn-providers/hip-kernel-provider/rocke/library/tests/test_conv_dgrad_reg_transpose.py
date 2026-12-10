# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gate for the dgrad register-transpose B load (``reg_transpose``)
and its stepped address decode (``regt_addr_step``).

No GPU and no comgr: the spec gates, the kernel names, the AOT identity and
grid, and the lowered IR. The numerical check is ``--run-from-cache
--verify`` of the cached kernels.
"""

from __future__ import annotations

import re
import unittest
from dataclasses import replace


def _dgrad(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec

    base = dict(
        problem=ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1),
        data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
        tile_m=256,
        tile_n=64,
        tile_k=32,
        warp_m=4,
        warp_n=1,
        warp_tile_m=16,
        warp_tile_n=16,
        warp_tile_k=16,
        wave_size=32,
        epilogue="cshuffle",
        lds_k_outer=False,
        vector_size_a=8,
        vector_size_b=8,
        vector_size_c=8,
        reg_transpose=True,
    )
    base.update(kw)
    return DgradConvSpec(**base)


def _ir(spec, arch="gfx1201"):
    from kernels.common.conv_implicit_gemm_dgrad import build_implicit_gemm_conv_dgrad
    from rocke.core.ir_print import print_ir

    return print_ir(build_implicit_gemm_conv_dgrad(spec, arch=arch))


class TestDgradRegTransposeGate(unittest.TestCase):
    def test_name_and_gate(self):
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

        self.assertNotIn("regt", _dgrad(reg_transpose=False).kernel_name())
        self.assertIn("_regt", _dgrad().kernel_name())
        for arch in ("gfx1201", "gfx1200", "gfx12-generic"):
            self.assertEqual(is_valid_dgrad_spec(_dgrad(), arch), (True, "ok"))
        ok, _ = is_valid_dgrad_spec(_dgrad(pipeline="wavelet"), "gfx1201")
        self.assertFalse(ok)

    def test_conflicts(self):
        for kw in (
            dict(lds_k_outer=True),
            dict(data=None),  # replaced below: fp32 B
            dict(vector_size_b=3),
        ):
            if "data" in kw:
                from kernels.common._conv_implicit_gemm_common import ConvDataSpec

                kw = dict(
                    data=ConvDataSpec(dtype_a="fp32", dtype_b="fp32", dtype_d="fp32")
                )
            with self.subTest(kw=str(kw)), self.assertRaises(ValueError):
                _dgrad(**kw).validate()

    def test_mfma_target_refuses(self):
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

        ok, why = is_valid_dgrad_spec(
            _dgrad(warp_tile_m=32, warp_tile_n=32, wave_size=64), "gfx950"
        )
        self.assertFalse(ok)
        self.assertIn("reg_transpose", why)

    def test_lowered_b_store_is_wide(self):
        # The regt B tile is written one 16-byte K run per c row; the
        # M-outer default scatters 16-bit elements.
        on, off = _ir(_dgrad()), _ir(_dgrad(reg_transpose=False))
        self.assertNotEqual(on, off)
        self.assertGreater(on.count("vec<f16x8>"), off.count("vec<f16x8>"))

    def test_tap_outer_and_halo_build(self):
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

        for kw in (
            dict(tap_outer_k=True, uniform_k_decode=False, tile_n=128, warp_n=2),
            dict(
                tap_outer_k=True,
                uniform_k_decode=False,
                dy_halo=2,
                halo_max_wo=16,
                tile_n=128,
                warp_n=2,
            ),
        ):
            with self.subTest(kw=str(kw)):
                s = _dgrad(**kw)
                self.assertEqual(is_valid_dgrad_spec(s, "gfx1201"), (True, "ok"))
                _ir(s)


class TestDgradRegtAddrStep(unittest.TestCase):
    def test_tag_and_gates(self):
        self.assertIn("_ras", _dgrad(regt_addr_step=True).kernel_name())
        self.assertNotIn("_ras", _dgrad().kernel_name())
        with self.assertRaises(ValueError):
            _dgrad(reg_transpose=False, regt_addr_step=True).validate()

    def test_same_loads_one_branch(self):
        off, on = _ir(_dgrad()), _ir(_dgrad(regt_addr_step=True))
        loads = r"buffer_load"
        # Both branches carry their loads' offsets; the loads themselves are
        # issued once, after the branch.
        self.assertEqual(len(re.findall(loads, on)), len(re.findall(loads, off)))
        self.assertIn("scf.if_else", on)
        self.assertNotIn("scf.if_else", off)


class TestDgradRegTransposeIdentity(unittest.TestCase):
    def test_label_round_trip_and_hash(self):
        from kernels.conv.kernel_identity import KernelIdentity

        lab = (
            "dgrad-implicit_gemm-fp16-2d-t256x128x64-w8x1-a16x16x16-v8x8x8-mem-"
            "cshuffle-grp-s1x1-d1x1-regt-ras-tapk-msg1024-wave32-gfx1201-llvm24"
        )
        ident = KernelIdentity.from_label(lab)
        self.assertTrue(ident.reg_transpose and ident.regt_addr_step)
        self.assertEqual(ident.label(), lab)
        base = replace(ident, reg_transpose=False, regt_addr_step=False)
        self.assertNotIn("regt", base.label())
        self.assertNotEqual(base.stable_hash(), ident.stable_hash())

    def test_grid_is_rdna4_only(self):
        from kernels.conv.aot_jobs import _dgrad_jobs, _geometry_list
        from rocke.core.arch import ArchTarget

        for arch, want in (
            ("gfx1201", True),
            ("gfx12-generic", True),
            ("gfx11-generic", False),
            ("gfx1250", False),
            ("gfx950", False),
        ):
            target = ArchTarget.from_gfx(arch)
            # The geometries of the listed RDNA4 regt kernels (the grid builds
            # nothing else on these targets), and the first ones elsewhere.
            geo = [
                g
                for g in _geometry_list(target, "fp16", "dgrad")
                if g[:6] in _LISTED_REGT_TILES
            ][:40] or _geometry_list(target, "fp16", "dgrad")[:40]
            family = "wmma" if target.wave_size == 32 else "mma"
            jobs = list(
                _dgrad_jobs(
                    arch, "fp16", target.wave_size, family, target, 64, geometries=geo
                )
            )
            regt = [j for j in jobs if j.identity.reg_transpose]
            with self.subTest(arch=arch):
                self.assertEqual(bool(regt), want)
                # Every regt job takes the stepped decode; no prefetch loop.
                for j in regt:
                    self.assertTrue(j.identity.regt_addr_step)
                    self.assertEqual(j.identity.regt_prefetch, 0)
                    self.assertIn(j.identity.vector_size_b, (2, 4, 8))


def _listed():
    from kernels.conv.rdna4_dgrad_kernels import CACHE_DGRAD_RDNA4_KERNELS

    return CACHE_DGRAD_RDNA4_KERNELS


_LISTED_REGT_TILES = frozenset(tuple(k[:6]) for k in _listed() if k[11])


class TestDgradRdna4KernelList(unittest.TestCase):
    """The RDNA4 dgrad rows the grid builds are exactly CACHE_DGRAD_RDNA4_KERNELS."""

    def test_entries_are_well_formed(self):
        loops = {"tilde", "tapk", "tapk_dil", "halo"}
        self.assertTrue(_listed())
        for k in _listed():
            with self.subTest(entry=k):
                self.assertEqual(len(k), 14)
                self.assertIn(k[10], loops)
                self.assertIn(k[9], ("default", "cshuffle"))
                if k[10] == "halo":
                    self.assertGreater(k[12], 1)
                    self.assertGreater(k[13], 0)
                else:
                    self.assertEqual(k[12:], (0, 0))
                if k[10] == "tilde":
                    # Only the register-transpose twins are new tilde rows.
                    self.assertTrue(k[11])

    def test_grid_builds_exactly_the_list(self):
        from kernels.conv import aot_jobs as aj
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx("gfx1201")
        for dtype in ("fp16", "bf16"):
            built = set()
            for j in aj._dgrad_jobs(
                "gfx1201", dtype, 32, "wmma", target, aj.CACHE_DGRAD_MAX_SUB_GEMMS
            ):
                cfg, caps = j.spec_kwargs, j.caps
                if not (
                    cfg.get("tap_outer_k")
                    or cfg.get("reg_transpose")
                    or caps.get("halo_filter")
                ):
                    continue
                key = aj._dgrad_rdna4_key(cfg, caps)
                self.assertIn(key, _listed())
                built.add(key)
                # Every listed register-transpose kernel takes the stepped
                # decode except the halo ones.
                if cfg.get("reg_transpose"):
                    self.assertEqual(
                        bool(cfg.get("regt_addr_step")), not caps.get("halo_filter")
                    )
            with self.subTest(dtype=dtype):
                self.assertEqual(built, set(_listed()))


if __name__ == "__main__":
    unittest.main()
