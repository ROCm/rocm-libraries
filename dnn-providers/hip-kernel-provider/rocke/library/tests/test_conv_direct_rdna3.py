# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The gfx11 RDNA (RDNA3) form of the register-staged wave32 direct
convolutions, host side: forward (``direct_fwd_wmma``,
``direct_fwd_tapouter_wmma``, ``direct_fwd_gstream_wmma``,
``direct_fwd_smallc_wmma`` / ``direct_fwd_smallk_wmma``), wgrad (the staged
``DwWgradLdsSpec`` and ``WgradSmallKSpec``) and dgrad (``direct_dgrad_wmma``,
``dgrad_patch_wmma`` / ``dgrad_smallc_wmma`` and the fdot2 windowed
depthwise dgrad).

* ``kernels.common.conv_wmma_rdna``: the gfx11_rdna layout row (16
  K-repeated halves per lane, interleaved accumulator rows), its fragment
  reads and accumulator stores.
* Every register-staged body is valid on gfx1100 / gfx1151 / gfx11-generic.
* The AOT grid: the gfx11 targets build the ``*_RDNA3_*`` rows, and every
  gfx1100 corpus winner of these families is one of them.
* With ``rocke_library_engine``: the C++ validator, kernel name, grid and LDS
  size match Python's over the gfx11 grid and both engines lower the same
  ``.ll`` for every body.

The byte-level parity of the same paths is gated by the families' parity
pairs; the GPU numerics are in ``test_conv_fwd_direct_rdna_gpu.py``,
``test_direct_wgrad_rdna_gpu.py`` and ``test_conv_dgrad_direct_rdna_gpu.py``.
"""

from __future__ import annotations

import importlib.util
import unittest

from rocke.core.arch import ArchTarget
from rocke.core.ir import BF16, IRBuilder

from kernels.common.conv_dgrad_patch_wmma import (
    DgradPatchWmmaSpec,
    build_dgrad_patch_wmma,
    dgrad_patch_reason,
)
from kernels.common.conv_dgrad_smallc_wmma import (
    DgradSmallcWmmaSpec,
    build_dgrad_smallc_wmma,
    dgrad_smallc_reason,
)
from kernels.common.conv_direct_dgrad_wmma import (
    DirectDgradWmmaSpec,
    build_direct_dgrad_wmma,
    dgrad_wmma_reason,
)
from kernels.common.conv_direct_dw_wgrad import (
    DW_WGRAD_STAGED_FAMILIES,
    DwWgradLdsSpec,
    build_dw_wgrad_lds,
    is_valid_dw_wgrad_lds_spec,
)
from kernels.common.conv_direct_fwd_gstream_wmma import (
    FwdGstreamWmmaSpec,
    build_fwd_gstream_wmma,
    fwd_gstream_reason,
)
from kernels.common.conv_direct_fwd_tapouter_wmma import (
    DirectFwdTapOuterSpec,
    build_direct_fwd_tapouter_wmma,
    tapouter_reason,
)
from kernels.common.conv_direct_fwd_wmma import (
    DirectFwdWmmaSpec,
    build_direct_fwd_wmma,
    fwd_wmma_reason,
)
from kernels.common.conv_direct_grouped import (
    DW_DGRAD_WIN_DOT2_ARCHES,
    DirectConvProblem,
    DirectDepthwiseDgradWindowedSpec,
    build_direct_depthwise_dgrad_windowed,
    is_valid_depthwise_dgrad_win_spec,
)
from kernels.common.conv_direct_wgrad_smallk import (
    WGRAD_SMALLK_FAMILIES,
    WgradSmallKSpec,
    build_wgrad_smallk,
    is_valid_wgrad_smallk_spec,
)
from kernels.common.conv_fwd_small_wmma import (
    FwdSmallcWmmaSpec,
    FwdSmallkWmmaSpec,
    build_fwd_smallc_wmma,
    build_fwd_smallk_wmma,
    fwd_smallc_reason,
    fwd_smallk_reason,
)
from kernels.common.conv_fwd_wmma_gate import wmma_fwd_gate
from kernels.common.conv_wmma_rdna import (
    RDNA_STAGED_FAMILIES,
    rdna_wmma_atom,
    read_frag,
    stage_acc,
)

_ARCH = "gfx1100"
_RDNA3 = ("gfx1100", "gfx1151", "gfx11-generic")
_FWD = (
    "direct_fwd_wmma",
    "direct_fwd_tapouter_wmma",
    "direct_fwd_gstream_wmma",
    "direct_fwd_smallc_wmma",
    "direct_fwd_smallk_wmma",
)
_DGRAD = (
    "direct_dgrad_wmma",
    "direct_dgrad_patch_wmma",
    "direct_dgrad_smallc_wmma",
)
_WGRAD = ("direct_wgrad_dw", "direct_wgrad_smallk")
_HAS_ENGINE = importlib.util.find_spec("rocke_library_engine") is not None


def _p(
    N=2,
    H=20,
    W=24,
    groups=1,
    cpg=64,
    kpg=96,
    KH=3,
    KW=None,
    PAD=1,
    pad_w=-1,
    stride=1,
    dil_h=1,
    dil_w=1,
    dtype="bf16",
):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=groups,
        cpg=cpg,
        kpg=kpg,
        KH=KH,
        KW=KH if KW is None else KW,
        PAD=PAD,
        pad_w=pad_w,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
        dtype=dtype,
    )


def _fk(wk, wp, tk, tp, tw=16, tn=1, ck=16, st=2, **kw):
    return dict(
        waves_k=wk,
        waves_p=wp,
        tiles_k=tk,
        tiles_p=tp,
        tile_w=tw,
        tile_n=tn,
        ck=ck,
        stages=st,
        **kw,
    )


def _gk(wk, wp, tk, tp, tw, walk, st=2, **kw):
    return dict(
        waves_k=wk,
        waves_p=wp,
        tiles_k=tk,
        tiles_p=tp,
        tile_w=tw,
        walk=walk,
        stages=st,
        **kw,
    )


def _dk(wc, wp, tc, tp, tw=16, tn=1, ck=16, st=2, **kw):
    return dict(
        waves_c=wc,
        waves_p=wp,
        tiles_c=tc,
        tiles_p=tp,
        tile_w=tw,
        tile_n=tn,
        ck=ck,
        stages=st,
        **kw,
    )


def _gs(c, g, **kw):
    return _p(H=28, W=28, groups=g, cpg=c, kpg=c, **kw)


def _stem(K, S, PAD, C, dtype="bf16", H=64, W=64):
    return _p(H=H, W=W, cpg=C, kpg=64, KH=K, PAD=PAD, stride=S, dtype=dtype)


_PF = dict(prefetch=True, sched="iterative-ilp")

# One spec of every register-staged body of the WMMA families on gfx11:
# (label, spec, builder, reason).
_BODIES = (
    (
        "fwd_wmma_one_slot",
        DirectFwdWmmaSpec(problem=_p(), **_fk(1, 8, 4, 2, st=1)),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_tn4_two_slots_fp16",
        DirectFwdWmmaSpec(problem=_p(dtype="fp16"), **_fk(1, 8, 2, 2, 8, 4)),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_packed",
        DirectFwdWmmaSpec(
            problem=_p(groups=8, cpg=4, kpg=4),
            **_fk(1, 8, 2, 2, 16, 2, 32, 1),
            pack_groups=8,
        ),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_1x11_dil5_prefetch",
        DirectFwdWmmaSpec(
            problem=_p(H=1, W=300, KH=1, KW=11, PAD=0, pad_w=25, dil_w=5),
            **_fk(1, 4, 2, 4, 256, **_PF),
        ),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "tapouter_dil12",
        DirectFwdTapOuterSpec(
            problem=_p(H=33, W=33, PAD=12, dil_h=12, dil_w=12),
            waves_k=1,
            waves_p=8,
            tiles_k=4,
            tiles_p=2,
            tile_w=32,
            ck=32,
            stages=2,
        ),
        build_direct_fwd_tapouter_wmma,
        tapouter_reason,
    ),
    (
        "gstream_c8_two_groups_per_step",
        FwdGstreamWmmaSpec(problem=_gs(8, 8), **_gk(2, 2, 1, 2, 16, 4)),
        build_fwd_gstream_wmma,
        fwd_gstream_reason,
    ),
    (
        "gstream_c16_s2_one_slot_fp16",
        FwdGstreamWmmaSpec(
            problem=_gs(16, 8, stride=2, dtype="fp16"), **_gk(2, 2, 1, 1, 16, 8, st=1)
        ),
        build_fwd_gstream_wmma,
        fwd_gstream_reason,
    ),
    (
        "gstream_c32_pf_depth2",
        FwdGstreamWmmaSpec(problem=_gs(32, 4), **_gk(2, 4, 1, 1, 16, 8, pf_depth=2)),
        build_fwd_gstream_wmma,
        fwd_gstream_reason,
    ),
    (
        "smallc_c3_kf_tb2",
        FwdSmallcWmmaSpec(
            problem=_p(H=32, W=40, cpg=3, kpg=64),
            waves_k=1,
            waves_p=1,
            tiles_k=2,
            tiles_p=4,
            out_h=4,
            out_w=16,
            tiles_per_block=2,
            k_fast=True,
        ),
        build_fwd_smallc_wmma,
        fwd_smallc_reason,
    ),
    (
        "smallc_c24_tap_major_fp16",
        FwdSmallcWmmaSpec(
            problem=_p(H=32, W=40, cpg=24, kpg=40, dtype="fp16"),
            waves_k=1,
            waves_p=2,
            tiles_k=1,
            tiles_p=2,
            out_h=4,
            out_w=16,
        ),
        build_fwd_smallc_wmma,
        fwd_smallc_reason,
    ),
    (
        "smallk_k4_one_slot",
        FwdSmallkWmmaSpec(
            problem=_p(H=32, W=40, cpg=200, kpg=4),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=6,
            out_w=16,
            ck=32,
            stages=1,
        ),
        build_fwd_smallk_wmma,
        fwd_smallk_reason,
    ),
    (
        "dgrad_wmma_one_slot",
        DirectDgradWmmaSpec(problem=_p(), **_dk(1, 8, 4, 2, st=1)),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "dgrad_wmma_tn4_two_slots_fp16",
        DirectDgradWmmaSpec(problem=_p(dtype="fp16"), **_dk(1, 8, 2, 2, 8, 4)),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "dgrad_wmma_stride2",
        DirectDgradWmmaSpec(problem=_p(stride=2), **_dk(1, 8, 2, 2, 8, 2)),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "dgrad_wmma_dilated",
        DirectDgradWmmaSpec(
            problem=_p(PAD=2, dil_h=2, dil_w=2), **_dk(1, 8, 4, 2, 32, st=1)
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "dgrad_wmma_pack4",
        DirectDgradWmmaSpec(
            problem=_p(groups=8, cpg=8, kpg=8),
            **_dk(1, 8, 2, 2, 16, 2, 32, 1, pack_groups=4),
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "dgrad_wmma_prefetch",
        DirectDgradWmmaSpec(problem=_p(dtype="fp16"), **_dk(1, 7, 4, 2, 28, **_PF)),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "patch_p4_scalar_shuffle",
        DgradPatchWmmaSpec(
            problem=_stem(4, 4, 0, 3),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=4,
            tile_w=16,
            r_blk=4,
        ),
        build_dgrad_patch_wmma,
        dgrad_patch_reason,
    ),
    (
        "patch_p16_one_slot",
        DgradPatchWmmaSpec(
            problem=_stem(16, 16, 0, 3),
            waves_c=2,
            waves_p=4,
            tiles_c=3,
            tiles_p=2,
            tile_w=16,
            r_blk=2,
            stages=1,
        ),
        build_dgrad_patch_wmma,
        dgrad_patch_reason,
    ),
    (
        "smallc_3x3s1_c4",
        DgradSmallcWmmaSpec(
            problem=_stem(3, 1, 1, 4),
            waves_c=1,
            waves_p=4,
            tiles_c=3,
            tiles_p=3,
            out_h=8,
            out_w=16,
        ),
        build_dgrad_smallc_wmma,
        dgrad_smallc_reason,
    ),
    (
        "smallc_7x7s2_c3_fp16",
        DgradSmallcWmmaSpec(
            problem=_stem(7, 2, 3, 3, dtype="fp16"),
            waves_c=2,
            waves_p=6,
            tiles_c=5,
            tiles_p=1,
            out_h=8,
            out_w=16,
        ),
        build_dgrad_smallc_wmma,
        dgrad_smallc_reason,
    ),
)


def _dw(C, **over):
    kw = dict(N=2, H=16, W=24, groups=C, cpg=1, kpg=1, KH=3, KW=3, PAD=1)
    kw.update(over)
    return DirectConvProblem(**kw)


class TestRdna3Atom(unittest.TestCase):
    def test_layout_row(self):
        self.assertEqual(RDNA_STAGED_FAMILIES["gfx11_rdna"], 16)
        for arch in _RDNA3:
            self.assertEqual(ArchTarget.from_gfx(arch).target_family, "gfx11_rdna")
            for dtype in ("fp16", "bf16"):
                atom = rdna_wmma_atom(arch, dtype)
                self.assertEqual(atom.frag, 16)
                self.assertFalse(atom.split_k)
                self.assertTrue(atom.rows_interleaved)
                self.assertEqual(atom.op.a_frag_len, 16)
        gfx12 = rdna_wmma_atom("gfx1201", "bf16")
        self.assertTrue(gfx12.split_k)
        self.assertFalse(gfx12.rows_interleaved)

    def test_gate(self):
        for arch in _RDNA3:
            why, target = wmma_fwd_gate(_p(), arch, "k", 32, register_staged=True)
            self.assertIsNone(why, arch)
            self.assertFalse(target.memory.has_tdm)
            why, _ = wmma_fwd_gate(_p(), arch, "k", 32)
            self.assertEqual(why, f"no TDM on {arch}")

    def _ops(self, fn):
        b = IRBuilder("k")
        lds = b.smem_alloc(BF16, [1, 512], name_hint="lds")
        c0 = b.const_i32(0)
        fn(b, lds, c0)
        return [op.name for op in b.kernel.body.ops]

    def test_fragment_and_accumulator_accesses(self):
        """A 16-half fragment is two 16-byte LDS reads; interleaved
        accumulator rows are eight 2-byte stores (one 16-byte store split
        across the lane halves on gfx12)."""

        def frag(n):
            def fn(b, lds, c0):
                read_frag(b, lds, c0, b.const_i32(16), BF16, n)

            return fn

        def acc(interleaved):
            def fn(b, lds, c0):
                val = b.vec_cast_f32_to(b.zero_vec_f32(8), BF16)
                lhalf = b.const_i32(1)
                stage_acc(b, lds, c0, c0, c0, lhalf, val, interleaved)

            return fn

        loads = [n for n in self._ops(frag(16)) if "smem_load" in n]
        self.assertEqual(len(loads), 2)
        self.assertEqual(len([n for n in self._ops(frag(8)) if "smem_load" in n]), 1)
        self.assertEqual(len([n for n in self._ops(acc(True)) if "smem_store" in n]), 8)
        self.assertEqual(
            len([n for n in self._ops(acc(False)) if "smem_store" in n]), 1
        )


class TestRdna3Specs(unittest.TestCase):
    def test_bodies_are_valid_on_gfx11(self):
        for label, spec, _build, reason in _BODIES:
            for arch in _RDNA3:
                with self.subTest(body=label, arch=arch):
                    self.assertIsNone(reason(spec, arch))

    def test_bodies_build(self):
        for label, spec, build, _reason in _BODIES:
            with self.subTest(body=label):
                self.assertEqual(build(spec, _ARCH).name, spec.kernel_name())

    def test_gstream_k_steps(self):
        """gfx11 issues one 16-wide WMMA per k-step: one tap and 16 channels
        (two block-diagonal groups of 8, one group of 16 or a 16-channel
        chunk of a wider group)."""
        for c, per_tap in ((8, 1), (16, 1), (32, 2)):
            spec = FwdGstreamWmmaSpec(problem=_gs(c, 32 // c), **_gk(2, 2, 1, 1, 16, 4))
            steps = spec.k_steps(16)
            self.assertEqual(len(steps), 9 * per_tap)
            self.assertTrue(all(t0 == t1 for t0, t1, _ in steps))

    def test_fwd_vgpr_budget_uses_16_half_fragments(self):
        spec = DirectFwdWmmaSpec(problem=_p(), **_fk(1, 8, 4, 4, st=1))
        self.assertIsNone(fwd_wmma_reason(spec, "gfx1201"))
        self.assertIn("VGPRs", fwd_wmma_reason(spec, _ARCH))

    def test_wgrad_staged_and_small_k(self):
        self.assertIn("gfx11_rdna", DW_WGRAD_STAGED_FAMILIES)
        self.assertIn("gfx11_rdna", WGRAD_SMALLK_FAMILIES)
        for arch in _RDNA3:
            spec = DwWgradLdsSpec(
                problem=_dw(64, KH=5, KW=5, PAD=2),
                lanes_w=8,
                wave_size=32,
                tap_rows=2,
                tap_cols=5,
            )
            self.assertEqual(is_valid_dw_wgrad_lds_spec(spec, arch), (True, "ok"))
            self.assertEqual(build_dw_wgrad_lds(spec, arch).name, spec.kernel_name())
            sk = WgradSmallKSpec(
                problem=_p(N=2, H=16, W=16, cpg=320, kpg=4, dtype="bf16")
            )
            self.assertEqual(is_valid_wgrad_smallk_spec(sk, arch), (True, "ok"))
            self.assertEqual(build_wgrad_smallk(sk, arch).name, sk.kernel_name())

    def test_dw_window_dot2(self):
        for arch in _RDNA3:
            self.assertIn(arch, DW_DGRAD_WIN_DOT2_ARCHES)
            spec = DirectDepthwiseDgradWindowedSpec(
                problem=_dw(64, H=14, W=14, KH=7, KW=7, PAD=3, dtype="bf16"),
                block_w=7,
                block_h=14,
                dot2=True,
                wave_size=32,
            )
            self.assertEqual(
                is_valid_depthwise_dgrad_win_spec(spec, arch), (True, "ok")
            )
            k = build_direct_depthwise_dgrad_windowed(spec, arch=arch)
            self.assertEqual(k.name, spec.kernel_name())


class TestRdna3AotGrid(unittest.TestCase):
    def test_gfx11_targets_build_the_rdna3_rows(self):
        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _caps_jobs

        for variant in _FWD + _DGRAD + _WGRAD:
            direction, caps_list = DIRECT_CAPABILITIES[variant]
            for arch in _RDNA3:
                n = sum(
                    len(_caps_jobs(arch, 32, variant, direction, caps, "fp16")[1])
                    for caps in caps_list
                )
                self.assertGreater(n, 0, (variant, arch))

    def test_rows_come_from_the_rdna3_tables(self):
        from kernels.conv import direct_aot_jobs as D

        for variant, table in (
            ("direct_fwd_tapouter_wmma", D.FWD_TAPOUTER_RDNA3_KNOBS),
            ("direct_fwd_gstream_wmma", D.FWD_GSTREAM_RDNA3_KNOBS),
        ):
            _, caps_list = D.DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                rows = list(D._knob_grid(variant, _ARCH, "bf16", caps))
                self.assertEqual(len(rows), len(table), (variant, caps))
        for variant, table, key_of in (
            (
                "direct_dgrad_wmma",
                D.DGRAD_WMMA_RDNA3_KNOBS,
                lambda c: (c.KH, c.PAD, c.stride, c.cpg, c.dil_h),
            ),
            ("direct_dgrad_patch_wmma", D.DGRAD_PATCH_RDNA3_KNOBS, lambda c: c.KH),
            (
                "direct_dgrad_smallc_wmma",
                D.DGRAD_SMALLC_RDNA3_KNOBS,
                lambda c: (c.KH, c.PAD, c.stride, c.cpg),
            ),
            (
                "direct_fwd_smallk_wmma",
                D.FWD_SMALLK_RDNA3_KNOBS_BY_LAYER,
                lambda c: (c.KH, c.KW, c.kpg),
            ),
        ):
            _, caps_list = D.DIRECT_CAPABILITIES[variant]
            seen = set()
            for caps in caps_list:
                rows = list(D._knob_grid(variant, _ARCH, "fp16", caps))
                key = key_of(caps)
                self.assertEqual(len(rows), len(table.get(key, ())), (variant, key))
                if rows:
                    seen.add(key)
            self.assertEqual(seen, set(table), variant)

    def test_gfx11_and_gfx12_tables_differ(self):
        """gfx11 takes its own rows: its 16-half fragments fit smaller
        register blocks than gfx12's."""
        from kernels.conv import direct_aot_jobs as D

        _, caps_list = D.DIRECT_CAPABILITIES["direct_fwd_wmma"]
        caps = next(c for c in caps_list if c.KH == c.KW == 3 and c.cpg == 0)
        g11 = list(D._knob_grid("direct_fwd_wmma", _ARCH, "bf16", caps))
        g12 = list(D._knob_grid("direct_fwd_wmma", "gfx1201", "bf16", caps))
        self.assertEqual(len(g11), len(D.FWD_WMMA_RDNA3_KNOBS))
        self.assertEqual(len(g12), len(D.FWD_WMMA_RDNA_KNOBS))
        self.assertNotEqual(g11, g12)

    def test_tap_major_small_c_has_no_gfx11_rows(self):
        from kernels.conv import direct_aot_jobs as D

        _, caps_list = D.DIRECT_CAPABILITIES["direct_fwd_smallc_wmma"]
        for caps in caps_list:
            rows = list(D._knob_grid("direct_fwd_smallc_wmma", _ARCH, "bf16", caps))
            if caps.cpg % 8 == 0:
                self.assertEqual(rows, [], caps)
            else:
                self.assertEqual(len(rows), len(D.FWD_SMALLC_RDNA3_KNOBS), caps)


@unittest.skipUnless(_HAS_ENGINE, "rocke_library_engine extension not importable")
class TestRdna3CrossEngine(unittest.TestCase):
    """Both engines build the same gfx11 kernels and refuse the same specs
    with the same reasons."""

    def _sides(self):
        import rocke_library_engine as eng
        from kernels.conv import engine_bridge as eb

        return {
            DirectFwdWmmaSpec: (
                eng.conv_direct_fwd_wmma_describe,
                eb.conv_direct_fwd_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_wmma,
                fwd_wmma_reason,
            ),
            DirectFwdTapOuterSpec: (
                eng.conv_direct_fwd_tapouter_wmma_describe,
                eb.conv_direct_fwd_tapouter_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_tapouter_wmma,
                tapouter_reason,
            ),
            FwdGstreamWmmaSpec: (
                eng.conv_direct_fwd_gstream_wmma_describe,
                eb.conv_direct_fwd_gstream_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_gstream_wmma,
                fwd_gstream_reason,
            ),
            FwdSmallcWmmaSpec: (
                eng.conv_direct_fwd_smallc_wmma_describe,
                eb.conv_direct_fwd_smallc_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_smallc_wmma,
                fwd_smallc_reason,
            ),
            FwdSmallkWmmaSpec: (
                eng.conv_direct_fwd_smallk_wmma_describe,
                eb.conv_direct_fwd_smallk_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_smallk_wmma,
                fwd_smallk_reason,
            ),
            DirectDgradWmmaSpec: (
                eng.conv_direct_dgrad_wmma_describe,
                eb.conv_direct_dgrad_wmma_spec_to_dict,
                eb.lower_conv_direct_dgrad_wmma,
                dgrad_wmma_reason,
            ),
            DgradPatchWmmaSpec: (
                eng.conv_dgrad_patch_wmma_describe,
                eb.conv_dgrad_patch_wmma_spec_to_dict,
                eb.lower_conv_dgrad_patch_wmma,
                dgrad_patch_reason,
            ),
            DgradSmallcWmmaSpec: (
                eng.conv_dgrad_smallc_wmma_describe,
                eb.conv_dgrad_smallc_wmma_spec_to_dict,
                eb.lower_conv_dgrad_smallc_wmma,
                dgrad_smallc_reason,
            ),
        }

    def _check_describe(self, spec, arch):
        describe, to_dict, _, reason = self._sides()[type(spec)]
        ok, why_cpp, name, grid, lds = describe(to_dict(spec), arch)
        why = reason(spec, arch)
        self.assertEqual(ok, why is None, (arch, spec, why, why_cpp))
        if why is not None:
            self.assertEqual(why_cpp, why, (arch, spec))
        self.assertEqual(name, spec.kernel_name())
        self.assertEqual(lds, spec.lds_bytes())
        if why is None:
            self.assertEqual(tuple(grid), spec.grid())

    def test_describe_agrees_over_the_gfx11_grid(self):
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec

        for variant in _FWD + _DGRAD:
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for dtype in ("fp16", "bf16"):
                for caps in caps_list:
                    probe = probe_problem(caps, dtype, variant)
                    for knobs in _knob_grid(variant, _ARCH, dtype, caps):
                        spec = make_direct_spec(variant, probe, knobs)
                        self._check_describe(spec, _ARCH)

    def test_bodies_lower_identically(self):
        from rocke.core import backend as bk

        for label, spec, _build, _reason in _BODIES:
            _, _, lower, _ = self._sides()[type(spec)]
            for arch in _RDNA3:
                with self.subTest(body=label, arch=arch):
                    py = lower(spec, arch=arch, backend="python")
                    cpp = lower(spec, arch=arch, backend="cpp")
                    self.assertEqual(
                        (py.backend, cpp.backend), (bk.BACKEND_PYTHON, bk.BACKEND_CPP)
                    )
                    self.assertEqual(cpp.llvm_text, py.llvm_text)


if __name__ == "__main__":
    unittest.main()
