# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The register-staged gfx12 RDNA path of the wave32 WMMA direct dgrad
families (``conv_direct_dgrad_wmma``, ``conv_dgrad_patch_wmma`` and
``conv_dgrad_smallc_wmma``) and the fdot2 form of the windowed depthwise
dgrad there, host side.

* The validators: gfx1200 / gfx1201 / gfx12-generic take the register-staged
  path (16-channel chunks, one or two LDS slots, the 64 KB LDS and VGPR
  budgets), every other target without TDM keeps its "no TDM" reason, and
  gfx1250 keeps its own checks.
* ``kernels.common.conv_wmma_rdna.transpose8``: a register transpose of eight
  8-element rows (32 byte permutes).
* The AOT grid: the gfx12 RDNA targets build the ``DGRAD_*_RDNA_KNOBS`` rows
  of their capability rows only, no other target's grid changes, and the
  windowed depthwise dgrad pairs its taps with fdot2 there.
* With ``rocke_library_engine``: the C++ validator, kernel name, grid and LDS
  size match Python's over the gfx12 RDNA grid and a set of refused specs, and
  both engines lower the same ``.ll`` for one spec of every register-staged
  body.

The byte-level parity of the same paths is gated by the families' parity
pairs (``tests/parity/conv_direct_dgrad_wmma_emit``,
``tests/parity/conv_dgrad_{patch,smallc}_wmma_emit`` and
``tests/parity/conv_direct_dgrad_ext_emit``); the GPU numerics are in
``test_conv_dgrad_direct_rdna_gpu.py``.
"""

from __future__ import annotations

import importlib.util
import unittest

from rocke.core.ir import BF16, IRBuilder, VectorType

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
from kernels.common.conv_direct_grouped import (
    DW_DGRAD_WIN_DOT2_ARCHES,
    DirectConvProblem,
)
from kernels.common.conv_wmma_rdna import transpose8

_ARCH = "gfx1201"
_RDNA4 = ("gfx1200", "gfx1201", "gfx12-generic")
_VARIANTS = (
    "direct_dgrad_wmma",
    "direct_dgrad_patch_wmma",
    "direct_dgrad_smallc_wmma",
)
_HAS_ENGINE = importlib.util.find_spec("rocke_library_engine") is not None


def _p(
    N=2,
    H=20,
    W=24,
    groups=1,
    cpg=64,
    kpg=96,
    KH=3,
    PAD=1,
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
        KW=KH,
        PAD=PAD,
        stride=stride,
        dil_h=dil_h,
        dil_w=dil_w,
        dtype=dtype,
    )


def _stem(K, S, PAD, C, dtype="bf16", H=64, W=64):
    return _p(H=H, W=W, cpg=C, kpg=64, KH=K, PAD=PAD, stride=S, dtype=dtype)


def _wmma(**kw):
    knobs = dict(waves_c=1, waves_p=8, tiles_c=4, tiles_p=4, ck=16, stages=1)
    knobs.update(kw)
    return knobs


def _patch(wc=1, wp=4, tc=3, tp=4, tw=16, rb=4, ck=32, **kw):
    return dict(
        waves_c=wc,
        waves_p=wp,
        tiles_c=tc,
        tiles_p=tp,
        tile_w=tw,
        r_blk=rb,
        ck=ck,
        **kw,
    )


def _smallc(wc=1, wp=4, tc=3, tp=3, oh=8, ow=16, ck=32, **kw):
    return dict(
        waves_c=wc,
        waves_p=wp,
        tiles_c=tc,
        tiles_p=tp,
        out_h=oh,
        out_w=ow,
        ck=ck,
        **kw,
    )


# One spec of every register-staged body: (label, spec, builder, reason).
_BODIES = (
    (
        "wmma_one_slot_two_passes",
        DirectDgradWmmaSpec(problem=_p(), **_wmma()),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "wmma_tn4_two_slots_fp16",
        DirectDgradWmmaSpec(
            problem=_p(dtype="fp16"),
            **_wmma(tiles_c=2, tiles_p=2, tile_w=8, tile_n=4, stages=2),
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "wmma_stride2",
        DirectDgradWmmaSpec(
            problem=_p(stride=2),
            **_wmma(tiles_c=2, tiles_p=2, tile_w=8, tile_n=2, stages=2),
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "wmma_dilated",
        DirectDgradWmmaSpec(problem=_p(PAD=2, dil_h=2, dil_w=2), **_wmma(tile_w=32)),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "wmma_pack4",
        DirectDgradWmmaSpec(
            problem=_p(groups=8, cpg=8, kpg=8),
            **_wmma(tiles_c=2, tiles_p=2, tile_n=2, ck=32, pack_groups=4),
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "wmma_prefetch",
        DirectDgradWmmaSpec(
            problem=_p(dtype="fp16"),
            **_wmma(
                waves_p=7,
                tiles_p=2,
                tile_w=28,
                prefetch=True,
                sched="iterative-ilp",
            ),
        ),
        build_direct_dgrad_wmma,
        dgrad_wmma_reason,
    ),
    (
        "patch_p4_scalar_shuffle",
        DgradPatchWmmaSpec(problem=_stem(4, 4, 0, 3), **_patch()),
        build_dgrad_patch_wmma,
        dgrad_patch_reason,
    ),
    (
        "patch_p16_vector_shuffle_one_slot",
        DgradPatchWmmaSpec(
            problem=_stem(16, 16, 0, 3),
            **_patch(wc=2, tc=3, tp=2, rb=2, stages=1),
        ),
        build_dgrad_patch_wmma,
        dgrad_patch_reason,
    ),
    (
        "smallc_3x3s1_c4",
        DgradSmallcWmmaSpec(problem=_stem(3, 1, 1, 4), **_smallc()),
        build_dgrad_smallc_wmma,
        dgrad_smallc_reason,
    ),
    (
        "smallc_7x7s2_c3_fp16",
        DgradSmallcWmmaSpec(
            problem=_stem(7, 2, 3, 3, "fp16"),
            **_smallc(wc=2, wp=6, tc=5, tp=1),
        ),
        build_dgrad_smallc_wmma,
        dgrad_smallc_reason,
    ),
)

# Refused specs: (label, spec, reason, arch, the reason's text).
_REFUSED = (
    (
        "wmma_three_stages",
        DirectDgradWmmaSpec(problem=_p(), **_wmma(stages=3)),
        dgrad_wmma_reason,
        _ARCH,
        "stages must be 1 or 2 without TDM (register-staged chunks)",
    ),
    (
        "wmma_split_barrier",
        DirectDgradWmmaSpec(problem=_p(), **_wmma(stages=2, split_barrier=True)),
        dgrad_wmma_reason,
        _ARCH,
        "split_barrier / wave_epilogue need TDM",
    ),
    (
        "wmma_ck24",
        DirectDgradWmmaSpec(problem=_p(), **_wmma(ck=24)),
        dgrad_wmma_reason,
        _ARCH,
        "ck 24 must be a positive multiple of 16",
    ),
    (
        "wmma_vgprs",
        DirectDgradWmmaSpec(problem=_p(), **_wmma(waves_p=4, tiles_c=8)),
        dgrad_wmma_reason,
        _ARCH,
        "~424 VGPRs of accumulators, fragments and staged loads",
    ),
    (
        "wmma_gfx11",
        DirectDgradWmmaSpec(problem=_p(), **_wmma()),
        dgrad_wmma_reason,
        "gfx11-generic",
        "no TDM on gfx11-generic",
    ),
    (
        "wmma_gfx1250_ck16",
        DirectDgradWmmaSpec(problem=_p(), **_wmma()),
        dgrad_wmma_reason,
        "gfx1250",
        "ck 16 must be a positive multiple of 32",
    ),
    (
        "patch_three_stages",
        DgradPatchWmmaSpec(problem=_stem(4, 4, 0, 3), **_patch(stages=3)),
        dgrad_patch_reason,
        _ARCH,
        "stages must be 1 or 2 without TDM (register-staged chunks)",
    ),
    (
        "patch_gfx1100",
        DgradPatchWmmaSpec(problem=_stem(4, 4, 0, 3), **_patch()),
        dgrad_patch_reason,
        "gfx1100",
        "no TDM on gfx1100",
    ),
    (
        "smallc_three_stages",
        DgradSmallcWmmaSpec(problem=_stem(3, 1, 1, 4), **_smallc(stages=3)),
        dgrad_smallc_reason,
        _ARCH,
        "stages must be 1 or 2 without TDM (register-staged chunks)",
    ),
    (
        "smallc_gfx11",
        DgradSmallcWmmaSpec(problem=_stem(3, 1, 1, 4), **_smallc()),
        dgrad_smallc_reason,
        "gfx11-generic",
        "no TDM on gfx11-generic",
    ),
)


class TestRdnaSpecs(unittest.TestCase):
    def test_bodies_are_valid_on_rdna4(self):
        for label, spec, _build, reason in _BODIES:
            for arch in _RDNA4:
                with self.subTest(body=label, arch=arch):
                    self.assertIsNone(reason(spec, arch))

    def test_refusals_hit_their_own_check(self):
        for label, spec, reason, arch, text in _REFUSED:
            with self.subTest(case=label):
                self.assertEqual(reason(spec, arch), text)

    def test_bodies_build(self):
        for label, spec, build, _reason in _BODIES:
            with self.subTest(body=label):
                kernel = build(spec, _ARCH)
                self.assertEqual(kernel.name, spec.kernel_name())

    def test_epilogue_passes_fit_the_lds(self):
        """A dX tile larger than 64 KB is staged in passes of whole channel
        tiles; a 16-channel chunk needs no row skew."""
        spec = DirectDgradWmmaSpec(problem=_p(), **_wmma())
        self.assertEqual(spec.x_pitch, 16)
        self.assertEqual(spec.rdna_epi_tiles, 2)
        self.assertLessEqual(spec.lds_bytes(tdm=False), 65536)
        small = DirectDgradWmmaSpec(problem=_p(), **_wmma(tiles_c=2, tiles_p=2))
        self.assertEqual(small.rdna_epi_tiles, 2)


class TestTranspose8(unittest.TestCase):
    def test_permutes(self):
        b = IRBuilder("t8")
        rows = [b.zero_vec(BF16, 8) for _ in range(8)]
        out = transpose8(b, rows, BF16)
        self.assertEqual(len(out), 8)
        self.assertTrue(all(v.type == VectorType(BF16, 8) for v in out))
        ops = [op.name for op in b.kernel.body.ops]
        self.assertEqual(ops.count("tile.byte_perm"), 32)


class TestRdnaAotGrid(unittest.TestCase):
    def test_rdna4_targets_build_the_staged_rows(self):
        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _caps_jobs

        for variant in _VARIANTS:
            direction, caps_list = DIRECT_CAPABILITIES[variant]
            for arch in _RDNA4:
                n = sum(
                    len(_caps_jobs(arch, 32, variant, direction, caps, "fp16")[1])
                    for caps in caps_list
                )
                self.assertGreater(n, 0, (variant, arch))
            n = sum(
                len(
                    _caps_jobs("gfx11-generic", 32, variant, direction, caps, "fp16")[1]
                )
                for caps in caps_list
            )
            self.assertEqual(n, 0, variant)

    def test_staged_rows_come_from_the_rdna_tables(self):
        from kernels.conv.direct_aot_jobs import (
            DGRAD_PATCH_RDNA_KNOBS,
            DGRAD_SMALLC_RDNA_KNOBS,
            DGRAD_WMMA_RDNA_KNOBS,
            DIRECT_CAPABILITIES,
            _knob_grid,
        )

        _, caps_list = DIRECT_CAPABILITIES["direct_dgrad_wmma"]
        for caps in caps_list:
            key = (caps.KH, caps.PAD, caps.stride, caps.cpg, caps.dil_h)
            rows = list(_knob_grid("direct_dgrad_wmma", _ARCH, "fp16", caps))
            self.assertEqual(len(rows), len(DGRAD_WMMA_RDNA_KNOBS.get(key, ())), key)
            for knobs in rows:
                self.assertEqual(knobs["ck"], 32 if caps.cpg else 16, (key, knobs))
                self.assertIn(knobs["stages"], (1, 2))
        for variant, table in (
            ("direct_dgrad_patch_wmma", DGRAD_PATCH_RDNA_KNOBS),
            ("direct_dgrad_smallc_wmma", DGRAD_SMALLC_RDNA_KNOBS),
        ):
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                key = (
                    caps.KH
                    if variant == "direct_dgrad_patch_wmma"
                    else (caps.KH, caps.PAD, caps.stride, caps.cpg)
                )
                rows = list(_knob_grid(variant, _ARCH, "fp16", caps))
                self.assertEqual(len(rows), len(table.get(key, ())), (variant, key))

    def test_tdm_targets_keep_their_rows(self):
        """No TDM target's grid carries a knob only the staged path takes."""
        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _knob_grid

        for variant in _VARIANTS:
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                for knobs in _knob_grid(variant, "gfx1250", "fp16", caps):
                    self.assertGreaterEqual(knobs.get("stages", 2), 2, knobs)
                    self.assertNotEqual(knobs.get("ck"), 16, knobs)

    def test_dw_window_pairs_taps_with_dot2(self):
        from kernels.conv.direct_aot_jobs import DirectCaps, _dw_win_policy_reason

        for arch in _RDNA4:
            self.assertIn(arch, DW_DGRAD_WIN_DOT2_ARCHES)
        for arch in ("gfx1100", "gfx11-generic", "gfx1250", "gfx942"):
            self.assertNotIn(arch, DW_DGRAD_WIN_DOT2_ARCHES)
        caps = DirectCaps(KH=7, PAD=3, stride=1, cpg=1, kpg=1)
        knobs = dict(block_w=7, block_h=7, block_waves=1, ch_per_lane=1)
        self.assertIsNone(_dw_win_policy_reason(caps, dict(knobs, dot2=True), _ARCH))
        self.assertIsNotNone(
            _dw_win_policy_reason(caps, dict(knobs, dot2=False), _ARCH)
        )


@unittest.skipUnless(_HAS_ENGINE, "rocke_library_engine extension not importable")
class TestRdnaCrossEngine(unittest.TestCase):
    """Both engines build the same register-staged kernels and refuse the same
    specs with the same reasons."""

    def _sides(self):
        import rocke_library_engine as eng
        from kernels.conv import engine_bridge as eb

        return {
            DirectDgradWmmaSpec: (
                eng.conv_direct_dgrad_wmma_describe,
                eb.conv_direct_dgrad_wmma_spec_to_dict,
                eb.lower_conv_direct_dgrad_wmma,
            ),
            DgradPatchWmmaSpec: (
                eng.conv_dgrad_patch_wmma_describe,
                eb.conv_dgrad_patch_wmma_spec_to_dict,
                eb.lower_conv_dgrad_patch_wmma,
            ),
            DgradSmallcWmmaSpec: (
                eng.conv_dgrad_smallc_wmma_describe,
                eb.conv_dgrad_smallc_wmma_spec_to_dict,
                eb.lower_conv_dgrad_smallc_wmma,
            ),
        }

    def _check_describe(self, spec, reason, arch):
        describe, to_dict, _ = self._sides()[type(spec)]
        ok, why_cpp, name, grid, lds = describe(to_dict(spec), arch)
        why = reason(spec, arch)
        self.assertEqual(ok, why is None, (arch, spec, why, why_cpp))
        if why is not None:
            self.assertEqual(why_cpp, why, (arch, spec))
        self.assertEqual(name, spec.kernel_name())
        self.assertEqual(lds, spec.lds_bytes())
        if why is None:
            self.assertEqual(tuple(grid), spec.grid())

    def test_describe_agrees_over_the_rdna_grid(self):
        from kernels.conv.direct_aot_jobs import (
            DIRECT_CAPABILITIES,
            _knob_grid,
            probe_problem,
        )
        from kernels.conv.direct_variants import make_direct_spec

        reasons = {
            "direct_dgrad_wmma": dgrad_wmma_reason,
            "direct_dgrad_patch_wmma": dgrad_patch_reason,
            "direct_dgrad_smallc_wmma": dgrad_smallc_reason,
        }
        for variant in _VARIANTS:
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for dtype in ("fp16", "bf16"):
                for caps in caps_list:
                    probe = probe_problem(caps, dtype, variant)
                    for knobs in _knob_grid(variant, _ARCH, dtype, caps):
                        spec = make_direct_spec(variant, probe, knobs)
                        for arch in (_ARCH, "gfx11-generic"):
                            self._check_describe(spec, reasons[variant], arch)

    def test_describe_agrees_on_refusals(self):
        for label, spec, reason, arch, _text in _REFUSED:
            with self.subTest(case=label):
                self._check_describe(spec, reason, arch)

    def test_bodies_lower_identically(self):
        from rocke.core import backend as bk

        for label, spec, _build, _reason in _BODIES:
            _, _, lower = self._sides()[type(spec)]
            with self.subTest(body=label):
                py = lower(spec, arch=_ARCH, backend="python")
                cpp = lower(spec, arch=_ARCH, backend="cpp")
                self.assertEqual(
                    (py.backend, cpp.backend), (bk.BACKEND_PYTHON, bk.BACKEND_CPP)
                )
                self.assertEqual(cpp.llvm_text, py.llvm_text)


if __name__ == "__main__":
    unittest.main()
