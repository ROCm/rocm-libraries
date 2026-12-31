# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The register-staged gfx12 RDNA path of the wave32 WMMA direct forward
families (``conv_direct_fwd_wmma``, ``conv_direct_fwd_tapouter_wmma``,
``conv_direct_fwd_gstream_wmma`` and ``conv_fwd_small_wmma``), host side.

* ``kernels.common.conv_wmma_rdna``: the layout row of each target family,
  the atom, and the refusal of a family without a row (gfx11 RDNA).
* The capability gate: ``register_staged`` admits gfx1200 / gfx1201 /
  gfx12-generic, and every other no-TDM target keeps its "no TDM" reason.
* The AOT grid: the gfx12 RDNA targets build the ``*_RDNA_*`` rows, every
  other target's direct grid is the TDM one (or none).
* With ``rocke_library_engine``: the C++ validator, kernel name, grid and LDS
  size match Python's over the gfx12 RDNA grid and a set of refused specs, and
  both engines lower the same ``.ll`` for one spec of every register-staged
  body.

The byte-level parity of the same paths is gated by the families' parity
pairs (``tests/parity/conv_direct_fwd_*_emit`` and
``tests/parity/conv_fwd_small_wmma_emit``); the GPU numerics are in
``test_conv_fwd_direct_rdna_gpu.py``.
"""

from __future__ import annotations

import importlib.util
import unittest

from rocke.tests.lanes import BUILD_VARIANT, skip_until_reason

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
from kernels.common.conv_direct_grouped import DirectConvProblem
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
    rdna_wmma_reason,
)

_ARCH = "gfx1201"
_RDNA4 = ("gfx1200", "gfx1201", "gfx12-generic")
_VARIANTS = (
    "direct_fwd_wmma",
    "direct_fwd_tapouter_wmma",
    "direct_fwd_gstream_wmma",
    "direct_fwd_smallc_wmma",
    "direct_fwd_smallk_wmma",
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


# One spec of every register-staged body: (label, spec, builder, reason).
_BODIES = (
    (
        "fwd_wmma_one_slot",
        DirectFwdWmmaSpec(
            problem=_p(), waves_k=1, waves_p=8, tiles_k=4, tiles_p=4, ck=16, stages=1
        ),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_tn4_two_slots_fp16",
        DirectFwdWmmaSpec(
            problem=_p(dtype="fp16"),
            waves_k=1,
            waves_p=8,
            tiles_k=2,
            tiles_p=2,
            tile_w=8,
            tile_n=4,
            ck=16,
            stages=2,
        ),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_packed",
        DirectFwdWmmaSpec(
            problem=_p(groups=8, cpg=4, kpg=4),
            waves_k=1,
            waves_p=8,
            tiles_k=2,
            tiles_p=2,
            tile_n=2,
            ck=32,
            stages=1,
            pack_groups=8,
        ),
        build_direct_fwd_wmma,
        fwd_wmma_reason,
    ),
    (
        "fwd_wmma_1x11_dil5",
        DirectFwdWmmaSpec(
            problem=_p(H=1, W=300, KH=1, KW=11, PAD=0, pad_w=25, dil_w=5),
            waves_k=1,
            waves_p=4,
            tiles_k=2,
            tiles_p=4,
            tile_w=256,
            ck=16,
            prefetch=True,
            sched="iterative-ilp",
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
        "gstream_c56_fp16",
        FwdGstreamWmmaSpec(
            problem=_p(H=28, W=28, groups=4, cpg=56, kpg=56, dtype="fp16"),
            waves_k=8,
            waves_p=1,
            tiles_k=1,
            tiles_p=2,
            tile_w=16,
            walk=4,
        ),
        build_fwd_gstream_wmma,
        fwd_gstream_reason,
    ),
    (
        "gstream_c16_s2_one_slot",
        FwdGstreamWmmaSpec(
            problem=_p(H=28, W=28, groups=8, cpg=16, kpg=16, stride=2),
            waves_k=2,
            waves_p=4,
            tiles_k=2,
            tiles_p=1,
            tile_w=16,
            walk=4,
            stages=1,
        ),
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
            tiles_p=8,
            out_h=8,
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
            tiles_k=2,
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
)

# Specs the register-staged validators refuse: (label, spec, reason fn, arch,
# reason text). Each case reaches its own check.
_REFUSED = (
    (
        "fwd_wmma_three_stages",
        DirectFwdWmmaSpec(
            problem=_p(), waves_k=1, waves_p=8, tiles_k=4, tiles_p=4, ck=16, stages=3
        ),
        fwd_wmma_reason,
        _ARCH,
        "stages must be 1 or 2 without TDM (register-staged chunks)",
    ),
    (
        "fwd_wmma_split_barrier",
        DirectFwdWmmaSpec(
            problem=_p(),
            waves_k=1,
            waves_p=8,
            tiles_k=4,
            tiles_p=4,
            ck=16,
            split_barrier=True,
        ),
        fwd_wmma_reason,
        _ARCH,
        "split_barrier, wave_epilogue, pingpong, the ring variants, "
        "tap_reuse, phase_split and the strided / poly views need TDM",
    ),
    (
        "fwd_wmma_ck24",
        DirectFwdWmmaSpec(
            problem=_p(), waves_k=1, waves_p=8, tiles_k=4, tiles_p=4, ck=24, stages=1
        ),
        fwd_wmma_reason,
        _ARCH,
        "ck 24 must be a positive multiple of 16",
    ),
    (
        "tapouter_tdm_split",
        DirectFwdTapOuterSpec(
            problem=_p(H=33, W=33, PAD=2, dil_h=2, dil_w=2), stages=2, tdm_split=2
        ),
        tapouter_reason,
        _ARCH,
        "tdm_split needs TDM",
    ),
    (
        "gstream_phase_split",
        FwdGstreamWmmaSpec(
            problem=_p(H=28, W=28, groups=8, cpg=16, kpg=16, stride=2),
            waves_k=2,
            waves_p=2,
            tiles_k=2,
            tiles_p=2,
            walk=4,
            phase_split=True,
        ),
        fwd_gstream_reason,
        _ARCH,
        "phase_split needs TDM",
    ),
    (
        "smallc_tdm_store",
        FwdSmallcWmmaSpec(problem=_p(H=32, W=40, cpg=4, kpg=64), tdm_store=True),
        fwd_smallc_reason,
        _ARCH,
        "tdm_store needs TDM",
    ),
    (
        "smallc_c40",
        FwdSmallcWmmaSpec(problem=_p(H=32, W=40, cpg=40, kpg=64)),
        fwd_smallc_reason,
        _ARCH,
        "C 40: neither <= 4 nor a multiple of 8 <= 32",
    ),
    (
        "smallc_k_fast_tdm",
        FwdSmallcWmmaSpec(problem=_p(H=32, W=40, cpg=4, kpg=64), k_fast=True),
        fwd_smallc_reason,
        "gfx1250",
        "k_fast is the RDNA raster",
    ),
    (
        # k_fast puts the tile groups on grid Y: 65536 of 8x32 output pixels.
        "smallc_k_fast_grid_y",
        FwdSmallcWmmaSpec(problem=_p(N=65536, H=8, W=32, cpg=1, kpg=8), k_fast=True),
        fwd_smallc_reason,
        _ARCH,
        "grid Y 65536 exceeds the hardware cap of 65535",
    ),
    (
        "smallk_three_stages",
        FwdSmallkWmmaSpec(problem=_p(H=32, W=40, cpg=64, kpg=4), stages=3),
        fwd_smallk_reason,
        _ARCH,
        "stages must be 1 or 2 without TDM (register-staged chunks)",
    ),
    (
        "fwd_wmma_gfx11",
        DirectFwdWmmaSpec(
            problem=_p(), waves_k=1, waves_p=8, tiles_k=4, tiles_p=4, ck=16, stages=1
        ),
        fwd_wmma_reason,
        "gfx1100",
        "no TDM on gfx1100",
    ),
)


class TestRdnaAtom(unittest.TestCase):
    def test_layout_rows(self):
        from rocke.core.arch import ArchTarget

        self.assertEqual(set(RDNA_STAGED_FAMILIES), {"gfx12_rdna"})
        for arch in _RDNA4:
            for dtype in ("fp16", "bf16"):
                target = ArchTarget.from_gfx(arch)
                self.assertIsNone(rdna_wmma_reason(target, arch, dtype))
                atom = rdna_wmma_atom(arch, dtype)
                self.assertEqual(atom.frag, 8)
                self.assertEqual((atom.op.m, atom.op.n, atom.op.k), (16, 16, 16))
        for arch in ("gfx1100", "gfx11-generic", "gfx1250"):
            target = ArchTarget.from_gfx(arch)
            self.assertEqual(
                rdna_wmma_reason(target, arch, "fp16"),
                f"no register-staged WMMA layout on {arch}",
            )
            with self.assertRaises(ValueError):
                rdna_wmma_atom(arch, "fp16")

    def test_gate(self):
        p = _p()
        for arch in _RDNA4:
            why, target = wmma_fwd_gate(p, arch, "k", 32, register_staged=True)
            self.assertIsNone(why, arch)
            self.assertFalse(target.memory.has_tdm)
            why, _ = wmma_fwd_gate(p, arch, "k", 32)
            self.assertEqual(why, f"no TDM on {arch}")
        for arch in ("gfx1100", "gfx11-generic"):
            why, _ = wmma_fwd_gate(p, arch, "k", 32, register_staged=True)
            self.assertEqual(why, f"no TDM on {arch}")
        why, _ = wmma_fwd_gate(p, "gfx1250", "k", 32, register_staged=True)
        self.assertIsNone(why)
        why, _ = wmma_fwd_gate(p, "gfx950", "k", 64, register_staged=True)
        self.assertEqual(why, "k is a wave32 kernel")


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

    def test_spec_dict_carries_k_fast(self):
        from kernels.conv.engine_bridge import (
            conv_direct_fwd_smallc_wmma_spec_to_dict,
        )

        spec = FwdSmallcWmmaSpec(problem=_p(cpg=3, kpg=64))
        self.assertIs(conv_direct_fwd_smallc_wmma_spec_to_dict(spec)["k_fast"], False)
        kf = FwdSmallcWmmaSpec(problem=_p(cpg=3, kpg=64), k_fast=True)
        self.assertIs(conv_direct_fwd_smallc_wmma_spec_to_dict(kf)["k_fast"], True)


class TestRdnaAotGrid(unittest.TestCase):
    def test_rdna4_targets_build_the_staged_rows(self):
        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _caps_jobs

        for variant in _VARIANTS:
            direction, caps_list = DIRECT_CAPABILITIES[variant]
            for arch in ("gfx1201", "gfx1200"):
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

    def test_staged_knobs_stay_off_tdm_targets(self):
        """No TDM target's grid carries a knob only the staged path takes."""
        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _knob_grid

        for variant in _VARIANTS:
            _, caps_list = DIRECT_CAPABILITIES[variant]
            for caps in caps_list:
                for knobs in _knob_grid(variant, "gfx1250", "fp16", caps):
                    self.assertFalse(knobs.get("k_fast"), (variant, knobs))
                    if variant != "direct_fwd_smallk_wmma":
                        self.assertNotEqual(knobs.get("stages"), 1, (variant, knobs))


@unittest.skipUnless(
    _HAS_ENGINE,
    skip_until_reason(
        BUILD_VARIANT, reason="rocke_library_engine extension not importable"
    ),
)
class TestRdnaCrossEngine(unittest.TestCase):
    """Both engines build the same register-staged kernels and refuse the same
    specs with the same reasons."""

    def _sides(self):
        import rocke_library_engine as eng
        from kernels.conv import engine_bridge as eb

        return {
            DirectFwdWmmaSpec: (
                eng.conv_direct_fwd_wmma_describe,
                eb.conv_direct_fwd_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_wmma,
            ),
            DirectFwdTapOuterSpec: (
                eng.conv_direct_fwd_tapouter_wmma_describe,
                eb.conv_direct_fwd_tapouter_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_tapouter_wmma,
            ),
            FwdGstreamWmmaSpec: (
                eng.conv_direct_fwd_gstream_wmma_describe,
                eb.conv_direct_fwd_gstream_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_gstream_wmma,
            ),
            FwdSmallcWmmaSpec: (
                eng.conv_direct_fwd_smallc_wmma_describe,
                eb.conv_direct_fwd_smallc_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_smallc_wmma,
            ),
            FwdSmallkWmmaSpec: (
                eng.conv_direct_fwd_smallk_wmma_describe,
                eb.conv_direct_fwd_smallk_wmma_spec_to_dict,
                eb.lower_conv_direct_fwd_smallk_wmma,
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
            "direct_fwd_wmma": fwd_wmma_reason,
            "direct_fwd_tapouter_wmma": tapouter_reason,
            "direct_fwd_gstream_wmma": fwd_gstream_reason,
            "direct_fwd_smallc_wmma": fwd_smallc_reason,
            "direct_fwd_smallk_wmma": fwd_smallk_reason,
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

    def test_describe_agrees_on_the_k_fast_grid(self):
        """k_fast moves the channel blocks to grid X, so more of them than the
        grid Y cap are admitted; the default raster refuses them."""
        kw = dict(problem=_p(N=1, H=4, W=4, cpg=1, kpg=16 * 65536), waves_k=1)
        kf = FwdSmallcWmmaSpec(tiles_k=1, k_fast=True, **kw)
        base = FwdSmallcWmmaSpec(tiles_k=1, **kw)
        self.assertIsNone(fwd_smallc_reason(kf, _ARCH))
        self.assertEqual(kf.grid(), (65536, 1, 1))
        self.assertIn("grid Y 65536", fwd_smallc_reason(base, _ARCH))
        for spec in (kf, base):
            self._check_describe(spec, fwd_smallc_reason, _ARCH)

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
