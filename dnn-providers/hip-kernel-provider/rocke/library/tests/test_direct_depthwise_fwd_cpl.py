# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Tests for channel-packed depthwise forward (``cpl``).

``DirectDepthwiseSpec.cpl`` (row-streaming, weights preloaded) and
``DirectDepthwiseTiledSpec.cpl`` (output-stationary): every lane owns ``cpl``
adjacent channels, input and output move as one vector per lane and the taps
run as packed ``<2 x f32>`` FMAs over channel pairs. ``cpl == 1`` is the
unchanged kernel.

CPU: validators, kernel names and the AOT grid entries. GPU (gfx1250):
numerics against a float64 numpy reference of the stored operands.

Run:
    PYTHONPATH=rocke/platform/python:rocke/library python -m pytest \\
        rocke/library/tests/test_direct_depthwise_fwd_cpl.py -v
"""

from __future__ import annotations

import dataclasses
import json
import unittest

import pytest
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.lanes import arch_skip_reason

from kernels.common import conv_direct_grouped as dc

from ._direct_conv_numeric import direct_fwd_peak_error

GPU_ARCH = get_device_arch(0)


def _problem(N=2, H=13, W=21, C=64, KH=3, PAD=1, stride=1, dtype="bf16"):
    return dc.DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=C,
        cpg=1,
        kpg=1,
        KH=KH,
        KW=KH,
        PAD=PAD,
        stride=stride,
        dtype=dtype,
    )


def _stream(p, **kn):
    return dc.DirectDepthwiseSpec(problem=p, wave_size=32, **kn)


def _tiled(p, **kn):
    return dc.DirectDepthwiseTiledSpec(problem=p, wave_size=32, **kn)


class TestDepthwiseFwdCplSpecs(unittest.TestCase):
    def test_stream_validation(self):
        ok = dc.is_valid_depthwise_spec
        self.assertTrue(ok(_stream(_problem(), block_w=4, cpl=2), "gfx1250")[0])
        self.assertTrue(ok(_stream(_problem(), block_w=4, cpl=4), "gfx1250")[0])
        self.assertFalse(ok(_stream(_problem(), cpl=3), "gfx1250")[0])
        self.assertFalse(ok(_stream(_problem(C=66), cpl=4), "gfx1250")[0])
        # 11x11 at 2 channels per lane would hold 242 weights per lane.
        why = ok(_stream(_problem(KH=11, PAD=5), cpl=2), "gfx1250")[1]
        self.assertIn("cpl=2", why)

    def test_tiled_validation(self):
        ok = dc.is_valid_depthwise_tiled_spec
        kn = dict(block_w=8, block_h=2)
        self.assertTrue(ok(_tiled(_problem(KH=7, PAD=3), cpl=2, **kn), "gfx1250")[0])
        self.assertFalse(ok(_tiled(_problem(C=66), cpl=4, **kn), "gfx1250")[0])
        # The packed registers count against the tile's budget.
        big = dict(block_w=7, block_h=7)
        self.assertTrue(ok(_tiled(_problem(KH=7, PAD=3), **big), "gfx1250")[0])
        self.assertFalse(ok(_tiled(_problem(KH=7, PAD=3), cpl=2, **big), "gfx1250")[0])

    def test_stride_skip_validation(self):
        ok = dc.is_valid_depthwise_spec
        s2 = _problem(KH=5, PAD=2, stride=2)
        self.assertTrue(ok(_stream(s2, cpl=2, stride_skip=True), "gfx1250")[0])
        self.assertFalse(ok(_stream(s2, stride_skip=True), "gfx1250")[0])
        self.assertFalse(ok(_stream(_problem(), cpl=2, stride_skip=True), "gfx1250")[0])
        # 3 accumulator rows instead of 5: block_w 24 fits only when skipping.
        self.assertFalse(ok(_stream(s2, block_w=24, cpl=2), "gfx1250")[0])
        self.assertTrue(
            ok(_stream(s2, block_w=24, cpl=2, stride_skip=True), "gfx1250")[0]
        )
        self.assertIn("_ss", _stream(s2, cpl=2, stride_skip=True).kernel_name())
        # Row blocks are a packed-kernel knob.
        self.assertTrue(ok(_stream(s2, cpl=2, block_h=4), "gfx1250")[0])
        self.assertFalse(ok(_stream(s2, block_h=4), "gfx1250")[0])
        ok_neg, why = ok(_stream(s2, cpl=2, block_h=-1), "gfx1250")
        self.assertFalse(ok_neg)
        self.assertIn("block_h -1", why)
        grid, _ = dc.direct_launch_geometry(_stream(s2, cpl=2, block_h=4))
        self.assertEqual(grid[2], s2.N * -(-s2.Ho // 4))

    def test_cpl1_name_unchanged(self):
        p = _problem()
        self.assertEqual(_stream(p).kernel_name(), _stream(p, cpl=1).kernel_name())
        self.assertEqual(_tiled(p).kernel_name(), _tiled(p, cpl=1).kernel_name())
        self.assertIn("cpl2", _stream(p, cpl=2).kernel_name())
        self.assertIn("cpl2", _tiled(p, cpl=2).kernel_name())

    def test_launch_geometry(self):
        p = _problem(C=96)
        grid, block = dc.direct_launch_geometry(_stream(p, block_w=4, cpl=4))
        self.assertEqual(block[0], 32)
        self.assertEqual(grid[1], 1)  # 32 lanes x 4 channels cover 96

    def test_aot_grid(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _caps_jobs

        wave = ArchTarget.from_gfx("gfx1250").wave_size
        for variant in ("direct_depthwise", "direct_depthwise_tiled"):
            _, caps_list = DIRECT_CAPABILITIES[variant]
            caps = next(c for c in caps_list if c.KH == 7 and c.stride == 1)
            _, jobs = _caps_jobs("gfx1250", wave, variant, "fwd", caps, "bf16")
            knobs = [json.loads(j.identity.knobs) for _, j in jobs]
            self.assertTrue(any(k.get("cpl") == 2 for k in knobs), variant)
            # cpl == 1 entries keep the knob-less identity.
            self.assertTrue(any("cpl" not in k for k in knobs), variant)


def _spatial(p, **kn):
    return dc.DirectDepthwiseSpatialSpec(problem=p, wave_size=32, **kn)


class TestDepthwiseSpatialSpecs(unittest.TestCase):
    """Row tiles and the rotated-filter dgrad of the small-group spatial kernel."""

    def test_refusals(self):
        ok = dc.is_valid_depthwise_spatial_spec
        p = _problem(C=3, KH=3, PAD=1)
        self.assertTrue(ok(_spatial(p, row_tile=4), "gfx1250")[0])
        # row_tile is non-negative: validate() raises, the validator reports.
        with self.assertRaisesRegex(ValueError, "row_tile must be >= 0"):
            _spatial(p, row_tile=-1).validate()
        self.assertIn("row_tile", ok(_spatial(p, row_tile=-1), "gfx1250")[1])
        # block_h (grid z) and row_tile (grid y) are exclusive.
        with self.assertRaisesRegex(ValueError, "exclusive"):
            _spatial(p, block_h=4, row_tile=4).validate()
        both = ok(_spatial(p, block_h=4, row_tile=4), "gfx1250")
        self.assertFalse(both[0])
        self.assertEqual(both[1], dc._SPATIAL_BH_RT_REASON)
        # The dgrad mode is a stride-1 pass: validate() raises, the validator reports.
        s2 = _problem(C=3, KH=3, PAD=1, stride=2)
        with self.assertRaisesRegex(ValueError, "needs stride 1"):
            _spatial(s2, dgrad=True).validate()
        self.assertIn("stride 1", ok(_spatial(s2, dgrad=True), "gfx1250")[1])
        # ... and needs a square filter ("same" padding keeps the rotation in place).
        wide = dc.DirectConvProblem(
            N=2, H=13, W=21, groups=3, cpg=1, kpg=1, KH=3, KW=5, PAD=1, dtype="bf16"
        )
        with self.assertRaisesRegex(ValueError, "square filter"):
            _spatial(wide, dgrad=True).validate()
        self.assertIn("square filter", ok(_spatial(wide, dgrad=True), "gfx1250")[1])
        # A column padding of its own is not one the row stream offsets by PAD.
        padw = dc.DirectConvProblem(
            N=2, H=13, W=21, groups=3, cpg=1, kpg=1, KH=3, KW=3, PAD=1, pad_w=0
        )
        self.assertFalse(ok(_spatial(padw), "gfx1250")[0])
        self.assertFalse(ok(_spatial(padw, dgrad=True), "gfx1250")[0])
        self.assertIn("one padding", ok(_spatial(padw), "gfx1250")[1])

    def test_names(self):
        p = _problem(C=3)
        self.assertNotIn("ry", _spatial(p).kernel_name())
        self.assertIn("ry4", _spatial(p, row_tile=4).kernel_name())
        self.assertNotIn("ry", _spatial(p, block_h=4).kernel_name())
        self.assertIn("dg", _spatial(p, dgrad=True).kernel_name())

    def test_ir_builds(self):
        # Row-tile, dgrad and dgrad row-tile bodies lower to IR on a wave32 arch.
        for kn in (dict(row_tile=4), dict(dgrad=True), dict(dgrad=True, row_tile=4)):
            spec = _spatial(_problem(C=3, KH=5, PAD=2), **kn)
            kernel = dc.build_direct_depthwise_spatial(spec, arch="gfx1250")
            self.assertTrue(kernel.name, kn)
            self.assertEqual("ry4" in kernel.name, bool(kn.get("row_tile")), kn)

    def test_dot2_with_dgrad_and_row_tile_builds_on_gfx950(self):
        # The dot2 weight preload carries the dgrad rotation; the pair is valid
        # on gfx950 only, and the kernel names keep the two apart.
        p = _problem(C=3, KH=5, PAD=2)
        names = set()
        for kn in (
            dict(dot2=True),
            dict(dot2=True, dgrad=True),
            dict(dot2=True, row_tile=4),
            dict(dot2=True, dgrad=True, row_tile=4),
        ):
            spec = dc.DirectDepthwiseSpatialSpec(problem=p, block_waves=1, **kn)
            ok, why = dc.is_valid_depthwise_spatial_spec(spec, "gfx950")
            self.assertTrue(ok, (kn, why))
            names.add(dc.build_direct_depthwise_spatial(spec, arch="gfx950").name)
            spec32 = dc.DirectDepthwiseSpatialSpec(
                problem=p, block_waves=1, wave_size=32, **kn
            )
            self.assertFalse(dc.is_valid_depthwise_spatial_spec(spec32, "gfx1250")[0])
        self.assertEqual(len(names), 4)

    def test_stride_skip_5x5_ir_builds(self):
        spec = _stream(
            _problem(KH=5, PAD=2, stride=2), block_w=4, cpl=2, stride_skip=True
        )
        self.assertTrue(dc.build_direct_depthwise(spec, arch="gfx1250").name)

    def test_aot_rows_stay_on_wave32(self):
        from rocke.core.arch import ArchTarget

        from kernels.conv.direct_aot_jobs import DIRECT_CAPABILITIES, _caps_jobs

        for variant, direction in (
            ("direct_depthwise_spatial", "fwd"),
            ("direct_depthwise_spatial_dgrad", "dgrad"),
        ):
            _, caps_list = DIRECT_CAPABILITIES[variant]
            caps = next(c for c in caps_list if c.KH == 3)
            seen = {}
            for arch in ("gfx950", "gfx1250"):
                wave = ArchTarget.from_gfx(arch).wave_size
                _, jobs = _caps_jobs(arch, wave, variant, direction, caps, "bf16")
                seen[arch] = [json.loads(j.identity.knobs) for _, j in jobs]
            # The wave64 packaged spatial variant takes no row_tile knob.
            self.assertFalse(any("row_tile" in k for k in seen["gfx950"]), variant)
            self.assertTrue(any("row_tile" in k for k in seen["gfx1250"]), variant)
            self.assertTrue(seen["gfx1250"], variant)
        # The spatial dgrad has no rows at all on the wave64 targets.
        _, caps_list = DIRECT_CAPABILITIES["direct_depthwise_spatial_dgrad"]
        caps = next(c for c in caps_list if c.KH == 3)
        for arch in ("gfx942", "gfx950"):
            wave = ArchTarget.from_gfx(arch).wave_size
            _, jobs = _caps_jobs(
                arch, wave, "direct_depthwise_spatial_dgrad", "dgrad", caps, "bf16"
            )
            self.assertEqual(list(jobs), [], arch)
        # The 3x3 Toeplitz dgrad form is cached on the wave32 WMMA targets as
        # well as on the wave64 MFMA ones.
        from kernels.conv.direct_aot_jobs import _dw_win_policy_reason

        win_caps = DIRECT_CAPABILITIES["direct_depthwise_dgrad_win"][1]
        caps = next(c for c in win_caps if c.KH == 3 and c.PAD == 1)
        self.assertIsNone(_dw_win_policy_reason(caps, {"mfma": True}, "gfx950"))
        self.assertIsNone(
            _dw_win_policy_reason(caps, {"mfma": True}, "gfx1250", wave_size=32)
        )
        # The wave32 scope stops at 9x9: the 11x11 'same'-padded cell is refused.
        big = dataclasses.replace(caps, KH=11, PAD=5)
        self.assertIsNotNone(
            _dw_win_policy_reason(big, {"mfma": True}, "gfx1250", wave_size=32)
        )


def _gpu_skip() -> str:
    if GPU_ARCH != "gfx1250":
        return arch_skip_reason(("gfx1250",), f"needs gfx1250 (got {GPU_ARCH!r})")
    return ""


_CASES = (
    # (problem kwargs, "stream"/"tiled", knobs)
    (dict(), "stream", dict(block_w=4, block_waves=1, cpl=2)),
    (dict(dtype="fp16", C=96), "stream", dict(block_w=8, block_waves=2, cpl=4)),
    (dict(H=12, W=12, stride=2), "stream", dict(block_w=7, block_waves=1, cpl=2)),
    (
        dict(H=15, W=9, KH=7, PAD=3, C=48),
        "stream",
        dict(block_w=7, block_waves=1, cpl=2),
    ),
    (
        dict(H=11, W=17, KH=5, PAD=2, stride=2, C=40),
        "stream",
        dict(block_w=4, block_waves=2, cpl=4),
    ),
    # stride_skip: output-row accumulators only (period S * ceil(KH / S)).
    (
        dict(H=13, W=17, KH=5, PAD=2, stride=2),
        "stream",
        dict(block_w=4, block_waves=1, cpl=2, stride_skip=True),
    ),
    (
        dict(N=1, H=56, W=56, KH=5, PAD=2, stride=2, C=96, dtype="fp16"),
        "stream",
        dict(block_w=16, block_waves=2, cpl=2, stride_skip=True),
    ),
    (
        dict(H=14, W=9, stride=2),
        "stream",
        dict(block_w=8, block_waves=1, cpl=2, stride_skip=True),
    ),
    (
        dict(H=15, W=19, KH=7, PAD=3, stride=2, C=32),
        "stream",
        dict(block_w=4, block_waves=1, cpl=4, stride_skip=True),
    ),
    (
        dict(H=10, W=11, stride=3),
        "stream",
        dict(block_w=4, block_waves=1, cpl=2, stride_skip=True),
    ),
    # Row blocks (block_h, grid z = n * row blocks): ragged last block,
    # stride 2 with and without stride_skip, a block shorter than the filter.
    (
        dict(H=13, W=17, KH=5, PAD=2, C=96),
        "stream",
        dict(block_w=4, block_waves=1, cpl=2, block_h=4),
    ),
    (
        dict(H=29, W=17, KH=5, PAD=2, stride=2),
        "stream",
        dict(block_w=4, block_waves=2, cpl=2, stride_skip=True, block_h=3),
    ),
    (
        dict(H=14, W=9, stride=2, dtype="fp16"),
        "stream",
        dict(block_w=2, block_waves=1, cpl=2, block_h=2),
    ),
    (
        dict(N=3, H=31, W=19, KH=7, PAD=3, stride=2, C=32),
        "stream",
        dict(block_w=4, block_waves=1, cpl=4, stride_skip=True, block_h=5),
    ),
    (
        dict(H=11, W=12, KH=5, PAD=2),
        "stream",
        dict(block_w=8, block_waves=1, cpl=2, block_h=1),
    ),
    (dict(), "tiled", dict(block_w=8, block_h=2, block_waves=1, cpl=2)),
    (
        dict(H=15, W=9, KH=7, PAD=3, C=48, dtype="fp16"),
        "tiled",
        dict(block_w=4, block_h=4, block_waves=2, cpl=2),
    ),
    (
        dict(H=12, W=13, stride=2, C=96),
        "tiled",
        dict(block_w=8, block_h=2, block_waves=2, cpl=2),
    ),
    (
        dict(H=20, W=19, KH=13, PAD=6),
        "tiled",
        dict(block_w=8, block_h=1, block_waves=1, cpl=2),
    ),
    (
        dict(H=10, W=11, PAD=0, C=32),
        "tiled",
        dict(block_w=4, block_h=2, block_waves=1, cpl=4, unroll_rows=True),
    ),
)


class TestParityEmitterReservedIndices(unittest.TestCase):
    """The parity emitter's reserved indices are a refusal, not a failure.

    The HIP source identity gate treats a config that raises a refusal type
    (ValueError) as the builder refusing it, and any other exit as a failure;
    the indices reserved for a sibling change must therefore raise ValueError,
    and the configs past them must still resolve.
    """

    @staticmethod
    def _emitter():
        import importlib.util
        import sys
        from pathlib import Path

        parity = Path(__file__).parent / "parity"
        if str(parity) not in sys.path:
            sys.path.insert(0, str(parity))
        path = parity / "conv_direct_grouped_emit.py"
        spec = importlib.util.spec_from_file_location("_cdg_parity_emit", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_indices_below_the_reserved_block_resolve_and_the_block_is_refused(self):
        """Every index from the small-K wgrad block to the dot2 block and of the
        pp_sched and tiled wgrad knob blocks (497..526) resolves; every
        unassigned index (467..496) is a ValueError, never the "unknown config" exit that ends the family.
        """
        emit = self._emitter()
        live = list(range(emit._WGRAD_SK_CFG_BASE, emit._RESERVED_END_CFG_BASE))
        live += list(range(emit._WGRAD_PPS_CFG_BASE, emit._FLEX_HELPER_CFG_BASE))
        for idx in live:
            with self.subTest(idx=idx):
                kind, _spec, _arch = emit._spec(idx)
                self.assertTrue(kind)
        unassigned = [
            idx
            for idx in range(emit._RESERVED_END_CFG_BASE, emit._FLEX_HELPER_CFG_BASE)
            if idx not in live
        ]
        self.assertEqual(len(unassigned), 30)
        for idx in unassigned:
            with self.subTest(idx=idx):
                with self.assertRaisesRegex(ValueError, "reserved"):
                    emit._spec(idx)

    def test_c_twin_reserves_the_same_indices_with_a_refusal(self):
        """The C twin's reserved bases and refusal text match the Python ones."""
        import re
        from pathlib import Path

        emit = self._emitter()
        src = (
            Path(__file__).parent / "parity" / "conv_direct_grouped_emit.c"
        ).read_text(encoding="utf-8")
        for name, value in (
            ("WGRAD_SK_CFG_BASE", emit._WGRAD_SK_CFG_BASE),
            ("FOLD_KNOB_CFG_BASE", emit._FOLD_KNOB_CFG_BASE),
            ("RESERVED_END_CFG_BASE", emit._RESERVED_END_CFG_BASE),
            ("SPATIAL_DOT2_CFG_BASE", emit._SPATIAL_DOT2_CFG_BASE),
            ("DW_ADIR_CFG_BASE", emit._DW_ADIR_CFG_BASE),
            ("WGRAD_PPS_CFG_BASE", emit._WGRAD_PPS_CFG_BASE),
            ("WGRAD_KNOB_CFG_BASE", emit._WGRAD_KNOB_CFG_BASE),
            ("FLEX_HELPER_CFG_BASE", emit._FLEX_HELPER_CFG_BASE),
        ):
            m = re.search(rf"#define {name} (\d+)", src)
            self.assertIsNotNone(m, name)
            self.assertEqual(int(m.group(1)), value, name)
        self.assertIn("build failed: config index %d is reserved", src)

    def test_configs_past_the_reserved_range_resolve(self):
        emit = self._emitter()
        for idx in (
            emit._REG_KNOB_CFG_BASE,
            emit._WGRAD_SK_CFG_BASE - 1,
            emit._SPATIAL_DGRAD_CFG_BASE,
            emit._ROWBLOCK_CFG_BASE,
            emit._DW_ADIR_CFG_BASE,
            emit._SPATIAL_DOT2_CFG_BASE,
            emit._WGRAD_PPS_CFG_BASE,
            emit._FLEX_HELPER_CFG_BASE,
        ):
            with self.subTest(idx=idx):
                kind, _spec, _arch = emit._spec(idx)
                self.assertTrue(kind)


@pytest.mark.gpu
@unittest.skipUnless(not _gpu_skip(), _gpu_skip() or "no GPU")
class TestDepthwiseFwdCplGpu(unittest.TestCase):
    def _check(self, pkw, kind, knobs):
        from rocke import compile_kernel

        p = _problem(**pkw)
        if kind == "stream":
            spec = _stream(p, **knobs)
            ok, why = dc.is_valid_depthwise_spec(spec, GPU_ARCH)
            self.assertTrue(ok, why)
            kernel = dc.build_direct_depthwise(spec, arch=GPU_ARCH)
        else:
            spec = _tiled(p, **knobs)
            ok, why = dc.is_valid_depthwise_tiled_spec(spec, GPU_ARCH)
            self.assertTrue(ok, why)
            kernel = dc.build_direct_depthwise_tiled(spec, GPU_ARCH)
        art = compile_kernel(kernel, arch=GPU_ARCH)
        grid, block = dc.direct_launch_geometry(spec)
        err = direct_fwd_peak_error(art, p, grid=grid, block=block)
        self.assertLess(err, 1e-2, f"{pkw} {kind} {knobs}: rel err {err:.3g}")

    def test_cases(self):
        for pkw, kind, knobs in _CASES:
            with self.subTest(problem=pkw, kind=kind, knobs=knobs):
                self._check(pkw, kind, knobs)


if __name__ == "__main__":
    unittest.main()
