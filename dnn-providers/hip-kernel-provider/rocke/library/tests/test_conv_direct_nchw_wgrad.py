# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU correctness for the direct-style native-NCHW wgrad convolution.

:mod:`kernels.common.conv_direct_nchw_wgrad` is a productionized,
C++-mirrored, byte-identity-gated kernel family -- see its module docstring --
so this test checks GPU correctness: the knob space compiles, launches, and
matches the float64 weight-gradient reference
(:func:`rocke.numeric.conv.conv_wgrad`) of the stored operands in NCHW / NKHW /
KCYX (no permute on the kernel's side), including image-edge
tiles, partial spatial tiles and split degrees past the tile count.

Tolerance: max |dW - ref| / max(max |ref|, 1) below ``_TOL``, the metric and
fp16 / bf16 bound of ``test_conv_wgrad_correctness.py`` (each split rounds its
partial to 16 bits before the packed atomic add, as there).

The mutation check rebuilds the kernel with the image-edge masking of the X
window removed (``_MUTATIONS``) and requires the edge cases to fail, so the
shapes here do exercise the padding path.

Run as a module from ``library/`` if pytest reports "No HIP GPUs are available"::

    python -m tests.test_conv_direct_nchw_wgrad
"""

from __future__ import annotations

import re
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from rocke.numeric import storage
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import get_device_arch

from kernels.common import conv_direct_nchw_wgrad as wgrad_mod
from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_common import (
    NCHW_ARCH_ATOMS,
    nchw_wgrad_arch_reason,
)
from kernels.common.conv_direct_nchw_wgrad import (
    DirectNchwWgradSpec,
    build_direct_conv_nchw_wgrad,
    is_valid_direct_nchw_wgrad_spec,
    direct_nchw_wgrad_launch_values,
    direct_nchw_wgrad_signature,
)

from ._direct_nchw_numeric import (
    nchw_wgrad_reference,
    peak_error,
    poisoned,
    stored_uniform,
)

_TOL = {"fp16": 5e-2, "bf16": 5e-2}  # test_conv_wgrad_correctness.py's _TOL

GPU_ARCH = get_device_arch(0)


def _gpu_skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if GPU_ARCH not in ("gfx950", "gfx942"):
        return f"this family targets gfx950 and gfx942 (got {GPU_ARCH!r})"
    return ""


_GPU_SKIP = _gpu_skip_reason()


def _lds_only_on_gfx950(spec: DirectNchwWgradSpec) -> str:
    """The reason ``spec`` runs on gfx950 but not on the GPU's arch when that
    is its LDS budget alone (gfx942: 64 KiB), else "" (run it, so any other
    refusal still fails the test)."""
    if GPU_ARCH == "gfx950" or not is_valid_direct_nchw_wgrad_spec(spec)[0]:
        return ""
    ok, why = is_valid_direct_nchw_wgrad_spec(spec, arch=GPU_ARCH)
    return "" if ok or not why.startswith("LDS ") else why


def _problem(N, C, K, H, W, stride=1, k=3, dtype="fp16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=k,
        KW=k,
        PAD=k // 2,
        stride=stride,
        dtype=dtype,
    )


def run_direct_nchw_wgrad(
    arch: str,
    spec: DirectNchwWgradSpec,
    split: int = 1,
    poison: bool = False,
    art=None,
    num_xcds: int = 8,
):
    """Compile, launch and check one spec; returns ``(ok, rel_err)``.

    ``poison`` fills dW with NaN instead of zero (plain-store epilogue only:
    an element the kernel misses then fails the check). ``art``: launch this
    already-compiled binary (built for another shape) instead of compiling
    ``spec``. ``num_xcds``: the XCD count the block remap assumes. A
    ``two_stage`` spec adds into a zeroed fp32 dW (its workspace); the check
    reads that.
    """
    from rocke import compile_kernel
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    p = spec.problem
    ok, why = is_valid_direct_nchw_wgrad_spec(spec, arch=arch)
    if not ok:
        raise AssertionError(f"invalid spec {spec.kernel_name()}: {why}")
    if art is None:
        art = compile_kernel(build_direct_conv_nchw_wgrad(spec, arch=arch), arch=arch)

    rng = np.random.default_rng(0)
    X = stored_uniform(rng, (p.N, p.total_c, p.H, p.W), p.dtype)
    dY = stored_uniform(rng, (p.N, p.total_k, p.Ho, p.Wo), p.dtype)
    ref = nchw_wgrad_reference(
        p, storage.decode(X, p.dtype), storage.decode(dY, p.dtype)
    )
    dW_shape = (p.total_k, p.cpg, p.KH, p.KW)
    dW_dtype = "fp32" if spec.two_stage else p.dtype
    # The atomic epilogue accumulates into zero; the store one overwrites.
    dW_init = poisoned(dW_shape, dW_dtype, 0xFF if poison else 0x00)

    dY_dev = DeviceArray(dY, p.dtype)
    X_dev = DeviceArray(X, p.dtype)
    dW_dev = DeviceArray(dW_init, dW_dtype)
    launcher = KernelLauncher(
        hsaco=art.hsaco,
        kernel_name=art.kernel_name,
        signature=direct_nchw_wgrad_signature(spec),
    )
    launcher(
        direct_nchw_wgrad_launch_values(
            spec,
            dY_dev.data_ptr(),
            X_dev.data_ptr(),
            dW_dev.data_ptr(),
            dY_dev.nbytes,
            X_dev.nbytes,
            split,
            num_xcds,
        ),
        config=LaunchConfig(
            grid=spec.launch_grid(split), block=(spec.threads, 1, 1), fence=True
        ),
    )
    rel = peak_error(dW_dev.read(), ref, dW_dtype)
    return rel < _TOL[p.dtype], rel


def _launch_values(spec: DirectNchwWgradSpec, split: int = 1) -> dict:
    """Launch values with stand-in pointers and the operand sizes the spec's
    problem implies (the launch guard checks them)."""
    p = spec.problem
    return direct_nchw_wgrad_launch_values(
        spec,
        1,
        2,
        3,
        2 * p.N * p.total_k * p.Ho * p.Wo,
        2 * p.N * p.total_c * p.H * p.W,
        split,
    )


def _lowered(spec: DirectNchwWgradSpec) -> str:
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    return lower_kernel_to_llvm(build_direct_conv_nchw_wgrad(spec), arch="gfx950")


# Shapes one binary has to serve: batch, channels, image size and the
# Ho / Wo tails all differ (every tile in the knob rows below divides C, K).
_SHAPES = ((2, 64, 64, 32, 32), (1, 128, 256, 24, 64), (3, 192, 64, 17, 48))


class TestDirectNchwWgradShapeInvariance(unittest.TestCase):
    """CPU only: the extents are kernargs, so the IR is the same for every
    shape -- an AOT binary built on the cache's probe problem serves them all."""

    def test_ir_identical_across_shapes(self):
        knob_rows = (
            {},
            dict(y_groups=3, epilogue="direct", tile_m=32, tile_c=32, waves_m=1),
            dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2),
            dict(lds_buffers=2, tile_h=2, atomic=False),
            dict(prefetch=False, xcd_remap=False),
        )
        for stride in (1, 2):
            for kw in knob_rows:
                irs = set()
                for N, C, K, H, W in _SHAPES:
                    spec = DirectNchwWgradSpec(
                        problem=_problem(N, C, K, H, W, stride=stride), **kw
                    )
                    ok, why = is_valid_direct_nchw_wgrad_spec(spec)
                    self.assertTrue(ok, why)
                    irs.add(_lowered(spec))
                with self.subTest(stride=stride, knobs=kw):
                    self.assertEqual(len(irs), 1)

    def test_launch_values_carry_the_extents(self):
        p = _problem(3, 192, 64, 17, 48, stride=2)
        spec = DirectNchwWgradSpec(problem=p)
        vals = _launch_values(spec, 6)
        sig = direct_nchw_wgrad_signature(spec)
        self.assertEqual(list(vals), [a["name"] for a in sig])
        self.assertEqual(
            [vals[n] for n in ("N", "C", "K", "H", "W", "Ho", "Wo")],
            [3, 192, 64, 17, 48, 9, 24],
        )

    def test_tile_decode_magic_pairs(self):
        """The host magic pairs reproduce t // n_tiles_w, then // n_tiles_h,
        for every spatial tile of the shape (the kernel's tile decode)."""
        for N, C, K, H, W in _SHAPES:
            for stride in (1, 2):
                spec = DirectNchwWgradSpec(problem=_problem(N, C, K, H, W, stride))
                v = _launch_values(spec)
                nht, nwt = spec.n_tiles_hw()

                def div(x, m, sh):
                    return ((((x * (m % (1 << 32))) >> 32) + x) % (1 << 32)) >> sh

                for t in range(spec.n_tiles):
                    r2 = div(t, v["nwt_magic"], v["nwt_shift"])
                    self.assertEqual(r2, t // nwt)
                    self.assertEqual(div(r2, v["nht_magic"], v["nht_shift"]), r2 // nht)


class TestDirectNchwWgradGfx942Host(unittest.TestCase):
    """CPU only: gfx942 has neither the 16x16x32 16-bit MFMA nor
    ``ds_read_b64_tr_b16`` and moves at most one dword per lane into LDS. Its
    binary runs every 16x16x32 step as two 16x16x16 MFMAs, reads its X
    fragments without the transpose, and the ``pp`` mode DMAs one dword at a
    time; 64 KiB of LDS drops the larger windows."""

    @staticmethod
    def _calls(ir, name):
        return sum(name in line and "declare" not in line for line in ir.splitlines())

    @staticmethod
    def _ir(spec, arch):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        return lower_kernel_to_llvm(
            build_direct_conv_nchw_wgrad(spec, arch=arch), arch=arch
        )

    def test_each_k32_step_is_two_k16_mfmas_and_no_transpose_read(self):
        for dtype, k16, k32 in (
            ("fp16", "mfma.f32.16x16x16f16(", "mfma.f32.16x16x32.f16("),
            ("bf16", "mfma.f32.16x16x16bf16.1k(", "mfma.f32.16x16x32.bf16("),
        ):
            for kw in (
                {},
                dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2),
            ):
                spec = DirectNchwWgradSpec(
                    problem=_problem(2, 64, 64, 32, 32, dtype=dtype), **kw
                )
                ir950, ir942 = self._ir(spec, "gfx950"), self._ir(spec, "gfx942")
                with self.subTest(dtype=dtype, knobs=kw):
                    self.assertNotIn(k32, ir942)
                    self.assertNotIn("ds.read.tr", ir942)
                    self.assertGreater(self._calls(ir950, k32), 0)
                    self.assertEqual(
                        self._calls(ir942, k16), 2 * self._calls(ir950, k32)
                    )

    def test_pp_dmas_one_dword_per_lane(self):
        spec = DirectNchwWgradSpec(
            problem=_problem(2, 64, 64, 32, 32), pp=True, tile_h=0
        )
        ir950, ir942 = self._ir(spec, "gfx950"), self._ir(spec, "gfx942")
        dma = "llvm.amdgcn.raw.ptr.buffer.load.lds(ptr addrspace(8)"

        def sizes(ir):
            return [
                line.split(dma)[1].split(", ")[2]
                for line in ir.splitlines()
                if dma in line and "declare" not in line
            ]

        self.assertEqual(set(sizes(ir950)), {"i32 16"})
        self.assertEqual(set(sizes(ir942)), {"i32 4"})
        self.assertEqual(len(sizes(ir942)), 4 * len(sizes(ir950)))

    def test_lds_budget_and_arch_refusals(self):
        s1 = DirectNchwWgradSpec(problem=_problem(2, 64, 64, 32, 32))
        self.assertEqual(is_valid_direct_nchw_wgrad_spec(s1, "gfx942"), (True, "ok"))
        # Stride 2 doubles the default window: past gfx942's 64 KiB.
        s2 = DirectNchwWgradSpec(problem=_problem(2, 64, 64, 32, 32, stride=2))
        self.assertTrue(is_valid_direct_nchw_wgrad_spec(s2)[0])
        ok, why = is_valid_direct_nchw_wgrad_spec(s2, "gfx942")
        self.assertFalse(ok)
        self.assertRegex(why, r"^LDS \d+ B exceeds 65536 B$")
        self.assertTrue(
            is_valid_direct_nchw_wgrad_spec(replace(s2, tile_w=16), "gfx942")[0]
        )
        # No MFMA at all (RDNA): neither atom of K32Mfma.
        ok, why = is_valid_direct_nchw_wgrad_spec(s1, "gfx1201")
        self.assertFalse(ok)
        self.assertEqual(
            why, "missing mfma_f32_16x16x32_f16 and mfma_f32_16x16x16_f16 on gfx1201"
        )
        # MFMAs and wave64, but not validated on device: refused until it is.
        ok, why = is_valid_direct_nchw_wgrad_spec(s1, "gfx90a")
        self.assertFalse(ok)
        self.assertEqual(
            why, "native NCHW wgrad is validated on gfx950 and gfx942 only (not gfx90a)"
        )


class TestDirectNchwWgradArchGate(unittest.TestCase):
    """CPU only: the C++ arch gate (nchw_wgrad_arch_check over
    NCHW_WGRAD_ARCHS) and Python's (nchw_wgrad_arch_reason: gfx950 and
    NCHW_ARCH_ATOMS) take the same archs, so an arch added to NCHW_ARCH_ATOMS
    for fwd / dgrad does not enable native wgrad in one engine only."""

    _HEADER = (
        Path(__file__).resolve().parents[1]
        / "cpp"
        / "include"
        / "rocke"
        / "instance_conv_direct_nchw_common_internal.hpp"
    )

    def _cpp_archs(self) -> list:
        if not self._HEADER.is_file():
            self.skipTest(f"the C++ mirror is not beside this test: {self._HEADER}")
        match = re.search(
            r"NCHW_WGRAD_ARCHS\[\]\s*=\s*\{([^}]*)\}", self._HEADER.read_text()
        )
        self.assertIsNotNone(match, f"no NCHW_WGRAD_ARCHS table in {self._HEADER}")
        return re.findall(r'"(\w+)"', match.group(1))

    def test_the_cpp_gate_lists_the_python_archs(self):
        from rocke.core.arch import known_arches

        cpp = self._cpp_archs()
        # The same order too: it spells the refusal both engines print.
        self.assertEqual(cpp, ["gfx950", *sorted(NCHW_ARCH_ATOMS)])
        for arch in known_arches():
            with self.subTest(arch=arch):
                self.assertEqual(nchw_wgrad_arch_reason(arch) is None, arch in cpp)


class TestDirectNchwWgradWTailHost(unittest.TestCase):
    """``w_tail``: the binaries for W or Wo % 8 != 0, and only those."""

    def test_validation_routes_by_width(self):
        def ok(p, **kw):
            return is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p, **kw))

        tail, aligned = _problem(1, 64, 64, 14, 14), _problem(1, 64, 64, 16, 16)
        self.assertTrue(ok(tail, w_tail=True)[0], ok(tail, w_tail=True)[1])
        self.assertIn("w_tail", ok(aligned, w_tail=True)[1])
        self.assertFalse(ok(tail)[0])
        # W aligned, Wo not (stride 2, W 16 -> Wo 8 is aligned; W 24 -> 12 not).
        self.assertTrue(ok(_problem(1, 64, 64, 24, 24, stride=2), w_tail=True)[0])

    def test_ir_identical_across_tail_shapes(self):
        knob_rows = (
            {},
            dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2),
            dict(lds_buffers=2, tile_h=2),
            dict(prefetch=False),
            dict(
                tile_m=32,
                tile_c=32,
                waves_m=1,
                waves_c=1,
                waves_t=3,
                tile_h=8,
                tile_w=16,
            ),
        )
        shapes = ((2, 64, 64, 14, 14), (1, 128, 64, 9, 65), (3, 64, 192, 17, 30))
        for stride in (1, 2):
            for kw in knob_rows:
                specs = [
                    DirectNchwWgradSpec(
                        problem=_problem(*s, stride=stride), w_tail=True, **kw
                    )
                    for s in shapes
                ]
                self.assertTrue(specs[0].kernel_name().endswith("_wt"))
                irs = {_lowered(s) for s in specs}
                aligned = DirectNchwWgradSpec(
                    problem=_problem(1, 64, 64, 32, 32, stride=stride), **kw
                )
                with self.subTest(stride=stride, knobs=kw):
                    self.assertEqual(len(irs), 1)
                    self.assertNotIn(_lowered(aligned), irs)


class TestDirectNchwWgradCTailHost(unittest.TestCase):
    """``c_tail``: the binaries for K % tile_m or C % tile_c != 0, and only those."""

    _TAPS3 = dict(
        tile_m=32, tile_c=32, waves_m=1, waves_c=1, waves_t=3, tile_h=8, tile_w=16
    )

    def test_validation_routes_by_channels(self):
        def ok(p, **kw):
            return is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p, **kw))

        for C, K in ((24, 24), (24, 96), (48, 192), (16, 512), (80, 192)):
            p = _problem(1, C, K, 16, 16)
            self.assertTrue(ok(p, c_tail=True, **self._TAPS3)[0], (C, K))
            self.assertFalse(ok(p, **self._TAPS3)[0], (C, K))
        aligned = _problem(1, 64, 64, 16, 16)
        self.assertIn("c_tail", ok(aligned, c_tail=True, **self._TAPS3)[1])
        self.assertFalse(ok(_problem(1, 24, 4, 16, 16), c_tail=True)[0])  # P2c
        self.assertIn(
            "lds epilogue",
            ok(_problem(1, 24, 64, 16, 16), c_tail=True, epilogue="direct", y_groups=3)[
                1
            ],
        )
        both = _problem(1, 48, 192, 14, 14, stride=2)
        self.assertTrue(ok(both, c_tail=True, w_tail=True, **self._TAPS3)[0])

    def test_grid_rounds_up(self):
        spec = DirectNchwWgradSpec(
            problem=_problem(1, 24, 40, 16, 16), c_tail=True, **self._TAPS3
        )
        self.assertEqual(spec.grid(2), (1, 2, 2))
        self.assertEqual(spec.launch_grid(2), (4, 1, 1))

    def test_ir_identical_across_tail_shapes(self):
        knob_rows = (
            {},
            dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2),
            dict(prefetch=False),
            dict(atomic=False),
            self._TAPS3,
        )
        shapes = ((2, 24, 24, 16, 16), (1, 48, 192, 32, 64), (3, 80, 72, 16, 32))
        for stride in (1, 2):
            for kw in knob_rows:
                specs = [
                    DirectNchwWgradSpec(
                        problem=_problem(*s, stride=stride), c_tail=True, **kw
                    )
                    for s in shapes
                ]
                self.assertTrue(specs[0].kernel_name().endswith("_ct"))
                irs = {_lowered(s) for s in specs}
                aligned = DirectNchwWgradSpec(
                    problem=_problem(1, 64, 64, 32, 32, stride=stride), **kw
                )
                with self.subTest(stride=stride, knobs=kw):
                    self.assertEqual(len(irs), 1)
                    self.assertNotIn(_lowered(aligned), irs)


_CM_K = dict(tile_m=16, waves_m=1, c_mask=True)
_CM_C = dict(tile_c=16, waves_c=1, epilogue="direct", c_mask=True)
_CM_C3 = dict(_CM_C, tile_m=32, waves_m=1, waves_t=3, tile_h=8, tile_w=16)


class TestDirectNchwWgradCMaskHost(unittest.TestCase):
    """``c_mask``: the binaries for C or K % 8 != 0 (small-channel stems and
    heads), and only those."""

    def test_validation_routes_by_channels(self):
        def ok(p, **kw):
            return is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p, **kw))

        # Small K, even C: the lds epilogue; small (odd) C: the direct one.
        for C, K, kw in (
            (128, 3, _CM_K),
            (320, 4, _CM_K),
            (64, 1, _CM_K),
            (3, 64, _CM_C),
            (4, 320, _CM_C),
            (3, 24, _CM_C3),
            (3, 16, _CM_C3),
            (5, 6, _CM_C3),
        ):
            p = _problem(1, C, K, 16, 16)
            self.assertTrue(ok(p, **kw)[0], (C, K, ok(p, **kw)[1]))
            plain = {k: v for k, v in kw.items() if k != "c_mask"}
            self.assertFalse(ok(p, **plain)[0], (C, K))
            self.assertFalse(ok(p, **dict(plain, c_tail=True))[0], (C, K))
        for C, K in ((64, 64), (24, 24), (48, 192)):
            why = ok(_problem(1, C, K, 16, 16), **_CM_C3)[1]
            self.assertIn("c_mask", why)
        small = _problem(1, 3, 64, 16, 16)
        # C * KH * KW odd: no lds epilogue; plain stores; c_tail exclusive.
        self.assertIn("lds epilogue", ok(small, tile_c=16, waves_c=1, c_mask=True)[1])
        self.assertFalse(ok(small, **dict(_CM_C, atomic=False))[0])
        self.assertFalse(ok(small, **dict(_CM_C, c_tail=True))[0])
        # K * C * KH * KW odd: the last packed atomic would pass the end of dW.
        self.assertIn("even", ok(_problem(1, 3, 3, 16, 16), **_CM_C3)[1])
        # The 7x7 stride-2 stem (waves_t 7 or y_groups 7) and a W / Wo tail.
        stem = _problem(1, 3, 64, 32, 32, stride=2, k=7)
        for kw in (
            dict(_CM_C, tile_m=32, waves_m=1, waves_t=7),
            dict(_CM_C, y_groups=7),
        ):
            self.assertTrue(ok(stem, **kw)[0], ok(stem, **kw)[1])
        tail = _problem(1, 3, 64, 30, 30, stride=2, k=7)
        self.assertTrue(
            ok(tail, **dict(_CM_C, tile_m=32, waves_m=1, waves_t=7, w_tail=True))[0]
        )

    def test_grid_rounds_up(self):
        spec = DirectNchwWgradSpec(problem=_problem(1, 3, 40, 16, 16), **_CM_C3)
        self.assertEqual(spec.grid(2), (1, 2, 2))
        spec = DirectNchwWgradSpec(problem=_problem(1, 128, 3, 16, 16), **_CM_K)
        self.assertEqual(spec.grid(1), (2, 1, 1))

    def test_ir_identical_across_small_channel_shapes(self):
        cases = (
            (_CM_K, ((2, 128, 3, 16, 16), (1, 64, 1, 32, 64), (3, 320, 4, 16, 32))),
            (_CM_C, ((2, 3, 64, 16, 16), (1, 5, 24, 32, 64), (3, 4, 320, 16, 32))),
            (_CM_C3, ((2, 3, 24, 16, 16), (1, 3, 16, 32, 64), (3, 6, 5, 16, 32))),
        )
        for stride in (1, 2):
            for kw, shapes in cases:
                specs = [
                    DirectNchwWgradSpec(problem=_problem(*s, stride=stride), **kw)
                    for s in shapes
                ]
                self.assertTrue(specs[0].kernel_name().endswith("_cm"))
                irs = {_lowered(s) for s in specs}
                with self.subTest(stride=stride, knobs=kw):
                    self.assertEqual(len(irs), 1)


def _gproblem(N, G, cpg, kpg, H, W, stride=1, dtype="fp16"):
    return replace(_problem(N, cpg, kpg, H, W, stride=stride, dtype=dtype), groups=G)


# The grouped (P3) knobs of the AOT grid: 16 x 16 channel tiles, taps over 3
# waves.
_GR = dict(
    tile_m=16,
    tile_c=16,
    waves_m=1,
    waves_c=1,
    waves_t=3,
    tile_h=8,
    tile_w=16,
    grouped=True,
)


class TestDirectNchwWgradGroupedHost(unittest.TestCase):
    """``grouped``: the binaries for groups > 1 (not depthwise), and only
    those; their kernargs end in ``groups`` (C / K stay the totals)."""

    def test_validation_routes_by_groups(self):
        def ok(p, **kw):
            return is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p, **kw))

        g = _gproblem(1, 4, 32, 32, 16, 16)
        self.assertTrue(ok(g, **_GR)[0], ok(g, **_GR)[1])
        self.assertIn("groups==1", ok(g, **dict(_GR, grouped=False))[1])
        self.assertIn("groups > 1", ok(_problem(1, 32, 32, 16, 16), **_GR)[1])
        self.assertIn("depthwise", ok(_gproblem(1, 32, 1, 1, 16, 16), **_GR)[1])
        # Per-group channel tiles: 8 / 56 need c_tail, 4 c_mask, 16 / 32 none.
        for c in (8, 56):
            p = _gproblem(1, 4, c, c, 16, 16)
            self.assertFalse(ok(p, **_GR)[0], c)
            self.assertTrue(ok(p, **dict(_GR, c_tail=True))[0], c)
        for c in (16, 32):
            p = _gproblem(1, 4, c, c, 16, 16)
            self.assertTrue(ok(p, **_GR)[0], c)
            self.assertFalse(ok(p, **dict(_GR, c_tail=True))[0], c)
        p = _gproblem(1, 8, 4, 4, 16, 16)
        self.assertTrue(
            ok(p, **dict(_GR, c_mask=True))[0], ok(p, **dict(_GR, c_mask=True))[1]
        )
        p = _gproblem(1, 4, 32, 32, 14, 14)
        self.assertTrue(ok(p, **dict(_GR, w_tail=True))[0])

    def test_grid_signature_and_launch_values(self):
        p = _gproblem(2, 4, 32, 48, 16, 16)
        spec = DirectNchwWgradSpec(problem=p, **_GR)
        self.assertTrue(spec.kernel_name().endswith("_gr"))
        # 2 C tiles x (3 K tiles x 4 groups) x split.
        self.assertEqual(spec.grid(3), (2, 12, 3))
        sig = direct_nchw_wgrad_signature(spec)
        vals = _launch_values(spec, 6)
        self.assertEqual(list(vals), [a["name"] for a in sig])
        self.assertEqual(sig[-1]["name"], "groups")
        self.assertEqual([vals[n] for n in ("C", "K", "groups")], [128, 192, 4])
        # The ungrouped binaries' kernargs are unchanged (no groups).
        dense = DirectNchwWgradSpec(problem=_problem(2, 32, 48, 16, 16))
        self.assertNotIn(
            "groups", [a["name"] for a in direct_nchw_wgrad_signature(dense)]
        )

    def test_ir_identical_across_grouped_shapes(self):
        cases = (
            (
                _GR,
                (
                    (2, 2, 32, 32, 16, 16),
                    (1, 4, 64, 16, 32, 64),
                    (3, 8, 16, 32, 17, 32),
                ),
            ),
            (dict(_GR, c_tail=True), ((2, 2, 56, 56, 16, 16), (1, 4, 8, 8, 32, 64))),
        )
        for stride in (1, 2):
            for kw, shapes in cases:
                irs = {
                    _lowered(
                        DirectNchwWgradSpec(problem=_gproblem(*s, stride=stride), **kw)
                    )
                    for s in shapes
                }
                with self.subTest(stride=stride, knobs=kw):
                    self.assertEqual(len(irs), 1)
            dense = dict(_GR, grouped=False)
            dense_ir = _lowered(
                DirectNchwWgradSpec(
                    problem=_problem(2, 64, 64, 16, 16, stride=stride), **dense
                )
            )
            self.assertNotIn(
                dense_ir,
                {
                    _lowered(
                        DirectNchwWgradSpec(
                            problem=_gproblem(2, 2, 32, 32, 16, 16, stride=stride),
                            **_GR,
                        )
                    )
                },
            )


class TestDirectNchwWgradHost(unittest.TestCase):
    """Validator refusals; the full matrix over the three native-NCHW
    families is test_conv_direct_nchw_validation.py (CPU lane)."""

    def test_validation(self):
        p = _problem(2, 64, 64, 32, 32)
        ok, _ = is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p))
        self.assertTrue(ok)
        for change, needle in (
            (dict(groups=2), "groups"),
            (dict(dtype="fp32"), "dtype"),
            (dict(dil_h=2, dil_w=2, stride=2), "dilated filter takes stride 1"),
            (dict(stride=3), "stride"),
            (dict(W=12), "W 12"),
        ):
            with self.subTest(change=change):
                bad = replace(p, **change)
                ok, why = is_valid_direct_nchw_wgrad_spec(
                    DirectNchwWgradSpec(problem=bad)
                )
                self.assertFalse(ok)
                self.assertIn(needle, why)
        for knob in ("tile_m", "tile_c", "tile_h", "tile_w", "waves_m", "waves_c"):
            for value in (0, -1):
                with self.subTest(knob=knob, value=value):
                    spec = DirectNchwWgradSpec(problem=p, **{knob: value})
                    ok, why = is_valid_direct_nchw_wgrad_spec(spec)
                    self.assertFalse(ok)
                    self.assertEqual(
                        why, f"{knob} must be a positive integer (got {value})"
                    )
        # The default tiles hold all 25 taps of a 5x5 filter (400 accumulator
        # registers); spreading the filter rows over workgroups fits.
        p5 = _problem(2, 64, 64, 32, 32, k=5)
        ok, why = is_valid_direct_nchw_wgrad_spec(DirectNchwWgradSpec(problem=p5))
        self.assertFalse(ok)
        self.assertIn("accumulator", why)
        ok, _ = is_valid_direct_nchw_wgrad_spec(
            DirectNchwWgradSpec(problem=p5, y_groups=5, epilogue="direct")
        )
        self.assertTrue(ok)


#: A ``pp`` spec both archs build at every depth (run-time row blocking; a
#: 32x32 tile on 1x2 waves keeps the depth-5 ring in gfx942's 64 KiB).
_PP = dict(pp=True, tile_h=0, tile_m=32, tile_c=32, waves_m=1, waves_c=2)


@unittest.skipIf(bool(_GPU_SKIP), _GPU_SKIP or "gpu ok")
class TestDirectNchwWgrad(unittest.TestCase):
    def _check(self, spec, split=1, poison=False):
        with self.subTest(spec=spec.kernel_name(), split=split):
            why = _lds_only_on_gfx950(spec)
            if why:
                self.skipTest(why)
            ok, rel = run_direct_nchw_wgrad(GPU_ARCH, spec, split, poison=poison)
            self.assertTrue(ok, f"{spec.kernel_name()} split{split}: rel_err={rel:.3e}")

    def test_any_xcd_count_computes_dw(self):
        """The ``num_xcds`` kernarg only permutes the blocks: a count other
        than the device's (one XCD, the 228-CU gfx942 part's six, a count
        above the grid) still visits every tile once, atomic splits
        included."""
        p = _problem(2, 64, 64, 32, 32)
        spec = DirectNchwWgradSpec(
            problem=p, tile_m=32, tile_c=32, waves_m=1, waves_c=1
        )
        for xcds in (1, 6, 64):
            for split in (1, 3):
                with self.subTest(num_xcds=xcds, split=split):
                    ok, rel = run_direct_nchw_wgrad(
                        GPU_ARCH, spec, split, num_xcds=xcds
                    )
                    self.assertTrue(ok, f"num_xcds={xcds} split{split}: {rel:.3e}")

    def test_pp_any_xcd_count_computes_dw(self):
        """The ``pp`` kernel's remap is the same ``xcd_remap``: one XCD and six
        still visit every (channel tile, split) block once."""
        spec = DirectNchwWgradSpec(problem=_problem(2, 64, 64, 32, 32), **_PP)
        for xcds in (1, 6):
            for split in (1, 3):
                with self.subTest(num_xcds=xcds, split=split):
                    ok, rel = run_direct_nchw_wgrad(
                        GPU_ARCH, spec, split, num_xcds=xcds
                    )
                    self.assertTrue(ok, f"num_xcds={xcds} split{split}: {rel:.3e}")

    def test_fp16_pp(self):
        """The row-pipelined ``pp`` kernel (3x3 s1 p1) on device: rows in flight
        2 and 5, the ping-pong on and off, the 64-column strip, a W that leaves
        a partial strip and C / K that leave partial channel tiles (masked in
        the kernel), and the fp32 two-stage accumulator."""
        shapes = (
            (2, 64, 64, 32, 32),
            # W 40: a partial 32-column strip; C 48, K 40: partial channel tiles.
            (2, 48, 40, 13, 40),
            # W 72 over 64-column strips; C 24 below one channel tile.
            (1, 24, 96, 9, 72),
        )
        for shape in shapes:
            p = _problem(*shape)
            for depth in (2, 5):
                for pong in (True, False):
                    spec = DirectNchwWgradSpec(
                        problem=p, pp_depth=depth, pp_pong=pong, **_PP
                    )
                    self._check(spec, split=3)
            for kw in (dict(tile_w=64), dict(two_stage=True)):
                self._check(DirectNchwWgradSpec(problem=p, **{**_PP, **kw}), split=2)
        # The default 64x64 tile: gfx950 only at depth 5 (LDS).
        p = _problem(2, 64, 64, 16, 64)
        self._check(DirectNchwWgradSpec(problem=p, pp=True, tile_h=0, pp_depth=5), 1)

    def test_fp16_3x3_shapes(self):
        """Default knobs over stride, batch, channel counts and image size."""
        for stride in (1, 2):
            for N in (1, 2):
                for C, K in ((32, 64), (64, 64)):
                    for HW in (16, 32):
                        p = _problem(N, C, K, HW, HW, stride=stride)
                        spec = DirectNchwWgradSpec(
                            problem=p, tile_m=64, tile_c=32, waves_m=2, waves_c=1
                        )
                        self._check(spec, split=1)

    def test_one_binary_serves_every_shape(self):
        """One binary, built on the first shape, launched on all of them."""
        from rocke import compile_kernel

        for stride in (1, 2):
            specs = [
                DirectNchwWgradSpec(problem=_problem(*s, stride=stride))
                for s in _SHAPES
            ]
            if _lds_only_on_gfx950(specs[0]):
                # gfx942: the stride-2 window of the default tile outgrows LDS.
                specs = [replace(s, tile_w=16) for s in specs]
            art = compile_kernel(
                build_direct_conv_nchw_wgrad(specs[0], arch=GPU_ARCH), arch=GPU_ARCH
            )
            for spec in specs:
                p = spec.problem
                with self.subTest(stride=stride, shape=p.short()):
                    ok, rel = run_direct_nchw_wgrad(GPU_ARCH, spec, 2, art=art)
                    self.assertTrue(ok, f"{p.short()}: rel_err={rel:.3e}")

    def test_fp16_knobs(self):
        """Tiles, wave splits, stage group, LDS pad, MFMA order, prefetch and split degree."""
        for stride in (1, 2):
            p = _problem(2, 64, 64, 32, 32, stride=stride)
            variants = [
                dict(),
                dict(tile_h=2, tile_w=16, stage_group=8, lds_pad=0),
                dict(tile_h=1, tile_w=32, tile_m=32, tile_c=32, waves_m=1, waves_c=1),
                dict(tile_h=4, tile_w=8, waves_t=3, waves_c=1),
                dict(tile_h=8, tile_w=16, waves_t=9, waves_m=1, waves_c=1, tile_m=32),
                dict(
                    tile_m=32,
                    tile_c=32,
                    waves_m=1,
                    waves_c=2,
                    y_groups=3,
                    epilogue="direct",
                ),
                dict(
                    tile_h=2,
                    tile_w=64,
                    y_groups=3,
                    waves_t=3,
                    waves_c=1,
                    lds_pad=4,
                    epilogue="direct",
                ),
                dict(mfma_order="ks", waves_per_eu=2),
                dict(prefetch=False),
                dict(epilogue="direct"),
                dict(kmap="2row", lds_pad=16, lds_wpad=2),
                dict(lds_buffers=2, tile_h=2),
                dict(
                    lds_buffers=2,
                    kmap="2row",
                    tile_h=2,
                    lds_pad=8,
                    waves_t=3,
                    waves_c=1,
                ),
                dict(
                    kmap="2row",
                    tile_h=2,
                    tile_w=16,
                    lds_pad=8,
                    lds_wpad=3,
                    prefetch=False,
                ),
                dict(
                    kmap="2row", tile_h=4, tile_w=64, tile_c=32, waves_c=1, lds_wpad=5
                ),
                dict(xcd_remap=False, tile_m=32, waves_m=1, waves_t=3, waves_c=1),
                dict(
                    prefetch=False,
                    waves_per_eu=2,
                    tile_h=2,
                    tile_w=32,
                    waves_t=3,
                    waves_c=1,
                ),
            ]
            for kw in variants:
                spec = DirectNchwWgradSpec(problem=p, **kw)
                for sk in (1, 3, 8):
                    self._check(spec, split=sk)

    def test_fp16_store_epilogue(self):
        """Plain-store epilogue (split 1): dW is poisoned, every element written once."""
        for stride in (1, 2):
            for N, HW in ((1, 16), (2, 32)):
                p = _problem(N, 64, 32, HW, HW, stride=stride)
                for kw in (
                    dict(atomic=False),
                    dict(
                        atomic=False,
                        tile_m=32,
                        waves_m=1,
                        tile_c=32,
                        waves_c=2,
                        tile_h=2,
                    ),
                    dict(atomic=False, kmap="2row", tile_h=2, waves_t=3, waves_c=1),
                ):
                    spec = DirectNchwWgradSpec(
                        problem=p, **{"tile_m": 32, "waves_m": 1, **kw}
                    )
                    self._check(spec, split=1, poison=True)

    def test_fp16_tails_and_nonsquare(self):
        """Partial spatial tiles in h and w, H != W, split past the tile count."""
        for stride in (1, 2):
            # Ho = 12 / 6 rows over 8-row tiles, Wo = 24 / 16 over 32-wide tiles.
            p = _problem(1, 32, 64, 12 * stride, 24 * stride, stride=stride)
            spec = DirectNchwWgradSpec(
                problem=p,
                tile_m=64,
                tile_c=32,
                tile_h=8,
                tile_w=32,
                waves_m=2,
                waves_c=1,
            )
            for sk in (1, 2, 64):
                self._check(spec, split=sk)
        # Odd input height at stride 2: Ho = 17 over 4-row tiles.
        p = DirectConvProblem(
            N=2, H=33, W=48, groups=1, cpg=32, kpg=32, KH=3, KW=3, PAD=1, stride=2
        )
        spec = DirectNchwWgradSpec(
            problem=p, tile_m=32, tile_c=32, tile_h=4, tile_w=16, waves_m=1, waves_c=2
        )
        self._check(spec, split=5)

    def test_fp16_unaligned_wo(self):
        """``W = 48`` at stride 2 (Wo 24): the right edge of a 32-wide tile."""
        for stride in (1, 2):
            p = _problem(2, 32, 32, 20, 24 * stride, stride=stride)
            spec = DirectNchwWgradSpec(
                problem=p,
                tile_m=32,
                tile_c=32,
                tile_h=2,
                tile_w=32,
                waves_m=1,
                waves_c=2,
            )
            self._check(spec, split=4)

    def test_fp16_w_tail(self):
        """W / Wo % 8 != 0 (``w_tail``): runs that cross the row end."""
        for stride in (1, 2):
            for H, W in ((14, 14), (9, 65), (12, 30), (7, 7)):
                p = _problem(2, 32, 32, H, W, stride=stride)
                for kw in (
                    dict(tile_m=32, tile_c=32, waves_m=1, waves_c=2),
                    dict(tile_m=32, tile_c=32, waves_m=1, waves_c=2, lds_buffers=2),
                    dict(tile_m=32, tile_c=32, waves_m=1, waves_c=2, prefetch=False),
                ):
                    self._check(DirectNchwWgradSpec(problem=p, w_tail=True, **kw), 3)

    def test_fp16_c_tail(self):
        """K % tile_m or C % tile_c != 0 (``c_tail``): edge tiles of k / c."""
        taps3 = TestDirectNchwWgradCTailHost._TAPS3
        for stride in (1, 2):
            for C, K in ((24, 24), (24, 96), (48, 40), (16, 32), (80, 24)):
                p = _problem(2, C, K, 16, 16, stride=stride)
                for kw in (
                    taps3,
                    dict(tile_m=32, tile_c=32, waves_m=1, waves_c=2, lds_buffers=2),
                    dict(tile_m=32, tile_c=32, waves_m=1, waves_c=2, atomic=False),
                    dict(kmap="2row", tile_h=2, tile_w=16, lds_pad=8, lds_wpad=2),
                ):
                    split = 1 if kw.get("atomic") is False else 3
                    self._check(
                        DirectNchwWgradSpec(problem=p, c_tail=True, **kw), split
                    )
        # W tail as well.
        p = _problem(2, 48, 64, 14, 14, stride=2)
        self._check(
            DirectNchwWgradSpec(problem=p, c_tail=True, w_tail=True, **taps3), 3
        )

    def test_fp16_c_mask(self):
        """C or K % 8 != 0 (``c_mask``): small K (lds epilogue), small / odd C
        (direct epilogue, per-k pairing), both, the 7x7 stride-2 stem, a W
        tail, bf16."""
        cases = []
        for stride in (1, 2):
            for C, K, kw in (
                (128, 3, _CM_K),
                (64, 4, _CM_K),
                (40, 1, _CM_K),
                (3, 64, _CM_C),
                (4, 48, _CM_C),
                (3, 24, _CM_C3),
                (5, 6, _CM_C3),
                (1, 16, _CM_C3),
            ):
                cases.append((_problem(2, C, K, 16, 16, stride=stride), kw))
        for kw in (
            dict(_CM_C, tile_m=32, waves_m=1, waves_t=7),
            dict(_CM_C, waves_m=1, waves_t=7),
            dict(_CM_C, y_groups=7),
        ):
            cases.append((_problem(2, 3, 64, 32, 32, stride=2, k=7), kw))
        cases.append(
            (
                _problem(1, 3, 64, 30, 30, stride=2, k=7),
                dict(_CM_C, tile_m=32, waves_m=1, waves_t=7, w_tail=True),
            )
        )
        cases.append((_problem(1, 3, 32, 15, 15, stride=2), dict(_CM_C3, w_tail=True)))
        cases.append((_problem(2, 3, 64, 16, 16, dtype="bf16"), _CM_C))
        for p, kw in cases:
            self._check(DirectNchwWgradSpec(problem=p, **kw), 3)

    def test_fp16_grouped(self):
        """groups > 1 (``grouped``): per-group C / K 16 / 32 / 64, 8 / 56
        (c_tail), 4 (c_mask), K != C, stride 2, W / Wo tails, the 32-wide
        tiles, splits, bf16."""
        cases = []
        for stride in (1, 2):
            for G, c, kw in (
                (4, 16, {}),
                (2, 32, {}),
                (2, 64, dict(tile_m=32, tile_c=32)),
                (4, 8, dict(c_tail=True)),
                (3, 56, dict(c_tail=True)),
            ):
                cases.append((_gproblem(2, G, c, c, 16, 16, stride=stride), kw))
        cases.append((_gproblem(2, 4, 32, 48, 16, 16), {}))
        cases.append((_gproblem(2, 8, 4, 4, 16, 16), dict(c_mask=True)))
        cases.append((_gproblem(1, 4, 32, 32, 14, 14), dict(w_tail=True)))
        cases.append(
            (_gproblem(1, 4, 56, 56, 28, 28, stride=2), dict(c_tail=True, w_tail=True))
        )
        cases.append((_gproblem(2, 4, 32, 32, 16, 16, dtype="bf16"), {}))
        for p, kw in cases:
            for split in (1, 3):
                self._check(DirectNchwWgradSpec(problem=p, **dict(_GR, **kw)), split)

    def test_fp16_5x5(self):
        for stride in (1, 2):
            p = _problem(1, 32, 32, 32, 32, stride=stride, k=5)
            for kw in (
                dict(tile_m=32, tile_c=32, waves_m=1, waves_c=1, waves_t=5),
                dict(tile_m=16, tile_c=16, waves_m=1, waves_c=1, tile_h=2, tile_w=16),
                dict(
                    tile_m=32,
                    tile_c=16,
                    waves_m=2,
                    waves_c=1,
                    y_groups=5,
                    epilogue="direct",
                ),
            ):
                spec = DirectNchwWgradSpec(problem=p, **kw)
                self._check(spec, split=4)

    def test_bf16(self):
        for stride in (1, 2):
            p = _problem(2, 64, 64, 32, 32, stride=stride, dtype="bf16")
            spec = DirectNchwWgradSpec(problem=p)
            self._check(spec, split=4)
            self._check(
                replace(
                    spec, tile_m=32, tile_c=32, waves_m=1, y_groups=3, epilogue="direct"
                ),
                split=1,
            )

    def test_mutation_edge_masking_is_exercised(self):
        """With the X window's image-edge masking removed the edge cases fail."""
        cases = []
        for stride in (1, 2):
            p = _problem(2, 32, 32, 16, 32, stride=stride)
            cases.append(
                DirectNchwWgradSpec(
                    problem=p,
                    tile_m=32,
                    tile_c=32,
                    tile_h=2,
                    tile_w=16,
                    waves_m=1,
                    waves_c=2,
                )
            )
        saved = wgrad_mod._MUTATIONS
        try:
            for mut in ("halo_unmasked", "rows_unmasked"):
                wgrad_mod._MUTATIONS = frozenset({mut})
                fails = 0
                for spec in cases:
                    ok, _rel = run_direct_nchw_wgrad(
                        GPU_ARCH,
                        replace(spec, name=f"wgrad_direct_nchw_mut_{mut}"),
                        split=2,
                    )
                    fails += not ok
                with self.subTest(mutation=mut):
                    self.assertGreater(fails, 0, f"mutation {mut} went undetected")
        finally:
            wgrad_mod._MUTATIONS = saved
        for spec in cases:  # and the unmutated build still passes
            self._check(spec, split=2)


if __name__ == "__main__":
    unittest.main()
