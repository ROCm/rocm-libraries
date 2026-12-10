# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU correctness for the native-NCHW backward-data (dgrad) direct convolution
family.

:mod:`kernels.common.conv_direct_nchw_dgrad` is AOT-buildable and C++-mirrored
(see its module docstring) but not yet wired into runtime dispatch. This test
checks that it compiles, launches and matches
``torch.nn.grad.conv2d_input`` computed directly in NCHW (dY NKHW,
W KCYX, dX NCHW -- no host transpose of the activations; the weights are
repacked once on the host, as a plan-time step would).

Tolerance: max |dX - ref| / max(|ref|, 1) below 5e-3 (fp16) / 1.5e-2 (bf16),
the forward NCHW family's bound and stricter than the 2e-2
relative-to-peak bound ``test_conv_dgrad_correctness.py`` applies to dgrad.

Run as a script if pytest reports "No HIP GPUs are available"::

    python library/tests/test_conv_direct_nchw_dgrad.py
"""

from __future__ import annotations

import ctypes
import importlib.util
import unittest
from dataclasses import replace

from rocke.runtime.hip_module import get_device_arch

_HAS_TORCH = importlib.util.find_spec("torch") is not None
if _HAS_TORCH:
    import torch

    torch.cuda.is_available()

from kernels.common.conv_direct_grouped import DirectConvProblem  # noqa: E402
from kernels.common.conv_direct_nchw_dgrad import (  # noqa: E402
    DirectNchwDgradSpec,
    build_direct_conv_nchw_dgrad,
    is_valid_direct_nchw_dgrad_spec,
    phase_taps,
    repack_weights_cyxk,
)

_ARCHES = ("gfx950", "gfx942")
TOL = {"fp16": 5e-3, "bf16": 1.5e-2}

GPU_ARCH = get_device_arch(0)


def _gpu_skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if not _HAS_TORCH:
        return "torch not importable"
    if GPU_ARCH not in _ARCHES:
        return f"unsupported arch {GPU_ARCH!r}"
    return ""


_GPU_SKIP = _gpu_skip_reason()


def _u8(t):
    return (ctypes.c_uint8 * t.nbytes).from_address(t.data_ptr())


def dgrad_reference(dY, W, p: DirectConvProblem):
    """fp32 CPU ``conv2d_input`` in native NCHW."""
    with torch.no_grad():
        return torch.nn.grad.conv2d_input(
            (p.N, p.total_c, p.H, p.W),
            W.float(),
            dY.float(),
            stride=p.stride,
            padding=(p.PAD, p.PAD_W),
            groups=p.groups,
        )


def run_dgrad_nchw_spec(arch: str, spec: DirectNchwDgradSpec, artifact=None):
    """Compile, launch and check one spec; returns ``(ok, rel_err)``."""
    from rocke import compile_kernel
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    p = spec.problem
    ok, why = is_valid_direct_nchw_dgrad_spec(spec, arch=arch)
    if not ok:
        raise AssertionError(f"invalid spec {spec.kernel_name()}: {why}")
    if artifact is None:
        artifact = compile_kernel(
            build_direct_conv_nchw_dgrad(spec, arch=arch), arch=arch
        )

    td = torch.bfloat16 if p.dtype == "bf16" else torch.float16
    torch.manual_seed(0)
    dY = torch.empty(p.N, p.total_k, p.Ho, p.Wo, dtype=td).uniform_(-1.0, 1.0)
    W = torch.empty(p.total_k, p.cpg, p.KH, p.KW, dtype=td).uniform_(-1.0, 1.0)
    dX = torch.empty(p.N, p.total_c, p.H, p.W, dtype=td)
    ref = dgrad_reference(dY, W, p)
    W_dev = repack_weights_cyxk(W, spec.weight_k_align, groups=p.groups)

    rt = Runtime()
    bufs = [rt.alloc(t.nbytes) for t in (dY, W_dev, dX)]
    try:
        rt.memcpy_h2d(bufs[0], _u8(dY), dY.nbytes)
        rt.memcpy_h2d(bufs[1], _u8(W_dev), W_dev.nbytes)
        dX.fill_(float("nan"))  # an unwritten element cannot pass as 0
        rt.memcpy_h2d(bufs[2], _u8(dX), dX.nbytes)
        launcher = KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=conv_direct_args_signature(p.dtype),
        )
        launcher(
            ConvArgs.from_problem(p).to_launch_values(
                int(bufs[0]),
                int(bufs[1]),
                int(bufs[2]),
                dY.nbytes,
                W_dev.nbytes,
                dX.nbytes,
            ),
            config=LaunchConfig(
                grid=spec.grid(), block=(spec.threads_per_block, 1, 1), fence=True
            ),
        )
        out = torch.empty_like(dX)
        rt.memcpy_d2h(_u8(out), bufs[2], dX.nbytes)
    finally:
        for buf in bufs:
            rt.free(buf)
        synchronize_and_release(0)
    if not torch.isfinite(out.float()).all():
        return False, float("inf")
    rel = float((out.float() - ref).abs().max() / ref.abs().max().clamp(min=1.0))
    return rel < TOL[p.dtype], rel


def _problem(N, H, W, C, K, F=3, P=1, stride=1, dtype="fp16"):
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=1,
        cpg=C,
        kpg=K,
        KH=F,
        KW=F,
        PAD=P,
        stride=stride,
        dtype=dtype,
    )


def _spec(p, **kw):
    base = dict(tile_i=8, tile_j=32, tile_c=64, ck=32, waves_m=2, waves_n=2)
    if p.stride == 2:
        base.update(tile_i=4, waves_n=2, tile_c=64)
    base.update(kw)
    return DirectNchwDgradSpec(problem=p, **base)


class TestDgradNchwProtoHost(unittest.TestCase):
    def test_phase_taps(self):
        # 3x3 pad 1: stride 1 is one phase with offsets +1/0/-1; stride 2 is
        # tap 1 on even rows and taps 0 (+1) / 2 (0) on odd rows.
        self.assertEqual(phase_taps(3, 1, 1), [[(0, 1), (1, 0), (2, -1)]])
        self.assertEqual(phase_taps(3, 1, 2), [[(1, 0)], [(0, 1), (2, 0)]])
        self.assertEqual(sum(len(t) for t in phase_taps(5, 2, 2)), 5)

    def test_validation(self):
        ok, _ = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 16, 64, 64)), "gfx950"
        )
        self.assertTrue(ok)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 12, 64, 64)), "gfx950"
        )
        self.assertFalse(ok)
        self.assertIn("Wo", why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 16, 64, 64, dtype="fp32")), "gfx950"
        )
        self.assertFalse(ok)

    def test_build_and_lower(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        for stride in (1, 2):
            spec = _spec(_problem(1, 32, 32, 64, 64, stride=stride))
            ll = lower_kernel_to_llvm(
                build_direct_conv_nchw_dgrad(spec, "gfx950"), arch="gfx950"
            )
            self.assertIn("llvm.amdgcn.mfma", ll)


class TestDgradNchwWTailHost(unittest.TestCase):
    """``w_tail``: the binaries for Wo % 8 != 0, and only those."""

    def test_validation_routes_by_width(self):
        tail, aligned = _problem(1, 16, 14, 64, 64), _problem(1, 16, 16, 64, 64)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(tail, w_tail=True), "gfx950")
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(aligned, w_tail=True), "gfx950")
        self.assertFalse(ok)
        self.assertIn("w_tail", why)
        self.assertFalse(is_valid_direct_nchw_dgrad_spec(_spec(tail), "gfx950")[0])

    def test_name_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_dgrad(spec, "gfx950"), arch="gfx950"
            )

        for stride in (1, 2):
            specs = [
                _spec(_problem(2, 16, w, 64, 64, stride=stride), w_tail=True)
                for w in (7, 30, 65)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_wt"))
            irs = {ir(s) for s in specs}
            self.assertEqual(len(irs), 1, stride)
            aligned = _spec(_problem(2, 16, 64, 64, 64, stride=stride))
            self.assertNotIn(ir(aligned), irs)


class TestDgradNchwCTailHost(unittest.TestCase):
    """``c_tail``: the binaries for K % ck != 0, and only those."""

    def test_validation_routes_by_channels(self):
        tail, aligned = _problem(1, 16, 16, 64, 24), _problem(1, 16, 16, 64, 64)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(tail, c_tail=True), "gfx950")
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(aligned, c_tail=True), "gfx950")
        self.assertFalse(ok)
        self.assertIn("c_tail", why)
        self.assertFalse(is_valid_direct_nchw_dgrad_spec(_spec(tail), "gfx950")[0])
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 16, 64, 4), c_tail=True), "gfx950"
        )
        self.assertFalse(ok)  # K % 8 != 0: P2c
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 14, 64, 24), c_tail=True, w_tail=True), "gfx950"
        )
        self.assertTrue(ok, why)

    def test_name_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_dgrad(spec, "gfx950"), arch="gfx950"
            )

        for stride, g in ((1, 8), (1, 1), (2, 4)):
            specs = [
                _spec(
                    _problem(2, 16, 32, 64, k, stride=stride),
                    c_tail=True,
                    stage_group=g,
                )
                for k in (16, 24, 200)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_ct"))
            irs = {ir(s) for s in specs}
            self.assertEqual(len(irs), 1, (stride, g))
            aligned = _spec(_problem(2, 16, 32, 64, 64, stride=stride), stage_group=g)
            self.assertNotIn(ir(aligned), irs)


_CM = dict(atom="32x32x8", ck=8, lds_pad=8, c_mask=True)
_C16 = dict(atom="16x16x32", tile_c=16, waves_m=1, waves_n=4, lds_pad=8)


class TestDgradNchwCMaskHost(unittest.TestCase):
    """``c_mask``: the binaries for K % 8 != 0 (small-K heads), and only those;
    a small C (the output) needs no flag."""

    def test_validation_routes_by_channels(self):
        for K in (1, 3, 4, 12):
            p = _problem(1, 16, 16, 64, K)
            ok, why = is_valid_direct_nchw_dgrad_spec(_spec(p, **_CM), "gfx950")
            self.assertTrue(ok, (K, why))
            self.assertFalse(is_valid_direct_nchw_dgrad_spec(_spec(p), "gfx950")[0])
        for K in (8, 24, 64):
            ok, why = is_valid_direct_nchw_dgrad_spec(
                _spec(_problem(1, 16, 16, 64, K), **_CM), "gfx950"
            )
            self.assertFalse(ok, K)
            self.assertIn("c_mask", why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 16, 64, 3), **dict(_CM, c_tail=True)), "gfx950"
        )
        self.assertFalse(ok)
        # Small C: plain 16-channel tiles, the 7x7 stride-2 stem included.
        for p in (
            _problem(1, 16, 16, 3, 64),
            _problem(1, 32, 32, 3, 64, F=7, P=3, stride=2),
        ):
            ok, why = is_valid_direct_nchw_dgrad_spec(_spec(p, **_C16), "gfx950")
            self.assertTrue(ok, why)
        # The 1 x 7 head (K 1, its own column padding).
        head = replace(_problem(1, 1, 256, 32, 1), KH=1, KW=7, PAD=0, pad_w=3)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(head, tile_i=1, tile_j=128, tile_c=32, waves_m=1, waves_n=1, **_CM),
            "gfx950",
        )
        self.assertTrue(ok, why)

    def test_name_ir_and_weight_padding(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_dgrad(spec, "gfx950"), arch="gfx950"
            )

        for stride, g in ((1, 4), (1, 8), (2, 1)):
            specs = [
                _spec(_problem(2, 16, 32, 64, k, stride=stride), stage_group=g, **_CM)
                for k in (1, 3, 12)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_cm"))
            self.assertEqual(specs[0].weight_k_align, 8)
            irs = {ir(s) for s in specs}
            self.assertEqual(len(irs), 1, (stride, g))
            aligned = _spec(
                _problem(2, 16, 32, 64, 64, stride=stride),
                stage_group=g,
                **dict(_CM, c_mask=False),
            )
            self.assertNotIn(ir(aligned), irs)
            self.assertEqual(aligned.weight_k_align, 1)

    @unittest.skipUnless(_HAS_TORCH, "torch not importable")
    def test_repack_pads_channels_with_zeros(self):
        W = torch.arange(3 * 2 * 3 * 3, dtype=torch.float32).reshape(3, 2, 3, 3)
        out = repack_weights_cyxk(W, 8)
        self.assertEqual(tuple(out.shape), (2, 3, 3, 8))
        self.assertTrue(torch.equal(out[..., :3], repack_weights_cyxk(W)))
        self.assertEqual(float(out[..., 3:].abs().sum()), 0.0)


def _gproblem(N, H, W, G, cpg, kpg, stride=1, dtype="fp16"):
    return replace(_problem(N, H, W, cpg, kpg, stride=stride, dtype=dtype), groups=G)


# The grouped (P3) knobs of the AOT grid's 16-wide C tile.
_GR = dict(_C16, stage_group=8, grouped=True)


class TestDgradNchwGroupedHost(unittest.TestCase):
    """``grouped``: the binaries for groups > 1 (not depthwise), and only those."""

    def test_validation_routes_by_groups(self):
        g = _gproblem(1, 16, 16, 4, 32, 32)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(g, **_GR))
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_dgrad_spec(_spec(g, **dict(_GR, grouped=False)))
        self.assertFalse(ok)
        self.assertIn("groups", why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_problem(1, 16, 16, 32, 32), **_GR)
        )
        self.assertFalse(ok)
        self.assertIn("groups > 1", why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_gproblem(1, 16, 16, 32, 1, 1), **_GR)
        )
        self.assertFalse(ok)
        self.assertIn("depthwise", why)
        # The reduction (K per group) takes the channel tails: 8 / 16 / 56
        # c_tail, 4 c_mask; a Wo tail.
        for kpg in (8, 16, 56):
            p = _gproblem(1, 16, 16, 4, kpg, kpg)
            self.assertFalse(is_valid_direct_nchw_dgrad_spec(_spec(p, **_GR))[0], kpg)
            ok, why = is_valid_direct_nchw_dgrad_spec(_spec(p, c_tail=True, **_GR))
            self.assertTrue(ok, (kpg, why))
        cm = dict(_CM, tile_c=32, waves_m=1, waves_n=4, grouped=True)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_gproblem(1, 16, 16, 8, 4, 4), **cm)
        )
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _spec(_gproblem(1, 16, 14, 4, 32, 32), w_tail=True, **_GR)
        )
        self.assertTrue(ok, why)

    def test_name_grid_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_dgrad(spec, "gfx950"), arch="gfx950"
            )

        spec = _spec(_gproblem(2, 16, 32, 4, 40, 32), **_GR)
        self.assertTrue(spec.kernel_name().endswith("_gr"))
        # 1 j tile x 2 i tiles x 2 images x 4 groups x 3 C tiles of 16 (40).
        self.assertEqual(spec.grid(), (1 * 2 * 2 * 4 * 3, 1, 1))
        for stride in (1, 2):
            irs = {
                ir(_spec(_gproblem(2, 16, 32, G, c, c, stride=stride), **_GR))
                for G, c in ((2, 32), (4, 64), (8, 32))
            }
            self.assertEqual(len(irs), 1, stride)
            dense = _spec(
                _problem(2, 16, 32, 64, 64, stride=stride), **dict(_GR, grouped=False)
            )
            self.assertNotIn(ir(dense), irs)

    @unittest.skipUnless(_HAS_TORCH, "torch not importable")
    def test_grouped_repack_is_per_group(self):
        G, kpg, cpg = 3, 4, 2
        W = torch.arange(G * kpg * cpg * 9, dtype=torch.float32).reshape(
            G * kpg, cpg, 3, 3
        )
        out = repack_weights_cyxk(W, 8, groups=G)
        self.assertEqual(tuple(out.shape), (G * cpg, 3, 3, 8))
        for g in range(G):
            ref = repack_weights_cyxk(W[g * kpg : (g + 1) * kpg], 8)
            self.assertTrue(torch.equal(out[g * cpg : (g + 1) * cpg], ref), g)


@unittest.skipUnless(not _GPU_SKIP, _GPU_SKIP or "no GPU")
class TestDgradNchwProtoGpu(unittest.TestCase):
    """On silicon: dX against torch's native-NCHW ``conv2d_input``."""

    def _check(self, p, **kw):
        spec = _spec(p, **kw)
        ok, rel = run_dgrad_nchw_spec(GPU_ARCH, spec)
        tag = f"{spec.kernel_name()} N{p.N}H{p.H}W{p.W}C{p.total_c}K{p.total_k}"
        print(f"  {'PASS' if ok else 'FAIL'} {tag} rel={rel:.2e}", flush=True)
        self.assertTrue(ok, f"{tag}: rel_err {rel:.3e}")

    def test_3x3_stride1(self):
        # Edge tiles in h (H % tile_i) and w (W % tile_j), C != K, N > 1.
        for dtype in ("fp16", "bf16"):
            for N, H, W, C, K in [
                (1, 16, 32, 64, 64),
                (2, 20, 40, 64, 96),
                (1, 9, 24, 128, 32),
            ]:
                with self.subTest(dtype=dtype, shape=(N, H, W, C, K)):
                    self._check(_problem(N, H, W, C, K, stride=1, dtype=dtype))

    def test_3x3_stride2(self):
        # Even and odd H; W gives Wo % 8 == 0.
        for dtype in ("fp16", "bf16"):
            for N, H, W, C, K in [
                (1, 16, 16, 64, 64),
                (2, 23, 48, 64, 96),
                (1, 32, 80, 128, 32),
            ]:
                with self.subTest(dtype=dtype, shape=(N, H, W, C, K)):
                    self._check(_problem(N, H, W, C, K, stride=2, dtype=dtype))

    def test_5x5(self):
        for stride in (1, 2):
            for N, H, W, C, K in [(1, 16, 32, 64, 64), (2, 18, 48, 64, 32)]:
                with self.subTest(stride=stride, shape=(N, H, W, C, K)):
                    self._check(_problem(N, H, W, C, K, F=5, P=2, stride=stride))

    def test_w_tail(self):
        # Wo % 8 != 0: stride 1 / 2, every staging group, pad 0, bf16.
        cases = []
        for W in (7, 14, 30, 65):
            cases.append((_problem(2, 12, W, 64, 64), {}))
            cases.append((_problem(1, 13, W, 64, 32, stride=2), {}))
        for g in (1, 2, 4, 8):
            cases.append((_problem(1, 12, 28, 64, 64), dict(stage_group=g)))
        cases.append((_problem(1, 17, 35, 64, 64, P=0, stride=2), {}))
        cases.append((_problem(1, 14, 14, 64, 64, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(W=p.W, stride=p.stride, P=p.PAD, **kw):
                self._check(p, w_tail=True, **kw)

    def test_c_tail(self):
        # K % ck != 0: one partial chunk, two chunks, every staging group,
        # stride 2, a C tail of the tile as well, Wo tail, bf16.
        cases = []
        for K in (16, 24, 48, 80):
            cases.append((_problem(2, 12, 32, 64, K), {}))
            cases.append((_problem(1, 13, 32, 40, K, stride=2), {}))
        for g in (1, 2, 4, 8):
            cases.append((_problem(1, 12, 32, 64, 24), dict(stage_group=g)))
        cases.append((_problem(1, 12, 30, 64, 24), dict(w_tail=True)))
        cases.append((_problem(1, 14, 32, 64, 24, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(C=p.cpg, K=p.kpg, stride=p.stride, W=p.W, **kw):
                self._check(p, c_tail=True, **kw)

    def test_c_mask(self):
        # K % 8 != 0 (the small-K heads): K 1..5 and 12 (two chunks), every
        # staging group, stride 2, a Wo tail, the 1 x 7 head, bf16.
        cases = []
        for K in (1, 3, 4, 5, 12):
            cases.append((_problem(2, 12, 32, 64, K), {}))
            cases.append((_problem(1, 13, 32, 40, K, stride=2), {}))
        for g in (1, 2, 4, 8):
            cases.append((_problem(1, 12, 32, 64, 3), dict(stage_group=g)))
        cases.append((_problem(1, 12, 30, 64, 3), dict(w_tail=True)))
        head = replace(_problem(2, 1, 256, 32, 1), KH=1, KW=7, PAD=0, pad_w=3)
        cases.append(
            (head, dict(tile_i=1, tile_j=128, tile_c=32, waves_m=1, waves_n=1))
        )
        cases.append((_problem(1, 14, 32, 64, 4, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(C=p.cpg, K=p.kpg, stride=p.stride, W=p.W, **kw):
                self._check(p, **dict(_CM, **kw))

    def test_small_c(self):
        # Small C (the output channels, no flag): the 3x3 and 7x7 stride-2
        # stems with 16-channel tiles, the stride-2 c_tail stem (K 16 / 24),
        # a Wo tail.
        cases = [
            (_problem(2, 24, 48, 3, 64, F=7, P=3, stride=2), {}),
            (_problem(1, 22, 52, 3, 64, F=7, P=3, stride=2), dict(w_tail=True)),
            (_problem(2, 16, 32, 4, 64), {}),
            (_problem(1, 16, 32, 3, 16, stride=2), dict(c_tail=True)),
            (_problem(1, 16, 32, 3, 24, stride=2, dtype="bf16"), dict(c_tail=True)),
        ]
        for p, kw in cases:
            with self.subTest(C=p.cpg, K=p.kpg, F=p.KH, stride=p.stride, **kw):
                self._check(p, **dict(_C16, **kw))

    def test_grouped(self):
        # groups > 1: per-group K 8 / 16 / 56 (c_tail), 32 / 64 / 128, 4
        # (c_mask), C tiles past cpg, stride 2, Wo tails, the 32-wide C
        # tile, bf16.
        cases = []
        for G, c in ((4, 8), (2, 16), (3, 56)):
            for stride in (1, 2):
                cases.append(
                    (_gproblem(2, 12, 32, G, c, c, stride=stride), dict(c_tail=True))
                )
        for G, c in ((4, 32), (2, 64), (2, 128)):
            for stride in (1, 2):
                cases.append(
                    (
                        _gproblem(1, 13, 32, G, c, c, stride=stride),
                        dict(tile_c=32, waves_m=2, waves_n=2),
                    )
                )
        cases.append((_gproblem(1, 12, 32, 4, 24, 32), {}))
        cases.append(
            (
                _gproblem(2, 12, 32, 8, 4, 4),
                dict(_CM, tile_c=32, waves_m=1, waves_n=4),
            )
        )
        cases.append((_gproblem(1, 12, 14, 4, 32, 32), dict(w_tail=True)))
        cases.append(
            (_gproblem(1, 12, 56, 4, 56, 56, stride=2), dict(w_tail=True, c_tail=True))
        )
        cases.append((_gproblem(1, 12, 32, 4, 32, 32, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(G=p.groups, cpg=p.cpg, kpg=p.kpg, stride=p.stride, W=p.W):
                self._check(p, **dict(_GR, **kw))

    def test_knobs(self):
        """Every staging group, both atom sizes, wider tiles."""
        cases = []
        for stride in (1, 2):
            p = _problem(2, 24, 64, 64, 64, stride=stride)
            for g in (1, 2, 4, 8):
                cases.append((p, dict(stage_group=g)))
            cases.append((p, dict(atom="16x16x32", tile_j=32, waves_m=2, waves_n=2)))
            cases.append((p, dict(atom="16x16x16", ck=16)))
            cases.append((p, dict(tile_j=64, tile_i=2, waves_n=1, waves_m=2, ck=16)))
            cases.append((p, dict(lds_pad=0)))
        for p, kw in cases:
            with self.subTest(stride=p.stride, **kw):
                self._check(p, **kw)

    def test_one_binary_serves_every_shape(self):
        """The binary depends on N/H/W/C/K only through kernargs."""
        from rocke import compile_kernel

        for stride in (1, 2):
            spec0 = _spec(_problem(1, 16, 32, 64, 64, stride=stride))
            art = compile_kernel(
                build_direct_conv_nchw_dgrad(spec0, GPU_ARCH), arch=GPU_ARCH
            )
            for N, H, W, C, K in [(2, 32, 32, 128, 64), (1, 17, 48, 64, 128)]:
                case = replace(spec0, problem=_problem(N, H, W, C, K, stride=stride))
                with self.subTest(stride=stride, shape=(N, H, W, C, K)):
                    ok, rel = run_dgrad_nchw_spec(GPU_ARCH, case, artifact=art)
                    self.assertTrue(ok, f"rel_err {rel:.3e}")


if __name__ == "__main__":
    unittest.main()
