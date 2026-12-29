# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""GPU correctness for the native-NCHW forward direct convolution family.

:mod:`kernels.common.conv_direct_nchw_fwd` is AOT-buildable and C++-mirrored
(see its module docstring) but not yet wired into runtime dispatch. This test
checks that it compiles, launches and matches the float64 forward reference
(:func:`rocke.numeric.conv.conv_fwd`) of the stored operands, in NCHW
(X NCHW, W KCYX, Y NKHW -- no host transpose of the activations; the weights
are repacked once on the host, as a plan-time step would). It also runs the
native-NCHW dgrad family (:mod:`kernels.common.conv_direct_nchw_dgrad`) as a
stride-1 forward conv (weights flipped and transposed, pad ``KH-1-PAD``), the
mapping the forward benchmark uses.

Tolerance: max |Y - ref| / max(|ref|, 1) below 5e-3 (fp16) / 1.5e-2 (bf16).

Run as a module from ``library/`` if pytest reports "No HIP GPUs are available"::

    python -m tests.test_conv_direct_nchw_fwd
"""

from __future__ import annotations

import collections
import ctypes
import json
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from rocke.numeric import storage
from rocke.runtime.hip_module import get_device_arch
from tests import _nchw_conv_ref as nref

from kernels.common.conv_direct_grouped import DirectConvProblem
from kernels.common.conv_direct_nchw_common import (
    check_nchw_launch,
    nchw_operand_bytes,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    build_direct_conv_nchw_fwd,
    is_valid_direct_nchw_fwd_spec,
    nchw_fwd_knobs,
    repack_weights_krsc,
    with_conflict_free_pad,
    x_read_conflict_ways,
)

from ._direct_conv_numeric import launch_direct_conv
from ._direct_nchw_numeric import (
    nchw_fwd_reference,
    peak_error,
    poisoned,
    stored_uniform,
)

# The default specs and the knob sweep use gfx950-only MFMA atoms
# (32x32x16 and 16x16x32 f16/bf16), which gfx942 does not have.
_ARCHES = ("gfx950",)
TOL = {"fp16": 5e-3, "bf16": 1.5e-2}

GPU_ARCH = get_device_arch(0)


def _gpu_skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected"
    if GPU_ARCH not in _ARCHES:
        return f"unsupported arch {GPU_ARCH!r}"
    return ""


_GPU_SKIP = _gpu_skip_reason()


def _launch(artifact, p, block, grid, A, B, D_shape):
    """Launch a direct-ABI kernel on stored host arrays ``A``/``B``; returns
    the stored ``D`` (NaN-poisoned before the launch: unwritten != 0)."""
    return launch_direct_conv(
        artifact,
        p,
        (A, B),
        poisoned(D_shape, p.dtype),
        grid=grid,
        block=(block, 1, 1),
    )


def _data(p: DirectConvProblem):
    """Stored U(-1, 1) ``X`` (NCHW) and ``W`` (KCYX, ``C / groups`` input
    channels), and the float64 reference ``Y`` (NKHW) of their stored values."""
    rng = np.random.default_rng(0)
    X = stored_uniform(rng, (p.N, p.total_c, p.H, p.W), p.dtype)
    W = stored_uniform(rng, (p.total_k, p.cpg, p.KH, p.KW), p.dtype)
    ref = nchw_fwd_reference(p, storage.decode(X, p.dtype), storage.decode(W, p.dtype))
    return X, W, ref


def _rel(out, ref, dtype):
    rel = peak_error(out, ref, dtype)
    return rel < TOL[dtype], rel


def run_fwd_nchw_spec(arch: str, spec: DirectNchwFwdSpec, artifact=None):
    """Compile, launch and check one spec; returns ``(ok, rel_err)``."""
    from rocke import compile_kernel

    p = spec.problem
    ok, why = is_valid_direct_nchw_fwd_spec(spec, arch=arch)
    if not ok:
        raise AssertionError(f"invalid spec {spec.kernel_name()}: {why}")
    if artifact is None:
        artifact = compile_kernel(
            build_direct_conv_nchw_fwd(spec, arch=arch), arch=arch
        )
    X, W, ref = _data(p)
    a_bytes, d_bytes = nchw_operand_bytes(spec, p)
    check_nchw_launch(spec, p, a_bytes=a_bytes, d_bytes=d_bytes)
    out = _launch(
        artifact,
        p,
        spec.threads_per_block,
        spec.grid(),
        X,
        repack_weights_krsc(W, spec.weight_c_align),
        (p.N, p.total_k, p.Ho, p.Wo),
    )
    return _rel(out, ref, p.dtype)


def dgrad_as_fwd_problem(p: DirectConvProblem) -> DirectConvProblem:
    """The stride-1 forward ``p`` as the native dgrad kernel's problem: the dgrad
    ``dX`` is ``Y`` (``K`` channels), ``dY`` is ``X`` (``C``), pad
    ``KH-1-PAD``."""
    return DirectConvProblem(
        N=p.N,
        H=p.Ho,
        W=p.Wo,
        groups=1,
        cpg=p.total_k,
        kpg=p.total_c,
        KH=p.KH,
        KW=p.KW,
        PAD=p.KH - 1 - p.PAD,
        stride=1,
        dtype=p.dtype,
    )


def dgrad_as_fwd_weights(W_kcyx):
    """Forward KCYX weights in the native dgrad kernel's ``[C_d][KH][KW][K_d]`` order
    for :func:`dgrad_as_fwd_problem`: flipped taps, ``[K][KH][KW][C]``."""
    return W_kcyx[:, :, ::-1, ::-1].transpose(0, 2, 3, 1).copy()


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
    base = dict(tile_i=8, tile_j=32, tile_k=64, ck=32, waves_m=2, waves_n=2)
    if p.stride == 2:
        base.update(tile_i=4)
    base.update(kw)
    return DirectNchwFwdSpec(problem=p, **base)


class TestFwdNchwHost(unittest.TestCase):
    def test_validation(self):
        ok, _ = is_valid_direct_nchw_fwd_spec(_spec(_problem(1, 16, 16, 64, 64)))
        self.assertTrue(ok)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(_problem(1, 16, 12, 64, 64)))
        self.assertFalse(ok)
        self.assertIn("W 12", why)
        ok, _ = is_valid_direct_nchw_fwd_spec(
            _spec(_problem(1, 16, 16, 64, 64, dtype="fp32"))
        )
        self.assertFalse(ok)
        ok, why = is_valid_direct_nchw_fwd_spec(
            _spec(_problem(1, 16, 16, 64, 64), col_split=True)
        )
        self.assertFalse(ok)
        self.assertIn("col_split", why)

    def test_window_geometry(self):
        # 3x3 pad 1: stride 1 needs a 1-column halo on each side; stride 2
        # only the left one (the last tap of the last output lands in the body).
        s1 = _spec(_problem(1, 32, 32, 64, 64))
        self.assertEqual((s1.halo_l, s1.halo_r, s1.lds_w, s1.lds_h), (1, 1, 34, 10))
        s2 = _spec(_problem(1, 32, 64, 64, 64, stride=2))
        self.assertEqual((s2.halo_l, s2.halo_r, s2.lds_w, s2.lds_h), (1, 0, 65, 9))
        s5 = _spec(_problem(1, 32, 64, 64, 64, F=5, P=2, stride=2))
        self.assertEqual((s5.halo_l, s5.halo_r), (2, 1))

    def test_conflict_model(self):
        # ck 32 + pad 8 = 5 16-byte units per position: odd, conflict free at
        # stride 1. Stride 2 doubles the lane stride (2-way) unless the
        # columns are split into even/odd planes.
        s1 = _spec(_problem(1, 32, 32, 64, 64))
        self.assertEqual(x_read_conflict_ways(s1), 1)
        self.assertGreater(x_read_conflict_ways(replace(s1, lds_pad=0)), 1)
        p2 = _problem(1, 32, 64, 64, 64, stride=2)
        self.assertEqual(x_read_conflict_ways(_spec(p2)), 2)
        self.assertEqual(x_read_conflict_ways(_spec(p2, col_split=True)), 1)
        self.assertEqual(with_conflict_free_pad(replace(s1, lds_pad=0)).lds_pad, 8)

    def test_build_and_lower(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        for stride, kw in ((1, {}), (2, {}), (2, dict(col_split=True))):
            spec = _spec(
                _problem(1, 32, 32, 64, 64, stride=stride),
                waves_per_eu=2,
                pin_prefetch=True,
                **kw,
            )
            ll = lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )
            self.assertIn("llvm.amdgcn.mfma", ll)
            self.assertIn("amdgpu-waves-per-eu", ll)
            self.assertIn("llvm.amdgcn.sched.barrier", ll)


class TestFwdNchwWTailHost(unittest.TestCase):
    """``w_tail``: the binaries for W % 8 != 0, and only those."""

    def test_validation_routes_by_width(self):
        tail, aligned = _problem(1, 16, 14, 64, 64), _problem(1, 16, 16, 64, 64)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, w_tail=True))
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(aligned, w_tail=True))
        self.assertFalse(ok)
        self.assertIn("w_tail", why)
        self.assertFalse(is_valid_direct_nchw_fwd_spec(_spec(tail))[0])
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, w_tail=True, smallk=True))
        self.assertFalse(ok)
        # The persistent loop carries the staged tile's columns-left values.
        for kw in (dict(persist=1), dict(persist=2, persist_ep=1)):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, w_tail=True, **kw))
            self.assertTrue(ok, (kw, why))

    def test_name_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )

        for stride, kw in ((1, {}), (1, dict(whole_halo=True)), (2, {})):
            specs = [
                _spec(_problem(2, 16, w, 64, 64, stride=stride), w_tail=True, **kw)
                for w in (7, 30, 65)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_wt"))
            irs = {ir(s) for s in specs}
            # One binary serves every tail width; the aligned one differs.
            self.assertEqual(len(irs), 1, (stride, kw))
            aligned = _spec(_problem(2, 16, 64, 64, 64, stride=stride), **kw)
            self.assertNotIn(ir(aligned), irs)


class TestFwdNchwCTailHost(unittest.TestCase):
    """``c_tail``: the binaries for C % ck != 0, and only those."""

    def test_validation_routes_by_channels(self):
        tail, aligned = _problem(1, 16, 16, 48, 64), _problem(1, 16, 16, 64, 64)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, c_tail=True))
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(aligned, c_tail=True))
        self.assertFalse(ok)
        self.assertIn("c_tail", why)
        self.assertFalse(is_valid_direct_nchw_fwd_spec(_spec(tail))[0])
        for C in (16, 24, 80):
            p = _problem(1, 16, 16, C, 24)
            self.assertTrue(is_valid_direct_nchw_fwd_spec(_spec(p, c_tail=True))[0])
        # C % 8 != 0 is P2c's (small channel counts), not a c_tail row.
        self.assertFalse(
            is_valid_direct_nchw_fwd_spec(
                _spec(_problem(1, 16, 16, 20, 64), c_tail=True)
            )[0]
        )
        for kw in (dict(persist=1), dict(split_c=2), dict(smallk=True)):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, c_tail=True, **kw))
            self.assertFalse(ok, kw)
        # Both tails at once (W and C).
        both = _problem(1, 16, 14, 48, 64)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(both, c_tail=True, w_tail=True))
        self.assertTrue(ok, why)

    def test_name_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )

        for stride, kw in (
            (1, {}),
            (1, dict(whole_halo=True, load_spread=4)),
            (2, dict(col_split=True)),
            (1, dict(w_tail=True)),
        ):
            W = 14 if kw.get("w_tail") else 32
            specs = [
                _spec(_problem(2, 16, W, c, 64, stride=stride), c_tail=True, **kw)
                for c in (16, 24, 200)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_ct"))
            irs = {ir(s) for s in specs}
            # One binary serves every channel tail; the aligned one differs.
            self.assertEqual(len(irs), 1, (stride, kw))
            aligned = _spec(_problem(2, 16, W, 64, 64, stride=stride), **kw)
            self.assertNotIn(ir(aligned), irs)
            self.assertNotEqual(aligned.kernel_name(), specs[0].kernel_name())


_CM = dict(atom="32x32x8", ck=8, stage_group=4, lds_pad=0, c_mask=True)


class TestFwdNchwCMaskHost(unittest.TestCase):
    """``c_mask``: the binaries for C % 8 != 0 (small-C stems), and only those."""

    def test_validation_routes_by_channels(self):
        for C in (1, 3, 4, 5, 12):
            p = _problem(1, 16, 16, C, 64)
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, **_CM))
            self.assertTrue(ok, (C, why))
            self.assertFalse(is_valid_direct_nchw_fwd_spec(_spec(p))[0], C)
            self.assertFalse(is_valid_direct_nchw_fwd_spec(_spec(p, c_tail=True))[0], C)
        for C in (8, 16, 48, 64):
            ok, why = is_valid_direct_nchw_fwd_spec(
                _spec(_problem(1, 16, 16, C, 64), **_CM)
            )
            self.assertFalse(ok, C)
            self.assertIn("c_mask", why)
        small = _problem(1, 16, 16, 3, 64)
        for kw in (dict(c_tail=True), dict(persist=1), dict(split_c=2)):
            self.assertFalse(
                is_valid_direct_nchw_fwd_spec(_spec(small, **dict(_CM, **kw)))[0], kw
            )
        # The 7x7 stride-2 stem, a W tail and the 16x16x32 atom too.
        stem = _problem(1, 32, 32, 3, 64, F=7, P=3, stride=2)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(stem, col_split=True, **_CM))
        self.assertTrue(ok, why)
        tail = _problem(1, 15, 15, 3, 32, P=0, stride=2)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(tail, w_tail=True, **_CM))
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(
            _spec(small, atom="16x16x32", tile_j=32, c_mask=True)
        )
        self.assertTrue(ok, why)

    def test_name_ir_and_weight_padding(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )

        for stride, kw in ((1, {}), (2, dict(col_split=True))):
            specs = [
                _spec(_problem(2, 16, 32, c, 64, stride=stride), **kw, **_CM)
                for c in (3, 4, 12)
            ]
            self.assertTrue(specs[0].kernel_name().endswith("_cm"))
            self.assertEqual(specs[0].weight_c_align, 8)
            # One binary serves every small C; not the aligned one.
            irs = {ir(s) for s in specs}
            self.assertEqual(len(irs), 1, (stride, kw))
            aligned = _spec(
                _problem(2, 16, 32, 64, 64, stride=stride),
                **dict(_CM, c_mask=False),
                **kw,
            )
            self.assertNotIn(ir(aligned), irs)
            self.assertEqual(aligned.weight_c_align, 1)

    def test_repack_pads_channels_with_zeros(self):
        W = nref.tensor_like(np.arange(2 * 3 * 3 * 3, dtype=np.float32))
        W = W.reshape(2, 3, 3, 3)
        out = repack_weights_krsc(W, 8)
        self.assertEqual(tuple(out.shape), (2, 3, 3, 8))
        self.assertTrue(np.array_equal(out[..., :3], repack_weights_krsc(W)))
        self.assertEqual(float(np.abs(out[..., 3:]).sum()), 0.0)
        self.assertTrue(out.flags["C_CONTIGUOUS"])


class _FakeCache:
    """The two cache lookups ``plan_for`` makes: every entry present."""

    def entry_meta(self, identity):
        return {"kernel_name": "k_" + identity.algorithm}

    def hsaco_path(self, identity):
        return Path(identity.algorithm + ".hsaco")


def _gproblem(N, H, W, G, cpg, kpg, stride=1, dtype="fp16"):
    return replace(_problem(N, H, W, cpg, kpg, stride=stride, dtype=dtype), groups=G)


# The grouped (P3) knobs of the AOT grid's 16-wide k tile.
_GR = dict(
    atom="16x16x32",
    tile_k=16,
    ck=32,
    waves_m=1,
    waves_n=4,
    stage_group=8,
    lds_pad=16,
    grouped=True,
)


class TestFwdNchwGroupedHost(unittest.TestCase):
    """``grouped``: the binaries for groups > 1 (not depthwise), and only those."""

    def test_validation_routes_by_groups(self):
        g = _gproblem(1, 16, 16, 4, 32, 32)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(g, **_GR))
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(g, **dict(_GR, grouped=False)))
        self.assertFalse(ok)
        self.assertIn("groups", why)
        dense = _problem(1, 16, 16, 32, 32)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(dense, **_GR))
        self.assertFalse(ok)
        self.assertIn("groups > 1", why)
        dw = _gproblem(1, 16, 16, 32, 1, 1)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(dw, **_GR))
        self.assertFalse(ok)
        self.assertIn("depthwise", why)
        for kw in (dict(persist=1), dict(split_c=2), dict(smallk=True)):
            self.assertFalse(
                is_valid_direct_nchw_fwd_spec(_spec(g, **dict(_GR, **kw)))[0], kw
            )
        # Composes with the channel / width tails: per-group C 8 / 56 (c_tail),
        # 4 (c_mask), a W tail.
        for cpg in (8, 56):
            ok, why = is_valid_direct_nchw_fwd_spec(
                _spec(_gproblem(1, 16, 16, 4, cpg, cpg), c_tail=True, **_GR)
            )
            self.assertTrue(ok, (cpg, why))
        cm = dict(_CM, tile_k=32, waves_m=1, waves_n=4, grouped=True)
        ok, why = is_valid_direct_nchw_fwd_spec(
            _spec(_gproblem(1, 16, 16, 8, 4, 4), **cm)
        )
        self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(
            _spec(_gproblem(1, 16, 14, 4, 32, 32), w_tail=True, **_GR)
        )
        self.assertTrue(ok, why)

    def test_name_grid_and_ir(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ir(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )

        spec = _spec(_gproblem(2, 16, 32, 4, 32, 40), **_GR)
        self.assertTrue(spec.kernel_name().endswith("_gr"))
        # 1 w tile x 2 h tiles x 2 images x 4 groups x 3 k tiles of 16 (40).
        self.assertEqual(spec.grid(), (1 * 2 * 2 * 4 * 3, 1, 1))
        for stride, kw in ((1, {}), (2, dict(col_split=True, tile_i=4, tile_j=16))):
            # One binary serves every group count and per-group channel count.
            irs = {
                ir(_spec(_gproblem(2, 16, 32, G, c, c, stride=stride), **_GR, **kw))
                for G, c in ((2, 32), (4, 64), (8, 32))
            }
            self.assertEqual(len(irs), 1, (stride, kw))
            dense = _spec(
                _problem(2, 16, 32, 64, 64, stride=stride),
                **dict(_GR, grouped=False),
                **kw,
            )
            self.assertNotIn(ir(dense), irs)


class TestFwdNchwKnobsHost(unittest.TestCase):
    def test_split_c_validation(self):
        p = _problem(1, 16, 16, 128, 64)  # C / ck = 4
        for sc in (2, 4):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, split_c=sc))
            self.assertTrue(ok, why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, split_c=8))
        self.assertFalse(ok)
        self.assertIn("split_c", why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, split_c=3))
        self.assertFalse(ok)
        self.assertIn("split_c", why)
        ok, why = is_valid_direct_nchw_fwd_spec(_spec(_problem(1, 16, 16, 48, 64)))
        self.assertFalse(ok)
        self.assertIn("ck", why)

    def test_whole_halo_and_scheduling_knobs(self):
        p1 = _problem(1, 32, 32, 64, 64)
        self.assertTrue(is_valid_direct_nchw_fwd_spec(_spec(p1, whole_halo=True))[0])
        p2 = _problem(1, 32, 64, 64, 64, stride=2)
        ok, why = is_valid_direct_nchw_fwd_spec(
            _spec(p2, whole_halo=True, col_split=True)
        )
        self.assertFalse(ok)
        self.assertIn("whole_halo", why)
        for kw in (
            dict(chiplet_swizzle=True, chiplet_chunk=32),
            dict(commit_skew=2),
            dict(load_spread=4),
        ):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(p1, **kw))
            self.assertTrue(ok, f"{kw}: {why}")
        for kw in (dict(commit_skew=-1), dict(load_spread=-1)):
            self.assertFalse(is_valid_direct_nchw_fwd_spec(_spec(p1, **kw))[0], kw)

    def test_label_pieces(self):
        p = _problem(1, 32, 32, 128, 64)
        base = _spec(p).kernel_name()
        for piece in ("_sc", "_wh", "_sk", "_xg", "_ks", "_ls"):
            self.assertNotIn(piece, base)
        name = _spec(
            p,
            split_c=2,
            whole_halo=True,
            chiplet_swizzle=True,
            commit_skew=3,
            load_spread=4,
        ).kernel_name()
        for piece in ("sc2", "wh", "xg8", "ks3", "ls4"):
            self.assertIn(piece, name)
        self.assertNotIn("xc", name)  # the default chunk is not named
        self.assertIn(
            "xc32",
            _spec(p, chiplet_swizzle=True, chiplet_chunk=32).kernel_name(),
        )
        # Every knob that changes the binary changes its name.
        names = {
            _spec(p, **kw).kernel_name()
            for kw in (
                {},
                dict(split_c=2),
                dict(whole_halo=True),
                dict(chiplet_swizzle=True),
                dict(commit_skew=2),
                dict(load_spread=4),
            )
        }
        self.assertEqual(len(names), 6)
        # num_xcds and num_cus change the IR only where they are read, and
        # then they change the name; the default is not named.
        self.assertNotIn("_nx", base)
        self.assertNotIn("_nx", _spec(p, num_xcds=4).kernel_name())  # no swizzle
        self.assertIn("_nx4", _spec(p, chiplet_swizzle=True, num_xcds=4).kernel_name())
        self.assertNotIn("_nx", _spec(p, chiplet_swizzle=True).kernel_name())
        self.assertNotRegex(_spec(p, persist=1).kernel_name(), r"_nc\d")
        self.assertNotRegex(_spec(p, num_cus=64).kernel_name(), r"_nc\d")  # no persist
        self.assertIn("_nc64", _spec(p, persist=1, num_cus=64).kernel_name())

    def test_workspace_bytes(self):
        p = _problem(2, 16, 16, 128, 64)
        self.assertEqual(_spec(p).workspace_bytes, 0)
        slab = 4 * p.N * p.total_k * p.Ho * p.Wo
        self.assertEqual(_spec(p, split_c=2).workspace_bytes, 2 * slab)
        self.assertEqual(_spec(p, split_c=4).workspace_bytes, 4 * slab)
        # One workgroup per (output tile, k tile, image, split).
        self.assertEqual(_spec(p, split_c=4).grid()[0], 4 * _spec(p).grid()[0])

    def test_aot_knob_rows_validate_on_the_probe_problem(self):
        from kernels.conv.direct_aot_jobs import DirectCaps, probe_problem
        from kernels.conv.direct_variants import DIRECT_NCHW_FWD

        seen = 0
        for stride, kpg in ((1, 0), (2, 0), (1, 3), (1, 4)):
            caps = DirectCaps(KH=3, PAD=1, stride=stride, cpg=0, kpg=kpg)
            probe = probe_problem(caps, "fp16", DIRECT_NCHW_FWD)
            for knobs in nchw_fwd_knobs(stride, kpg):
                ok, why = is_valid_direct_nchw_fwd_spec(
                    DirectNchwFwdSpec(problem=probe, **knobs), arch="gfx950"
                )
                self.assertTrue(ok, f"{knobs}: {why}")
                seen += 1
        self.assertGreater(seen, 0)

    def test_smallk_rows(self):
        for kpg in (3, 4):
            rows = list(nchw_fwd_knobs(1, kpg))
            self.assertTrue(rows)
            self.assertTrue(all(r.get("smallk") for r in rows), kpg)
        # The generic rows carry no smallk, and stride 2 has no baked-K rows.
        self.assertFalse(any(r.get("smallk") for r in nchw_fwd_knobs(1)))
        self.assertFalse(list(nchw_fwd_knobs(2, 3)))
        self.assertTrue(any(r.get("split_c", 1) > 1 for r in nchw_fwd_knobs(1)))

    def test_smallk_validation(self):
        knobs = next(iter(nchw_fwd_knobs(1, 3)))
        p = _problem(1, 32, 32, 64, 3)
        self.assertTrue(
            is_valid_direct_nchw_fwd_spec(DirectNchwFwdSpec(problem=p, **knobs))[0]
        )
        ok, why = is_valid_direct_nchw_fwd_spec(
            DirectNchwFwdSpec(problem=_problem(1, 32, 32, 64, 3, stride=2), **knobs)
        )
        self.assertFalse(ok)
        self.assertIn("smallk", why)
        ok, why = is_valid_direct_nchw_fwd_spec(
            DirectNchwFwdSpec(problem=_problem(1, 32, 32, 64, 64), **knobs)
        )
        self.assertFalse(ok)
        self.assertIn("smallk", why)

    def test_refusal_table(self):
        """One bad spec per refusal, main and small-K path alike (mirrored by
        test_nchw_fwd_refusals in cpp/tests/conv_direct_dw_dgrad_host.cpp)."""
        sk = dict(next(iter(nchw_fwd_knobs(1, 3))))
        main_p = _problem(1, 32, 32, 128, 64)
        sk_p = _problem(1, 32, 32, 64, 3)
        big = dict(N=4096, H=512, W=512)
        # (label, problem, knobs, expected reason piece); knobs empty = main spec.
        cases = [
            # Refusals shared by both kernels.
            ("main fp32", replace(main_p, dtype="fp32"), {}, "unsupported dtype"),
            ("main groups", replace(main_p, groups=2), {}, "groups==1"),
            (
                "main dilation",
                replace(main_p, dil_h=2, dil_w=2, stride=2),
                {},
                "dilated filter takes stride 1",
            ),
            ("main stride 3", _problem(1, 32, 32, 128, 64, stride=3), {}, "stride 3"),
            ("main tile_i 0", main_p, dict(tile_i=0), "tile_i must be a positive"),
            (
                "main num_xcds 0",
                main_p,
                dict(num_xcds=0),
                "num_xcds must be a positive",
            ),
            (
                "main num_xcds -8",
                main_p,
                dict(chiplet_swizzle=True, num_xcds=-8),
                "num_xcds must be a positive",
            ),
            (
                "main chunk 0",
                main_p,
                dict(chiplet_swizzle=True, chiplet_chunk=0),
                "chiplet_chunk must be a positive",
            ),
            ("main lds_wpad", main_p, dict(lds_wpad=-1), "lds_wpad"),
            ("main waves_per_eu", main_p, dict(waves_per_eu=-1), "waves_per_eu"),
            ("main swizzle_wgm 0", main_p, dict(swizzle_wgm=0), "swizzle_wgm"),
            ("main commit_skew", main_p, dict(commit_skew=-1), "commit_skew"),
            ("main load_spread", main_p, dict(load_spread=-1), "load_spread"),
            ("main persist", main_p, dict(persist=-1), "persist >= 0"),
            ("main num_cus 0", main_p, dict(persist=1, num_cus=0), "num_cus"),
            ("main num_cus % xcds", main_p, dict(persist=1, num_cus=100), "num_cus"),
            ("main oversize", replace(main_p, **big), {}, "masked-access offset"),
            # waves_m * waves_n * wave_size is 2**33: an int product wraps to 0
            # and would pass the thread checks; the LDS height wraps too.
            (
                "main threads overflow",
                main_p,
                dict(waves_n=2**26, tile_i=2**30),
                "too many threads",
            ),
            # Main-path only.
            ("main col_split s1", main_p, dict(col_split=True), "col_split needs"),
            ("main C % ck", _problem(1, 32, 32, 48, 64), {}, "not divisible by ck"),
            ("main W % 8", _problem(1, 32, 12, 128, 64), {}, "multiple of 8"),
            ("main persist_ep", main_p, dict(persist_ep=1), "persist_ep"),
            (
                "main persist split",
                main_p,
                dict(persist=1, split_c=2),
                "split_c 1 only",
            ),
            ("main split_c 3", main_p, dict(split_c=3), "split_c must be"),
            ("main split_c 8", main_p, dict(split_c=8), "not divisible by split_c"),
            (
                "main split_c workspace",
                _problem(64, 192, 192, 128, 64),
                dict(split_c=4),
                "split_c workspace must fit",
            ),
            # Small-K: the shared checks run before smallk_reason.
            ("sk fp32", replace(sk_p, dtype="fp32"), sk, "unsupported dtype"),
            ("sk groups", replace(sk_p, groups=2), sk, "groups==1"),
            ("sk dilation", replace(sk_p, dil_h=2, dil_w=2), sk, "dilation"),
            ("sk tile_i 0", sk_p, dict(sk, tile_i=0), "tile_i must be a positive"),
            (
                "sk num_xcds 0",
                sk_p,
                dict(sk, num_xcds=0),
                "num_xcds must be a positive",
            ),
            (
                "sk chunk 0",
                sk_p,
                dict(sk, chiplet_chunk=0),
                "chiplet_chunk must be a positive",
            ),
            ("sk lds_wpad", sk_p, dict(sk, lds_wpad=-1), "lds_wpad"),
            ("sk waves_per_eu", sk_p, dict(sk, waves_per_eu=-1), "waves_per_eu"),
            ("sk swizzle_wgm 0", sk_p, dict(sk, swizzle_wgm=0), "swizzle_wgm"),
            ("sk persist -1", sk_p, dict(sk, persist=-1), "persist >= 0"),
            ("sk oversize", replace(sk_p, **big), sk, "masked-access offset"),
            # Small-K only.
            (
                "sk stride 2",
                _problem(1, 32, 32, 64, 3, stride=2),
                sk,
                "smallk: stride 1",
            ),
            ("sk K 9", _problem(1, 32, 32, 64, 9), sk, "smallk: K 9 > 8"),
            ("sk atom", sk_p, dict(sk, atom="32x32x16"), "smallk: atom"),
            ("sk waves_m", sk_p, dict(sk, waves_m=2), "smallk: atom"),
            ("sk tile_k", sk_p, dict(sk, tile_k=32), "smallk: atom"),
            ("sk waves_n", sk_p, dict(sk, waves_n=3), "smallk: waves_n"),
            ("sk tile_j", sk_p, dict(sk, tile_j=24), "smallk: tile_j % 16"),
            ("sk ck", sk_p, dict(sk, ck=16), "smallk: ck % 32"),
            ("sk C % ck", _problem(1, 32, 32, 48, 3), sk, "smallk: C 48 not divisible"),
            ("sk W % 8", _problem(1, 32, 12, 64, 3), sk, "smallk: W 12"),
            ("sk Wo odd", _problem(1, 32, 32, 64, 3, F=4), sk, "smallk: Wo % 2"),
            ("sk split_c", sk_p, dict(sk, split_c=2), "smallk: no split_c"),
            ("sk col_split", sk_p, dict(sk, col_split=True), "smallk: no split_c"),
            ("sk whole_halo", sk_p, dict(sk, whole_halo=True), "smallk: no split_c"),
            ("sk skew", sk_p, dict(sk, commit_skew=2), "smallk: no commit_skew"),
            ("sk persist", sk_p, dict(sk, persist=1), "smallk: no persist"),
            (
                "sk accumulators",
                sk_p,
                dict(sk, tile_i=11, waves_n=2),
                "smallk: 264 accumulator registers",
            ),
            ("sk lds_pad", sk_p, dict(sk, lds_pad=8), "smallk: keep lds_pad"),
        ]
        for label, problem, knobs, piece in cases:
            if label.startswith("sk"):
                spec = DirectNchwFwdSpec(problem=problem, **knobs)
            else:
                spec = _spec(problem, **knobs)
            ok, why = is_valid_direct_nchw_fwd_spec(spec)
            self.assertFalse(ok, label)
            self.assertIn(piece, why, label)
        # The unmodified specs of both tables are accepted.
        self.assertTrue(is_valid_direct_nchw_fwd_spec(_spec(main_p))[0])
        self.assertTrue(
            is_valid_direct_nchw_fwd_spec(DirectNchwFwdSpec(problem=sk_p, **sk))[0]
        )

    def test_launch_extents_must_match_the_spec(self):
        p = _problem(2, 16, 16, 128, 64)
        spec = _spec(p, split_c=2)
        spec.check_launch_extents(p)
        for over in (dict(N=4), dict(H=32), dict(W=24), dict(cpg=64), dict(kpg=32)):
            with self.assertRaises(ValueError, msg=str(over)):
                spec.check_launch_extents(replace(p, **over))
        with self.assertRaises(ValueError):
            spec.check_launch_extents(replace(p, stride=2))
        sk = DirectNchwFwdSpec(
            problem=_problem(1, 32, 32, 64, 3), **next(iter(nchw_fwd_knobs(1, 3)))
        )
        sk.check_launch_extents(sk.problem)
        with self.assertRaises(ValueError):
            sk.check_launch_extents(replace(sk.problem, W=40))

    def test_split_c_workspace_binding(self):
        p = _problem(2, 16, 16, 128, 64)
        spec = _spec(p, split_c=2)
        need = 4 * 2 * p.N * p.total_k * p.Ho * p.Wo
        self.assertEqual(spec.workspace_bytes, need)
        spec.check_split_c_workspace(p, need)
        spec.check_split_c_workspace(p, need + 64)
        with self.assertRaises(ValueError):
            spec.check_split_c_workspace(p, need - 4)
        # A launch with a larger batch needs more than the spec's own slabs.
        with self.assertRaises(ValueError):
            spec.check_split_c_workspace(replace(p, N=4), need)
        _spec(p).check_split_c_workspace(replace(p, N=4), 0)  # split_c 1: no slabs

    def test_smallk_refuses_persist(self):
        knobs = dict(next(iter(nchw_fwd_knobs(1, 3))))
        p = _problem(1, 32, 32, 64, 3)
        for extra in ({"persist": 1}, {"persist": 1, "persist_ep": 1}):
            ok, why = is_valid_direct_nchw_fwd_spec(
                DirectNchwFwdSpec(problem=p, **{**knobs, **extra})
            )
            self.assertFalse(ok, extra)
            self.assertIn("smallk: no persist/persist_ep", why)

    def test_split_fold_runs_as_a_flat_problem(self):
        from benchmarks.common.direct_kernel_sweep import plan_for
        from kernels.conv.direct_aot_jobs import DirectCaps, _caps_jobs
        from kernels.conv.direct_variants import DIRECT_NCHW_FWD

        caps = DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0)
        _, jobs = _caps_jobs("gfx950", 64, DIRECT_NCHW_FWD, "fwd", caps, "fp16")
        flat = _problem(2, 16, 16, 128, 64)
        # The grouped split-C cells run on a grouped problem.
        grouped = replace(flat, groups=4, cpg=128, kpg=64)
        planned = collections.Counter()
        for _, job in jobs:
            identity = job.identity
            knobs = json.loads(identity.knobs)
            if identity.algorithm != DIRECT_NCHW_FWD or knobs.get("split_c", 1) == 1:
                continue
            if knobs.get("w_tail"):  # W 16: the aligned binaries serve it
                continue
            p = grouped if knobs.get("grouped") else flat
            plan, why = plan_for(
                _FakeCache(),
                identity,
                Path("conv.hsaco"),
                {"kernel_name": "k"},
                p,
                "gfx950",
            )
            if plan is None:
                self.assertIn("split_c", why)
                continue
            planned[bool(knobs.get("grouped"))] += 1
            conv, fold = plan.steps
            sc = knobs["split_c"]
            self.assertEqual(conv.buffers, ("x", "w", "ws_split"))
            self.assertEqual(fold.buffers, ("ws_split", "w", "y"))
            self.assertEqual(
                plan.workspaces,
                {"ws_split": 4 * sc * p.N * p.total_k * p.Ho * p.Wo},
            )
            # The fold sees one pixel per output element: N = H = W = 1.
            geom = fold.conv_args.geom
            self.assertEqual((geom.N, geom.Hi, geom.Wi), (1, 1, 1))
            self.assertEqual((geom.Y, geom.X, geom.groups), (1, 1, 1))
            self.assertEqual(geom.K, p.N * p.total_k * p.Ho * p.Wo)
            self.assertEqual(conv.conv_args.geom.K, p.total_k)
            self.assertEqual(fold.grid[1:], (1, 1))
        self.assertGreater(planned[False], 0)
        self.assertGreater(planned[True], 0)

    def test_plain_plan_is_a_single_step(self):
        from benchmarks.common.direct_kernel_sweep import plan_for
        from kernels.conv.direct_aot_jobs import DirectCaps, _caps_jobs
        from kernels.conv.direct_variants import DIRECT_NCHW_FWD

        caps = DirectCaps(KH=3, PAD=1, stride=1, cpg=0, kpg=0)
        _, jobs = _caps_jobs("gfx950", 64, DIRECT_NCHW_FWD, "fwd", caps, "fp16")
        p = _problem(2, 16, 16, 128, 64)
        for _, job in jobs:
            knobs = json.loads(job.identity.knobs)
            if job.identity.algorithm != DIRECT_NCHW_FWD or "split_c" in knobs:
                continue
            plan, _ = plan_for(
                _FakeCache(),
                job.identity,
                Path("c.hsaco"),
                {"kernel_name": "k"},
                p,
                "gfx950",
            )
            if plan is not None:
                self.assertEqual(len(plan.steps), 1)
                self.assertEqual(plan.steps[0].buffers, ("x", "w", "y"))
                self.assertEqual(plan.workspaces, {})
                break
        else:
            self.fail("no plain NCHW plan")


class TestFwdNchwPersistHost(unittest.TestCase):
    """The persistent-workgroup knobs ``persist`` / ``persist_ep``."""

    def test_validation(self):
        p = _problem(1, 32, 32, 128, 64)
        for kw in (
            dict(persist=1),
            dict(persist=2, persist_ep=1),
            dict(persist=1, num_cus=64),
            dict(persist=2, whole_halo=True, chiplet_swizzle=True, load_spread=4),
        ):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, **kw))
            self.assertTrue(ok, f"{kw}: {why}")
        for kw, piece in (
            (dict(persist=-1), "persist"),
            (dict(persist=1, num_cus=100), "num_cus"),
            (dict(persist=1, num_cus=0), "num_cus"),
            (dict(persist_ep=1), "persist_ep"),
            (dict(persist=1, persist_ep=2), "persist_ep"),
            (dict(persist=1, split_c=2), "split_c 1 only"),
        ):
            ok, why = is_valid_direct_nchw_fwd_spec(_spec(p, **kw))
            self.assertFalse(ok, kw)
            self.assertIn(piece, why)

    def test_grid(self):
        # 2 x 8 spatial tiles x 4 k tiles x 8 images = 512 tiles.
        p = _problem(8, 64, 64, 64, 256)
        tiles = _spec(p).grid()[0]
        self.assertEqual(tiles, 512)
        self.assertEqual(_spec(p, persist=1).grid(), (256, 1, 1))
        self.assertEqual(_spec(p, persist=2, persist_ep=1).grid(), (512, 1, 1))
        self.assertEqual(_spec(p, persist=4).grid(), (512, 1, 1))
        self.assertEqual(_spec(p, persist=2, num_cus=64).grid(), (128, 1, 1))
        # Fewer tiles than workgroups: one workgroup per tile.
        small = _problem(1, 16, 16, 64, 64)
        self.assertEqual(_spec(small, persist=2).grid(), _spec(small).grid())

    def test_kernel_name(self):
        p = _problem(1, 32, 32, 64, 64)
        base = _spec(p).kernel_name()
        self.assertNotIn("_ps", base)
        self.assertNotIn("_pe", base)
        n1 = _spec(p, persist=1).kernel_name()
        n2 = _spec(p, persist=2).kernel_name()
        ne = _spec(p, persist=2, persist_ep=1).kernel_name()
        self.assertTrue(n1.endswith("_ps1"), n1)
        self.assertTrue(ne.endswith("_ps2_pe1"), ne)
        self.assertTrue(
            _spec(_problem(1, 32, 32, 64, 64, dtype="bf16"), persist=1)
            .kernel_name()
            .endswith("_ps1_bf16")
        )
        self.assertEqual(len({base, n1, n2, ne}), 4)

    def test_knob_rows(self):
        from kernels.common.conv_direct_nchw_fwd import _AOT_GEOMS

        def has(row, flag):
            return any(f.startswith(flag) for f in row[-1].split("+"))

        rows = [k for s in (1, 2) for k in nchw_fwd_knobs(s)]
        persist = [k for k in rows if k.get("persist")]
        self.assertEqual(len(persist), sum(has(r, "ps") for r in _AOT_GEOMS))
        self.assertTrue(persist)
        self.assertEqual({k["persist"] for k in persist}, {1, 2})
        ep = [k for k in rows if k.get("persist_ep")]
        self.assertEqual(len(ep), sum(has(r, "pe") for r in _AOT_GEOMS))
        self.assertTrue(ep)
        self.assertTrue(all(k["persist_ep"] == 1 and k["persist"] for k in ep))
        self.assertTrue(all(k.get("split_c", 1) == 1 for k in persist))
        # Combined flags keep their other knobs.
        self.assertTrue(any(k.get("whole_halo") for k in persist))
        self.assertTrue(any(k.get("col_split") for k in persist))
        self.assertFalse(any(k.get("persist") for k in nchw_fwd_knobs(1, 3)))

    def test_build_and_lower(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ll(spec):
            return lower_kernel_to_llvm(
                build_direct_conv_nchw_fwd(spec, "gfx950"), arch="gfx950"
            )

        p = _problem(1, 32, 32, 64, 64)
        base = ll(_spec(p))
        # num_cus only matters with persist.
        self.assertEqual(ll(_spec(p, num_cus=128)), base)
        seen = set()
        for kw in (
            dict(persist=1),
            dict(persist=2, persist_ep=1),
            dict(persist=2, load_spread=4, whole_halo=True),
            dict(persist=1, persist_ep=1, chiplet_swizzle=True, commit_skew=2),
        ):
            out = ll(_spec(p, **kw))
            self.assertIn("llvm.amdgcn.mfma", out)
            self.assertIn("ps_t", out)
            self.assertNotEqual(out, base)
            seen.add(out)
        self.assertEqual(len(seen), 4)
        p2 = _problem(1, 32, 64, 64, 64, stride=2)
        out = ll(_spec(p2, col_split=True, persist=2, persist_ep=1))
        self.assertIn("ps_t", out)


@unittest.skipUnless(not _GPU_SKIP, _GPU_SKIP or "no GPU")
class TestFwdNchwGpu(unittest.TestCase):
    """On silicon: Y against the float64 reference in native NCHW."""

    def _check(self, p, **kw):
        spec = _spec(p, **kw)
        # run_fwd_nchw_spec reads Y straight from D; a split-C spec writes
        # the fp32 [split_c, N, K, Ho, Wo] workspace there, which the split
        # fold of run_fwd_nchw_np reduces into Y.
        run = run_fwd_nchw_np if spec.split_c > 1 else run_fwd_nchw_spec
        ok, rel = run(GPU_ARCH, spec)
        tag = f"{spec.kernel_name()} N{p.N}H{p.H}W{p.W}C{p.total_c}K{p.total_k}"
        print(f"  {'PASS' if ok else 'FAIL'} {tag} rel={rel:.2e}", flush=True)
        self.assertTrue(ok, f"{tag}: rel_err {rel:.3e}")

    def test_3x3_stride1(self):
        # Edge tiles in h (Ho % tile_i) and w (Wo % tile_j), C != K, N > 1.
        for dtype in ("fp16", "bf16"):
            for N, H, W, C, K in [
                (1, 16, 32, 64, 64),
                (2, 20, 40, 64, 96),
                (1, 9, 24, 128, 32),
            ]:
                with self.subTest(dtype=dtype, shape=(N, H, W, C, K)):
                    self._check(_problem(N, H, W, C, K, stride=1, dtype=dtype))

    def test_3x3_stride2(self):
        # Even and odd H, Wo not a multiple of the tile, both column layouts.
        for dtype in ("fp16", "bf16"):
            for N, H, W, C, K in [
                (1, 16, 16, 64, 64),
                (2, 23, 48, 64, 96),
                (1, 32, 80, 128, 32),
            ]:
                for cs in (False, True):
                    with self.subTest(dtype=dtype, shape=(N, H, W, C, K), cs=cs):
                        self._check(
                            _problem(N, H, W, C, K, stride=2, dtype=dtype),
                            col_split=cs,
                        )

    def test_5x5_and_padding(self):
        # 5x5 pad 2 (2-column left halo, 1-column right halo at stride 2),
        # pad 0 (no left halo) and 1x1.
        cases = []
        for stride in (1, 2):
            for N, H, W, C, K in [(1, 16, 32, 64, 64), (2, 18, 48, 64, 32)]:
                cases.append((_problem(N, H, W, C, K, F=5, P=2, stride=stride), {}))
            cases.append((_problem(1, 17, 32, 64, 64, F=3, P=0, stride=stride), {}))
            cases.append((_problem(1, 16, 32, 64, 64, F=1, P=0, stride=stride), {}))
        cases.append(
            (_problem(1, 18, 48, 64, 32, F=5, P=2, stride=2), dict(col_split=True))
        )
        cases.append(
            (_problem(1, 16, 48, 64, 32, F=5, P=2, stride=2, dtype="bf16"), {})
        )
        for p, kw in cases:
            with self.subTest(F=p.KH, P=p.PAD, stride=p.stride, dtype=p.dtype, **kw):
                self._check(p, **kw)

    def test_w_tail(self):
        # W % 8 != 0 (the next row's columns sit past the row end of the last
        # run): stride 1 / 2, whole_halo, col_split, pad 0 and a split-C row.
        cases = []
        for W in (7, 14, 30, 65):
            cases.append((_problem(2, 12, W, 64, 64), {}))
            cases.append((_problem(1, 13, W, 64, 32, stride=2), {}))
        cases.append((_problem(1, 12, 28, 64, 64), dict(whole_halo=True)))
        cases.append((_problem(1, 15, 30, 64, 64, stride=2), dict(col_split=True)))
        cases.append((_problem(1, 17, 35, 64, 64, P=0, stride=2), {}))
        cases.append((_problem(1, 14, 14, 128, 64), dict(split_c=2)))
        cases.append((_problem(1, 14, 14, 64, 64, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(W=p.W, stride=p.stride, P=p.PAD, **kw):
                self._check(p, w_tail=True, **kw)

    def test_c_tail(self):
        # C % ck != 0 (the last chunk is part channels, part zero fill): one
        # partial chunk, two chunks, K tails, stride 2, whole_halo, the
        # load_spread path, a W tail as well, bf16.
        cases = []
        for C in (16, 24, 48, 80):
            cases.append((_problem(2, 12, 32, C, 64), {}))
            cases.append((_problem(1, 13, 32, C, 24, stride=2), dict(col_split=True)))
        cases.append((_problem(1, 12, 32, 48, 192), dict(whole_halo=True)))
        cases.append((_problem(1, 12, 32, 24, 24), dict(load_spread=4, ck=64)))
        cases.append((_problem(1, 12, 30, 80, 64, P=0), dict(w_tail=True)))
        cases.append((_problem(1, 12, 35, 48, 64, F=5, P=2), dict(w_tail=True)))
        cases.append((_problem(1, 14, 32, 48, 64, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(C=p.cpg, K=p.kpg, stride=p.stride, W=p.W, **kw):
                self._check(p, c_tail=True, **kw)

    def test_c_mask(self):
        # C % 8 != 0 (the small-C stems): C 1..5 and 12 (two chunks), stride
        # 1 / 2 with both column layouts, the 7x7 stride-2 stem, a K tail, a W
        # tail, every staging group, the 16x16x32 atom (ck 32), bf16.
        cases = []
        for C in (1, 3, 4, 5, 12):
            cases.append((_problem(2, 12, 32, C, 64), {}))
            cases.append((_problem(1, 13, 32, C, 24, stride=2), dict(col_split=True)))
        cases.append((_problem(1, 21, 40, 3, 64, F=7, P=3, stride=2), {}))
        cases.append(
            (_problem(1, 20, 48, 3, 64, F=7, P=3, stride=2), dict(col_split=True))
        )
        cases.append((_problem(1, 15, 29, 3, 32, P=0, stride=2), dict(w_tail=True)))
        for g in (1, 2, 8):
            cases.append((_problem(1, 12, 32, 3, 64), dict(stage_group=g)))
        cases.append(
            (_problem(1, 12, 32, 3, 64), dict(atom="16x16x32", ck=32, stage_group=8))
        )
        cases.append((_problem(1, 14, 32, 4, 64, dtype="bf16"), {}))
        for p, kw in cases:
            with self.subTest(C=p.cpg, K=p.kpg, F=p.KH, stride=p.stride, W=p.W, **kw):
                self._check(p, **dict(_CM, **kw))

    def test_grouped(self):
        # groups > 1: per-group C 8 / 16 / 56 (c_tail), 32 / 64 / 128, 4
        # (c_mask), K tiles past kpg, stride 2 with both column layouts, a W
        # tail, the 32-wide k tile, bf16.
        cases = []
        for G, c in ((4, 8), (2, 16), (3, 56)):
            cases.append((_gproblem(2, 12, 32, G, c, c), dict(_GR, c_tail=True)))
            cases.append(
                (
                    _gproblem(1, 13, 32, G, c, c, stride=2),
                    dict(_GR, c_tail=True, col_split=True, tile_i=4, tile_j=16),
                )
            )
        for G, c in ((4, 32), (2, 64), (2, 128)):
            cases.append((_gproblem(2, 12, 32, G, c, c), dict(_GR, tile_k=32)))
            cases.append(
                (_gproblem(1, 13, 32, G, c, c, stride=2), dict(_GR, tile_k=32))
            )
        cases.append((_gproblem(1, 12, 32, 4, 32, 24), dict(_GR, tile_k=16)))
        cases.append(
            (
                _gproblem(2, 12, 32, 8, 4, 4),
                dict(_CM, tile_k=32, waves_m=1, waves_n=4, grouped=True),
            )
        )
        cases.append((_gproblem(1, 12, 14, 4, 32, 32), dict(_GR, w_tail=True)))
        cases.append(
            (_gproblem(1, 12, 28, 4, 56, 56), dict(_GR, w_tail=True, c_tail=True))
        )
        cases.append((_gproblem(1, 12, 32, 4, 32, 32, dtype="bf16"), _GR))
        for p, kw in cases:
            with self.subTest(G=p.groups, cpg=p.cpg, kpg=p.kpg, stride=p.stride, W=p.W):
                self._check(p, **kw)

    def test_knobs(self):
        """Every staging group, both atom sizes, pads and the occupancy levers."""
        cases = []
        for stride in (1, 2):
            p = _problem(2, 24, 64, 64, 64, stride=stride)
            for g in (1, 2, 4, 8):
                cases.append((p, dict(stage_group=g)))
            cases.append((p, dict(atom="16x16x32", tile_j=32, waves_m=2, waves_n=2)))
            cases.append((p, dict(atom="16x16x16", ck=16)))
            cases.append((p, dict(tile_j=64, tile_i=2, waves_n=1, waves_m=2, ck=16)))
            cases.append((p, dict(lds_pad=0, lds_wpad=3)))
            cases.append((p, dict(waves_per_eu=2, pin_prefetch=True)))
        for p, kw in cases:
            with self.subTest(stride=p.stride, **kw):
                self._check(p, **kw)

    def test_one_binary_serves_every_shape(self):
        """The binary depends on N/H/W/C/K only through kernargs."""
        from rocke import compile_kernel

        for stride in (1, 2):
            spec0 = _spec(_problem(1, 16, 32, 64, 64, stride=stride))
            art = compile_kernel(
                build_direct_conv_nchw_fwd(spec0, GPU_ARCH), arch=GPU_ARCH
            )
            for N, H, W, C, K in [(2, 32, 32, 128, 64), (1, 17, 48, 64, 128)]:
                case = replace(spec0, problem=_problem(N, H, W, C, K, stride=stride))
                with self.subTest(stride=stride, shape=(N, H, W, C, K)):
                    ok, rel = run_fwd_nchw_spec(GPU_ARCH, case, artifact=art)
                    self.assertTrue(ok, f"rel_err {rel:.3e}")

    def test_dgrad_kernel_as_stride1_forward(self):
        """The native dgrad kernel computes a stride-1 forward conv given the
        flipped, transposed weights and pad ``KH-1-PAD``."""
        from kernels.common.conv_direct_nchw_dgrad import (
            DirectNchwDgradSpec,
            build_direct_conv_nchw_dgrad,
        )
        from rocke import compile_kernel

        for dtype in ("fp16", "bf16"):
            for N, H, W, C, K, F, P in [
                (1, 16, 32, 64, 64, 3, 1),
                (2, 20, 40, 64, 96, 3, 1),
                (1, 16, 32, 64, 32, 5, 2),
            ]:
                p = _problem(N, H, W, C, K, F=F, P=P, dtype=dtype)
                dp = dgrad_as_fwd_problem(p)
                spec = DirectNchwDgradSpec(
                    problem=dp, tile_i=8, tile_j=32, tile_c=64, ck=32, stage_group=4
                )
                art = compile_kernel(
                    build_direct_conv_nchw_dgrad(spec, GPU_ARCH), arch=GPU_ARCH
                )
                X, Wk, ref = _data(p)
                a_bytes, d_bytes = nchw_operand_bytes(spec, dp)
                check_nchw_launch(spec, dp, a_bytes=a_bytes, d_bytes=d_bytes)
                out = _launch(
                    art,
                    dp,
                    spec.threads_per_block,
                    spec.grid(),
                    X,
                    dgrad_as_fwd_weights(Wk),
                    (p.N, p.total_k, p.Ho, p.Wo),
                )
                ok, rel = _rel(out, ref, dtype)
                with self.subTest(dtype=dtype, shape=(N, H, W, C, K, F, P)):
                    self.assertTrue(ok, f"rel_err {rel:.3e}")


# ---- Knob coverage on silicon (numpy reference, no torch) ------------------


def _knob_gpu_skip_reason() -> str:
    if not GPU_ARCH:
        return "no ROCm GPU detected (gfx950 GPU runner)"
    if GPU_ARCH != "gfx950":
        return (
            f"AOT knob rows target gfx950, device is {GPU_ARCH!r} (gfx950 GPU runner)"
        )
    return ""


_KNOB_GPU_SKIP = _knob_gpu_skip_reason()


def _np_data(p: DirectConvProblem, seed: int = 0):
    """X (NCHW), W (KCYX) device bit patterns and the fp32 reference Y."""
    import numpy as np
    from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16

    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, (p.N, p.total_c, p.H, p.W)).astype(np.float32)
    w = rng.uniform(-1.0, 1.0, (p.total_k, p.total_c, p.KH, p.KW)).astype(np.float32)
    if p.dtype == "bf16":
        xd, wd = f32_to_bf16(x), f32_to_bf16(w)
        x, w = bf16_to_f32(xd), bf16_to_f32(wd)
    else:
        xd, wd = x.astype(np.float16), w.astype(np.float16)
        x, w = xd.astype(np.float32), wd.astype(np.float32)
    S, P = p.stride, p.PAD
    xp = np.pad(x, ((0, 0), (0, 0), (P, P), (P, P)))
    ref = np.zeros((p.N, p.total_k, p.Ho, p.Wo), np.float32)
    for r in range(p.KH):
        for c in range(p.KW):
            win = xp[:, :, r : r + S * p.Ho : S, c : c + S * p.Wo : S]
            ref += np.einsum("nchw,kc->nkhw", win, w[:, :, r, c], optimize=True)
    # The kernel reads weights as [K][KH][KW][C].
    wk = np.ascontiguousarray(wd.transpose(0, 2, 3, 1))
    return np.ascontiguousarray(xd), wk, ref


def _np_to_f32(a, dtype):
    import numpy as np
    from rocke.numeric.bf16 import bf16_to_f32

    return bf16_to_f32(a) if dtype == "bf16" else a.astype(np.float32)


def run_fwd_nchw_np(arch: str, spec: DirectNchwFwdSpec):
    """Compile, launch (plus the split-C fold) and check one spec against a
    numpy reference; returns ``(ok, rel_err)``."""
    import numpy as np
    from kernels.common.conv_abi import conv_direct_args_signature
    from kernels.common.conv_args import ConvArgs
    from kernels.conv.direct_variants import (
        DIRECT_SPLIT_REDUCE,
        make_direct_spec,
        select_direct_kernel_builder,
    )
    from rocke import compile_kernel
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    p = spec.problem
    ok, why = is_valid_direct_nchw_fwd_spec(spec, arch=arch)
    if not ok:
        raise AssertionError(f"invalid spec {spec.kernel_name()}: {why}")
    xd, wk, ref = _np_data(p)
    y = np.full((p.N, p.total_k, p.Ho, p.Wo), 0x7E00, np.uint16)  # NaN fill
    if p.dtype == "fp16":
        y = y.view(np.float16)
    sig = conv_direct_args_signature(p.dtype)

    def u8(a):
        return (ctypes.c_uint8 * a.nbytes).from_address(a.ctypes.data)

    steps = [(build_direct_conv_nchw_fwd(spec, arch=arch), spec.grid(), None)]
    ws_bytes = spec.workspace_bytes if spec.split_c > 1 else 0
    if ws_bytes:
        flat = spec.fold_problem()
        red = make_direct_spec(DIRECT_SPLIT_REDUCE, flat, {"split_c": spec.split_c})
        steps.append(
            (
                select_direct_kernel_builder(DIRECT_SPLIT_REDUCE, red, arch),
                red.grid(flat),
                (flat, red.threads),
            )
        )
    rt = Runtime()
    bx, bw, by = (rt.alloc(a.nbytes) for a in (xd, wk, y))
    bws = rt.alloc(ws_bytes) if ws_bytes else 0
    try:
        rt.memcpy_h2d(bx, u8(xd), xd.nbytes)
        rt.memcpy_h2d(bw, u8(wk), wk.nbytes)
        rt.memcpy_h2d(by, u8(y), y.nbytes)
        for i, (kdef, grid, fold) in enumerate(steps):
            art = compile_kernel(kdef, arch=arch)
            kl = KernelLauncher(
                hsaco=art.hsaco, kernel_name=art.kernel_name, signature=sig
            )
            if fold is None:
                d, d_bytes = (bws, ws_bytes) if ws_bytes else (by, y.nbytes)
                vals = ConvArgs.from_problem(p).to_launch_values(
                    int(bx), int(bw), int(d), xd.nbytes, wk.nbytes, d_bytes
                )
                block = spec.threads_per_block
            else:
                vals = ConvArgs.from_problem(fold[0]).to_launch_values(
                    int(bws), int(bw), int(by), ws_bytes, wk.nbytes, y.nbytes
                )
                block = fold[1]
            kl(vals, config=LaunchConfig(grid=grid, block=(block, 1, 1), fence=True))
        rt.memcpy_d2h(u8(y), by, y.nbytes)
    finally:
        for buf in (bx, bw, by) + ((bws,) if bws else ()):
            rt.free(buf)
        synchronize_and_release(0)
    out = _np_to_f32(y, p.dtype)
    if not np.isfinite(out).all():
        return False, float("inf")
    rel = float(np.abs(out - ref).max() / max(float(np.abs(ref).max()), 1.0))
    return rel < TOL[p.dtype], rel


def _knob_cases():
    """One AOT knob row per feature, with ``num_cus`` shrunk for the
    persistent rows so every workgroup walks several tiles."""
    picks = {}
    rows = [(1, k, 0) for k in nchw_fwd_knobs(1)]
    rows += [(2, k, 0) for k in nchw_fwd_knobs(2)]
    rows += [(1, k, kk) for kk in (3, 4) for k in nchw_fwd_knobs(1, kk)]
    for stride, knobs, kk in rows:
        feats = []
        if knobs.get("persist"):
            feats.append("persist_ep" if knobs.get("persist_ep") else "persist")
        if knobs.get("split_c", 1) > 1:
            feats.append(f"split_c{knobs['split_c']}")
        if knobs.get("smallk"):
            feats.append(f"smallk_k{kk}")
        if knobs.get("col_split"):
            feats.append("col_split")
        if knobs.get("load_spread") and knobs.get("commit_skew"):
            feats.append("spread_skew")
        for feat in feats:
            picks.setdefault(feat, (stride, knobs, kk))
    return sorted(picks.items())


@unittest.skipUnless(not _KNOB_GPU_SKIP, _KNOB_GPU_SKIP or "no GPU")
class TestFwdNchwKnobsGpu(unittest.TestCase):
    """AOT knob rows (persist, split-C + fold, small-K, col_split, load_spread
    with commit_skew) on silicon against a numpy reference."""

    def test_aot_knob_rows(self):
        cases = _knob_cases()
        self.assertGreaterEqual(len(cases), 6, [c[0] for c in cases])
        for feat, (stride, knobs, kk) in cases:
            knobs = dict(knobs)
            ck, sc = knobs.get("ck", 32), knobs.get("split_c", 1)
            C = max(2 * ck * sc, 64)  # >= 2 chunks per split
            K = kk or 96  # a partial k tile
            if knobs.get("persist"):
                knobs["num_cus"] = 8
            for dtype in ("fp16", "bf16"):
                p = _problem(2, 40, 72, C, K, stride=stride, dtype=dtype)
                spec = DirectNchwFwdSpec(problem=p, **knobs)
                with self.subTest(feat=feat, dtype=dtype):
                    ok, rel = run_fwd_nchw_np(GPU_ARCH, spec)
                    self.assertTrue(ok, f"{spec.kernel_name()}: rel_err {rel:.3e}")


if __name__ == "__main__":
    unittest.main()
