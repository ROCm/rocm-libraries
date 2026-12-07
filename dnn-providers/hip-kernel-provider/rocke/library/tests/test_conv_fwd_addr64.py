# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-side gates for forward ``addr64`` (large-tensor addressing).

No GPU and no comgr. ``addr64`` is threaded through ``ImplicitGemmConvSpec``,
``KernelIdentity`` (``kernel_name()`` / ``stable_hash()`` / ``label()``),
``kernels.common.conv_args.ConvArgs`` and ``kernels.common.conv_abi``. The
Python builder reads it (fwd, 2D, MFMA, non-split, non-grouped, non-merged,
non-pointwise, no chiplet swizzle only); every other combination, and every
other engine/direction, is refused -- one test per refusal below, so
disabling any single guard fails exactly one test instead of leaving the
whole file green.

Also carries the addr64 ABI tests that used to live in ``test_conv_abi.py``
(not enrolled in ``library/tests/ctest_lists.cmake``) -- they need no torch
or GPU either.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import pytest

from kernels.common.conv_abi import conv_arg_names, conv_args_signature


_A64_LAUNCH = dict(addr64=True, dtype_a="fp16", dtype_d="fp16")

# N=1, Hi=Wi=8192, C=64, 3x3 pad-1 filter: one A (and D) image is 2**32 fp16
# elements' worth of bytes -- past the i32 per-lane offset addr64 keeps.
_HUGE_IMAGE = dict(N=1, Hi=8192, Wi=8192, C=64, K=64, Y=3, X=3, pH=1, pW=1)


def _spec(**kw):
    from kernels.common._conv_implicit_gemm_common import ConvDataSpec, ConvProblem
    from kernels.common.conv_implicit_gemm import ImplicitGemmConvSpec

    base = dict(
        # Hi=Wi=15, sH=sW=2, pH=pW=1, Y=X=3 -> Ho=Wo=8, so Ho*Wo == tile_m
        # (64): every tile stays within one image regardless of N. Refusal
        # tests that are not about the image-boundary check itself use this
        # shape so they do not also trip it.
        problem=ConvProblem(
            N=2, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1
        ),
        data=ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16"),
        tile_m=64,
        tile_n=64,
        tile_k=64,
        warp_m=2,
        warp_n=2,
        warp_tile_m=32,
        warp_tile_n=32,
        warp_tile_k=16,
        wave_size=64,
        pipeline="mem",
        epilogue="cshuffle",
    )
    base.update(kw)
    return ImplicitGemmConvSpec(**base)


class TestFwdAddr64Gate(unittest.TestCase):
    def test_default_is_off_and_untagged(self):
        spec = _spec()
        self.assertFalse(spec.addr64)
        self.assertNotIn("a64", spec.kernel_name())
        self.assertTrue(replace(spec, addr64=True).kernel_name().endswith("_a64"))

    def test_in_scope_spec_is_accepted(self):
        """The happy path: Phase 1 slice A's scope, nothing else set."""
        replace(_spec(), addr64=True).validate()
        # Off is unaffected: the existing validator keeps passing.
        _spec().validate()

    def test_is_3d_is_refused(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(
            N=1,
            Di=8,
            Hi=15,
            Wi=15,
            C=64,
            K=64,
            Z=3,
            Y=3,
            X=3,
            sD=2,
            sH=2,
            sW=2,
            pD=1,
            pH=1,
            pW=1,
            dD=1,
        )
        with self.assertRaisesRegex(ValueError, "is_3d"):
            replace(_spec(problem=problem), addr64=True).validate()

    def test_split_k_is_refused(self):
        with self.assertRaisesRegex(ValueError, "split-K"):
            replace(_spec(), addr64=True, split_k=2).validate()

    def test_split_k_cluster_is_refused(self):
        with self.assertRaisesRegex(ValueError, "split-K"):
            replace(_spec(), addr64=True, split_k_cluster=2).validate()

    def test_group_merge_is_refused(self):
        with self.assertRaisesRegex(ValueError, "group_merge"):
            replace(_spec(), addr64=True, group_merge=2).validate()

    def test_grouped_conv_is_refused(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(
            N=2, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1, groups=2
        )
        with self.assertRaisesRegex(ValueError, "grouped"):
            replace(_spec(problem=problem), addr64=True).validate()

    def test_is_pointwise_is_refused(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(N=2, Hi=15, Wi=15, C=64, K=64, Y=1, X=1, pH=0, pW=0)
        with self.assertRaisesRegex(ValueError, "is_pointwise"):
            replace(_spec(problem=problem), addr64=True).validate()

    def test_chiplet_swizzle_is_refused(self):
        with self.assertRaisesRegex(ValueError, "chiplet_swizzle"):
            replace(_spec(), addr64=True, chiplet_swizzle=True).validate()

    def test_wavelet_pipeline_is_refused(self):
        with self.assertRaisesRegex(ValueError, "wavelet"):
            replace(_spec(), addr64=True, pipeline="wavelet").validate()

    def test_image_crossing_tile_is_refused(self):
        """N > 1 and Ho*Wo not a multiple of tile_m: a tile can cross from
        image n0 into n0+1, which make_a_descriptor_addr64 /
        make_d_descriptor_addr64 get wrong (see
        _conv_implicit_gemm_common.py)."""
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        self.assertEqual(problem.Ho * problem.Wo % 64, 4)  # not a multiple of tile_m
        with self.assertRaisesRegex(ValueError, "image boundary"):
            replace(_spec(problem=problem), addr64=True).validate()

    def test_image_crossing_tile_is_allowed_at_n_equals_1(self):
        """No n0+1 to cross into, so the shape need not be tile-aligned."""
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(N=1, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        self.assertEqual(problem.Ho * problem.Wo % 64, 4)
        replace(_spec(problem=problem), addr64=True).validate()

    def test_image_past_the_i32_offset_is_refused(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(**_HUGE_IMAGE)
        with self.assertRaisesRegex(ValueError, "below 2\\*\\*31 bytes"):
            replace(_spec(problem=problem), addr64=True).validate()

    def test_mfma_only_is_enforced_by_the_builder(self):
        """validate() cannot see the arch, so the WMMA refusal lives in the
        builder (see conv_implicit_gemm.py's _resolve_conv_op check)."""
        from kernels.common.conv_implicit_gemm import build_implicit_gemm_conv

        spec = replace(
            _spec(warp_tile_m=16, warp_tile_n=16, warp_tile_k=16, wave_size=32),
            addr64=True,
        )
        with self.assertRaisesRegex(ValueError, "MFMA"):
            build_implicit_gemm_conv(spec, arch="gfx1151")


class TestFwdAddr64ArgsAndAbi(unittest.TestCase):
    def test_direct_conv_has_no_addr64_variant(self):
        from kernels.common.conv_args import ConvArgs, ConvGeometry
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        geom = ConvGeometry.from_problem(
            ConvProblem(N=1, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        )
        args = ConvArgs(geom, direction="fwd", algorithm="direct")
        with self.assertRaisesRegex(ValueError, "addr64"):
            args.arg_names(addr64=True)

    def test_to_launch_values_rejects_split_k(self):
        from kernels.common.conv_args import ConvArgs
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(
            N=1, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1
        )
        args = ConvArgs.from_problem(problem, tile_m=64, tile_n=64)
        with self.assertRaisesRegex(ValueError, "addr64"):
            args.to_launch_values(0, 0, 0, 0, 0, 0, split_k=2, **_A64_LAUNCH)

    def test_to_launch_values_rejects_an_image_crossing_tile(self):
        from kernels.common.conv_args import ConvArgs
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        args = ConvArgs.from_problem(problem, tile_m=64, tile_n=64)
        with self.assertRaisesRegex(ValueError, "image boundary"):
            args.to_launch_values(0, 0, 0, 0, 0, 0, **_A64_LAUNCH)

    def test_to_launch_values_allows_an_image_crossing_tile_at_n_equals_1(self):
        from kernels.common.conv_args import ConvArgs
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(N=1, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        args = ConvArgs.from_problem(problem, tile_m=64, tile_n=64)
        args.to_launch_values(0, 0, 0, 0, 0, 0, **_A64_LAUNCH)


    def test_to_launch_values_needs_the_dtypes(self):
        from kernels.common.conv_args import ConvArgs
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        problem = ConvProblem(
            N=1, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1
        )
        args = ConvArgs.from_problem(problem, tile_m=64, tile_n=64)
        with self.assertRaisesRegex(ValueError, "dtype_a and dtype_d"):
            args.to_launch_values(0, 0, 0, 0, 0, 0, addr64=True)

    def test_to_launch_values_rejects_an_image_past_the_i32_offset(self):
        from kernels.common.conv_args import ConvArgs
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        args = ConvArgs.from_problem(
            ConvProblem(**_HUGE_IMAGE), tile_m=64, tile_n=64
        )
        with self.assertRaisesRegex(ValueError, "below 2\\*\\*31 bytes"):
            args.to_launch_values(0, 0, 0, 0, 0, 0, **_A64_LAUNCH)


class TestAddr64ProblemReason(unittest.TestCase):
    """The one predicate validate(), the launch and cache admission share."""

    @staticmethod
    def _reason(**kw):
        from kernels.common._conv_implicit_gemm_common import (
            addr64_problem_reason,
        )

        base = dict(
            N=2, Hi=8, Wi=8, C=64, Ho=8, Wo=8, K=64, tile_m=64,
            a_elem_bytes=2, d_elem_bytes=2,
        )  # fmt: skip
        base.update(kw)
        return addr64_problem_reason(**base)

    def test_aligned_shape_is_admitted(self):
        self.assertIsNone(self._reason())

    def test_crossing_tile_is_refused_unless_n_is_1(self):
        self.assertIn("image boundary", self._reason(Ho=9, Wo=9))
        self.assertIsNone(self._reason(N=1, Ho=9, Wo=9))

    def test_a_image_bytes_bound_is_exclusive_at_2_pow_31(self):
        # Hi*Wi*C*2 == 2**31 exactly: refused; one row fewer: admitted.
        self.assertIn("image of A", self._reason(Hi=8192, Wi=2048, C=64))
        self.assertIsNone(self._reason(Hi=8191, Wi=2048, C=64))

    def test_d_image_bytes_bound(self):
        self.assertIn(
            "image of D", self._reason(Ho=8192, Wo=2048, K=32, d_elem_bytes=4)
        )

    def test_non_integer_or_non_positive_inputs_are_refused(self):
        self.assertIn("integer tile_m", self._reason(tile_m=64.0))
        self.assertIn("integer N", self._reason(N=True))
        self.assertIn("tile_m > 0", self._reason(tile_m=0))


def _addr64_job(pipeline="mem", mma_family="mma"):
    from types import SimpleNamespace

    from kernels.conv.aot_jobs import _fwd_addr64_jobs

    geometry = (64, 64, 64, 2, 2, 32, pipeline, "cshuffle", SimpleNamespace(k=16))
    return list(
        _fwd_addr64_jobs(
            "gfx950", "fp16", "fp16", "fp16", "llvm22", 64, geometry, mma_family
        )
    )


class TestFwdAddr64CacheAdmission(unittest.TestCase):
    def _supports(self, problem):
        from kernels.conv.kernel_identity import identity_supports_problem

        (job,) = _addr64_job()
        self.assertTrue(job.identity.addr64)
        return identity_supports_problem(job.identity, problem, llvm_flavor="llvm22")

    def test_admits_an_aligned_shape(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        ok, why = self._supports(
            ConvProblem(N=2, Hi=15, Wi=15, C=64, K=64, Y=3, X=3, sH=2, sW=2, pH=1, pW=1)
        )
        self.assertTrue(ok, why)

    def test_refuses_an_image_crossing_tile(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        ok, why = self._supports(
            ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        )
        self.assertFalse(ok)
        self.assertIn("image boundary", why)

    def test_refuses_an_image_past_the_i32_offset(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        ok, why = self._supports(ConvProblem(**_HUGE_IMAGE))
        self.assertFalse(ok)
        self.assertIn("below 2**31 bytes", why)

    def test_addr64_is_a_capability_field(self):
        from kernels.conv.kernel_identity import IDENTITY_CAPABILITY_FIELDS

        self.assertIn("addr64", IDENTITY_CAPABILITY_FIELDS)
        self.assertIn("dtype_a", IDENTITY_CAPABILITY_FIELDS)


class TestFwdAddr64CppBackendRefused(unittest.TestCase):
    """engine_bridge refuses addr64 on the C++ engine (no mirror yet) instead
    of silently building the plain i32 kernel there."""

    def test_cpp_and_both_backends_are_refused(self):
        from kernels.conv.engine_bridge import lower_conv_implicit_gemm

        spec = replace(_spec(), addr64=True)
        for backend in ("cpp", "both"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(NotImplementedError, "C\\+\\+ engine"):
                    lower_conv_implicit_gemm(spec, arch="gfx950", backend=backend)


class TestFwdAddr64AotJobs(unittest.TestCase):
    def test_non_fwd_direction_is_refused(self):
        from kernels.conv.aot_jobs import _direction_jobs

        with self.assertRaisesRegex(ValueError, "forward-only"):
            _direction_jobs("wgrad", "gfx950", "fp16", None, (1,), 4, addr64=True)

    def test_excluded_geometry_yields_no_addr64_job(self):
        self.assertEqual(len(_addr64_job()), 1)
        self.assertEqual(_addr64_job(pipeline="compv3"), [])
        self.assertEqual(_addr64_job(mma_family="wmma"), [])


# ---------------------------------------------------------------------
# ABI (moved from test_conv_abi.py, which is not enrolled in CI)
# ---------------------------------------------------------------------


def test_fwd_addr64_abi_widens_only_the_n_facing_fields():
    """addr64: only the byte triple, ``p_M``, and the strides that
    multiply a possibly-huge leading coord widen to i64; every other
    field, and the field *order*, matches the i32 ABI exactly (minus the
    dropped ``m_`` magic pair)."""
    i32_names = conv_arg_names(direction="fwd")
    addr64_names = conv_arg_names(direction="fwd", addr64=True)

    i64_fields = {
        "A_bytes",
        "B_bytes",
        "D_bytes",
        "p_M",
        "p_A_stride_n",
        "p_B_stride_k",
        "p_D_stride_n",
    }
    got_i64 = {n for n, k in addr64_names if k == "i64"}
    assert got_i64 == i64_fields

    # Every other addr64 entry keeps its i32-ABI kind, and the m_ magic pair
    # is dropped but nothing else is reordered.
    i32_filtered = [(n, k) for n, k in i32_names if not n.startswith("p_magic_m_")]
    addr64_as_i32 = [(n, "i32" if n in i64_fields else k) for n, k in addr64_names]
    assert addr64_as_i32 == i32_filtered


def test_fwd_addr64_abi_rejects_split_k_and_3d():
    with pytest.raises(ValueError, match="split_k"):
        conv_arg_names(direction="fwd", addr64=True, two_stage=True)
    with pytest.raises(ValueError, match="is_3d"):
        conv_arg_names(direction="fwd", addr64=True, is_3d=True)
    with pytest.raises(ValueError, match="fwd-only"):
        conv_arg_names(direction="wgrad", addr64=True)


def test_fwd_addr64_signature_matches_arg_names():
    sig = conv_args_signature("fp16", addr64=True)
    assert [a["name"] for a in sig] == [
        n for n, _ in conv_arg_names(direction="fwd", addr64=True)
    ]
    by_name = {a["name"]: a for a in sig}
    assert by_name["A_bytes"]["type"] == "i64"
    assert by_name["A_bytes"]["size_bytes"] == 8
    assert by_name["p_A_stride_hi"]["type"] == "i32"
    assert by_name["p_A_stride_hi"]["size_bytes"] == 4


def test_i64_kernarg_kind_is_8_byte_aligned():
    """The ``"i64"`` ``ArgSpec`` kind (large-tensor ``addr64`` ABI) is now
    produced by the fwd addr64 arg-name list -- this pins the signature
    builder's handling of it in isolation regardless. Existing i32/pointer
    entries (the non-addr64 ABI) must be unaffected."""
    from kernels.common.conv_abi import _conv_signature

    sig = _conv_signature(
        [("A", "a"), ("A_bytes", "i64"), ("p_N", "i32")], "fp16", "fp16", "fp16"
    )
    assert [a["type"] for a in sig] == ["ptr<f16, global>", "i64", "i32"]
    assert [a["size_bytes"] for a in sig] == [8, 8, 4]
    # Every existing i32-only signature is unaffected by the new kind.
    assert all(
        a["type"] != "i64"
        for a in conv_args_signature("fp16", direction="fwd", is_3d=True)
    )


def test_emit_param_block_declares_an_i64_param():
    from rocke.core.ir import I64, IRBuilder
    from kernels.common._conv_implicit_gemm_common import emit_param_block

    b = IRBuilder("i64_param_block")
    out = emit_param_block(b, [("p_N", "i32"), ("total_bytes", "i64")])
    assert out["total_bytes"].type is I64
    assert [p.name for p in b.kernel.params] == ["p_N", "total_bytes"]


class TestKernelIdentityAddr64(unittest.TestCase):
    def _ident(self, **kw):
        from kernels.conv.kernel_identity import KernelIdentity

        base = dict(
            arch="gfx950",
            direction="fwd",
            algorithm="implicit_gemm",
            dtype_a="bf16",
            dtype_b="bf16",
            dtype_d="bf16",
            tile_m=64,
            tile_n=64,
            tile_k=64,
            warp_m=2,
            warp_n=2,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=16,
            pipeline="mem",
            epilogue="cshuffle",
            wave_size=64,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            llvm_flavor="llvm20",
        )
        base.update(kw)
        return KernelIdentity(**base)

    def test_off_keeps_the_historical_hash(self):
        import hashlib
        import json
        from dataclasses import asdict

        ident = self._ident()
        fields = asdict(ident)
        for name in (
            "prefetch_addr",
            "prefetch_global_regs",
            "ws_replicas",
            "uniform_k_decode",
            "patch",
            "tap_outer_k",
            "dy_halo",
            "dy_halo_setprio",
            "dy_halo_kouter_pad",
            "halo_max_wo",
            "split_k_cluster",
            "addr64",
        ):
            del fields[name]
        del fields["streamk"], fields["streamk_reduction"]
        legacy = hashlib.sha1(
            json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(ident.stable_hash(), legacy)

    def test_on_is_a_distinct_identity_and_round_trips(self):
        off = self._ident()
        on = self._ident(addr64=True)
        self.assertNotEqual(on.stable_hash(), off.stable_hash())
        self.assertIn("a64", on.label())
        from kernels.conv.kernel_identity import KernelIdentity

        self.assertEqual(KernelIdentity.from_label(on.label()), on)


if __name__ == "__main__":
    unittest.main(verbosity=2)
