# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Numeric correctness tests for the conv backward-data (dgrad) implicit-GEMM kernel.

Builds dgrad kernels on the running GPU and compares each output against a
float64 data-gradient reference of the stored inputs
(``builders.common.conv_reference.conv_dgrad_reference``).
``TestConvDgradCorrectness`` checks, per problem, the first sweep candidates of
each pipeline and epilogue class of a pinned sample of the dgrad sweep
(``_conv_dgrad_sweep_sample``) against the sweep's ``--verify`` bound, and
``TestConvDgradCorrectnessFullSample`` (exhaustive, scheduled CI) every
candidate of the sample; the other classes build the kernels they name.
Covers:

  - stride=1 (direct-store epilogue, no atomics)
  - stride=2 (tilde-decomposition, atomic epilogue)
  - split_k > 1 (atomic epilogue)
  - pointwise 1x1/stride1/pad0 (flat-offset fast path, no tilde decomposition)
  - bf16 and fp32 data types
  - gfx1151 / gfx1201 via WMMA candidates
  - gfx1250 via WMMA wavelet pipeline (stride=1 mem + stride>1 / split_k wavelet)

Requires a ROCm GPU (skip otherwise).

Run, from rocke/library:
  PYTHONPATH=../platform/python:. python -m pytest \
    tests/test_conv_dgrad_correctness.py
"""

from __future__ import annotations

import dataclasses
import multiprocessing
import os
import re
import time
import unittest
from concurrent.futures import (
    BrokenExecutor,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
)
from unittest import mock

import numpy as np
import pytest
from rocke import compile_kernel
from rocke.numeric import storage
from rocke.runtime.hip_module import get_device_arch
from rocke.tests.host_cpus import available_cpus
from rocke.tests.lanes import arch_skip_reason

from benchmarks.common import conv_fill
from benchmarks.common.benchmark_implicit_gemm_conv import (
    compile_dgrad_sweep_candidate,
    dgrad_sweep_grid,
    sample_combos,
    verify_verdict,
)
from builders.common.conv_reference import (
    conv_dgrad_reference,
    tf32_reference_inputs,
    tf32_reference_tol,
)
from kernels.common.conv_implicit_gemm import ConvProblem
from kernels.common.conv_implicit_gemm_dgrad import build_implicit_gemm_conv_dgrad

from ._conv_dgrad_sweep_sample import (
    CLASS_SAMPLE_SIZE,
    SWEEP_SAMPLE_FRACTION,
    SWEEP_SAMPLE_SEED,
    SWEEP_SAMPLE_TILINGS,
    ClassSample,
    every_candidate,
    first_candidates_per_class,
    sweep_sample,
)

ARCH = get_device_arch(0)

_MFMA_ARCHES = ("gfx90a", "gfx942", "gfx950")
_WMMA_ARCHES = ("gfx1151", "gfx1201")
_WMMA_WAVELET_ARCHES = ("gfx1250",)
_SUPPORTED_ARCHES = _MFMA_ARCHES + _WMMA_ARCHES + _WMMA_WAVELET_ARCHES

_SKIP_REASON = (
    f"needs a supported ROCm GPU ({', '.join(_SUPPORTED_ARCHES)}); "
    f"detected arch={ARCH!r}"
)

#: Most worker processes the sample compiles in: each worker holds its own
#: imports and COMGR in memory.
_MAX_SAMPLE_COMPILE_WORKERS = 32
#: The share of the pinned sample that must be sweep candidates for a problem.
#: Over this class's problems, gfx942, gfx950 and gfx90a keep at least 45 % of
#: the sample, gfx1151 and gfx1201 at least 17 %, and gfx1250 at least 12 %
#: (counted with ``build_dgrad_sweep_kernel``, no compile). A floor below all of
#: them still fails a change that silently drops most of the sample.
_MIN_CANDIDATE_SHARE = 0.1
#: The fewest (pipeline, epilogue) classes the class sample must check for a
#: problem. Over this class's problems the sample has candidates in 8 of the 10
#: classes on gfx90a, gfx942 and gfx950, and in 4 on gfx1151, gfx1201 and
#: gfx1250 (counted with ``build_dgrad_sweep_kernel``, no compile). A floor below
#: all of them still fails a change that silently drops most classes.
_MIN_CHECKED_CLASSES = 3


# Each test below declares its rough gfx942 CI seconds for the class sample, so
# the CI shards and their workers share these heavy keys
# (rocke.tests.ctest_shard).
@unittest.skipUnless(ARCH in _SUPPORTED_ARCHES, _SKIP_REASON)
class TestConvDgradCorrectness(unittest.TestCase):
    """The first sweep candidates of each pipeline and epilogue class compute
    the right dX.

    For each problem, the first ``CLASS_SAMPLE_SIZE`` tile configurations of
    each (pipeline, epilogue) class of ``SWEEP_SAMPLE_TILINGS``, in its draw
    order, that are sweep candidates with the test's split-K mode
    (:func:`first_candidates_per_class`) are built and compiled in worker
    processes (:func:`compile_dgrad_sweep_candidate`), launched here, and must
    pass the sweep's ``--verify`` (:func:`verify_verdict`). A kernel that
    stores its output is launched on poisoned output, an atomic (split-K) one
    on zeroed output. A build or compile that raises fails the test, and so
    does a problem for which fewer than ``_MIN_CHECKED_CLASSES`` classes have a
    candidate. ``TestConvDgradCorrectnessFullSample`` checks every candidate of
    the sample.
    """

    @classmethod
    def _start_compile_pool(cls):
        # One pool for the class: its workers import the kernel modules once.
        cls._compile_pool = ProcessPoolExecutor(
            max_workers=min(available_cpus(), _MAX_SAMPLE_COMPILE_WORKERS),
            mp_context=multiprocessing.get_context("spawn"),
        )

    @classmethod
    def setUpClass(cls):
        cls._start_compile_pool()

    @classmethod
    def tearDownClass(cls):
        cls._compile_pool.shutdown(cancel_futures=True)

    def _submitter(self, problem: ConvProblem, dtype: str):
        """``submit(combo)``: start compiling ``combo``'s sweep candidate for
        ``problem`` in ``dtype`` in the pool."""

        def submit(combo):
            return self._compile_pool.submit(
                compile_dgrad_sweep_candidate,
                combo,
                problem=problem,
                dtype=dtype,
                arch=ARCH,
            )

        return submit

    def _compile_sample(
        self, combos: list, problem: ConvProblem, dtype: str
    ) -> ClassSample:
        """Build and compile what this class checks of ``combos`` for
        ``problem`` in ``dtype``: the first candidates of each class."""
        return first_candidates_per_class(
            combos, CLASS_SAMPLE_SIZE, self._submitter(problem, dtype)
        )

    def _assert_enough_checked(
        self, checked: list, combos: list, case: str, counts: str
    ) -> None:
        """Fail when ``checked``, the (combo, candidate) pairs checked of
        ``combos``, cover fewer classes than ``_MIN_CHECKED_CLASSES``."""
        classes = {(combo.pipeline, combo.epilogue) for combo, _ in checked}
        self.assertGreaterEqual(
            len(classes),
            _MIN_CHECKED_CLASSES,
            f"too few sampled dgrad classes for {case}: {counts}, "
            f"{len(classes)} classes",
        )

    def _verify(self, dtype: str, problem: ConvProblem, *, split_k: int) -> None:
        """Check the sample's candidates for ``problem`` in ``dtype``;
        ``split_k`` is 1, or -1 for the split-K resolver's pick."""
        combos = sweep_sample(split_k)
        grad_output, weights = _dgrad_inputs(problem, dtype)
        ref = _dgrad_reference(problem, dtype)
        try:
            sample = self._compile_sample(combos, problem, dtype)
        except BrokenExecutor as error:
            # A worker died (a crash, out of memory): give the next test a
            # working pool.
            self._compile_pool.shutdown(wait=False, cancel_futures=True)
            type(self)._start_compile_pool()
            self.fail(f"the compile pool died: {error!r}")
        failures = list(sample.failures)
        for _, (spec, artifact) in sample.checked:
            got = _dgrad_launch(
                spec,
                dtype,
                grad_output,
                weights,
                hsaco=artifact.hsaco,
                kernel_name=artifact.kernel_name,
                poison=True,
            )
            passed, error = verify_verdict(
                got,
                ref,
                compute_dtype=dtype,
                arch=ARCH,
                ref_floor=conv_fill.ref_floor("dgrad"),
            )
            if not passed:
                failures.append(f"{artifact.kernel_name}: rel_err={error:.2e}")
        case = f"{dtype} {problem.short()} split_k={split_k} on {ARCH}"
        counts = (
            f"of {len(combos)} sampled, {len(sample.checked)} checked, "
            f"{sample.not_candidates} tried that are not sweep candidates, "
            f"{len(failures)} failed"
        )
        if failures:
            self.fail(
                f"{len(failures)} sampled dgrad candidates failed for {case} "
                f"({counts}):\n" + "\n".join(failures)
            )
        self._assert_enough_checked(sample.checked, combos, case, counts)

    # ---- stride=1 (direct store, no atomics) ---------------------------------

    @pytest.mark.rocke_shard_cost(1)
    def test_fp16_stride1(self):
        """fp16 dgrad, stride=1 — single sub-GEMM, direct-store epilogue."""
        self._verify(
            "fp16",
            ConvProblem(N=4, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(1)
    def test_bf16_stride1(self):
        """bf16 dgrad, stride=1."""
        self._verify(
            "bf16",
            ConvProblem(N=4, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(1)
    def test_fp32_stride1(self):
        """fp32 dgrad, stride=1."""
        if ARCH not in _MFMA_ARCHES:
            self.skipTest(f"fp32 dgrad candidates require MFMA; running on {ARCH}")
        self._verify(
            "fp32",
            ConvProblem(N=2, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1),
            split_k=1,
        )

    # ---- pointwise 1x1 (flat-offset fast path) -------------------------------

    @pytest.mark.rocke_shard_cost(1)
    def test_fp16_pointwise_1x1(self):
        """fp16 dgrad, 1x1/stride1/pad0 ungrouped — the flat-offset fast path.

        dy_descriptor/w_descriptor take a separate branch when
        ``p.is_pointwise and not grouped``: the tilde decomposition is skipped
        and the offsets collapse to ``m_sub*K + k_sub`` and ``k_sub*C + c_val``.
        The emitter parity config only byte-compares the Python and C++
        emitters, so a shared wrong offset would pass there; this is the
        reference-based check, and the offset arithmetic is what it pins down.

        N*Ho*Wo == 98 and gemm_k == K == 48 are each short of the widest
        candidate tile, so the last M and K tiles are partial and the tail lanes
        do take the branch.  What that deliberately does NOT buy is coverage of
        the branch's validity predicate: on a pointwise shape the offset is a
        flat index, so an out-of-range m_sub lands past the end of dY and an
        out-of-range k_sub lands past the end of W, and the descriptor's OOB
        clamp (see the dg_K_padded note in conv_implicit_gemm_dgrad) has already
        zeroed those lanes.  Deleting either clause leaves this test green.  Do
        not widen the dims hoping to change that — the redundancy is structural,
        not a property of these particular numbers.
        """
        self._verify(
            "fp16",
            ConvProblem(N=2, Hi=7, Wi=7, C=64, K=48, Y=1, X=1, pH=0, pW=0),
            split_k=1,
        )

    # ---- stride=2 (tilde decomposition, atomic epilogue) ---------------------

    @pytest.mark.rocke_shard_cost(2)
    def test_fp16_stride2(self):
        """fp16 dgrad, stride=2 — tilde decomposition with atomic epilogue."""
        if ARCH not in _MFMA_ARCHES + _WMMA_WAVELET_ARCHES:
            self.skipTest(
                f"stride>1 dgrad requires atomic-add or wavelet pipeline; running on {ARCH}"
            )
        self._verify(
            "fp16",
            ConvProblem(
                N=2, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1, sH=2, sW=2
            ),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(2)
    def test_bf16_stride2(self):
        """bf16 dgrad, stride=2."""
        if ARCH not in _MFMA_ARCHES + _WMMA_WAVELET_ARCHES:
            self.skipTest(
                f"stride>1 dgrad requires atomic-add or wavelet pipeline; running on {ARCH}"
            )
        self._verify(
            "bf16",
            ConvProblem(
                N=2, Hi=16, Wi=16, C=32, K=32, Y=3, X=3, pH=1, pW=1, sH=2, sW=2
            ),
            split_k=1,
        )

    # ---- 1x1 stride 2: the kernel zeroes dX's odd residues ------------------

    def _verify_dx_zero_fill(self, dtype: str, problem=None) -> None:
        """A 1x1 filter at stride 2 writes only the even (hi, wi) pixels of dX;
        the kernel stores the zeros of the three odd residues of its own tile
        itself (dgrad_fuses_dx_zero_fill: no memset in the plan). dX is
        poisoned, so a residue the kernel leaves unwritten fails (and one it
        stores past an odd Hi / Wi lands in the next row or image)."""
        if ARCH not in _MFMA_ARCHES:
            self.skipTest(
                f"the dX zero fill is the non-wavelet MFMA dgrad's; on {ARCH}"
            )
        from kernels.common.conv_implicit_gemm_dgrad import dgrad_fuses_dx_zero_fill

        if problem is None:
            problem = ConvProblem(N=2, Hi=16, Wi=14, C=32, K=48, Y=1, X=1, sH=2, sW=2)
        assert dgrad_fuses_dx_zero_fill(problem, dtype_d=dtype)
        self._verify(dtype, problem, split_k=1)

    @pytest.mark.rocke_shard_cost(1)
    def test_fp16_1x1_stride2_zero_fill(self):
        self._verify_dx_zero_fill("fp16")

    @pytest.mark.rocke_shard_cost(1)
    def test_bf16_1x1_stride2_zero_fill(self):
        self._verify_dx_zero_fill("bf16")

    @pytest.mark.rocke_shard_cost(1)
    def test_bf16_1x1_stride2_zero_fill_odd_extent(self):
        # Odd Hi and Wi: the last row's and column's odd residues are past dX.
        self._verify_dx_zero_fill(
            "bf16",
            ConvProblem(N=3, Hi=15, Wi=13, C=32, K=48, Y=1, X=1, sH=2, sW=2),
        )

    @pytest.mark.rocke_shard_cost(1)
    def test_fp16_1x1_stride2_zero_fill_grouped(self):
        self._verify_dx_zero_fill(
            "fp16",
            ConvProblem(N=2, Hi=14, Wi=11, C=64, K=96, Y=1, X=1, sH=2, sW=2, groups=2),
        )

    @pytest.mark.rocke_shard_cost(4)
    def test_bf16_patch_embedding_stride16(self):
        """bf16 dgrad of a 16x16 / stride-16 patch embedding.

        Its tilde decomposition has 16*16 = 256 sub-GEMMs, more than the 64 a
        kernel used to dispatch over: the CTA's search over the records runs
        as many steps as their count needs.
        """
        if ARCH not in _MFMA_ARCHES + _WMMA_WAVELET_ARCHES:
            self.skipTest(
                f"stride>1 dgrad requires atomic-add or wavelet pipeline; running on {ARCH}"
            )
        self._verify(
            "bf16",
            ConvProblem(
                N=2, Hi=32, Wi=32, C=3, K=32, Y=16, X=16, pH=0, pW=0, sH=16, sW=16
            ),
            split_k=1,
        )

    # ---- split_k > 1 (atomic epilogue) ---------------------------------------

    @pytest.mark.rocke_shard_cost(5)
    def test_fp16_split_k(self):
        """fp16 dgrad, split_k auto-selected — exercises atomic reduction path."""
        if ARCH not in _MFMA_ARCHES + _WMMA_WAVELET_ARCHES:
            self.skipTest(
                f"split_k dgrad requires atomic-add or wavelet pipeline; running on {ARCH}"
            )
        self._verify(
            "fp16",
            ConvProblem(N=4, Hi=28, Wi=28, C=64, K=128, Y=3, X=3, pH=1, pW=1),
            split_k=-1,
        )

    # ---- larger realistic shape ----------------------------------------------

    @pytest.mark.rocke_shard_cost(6)
    def test_fp16_resnet_shape(self):
        """fp16 dgrad, ResNet-style shape N8 H56 W56 C64 K64 R3 S3."""
        self._verify(
            "fp16",
            ConvProblem(N=8, Hi=56, Wi=56, C=64, K=64, Y=3, X=3, pH=1, pW=1),
            split_k=-1,
        )

    # ---- grouped (grid-per-group on blockIdx.y) ------------------------------

    @pytest.mark.rocke_shard_cost(1)
    def test_fp16_grouped_stride1(self):
        """fp16 grouped dgrad, groups=4 (cpg=kpg=16), stride=1 direct store."""
        self._verify(
            "fp16",
            ConvProblem(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(1)
    def test_bf16_grouped_stride1(self):
        """bf16 grouped dgrad, groups=4, stride=1."""
        self._verify(
            "bf16",
            ConvProblem(N=2, Hi=16, Wi=16, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=4),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(3)
    def test_fp16_grouped_stride2(self):
        """fp16 grouped dgrad, groups=4, stride=2 — tilde decomposition path."""
        if ARCH not in _MFMA_ARCHES:
            self.skipTest(f"stride>1 dgrad requires CDNA atomic-add; running on {ARCH}")
        self._verify(
            "fp16",
            ConvProblem(
                N=2,
                Hi=16,
                Wi=16,
                C=64,
                K=64,
                Y=3,
                X=3,
                pH=1,
                pW=1,
                sH=2,
                sW=2,
                groups=4,
            ),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(2)
    def test_fp16_grouped_odd_kpg(self):
        """Non-power-of-two kpg (C=K=48, groups=8 -> cpg=kpg=6): guards against
        the k_sub decode-divisor trap (must divide by kpg, not total K)."""
        self._verify(
            "fp16",
            ConvProblem(N=2, Hi=16, Wi=16, C=48, K=48, Y=3, X=3, pH=1, pW=1, groups=8),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(5)
    def test_fp16_grouped_split_k(self):
        """fp16 grouped dgrad with split_k>1 — group on y, split_k on z compose;
        even cpg (=16) keeps the packed <2 x f16> atomic pairs in-group."""
        if ARCH not in _MFMA_ARCHES:
            self.skipTest(f"split_k dgrad requires CDNA atomic-add; running on {ARCH}")
        self._verify(
            "fp16",
            ConvProblem(N=4, Hi=28, Wi=28, C=64, K=128, Y=3, X=3, pH=1, pW=1, groups=4),
            split_k=-1,
        )

    @pytest.mark.rocke_shard_cost(4)
    def test_bf16_depthwise_large_filter(self):
        """Depthwise (cpg=kpg=1) dgrad: a one-column GEMM per group, every
        operand scalar. A tall, asymmetric filter with per-axis "same"
        padding pins the separate Y/X and pH/pW decode."""
        self._verify(
            "bf16",
            ConvProblem(
                N=2, Hi=14, Wi=14, C=32, K=32, Y=11, X=3, pH=5, pW=1, groups=32
            ),
            split_k=1,
        )

    @pytest.mark.rocke_shard_cost(5)
    def test_fp16_depthwise_stride2(self):
        """Depthwise dgrad on the stride-2 tilde decomposition path."""
        if ARCH not in _MFMA_ARCHES:
            self.skipTest(f"stride>1 dgrad requires CDNA atomic-add; running on {ARCH}")
        self._verify(
            "fp16",
            ConvProblem(
                N=2,
                Hi=15,
                Wi=13,
                C=64,
                K=64,
                Y=5,
                X=3,
                pH=2,
                pW=0,
                sH=2,
                sW=2,
                groups=64,
            ),
            split_k=1,
        )


@pytest.mark.exhaustive
class TestConvDgradCorrectnessFullSample(TestConvDgradCorrectness):
    """Every candidate of the sampled dgrad sweep computes the right dX.

    The problems and checks of ``TestConvDgradCorrectness``, for every tile
    configuration of ``SWEEP_SAMPLE_TILINGS`` that is a sweep candidate
    (:func:`every_candidate`); a problem fails when fewer than
    ``_MIN_CANDIDATE_SHARE`` of the sample are candidates. Scheduled CI only:
    its tests inherit the class sample's shard costs, an underestimate here.
    """

    def _compile_sample(
        self, combos: list, problem: ConvProblem, dtype: str
    ) -> ClassSample:
        return every_candidate(combos, self._submitter(problem, dtype))

    def _assert_enough_checked(
        self, checked: list, combos: list, case: str, counts: str
    ) -> None:
        self.assertGreaterEqual(
            len(checked),
            _MIN_CANDIDATE_SHARE * len(combos),
            f"too few sampled dgrad candidates for {case}: {counts}",
        )


def _count_vector_buffer_loads(ll: str) -> int:
    """Number of vector-typed raw buffer loads in the lowered IR (dY free axis)."""
    return len(re.findall(r"amdgcn\.raw\.(?:ptr\.)?buffer\.load\.v\d+\w+", ll))


class TestConvDgradGfx1250Emit(unittest.TestCase):
    """gfx1250 (wave32 WMMA 16x16x32) grouped dgrad -- CPU-only emit check.

    Builds the kernel and lowers it with the *Python* engine (no GPU / comgr),
    so it runs in every CI lane including GPU-less ones.  A ROCKE_BACKEND=both
    dual-engine assertion is NOT available for dgrad: its weight (B) load is
    always scalar and emits the generic ``tile.buffer_load`` op, which the C++
    ``lower_serialized_ir`` does not implement (a pre-existing gap, independent
    of grouping -- it affects groups=1 dgrad too).  Numeric correctness of
    grouped dgrad is validated on gfx942/gfx950 above; this guards that the
    gfx1250 16x16x32 WMMA path builds and vectorises the dY loads.
    """

    def _lower_gfx1250_kouter(self, dtype: str) -> str:
        """Lower a K-outer (transpose-read) gfx1250 dgrad kernel, CPU-only."""
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            build_implicit_gemm_conv_dgrad,
            is_valid_dgrad_spec,
        )

        p = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=1)
        spec = DgradConvSpec(
            problem=p,
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=32,
            tile_n=32,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="mem",
            epilogue="default",
            lds_k_outer=True,
        )
        ok, why = is_valid_dgrad_spec(spec, "gfx1250")
        self.assertTrue(ok, f"gfx1250 K-outer dgrad spec unexpectedly invalid: {why}")
        kernel = build_implicit_gemm_conv_dgrad(spec, arch="gfx1250")
        return _lower_kernel_to_llvm_python(kernel, arch="gfx1250")

    def test_gfx1250_kouter_rejects_wavelet_pipeline(self):
        """wavelet + lds_k_outer must be rejected, not silently miscompiled.

        build_wavelet_loaders pins the B tile to (block_n, block_k) and takes
        the unswapped descriptor, so it writes the tile M-outer while the
        compute phase reads it through _tr_frag. The allocation is K-outer, so
        the row stride is wrong for every element and the store runs past
        B_smem whenever tile_n > tile_k. Confirmed numerically wrong on
        gfx1250 before the gate went in, and the K-outer A/B pins
        pipeline="mem", so nothing else covers this pair.
        """
        import dataclasses

        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        p = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=1)
        base = DgradConvSpec(
            problem=p,
            data=ConvDataSpec(dtype_a="bf16", dtype_b="bf16", dtype_d="bf16"),
            tile_m=32,
            tile_n=32,
            tile_k=32,
            warp_m=1,
            warp_n=1,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="mem",
            epilogue="cshuffle",
            lds_k_outer=True,
        )
        # mem + K-outer is the supported pair and must stay valid.
        ok, why = is_valid_dgrad_spec(base, "gfx1250")
        self.assertTrue(ok, f"mem + lds_k_outer should be valid: {why}")

        wavelet = dataclasses.replace(base, pipeline="wavelet")
        ok, why = is_valid_dgrad_spec(wavelet, "gfx1250")
        self.assertFalse(ok, "wavelet + lds_k_outer must be rejected")
        self.assertIn("wavelet", why)
        with self.assertRaises(ValueError):
            wavelet.validate()

        # And the selection policy must never hand out the broken pair.
        common = dict(
            arch="gfx1250", dtype_b="bf16", warp_tile_n=16, cpg=64, wave_size=32
        )
        self.assertTrue(DgradConvSpec.default_lds_k_outer(pipeline="mem", **common))
        self.assertFalse(
            DgradConvSpec.default_lds_k_outer(pipeline="wavelet", **common),
            "default_lds_k_outer must fall back to M-outer under wavelet",
        )

    def test_gfx1250_kouter_emits_ds_load_tr16_b128(self):
        """The K-outer B fetch must lower to ds_load_tr16_b128 of <8 x T>.

        Guards the wave32 transpose-read on GPU-less CI. The 16x16x32 atom has
        b_frag_len == 16 and the intrinsic returns 8 per lane, so the fragment is
        exactly **two** reads -- a count of 1 would mean half the K range is
        never fetched, and 4 would mean someone assumed the 4-element
        ds_read_tr16_b64 shape.
        """
        for dtype, vec in (("bf16", "<8 x bfloat>"), ("fp16", "<8 x half>")):
            with self.subTest(dtype=dtype):
                ll = self._lower_gfx1250_kouter(dtype)
                suffix = "v8bf16" if dtype == "bf16" else "v8f16"
                intrinsic = f"llvm.amdgcn.ds.load.tr16.b128.{suffix}"
                self.assertIn(
                    intrinsic,
                    ll,
                    f"expected the gfx1250 wide transpose-LDS read for {dtype}",
                )
                calls = re.findall(rf"call\s+[^\n]*@{re.escape(intrinsic)}\(", ll)
                self.assertEqual(
                    len(calls),
                    2,
                    f"expected 2 {intrinsic} calls (b_frag_len 16 / 8 per read), "
                    f"got {len(calls)}",
                )
                # Operand shape: the transpose read must be typed <8 x T> and
                # take an LDS (addrspace 3) pointer, not a generic one.
                self.assertRegex(
                    ll,
                    rf"call\s+{re.escape(vec)}\s+@{re.escape(intrinsic)}"
                    rf"\(ptr addrspace\(3\)",
                    f"expected {vec} from an addrspace(3) pointer for {dtype}",
                )
                # The K-outer path must not fall back to the wave64 b64 form.
                self.assertNotIn("llvm.amdgcn.ds.read.tr16.b64", ll)

    def _lower_gfx1250(self, groups: int) -> str:
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            build_implicit_gemm_conv_dgrad,
            is_valid_dgrad_spec,
        )

        p = ConvProblem(
            N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1, groups=groups
        )
        spec = DgradConvSpec(
            problem=p,
            data=ConvDataSpec(dtype_a="fp16", dtype_b="fp16", dtype_d="fp16"),
            tile_m=32,
            tile_n=32,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=32,
            pipeline="mem",
            epilogue="default",
        )
        ok, why = is_valid_dgrad_spec(spec, "gfx1250")
        self.assertTrue(ok, f"gfx1250 dgrad spec unexpectedly invalid: {why}")
        kernel = build_implicit_gemm_conv_dgrad(spec, arch="gfx1250")
        return _lower_kernel_to_llvm_python(kernel, arch="gfx1250")

    def test_gfx1250_grouped_dgrad_emits_wmma_16x16x32(self):
        # Grouped dgrad (grid-per-group, group on block_id_y) on gfx1250:
        # C=K=64, groups=4 -> cpg=kpg=16.
        ll = self._lower_gfx1250(groups=4)
        self.assertIn(
            "wmma.f32.16x16x32",
            ll,
            "expected the gfx1250 16x16x32 WMMA intrinsic in the grouped lowered IR",
        )
        self.assertGreater(
            _count_vector_buffer_loads(ll),
            0,
            "expected vectorised dY loads for gfx1250 grouped dgrad, got scalar only",
        )

    def test_gfx1250_ungrouped_dgrad_emits_wmma_16x16x32(self):
        # groups=1 must also build on the relaxed 16x16x32 WMMA atom gate.
        ll = self._lower_gfx1250(groups=1)
        self.assertIn("wmma.f32.16x16x32", ll)


# ---------------------------------------------------------------------------
# In-process build and launch
# ---------------------------------------------------------------------------


def _dgrad_inputs(problem, dtype, seed=0):
    """The stored ``(dY, W)`` of ``problem`` an in-process launch reads:
    U(-1, 1) drawn from ``seed``, dY first, as ``dtype`` host data."""
    p = problem
    rng = np.random.default_rng(seed)
    dy = storage.encode(rng.uniform(-1.0, 1.0, (p.N, p.Ho, p.Wo, p.K)), dtype)
    w = storage.encode(rng.uniform(-1.0, 1.0, (p.K, p.Y, p.X, p.cpg)), dtype)
    return dy, w


def _dgrad_run_inprocess(
    spec, dtype, seed=0, poison=False, problem=None, guard_bytes=0
):
    """Build, compile and launch one dgrad kernel (:func:`_dgrad_launch`) on
    the inputs :func:`_dgrad_inputs` draws from ``seed`` for the launched
    problem, and return dX (NHWC) as float32."""
    artifact = compile_kernel(
        build_implicit_gemm_conv_dgrad(spec, arch=ARCH), arch=ARCH
    )
    p = spec.problem if problem is None else problem
    dy, w = _dgrad_inputs(p, dtype, seed)
    return _dgrad_launch(
        spec,
        dtype,
        dy,
        w,
        hsaco=artifact.hsaco,
        kernel_name=artifact.kernel_name,
        poison=poison,
        problem=problem,
        guard_bytes=guard_bytes,
    )


def _dgrad_launch(
    spec,
    dtype,
    grad_output,
    weights,
    *,
    hsaco,
    kernel_name,
    poison=False,
    problem=None,
    guard_bytes=0,
):
    """Launch the compiled dgrad kernel of ``spec`` on the stored ``dtype``
    inputs ``grad_output`` (dY) and ``weights`` (W) and return dX (NHWC): the float32 values of the
    stored output.

    The kernel was built from ``spec`` (its problem is the build probe) and is
    launched on ``problem`` (default: the spec's own), as an AOT binary is:
    the shape travels as kernargs and the sub-GEMM records are packed for the
    launched problem. ``poison=True`` pre-fills dX with 0xFF bytes (NaN in
    every stored dtype) when the kernel stores rather than accumulates, so an
    output the kernel never writes shows up as NaN instead of passing as zero.
    ``guard_bytes`` follows dY and W on the device with that many 0xFF bytes
    (NaN) outside the buffer ranges the kernel is given: the hardware range
    check zeroes a read past them, so a NaN in dX is a read that bypassed it.
    """
    import ctypes
    from dataclasses import replace as dc_replace

    from kernels.common.conv_args import ConvArgs
    from kernels.common.conv_abi import conv_args_signature
    from kernels.common.conv_implicit_gemm_dgrad import pack_sub_gemm_buffer
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    p = spec.problem if problem is None else problem
    dX = np.zeros((p.N, p.Hi, p.Wi, p.C), dtype=grad_output.dtype)

    rt = Runtime()
    dY_d, W_d, dX_d = (
        rt.alloc(grad_output.nbytes + guard_bytes),
        rt.alloc(weights.nbytes + guard_bytes),
        rt.alloc(dX.nbytes),
    )
    if guard_bytes:
        rt.memset(dY_d, 0xFF, grad_output.nbytes + guard_bytes)
        rt.memset(W_d, 0xFF, weights.nbytes + guard_bytes)
    rt.memcpy_h2d(dY_d, as_u8_buffer(grad_output), grad_output.nbytes)
    rt.memcpy_h2d(W_d, as_u8_buffer(weights), weights.nbytes)
    # split-K atomic-add needs a zeroed dX.
    rt.memset(dX_d, 0xFF if (poison and not spec.needs_atomic) else 0, dX.nbytes)

    sub_gemms = dc_replace(spec, problem=p).compute_sub_gemms()
    buf = pack_sub_gemm_buffer(sub_gemms, spec.tile_m, spec.tile_n)
    raw = (ctypes.c_int32 * len(buf))(*buf)
    sg_d = rt.alloc(ctypes.sizeof(raw))
    rt.memcpy_h2d(sg_d, raw, ctypes.sizeof(raw))

    # The tilde record buffer is part of the dgrad ABI, not an extension.
    sig = conv_args_signature(dtype, direction="dgrad")
    launcher = KernelLauncher(hsaco=hsaco, kernel_name=kernel_name, signature=sig)
    launcher(
        ConvArgs.from_problem(
            p, direction="dgrad", tile_m=spec.tile_m, tile_n=spec.tile_n
        ).to_launch_values(
            int(dY_d),
            int(W_d),
            int(dX_d),
            grad_output.nbytes,
            weights.nbytes,
            dX.nbytes,
            sub_gemm_buf=int(sg_d),
            num_sub_gemms=len(sub_gemms),
        ),
        config=LaunchConfig(
            grid=(sub_gemms[-1].block_end, p.groups, spec.split_k),
            block=(spec.launch_block_size, 1, 1),
            fence=True,
        ),
    )
    rt.memcpy_d2h(as_u8_buffer(dX), dX_d, dX.nbytes)
    for d in (dY_d, W_d, dX_d, sg_d):
        rt.free(d)
    return storage.decode(dX, dtype)


def _dgrad_reference(problem, dtype, seed=0, *, tf32=False):
    """float64 reference dX (NHWC) of the inputs :func:`_dgrad_inputs` draws.

    ``tf32=True`` masks the fp32 inputs as ``ARCH``'s TF32 MMA reads them
    (:func:`tf32_reference_inputs`)."""
    dy, w = (storage.decode(x, dtype) for x in _dgrad_inputs(problem, dtype, seed))
    if tf32:
        dy, w = tf32_reference_inputs(dy, ARCH), tf32_reference_inputs(w, ARCH)
    return conv_dgrad_reference(dy, w, problem)


def _dgrad_run_dispatched(req, artifacts, seed=0):
    """Dispatch the implicit-GEMM dgrad request ``req`` and launch its plan
    (``launch_plan_for``) as a caller of the dispatcher does: the record
    table uploaded, dX cleared where the plan names it in ``zero_outputs``
    and 0xFF bytes (NaN in every stored dtype) otherwise, so an element that
    neither the kernel nor the plan writes shows up as NaN. Returns ``(dX as
    float32, the float64 reference, the plan)``. ``artifacts`` keeps each
    instance's compiled kernel (one binary serves every shape)."""
    from dispatch import grouped_convolution as gc
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    result = gc.dispatch_conv_grouped(req)
    plan = gc.launch_plan_for(req, result.spec)
    (step,) = plan.steps
    if result.spec.name not in artifacts:
        # Built and lowered at the LLVM flavor the instance is registered for.
        flavor = {"ROCKE_LLVM_FLAVOR": result.spec.identity.llvm_flavor}
        with mock.patch.dict(os.environ, flavor):
            artifacts[result.spec.name] = compile_kernel(result.build(), arch=ARCH)
    artifact = artifacts[result.spec.name]
    p = ConvProblem(
        N=req.N,
        Hi=req.Hi,
        Wi=req.Wi,
        C=req.C,
        K=req.K,
        Y=req.Y,
        X=req.X,
        sH=req.stride_h,
        sW=req.stride_w,
        pH=req.pad_h,
        pW=req.pad_w,
        dH=req.dilation_h,
        dW=req.dilation_w,
        groups=req.G,
    )
    dy, w = _dgrad_inputs(p, req.dtype, seed)
    dX = np.zeros((p.N, p.Hi, p.Wi, p.C), dtype=dy.dtype)
    table = np.asarray(plan.sub_gemm_table, dtype=np.int32)
    sizes = {"dy": dy.nbytes, "w": w.nbytes, "dx": dX.nbytes}
    sizes["sub_gemms"] = table.nbytes
    rt = Runtime()
    ptrs = {name: rt.alloc(nbytes) for name, nbytes in sizes.items()}
    try:
        rt.memcpy_h2d(ptrs["dy"], as_u8_buffer(dy), dy.nbytes)
        rt.memcpy_h2d(ptrs["w"], as_u8_buffer(w), w.nbytes)
        rt.memcpy_h2d(ptrs["sub_gemms"], table.ctypes.data, table.nbytes)
        rt.memset(ptrs["dx"], 0 if "dx" in plan.zero_outputs else 0xFF, dX.nbytes)
        KernelLauncher(
            hsaco=artifact.hsaco,
            kernel_name=artifact.kernel_name,
            signature=list(step.signature),
        )(
            plan.values(step, ptrs, sizes),
            config=LaunchConfig(grid=step.grid, block=step.block, fence=True),
        )
        rt.memcpy_d2h(as_u8_buffer(dX), ptrs["dx"], dX.nbytes)
    finally:
        for ptr in ptrs.values():
            rt.free(ptr)
    return storage.decode(dX, req.dtype), _dgrad_reference(p, req.dtype, seed), plan


# ---------------------------------------------------------------------------
# K-outer LDS (transpose-read) A/B
# ---------------------------------------------------------------------------

# The K-outer B tile runs in two lane-mapping regimes, and the A/B has to cover
# both: gfx950 is wave64 MFMA reading through ``ds_read_b64_tr_b16`` (4 elements
# per lane), gfx1250 is wave32 WMMA reading through ``ds_load_tr16_b128`` (8 per
# lane). ``_tr_frag`` in conv_implicit_gemm_dgrad.py branches on wave_size, so a
# green run on one arch says nothing about the other.
_KOUTER_WAVE = {"gfx950": 64, "gfx1250": 32}

# gfx1250 exposes exactly one usable atom here -- 16x16x32 -- so the gfx950
# tilings below have no one-to-one counterpart. Remap the cases that have an
# equivalent and skip the rest explicitly; silently running a *different* shape
# would turn "this atom is untested on wave32" into a false green.
_KOUTER_WAVE32_ATOM = {(32, 64): (16, 32)}  # (warp_tile_mn, tile_k) gfx950 -> wave32


@unittest.skipUnless(
    ARCH in _KOUTER_WAVE,
    arch_skip_reason(_KOUTER_WAVE, f"K-outer dgrad needs {'/'.join(_KOUTER_WAVE)}"),
)
class TestConvDgradLdsKOuter(unittest.TestCase):
    """The K-outer B tile must be a pure re-layout of the M-outer default."""

    def _pair(
        self, dtype, *, warp_tile_mn, tile_k, epilogue, split_k, stride=1, Hi=14, K=64
    ):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )
        from rocke.core.arch import ArchTarget

        from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd

        kw = "convbfp16" if dtype == "bf16" else "convfp16"
        problem, _dt, _f = parse_miopen_cmd(
            f"./MIOpenDriver {kw} -n 2 -c 64 -H {Hi} -W {Hi} -k {K} -y 3 -x 3 "
            f"-p 1 -q 1 -u {stride} -v {stride} -l 1 -j 1 -m conv -g 1 -F 2 -t 1"
        )
        wave = _KOUTER_WAVE[ARCH]
        if wave == 32:
            remapped = _KOUTER_WAVE32_ATOM.get((warp_tile_mn, tile_k))
            if remapped is None:
                self.skipTest(
                    f"no wave32 counterpart for the {warp_tile_mn}x{warp_tile_mn} "
                    f"k_max={tile_k} atom; {ARCH} has only 16x16x32"
                )
            warp_tile_mn, tile_k = remapped
        family = "wmma" if wave == 32 else "mma"

        tgt = ArchTarget.from_gfx(ARCH)
        atom = tgt.mma.select_largest_k(
            family=family,
            a_dtype=dtype,
            b_dtype=dtype,
            c_dtype="fp32",
            m=warp_tile_mn,
            n=warp_tile_mn,
            k_max=tile_k,
        )
        if atom is None:
            self.skipTest(f"no {family} atom for {warp_tile_mn} k_max={tile_k}")
        out = []
        for kouter in (False, True):
            spec = DgradConvSpec(
                problem=problem,
                name="rocke_test_dgrad",
                data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
                tile_m=2 * warp_tile_mn,
                tile_n=2 * warp_tile_mn,
                tile_k=tile_k,
                warp_m=1,
                warp_n=1,
                warp_tile_m=warp_tile_mn,
                warp_tile_n=warp_tile_mn,
                warp_tile_k=atom.k,
                wave_size=wave,
                pipeline="mem",
                epilogue=epilogue,
                split_k=split_k,
                lds_k_outer=kouter,
            )
            ok, reason = is_valid_dgrad_spec(spec, ARCH)
            if not ok:
                self.skipTest(f"invalid spec (lds_k_outer={kouter}): {reason}")
            spec.validate()
            out.append(_dgrad_run_inprocess(spec, dtype))
        return out

    def _assert_exact(self, dtype, **kw):
        ref, got = self._pair(dtype, **kw)
        self.assertTrue(
            np.array_equal(ref, got),
            "K-outer is a pure re-layout, so dX must match the M-outer path "
            "bit for bit; a difference means the transpose-read lane mapping "
            "is wrong",
        )

    def test_kouter_matches_default_bf16(self):
        self._assert_exact(
            "bf16", warp_tile_mn=32, tile_k=64, epilogue="cshuffle", split_k=1
        )

    def test_kouter_matches_default_fp16(self):
        self._assert_exact(
            "fp16", warp_tile_mn=32, tile_k=64, epilogue="cshuffle", split_k=1
        )

    def test_kouter_atom_16x16x16(self):
        # b_frag_len is 4 here, not 8: one ds_read_tr16_b64 per fragment. Pins
        # the per-atom fragment length -- hardcoding 8 reads past the tile end.
        self._assert_exact(
            "bf16", warp_tile_mn=16, tile_k=16, epilogue="cshuffle", split_k=1
        )

    def test_kouter_strided_tilde(self):
        # stride=2 exercises the tilde sub-GEMM decomposition.
        self._assert_exact(
            "bf16", warp_tile_mn=32, tile_k=64, epilogue="cshuffle", split_k=1, stride=2
        )

    def test_kouter_k_not_tile_aligned(self):
        # gemm_k not a multiple of tile_k: the last tile runs past real K and
        # relies on the buffer OOB clamp. Under K-outer the zero-fill becomes
        # zero rows rather than zero columns.
        self._assert_exact(
            "bf16",
            warp_tile_mn=32,
            tile_k=64,
            epilogue="cshuffle",
            split_k=1,
            Hi=13,
            K=48,
        )

    def test_kouter_split_k_matches_reference(self):
        # split_k > 1 uses the atomic epilogue, whose accumulation order is not
        # deterministic -- the M-outer kernel does not even reproduce itself
        # bitwise. Compare the two within tolerance instead.
        ref, got = self._pair(
            "bf16", warp_tile_mn=32, tile_k=64, epilogue="default", split_k=4
        )
        for out in (ref, got):
            self.assertFalse(np.isnan(out).any(), "dX contains NaN")
        delta = float(np.abs(ref - got).max())
        scale = float(np.abs(ref).max())
        self.assertLess(delta / max(scale, 1e-6), 5e-2)


@unittest.skipUnless(ARCH in _MFMA_ARCHES, f"needs one of {_MFMA_ARCHES}")
class TestConvDgradUniformKDecode(unittest.TestCase):
    """``uniform_k_decode`` must compute exactly what the plain K loop computes.

    Both loops visit the same k values in the same order and feed the same
    MFMA sequence, so with split_k == 1 dX must match bit for bit. The cases
    cover the per-tile decode loop (kpg a multiple of tile_k) -- including the
    k_out -> xdot -> ydot wraps of a multi-tap filter, the tilde sub-GEMMs,
    dilation, grouping and both B layouts -- and the fallback loop the same
    binary runs when kpg is not a multiple of tile_k.
    """

    @staticmethod
    def _problem(dtype, *, groups=1, K=64, C=64, Hi=14, Y=3, stride=1, dil=1, pad=1):
        """The problem :meth:`_run` launches: N=2, H=Hi, W=Hi+3, YxY filter."""
        from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd

        kw = "convbfp16" if dtype == "bf16" else "convfp16"
        problem, _dt, _f = parse_miopen_cmd(
            f"./MIOpenDriver {kw} -n 2 -c {C} -H {Hi} -W {Hi + 3} -k {K} -y {Y} "
            f"-x {Y} -p {pad} -q {pad} -u {stride} -v {stride} -l {dil} -j {dil} "
            f"-m conv -g {groups} -F 2 -t 1"
        )
        return problem

    def _run(
        self,
        dtype,
        *,
        ukd,
        tile_k=64,
        groups=1,
        K=64,
        C=64,
        Hi=14,
        Y=3,
        stride=1,
        dil=1,
        pad=1,
        kouter=True,
        epilogue="cshuffle",
        split_k=1,
        pgr=False,
        lds_k_pad=None,
        guard_bytes=0,
    ):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        problem = self._problem(
            dtype,
            groups=groups,
            K=K,
            C=C,
            Hi=Hi,
            Y=Y,
            stride=stride,
            dil=dil,
            pad=pad,
        )
        wt = 32
        spec = DgradConvSpec(
            problem=problem,
            name="rocke_test_dgrad_ukd",
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=64,
            tile_n=64,
            tile_k=tile_k,
            warp_m=2,
            warp_n=2,
            warp_tile_m=wt,
            warp_tile_n=wt,
            warp_tile_k=16,
            wave_size=64,
            pipeline="mem",
            epilogue=epilogue,
            split_k=split_k,
            lds_k_outer=kouter and ARCH == "gfx950",
            uniform_k_decode=ukd,
            prefetch_global_regs=pgr,
            lds_k_pad=lds_k_pad,
        )
        ok, reason = is_valid_dgrad_spec(spec, ARCH)
        if not ok:
            # The case waits for the runner of an arch that takes the spec.
            self.skipTest(
                arch_skip_reason(
                    [
                        arch
                        for arch in _MFMA_ARCHES
                        if is_valid_dgrad_spec(spec, arch)[0]
                    ],
                    f"invalid spec (uniform_k_decode={ukd}): {reason}",
                )
            )
        spec.validate()
        return _dgrad_run_inprocess(
            spec, dtype, poison=guard_bytes > 0, guard_bytes=guard_bytes
        )

    def _assert_exact(self, dtype="bf16", **kw):
        ref = self._run(dtype, ukd=False, **kw)
        got = self._run(dtype, ukd=True, **kw)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        self.assertTrue(
            np.array_equal(ref, got),
            "uniform_k_decode reorders no work, so dX must match the plain K "
            f"loop bit for bit; max |diff| = {float(np.abs(ref - got).max())}",
        )

    def test_stride1_3x3(self):
        self._assert_exact()

    def test_several_k_tiles_per_tap(self):
        # kpg = 3 * tile_k: k_out wraps every third tile.
        self._assert_exact(K=96, tile_k=32)

    def test_tilde_4x4_stride2(self):
        # 4 sub-GEMMs, each with a 2x2 tap set: xdot and ydot both wrap.
        self._assert_exact(Y=4, stride=2, Hi=15)

    def test_dilation2(self):
        self._assert_exact(dil=2, pad=2)

    def test_mouter_default_epilogue_fp16(self):
        self._assert_exact("fp16", kouter=False, epilogue="default")

    def test_grouped(self):
        self._assert_exact(groups=2, C=128, K=128)

    def test_fallback_kpg_not_tile_multiple(self):
        # kpg = 48 is not a multiple of tile_k = 32: the binary takes its plain
        # loop, and the tail tile still relies on the buffer OOB clamp.
        self._assert_exact(K=48, tile_k=32, Hi=13)

    def _assert_close_split_k(self, **kw):
        # The atomic epilogue's accumulation order is not deterministic, so
        # compare within tolerance.
        kw = dict(epilogue="default", split_k=2, tile_k=32, **kw)
        ref = self._run("bf16", ukd=False, **kw)
        got = self._run("bf16", ukd=True, **kw)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        delta = float(np.abs(ref - got).max())
        scale = float(np.abs(ref).max())
        self.assertLess(delta / max(scale, 1e-6), 5e-2)

    def test_split_k_matches_plain(self):
        # Exercises a non-zero k_lo decode.
        self._assert_close_split_k()

    def test_split_k_tiles_past_gemm_k(self):
        # gemm_k = 3*3*32 = 288 pads to 320 under split-K 2: the last slice
        # ends in a tile past gemm_k, which the B (y, x) test must zero.
        self._assert_close_split_k(K=32)

    def test_split_k_tilde_stride2(self):
        # 4x4 stride 2: the tilde sub-GEMMs have different tap slices, so
        # each one's slices start at a different decode position.
        self._assert_close_split_k(Y=4, stride=2, Hi=15)

    def test_grouped_fallback_kpg_not_tile_multiple(self):
        # K = 96 is a multiple of tile_k = 32 but kpg = 48 is not: the run-time
        # test must key on kpg, so the grouped binary takes its plain loop.
        self._assert_exact(groups=2, C=64, K=96, tile_k=32)

    def test_grouped_split_k(self):
        self._assert_close_split_k(groups=2, C=128, K=128)

    def test_matches_reference(self):
        got = self._run("bf16", ukd=True, Y=4, stride=2, Hi=15)
        ref = _dgrad_reference(self._problem("bf16", Y=4, stride=2, Hi=15), "bf16")
        self.assertEqual(got.shape, ref.shape)
        delta = float(np.abs(got - ref).max())
        self.assertLess(delta / float(np.abs(ref).max()), 2e-2)


class TestConvDgradPrefetchGlobalRegs(TestConvDgradUniformKDecode):
    """``DgradConvSpec.prefetch_global_regs`` reorders no work either.

    The register-prefetch loop runs on the ``uniform_k_decode`` loop and its
    last iteration reads a tile past the reduction. Every case of the parent
    class reruns with the flag off (reference) and on, both with
    ``uniform_k_decode``: dX must match bit for bit (split-K: within
    tolerance, the atomics' order is free), with dY and W followed by a NaN
    guard outside their buffer ranges and a NaN-poisoned dX, so a read that
    bypasses the range check or an unwritten output shows up. The tile the
    last iteration prefetches past the reduction is range-checked to zero
    here, so these cases do not show whether it is consumed; that needs ranges
    over the guard (the forward test's ``guard`` arm). Two more cases take the
    axes the gfx950 dgrad grid adds next to it: tile_k 128 and the 16-element
    A row pad.
    """

    def _run(self, dtype, *, ukd, **kw):
        kw.setdefault("guard_bytes", 64 * 1024)
        return super()._run(dtype, ukd=True, pgr=ukd, **kw)

    def test_tile_k_128(self):
        self._assert_exact(K=128, C=128, tile_k=128)

    def test_ragged_tile_k_128(self):
        # kpg = 192: the last of two tiles per tap is half outside the slice.
        self._assert_exact(K=192, C=64, tile_k=128)

    def test_a_row_pad_16(self):
        self._assert_exact(lds_k_pad=16)

    def test_a_row_pad_16_against_the_unpadded_loop(self):
        # The pad moves the LDS row stride only: the padded register-prefetch
        # loop must store the bits of the unpadded plain loop (both guarded).
        if ARCH != "gfx950":
            self.skipTest(
                arch_skip_reason(
                    ("gfx950",), "the 16-element A row pad is a gfx950 dgrad axis"
                )
            )
        for kw in (dict(), dict(K=192, C=64, tile_k=128)):
            with self.subTest(**kw):
                ref = TestConvDgradUniformKDecode._run(
                    self, "bf16", ukd=True, guard_bytes=64 * 1024, **kw
                )
                got = TestConvDgradUniformKDecode._run(
                    self,
                    "bf16",
                    ukd=True,
                    pgr=True,
                    lds_k_pad=16,
                    guard_bytes=64 * 1024,
                    **kw,
                )
                self.assertFalse(np.isnan(got).any(), "dX contains NaN")
                self.assertTrue(np.array_equal(ref, got))


@unittest.skipUnless(ARCH in _MFMA_ARCHES, f"needs one of {_MFMA_ARCHES}")
class TestConvDgradPatch(unittest.TestCase):
    """The patch-embedding dgrad (``DgradConvSpec.patch``) against the reference.

    The parity configs only show that both engines emit the same IR; these
    check the dX it stores: both store epilogues, partial M/N tiles, a K tail
    (K not a multiple of tile_k: the tail lands on y = Y and reads no W row),
    stride > filter (pixels no patch covers stay zero), dX runs of X*C that
    are odd or 2 mod 4 at narrow vector widths, and a width-folded ViT stem
    (``fold_width``), checked against the unfolded problem's reference.
    """

    def _check(
        self,
        problem,
        *,
        fold=False,
        epilogue="cshuffle",
        vec_bc=None,
        tile_m=128,
        tile_n=64,
        tile_k=64,
        dtype="bf16",
        chiplet_swizzle=False,
    ):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            fold_width,
            is_valid_dgrad_spec,
        )
        from rocke.core.arch import ArchTarget

        p = problem
        run = fold_width(p) if fold else p
        if fold:
            self.assertNotEqual(run, p, "the case is meant to fold")
        atom = ArchTarget.from_gfx(ARCH).mma.select_largest_k(
            family="mma", a_dtype=dtype, b_dtype=dtype, c_dtype="fp32", m=16, n=16
        )
        spec = DgradConvSpec(
            problem=run,
            name="rocke_test_dgrad_patch",
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=2,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=atom.k,
            wave_size=64,
            pipeline="mem",
            epilogue=epilogue,
            vector_size_a=8,
            vector_size_b=vec_bc,
            vector_size_c=vec_bc if epilogue == "cshuffle" else None,
            patch=True,
            chiplet_swizzle=chiplet_swizzle,
        )
        ok, reason = is_valid_dgrad_spec(spec, ARCH)
        self.assertTrue(ok, reason)
        spec.validate()
        got = _dgrad_run_inprocess(spec, dtype, seed=0)

        # The unfolded problem's reference on the same draws: the folded
        # tensors hold the unfolded ones' bytes, so they are the same values
        # reshaped.
        ref = _dgrad_reference(p, dtype, seed=0)
        got = got.reshape(ref.shape)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        delta = float(np.abs(got - ref).max())
        self.assertLess(
            delta / float(np.abs(ref).max()), 2e-2, f"max |dX - ref| = {delta}"
        )
        # Every pixel no patch covers is exactly zero (the caller's memset).
        uncovered = ref == 0
        if uncovered.any():
            self.assertEqual(float(np.abs(got[uncovered]).max()), 0.0)
        return got

    @staticmethod
    def _problem(**kw):
        from kernels.common.conv_implicit_gemm import ConvProblem

        return ConvProblem(**kw)

    def test_stride_equals_filter_cshuffle(self):
        # Parity config 34's problem: M = 4*8*8 = 256 (two M tiles),
        # N = Y*X*C = 48 (a partial N tile), K = 64.
        self._check(
            self._problem(N=4, Hi=32, Wi=32, C=3, K=64, Y=4, X=4, sH=4, sW=4),
            vec_bc=4,
        )

    def test_stride_gaps_default_epilogue(self):
        # Parity config 35's problem (stride 3 > filter 2): a third of the dX
        # rows and columns take no tap; and a height that leaves an edge row.
        self._check(
            self._problem(N=2, Hi=31, Wi=30, C=4, K=32, Y=2, X=2, sH=3, sW=3),
            epilogue="default",
            tile_m=64,
            tile_n=64,
            tile_k=32,
        )

    def test_stride_gaps_cshuffle(self):
        self._check(
            self._problem(N=2, Hi=31, Wi=30, C=4, K=32, Y=2, X=2, sH=3, sW=3),
            vec_bc=8,
            tile_k=32,
        )

    def test_k_tail(self):
        # K = 72 is not a multiple of tile_k = 64: the tail of the second K
        # tile must read no W row (ydot = 1 lands on y = Y).
        for epilogue in ("cshuffle", "default"):
            with self.subTest(epilogue=epilogue):
                self._check(
                    self._problem(N=2, Hi=34, Wi=35, C=3, K=72, Y=4, X=4, sH=4, sW=4),
                    epilogue=epilogue,
                    vec_bc=4 if epilogue == "cshuffle" else None,
                )

    def test_odd_run_scalar_width(self):
        # X*C = 9 and Y*X*C = 27: odd runs, stored one element at a time.
        self._check(
            self._problem(N=3, Hi=27, Wi=30, C=3, K=40, Y=3, X=3, sH=3, sW=3),
            vec_bc=1,
        )

    def test_run_two_mod_four(self):
        # X*C = 18: a run of two elements per vector, then a 2-wide tail.
        self._check(
            self._problem(N=2, Hi=30, Wi=30, C=6, K=64, Y=3, X=3, sH=3, sW=3),
            vec_bc=2,
        )

    def test_folded_vit_stem(self):
        # 16x16/s16 at 224: folds to C = 48 with X = 1; one record of
        # 16*48 = 768 columns, against the unfolded reference.
        self._check(
            self._problem(N=2, Hi=224, Wi=224, C=3, K=768, Y=16, X=16, sH=16, sW=16),
            fold=True,
            tile_n=128,
            vec_bc=8,
        )

    def test_chiplet_swizzle_stores_the_same_bits(self):
        # The XCD-grouped tile order (the gfx950 dgrad sweep's patch twins)
        # moves which block runs a tile, not what a tile computes: dX must
        # match the plain order bit for bit, over several M and N tiles with
        # partial edge tiles and a K tail.
        for label, problem, kw in (
            (
                "stride_gaps",
                self._problem(N=2, Hi=31, Wi=30, C=4, K=32, Y=2, X=2, sH=3, sW=3),
                dict(vec_bc=8, tile_k=32),
            ),
            (
                "k_tail",
                self._problem(N=2, Hi=34, Wi=35, C=3, K=72, Y=4, X=4, sH=4, sW=4),
                dict(vec_bc=4),
            ),
            (
                "folded_vit_stem",
                self._problem(
                    N=2, Hi=224, Wi=224, C=3, K=768, Y=16, X=16, sH=16, sW=16
                ),
                dict(fold=True, tile_n=128, vec_bc=8),
            ),
        ):
            with self.subTest(case=label):
                off = self._check(problem, **kw)
                on = self._check(problem, chiplet_swizzle=True, **kw)
                self.assertTrue(np.array_equal(off, on), label)

    def test_folded_partial_fold(self):
        # 14x14/s14 at 196: Wi/14 = 14, so the fold is the full 14; and a
        # K tail (K = 200).
        self._check(
            self._problem(N=1, Hi=196, Wi=196, C=3, K=200, Y=14, X=14, sH=14, sW=14),
            fold=True,
            vec_bc=2,
        )

    def test_dispatched_plan_writes_the_pixels_the_records_skip(self):
        # The cases above clear dX themselves (the kernel's contract). A
        # caller of the dispatcher clears what the plan names and nothing
        # else, so here dX starts as NaN unless the plan has it zeroed: a
        # shipped patch instance on an odd extent (the last row and column
        # lie past every patch) and on a stride past the filter (gaps), a
        # shipped tilde instance on a 1x1 filter at stride 3 (two residues in
        # three take no tap), and the patch instance where its patches tile
        # dX, which no one may have to clear.
        from dispatch import grouped_convolution as gc
        from rocke.tests.gpu import current_device_arch_in

        arch = current_device_arch_in(
            ("gfx942", "gfx950"), subject="the registered patch dgrad instances"
        )
        patch2 = dict(Y=2, X=2, stride_h=2, stride_w=2)
        cases = (
            ("patch_odd_extent", True, True, dict(Hi=9, Wi=17, **patch2)),
            ("patch_tiles", True, False, dict(Hi=8, Wi=16, **patch2)),
            (
                "patch_stride_gaps",
                True,
                True,
                dict(Hi=9, Wi=12, Y=2, X=2, stride_h=3, stride_w=3),
            ),
            (
                "pointwise_stride3",
                False,
                True,
                dict(Hi=8, Wi=9, Y=1, X=1, stride_h=3, stride_w=3),
            ),
        )
        artifacts = {}
        for dtype in ("bf16", "fp16"):
            for label, patch, cleared, geometry in cases:
                with self.subTest(case=label, dtype=dtype):
                    req = gc.ConvGroupedRequest(
                        N=2,
                        C=8,
                        K=32,
                        arch=arch,
                        dtype=dtype,
                        direction="dgrad",
                        **geometry,
                    )
                    # The first instance of the form by label: one binary per
                    # form and dtype serves every case here.
                    name = min(
                        r.spec.name
                        for r in gc.dispatch_conv_grouped_all(req)
                        if not r.spec.identity.is_direct
                        and r.spec.identity.patch == patch
                    )
                    got, ref, plan = _dgrad_run_dispatched(
                        dataclasses.replace(req, spec_id=name), artifacts
                    )
                    self.assertFalse(
                        np.isnan(got).any(),
                        f"{name} left {int(np.isnan(got).sum())} of {got.size} "
                        "dX elements unwritten",
                    )
                    delta = float(np.abs(got - ref).max())
                    self.assertLess(delta / float(np.abs(ref).max()), 2e-2, name)
                    self.assertEqual(float(np.abs(got[ref == 0]).max(initial=0.0)), 0.0)
                    # Cleared only where the records leave part of dX out.
                    self.assertEqual(plan.zero_outputs, ("dx",) if cleared else ())


# Stride-1 binaries (DgradConvSpec.folds_sub_gemm_record, and the tap-outer
# K loop of tap_outer_k), built as the AOT cache builds them: once, against a
# probe problem with the binary's capabilities (grouped, stride 1), and
# launched on every case below with the shape in the kernargs. Each is
# compared bit for bit with the tilde binary (built against a stride-2 probe:
# runtime record search and loads) on the same launch, and against the float64
# reference with dX poisoned. They all reduce in the same order -- tap-major,
# output-channel chunk, then the tile's MFMA sequence -- so they must agree
# exactly. The tap-outer binaries run where the cache would offer them. The cases are
# adversarial: odd and non-square H/W, N=1, 5x5 and 1x3 filters, pad 0/1/2
# (including pads that shrink the output), M not a multiple of the tile, C not
# a multiple of tile_n, kpg not a multiple of tile_k, grouped, dilation 2.
_STRIDE1_CASES = (
    # (label, dtype, N, Hi, Wi, C, K, Y, X, pad or (pH, pW), dil, groups)
    ("odd_7x13_n1", "bf16", 1, 7, 13, 64, 128, 3, 3, 1, 1, 1),
    ("odd_15x17", "fp16", 3, 15, 17, 96, 64, 3, 3, 1, 1, 1),
    ("5x5_pad2_c48", "bf16", 2, 13, 9, 48, 64, 5, 5, 2, 1, 1),
    ("pad0_shrinks", "fp16", 2, 11, 11, 64, 64, 3, 3, 0, 1, 1),
    ("pad2_grows", "bf16", 1, 9, 10, 64, 64, 3, 3, 2, 1, 1),
    ("k_not_tile_aligned", "bf16", 2, 14, 14, 64, 96, 3, 3, 1, 1, 1),
    ("grouped_g4", "bf16", 2, 12, 12, 128, 256, 3, 3, 1, 1, 4),
    ("grouped_g3_partial_n", "fp16", 1, 13, 11, 288, 480, 3, 3, 1, 1, 3),
    ("1x3_pad1", "fp16", 2, 6, 19, 64, 128, 1, 3, 1, 1, 1),
    ("dil2_pad2", "bf16", 2, 12, 15, 64, 128, 3, 3, 2, 2, 1),
    ("dil2_grouped_pad1", "fp16", 1, 11, 9, 128, 128, 3, 3, 1, 2, 2),
    ("asym_pad_0_2", "fp16", 2, 9, 13, 64, 64, 3, 3, (0, 2), 1, 1),
    # Grids the XCD tile order remaps (gfx950: many groups, one N tile, 3x3)
    # and keeps in launch order (one tap and one N tile).
    ("grouped_g12_xcd", "fp16", 2, 10, 10, 384, 768, 3, 3, 1, 1, 12),
    ("grouped_1x1_g6_launch_order", "bf16", 1, 9, 9, 384, 384, 1, 1, 0, 1, 6),
)


@unittest.skipUnless(ARCH in _MFMA_ARCHES, f"needs one of {_MFMA_ARCHES}")
class TestConvDgradStride1Specializations(unittest.TestCase):
    """Stride-1 (folded record) AOT binaries vs the tilde binary."""

    def _problem(self, N, Hi, Wi, C, K, Y, X, pad, dil, groups, stride=1):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        pH, pW = pad if isinstance(pad, tuple) else (pad, pad)
        return ConvProblem(
            N=N,
            Hi=Hi,
            Wi=Wi,
            C=C,
            K=K,
            Y=Y,
            X=X,
            pH=pH,
            pW=pW,
            sH=stride,
            sW=stride,
            dH=dil,
            dW=dil,
            groups=groups,
        )

    def _probe(self, stride, dil=1):
        # The AOT dgrad probe: grouped, 3x3, pad = dilation.
        return self._problem(1, 16, 16, 128, 128, 3, 3, dil, dil, 2, stride=stride)

    def _spec(self, probe, dtype, **kw):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import DgradConvSpec
        from rocke.core.arch import ArchTarget

        wt = 32
        atom = ArchTarget.from_gfx(ARCH).mma.select_largest_k(
            family="mma", a_dtype=dtype, b_dtype=dtype, c_dtype="fp32", m=wt, n=wt
        )
        base = {
            "problem": probe,
            "name": "rocke_test_dgrad_s1",
            "data": ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 64,
            "warp_m": 2,
            "warp_n": 2,
            "warp_tile_m": wt,
            "warp_tile_n": wt,
            "warp_tile_k": atom.k,
            "pipeline": "mem",
            "epilogue": "cshuffle",
            "vector_size_a": 8,
            "vector_size_b": 8,
            "vector_size_c": 8,
            "lds_k_outer": DgradConvSpec.default_lds_k_outer(
                arch=ARCH, dtype_b=dtype, warp_tile_n=wt, cpg=8
            ),
            "uniform_k_decode": DgradConvSpec.default_uniform_k_decode(arch=ARCH),
        }
        base.update(kw)
        return DgradConvSpec(**base)

    def _binaries(self, dtype):
        from kernels.common.conv_implicit_gemm_dgrad import is_valid_dgrad_spec

        tapk = {"tap_outer_k": True, "uniform_k_decode": False}
        out = {
            "s1": self._spec(self._probe(1), dtype),
            "s1_d2": self._spec(self._probe(1, 2), dtype),
            "tilde": self._spec(self._probe(2), dtype),
            # The tap-outer K loop, with both B tile layouts.
            "tapk": self._spec(self._probe(1), dtype, **tapk),
            "tapk_mouter": self._spec(self._probe(1), dtype, lds_k_outer=False, **tapk),
            # The launch-order A/B build of the XCD tile order.
            "tapk_noxcd": self._spec(
                self._probe(1), dtype, xcd_tile_order=False, **tapk
            ),
        }
        for label, spec in out.items():
            ok, why = is_valid_dgrad_spec(spec, ARCH)
            self.assertTrue(ok, f"{label}: {why}")
        self.assertTrue(out["s1"].folds_sub_gemm_record)
        self.assertTrue(out["s1_d2"].folds_sub_gemm_record)
        self.assertFalse(out["tilde"].folds_sub_gemm_record)
        return out

    @staticmethod
    def _serves(spec, problem):
        """The tap-outer binaries serve stride 1 / dilation 1 with kpg a
        multiple of tile_k only (KernelCache.supports_problem)."""
        if not spec.tap_outer_k:
            return True
        return problem.dH == problem.dW == 1 and problem.kpg % spec.tile_k == 0

    def _check(self, label, problem, dtype, outs):
        ref = _dgrad_reference(problem, dtype)
        names = list(outs)
        for name in names[1:]:
            self.assertTrue(
                np.array_equal(outs[names[0]], outs[name]),
                f"{label}: {names[0]} vs {name}, max |diff| = "
                f"{float(np.abs(outs[names[0]] - outs[name]).max())}",
            )
        got = outs[names[0]]
        self.assertFalse(np.isnan(got).any(), f"{label}: NaN in dX")
        bad = np.abs(got - ref) > 1e-2 + 1e-2 * np.abs(ref)
        self.assertEqual(int(bad.sum()), 0, f"{label}: tolerance violations")

    def test_folded_record_matches_the_tilde_binary(self):
        bins = {d: self._binaries(d) for d in ("fp16", "bf16")}
        for label, dtype, N, Hi, Wi, C, K, Y, X, pad, dil, g in _STRIDE1_CASES:
            with self.subTest(case=label):
                problem = self._problem(N, Hi, Wi, C, K, Y, X, pad, dil, g)
                b = bins[dtype]
                # The folded binary is offered for its own dilation; at
                # stride 1 the record (and the unit-stride epilogue) are the
                # same at any dilation, so the d1 binary is run at d2 too.
                outs = {
                    name: _dgrad_run_inprocess(
                        spec, dtype, poison=True, problem=problem
                    )
                    for name, spec in b.items()
                    if self._serves(spec, problem)
                }
                self._check(label, problem, dtype, outs)

    def test_folded_split_k(self):
        """The folded gemm_k_padded (dg_K rounded to tile_k * split_k)."""
        for label, K in (("k_aligned", 128), ("k_partial", 96)):
            with self.subTest(case=label):
                problem = self._problem(2, 9, 11, 64, K, 3, 3, 1, 1, 1)
                outs = {
                    name: _dgrad_run_inprocess(
                        self._spec(
                            self._probe(stride),
                            "fp16",
                            split_k=2,
                            uniform_k_decode=False,
                            vector_size_a=None,
                            vector_size_c=2,
                        ),
                        "fp16",
                        problem=problem,
                    )
                    for name, stride in (("s1", 1), ("tilde", 2))
                }
                # The split slices meet in atomic adds, whose order is not
                # fixed: compare each against the reference only.
                for name, out in outs.items():
                    self._check(f"{label}/{name}", problem, "fp16", {name: out})


# dY halo (DgradConvSpec.dy_halo) cases: Ho == Hi, Wo == Wi, kpg a multiple
# of tile_k. (label, dtype, N, Hi, Wi, C, K, Y, X, groups); pad (Y-1)/2,
# (X-1)/2.
_HALO_CASES = (
    ("n1_odd_13x17", "fp16", 1, 13, 17, 64, 256, 3, 3, 1),
    ("straddle_3x70", "fp16", 2, 3, 70, 64, 128, 3, 3, 1),
    ("w1_column", "fp16", 2, 33, 1, 64, 192, 3, 3, 1),
    ("1x1_image", "bf16", 1, 1, 1, 64, 64, 3, 3, 1),
    ("partial_n_c96", "bf16", 3, 9, 31, 96, 128, 3, 3, 1),
    ("partial_n_c200", "fp16", 5, 6, 32, 200, 320, 3, 3, 1),
    ("5x5_15x13", "fp16", 2, 15, 13, 128, 64, 5, 5, 1),
    ("7x7_w2", "bf16", 3, 9, 2, 64, 128, 7, 7, 1),
    ("7x7_8x32", "fp16", 4, 8, 32, 64, 64, 7, 7, 1),
    ("grouped_g2", "bf16", 2, 14, 14, 256, 256, 3, 3, 2),
    ("grouped_g4_5x5", "fp16", 1, 11, 9, 256, 512, 5, 5, 4),
    ("1x7_12x20", "bf16", 2, 12, 20, 64, 128, 1, 7, 1),
    ("7x1_21x9", "fp16", 1, 21, 9, 64, 64, 7, 1, 1),
    ("3x1_odd_11x5", "bf16", 3, 11, 5, 96, 128, 3, 1, 1),
    ("3x5_10x14", "bf16", 1, 10, 14, 128, 64, 3, 5, 1),
)
# (label, spec overrides) per tiling.
_HALO_TILINGS = (
    ("halo1_64x64", {"dy_halo": 1}),
    ("halo2_64x64", {"dy_halo": 2}),
    (
        "halo2_128x64_4x1_prio_kpad",
        {
            "dy_halo": 2,
            "tile_m": 128,
            "warp_m": 4,
            "warp_n": 1,
            "dy_halo_setprio": 1,
            "dy_halo_kouter_pad": 32,
        },
    ),
    ("halo2_256x64_4x1", {"dy_halo": 2, "tile_m": 256, "warp_m": 4, "warp_n": 1}),
    ("halo2_64x64_mouter", {"dy_halo": 2, "lds_k_outer": False}),
)
# The widest Wo the test binaries are sized for (every case fits).
_HALO_MAX_WO = 72


@unittest.skipUnless(
    ARCH == "gfx950",
    arch_skip_reason(("gfx950",), "the dY halo dgrad loop is gfx950 wave64 MFMA"),
)
class TestConvDgradDyHalo(unittest.TestCase):
    """The dY halo loop against the reference on adversarial shapes.

    As the AOT cache builds it: one binary per (tiling, filter, halo_max_wo),
    built once against a grouped probe of that filter and width, launched
    through ConvArgs launch values on every case of the filter -- narrower
    images, odd widths, a one-pixel column or image, partial N tiles, groups.
    """

    def _probe(self, Y, X, max_wo):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        return ConvProblem(
            N=1,
            Hi=max(Y, 8),
            Wi=max_wo,
            C=128,
            K=128,
            Y=Y,
            X=X,
            pH=(Y - 1) // 2,
            pW=(X - 1) // 2,
            groups=2,
        )

    def _spec(self, Y, X, dtype, max_wo=_HALO_MAX_WO, **kw):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        base = {
            "problem": self._probe(Y, X, max_wo),
            "name": "rocke_test_dgrad_halo",
            "data": ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            "tile_m": 64,
            "tile_n": 64,
            "tile_k": 64,
            "warp_m": 2,
            "warp_n": 2,
            "warp_tile_m": 32,
            "warp_tile_n": 32,
            "warp_tile_k": 16,
            "pipeline": "mem",
            "epilogue": "cshuffle",
            "lds_k_outer": True,
            "tap_outer_k": True,
            "halo_max_wo": max_wo,
        }
        base.update(kw)
        spec = DgradConvSpec(**base)
        ok, why = is_valid_dgrad_spec(spec, ARCH)
        self.assertTrue(ok, why)
        return spec

    def _problem(self, N, Hi, Wi, C, K, Y, X, g):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        return ConvProblem(
            N=N,
            Hi=Hi,
            Wi=Wi,
            C=C,
            K=K,
            Y=Y,
            X=X,
            pH=(Y - 1) // 2,
            pW=(X - 1) // 2,
            groups=g,
        )

    def _check(self, label, out, problem, dtype):
        ref = _dgrad_reference(problem, dtype)
        bad = (np.abs(out - ref) > 1e-2 + 1e-2 * np.abs(ref)) | ~np.isfinite(out)
        self.assertEqual(int(bad.sum()), 0, f"{label}: bad elements (NaN/Inf = bad)")

    def test_halo_tilings_match_reference(self):
        ran = 0
        for tlabel, kw in _HALO_TILINGS:
            for label, dtype, N, Hi, Wi, C, K, Y, X, g in _HALO_CASES:
                with self.subTest(case=label, tiling=tlabel):
                    spec = self._spec(Y, X, dtype, **kw)
                    p = self._problem(N, Hi, Wi, C, K, Y, X, g)
                    self.assertEqual((p.Ho, p.Wo), (p.Hi, p.Wi))
                    out = _dgrad_run_inprocess(spec, dtype, poison=True, problem=p)
                    self._check(f"{label}/{tlabel}", out, p, dtype)
                    ran += 1
        self.assertEqual(ran, len(_HALO_TILINGS) * len(_HALO_CASES))

    def test_halo_max_wo_does_not_change_the_result(self):
        # A binary sized for the problem's own width and one sized for a much
        # wider image compute the same dX bit for bit: the bucket changes
        # only the LDS the halo tile reserves and the rows the loader skips.
        for label, dtype, N, Hi, Wi, C, K, Y, X, g in _HALO_CASES:
            with self.subTest(case=label):
                p = self._problem(N, Hi, Wi, C, K, Y, X, g)
                tight = self._spec(Y, X, dtype, max_wo=Wi, dy_halo=2)
                wide = self._spec(Y, X, dtype, dy_halo=2)
                a = _dgrad_run_inprocess(tight, dtype, poison=True, problem=p)
                b = _dgrad_run_inprocess(wide, dtype, poison=True, problem=p)
                self.assertTrue(np.array_equal(a, b), label)
                self._check(label, a, p, dtype)


@unittest.skipUnless(ARCH in _MFMA_ARCHES, f"needs one of {_MFMA_ARCHES}")
class TestConvDgradResolvedSplitK(unittest.TestCase):
    """dX is accurate at the degree the split-K resolver picks, and at its cap.

    A one-tile output over a long reduction (N*Hi*Wi = 64 rows, Y*X*K = 18432)
    is where the cost model splits deepest: on gfx950 it resolves to about a
    hundred slices for bf16, each rounding its partial into the 16-bit dX.
    The override is held to the 16-bit atomic's accuracy limit, so a forced
    degree past it must come back at the limit and still be accurate.
    """

    def _problem(self):
        from kernels.common._conv_implicit_gemm_common import ConvProblem

        return ConvProblem(N=1, Hi=8, Wi=8, C=64, K=2048, Y=3, X=3, pH=1, pW=1)

    # The tile is the widest 32x32 atom the arch's MMA table offers for 16-bit
    # inputs (32x32x16 on gfx950, 32x32x8 on gfx90a/gfx942) and it must
    # validate. These tests are about the split-K degree and the 16-bit atomic.
    def _spec(self, dtype, split_k):
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )
        from rocke.core.arch import ArchTarget

        atom = ArchTarget.from_gfx(ARCH).mma.select_largest_k(
            family="mma", a_dtype=dtype, b_dtype=dtype, c_dtype="fp32", m=32, n=32
        )
        spec = DgradConvSpec(
            problem=self._problem(),
            name="rocke_test_dgrad_resolved_split_k",
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=64,
            tile_n=64,
            tile_k=32,
            warp_m=2,
            warp_n=2,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=atom.k,
            wave_size=64,
            epilogue="cshuffle",
            split_k=split_k,
        )
        ok, why = is_valid_dgrad_spec(spec, arch=ARCH)
        assert ok, why
        return spec

    def _resolve(self, dtype, **kw):
        from kernels.common.conv_split_k import resolve_conv_split_k

        return resolve_conv_split_k(
            "dgrad",
            self._problem(),
            arch=ARCH,
            dtype=dtype,
            tile_m=64,
            tile_n=64,
            tile_k=32,
            block_size=256,
            **kw,
        ).split_k

    def _assert_accurate(self, dtype, split_k):
        p = self._problem()
        got = _dgrad_run_inprocess(self._spec(dtype, split_k), dtype)
        ref = _dgrad_reference(p, dtype)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        # The benchmark's verify gate: peak-normalised max error.
        delta = float(np.abs(got - ref).max())
        self.assertLess(
            delta / max(float(np.abs(ref).max()), 1.0),
            5e-2,
            f"{dtype} split_k={split_k}",
        )

    def test_resolved_degree(self):
        from kernels.conv.split_k_planner import split_k_cost_model

        for dtype in ("bf16", "fp16"):
            with self.subTest(dtype=dtype):
                split_k = self._resolve(dtype)
                if split_k_cost_model(ARCH) is not None:
                    self.assertGreater(split_k, 1, "the shape is meant to split")
                self._assert_accurate(dtype, split_k)

    def test_override_past_the_16bit_atomic_limit(self):
        from kernels.common.conv_split_k import ATOMIC_16BIT_MAX_SPLIT_K

        for dtype in ("bf16", "fp16"):
            with self.subTest(dtype=dtype):
                split_k = self._resolve(dtype, override=2 * ATOMIC_16BIT_MAX_SPLIT_K)
                self.assertEqual(split_k, ATOMIC_16BIT_MAX_SPLIT_K)
                self._assert_accurate(dtype, split_k)


# TF32 is judged against conv_reference.tf32_reference_inputs (gfx942's native
# XF32 on masked inputs) with conv_reference.tf32_reference_tol, as in
# test_conv_fwd_correctness / test_conv_wgrad_correctness.

# Per arch, the two TF32 atoms as (warp_tile_m, warp_tile_n, warp_tile_k),
# 16x16 first.
_TF32_WARP_TILES = {
    "gfx950": ((16, 16, 32), (32, 32, 16)),
    "gfx942": ((16, 16, 8), (32, 32, 4)),
}


@unittest.skipUnless(
    ARCH in _TF32_WARP_TILES, "TF32 dgrad correctness needs gfx942 or gfx950"
)
class TestConvDgradTf32(unittest.TestCase):
    """fp32 storage, TF32 MMA (``mma_dtype="tf32"``) against a float64 reference.

    Built and launched in-process (``_dgrad_run_inprocess``), not through the
    benchmark driver, so every case pins exactly one spec.
    """

    def _check(
        self, *, warp_tile, tile_k, epilogue, split_k, stride, groups=1, Hi=14, K=64
    ):
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        C = 64 * groups
        K = K * groups
        problem = ConvProblem(
            N=2,
            Hi=Hi,
            Wi=Hi + 3,
            C=C,
            K=K,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
            groups=groups,
        )
        wm, wn, wk = warp_tile
        spec = DgradConvSpec(
            problem=problem,
            name="rocke_test_dgrad_tf32",
            data=ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32"),
            tile_m=64,
            tile_n=64,
            tile_k=tile_k,
            warp_m=2,
            warp_n=2,
            warp_tile_m=wm,
            warp_tile_n=wn,
            warp_tile_k=wk,
            wave_size=64,
            pipeline="mem",
            epilogue=epilogue,
            split_k=split_k,
        )
        ok, reason = is_valid_dgrad_spec(spec, ARCH)
        self.assertTrue(ok, reason)
        spec.validate()
        got = _dgrad_run_inprocess(spec, "fp32")
        ref = _dgrad_reference(spec.problem, "fp32", tf32=True)
        self.assertEqual(got.shape, ref.shape)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        rel = float(np.abs(got - ref).max()) / float(np.abs(ref).max())
        self.assertLess(
            rel, tf32_reference_tol(ARCH), f"relative-to-peak error {rel:.3e}"
        )

    def test_cases(self):
        for warp_tile, tile_k in zip(_TF32_WARP_TILES[ARCH], (64, 32)):
            for epilogue in ("default", "cshuffle"):
                for split_k in (1, 2):
                    for stride in (1, 2):
                        with self.subTest(
                            warp_tile=warp_tile,
                            epilogue=epilogue,
                            split_k=split_k,
                            stride=stride,
                        ):
                            self._check(
                                warp_tile=warp_tile,
                                tile_k=tile_k,
                                epilogue=epilogue,
                                split_k=split_k,
                                stride=stride,
                            )

    def test_grouped(self):
        for split_k in (1, 2):
            with self.subTest(split_k=split_k):
                self._check(
                    warp_tile=_TF32_WARP_TILES[ARCH][1],
                    tile_k=32,
                    epilogue="cshuffle",
                    split_k=split_k,
                    stride=2,
                    groups=2,
                )

    def test_k_not_tile_aligned(self):
        # gemm_k = 9 * 48 is not a multiple of tile_k = 64: the last tile reads
        # past real K and relies on the buffer OOB clamp returning zero.
        self._check(
            warp_tile=_TF32_WARP_TILES[ARCH][0],
            tile_k=64,
            epilogue="default",
            split_k=1,
            stride=1,
            Hi=13,
            K=48,
        )

    def test_stride1_and_patch_k_loops(self):
        # The tap-outer K loop, its dY halo forms and the patch (one-GEMM)
        # decomposition read their fragments through the same TF32 path as
        # the tilde K loop; pin that each still feeds the TF32 atom.
        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        data = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
        same = ConvProblem(N=2, Hi=14, Wi=14, C=64, K=64, Y=3, X=3, pH=1, pW=1)
        patch = ConvProblem(N=2, Hi=28, Wi=28, C=64, K=64, Y=2, X=2, sH=2, sW=2)
        cases = [
            ("tap_outer_k", dict(tap_outer_k=True), same),
            ("dy_halo=1", dict(tap_outer_k=True, dy_halo=1, halo_max_wo=14), same),
            ("dy_halo=2", dict(tap_outer_k=True, dy_halo=2, halo_max_wo=14), same),
            ("patch", dict(patch=True), patch),
        ]
        for warp_tile in _TF32_WARP_TILES[ARCH]:
            for label, knobs, p in cases:
                with self.subTest(warp_tile=warp_tile, knobs=label):
                    spec = DgradConvSpec(
                        problem=p,
                        data=data,
                        tile_m=64,
                        tile_n=64,
                        tile_k=64,
                        warp_m=2,
                        warp_n=2,
                        warp_tile_m=warp_tile[0],
                        warp_tile_n=warp_tile[1],
                        warp_tile_k=warp_tile[2],
                        epilogue="cshuffle",
                        **knobs,
                    )
                    ok, reason = is_valid_dgrad_spec(spec, ARCH)
                    self.assertTrue(ok, reason)
                    got = _dgrad_run_inprocess(spec, "fp32", seed=0)
                    ref = _dgrad_reference(p, "fp32", seed=0, tf32=True)
                    rel = float(np.abs(got - ref).max()) / float(np.abs(ref).max())
                    self.assertLess(
                        rel,
                        tf32_reference_tol(ARCH),
                        f"relative-to-peak error {rel:.3e}",
                    )


@unittest.skipUnless(
    ARCH == "gfx950",
    arch_skip_reason(("gfx950",), "the cached split-K cshuffle dgrad is gfx950"),
)
class TestConvDgradSplitKCshuffle(unittest.TestCase):
    """Split-K with the cshuffle epilogue: the LDS-staged tile is atomic-added
    into dX through the tilde address function (packed pairs for 16-bit dX).

    The geometry of the cached split-K kernels (16x16x32 atom, K-outer B, 8-wide
    loads); the atomic accumulation order is not deterministic, so dX is held
    to the float64 reference within tolerance. Each case is launched on a
    problem other than its build probe, as an AOT binary is.
    """

    def _check(
        self,
        dtype,
        *,
        split_k,
        vec_c=2,
        stride=1,
        groups=1,
        C=64,
        K=128,
        Hi=14,
        tile_m=32,
        tile_n=128,
        pipeline="mem",
    ):
        from benchmarks.common.benchmark_implicit_gemm_conv import parse_miopen_cmd
        from kernels.common.conv_implicit_gemm import ConvDataSpec
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        kw = "convbfp16" if dtype == "bf16" else "convfp16"

        def problem(n, h):
            return parse_miopen_cmd(
                f"./MIOpenDriver {kw} -n {n} -c {C} -H {h} -W {h + 3} -k {K} "
                f"-y 3 -x 3 -p 1 -q 1 -u {stride} -v {stride} -l 1 -j 1 -m conv "
                f"-g {groups} -F 2 -t 1"
            )[0]

        spec = DgradConvSpec(
            problem=problem(1, 8),
            name="rocke_test_dgrad_sk_cshuffle",
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=64,
            warp_m=2,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            wave_size=64,
            pipeline=pipeline,
            epilogue="cshuffle",
            lds_k_outer=True,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=vec_c,
            split_k=split_k,
        )
        ok, reason = is_valid_dgrad_spec(spec, ARCH)
        self.assertTrue(ok, reason)
        spec.validate()
        p = problem(2, Hi)
        got = _dgrad_run_inprocess(spec, dtype, problem=p)
        ref = _dgrad_reference(p, dtype)
        self.assertFalse(np.isnan(got).any(), "dX contains NaN")
        delta = float(np.abs(got - ref).max())
        scale = float(np.abs(ref).max())
        self.assertLess(delta / max(scale, 1e-6), 2e-2)

    def test_fp16_stride1_split4(self):
        self._check("fp16", split_k=4)

    def test_bf16_stride2_split2(self):
        # The tilde sub-GEMMs: dX rows a sub-GEMM skips stay untouched.
        self._check("bf16", split_k=2, stride=2, Hi=15)

    def test_fp16_grouped_split8_compv3(self):
        # The group base in the dX address; kpg = 64 split eight ways.
        self._check(
            "fp16", split_k=8, groups=2, C=128, K=128, tile_m=64, pipeline="compv3"
        )

    def test_fp16_width8_split16(self):
        # Four packed pairs per lane; tiles past the channel run are masked.
        self._check("fp16", split_k=16, vec_c=8, C=72, tile_m=64, tile_n=64)


@unittest.skipUnless(ARCH in _MFMA_ARCHES, f"needs one of {_MFMA_ARCHES}")
class TestConvDgradRegKnobs(unittest.TestCase):
    """``lds_frag_window`` and ``stage_ab_sequential`` register-reduction knobs.

    Neither knob changes the MFMA reduction order, so each knob-on kernel must
    match the knob-off baseline bit for bit and match the float64 reference on
    a NaN-poisoned dX buffer.
    """

    def _check(
        self,
        dtype: str,
        *,
        Hi: int = 16,
        Wi: int = 16,
        C: int = 64,
        K: int = 64,
        stride: int = 1,
        tile_m: int = 64,
        tile_n: int = 64,
        tile_k: int = 64,
        warp_m: int = 2,
        warp_n: int = 2,
        pipeline: str = "compv3",
        lds_k_outer: bool = True,
        uniform_k_decode: bool = False,
        tap_outer_k: bool = False,
        lds_frag_window: int = 1,
        stage_ab_sequential: bool = True,
    ) -> None:
        from rocke.core.arch import ArchTarget

        from kernels.common._conv_implicit_gemm_common import (
            ConvDataSpec,
            ConvProblem,
        )
        from kernels.common.conv_implicit_gemm_dgrad import (
            DgradConvSpec,
            is_valid_dgrad_spec,
        )

        problem = ConvProblem(
            N=2,
            Hi=Hi,
            Wi=Wi,
            C=C,
            K=K,
            Y=3,
            X=3,
            sH=stride,
            sW=stride,
            pH=1,
            pW=1,
            dH=1,
            dW=1,
            groups=1,
        )
        atom = ArchTarget.from_gfx(ARCH).mma.select_largest_k(
            family="mma",
            a_dtype=dtype,
            b_dtype=dtype,
            c_dtype="fp32",
            m=32,
            n=32,
            k_max=tile_k,
        )
        self.assertIsNotNone(atom, f"no 32x32 MMA atom for {dtype} on {ARCH}")
        common = dict(
            problem=problem,
            name="rocke_test_dgrad_reg_knobs",
            data=ConvDataSpec(dtype_a=dtype, dtype_b=dtype, dtype_d=dtype),
            tile_m=tile_m,
            tile_n=tile_n,
            tile_k=tile_k,
            warp_m=warp_m,
            warp_n=warp_n,
            warp_tile_m=32,
            warp_tile_n=32,
            warp_tile_k=atom.k,
            wave_size=64,
            pipeline=pipeline,
            epilogue="cshuffle",
            lds_k_outer=lds_k_outer and ARCH == "gfx950",
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=8,
            uniform_k_decode=uniform_k_decode,
            tap_outer_k=tap_outer_k,
        )
        base_spec = DgradConvSpec(**common)
        knob_spec = DgradConvSpec(
            **common,
            lds_frag_window=lds_frag_window,
            stage_ab_sequential=stage_ab_sequential,
        )
        for spec in (base_spec, knob_spec):
            ok, reason = is_valid_dgrad_spec(spec, ARCH)
            self.assertTrue(ok, reason)
            spec.validate()

        base_out = _dgrad_run_inprocess(base_spec, dtype, poison=True)
        knob_out = _dgrad_run_inprocess(knob_spec, dtype, poison=True)
        ref = _dgrad_reference(problem, dtype)
        self.assertFalse(np.isnan(knob_out).any(), "dX contains NaN")
        self.assertTrue(
            np.array_equal(base_out, knob_out),
            "lds_frag_window / stage_ab_sequential must match knob-off baseline "
            f"bit for bit; max |diff| = {float(np.abs(base_out - knob_out).max())}",
        )
        delta = float(np.abs(knob_out - ref).max())
        scale = float(np.abs(ref).max())
        self.assertLess(delta / max(scale, 1e-6), 2e-2)

    def test_compv3_bf16_stride2_lfw1_seqab(self):
        # Motivating 128x128x64 compv3 stride-2 stem tile on gfx950 (64x64x64 on
        # smaller-LDS MFMA arches).
        if ARCH == "gfx950":
            tile_kw = dict(tile_m=128, tile_n=128, warp_m=1, warp_n=4)
        else:
            tile_kw = dict(tile_m=64, tile_n=64, warp_m=2, warp_n=2)
        self._check(
            "bf16",
            Hi=16,
            Wi=16,
            C=32,
            K=64,
            stride=2,
            pipeline="compv3",
            lds_k_outer=True,
            uniform_k_decode=True,
            lds_frag_window=1,
            stage_ab_sequential=True,
            **tile_kw,
        )

    def test_compv3_fp16_stride1_lfw1_seqab(self):
        # Plain K loop (uniform_k_decode=False) with non-aligned Hi/Wi/K.
        self._check(
            "fp16",
            Hi=13,
            Wi=15,
            C=64,
            K=48,
            stride=1,
            pipeline="compv3",
            lds_k_outer=True,
            uniform_k_decode=False,
            lds_frag_window=1,
            stage_ab_sequential=True,
        )

    def test_mem_bf16_mouter_lfw1_seqab(self):
        # mem pipeline + M-outer LDS layout + stride-2 tilde sub-GEMMs.
        self._check(
            "bf16",
            Hi=14,
            Wi=14,
            C=64,
            K=64,
            stride=2,
            pipeline="mem",
            lds_k_outer=False,
            uniform_k_decode=False,
            lds_frag_window=1,
            stage_ab_sequential=True,
        )

    def test_tap_outer_k_lfw1(self):
        # lds_frag_window=1 on the tap_outer_k K-loop path (stage_ab_sequential
        # is refused with tap_outer_k).
        self._check(
            "bf16",
            Hi=14,
            Wi=14,
            C=64,
            K=64,
            stride=1,
            pipeline="compv3",
            lds_k_outer=True,
            uniform_k_decode=False,
            tap_outer_k=True,
            lds_frag_window=1,
            stage_ab_sequential=False,
        )


def test_the_pinned_sample_is_the_sweeps_draw():
    """``SWEEP_SAMPLE_TILINGS`` is what the dgrad sweep's ``--sample`` draws
    from its grid today, in order, so a change to the sweep's axes or its
    sampling rule fails here instead of silently changing what
    ``TestConvDgradCorrectness`` and ``TestConvDgradCorrectnessFullSample``
    cover."""
    drawn = sample_combos(
        dgrad_sweep_grid((1,)), SWEEP_SAMPLE_FRACTION, SWEEP_SAMPLE_SEED
    )
    assert [tuple(combo)[:-1] for combo in drawn] == list(SWEEP_SAMPLE_TILINGS)


def _tile_k_rule(combo):
    """A stand-in sweep-candidate rule for the class-sample tests: a combo is a
    candidate unless its tile_k is 16. Earlier combos take longer, so their
    builds finish out of order."""
    time.sleep(0.002 * (combo.tile_m % 7))
    return None if combo.tile_k == 16 else ("built", combo)


def _expected_first_candidates(combos, per_class):
    """The first ``per_class`` combos of each class that ``_tile_k_rule`` takes,
    classes in their first appearance, and how many non-candidates come before
    the last of them in their class."""
    groups: dict = {}
    for combo in combos:
        groups.setdefault((combo.pipeline, combo.epilogue), []).append(combo)
    expected, not_candidates = [], 0
    for members in groups.values():
        taken = 0
        for combo in members:
            if taken == per_class:
                break
            if combo.tile_k == 16:
                not_candidates += 1
            else:
                expected.append(combo)
                taken += 1
    return expected, not_candidates


@pytest.mark.parametrize("per_class", [1, 2, 5])
def test_the_class_sample_takes_the_first_candidates_of_each_class(per_class):
    combos = sweep_sample(1)[:80]
    with ThreadPoolExecutor(max_workers=8) as pool:
        sample = first_candidates_per_class(
            combos, per_class, lambda combo: pool.submit(_tile_k_rule, combo)
        )
    expected, not_candidates = _expected_first_candidates(combos, per_class)
    assert [combo for combo, _ in sample.checked] == expected
    assert [built for _, built in sample.checked] == [("built", c) for c in expected]
    assert sample.not_candidates == not_candidates
    assert sample.failures == []


def test_a_class_sample_build_that_raises_is_a_failure_and_is_not_replaced():
    combos = sweep_sample(1)[:80]
    broken = combos[0]

    def build(combo):
        if combo == broken:
            raise RuntimeError("compile failed")
        return _tile_k_rule(combo)

    with ThreadPoolExecutor(max_workers=8) as pool:
        sample = first_candidates_per_class(
            combos, 2, lambda combo: pool.submit(build, combo)
        )
    assert sample.failures == [
        f"{broken}: build/compile raised RuntimeError('compile failed')"
    ]
    group = (broken.pipeline, broken.epilogue)
    in_group = [c for c, _ in sample.checked if (c.pipeline, c.epilogue) == group]
    assert len(in_group) == 1


def test_a_class_sample_of_no_combo_per_class_is_refused():
    with pytest.raises(ValueError, match="per_class=0, expected at least 1"):
        first_candidates_per_class(sweep_sample(1)[:4], 0, lambda combo: None)


def test_the_full_sample_takes_every_candidate_in_order():
    combos = sweep_sample(1)[:40]
    with ThreadPoolExecutor(max_workers=8) as pool:
        sample = every_candidate(combos, lambda combo: pool.submit(_tile_k_rule, combo))
    assert [combo for combo, _ in sample.checked] == [
        c for c in combos if c.tile_k != 16
    ]
    assert sample.not_candidates == sum(c.tile_k == 16 for c in combos)
