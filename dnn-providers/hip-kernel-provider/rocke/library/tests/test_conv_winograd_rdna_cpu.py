# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests of the RDNA4 (gfx1200 / gfx1201 / gfx12-generic) Winograd AOT grid
of :mod:`benchmarks.common.benchmark_winograd_aot`.

* the RDNA4 grid: transforms that fit 64 KB of LDS, the K3 kernels named by
  conv-cache labels (each label is a job the target's forward AOT grid
  builds), the dgrad weight-flip aux; the other targets' grid is untouched;
* the stride-1 dgrad runs as the forward conv of dY with the flipped filter,
  on RDNA4 only; the case's host-side inverse flip.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.common import benchmark_winograd_aot as A
from kernels.common._conv_implicit_gemm_common import ConvProblem


@pytest.mark.parametrize("arch", A.WINO_RDNA_ARCHS)
def test_rdna_grid(arch):
    from kernels.conv.kernel_identity import KernelIdentity

    jobs = A._job_list(arch)
    kinds = [k for k, _ in jobs]
    assert set(kinds) == {"T", "J", "A"}
    assert kinds.count("A") == 1
    assert all(A._rdna_lds_fits(s) for k, s in jobs if k == "T")
    tiles = {(s.mh, s.mw) for k, s in jobs if k == "T" and hasattr(s, "mh")}
    assert tiles == set(A.WINO_RDNA_TILES)
    labels = [p[0] for k, p in jobs if k == "J"]
    assert len(labels) == len(set(labels)) == len(A.WINO_RDNA_K3_GEOMETRIES[arch])
    for label in labels:
        ident, job = A._rdna_k3_job(label)
        assert ident.label() == label
        assert job.identity == ident
        assert ident.arch == arch and ident.direction == "fwd" and ident.grouped
        assert KernelIdentity.from_label(label) == ident


def test_rdna_lds_filter():
    from kernels.common import conv_winograd_fwd_rt as R

    specs = R.aot_stage_specs()
    dropped = [s for s in specs if not A._rdna_lds_fits(s)]
    assert dropped and all(
        type(s).__name__ == "RtInputSpec" and s.lds[0] for s in dropped
    )


@pytest.mark.parametrize("arch", ["gfx1250", "gfx950"])
def test_other_targets_grid_unchanged(arch):
    kinds = {k for k, _ in A._job_list(arch)}
    assert kinds == {"T", "W", "I"}


@pytest.mark.parametrize("arch", ["gfx11-generic", "gfx1100", "gfx942"])
def test_no_rdna4_rows_elsewhere(arch):
    kinds = {k for k, _ in A._job_list(arch)}
    assert not kinds & {"J", "A"}


def test_dgrad_case_reason():
    p = ConvProblem(N=4, Hi=32, Wi=32, C=512, K=256, Y=3, X=3, pH=1, pW=1)
    assert A.winograd_case_reason(p, "fp16", "dgrad") is not None
    assert A.winograd_case_reason(p, "fp16", "dgrad", dgrad_ok=True) is None
    q = A._dgrad_fwd_problem(p)
    assert (q.C, q.K, q.Hi, q.Wi, q.pH, q.pW) == (256, 512, 32, 32, 1, 1)
    assert (q.Ho, q.Wo) == (p.Hi, p.Wi)
    s2 = ConvProblem(N=4, Hi=32, Wi=32, C=512, K=256, Y=3, X=3, pH=1, pW=1, sH=2, sW=2)
    assert A.winograd_case_reason(s2, "fp16", "dgrad", dgrad_ok=True) is not None
    g2 = ConvProblem(N=4, Hi=32, Wi=32, C=512, K=256, Y=3, X=3, pH=1, pW=1, groups=2)
    assert A._dgrad_fwd_problem(g2) is None


def test_unflip_inverts_the_kernel_flip():
    """Case holds W' (the forward filter) and uploads W = _unflip_filter(W');
    the weight-flip kernel's map applied to that W gives W' back."""
    from types import SimpleNamespace

    d = SimpleNamespace(C=16, K=24, Y=3, X=3)
    wt = np.arange(d.C * d.Y * d.X * d.K, dtype=np.uint16)
    w0 = A._unflip_filter(wt, d)
    assert w0.shape == (d.K, d.Y, d.X, d.C)
    # The kernel's map: W'[c][y][x][k] = W[k][Y-1-y][X-1-x][c].
    again = w0[:, ::-1, ::-1, :].transpose(3, 1, 2, 0)
    np.testing.assert_array_equal(again.reshape(-1), wt)


def test_k3_labels_in_the_forward_grid():
    """Every K3 label is a valid job of the target's forward AOT grid."""
    from benchmarks.common.kernel_sweep import enumerate_jobs
    from rocke.core.arch import ArchTarget

    arch = "gfx1201"
    want = {A._rdna_k3_label(g, "fp16", arch) for g in A.WINO_RDNA_K3_GEOMETRIES[arch]}
    have = set()
    for job in enumerate_jobs(
        arch=arch,
        dtype="fp16",
        target=ArchTarget.from_gfx(arch),
        directions=["fwd"],
        validate=False,
        jobs=1,
    ):
        label = job.identity.label()
        if label in want:
            have.add(label)
    assert have == want
