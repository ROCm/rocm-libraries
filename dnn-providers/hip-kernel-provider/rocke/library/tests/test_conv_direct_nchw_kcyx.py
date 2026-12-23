# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The native-NCHW knobs that read the graph's own filter, and the stride-1
dgrad through the forward kernel.

* ``DirectNchwFwdSpec.w_kcyx``: the forward reads the KCYX filter in place
  (no per-call KRSC repack), with ``c_mask`` (C % 8 != 0) element by element.
* ``DirectNchwFwdSpec.w_flip``: the forward of the transposed problem
  (``dgrad_4c_transposed_problem``) with the filter rotated in its loads -- the
  stride-1 dgrad (variant ``direct_nchw_dgrad_fprop``), from the dgrad's CYXK
  repack, or with ``w_kcyx`` from the graph's KCYX filter.
* ``DirectNchwDgradSpec.w_kcyx``: the dgrad reads the KCYX filter in place.
* The forward's persistent ``w_tail`` loop and its grouped split-C.

Host checks run everywhere; the GPU checks compare against the float64
references of :mod:`tests._direct_nchw_numeric` in native NCHW (no torch, no
device-side transpose) and skip without a gfx950 device.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.runtime.device_array import DeviceArray
from rocke.runtime.hip_module import get_device_arch

from kernels.common.conv_direct_grouped import (
    DirectConvProblem,
    dgrad_4c_transposed_problem,
)
from kernels.common.conv_direct_nchw_dgrad import (
    DirectNchwDgradSpec,
    build_direct_conv_nchw_dgrad,
    is_valid_direct_nchw_dgrad_spec,
    repack_weights_cyxk,
)
from kernels.common.conv_direct_nchw_fwd import (
    DirectNchwFwdSpec,
    build_direct_conv_nchw_fwd,
    is_valid_direct_nchw_fwd_spec,
    repack_weights_krsc,
)

from ._direct_conv_numeric import launch_direct_kernel
from ._direct_nchw_numeric import (
    nchw_dgrad_reference,
    nchw_fwd_reference,
    peak_error,
    poisoned,
    stored_uniform,
)

TOL = {"fp16": 5e-3, "bf16": 1.5e-2}
GPU_ARCH = get_device_arch(0)
_GPU_SKIP = "" if GPU_ARCH == "gfx950" else f"needs a gfx950 device (got {GPU_ARCH!r})"


def _p(
    N, H, W, C, K, F=3, P=1, stride=1, groups=1, dtype="fp16", KW=None, PW=-1, dil=1
):
    """Problem with ``C`` / ``K`` the totals (per group: ``C / groups``)."""
    return DirectConvProblem(
        N=N,
        H=H,
        W=W,
        groups=groups,
        cpg=C // groups,
        kpg=K // groups,
        KH=F,
        KW=F if KW is None else KW,
        PAD=P,
        pad_w=PW,
        stride=stride,
        dtype=dtype,
        dil_h=dil[0] if isinstance(dil, tuple) else dil,
        dil_w=dil[1] if isinstance(dil, tuple) else dil,
    )


def _fwd(p, **kw):
    base = dict(tile_i=8, tile_j=32, tile_k=64, ck=32, waves_m=2, waves_n=2)
    if p.stride == 2:
        base.update(tile_i=4)
    if p.groups > 1:
        base.update(grouped=True, tile_k=32, atom="16x16x32")
    base.update(kw)
    return DirectNchwFwdSpec(problem=p, **base)


def _dgrad(p, **kw):
    base = dict(tile_i=8, tile_j=32, tile_c=64, ck=32, waves_m=2, waves_n=2)
    if p.stride == 2:
        base.update(tile_i=4)
    if p.groups > 1:
        base.update(grouped=True, tile_c=32, atom="16x16x32")
    base.update(kw)
    return DirectNchwDgradSpec(problem=p, **base)


def _fprop(p, **kw):
    """The forward kernel as the stride-1 dgrad of forward problem ``p``."""
    return _fwd(
        dgrad_4c_transposed_problem(p),
        w_flip=True,
        name="conv_direct_nchw_dgrad_fprop",
        **kw,
    )


# ---------------------------------------------------------------------------
# host checks
# ---------------------------------------------------------------------------


class TestKcyxHost(unittest.TestCase):
    def _ok(self, spec):
        ok, why = is_valid_direct_nchw_fwd_spec(spec, "gfx950")
        self.assertTrue(ok, f"{spec.kernel_name()}: {why}")

    def _refused(self, spec, text):
        ok, why = is_valid_direct_nchw_fwd_spec(spec, "gfx950")
        self.assertFalse(ok, spec.kernel_name())
        self.assertIn(text, why)

    def test_name_tokens(self):
        p = _p(1, 16, 32, 64, 64)
        self.assertTrue(_fwd(p, w_kcyx=True).kernel_name().endswith("_wk"))
        self.assertTrue(_fprop(p).kernel_name().endswith("_wf"))
        self.assertTrue(_fprop(p, w_kcyx=True).kernel_name().endswith("_wf_wk"))
        d = _dgrad(p, w_kcyx=True)
        self.assertTrue(d.kernel_name().endswith("_wk"))
        self.assertTrue(
            _fwd(replace(p, dtype="bf16"), w_kcyx=True)
            .kernel_name()
            .endswith("_wk_bf16")
        )

    def test_fwd_refusals(self):
        p = _p(1, 16, 32, 64, 64)
        self._refused(_fprop(_p(1, 16, 32, 64, 64, stride=2)), "w_flip")
        self._refused(_fprop(_p(1, 16, 32, 64, 64, dil=2, P=2)), "w_flip")
        self._refused(_fprop(p, w_kcyx=True, persist=1), "no persist")
        # K' * KH * KW of the transposed problem (= the dgrad's C * 9) % 8.
        self._refused(
            _fprop(_p(1, 16, 32, 12, 64), w_kcyx=True),
            "w_kcyx with w_flip: K * KH * KW % 8",
        )
        self._ok(_fprop(_p(1, 16, 32, 16, 64), w_kcyx=True))
        # c_mask pads C in registers only on the forward: no w_flip with it.
        cm = dict(c_mask=True, atom="32x32x8", ck=8, lds_pad=0, stage_group=4)
        self._ok(_fprop(_p(1, 16, 32, 8, 12), **cm))
        self._refused(
            _fprop(_p(1, 16, 32, 8, 12), w_kcyx=True, **cm),
            "w_kcyx with c_mask: no w_flip",
        )
        # The small-K kernel reads the KRSC copy only.
        from kernels.common.conv_direct_nchw_fwd import nchw_fwd_knobs

        smallk = next(iter(nchw_fwd_knobs(1, 4)))
        self._ok(_fwd(_p(1, 16, 32, 64, 4), **smallk))
        self._refused(
            _fwd(_p(1, 16, 32, 64, 4), w_kcyx=True, **smallk), "w_kcyx: no smallk"
        )
        self._refused(
            _fwd(_p(1, 16, 32, 64, 64, groups=4), persist=1), "grouped: persist"
        )

    def test_fwd_accepts(self):
        self._ok(_fwd(_p(1, 16, 30, 64, 64), w_tail=True, persist=2, persist_ep=1))
        self._ok(_fwd(_p(1, 8, 8, 512, 256, groups=4), split_c=4))
        self._ok(_fwd(_p(1, 16, 32, 64, 64), w_kcyx=True, persist=1))
        self._ok(_fprop(_p(1, 16, 32, 128, 128, groups=4), w_kcyx=True))
        self._ok(
            _fwd(
                _p(1, 32, 32, 3, 64, F=7, P=3, stride=2),
                w_kcyx=True,
                c_mask=True,
                atom="32x32x8",
                ck=8,
                lds_pad=0,
                stage_group=4,
            )
        )

    def test_weight_alignment(self):
        cm = dict(atom="32x32x8", ck=8, lds_pad=0, stage_group=4, c_mask=True)
        p = _p(1, 16, 32, 3, 64)
        self.assertEqual(_fwd(p, **cm).weight_c_align, 8)
        self.assertEqual(_fwd(p, w_kcyx=True, **cm).weight_c_align, 1)

    def test_dgrad_refusals(self):
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _dgrad(
                _p(1, 16, 32, 64, 5), w_kcyx=True, c_mask=True, atom="32x32x8", ck=8
            ),
            "gfx950",
        )
        self.assertFalse(ok)
        self.assertIn("w_kcyx", why)
        ok, why = is_valid_direct_nchw_dgrad_spec(
            _dgrad(_p(1, 16, 32, 64, 64), w_kcyx=True), "gfx950"
        )
        self.assertTrue(ok, why)

    def test_knobs_change_the_binary_only_when_set(self):
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        def ll(spec, build):
            return lower_kernel_to_llvm(build(spec, "gfx950"), arch="gfx950")

        p = _p(1, 16, 32, 64, 64)
        base = ll(_fwd(p), build_direct_conv_nchw_fwd)
        outs = {
            ll(_fwd(p, w_kcyx=True), build_direct_conv_nchw_fwd),
            ll(_fwd(p, w_flip=True), build_direct_conv_nchw_fwd),
            ll(_fwd(p, w_flip=True, w_kcyx=True), build_direct_conv_nchw_fwd),
        }
        self.assertEqual(len(outs), 3)
        self.assertNotIn(base, outs)
        self.assertNotEqual(
            ll(_dgrad(p, w_kcyx=True), build_direct_conv_nchw_dgrad),
            ll(_dgrad(p), build_direct_conv_nchw_dgrad),
        )


# ---------------------------------------------------------------------------
# GPU checks
# ---------------------------------------------------------------------------


def _launch(spec, build, kernarg_problem, a, w, out_shape, dtype):
    """Compile ``spec``, launch it on stored ``a`` / ``w`` with the forward
    kernargs of ``kernarg_problem``; returns the decoded float64 output (the
    split-C fp32 slabs summed on the host)."""
    from rocke import compile_kernel

    art = compile_kernel(build(spec, "gfx950"), arch="gfx950")
    sc = getattr(spec, "split_c", 1)
    if sc > 1:
        out = DeviceArray(np.full((sc, *out_shape), np.nan, np.float32), "fp32")
    else:
        out = DeviceArray(poisoned(out_shape, dtype), dtype)
    bufs = (DeviceArray(a, dtype), DeviceArray(w, dtype), out)
    launch_direct_kernel(
        art,
        kernarg_problem,
        bufs,
        grid=spec.grid(),
        block=(spec.threads_per_block, 1, 1),
        dtype=dtype,
    )
    host = out.read()
    if sc > 1:
        return host.astype(np.float64).sum(axis=0), True
    return host, False


def _rel(out, ref, dtype, is_f32):
    if is_f32:
        if not np.isfinite(out).all():
            return float("inf")
        return float(np.abs(out - ref).max() / max(float(np.abs(ref).max()), 1.0))
    return peak_error(out, ref, dtype)


@pytest.mark.gpu
@unittest.skipIf(_GPU_SKIP, _GPU_SKIP)
class TestKcyxGpu(unittest.TestCase):
    def _check(self, rel, spec, p):
        tag = f"{spec.kernel_name()} N{p.N}H{p.H}W{p.W}C{p.total_c}K{p.total_k}g{p.groups}"
        print(
            f"  {'PASS' if rel < TOL[p.dtype] else 'FAIL'} {tag} rel={rel:.2e}",
            flush=True,
        )
        self.assertLess(rel, TOL[p.dtype], tag)

    def _run_fwd(self, spec):
        p = spec.problem
        ok, why = is_valid_direct_nchw_fwd_spec(spec, "gfx950")
        self.assertTrue(ok, why)
        rng = np.random.default_rng(0)
        X = stored_uniform(rng, (p.N, p.total_c, p.H, p.W), p.dtype)
        W = stored_uniform(rng, (p.total_k, p.cpg, p.KH, p.KW), p.dtype)
        ref = nchw_fwd_reference(
            p, storage.decode(X, p.dtype), storage.decode(W, p.dtype)
        )
        w = W if spec.w_kcyx else repack_weights_krsc(W, spec.weight_c_align)
        out, f32 = _launch(
            spec,
            build_direct_conv_nchw_fwd,
            p,
            X,
            np.ascontiguousarray(w),
            (p.N, p.total_k, p.Ho, p.Wo),
            p.dtype,
        )
        self._check(_rel(out, ref, p.dtype, f32), spec, p)

    def _run_fprop(self, pd, **kw):
        """Forward problem ``pd``'s dgrad through the forward kernel."""
        spec = _fprop(pd, **kw)
        ok, why = is_valid_direct_nchw_fwd_spec(spec, "gfx950")
        self.assertTrue(ok, why)
        rng = np.random.default_rng(1)
        dY = stored_uniform(rng, (pd.N, pd.total_k, pd.Ho, pd.Wo), pd.dtype)
        W = stored_uniform(rng, (pd.total_k, pd.cpg, pd.KH, pd.KW), pd.dtype)
        ref = nchw_dgrad_reference(
            pd, storage.decode(dY, pd.dtype), storage.decode(W, pd.dtype)
        )
        # The transposed problem's C' is the dgrad's K: c_mask pads it to
        # weight_c_align in the CYXK copy.
        w = (
            W
            if spec.w_kcyx
            else repack_weights_cyxk(W, spec.weight_c_align, groups=pd.groups)
        )
        out, f32 = _launch(
            spec,
            build_direct_conv_nchw_fwd,
            spec.problem,
            dY,
            np.ascontiguousarray(w),
            (pd.N, pd.total_c, pd.H, pd.W),
            pd.dtype,
        )
        self._check(_rel(out, ref, pd.dtype, f32), spec, pd)

    def _run_dgrad(self, spec):
        p = spec.problem
        ok, why = is_valid_direct_nchw_dgrad_spec(spec, "gfx950")
        self.assertTrue(ok, why)
        rng = np.random.default_rng(2)
        dY = stored_uniform(rng, (p.N, p.total_k, p.Ho, p.Wo), p.dtype)
        W = stored_uniform(rng, (p.total_k, p.cpg, p.KH, p.KW), p.dtype)
        ref = nchw_dgrad_reference(
            p, storage.decode(dY, p.dtype), storage.decode(W, p.dtype)
        )
        w = (
            W
            if spec.w_kcyx
            else repack_weights_cyxk(W, spec.weight_k_align, groups=p.groups)
        )
        out, f32 = _launch(
            spec,
            build_direct_conv_nchw_dgrad,
            p,
            dY,
            np.ascontiguousarray(w),
            (p.N, p.total_c, p.H, p.W),
            p.dtype,
        )
        self._check(_rel(out, ref, p.dtype, f32), spec, p)

    def test_fwd_kcyx(self):
        cases = [
            (_p(2, 16, 32, 64, 64), {}),
            (_p(1, 20, 40, 64, 96), {}),
            (_p(1, 16, 32, 128, 64, stride=2), {}),
            (_p(1, 16, 32, 128, 64, stride=2), dict(col_split=True)),
            (_p(1, 16, 32, 64, 64, F=5, P=2), {}),
            (_p(1, 12, 32, 48, 64), dict(c_tail=True)),
            (_p(2, 12, 30, 64, 64), dict(w_tail=True)),
            (_p(1, 12, 32, 128, 128, groups=4), {}),
            # Odd widths: the KCYX tail-end fix (it only fires at an odd W).
            (_p(1, 12, 31, 64, 64), dict(w_tail=True)),
            (_p(1, 12, 31, 128, 128, groups=4), dict(w_tail=True)),
            (_p(1, 12, 32, 96, 128, groups=4), dict(c_tail=True)),
            (_p(1, 24, 64, 64, 64), dict(persist=2, persist_ep=1, num_cus=8)),
            (_p(1, 16, 32, 64, 64, dtype="bf16"), {}),
        ]
        for p, kw in cases:
            with self.subTest(p=p, **kw):
                self._run_fwd(_fwd(p, w_kcyx=True, **kw))

    def test_fwd_kcyx_c_mask(self):
        cm = dict(
            atom="32x32x8", ck=8, lds_pad=0, stage_group=4, c_mask=True, w_kcyx=True
        )
        cases = [
            (_p(1, 21, 40, 3, 64, F=7, P=3, stride=2), {}),
            (_p(1, 20, 48, 3, 64, F=7, P=3, stride=2), dict(col_split=True)),
            (_p(2, 12, 32, 3, 64), {}),
            (_p(1, 12, 32, 12, 64), {}),
            (_p(1, 15, 29, 3, 32, P=0, stride=2), dict(w_tail=True)),
            (_p(1, 14, 32, 4, 64, dtype="bf16"), {}),
        ]
        for p, kw in cases:
            with self.subTest(p=p, **kw):
                self._run_fwd(_fwd(p, **dict(cm, **kw)))

    def test_fwd_persist_w_tail(self):
        for W in (30, 65):
            for kw in (dict(persist=1), dict(persist=2, persist_ep=1)):
                with self.subTest(W=W, **kw):
                    self._run_fwd(
                        _fwd(_p(2, 13, W, 64, 64), w_tail=True, num_cus=8, **kw)
                    )
        self._run_fwd(
            _fwd(_p(1, 13, 29, 64, 64, stride=2), w_tail=True, persist=1, num_cus=8)
        )

    def test_fwd_grouped_split_c(self):
        for sc in (2, 4):
            for W in (8, 14):
                for wk in (False, True):
                    with self.subTest(sc=sc, W=W, w_kcyx=wk):
                        self._run_fwd(
                            _fwd(
                                _p(1, W, W, 512, 256, groups=4),
                                split_c=sc,
                                tile_i=4,
                                tile_j=16,
                                tile_k=32,
                                w_tail=bool(W % 8),
                                w_kcyx=wk,
                            )
                        )

    def test_dgrad_through_the_forward(self):
        cases = [
            (_p(2, 16, 32, 64, 96), {}),
            (_p(1, 18, 33, 64, 64, P=0), dict(w_tail=True)),
            (_p(1, 16, 32, 64, 64, F=5, P=2), {}),
            (
                _p(1, 1, 64, 64, 64, F=1, KW=7, P=0, PW=3),
                dict(tile_i=1, tile_j=64, waves_n=1),
            ),
            (_p(1, 16, 32, 128, 128, groups=4), {}),
            (_p(1, 15, 30, 64, 64), dict(w_tail=True)),
            (_p(1, 15, 31, 128, 128, groups=4), dict(w_tail=True)),
            (
                _p(1, 8, 8, 128, 256),
                dict(split_c=2, tile_i=4, tile_j=16, atom="16x16x32"),
            ),
            (_p(1, 16, 32, 64, 64, dtype="bf16"), {}),
        ]
        for p, kw in cases:
            for wk in (False, True):
                with self.subTest(p=p, w_kcyx=wk, **kw):
                    self._run_fprop(p, w_kcyx=wk, **kw)

    def test_dgrad_through_the_forward_persist(self):
        # Persistent fprop (CYXK only: w_kcyx with w_flip refuses persist).
        cases = [
            (_p(1, 24, 64, 64, 64), dict(persist=2, persist_ep=1)),
            (_p(2, 13, 31, 64, 64), dict(w_tail=True, persist=1)),
        ]
        for p, kw in cases:
            with self.subTest(p=p, **kw):
                self._run_fprop(p, num_cus=8, **kw)

    def test_dgrad_through_the_forward_channel_tail(self):
        # The transposed problem's C' is the dgrad's K: K % ck != 0.
        for wk in (False, True):
            self._run_fprop(_p(1, 16, 32, 64, 48), c_tail=True, w_kcyx=wk)

    def test_dgrad_through_the_forward_c_mask(self):
        # c_mask on the transposed problem: its C' is the dgrad's K, K % 8 != 0
        # (the CYXK copy zero-pads K to weight_c_align; no w_kcyx with it).
        cm = dict(atom="32x32x8", ck=8, lds_pad=0, stage_group=4, c_mask=True)
        cases = [
            (_p(1, 16, 32, 8, 12), {}),
            (_p(2, 12, 32, 64, 3), {}),
            (_p(1, 14, 32, 16, 5, dtype="bf16"), {}),
            (_p(1, 15, 30, 32, 20, P=0), dict(w_tail=True)),
        ]
        for p, kw in cases:
            with self.subTest(p=p, **kw):
                self.assertEqual(_fprop(p, **dict(cm, **kw)).weight_c_align, 8)
                self._run_fprop(p, **dict(cm, **kw))

    def test_dgrad_kcyx(self):
        cases = [
            (_p(2, 16, 32, 64, 64), {}),
            (_p(1, 16, 32, 64, 96, stride=2), {}),
            (_p(1, 16, 32, 128, 128, groups=4), {}),
            (_p(1, 12, 32, 64, 48), dict(c_tail=True)),
            (_p(1, 14, 30, 64, 64), dict(w_tail=True)),
            # Odd widths: the KCYX tail-end fix (it only fires at an odd W).
            (_p(1, 14, 31, 64, 64), dict(w_tail=True)),
            (_p(1, 14, 31, 128, 128, groups=4), dict(w_tail=True)),
            (_p(1, 12, 32, 128, 96, groups=4), dict(c_tail=True)),
            (
                _p(1, 1, 256, 64, 64, F=1, KW=11, P=0, PW=15, dil=(1, 3)),
                dict(tile_i=1, tile_j=128, waves_n=1, tile_c=32, atom="16x16x32"),
            ),
            (_p(1, 16, 32, 64, 64, dtype="bf16"), {}),
        ]
        for p, kw in cases:
            with self.subTest(p=p, **kw):
                self._run_dgrad(_dgrad(p, w_kcyx=True, **kw))


if __name__ == "__main__":
    unittest.main()
