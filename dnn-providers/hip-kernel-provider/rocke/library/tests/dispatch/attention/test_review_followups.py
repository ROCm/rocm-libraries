# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU checks for the review fixes that the existing suites did not pin."""

from __future__ import annotations

import re
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock

from benchmarks.common.attention_flops import attended_pairs
from dispatch.attention import (
    ATTENTION_EXECUTION_REGISTRY,
    ATTENTION_ROUTE_REGISTRY,
    DENSE_ALGORITHMS,
    UNIFIED_ALGORITHMS,
    AttentionRequest,
    attention_dispatch_result,
    attention_tuning_spec,
)
from dispatch.attention.bindings import bind_dense_attention_torch
from dispatch.attention.common import AttentionTuningSpec, attention_problem
from dispatch.attention.gfx1151 import DECODE_ALGORITHM, PREFILL_ALGORITHM
from dispatch.attention.unified_rules import (
    TUNING_ALGORITHM,
    AttentionGeometryVariant,
    _explicit_configs,
)
from kernels.common import attention_unified as au
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.host_arrays import HostArray


class OcpTorchTensor:
    """A torch tensor that NAMES the OCP e4m3 encoding (``torch.float8_e4m3fn``).

    ``array_info`` folds this dtype onto ``"fp8e4m3"``, the same name a rocKE
    device array of the identical bytes carries, so the refusal has to read the
    raw torch dtype string back. A FNUZ target must refuse it: decoding OCP
    bytes as FNUZ halves every value, and OCP ``-0`` (0x80) is the FNUZ NaN.
    """

    __module__ = "torch"
    dtype = "torch.float8_e4m3fn"
    device = SimpleNamespace(type="cuda", index=0)
    shape = (1,)

    def stride(self):
        return (1,)

    def element_size(self):
        return 1

    def data_ptr(self):
        return 4096

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: 1)

    def storage_offset(self):
        return 0


class FnuzTorchTensor:
    """The attributes ``array_info`` reads off a FNUZ fp8 torch tensor.

    Only torch names the FNUZ encoding (``torch_interop._TORCH_ELEMENT_TYPE``):
    a ``HostArray`` or a ``DeviceArray`` of the same bytes is ``"fp8e4m3"``,
    the 8-bit storage name, which claims no exponent bias. So a FNUZ *claim*
    can only be made by a torch tensor, and this stand-in is what lets the
    arch-encoding refusals stay on the CPU lane with no torch installed.
    """

    __module__ = "torch"
    dtype = "torch.float8_e4m3fnuz"
    device = SimpleNamespace(type="cuda", index=0)
    shape = (1,)

    def stride(self):
        return (1,)

    def element_size(self):
        return 1

    def data_ptr(self):
        return 4096

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: 1)

    def storage_offset(self):
        return 0


def _req(**kw) -> AttentionRequest:
    base = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=128,
        seqlen_k=128,
        hdim_q=128,
        hdim_v=128,
        arch="gfx942",
        dtype="bf16",
        kv_block_size=16,
        mask_type=1,
    )
    base.update(kw)
    return AttentionRequest(**base)


_TUNING_FIELDS = dict(
    path="2d",
    arch="gfx950",
    builder_kind="tiled",
    compile_backend="llvm",
    candidate_name="attention_gfx950_u2d_test",
    tuning_id="test@0",
    kernel_spec=object(),
)


class TestReviewFollowups(unittest.TestCase):
    def test_noncausal_sliding_window_flops_match_the_reference_mask(self):
        # sq=4, sk=8, window=3. Non-causal window is right-aligned:
        # first = max(0, qi + (sk-sq) - window + 1), last = sk-1.
        # Pairs: 3+4+5+6 = 18. Causal last is qi+(sk-sq): 3+3+3+3 = 12.
        self.assertEqual(attended_pairs(4, 8, causal=False, sliding_window=3), 18)
        self.assertEqual(attended_pairs(4, 8, causal=True, sliding_window=3), 12)

    def test_gfx950_3d_graph_replay_is_opt_in(self):
        problem = attention_problem(_req(arch="gfx950", seqlen_q=1, seqlen_k=4096))
        with mock.patch.dict("os.environ", {}, clear=False):
            import os

            os.environ.pop("HIPDNN_GFX950_3D_GRAPH", None)
            self.assertFalse(au._enable_3d_graph_replay(problem, "gfx950"))
            os.environ["HIPDNN_GFX950_3D_GRAPH"] = "1"
            self.assertTrue(au._enable_3d_graph_replay(problem, "gfx950"))
            os.environ["HIPDNN_GFX950_3D_GRAPH"] = "off"
            self.assertFalse(au._enable_3d_graph_replay(problem, "gfx950"))

    def test_capture_fence_is_only_used_while_capturing(self):
        calls = []

        def pipeline(_vals, _cfgs, *, stream):
            calls.append(("pipe", stream))

        prepared = SimpleNamespace(
            pipeline=pipeline, seg_config=1, red_config=SimpleNamespace(fence=False)
        )

        class _Fence:
            def __enter__(self):
                calls.append("fence")
                return self

            def __exit__(self, *_args):
                return False

        with mock.patch.object(au, "no_fence", _Fence):
            au._launch_3d_pipeline(prepared, (), (), 7, capturing=False)
            self.assertEqual(calls, [("pipe", 7)])
            calls.clear()
            au._launch_3d_pipeline(prepared, (), (), 7, capturing=True)
        self.assertEqual(calls, ["fence", ("pipe", 7)])

    def test_4warp_grid_matches_the_launch_helper(self):
        fold = attention_problem(_req(sliding_window=16, dtype="bf16"))
        self.assertEqual(au.gfx942_4warp_launch_grid(fold), (8, 5, 1))
        plain = attention_problem(_req(dtype="fp16", sliding_window=0))
        self.assertEqual(au.gfx942_4warp_launch_grid(plain), (32, 2, 1))

        candidate = next(
            c for c in ATTENTION_EXECUTION_REGISTRY.candidates() if "4warp" in c.name
        )
        pinned = replace(
            _req(sliding_window=16),
            algorithm=candidate.algorithm,
            spec_id=candidate.spec_id,
        )
        spec = candidate.select_spec(pinned)
        self.assertEqual(
            candidate.grid(spec, pinned),
            au.gfx942_4warp_launch_grid(attention_problem(pinned)),
        )

    def test_pinned_gfx950_dense_spec_is_its_candidate_default(self):
        req = _req(
            arch="gfx950",
            nhead_q=16,
            nhead_k=4,
            seqlen_q=2048,
            seqlen_k=2048,
            hdim_q=64,
            hdim_v=64,
        )
        spec = attention_tuning_spec(req, "gfx950_dense_grid").kernel_spec
        self.assertEqual((spec.block_m, spec.block_n), (256, 64))
        self.assertFalse(spec.persistent)

    def test_gfx942_dense_binding_rejects_block_tables_on_a_contiguous_spec(self):
        req = _req(
            nhead_q=16,
            nhead_k=4,
            seqlen_q=2048,
            seqlen_k=2048,
            hdim_q=64,
            hdim_v=64,
        )
        spec = attention_tuning_spec(req, "gfx942_dense")
        binding = bind_dense_attention_torch(
            req, spec, {"q": None, "k": None, "v": None, "out": None}
        )
        with self.assertRaisesRegex(ValueError, "spec.paged is False"):
            binding.launch(block_tables=object())

    def test_opt_in_candidates_stay_out_of_auto_and_remain_pinnable(self):
        auto = _req(arch="gfx950", algorithm="auto", spec_id="auto")
        for registry in (ATTENTION_ROUTE_REGISTRY, ATTENTION_EXECUTION_REGISTRY):
            for candidate in registry.supported(auto):
                self.assertFalse(candidate.opt_in)
        tuning = next(
            c
            for c in ATTENTION_EXECUTION_REGISTRY.candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow")
        )
        self.assertTrue(tuning.opt_in)
        pinned = replace(auto, algorithm=tuning.algorithm, spec_id=tuning.spec_id)
        visible = {c.name for c in ATTENTION_EXECUTION_REGISTRY.supported(pinned)}
        self.assertIn(tuning.name, visible)

    def test_dispatch_result_stores_the_opt_in_probe(self):
        auto = _req(arch="gfx950", algorithm="auto", spec_id="auto")
        candidate = next(
            c
            for c in ATTENTION_EXECUTION_REGISTRY.candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow")
        )
        pinned = replace(auto, algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(pinned)
        result = attention_dispatch_result(auto, candidate, spec)
        self.assertEqual(result.request.algorithm, candidate.algorithm)
        self.assertEqual(result.request.spec_id, candidate.spec_id)
        self.assertEqual(auto.algorithm, "auto")

    def test_unknown_arch_tuning_profiles_raise(self):
        problem = attention_problem(_req(arch="gfx950"))
        variant = AttentionGeometryVariant(
            arch="gfx1250",
            path="2d",
            codepath="narrow",
            builder_kind="tiled",
            tile_policy="4x",
        )
        with self.assertRaisesRegex(ValueError, "no explicit 2D"):
            list(_explicit_configs(problem, variant))
        with self.assertRaisesRegex(ValueError, "no explicit 3D"):
            list(_explicit_configs(problem, replace(variant, path="3d")))

    def test_explicit_path_support_is_not_skipped(self):
        problem = attention_problem(_req(hdim_q=7, hdim_v=7, arch="gfx950"))
        ok, _why = au._explicit_path_supported(problem, None, "2d", "gfx950")
        self.assertFalse(ok)
        ok, _why = au._explicit_path_supported(
            problem, AttentionTuningSpec(**_TUNING_FIELDS), "2d", "gfx950"
        )
        self.assertFalse(ok)
        ok, why = au._explicit_path_supported(
            problem,
            AttentionTuningSpec(**_TUNING_FIELDS, allow_unsupported=True),
            "2d",
            "gfx950",
        )
        self.assertTrue(ok)
        self.assertIn("unsupported override", why)

    def test_tuning_spec_backend_conflict_raises(self):
        spec = AttentionTuningSpec(**dict(_TUNING_FIELDS, path="3d"))
        old = au._RESOLVED_ATTENTION_ARCH
        try:
            au._RESOLVED_ATTENTION_ARCH = "gfx950"
            with self.assertRaisesRegex(ValueError, "conflicts"):
                au.run_unified_attention_torch(
                    problem=attention_problem(_req(arch="gfx950")),
                    q=None,
                    k=None,
                    v=None,
                    out=None,
                    cu_seqlens_q=None,
                    seqused_k=None,
                    softmax_scale=1.0,
                    block_table=None,
                    softcap=0.0,
                    backend="tiled",
                    tuning_spec=spec,
                )
        finally:
            au._RESOLVED_ATTENTION_ARCH = old


class TestRouteAlgorithmCoverage(unittest.TestCase):
    """Every ``ATTENTION_ROUTE_REGISTRY`` candidate's algorithm is accounted
    for by one of: ``UNIFIED_ALGORITHMS`` (SDPA's unified gate routes among
    these, see ``dispatch.sdpa.bind_unified._UNIFIED_ALGORITHMS``), a dense
    algorithm (SDPA's dense gate), ``TUNING_ALGORITHM`` (reachable only
    through an explicit pin, not either gate's auto-admission check), or this
    test's own named not-served-by-SDPA set (RDNA WMMA, gfx1250 WMMA, strided
    KV decode). A new route candidate whose algorithm lands in none of these
    is a family no SDPA request can ever reach -- the gap this test exists to
    catch, per KERNEL_AUTHORING.md Appendix A step 4."""

    # Not reachable through SDPA today; named here, not inferred, so a
    # genuinely new "nothing can reach this" algorithm fails loudly instead
    # of quietly joining this set.
    _NOT_SERVED_BY_SDPA = frozenset({PREFILL_ALGORITHM, DECODE_ALGORITHM}) | {
        "wmma_attention_fwd",  # gfx1250.py
        "strided_decode",  # strided_decode.py
    }

    def test_every_route_algorithm_is_accounted_for(self):
        accounted = (
            UNIFIED_ALGORITHMS
            | DENSE_ALGORITHMS
            | {TUNING_ALGORITHM}
            | self._NOT_SERVED_BY_SDPA
        )
        algorithms = {c.algorithm for c in ATTENTION_ROUTE_REGISTRY.candidates()}
        unaccounted = algorithms - accounted
        self.assertEqual(
            unaccounted,
            set(),
            f"{unaccounted} routes through no known SDPA path and is not on "
            "the explicit not-served list -- a new route candidate stays "
            "unreachable through SDPA until it is added to one of them",
        )
        self.assertEqual(
            self._NOT_SERVED_BY_SDPA - algorithms,
            set(),
            "a not-served algorithm named here no longer exists on any "
            "registered candidate; trim it",
        )


class TestFp8DenseGuards(unittest.TestCase):
    """CPU guards for the fp8 dense review fixes (scale forwarding + rejections)."""

    def _fp8_req(self, **kw):
        base = dict(
            arch="gfx950",
            nhead_q=16,
            nhead_k=4,
            seqlen_q=2048,
            seqlen_k=2048,
            hdim_q=64,
            hdim_v=64,
            use_fp8=True,
        )
        base.update(kw)
        return _req(**base)

    def _fp8_grid_spec(self):
        req = self._fp8_req()
        return req, attention_tuning_spec(req, "gfx950_dense_grid")

    def _capture_runner_call(self, *, bind_kwargs, launch_kwargs):
        """Bind an fp8 grid spec and launch, returning the dict the runner saw."""
        req, spec = self._fp8_grid_spec()
        captured = {}
        fp8 = HostArray((1,), "fp8e4m3")
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **call: captured.update(call),
        ):
            binding = bind_dense_attention_torch(
                req, spec, {"q": None, "k": fp8, "v": fp8, "out": None}, **bind_kwargs
            )
            binding.launch(**launch_kwargs)
        return captured

    def test_gfx942_fnuz_request_binds_through_the_dispatcher(self):
        """The bind path on the arch this PR adds, in the encoding it decodes.

        Every other binding test here goes through the gfx950 grid spec with
        OCP bytes, so the dispatcher-level fp8 path was exercised on exactly
        the arch and encoding the change does NOT add. The two halves that
        differ per arch are the ones asserted: the dtype check runs against
        ``request.arch``, so a FNUZ array is accepted here and an OCP-named
        torch tensor is refused, and the scales reach the runner.

        The runner is mocked, so this is the binding's behaviour, not the
        kernel's: it needs no GPU and no gfx942 host.
        """
        from dispatch.attention import attention_tuning_spec

        req = self._fp8_req(arch="gfx942", fp8_fnuz=True)
        spec = attention_tuning_spec(req, "gfx942_dense")
        self.assertEqual(spec.kernel_spec.kv_storage_dtype, "fp8e4m3")

        fnuz = HostArray((1,), "fp8e4m3")
        captured = {}
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **call: captured.update(call),
        ):
            binding = bind_dense_attention_torch(
                req,
                spec,
                {"q": None, "k": fnuz, "v": fnuz, "out": None},
                k_scale=0.5,
                v_scale=0.25,
            )
            binding.launch()
        self.assertEqual(captured.get("k_scale"), 0.5)
        self.assertEqual(captured.get("v_scale"), 0.25)

        # The arch-parametrised half: gfx942 decodes FNUZ, so a tensor that
        # NAMES the OCP encoding is refused here even though the same bytes
        # are served on gfx950.
        ocp = OcpTorchTensor()
        with self.assertRaisesRegex(ValueError, r"gfx942 expects FNUZ"):
            bind_dense_attention_torch(
                req,
                spec,
                {"q": None, "k": ocp, "v": ocp, "out": None},
                k_scale=0.5,
                v_scale=0.25,
            )

    def test_binding_launch_scale_overrides_bind_scale(self):
        # A launch kwarg may still override the bind-time scale (e.g. a sweep
        # varying scale per launch); the bind scale is the graph-capture value.
        captured = self._capture_runner_call(
            bind_kwargs={"k_scale": 1.0, "v_scale": 1.0},
            launch_kwargs={"k_scale": 0.5, "v_scale": 0.25},
        )
        self.assertEqual(captured.get("k_scale"), 0.5)
        self.assertEqual(captured.get("v_scale"), 0.25)

    def test_fp8_scales_are_read_once_at_bind_not_per_launch(self):
        """A device-tensor scale costs a host sync to read.

        Both fp8 bindings resolve the scales to floats at bind time so a
        bind-once/launch-many caller (and graph capture) pays that sync once. A
        counting scale makes that measurable: resolving per launch would show
        one read per launch instead of one in total.
        """

        class _CountingScale:
            def __init__(self, value):
                self.value = value
                self.reads = 0

            def __float__(self):
                self.reads += 1
                return self.value

        # Dense binding.
        req, spec = self._fp8_grid_spec()
        k_scale, v_scale = _CountingScale(0.5), _CountingScale(0.25)
        fp8 = HostArray((1,), "fp8e4m3")
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **_call: None,
        ):
            binding = bind_dense_attention_torch(
                req,
                spec,
                {"q": None, "k": fp8, "v": fp8, "out": None},
                k_scale=k_scale,
                v_scale=v_scale,
            )
            binding.launch()
            binding.launch()
        self.assertEqual((k_scale.reads, v_scale.reads), (1, 1), "dense binding")

        # Unified binding.
        k2, v2 = _CountingScale(0.5), _CountingScale(0.25)
        with mock.patch(
            "kernels.common.attention_unified.run_unified_attention_torch",
            side_effect=lambda **_call: None,
        ):
            unified = self._bind_unified_fp8(k_scale=k2, v_scale=v2)
            unified.launch()
            unified.launch()
        self.assertEqual((k2.reads, v2.reads), (1, 1), "unified binding")

    def test_binding_rejects_fp8_spec_with_no_scale(self):
        # Regression: the dense binding dropped k_scale/v_scale, so every fp8
        # launch dequantized at unit scale (silently wrong). An fp8 spec with no
        # scale supplied anywhere must now raise rather than default to 1.0 -- a
        # caller wanting unit scale passes k_scale=1.0 explicitly (the combo sweep).
        with self.assertRaisesRegex(ValueError, "scale"):
            self._capture_runner_call(bind_kwargs={}, launch_kwargs={})

    def test_binding_forwards_kv_scales_at_bind_time(self):
        # The solera bench binds once (passing the scales) then launches with no
        # kwargs for graph capture, so the scales must be captured at bind time.
        captured = self._capture_runner_call(
            bind_kwargs={"k_scale": 0.5, "v_scale": 0.25}, launch_kwargs={}
        )
        self.assertEqual(captured.get("k_scale"), 0.5)
        self.assertEqual(captured.get("v_scale"), 0.25)

    def test_binding_refuses_kv_scales_on_a_non_fp8_spec(self):
        # Only the fp8 KV dequant reads the scales: on any other spec they would
        # be dropped silently, so bind and launch refuse them.
        req = self._fp8_req(use_fp8=False)
        spec = attention_tuning_spec(req, "gfx950_dense_grid")
        self.assertIsNone(spec.kernel_spec.kv_storage_dtype)
        tensors = {"q": None, "k": None, "v": None, "out": None}
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **_call: None,
        ):
            for name in ("k_scale", "v_scale"):
                with self.subTest(where="bind", name=name):
                    with self.assertRaisesRegex(TypeError, f"keyword.*{name}"):
                        bind_dense_attention_torch(req, spec, tensors, **{name: 0.5})
            binding = bind_dense_attention_torch(req, spec, tensors)
            for name in ("k_scale", "v_scale"):
                with self.subTest(where="launch", name=name):
                    with self.assertRaisesRegex(TypeError, f"keyword.*{name}"):
                        binding.launch(**{name: 0.5})
            binding.launch()

    def test_binding_rejects_bf16_kv_for_an_fp8_spec(self):
        # Scales are supplied and the match names the OCP dtype: without both,
        # deleting the dtype check still raises the missing-scale error, which
        # also says "fp8", and this test passes with the guard gone.
        req, spec = self._fp8_grid_spec()
        bf16 = HostArray((1,), "bf16")
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **_call: None,
        ):
            with self.assertRaisesRegex(ValueError, r"expects OCP fp8"):
                bind_dense_attention_torch(
                    req,
                    spec,
                    {"q": None, "k": bf16, "v": bf16, "out": None},
                    k_scale=1.0,
                    v_scale=1.0,
                )

    def test_supports_accepts_fp8_bf16_and_fp16_but_rejects_sinks(self):
        from kernels.gfx950.attention_dense import supports_attention_dense

        ks = self._fp8_grid_spec()[1].kernel_spec
        # bf16 and fp16 compute/output are both valid with fp8 KV.
        self.assertTrue(supports_attention_dense(ks, arch="gfx950")[0])
        self.assertTrue(
            supports_attention_dense(replace(ks, dtype="fp16"), arch="gfx950")[0]
        )
        # Sinks on dense are a separate ticket; the fp8 loader has no sink path.
        self.assertFalse(
            supports_attention_dense(replace(ks, use_sinks=True), arch="gfx950")[0]
        )

    def _gfx942_fp8_spec(self, **over):
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        return Gfx942AttentionDenseSpec(
            **{
                "batch": 2,
                "seqlen_q": 512,
                "seqlen_kv": 512,
                "num_query_heads": 8,
                "num_kv_heads": 8,
                "head_size": 64,
                "block_m": 128,
                "kv_storage_dtype": "fp8e4m3",
                **over,
            }
        )

    def test_gfx942_dense_candidate_routes_an_fp8_request(self):
        """An fp8 request must reach the gfx942 dense candidate, not be refused.

        The kernel serving fp8 is useless if the candidate does not advertise
        the feature: dispatch refuses the request at the capability gate and
        nothing can reach the new path. This pins the advertisement AND that it
        sets kv_storage_dtype, since either half alone is a silent no-op.
        """
        from rocke.dispatch.core import PinRefused

        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        def _spec(_knobs=None, **over):
            req = dict(
                batch=1,
                nhead_q=16,
                nhead_k=4,
                seqlen_q=512,
                seqlen_k=512,
                hdim_q=64,
                hdim_v=64,
                arch="gfx942",
                mask_type=1,
                dtype="bf16",
            )
            req.update(over)
            return tuning_spec_with_knobs(
                AttentionRequest(**req), "gfx942_dense", _knobs or {}
            ).kernel_spec

        def _fp8(_knobs=None, **over):
            # gfx942 decodes FNUZ, so an fp8 request must declare it.
            return _spec(_knobs, use_fp8=True, fp8_fnuz=True, **over)

        self.assertEqual(_fp8().kv_storage_dtype, "fp8e4m3")
        # Not set unless asked for: a bf16 request must stay on the DMA path.
        self.assertIsNone(_spec().kv_storage_dtype)
        # The declared encoding is gated, not ignored. An OCP-declared request
        # maps to the same spec otherwise, and the byte would be decoded with
        # the wrong exponent bias with nothing downstream to notice. gfx950
        # refuses the mirror case.
        with self.assertRaisesRegex(
            PinRefused, "declares OCP bytes, but gfx942 requires FNUZ"
        ):
            _spec(use_fp8=True, fp8_fnuz=False)
        # D128 routes too, because the factory opts fp8 out of the transposed V
        # path and off the persistent grid rather than leaving either to policy,
        # which turns both ON at D128.
        #
        # Pinning a knob is the case that matters: both are decided outside the
        # knob walk, so a free walk finds the legal point by itself and hides a
        # factory that does not pin them. A request pinning any knob does not
        # walk the axes, so it would be refused. Every form must route.
        for knobs in (
            {},
            {"persistent": False},
            # These leave persistent free, so they only route because
            # tuned_base_spec turns it off for fp8 rather than relying on the
            # knob walk. Pinning use_cfvst alone is the case that showed the
            # two have to be decided together.
            {"block_m": 128},
            {"block_m": 64},
            {"waves_per_eu": 2},
            {"use_cfvst": False},
        ):
            with self.subTest(knobs=knobs):
                d128 = _fp8(knobs, hdim_q=128, hdim_v=128)
                self.assertEqual(d128.kv_storage_dtype, "fp8e4m3")
                self.assertFalse(d128.resolved_use_cfvst())
                self.assertFalse(d128.persistent)
        # bf16 keeps policy's answer at D128, which is both ON.
        bf16_d128 = _spec(hdim_q=128, hdim_v=128)
        self.assertTrue(bf16_d128.resolved_use_cfvst())
        self.assertTrue(bf16_d128.persistent)
        # Sinks have no fp8 path, so the combination must not route at all.
        with self.assertRaisesRegex(
            PinRefused, r"NOT_YET_IMPLEMENTED: .*fp8 KV with attention sinks"
        ):
            _fp8(use_sinks=True)

    def test_fp8_refuses_a_pinned_use_cfvst_instead_of_flipping_it(self):
        """A pin the fp8 body cannot serve must come back as a refusal.

        ``tuned_base_spec`` pins ``use_cfvst=False`` for fp8, which takes the
        axis out of scope (``DenseSpace.scope``), and an out-of-scope knob is
        filtered as "a known knob this problem does not read". So without
        ``DenseSpace.refuse`` a caller pinning ``use_cfvst=True`` is handed the
        opposite kernel, silently: the kernel's own validator rejects the
        combination but the pin never reaches it. Pinning ``False`` still has
        to work, and bf16 must be untouched, so the refusal cannot just be a
        blanket ban on the knob.
        """
        from rocke.dispatch.core import PinRefused

        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        def _spec(knobs, **over):
            req = dict(
                batch=1,
                nhead_q=16,
                nhead_k=4,
                seqlen_q=512,
                seqlen_k=512,
                hdim_q=128,
                hdim_v=128,
                arch="gfx942",
                mask_type=1,
                dtype="bf16",
            )
            req.update(over)
            return tuning_spec_with_knobs(
                AttentionRequest(**req), "gfx942_dense", knobs
            ).kernel_spec

        for head_size in (64, 128):
            with self.subTest(head_size=head_size, pin=True):
                with self.assertRaisesRegex(
                    PinRefused, "use_cfvst=True is rejected with an fp8 KV cache"
                ):
                    _spec(
                        {"use_cfvst": True},
                        use_fp8=True,
                        fp8_fnuz=True,
                        hdim_q=head_size,
                        hdim_v=head_size,
                    )
            with self.subTest(head_size=head_size, pin=False):
                off = _spec(
                    {"use_cfvst": False},
                    use_fp8=True,
                    fp8_fnuz=True,
                    hdim_q=head_size,
                    hdim_v=head_size,
                )
                self.assertFalse(off.resolved_use_cfvst())
        # bf16 keeps both answers: D128 honours the pin, D64 drops it the way
        # it always has. Nothing outside fp8 changes.
        self.assertTrue(_spec({"use_cfvst": True}).resolved_use_cfvst())
        self.assertFalse(
            _spec({"use_cfvst": True}, hdim_q=64, hdim_v=64).resolved_use_cfvst()
        )

    def test_gfx942_fp8_binds_fnuz_and_forwards_both_scales(self):
        """The dispatcher's fp8 bind path on gfx942, which only gfx950 covered.

        ``bind_dense_attention_torch`` checks the K/V dtype with the REQUEST's
        arch, so gfx942 must take FNUZ and refuse OCP at bind time, before any
        launch. The scales have to reach the runner too: dropping them there
        would dequantise at whatever the kernel found.
        """
        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        req = AttentionRequest(
            batch=1,
            nhead_q=16,
            nhead_k=4,
            seqlen_q=512,
            seqlen_k=512,
            hdim_q=64,
            hdim_v=64,
            arch="gfx942",
            mask_type=1,
            dtype="bf16",
            use_fp8=True,
            fp8_fnuz=True,
        )
        spec = tuning_spec_with_knobs(req, "gfx942_dense", {})
        self.assertEqual(spec.kernel_spec.kv_storage_dtype, "fp8e4m3")
        fp8 = HostArray((1,), "fp8e4m3")
        bf16 = HostArray((1,), "bf16")

        captured = {}
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **call: captured.update(call),
        ):
            binding = bind_dense_attention_torch(
                req,
                spec,
                {"q": None, "k": fp8, "v": fp8, "out": None},
                k_scale=0.5,
                v_scale=0.25,
            )
            binding.launch()
        self.assertEqual((captured["k_scale"], captured["v_scale"]), (0.5, 0.25))

        # The mirror case: an fp8 spec handed non-fp8 K/V is refused at bind,
        # before any launch. The OCP-vs-FNUZ choice is NOT checkable here --
        # both encodings are the "fp8e4m3" storage name -- so it is gated on
        # the request by validate_explicit_fp8_encoding instead.
        with mock.patch(
            "dispatch.attention.bindings._dense_runner",
            return_value=lambda **_call: None,
        ):
            with self.assertRaisesRegex(ValueError, r"expects FNUZ"):
                bind_dense_attention_torch(
                    req,
                    spec,
                    {"q": None, "k": bf16, "v": bf16, "out": None},
                    k_scale=0.5,
                    v_scale=0.25,
                )

    def test_gfx942_runner_refusals_fire_before_launch(self):
        """The gfx942 runner's three fp8 guards, on the CPU lane.

        All three fire before anything is built or launched, so they need no
        GPU, yet only the OCP one had coverage and only on a gfx942 host. The
        scales default to None rather than 1.0, so a direct caller that omits
        them must raise instead of dequantising at unit scale.
        """
        from kernels.gfx942.attention_dense import run_attention_dense_torch

        fp8_spec = self._gfx942_fp8_spec()
        bf16_spec = self._gfx942_fp8_spec(kv_storage_dtype=None)
        fp8 = HostArray((1,), "fp8e4m3")
        bf16 = HostArray((1,), "bf16")

        # 1. fp8 spec, no scales.
        with self.assertRaisesRegex(ValueError, r"requires 'k_scale'"):
            run_attention_dense_torch(
                spec=fp8_spec, q=bf16, k=fp8, v=fp8, out=bf16, scale=0.125
            )
        with self.assertRaisesRegex(ValueError, r"requires 'v_scale'"):
            run_attention_dense_torch(
                spec=fp8_spec,
                q=bf16,
                k=fp8,
                v=fp8,
                out=bf16,
                scale=0.125,
                k_scale=0.5,
            )
        # 2. Non-fp8 K/V under an fp8 spec, whose bytes would be read as fp8
        # codes. OCP-vs-FNUZ is not checkable per array (both are "fp8e4m3"),
        # so this is the array-side refusal the runner can actually make.
        with self.assertRaisesRegex(ValueError, r"expects FNUZ"):
            run_attention_dense_torch(
                spec=fp8_spec,
                q=bf16,
                k=bf16,
                v=bf16,
                out=bf16,
                scale=0.125,
                k_scale=0.5,
                v_scale=0.25,
            )
        # 3. Scales handed to a bf16 spec, which has no kernargs to pack them
        # into. Silently dropping them would hide a caller's mistake.
        with self.assertRaisesRegex(ValueError, r"k_scale / v_scale are fp8-KV"):
            run_attention_dense_torch(
                spec=bf16_spec,
                q=bf16,
                k=bf16,
                v=bf16,
                out=bf16,
                scale=0.125,
                k_scale=0.5,
            )

    def test_gfx950_runner_also_refuses_stray_scales_on_a_bf16_spec(self):
        """The gfx942 twin of this guard was the only one under test.

        Both runners carry the same refusal, and both would otherwise drop the
        scales on the floor: a bf16 spec has no kernarg to pack them into. The
        two bodies are separate code, so covering one says nothing about the
        other.
        """
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        bf16_spec = replace(self._fp8_grid_spec()[1].kernel_spec, kv_storage_dtype=None)
        bf16 = HostArray((1,), "bf16")
        with self.assertRaisesRegex(ValueError, r"k_scale / v_scale are fp8-KV"):
            run_gfx950(
                spec=bf16_spec,
                q=bf16,
                k=bf16,
                v=bf16,
                out=bf16,
                scale=0.125,
                k_scale=0.5,
            )

    def test_both_runners_refuse_fp8_kv_handed_to_a_bf16_spec(self):
        """The mirror of the "expects FNUZ" guard, which nothing covered.

        A bf16 body reads KV at 2 bytes an element, so fp8 K/V makes it take
        each pair of bytes as one value and walk half the cache at the wrong
        stride. The output is finite and wrong, which is the failure mode a
        host check exists to prevent. The stray-scale refusal does not cover
        it: a caller who thinks the spec is fp8 passes no scales. Both arches
        carry the guard, so both are pinned, and the scale-free call is the
        case that matters.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        fp8 = HostArray((1,), "fp8e4m3")
        bf16 = HostArray((1,), "bf16")
        specs = (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec(kv_storage_dtype=None)),
            (
                "gfx950",
                run_gfx950,
                replace(self._fp8_grid_spec()[1].kernel_spec, kv_storage_dtype=None),
            ),
        )
        for arch, run, spec in specs:
            for operand in ("k", "v"):
                with self.subTest(arch=arch, operand=operand):
                    kv = {"k": bf16, "v": bf16, operand: fp8}
                    with self.assertRaisesRegex(
                        ValueError, rf"{operand} is 'fp8e4m3' but spec"
                    ):
                        run(spec=spec, q=bf16, out=bf16, scale=0.125, **kv)

    def test_both_runners_refuse_wrongly_shaped_fp8_kv(self):
        """An fp8 spec holds K/V to the same shape rule a bf16 spec does.

        Worth pinning separately because fp8 is the one case where the byte
        count and the element count disagree, so a reader cannot assume the
        shared shape check still means what it did: the check compares
        ELEMENTS and the extent gate behind it compares BYTES through
        ``kv_elem_bytes``. If the shape rule ever started reasoning in bytes
        under fp8, half-sized K/V would be accepted and the kernel would read
        past the allocation on the second half of each tile, which is a
        silent out-of-range read rather than an error.

        Both arches, since each runner validates on its own.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        for arch, run, spec in (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec()),
            ("gfx950", run_gfx950, self._fp8_grid_spec()[1].kernel_spec),
        ):
            self.assertEqual(spec.kv_storage_dtype, "fp8e4m3")
            good_q = HostArray(
                (spec.batch, spec.seqlen_q, spec.num_query_heads, spec.head_size),
                spec.dtype,
            )
            good_kv_shape = (
                spec.batch,
                spec.seqlen_kv,
                spec.num_kv_heads,
                spec.head_size,
            )
            for axis, label in enumerate(("batch", "seqlen_kv", "kv heads", "D")):
                wrong = list(good_kv_shape)
                # Halved, which is what an fp8 cache sized in BYTES rather than
                # elements would look like.
                wrong[axis] = max(1, wrong[axis] // 2)
                if tuple(wrong) == good_kv_shape:
                    continue
                for operand in ("k", "v"):
                    with self.subTest(arch=arch, axis=label, operand=operand):
                        kv = {
                            "k": HostArray(good_kv_shape, "fp8e4m3"),
                            "v": HostArray(good_kv_shape, "fp8e4m3"),
                            operand: HostArray(tuple(wrong), "fp8e4m3"),
                        }
                        with self.assertRaises(ValueError) as caught:
                            run(
                                spec=spec,
                                q=good_q,
                                out=good_q,
                                scale=0.125,
                                k_scale=0.5,
                                v_scale=0.5,
                                **kv,
                            )
                        self.assertIn(operand, str(caught.exception))

    def test_both_runners_refuse_any_kv_dtype_the_body_cannot_read(self):
        """Not only fp8: a non-fp8 spec takes K/V in ITS dtype and nothing else.

        A guard that refused the two e4m3 NAMES would let every other
        mismatched dtype fall through to the shape check, which compares
        element counts and cannot see a width. ``u8`` is the same byte count as
        fp8 and fails identically; ``bf8e5m2`` is the other 8-bit float and is
        the one a caller is most likely to reach for by mistake; ``fp32`` and
        ``fp16`` fail in the other direction, reading past or short of the
        tile. None of them raises anything today without this.

        The matching dtype is checked too, so the guard is not passing by
        refusing everything.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        bf16 = HostArray((1,), "bf16")
        specs = (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec(kv_storage_dtype=None)),
            (
                "gfx950",
                run_gfx950,
                replace(self._fp8_grid_spec()[1].kernel_spec, kv_storage_dtype=None),
            ),
        )
        for arch, run, spec in specs:
            self.assertEqual(spec.dtype, "bf16")
            for wrong in ("u8", "bf8e5m2", "fp16", "fp32"):
                for operand in ("k", "v"):
                    with self.subTest(arch=arch, dtype=wrong, operand=operand):
                        kv = {
                            "k": bf16,
                            "v": bf16,
                            operand: HostArray((1,), wrong),
                        }
                        with self.assertRaisesRegex(
                            ValueError,
                            rf"{operand} is '{wrong}' but the spec reads KV as",
                        ):
                            run(spec=spec, q=bf16, out=bf16, scale=0.125, **kv)
            # The spec's own dtype gets past this check and fails later, on
            # something else, which is what says the refusal is about the dtype.
            with self.subTest(arch=arch, dtype="bf16"):
                with self.assertRaises(ValueError) as caught:
                    run(spec=spec, q=bf16, out=bf16, k=bf16, v=bf16, scale=0.125)
                self.assertNotIn("but the spec reads KV as", str(caught.exception))

    def test_both_runners_refuse_a_scale_passed_to_a_non_fp8_spec(self):
        """A bf16 spec handed ``k_scale`` or ``v_scale`` raises on both arches.

        The kernel has no scale kernargs to pack them into, so the alternative
        to raising is dropping them, and a caller who passes a scale believes
        it pinned an fp8 cache. Silently running bf16 gives it plausible output
        and no word that the quantised cache it meant to use was never read.

        gfx950 is asserted beside gfx942 because the refusal is new on both and
        was untested on either: mutating the branch out left every CPU test
        green. The scale is checked one at a time, since either alone is the
        same mistake.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        bf16 = HostArray((1,), "bf16")
        specs = (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec(kv_storage_dtype=None)),
            (
                "gfx950",
                run_gfx950,
                replace(self._fp8_grid_spec()[1].kernel_spec, kv_storage_dtype=None),
            ),
        )
        for arch, run, spec in specs:
            self.assertIsNone(spec.kv_storage_dtype)
            for which in ("k_scale", "v_scale"):
                with self.subTest(arch=arch, scale=which):
                    with self.assertRaisesRegex(
                        ValueError, r"k_scale / v_scale are fp8-KV arguments"
                    ):
                        run(
                            spec=spec,
                            q=bf16,
                            k=bf16,
                            v=bf16,
                            out=bf16,
                            scale=0.125,
                            **{which: 0.5},
                        )

    def test_both_runners_refuse_a_q_or_out_dtype_the_body_cannot_read(self):
        """Q and O take the spec's dtype and nothing else, on both arches.

        Same failure as the K/V case and the same blind spot: the element width
        is baked into every load and store the body emits, and the shape check
        compares element counts, so a wrongly typed Q used to reach the launch
        and read the wrong half of its own tensor. Unlike K/V these two have no
        storage knob at all, so there is no second dtype either could legally
        be, and the refusal is unconditional rather than sitting under the
        non-fp8 branch.

        Run with an fp8 spec as well as a bf16 one, because that is the branch
        that would skip the check if it were put in the wrong place.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        bf16 = HostArray((1,), "bf16")
        fp8 = HostArray((1,), "fp8e4m3")
        gfx950_fp8 = self._fp8_grid_spec()[1].kernel_spec
        cases = (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec(kv_storage_dtype=None), bf16),
            ("gfx942", run_gfx942, self._gfx942_fp8_spec(), fp8),
            ("gfx950", run_gfx950, replace(gfx950_fp8, kv_storage_dtype=None), bf16),
            ("gfx950", run_gfx950, gfx950_fp8, fp8),
        )
        for arch, run, spec, kv in cases:
            self.assertEqual(spec.dtype, "bf16")
            fp8_spec = spec.kv_storage_dtype is not None
            scales = {"k_scale": 0.5, "v_scale": 0.5} if fp8_spec else {}
            for wrong in ("u8", "fp16", "fp32"):
                for operand in ("q", "out"):
                    with self.subTest(
                        arch=arch, fp8=fp8_spec, dtype=wrong, operand=operand
                    ):
                        ends = {"q": bf16, "out": bf16}
                        ends[operand] = HostArray((1,), wrong)
                        with self.assertRaisesRegex(
                            ValueError,
                            rf"{operand} is '{wrong}' but the spec is built for",
                        ):
                            run(spec=spec, k=kv, v=kv, scale=0.125, **ends, **scales)
            # The spec's own dtype gets past this check and fails later.
            with self.subTest(arch=arch, fp8=fp8_spec, dtype="bf16"):
                with self.assertRaises(Exception) as caught:
                    run(spec=spec, q=bf16, out=bf16, k=kv, v=kv, scale=0.125, **scales)
                self.assertNotIn("but the spec is built for", str(caught.exception))

    def test_both_runners_refuse_an_unusable_fp8_scale_before_launch(self):
        """``require_fp8_kv_scale`` is the gate, so it has to reject the values
        that pack without complaint and dequantise to garbage.

        A scale reaches the kernel as a packed f32 kernarg. ``NaN``/``inf``
        poison every dequantised element, ``0`` zeroes the whole K or V tile,
        and a negative scale flips every sign -- none of which the kernel can
        detect. ``True`` and ``"0.5"`` convert happily through ``float()``, so
        a caller that passed the wrong variable would otherwise run. Both
        runners share the helper and both are checked, since each calls it on
        its own arguments.
        """
        from kernels.gfx942.attention_dense import (
            run_attention_dense_torch as run_gfx942,
        )
        from kernels.gfx950.attention_dense import (
            run_attention_dense_torch as run_gfx950,
        )

        from kernels.common.attention_dense_spec import require_fp8_kv_scale

        runners = (
            ("gfx942", run_gfx942, self._gfx942_fp8_spec()),
            ("gfx950", run_gfx950, self._fp8_grid_spec()[1].kernel_spec),
        )
        # Each value paired with the phrase its own branch raises, so a branch
        # that stops firing cannot be covered by a neighbour's message. The
        # operands below are shape-valid on purpose: validate_dense_launch
        # refuses a bad q SHAPE before the scale is ever read, so undersized
        # operands would short-circuit every scale branch under test.
        bad = (
            (float("nan"), "must be finite"),
            (float("inf"), "must be finite"),
            (float("-inf"), "must be finite"),
            (0.0, "must be > 0"),
            (0, "must be > 0"),
            (-1.5, "must be > 0"),
            (True, "must be a real number"),
            ("0.5", "must be a real number"),
            ([1.0], "must be a real number"),
            (None, "requires"),
            # Finite and positive in double, ruinous once packed to the f32
            # kernarg: 1e-50 flushes to zero and zeroes the whole cache, 1e300
            # and 3.5e38 overflow to infinity and poison every row.
            (1e-50, "underflows the f32 kernarg"),
            (1e300, "overflows the f32 kernarg"),
            (3.5e38, "overflows the f32 kernarg"),
        )
        # The checker itself, where the branch and the message are one to one.
        for value, phrase in bad:
            for name in ("k_scale", "v_scale"):
                with self.subTest(checker=name, value=value):
                    with self.assertRaisesRegex(ValueError, re.escape(phrase)):
                        require_fp8_kv_scale(name, value, "fp8 dense")
        # And through both runners, with operands shaped so nothing refuses
        # ahead of the scale, matching on the scale text so a shape or dtype
        # refusal cannot stand in for it.
        for arch, run, spec in runners:
            good_q = HostArray(
                (spec.batch, spec.seqlen_q, spec.num_query_heads, spec.head_size),
                spec.dtype,
            )
            good_kv = HostArray(
                (spec.batch, spec.seqlen_kv, spec.num_kv_heads, spec.head_size),
                "fp8e4m3",
            )
            for value, phrase in bad:
                for name in ("k_scale", "v_scale"):
                    scales = {"k_scale": 0.5, "v_scale": 0.25, name: value}
                    with self.subTest(arch=arch, **{name: value}):
                        with self.assertRaisesRegex(
                            ValueError, re.escape(phrase)
                        ) as caught:
                            run(
                                spec=spec,
                                q=good_q,
                                k=good_kv,
                                v=good_kv,
                                out=good_q,
                                scale=0.125,
                                **scales,
                            )
                        self.assertIn(name, str(caught.exception))

    def test_fp8_kv_encoding_is_derived_from_the_target(self):
        """FNUZ on the gfx9_mfma family, OCP on gfx950, on the CPU lane.

        The GPU lane also asserts this, but it needs a gfx942 box, so on its
        own the rule has no gate CI runs. Admitting the FNUZ name on gfx950,
        dropping the empty-arch refusal, or dropping the arch normalisation
        would otherwise pass every CPU suite.
        """
        from kernels.common.attention_dense_spec import (
            FNUZ_FP8_KV_DTYPE,
            OCP_FP8_KV_DTYPE,
            fp8_kv_dtypes_for_arch,
        )

        # The storage name is accepted everywhere (it claims no encoding); the
        # FNUZ name is a claim only a FNUZ target may take.
        for arch in ("gfx942", "GFX942", "gfx942:sramecc+:xnack-", " gfx942 "):
            with self.subTest(arch=arch):
                self.assertEqual(
                    fp8_kv_dtypes_for_arch(arch),
                    (OCP_FP8_KV_DTYPE, FNUZ_FP8_KV_DTYPE),
                )
        for arch in ("gfx950", "GFX950", "gfx950:sramecc+"):
            with self.subTest(arch=arch):
                self.assertEqual(fp8_kv_dtypes_for_arch(arch), (OCP_FP8_KV_DTYPE,))
        # Guessing the arch would defeat the check, so an empty one is refused
        # rather than defaulted.
        for empty in ("", "   ", None):
            with self.subTest(arch=empty):
                with self.assertRaises(ValueError):
                    fp8_kv_dtypes_for_arch(empty)

    def test_the_fp8_knob_moves_no_pre_pr_dense_spec_hash(self):
        """Adding the fp8 knob must not move an existing dense spec_hash.

        ``attention_dense_cache_key`` is an ORDERED tuple over
        ``dataclasses.fields`` and ``spec_hash`` hashes it, so a field added to
        an arch appends a pair and moves every hash on that arch even where the
        value is None. ``spec_hash`` names the compiled binary and feeds
        ``compile_key``, so that silently invalidates every stored gfx942 dense
        artifact for a knob those specs never set.

        gfx942 therefore drops the field while None
        (``cache_key_omitted_when_unset``) and gfx950, whose key has always
        carried it, keeps it. The two arches need OPPOSITE treatment, so one
        rule applied to both breaks the other one.

        Asserted as an in-run differential, not against hashes copied off a base
        commit. A literal pin says nothing a reader can check, goes stale the
        first time an unrelated field legitimately moves a hash, and when it does
        fail it cannot say which half broke. Instead each arch is checked against
        the OTHER arch's rule applied to its own payload: on gfx942 the shipped
        hash must differ from the hash of the same payload carrying the field,
        and on gfx950 from the hash of the same payload with the field taken out.
        Where in the pair list the field sits does not matter to that claim --
        a payload that carries it hashes differently from one that does not.
        """
        from dataclasses import replace

        from rocke.dispatch.core import _spec_payload, stable_json_hash

        from dispatch.attention import (
            DENSE_ALGORITHM,
            DENSE_GRID_ALGORITHM,
            dispatch_attention,
        )

        FIELD = "kv_storage_dtype"
        # (spec_id, algorithm, arch, batch, hq, hkv, head_size, dtype, omitted)
        cases = (
            ("gfx942_dense", DENSE_ALGORITHM, "gfx942", 1, 32, 8, 128, "bf16", True),
            ("gfx942_dense", DENSE_ALGORITHM, "gfx942", 2, 16, 4, 64, "bf16", True),
            (
                "gfx950_dense_grid", DENSE_GRID_ALGORITHM, "gfx950",
                1, 32, 8, 128, "bf16", False,
            ),  # fmt: skip
        )
        for spec_id, algorithm, arch, b, hq, hkv, d, dtype, omitted in cases:
            with self.subTest(spec_id=spec_id, d=d, dtype=dtype):
                req = AttentionRequest(
                    batch=b, nhead_q=hq, nhead_k=hkv, seqlen_q=512, seqlen_k=512,
                    hdim_q=d, hdim_v=d, arch=arch, mask_type=1, dtype=dtype,
                )  # fmt: skip
                got = dispatch_attention(
                    replace(req, algorithm=algorithm, spec_id=spec_id)
                )
                self.assertIsNone(got.spec.kernel_spec.kv_storage_dtype)
                payload = _spec_payload(got.spec)
                # The hash really is this payload's, so what follows is about
                # the payload and not about some other identity.
                self.assertEqual(got.kernel_id.spec_hash, stable_json_hash(payload))
                # payload["kernel"] is (arch, spec class, ordered (name, value)
                # pairs) -- the cache key itself.
                pairs = payload["kernel"][2]
                names = [name for name, _ in pairs]
                self.assertEqual(FIELD in names, not omitted)
                other = dict(payload)
                other["kernel"] = list(payload["kernel"])
                other["kernel"][2] = (
                    [*pairs, [FIELD, None]]
                    if omitted
                    else [pair for pair in pairs if pair[0] != FIELD]
                )
                self.assertNotEqual(
                    got.kernel_id.spec_hash,
                    stable_json_hash(other),
                    f"{arch}: giving this arch the other one's {FIELD} treatment "
                    f"left the hash unchanged, so the omit rule is not what "
                    f"decides it (omitted={omitted})",
                )

    def test_an_fp8_spec_still_keys_apart_from_its_bf16_twin(self):
        """Dropping kv_storage_dtype while None must not collapse fp8 onto bf16.

        The omission above is what keeps the bf16 hashes, and the risk it
        carries is the opposite error: if an fp8 spec also lost the field, an
        fp8 and a bf16 spec at one shape would share a cache key and a
        compiled binary, and the fp8 launch would run the bf16 loader.
        """
        import dataclasses

        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from kernels.gfx942.attention_dense import Gfx942AttentionDenseSpec

        bf16 = Gfx942AttentionDenseSpec(
            dtype="bf16", head_size=64, num_query_heads=16, num_kv_heads=4,
            batch=2, seqlen_q=512, seqlen_kv=512, causal=True, block_m=128,
        )  # fmt: skip
        fp8 = dataclasses.replace(bf16, kv_storage_dtype="fp8e4m3")
        bf16_key = attention_dense_cache_key(bf16, arch="gfx942")
        fp8_key = attention_dense_cache_key(fp8, arch="gfx942")
        named = lambda key: {name for name, _ in key[2]}  # noqa: E731
        self.assertNotIn("kv_storage_dtype", named(bf16_key))
        self.assertIn("kv_storage_dtype", named(fp8_key))
        self.assertNotEqual(bf16_key, fp8_key)
        self.assertNotEqual(bf16.kernel_name(), fp8.kernel_name())

    def test_require_fp8_kv_dtype_refuses_what_the_arch_cannot_decode(self):
        """The array-side check names the arch's encoding and refuses the rest.

        Compared by dtype NAME, so host-only stand-ins keep this on the CPU
        lane with no torch installed.

        The asymmetry is the point. ``fp8e4m3`` is the 8-bit storage name a
        DeviceArray and an OCP torch tensor both carry, so it claims no
        encoding and every fp8 target takes it. ``fp8e4m3fnuz`` is a claim only
        torch can make, so gfx950 refuses it. A bf16 array is refused on both.
        """
        from kernels.common.attention_dense_spec import require_fp8_kv_dtype

        stored = HostArray((1,), "fp8e4m3")
        fnuz = FnuzTorchTensor()
        ocp = OcpTorchTensor()
        bf16 = HostArray((1,), "bf16")
        # The encoding-agnostic storage name is taken everywhere.
        for arch in ("gfx942", "gfx950"):
            require_fp8_kv_dtype((("k", stored), ("v", stored)), arch=arch)
        # Each arch takes the torch tensor that names ITS encoding.
        require_fp8_kv_dtype((("k", fnuz), ("v", fnuz)), arch="gfx942")
        require_fp8_kv_dtype((("k", ocp), ("v", ocp)), arch="gfx950")
        # ...and refuses the one that names the other, plus a non-fp8 array.
        # The gfx942/ocp row is the one array_info cannot see on its own: it
        # reports "fp8e4m3" for it, exactly as for `stored`.
        for arch, wrong in (
            ("gfx942", ocp),
            ("gfx942", bf16),
            ("gfx950", fnuz),
            ("gfx950", bf16),
        ):
            with self.subTest(arch=arch, dtype=wrong.dtype):
                expected = "FNUZ" if arch == "gfx942" else "OCP"
                with self.assertRaisesRegex(ValueError, expected):
                    require_fp8_kv_dtype((("k", wrong), ("v", wrong)), arch=arch)
        from rocke.runtime.device_array import array_info

        self.assertEqual(array_info(ocp).dtype, array_info(stored).dtype)

    def test_gfx942_dense_fp8_refusals_each_name_their_reason(self):
        """Every fp8 refusal the gate carries, and the storage-dtype validator.

        Each is reachable through dispatch, and dropping any one of them passes
        the golden and every other CPU suite.

        Paged, persistent, ragged and varlen are NOT here: those four are
        refused one step earlier, in ``Gfx942AttentionDenseSpec.__post_init__``
        (as gfx950 refuses the same four), so a spec carrying them cannot be
        built to hand to the gate. They are covered by
        ``test_attention_dense_gfx942.py::
        test_fp8_refuses_the_unservable_kv_addressing_modes_at_construction``.
        """
        from kernels.gfx942.attention_dense import supports_attention_dense

        for label, over, expect in (
            ("cfvst", {"head_size": 128, "use_cfvst": True}, "transposed V"),
            ("sinks", {"use_sinks": True}, "sinks"),
            ("tile", {"block_m": 256, "block_n": 32}, "divisible"),
            # The loader dequantises K/V and the epilogue adds the bias. No
            # test computes the pair, so it is refused, as gfx950 does.
            ("bias", {"use_additive_bias": True}, "bias"),
        ):
            with self.subTest(refusal=label):
                ok, reason = supports_attention_dense(
                    self._gfx942_fp8_spec(**over), arch="gfx942"
                )
                self.assertFalse(ok, f"{label} should be refused")
                self.assertIn(expect, reason)
                self.assertIn("fp8", reason.lower())
        # The four addressing modes the spec itself refuses, so that moving one
        # of them back into supports() alone is a visible change here too.
        for label, over in (
            (
                "paged",
                {"batch": 1, "paged": True, "block_size": 16, "num_kv_blocks": 32},
            ),  # fmt: skip
            ("persistent", {"persistent": True}),
            ("ragged", {"ragged": True}),
            ("varlen", {"varlen": True}),
        ):
            with self.subTest(refusal=label, where="__post_init__"):
                with self.assertRaisesRegex(ValueError, "fp8 KV is not yet supported"):
                    self._gfx942_fp8_spec(**over)
        # A storage format no loader implements is refused by the spec itself,
        # before any support check.
        with self.assertRaisesRegex(ValueError, "kv_storage_dtype"):
            self._gfx942_fp8_spec(kv_storage_dtype="fp8e5m2")

    def test_gfx942_dense_serves_fp8_kv_on_the_naive_v_path(self):
        """gfx942 dense takes fp8 KV where the sync-dequant loader can fill LDS."""
        from kernels.gfx942.attention_dense import supports_attention_dense

        ok, reason = supports_attention_dense(self._gfx942_fp8_spec(), arch="gfx942")
        self.assertTrue(ok, reason)

    def test_gfx942_dense_refuses_an_fp8_cache_past_i32_addressing(self):
        """The fp8 sync loader indexes KV with an i32 ELEMENT offset.

        A wrapped raw-pointer address reads whatever it lands on, unlike the
        bf16 DMA whose buffer resource bounds it. No separate fp8 gate exists:
        the shared preflight refuses a cache at or past INT32_LIMIT *bytes*
        using ``kv_elem_bytes``, which is 1 under fp8, so the shared byte bound
        IS the element bound this loader needs. This pins that equivalence, so
        decoupling ``kv_elem_bytes`` from the preflight cannot go unnoticed.
        """
        from kernels.gfx942.attention_dense import supports_attention_dense

        # 64 * 65536 * 8 * 64 == 2**31 elements == 2**31 B at 1 byte/element.
        over = {"batch": 64, "seqlen_kv": 65536, "num_kv_heads": 8, "head_size": 64}
        ok, reason = supports_attention_dense(
            self._gfx942_fp8_spec(num_query_heads=8, **over), arch="gfx942"
        )
        self.assertFalse(ok)
        self.assertIn("32-bit buffer-resource limit", reason)

        # Half the keys is half the bytes under fp8, so the same shape fits.
        ok_half, why_half = supports_attention_dense(
            self._gfx942_fp8_spec(num_query_heads=8, **{**over, "seqlen_kv": 32768}),
            arch="gfx942",
        )
        self.assertTrue(ok_half, why_half)
        # The same element count at bf16 KV is twice the bytes, so it is
        # refused where fp8 is served. kv_elem_bytes is what separates them.
        ok_bf16, _ = supports_attention_dense(
            self._gfx942_fp8_spec(
                num_query_heads=8,
                kv_storage_dtype=None,
                **{**over, "seqlen_kv": 32768},
            ),
            arch="gfx942",
        )
        self.assertFalse(ok_bf16)

    def test_gfx942_dense_support_check_refuses_another_archs_spec(self):
        """A concrete gfx950 spec never reaches the fp8 gate: promotion refuses it."""
        from kernels.gfx942.attention_dense import supports_attention_dense

        ks = self._fp8_grid_spec()[1].kernel_spec
        ok, reason = supports_attention_dense(ks, arch="gfx942")
        self.assertFalse(ok)
        self.assertIn("promote", reason.lower())

    def test_fnuz_fp8_request_is_rejected_on_gfx950(self):
        with self.assertRaisesRegex(ValueError, "OCP|FNUZ"):
            attention_tuning_spec(self._fp8_req(fp8_fnuz=True), "gfx950_dense_grid")

    def test_fp8_request_flags_must_be_bools(self):
        """``bool("false")`` is True and ``bool(None)`` is False, so coercing
        these flags before checking them would let a string select an fp8 kernel
        and a missing encoding pass as OCP. The request refuses them when it is
        built, so the refusal names the flag."""
        for flag, bad in (("use_fp8", "false"), ("fp8_fnuz", None)):
            with self.subTest(flag=flag), self.assertRaises(ValueError) as caught:
                self._fp8_req(**{flag: bad})
            self.assertEqual(
                str(caught.exception),
                bool_flag_refusal(flag, bad, what="AttentionRequest"),
            )

    def test_runner_rejects_non_ocp_kv_for_an_fp8_spec(self):
        # The binding guard only covers dispatch callers; a direct call to the
        # runner must reject a bf16 or FNUZ K/V for an fp8 spec too, before any
        # launch -- otherwise the OCP-declared pointers read the wrong encoding.
        # The runner reads only the arrays' descriptions here, so host-only
        # stand-ins keep this on the CPU lane: a bf16 array, and the attributes
        # of a FNUZ torch tensor (only torch holds FNUZ fp8).
        from kernels.gfx950.attention_dense import run_attention_dense_torch

        spec = self._fp8_grid_spec()[1].kernel_spec
        for kv in (HostArray((1,), "bf16"), FnuzTorchTensor()):
            with self.subTest(dtype=kv.dtype):
                # The refusal names the arch: the expected encoding is derived
                # from the target, FNUZ on gfx9_mfma and OCP on gfx950.
                with self.assertRaisesRegex(
                    ValueError, r"fp8 dense on gfx950 expects OCP fp8 k"
                ):
                    run_attention_dense_torch(
                        spec=spec,
                        q=kv,
                        k=kv,
                        v=kv,
                        out=kv,
                        scale=0.125,
                        k_scale=0.5,
                        v_scale=0.5,
                    )

    def test_runner_rejects_fp8_spec_with_no_scale(self):
        # The runner defaults k_scale/v_scale to None, not 1.0: a direct caller
        # (bypassing the binding) that omits the fp8 dequant scale must raise, not
        # silently dequantize at unit scale.
        from kernels.gfx950.attention_dense import run_attention_dense_torch

        spec = self._fp8_grid_spec()[1].kernel_spec
        fp8 = HostArray((1,), "fp8e4m3")
        with self.assertRaisesRegex(ValueError, r"requires 'k_scale'"):
            run_attention_dense_torch(
                spec=spec, q=fp8, k=fp8, v=fp8, out=fp8, scale=0.125
            )
        with self.assertRaisesRegex(ValueError, r"requires 'v_scale'"):
            run_attention_dense_torch(
                spec=spec, q=fp8, k=fp8, v=fp8, out=fp8, scale=0.125, k_scale=0.5
            )

    def test_spec_rejects_unknown_kv_storage_dtype(self):
        ks = self._fp8_grid_spec()[1].kernel_spec
        with self.assertRaisesRegex(ValueError, r"kv_storage_dtype must be .*fp8e5m2"):
            replace(ks, kv_storage_dtype="fp8e5m2")

    def test_spec_rejects_fp8_with_unsupported_layouts(self):
        # fp8 KV lands on the contiguous default-grid body only.
        ks = self._fp8_grid_spec()[1].kernel_spec
        for field, overrides in (
            ("persistent", {"persistent": True}),
            ("ragged", {"ragged": True}),
            ("varlen", {"varlen": True}),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(
                    ValueError, rf"fp8 KV is not yet supported with {field}"
                ):
                    replace(ks, **overrides)

    def test_spec_rejects_fp8_with_paged_kv(self):
        # Paged needs a geometry the bf16 body accepts (D128 sliding window), so
        # the only thing that can reject it is the fp8 guard.
        req = self._fp8_req(hdim_q=128, hdim_v=128)
        ks = attention_tuning_spec(req, "gfx950_dense_grid").kernel_spec
        paged = dict(paged=True, block_size=64, num_kv_blocks=32, sliding_window=128)
        replace(ks, kv_storage_dtype=None, **paged)  # bf16: valid
        with self.assertRaisesRegex(
            ValueError, r"fp8 KV is not yet supported with paged"
        ):
            replace(ks, **paged)

    def test_fp8_runtime_shape_specs_sharing_a_key_lower_identically(self):
        """One cache key must mean one binary.

        On the runtime-shape path the head counts are kernargs, so two specs
        differing only in heads share a cache key AND a symbol. The fp8 loader
        baked ``Hkv*D`` at one address site while every other site read the
        kernarg, so those two specs lowered to different IR under that single
        key and the launcher served whichever compiled first to both. bf16 is
        the control: it was always correct here.
        """
        import hashlib

        from kernels.gfx950.attention_dense import (
            Gfx950AttentionDenseSpec,
            attention_dense_cache_key,
            build_attention_dense,
        )
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

        def key_and_ir(nhead_k, kv_storage_dtype):
            spec = Gfx950AttentionDenseSpec(
                batch=1,
                seqlen_q=2048,
                seqlen_kv=2048,
                num_query_heads=32,
                num_kv_heads=nhead_k,
                head_size=64,
                causal=True,
                dtype="bf16",
                block_n=64,
                kv_storage_dtype=kv_storage_dtype,
            )
            self.assertTrue(spec.runtime_shape, "heads must be kernargs here")
            kernel = build_attention_dense(spec, arch="gfx950")
            ir = _lower_kernel_to_llvm_python(
                kernel, arch="gfx950", llvm_flavor="llvm20"
            )
            return (
                attention_dense_cache_key(spec, arch="gfx950"),
                hashlib.sha256(ir.encode("utf-8")).hexdigest(),
            )

        for kv in ("fp8e4m3", None):
            with self.subTest(kv_storage_dtype=kv):
                (key_8, ir_8), (key_4, ir_4) = key_and_ir(8, kv), key_and_ir(4, kv)
                self.assertEqual(key_8, key_4, "the two specs must share a key")
                self.assertEqual(
                    ir_8,
                    ir_4,
                    "two head counts share this cache key, so they must lower to "
                    "the same IR; a baked head stride makes the cache serve one "
                    "binary for both",
                )

    def test_supports_rejects_fp8_tile_not_divisible_by_loader_width(self):
        # The fp8 loaders move 8 elements per thread, so block_n * head_size must
        # divide by num_waves * 64 * 8. bm256/bn32/D64 does not (2048 vs 4096).
        from kernels.gfx950.attention_dense import supports_attention_dense

        ks = self._fp8_grid_spec()[1].kernel_spec
        self.assertTrue(supports_attention_dense(ks, arch="gfx950")[0])
        ok, reason = supports_attention_dense(replace(ks, block_n=32), arch="gfx950")
        self.assertFalse(ok)
        self.assertIn("block_n*head_size", reason)
        self.assertIn("block_n=32", reason)

    def test_both_dense_arches_refuse_an_encoding_declared_without_fp8(self):
        """``fp8_fnuz=True`` with ``use_fp8=False`` is refused on BOTH arches.

        This is a behaviour change, and not only on gfx942: before this change
        both dense factories called ``validate_explicit_fp8_encoding`` under
        ``if req.use_fp8``, which made the validator's other half unreachable,
        so the same request was served a bf16 kernel with the declaration
        dropped on the floor. A caller who sets an encoding believes it pinned
        an fp8 cache, and silently handing it bf16 output is the failure mode
        the encoding gate exists to prevent. gfx950 is asserted alongside
        gfx942 because gfx950 is where the behaviour moved without the feature
        moving with it.

        The control is the point: dropping the stray flag must still route, so
        this pins a refusal of the declaration and not of the shape.
        """
        from rocke.dispatch.core import PinRefused

        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        for arch, spec_id, num_cus in (
            ("gfx942", "gfx942_dense", 304),
            ("gfx950", "gfx950_dense_grid", 256),
        ):

            def _spec(**over):
                req = dict(
                    batch=1,
                    nhead_q=32,
                    nhead_k=8,
                    seqlen_q=4096,
                    seqlen_k=4096,
                    hdim_q=128,
                    hdim_v=128,
                    arch=arch,
                    mask_type=1,
                    dtype="bf16",
                    num_cus=num_cus,
                )
                req.update(over)
                return tuning_spec_with_knobs(
                    AttentionRequest(**req), spec_id, {}
                ).kernel_spec

            with self.subTest(arch=arch, case="stray encoding"):
                with self.assertRaisesRegex(
                    PinRefused, r"fp8_fnuz=True requires use_fp8=True"
                ):
                    _spec(use_fp8=False, fp8_fnuz=True)
            with self.subTest(arch=arch, case="control"):
                self.assertIsNone(_spec(use_fp8=False, fp8_fnuz=False).kv_storage_dtype)

    def test_every_candidate_refuses_an_encoding_declared_without_fp8(self):
        """The stray-encoding rule is applied ONCE, before any candidate.

        The sibling above pins it on a pinned dense spec. This pins that no
        route escapes it. Applied per candidate it was the dense factories'
        rule alone, so ``layout='auto'`` fell through to
        ``attention_unified_2d``, whose ``_reject_fp8_format_arch_mismatch``
        returns None whenever ``use_fp8`` is false: the same request was
        refused by dense and served by unified, and which one a caller got
        depended on the order the ranker reached them in. It now lives in
        ``_request_errors``, which every candidate passes through, because
        ``fp8_fnuz`` describes the encoding of a cache the request never asked
        for and that is a property of the request alone.

        ``auto``, ``dense``, ``paged`` and ``ragged`` are walked, ``auto``
        being the one that routed away from dense. The rule fires ahead of the
        packed-layout admission, so the ragged arm does NOT rest on the layout
        being admitted: a ``batch=2`` ragged request, which
        ``_dense_packed_precheck`` refuses on its own, still reports the
        encoding sentence on both arches. The arm earns its place as the only
        one whose refusal arrives through ``dispatch_attention``'s ragged
        re-raise ("no dense candidate admits this layout='ragged' request").

        The controls carry the admission claim instead of the docstring: for
        each layout a plain request is admitted on (``dense`` and ``ragged``),
        dropping the stray flag must still route, so the refusal above is
        attributable to the flag rather than to the layout. ``auto`` routes to
        the unified kernel and ``paged`` is not admitted for any dtype, so
        neither takes that control. Asking for fp8 properly in each arch's own
        dialect must still route too.
        """
        from dispatch.attention import dispatch_attention

        from . import test_dense_auto_layout as auto

        for arch in ("gfx942", "gfx950"):
            fnuz = arch == "gfx942"
            for layout in ("auto", "dense", "paged", "ragged"):
                with self.subTest(arch=arch, layout=layout):
                    request = auto._request(
                        arch, use_fp8=False, fp8_fnuz=True, layout=layout
                    )
                    with self.assertRaises(ValueError) as caught:
                        dispatch_attention(request)
                    self.assertIn(
                        "fp8_fnuz=True requires use_fp8=True", str(caught.exception)
                    )
                # Pins the admission the arm above would otherwise only assume:
                # with the flag gone, this exact layout still routes, so the
                # refusal came from the flag and not from the layout.
                if layout in ("dense", "ragged"):
                    with self.subTest(
                        arch=arch, layout=layout, case="control: flag dropped"
                    ):
                        served = dispatch_attention(auto._request(arch, layout=layout))
                        self.assertIsNone(served.spec.kernel_spec.kv_storage_dtype)
            with self.subTest(arch=arch, case="control: real fp8 request"):
                served = dispatch_attention(
                    auto._request(arch, use_fp8=True, fp8_fnuz=fnuz)
                )
                self.assertEqual(served.spec.kernel_spec.kv_storage_dtype, "fp8e4m3")

    def _bind_unified_fp8(self, *, use_fp8=True, **bind_kwargs):
        """Bind the unified tuning path for an fp8 problem with the paged-tensor
        validators stubbed out, so only the scale handling is exercised."""
        from dispatch.attention.bindings import bind_tuning_attention_torch

        req = self._fp8_req(use_fp8=use_fp8)
        problem = attention_problem(req)
        self.assertEqual(problem.use_fp8, use_fp8)
        spec = SimpleNamespace(
            path="2d", launch_grid=lambda _p: (1, 1, 1), launch_block=lambda: (64, 1, 1)
        )
        tensors = dict.fromkeys(
            ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table")
        )
        tensors["problem"] = problem
        with mock.patch(
            "dispatch.attention.bindings.validate_tuning_attention_contract"
        ), mock.patch(
            "dispatch.attention.bindings.validate_tuning_attention_tensors",
            return_value=1,
        ):
            return bind_tuning_attention_torch(req, spec, tensors, **bind_kwargs)

    def test_unified_binding_rejects_fp8_problem_with_no_scale(self):
        with self.assertRaisesRegex(ValueError, r"fp8 attention requires 'k_scale'"):
            self._bind_unified_fp8()
        with self.assertRaisesRegex(ValueError, r"fp8 attention requires 'v_scale'"):
            self._bind_unified_fp8(k_scale=0.5)

    def test_unified_binding_forwards_bind_time_scales(self):
        # Regression for the unified path: k_scale/v_scale given at bind time must
        # reach run_unified_attention_torch on a launch with no kwargs.
        captured = {}
        # Patched before binding: the binding imports the runner when it is built.
        with mock.patch(
            "kernels.common.attention_unified.run_unified_attention_torch",
            side_effect=lambda **call: captured.update(call),
        ):
            self._bind_unified_fp8(k_scale=0.5, v_scale=0.25).launch()
        self.assertEqual(captured.get("k_scale"), 0.5)
        self.assertEqual(captured.get("v_scale"), 0.25)

    def test_unified_binding_keeps_forwarding_non_fp8_bind_scales(self):
        # The fp8 hardening above must not narrow the non-fp8 path: the runner
        # only folds the scale in under fp8, but the strided decode path refuses a
        # non-unit scale, and swallowing the kwarg here would swallow that error.
        captured = {}
        with mock.patch(
            "kernels.common.attention_unified.run_unified_attention_torch",
            side_effect=lambda **call: captured.update(call),
        ):
            self._bind_unified_fp8(use_fp8=False, k_scale=0.5, v_scale=0.25).launch()
        self.assertEqual(captured.get("k_scale"), 0.5)
        self.assertEqual(captured.get("v_scale"), 0.25)
