# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Executable attention candidates own a complete launch contract."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest import mock

from dispatch.attention import (
    ATTENTION_EXECUTION_REGISTRY,
    ATTENTION_ROUTE_REGISTRY,
    AttentionRequest,
    attention_execution_candidates,
)
from dispatch.attention import bindings as attention_bindings
from dispatch.attention.common import AttentionTuningSpec, attention_problem
from kernels.common.attention_dense_spec import AttentionDenseSpec
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.host_arrays import HostArray

from ._fake_paged_tensors import paged_arrays as _paged_tensors
from ._fake_paged_tensors import stand_in as _array


def _req(arch="gfx950", **kw) -> AttentionRequest:
    base = dict(
        batch=1,
        nhead_q=32,
        nhead_k=8,
        seqlen_q=1024,
        seqlen_k=1024,
        hdim_q=128,
        hdim_v=128,
        arch=arch,
        dtype="bf16",
        mask_type=1,
    )
    base.update(kw)
    return AttentionRequest(**base)


class TestRegistrySplit(unittest.TestCase):
    def test_routing_labels_are_not_on_the_execution_registry(self):
        exec_names = {c.name for c in attention_execution_candidates()}
        route_names = {c.name for c in ATTENTION_ROUTE_REGISTRY.candidates()}
        for name in (
            "attention_unified_2d",
            "attention_unified_3d",
            "attention_d256_decode",
            "attention_gfx942_dense_pipe",
            "attention_gfx950_d256",
        ):
            self.assertIn(name, route_names)
            self.assertNotIn(name, exec_names)

    def test_route_only_candidates_are_not_executable(self):
        for name in (
            "attention_unified_2d",
            "attention_unified_3d",
            "attention_d256_decode",
            "attention_gfx942_dense_pipe",
            "attention_gfx950_d256",
        ):
            with self.subTest(name=name):
                candidate = ATTENTION_ROUTE_REGISTRY.get(name)
                self.assertIsNone(candidate.build)
                self.assertIsNone(candidate.bind_torch)

    def test_every_execution_candidate_is_buildable_and_torch_bindable(self):
        self.assertTrue(ATTENTION_EXECUTION_REGISTRY.require_build)
        self.assertTrue(ATTENTION_EXECUTION_REGISTRY.require_torch_binding)
        for candidate in attention_execution_candidates():
            with self.subTest(candidate=candidate.name):
                self.assertIsNotNone(candidate.build)
                self.assertIsNotNone(candidate.bind_torch)

    def test_execution_registry_rejects_a_candidate_without_build(self):
        from rocke.dispatch.core import (
            CandidateRegistry,
            Capability,
            KernelCandidate,
        )

        from dispatch.attention.common import (
            ATTENTION_ABI_VERSION,
            ATTENTION_DIM_VOCABULARY,
            FAMILY,
        )

        registry = CandidateRegistry(
            FAMILY,
            dim_vocabulary=ATTENTION_DIM_VOCABULARY,
            require_build=True,
            require_torch_binding=True,
        )
        candidate = KernelCandidate(
            name="attention_missing_build",
            family=FAMILY,
            algorithm="probe",
            spec_id="probe",
            abi_version=ATTENTION_ABI_VERSION,
            priority=100,
            capability=Capability(arches=("gfx950",), dtypes=("bf16",)),
            _supports=lambda _req: (True, "ok"),
            select_spec=lambda _req: None,
            signature=lambda _spec: (),
            grid=lambda _spec, _req: (1, 1, 1),
            block=lambda _spec: (1, 1, 1),
            sweep_space=lambda _req: (),
            build=None,
            bind_torch=lambda *_args, **_kw: None,
        )
        with self.assertRaisesRegex(ValueError, "declares no build"):
            registry.register(candidate)

    def test_dense_select_spec_returns_an_attention_tuning_spec(self):
        candidate = ATTENTION_EXECUTION_REGISTRY.get(
            "attention_gfx950_dense_persist_widedma"
        )
        req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(req)
        self.assertIsInstance(spec, AttentionTuningSpec)
        self.assertEqual(spec.path, "dense")
        self.assertIsInstance(spec.kernel_spec, AttentionDenseSpec)
        self.assertIn("@", spec.tuning_id)
        self.assertNotEqual(candidate.grid(spec, req), (0, 0, 0))
        self.assertNotEqual(candidate.block(spec), (0, 0, 0))
        self.assertTrue(candidate.signature(spec))

    def test_tuning_select_spec_returns_an_attention_tuning_spec(self):
        candidate = next(
            c
            for c in attention_execution_candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm")
        )
        req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(req)
        self.assertIsInstance(spec, AttentionTuningSpec)
        self.assertIn("@", spec.tuning_id)
        self.assertNotEqual(candidate.grid(spec, req), (0, 0, 0))
        built = candidate.built(spec, "gfx950")
        self.assertTrue(getattr(built, "name", None) or built)

    def test_gfx942_dense_bind_torch_omits_paged_kwargs(self):
        candidate = ATTENTION_EXECUTION_REGISTRY.get("attention_gfx942_dense")
        req = _req(
            arch="gfx942",
            dtype="fp16",
            algorithm=candidate.algorithm,
            spec_id=candidate.spec_id,
        )
        spec = candidate.select_spec(req)
        tensors = {"q": object(), "k": object(), "v": object(), "out": object()}
        captured = {}

        def fake_run(
            *,
            spec,
            q,
            k,
            v,
            out,
            scale,
            stream=0,
            arch="gfx942",
            cu_seqlens_q=None,
            cu_seqlens_kv=None,
        ):
            captured.update(
                spec=spec,
                q=q,
                k=k,
                v=v,
                out=out,
                scale=scale,
                stream=stream,
                arch=arch,
            )
            return "ok"

        with mock.patch.object(
            attention_bindings,
            "_dense_runner",
            return_value=fake_run,
        ):
            binding = attention_bindings.bind_dense_attention_torch(req, spec, tensors)
            binding.launch()
        self.assertEqual(captured["spec"], spec.kernel_spec)
        self.assertEqual(binding.grid, candidate.grid(spec, req))
        self.assertEqual(binding.block, candidate.block(spec))
        self.assertEqual(captured["q"], tensors["q"])
        self.assertEqual(captured["arch"], "gfx942")
        self.assertNotIn("block_tables", captured)
        self.assertNotIn("kv_lens", captured)
        self.assertNotIn("sinks", captured)

    def test_explicit_binding_validates_every_paged_input_class(self):
        problem = attention_problem(_req())
        valid = _paged_tensors()
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(problem, valid),
            64,
        )
        row_padded = dict(valid)
        row_padded["block_table"] = _array(
            (1, 64),
            "i32",
            [list(range(64))],
            contiguous=False,
            strides=(80, 1),
        )
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(problem, row_padded),
            64,
        )
        cases = {
            "q_shape": ("q", _array((1023, 32, 128), "bf16")),
            "k_dtype": ("k", _array((64, 16, 8, 128), "fp16")),
            "v_shape": ("v", _array((63, 16, 8, 128), "bf16")),
            "cu_dtype": (
                "cu_seqlens_q",
                _array((2,), "fp16", [0, 1024]),
            ),
            "seqused_range": (
                "seqused_k",
                _array((1,), "i32", [1025]),
            ),
            "block_table_shape": (
                "block_table",
                _array((2, 32), "i32", [list(range(32))] * 2),
            ),
            "block_table_stride": (
                "block_table",
                _array(
                    (1, 64),
                    "i32",
                    [list(range(64))],
                    strides=(128, 2),
                ),
            ),
        }
        for label, (name, replacement) in cases.items():
            with self.subTest(name=label), self.assertRaises(ValueError):
                tensors = dict(valid)
                tensors[name] = replacement
                attention_bindings.validate_tuning_attention_tensors(problem, tensors)
        content_cases = {
            "cu_start": (
                "cu_seqlens_q",
                _array((2,), "i32", [1, 1024]),
                "must start at 0",
            ),
            "cu_end": (
                "cu_seqlens_q",
                _array((2,), "i32", [0, 1000]),
                "end at total_q",
            ),
            "block_table_negative": (
                "block_table",
                _array((1, 64), "i32", [[-1] + list(range(1, 64))]),
                r"block_table\[0, 0\]=-1 is outside",
            ),
            "block_table_past_cache": (
                "block_table",
                _array((1, 64), "i32", [[64] + list(range(1, 64))]),
                r"block_table\[0, 0\]=64 is outside \[0, 64\)",
            ),
        }
        for label, (name, replacement, message) in content_cases.items():
            with self.subTest(name=label), self.assertRaisesRegex(ValueError, message):
                tensors = dict(valid)
                tensors[name] = replacement
                attention_bindings.validate_tuning_attention_tensors(problem, tensors)
        tensors = dict(valid)
        tensors["k"] = _array((64, 16, 8, 128), "bf16", contiguous=False)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            attention_bindings.validate_tuning_attention_tensors(problem, tensors)

    def test_explicit_binding_bounds_each_sequences_query_rows(self):
        """A bias launch bounds the bias's largest index by max_seqlen_q, so the
        query offsets of a 2-sequence problem must stay monotonic and give no
        sequence more than max_seqlen_q rows."""
        problem = attention_problem(_req(batch=2))
        self.assertEqual(problem.num_seqs, 2)
        self.assertEqual(problem.max_seqlen_q, 1024)
        valid = {
            "q": _array((2048, 32, 128), "bf16"),
            "out": _array((2048, 32, 128), "bf16"),
            "k": _array((128, 16, 8, 128), "bf16"),
            "v": _array((128, 16, 8, 128), "bf16"),
            "cu_seqlens_q": _array((3,), "i32", [0, 1024, 2048]),
            "seqused_k": _array((2,), "i32", [1024, 1024]),
            "block_table": _array(
                (2, 64), "i32", [list(range(64)), list(range(64, 128))]
            ),
        }
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(problem, valid), 128
        )
        content_cases = {
            # Sequence 0 has 1536 rows, past max_seqlen_q=1024.
            "longer_than_max_seqlen_q": (
                [0, 1536, 2048],
                "cu_seqlens_q contains an unsupported per-sequence length",
            ),
            # The offsets go down from 2100 to 2048.
            "decreasing": ([0, 2100, 2048], "must start at 0, end at total_q, and be"),
        }
        for label, (offsets, message) in content_cases.items():
            with self.subTest(name=label), self.assertRaisesRegex(ValueError, message):
                tensors = dict(valid)
                tensors["cu_seqlens_q"] = _array((3,), "i32", offsets)
                attention_bindings.validate_tuning_attention_tensors(problem, tensors)

    def test_explicit_binding_can_skip_only_metadata_content_sync(self):
        problem = attention_problem(_req())
        tensors = _paged_tensors()
        tensors["block_table"] = _array((1, 64), "i32", [[999] + list(range(1, 64))])
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(
                problem, tensors, validate_contents=False
            ),
            64,
        )

    def test_explicit_binding_rejects_a_table_narrower_than_max_seqlen_k(self):
        # A row of 63 blocks of 16 holds 1008 tokens, fewer than max_seqlen_k=1024: a
        # sequence of max_seqlen_k would read past its row. Refused without reading
        # contents, even though this sequence's 1000 tokens fit.
        problem = attention_problem(_req())
        tensors = _paged_tensors()
        tensors["seqused_k"] = _array((1,), "i32", [1000])
        tensors["block_table"] = _array((1, 63), "i32", [list(range(63))])
        for validate_contents in (True, False):
            with self.subTest(validate_contents=validate_contents):
                with self.assertRaisesRegex(ValueError, "max_seqlen_k=1024"):
                    attention_bindings.validate_tuning_attention_tensors(
                        problem, tensors, validate_contents=validate_contents
                    )

    def test_explicit_binding_rejects_seqused_k_outside_max_seqlen_k(self):
        # A length below 0 or past max_seqlen_k=1024 would index outside the block
        # table row the width check sized; both bounds are checked from the contents.
        problem = attention_problem(_req())
        for kv_len in (-1, 1025):
            with self.subTest(seqused_k=kv_len):
                tensors = _paged_tensors()
                tensors["seqused_k"] = _array((1,), "i32", [kv_len])
                with self.assertRaisesRegex(
                    ValueError, rf"seqused_k\[0\]={kv_len} is outside \[0, 1024\]"
                ):
                    attention_bindings.validate_tuning_attention_tensors(
                        problem, tensors
                    )

    def test_explicit_binding_accepts_seqused_k_at_both_bounds(self):
        problem = attention_problem(_req())
        for kv_len in (0, 1024):
            with self.subTest(seqused_k=kv_len):
                tensors = _paged_tensors()
                tensors["seqused_k"] = _array((1,), "i32", [kv_len])
                self.assertEqual(
                    attention_bindings.validate_tuning_attention_tensors(
                        problem, tensors
                    ),
                    64,
                )

    def test_explicit_binding_accepts_a_table_exactly_max_seqlen_k_wide(self):
        # ceil(1000 / 16) = 63 columns hold 1008 >= 1000 tokens.
        problem = attention_problem(_req(seqlen_k=1000))
        tensors = _paged_tensors()
        tensors["seqused_k"] = _array((1,), "i32", [1000])
        tensors["block_table"] = _array((1, 63), "i32", [list(range(63))])
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(problem, tensors), 64
        )

    def test_explicit_binding_ignores_invalid_unused_table_columns(self):
        problem = attention_problem(_req())
        tensors = _paged_tensors()
        tensors["seqused_k"] = _array((1,), "i32", [16])
        tensors["block_table"] = _array(
            (1, 64),
            "i32",
            [[0] + [999] * 63],
        )
        self.assertEqual(
            attention_bindings.validate_tuning_attention_tensors(problem, tensors),
            64,
        )

    def test_explicit_binding_rejects_cpu_and_semantic_mismatches(self):
        request = _req()
        problem = attention_problem(request)
        tensors = _paged_tensors()
        for tensor in tensors.values():
            tensor.device = None  # host memory
        with self.assertRaisesRegex(ValueError, "HIP/CUDA"):
            attention_bindings.validate_tuning_attention_tensors(problem, tensors)

        candidate = next(
            c
            for c in attention_execution_candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm")
        )
        spec = candidate.select_spec(
            replace(request, algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        )
        with self.assertRaisesRegex(ValueError, "num_query_heads"):
            attention_bindings.validate_tuning_attention_contract(
                request,
                replace(problem, num_query_heads=16),
                spec,
            )

    def test_explicit_binding_refreshes_large_cache_addressing(self):
        candidate = next(
            c
            for c in attention_execution_candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm")
        )
        req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(req)
        tensors = _paged_tensors(num_blocks=65537)
        captured = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return "ok"

        with mock.patch(
            "kernels.common.attention_unified.run_unified_attention_torch",
            side_effect=fake_run,
        ):
            binding = candidate.bound_torch(req, spec, tensors)
            binding.launch()
        runtime_spec = captured["tuning_spec"]
        self.assertTrue(runtime_spec.kernel_spec.use_i64_kv_addr)
        self.assertEqual(runtime_spec.num_kv_blocks, 65537)
        self.assertEqual(runtime_spec.tuning_id, spec.tuning_id)
        self.assertEqual(binding.grid, runtime_spec.launch_grid(attention_problem(req)))

    def test_explicit_binding_rejects_raw_additive_bias_inputs(self):
        """The binding derives the bias kernargs from tensors["attn_bias"], so
        the raw runner names are refused in tensors and launch kwargs."""
        candidate = next(
            c
            for c in attention_execution_candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm")
        )
        req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(req)
        captured = {}

        def fake_run(**kwargs):
            captured.update(kwargs)
            return "ok"

        with mock.patch(
            "kernels.common.attention_unified.run_unified_attention_torch",
            side_effect=fake_run,
        ):
            for name in (
                "additive_bias",
                "additive_bias_batch_stride",
                "additive_bias_head_stride",
                "additive_bias_sq_stride",
            ):
                with self.subTest(where="tensors", name=name):
                    tensors = _paged_tensors()
                    tensors[name] = 0
                    with self.assertRaisesRegex(ValueError, f"{name} in tensors"):
                        candidate.bound_torch(req, spec, tensors)

            binding = candidate.bound_torch(req, spec, _paged_tensors())
            with self.assertRaisesRegex(ValueError, "additive_bias in launch kwargs"):
                binding.launch(additive_bias=object())
            self.assertEqual(captured, {})

            binding.launch()
        self.assertFalse(any(k.startswith("additive_bias") for k in captured))

    def test_explicit_binding_refuses_a_non_bool_skip_option(self):
        """``bool("False")`` is True, so a coerced string would skip the checks."""
        candidate = next(
            c
            for c in attention_execution_candidates()
            if c.name.startswith("attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm")
        )
        req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
        spec = candidate.select_spec(req)
        tensors = _paged_tensors()
        tensors["block_table"] = _array((1, 64), "i32", [[999] + list(range(1, 64))])
        for value in ("False", 0, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    candidate.bound_torch(
                        req, spec, tensors, unsafe_skip_paged_value_validation=value
                    )
                self.assertEqual(
                    str(caught.exception),
                    bool_flag_refusal(
                        "unsafe_skip_paged_value_validation",
                        value,
                        what="bind_tuning_attention_torch",
                    ),
                )
        with self.assertRaisesRegex(ValueError, "block"):
            candidate.bound_torch(req, spec, tensors)
        candidate.bound_torch(
            req, spec, tensors, unsafe_skip_paged_value_validation=True
        )

    def test_runner_rejects_tuning_spec_bias_mismatch(self):
        """``run_unified_attention_torch(tuning_spec=...)`` is a public entry too.
        A spec and problem that disagree on ``use_additive_bias`` would misalign
        the positional kernargs, so the runner refuses them before launch."""
        from kernels.common import attention_unified as au

        for prefix in (
            "attention_gfx950_u2d_narrow_nw2_mw16_t4xb_llvm",
            "attention_gfx950_u3d_splitkv_seg16_t1xb",
        ):
            candidate = next(
                c for c in attention_execution_candidates() if c.name.startswith(prefix)
            )
            req = _req(algorithm=candidate.algorithm, spec_id=candidate.spec_id)
            spec = candidate.select_spec(req)
            bias_spec = replace(
                spec, kernel_spec=replace(spec.kernel_spec, use_additive_bias=True)
            )
            problem = attention_problem(req)
            for case, prob, tspec in (
                (
                    "bias_problem_plain_spec",
                    replace(problem, use_additive_bias=True),
                    spec,
                ),
                ("plain_problem_bias_spec", problem, bias_spec),
            ):
                with self.subTest(candidate=prefix, case=case), mock.patch.object(
                    au, "_resolve_attention_arch", return_value="gfx950"
                ):
                    with self.assertRaisesRegex(ValueError, "disagrees with problem"):
                        au.run_unified_attention_torch(
                            problem=prob,
                            q=None,
                            k=None,
                            v=None,
                            out=None,
                            cu_seqlens_q=None,
                            seqused_k=None,
                            softmax_scale=1.0,
                            block_table=None,
                            softcap=0.0,
                            tuning_spec=tspec,
                        )


if __name__ == "__main__":
    unittest.main()
