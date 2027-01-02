# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The binding seam: turning a selection into something runnable.

Selection says *which* kernel; :class:`ProblemBinding` says *how to call it*.
These tests pin the seam itself and the GEMM implementation of it, using a
fake runtime so they run on a machine with no GPU -- which is the property the
binding's ``rt``-as-parameter shape exists to preserve.
"""

from __future__ import annotations

import struct
import unittest

from rocke.core.arch import known_arches
from rocke.dispatch.core import Capability, KernelCandidate, ProblemBinding
from rocke.dispatch.gemm.bf16_rcr import dispatch_gemm_bf16, gemm_bf16_candidates
from rocke.dispatch.gemm.common import GemmRequest
from rocke.dispatch.gemm.fp16_rcr import dispatch_gemm_fp16, gemm_fp16_candidates
from rocke.tests.arch_marks import COVERED_ARCHES


class FakeRuntime:
    """Host-memory stand-in for the HIP runtime's allocate/copy/launch surface;
    queued fills and launches are recorded in ``calls``."""

    def __init__(self) -> None:
        self.mem: dict[int, bytearray] = {}
        self._next = 0x1000
        self.calls: list[tuple] = []

    def alloc(self, n: int) -> int:
        ptr = self._next
        self._next += max(n, 1) + 4096
        self.mem[ptr] = bytearray(n)
        return ptr

    def memcpy_h2d(self, ptr: int, buf, n: int) -> None:
        self.mem[ptr][:n] = bytes(memoryview(buf))[:n]

    def memcpy_d2h(self, buf, ptr: int, n: int) -> None:
        memoryview(buf).cast("B")[:n] = self.mem[ptr][:n]

    def memset(self, ptr: int, value: int, n: int) -> None:
        self.mem[ptr][:n] = bytes([value]) * n

    def memset_async(self, ptr: int, value: int, n: int, stream: int = 0) -> None:
        self.calls.append(("memset_async", ptr, value, n, stream))
        self.memset(ptr, value, n)

    def launch(self, fn, grid, block, args, *, stream: int = 0) -> None:
        self.calls.append(("launch", fn, grid, block, args, stream))


def _reference_f32(req):
    """The exact f32 GEMM result of the binding's seeded inputs."""
    import numpy as np
    from rocke.dispatch.gemm.binding import _SEED

    rng = np.random.default_rng(_SEED)
    a = rng.integers(-5, 6, size=(req.M, req.K), dtype=np.int16)
    b = rng.integers(-5, 6, size=(req.N, req.K), dtype=np.int16)
    return a.astype(np.float32) @ b.astype(np.float32).T


def _write_reference_output(rt, binding, ptrs, req, dtype):
    """Fill the C buffer with the exact expected result, as a perfect kernel would."""
    import numpy as np
    from rocke.numeric.bf16 import f32_to_bf16

    ref = _reference_f32(req)
    encoded = ref.astype(np.float16) if dtype == "fp16" else f32_to_bf16(ref)
    rt.mem[ptrs[2]][: encoded.nbytes] = encoded.tobytes()


class TestBindSeam(unittest.TestCase):
    def test_candidate_without_bind_explains_itself(self):
        candidate = KernelCandidate(
            name="selection_only",
            family="demo",
            algorithm="demo",
            spec_id="demo",
            abi_version="demo/v1",
            priority=10,
            capability=Capability(arches=known_arches()),
            _supports=lambda req: (True, ""),
            select_spec=lambda req: None,
            signature=lambda spec: (),
            grid=lambda spec, req: (1, 1, 1),
            block=lambda spec: (1, 1, 1),
            sweep_space=lambda req: (),
        )
        with self.assertRaises(NotImplementedError) as ctx:
            candidate.bound(object())
        # The message has to name the candidate and the remedy: a selectable
        # but unlaunchable candidate is a gap, not an error in the caller.
        self.assertIn("selection_only", str(ctx.exception))
        self.assertIn("bind", str(ctx.exception))

    def test_binding_adapts_to_the_manifest_problem_builder_tuple(self):
        binding = ProblemBinding(
            grid=(2, 3, 4),
            block=(64, 1, 1),
            make_args=lambda rt: (b"", ()),
            check=lambda rt, ptrs: (0.0, 0, 0),
            flop=1.0,
            bytes_moved=2.0,
        )
        make_args, grid, block, flop, bytes_xfer, check, reset_outputs = (
            binding.as_problem_builder()
        )
        self.assertEqual(
            (grid, block, flop, bytes_xfer), ((2, 3, 4), (64, 1, 1), 1.0, 2.0)
        )
        self.assertIs(make_args, binding.make_args)
        self.assertIs(check, binding.check)
        self.assertIsNone(reset_outputs)

    def test_launch_queues_the_reset_before_the_kernel(self):
        binding = ProblemBinding(
            grid=(2, 3, 4),
            block=(64, 1, 1),
            make_args=lambda rt: (b"", ()),
            check=lambda rt, ptrs: (0.0, 0, 0),
            flop=1.0,
            bytes_moved=2.0,
            reset_outputs=lambda rt, ptrs, stream: rt.memset_async(
                ptrs[0], 0, 16, stream
            ),
        )
        rt = FakeRuntime()
        buffer = rt.alloc(16)
        binding.launch(rt, "fn", b"args", (buffer,), stream=7)
        binding.launch(rt, "fn", b"args", (buffer,), stream=7)
        # Every launch, not only the first, is preceded by the reset, on the
        # launch's own stream.
        expected_pair = [
            ("memset_async", buffer, 0, 16, 7),
            ("launch", "fn", (2, 3, 4), (64, 1, 1), b"args", 7),
        ]
        self.assertEqual(rt.calls, expected_pair * 2)


class TestGemmBinding(unittest.TestCase):
    CASES = tuple(
        (arch, dtype, dispatch)
        for arch in COVERED_ARCHES
        for dtype, dispatch in (
            ("fp16", dispatch_gemm_fp16),
            ("bf16", dispatch_gemm_bf16),
        )
    )

    def _request(self, dtype, arch):
        return GemmRequest(M=64, N=128, K=256, arch=arch, dtype=dtype)

    def test_geometry_comes_from_the_dispatcher_not_recomputed(self):
        # The whole point of binding on the candidate: one definition of the
        # launch geometry. If a binding ever recomputed it from tile fields,
        # this is the test that catches the drift.
        for arch, dtype, dispatch in self.CASES:
            with self.subTest(arch=arch, dtype=dtype):
                result = dispatch(self._request(dtype, arch))
                binding = result.bind()
                self.assertEqual(binding.grid, result.grid)
                self.assertEqual(binding.block, result.block)

    def test_roofline_denominators(self):
        for arch, dtype, dispatch in self.CASES:
            with self.subTest(arch=arch, dtype=dtype):
                req = self._request(dtype, arch)
                binding = dispatch(req).bind()
                self.assertEqual(binding.flop, 2.0 * req.M * req.N * req.K)
                self.assertEqual(
                    binding.bytes_moved,
                    2.0 * (req.M * req.K + req.N * req.K + req.M * req.N),
                )

    def test_packed_args_match_the_declared_signature(self):
        for arch, dtype, dispatch in self.CASES:
            with self.subTest(arch=arch, dtype=dtype):
                req = self._request(dtype, arch)
                result = dispatch(req)
                args, ptrs = result.bind().make_args(FakeRuntime())
                self.assertEqual(len(ptrs), 3)
                a, b, c, m, n, k = struct.unpack("<QQQiii", args)
                self.assertEqual((m, n, k), (req.M, req.N, req.K))
                self.assertEqual((a, b, c), ptrs)

    def test_verify_accepts_an_exact_kernel_and_rejects_a_wrong_one(self):
        for arch, dtype, dispatch in self.CASES:
            with self.subTest(arch=arch, dtype=dtype):
                req = self._request(dtype, arch)
                binding = dispatch(req).bind(verify=True)
                rt = FakeRuntime()
                _args, ptrs = binding.make_args(rt)

                _write_reference_output(rt, binding, ptrs, req, dtype)
                _diff, bad, total = binding.check(rt, ptrs)
                self.assertEqual(bad, 0, "an exact kernel must verify clean")
                self.assertEqual(total, req.M * req.N)

                # make_args memset C to zero, so re-binding gives a "kernel
                # that never wrote anything" -- the check must notice.
                rt_zero = FakeRuntime()
                _args, zero_ptrs = binding.make_args(rt_zero)
                _diff, bad_zero, _total = binding.check(rt_zero, zero_ptrs)
                self.assertGreater(bad_zero, 0, "a silent kernel must fail verify")

    def test_binding_without_verify_does_no_reference_work(self):
        for arch in COVERED_ARCHES:
            with self.subTest(arch=arch):
                req = self._request("fp16", arch)
                binding = dispatch_gemm_fp16(req).bind()
                rt = FakeRuntime()
                _args, ptrs = binding.make_args(rt)
                diff, bad, total = binding.check(rt, ptrs)
                self.assertEqual((diff, bad), (0.0, 0))
                self.assertEqual(total, req.M * req.N)

    def test_row_strides_reach_the_arguments_and_the_buffers(self):
        import numpy as np

        req = GemmRequest(M=512, N=512, K=256, arch="gfx1201", lda=288, ldb=272)
        binding = dispatch_gemm_fp16(req).bind(verify=True)
        rt = FakeRuntime()
        args, ptrs = binding.make_args(rt)
        a, b, c, m, n, k, lda, ldb = struct.unpack("<QQQiiiii", args)
        self.assertEqual((a, b, c), ptrs)
        self.assertEqual((m, n, k, lda, ldb), (512, 512, 256, 288, 272))
        self.assertEqual(len(rt.mem[a]), 2 * 512 * 288)
        self.assertEqual(len(rt.mem[b]), 2 * 512 * 272)
        # The reference is the product of the first K elements of each row,
        # so the padding must hold something a correct kernel never reads.
        rows = np.frombuffer(bytes(rt.mem[a]), dtype=np.float16).reshape(512, 288)
        self.assertTrue((rows[:, 256:] != 0).all())
        _write_reference_output(rt, binding, ptrs, req, "fp16")
        _diff, bad, total = binding.check(rt, ptrs)
        self.assertEqual((bad, total), (0, 512 * 512))

    def test_every_registered_gemm_candidate_can_bind(self):
        # Registration and launchability should not drift apart within a
        # family that has opted into binding.
        for candidate in gemm_fp16_candidates() + gemm_bf16_candidates():
            with self.subTest(candidate=candidate.name):
                self.assertIsNotNone(candidate.bind)


class TestGemmSplitKBinding(unittest.TestCase):
    """A split-K selection binds to the f32 workspace its spec declares.

    M=N=512, K=1024 leaves a 4x4 tile grid, which the dispatcher splits over K
    on every covered target. The kernel then adds f32 partial sums into
    ``Cf32[M, N]``: 4 * M * N bytes, twice a 16-bit C.
    """

    M, N, K = 512, 512, 1024

    def _results(self):
        for arch, dtype, dispatch in TestGemmBinding.CASES:
            req = GemmRequest(M=self.M, N=self.N, K=self.K, arch=arch, dtype=dtype)
            result = dispatch(req)
            # Precondition, not the claim: without split-K nothing here is
            # exercised (ROCKE_GEMM_SPLIT_K=off in the environment would do it).
            self.assertGreater(result.spec.trait.split_k, 1, f"{arch} {dtype}")
            yield arch, dtype, result

    def test_output_is_the_f32_workspace_reset_by_every_launch(self):
        workspace_bytes = 4 * self.M * self.N
        for arch, dtype, result in self._results():
            with self.subTest(arch=arch, dtype=dtype):
                binding = result.bind()
                rt = FakeRuntime()
                args, ptrs = binding.make_args(rt)
                self.assertEqual(len(rt.mem[ptrs[2]]), workspace_bytes)
                self.assertEqual(struct.unpack("<QQQiii", args)[2], ptrs[2])
                binding.launch(rt, "fn", args, ptrs)
                binding.launch(rt, "fn", args, ptrs)
                fills = [c for c in rt.calls if c[0] == "memset_async"]
                launches = [c for c in rt.calls if c[0] == "launch"]
                self.assertEqual(
                    fills, [("memset_async", ptrs[2], 0, workspace_bytes, 0)] * 2
                )
                self.assertEqual(rt.calls[0][0], "memset_async")
                self.assertEqual(len(launches), 2)
                self.assertEqual(launches[0][2], result.grid)

    def test_verify_casts_the_f32_workspace_to_the_result_dtype(self):
        for arch, dtype, result in self._results():
            with self.subTest(arch=arch, dtype=dtype):
                binding = result.bind(verify=True)
                rt = FakeRuntime()
                _args, ptrs = binding.make_args(rt)
                # Exact f32 sums pass only when check reads 4-byte elements and
                # rounds them to the 16-bit result itself.
                ref = _reference_f32(result.request)
                rt.mem[ptrs[2]][:] = ref.tobytes()
                _diff, bad, total = binding.check(rt, ptrs)
                self.assertEqual((bad, total), (0, self.M * self.N))

                rt.mem[ptrs[2]][:] = bytes(len(rt.mem[ptrs[2]]))
                _diff, bad_zero, _total = binding.check(rt, ptrs)
                self.assertGreater(bad_zero, 0, "an untouched workspace must fail")

    def test_a_selection_without_split_k_needs_no_reset(self):
        for arch, dtype, dispatch in TestGemmBinding.CASES:
            with self.subTest(arch=arch, dtype=dtype):
                result = dispatch(
                    GemmRequest(M=64, N=128, K=256, arch=arch, dtype=dtype)
                )
                self.assertEqual(result.spec.trait.split_k, 1)
                binding = result.bind()
                self.assertIsNone(binding.reset_outputs)
                rt = FakeRuntime()
                _args, ptrs = binding.make_args(rt)
                self.assertEqual(len(rt.mem[ptrs[2]]), 2 * 64 * 128)

    def test_a_spec_whose_result_is_not_the_binding_dtype_is_refused(self):
        from dataclasses import replace

        from rocke.dispatch.gemm.binding import gemm_rcr_binding
        from rocke.instances.common.gemm_universal import DataSpec

        result = dispatch_gemm_fp16(
            GemmRequest(M=64, N=128, K=256, arch=COVERED_ARCHES[0])
        )
        bf16 = DataSpec(dtype_a="bf16", dtype_b="bf16", dtype_c="bf16")
        result = replace(result, spec=replace(result.spec, data=bf16))
        with self.assertRaisesRegex(
            ValueError,
            r"gemm binding failed - spec.output.result_dtype='bf16', "
            r"expected the binding dtype 'fp16'",
        ):
            gemm_rcr_binding(result, True, dtype="fp16")


class TestBindingRatchet(unittest.TestCase):
    """`bind` is mandatory per family, and the set of exempt families shrinks.

    Not a global mandate like `capability`, because `capability` is a
    declaration every candidate can make and `bind` is behavior that has to be
    written. A family opts in once backfilled; these tests make sure the opt-in
    is real and that the families still exempt are exempt on purpose.
    """

    # Every family whose candidates cannot yet be launched, with the reason.
    # Deleting an entry here is how a family graduates; adding one should
    # require the same argument the originals did.
    _EXEMPT = {
        # No args signature declared yet (`signature=lambda _spec: ()`), so
        # there is nothing to pack. Backfilling the signature comes first.
        "norm2d": "no args signature",
        # Also has no grid: it is computed at runtime from num_m_blocks.
        "moe_fused_mega": "no args signature, runtime grid",
    }

    def _registries(self):
        from rocke.dispatch.families.moe import MOE_REGISTRY
        from rocke.dispatch.families.norm import NORM_REGISTRY
        from rocke.dispatch.gemm.bf16_rcr import GEMM_BF16_REGISTRY
        from rocke.dispatch.gemm.fp16_rcr import GEMM_FP16_REGISTRY

        return (
            GEMM_FP16_REGISTRY,
            GEMM_BF16_REGISTRY,
            MOE_REGISTRY,
            NORM_REGISTRY,
        )

    def test_a_requiring_family_has_no_unbound_candidates(self):
        for registry in self._registries():
            if not registry.require_binding:
                continue
            for candidate in registry.candidates():
                with self.subTest(family=registry.family, candidate=candidate.name):
                    self.assertIsNotNone(candidate.bind)

    def test_exempt_families_are_exactly_the_documented_ones(self):
        exempt = {r.family for r in self._registries() if not r.require_binding}
        self.assertEqual(
            exempt,
            set(self._EXEMPT),
            "a family changed its binding stance; update _EXEMPT with the reason",
        )

    def test_registration_fails_when_a_required_binding_is_missing(self):
        from rocke.dispatch.core import CandidateRegistry

        registry = CandidateRegistry("demo", require_binding=True)
        candidate = KernelCandidate(
            name="unbound",
            family="demo",
            algorithm="demo",
            spec_id="demo",
            abi_version="demo/v1",
            priority=10,
            capability=Capability(arches=known_arches()),
            _supports=lambda req: (True, ""),
            select_spec=lambda req: None,
            signature=lambda spec: (),
            grid=lambda spec, req: (1, 1, 1),
            block=lambda spec: (1, 1, 1),
            sweep_space=lambda req: (),
        )
        with self.assertRaises(ValueError) as ctx:
            registry.register(candidate)
        message = str(ctx.exception)
        self.assertIn("unbound", message)
        self.assertIn("bind", message)

    def test_a_non_requiring_family_still_accepts_an_unbound_candidate(self):
        from rocke.dispatch.core import CandidateRegistry

        registry = CandidateRegistry("demo")
        registry.register(
            KernelCandidate(
                name="unbound",
                family="demo",
                algorithm="demo",
                spec_id="demo",
                abi_version="demo/v1",
                priority=10,
                capability=Capability(arches=known_arches()),
                _supports=lambda req: (True, ""),
                select_spec=lambda req: None,
                signature=lambda spec: (),
                grid=lambda spec, req: (1, 1, 1),
                block=lambda spec: (1, 1, 1),
                sweep_space=lambda req: (),
            )
        )
        self.assertEqual(len(registry.candidates()), 1)

    def test_coverage_reports_bindability(self):
        from rocke.dispatch.gemm.fp16_rcr import GEMM_FP16_REGISTRY

        coverage = GEMM_FP16_REGISTRY.coverage()
        self.assertTrue(coverage["requires_binding"])
        self.assertTrue(all(c["bindable"] for c in coverage["candidates"]))


class TestHostEncoding(unittest.TestCase):
    """The binding encodes through rocke.numeric.storage, not a codec of its own.

    A second codec beside the shared one is how a harness ends up agreeing with
    itself rather than with the device: the binding's old bf16 copy turned a NaN
    into an infinity. The shared codec's own tests pin NaN and rounding.
    """

    def test_binding_holds_no_codec_of_its_own(self):
        from rocke.dispatch.gemm import binding

        for name in (
            "f32_to_bf16",
            "bf16_to_f32",
            "bf16_from_f32",
            "f32_from_bf16",
            "encode",
            "decode",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(binding, name))


if __name__ == "__main__":
    unittest.main()
