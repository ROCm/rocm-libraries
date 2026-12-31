# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""GDN decode spec rules and emission, without a GPU.

Covers the ``spec -> IR`` direction: which specs the validator admits, and that
the specs this family actually ships lower to LLVM IR -- every registered tile's
base configuration, every case's ``auto`` configuration plus the default, the
``simple`` reference body and the ``no_l2norm`` variant.
That is a CURATED list, not the admitted space: the validator admits 54 legal
tile combinations at the reference shape, times the dtype axis, and this file
does not walk either. Lowering needs no device and no comgr, so the whole file
runs on a CPU box -- deliberately, because a family whose only tests need a GPU
contributes nothing to a CPU test lane.

The numeric behaviour of the emitted kernel is covered separately by the
on-device test; this file only asserts that the rules hold and that emission
does not fall over.
"""

from __future__ import annotations

import dataclasses as dc
import unittest
from itertools import product

import pytest
from dispatch.gdn.rules import is_dispatchable_spec
from kernels.gfx950.gdn_decode import (
    GdnDecodeSpec,
    build_gdn_decode,
    gdn_decode_grid,
    gdn_decode_signature,
    is_valid_spec,
    register_budget,
    register_demand,
    register_error,
)
from rocke.core.arch import ArchTarget
from rocke.tests.comgr import loaded_compiler_build
from rocke.tests.compiler_tools import require_hsaco_tools
from rocke.tests.pending_lanes import (
    measured_budget_kernels,
    measured_scratch_allowance,
)

from ._gdn_decode_compile import compile_each, compiled_scratch_bytes
from ._gdn_row_loads import row_loads_auto, row_loads_forced, row_loads_variants

ARCH = "gfx950"
# Admitted register-rule controls that a compiler build spills anyway carry a
# measured, build-keyed allowance under this path in
# rocke.tests.pending_lanes.MEASURED_BUDGETS; on every other build they must
# compile with no scratch.
_MEASURED_BUDGETS_PATH = "library/tests/test_gdn_decode_spec.py"


def _lower(spec: GdnDecodeSpec, arch: str = ARCH, flavor: str = "llvm20") -> str:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    return _lower_kernel_to_llvm_python(
        build_gdn_decode(spec, arch=arch), arch=arch, llvm_flavor=flavor
    )


def _compiled_scratch_bytes(spec: GdnDecodeSpec) -> int:
    """Compile ``spec`` through comgr and return the scratch bytes it spills to.

    Checking the lowered text for ``define amdgpu_kernel`` proves only that the
    lowerer printed something. comgr runs the real pipeline (IR -> bitcode ->
    code object), so invalid IR, an intrinsic the target lacks or a resource
    overflow fails here. It needs no GPU. A compile error is a defect and
    propagates; only a missing toolchain skips (``_gdn_decode_compile``).
    """
    return compiled_scratch_bytes(build_gdn_decode(spec, arch=ARCH), ARCH)


class TestSpecAdmission(unittest.TestCase):
    def test_default_spec_is_valid(self):
        ok, why = is_valid_spec(GdnDecodeSpec(), arch=ARCH)
        self.assertTrue(ok, why)

    def test_simple_reference_path_is_valid(self):
        ok, why = is_valid_spec(GdnDecodeSpec(simple=True), arch=ARCH)
        self.assertTrue(ok, why)

    def test_value_heads_must_be_a_multiple_of_key_heads(self):
        ok, why = is_valid_spec(dc.replace(GdnDecodeSpec(), num_v_heads=33), arch=ARCH)
        self.assertFalse(ok)
        self.assertIn("divisible", why)

    def test_head_dims_must_suit_the_vector_width(self):
        # 16-byte vector loads mean head dims must be multiples of 8; a dim that
        # is not would silently drop the tail of every row.
        ok, why = is_valid_spec(dc.replace(GdnDecodeSpec(), head_k_dim=127), arch=ARCH)
        self.assertFalse(ok)
        self.assertIn("multiples", why)

    def test_block_size_over_the_hardware_limit_is_rejected(self):
        ok, why = is_valid_spec(dc.replace(GdnDecodeSpec(), num_warps=64), arch=ARCH)
        self.assertFalse(ok)
        self.assertIn("max_threads_per_block", why)

    def test_wave_must_divide_by_k_lanes(self):
        ok, why = is_valid_spec(
            dc.replace(GdnDecodeSpec(), warp_threads_k=24), arch=ARCH
        )
        self.assertFalse(ok)

    def test_v_split_must_divide_the_head(self):
        ok, why = is_valid_spec(
            dc.replace(GdnDecodeSpec(), blocks_per_v_dim=7), arch=ARCH
        )
        self.assertFalse(ok)

    def test_unknown_arch_is_rejected_not_crashed(self):
        ok, why = is_valid_spec(GdnDecodeSpec(), arch="gfx000")
        self.assertFalse(ok)
        self.assertTrue(why)

    def test_a_wave32_target_is_rejected_for_a_wave64_spec(self):
        # gfx1151 is RDNA and runs wave32, while the lane layout and the xor
        # butterfly both take the wave width as given. Before this check the
        # validator answered (True, "") here -- it verified wave_size against
        # warp_threads_k but never against the target, so the one arch family
        # the kernel cannot serve looked buildable.
        ok, why = is_valid_spec(GdnDecodeSpec(), arch="gfx1151")
        self.assertFalse(ok)
        self.assertIn("wave size", why)

    def test_unsupported_dtype_is_rejected(self):
        ok, why = is_valid_spec(dc.replace(GdnDecodeSpec(), dtype="f32"), arch=ARCH)
        self.assertFalse(ok)

    def test_f32_is_a_state_dtype_only(self):
        # f32 widens the recurrent state alone; q/k/v and the output stay
        # 16-bit, so f32 is legal as state_dtype and rejected as dtype above.
        for simple in (False, True):
            spec = dc.replace(GdnDecodeSpec(), state_dtype="f32", simple=simple)
            ok, why = is_valid_spec(spec, arch=ARCH)
            self.assertTrue(ok, why)
        ok, _ = is_valid_spec(dc.replace(GdnDecodeSpec(), state_dtype="fp8"), arch=ARCH)
        self.assertFalse(ok)

    def test_nonpositive_geometry_is_rejected_cleanly(self):
        # A zero geometry field must come back as a reason, never a
        # ZeroDivisionError from a downstream ``%`` divisibility check -- the
        # validator's contract is "if I say yes, it builds; if no, here's why".
        for field in (
            "num_k_heads",
            "num_v_heads",
            "head_k_dim",
            "head_v_dim",
            "num_warps",
            "warp_threads_k",
            "blocks_per_v_dim",
        ):
            ok, why = is_valid_spec(
                dc.replace(GdnDecodeSpec(), **{field: 0}), arch=ARCH
            )
            self.assertFalse(ok, field)
            self.assertIn("positive", why)


class TestBuilderRejectsInvalidSpecs(unittest.TestCase):
    def test_build_refuses_an_invalid_spec(self):
        with self.assertRaises(ValueError):
            build_gdn_decode(dc.replace(GdnDecodeSpec(), num_v_heads=33), arch=ARCH)

    def test_build_validates_against_the_requested_arch(self):
        # The arch must reach the validator, or a build for one target would be
        # checked against another's limits.
        with self.assertRaises(ValueError) as ctx:
            build_gdn_decode(GdnDecodeSpec(), arch="gfx000")
        self.assertIn("gfx000", str(ctx.exception))


def _one_wave(**overrides) -> GdnDecodeSpec:
    """A single-wave BPV=1 spec at DK = DV = 256: one wave owns the whole
    256 x 256 state, 1024 values per lane."""
    return dc.replace(
        GdnDecodeSpec(),
        head_k_dim=256,
        head_v_dim=256,
        num_warps=1,
        blocks_per_v_dim=1,
        **overrides,
    )


class TestRegisterAdmission(unittest.TestCase):
    """Dispatch declines a warp-tiled spec whose live arrays cannot fit its
    wave's registers (``register_demand`` over ``register_budget``). It is
    compile-time policy, not a kernel limit: ``is_valid_spec`` admits such a
    spec and ``build_gdn_decode`` builds it."""

    def test_demand_counts_q_k_and_the_state_a_lane_holds(self):
        # K = head_k_dim / warp_threads_k columns per lane; rows_per_lane rows.
        cases = {
            # q, k: 2 x 256; 4 rows x 256 bf16 values, two per register.
            "dk256_wtk1_bf16": (_one_wave(warp_threads_k=1), 512 + 512),
            # KDA adds a decay per column; an f32 state takes a register a value.
            "dk256_wtk1_kda_f32": (
                _one_wave(warp_threads_k=1, gate_kind="kda", state_dtype="f32"),
                768 + 1024,
            ),
            # q, k: 2 x 16; 64 rows x 16 bf16 values.
            "dk256_wtk16_bf16": (_one_wave(warp_threads_k=16), 32 + 512),
            # stream_rows with the late order (single-wave fuse_conv) holds one
            # f32 row of 16 values instead.
            "dk256_wtk16_streamed": (
                _one_wave(
                    warp_threads_k=16,
                    stream_rows=True,
                    fuse_conv=True,
                    num_k_heads=16,
                    num_v_heads=16,
                ),
                32 + 16,
            ),
            # the default (2,16,8) tile: q, k 2 x 8; 2 rows x 8 bf16 values.
            "default": (GdnDecodeSpec(), 16 + 8),
        }
        for name, (spec, demand) in cases.items():
            with self.subTest(name):
                self.assertEqual(register_demand(spec), demand)

    def test_budget_is_the_wave_register_file_divided_by_the_floor(self):
        vgprs = ArchTarget.from_gfx(ARCH).limits.vgprs
        for floor in range(9):
            with self.subTest(waves_per_eu=floor):
                spec = dc.replace(GdnDecodeSpec(), waves_per_eu=floor)
                self.assertEqual(register_budget(spec, ARCH), vgprs // max(floor, 1))

    def test_a_spec_over_its_budget_is_declined_with_its_numbers(self):
        spec = _one_wave(warp_threads_k=1)
        ok, why = is_dispatchable_spec(spec, arch=ARCH)
        self.assertFalse(ok)
        self.assertTrue(
            why.startswith(
                "register demand 1024 per lane exceeds the 512 registers a wave "
                "has on gfx950, so the kernel would spill"
            ),
            why,
        )
        self.assertEqual(why, register_error(spec, ARCH))
        # Under a floor the message names it: 64 rows x 16 bf16 values and q, k
        # need 544 registers, a floor of 4 leaves 128.
        ok, why = is_dispatchable_spec(_one_wave(warp_threads_k=16, waves_per_eu=4))
        self.assertFalse(ok)
        self.assertIn(
            "exceeds the 128 registers a wave has on gfx950 at waves_per_eu=4", why
        )

    def test_a_spec_at_its_budget_is_admitted(self):
        # KDA, f32 state, WTK 1 at DK = DV = 128, streaming the rows: q, k and
        # the decays 3 x 128 and one f32 row of 128 values, 512 registers.
        spec = dc.replace(
            GdnDecodeSpec(),
            num_k_heads=16,
            num_v_heads=16,
            gate_kind="kda",
            state_dtype="f32",
            num_warps=1,
            warp_threads_k=1,
            blocks_per_v_dim=1,
            fuse_conv=True,
            stream_rows=True,
        )
        self.assertEqual(register_demand(spec), register_budget(spec, ARCH))
        self.assertTrue(
            is_dispatchable_spec(spec, arch=ARCH)[0], is_dispatchable_spec(spec)[1]
        )

    def test_the_reference_path_is_not_modelled(self):
        self.assertTrue(is_dispatchable_spec(_one_wave(simple=True), arch=ARCH)[0])

    def test_the_kernel_builds_a_spec_dispatch_declines_for_its_registers(self):
        # The register rule is policy: the kernel validator admits the spec,
        # the builder builds it, and dispatch alone declines it.
        declined = _one_wave(warp_threads_k=1)
        self.assertEqual(is_valid_spec(declined, arch=ARCH), (True, ""))
        self.assertIn(declined.kernel_name(), build_gdn_decode(declined, ARCH).name)
        self.assertFalse(is_dispatchable_spec(declined, arch=ARCH)[0])
        # A spec the kernel refuses is refused for that reason first.
        bad = dc.replace(declined, head_k_dim=100)
        self.assertEqual(is_dispatchable_spec(bad, arch=ARCH), is_valid_spec(bad, ARCH))
        self.assertFalse(is_valid_spec(bad, ARCH)[0])

    def test_at_dk256_one_wave_admits_only_auto_streaming_its_rows(self):
        """Every single-wave fuse_conv row_loads spec at DK = DV = 256 (WTK 1,
        8, 16, 32 x norm off / on x four variants x two gates x two state
        dtypes): the forced order is refused in every case, and auto is
        admitted only with stream_rows (the ``heavy`` variant, late order) and
        at least 8 K lanes."""
        admitted = 0
        for gate, state_dtype, wtk, norm in product(
            ("gdn", "kda"), ("bf16", "f32"), (1, 8, 16, 32), (False, True)
        ):
            for variant in row_loads_variants(state_dtype):
                with self.subTest(
                    gate=gate, state=state_dtype, wtk=wtk, norm=norm, variant=variant
                ):
                    auto = row_loads_auto(
                        gate, state_dtype, 256, "bf16", wtk, norm, variant
                    )
                    for spec in (auto, row_loads_forced(auto)):
                        ok, why = is_dispatchable_spec(spec, arch=ARCH)
                        fits = spec is auto and variant == "heavy" and wtk >= 8
                        self.assertIs(ok, fits, why)
                        if not ok:
                            self.assertTrue(why.startswith("register demand"), why)
                        admitted += ok
        self.assertEqual(admitted, 2 * 2 * 3 * 2)

    def test_every_auto_configuration_fits(self):
        """At the default heads, auto runs each case's own tile with its knobs
        (dispatch.gdn.axes.AUTO_DEFAULTS): none falls back for registers."""
        from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode
        from dispatch.gdn.gfx950 import auto_tile

        modes = ((False, False), (True, True), (True, False), (False, True))
        for gate_kind, (conv, norm), state_dtype in product(
            ("gdn", "kda"), modes, ("bf16", "f16", "f32")
        ):
            req = GdnDecodeRequest(
                batch=16,
                arch=ARCH,
                gate_kind=gate_kind,
                num_k_heads=16,
                num_v_heads=16,
                state_dtype=state_dtype,
                fuse_conv=conv,
                fuse_out_norm=norm,
            )
            with self.subTest(req=req):
                kernel = dispatch_gdn_decode(req).spec.kernel_spec
                tile = (
                    kernel.num_warps,
                    kernel.warp_threads_k,
                    kernel.blocks_per_v_dim,
                )
                self.assertEqual(tile, auto_tile(req))
                self.assertLessEqual(
                    register_demand(kernel), register_budget(kernel, ARCH)
                )


class TestKernelNameIdentity(unittest.TestCase):
    """The name is the compile/launcher cache key, so it must be injective."""

    def test_every_codegen_field_reaches_the_name(self):
        base = GdnDecodeSpec()
        variants = {
            "base": base,
            "state_dtype": dc.replace(base, state_dtype="f16"),
            "state_dtype_f32": dc.replace(base, state_dtype="f32"),
            "fuse_conv": dc.replace(
                base, num_k_heads=32, blocks_per_v_dim=1, fuse_conv=True
            ),
            "fuse_out_norm": dc.replace(base, blocks_per_v_dim=1, fuse_out_norm=True),
            "fuse_both": dc.replace(
                base,
                num_k_heads=32,
                blocks_per_v_dim=1,
                fuse_conv=True,
                fuse_out_norm=True,
            ),
            "bpv1": dc.replace(base, blocks_per_v_dim=1),
            "kh32_bpv1": dc.replace(base, num_k_heads=32, blocks_per_v_dim=1),
            "dtype": dc.replace(base, dtype="f16"),
            "wave_size": dc.replace(base, wave_size=32),
            "num_warps": dc.replace(base, num_warps=4),
            "warp_threads_k": dc.replace(base, warp_threads_k=8),
            "blocks_per_v_dim": dc.replace(base, blocks_per_v_dim=4),
            "use_qk_l2norm": dc.replace(base, use_qk_l2norm=False),
            "simple": dc.replace(base, simple=True),
            "num_k_heads": dc.replace(base, num_k_heads=8),
            "head_k_dim": dc.replace(base, head_k_dim=64),
            "gate_kind": dc.replace(base, gate_kind="kda"),
            "lower_bound": dc.replace(base, gate_kind="kda", lower_bound=-3.0),
            "fuse_gate": dc.replace(base, gate_kind="kda", fuse_gate=False),
        }
        names = {}
        for label, spec in variants.items():
            name = spec.kernel_name()
            self.assertNotIn(
                name,
                names,
                f"{label!r} collides with {names.get(name)!r} on {name!r}; "
                "two different kernels would share one cache entry",
            )
            names[name] = label

    def test_default_spec_name_is_stable(self):
        # Pinned so a rename is a deliberate, visible change rather than a
        # silent cache miss for every existing caller.
        self.assertEqual(
            GdnDecodeSpec().kernel_name(),
            "rocke_gdn_decode_bf16_kh16_vh32_dk128_dv128_w2k16b8_l2",
        )


class TestGateKind(unittest.TestCase):
    """The KDA gate kind must be purely additive to the GDN one.

    GDN applies one scalar decay per head; KDA applies a per-channel DK-vector
    decay. GDN is the special case of KDA where every channel shares a value,
    so one emitter serves both -- but only if selecting the general case cannot
    disturb the special one. These tests pin that boundary.
    """

    def test_defaults_select_the_gdn_gate(self):
        spec = GdnDecodeSpec()
        self.assertEqual(spec.gate_kind, "gdn")
        self.assertEqual(spec.lower_bound, -5.0)
        self.assertTrue(spec.fuse_gate)

    def test_defaults_contribute_nothing_to_the_name(self):
        # test_default_spec_name_is_stable pins the exact string; this states
        # the reason that string must not move, so a failure reads as intent
        # rather than as an unexplained constant mismatch.
        name = GdnDecodeSpec().kernel_name()
        for token in ("kda", "lb", "nofg"):
            self.assertNotIn(token, name)

    def test_lower_bound_cannot_move_a_gdn_name(self):
        # lower_bound has no effect on the GDN path, so it must not reach the
        # cache key there -- otherwise two byte-identical kernels get two names.
        base = GdnDecodeSpec()
        self.assertEqual(
            dc.replace(base, lower_bound=-3.0).kernel_name(), base.kernel_name()
        )

    def test_lower_bound_reaches_only_a_fused_kda_name(self):
        fused = dc.replace(GdnDecodeSpec(), gate_kind="kda")
        self.assertNotIn("lb", fused.kernel_name())
        self.assertIn("lb-3", dc.replace(fused, lower_bound=-3.0).kernel_name())

        raw = dc.replace(fused, fuse_gate=False)
        self.assertEqual(
            dc.replace(raw, lower_bound=-3.0).kernel_name(),
            dc.replace(raw, lower_bound=0.0).kernel_name(),
        )

    def test_rejects_unknown_gate_kind(self):
        ok, msg = is_valid_spec(dc.replace(GdnDecodeSpec(), gate_kind="mamba"), ARCH)
        self.assertFalse(ok)
        self.assertIn("gate_kind", msg)

    def test_rejects_precomputed_gate_for_gdn(self):
        spec = dc.replace(GdnDecodeSpec(), gate_kind="gdn", fuse_gate=False)
        ok, msg = is_valid_spec(spec, ARCH)
        self.assertFalse(ok)
        self.assertIn("requires fuse_gate=True", msg)

    def test_fused_kda_requires_finite_negative_lower_bound(self):
        for bound in (0.0, 1.0, float("nan"), float("inf"), float("-inf")):
            spec = dc.replace(
                GdnDecodeSpec(),
                gate_kind="kda",
                fuse_gate=True,
                lower_bound=bound,
            )
            ok, msg = is_valid_spec(spec, ARCH)
            self.assertFalse(ok, f"lower_bound={bound} must be rejected")
            self.assertIn("finite negative", msg)

    def test_raw_kda_ignores_lower_bound(self):
        for bound in (0.0, 1.0, float("nan"), float("inf")):
            spec = dc.replace(
                GdnDecodeSpec(),
                gate_kind="kda",
                fuse_gate=False,
                lower_bound=bound,
            )
            ok, why = is_valid_spec(spec, ARCH)
            self.assertTrue(ok, why)

    def test_gdn_ignores_lower_bound(self):
        ok, why = is_valid_spec(
            dc.replace(GdnDecodeSpec(), lower_bound=float("nan")), ARCH
        )
        self.assertTrue(ok, why)


class TestLaunchShape(unittest.TestCase):
    def test_grid_scales_with_batch_heads_and_v_split(self):
        spec = GdnDecodeSpec()
        for batch in (1, 7, 64):
            expected = batch * spec.num_v_heads * spec.blocks_per_v_dim
            self.assertEqual(gdn_decode_grid(batch, spec)[0], expected)

    def test_simple_path_does_not_split_the_v_dimension(self):
        spec = GdnDecodeSpec(simple=True)
        self.assertEqual(gdn_decode_grid(4, spec)[0], 4 * spec.num_v_heads)

    def test_signature_matches_the_kernel_arguments(self):
        sig = gdn_decode_signature(GdnDecodeSpec())
        names = [a["name"] for a in sig]
        self.assertEqual(
            names,
            [
                "query",
                "key",
                "value",
                "a",
                "b",
                "dt_bias",
                "A_log",
                "read_indices",
                "write_indices",
                "state",
                "out",
                "batch_size",
            ],
        )
        self.assertEqual(names[-1], "batch_size")
        self.assertEqual(sig[-1]["type"], "i32")


class TestEmission(unittest.TestCase):
    """Every admitted spec must lower AND compile to a code object without
    spilling to scratch, except the exemptions named in each test. No GPU
    needed."""

    def test_default_spec_compiles(self):
        spec = GdnDecodeSpec()
        self.assertIn(spec.kernel_name(), _lower(spec))
        self.assertEqual(_compiled_scratch_bytes(spec), 0)

    def test_both_builder_paths_compile(self):
        self.assertEqual(_compiled_scratch_bytes(GdnDecodeSpec()), 0)
        # The simple path is the one-thread-per-state-row reference. Dispatch
        # never selects it, and it holds a whole state row in registers, so
        # whether it spills depends on the compiler version (0 B with ROCm 7.1,
        # 1188 B with ROCm 7.13 on gfx950). Require only that it compiles.
        _compiled_scratch_bytes(GdnDecodeSpec(simple=True))

    @pytest.mark.rocke_shard_cost(13)
    def test_registered_tiles_compile(self):
        from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode_bases
        from dispatch.gdn.gfx950 import spec_id_for

        # Every case analyzes a code object: without the tools, skip as a whole.
        require_hsaco_tools()
        # Register-bound tiles: warp_threads_k=1 gives each lane the whole K
        # reduction, so these sit at the 512-VGPR limit and whether (and how
        # much) they spill depends on the compiler. Measured on gfx950, bf16
        # state:
        #                     ROCm 7.1   ROCm 7.13
        #   nw1_wtk1_bpv1      448 B      364-372 B
        #   nw1_wtk1_bpv2        0 B      372-388 B
        #   nw2_wtk1_bpv1        0 B      376-404 B
        #   kda_nw1_wtk1_bpv1  980 B      496 B
        #   kda_nw1_wtk1_bpv2    0 B      388 B
        #   kda_nw2_wtk1_bpv1    0 B      364 B
        # (the KDA gate holds a decay per K channel, hence more registers).
        # ``auto`` never selects them on a legal case tile; they stay
        # registered for both gate kinds because they can be pinned and
        # (1,1,1) is the fallback when a case's tile is illegal. They may
        # spill up to their gate kind's budget, which absorbs compiler drift
        # but still catches a register-pressure blowup. Every other registered
        # tile of either gate kind must not spill.
        spill_budget_bytes = {"gdn": 512, "kda": 1024}
        register_bound = ((1, 1, 1), (1, 1, 2), (2, 1, 1))
        for gate_kind in ("gdn", "kda"):
            may_spill = {spec_id_for(tile, gate_kind) for tile in register_bound}
            # Each registered tile's base configuration (the knob-free kernel).
            results = dispatch_gdn_decode_bases(
                GdnDecodeRequest(batch=16, arch="gfx950", gate_kind=gate_kind)
            )
            registered = {result.candidate.spec_id for result in results}
            self.assertLessEqual(may_spill, registered, "stale may_spill entry")
            outcomes = compile_each(
                [build_gdn_decode(r.spec.kernel_spec, arch=ARCH) for r in results],
                ARCH,
            )
            for result, outcome in zip(results, outcomes):
                with self.subTest(spec_id=result.candidate.spec_id):
                    scratch = outcome.scratch_bytes()
                    if result.candidate.spec_id in may_spill:
                        self.assertLessEqual(scratch, spill_budget_bytes[gate_kind])
                    else:
                        self.assertEqual(scratch, 0)

    @pytest.mark.rocke_shard_cost(8)
    def test_the_register_estimate_agrees_with_the_code_object(self):
        """The register rule against what the compiler does. Each spec the
        estimate refuses fills the wave's registers (``.vgpr_count``, VGPRs
        and AGPRs together, at the budget) and still spills to scratch: the
        dk256 row_loads pairs, the conv_once pairs under a waves_per_eu floor
        of 4 at DK = DV = 128, and the head_k_dim 192 tile (1, 1, 1) that was
        the auto fallback before the rule, fused with an f32 state (its bf16
        unfused twin compiles for over half a minute with LLVM 24, the cost the
        rule exists to avoid). Each admitted control compiles within the
        register budget, at no fewer registers than the estimate counts, and
        with no scratch beyond its measured scratch allowance (zero unless
        rocke.tests.pending_lanes records one for the loaded compiler build,
        whose live values the estimate undercounts; every such name must be
        one this test builds): the default tile, a dk256 single wave streaming
        its rows, a single wave over two V blocks at DK = DV = 128, and the
        head_k_dim 192 f32 fallback tile (1, 2, 2).

        ``.vgpr_count`` at the budget pins what the compiler does with a spec it
        cannot fit (ROCm 7.1 and CI's LLVM 24 both fill the wave). The test
        compiles 13 kernels in worker processes: about 6 s on four cores with
        LLVM 24."""
        require_hsaco_tools()
        heads = dict(num_k_heads=16, num_v_heads=16)
        hkd192 = dc.replace(GdnDecodeSpec(), head_k_dim=192)
        refused = [
            row_loads_auto("gdn", "bf16", 256, "bf16", 8, False, "plain"),
            row_loads_auto("kda", "bf16", 256, "bf16", 16, False, "conv_once"),
            row_loads_auto("gdn", "bf16", 128, "bf16", 8, False, "conv_once_wpe4"),
            row_loads_auto("kda", "f32", 128, "bf16", 4, False, "conv_once_wpe4"),
            dc.replace(
                hkd192,
                **heads,
                num_warps=1,
                warp_threads_k=1,
                blocks_per_v_dim=1,
                state_dtype="f32",
                fuse_conv=True,
                fuse_out_norm=True,
            ),
        ]
        refused += [row_loads_forced(spec) for spec in refused[:4]]
        admitted = [
            GdnDecodeSpec(),
            row_loads_auto("gdn", "bf16", 256, "bf16", 8, False, "heavy"),
            dc.replace(
                GdnDecodeSpec(), num_warps=1, warp_threads_k=1, blocks_per_v_dim=2
            ),
            dc.replace(
                hkd192,
                state_dtype="f32",
                num_warps=1,
                warp_threads_k=2,
                blocks_per_v_dim=2,
            ),
        ]
        for spec in refused:
            self.assertIsNotNone(register_error(spec), spec.kernel_name())
        for spec in admitted:
            self.assertTrue(
                is_dispatchable_spec(spec)[0], is_dispatchable_spec(spec)[1]
            )
        outcomes = compile_each(
            [build_gdn_decode(spec) for spec in refused + admitted], ARCH
        )
        for spec, outcome in zip(refused + admitted, outcomes):
            with self.subTest(spec=spec.kernel_name()):
                resources = outcome.resources()
                budget = register_budget(spec)
                if spec in refused:
                    self.assertEqual(resources.vgpr_count, budget)
                    self.assertGreater(resources.scratch_bytes, 0)
                else:
                    allowance = measured_scratch_allowance(
                        _MEASURED_BUDGETS_PATH,
                        spec.kernel_name(),
                        loaded_compiler_build(),
                    )
                    self.assertLessEqual(
                        resources.scratch_bytes,
                        allowance,
                        f"{spec.kernel_name()} spills {resources.scratch_bytes} B, "
                        f"over its {allowance} B allowance",
                    )
                    self.assertLessEqual(resources.vgpr_count, budget)
                    self.assertGreaterEqual(resources.vgpr_count, register_demand(spec))
        self.assertLessEqual(
            measured_budget_kernels(_MEASURED_BUDGETS_PATH),
            {spec.kernel_name() for spec in admitted},
        )

    def test_every_auto_configuration_compiles_without_spilling(self):
        from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode

        # Every case analyzes a code object: without the tools, skip as a whole.
        require_hsaco_tools()
        # Every case's tile and knob stack, on each state width (f32 doubles
        # the state registers each lane loads), in every fused mode: the
        # one-flag modes run the row less the knobs they cannot read, and
        # norm only is the one fused mode open to GQA heads.
        modes = (
            (False, False, 16),
            (True, True, 16),
            (True, False, 16),
            (False, True, 16),
            (False, True, 32),
        )
        dispatched = []  # (state dtype, the configuration auto runs)
        for gate_kind in ("gdn", "kda"):
            for (conv, norm, heads_v), state_dtype in product(
                modes, ("bf16", "f16", "f32")
            ):
                req = GdnDecodeRequest(
                    batch=16,
                    arch="gfx950",
                    gate_kind=gate_kind,
                    num_k_heads=16,
                    num_v_heads=heads_v,
                    state_dtype=state_dtype,
                    fuse_conv=conv,
                    fuse_out_norm=norm,
                )
                dispatched.append((state_dtype, dispatch_gdn_decode(req).spec))
        outcomes = compile_each(
            [build_gdn_decode(spec.kernel_spec, arch=ARCH) for _, spec in dispatched],
            ARCH,
        )
        for (state_dtype, spec), outcome in zip(dispatched, outcomes):
            with self.subTest(tuning_id=spec.tuning_id, state=state_dtype):
                self.assertEqual(outcome.scratch_bytes(), 0)

    def test_auto_does_not_spill_off_the_measured_head_dims(self):
        # The sweep ran at DK = DV = 128. The fused f32 GDN row's
        # waves_per_eu caps the registers; with a wider key dim the state no
        # longer fits and the kernel spills, so auto must not run it there.
        from dispatch.gdn import GdnDecodeRequest, dispatch_gdn_decode

        # Every case analyzes a code object: without the tools, skip as a whole.
        require_hsaco_tools()
        for dk, dv in ((256, 128), (256, 256), (128, 256)):
            req = GdnDecodeRequest(
                batch=16,
                arch="gfx950",
                num_k_heads=16,
                num_v_heads=16,
                head_k_dim=dk,
                head_v_dim=dv,
                state_dtype="f32",
                fuse_conv=True,
                fuse_out_norm=True,
            )
            spec = dispatch_gdn_decode(req).spec
            with self.subTest(dk=dk, dv=dv, tuning_id=spec.tuning_id):
                self.assertEqual(_compiled_scratch_bytes(spec.kernel_spec), 0)

    def test_default_gdn_tile_compiles_with_an_f32_state(self):
        spec = dc.replace(GdnDecodeSpec(), state_dtype="f32")
        self.assertEqual(_compiled_scratch_bytes(spec), 0)
        # The simple reference path holds a whole f32 state row per thread, so
        # it is register-heavy by construction (never dispatched; its f32
        # numerics are covered on device). Measured on gfx950: 44 B (ROCm 7.1),
        # 1236 B (ROCm 7.13). The budget absorbs compiler drift but still
        # catches a register-pressure blowup.
        SPILL_BUDGET_BYTES = 2048
        simple = dc.replace(spec, simple=True)
        self.assertLessEqual(_compiled_scratch_bytes(simple), SPILL_BUDGET_BYTES)

    def test_distinct_tiles_emit_distinct_code(self):
        # If two tiles produced identical IR the tuning table would be choosing
        # between kernels that are actually the same.
        a = _lower(
            dc.replace(
                GdnDecodeSpec(), num_warps=1, warp_threads_k=8, blocks_per_v_dim=1
            )
        )
        b = _lower(
            dc.replace(
                GdnDecodeSpec(), num_warps=8, warp_threads_k=16, blocks_per_v_dim=1
            )
        )
        self.assertNotEqual(a, b)

    def test_emission_is_deterministic(self):
        self.assertEqual(_lower(GdnDecodeSpec()), _lower(GdnDecodeSpec()))


if __name__ == "__main__":
    unittest.main()
