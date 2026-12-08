# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU tests for the optional fused conv1d / gated-RMSNorm GDN/KDA decode modes.

Covers the spec contract (fields, kernel-name tags, admission rules) and the
conditional kernel ABI. On-device numerics live in
``test_gdn_decode_fused_gfx950_numeric.py``.
"""

from __future__ import annotations

import dataclasses as dc
import itertools
import unittest

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.tests.bool_flags import bool_flag_reason
from rocke.tests.comgr import loaded_compiler_build
from rocke.tests.pending_lanes import (
    measured_budget_kernels,
    measured_scratch_allowance,
)

from dispatch.gdn.rules import is_dispatchable_spec
from kernels.gfx950.gdn_decode import (
    GdnDecodeSpec,
    build_gdn_decode,
    gdn_decode_pointer_alignment,
    gdn_decode_signature,
    is_valid_spec,
)

from ._gdn_decode_compile import compile_each

ARCH = "gfx950"


def _fused(**kw) -> GdnDecodeSpec:
    """A BPV=1, Hk == Hv KDA spec; flags off unless ``kw`` turns them on."""
    base = dict(
        num_k_heads=16,
        num_v_heads=16,
        gate_kind="kda",
        num_warps=4,
        warp_threads_k=16,
        blocks_per_v_dim=1,
    )
    base.update(kw)
    return GdnDecodeSpec(**base)


class TestFusedSpec(unittest.TestCase):
    def test_default_name_unchanged(self):
        self.assertEqual(
            GdnDecodeSpec().kernel_name(),
            "rocke_gdn_decode_bf16_kh16_vh32_dk128_dv128_w2k16b8_l2",
        )

    def test_name_tags_only_when_on(self):
        s = _fused()
        self.assertFalse(s.kernel_name().endswith(("_cv", "_rn")))
        self.assertTrue(dc.replace(s, fuse_conv=True).kernel_name().endswith("_l2_cv"))
        self.assertTrue(
            dc.replace(s, fuse_out_norm=True).kernel_name().endswith("_l2_rn")
        )
        self.assertTrue(
            dc.replace(s, fuse_conv=True, fuse_out_norm=True)
            .kernel_name()
            .endswith("_l2_cv_rn")
        )

    def test_fused_requires_bpv1(self):
        for flag in ("fuse_conv", "fuse_out_norm"):
            with self.subTest(flag=flag):
                ok, why = is_valid_spec(
                    _fused(blocks_per_v_dim=4, **{flag: True}), arch=ARCH
                )
                self.assertFalse(ok)
                self.assertIn("blocks_per_v_dim", why)
                self.assertTrue(why.startswith("NOT_YET_IMPLEMENTED:"), why)

    def test_fused_rejects_simple(self):
        ok, why = is_valid_spec(_fused(simple=True, fuse_out_norm=True), arch=ARCH)
        self.assertFalse(ok)
        self.assertIn("simple", why)
        self.assertTrue(why.startswith("NOT_YET_IMPLEMENTED:"), why)

    def test_conv_requires_equal_heads(self):
        ok, why = is_valid_spec(
            _fused(num_k_heads=8, num_v_heads=16, fuse_conv=True), arch=ARCH
        )
        self.assertFalse(ok)
        self.assertIn("num_k_heads == num_v_heads", why)
        self.assertTrue(why.startswith("NOT_YET_IMPLEMENTED:"), why)

    def test_abi_flags_must_be_real_bools(self):
        """A truthy non-bool must be rejected, not read as True: the string
        "false" would otherwise switch on the fused ABI."""
        for flag in (
            "fuse_conv",
            "fuse_out_norm",
            "use_qk_l2norm",
            "simple",
            "fuse_gate",
        ):
            for bad in ("false", 1, 0, None):
                with self.subTest(flag=flag, bad=bad):
                    ok, why = is_valid_spec(_fused(**{flag: bad}), arch=ARCH)
                    self.assertFalse(ok)
                    self.assertEqual(why, bool_flag_reason(flag, bad))

    def test_integer_fields_must_be_integers(self):
        for field, bad in (
            ("num_warps", 4.0),
            ("head_k_dim", "128"),
            ("blocks_per_v_dim", True),
            ("num_k_heads", None),
        ):
            with self.subTest(field=field, bad=bad):
                ok, why = is_valid_spec(_fused(**{field: bad}), arch=ARCH)
                self.assertFalse(ok)
                self.assertIn(f"{field} must be an integer", why)

    def test_norm_allows_gqa(self):
        ok, why = is_valid_spec(
            _fused(num_k_heads=8, num_v_heads=16, gate_kind="gdn", fuse_out_norm=True),
            arch=ARCH,
        )
        self.assertTrue(ok, why)

    def test_fused_bpv1_valid(self):
        for gate in ("gdn", "kda"):
            with self.subTest(gate=gate):
                ok, why = is_valid_spec(
                    _fused(gate_kind=gate, fuse_conv=True, fuse_out_norm=True),
                    arch=ARCH,
                )
                self.assertTrue(ok, why)


class TestFusedSignature(unittest.TestCase):
    @staticmethod
    def names(spec):
        return [p["name"] for p in gdn_decode_signature(spec)]

    def test_unfused_unchanged(self):
        self.assertEqual(
            self.names(GdnDecodeSpec()),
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

    def test_conv_and_norm(self):
        s = _fused(fuse_conv=True, fuse_out_norm=True)
        self.assertEqual(
            self.names(s),
            [
                "mixed_qkv",
                "a",
                "b",
                "dt_bias",
                "A_log",
                "read_indices",
                "write_indices",
                "state",
                "out",
                "conv_state",
                "conv_weight",
                "out_gate",
                "norm_weight",
                "batch_size",
                "qkv_stride",
                "og_stride",
                "norm_eps",
            ],
        )

    def test_norm_only(self):
        n = self.names(_fused(fuse_out_norm=True))
        self.assertEqual(n[:3], ["query", "key", "value"])
        self.assertNotIn("conv_state", n)
        self.assertEqual(n[-3:], ["batch_size", "og_stride", "norm_eps"])


_FLAGS = ((True, False), (False, True), (True, True))

# Fused (NW, WTK) tiles at DK = DV = 128, 16/16 heads, BPV = 1 that compile
# with 0 B scratch in every gate kind, state dtype and fusion mode under ROCm
# 7.1, ROCm 7.13 and ROCm 10 (builders/gfx950/gdn/CASE_STUDY.md). Norm-only
# also fits on every legal tile except _NORM_ONLY_SPILL_TILES. Every other
# fused tile spills in some mode under at least one of those compilers, and
# which modes is compiler-dependent, so the held set is per tile, not per
# mode: a few individual modes on those tiles (8 of them) also stay at 0 B but
# are only required to lower.
_NO_SPILL_TILES = ((1, 16), (2, 8), (2, 16), (4, 8), (4, 16), (8, 16))
_NORM_ONLY_SPILL_TILES = ((1, 1), (1, 2))

# Single-wave conv_once kernels whose loads-first order may spill more than their
# late order (test_one_wave_conv_once_loads_first_without_a_new_spill) carry a
# measured, compiler-keyed allowance under this path in
# rocke.tests.pending_lanes.MEASURED_BUDGETS; every other kernel, and every kernel
# on another compiler, must spill no more than its late order.
_MEASURED_BUDGETS_PATH = "library/tests/test_gdn_decode_fused.py"


class TestFusedEmission(unittest.TestCase):
    def test_params_match_signature(self):
        for gate in ("gdn", "kda"):
            for conv, norm in _FLAGS:
                for nw in (1, 4):
                    s = _fused(
                        gate_kind=gate, num_warps=nw, fuse_conv=conv, fuse_out_norm=norm
                    )
                    with self.subTest(name=s.kernel_name()):
                        k = build_gdn_decode(s, arch=ARCH)
                        self.assertEqual(
                            [p.name for p in k.params],
                            [e["name"] for e in gdn_decode_signature(s)],
                        )

    # Lowers 344 specs and compiles 116 code objects in one test: on one CPU that
    # comes close to the suite's 60 s per-test limit, so ordinary runner variance
    # timed it out. Its own limit leaves headroom without hiding a hang.
    @pytest.mark.rocke_shard_cost(30)
    @pytest.mark.timeout(180)
    def test_lowers_and_compiles_without_scratch(self):
        """Every legal fused tile lowers; the tiles every measured compiler
        keeps at 0 B stay there, including one wave with fuse_conv at
        (1,16,1), which owns all DV rows plus their taps and weights."""
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

        held = []
        for gate in ("gdn", "kda"):
            for st in ("bf16", "f32"):
                for conv, norm in _FLAGS:
                    for nw in (1, 2, 4, 8, 16):
                        for wtk in (1, 2, 4, 8, 16, 32):
                            s = _fused(
                                gate_kind=gate,
                                state_dtype=st,
                                num_warps=nw,
                                warp_threads_k=wtk,
                                fuse_conv=conv,
                                fuse_out_norm=norm,
                            )
                            if not is_dispatchable_spec(s, arch=ARCH)[0]:
                                continue
                            with self.subTest(name=s.kernel_name()):
                                kernel = build_gdn_decode(s, arch=ARCH)
                                ll = _lower_kernel_to_llvm_python(
                                    kernel, arch=ARCH, llvm_flavor="llvm20"
                                )
                                self.assertIn("define amdgpu_kernel", ll)
                                if (nw, wtk) in _NO_SPILL_TILES or (
                                    not conv and (nw, wtk) not in _NORM_ONLY_SPILL_TILES
                                ):
                                    held.append(kernel)
        # 6 tiles x 12 modes, plus norm-only on the 11 other legal tiles.
        self.assertEqual(len(held), 6 * 12 + 11 * 4)
        for outcome in compile_each(held, ARCH):
            with self.subTest(name=outcome.kernel_name):
                self.assertEqual(outcome.scratch_bytes(), 0)

    @pytest.mark.rocke_shard_cost(11)
    def test_one_wave_conv_once_loads_first_without_a_new_spill(self):
        """Where auto_late_row_inputs lets single-wave fuse_conv load its
        rows' state and norm inputs first (conv_once, WTK 4 / 8), the hoisted
        kernel spills no more than the late order it replaces
        (``row_loads="late"``). Each spec turns on every other knob the tile
        accepts (dpp_reduce, stream_rows, xcd_remap, both hints,
        interleave_cols with an f32 state), in three modes: conv only; conv +
        norm with the per-lane norm inputs; conv + norm with out_lds and
        norm_gate_once. waves_per_eu stays 0: a floor keeps the late order.
        A kernel with a measured budget for this file may spill up to that many
        bytes more on its measured compiler, and every such name must be one this
        test builds."""
        from kernels.gfx950 import gdn_decode

        built_names = set()
        pairs = []  # (name, loads-first kernel, late-order kernel)

        modes = (
            dict(fuse_out_norm=False),
            dict(fuse_out_norm=True),
            dict(fuse_out_norm=True, out_lds=True, norm_gate_once=True),
        )
        for gate in ("gdn", "kda"):
            for st, ics in (("bf16", (False,)), ("f32", (False, True))):
                for wtk in (4, 8):
                    for ic, mode in itertools.product(ics, modes):
                        s = _fused(
                            gate_kind=gate,
                            state_dtype=st,
                            num_warps=1,
                            warp_threads_k=wtk,
                            fuse_conv=True,
                            conv_once=True,
                            dpp_reduce=True,
                            stream_rows=True,
                            interleave_cols=ic,
                            xcd_remap=True,
                            state_load_hint="streaming",
                            state_store_hint="streaming",
                            **mode,
                        )
                        name = s.kernel_name()
                        built_names.add(name)
                        with self.subTest(name=name):
                            self.assertTrue(is_valid_spec(s, arch=ARCH)[0])
                            self.assertFalse(gdn_decode.late_row_inputs(s))
                            late_spec = dc.replace(s, row_loads="late")
                            self.assertTrue(gdn_decode.late_row_inputs(late_spec))
                            hoisted_kernel = build_gdn_decode(s, arch=ARCH)
                            late_kernel = build_gdn_decode(late_spec, arch=ARCH)
                            # the knob reached the emitter: the order moved
                            self.assertNotEqual(
                                _op_names(hoisted_kernel), _op_names(late_kernel)
                            )
                            pairs.append((name, hoisted_kernel, late_kernel))
        outcomes = compile_each(
            [kernel for _, hoisted, late in pairs for kernel in (hoisted, late)], ARCH
        )
        for (name, _, _), hoisted_outcome, late_outcome in zip(
            pairs, outcomes[0::2], outcomes[1::2]
        ):
            with self.subTest(name=name):
                hoisted = hoisted_outcome.scratch_bytes()
                late = late_outcome.scratch_bytes()
                extra = measured_scratch_allowance(
                    _MEASURED_BUDGETS_PATH, name, loaded_compiler_build()
                )
                self.assertLessEqual(
                    hoisted,
                    late + extra,
                    f"{name} spills {hoisted} B loads-first against "
                    f"{late} B late, over its {extra} B allowance",
                )
        self.assertLessEqual(
            measured_budget_kernels(_MEASURED_BUDGETS_PATH), built_names
        )

    def test_unfused_kernel_has_no_lds_or_barrier(self):
        from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

        ll = _lower_kernel_to_llvm_python(
            build_gdn_decode(_fused(), arch=ARCH), arch=ARCH, llvm_flavor="llvm20"
        )
        self.assertNotIn("addrspace(3)", ll)
        self.assertNotIn("s.barrier", ll)


def _op_names(kernel):
    """Op names of ``kernel`` in emission order (regions inline)."""
    return [op.name for op in _flat_ops(kernel)]


def _flat_ops(kernel):
    """Every op of ``kernel`` in emission order (regions inline)."""
    out = []

    def walk(ops):
        for op in ops:
            out.append(op)
            for region in op.regions:
                walk(region.ops)

    walk(kernel.body.ops)
    return out


_GLOBAL_MEM = {
    "memref.global_load_vN",
    "memref.global_store_vN",
    "memref.global_load_typed",
    "memref.global_store_typed",
}
_ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4, "i32": 4}


def _root_param(value) -> str:
    """The kernel param a global pointer was derived from."""
    while value.op is not None and value.op.name == "tile.global_ptr_add":
        value = value.op.operands[0]
    assert value.op is None, f"pointer {value} is not derived from a param"
    return value.name.lstrip("%")


def _specs_for_ir_checks():
    """Both emitters, both gate kinds, every state width and fusion mode, and
    the performance knobs that add or reshape global accesses."""
    for gate in ("gdn", "kda"):
        for st in ("bf16", "f32"):
            yield dc.replace(GdnDecodeSpec(), gate_kind=gate, state_dtype=st)
            yield dc.replace(
                GdnDecodeSpec(), gate_kind=gate, state_dtype=st, simple=True
            )
            yield dc.replace(
                GdnDecodeSpec(),
                gate_kind=gate,
                state_dtype=st,
                interleave_cols=True,
                state_load_hint="streaming",
                state_store_hint="streaming",
            )
            for dtype in ("bf16", "f16"):
                for conv, norm in _FLAGS:
                    for nw in (1, 4):
                        spec = _fused(
                            gate_kind=gate,
                            dtype=dtype,
                            state_dtype=st,
                            num_warps=nw,
                            fuse_conv=conv,
                            fuse_out_norm=norm,
                        )
                        yield spec
                        yield dc.replace(
                            spec,
                            interleave_cols=True,
                            conv_once=conv,
                            norm_gate_once=conv and norm,
                            out_lds=norm,
                        )


class TestPointerAlignment(unittest.TestCase):
    """Every alignment the emitted code claims is one the host guarantees.

    A vector access claims ``align N`` and a param declares ``align N``; LLVM
    believes both and nothing on the device checks them. The host checks
    each base against ``gdn_decode_pointer_alignment``; any other pointer is
    only naturally aligned (to its element). An access that claims more than
    that -- e.g. an f32 vec8 load at its 32 B payload size on a 16 B param --
    fails here.
    """

    def test_claims_are_backed(self):
        for spec in _specs_for_ir_checks():
            kernel = build_gdn_decode(spec, arch=ARCH)
            guaranteed = gdn_decode_pointer_alignment(spec)
            with self.subTest(name=spec.kernel_name()):
                for p in kernel.params:
                    if "align" in p.attrs:
                        self.assertLessEqual(
                            p.attrs["align"], guaranteed.get(p.name, 0), p.name
                        )
                for op in _flat_ops(kernel):
                    if op.name not in _GLOBAL_MEM:
                        continue
                    name = _root_param(op.operands[0])
                    natural = _ELEM_BYTES[op.attrs["elem_type"]]
                    self.assertLessEqual(
                        op.attrs["align"],
                        max(guaranteed.get(name, 0), natural),
                        f"{op.name} on {name}",
                    )


class TestFusedBarrier(unittest.TestCase):
    """The in-place conv-tap shift is ordered after every wave's tap reads.

    Several waves read the same q/k taps that wave 0 later overwrites in the
    same slot (read slot == write slot is legal). On silicon the race shows
    only with many waves (test_gdn_decode_fused_gfx950_numeric.py), so the
    order is also pinned in the IR: some workgroup barrier must sit after the
    last conv-state load and before the first conv-state store whenever the
    workgroup has more than one wave.
    """

    @staticmethod
    def _positions(spec):
        ops = _flat_ops(build_gdn_decode(spec, arch=ARCH))
        loads, stores, syncs = [], [], []
        for i, op in enumerate(ops):
            if op.name == "tile.sync":
                syncs.append(i)
            elif op.name in _GLOBAL_MEM and _root_param(op.operands[0]) == (
                "conv_state"
            ):
                (loads if "load" in op.name else stores).append(i)
        return loads, stores, syncs

    def test_barrier_between_tap_reads_and_tap_writes(self):
        for gate in ("gdn", "kda"):
            for norm in (False, True):
                for nw in (2, 4, 8):
                    spec = _fused(
                        gate_kind=gate, num_warps=nw, fuse_conv=True, fuse_out_norm=norm
                    )
                    with self.subTest(name=spec.kernel_name()):
                        loads, stores, syncs = self._positions(spec)
                        self.assertTrue(loads and stores)
                        self.assertTrue(
                            any(max(loads) < s < min(stores) for s in syncs),
                            f"no barrier between tap reads (last op {max(loads)}) "
                            f"and tap writes (first op {min(stores)}): {syncs}",
                        )

    def test_one_wave_needs_no_barrier(self):
        for norm in (False, True):
            spec = _fused(num_warps=1, fuse_conv=True, fuse_out_norm=norm)
            with self.subTest(name=spec.kernel_name()):
                self.assertEqual(self._positions(spec)[2], [])


class TestFusedReference(unittest.TestCase):
    """Host-side contract of the fused inputs and the reference (numpy)."""

    @staticmethod
    def spec(**kw):
        return _fused(num_k_heads=2, num_v_heads=2, **kw)

    def test_inputs_present(self):
        from builders.gfx950.gdn.gdn_decode import make_inputs
        from kernels.gfx950.gdn_decode import CONV_WIDTH

        s = self.spec(fuse_conv=True, fuse_out_norm=True)
        inp = make_inputs(s, 3)
        cd = 2 * 2 * 128 + 2 * 128
        self.assertEqual(s.conv_dim, cd)
        self.assertEqual(inp["mixed_qkv"].shape, (3, cd))
        self.assertEqual(inp["qkv_stride"], cd)
        # mixed_qkv replaces query/key/value; the fixture follows the contract.
        for name in ("query", "key", "value"):
            self.assertNotIn(name, inp)
        self.assertEqual(inp["conv_state"].shape, (7, cd, CONV_WIDTH - 1))
        self.assertEqual(inp["conv_weight"].shape, (cd, CONV_WIDTH))
        self.assertEqual(inp["out_gate"].shape, (3, 2 * 128))
        self.assertEqual(inp["norm_weight"].shape, (128,))
        self.assertEqual(inp["og_stride"], 2 * 128)
        self.assertEqual(inp["norm_eps"], 1e-6)

    def test_unfused_inputs_unchanged(self):
        from builders.gfx950.gdn.gdn_decode import make_inputs

        plain = make_inputs(self.spec(), 3)
        self.assertNotIn("mixed_qkv", plain)
        self.assertNotIn("out_gate", plain)
        # the norm draws come after every unfused draw: shared inputs match
        normed = make_inputs(self.spec(fuse_out_norm=True), 3)
        for name in ("query", "key", "value", "a", "b", "state"):
            np.testing.assert_array_equal(plain[name], normed[name], err_msg=name)

    def test_conv_shift(self):
        from builders.gfx950.gdn.gdn_decode import make_inputs, ref_conv_state_after

        s = self.spec(fuse_conv=True)
        inp = make_inputs(s, 3)
        after = ref_conv_state_after(s, inp)
        taps = _bf16_values(inp["conv_state"])[inp["read_indices"]]
        np.testing.assert_array_equal(after[..., 0], taps[..., 1])
        np.testing.assert_array_equal(after[..., 1], taps[..., 2])
        np.testing.assert_array_equal(after[..., 2], _bf16_values(inp["mixed_qkv"]))

    def test_conv_changes_output(self):
        from builders.gfx950.gdn.gdn_decode import make_inputs, ref_decode_step

        s = self.spec(fuse_conv=True)
        inp = make_inputs(s, 3)
        o_fused, _ = ref_decode_step(s, inp)
        # The unfused twin reads the same packed row, unconvolved.
        hk, dk, dv = s.num_k_heads, s.head_k_dim, s.head_v_dim
        row = inp["mixed_qkv"]
        plain = dict(inp)
        plain["query"] = row[:, : hk * dk].reshape(3, 1, hk, dk)
        plain["key"] = row[:, hk * dk : 2 * hk * dk].reshape(3, 1, hk, dk)
        plain["value"] = row[:, 2 * hk * dk :].reshape(3, 1, s.num_v_heads, dv)
        o_plain, _ = ref_decode_step(dc.replace(s, fuse_conv=False), plain)
        self.assertFalse(np.allclose(o_fused, o_plain))

    def test_norm_gives_unit_rms(self):
        from builders.gfx950.gdn.gdn_decode import make_inputs, ref_decode_step

        s = self.spec(fuse_out_norm=True)
        inp = make_inputs(s, 3)
        inp["out_gate"] = _bf16_full(inp["out_gate"], 30.0)  # sigmoid -> 1
        inp["norm_weight"] = np.ones_like(inp["norm_weight"])
        # The raw decode output's RMS is ~1e-4..1e-2 here, so eps must be far
        # below mean(o^2) for the normalised RMS to reach 1.
        inp["norm_eps"] = 1e-12
        o, _ = ref_decode_step(s, inp)
        rms = np.sqrt((o * o).mean(-1))
        np.testing.assert_allclose(rms, 1.0, atol=1e-3, equal_nan=False)

    def test_norm_gate_activation_follows_gate_kind(self):
        """GDN gates its norm with SiLU (Qwen3-Next), KDA with sigmoid (Kimi
        Linear). A constant gate g scales the normalised output by act(g):
        silu(0) = 0 zeroes the GDN output, and the KDA output at g = 3 is
        sigmoid(3) / sigmoid(0) times its output at g = 0."""
        from builders.gfx950.gdn.gdn_decode import make_inputs, ref_decode_step

        outs = {}
        for gate in ("gdn", "kda"):
            s = self.spec(gate_kind=gate, fuse_out_norm=True)
            inp = make_inputs(s, 3)
            for g in (0.0, 3.0):
                inp["out_gate"] = _bf16_full(inp["out_gate"], g)
                outs[gate, g] = ref_decode_step(s, inp)[0]
        self.assertEqual(np.abs(outs["gdn", 0.0]).max(), 0.0)
        self.assertGreater(np.abs(outs["gdn", 3.0]).max(), 0.0)
        ratio = outs["kda", 3.0] / outs["kda", 0.0]
        np.testing.assert_allclose(
            ratio, (1.0 / (1.0 + np.exp(-3.0))) / 0.5, equal_nan=False
        )

    def test_out_error_accepts_bf16_rounding_of_the_reference(self):
        """The fused output is O(1..7): bf16 rounding of the exact reference
        must pass, in every fused mode."""
        from builders.gfx950.gdn.gdn_decode import (
            TOL,
            make_inputs,
            out_error,
            ref_decode_step,
        )

        for gate in ("gdn", "kda"):
            for conv, norm in _FLAGS:
                s = self.spec(gate_kind=gate, fuse_conv=conv, fuse_out_norm=norm)
                with self.subTest(name=s.kernel_name()):
                    ref, _ = ref_decode_step(s, make_inputs(s, 16))
                    self.assertLess(out_error(s, storage.encode(ref, "bf16"), ref), TOL)

    def test_out_error_rejects_plausible_norm_bugs(self):
        """The scale-aware metric still catches real defects: a dropped output
        gate and a norm taken over the wrong length."""
        from builders.gfx950.gdn.gdn_decode import (
            TOL,
            make_inputs,
            out_error,
            ref_decode_step,
        )

        s = self.spec(fuse_conv=True, fuse_out_norm=True)
        inp = make_inputs(s, 16)
        ref, _ = ref_decode_step(s, inp)
        gate = _bf16_values(inp["out_gate"]).reshape(ref.shape)
        no_gate = ref * (1.0 + np.exp(-gate))  # the sigmoid gate divided out
        self.assertGreater(out_error(s, storage.encode(no_gate, "bf16"), ref), TOL)
        wrong_len = ref * (2.0**0.5)  # rsqrt(sum/(DV/2)) instead of rsqrt(sum/DV)
        self.assertGreater(out_error(s, storage.encode(wrong_len, "bf16"), ref), TOL)

    def test_validation_takes_fused_inputs_without_query(self):
        """The fused fixture carries no query/key/value (mixed_qkv replaces
        them), and the input guard must not look for them."""
        from builders.gfx950.gdn.gdn_decode import (
            input_dtypes,
            make_inputs,
            validate_inputs,
        )

        s = self.spec(fuse_conv=True, fuse_out_norm=True)
        self.assertFalse({"query", "key", "value"} & input_dtypes(s).keys())
        validate_inputs(s, make_inputs(s, 3), 3)


def _bf16_values(stored):
    return storage.decode(stored, "bf16").astype(np.float64)


def _bf16_full(like, value):
    """A bf16 array shaped like ``like`` holding ``value`` everywhere."""
    return storage.encode(np.full(like.shape, value), "bf16")


if __name__ == "__main__":
    unittest.main()
