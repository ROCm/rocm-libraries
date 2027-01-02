# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dropout of the gfx942 and gfx950 unified tiled 2D kernels, on the host.

The 16x16 bodies' PV A-operand map (rows and keys of each lane) runs through the
integer IR evaluator against the mask oracle (``rocke.numeric.philox_dropout``);
the transposed 32x32 bodies use the C-layout map the dense tests check. The spec
and problem refusals, the name, cache key, ABI, IR and the runner's launch
arguments are checked without a device, for the Philox mask and for the
explicit mask tensor (``dropout_mask``), whose per-slot loads also run through
the integer evaluator.
"""

from __future__ import annotations

import dataclasses
import unittest
from dataclasses import asdict
from types import SimpleNamespace
from unittest import mock

from kernels.common import attention_unified as au
from kernels.common._attention_dropout import (
    DROPOUT_MASK_DTYPE,
    DROPOUT_MASK_PARAMS,
    DROPOUT_PARAMS,
    DropoutState,
    load_dropout_mask_slots,
    dropout_keep_run,
    dropout_query_counter,
    dropout_round_forms,
    dropout_row_coords,
    dropout_tile_counter,
    pv_a_operand_key,
    pv_a_operand_row,
)
from kernels.gfx942 import attention_tiled_2d as t2_942
from kernels.gfx950 import attention_tiled_2d as t2_950
from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
    _fastkv_register_p_spec_error,
    make_fastkv_register_p_spec,
)
from rocke.core.ir import F32, I32, IRBuilder, PtrType
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.numeric import philox_dropout as oracle
from rocke.tests.engines import lower_with_engine
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until
from rocke.tests.host_arrays import HostArray
from rocke.tests.int_eval import evaluate_int_ops

from ._unified_dropout_gpu import body_of
from ._dropout_mask_ir import assert_dropout_ir, capture_launches, int_ops

M32 = 0xFFFFFFFF
_KERNELS = {"gfx942": t2_942, "gfx950": t2_950}
# The params the kernel appends for dropout, in ABI order.
PARAM_NAMES = [name for name, _ in DROPOUT_PARAMS] + [
    "dropout_max_seqlen_q",
    "dropout_max_seqlen_k",
]
MASK_PARAM_NAMES = [name for name, _ in DROPOUT_MASK_PARAMS]
# The Philox flag and the explicit-mask flag share the refusals, paths and runner.
_FLAGS = {"dropout": ("_do", PARAM_NAMES), "dropout_mask": ("_dmask", MASK_PARAM_NAMES)}


class RowCoordsTest(unittest.TestCase):
    """Rows of a block pack the nqk query heads of a KV head per position."""

    def test_dropout_row_coords(self):
        for nqk in (1, 2, 4):
            b = IRBuilder("row_coords")
            row, kvh, qb = (b.param(n, I32) for n in ("row", "kvh", "qb"))
            head, query = dropout_row_coords(
                b, row, nqk=nqk, kv_head_idx=kvh, qb_start_pos=qb
            )
            for r, k, q in ((0, 0, 0), (5, 3, 16), (31, 7, 100)):
                inputs = {"row": r, "kvh": k, "qb": q}
                got = evaluate_int_ops(b, inputs, [head, query])
                self.assertEqual(got, [k * nqk + r % nqk, q + r // nqk], (nqk, r))


class PvOperandCounterMapTest(unittest.TestCase):
    def test_a_operand_map_matches_oracle(self):
        # gfx942 has only the K=16 PV atom.
        for arch, pv_k_step in (("gfx950", 32), ("gfx950", 16), ("gfx942", 16)):
            with self.subTest(arch=arch, pv_k_step=pv_k_step):
                self._check(arch, pv_k_step)

    def _check(self, arch, pv_k_step):
        # Skv not a multiple of 4 or of the tile; the offset's low word wraps.
        B, Hq, Sq, Skv, p = 2, 3, 70, 203, 0.35
        seed, offset = 0x0123456789ABCDEF, (1 << 32) - 9
        T, ATOMS = 64, 2
        b = IRBuilder("drop_pv_map")
        names = ("seed_lo", "seed_hi", "off_lo", "off_hi", "thr", "z", "h", "q0")
        seed_lo, seed_hi, off_lo, off_hi, thr, z, h, q0 = (
            b.param(n, I32) for n in names
        )
        lane, tile = b.param("lane", I32), b.param("tile", I32)
        st = DropoutState(
            seed_lo, seed_hi, off_lo, off_hi, thr, None, *dropout_round_forms(arch)
        )
        lane_rg = b.div(lane, b.const_i32(16))
        lane_col = b.mod(lane, b.const_i32(16))

        def slot_key(slot):
            return pv_a_operand_key(b, lane_rg, pv_k_step, slot)

        flat, rows = [], []
        for atom in range(ATOMS):
            # One query per A row: the test's row r is query q0 + r of head h.
            row = pv_a_operand_row(b, lane_col, atom)
            rows.append(row)
            ctr = dropout_query_counter(
                b,
                st,
                batch=z,
                head=h,
                query=b.add(q0, row),
                num_heads=b.const_i32(Hq),
                seqlen_q=b.const_i32(Sq),
                seqlen_kv=b.const_i32(Skv),
            )
            tile_ctr = dropout_tile_counter(
                b, ctr, b.mul(tile, b.const_i32(T)), slot_key
            )
            for k in range(T // pv_k_step):
                for g in range(pv_k_step // 16):
                    flat += dropout_keep_run(
                        b,
                        st,
                        tile_ctr,
                        nsub=k,
                        g=g,
                        slot_key=slot_key,
                        sub_keys=pv_k_step,
                    )
        keys = [slot_key(slot) for slot in range(pv_k_step // 4)]
        mask = oracle.philox_keep_mask(B, Hq, Sq, Skv, p, seed, offset)
        checked = 0
        for zz, hh, qq in ((0, 0, 0), (1, 2, 37)):
            for ln in (0, 17, 46, 63):
                for t in range(-(-Skv // T)):
                    inputs = {
                        "seed_lo": seed & M32,
                        "seed_hi": seed >> 32,
                        "off_lo": offset & M32,
                        "off_hi": offset >> 32,
                        "thr": oracle.dropout_threshold(p) & M32,
                        "z": zz,
                        "h": hh,
                        "q0": qq,
                        "lane": ln,
                        "tile": t,
                    }
                    got = evaluate_int_ops(b, inputs, flat + rows + keys)
                    got_rows = got[len(flat) : len(flat) + ATOMS]
                    got_keys = got[len(flat) + ATOMS :]
                    i = 0
                    for atom in range(ATOMS):
                        for k in range(T // pv_k_step):
                            for slot in range(pv_k_step // 4):
                                key = t * T + k * pv_k_step + got_keys[slot]
                                flag = got[i]
                                i += 1
                                if key >= Skv:
                                    continue  # padded key: P is already 0 there
                                want = mask[zz, hh, qq + got_rows[atom], key]
                                self.assertEqual(
                                    bool(flag), bool(want), (zz, hh, ln, key)
                                )
                                checked += 1
        self.assertGreater(checked, 0)


def _problem(**kw):
    base = dict(
        total_q=361,
        num_seqs=3,
        num_query_heads=8,
        num_kv_heads=2,
        head_size=128,
        block_size=16,
        max_seqlen_q=200,
        max_seqlen_k=700,
        dtype="bf16",
        num_kv_blocks=200,
        right_bound=-1,
    )
    base.update(kw)
    return au.UnifiedAttentionProblem(**base)


_GFX942_PREFILL = dict(
    total_q=1024,
    num_seqs=1,
    num_query_heads=32,
    num_kv_heads=8,
    block_size=64,
    max_seqlen_q=1024,
    max_seqlen_k=1024,
    num_kv_blocks=16,
)
# A problem per body: transposed 32x32, 16x16 with P in registers, 16x16 from
# LDS; on gfx942 also the transposed body with the sliced-K ring and the
# conflict-free V store, and the D256 register-PV body the D256 prefill rows
# take. gfx942 tiled 2D takes causal masks only.
_BODIES = {
    "gfx950": {
        "t32": dict(total_q=600, max_seqlen_q=300, max_seqlen_k=128),
        "regpv": {},
        "plds": dict(dtype="fp16"),
    },
    "gfx942": {
        "t32": dict(_GFX942_PREFILL, right_bound=0),
        "t32ring": dict(_GFX942_PREFILL, dtype="fp16", right_bound=0),
        "regpv": dict(right_bound=0),
        "regpv_d256": dict(
            head_size=256,
            total_q=2048,
            num_seqs=1,
            num_query_heads=16,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            num_kv_blocks=128,
            right_bound=0,
        ),
        "plds": dict(dtype="fp16", right_bound=0),
    },
}


def _spec_for(arch, body, **kw):
    problem = _problem(**{**_BODIES[arch][body], **kw})
    spec = au._tiled_spec_from_problem(problem, arch)
    assert body_of(spec) == body, (arch, body, body_of(spec))
    return spec


def _arch_bodies():
    return [(arch, body) for arch in _BODIES for body in _BODIES[arch]]


class DropoutSpecTest(unittest.TestCase):
    def test_refusals(self):
        off = _spec_for("gfx950", "t32")
        for flag in _FLAGS:
            cases = [
                (
                    dict(use_transposed_qk_32x32=False),
                    rf"^{flag} is not supported with the non-transposed 32x32 body$",
                ),
                (
                    dict(use_grouped_kv2_softmax=True),
                    rf"^{flag} is not supported with use_grouped_kv2_softmax$",
                ),
                (
                    dict(kv_storage_dtype="fp8e4m3"),
                    rf"^{flag} is not supported with fp8 KV storage$",
                ),
            ]
            for kw, msg in cases:
                with self.subTest(flag=flag, **kw):
                    with self.assertRaisesRegex(ValueError, msg):
                        dataclasses.replace(off, **{flag: True}, **kw)
            # gfx942 needs no grouped-KV2 or fp8 cases: its spec refuses both with
            # the flag off too.
            with self.subTest(flag=flag, arch="gfx942"):
                with self.assertRaisesRegex(
                    ValueError,
                    rf"^{flag} is not supported with the non-transposed 32x32x8 body$",
                ):
                    dataclasses.replace(
                        _spec_for("gfx942", "t32"),
                        use_transposed_qk_32x32=False,
                        **{flag: True},
                    )

    def test_mask_only_refusals(self):
        for arch in _BODIES:
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(
                    ValueError, r"^dropout and dropout_mask are exclusive$"
                ):
                    dataclasses.replace(
                        _spec_for(arch, "t32"), dropout=True, dropout_mask=True
                    )
        # The fastKV spec shape is too narrow to build here; the refusal reads
        # only these fields.
        fastkv = SimpleNamespace(
            use_fast_paged_kv_desc=True,
            use_mfma_32x32=True,
            use_transposed_qk_32x32=True,
            dropout=False,
            dropout_mask=True,
        )
        self.assertEqual(
            _fastkv_register_p_spec_error(fastkv),
            "fastKV register-P experiment does not support dropout_mask",
        )

    def test_name_cache_key_abi_and_ir(self):
        for flag in _FLAGS:
            for arch, body in _arch_bodies():
                with self.subTest(flag=flag, arch=arch, body=body):
                    self._check(arch, body, flag)

    def _check(self, arch, body, flag):
        suffix, param_names = _FLAGS[flag]
        t2 = _KERNELS[arch]
        on = _spec_for(arch, body, emit_lse=True, **{flag: True})
        off = dataclasses.replace(on, **{flag: False})
        self.assertNotIn(suffix, off.kernel_name())
        self.assertRegex(on.kernel_name(), rf"{suffix}(_|$)")
        problem = _problem(**_BODIES[arch][body], emit_lse=True)
        on_key = au._tiled_cache_key(dataclasses.replace(problem, **{flag: True}), arch)
        self.assertNotEqual(on_key, au._tiled_cache_key(problem, arch))
        other = "dropout" if flag == "dropout_mask" else "dropout_mask"
        self.assertNotEqual(
            on_key,
            au._tiled_cache_key(dataclasses.replace(problem, **{other: True}), arch),
        )
        n = len(param_names)
        sig_on = au.tiled_2d_signature(arch, "bf16", emit_lse=True, **{flag: True})
        sig_off = au.tiled_2d_signature(arch, "bf16", emit_lse=True)
        self.assertEqual([a["name"] for a in sig_on[-n:]], param_names)
        self.assertEqual(sig_on[:-n], sig_off)
        kernel = t2.build_unified_attention_2d_tiled(on)
        self.assertEqual([p.name for p in kernel.params][-n:], param_names)
        ir_on = lower_kernel_to_llvm(kernel, arch=arch)
        ir_off = lower_kernel_to_llvm(
            t2.build_unified_attention_2d_tiled(off), arch=arch
        )
        self.assertNotIn("dropout", ir_off)
        assert_dropout_ir(self, kernel, ir_on, flag)
        if flag == "dropout":
            # The row counters read the declared extents (declaration + a use).
            for name in ("dropout_max_seqlen_q", "dropout_max_seqlen_k"):
                self.assertGreaterEqual(ir_on.count(f"%{name}"), 2, name)
            return
        # The transposed body loads 4 consecutive keys of a lane at once, the
        # 16x16 bodies one key per slot; the mask is element-aligned.
        load = "<4 x float>" if body.startswith("t32") else "float"
        self.assertRegex(ir_on, rf"load {load}, ptr addrspace\(1\) [^\n]*, align 4\n")


class DropoutWithBiasTest(unittest.TestCase):
    """Dropout with an additive bias on the gfx950 bodies that add one (a bias
    problem leaves the register-PV body for the LDS body): the bias is added to
    the scores before the softmax and dropout drops P after it."""

    _BIAS_BODIES = ("t32", "plds")

    def test_signature_params_and_ir(self):
        for flag in _FLAGS:
            for body in self._BIAS_BODIES:
                with self.subTest(flag=flag, body=body):
                    self._check(body, flag)

    def _check(self, body, flag):
        _, param_names = _FLAGS[flag]
        spec = _spec_for(
            "gfx950", body, emit_lse=True, use_additive_bias=True, **{flag: True}
        )
        n = len(param_names)
        sig = au.tiled_2d_signature(
            "gfx950", "bf16", include_additive_bias=True, emit_lse=True, **{flag: True}
        )
        biased = au.tiled_2d_signature(
            "gfx950", "bf16", include_additive_bias=True, emit_lse=True
        )
        self.assertEqual([a["name"] for a in sig[-n:]], param_names)
        self.assertEqual(sig[:-n], biased)
        kernel = _KERNELS["gfx950"].build_unified_attention_2d_tiled(spec)
        self.assertEqual([p.name for p in kernel.params], [a["name"] for a in sig])
        assert_dropout_ir(
            self, kernel, lower_kernel_to_llvm(kernel, arch="gfx950"), flag
        )

    def test_cpp_engine_emits_the_same_llvm_ir(self):
        engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
        lower = engine.gfx950_attention_tiled_2d_lower_llvm
        for flag in _FLAGS:
            for body in self._BIAS_BODIES:
                with self.subTest(flag=flag, body=body):
                    # The C++ spec has no right_bound: causal specs only.
                    spec = _spec_for(
                        "gfx950",
                        body,
                        emit_lse=True,
                        right_bound=0,
                        use_additive_bias=True,
                        **{flag: True},
                    )
                    expected = lower_with_engine(
                        _KERNELS["gfx950"].build_unified_attention_2d_tiled(spec),
                        "gfx950",
                        engine="python",
                    )
                    self.assertEqual(lower(asdict(spec), "gfx950"), expected)


class DropoutCppEngineTest(unittest.TestCase):
    """The C++ builder serves these kernels without Python and must emit the
    same mask. Developer builds only: CI does not build the rocke_engine
    binding (its C++ check is the byte-identity gate's parity configs)."""

    def test_cpp_engine_emits_the_same_llvm_ir(self):
        engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
        # The gfx942 C twin has no sliced-K ring, and its transposed body
        # differs from Python on the dispatch's flash knobs with dropout off
        # too; the parity configs cover the transposed mask instead.
        cases = [
            (arch, body)
            for arch, body in _arch_bodies()
            if not (arch == "gfx942" and body.startswith("t32"))
        ]
        for flag in _FLAGS:
            for arch, body in cases:
                with self.subTest(flag=flag, arch=arch, body=body):
                    # The C++ spec has no right_bound: causal specs only.
                    spec = _spec_for(
                        arch, body, emit_lse=True, right_bound=0, **{flag: True}
                    )
                    expected = lower_with_engine(
                        _KERNELS[arch].build_unified_attention_2d_tiled(spec),
                        arch,
                        engine="python",
                    )
                    lower = getattr(engine, f"{arch}_attention_tiled_2d_lower_llvm")
                    self.assertEqual(lower(asdict(spec), arch), expected)

    def test_cpp_spec_refusals(self):
        # gfx942's grouped KV2 and fp8 KV need no case: its spec refuses both
        # with the flag off too.
        engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
        exclusive = (
            dict(dropout=True, dropout_mask=True),
            "dropout and dropout_mask are exclusive",
        )
        cases = {
            "gfx942": [
                exclusive,
                (
                    dict(use_transposed_qk_32x32=False, dropout_mask=True),
                    "dropout_mask is not supported with the non-transposed 32x32x8 body",
                ),
            ],
            "gfx950": [
                exclusive,
                *(
                    (
                        {**kw, flag: True},
                        f"{flag} is not supported with {what}",
                    )
                    for flag in _FLAGS
                    for kw, what in (
                        (
                            dict(use_transposed_qk_32x32=False),
                            "the non-transposed 32x32 body",
                        ),
                        (dict(use_grouped_kv2_softmax=True), "use_grouped_kv2_softmax"),
                        (dict(kv_storage_dtype="fp8e4m3"), "fp8 KV storage"),
                    )
                ),
            ],
        }
        for arch, rows in cases.items():
            t32 = _spec_for(arch, "t32")
            lower = getattr(engine, f"{arch}_attention_tiled_2d_lower_llvm")
            for kw, msg in rows:
                with self.subTest(arch=arch, **kw):
                    with self.assertRaisesRegex(RuntimeError, f"build failed: {msg}$"):
                        lower({**asdict(t32), **kw}, arch)

    def test_gfx950_fastkv_register_p_refuses_dropout(self):
        engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
        problem = _problem(
            head_size=64, block_size=32, num_query_heads=64, num_kv_heads=8
        )
        spec = make_fastkv_register_p_spec(
            au._tiled_spec_from_problem(problem, "gfx950")
        )
        for flag in _FLAGS:
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(
                    RuntimeError,
                    f"build failed: fastKV register-P experiment does not support {flag}$",
                ):
                    engine.gfx950_attention_tiled_2d_fastkv_regp_lower_llvm(
                        {**asdict(spec), flag: True}, "gfx950"
                    )


class DropoutProblemTest(unittest.TestCase):
    """Paths without dropout refuse it rather than run without the mask."""

    def test_path_refusals(self):
        for flag in _FLAGS:
            on = _problem(**{flag: True})
            cases = [
                (
                    au.supports_native_unified_attention_3d_tiled(on, "gfx950"),
                    f"{flag} is not implemented on the split-KV attention path",
                ),
                (
                    au.supports_native_unified_attention(on, "gfx950"),
                    f"{flag} is not implemented on the scalar 2D attention path",
                ),
                (
                    au.supports_native_unified_attention_tiled(on, "gfx1250"),
                    f"{flag} is not implemented on gfx1250 tiled 2D attention",
                ),
                (
                    au.supports_native_unified_attention_tiled(
                        _problem(use_fp8=True, **{flag: True}), "gfx950"
                    ),
                    f"{flag} is not implemented with FP8 K/V",
                ),
            ]
            for got, msg in cases:
                with self.subTest(msg=msg):
                    self.assertEqual(got, (False, msg))
            for arch in _BODIES:
                with self.subTest(flag=flag, arch=arch):
                    # gfx942 tiled 2D takes causal masks only.
                    for right_bound in (0,) if arch == "gfx942" else (-1, 0):
                        problem = _problem(right_bound=right_bound, **{flag: True})
                        self.assertTrue(
                            au.supports_native_unified_attention_tiled(problem, arch)[0]
                        )
                    self.assertEqual(au.select_auto_path(on, arch), "2d")
                    self.assertTrue(
                        getattr(au._tiled_spec_from_problem(on, arch), flag)
                    )
        with self.assertRaisesRegex(
            ValueError, r"^dropout and dropout_mask are exclusive$"
        ):
            _problem(dropout=True, dropout_mask=True)

    def test_builders_without_dropout_refuse(self):
        # Reached without the path gate (explicit specs), these must not build
        # a kernel that silently drops the mask.
        for flag in _FLAGS:
            on = _problem(**{flag: True})
            cases = [
                (
                    lambda: au.build_unified_attention_2d(
                        au.UnifiedAttention2DSpec(on)
                    ),
                    "scalar 2D",
                ),
                (
                    lambda: au.build_unified_attention_3d(
                        au.UnifiedAttention3DSpec(on)
                    ),
                    "split-KV",
                ),
                (lambda: au._tiled_3d_spec_from_problem(on, "gfx950"), "split-KV"),
            ]
            for build, path in cases:
                with self.subTest(flag=flag, path=path):
                    with self.assertRaisesRegex(
                        NotImplementedError,
                        f"^{flag} is not implemented on the {path} attention path$",
                    ):
                        build()

    def test_cpp_scalar_builder_refuses(self):
        engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)
        for flag in _FLAGS:
            with self.subTest(flag=flag):
                with self.assertRaisesRegex(
                    RuntimeError,
                    f"{flag} is not implemented on the scalar 2D attention path$",
                ):
                    engine.attention_unified_lower_llvm(
                        asdict(_problem(**{flag: True})), "gfx950"
                    )

    def test_gfx942_4warp_builder_declines(self):
        # The 4-warp GQA builder has no dropout; its D256 cohort takes the
        # default tiled 2D builder instead.
        d256 = _problem(
            head_size=256,
            total_q=2048,
            num_seqs=1,
            num_query_heads=16,
            num_kv_heads=2,
            max_seqlen_q=2048,
            max_seqlen_k=2048,
            num_kv_blocks=128,
            right_bound=0,
        )
        self.assertIsNotNone(au._gfx942_4warp_route(d256, "gfx942"))
        for flag in _FLAGS:
            with self.subTest(flag=flag):
                on = dataclasses.replace(d256, **{flag: True})
                self.assertIsNone(au._gfx942_4warp_route(on, "gfx942"))
                spec4 = dataclasses.replace(
                    au._tiled_spec_from_problem(d256, "gfx942"), **{flag: True}
                )
                self.assertEqual(
                    t2_942.supports_gfx942_4warp_gqa_spec(spec4),
                    (False, au._GFX942_4WARP_DROPOUT_REFUSAL),
                )
                with self.assertRaisesRegex(
                    NotImplementedError,
                    "^dropout is not implemented on the gfx942 4-warp",
                ):
                    t2_942.build_gfx942_4warp_gqa(spec4)
                self.assertEqual(au.select_auto_path(on, "gfx942"), "2d")
                spec = au._tiled_spec_from_problem(on, "gfx942")
                self.assertTrue(getattr(spec, flag))


class DropoutLaunchBindingTest(unittest.TestCase):
    """The runner binds exactly the params of the kernel it builds; for the
    explicit mask, with the mask checked against the problem's extents."""

    def test_runner_binds_the_kernel_params(self):
        for arch, body in _arch_bodies():
            for form in ("philox", "mask", "broadcast_mask"):
                with self.subTest(arch=arch, body=body, form=form):
                    self._check_binding(arch, body, form)

    def test_runner_refuses_an_output_over_a_dropout_input(self):
        # The kernel writes out and LSE while other workgroups still read them.
        problem = _problem(compile_backend="llvm", emit_lse=True)
        hq, d, dt = problem.num_query_heads, problem.head_size, problem.dtype
        seqs, sq, sk = problem.num_seqs, problem.max_seqlen_q, problem.max_seqlen_k
        for output, name in (("out", "dropout_seed"), ("lse", "dropout_mask")):
            with self.subTest(output=output, name=name):
                out = HostArray((problem.total_q, hq, d), dt)
                lse = HostArray((problem.total_q, hq, 1), "fp32")
                if name == "dropout_seed":
                    flag = "dropout"
                    alias = HostArray((1,), "i64")
                    drop = dict(dropout_seed=alias, dropout_offset=7, dropout_p=0.1)
                else:
                    flag = "dropout_mask"
                    alias = HostArray((seqs, hq, sq, sk), DROPOUT_MASK_DTYPE)
                    drop = dict(dropout_mask=alias, dropout_scale=1.25)
                alias._data_ptr = (out if output == "out" else lse)._data_ptr
                built, _, compile_kernel, launcher = capture_launches()
                with mock.patch.object(
                    au, "_resolve_attention_arch", lambda: "gfx950"
                ), mock.patch.object(
                    au, "compile_kernel", compile_kernel
                ), mock.patch.object(
                    au, "KernelLauncher", launcher
                ):
                    with self.assertRaisesRegex(
                        ValueError, f"^{output} overlaps {name} "
                    ):
                        au.run_unified_attention_torch(
                            problem=dataclasses.replace(problem, **{flag: True}),
                            softmax_scale=0.1,
                            softcap=0.0,
                            q=HostArray((problem.total_q, hq, d), dt),
                            k=HostArray((problem.num_kv_blocks, 16, 2, d), dt),
                            v=HostArray((problem.num_kv_blocks, 16, 2, d), dt),
                            out=out,
                            lse=lse,
                            cu_seqlens_q=HostArray((seqs + 1,), "i32"),
                            seqused_k=HostArray((seqs,), "i32"),
                            block_table=HostArray((seqs, 64), "i32"),
                            **drop,
                        )
                self.assertEqual(built, [])

    def _check_binding(self, arch, body, form):
        flag = "dropout" if form == "philox" else "dropout_mask"
        problem = _problem(
            **_BODIES[arch][body], compile_backend="llvm", **{flag: True}
        )
        built, bound, compile_kernel, launcher = capture_launches()
        hq, hkv, d = problem.num_query_heads, problem.num_kv_heads, problem.head_size
        sq, sk, seqs = problem.max_seqlen_q, problem.max_seqlen_k, problem.num_seqs
        dt = problem.dtype
        arrays = dict(
            q=HostArray((problem.total_q, hq, d), dt),
            k=HostArray((problem.num_kv_blocks, problem.block_size, hkv, d), dt),
            v=HostArray((problem.num_kv_blocks, problem.block_size, hkv, d), dt),
            out=HostArray((problem.total_q, hq, d), dt),
            cu_seqlens_q=HostArray((seqs + 1,), "i32"),
            seqused_k=HostArray((seqs,), "i32"),
            block_table=HostArray((seqs, 64), "i32"),
        )
        if form == "philox":
            refusal = "^dropout requires dropout_seed, dropout_offset and dropout_p$"
            drop = dict(
                dropout_seed=HostArray((1,), "i64"), dropout_offset=7, dropout_p=0.1
            )
            partial = {}
        else:
            shape = (1, 1, sq, sk) if form == "broadcast_mask" else (seqs, hq, sq, sk)
            mask = HostArray(shape, DROPOUT_MASK_DTYPE)
            scale = HostArray((1,), "fp32")
            refusal = "^the dropout mask requires dropout_mask and dropout_scale$"
            drop = dict(dropout_mask=mask, dropout_scale=scale)
            partial = dict(dropout_mask=mask)

        def run(**drop):
            au.run_unified_attention_torch(
                problem=problem, softmax_scale=0.1, softcap=0.0, **arrays, **drop
            )

        with mock.patch.object(
            au, "_resolve_attention_arch", lambda: arch
        ), mock.patch.object(au, "compile_kernel", compile_kernel), mock.patch.object(
            au, "KernelLauncher", launcher
        ), mock.patch.object(
            au, "_2D_LAUNCHERS", {}
        ), mock.patch.object(
            au, "_ATTN_TILED_CACHE", {}
        ):
            # The shared launch-argument table covers the other mask refusals;
            # the runner's own part is that nothing is built before the check.
            with self.assertRaisesRegex(ValueError, refusal):
                run(**partial)
            self.assertEqual(built, [])
            run(**drop)
        (kernel,) = built
        ((names, vals),) = bound
        param_names = PARAM_NAMES if form == "philox" else MASK_PARAM_NAMES
        self.assertEqual([p.name for p in kernel.params], names)
        self.assertLessEqual(set(names), set(vals))
        self.assertEqual({n for n in vals if n.startswith("dropout")}, set(param_names))
        if form == "philox":
            self.assertEqual(vals["dropout_max_seqlen_q"], problem.max_seqlen_q)
            self.assertEqual(vals["dropout_max_seqlen_k"], problem.max_seqlen_k)
            return
        self.assertIs(vals["dropout_mask"], mask)
        # A dimension of extent 1 broadcasts (stride 0), single sequences too.
        strides = (
            (0, 0, sk) if form == "broadcast_mask" else (hq * sq * sk, sq * sk, sk)
        )
        if seqs == 1:
            strides = (0, *strides[1:])
        self.assertEqual(
            tuple(vals[f"dropout_mask_stride_{x}"] for x in "bhq"), strides
        )
        self.assertIs(vals["dropout_scale_ptr"], scale)


class DropoutMaskSlotsTest(unittest.TestCase):
    """``load_dropout_mask_slots`` indices, including a tile crossing Skv."""

    def test_load_indices(self):
        T, N_SUB, SUB_KEYS, ROWS = 64, 2, 32, 4
        b = IRBuilder("dmask_slots")
        rows = [b.param(f"row{s}", PtrType(F32, "global")) for s in range(ROWS)]
        lane, tile, skv = (b.param(n, I32) for n in ("lane", "tile", "skv"))
        lane_key = b.mod(lane, b.const_i32(SUB_KEYS))
        m = load_dropout_mask_slots(
            b,
            rows,
            nsub=N_SUB,
            tile_key0=b.mul(tile, b.const_i32(T)),
            lane_key=lane_key,
            sub_keys=SUB_KEYS,
            seqlen_kv=skv,
        )
        (branch,) = [op for op in b.kernel.body.ops if op.name == "scf.if_else"]
        self.assertEqual(
            [v.name for sub in m for v in sub], [r.name for r in branch.results]
        )
        then_ops, else_ops = (r.ops for r in branch.regions)
        loads, else_loads = (
            [op for op in ops if op.name == "memref.global_load_typed"]
            for ops in (then_ops, else_ops)
        )
        self.assertEqual(len(loads), N_SUB * ROWS)
        self.assertEqual(len(else_loads), N_SUB * ROWS)
        # Load k reads row k % ROWS and is yielded k-th (f32: no conversion).
        (yield_op,) = [op for op in then_ops if op.name == "scf.yield"]
        self.assertEqual(
            [v.name for v in yield_op.operands], [op.results[0].name for op in loads]
        )
        for k, op in enumerate(loads + else_loads):
            self.assertEqual(op.operands[0].name, rows[k % ROWS].name)
        top = int_ops(b.kernel.body.ops)
        outputs = [branch.operands[0]] + [op.operands[1] for op in loads]
        else_outputs = [op.operands[1] for op in else_loads]
        # Skv = 203: tile 3 crosses it.
        for skv_v in (192, 203):
            for ln in (0, 37, 63):
                for t in range(4):
                    inputs = dict(lane=ln, tile=t, skv=skv_v)
                    inside, *idx = evaluate_int_ops(b, inputs, outputs, top)
                    want = [
                        t * T + n * SUB_KEYS + ln % SUB_KEYS
                        for n in range(N_SUB)
                        for _ in range(ROWS)
                    ]
                    self.assertEqual(inside, int((t + 1) * T <= skv_v), inputs)
                    self.assertEqual(idx, want, inputs)
                    got_else = evaluate_int_ops(
                        b, inputs, else_outputs, top + int_ops(else_ops)
                    )
                    self.assertEqual(
                        got_else, [k if k < skv_v else 0 for k in want], inputs
                    )


if __name__ == "__main__":
    unittest.main()
