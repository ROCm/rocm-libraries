# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Dropout of the gfx942 and gfx950 dense kernels, on the host.

The lane-to-counter map of ``kernels.common._attention_dropout`` runs
through the integer IR evaluator against the mask oracle
(``rocke.numeric.philox_dropout``), and the explicit mask's row offsets and
load indices against the C layout; the spec flags' refusals, names, ABI, IR
and launch arguments are checked without a device.
"""

from __future__ import annotations

import dataclasses
import re
import unittest
from unittest import mock

import numpy as np

from kernels.common._attention_dropout import (
    DROPOUT_MASK_DTYPE,
    DROPOUT_MASK_PARAMS,
    DROPOUT_PARAMS,
    DropoutMaskState,
    DropoutState,
    apply_dropout_mask_tile,
    apply_dropout_tile,
    dropout_launch_args,
    dropout_mask_launch_args,
    dropout_mask_row_offset,
    dropout_query_counter,
    dropout_round_forms,
    load_dropout_mask_tile,
)
from kernels.gfx942 import attention_dense as dense942
from kernels.gfx950 import attention_dense as dense950
from kernels.gfx942.attention_tiled_2d import _mfma_32x32_c_row as c_row942
from kernels.gfx950.attention_tiled_2d import _mfma_32x32_c_row as c_row950
from rocke.core.ir import F32, I32, I64, IRBuilder, PtrType
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.numeric import philox_dropout as oracle
from rocke.tests.host_arrays import HostArray
from rocke.tests.int_eval import evaluate_int_ops

from ._dropout_mask_ir import (
    assert_dropout_ir,
    assert_i64_byte_offsets,
    capture_launches,
    int_ops,
)

M32 = 0xFFFFFFFF
PARAM_NAMES = [name for name, _ in DROPOUT_PARAMS]
MASK_PARAM_NAMES = [name for name, _ in DROPOUT_MASK_PARAMS]
# q (device 0) and the mask's (B, Hq, max_sq, max_sk) of a launch.
_LAUNCH = {"q": HostArray((1,), "bf16"), "mask_shape": (2, 8, 64, 64)}
# The C-layout row map each dense body passes as ``slot_key``.
_C_ROW = {"gfx942": c_row942, "gfx950": c_row950}


class DropoutCounterMapTest(unittest.TestCase):
    def test_tile_map_matches_oracle(self):
        for arch, c_row in _C_ROW.items():
            with self.subTest(arch=arch):
                self._check_tile_map(c_row, dropout_round_forms(arch))

    def _check_tile_map(self, c_row, forms):
        # Skv not a multiple of 4 or of the tile; the offset's low word wraps.
        B, Hq, Sq, Skv, p = 2, 3, 70, 203, 0.35
        seed, offset = 0x0123456789ABCDEF, (1 << 32) - 9
        BN, N_SUB, SUB_KEYS, SLOTS = 64, 2, 32, 16
        b = IRBuilder("drop_map")
        names = ("seed_lo", "seed_hi", "off_lo", "off_hi", "thr")
        seed_lo, seed_hi, off_lo, off_hi, thr = (b.param(n, I32) for n in names)
        z, h, q, lane, tile = (b.param(n, I32) for n in ("z", "h", "q", "lane", "tile"))
        st = DropoutState(seed_lo, seed_hi, off_lo, off_hi, thr, None, *forms)
        row = dropout_query_counter(
            b,
            st,
            batch=z,
            head=h,
            query=q,
            num_heads=b.const_i32(Hq),
            seqlen_q=b.const_i32(Sq),
            seqlen_kv=b.const_i32(Skv),
        )
        layout = dict(
            tile_key0=b.mul(tile, b.const_i32(BN)),
            slot_key=lambda slot: c_row(b, lane, slot),
            sub_keys=SUB_KEYS,
        )
        one = b.const_f32(1.0)
        p_in = [[one] * SLOTS for _ in range(N_SUB)]
        p_out = apply_dropout_tile(b, st, row, p_in, **layout)
        slot_keys = [c_row(b, lane, slot) for slot in range(SLOTS)]
        flat = [v for sub in p_out for v in sub] + slot_keys
        mask = oracle.philox_keep_mask(B, Hq, Sq, Skv, p, seed, offset)
        checked = 0
        for zz in range(B):
            for hh in range(Hq):
                for qq in (0, 1, 31, Sq - 1):
                    for ln in (0, 33, 63):
                        for t in range((Skv + BN - 1) // BN):
                            inputs = {
                                "seed_lo": seed & M32,
                                "seed_hi": seed >> 32,
                                "off_lo": offset & M32,
                                "off_hi": offset >> 32,
                                "thr": oracle.dropout_threshold(p) & M32,
                                "z": zz,
                                "h": hh,
                                "q": qq,
                                "lane": ln,
                                "tile": t,
                            }
                            got = evaluate_int_ops(b, inputs, flat)
                            keys = got[N_SUB * SLOTS :]
                            for nsub in range(N_SUB):
                                for slot in range(SLOTS):
                                    key = t * BN + nsub * SUB_KEYS + keys[slot]
                                    if key >= Skv:
                                        continue  # padded key: P is already 0 there
                                    want = 1.0 if mask[zz, hh, qq, key] else 0.0
                                    self.assertEqual(
                                        got[nsub * SLOTS + slot],
                                        want,
                                        (zz, hh, qq, key),
                                    )
                                    checked += 1
        self.assertGreater(checked, 0)


_ARCHS = {
    "gfx942": (dense942, dense942.Gfx942AttentionDenseSpec),
    "gfx950": (dense950, dense950.Gfx950AttentionDenseSpec),
}


def _spec(arch, **kw):
    base = dict(
        batch=2,
        seqlen_q=512,
        seqlen_kv=512,
        num_query_heads=8,
        num_kv_heads=8,
        head_size=128,
        causal=False,
    )
    base.update(kw)
    return _ARCHS[arch][1](**base)


# The Philox flag and the explicit-mask flag share the spec refusals, the
# layouts and the name, cache key and signature rules.
_FLAGS = {
    "dropout": ("_do", PARAM_NAMES),
    "dropout_mask": ("_dmask", MASK_PARAM_NAMES),
}


# Q/K/V/O element strides, four each, after every other dense param.
_DENSE_STRIDE_PARAMS = 12


class DropoutSpecTest(unittest.TestCase):
    def test_refusals(self):
        for flag in _FLAGS:
            for arch in _ARCHS:
                with self.subTest(flag=flag, arch=arch):
                    with self.assertRaisesRegex(
                        ValueError, rf"^{flag} is not supported with kv_segments > 1$"
                    ):
                        _spec(arch, causal=True, kv_segments=2, **{flag: True})
                with self.subTest(flag=flag, arch=arch, case="fp8"):
                    with self.assertRaisesRegex(
                        ValueError, rf"^{flag} is not supported with fp8 KV storage$"
                    ):
                        _spec(arch, kv_storage_dtype="fp8e4m3", **{flag: True})

    def test_qk_lookahead_refuses_dropout(self):
        from dispatch.attention import AttentionRequest, tuning_spec_with_knobs

        request = AttentionRequest(
            batch=2,
            nhead_q=32,
            nhead_k=8,
            seqlen_q=512,
            seqlen_k=256,
            hdim_q=128,
            hdim_v=128,
            arch="gfx942",
            mask_type=1,
            dtype="bf16",
            spec_id="gfx942_dense",
        )
        knobs = dict(
            qk_lookahead=True,
            block_m=256,
            lds_num_buffers=2,
            v_reg_prefetch=True,
            causal_diag_split=True,
            lds_row_pad=0,
            persist_decode="xcd_local",
        )
        qkla = tuning_spec_with_knobs(request, "gfx942_dense", knobs).kernel_spec
        self.assertTrue(dense942.supports_attention_dense(qkla, arch="gfx942")[0])
        for flag in _FLAGS:
            with self.subTest(flag=flag):
                spec = dataclasses.replace(qkla, **{flag: True})
                ok, why = dense942.supports_attention_dense(spec, arch="gfx942")
                self.assertFalse(ok)
                self.assertIn("qk_lookahead does not draw dropout", why)

    def test_the_two_flags_are_exclusive(self):
        for arch in _ARCHS:
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(
                    ValueError, r"^dropout and dropout_mask are exclusive$"
                ):
                    _spec(arch, dropout=True, dropout_mask=True)

    def test_training_layouts_admitted(self):
        # SEM-015 counts positions within a sequence over the declared extents,
        # which varlen and paged bodies already index by.
        for flag in _FLAGS:
            _spec("gfx950", causal=True, varlen=True, **{flag: True})
            for arch in _ARCHS:
                with self.subTest(flag=flag, arch=arch):
                    _spec(
                        arch,
                        batch=1,
                        causal=True,
                        paged=True,
                        block_size=64,
                        num_kv_blocks=16,
                        **{flag: True},
                    )

    def test_name_abi_and_ir(self):
        for flag in _FLAGS:
            for arch, (mod, _) in _ARCHS.items():
                for persistent, head_size in ((False, 128), (True, 128), (False, 64)):
                    with self.subTest(
                        flag=flag, arch=arch, persistent=persistent, d=head_size
                    ):
                        self._check(mod, arch, persistent, head_size, flag)

    def _check(self, mod, arch, persistent, head_size, flag):
        suffix, param_names = _FLAGS[flag]
        off = _spec(arch, persistent=persistent, head_size=head_size)
        on = dataclasses.replace(off, **{flag: True})
        self.assertNotIn(suffix, off.kernel_name())
        self.assertRegex(on.kernel_name(), rf"{suffix}(_|$)")
        self.assertNotEqual(
            mod.attention_dense_cache_key(on, arch=arch),
            mod.attention_dense_cache_key(off, arch=arch),
        )
        sig = mod.attention_dense_signature(on)
        n = len(param_names)
        # The dropout params sit right before the Q/K/V/O strides, the constant tail.
        tail = _DENSE_STRIDE_PARAMS
        self.assertEqual([a["name"] for a in sig[-n - tail : -tail]], param_names)
        self.assertEqual(
            sig[: -n - tail] + sig[-tail:], mod.attention_dense_signature(off)
        )
        kernel = mod.build_attention_dense(on)
        self.assertEqual(
            [p.name for p in kernel.params][-n - tail : -tail], param_names
        )
        ir_on = lower_kernel_to_llvm(kernel, arch=arch)
        ir_off = lower_kernel_to_llvm(mod.build_attention_dense(off), arch=arch)
        self.assertNotIn("dropout", ir_off)
        assert_dropout_ir(self, kernel, ir_on, flag, branch_results=32)  # 2 x 16 slots
        if flag == "dropout":
            # Seed and offset come from memory only behind a null check.
            for name in ("dropout_seed_ptr", "dropout_offset_ptr"):
                self.assertRegex(ir_on, rf"ptrtoint ptr addrspace\(1\) %{name} to i64")
            return
        self.assertRegex(ir_on, r"load <4 x float>, ptr addrspace\(1\) [^\n]*, align 4")


# The additive bias's pointer and its batch, head and query-row strides.
_BIAS_PARAMS = 4


class DropoutWithBiasTest(unittest.TestCase):
    """Dropout with an additive bias: the bias is added to the scores before the
    softmax and dropout drops P after it, so the kernel takes both blocks."""

    def test_signature_and_params(self):
        for flag in _FLAGS:
            for arch, (mod, _) in _ARCHS.items():
                with self.subTest(flag=flag, arch=arch):
                    self._check(mod, arch, flag)

    def _check(self, mod, arch, flag):
        suffix, param_names = _FLAGS[flag]
        biased = _spec(arch, persistent=False, use_additive_bias=True)
        on = dataclasses.replace(biased, **{flag: True})
        self.assertRegex(on.kernel_name(), rf"{suffix}(_|$)")
        self.assertNotEqual(
            mod.attention_dense_cache_key(on, arch=arch),
            mod.attention_dense_cache_key(biased, arch=arch),
        )
        sig = [a["name"] for a in mod.attention_dense_signature(on)]
        n, tail = len(param_names), _BIAS_PARAMS + _DENSE_STRIDE_PARAMS
        # The dropout block sits before the bias block, which sits before the strides.
        self.assertEqual(sig[-n - tail : -tail], param_names)
        self.assertEqual(
            sig[: -n - tail] + sig[-tail:],
            [a["name"] for a in mod.attention_dense_signature(biased)],
        )
        kernel = mod.build_attention_dense(on)
        self.assertEqual([p.name for p in kernel.params], sig)
        ir = lower_kernel_to_llvm(kernel, arch=arch)
        assert_dropout_ir(self, kernel, ir, flag, branch_results=32)


class DropoutRowIndexTest(unittest.TestCase):
    def test_row_index_past_i32(self):
        # Varlen: num_seqs * Hq * max_sq passes 2**31 while the tokens fit; the
        # row must still be the mask's exact index, not a wrapped or poison one.
        B, Hq, Sq, Skv = 4096, 32, 65536, (1 << 20) + 3
        offset = (1 << 64) - 3
        b = IRBuilder("drop_row")
        names = ("off_lo", "off_hi", "z", "h", "q")
        off_lo, off_hi, z, h, q = (b.param(n, I32) for n in names)
        st = DropoutState(
            off_lo, off_hi, off_lo, off_hi, off_lo, None, *dropout_round_forms("gfx950")
        )
        lo, hi = dropout_query_counter(
            b,
            st,
            batch=z,
            head=h,
            query=q,
            num_heads=b.const_i32(Hq),
            seqlen_q=b.const_i32(Sq),
            seqlen_kv=b.const_i32(Skv),
        )
        for zz, hh, qq in ((B - 1, Hq - 1, Sq - 1), (1024, 0, 0), (3, 5, 7)):
            row = (zz * Hq + hh) * Sq + qq
            want = (offset + row * -(-Skv // 4)) % (1 << 64)
            inputs = {
                "off_lo": offset & M32,
                "off_hi": offset >> 32,
                "z": zz,
                "h": hh,
                "q": qq,
            }
            got_lo, got_hi = evaluate_int_ops(b, inputs, [lo, hi])
            self.assertEqual(got_lo | got_hi << 32, want, (zz, hh, qq))


class DropoutLaunchArgsTest(unittest.TestCase):
    def test_by_value_and_by_pointer(self):
        p = 0.2
        seed_arr = HostArray((1,), "i64")
        got = dropout_launch_args(
            True,
            dropout_seed=seed_arr,
            dropout_offset=(1 << 64) - 5,
            dropout_p=p,
            **_LAUNCH,
        )
        self.assertEqual(sorted(got), sorted(PARAM_NAMES))
        self.assertIs(got["dropout_seed_ptr"], seed_arr)
        self.assertIsNone(got["dropout_offset_ptr"])  # packed as a null pointer
        self.assertEqual(got["dropout_offset"], -5)  # the u64's i64 bits
        self.assertEqual(got["dropout_threshold"], oracle.dropout_threshold(p))
        self.assertEqual(got["dropout_scale"], oracle.dropout_scale(p))
        as_numpy = dropout_launch_args(
            True,
            dropout_seed=np.uint64(1 << 63),
            dropout_offset=np.int64(3),
            dropout_p=p,
            **_LAUNCH,
        )
        self.assertEqual(
            (as_numpy["dropout_seed"], as_numpy["dropout_offset"]), (-(1 << 63), 3)
        )
        self.assertEqual(
            dropout_launch_args(
                False, dropout_seed=None, dropout_offset=None, dropout_p=None, **_LAUNCH
            ),
            {},
        )

    def test_refusals(self):
        def call(enabled=True, seed=1, offset=2, p=0.1, mask_shape=(2, 8, 64, 64)):
            return dropout_launch_args(
                enabled,
                dropout_seed=seed,
                dropout_offset=offset,
                dropout_p=p,
                q=_LAUNCH["q"],
                mask_shape=mask_shape,
            )

        cases = [
            (
                dict(enabled=False),
                r"^dropout_seed, dropout_offset, dropout_p provided but dropout is off$",
            ),
            (
                dict(offset=None),
                r"^dropout requires dropout_seed, dropout_offset and dropout_p$",
            ),
            (dict(p=0.0), r"^dropout_p must be in \(0, 1\), got 0\.0$"),
            (dict(p=1.0), r"^dropout_p must be in \(0, 1\), got 1\.0$"),
            (
                dict(seed=1 << 64),
                r"^dropout_seed=18446744073709551616 does not fit 64 bits$",
            ),
            (
                dict(seed=HostArray((1,), "i32")),
                re.escape(
                    "dropout_seed must be an int64 array of one element, got i32 of shape (1,)"
                ),
            ),
            (
                dict(offset=HostArray((2,), "i64")),
                re.escape(
                    "dropout_offset must be an int64 array of one element, got i64 of shape (2,)"
                ),
            ),
            (
                dict(offset=HostArray((1,), "i64", device=None)),
                r"^dropout_offset must be in device memory$",
            ),
            (
                dict(seed=HostArray((1,), "i64", device=1)),
                r"^dropout_seed must be on the same device as q, got device 1 and 0$",
            ),
            (
                dict(mask_shape=(1 << 16, 1 << 15, 64, 64)),
                re.escape("has B * Hq past 2**31"),
            ),
            (
                # 2**64 counters: past the kernel's signed i64 row base.
                dict(mask_shape=(1 << 10, 1 << 10, 1 << 20, 1 << 26)),
                re.escape("needs counters past 2**63"),
            ),
        ]
        for kw, msg in cases:
            with self.subTest(**{k: repr(v) for k, v in kw.items()}):
                with self.assertRaisesRegex(ValueError, msg):
                    call(**kw)
        with self.assertRaisesRegex(TypeError, "got bool"):
            call(seed=True)
        for p in ("0.1", b"0.1", True):
            with self.subTest(p=p):
                with self.assertRaisesRegex(
                    TypeError, "^dropout_p must be a real number"
                ):
                    call(p=p)


class DropoutLaunchBindingTest(unittest.TestCase):
    """Each runner binds exactly the params of the kernel it builds."""

    def test_runner_binds_the_kernel_params(self):
        for arch, (mod, _) in _ARCHS.items():
            for persistent in (False, True):
                for form in ("philox", "mask"):
                    with self.subTest(arch=arch, persistent=persistent, form=form):
                        self._check_binding(mod, arch, persistent, form)

    def test_runner_binds_the_kernel_params_with_a_bias(self):
        # The bias bodies are grid-only on gfx950.
        for arch, (mod, _) in _ARCHS.items():
            for form in ("philox", "mask"):
                with self.subTest(arch=arch, form=form):
                    self._check_binding(mod, arch, False, form, bias=True)

    def _check_binding(self, mod, arch, persistent, form, bias=False):
        import rocke.helpers.compile as compile_mod
        import rocke.runtime as runtime_mod

        b, s, hq, hkv, d = 2, 512, 8, 8, 128
        extra = {"use_additive_bias": True} if bias else {}
        if form == "philox":
            spec = _spec(arch, persistent=persistent, dropout=True, **extra)
            drop = dict(
                dropout_seed=HostArray((1,), "i64"), dropout_offset=7, dropout_p=0.1
            )
            names_want = PARAM_NAMES
        else:
            spec = _spec(arch, persistent=persistent, dropout_mask=True, **extra)
            drop = dict(
                dropout_mask=HostArray((1, hq, s, s), DROPOUT_MASK_DTYPE),
                dropout_scale=HostArray((1,), "fp32"),
            )
            names_want = MASK_PARAM_NAMES
        if bias:
            drop["additive_bias"] = HostArray((1, 1, s, s), "fp32")
        built, bound, compile_kernel, launcher = capture_launches()
        q = HostArray((b, s, hq, d), "bf16")
        kv = HostArray((b, s, hkv, d), "bf16")
        with mock.patch.object(
            compile_mod, "compile_kernel", compile_kernel
        ), mock.patch.object(
            runtime_mod, "KernelLauncher", launcher
        ), mock.patch.object(
            mod, "_DENSE_LAUNCHER_CACHE", {}
        ):
            mod.run_attention_dense_torch(
                spec=spec,
                q=q,
                k=kv,
                v=HostArray((b, s, hkv, d), "bf16"),
                out=HostArray((b, s, hq, d), "bf16"),
                scale=0.125,
                arch=arch,
                **drop,
            )
        (kernel,) = built
        ((names, vals),) = bound
        self.assertEqual([p.name for p in kernel.params], names)
        self.assertLessEqual(set(names), set(vals))
        self.assertEqual({n for n in vals if n.startswith("dropout")}, set(names_want))
        self.assertEqual(any("bias" in n for n in names), bias)


class DropoutMaskByteOffsetTest(unittest.TestCase):
    def test_mask_row_byte_offset_is_formed_in_i64(self):
        # A mask row's byte offset passes 2 GiB at modest shapes.
        for arch, (mod, _) in _ARCHS.items():
            for persistent in (False, True):
                with self.subTest(arch=arch, persistent=persistent):
                    spec = _spec(arch, persistent=persistent, dropout_mask=True)
                    kernel = mod.build_attention_dense(spec, arch=arch)
                    self.assertGreater(
                        assert_i64_byte_offsets(self, kernel, "dropout_mask"), 0
                    )


class DropoutInputAliasingTest(unittest.TestCase):
    """The kernels write out and LSE while other workgroups still read the
    device-side dropout inputs, so a runner refuses any shared byte."""

    def test_runner_refuses_an_output_over_a_dropout_input(self):
        b, s, hq, hkv, d = 1, 256, 8, 8, 128
        for arch, (mod, _) in _ARCHS.items():
            for name, form, array in (
                ("dropout_seed", "philox", HostArray((1,), "i64")),
                ("dropout_offset", "philox", HostArray((1,), "i64")),
                ("dropout_mask", "mask", HostArray((1, hq, s, s), DROPOUT_MASK_DTYPE)),
                ("dropout_scale", "mask", HostArray((1,), "fp32")),
            ):
                for output in ("out", "lse"):
                    with self.subTest(arch=arch, name=name, output=output):
                        lse = (
                            HostArray((b, hq, s, 1), "fp32")
                            if output == "lse"
                            else None
                        )
                        out = HostArray((b, s, hq, d), "bf16")
                        array._data_ptr = (out if output == "out" else lse)._data_ptr
                        if form == "philox":
                            drop = dict(dropout_seed=1, dropout_offset=2, dropout_p=0.1)
                            flag = "dropout"
                        else:
                            drop = dict(
                                dropout_mask=HostArray(
                                    (1, hq, s, s), DROPOUT_MASK_DTYPE
                                ),
                                dropout_scale=1.25,
                            )
                            flag = "dropout_mask"
                        drop[name] = array
                        spec = _spec(
                            arch,
                            batch=b,
                            seqlen_q=s,
                            seqlen_kv=s,
                            emit_lse=lse is not None,
                            **{flag: True},
                        )
                        with self.assertRaisesRegex(
                            ValueError, f"^{output} overlaps {name} "
                        ):
                            _run_dense(
                                mod, spec, arch, out, lse, drop, b, s, hq, hkv, d
                            )


def _run_dense(mod, spec, arch, out, lse, drop, b, s, hq, hkv, d):
    import rocke.helpers.compile as compile_mod
    import rocke.runtime as runtime_mod

    _, _, compile_kernel, launcher = capture_launches()
    with mock.patch.object(
        compile_mod, "compile_kernel", compile_kernel
    ), mock.patch.object(runtime_mod, "KernelLauncher", launcher), mock.patch.object(
        mod, "_DENSE_LAUNCHER_CACHE", {}
    ):
        mod.run_attention_dense_torch(
            spec=spec,
            q=HostArray((b, s, hq, d), "bf16"),
            k=HostArray((b, s, hkv, d), "bf16"),
            v=HostArray((b, s, hkv, d), "bf16"),
            out=out,
            lse=lse,
            scale=0.125,
            arch=arch,
            **drop,
        )


class DropoutMaskTileTest(unittest.TestCase):
    def test_row_offset(self):
        Sq = 70
        b = IRBuilder("dmask_row")
        z, h, q, sq = (b.param(n, I32) for n in ("z", "h", "q", "sq"))
        sb, sh, sqs = (b.param(n, I64) for n in ("sb", "sh", "sqs"))
        st = DropoutMaskState(None, sb, sh, sqs, None)
        off = dropout_mask_row_offset(b, st, batch=z, head=h, query=q, seqlen_q=sq)
        # Strides past i32, a broadcast head (stride 0), and padded query rows
        # (q >= Sq), which read the last real row.
        strides = ((3 << 31, 0, 1 << 20), (8 * Sq * 128, Sq * 128, 128))
        for s_b, s_h, s_q in strides:
            for zz, hh, qq in ((0, 0, 0), (5, 7, 3), (2, 1, Sq - 1), (2, 1, Sq + 13)):
                inputs = dict(z=zz, h=hh, q=qq, sq=Sq, sb=s_b, sh=s_h, sqs=s_q)
                (got,) = evaluate_int_ops(b, inputs, [off])
                want = zz * s_b + hh * s_h + min(qq, Sq - 1) * s_q
                self.assertEqual(got, want, inputs)

    def test_tile_load_indices(self):
        for arch, c_row in _C_ROW.items():
            with self.subTest(arch=arch):
                self._check_tile_loads(c_row)

    def _check_tile_loads(self, c_row):
        BN, N_SUB, SUB_KEYS, SLOTS = 64, 2, 32, 16
        b = IRBuilder("dmask_tile")
        row = b.param("row", PtrType(F32, "global"))
        lane, tile, skv = (b.param(n, I32) for n in ("lane", "tile", "skv"))
        load_dropout_mask_tile(
            b,
            row,
            nsub=N_SUB,
            slots=SLOTS,
            tile_key0=b.mul(tile, b.const_i32(BN)),
            slot_key=lambda slot: c_row(b, lane, slot),
            sub_keys=SUB_KEYS,
            seqlen_kv=skv,
        )
        slot_keys = [c_row(b, lane, slot) for slot in range(SLOTS)]
        (branch,) = [op for op in b.kernel.body.ops if op.name == "scf.if_else"]
        then_ops, else_ops = (r.ops for r in branch.regions)
        vec_loads = [op for op in then_ops if op.name == "memref.global_load_vN"]
        loads = [op for op in else_ops if op.name == "memref.global_load_typed"]
        self.assertEqual(len(vec_loads), N_SUB * SLOTS // 4)
        self.assertEqual(len(loads), N_SUB * SLOTS)
        self._check_yield_order(then_ops, vec_loads)
        top = int_ops(b.kernel.body.ops)
        outputs = (
            [branch.operands[0]] + [op.operands[1] for op in vec_loads] + slot_keys
        )
        else_outputs = [op.operands[1] for op in loads]
        # Skv = 203: tile 3 crosses it, tile 4 lies past it.
        for skv_v in (192, 203):
            for ln in (0, 33, 63):
                for t in range(4):
                    inputs = dict(lane=ln, tile=t, skv=skv_v)
                    got = evaluate_int_ops(b, inputs, outputs, top)
                    runs = len(vec_loads)
                    inside, vec_idx, keys = got[0], got[1 : 1 + runs], got[1 + runs :]
                    want_keys = [
                        t * BN + n * SUB_KEYS + keys[slot]
                        for n in range(N_SUB)
                        for slot in range(SLOTS)
                    ]
                    for slot in range(SLOTS):
                        self.assertEqual(keys[slot], keys[slot & ~3] + (slot & 3))
                    self.assertEqual(inside, int((t + 1) * BN <= skv_v), inputs)
                    self.assertEqual(vec_idx, want_keys[::4], inputs)
                    got_else = evaluate_int_ops(
                        b, inputs, else_outputs, top + int_ops(else_ops)
                    )
                    want_else = [k if k < skv_v else 0 for k in want_keys]
                    self.assertEqual(got_else, want_else, inputs)

    def _check_yield_order(self, then_ops, vec_loads):
        """The k-th yielded value is element ``k % 4`` of run ``k // 4``."""
        made_by = {r.name: op for op in then_ops for r in op.results}
        (yield_op,) = [op for op in then_ops if op.name == "scf.yield"]
        for k, value in enumerate(yield_op.operands):
            op = made_by[value.name]
            while op.name != "vector.extract" and op.operands[0].name in made_by:
                if op.operands[0].name == vec_loads[k // 4].results[0].name:
                    break
                op = made_by[op.operands[0].name]
            self.assertEqual(op.operands[0].name, vec_loads[k // 4].results[0].name)

    def test_apply_multiplies_p_by_the_mask(self):
        b = IRBuilder("dmask_apply")
        row = b.param("row", PtrType(F32, "global"))
        lane, tile, skv = (b.param(n, I32) for n in ("lane", "tile", "skv"))
        p_in = [[b.param(f"p{n}x{s}", F32) for s in range(16)] for n in range(2)]
        p_out = apply_dropout_mask_tile(
            b,
            row,
            p_in,
            tile_key0=b.mul(tile, b.const_i32(64)),
            slot_key=lambda slot: c_row950(b, lane, slot),
            sub_keys=32,
            seqlen_kv=skv,
        )
        (branch,) = [op for op in b.kernel.body.ops if op.name == "scf.if_else"]
        made_by = {r.name: op for op in b.kernel.body.ops for r in op.results}
        for n in range(2):
            for s in range(16):
                op = made_by[p_out[n][s].name]
                self.assertEqual(op.name, "arith.fmul")
                self.assertEqual(
                    [v.name for v in op.operands],
                    [p_in[n][s].name, branch.results[n * 16 + s].name],
                )


def _mask(shape=(2, 8, 64, 64), **kw):
    return HostArray(shape, DROPOUT_MASK_DTYPE, **kw)


class DropoutMaskLaunchArgsTest(unittest.TestCase):
    def test_forms(self):
        mask = _mask()
        got = dropout_mask_launch_args(
            True, dropout_mask=mask, dropout_scale=2.5, **_LAUNCH
        )
        self.assertEqual(sorted(got), sorted(MASK_PARAM_NAMES))
        self.assertIs(got["dropout_mask"], mask)
        self.assertEqual(
            [got[f"dropout_mask_stride_{d}"] for d in "bhq"], [8 * 64 * 64, 64 * 64, 64]
        )
        self.assertIsNone(got["dropout_scale_ptr"])  # packed as a null pointer
        self.assertEqual(got["dropout_scale"], 2.5)
        # Batch and head broadcast read one plane (stride 0); free strides pass.
        scale = HostArray((1,), "fp32")
        wide = _mask((1, 1, 64, 64), strides=(0, 7, 100, 1))
        got = dropout_mask_launch_args(
            True, dropout_mask=wide, dropout_scale=scale, **_LAUNCH
        )
        self.assertEqual([got[f"dropout_mask_stride_{d}"] for d in "bhq"], [0, 0, 100])
        self.assertIs(got["dropout_scale_ptr"], scale)
        self.assertEqual(got["dropout_scale"], 0.0)
        self.assertEqual(
            dropout_mask_launch_args(
                False, dropout_mask=None, dropout_scale=None, **_LAUNCH
            ),
            {},
        )

    def test_refusals(self):
        def call(enabled=True, mask=None, scale=1.25, mask_shape=(2, 8, 64, 64)):
            return dropout_mask_launch_args(
                enabled,
                dropout_mask=_mask() if mask is None else mask,
                dropout_scale=scale,
                q=_LAUNCH["q"],
                mask_shape=mask_shape,
            )

        cases = [
            (
                dict(enabled=False),
                r"^dropout_mask, dropout_scale provided but the dropout mask is off$",
            ),
            (
                dict(scale=None),
                r"^the dropout mask requires dropout_mask and dropout_scale$",
            ),
            (
                dict(mask=HostArray((2, 8, 64, 64), "bf16")),
                r"^dropout_mask must have dtype fp32, got bf16$",
            ),
            (dict(mask=_mask((2, 8, 64))), re.escape("dropout_mask shape (2, 8, 64)")),
            (
                dict(mask=_mask((2, 4, 64, 64))),
                re.escape("shape (2, 4, 64, 64) is not"),
            ),
            (
                dict(mask=_mask((2, 8, 64, 63))),
                re.escape("shape (2, 8, 64, 63) is not"),
            ),
            (
                dict(mask=_mask(strides=(64, 128, 1024, 2))),
                r"^dropout_mask must have key stride 1, got 2$",
            ),
            (
                dict(mask=_mask(device=1)),
                r"^dropout_mask must be on the same device as q, got device 1 and 0$",
            ),
            (
                dict(mask=_mask((1, 1, 64, 64), strides=(0, 0, 1 << 60, 1))),
                re.escape("reaches past 2**63 bytes"),
            ),
            (dict(scale=float("nan")), r"^dropout_scale must be finite, got nan$"),
            (
                dict(scale=HostArray((2,), "fp32")),
                re.escape(
                    "dropout_scale must be a float32 array of one element, got fp32 of shape (2,)"
                ),
            ),
            (
                dict(scale=HostArray((1,), "fp32", device=None)),
                r"^dropout_scale must be in device memory$",
            ),
        ]
        for kw, msg in cases:
            with self.subTest(**{k: repr(v) for k, v in kw.items()}):
                with self.assertRaisesRegex(ValueError, msg):
                    call(**kw)
        with self.assertRaisesRegex(TypeError, "got bool"):
            call(scale=True)


if __name__ == "__main__":
    unittest.main()
