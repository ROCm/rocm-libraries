# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host-only policy tests for the implicit-GEMM dgrad spec (no GPU needed).

Covers the validator rules that replaced silently-ignored or unsafe knobs:

  - async_dma / unroll_k / chiplet_swizzle are rejected (the dgrad builder has
    no such path);
  - an accumulator tile above 256 fp32 registers per lane is rejected (it
    fills a wave64's whole register file);
  - compv4 is a schedule policy here and is not charged a second LDS buffer,
    and the LDS charge equals what the builder allocates;
  - the K-outer B fragment rule the builder enforces is in the validator too;
  - a non-default ``lds_k_pad`` reaches the kernel name.

And the stride-1 tap-outer K loop (``tap_outer_k``): default off, rejected
wherever it cannot compute the problem (it has no fallback loop), the shape
of the loop it emits, and its cache identity, label and serving rule.
"""

from __future__ import annotations

import unittest
from dataclasses import replace as dc_replace
from unittest import mock

import kernels.common.conv_implicit_gemm_dgrad as dgrad_mod
from kernels.common._conv_implicit_gemm_common import ConvProblem
from kernels.common.conv_implicit_gemm import ConvDataSpec
from kernels.conv import aot_jobs as aj
from kernels.common.conv_implicit_gemm_dgrad import (
    DgradConvSpec,
    build_implicit_gemm_conv_dgrad,
    dgrad_lds_bytes,
    is_valid_dgrad_spec,
)

_ARCH = "gfx950"


def _problem(**kw):
    base = {
        "N": 2,
        "Hi": 14,
        "Wi": 14,
        "C": 64,
        "K": 64,
        "Y": 3,
        "X": 3,
        "pH": 1,
        "pW": 1,
    }
    base.update(kw)
    return ConvProblem(**base)


def _spec(problem=None, dtype="bf16", **kw):
    base = {
        "problem": problem if problem is not None else _problem(),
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
    }
    base.update(kw)
    return DgradConvSpec(**base)


def _smem_bytes(kernel, spec):
    """(A+B bytes, C bytes) of the kernel's LDS allocations (16-bit dtypes)."""
    ab = c = 0
    for op in kernel.body.ops:
        if op.name != "tile.smem_alloc":
            continue
        shape = op.results[0].type.shape
        n = shape[0] * shape[1] * 2
        if spec.epilogue == "cshuffle" and tuple(shape) == (spec.tile_m, spec.tile_n):
            c += n
        else:
            ab += n
    return ab, c


class TestValidatorRules(unittest.TestCase):
    def test_ignored_knobs_are_rejected(self):
        for kw in ({"async_dma": True}, {"unroll_k": True}, {"chiplet_swizzle": True}):
            with self.subTest(**kw):
                ok, why = is_valid_dgrad_spec(_spec(lds_k_outer=False, **kw), _ARCH)
                self.assertFalse(ok)
                self.assertIn("does not implement", why)

    def test_spilling_accumulator_tile_rejected(self):
        # A 256x256 tile with 1x2 warps of the 16x16x32 atom: 512 fp32
        # accumulators per lane, the whole wave64 register file.
        big = _problem(N=4, Hi=12, Wi=12, C=384, K=384)
        bad = _spec(
            problem=big,
            tile_m=256,
            tile_n=256,
            tile_k=64,
            warp_m=1,
            warp_n=2,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
        )
        ok, why = is_valid_dgrad_spec(bad, _ARCH)
        self.assertFalse(ok)
        self.assertIn("accumulator", why)
        # 256 accumulators per lane (2x2 warps) is the largest accepted.
        ok, why = is_valid_dgrad_spec(
            _spec(
                problem=big,
                tile_m=256,
                tile_n=256,
                warp_tile_m=16,
                warp_tile_n=16,
                warp_tile_k=32,
            ),
            _ARCH,
        )
        self.assertTrue(ok, why)

    def test_compv4_is_single_buffered(self):
        # A/B single-buffered fits the gfx950 LDS; a doubled charge would not.
        spec = _spec(
            problem=_problem(C=256, K=256),
            tile_m=256,
            tile_n=256,
            tile_k=128,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            pipeline="compv4",
        )
        ok, why = is_valid_dgrad_spec(spec, _ARCH)
        self.assertTrue(ok, why)
        self.assertEqual(dgrad_lds_bytes(spec), dgrad_lds_bytes(_with(spec, "mem")))

    def test_lds_charge_equals_the_allocation(self):
        p16 = _problem(Hi=16, Wi=16, C=128, K=128)
        for kw in (
            {},
            {"pipeline": "compv4"},
            {"epilogue": "default"},
            {"lds_k_outer": False},
            {"lds_k_outer": False, "lds_k_pad": 16},
            {"tile_m": 128, "warp_tile_m": 16, "warp_tile_n": 16, "warp_tile_k": 32},
        ):
            with self.subTest(**kw):
                spec = _spec(problem=p16, **kw)
                k = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
                ab, c = _smem_bytes(k, spec)
                self.assertEqual(dgrad_lds_bytes(spec), max(ab, c))

    def test_kouter_fragment_rule_is_in_the_validator(self):
        # No atom the targets carry violates it today; a fragment of 2
        # elements per lane (half a ds_read_tr16_b64) must be refused by the
        # validator rather than by the builder.
        spec = _spec()
        real = dgrad_mod._resolve_dgrad_op(spec, _ARCH)
        fake = mock.Mock(wraps=real)
        fake.b_frag_len = 2
        with mock.patch.object(dgrad_mod, "_resolve_dgrad_op", return_value=fake):
            ok, why = is_valid_dgrad_spec(spec, _ARCH)
        self.assertFalse(ok)
        self.assertIn("B fragment length", why)
        # M-outer specs do not read through the transpose.
        with mock.patch.object(dgrad_mod, "_resolve_dgrad_op", return_value=fake):
            ok, why = is_valid_dgrad_spec(_spec(lds_k_outer=False), _ARCH)
        self.assertTrue(ok, why)

    def test_every_accepted_kouter_atom_builds(self):
        for wt, wk in ((16, 16), (16, 32), (32, 8), (32, 16)):
            spec = _spec(warp_tile_m=wt, warp_tile_n=wt, warp_tile_k=wk)
            ok, why = is_valid_dgrad_spec(spec, _ARCH)
            with self.subTest(atom=(wt, wk)):
                self.assertTrue(ok, why)
                build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)


def _with(spec, pipeline):
    from dataclasses import replace

    return replace(spec, pipeline=pipeline)


def _op_names(ops):
    """Every op name under ``ops``, depth first."""
    out = []
    for op in ops:
        out.append(op.name)
        for r in getattr(op, "regions", ()) or ():
            out.extend(_op_names(r.ops))
    return out


class TestSplitKCshuffle(unittest.TestCase):
    """Split-K with the cshuffle epilogue stages the tile in LDS and atomic-adds
    it into dX in packed pairs, through the tilde address function."""

    def _sk_spec(self, dtype="fp16", **kw):
        base = dict(
            tile_m=32,
            tile_n=128,
            warp_m=2,
            warp_n=4,
            warp_tile_m=16,
            warp_tile_n=16,
            warp_tile_k=32,
            vector_size_a=8,
            vector_size_b=8,
            vector_size_c=2,
            split_k=4,
        )
        base.update(kw)
        return _spec(problem=_problem(K=128, sH=2, sW=2), dtype=dtype, **base)

    def test_packed_atomics_from_the_staged_tile(self):
        for dtype, op in (
            ("fp16", "memref.global_atomic_add_pk_f16"),
            ("bf16", "memref.global_atomic_add_pk_bf16"),
        ):
            with self.subTest(dtype=dtype):
                spec = self._sk_spec(dtype)
                self.assertEqual(is_valid_dgrad_spec(spec, _ARCH), (True, "ok"))
                kernel = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
                names = _op_names(kernel.body.ops)
                # 32 x 128 outputs in pairs over 512 lanes: 4 pairs per lane.
                self.assertEqual(names.count(op), 4)
                self.assertNotIn("tile.buffer_store_vN", names)
                self.assertEqual(_smem_bytes(kernel, spec)[1], 32 * 128 * 2)

    def test_width_8_issues_four_pairs_per_row_run(self):
        spec = self._sk_spec(tile_m=64, tile_n=64, vector_size_c=8)
        names = _op_names(build_implicit_gemm_conv_dgrad(spec, arch=_ARCH).body.ops)
        # 64 x 64 outputs, 8-wide runs over 512 lanes: one run of 4 pairs each.
        self.assertEqual(names.count("memref.global_atomic_add_pk_f16"), 4)

    def test_odd_store_width_is_rejected(self):
        ok, why = is_valid_dgrad_spec(self._sk_spec(vector_size_c=1), _ARCH)
        self.assertFalse(ok)
        self.assertIn("needs an even dX store width", why)
        # An fp32 dX takes scalar atomics: any width is fine.
        fp32 = self._sk_spec(
            data=ConvDataSpec(
                dtype_a="fp32", dtype_b="fp32", dtype_d="fp32", mma_dtype="tf32"
            ),
            vector_size_a=4,
            vector_size_b=4,
            vector_size_c=1,
        )
        self.assertNotIn("even dX store width", is_valid_dgrad_spec(fp32, _ARCH)[1])

    def test_default_epilogue_keeps_the_atomic_epilogue(self):
        spec = self._sk_spec(epilogue="default", vector_size_c=None)
        kernel = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
        # No LDS staging of the output tile.
        self.assertEqual(_smem_bytes(kernel, spec)[1], 0)


class TestKernelName(unittest.TestCase):
    def test_lds_k_pad_reaches_the_name(self):
        self.assertNotIn("_kp", _spec(lds_k_outer=False).kernel_name())
        # The default pad, spelled out, is the default build.
        self.assertNotIn("_kp", _spec(lds_k_outer=False, lds_k_pad=8).kernel_name())
        self.assertIn("_kp16", _spec(lds_k_outer=False, lds_k_pad=16).kernel_name())
        self.assertIn("_kp0", _spec(lds_k_outer=False, lds_k_pad=0).kernel_name())
        # tile_k < 16 defaults to no pad.
        self.assertNotIn(
            "_kp",
            _spec(
                lds_k_outer=False, tile_k=8, warp_tile_k=8, lds_k_pad=0, dtype="fp16"
            ).kernel_name(),
        )


def _loop_tree(kernel):
    """Nesting of the kernel's scf.for loops, as nested lists."""

    def walk(ops):
        out = []
        for op in ops:
            inner = [o for r in getattr(op, "regions", ()) or () for o in r.ops]
            if op.name == "scf.for":
                out.append(walk(inner))
            else:
                out.extend(walk(inner))
        return out

    return walk(kernel.body.ops)


def _staging(loop_op):
    keep = ("tile.buffer_load_vN", "tile.smem_store_vN")
    return [o.name for r in loop_op.regions for o in r.ops if o.name in keep]


class TestTapOuterK(unittest.TestCase):
    def test_default_off_and_name_tag(self):
        self.assertFalse(_spec().tap_outer_k)
        self.assertNotIn("tapk", _spec().kernel_name())
        name = _spec(tap_outer_k=True).kernel_name()
        self.assertTrue(name.endswith("_tapk"), name)
        self.assertTrue(
            _spec(lds_k_outer=False, lds_k_pad=16, tap_outer_k=True)
            .kernel_name()
            .endswith("_kp16_tapk")
        )

    def test_rejected_where_it_cannot_compute(self):
        cases = (
            ({"problem": _problem(K=96)}, "kpg % tile_k"),
            ({"problem": _problem(sH=2, sW=2)}, "stride 1"),
            ({"problem": _problem(dH=2, dW=2, pH=2, pW=2)}, "dilation 1"),
            ({"split_k": 2}, "split_k"),
            ({"uniform_k_decode": True}, "uniform_k_decode"),
        )
        for kw, needle in cases:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                spec = _spec(tap_outer_k=True, **kw)
                ok, why = is_valid_dgrad_spec(spec, _ARCH)
                self.assertFalse(ok)
                self.assertIn(needle, why)
                with self.assertRaises(ValueError):
                    spec.validate()
        # kpg = 96 is fine with tile_k = 32; grouped, 1x1 and 5x5 qualify.
        for kw in (
            {"problem": _problem(K=96), "tile_k": 32},
            {"problem": _problem(C=128, K=256, groups=2)},
            {"problem": _problem(Y=1, X=1, pH=0, pW=0)},
            {"problem": _problem(Y=5, X=5, pH=2, pW=2)},
        ):
            with self.subTest(ok=str(kw)):
                ok, why = is_valid_dgrad_spec(_spec(tap_outer_k=True, **kw), _ARCH)
                self.assertTrue(ok, why)

    def test_emits_a_nested_tap_and_chunk_loop(self):
        k = build_implicit_gemm_conv_dgrad(_spec(tap_outer_k=True), arch=_ARCH)
        # One tap loop holding one chunk loop; no search, no other K loop.
        self.assertEqual(_loop_tree(k), [[[]]])
        tap = next(op for op in k.body.ops if op.name == "scf.for")
        chunk = next(o for r in tap.regions for o in r.ops if o.name == "scf.for")
        staging = _staging(chunk)
        # Every global read of the tile precedes its first LDS write.
        first_store = staging.index("tile.smem_store_vN")
        self.assertNotIn("tile.buffer_load_vN", staging[first_store:])

    def test_record_and_tap_decode_read_no_buffer(self):
        # The folded record plus the magic table: eight scalar loads at
        # constant offsets, as without the tap-outer loop.
        def loads(spec):
            n = 0

            def walk(ops):
                nonlocal n
                for op in ops:
                    n += op.name == "memref.global_load_typed"
                    for r in getattr(op, "regions", ()) or ():
                        walk(r.ops)

            walk(build_implicit_gemm_conv_dgrad(spec, arch=_ARCH).body.ops)
            return n

        self.assertEqual(loads(_spec(tap_outer_k=True)), 8)


def _identity(**kw):
    from benchmarks.common.kernel_cache import KernelIdentity

    base = {
        "arch": "gfx950",
        "direction": "dgrad",
        "algorithm": "implicit_gemm",
        "dtype_a": "bf16",
        "dtype_b": "bf16",
        "dtype_d": "bf16",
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
        "wave_size": 64,
        "vector_size_a": 8,
        "vector_size_b": 8,
        "vector_size_c": 8,
        "lds_k_outer": True,
        "grouped": True,
        "stride_h": 1,
        "stride_w": 1,
        "dilation_h": 1,
        "dilation_w": 1,
        "max_sub_gemms": 1024,
    }
    base.update(kw)
    return KernelIdentity(**base)


class TestTapOuterKIdentity(unittest.TestCase):
    def test_off_keeps_the_hash_on_is_distinct(self):
        import dataclasses
        import hashlib
        import json

        off = _identity(uniform_k_decode=True)
        # The hash an identity had before the field existed.
        fields = dataclasses.asdict(off)
        for name in (
            "ws_replicas",
            "prefetch_addr",
            "prefetch_global_regs",
            "nontemporal_store",
            "patch",
            "tap_outer_k",
            "dy_halo",
            "dy_halo_setprio",
            "dy_halo_kouter_pad",
            "halo_max_wo",
            "split_k_cluster",
            "xcd_tile_order",
            "tf32_global_presplit_a",
            "tf32_global_presplit_b",
            "zero_flag",
            "split_order",
            "x_halo_image",
        ):
            del fields[name]
        del fields["streamk"], fields["streamk_reduction"]
        legacy = hashlib.sha1(
            json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(off.stable_hash(), legacy)
        on = _identity(tap_outer_k=True)
        self.assertNotEqual(on.stable_hash(), off.stable_hash())
        self.assertIn("tapk", on.label())
        type(on).from_label(on.label())  # round trip
        self.assertEqual(type(on).from_label(on.label()), on)

    def test_cache_rejects_tap_outer_on_unaligned_kpg(self):
        from benchmarks.common.kernel_cache import KernelCache

        cache = KernelCache("/nonexistent-cache-dir-for-a-pure-predicate-test", _ARCH)
        tapk = _identity(tap_outer_k=True)
        aligned = _problem(C=128, K=256, groups=2)  # kpg 128
        self.assertTrue(cache.supports_problem(tapk, aligned)[0])
        for p in (
            _problem(C=192, K=192, groups=2),  # kpg 96
            _problem(K=32),  # kpg 32 < tile_k
        ):
            ok, why = cache.supports_problem(tapk, p)
            self.assertFalse(ok)
            self.assertIn("kpg % tile_k", why)
        # The same configuration without the loop serves them.
        flat = _identity(uniform_k_decode=True)
        self.assertTrue(cache.supports_problem(flat, _problem(K=96))[0])
        # Stride and dilation are pinned to 1.
        self.assertFalse(cache.supports_problem(tapk, _problem(sH=2, sW=2))[0])
        self.assertFalse(
            cache.supports_problem(tapk, _problem(dH=2, dW=2, pH=2, pW=2))[0]
        )

    def test_aot_grid_carries_it_on_stride1_only(self):
        from kernels.conv import aot_jobs as ks
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(_ARCH)
        geos = ks._geometry_list(target, "bf16")[::97]
        jobs = list(
            ks._dgrad_jobs(_ARCH, "bf16", 64, "mma", target, 1024, geometries=geos)
        )
        tapk = [j for j in jobs if j.identity.tap_outer_k]
        self.assertTrue(tapk)
        for j in tapk:
            i = j.identity
            self.assertEqual((i.stride_h, i.dilation_h), (1, 1))
            self.assertFalse(i.uniform_k_decode)
            self.assertTrue(j.spec_kwargs["tap_outer_k"])
            self.assertEqual(ks.job_for_identity(i).identity, i)
        self.assertFalse(
            any(j.identity.tap_outer_k and j.identity.stride_h == 0 for j in jobs)
        )
        self.assertFalse(any(j.identity.pipeline == "wavelet" for j in tapk))


def _all_ops(kernel):
    out = []

    def walk(ops):
        for op in ops:
            out.append(op.name)
            for r in getattr(op, "regions", ()) or ():
                walk(r.ops)

    walk(kernel.body.ops)
    return out


_XCD_GROUPED = {"C": 256, "K": 256, "groups": 4}


class TestXcdTileOrder(unittest.TestCase):
    """XCD-contiguous tile order of grouped stride-1 kernels (gfx950).

    Build time: the target, the knob, a grouped kernel, the folded record and
    no split-K. Run time, from the kernargs: groups > 1, Y*X > 1 or
    num_pid_n > 1, and at least one workgroup per XCD.
    """

    def _ops(self, arch=_ARCH, **kw):
        if arch != _ARCH:
            # gfx942 has no K-outer transpose read; same tile otherwise.
            kw.setdefault("lds_k_outer", False)
            kw.setdefault("warp_tile_k", 8)
            kw.setdefault("tile_k", 32)
        spec = _spec(**kw)
        return _all_ops(build_implicit_gemm_conv_dgrad(spec, arch=arch)), spec

    def test_build_time_rule(self):
        grouped = _problem(**_XCD_GROUPED)
        for arch in ("gfx950", "gfx942"):
            on, spec_on = self._ops(arch, problem=grouped)
            off, spec_off = self._ops(arch, problem=grouped, xcd_tile_order=False)
            with self.subTest(arch=arch):
                self.assertTrue(spec_on.xcd_tile_order)
                self.assertNotIn("noxcd", spec_on.kernel_name())
                self.assertTrue(spec_off.kernel_name().endswith("_noxcd"))
                xcds = dgrad_mod.xcd_tile_order_xcds(spec_on, arch)
                self.assertEqual(xcds, 8 if arch == "gfx950" else 0)
                self.assertEqual(dgrad_mod.xcd_tile_order_xcds(spec_off, arch), 0)
                if xcds:
                    # The helper's select plus the run-time switch.
                    self.assertEqual(
                        on.count("arith.select") - off.count("arith.select"), 2
                    )
                else:
                    self.assertEqual(on, off)

    def test_withheld_elsewhere(self):
        flat = _XCD_GROUPED
        cases = {
            "ungrouped": {"problem": _problem()},
            "strided": {"problem": _problem(sH=2, sW=2, **flat)},
            "split-K": {"problem": _problem(**flat), "split_k": 2},
        }
        for label, kw in cases.items():
            with self.subTest(case=label):
                spec = _spec(**kw)
                self.assertEqual(dgrad_mod.xcd_tile_order_xcds(spec, _ARCH), 0)
                on, _ = self._ops(**kw)
                off, _ = self._ops(xcd_tile_order=False, **kw)
                self.assertEqual(on, off)

    def test_emitted_order_is_the_model(self):
        # emit_xcd_tile_order, evaluated op by op, against the model, over
        # grids that do and do not take the remap; the (tile, group) map is
        # a bijection of the launch grid either way.
        from rocke.core.ir import I32, IRBuilder

        names = ("p_num_pid_m", "p_num_pid_n", "p_groups", "p_Y", "p_X")
        b = IRBuilder("xcd_order")
        params = {n: b.param(n, I32) for n in names}
        bx = b.block_id_x()
        tile, group = dgrad_mod.emit_xcd_tile_order(b, bx, params, num_xcds=8)

        def div(x, y):
            return int(x / y)

        binop = {
            "arith.add": lambda x, y: x + y,
            "arith.mul": lambda x, y: x * y,
            "arith.div": div,
            "arith.mod": lambda x, y: x - div(x, y) * y,
            "arith.smax": max,
            "arith.and": lambda x, y: x and y,
            "arith.or": lambda x, y: x or y,
        }
        cmp = {
            "lt": lambda x, y: x < y,
            "gt": lambda x, y: x > y,
            "ge": lambda x, y: x >= y,
        }

        def run(env, by):
            vals = {params[n].name: env[n] for n in names}
            vals[bx.name] = env["bx"]
            for op in b.kernel.body.ops:
                ins = [vals.get(v.name) for v in op.operands]
                if op.name == "arith.constant":
                    vals[op.result.name] = op.attrs["value"]
                elif op.name == "gpu.block_id" and op.attrs["axis"] == "y":
                    vals[op.result.name] = by
                elif op.name in binop:
                    vals[op.result.name] = binop[op.name](*ins)
                elif op.name == "arith.cmp":
                    vals[op.result.name] = cmp[op.attrs["pred"]](*ins)
                elif op.name == "arith.select":
                    vals[op.result.name] = ins[1] if ins[0] else ins[2]
            return vals[tile.name], vals[group.name]

        for m, n, g, taps in (
            (7, 2, 4, 9),  # remapped
            (9, 1, 3, 9),  # one N tile, several taps: remapped
            (6, 1, 4, 1),  # one N tile, one tap: launch order
            (3, 2, 1, 9),  # ungrouped launch of a grouped binary
            (1, 1, 5, 9),  # fewer workgroups than XCDs
            (33, 3, 2, 1),  # 1x1 filter, three N tiles: remapped
        ):
            seen = set()
            remapped = False
            for gy in range(g):
                for x in range(m * n):
                    env = {
                        "p_num_pid_m": m,
                        "p_num_pid_n": n,
                        "p_groups": g,
                        "p_Y": taps,
                        "p_X": 1,
                        "bx": x,
                    }
                    got = run(env, gy)
                    want = dgrad_mod.python_xcd_tile_order(
                        x, gy, num_pid_m=m, num_pid_n=n, groups=g, taps=taps
                    )
                    self.assertEqual(got, want, (m, n, g, taps, x, gy))
                    remapped |= got != (x, gy)
                    seen.add(got)
            with self.subTest(m=m, n=n, g=g, taps=taps):
                self.assertEqual(
                    seen, {(t, gg) for t in range(m * n) for gg in range(g)}
                )
                takes = g > 1 and (taps > 1 or n > 1) and m * n * g >= 8
                self.assertEqual(remapped, takes)

    def test_never_swept(self):
        from kernels.conv import aot_jobs as ks
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(_ARCH)
        geos = ks._geometry_list(target, "bf16")[::211]
        for job in ks._dgrad_jobs(
            _ARCH, "bf16", 64, "mma", target, 1024, geometries=geos
        ):
            self.assertNotIn("xcd_tile_order", job.spec_kwargs)


def _halo_spec(Y=3, Wi=14, **kw):
    base = {
        "problem": _problem(Wi=Wi, Y=Y, X=Y, pH=Y // 2, pW=Y // 2),
        "tap_outer_k": True,
        "dy_halo": 2,
        "halo_max_wo": 16,
    }
    base.update(kw)
    return _spec(**base)


class TestDyHalo(unittest.TestCase):
    """The dY halo mode of the tap-outer loop: knobs, rejections, LDS and the
    loop it emits."""

    def test_default_off_and_name_tags(self):
        spec = _spec()
        self.assertEqual(
            (spec.dy_halo, spec.dy_halo_setprio, spec.dy_halo_kouter_pad), (0, 0, 0)
        )
        self.assertEqual(spec.halo_max_wo, 0)
        self.assertNotIn("halo", spec.kernel_name())
        name = _halo_spec(
            tile_m=128, warp_m=4, warp_n=1, dy_halo_setprio=1, dy_halo_kouter_pad=32
        ).kernel_name()
        self.assertTrue(name.endswith("_tapk_halo2_hprio1_hkp32_hwo16"), name)
        self.assertTrue(
            _halo_spec(dy_halo=1, xcd_tile_order=False)
            .kernel_name()
            .endswith("_tapk_noxcd_halo1_hwo16")
        )

    def test_rejected_where_it_cannot_compute(self):
        cases = (
            ({"tap_outer_k": False}, "tap-outer K loop"),
            ({"problem": _problem(pH=0, pW=0)}, "Ho == Hi"),
            ({"problem": _problem(Y=1, X=1, pH=0, pW=0)}, "more than one tap"),
            ({"halo_max_wo": 0}, "halo_max_wo > 0"),
            ({"halo_max_wo": 8}, "Wo <= halo_max_wo"),
            ({"dy_halo_kouter_pad": 32, "lds_k_outer": False}, "lds_k_outer"),
            ({"dy_halo_kouter_pad": 12}, "multiple of 8"),
            ({"dy_halo": 3}, "dy_halo must be"),
            ({"dy_halo_setprio": 4}, "0..3"),
            ({"dy_halo": 0, "halo_max_wo": 16}, "halo_max_wo needs"),
            ({"dy_halo": 0, "halo_max_wo": 0, "dy_halo_setprio": 1}, "setprio"),
            ({"problem": _problem(K=96)}, "kpg % tile_k"),
            ({"problem": _problem(sH=2, sW=2)}, "stride 1"),
        )
        for kw, needle in cases:
            with self.subTest(**{k: str(v) for k, v in kw.items()}):
                spec = _halo_spec(**kw)
                ok, why = is_valid_dgrad_spec(spec, _ARCH)
                self.assertFalse(ok)
                self.assertIn(needle, why)
                with self.assertRaises(ValueError):
                    spec.validate()
        for kw in (
            {},
            {"dy_halo": 1},
            {"problem": _problem(Wi=16)},
            {"problem": _problem(Wi=1, Hi=1)},
            {"problem": _problem(C=128, K=256, groups=2)},
            {"problem": _problem(Y=3, X=5, pH=1, pW=2)},
            {"lds_k_outer": False},
            {"tile_m": 256, "warp_m": 4, "warp_n": 1, "dy_halo_kouter_pad": 32},
        ):
            with self.subTest(ok=str(kw)):
                ok, why = is_valid_dgrad_spec(_halo_spec(**kw), _ARCH)
                self.assertTrue(ok, why)

    def test_lds_is_sized_for_halo_max_wo_not_the_problem(self):
        for kw in (
            {},
            {"dy_halo": 1},
            {"tile_m": 128, "warp_m": 4, "warp_n": 1, "dy_halo_kouter_pad": 32},
            {"Y": 5, "halo_max_wo": 64},
            {"lds_k_outer": False},
        ):
            with self.subTest(**kw):
                spec = _halo_spec(**kw)
                k = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
                ab, c = _smem_bytes(k, spec)
                self.assertEqual(dgrad_lds_bytes(spec), max(ab, c))
                # The halo tile: tile_m + (Y-1)*halo_max_wo + (X-1) rows,
                # whole loader passes, plus the zero row.
                p = spec.problem
                need = spec.tile_m + (p.Y - 1) * spec.halo_max_wo + (p.X - 1)
                rows = spec.dy_halo_lds_rows
                self.assertGreater(rows, need)
                self.assertEqual(((rows - 1) * spec.tile_k) % (spec.block_size * 8), 0)
                narrow = _halo_spec(**{**kw, "Wi": 3})
                self.assertEqual(dgrad_lds_bytes(narrow), dgrad_lds_bytes(spec))
        wide = _halo_spec(halo_max_wo=128)
        self.assertGreater(dgrad_lds_bytes(wide), dgrad_lds_bytes(_halo_spec()))

    def test_emits_one_chunk_loop_with_unrolled_taps(self):
        for Y, mode in ((3, 2), (5, 1)):
            with self.subTest(Y=Y, dy_halo=mode):
                spec = _halo_spec(Y=Y, dy_halo=mode)
                k = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
                # One chunk loop, no tap loop: the taps are unrolled in it.
                self.assertEqual(_loop_tree(k), [[]])
                ops = _all_ops(k)
                per_tap = spec.mfmas_per_warp_m * spec.mfmas_per_warp_n
                per_tap *= spec.k_atoms_per_tile_k
                self.assertEqual(ops.count("tile.mma"), Y * Y * per_tap)
                # dy_halo=2 pins each of taps 1..Y*X-1's B prefetch with two
                # scheduling barriers; dy_halo=1 has none.
                self.assertEqual(
                    ops.count("tile.sched_barrier"), 2 * (Y * Y - 1) * (mode == 2)
                )

    def test_identity_hash_and_label(self):
        plain = _identity(tap_outer_k=True)
        halo = _identity(
            tap_outer_k=True,
            filter_h=3,
            filter_w=3,
            dy_halo=2,
            dy_halo_setprio=1,
            dy_halo_kouter_pad=32,
            halo_max_wo=64,
        )
        self.assertNotEqual(halo.stable_hash(), plain.stable_hash())
        label = halo.label()
        for tag in ("halo2", "hprio1", "hkp32", "hwo64", "f3x3", "tapk"):
            self.assertIn(tag, label.split("-"))
        self.assertEqual(type(halo).from_label(label), halo)
        self.assertNotIn("halo", plain.label())

    def test_aot_grid_halo_slice(self):
        from kernels.conv import aot_jobs as ks
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx(_ARCH)
        geos = [
            g
            for g in ks._geometry_list(target, "bf16")
            if g[:6] in ks.CACHE_DGRAD_HALO_TILES and g[6] in ("mem", "compv4")
        ]
        self.assertTrue(geos)
        jobs = list(
            ks._dgrad_jobs(_ARCH, "bf16", 64, "mma", target, 1024, geometries=geos)
        )
        halo = [j for j in jobs if j.identity.dy_halo]
        self.assertTrue(halo)
        for j in halo:
            i = j.identity
            self.assertEqual(i.pipeline, "mem")
            self.assertTrue(i.tap_outer_k and i.lds_k_outer and i.grouped)
            self.assertEqual((i.stride_h, i.dilation_h), (1, 1))
            self.assertIn(i.filter_h, ks.CACHE_DGRAD_HALO_FILTERS)
            self.assertEqual(i.filter_h, i.filter_w)
            self.assertIn(i.halo_max_wo, ks.CACHE_DGRAD_HALO_MAX_WO)
            p = ks._probe_problem("dgrad", j.caps)
            self.assertEqual(
                (p.Y, p.X, p.Wo, p.Ho, p.Wi),
                (i.filter_h,) * 2
                + (
                    i.halo_max_wo,
                    p.Hi,
                    i.halo_max_wo,
                ),
            )
            # The 2x2 tile carries neither setprio nor the wider pad.
            if i.warp_n == 2:
                self.assertEqual((i.dy_halo_setprio, i.dy_halo_kouter_pad), (0, 0))
        # Not built where the transpose read (K-outer) is unavailable.
        t942 = ArchTarget.from_gfx("gfx942")
        geos942 = ks._geometry_list(t942, "bf16")[::37]
        self.assertFalse(
            any(
                j.identity.dy_halo
                for j in ks._dgrad_jobs(
                    "gfx942", "bf16", 64, "mma", t942, 1024, geometries=geos942
                )
            )
        )
        # Every valid halo job rebuilds from its identity.
        valid = [j for j in halo if ks._spec_is_valid(j, _ARCH, "bf16")]
        self.assertTrue(valid)
        for j in valid[:: max(1, len(valid) // 12)]:
            self.assertEqual(ks.job_for_identity(j.identity).identity, j.identity)


def _dgrad_unsplit(base, ident):
    """The split_k = 1 tilde identity in ``base`` that the split-K ``ident``
    copies (its uniform_k_decode is the policy's, which the copy turns off)."""
    for flag in (True, False):
        cand = dc_replace(ident, split_k=1, vector_size_c=8, uniform_k_decode=flag)
        if cand in base:
            return cand
    return None


class TestAotSplitKCover(unittest.TestCase):
    def test_aot_dgrad_split_k_variants(self):
        """gfx950 builds one split-K (atomic dX) copy of each 8 / 8 cshuffle tilde
        kernel on the ``CACHE_DGRAD_SPLIT_K_GEOMETRIES`` cover; no other arch does.

        Each copy is its split_k = 1 tilde kernel with the cover's degree baked, the
        plain loop (no uniform_k_decode) and a dX width of 2 (one packed atomic pair
        per lane), and the cache serves it to the problems the tilde kernel serves.
        """
        from rocke.core.arch import ArchTarget

        from benchmarks.common.kernel_cache import KernelCache

        cover = aj.CACHE_DGRAD_SPLIT_K_GEOMETRIES
        assert len(set(cover)) == len(cover)
        for arch in ("gfx950", "gfx942"):
            target = ArchTarget.from_gfx(arch)
            geos = []
            for tm, tn, tk, wm, wn, wt, pipeline in sorted({g[:7] for g in cover}):
                atom = target.mma.select_largest_k(
                    family="mma",
                    a_dtype="fp16",
                    b_dtype="fp16",
                    c_dtype="fp32",
                    m=wt,
                    n=wt,
                )
                for epilogue in ("cshuffle", "default"):
                    geos.append((tm, tn, tk, wm, wn, wt, pipeline, epilogue, atom))
            jobs = list(
                aj._dgrad_jobs(
                    arch, "fp16", target.wave_size, "mma", target, 64, geometries=geos
                )
            )
            split = [j for j in jobs if j.identity.split_k > 1]
            if arch not in aj.CACHE_DGRAD_SPLIT_K_ARCHS:
                assert not split, arch
                continue
            base = {
                j.identity
                for j in jobs
                if j.identity.split_k == 1 and not j.identity.patch
            }
            built = set()
            for j in split:
                i = j.identity
                assert (i.stride_h, i.dilation_h) == (0, 0)
                assert (i.vector_size_a, i.vector_size_b, i.vector_size_c) == (8, 8, 2)
                assert i.epilogue == "cshuffle"
                assert not i.uniform_k_decode and not i.tap_outer_k
                assert f"-sk{i.split_k}-" in i.label()
                assert _dgrad_unsplit(base, i) is not None, i.label()
                assert aj.job_for_identity(i).identity == i
                built.add(
                    (
                        i.tile_m,
                        i.tile_n,
                        i.tile_k,
                        i.warp_m,
                        i.warp_n,
                        i.warp_tile_m,
                        i.pipeline,
                        i.split_k,
                    )
                )
            # Exactly the cover: each entry once (the grouped binary only).
            assert built == set(cover)
            assert len(split) == len(cover)

            cache = KernelCache(
                "/nonexistent-cache-dir-for-a-pure-predicate-test", arch
            )
            ident = next(
                j.identity for j in split if aj._spec_is_valid(j, arch, "fp16")
            )
            for s, d in ((1, 1), (2, 1)):
                p = ConvProblem(
                    N=1, Hi=16, Wi=16, C=64, K=256, Y=3, X=3, sH=s, sW=s, pH=d, pW=d
                )
                assert cache.supports_problem(ident, p)[0], (s, d)


if __name__ == "__main__":
    unittest.main()


def _mfma_ops(kernel):
    """(name, operand count) of every MMA op in ``kernel``, in emission order."""
    out = []

    def walk(ops):
        for op in ops:
            if "mma" in op.name or "mfma" in op.name:
                out.append(op)
            for r in getattr(op, "regions", ()) or ():
                walk(r.ops)

    walk(kernel.body.ops)
    return out


def _f32_spec(wt=16, tile_k=32, **kw):
    atom_k = {16: 4, 32: 2}[wt]
    base = dict(
        dtype="fp32",
        lds_k_outer=False,
        warp_tile_m=wt,
        warp_tile_n=wt,
        warp_tile_k=atom_k,
        tile_k=tile_k,
        vector_size_a=4,
        vector_size_b=4,
        vector_size_c=4,
    )
    base.update(kw)
    return _spec(**base)


class TestF32KPack(unittest.TestCase):
    """The K-packed fp32 MFMA phase and the row pad that goes with it."""

    def test_default_lds_k_pad_policy(self):
        pad = DgradConvSpec.default_lds_k_pad
        kw = dict(tile_k=32, dtype_a="fp32", dtype_b="fp32")
        self.assertEqual(pad(arch="gfx950", **kw), 4)
        for pipeline in ("compv3", "compv4"):
            self.assertEqual(pad(arch="gfx950", pipeline=pipeline, **kw), 4)
        # The A tile stays M-outer under a K-outer B tile, so it keeps the pad.
        self.assertEqual(pad(arch="gfx950", lds_k_outer=True, **kw), 4)
        # Not the K-packed phase: keep the spec default.
        self.assertIsNone(pad(arch="gfx942", **kw))
        self.assertIsNone(pad(arch="gfx950", pipeline="wavelet", **kw))
        self.assertIsNone(pad(arch="gfx950", wave_size=32, **kw))
        self.assertIsNone(pad(arch="gfx950", tile_k=8, dtype_a="fp32", dtype_b="fp32"))
        for dt in ("fp16", "bf16"):
            self.assertIsNone(pad(arch="gfx950", tile_k=32, dtype_a=dt, dtype_b=dt))

    def test_default_lds_k_pad_policy_tf32(self):
        # gfx950 TF32: the pad that keeps the 16 rows of a ds_read_b128 phase in
        # distinct bank groups, under an M-outer B tile.
        pad = DgradConvSpec.default_lds_k_pad
        kw = dict(dtype_a="tf32", dtype_b="tf32")
        for tile_k in (16, 32, 64):
            self.assertEqual(pad(arch="gfx950", tile_k=tile_k, **kw), 4)
        # K-outer: the pre-split tile keeps the default pad.
        self.assertIsNone(pad(arch="gfx950", tile_k=32, lds_k_outer=True, **kw))
        self.assertIsNone(pad(arch="gfx942", tile_k=32, **kw))
        self.assertIsNone(pad(arch="gfx950", tile_k=32, pipeline="wavelet", **kw))
        self.assertIsNone(pad(arch="gfx950", tile_k=8, **kw))

    def test_k_pack_degree(self):
        kp = dgrad_mod._dgrad_f32_k_pack
        # 16x16x4: 8 atoms per 32-deep tile, 2 per 8-deep one, 1 per 4-deep one.
        self.assertEqual(kp(_f32_spec(tile_k=32, lds_k_pad=4), "gfx950"), 4)
        self.assertEqual(kp(_f32_spec(tile_k=8), "gfx950"), 2)
        self.assertEqual(kp(_f32_spec(tile_k=4), "gfx950"), 1)
        # 32x32x2: 8 atoms per 16-deep tile.
        self.assertEqual(kp(_f32_spec(wt=32, tile_k=16, lds_k_pad=4), "gfx950"), 4)
        # A row stride that only keeps 8-byte reads aligned.
        self.assertEqual(kp(_f32_spec(tile_k=16, lds_k_pad=2), "gfx950"), 2)
        # Other arches, TF32 compute and 16-bit data keep one atom per step.
        self.assertEqual(kp(_f32_spec(), "gfx942"), 1)
        tf32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
        self.assertEqual(
            kp(_f32_spec(data=tf32, warp_tile_k=32, tile_k=64), "gfx950"), 1
        )
        self.assertEqual(kp(_spec(lds_k_outer=False), "gfx950"), 1)
        # The K-outer B tile packs the same way (A stays M-outer).
        self.assertEqual(
            kp(_f32_spec(tile_k=32, lds_k_pad=4, lds_k_outer=True), "gfx950"), 4
        )

    def test_packed_phase_reads_wide_and_issues_every_atom(self):
        spec = _f32_spec(tile_k=32, lds_k_pad=4)
        kernel = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
        mfmas = _mfma_ops(kernel)
        # 2x2 warps of a 64x64 tile: 2x2 16x16 atoms per warp, 8 per K tile,
        # in the K loop and in the W-axis halo loop built next to it.
        from kernels.common.conv_implicit_gemm_dgrad import dgrad_whalo_applies

        phases = 2 if dgrad_whalo_applies(spec, _ARCH) else 1
        self.assertEqual(
            len(mfmas), phases * spec.mfmas_per_warp_m * spec.mfmas_per_warp_n * 8
        )
        loads = []

        def walk(ops):
            for op in ops:
                if op.name == "tile.smem_load_vN":
                    loads.append(op.results[0].type)
                for r in getattr(op, "regions", ()) or ():
                    walk(r.ops)

        walk(kernel.body.ops)
        # One ds_read_b128 per fragment: four K columns per lane.
        self.assertEqual({t.count for t in loads}, {4})

    def test_aot_fp32_jobs_carry_the_pad(self):
        from rocke.core.arch import ArchTarget

        for arch, dtype, want in (
            ("gfx950", "fp32", 4),
            ("gfx950", "tf32", 4),
            ("gfx950", "fp16", 0),
            ("gfx942", "fp32", 0),
        ):
            target = ArchTarget.from_gfx(arch)
            da = "tf32" if dtype == "tf32" else dtype
            atom = target.mma.select_largest_k(
                family="mma", a_dtype=da, b_dtype=da, c_dtype="fp32", m=16, n=16
            )
            geo = [(64, 64, 32, 2, 2, 16, "compv4", "cshuffle", atom)]
            jobs = list(
                aj._dgrad_jobs(arch, dtype, 64, "mma", target, 64, geometries=geo)
            )
            self.assertTrue(jobs, (arch, dtype))
            for j in jobs:
                if j.identity.lds_k_outer:
                    continue
                self.assertEqual(j.identity.lds_k_pad, want, (arch, dtype))
                self.assertEqual(j.spec_kwargs.get("lds_k_pad", 0), want)
                if want:
                    self.assertEqual(
                        aj.job_for_identity(j.identity).identity, j.identity
                    )


class TestF32StorageKOuter(unittest.TestCase):
    """The fp32-storage K-outer B tile (fp32 and TF32 math), read in place."""

    def test_default_lds_k_outer_policy(self):
        ko = DgradConvSpec.default_lds_k_outer
        kw = dict(arch="gfx950", dtype_b="fp32", cpg=4)
        # TF32: both BF16x3 atoms (the pre-split tile).
        self.assertTrue(ko(warp_tile_n=32, tile_n=32, tf32=True, **kw))
        self.assertTrue(ko(warp_tile_n=16, tile_n=16, tf32=True, **kw))
        # fp32: the 16x16x4 atom on a B tile at least 32 wide.
        self.assertTrue(ko(warp_tile_n=16, tile_n=32, **kw))
        self.assertFalse(ko(warp_tile_n=16, tile_n=16, **kw))
        self.assertFalse(ko(warp_tile_n=32, tile_n=64, **kw))
        # No tile width given, an odd channel run, another arch, the wavelet
        # pipeline: M-outer.
        self.assertFalse(ko(warp_tile_n=16, **kw))
        self.assertFalse(
            ko(arch="gfx950", dtype_b="fp32", cpg=3, warp_tile_n=16, tile_n=64)
        )
        self.assertFalse(
            ko(arch="gfx942", dtype_b="fp32", cpg=4, warp_tile_n=16, tile_n=64)
        )
        self.assertFalse(
            ko(warp_tile_n=32, tile_n=64, tf32=True, pipeline="wavelet", **kw)
        )

    def test_b_row_pad(self):
        self.assertEqual(_f32_spec(tile_k=32, lds_k_outer=True).kouter_b_pad, 4)
        tf32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
        spec = _f32_spec(data=tf32, wt=32, warp_tile_k=16, tile_k=32, lds_k_outer=True)
        # TF32 pre-split (default A pad): the transpose read's pad.
        self.assertEqual(spec.kouter_b_pad, 8)
        # TF32 read in place (an A row stride that is not a multiple of 8).
        spec = _f32_spec(
            data=tf32, wt=32, warp_tile_k=16, tile_k=32, lds_k_outer=True, lds_k_pad=4
        )
        self.assertEqual(spec.kouter_b_pad, 0)

    def test_b_reads_are_single_elements_down_k(self):
        # The default epilogue: no staged-tile LDS reads to count.
        spec = _f32_spec(
            tile_k=32,
            lds_k_pad=4,
            lds_k_outer=True,
            epilogue="default",
            vector_size_c=1,
        )
        ok, why = is_valid_dgrad_spec(spec, _ARCH)
        self.assertTrue(ok, why)
        kernel = build_implicit_gemm_conv_dgrad(spec, arch=_ARCH)
        counts = []

        def walk(ops):
            for op in ops:
                if op.name == "tile.smem_load_vN":
                    counts.append(op.results[0].type.count)
                for r in getattr(op, "regions", ()) or ():
                    walk(r.ops)

        walk(kernel.body.ops)
        # A: one 4-wide read per fragment; B: four single reads (k_pack 4). The
        # warp has as many B fragments as A fragments (2x2 atoms), in every
        # K loop the kernel carries.
        self.assertEqual(spec.mfmas_per_warp_m, spec.mfmas_per_warp_n)
        self.assertEqual(set(counts), {1, 4})
        self.assertEqual(counts.count(1), 4 * counts.count(4))

    def test_atoms_and_arches(self):
        tf32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
        # An fp32 atom under TF32 math is not a TF32 atom at all.
        bad = _f32_spec(data=tf32, tile_k=32, lds_k_outer=True)
        self.assertFalse(is_valid_dgrad_spec(bad, _ARCH)[0])
        # gfx942 has no K-outer tile.
        ok, why = is_valid_dgrad_spec(_f32_spec(tile_k=32, lds_k_outer=True), "gfx942")
        self.assertFalse(ok)
        self.assertIn("lds_k_outer", why)

    def test_aot_jobs_take_the_policy(self):
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx("gfx950")
        for dtype, wt, tile_n, want in (
            ("tf32", 32, 64, True),
            ("tf32", 16, 64, True),
            ("fp32", 16, 32, True),
            ("fp32", 16, 16, False),
            ("fp32", 32, 64, False),
        ):
            atom = target.mma.select_largest_k(
                family="mma", a_dtype=dtype, b_dtype=dtype, c_dtype="fp32", m=wt, n=wt
            )
            warp_n = 1 if tile_n < 2 * wt else 2
            geo = [(64, tile_n, 32, 2, warp_n, wt, "mem", "cshuffle", atom)]
            jobs = list(
                aj._dgrad_jobs("gfx950", dtype, 64, "mma", target, 64, geometries=geo)
            )
            with self.subTest(dtype=dtype, wt=wt, tile_n=tile_n):
                wide = [j for j in jobs if j.identity.vector_size_b > 1]
                self.assertTrue(wide)
                # fp32 / TF32 K-outer kernels also get their M-outer twin.
                twin = want
                self.assertEqual(
                    {j.identity.lds_k_outer for j in wide},
                    {want, False} if twin else {want},
                )
                for j in wide:
                    self.assertEqual(
                        aj.job_for_identity(j.identity).identity, j.identity
                    )


def _buffer_load_widths(kernel):
    """Element counts of every ``tile.buffer_load_vN`` in ``kernel``."""
    out = []

    def walk(ops):
        for op in ops:
            if op.name == "tile.buffer_load_vN":
                t = op.results[0].type
                out.append(getattr(t, "count", 1))
            for r in getattr(op, "regions", ()) or ():
                walk(r.ops)

    walk(kernel.body.ops)
    return out


class TestAotSplitKCoverF32(unittest.TestCase):
    def test_fp32_split_k_loads_dy_wide(self):
        """The fp32-storage split-K kernel loads dY at the unsplit kernel's
        width (a K slice starts on a tile_k multiple, so a vector never leaves
        its filter tap); the 16-bit split kernel keeps the scalar dY load.
        The unsplit kernel may also carry the W-axis halo loop, so compare
        the load widths, not the load count."""
        kw = dict(tile_m=32, tile_n=32, tile_k=64, vector_size_c=1)
        unsplit = _buffer_load_widths(
            build_implicit_gemm_conv_dgrad(_f32_spec(**kw), arch=_ARCH)
        )
        split = _buffer_load_widths(
            build_implicit_gemm_conv_dgrad(_f32_spec(split_k=8, **kw), arch=_ARCH)
        )
        self.assertEqual(set(split), set(unsplit))
        self.assertEqual(set(split), {4})
        self.assertTrue(dgrad_mod._dgrad_split_k_vector_a(_f32_spec(split_k=8)))
        tf32 = ConvDataSpec("fp32", "fp32", "fp32", mma_dtype="tf32")
        self.assertTrue(
            dgrad_mod._dgrad_split_k_vector_a(
                _f32_spec(data=tf32, warp_tile_k=32, tile_k=64, split_k=8)
            )
        )
        self.assertFalse(dgrad_mod._dgrad_split_k_vector_a(_f32_spec()))
        self.assertFalse(dgrad_mod._dgrad_split_k_vector_a(_spec(split_k=8)))

    def test_fp32_storage_split_k_variants(self):
        """gfx950 builds split-K (atomic dX) copies of the 4 / 4 cshuffle tilde
        kernels of the fp32-storage cover (fp32 and TF32), at dX width 1 (one
        fp32 atomic per lane on consecutive elements) with the uniform-decode
        K loop; the 16-bit cover keeps the 8 / 8 kernels, and fp16 gets no
        4 / 4 copy."""
        from rocke.core.arch import ArchTarget

        target = ArchTarget.from_gfx("gfx950")
        cover = aj.CACHE_DGRAD_SPLIT_K_GEOMETRIES_F32
        self.assertEqual(len(set(cover)), len(cover))
        for dtype in ("fp32", "tf32", "fp16"):
            geos = []
            for tm, tn, tk, wm, wn, wt, pipeline in sorted({g[:7] for g in cover}):
                atom = target.mma.select_largest_k(
                    family="mma",
                    a_dtype=dtype,
                    b_dtype=dtype,
                    c_dtype="fp32",
                    m=wt,
                    n=wt,
                )
                geos.append((tm, tn, tk, wm, wn, wt, pipeline, "cshuffle", atom))
            all_jobs = list(
                aj._dgrad_jobs("gfx950", dtype, 64, "mma", target, 64, geometries=geos)
            )
            # The split-slice launch-order twins (stride-1 binaries) are
            # checked on their own below.
            jobs = [j for j in all_jobs if not j.identity.split_order]
            sko = [j.identity for j in all_jobs if j.identity.split_order]
            with self.subTest(dtype=dtype, twins="split_order"):
                if dtype == "fp16":
                    self.assertFalse(sko)
                else:
                    self.assertTrue(sko)
                    for i in sko:
                        self.assertEqual((i.stride_h, i.stride_w), (1, 1))
                        self.assertIn(i.split_k, aj.CACHE_DGRAD_SPLIT_ORDER_DEGREES)
                        self.assertTrue(i.uniform_k_decode)
                        self.assertFalse(i.tap_outer_k)
                        self.assertEqual(aj.job_for_identity(i).identity, i)
            # The TF32 global pre-split twins (gpsb) copy split kernels, and
            # so do the in-kernel dX clear twins (zero_flag, fp32 dX).
            split = [
                j.identity
                for j in jobs
                if j.identity.split_k > 1
                and not j.identity.tf32_global_presplit_b
                and not j.identity.zero_flag
            ]
            zf = [j.identity for j in jobs if j.identity.zero_flag]
            if dtype != "fp16":
                with self.subTest(dtype=dtype, twins="zero_flag"):
                    self.assertEqual(
                        sorted(dc_replace(i, zero_flag=False).label() for i in zf),
                        sorted(
                            j.identity.label()
                            for j in jobs
                            if j.identity.split_k > 1 and not j.identity.zero_flag
                        ),
                    )
            with self.subTest(dtype=dtype):
                if dtype == "fp16":
                    self.assertFalse(
                        [
                            i
                            for i in split
                            if (i.vector_size_a, i.vector_size_b) == (4, 4)
                        ]
                    )
                    continue
                self.assertEqual(
                    sorted((i.tile_m, i.tile_n, i.tile_k, i.split_k) for i in split),
                    sorted((g[0], g[1], g[2], g[7]) for g in cover),
                )
                for i in split:
                    self.assertEqual(
                        (i.vector_size_a, i.vector_size_b, i.vector_size_c), (4, 4, 1)
                    )
                    self.assertTrue(i.uniform_k_decode)
                    self.assertFalse(i.tap_outer_k)
                    self.assertEqual(aj.job_for_identity(i).identity, i)
