# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Host checks of the paged dense kernel ABI and launcher on gfx942 and gfx950: the
paged kernel arguments, and the launch-time refusals that keep a bad cache or
block table from driving an out-of-bounds read. Host-only array stand-ins replace
device arrays, and compile is patched out, so no torch, comgr or GPU is needed.

The gfx942 and gfx950 paged K/V addressing, the paged page-table helpers, and the
gfx942 Q/O and additive-bias addressing of the bodies that keep packed addressing
(paged, additive bias, KDB/VPF) are checked on emitted IR, walked per lane with
:mod:`_dense_ir_integer_walk`; see :class:`TestDensePagedKvAddressing`,
:class:`TestPagedPageTableHelpers` and :class:`TestGfx942PackedBodyAddressing`.
The gfx950 Q/O strided twins are in test_attention_dense_gfx950_strided_matches_packed.
"""

import collections
import dataclasses
import importlib
import re
import unittest

from rocke.core.ir_serialize import parse
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from ._dense_ir_integer_walk import WAVE_LANES, IntegerThread, path_walk

from ._dense_paged_stand_ins import (
    dense_arch_spec_class,
    int32_table,
    paged_cache,
)


class TestDensePagedLaunch(unittest.TestCase):
    def _skip_without_engine(self, engine):
        if engine == "cpp":  # skip the whole item, not each arch
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)

    def _check_paged_abi(self, engine):
        """Paged ABI: the launch signature lists exactly the parameters, in order and
        by type, that the emitted kernel declares, and those carry
        block_tables/kv_lens/block_table_stride in that order."""
        self._skip_without_engine(engine)
        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            with self.subTest(arch=arch, engine=engine):
                spec = dense_arch_spec_class(ad)(
                    batch=1,
                    seqlen_q=8192,
                    seqlen_kv=8192,
                    num_query_heads=32,
                    num_kv_heads=8,
                    head_size=128,
                    causal=True,
                    dtype="fp16",
                    sliding_window=4096,
                    block_n=64,
                    paged=True,
                    block_size=16,
                    num_kv_blocks=512,
                )
                kernel = _paged_kv_kernel(ad, arch, spec, engine)

                def spelled(type_):
                    return re.sub(r"\s", "", getattr(type_, "name", str(type_)))

                emitted = [(p.name, spelled(p.type)) for p in kernel.params]
                launched = [
                    (p["name"], spelled(p["type"]))
                    for p in ad.attention_dense_signature(spec)
                ]
                self.assertEqual(launched, emitted)
                names = [name for name, _ in emitted]
                first = names.index("block_tables")
                self.assertEqual(
                    names[first : first + 3],
                    ["block_tables", "kv_lens", "block_table_stride"],
                )

    def test_dense_paged_abi_matches_python_kernel(self):
        self._check_paged_abi("python")

    def test_dense_paged_abi_matches_cpp_kernel(self):
        self._check_paged_abi("cpp")

    def test_block_table_reads_stay_in_the_sequence_pages(self):
        """Every block-table read is masked to the sequence's own pages
        (``ceil(kv_lens[s] / block_size)``), so the padded part of the last KV
        tile reads no column past them, whatever ``block_n`` is."""
        from dataclasses import replace

        from ._bounds_check_ir import global_loads, masked_to_page_count_of

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            single = dense_arch_spec_class(ad)(
                batch=1,
                seqlen_q=1024,
                seqlen_kv=1024,
                num_query_heads=16,
                num_kv_heads=4,
                head_size=128,
                causal=True,
                dtype="fp16",
                sliding_window=256,
                paged=True,
                block_size=16,
                num_kv_blocks=192,
            )
            # Maxima that end inside a KV tile.
            varlen = replace(
                single, batch=3, seqlen_q=1000, seqlen_kv=1000, varlen=True
            )
            for name, spec in (
                ("single", single),
                ("varlen", varlen),
                ("varlen_i64", replace(varlen, use_i64_kv_addr=True)),
            ):
                with self.subTest(arch=arch, spec=name):
                    self.assertGreater(spec.block_n, spec.block_size)
                    loads = global_loads(
                        ad.build_attention_dense(spec, arch=arch), "block_tables"
                    )
                    self.assertTrue(loads)
                    for op in loads:
                        self.assertTrue(
                            masked_to_page_count_of(
                                op.operands[1], "kv_lens", spec.block_size
                            ),
                            "block-table read not masked to the sequence's pages",
                        )

    def test_one_binary_serves_every_cache_size_batch_and_head_count(self):
        """Paged is runtime-shape: specs that differ only in the cache size, the
        batch, the lengths or the head counts share one name, one cache key and one
        IR, and differ only in their kernarg values."""
        from dataclasses import replace

        from kernels.common.attention_dense_spec import attention_dense_cache_key
        from rocke.core.lower_llvm import lower_kernel_to_llvm

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            base = dense_arch_spec_class(ad)(
                batch=2,
                seqlen_q=1024,
                seqlen_kv=1024,
                num_query_heads=16,
                num_kv_heads=8,
                head_size=128,
                causal=True,
                dtype="bf16",
                varlen=True,
                paged=True,
                block_size=16,
                num_kv_blocks=256,
            )
            for variant in (
                dict(num_kv_blocks=4096),
                dict(batch=5, seqlen_q=640, seqlen_kv=640),
                dict(num_query_heads=32, num_kv_heads=4),
            ):
                with self.subTest(arch=arch, variant=variant):
                    other = replace(base, **variant)
                    self.assertTrue(other.runtime_shape)
                    self.assertEqual(other.kernel_name(), base.kernel_name())
                    self.assertEqual(
                        attention_dense_cache_key(other, arch=arch),
                        attention_dense_cache_key(base, arch=arch),
                    )
                    irs = {
                        lower_kernel_to_llvm(
                            ad.build_attention_dense(s, arch=arch), arch=arch
                        )
                        for s in (base, other)
                    }
                    self.assertEqual(len(irs), 1)
                    args = ad.attention_dense_runtime_args(other)
                    self.assertEqual(
                        {f: args[f] for f in variant},
                        variant,
                    )

    def test_dense_paged_launcher_rejects_kv_cache_shape_mismatch(self):
        """The launcher must reject a paged K/V cache whose shape disagrees with
        the spec that sizes the buffer-resource bound
        (num_kv_blocks*block_size*num_kv_heads*head_size). A too-small cache
        under a too-large ``num_kv_blocks`` sets an oversized hardware bound and lets
        a block-table entry drive an OOB read. Host-only: the shape check raises
        before any comgr compile / GPU launch, so no torch or GPU is required (only
        ``.shape`` is read pre-launch, so lightweight stand-ins suffice)."""
        from types import SimpleNamespace
        from unittest import mock

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            AttentionDenseSpec = dense_arch_spec_class(ad)
            run_attention_dense_torch = ad.run_attention_dense_torch
            with self.subTest(arch=arch):
                spec = AttentionDenseSpec(
                    batch=1,
                    seqlen_q=8192,
                    seqlen_kv=8192,
                    num_query_heads=32,
                    num_kv_heads=8,
                    head_size=128,
                    causal=True,
                    dtype="fp16",
                    sliding_window=4096,
                    block_n=64,
                    paged=True,
                    block_size=16,
                    num_kv_blocks=512,
                )
                want = (
                    spec.num_kv_blocks,
                    spec.block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                )
                wrong = (
                    256,
                    spec.block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                )  # 256 != 512
                qshape = (1, spec.seqlen_q, spec.num_query_heads, spec.head_size)
                q = SimpleNamespace(shape=qshape)
                out = SimpleNamespace(shape=qshape)
                block_tables = int32_table([list(range(512))])
                kv_lens = int32_table([spec.seqlen_kv])

                # Negative (K): fewer physical blocks than the spec claims -> reject.
                with self.assertRaises(ValueError) as ctx:
                    run_attention_dense_torch(
                        spec=spec,
                        q=q,
                        k=paged_cache(wrong),
                        v=paged_cache(want),
                        out=out,
                        scale=1.0,
                        block_tables=block_tables,
                        kv_lens=kv_lens,
                    )
                msg = str(ctx.exception)
                self.assertIn("paged k cache shape", msg)
                self.assertIn("(256,", msg)  # the offending shape is reported
                self.assertIn("OOB", msg)

                # A larger cache, or wider rows, than the spec's kernel arguments
                # describe would wrap the i32 cache bound.
                for larger in (
                    (1024,) + want[1:],
                    want[:2] + (spec.num_kv_heads + 1, spec.head_size),
                ):
                    with self.assertRaisesRegex(ValueError, "paged k cache shape"):
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=paged_cache(larger),
                            v=paged_cache(want),
                            out=out,
                            scale=1.0,
                            block_tables=block_tables,
                            kv_lens=kv_lens,
                        )

                # Negative (V): the same defect on the value cache is also caught.
                with self.assertRaises(ValueError):
                    run_attention_dense_torch(
                        spec=spec,
                        q=q,
                        k=paged_cache(want),
                        v=paged_cache(wrong),
                        out=out,
                        scale=1.0,
                        block_tables=block_tables,
                        kv_lens=kv_lens,
                    )

                # Positive control: MATCHING shapes pass the shape gate and reach
                # compile. Patch compile_kernel to a sentinel so the launcher stays
                # host-only (no comgr, no GPU) yet proves it did NOT raise our shape
                # ValueError. An empty launcher cache keeps a prior test from letting us
                # skip compile. validate_paged is off here to isolate the SHAPE gate
                # (block-table CONTENTS validation is covered by
                # test_..._validates_block_table_bounds).
                sentinel = RuntimeError("reached-compile")
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as ok_ctx:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=paged_cache(want),
                            v=paged_cache(want),
                            out=out,
                            scale=1.0,
                            block_tables=block_tables,
                            kv_lens=kv_lens,
                            validate_paged=False,
                        )
                    self.assertIs(ok_ctx.exception, sentinel)

    def test_dense_paged_launcher_takes_sinks(self):
        """A paged spec with sinks passes the launcher's host checks with a sink
        tensor and reaches compile; without one it is refused."""
        from unittest import mock

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            spec = dense_arch_spec_class(ad)(
                batch=1,
                seqlen_q=1024,
                seqlen_kv=1024,
                num_query_heads=32,
                num_kv_heads=8,
                head_size=128,
                causal=True,
                dtype="fp16",
                sliding_window=256,
                block_n=64,
                paged=True,
                block_size=16,
                num_kv_blocks=64,
                use_sinks=True,
            )
            qshape = (1, spec.seqlen_q, spec.num_query_heads, spec.head_size)
            cache = (spec.num_kv_blocks, spec.block_size, spec.num_kv_heads, 128)
            q = paged_cache(qshape)
            sinks = paged_cache((spec.num_query_heads,))
            kw = dict(
                spec=spec,
                q=q,
                k=paged_cache(cache),
                v=paged_cache(cache),
                out=q,
                scale=1.0,
                block_tables=int32_table([list(range(64))]),
                kv_lens=int32_table([spec.seqlen_kv]),
                validate_paged=False,
            )
            with self.subTest(arch=arch):
                with self.assertRaisesRegex(ValueError, "requires sinks"):
                    ad.run_attention_dense_torch(**kw)
                sentinel = RuntimeError("reached-compile")
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as ok_ctx:
                        ad.run_attention_dense_torch(sinks=sinks, **kw)
                    self.assertIs(ok_ctx.exception, sentinel)

    def test_dense_paged_launcher_rejects_malformed_block_metadata(self):
        """Inputs the kernel cannot read as laid out -- block_tables / kv_lens that are
        not [batch, >= pages] / [batch] int32 arrays on the K/V device, a strided K/V
        cache or a V cache off K's device -- are rejected from metadata alone, even
        with validate_paged=False; a validate_paged that is no bool is rejected too.
        Host-only: tensor stand-ins, the check raises before compile."""
        from types import SimpleNamespace

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            spec = dense_arch_spec_class(ad)(
                batch=1,
                seqlen_q=1024,
                seqlen_kv=1024,
                num_query_heads=16,
                num_kv_heads=4,
                head_size=128,
                causal=True,
                dtype="fp16",
                sliding_window=256,
                paged=True,
                block_size=16,
                num_kv_blocks=128,
            )
            q = SimpleNamespace(shape=(1, 1024, 16, 128))
            cache = paged_cache((128, 16, 4, 128))
            table, lens = [list(range(64))], [1024]
            i32 = int32_table
            for block_tables, kv_lens, k, error in (
                (i32([list(range(63))]), i32(lens), cache, "block_tables shape"),
                (i32(list(range(64))), i32(lens), cache, "block_tables shape"),
                (i32(table * 2), i32(lens), cache, "block_tables shape"),
                (i32(table), i32([]), cache, "kv_lens shape"),
                (i32(table), i32(lens * 2), cache, "kv_lens shape"),
                (
                    i32(table, dtype="i64"),
                    i32(lens),
                    cache,
                    "block_tables dtype",
                ),
                (i32(table), i32(lens, dtype="i64"), cache, "kv_lens dtype"),
                (i32(table, device=None), i32(lens), cache, "GPU array"),
                (i32(table, device=1), i32(lens), cache, "K/V device"),
                (i32(table), i32(lens, device=None), cache, "kv_lens must be a GPU"),
                (i32(table), i32(lens, device=1), cache, "kv_lens must be on the K/V"),
                (
                    i32(table),
                    i32(lens, inner_stride=2),
                    cache,
                    "kv_lens innermost stride",
                ),
                (i32(table, inner_stride=2), i32(lens), cache, "innermost stride"),
                (
                    i32(table, dtype="fp32"),
                    i32(lens),
                    cache,
                    "block_tables dtype",
                ),
                (
                    i32(table),
                    i32(lens),
                    paged_cache((128, 16, 4, 128), dtype="bf16"),
                    "cache dtype",
                ),
                (
                    i32(table),
                    i32(lens),
                    paged_cache((128, 16, 4, 128), contiguous=False),
                    "contiguous",
                ),
            ):
                with self.subTest(arch=arch, error=error):
                    with self.assertRaisesRegex(ValueError, error):
                        ad.run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=k,
                            out=q,
                            scale=1.0,
                            block_tables=block_tables,
                            kv_lens=kv_lens,
                            validate_paged=False,
                        )
            for v in (
                paged_cache((128, 16, 4, 128), device=None),
                paged_cache((128, 16, 4, 128), device=1),
            ):
                with self.subTest(arch=arch, v_device=v.device):
                    with self.assertRaisesRegex(
                        ValueError, "paged v cache must be a GPU array on the K device"
                    ):
                        ad.run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=cache,
                            v=v,
                            out=q,
                            scale=1.0,
                            block_tables=i32(table),
                            kv_lens=i32(lens),
                            validate_paged=False,
                        )
            for flag in (None, 0, 1, "no"):
                with self.subTest(arch=arch, validate_paged=flag):
                    message = bool_flag_refusal(
                        "validate_paged", flag, what="validate_paged_launch"
                    )
                    with self.assertRaisesRegex(ValueError, re.escape(message)):
                        ad.run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=cache,
                            v=cache,
                            out=q,
                            scale=1.0,
                            block_tables=i32(table),
                            kv_lens=i32(lens),
                            validate_paged=flag,
                        )

    def test_dense_paged_launcher_validates_block_table_bounds(self):
        """Gated CONTENTS check on paged block tables: an entry outside
        [0, num_kv_blocks) reads 0 via the bounds-checked cache SRD (silent wrong
        output), so validate_paged=True rejects it loudly, validate_paged=False
        skips it (sync-free hot path), and only DEREFERENCED pages are checked.
        Host-only: block_tables/kv_lens are plain Python lists (only ints + slicing
        are read), so no torch / GPU."""
        from types import SimpleNamespace
        from unittest import mock

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            AttentionDenseSpec = dense_arch_spec_class(ad)
            run_attention_dense_torch = ad.run_attention_dense_torch
            with self.subTest(arch=arch):
                spec = AttentionDenseSpec(
                    batch=1,
                    seqlen_q=256,
                    seqlen_kv=256,
                    num_query_heads=32,
                    num_kv_heads=8,
                    head_size=128,
                    causal=True,
                    dtype="fp16",
                    sliding_window=4096,
                    block_n=64,
                    paged=True,
                    block_size=64,
                    num_kv_blocks=512,
                )
                want = (
                    spec.num_kv_blocks,
                    spec.block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                )
                qshape = (1, spec.seqlen_q, spec.num_query_heads, spec.head_size)
                q = SimpleNamespace(shape=qshape)
                out = SimpleNamespace(shape=qshape)
                k = paged_cache(want)
                v = paged_cache(want)
                kv_lens = int32_table([256])  # == seqlen_kv -> 4 pages deref
                good_bt = int32_table([[0, 1, 2, 3]])  # all in [0, 512)
                bad_bt = int32_table([[0, 1, 600, 3]])  # 600 >= num_kv_blocks, USED
                sentinel = RuntimeError("reached-compile")

                # Negative (validate on, default): a used entry >= num_kv_blocks ->
                # reject loudly, before any compile / launch.
                with self.assertRaises(ValueError) as ctx:
                    run_attention_dense_torch(
                        spec=spec,
                        q=q,
                        k=k,
                        v=v,
                        out=out,
                        scale=1.0,
                        block_tables=bad_bt,
                        kv_lens=kv_lens,
                    )
                msg = str(ctx.exception)
                self.assertIn("600", msg)
                self.assertIn("num_kv_blocks=512", msg)

                # Only DEREFERENCED pages are checked: a bad id in a column BEYOND
                # n_pages (index >= ceil(256/64)=4) is never read, so it is ignored.
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as beyond:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=v,
                            out=out,
                            scale=1.0,
                            block_tables=int32_table([[0, 1, 2, 3, 600]]),
                            kv_lens=kv_lens,
                        )
                    self.assertIs(beyond.exception, sentinel)

                # Gate off: the bad table is skipped entirely -> reaches compile.
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as gated:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=v,
                            out=out,
                            scale=1.0,
                            block_tables=bad_bt,
                            kv_lens=kv_lens,
                            validate_paged=False,
                        )
                    self.assertIs(gated.exception, sentinel)

                # Positive (validate on, valid table): passes the gate -> reaches
                # compile.
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as ok:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=v,
                            out=out,
                            scale=1.0,
                            block_tables=good_bt,
                            kv_lens=kv_lens,
                        )
                    self.assertIs(ok.exception, sentinel)

    def test_dense_paged_launcher_validates_kv_len_contract(self):
        """Gated CONTENTS check: the kernel visits ALL compile-time seqlen_kv
        tiles but the page-bounds mask uses the runtime kv_len, so a kv_len
        shorter than seqlen_kv leaves uncovered tiles reading page 0 (the masked
        block-table default) -> silently wrong output. validate_paged=True
        enforces kv_lens[i] == seqlen_kv; validate_paged=False skips it (hot
        path). Host-only stand-ins, no torch / GPU."""
        from types import SimpleNamespace
        from unittest import mock

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            AttentionDenseSpec = dense_arch_spec_class(ad)
            run_attention_dense_torch = ad.run_attention_dense_torch
            with self.subTest(arch=arch):
                spec = AttentionDenseSpec(
                    batch=1,
                    seqlen_q=256,
                    seqlen_kv=256,
                    num_query_heads=32,
                    num_kv_heads=8,
                    head_size=128,
                    causal=True,
                    dtype="fp16",
                    sliding_window=4096,
                    block_n=64,
                    paged=True,
                    block_size=64,
                    num_kv_blocks=512,
                )
                want = (
                    spec.num_kv_blocks,
                    spec.block_size,
                    spec.num_kv_heads,
                    spec.head_size,
                )
                qshape = (1, spec.seqlen_q, spec.num_query_heads, spec.head_size)
                q = SimpleNamespace(shape=qshape)
                out = SimpleNamespace(shape=qshape)
                k = paged_cache(want)
                v = paged_cache(want)
                good_bt = int32_table([[0, 1, 2, 3]])
                sentinel = RuntimeError("reached-compile")

                # Negative (validate on, default): kv_len < seqlen_kv -> reject loudly.
                with self.assertRaises(ValueError) as ctx:
                    run_attention_dense_torch(
                        spec=spec,
                        q=q,
                        k=k,
                        v=v,
                        out=out,
                        scale=1.0,
                        block_tables=good_bt,
                        kv_lens=int32_table([128]),
                    )
                msg = str(ctx.exception)
                self.assertIn("kv_lens[0]=128", msg)
                self.assertIn("seqlen_kv=256", msg)

                # Gate off: the contract is not checked -> reaches compile.
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as gated:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=v,
                            out=out,
                            scale=1.0,
                            block_tables=good_bt,
                            kv_lens=int32_table([128]),
                            validate_paged=False,
                        )
                    self.assertIs(gated.exception, sentinel)

                # Positive (kv_len == seqlen_kv): passes the gate -> reaches compile.
                with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
                    "rocke.helpers.compile.compile_kernel", side_effect=sentinel
                ):
                    with self.assertRaises(RuntimeError) as ok:
                        run_attention_dense_torch(
                            spec=spec,
                            q=q,
                            k=k,
                            v=v,
                            out=out,
                            scale=1.0,
                            block_tables=good_bt,
                            kv_lens=int32_table([256]),
                        )
                    self.assertIs(ok.exception, sentinel)

    def test_padded_table_stride_bounds_and_negative_page_id(self):
        from kernels.common._attention_dense_paged import validate_paged_launch
        from rocke.tests.host_arrays import HostArray

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            spec = dense_arch_spec_class(ad)(
                batch=1,
                seqlen_q=256,
                seqlen_kv=64,
                num_query_heads=4,
                num_kv_heads=2,
                head_size=128,
                dtype="fp16",
                causal=True,
                block_n=64,
                paged=True,
                block_size=16,
                num_kv_blocks=16,
            )
            cache = paged_cache((16, 16, 2, 128))
            lengths = int32_table([64])
            # Six columns include padding beyond the four live pages.
            values = [[0, 1, 2, 3, 99, 99]]
            for stride in (5, 1 << 31):
                with self.subTest(arch=arch, stride=stride):
                    table = HostArray((1, 6), "i32", values=values, strides=(stride, 1))
                    with self.assertRaisesRegex(
                        ValueError,
                        (
                            "row stride .* must be non-overlapping"
                            if stride == 5
                            else "row stride .* does not fit int32"
                        ),
                    ):
                        validate_paged_launch(spec, cache, cache, table, lengths, True)
            with self.subTest(arch=arch, page=-1):
                table = int32_table([[0, 1, -1, 3, 99, 99]])
                with self.assertRaisesRegex(ValueError, "physical block id -1 outside"):
                    validate_paged_launch(spec, cache, cache, table, lengths, True)

    def test_longer_kv_length_is_refused_before_launch(self):
        from kernels.common._attention_dense_paged import validate_paged_launch

        for arch in ("gfx942", "gfx950"):
            ad = importlib.import_module(f"kernels.{arch}.attention_dense")
            spec = dense_arch_spec_class(ad)(
                batch=1,
                seqlen_q=256,
                seqlen_kv=64,
                num_query_heads=4,
                num_kv_heads=2,
                head_size=128,
                dtype="fp16",
                causal=True,
                block_n=64,
                paged=True,
                block_size=16,
                num_kv_blocks=16,
            )
            cache = paged_cache((16, 16, 2, 128))
            with self.subTest(arch=arch):
                with self.assertRaises(ValueError) as refusal:
                    validate_paged_launch(
                        spec,
                        cache,
                        cache,
                        int32_table([[0, 1, 2, 3]]),
                        int32_table([65]),
                        True,
                    )
                self.assertIn("kv_lens[0]=65 != seqlen_kv=64", str(refusal.exception))
                self.assertIn("mismatched kv_len", str(refusal.exception))
                self.assertIn("drops keys", str(refusal.exception))


# (head_size, block_m, block_n, block_size, KV tiles): two KV heads under four query
# heads at every case. A page is ROWS_PER_WAVE = block_n / (block_m / 32) keys or more
# and holds whole tiles, so the cases put a tile across several pages (block_size
# below block_n) and a tile in one page (block_size == block_n), at head sizes 64 (two
# rows per DMA issue) and 128 (one row).
_PAGED_KV_CASES = (
    (64, 128, 64, 16, 2),
    (64, 128, 128, 32, 2),
    (64, 128, 32, 16, 3),
    (128, 128, 64, 64, 2),
    (128, 256, 64, 16, 2),
)
_KV_LOADS = ("tile.async_buffer_load_lds_addr", "tile.buffer_load_vN")
# The pointer moves that place a K/V descriptor (byte offsets).
_POINTER_MOVES = ("tile.global_ptr_add", "tile.global_ptr_offset")
_TABLE_PAD = 3  # block_table_stride beyond the live pages; the pad is poisoned
_POISON = 0x7FFF_0000


class _TableThread(IntegerThread):
    """An :class:`IntegerThread` that also reads the i32 tables (``block_tables``,
    ``kv_lens``) the paged addressing loads from; ``params`` holds them as lists."""

    def _compute(self, v, tid):
        op = v.op
        if op is not None and op.name == "memref.global_load_typed":
            table, index = op.operands
            assert table.op is None, f"a table load reaches {table.op.name}"
            return self._params[table.name][self.value(index, tid)]
        return super()._compute(v, tid)


def _paged_kv_spec(ad, head_size, block_m, block_n, block_size, tiles, paged):
    n_pages = tiles * block_n // block_size
    fields = {
        "batch": 1,
        "seqlen_q": block_m,
        "seqlen_kv": tiles * block_n,
        "num_query_heads": 4,
        "num_kv_heads": 2,
        "head_size": head_size,
        "causal": True,
        "dtype": "bf16",
        "block_m": block_m,
        "block_n": block_n,
    }
    if paged:
        fields.update(paged=True, block_size=block_size, num_kv_blocks=n_pages)
    spec = dense_arch_spec_class(ad)(**fields)
    ok, why = ad.supports_attention_dense(spec)
    assert ok, why
    return spec


def _paged_kv_kernel(ad, arch, spec, engine):
    if engine == "python":
        return ad.build_attention_dense(spec, arch=arch)
    native = import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
    serialize = getattr(native, f"{arch}_attention_dense_serialize_ir")
    return parse(serialize(dataclasses.asdict(spec), arch))


def _kv_loads(ad, arch, spec, kernel, table):
    """``{thread id: Counter of (tensor, loop iterations, LDS slot, byte offset)}``
    over the K and V DMA loads of ``kernel``, for every workgroup of ``spec``'s launch
    and four lanes of every wave (every lane on gfx942). ``table`` is the page map of
    a paged spec (None for a contiguous one). The loads are the K/V LDS DMA issues and
    the K/V ``tile.buffer_load_vN`` (the flat gfx942 D128 CFVST body reads V into
    registers). The LDS slot is 0 on gfx942, whose flat and paged bodies lay V out
    differently in LDS."""
    params = {f"%{k}": v for k, v in ad.attention_dense_runtime_args(spec).items()}
    if table is not None:
        pages = spec.seqlen_kv // spec.block_size
        params["%block_tables"] = [*table, *[_POISON] * _TABLE_PAD]
        params["%block_table_stride"] = pages + _TABLE_PAD
        params["%kv_lens"] = [spec.seqlen_kv]
    threads = ad.attention_dense_block(spec)[0]
    lanes = range(WAVE_LANES) if arch == "gfx942" else (0, 1, 33, 63)
    tids = [w + lane for w in range(0, threads, WAVE_LANES) for lane in lanes]
    grid = ad.attention_dense_grid(spec)
    walk = path_walk(
        lambda op: op.name in _KV_LOADS
        and op.operands[0].op.name == "tile.buffer_rsrc",
        "a K/V load",
    )
    seen = {tid: collections.Counter() for tid in tids}
    for x in range(grid[0]):
        for y in range(grid[1]):
            for z in range(grid[2]):
                for tid in tids:

                    def visit(op, thread, loops, tally=seen[tid]):
                        rsrc, *lds, voffset, soffset = op.operands
                        # The descriptor's base: the K/V parameter, moved by the
                        # bytes a head or slab pointer move adds.
                        pointer, offset = rsrc.op.operands[0], 0
                        while pointer.op is not None:
                            assert pointer.op.name in _POINTER_MOVES, pointer.op.name
                            pointer, moved_by = pointer.op.operands[:2]
                            offset += thread.value(moved_by)
                        tensor = pointer.name
                        slot = 0
                        while (
                            arch == "gfx950" and lds[0].op.name == "tile.smem_ptr_add"
                        ):
                            lds[0], moved_by = lds[0].op.operands
                            slot += thread.value(moved_by)
                        offset += thread.value(voffset) + thread.value(soffset)
                        iterations = tuple(i for _, i in loops)
                        if arch == "gfx942":
                            # CFVST and DMA split each row across lanes differently.
                            # Compare the byte address of every element they load,
                            # expanding the real instruction width, not just row ids.
                            for byte in range(
                                0, 4 * op.attrs["dwords"], spec.kv_elem_bytes
                            ):
                                tally[(tensor, iterations, slot, offset + byte)] += 1
                        else:
                            tally[(tensor, iterations, slot, offset)] += 1

                    walk(kernel.body, _TableThread(params, (x, y, z), tid), visit)
    return seen


def _as_group_bytes(loads_by_thread):
    """Element byte addresses reached by the whole workgroup, independent of the
    lane partition or repeated loads used by its CFVST and DMA implementations."""
    accesses = {
        (tensor, iterations, 0, offset)
        for loads in loads_by_thread.values()
        for tensor, iterations, _slot, offset in loads
    }
    return {0: collections.Counter(accesses)}


class TestDensePagedKvAddressing(unittest.TestCase):
    """gfx942 and gfx950 paged K/V DMA addressing against the contiguous
    ``[token, Hkv, D]`` body.

    No GPU runner compares the paged addresses with the contiguous ones, so the check
    walks the IR of the contiguous body and of the paged body, per lane, and
    compares what each K/V DMA load reads: tensor, loop iteration, byte offset and,
    on gfx950, LDS slot (gfx942 lays V out differently in the flat and paged bodies).
    With the identity page map the cache *is* the contiguous tensor, so the two
    bodies must read the same bytes; a wrong page-lookup shift, row modulo or block
    base moves a row and the counters differ. With a permuted page map, a load of the
    contiguous byte ``c`` must read ``table[c // page_bytes] * page_bytes + c %
    page_bytes`` of the cache; the prefetch of the tile past the last one is past the
    live pages, where the kernel reads block 0. Both engines: the native kernels come
    from ``rocke_library_engine``."""

    def _check(self, arch, engine, permute, cases=_PAGED_KV_CASES):
        if engine == "cpp":  # skip the whole item, not each case
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        ad = importlib.import_module(f"kernels.{arch}.attention_dense")
        for head_size, block_m, block_n, block_size, tiles in cases:
            case = (head_size, block_m, block_n, block_size)
            with self.subTest(arch=arch, engine=engine, permute=permute, case=case):
                args = (ad, head_size, block_m, block_n, block_size, tiles)
                paged = _paged_kv_spec(*args, True)
                flat = _paged_kv_spec(*args, False)
                n_pages = paged.num_kv_blocks
                table = list(range(n_pages))
                if permute:
                    table.reverse()
                kernel = _paged_kv_kernel(ad, arch, paged, engine)
                got = _kv_loads(ad, arch, paged, kernel, table)
                kernel = _paged_kv_kernel(ad, arch, flat, engine)
                want = _kv_loads(ad, arch, flat, kernel, None)
                page_bytes = (
                    block_size * paged.num_kv_heads * head_size * paged.kv_elem_bytes
                )
                expected = {
                    tid: collections.Counter(
                        {
                            (
                                tensor,
                                iterations,
                                slot,
                                # A page past the live ones (the last iteration's
                                # prefetch of the next tile) reads block 0.
                                (table + [0])[min(offset // page_bytes, n_pages)]
                                * page_bytes
                                + offset % page_bytes,
                            ): count
                            for (
                                tensor,
                                iterations,
                                slot,
                                offset,
                            ), count in loads.items()
                        }
                    )
                    for tid, loads in want.items()
                }
                if arch == "gfx942":
                    got, expected = (_as_group_bytes(x) for x in (got, expected))
                for tid, accesses in expected.items():
                    self.assertEqual({t for t, *_ in accesses}, {"%k_ptr", "%v_ptr"})
                    self.assertEqual(
                        got[tid],
                        accesses,
                        f"thread {tid}: a paged K/V load differs from the contiguous "
                        "one under the page map",
                    )
                # Non-vacuity: the compared loads reach the end of the keys the query
                # block can see (the whole cache under a permuted map, whose first page
                # sits last) and stay inside the cache, so a walk that visited only
                # the first rows (or none) cannot pass. The walked lanes are 0, 1, 33,
                # 63 of each wave on gfx950: a lane-dependent column swizzle that
                # lands past the cache only for another lane is not seen there
                # (gfx942 walks every lane).
                cache_bytes = n_pages * page_bytes
                row_bytes = paged.num_kv_heads * head_size * paged.kv_elem_bytes
                # Top-left causal, one query block: keys [0, block_m) are visible.
                visible_bytes = min(block_m, paged.seqlen_kv) * row_bytes
                for tensor in ("%k_ptr", "%v_ptr"):
                    reached = max(
                        offset
                        for loads in got.values()
                        for (name, _, _, offset) in loads
                        if name == tensor
                    )
                    self.assertGreaterEqual(reached, visible_bytes - row_bytes)
                    self.assertLess(reached, cache_bytes)
                    if permute:
                        self.assertGreaterEqual(reached, cache_bytes - page_bytes)

    # gfx942 walks every lane of every wave, so its cases are split to stay within the
    # per-item time limit.
    def test_identity_page_map_reads_the_contiguous_bytes_gfx942_python_a(self):
        self._check("gfx942", "python", False, _PAGED_KV_CASES[:3])

    def test_identity_page_map_reads_the_contiguous_bytes_gfx942_python_b(self):
        self._check("gfx942", "python", False, _PAGED_KV_CASES[3:])

    def test_identity_page_map_reads_the_contiguous_bytes_gfx942_cpp_a(self):
        self._check("gfx942", "cpp", False, _PAGED_KV_CASES[:3])

    def test_identity_page_map_reads_the_contiguous_bytes_gfx942_cpp_b(self):
        self._check("gfx942", "cpp", False, _PAGED_KV_CASES[3:])

    def test_identity_page_map_reads_the_contiguous_bytes_gfx950_python(self):
        self._check("gfx950", "python", False)

    def test_identity_page_map_reads_the_contiguous_bytes_gfx950_cpp(self):
        self._check("gfx950", "cpp", False)

    def test_permuted_page_map_reads_the_remapped_pages_gfx942_python_a(self):
        self._check("gfx942", "python", True, _PAGED_KV_CASES[:3])

    def test_permuted_page_map_reads_the_remapped_pages_gfx942_python_b(self):
        self._check("gfx942", "python", True, _PAGED_KV_CASES[3:])

    def test_permuted_page_map_reads_the_remapped_pages_gfx942_cpp_a(self):
        self._check("gfx942", "cpp", True, _PAGED_KV_CASES[:3])

    def test_permuted_page_map_reads_the_remapped_pages_gfx942_cpp_b(self):
        self._check("gfx942", "cpp", True, _PAGED_KV_CASES[3:])

    def test_permuted_page_map_reads_the_remapped_pages_gfx950_python(self):
        self._check("gfx950", "python", True)

    def test_permuted_page_map_reads_the_remapped_pages_gfx950_cpp(self):
        self._check("gfx950", "cpp", True)

    def _check_lds_offsets(self, engine):
        if engine == "cpp":  # skip the whole item, not each specimen
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        from rocke.core.ir import I32

        ad = importlib.import_module("kernels.gfx942.attention_dense")
        base = dict(
            batch=1,
            seqlen_q=256,
            seqlen_kv=512,
            num_query_heads=4,
            num_kv_heads=2,
            head_size=128,
            dtype="bf16",
            causal=True,
            block_m=256,
            block_n=32,
        )

        def make(**overrides):
            return dense_arch_spec_class(ad)(**{**base, **overrides})

        specimens = []
        # Largest admitted BN for each head size, without padding consuming its budget.
        for head in (64, 128):
            admitted = [
                make(head_size=head, block_n=n, lds_row_pad=0, lds_k_group_pad=0)
                for n in (32, 64, 128, 256)
            ]
            specimens.append(
                max(
                    (s for s in admitted if ad.supports_attention_dense(s)[0]),
                    key=lambda s: s.block_n,
                )
            )
        # Largest admitted row/group pads. The next pad must hit the LDS-capacity gate.
        for field, head in (("lds_row_pad", 128), ("lds_k_group_pad", 64)):
            largest = make(head_size=head, **{field: 0})
            for pad in range(8, 65544, 8):
                candidate = make(head_size=head, **{field: pad})
                ok, why = ad.supports_attention_dense(candidate)
                if not ok:
                    self.assertIn("LDS capacity", why)
                    break
                largest = candidate
            else:
                self.fail("LDS admission did not bound the padding")
            specimens.append(largest)
        specimens.append(
            make(block_n=64, persistent=True, num_persistent=8, lds_num_buffers=2)
        )

        for spec in specimens:
            with self.subTest(
                engine=engine,
                head=spec.head_size,
                block_n=spec.block_n,
                row_pad=spec.lds_row_pad,
                group_pad=spec.lds_k_group_pad,
                buffers=spec.lds_num_buffers,
            ):
                self.assertTrue(ad.supports_attention_dense(spec)[0])
                kernel = _paged_kv_kernel(ad, "gfx942", spec, engine)
                params = {
                    "%" + k: v for k, v in ad.attention_dense_runtime_args(spec).items()
                }
                limit = ad._lds_bytes(spec)
                visited = []  # every i32 offset seen before it is widened

                def inspect(value, thread, seen):
                    op = value.op
                    if op is None or id(value) in seen:
                        return
                    seen.add(id(value))
                    if op.name == "arith.zext" and op.operands[0].type == I32:
                        raw = thread.value(op.operands[0])
                        self.assertGreaterEqual(raw, 0)
                        self.assertLess(raw, 1 << 31)
                        self.assertLess(raw, limit)
                        visited.append(raw)
                    for operand in op.operands:
                        inspect(operand, thread, seen)

                def visit(op, thread, loops):
                    inspect(op.operands[1], thread, set())

                walk = path_walk(
                    lambda op: op.name == "tile.smem_ptr_add", "an LDS offset"
                )
                # Every lane of every wave: an offset can be a function of the lane
                # that is not monotonic (a swizzle), so the extremes lanes 0 and 63
                # would not bound it.
                for tid in range(ad.attention_dense_block(spec)[0]):
                    walk(kernel.body, IntegerThread(params, (0, 0, 0), tid), visit)
                # Non-vacuity: offsets were seen, and the largest is a real fraction of
                # the budget (not a walk that visited only the zero bases).
                self.assertTrue(visited, "no widened LDS offset was visited")
                self.assertGreater(max(visited), limit // 4)

    def test_gfx942_lds_offsets_fit_i32_before_widening_python(self):
        self._check_lds_offsets("python")

    def test_gfx942_lds_offsets_fit_i32_before_widening_cpp(self):
        self._check_lds_offsets("cpp")


class _RecordingTableThread(IntegerThread):
    """An :class:`IntegerThread` that reads the i32 tables of ``params`` (lists) and
    records every ``(table, index)`` it loads."""

    def __init__(self, params, block, tid):
        super().__init__(params, block, tid)
        self.loads = []

    def _compute(self, v, tid):
        op = v.op
        if op is not None and op.name == "memref.global_load_typed":
            table, index = op.operands
            at = self.value(index, tid)
            self.loads.append((table.name, at))
            return self._params[table.name][at]
        return super()._compute(v, tid)


class TestPagedPageTableHelpers(unittest.TestCase):
    """The page-table lookup helpers the dense kernels share, emitted standalone.

    A wrong row term (``seq * pages`` for a padded table, a missing ``seq``) shows
    only with several sequences and a padded table. The helpers are emitted here on
    their own, as the kernels emit them (``paged_seq_setup`` then
    ``paged_wave_row_base``), and run for two sequences of different lengths over a
    table whose rows are padded to a stride wider than the live pages and whose
    padding is poisoned."""

    def test_row_base_is_the_table_entry_of_sequence_and_page(self):
        from rocke.core.ir import I32, IRBuilder

        from kernels.common._attention_dense_paged import (
            declare_paged_params,
            paged_seq_setup,
            paged_wave_row_base,
        )

        for block_size in (16, 32):
            with self.subTest(block_size=block_size):
                b = IRBuilder("paged_table_probe")
                block_tables, kv_lens, stride = declare_paged_params(b)
                seq = b.param("seq", I32)
                key0 = b.param("key0", I32)
                seq_base, n_pages, kv_len = paged_seq_setup(
                    b, seq, kv_lens, stride, block_size
                )
                row_base = paged_wave_row_base(
                    b, block_tables, seq_base, n_pages, key0, block_size
                )
                # Live block ids per sequence; sequence 1 is longer, and a partial
                # last page of sequence 0 still counts as a page.
                live = [[7, 2, 9], [4, 11, 0, 6, 13]]
                lengths = [2 * block_size + 1, 5 * block_size]
                table_stride = max(map(len, live)) + 3
                flat = [
                    entry
                    for row in live
                    for entry in [*row, *[_POISON] * (table_stride - len(row))]
                ]
                visited = []
                for s, row in enumerate(live):
                    for page in range(table_stride):
                        for offset in (0, block_size - 1):
                            thread = _RecordingTableThread(
                                {
                                    "%block_tables": flat,
                                    "%kv_lens": lengths,
                                    "%block_table_stride": table_stride,
                                    "%seq": s,
                                    "%key0": page * block_size + offset,
                                },
                                (0, 0, 0),
                                0,
                            )
                            where = f"sequence {s}, page {page}, offset {offset}"
                            self.assertEqual(
                                thread.value(seq_base), s * table_stride, where
                            )
                            self.assertEqual(thread.value(n_pages), len(row), where)
                            self.assertEqual(thread.value(kv_len), lengths[s], where)
                            got = thread.value(row_base)
                            if page < len(row):
                                self.assertEqual(got, row[page] * block_size, where)
                                self.assertIn(
                                    ("%block_tables", s * table_stride + page),
                                    thread.loads,
                                    where,
                                )
                                visited.append(s * table_stride + page)
                            else:
                                # Past the live pages: block 0, never the poison.
                                self.assertEqual(got, 0, where)
                            self.assertIn(("%kv_lens", s), thread.loads, where)
                # Non-vacuity: every live entry of the longest row was read, and the
                # largest index read is that row's last live entry, still before the
                # poisoned padding of the table.
                self.assertEqual(
                    max(visited), table_stride + len(live[1]) - 1, "last live entry"
                )
                self.assertLess(max(visited), len(flat) - 3)
                self.assertEqual(len(set(visited)), sum(map(len, live)))


_ELEM_BYTES = {"bf16": 2, "f16": 2, "f32": 4}
_G942_ACCESSES = (
    "memref.global_load_vN",
    "memref.global_load_typed",
    "memref.global_store_vN",
)
_G942_TENSORS = {"%q_ptr": "q", "%o_ptr": "o", "%additive_bias_ptr": "bias"}
# (head size, block_m, block_n) of the tiles the packed bodies are checked at: head
# size 64 and 128, 2, 4 and 8 waves, and a tile narrower and wider than the wave.
_G942_TILES = (
    (64, 64, 32),
    (64, 128, 64),
    (64, 256, 128),
    (128, 64, 64),
    (128, 128, 64),
    (128, 256, 32),
)
_G942_PIPELINE_TILES = ((128, 64, 64), (128, 128, 64), (128, 256, 64))
_G942_BIAS_STRIDES = ("batch", "head", "sq")


def _g942_spec(ad, head_size, block_m, block_n, **fields):
    """A one-query-block, two-KV-tile, two-query-head spec of one KV head (batch 2
    unless a paged spec): batch, head, tile and row offsets all show."""
    base = {
        "batch": 2,
        "seqlen_q": block_m,
        "seqlen_kv": 2 * block_n,
        "num_query_heads": 2,
        "num_kv_heads": 1,
        "head_size": head_size,
        "causal": True,
        "dtype": "bf16",
        "block_m": block_m,
        "block_n": block_n,
    }
    spec = dense_arch_spec_class(ad)(**{**base, **fields})
    ok, why = ad.supports_attention_dense(spec)
    assert ok, why
    return spec


def _g942_twins(ad, head_size, block_m, block_n, packed_fields, twin_fields):
    """``(packed-addressing spec, strided twin)`` of one tile: the twin is built from
    ``twin_fields`` (the packed fields without the packed-addressing feature) and
    reads the 12 stride kernel arguments the packed body ignores."""
    packed = _g942_spec(ad, head_size, block_m, block_n, **packed_fields)
    twin = _g942_spec(ad, head_size, block_m, block_n, **twin_fields)
    assert not ad.body_serves_strides(packed), "the body is not packed-addressed"
    assert ad.body_serves_strides(twin), "the twin does not read the strides"
    return packed, twin


def _g942_bias_strides(spec):
    """Padded, non-packed ``(batch, head, sq)`` element strides of an additive bias:
    no two elements alias, and the padding is never an element."""
    sq_stride = spec.seqlen_kv + 3
    head_stride = spec.seqlen_q * sq_stride + 5
    return {
        "batch": spec.num_query_heads * head_stride + 7,
        "head": head_stride,
        "sq": sq_stride,
    }


def _g942_accesses(ad, spec, kernel, bias_strides=None, audit=None):
    """``{thread id: Counter of (tensor, byte offset)}`` over every element the Q
    loads, O stores and additive-bias loads of ``kernel`` reach, for every thread of
    every workgroup of ``spec``'s launch. The offset is the bytes the pointer is
    moved by, plus the element index scaled by the element size, plus the element's
    place in a vector access. ``audit`` (a :class:`_BiasIndexAudit`) also checks the
    integers under every bias load."""
    params = {f"%{k}": v for k, v in ad.attention_dense_runtime_args(spec).items()}
    if spec.use_additive_bias:
        for axis, stride in (bias_strides or _g942_bias_strides(spec)).items():
            params[f"%additive_bias_{axis}_stride"] = stride

    def target(op):
        pointer = op.operands[0]
        while pointer.op is not None and pointer.op.name in _POINTER_MOVES:
            pointer = pointer.op.operands[0]
        return pointer.op is None and pointer.name in _G942_TENSORS

    walk = path_walk(
        lambda op: op.name in _G942_ACCESSES and target(op),
        "a Q/O/bias access",
    )
    threads = ad.attention_dense_block(spec)[0]
    grid = ad.attention_dense_grid(spec)
    seen = {tid: collections.Counter() for tid in range(threads)}
    for x in range(grid[0]):
        for y in range(grid[1]):
            for z in range(grid[2]):
                for tid in range(threads):
                    check = audit.thread_check() if audit else None

                    def visit(op, thread, loops, tally=seen[tid], check=check, tid=tid):
                        pointer, offset = op.operands[0], 0
                        while pointer.op is not None:
                            pointer, moved_by = pointer.op.operands[:2]
                            offset += thread.value(moved_by)
                        size = _ELEM_BYTES[op.attrs["elem_type"]]
                        if check and _G942_TENSORS[pointer.name] == "bias":
                            check(op, thread, tid, loops)
                        offset += size * thread.value(op.operands[1])
                        for lane in range(op.attrs.get("vec", 1)):
                            tally[
                                (_G942_TENSORS[pointer.name], offset + lane * size)
                            ] += 1

                    walk(kernel.body, IntegerThread(params, (x, y, z), tid), visit)
    return seen


_I32_MAX = 2**31 - 1


def _g942_bias_strides_at_limit(spec):
    """``(batch, head, sq)`` bias strides, nonaliasing as :func:`_g942_bias_strides`
    but for the batch stride, which is the largest that puts the last element of the
    bias at index ``2**31 - 1``. The head stride is nudged by at most ``batch - 2``
    elements so the batch stride is an integer."""
    strides = _g942_bias_strides(spec)
    sq_stride = strides["sq"]
    tail = spec.seqlen_kv - 1 + (spec.seqlen_q - 1) * sq_stride
    for nudge in range(spec.batch - 1):
        head_stride = strides["head"] + nudge
        room = _I32_MAX - tail - (spec.num_query_heads - 1) * head_stride
        if room % (spec.batch - 1) == 0:
            return {
                "batch": room // (spec.batch - 1),
                "head": head_stride,
                "sq": sq_stride,
            }
    raise AssertionError("no head stride makes the last bias element INT32_MAX")


class _BiasIndexAudit:
    """Checks, per bias load of a walked thread, the integers under its address:
    every i32 ``add``/``mul`` has operands and a result inside the i32 range (the
    walk computes in unbounded integers, so a wrap shows as a value outside it), and
    every ``zext`` takes a non-negative i32 and returns it unchanged. ``stats``
    keeps what was checked, so a test can tell the check was not vacuous."""

    def __init__(self):
        self.stats = {"i32_ops": 0, "zext": 0, "max_i32": 0, "max_zext": 0}

    def thread_check(self):
        """A ``check(op, thread, tid, loops)`` for one thread's run; it keeps what it
        has checked, per loop iteration, so shared row and tile math runs once."""
        done = set()
        stats = self.stats

        def under(value, thread, tid, loops):
            key = (id(value), tid, loops)
            if value.op is None or key in done:
                return
            done.add(key)
            op = value.op
            if op.name in ("arith.add", "arith.mul") and value.type.name == "i32":
                a, b = (thread.value(o, tid) for o in op.operands)
                result = thread.value(value, tid)
                for n in (a, b, result):
                    assert (
                        -(2**31) <= n <= _I32_MAX
                    ), f"{op.name} wraps in i32: {a}, {b} -> {result}"
                stats["i32_ops"] += 1
                stats["max_i32"] = max(stats["max_i32"], result)
            elif op.name == "arith.zext":
                source = thread.value(op.operands[0], tid)
                assert 0 <= source <= _I32_MAX, f"zext of {source}"
                assert thread.value(value, tid) == source, "zext moved the index"
                stats["zext"] += 1
                stats["max_zext"] = max(stats["max_zext"], source)
            if op.name == "tile.readfirstlane":
                tid = tid - tid % WAVE_LANES
            for operand in op.operands:
                under(operand, thread, tid, loops)

        def check(op, thread, tid, loops):
            for operand in op.operands:
                under(operand, thread, tid, tuple(loops))

        return check


def _g942_tensor_bytes(per_thread, tensor):
    return {at for tally in per_thread.values() for t, at in tally if t == tensor}


class TestGfx942PackedBodyAddressing(unittest.TestCase):
    """gfx942 Q and O (and additive-bias) byte addresses of the bodies that address
    packed ``[B, S, H, D]`` tensors and ignore the 12 stride kernel arguments: the
    paged body, the additive-bias bodies, and the opt-in KDB/VPF pipeline
    (``_reads_dense_strides``). No GPU runner reads these addresses back, so the IR
    is walked per thread, over every lane of every wave and every workgroup, with
    :mod:`_dense_ir_integer_walk`.

    Two independent checks per tile. (1) Each packed body must read every Q byte and
    write every O byte of the tensors once launched (coverage against the tensor
    size), and each thread must reach the multiset of bytes its strided twin (same tile
    and grid, no packed-addressing feature, at the packed strides) does. (2) The bias
    loads must reach exactly the elements ``batch * batch_stride + head *
    head_stride + row * sq_stride + key`` of a padded, non-packed bias (strides
    chosen so that two elements never alias), which a swapped or dropped stride moves.
    Both engines: the native kernels come from ``rocke_library_engine``. A paged
    spec cannot have a batch above 1, so the paged body's batch term is checked on
    :class:`TestPagedPageTableHelpers`, not here; and the K/V half of the paged body
    is :class:`TestDensePagedKvAddressing`."""

    def _compare(self, engine, tiles, fields):
        """``fields(tile)`` is ``(packed body fields, strided twin fields)``."""
        if engine == "cpp":  # skip the whole item, not each tile
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        ad = importlib.import_module("kernels.gfx942.attention_dense")
        for tile in tiles:
            head_size, block_m, block_n = tile
            packed_fields, twin_fields = fields(tile)
            with self.subTest(engine=engine, tile=tile, **packed_fields):
                packed, twin = _g942_twins(
                    ad, head_size, block_m, block_n, packed_fields, twin_fields
                )
                got = _g942_accesses(
                    ad, packed, _paged_kv_kernel(ad, "gfx942", packed, engine)
                )
                want = _g942_accesses(
                    ad, twin, _paged_kv_kernel(ad, "gfx942", twin, engine)
                )
                elems = (
                    packed.batch * packed.seqlen_q * packed.num_query_heads * head_size
                )
                whole = {2 * i for i in range(elems)}
                for tensor in ("q", "o"):
                    # Coverage against the tensor size, so the twin and the packed
                    # body cannot both be wrong the same way: the observed bytes are
                    # exactly the elements of the packed tensor.
                    self.assertEqual(
                        _g942_tensor_bytes(got, tensor), whole, f"{tensor} bytes"
                    )
                for tid, tally in want.items():
                    keep = lambda c: {k: n for k, n in c.items() if k[0] != "bias"}
                    self.assertEqual(
                        keep(got[tid]),
                        keep(tally),
                        f"thread {tid} (wave {tid // WAVE_LANES}, lane "
                        f"{tid % WAVE_LANES}): the packed body and its strided twin "
                        "reach different Q/O bytes",
                    )

    def _bias_reach(self, ad, spec, engine, strides, audit=None):
        """The bias elements the loads of ``spec``'s kernel reach are exactly
        ``batch * batch_stride + head * head_stride + row * sq_stride + key`` over
        every element of the ``[B, Hq, Sq, Skv]`` bias. ``audit`` is passed on to
        :func:`_g942_accesses`."""
        got = _g942_accesses(
            ad,
            spec,
            _paged_kv_kernel(ad, "gfx942", spec, engine),
            strides,
            audit,
        )
        skv, sq, hq = spec.seqlen_kv, spec.seqlen_q, spec.num_query_heads
        want = {
            4 * (b * strides["batch"] + h * strides["head"] + q * strides["sq"] + k)
            for b in range(spec.batch)
            for h in range(hq)
            for q in range(sq)
            for k in range(skv)
        }
        reached = _g942_tensor_bytes(got, "bias")
        self.assertTrue(reached, "no bias load was visited")
        self.assertEqual(max(reached), max(want), "last bias element")
        self.assertEqual(reached, want)

    def _bias_spec(self, ad, tile, fields):
        # Three sequences against two query heads: with two of each, a bias
        # addressed with its batch and head strides swapped would read the
        # same set of elements as a correct one.
        head_size, block_m, block_n = tile
        return _g942_spec(
            ad,
            head_size,
            block_m,
            block_n,
            use_additive_bias=True,
            causal=False,
            **{"batch": 3, **fields},
        )

    def _assert_strides_do_not_alias(self, spec, strides):
        """No two elements of the bias share an index, for the strides of ``spec``'s
        geometry: each axis steps past everything the axes inside it span."""
        self.assertGreaterEqual(strides["sq"], spec.seqlen_kv, "sq stride aliases keys")
        self.assertGreaterEqual(
            strides["head"], spec.seqlen_q * strides["sq"], "head stride aliases rows"
        )
        self.assertGreaterEqual(
            strides["batch"],
            spec.num_query_heads * strides["head"],
            "batch stride aliases heads",
        )

    def _bias(self, engine, tiles, fields, strides=None):
        if engine == "cpp":
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        ad = importlib.import_module("kernels.gfx942.attention_dense")
        for tile in tiles:
            with self.subTest(engine=engine, tile=tile, **fields):
                spec = self._bias_spec(ad, tile, fields)
                # A fresh local per tile: the strides follow each geometry, and
                # one tile's never carry over to the next.
                tile_strides = strides
                if tile_strides is None:
                    tile_strides = _g942_bias_strides(spec)
                    self._assert_strides_do_not_alias(spec, tile_strides)
                self._bias_reach(ad, spec, engine, tile_strides)

    def _bias_index_limit(self, engine, tile, fields):
        """The bias index math of the real kernel at the i32 boundary: the strides
        put the last element of the bias at index INT32_MAX (the largest a launch
        may read, ``check_additive_bias_reach``), no tensor is allocated, and for
        every thread the walk evaluates, in unbounded integers, each i32 add and
        mul under a bias load's address (operands and results) and each
        zero-extension of it, so a wrapped i32 or a negative index the zext would
        send 4 GiB away fails here. The elements reached are those of the stride
        formula, constant-offset (x4) loads and their lanes included."""
        if engine == "cpp":
            import_or_skip_until("rocke_library_engine", BUILD_VARIANT)
        ad = importlib.import_module("kernels.gfx942.attention_dense")
        spec = self._bias_spec(ad, tile, fields)
        strides = _g942_bias_strides_at_limit(spec)
        self._assert_strides_do_not_alias(spec, strides)
        last = (
            (spec.batch - 1) * strides["batch"]
            + (spec.num_query_heads - 1) * strides["head"]
            + (spec.seqlen_q - 1) * strides["sq"]
            + spec.seqlen_kv
            - 1
        )
        self.assertEqual(last, _I32_MAX, "the geometry's last bias element")
        audit = _BiasIndexAudit()
        with self.subTest(engine=engine, tile=tile, **fields):
            self._bias_reach(ad, spec, engine, strides, audit)
            stats = audit.stats
            self.assertGreater(stats["i32_ops"], 0, "no i32 add/mul was checked")
            if spec.resolved_use_bias_x4():
                # The pointer sits below the last element by less than a tile: the
                # x4 loads' constant offsets are what reach it.
                self.assertGreater(stats["zext"], 0, "no index was zero-extended")
                self.assertLess(stats["max_zext"], _I32_MAX)
                self.assertGreater(stats["max_zext"], _I32_MAX - tile[2])
            else:
                self.assertEqual(stats["zext"], 0)
                self.assertEqual(stats["max_i32"], _I32_MAX, "last index computed")


def _add_engine_tests(cls):
    """One test item per (check, engine) of ``cls.CHECKS``, so each stays within the
    per-item time limit and a missing native engine skips only its own items."""
    for name, check in cls.CHECKS.items():
        for engine in ("python", "cpp"):

            def item(self, check=check, engine=engine):
                check(self, engine)

            setattr(cls, f"test_{name}_{engine}", item)
    return cls


_PAGED_TILES = (
    (64, 64, 32),
    (64, 128, 64),
    (64, 256, 128),
    (128, 128, 64),
    (128, 256, 32),
)


def _paged_fields(tile):
    n_blocks = 2 * tile[2] // 16
    packed = {"batch": 1, "paged": True, "block_size": 16, "num_kv_blocks": n_blocks}
    return packed, {"batch": 1}


_BIAS = {"use_additive_bias": True, "causal": False}
_PERSIST = {"persistent": True, "num_persistent": 2}


def _pipeline_fields(**knob):
    return lambda tile: ({**_PERSIST, **knob}, dict(_PERSIST))


def _bias_q_o(**extra):
    return lambda tile: ({**_BIAS, **extra}, {"causal": False, **extra})


def _check_q_o(tiles, fields):
    return lambda self, engine: self._compare(engine, tiles, fields)


def _check_bias(tiles, fields, **kwargs):
    return lambda self, engine: self._bias(engine, tiles, fields, **kwargs)


def _check_bias_limit(tile, fields):
    return lambda self, engine: self._bias_index_limit(engine, tile, fields)


# The tile (64, 128, 64) has two KV tiles of 64 keys, Skv = 128. A broadcast bias,
# [1, 1, Sq, Skv] and [1, 1, 1, Skv], has zero strides on its size-1 axes: the
# elements read are those of the formula with the stride 0.
_BROADCAST_ROWS = {"batch": 0, "head": 0, "sq": 128}
_BROADCAST_ALL = {"batch": 0, "head": 0, "sq": 0}
_FIRST, _LAST = _G942_TILES[:3], _G942_TILES[3:]

TestGfx942PackedBodyAddressing.CHECKS = {
    "paged_q_o": _check_q_o(_PAGED_TILES, _paged_fields),
    "bias_grid_q_o": _check_q_o(_G942_TILES, _bias_q_o()),
    "bias_persistent_q_o": _check_q_o(_G942_TILES, _bias_q_o(**_PERSIST)),
    "kdb_q_o": _check_q_o(_G942_PIPELINE_TILES, _pipeline_fields(lds_num_buffers=2)),
    "vpf_q_o": _check_q_o(_G942_PIPELINE_TILES, _pipeline_fields(v_reg_prefetch=True)),
    "bias_x4_addresses_a": _check_bias(_FIRST, {"use_bias_x4": True}),
    "bias_x4_addresses_b": _check_bias(_LAST, {"use_bias_x4": True}),
    "bias_scalar_addresses_a": _check_bias(_FIRST, {"use_bias_x4": False}),
    "bias_scalar_addresses_b": _check_bias(_LAST, {"use_bias_x4": False}),
    "bias_persistent_addresses_a": _check_bias(_FIRST, dict(_PERSIST)),
    "bias_persistent_addresses_b": _check_bias(_LAST, dict(_PERSIST)),
    "bias_broadcast_rows_addresses": _check_bias(
        _G942_TILES[1:2], {"use_bias_x4": True}, strides=_BROADCAST_ROWS
    ),
    "bias_broadcast_all_addresses": _check_bias(
        _G942_TILES[1:2], {"use_bias_x4": True}, strides=_BROADCAST_ALL
    ),
    # The smallest tile (two KV tiles of 32 keys, Skv = 64) with the last element of
    # the bias at exactly INT32_MAX: the scalar loads, the x4 pointer and the
    # persistent loop each index it in i32.
    "bias_index_limit_x4": _check_bias_limit(_G942_TILES[0], {"use_bias_x4": True}),
    "bias_index_limit_scalar": _check_bias_limit(
        _G942_TILES[0], {"use_bias_x4": False}
    ),
    "bias_index_limit_persistent": _check_bias_limit(
        _G942_TILES[0], {"use_bias_x4": True, **_PERSIST}
    ),
}
_add_engine_tests(TestGfx942PackedBodyAddressing)
