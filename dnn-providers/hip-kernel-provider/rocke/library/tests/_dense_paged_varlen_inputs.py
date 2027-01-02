# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packed paged varlen inputs and checks shared by the gfx942 and gfx950 dense
numeric tests. Each arch file passes its own runner and spec factory, so both
arches run the same cases against the same poisoned cache and the same float64
reference (``_dense_numeric_gpu.dense_reference`` over the packed sequences)."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np
import pytest
from rocke.numeric import storage
from rocke.runtime.device_array import DeviceArray, copy_elements, host_values
from rocke.tests.ieee_compare import same_bits

from ._attention_tolerance import attention_tolerance
from ._dense_numeric_gpu import (
    assert_close,
    dense_reference,
    filled,
    guard_intact,
    guarded,
    operand,
    upload,
    values,
)

# Per-sequence lengths of a packed paged varlen batch. "edges": tile-aligned (256,
# 512), page-aligned (48), 1, 17, block_n - 1, block_n + 1 and an empty sequence.
PAGED_VARLEN_EDGES = [256, 1, 17, 63, 65, 0, 512, 48]
# A ragged batch for the i64 page-base checks: a long sequence ending inside a Q
# and a KV tile, a two-page one, an empty one and a tile-aligned one.
PAGED_VARLEN_RAGGED = [1000, 17, 0, 512]
# Top-left paged varlen with q_len != kv_len, as (kv_lens, q_lens): unequal maxima
# both ways, equal maxima over mixed sequences, sequences without keys (kv_len 0),
# and under a window, rows past kv_len + window that see no key. "q_gt_kv_partial":
# several Q tiles over a KV length that ends inside a KV tile, which the KV-tail
# guards of the mask-free tiles are for.
PAGED_VARLEN_TOP_LEFT_CROSS = {
    "q_lt_kv": ([512, 300, 17, 65], [256, 300, 1, 64]),
    "q_gt_kv": ([256, 17, 0, 100], [512, 64, 33, 100]),
    "q_gt_kv_partial": ([300, 17, 0], [600, 64, 33]),
    "equal_maxima": ([512, 256, 0], [256, 512, 40]),
}
#: Table columns past a sequence's own pages: the kernel must never read them.
PAD_ID = 0x7FFF_FFFF
# Output rows past the packed output: a tail store of the last sequence's partial
# q-block that its guard missed lands there.
_OUT_GUARD_ROWS = 256


def paged_varlen_lengths(name):
    if name == "edges":
        return list(PAGED_VARLEN_EDGES)
    if name == "single":
        return [777]
    rng = np.random.default_rng(1)
    return [int(n) for n in rng.integers(1, 1024, 3)]  # "random3"


def single_sequence_paged_spec(spec, block_size=None, **fields):
    """The single-sequence paged body for a one-sequence ``spec``: dispatch builds
    only the varlen body for paged K/V (``dense_paged_fields``), so tests reach
    this body through an explicit spec. ``spec`` is either the dispatched paged
    spec, or a contiguous one (dispatch builds no persistent paged spec), which
    gets pages of ``block_size`` over the smallest cache for its keys."""
    if not spec.paged:
        if block_size is None:
            raise ValueError("a contiguous spec needs block_size")
        fields = dict(
            paged=True,
            block_size=block_size,
            num_kv_blocks=-(-spec.seqlen_kv // block_size),
            **fields,
        )
    return dataclasses.replace(spec, varlen=False, **fields)


@dataclass
class PagedVarlenInputs:
    """One packed paged varlen launch's inputs. ``q`` (``[total_q, Hq, D]``) and
    the page caches are device arrays; ``k``/``v`` are the packed keys and values
    (``[sum(kv_lens), Hkv, D]``, the stored values as fp32) the cache was
    scattered from, for the reference; the int32 ``table``, ``kv_lens`` and
    ``cu_seqlens_q`` stay on the host (:meth:`paged_args` uploads them), so a case
    can launch with an edited table."""

    q: DeviceArray
    k: np.ndarray
    v: np.ndarray
    k_cache: DeviceArray
    v_cache: DeviceArray
    table: np.ndarray
    kv_lens: np.ndarray
    cu_seqlens_q: np.ndarray

    @property
    def kv_offsets(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.kv_lens)]).astype(np.int32)

    def rows(self, b) -> slice:
        """Sequence ``b``'s rows of the packed ``q``/``out``."""
        return slice(int(self.cu_seqlens_q[b]), int(self.cu_seqlens_q[b + 1]))

    def paged_args(self, table=None) -> dict:
        """The launch's paged and packed-query arrays (``table``: another block
        table in place of :attr:`table`)."""
        return {
            "block_tables": DeviceArray(self.table if table is None else table),
            "kv_lens": DeviceArray(self.kv_lens),
            "cu_seqlens_q": DeviceArray(self.cu_seqlens_q),
        }

    def reference(self, scale, *, window=0, bottom_right=False, sinks=None, **band):
        """Float64 ``(O [total_q, Hq, D], LSE [total_q, Hq, 1])`` of every sequence
        on its own lengths (``dense_reference``'s band arguments)."""
        return dense_reference(
            self.q,
            self.k,
            self.v,
            scale,
            window=window,
            bottom_right=bottom_right,
            sinks=sinks,
            q_offsets=self.cu_seqlens_q,
            kv_offsets=self.kv_offsets,
            **band,
        )


def paged_varlen_inputs(
    lens,
    block_size,
    d,
    dtype,
    *,
    hq=16,
    hkv=4,
    q_lens=None,
    seed=0,
    table_width=0,
    poison=True,
):
    """Packed Q and per-sequence K/V scattered into a paged cache built to catch
    any read the kernel must not use: a pool twice the needed pages at permuted
    ids, NaN in every unused page (block 0 included, which out-of-sequence lookups
    read), NaN in each last page's slots past the sequence's length, and table
    columns past each sequence's pages set to :data:`PAD_ID`. ``lens`` are the KV
    lengths; the query lengths are ``q_lens`` (any under top-left, ``q_len <=
    kv_len`` under bottom-right), else the same. ``table_width``: at least this
    many table columns (a request whose maxima exceed the lengths).
    ``poison=False`` fills the unused pages and slots with finite values instead."""
    rng = np.random.default_rng(seed)
    q_lens = list(lens if q_lens is None else q_lens)
    q = operand(rng, (sum(q_lens), hq, d), dtype)
    k, v = (
        storage.round_to(rng.standard_normal((sum(lens), hkv, d)), dtype)
        for _ in range(2)
    )
    pages = [-(-n // block_size) for n in lens]
    width = max(1, *pages, table_width)
    num_kv_blocks = 2 * sum(pages) + 1
    phys = 1 + rng.permutation(num_kv_blocks - 1)[: sum(pages)]
    cache_shape = (num_kv_blocks, block_size, hkv, d)
    caches = [
        (
            np.full(cache_shape, np.nan, np.float32)
            if poison
            else storage.round_to(rng.standard_normal(cache_shape), dtype)
        )
        for _ in range(2)
    ]
    table = np.full((len(lens), width), PAD_ID, np.int32)
    first = start = 0
    for b, n in enumerate(lens):
        ids = phys[first : first + pages[b]]
        first += pages[b]
        table[b, : pages[b]] = ids
        for p, page in enumerate(ids):
            rows = min(n, (p + 1) * block_size) - p * block_size
            src = slice(start + p * block_size, start + p * block_size + rows)
            caches[0][page, :rows] = k[src]
            caches[1][page, :rows] = v[src]
        start += n
    cu = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    return PagedVarlenInputs(
        q=q,
        k=k,
        v=v,
        k_cache=upload(caches[0], dtype),
        v_cache=upload(caches[1], dtype),
        table=table,
        kv_lens=np.asarray(lens, np.int32),
        cu_seqlens_q=cu,
    )


def check_paged_varlen(
    run,
    make_spec,
    lens,
    block_size,
    d,
    dtype,
    window,
    *,
    q_lens=None,
    bottom_right=False,
    sinks=False,
    hq=16,
    hkv=4,
):
    """One packed launch of ``lens`` against the float64 reference of each
    sequence on its own lengths. ``run`` is the arch's ``run_attention_dense_torch``;
    ``make_spec(lens, block_size, d, dtype, num_kv_blocks, window=..., hq=, hkv=)``
    builds the arch's varlen spec, top-left causal or, with ``bottom_right``,
    bottom-right. ``q_lens``: query lengths that differ from the KV lengths
    ``lens`` (any under top-left, ``q_len <= kv_len`` under bottom-right).
    ``sinks``: per-head sink logits go to the launch and the reference.

    Returns ``(inputs, out, scale)`` for negative controls against other
    references."""
    scale = 1.0 / math.sqrt(d)
    inputs = paged_varlen_inputs(
        lens, block_size, d, dtype, hq=hq, hkv=hkv, q_lens=q_lens
    )
    spec = make_spec(
        lens,
        block_size,
        d,
        dtype,
        inputs.k_cache.shape[0],
        window=window,
        hq=hq,
        hkv=hkv,
    )
    assert spec.varlen and spec.causal_bottom_right == bottom_right
    sink = None
    if sinks:
        spec = dataclasses.replace(spec, use_sinks=True)
        # Large enough that a dropped sink moves every row.
        rng = np.random.default_rng(2)
        sink = upload(2.0 * rng.standard_normal(hq), dtype)
    out = guarded_packed_output(inputs, dtype)
    run(
        spec=spec,
        q=inputs.q,
        k=inputs.k_cache,
        v=inputs.v_cache,
        out=out,
        scale=scale,
        sinks=sink,
        **inputs.paged_args(),
    )
    ref, _ = inputs.reference(
        scale, window=window, bottom_right=bottom_right, sinks=sink
    )
    check_sequences(
        inputs, out, ref, dtype, f"{dtype} D{d} pgd{block_size} swa{window}"
    )
    return inputs, out, scale


def guarded_packed_output(inputs, dtype):
    """A NaN output for ``inputs``' packed queries between NaN guard rows, so an
    unwritten row stays NaN and :func:`check_sequences` sees a store past either
    end (a tail store of the last sequence's partial q-block that its guard
    missed)."""
    total, hq, d = inputs.q.shape
    return guarded(
        (total, hq, d), dtype, float("nan"), guard_elements=_OUT_GUARD_ROWS * hq * d
    )


def check_sequences(inputs, out, ref, dtype, label):
    """Per sequence of a :func:`guarded_packed_output` ``out``: every row written
    and finite, rows that see no key exactly zero (SEM-010), every element within
    the attention bound of ``ref`` (``[total_q, Hq, D]``); and no store outside
    the packed output."""
    assert guard_intact(out, float("nan")), f"{label}: store outside the packed output"
    got = values(out)
    for b, n in enumerate(inputs.kv_lens):
        rows = inputs.rows(b)
        if rows.start == rows.stop:
            continue
        name = f"{label} seq{b} len{rows.stop - rows.start}x{n}"
        assert np.isfinite(got[rows]).all(), f"{name}: NaN (unwritten row or bad read)"
        assert_close(got[rows], ref[rows], attention_tolerance(dtype), name)
        keyless = (ref[rows] == 0).all(axis=(1, 2))
        assert not got[rows][keyless].any(), f"{name}: a row without keys is not zero"


def check_top_left_cross_length(
    run, make_spec, case, block_size, d, dtype, window, sinks
):
    """:func:`check_paged_varlen` over a :data:`PAGED_VARLEN_TOP_LEFT_CROSS` case;
    the spec's query maximum comes from the query lengths."""
    kv_lens, q_lens = PAGED_VARLEN_TOP_LEFT_CROSS[case]

    def make_cross_spec(lens, *args, **kw):
        spec = make_spec(lens, *args, **kw)
        return dataclasses.replace(spec, seqlen_q=max(q_lens))

    check_paged_varlen(
        run,
        make_cross_spec,
        kv_lens,
        block_size,
        d,
        dtype,
        window,
        q_lens=q_lens,
        sinks=sinks,
    )


def check_one_kernel_serves_two_caches(run, make_spec, launcher_cache, cache_key):
    """Two packed launches whose batch, lengths and cache size all differ run on
    one compiled kernel: the same cache slot holds the same launcher after both,
    and both match the reference. ``cache_key(spec)`` is the arch's
    ``attention_dense_cache_key``."""
    runs = ([256, 17, 65], [1000, 48])  # batch 3, then 2 with a larger cache
    launchers = []
    sizes = []
    for lens in runs:
        # The cache size paged_varlen_inputs allocates.
        sizes.append(2 * sum(-(-n // 16) for n in lens) + 1)
        spec = make_spec(lens, 16, 128, "fp16", sizes[-1], window=0)
        check_paged_varlen(run, make_spec, lens, 16, 128, "fp16", 0)
        launchers.append(launcher_cache[cache_key(spec)])
    assert sizes[0] != sizes[1]
    assert launchers[0] is launchers[1], "a second compile for another cache size"


def check_whole_tile_sequences(run, make_spec, single_spec, lens, block_size, d):
    """Each sequence of one packed fp16 launch must equal, bit for bit, its own
    single-sequence launch with ``single_spec(n, num_kv_blocks)``."""
    dtype = "fp16"
    scale = 1.0 / math.sqrt(d)
    inputs = paged_varlen_inputs(lens, block_size, d, dtype)
    nb = inputs.k_cache.shape[0]
    out = _run_packed(run, make_spec(lens, block_size, d, dtype, nb), inputs)
    packed = host_values(out)
    _, hq, _ = inputs.q.shape
    for b, n in enumerate(lens):
        rows = inputs.rows(b)
        # Sequence b's queries as one [1, n, Hq, D] batch: a view of the packed Q.
        q_b = inputs.q.view((1, n, hq, d), offset=rows.start * hq * d)
        out_b = filled(q_b.shape, dtype)
        run(
            spec=single_spec(n, nb),
            q=q_b,
            k=inputs.k_cache,
            v=inputs.v_cache,
            out=out_b,
            scale=scale,
            block_tables=DeviceArray(inputs.table[b : b + 1, : -(-n // block_size)]),
            kv_lens=DeviceArray(inputs.kv_lens[b : b + 1]),
        )
        assert same_bits(
            packed[rows], host_values(out_b)[0]
        ), f"D{d} seq{b} len{n}: bits differ"


def _run_packed(run, spec, inputs, *, table=None, **kw):
    out = filled(inputs.q.shape, spec.dtype)
    run(
        spec=spec,
        q=inputs.q,
        k=inputs.k_cache,
        v=inputs.v_cache,
        out=out,
        scale=1.0 / math.sqrt(spec.head_size),
        **inputs.paged_args(table),
        **kw,
    )
    return out


def check_i64_matches_i32(
    run, make_spec, lens, block_size, d, dtype, window, q_lens=None
):
    """One packed launch of ``lens`` through the i64 and the i32 page bases on
    the same poisoned cache: a page base or in-page offset off by anything reads
    a NaN page, a NaN slot or wrong keys, so the bits differ. ``q_lens`` as in
    :func:`check_paged_varlen`."""
    inputs = paged_varlen_inputs(lens, block_size, d, dtype, q_lens=q_lens)
    spec = make_spec(lens, block_size, d, dtype, inputs.k_cache.shape[0], window=window)
    assert spec.varlen and not spec.use_i64_kv_addr
    i32, i64 = (
        _run_packed(run, dataclasses.replace(spec, use_i64_kv_addr=flag), inputs)
        for flag in (False, True)
    )
    assert np.isfinite(values(i64)).all(), "i64: NaN (unwritten row or bad read)"
    assert same_bits(host_values(i32), host_values(i64)), "i64 != i32 bits"


def check_bad_block_id_reads_the_last_block(run, make_spec, lens, seq, column, bad_id):
    """With ``validate_paged=False`` an out-of-range id in a used ``column`` of
    sequence ``seq`` is clamped to the last block: the output equals that of a
    table naming it. ``bad_id="nb"`` stands for the cache's block count."""
    block_size, d, dtype = 16, 128, "fp16"
    assert column < -(-lens[seq] // block_size), "the column must be read"
    # Finite unused pages, so that reading the last block gives a finite output
    # that can be compared bit for bit.
    inputs = paged_varlen_inputs(lens, block_size, d, dtype, poison=False)
    num_kv_blocks = inputs.k_cache.shape[0]
    spec = dataclasses.replace(
        make_spec(lens, block_size, d, dtype, num_kv_blocks), use_i64_kv_addr=True
    )
    bad, clamped = inputs.table.copy(), inputs.table.copy()
    bad[seq, column] = num_kv_blocks if bad_id == "nb" else bad_id
    clamped[seq, column] = num_kv_blocks - 1
    out_bad = _run_packed(run, spec, inputs, table=bad, validate_paged=False)
    out_clamped = _run_packed(run, spec, inputs, table=clamped)
    assert same_bits(host_values(out_bad), host_values(out_clamped))


class PagedVarlenNumeric:
    """The packed paged varlen cases both arches run. An arch test class subclasses
    it, sets ``pytestmark`` (GPU gate) and the hooks (wrap functions in
    ``staticmethod``): ``run`` (the arch's ``run_attention_dense_torch``),
    ``varlen_spec`` (the shipped spec factory of :func:`check_paged_varlen`),
    ``single_spec(n, num_kv_blocks, block_size, d)``, ``whole_tile_lens`` and
    ``launcher_cache_and_key()``."""

    @pytest.mark.parametrize(
        "lengths,block_size,d",
        [
            pytest.param("edges", 16, 128, id="128-16-edges"),
            pytest.param("edges", 16, 64, id="64-16-edges"),
            pytest.param("edges", 32, 128, id="128-32-edges"),
            pytest.param("edges", 32, 64, id="64-32-edges"),
            pytest.param("edges", 64, 128, id="128-64-edges"),
            pytest.param("edges", 64, 64, id="64-64-edges"),
            pytest.param("single", 16, 128, id="128-16-single"),
            pytest.param("single", 16, 64, id="64-16-single"),
            pytest.param("random3", 16, 128, id="128-16-random3"),
            pytest.param("random3", 16, 64, id="64-16-random3"),
        ],
    )
    def test_paged_varlen_matches_reference(self, lengths, block_size, d):
        self._check(paged_varlen_lengths(lengths), block_size, d, "fp16", 0)

    @pytest.mark.parametrize(
        "dtype,window,d",
        [("fp16", 256, 128), ("fp16", 256, 64), ("bf16", 0, 128), ("bf16", 256, 64)],
    )
    def test_paged_varlen_window_and_bf16(self, dtype, window, d):
        lens = list(PAGED_VARLEN_EDGES)
        blocks = sum(-(-n // 16) for n in lens)
        self.check_window_spec(
            self.varlen_spec(lens, 16, d, dtype, blocks, window=window),
            dtype,
            window,
            d,
        )
        self._check(lens, 16, d, dtype, window)

    def check_window_spec(self, spec, dtype, window, d):
        """Arch hook: ``spec`` is built from the lens the case launches; assert it
        has the geometry the case is there to run."""

    # Head counts the batch > 1 paged varlen block order depends on: 28 is no
    # multiple of the 8 XCDs (qb_minor), MHA 8 is (hq_minor_swz).
    @pytest.mark.parametrize(
        "hq,hkv,decode", [(28, 4, "qb_minor"), (8, 8, "hq_minor_swz")]
    )
    def test_paged_varlen_head_configs_match_reference(self, hq, hkv, decode):
        lens = [256, 1, 65, 0, 48, 17]
        q_lens = [256, 1, 130, 0, 17, 40]
        spec = self.varlen_spec(lens, 16, 128, "fp16", 64, hq=hq, hkv=hkv)
        assert spec.varlen and spec.batch > 1
        xcds = spec.chiplet_num_xcds
        assert spec.resolved_nonpersist_decode == (
            "hq_minor_swz" if hq % xcds == 0 else "qb_minor"
        )
        if xcds == 8:
            assert spec.resolved_nonpersist_decode == decode
        check_paged_varlen(
            self.run,
            self.varlen_spec,
            lens,
            16,
            128,
            "fp16",
            0,
            q_lens=q_lens,
            hq=hq,
            hkv=hkv,
        )

    @pytest.mark.parametrize("dtype,window,d", [("fp16", 256, 128), ("bf16", 0, 64)])
    def test_paged_varlen_sinks_matches_reference(self, dtype, window, d):
        check_paged_varlen(
            self.run,
            self.varlen_spec,
            list(PAGED_VARLEN_EDGES),
            16,
            d,
            dtype,
            window,
            sinks=True,
        )

    @pytest.mark.parametrize("case", list(PAGED_VARLEN_TOP_LEFT_CROSS))
    @pytest.mark.parametrize(
        "dtype,window,d,sinks",
        [
            ("fp16", 0, 128, False),
            ("bf16", 128, 64, False),
            ("fp16", 256, 128, False),
            ("fp16", 128, 128, True),
        ],
    )
    def test_paged_varlen_top_left_cross_length(self, case, dtype, window, d, sinks):
        """Top-left starts each sequence's diagonal at its first key whatever its
        lengths; rows without keys output zeros (SEM-010)."""
        check_top_left_cross_length(
            self.run, self.varlen_spec, case, 16, d, dtype, window, sinks
        )

    def _check(self, lens, block_size, d, dtype, window):
        check_paged_varlen(
            self.run, self.varlen_spec, lens, block_size, d, dtype, window
        )

    def test_one_kernel_serves_two_cache_sizes_and_batches(self):
        cache, key = self.launcher_cache_and_key()
        check_one_kernel_serves_two_caches(self.run, self.varlen_spec, cache, key)

    @pytest.mark.parametrize("d", [128, 64])
    def test_whole_tile_sequences_match_the_single_sequence_kernel(self, d):
        """Sequences of whole KV tiles take the same path as the single-sequence
        paged kernel, so each must give the same bits."""
        block_size = 16
        check_whole_tile_sequences(
            self.run,
            self.varlen_spec,
            lambda n, num_kv_blocks: self.single_spec(n, num_kv_blocks, block_size, d),
            self.whole_tile_lens,
            block_size,
            d,
        )


class PagedI64Numeric:
    """Paged K/V with ``use_i64_kv_addr``: per-page buffer resources with a 64-bit
    page base, on small caches (forced) and on caches past the i32 range. Arch
    hooks, besides ``run`` and ``varlen_spec`` of :class:`PagedVarlenNumeric`:
    ``paged_spec(dtype, d, sq, window, block_size, num_kv_blocks, **fields)`` and
    ``dense_spec(d, sq)``, the fp16 contiguous twin."""

    _HQ, _HKV, _D, _BS = 16, 4, 128, 16
    _PAGE_BYTES = _BS * _HKV * _D * 2

    @pytest.mark.parametrize(
        "dtype,d,window,block_size",
        [
            pytest.param("fp16", 128, 256, 16, id="fp16-128-256-16"),
            pytest.param("bf16", 64, 0, 64, id="bf16-64-0-64"),
            pytest.param("fp16", 128, 0, 64, id="fp16-128-0-64"),
            pytest.param("bf16", 64, 256, 16, id="bf16-64-256-16"),
            pytest.param("fp16", 64, 256, 64, id="fp16-64-256-64"),
            pytest.param("bf16", 128, 0, 16, id="bf16-128-0-16"),
        ],
    )
    def test_forced_i64_matches_i32_bit_exact(self, dtype, block_size, window, d):
        """The same small permuted cache (unused pages NaN) through the i64 and
        the i32 form: an in-page offset or page base off by anything reads a NaN
        page or wrong keys, so the bits differ."""
        self._check_forced_i64(dtype, block_size, window, d)

    @pytest.mark.parametrize("d", [128, 64])
    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    def test_forced_i64_persistent_matches_i32_bit_exact(self, dtype, d):
        """The same check on the persistent body, whose page lookup is its own."""
        self._check_forced_i64(dtype, 16, 256, d, persistent=True)

    def _check_forced_i64(self, dtype, block_size, window, d, **fields):
        sq, hq, hkv = 1024, self._HQ, self._HKV
        rng = np.random.default_rng(0)
        q = operand(rng, (1, sq, hq, d), dtype)
        npages = sq // block_size
        num_kv_blocks = 2 * npages
        phys = rng.permutation(num_kv_blocks)[:npages]
        caches = []
        for _ in range(2):
            cache = np.full((num_kv_blocks, block_size, hkv, d), np.nan)
            cache[phys] = rng.standard_normal((npages, block_size, hkv, d))
            caches.append(upload(cache, dtype))
        block_tables = phys.astype(np.int32).reshape(1, npages)

        spec = self.paged_spec(
            dtype, d, sq, window, block_size, num_kv_blocks, **fields
        )
        outs = [
            self._run_paged(
                dataclasses.replace(spec, use_i64_kv_addr=i64), q, *caches, block_tables
            )
            for i64 in (False, True)
        ]
        assert np.isfinite(values(outs[1])).all(), "i64 read a NaN (unused) page"
        assert same_bits(host_values(outs[0]), host_values(outs[1])), "i64 != i32 bits"

    def test_reads_the_top_pages_past_the_i32_buffer_range(self):
        """A cache one page past 0x7FFF0000 bytes with the sequence in its top
        pages: the last page starts at that offset, which an i32 resource bounded
        there would read as zeros."""
        num_kv_blocks = 0x7FFF_0000 // self._PAGE_BYTES + 1
        self._check_large_cache(num_kv_blocks, first_block=num_kv_blocks - 64)

    def test_reads_pages_straddling_2gib(self):
        """Pages on both sides of 2^31 bytes: a sign-extended or wrapped i32 page
        offset reads the wrong half."""
        first_past = 2**31 // self._PAGE_BYTES
        self._check_large_cache(first_past + 64, first_block=first_past - 32)

    @pytest.mark.parametrize("bad_id", [64, -1, 0x7FFF_FFFF], ids=["nb", "neg", "max"])
    def test_out_of_range_block_id_reads_the_last_block(self, bad_id):
        """With ``validate_paged=False`` a corrupt block id is clamped to the last
        block (no fault): the output equals that of a table naming it."""
        sq, hq, hkv, d = 512, self._HQ, self._HKV, self._D
        num_kv_blocks = 64
        rng = np.random.default_rng(0)
        q = operand(rng, (1, sq, hq, d), "fp16")
        caches = [
            operand(rng, (num_kv_blocks, self._BS, hkv, d), "fp16") for _ in range(2)
        ]
        npages = sq // self._BS
        table = np.arange(npages, dtype=np.int32).reshape(1, npages)
        spec = self.paged_spec(
            "fp16", d, sq, 0, self._BS, num_kv_blocks, use_i64_kv_addr=True
        )
        bad, clamped = table.copy(), table.copy()
        bad[0, 3] = bad_id
        clamped[0, 3] = num_kv_blocks - 1
        out_bad = self._run_paged(spec, q, *caches, bad, validate_paged=False)
        out_clamped = self._run_paged(spec, q, *caches, clamped)
        assert same_bits(host_values(out_bad), host_values(out_clamped))

    @pytest.mark.parametrize("window", [256, 0])
    @pytest.mark.parametrize("d", [128, 64])
    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    def test_paged_varlen_forced_i64_matches_i32_bit_exact(self, dtype, d, window):
        check_i64_matches_i32(
            self.run, self.varlen_spec, PAGED_VARLEN_RAGGED, 16, d, dtype, window
        )

    @pytest.mark.parametrize(
        "bad_id", ["nb", -1, 0x7FFF_FFFF], ids=["nb", "neg", "max"]
    )
    def test_paged_varlen_out_of_range_block_id_reads_the_last_block(self, bad_id):
        """The bad id sits in the sixth page of the last sequence, so the clamp
        must hold past the first sequence's table row."""
        check_bad_block_id_reads_the_last_block(
            self.run,
            self.varlen_spec,
            PAGED_VARLEN_RAGGED,
            seq=3,
            column=5,
            bad_id=bad_id,
        )

    def _check_large_cache(self, num_kv_blocks, first_block):
        """The sequence's pages at permuted ids in ``[first_block, +npages)`` of a
        zeroed cache of ``num_kv_blocks`` pages. V holds each page's logical index,
        so a read of the wrong page shows up in the output rather than averaging
        out as random V would. Compared bit-exact against the contiguous kernel on
        the same K/V."""
        from rocke.runtime.hip_module import get_device_total_memory

        sq, hq, hkv, d, bs = 1024, self._HQ, self._HKV, self._D, self._BS
        npages = sq // bs
        cache_bytes = num_kv_blocks * self._PAGE_BYTES
        # The device's total, not its free memory: the same answer whatever else
        # runs on it.
        need, total = 2 * cache_bytes + (1 << 30), get_device_total_memory()
        if total is None or total < need:
            pytest.skip(f"needs a device with {need} B, it has {total}")
        rng = np.random.default_rng(0)
        q = operand(rng, (1, sq, hq, d), "fp16")
        k = operand(rng, (1, sq, hkv, d), "fp16")
        page_of_key = np.arange(sq) // bs
        v = upload(
            np.broadcast_to(
                (page_of_key / npages)[None, :, None, None], (1, sq, hkv, d)
            ),
            "fp16",
        )

        # The sequence's pages fill [first_block, +npages) in permuted order: page
        # p sits at phys[p], so one copy of the permuted pages writes them all.
        phys = first_block + rng.permutation(npages)
        order = np.argsort(phys)
        caches = []
        for src in (k, v):
            pages = host_values(src)[0].reshape(npages, bs, hkv, d)[order]
            cache = DeviceArray.zeros((num_kv_blocks, bs, hkv, d), "fp16")
            page_elems = bs * hkv * d
            # Held by name: an ArrayInfo keeps only the address, so a temporary
            # array would be freed before the copy reads it.
            staged = DeviceArray(pages, "fp16")
            copy_elements(
                cache.info().view(
                    pages.shape, (page_elems, hkv * d, d, 1), first_block * page_elems
                ),
                staged.info(),
            )
            caches.append(cache)
        block_tables = phys.astype(np.int32).reshape(1, npages)

        dense_spec = self.dense_spec(d, sq)
        dense_out = filled(q.shape, "fp16")
        self.run(
            spec=dense_spec, q=q, k=k, v=v, out=dense_out, scale=1.0 / math.sqrt(d)
        )
        spec = dataclasses.replace(
            dense_spec,
            paged=True,
            block_size=bs,
            num_kv_blocks=num_kv_blocks,
            use_i64_kv_addr=True,
        )
        paged_out = self._run_paged(spec, q, *caches, block_tables)
        del caches
        assert same_bits(
            host_values(paged_out), host_values(dense_out)
        ), "paged i64 != dense bits"

    def _run_paged(self, spec, q, k_cache, v_cache, block_tables, validate_paged=True):
        out = filled(q.shape, spec.dtype)
        self.run(
            spec=spec,
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            scale=1.0 / math.sqrt(spec.head_size),
            block_tables=DeviceArray(block_tables),
            kv_lens=DeviceArray(np.array([spec.seqlen_kv], np.int32)),
            validate_paged=validate_paged,
        )
        return out
