# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Packed paged varlen inputs and checks shared by the gfx942 and gfx950 dense
numeric tests. Each arch file passes its own runner, spec factory and reference,
so both arches run the same cases against the same poisoned cache."""

import dataclasses
import math

import pytest

torch = pytest.importorskip("torch", reason="ROCm torch required")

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
_PAD_ID = 0x7FFF_FFFF
_TORCH_DT = {"fp16": torch.float16, "bf16": torch.bfloat16}


def paged_varlen_lengths(name):
    if name == "edges":
        return list(PAGED_VARLEN_EDGES)
    if name == "single":
        return [777]
    gen = torch.Generator().manual_seed(1)
    return torch.randint(1, 1024, (3,), generator=gen).tolist()  # "random3"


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


def paged_varlen_inputs(lens, block_size, d, dtype, hq=16, hkv=4, q_lens=None):
    """Packed Q and per-sequence K/V scattered into a paged cache built to catch
    any read the kernel must not use: a pool twice the needed pages at permuted
    ids, NaN in every unused page (block 0 included, which out-of-sequence lookups
    read), NaN in each last page's slots past the sequence's length, and table
    columns past each sequence's pages set to an invalid id. ``lens`` are the KV
    lengths; the query lengths are ``q_lens`` (any under top-left, ``q_len <=
    kv_len`` under bottom-right), else the same."""
    tdt = _TORCH_DT[dtype]
    q_lens = lens if q_lens is None else q_lens
    total = sum(q_lens)
    q = torch.randn(total, hq, d, device="cuda", dtype=tdt)
    ks = [torch.randn(n, hkv, d, device="cuda", dtype=tdt) for n in lens]
    vs = [torch.randn(n, hkv, d, device="cuda", dtype=tdt) for n in lens]
    pages = [-(-n // block_size) for n in lens]
    width = max(1, -(-max(lens) // block_size))
    num_kv_blocks = 2 * sum(pages) + 1
    phys = 1 + torch.randperm(num_kv_blocks - 1, device="cuda")[: sum(pages)]
    k_cache = torch.full(
        (num_kv_blocks, block_size, hkv, d), float("nan"), device="cuda", dtype=tdt
    )
    v_cache = torch.full_like(k_cache, float("nan"))
    table = torch.full((len(lens), width), _PAD_ID, device="cuda", dtype=torch.int32)
    first = 0
    for b, n in enumerate(lens):
        ids = phys[first : first + pages[b]]
        first += pages[b]
        table[b, : pages[b]] = ids.to(torch.int32)
        for p in range(pages[b]):
            rows = min(n, (p + 1) * block_size) - p * block_size
            k_cache[ids[p], :rows] = ks[b][p * block_size : p * block_size + rows]
            v_cache[ids[p], :rows] = vs[b][p * block_size : p * block_size + rows]
    cu = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kv_lens = torch.tensor(lens, device="cuda", dtype=torch.int32)
    return q, ks, vs, k_cache, v_cache, table, kv_lens, cu


def check_paged_varlen(
    run,
    make_spec,
    reference,
    tolerance,
    lens,
    block_size,
    d,
    dtype,
    window,
    q_lens=None,
    sinks=False,
):
    """One packed launch of ``lens`` against ``reference(q, k, v, scale, window)``
    per sequence ([1, S, H, D] tensors). ``make_spec(lens, block_size, d, dtype,
    num_kv_blocks, window=...)`` builds the arch's varlen spec. ``q_lens``: query
    lengths that differ from the KV lengths ``lens`` (any under top-left,
    ``q_len <= kv_len`` under bottom-right). ``sinks``:
    per-head sink logits go to the launch and to ``reference(..., sinks=...)``."""
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(d)
    q, ks, vs, k_cache, v_cache, table, kv_lens, cu = paged_varlen_inputs(
        lens, block_size, d, dtype, q_lens=q_lens
    )
    q_lens = lens if q_lens is None else q_lens
    spec = make_spec(lens, block_size, d, dtype, k_cache.shape[0], window=window)
    assert spec.varlen
    sink_kw = {}
    if sinks:
        spec = dataclasses.replace(spec, use_sinks=True)
        # Large enough that a dropped sink moves every row.
        sink_kw["sinks"] = (2.0 * torch.randn(q.shape[1], device="cuda")).to(q.dtype)
    # Unwritten rows stay NaN. The rows past the packed output catch a tail
    # store of the last sequence's partial q-block that its guard missed.
    total = q.shape[0]
    out_buf = torch.full(
        (total + 256, *q.shape[1:]), float("nan"), device="cuda", dtype=q.dtype
    )
    out = out_buf[:total]
    run(
        spec=spec,
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        scale=scale,
        block_tables=table,
        kv_lens=kv_lens,
        cu_seqlens_q=cu,
        **sink_kw,
    )
    torch.cuda.synchronize()
    assert torch.isnan(out_buf[total:]).all(), "store past the packed output"
    for b, n in enumerate(lens):
        if q_lens[b] == 0:
            continue
        name = f"{dtype} D{d} pgd{block_size} swa{window} seq{b} len{q_lens[b]}x{n}"
        got = out[int(cu[b]) : int(cu[b + 1])]
        assert torch.isfinite(got).all(), f"{name}: NaN (unwritten row or bad read)"
        ref = reference(
            q[None, int(cu[b]) : int(cu[b + 1])],
            ks[b][None],
            vs[b][None],
            scale,
            window,
            **sink_kw,
        )[0]
        max_abs = (ref - got.float()).abs().max().item()
        assert max_abs < tolerance(dtype), f"{name}: max_abs={max_abs:.3e}"
        keyless = (ref == 0).flatten(1).all(dim=1)
        assert not got[keyless].any(), f"{name}: a row without keys is not zero"
    # For negative controls against other references.
    return q, ks, vs, out, cu, scale


def check_top_left_cross_length(
    run, make_spec, reference, tolerance, case, block_size, d, dtype, window, sinks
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
        reference,
        tolerance,
        kv_lens,
        block_size,
        d,
        dtype,
        window,
        q_lens=q_lens,
        sinks=sinks,
    )


def check_one_kernel_serves_two_caches(
    run, make_spec, reference, tolerance, launcher_cache, cache_key
):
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
        check_paged_varlen(
            run, make_spec, reference, tolerance, lens, 16, 128, "fp16", 0
        )
        launchers.append(launcher_cache[cache_key(spec)])
    assert sizes[0] != sizes[1]
    assert launchers[0] is launchers[1], "a second compile for another cache size"


def check_whole_tile_sequences(run, make_spec, single_spec, lens, block_size, d):
    """Each sequence of one packed fp16 launch must equal, bit for bit, its own
    single-sequence launch with ``single_spec(n, num_kv_blocks)``."""
    dtype = "fp16"
    torch.manual_seed(0)
    scale = 1.0 / math.sqrt(d)
    q, _, _, k_cache, v_cache, table, kv_lens, cu = paged_varlen_inputs(
        lens, block_size, d, dtype
    )
    nb = k_cache.shape[0]
    out = torch.full_like(q, float("nan"))
    run(
        spec=make_spec(lens, block_size, d, dtype, nb),
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        scale=scale,
        block_tables=table,
        kv_lens=kv_lens,
        cu_seqlens_q=cu,
    )
    for b, n in enumerate(lens):
        q_b = q[int(cu[b]) : int(cu[b + 1])][None].contiguous()
        out_b = torch.empty_like(q_b)
        run(
            spec=single_spec(n, nb),
            q=q_b,
            k=k_cache,
            v=v_cache,
            out=out_b,
            scale=scale,
            block_tables=table[b : b + 1, : -(-n // block_size)].contiguous(),
            kv_lens=kv_lens[b : b + 1].contiguous(),
        )
        torch.cuda.synchronize()
        got = out[int(cu[b]) : int(cu[b + 1])]
        assert torch.equal(got, out_b[0]), f"D{d} seq{b} len{n}: bits differ"


def _run_packed(run, spec, q, k_cache, v_cache, table, kv_lens, cu, **kw):
    out = torch.full_like(q, float("nan"))
    run(
        spec=spec,
        q=q,
        k=k_cache,
        v=v_cache,
        out=out,
        scale=1.0 / math.sqrt(spec.head_size),
        block_tables=table,
        kv_lens=kv_lens,
        cu_seqlens_q=cu,
        **kw,
    )
    torch.cuda.synchronize()
    return out


def check_i64_matches_i32(
    run, make_spec, lens, block_size, d, dtype, window, q_lens=None
):
    """One packed launch of ``lens`` through the i64 and the i32 page bases on
    the same poisoned cache: a page base or in-page offset off by anything reads
    a NaN page, a NaN slot or wrong keys, so the bits differ. ``q_lens`` as in
    ``check_paged_varlen``."""
    torch.manual_seed(0)
    q, _, _, k_cache, v_cache, table, kv_lens, cu = paged_varlen_inputs(
        lens, block_size, d, dtype, q_lens=q_lens
    )
    spec = make_spec(lens, block_size, d, dtype, k_cache.shape[0], window=window)
    assert spec.varlen and not spec.use_i64_kv_addr
    i32, i64 = (
        _run_packed(
            run,
            dataclasses.replace(spec, use_i64_kv_addr=flag),
            q,
            k_cache,
            v_cache,
            table,
            kv_lens,
            cu,
        )
        for flag in (False, True)
    )
    assert torch.isfinite(i64).all(), "i64: NaN (unwritten row or bad read)"
    assert torch.equal(i32, i64), "i64 != i32 bits"


def check_bad_block_id_reads_the_last_block(run, make_spec, lens, seq, column, bad_id):
    """With ``validate_paged=False`` an out-of-range id in a used ``column`` of
    sequence ``seq`` is clamped to the last block: the output equals that of a
    table naming it. ``bad_id="nb"`` stands for the cache's block count."""
    block_size, d, dtype = 16, 128, "fp16"
    assert column < -(-lens[seq] // block_size), "the column must be read"
    torch.manual_seed(0)
    q, _, _, k_cache, v_cache, table, kv_lens, cu = paged_varlen_inputs(
        lens, block_size, d, dtype
    )
    # Finite unused pages, so that reading the last block gives a finite output
    # that can be compared bit for bit.
    k_cache = torch.where(k_cache.isnan(), torch.randn_like(k_cache), k_cache)
    v_cache = torch.where(v_cache.isnan(), torch.randn_like(v_cache), v_cache)
    num_kv_blocks = k_cache.shape[0]
    spec = dataclasses.replace(
        make_spec(lens, block_size, d, dtype, num_kv_blocks), use_i64_kv_addr=True
    )
    bad, clamped = table.clone(), table.clone()
    bad[seq, column] = num_kv_blocks if bad_id == "nb" else bad_id
    clamped[seq, column] = num_kv_blocks - 1
    args = (q, k_cache, v_cache)
    out_bad = _run_packed(run, spec, *args, bad, kv_lens, cu, validate_paged=False)
    out_clamped = _run_packed(run, spec, *args, clamped, kv_lens, cu)
    assert torch.equal(out_bad, out_clamped)


class PagedVarlenNumeric:
    """The packed paged varlen cases both arches run. An arch test class subclasses
    it, sets ``pytestmark`` (GPU gate) and the hooks (wrap functions in
    ``staticmethod``): ``run``, ``tolerance``, ``varlen_spec`` (the shipped spec
    factory of ``check_paged_varlen``), ``lse_reference(q, k, v, scale, causal=,
    window=, sinks=)``, ``plain_reference(q, k, v, scale, window)``,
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
        self._check(list(PAGED_VARLEN_EDGES), 16, d, dtype, window)

    @pytest.mark.parametrize("dtype,window,d", [("fp16", 256, 128), ("bf16", 0, 64)])
    def test_paged_varlen_sinks_matches_reference(self, dtype, window, d):
        def reference(q, k, v, scale, window, sinks):
            return self.lse_reference(
                q, k, v, scale, causal=True, window=window, sinks=sinks
            )[0]

        check_paged_varlen(
            self.run,
            self.varlen_spec,
            reference,
            self.tolerance,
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

        def reference(q, k, v, scale, window, **kw):
            return self.lse_reference(q, k, v, scale, causal=True, window=window, **kw)[
                0
            ]

        check_top_left_cross_length(
            self.run,
            self.varlen_spec,
            reference,
            self.tolerance,
            case,
            16,
            d,
            dtype,
            window,
            sinks,
        )

    def _check(self, lens, block_size, d, dtype, window):
        check_paged_varlen(
            self.run,
            self.varlen_spec,
            self.plain_reference,
            self.tolerance,
            lens,
            block_size,
            d,
            dtype,
            window,
        )

    def test_one_kernel_serves_two_cache_sizes_and_batches(self):
        cache, key = self.launcher_cache_and_key()
        check_one_kernel_serves_two_caches(
            self.run,
            self.varlen_spec,
            self.plain_reference,
            self.tolerance,
            cache,
            key,
        )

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
    hooks, besides those of ``PagedVarlenNumeric`` (``run``, ``tolerance``,
    ``varlen_spec``): ``paged_spec(dtype, d, sq, window, block_size,
    num_kv_blocks, **fields)`` and ``dense_spec(d, sq)``, the fp16 contiguous
    twin."""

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
        tdt = _TORCH_DT[dtype]
        torch.manual_seed(0)
        q = torch.randn(1, sq, hq, d, device="cuda", dtype=tdt)
        npages = sq // block_size
        num_kv_blocks = 2 * npages
        phys = torch.randperm(num_kv_blocks, device="cuda")[:npages]
        k_cache = torch.full(
            (num_kv_blocks, block_size, hkv, d), float("nan"), device="cuda", dtype=tdt
        )
        v_cache = torch.full_like(k_cache, float("nan"))
        k_cache[phys] = torch.randn(
            npages, block_size, hkv, d, device="cuda", dtype=tdt
        )
        v_cache[phys] = torch.randn(
            npages, block_size, hkv, d, device="cuda", dtype=tdt
        )
        block_tables = phys.to(torch.int32).view(1, npages).contiguous()

        spec = self.paged_spec(
            dtype, d, sq, window, block_size, num_kv_blocks, **fields
        )
        outs = [
            self._run_paged(
                dataclasses.replace(spec, use_i64_kv_addr=i64),
                q,
                k_cache,
                v_cache,
                block_tables,
            )
            for i64 in (False, True)
        ]
        assert torch.isfinite(outs[1]).all(), "i64 read a NaN (unused) page"
        assert torch.equal(outs[0], outs[1]), "i64 != i32 bits"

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
        tdt = torch.float16
        torch.manual_seed(0)
        q = torch.randn(1, sq, hq, d, device="cuda", dtype=tdt)
        k_cache = torch.randn(num_kv_blocks, self._BS, hkv, d, device="cuda", dtype=tdt)
        v_cache = torch.randn_like(k_cache)
        npages = sq // self._BS
        table = torch.arange(npages, dtype=torch.int32, device="cuda").view(1, npages)
        spec = self.paged_spec(
            "fp16", d, sq, 0, self._BS, num_kv_blocks, use_i64_kv_addr=True
        )
        bad, clamped = table.clone(), table.clone()
        bad[0, 3] = bad_id
        clamped[0, 3] = num_kv_blocks - 1
        out_bad = self._run_paged(spec, q, k_cache, v_cache, bad, validate_paged=False)
        out_clamped = self._run_paged(spec, q, k_cache, v_cache, clamped)
        assert torch.equal(out_bad, out_clamped)

    @pytest.mark.parametrize("window", [256, 0])
    @pytest.mark.parametrize("d", [128, 64])
    @pytest.mark.parametrize("dtype", ["fp16", "bf16"])
    def test_paged_varlen_forced_i64_matches_i32_bit_exact(self, dtype, d, window):
        check_i64_matches_i32(
            self.run,
            self.varlen_spec,
            PAGED_VARLEN_RAGGED,
            16,
            d,
            dtype,
            window,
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
        cache of ``num_kv_blocks`` pages; only those pages are written. V holds
        each page's logical index, so a read of the wrong page shows up in the
        output rather than averaging out as random V would. Compared bit-exact
        against the contiguous kernel on the same K/V."""
        sq, hq, hkv, d, bs = 1024, self._HQ, self._HKV, self._D, self._BS
        npages = sq // bs
        cache_bytes = num_kv_blocks * self._PAGE_BYTES
        free, _ = torch.cuda.mem_get_info()
        if free < 2 * cache_bytes + (1 << 30):
            pytest.skip(f"needs {2 * cache_bytes + (1 << 30)} B free, have {free}")
        tdt = torch.float16
        torch.manual_seed(0)
        q = torch.randn(1, sq, hq, d, device="cuda", dtype=tdt)
        k = torch.randn(1, sq, hkv, d, device="cuda", dtype=tdt)
        page_of_key = torch.arange(sq, device="cuda") // bs
        v = (page_of_key.to(tdt) / npages).view(1, sq, 1, 1).expand(1, sq, hkv, d)
        v = v.contiguous()

        phys = first_block + torch.randperm(npages, device="cuda")
        k_cache = torch.empty((num_kv_blocks, bs, hkv, d), device="cuda", dtype=tdt)
        v_cache = torch.empty_like(k_cache)
        k_cache[phys] = k[0].view(npages, bs, hkv, d)
        v_cache[phys] = v[0].view(npages, bs, hkv, d)
        block_tables = phys.to(torch.int32).view(1, npages).contiguous()

        dense_spec = self.dense_spec(d, sq)
        dense_out = torch.empty_like(q)
        self.run(
            spec=dense_spec,
            q=q,
            k=k,
            v=v,
            out=dense_out,
            scale=1.0 / math.sqrt(d),
        )
        spec = dataclasses.replace(
            dense_spec,
            paged=True,
            block_size=bs,
            num_kv_blocks=num_kv_blocks,
            use_i64_kv_addr=True,
        )
        paged_out = self._run_paged(spec, q, k_cache, v_cache, block_tables)
        del k_cache, v_cache
        assert torch.equal(paged_out, dense_out), "paged i64 != dense bits"

    def _run_paged(self, spec, q, k_cache, v_cache, block_tables, validate_paged=True):
        out = torch.empty_like(q)
        self.run(
            spec=spec,
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            scale=1.0 / math.sqrt(spec.head_size),
            block_tables=block_tables,
            kv_lens=torch.tensor([spec.seqlen_kv], device="cuda", dtype=torch.int32),
            validate_paged=validate_paged,
        )
        torch.cuda.synchronize()
        return out
