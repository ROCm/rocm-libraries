# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``run()``'s host side, without a GPU: logical shapes, packing into each
kernel ABI, the backward tensor contract and the reference mask mapping.

The launches are GPU-only (``test_run_numeric.py``); every buffer they upload
is built here and checked against the kernels' own host validators.
"""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import numpy as np
import pytest
from rocke.numeric.storage import round_to

from dispatch.attention_spec import load_spec
from dispatch.attention_spec import run as R
from dispatch.attention_spec.spec import SpecError
from dispatch.attention_spec.tailor import tailor
from dispatch.attention_spec.tailor_bwd import bwd_strides

BASE = {
    "schema_version": 1,
    "dtype": "bf16",
    "heads": {"q": 4, "kv": 2},
    "head_dim": 64,
}


def _spec(**over):
    body = dict(BASE, fwd={})
    body.update(over)
    if "varlen" not in body:
        body.setdefault("batch", 2)
        body.setdefault("seq_len", {"q": 24, "kv": 40})
    return load_spec(body)


def _filled(shape):
    """Distinct values, so a misplaced row cannot compare equal."""
    return np.arange(math.prod(shape), dtype=np.float32).reshape(shape)


def _padded_strides(batch, hq, hkv, sq, skv, d, dv, pad=8):
    """Explicit bhsd strides with every row padded by ``pad`` elements (and
    every head by one more row), so no named layout matches them."""

    def one(h, seq, dim):
        row = dim + pad
        head = (seq + 1) * row
        return [h * head, head, row, 1]

    return {
        "strides": {
            "q": one(hq, sq, d),
            "k": one(hkv, skv, d),
            "v": one(hkv, skv, dv),
            "o": one(hq, sq, dv),
        }
    }


class TestLogicalShapes:
    def test_bshd(self):
        s = R.logical_shapes(_spec())
        assert s.shape("q") == (2, 24, 4, 64)
        assert s.shape("k") == (2, 40, 2, 64)
        assert s.shape("lse") == (2, 4, 24)

    def test_bhsd(self):
        s = R.logical_shapes(_spec(layout="bhsd"))
        assert s.shape("q") == (2, 4, 24, 64)
        assert s.shape("v") == (2, 2, 40, 64)

    def test_varlen_packs_tokens(self):
        s = R.logical_shapes(
            _spec(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        )
        assert s.shape("q") == (8, 4, 64)
        assert s.shape("k") == (16, 2, 64)
        assert s.shape("lse") == (8, 4)
        assert s.cu_kv == (0, 7, 16)

    def test_head_dim_v_sizes_out_and_v(self):
        s = R.logical_shapes(_spec(head_dim={"qk": 128, "v": 64}))
        assert s.shape("out")[-1] == 64
        assert s.shape("q")[-1] == 128

    def test_sinks_are_one_per_query_head(self):
        assert R.logical_shapes(_spec()).shape("sinks") == (4,)

    def test_packed_qkv_is_bshd_with_a_flag(self):
        spec = _spec(layout="packed_qkv", heads={"q": 4, "kv": 4}, seq_len={"q": 24})
        s = R.logical_shapes(spec)
        assert (s.layout, s.packed_qkv) == ("bshd", True)

    def test_bshd_order_strides_are_run_as_strides(self):
        layout = {"strides": {n: [24 * 256, 64, 256, 1] for n in "qkvo"}}
        spec = _spec(layout=layout, heads={"q": 4, "kv": 4}, seq_len={"q": 24})
        s = R.logical_shapes(spec)
        assert (s.layout, s.strides["q"]) == ("bhsd", (24 * 256, 64, 256, 1))


class TestTokens:
    @pytest.mark.parametrize("layout", ["bshd", "bhsd"])
    def test_dense_round_trip(self, layout):
        s = R.logical_shapes(_spec(layout=layout))
        q = _filled(s.shape("q"))
        tokens = s.tokens(q, "q")
        assert tokens.shape == (48, 4, 64)
        assert np.array_equal(s.from_tokens(tokens, "q"), q)

    def test_batch_rows_are_consecutive(self):
        s = R.logical_shapes(_spec())
        q = _filled(s.shape("q"))
        assert np.array_equal(s.tokens(q, "q")[24], q[1, 0])

    def test_bhsd_rows_are_token_major(self):
        s = R.logical_shapes(_spec(layout="bhsd"))
        q = _filled(s.shape("q"))
        assert np.array_equal(s.tokens(q, "q")[1], q[0, :, 1])

    def test_varlen_is_already_tokens(self):
        s = R.logical_shapes(_spec(varlen={"seq_lens_q": [3, 5]}))
        q = _filled(s.shape("q"))
        assert np.array_equal(s.tokens(q, "q"), q)

    def test_lse_round_trip(self):
        s = R.logical_shapes(_spec())
        lse = _filled(s.shape("lse"))
        tokens = s.lse_tokens(lse)
        assert tokens.shape == (48, 4)
        assert np.array_equal(tokens[1], lse[0, :, 1])
        assert np.array_equal(s.lse_from_tokens(tokens), lse)


class TestPagedCache:
    def _cache(self, page=16, **over):
        s = R.logical_shapes(_spec(**over))
        k = _filled(s.shape("k"))
        cache, table = R.paged_cache(s, k, "k", page)
        return s, k, cache, table

    # Uneven page counts at page 4: sequence 0 owns 1 page, sequence 1 owns 3,
    # and the table has 3 + 1 columns, so both rows have unused slots.
    UNEVEN = {"varlen": {"seq_lens_q": [1, 2], "seq_lens_kv": [1, 9]}}

    def test_shapes(self):
        _s, _k, cache, table = self._cache()
        # 3 + 3 owned pages, one zero page, one spare page per sequence.
        assert cache.shape == (3 + 3 + 1 + 2, 16, 2, 64)
        assert table.shape == (2, 3 + 1)
        assert table.dtype == np.int32

    def test_the_table_is_not_the_identity(self):
        _s, _k, _cache, table = self._cache()
        owned = table[:, :3]
        assert owned.ravel().tolist() != list(range(6))
        assert len(set(owned.ravel().tolist())) == 6

    def test_the_row_stride_is_not_the_page_count(self):
        _s, _k, _cache, table = self._cache()
        assert table.shape[1] > -(-40 // 16)

    def test_rows_land_in_their_pages(self):
        _s, k, cache, table = self._cache()
        page, row = divmod(37, 16)
        assert np.array_equal(cache[table[1, page], row], k[1, 37])

    def test_the_tail_past_each_sequence_is_zero(self):
        _s, _k, cache, table = self._cache()
        assert not cache[table[0, 2], 40 - 32 :].any()

    def test_unused_slots_name_the_zero_page(self):
        s, _k, cache, table = self._cache(page=4, **self.UNEVEN)
        _table, zero_page, _n = R.block_table(s, 4)
        assert table[0, 1:].tolist() == [zero_page] * 3
        assert table[1, 3:].tolist() == [zero_page]
        assert not cache[zero_page].any()

    def test_every_slot_is_an_in_range_page(self):
        _s, _k, cache, table = self._cache(page=4, **self.UNEVEN)
        assert ((table >= 0) & (table < cache.shape[0])).all()

    def test_pages_no_slot_names_hold_the_sentinel(self):
        _s, _k, cache, table = self._cache(page=4, **self.UNEVEN)
        spare = sorted(set(range(cache.shape[0])) - set(table.ravel().tolist()))
        assert len(spare) == 2
        assert (cache[spare] == R.SPARE_PAGE_VALUE).all()

    @pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp8e4m3", "fp8e4m3fnuz"])
    def test_the_cache_encodes_in_every_kv_type(self, dtype):
        _s, _k, cache, _table = self._cache(page=4, **self.UNEVEN)
        R._encode(cache, dtype)

    @pytest.mark.parametrize("dtype", ["bf16", "fp16", "fp8e4m3", "fp8e4m3fnuz"])
    def test_the_sentinel_survives_every_kv_type(self, dtype):
        """The spare pages' value is exact and finite in every K / V storage
        type, so a kernel that reads one reads the sentinel itself."""
        stored = round_to(np.array([R.SPARE_PAGE_VALUE]), dtype)
        assert np.isfinite(stored).all()
        assert stored[0] == R.SPARE_PAGE_VALUE

    def test_the_sentinel_is_far_outside_the_inputs(self):
        """Read in place of a real page, the sentinel moves O far past any
        bound: K / V inputs are drawn with std 0.5."""
        kv_std = max(R._INPUT_STD["k"], R._INPUT_STD["v"])
        assert R.SPARE_PAGE_VALUE >= 100 * kv_std

    def test_varlen_sequences_page_their_own_rows(self):
        _s, k, cache, table = self._cache(page=4, **self.UNEVEN)
        assert np.array_equal(cache[table[1, 2], 0], k[1 + 8])
        assert np.array_equal(cache[table[0, 0], 0], k[0])
        assert not cache[table[0, 0], 1:].any()


class _HostArray:
    """A stand-in :class:`rocke.runtime.device_array.DescribedArray` for a
    :class:`run.Buffer`, on a pretend device 0 so the device checks pass: the
    validators read its ``info()`` and ``values()``. Each gets its own
    non-overlapping pretend address (the LSE check refuses aliasing)."""

    _next_ptr = 1 << 20

    def __init__(self, buf):
        self._buf = buf
        self._ptr = _HostArray._next_ptr
        _HostArray._next_ptr += (buf.host.nbytes // 256 + 2) * 256

    def info(self):
        return self._buf.info(data_ptr=self._ptr, device=0)

    def values(self):
        return self._buf.host


class TestForwardBuffers:
    def _bufs(self, spec, arch):
        req = tailor(spec, arch=arch)["fwd"].request
        s = R.logical_shapes(spec)
        kv = R._kv_dtype(spec, req)
        names = {"q": spec.dtype, "k": kv, "v": kv}
        if spec.sinks:
            names["sinks"] = spec.dtype
        logical = R._inputs(s, {}, names, seed=0)
        return req, s, logical

    @pytest.mark.parametrize(
        "over",
        [
            {"mask": "causal"},
            {"varlen": {"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}},
            {"kv_cache": {"paged": True, "page_size": 16}, "fwd": {"lse": True}},
            {"fp8": {"kv": True}, "kv_cache": {"paged": True}},
        ],
        ids=["dense", "varlen", "paged_lse", "fp8"],
    )
    def test_unified_buffers_pass_the_structural_gate(self, over):
        """The unified route's own checks accept every buffer: shapes, dtypes,
        strides and the table / length contents, and the LSE contract."""
        problem, arrays = self._unified(over)
        self._validate(problem, arrays)

    def _unified(self, over):
        spec = _spec(**over)
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        problem = R._unified_problem(req, sum(s.lens_q))
        return problem, {n: _HostArray(b) for n, b in bufs.items()}

    @staticmethod
    def _validate(problem, arrays):
        from dispatch.attention.bindings import validate_tuning_attention_tensors
        from kernels.common._lse_store import validate_unified_lse

        validate_tuning_attention_tensors(problem, arrays, validate_contents=True)
        validate_unified_lse(
            problem,
            arrays.get("lse"),
            **{n: arrays[n] for n in ("q", "k", "v", "out")},
            cu_seqlens_q=arrays["cu_seqlens_q"],
            seqused_k=arrays["seqused_k"],
            block_table=arrays["block_table"],
            sinks=arrays.get("sinks"),
        )

    PAGED = {"kv_cache": {"paged": True, "page_size": 16}, "fwd": {"lse": True}}

    @pytest.mark.parametrize(
        "name, values, error",
        [
            ("block_table", lambda t: np.where(t == t[0, 0], 999, t), "outside"),
            ("seqused_k", lambda u: u + 1, "outside"),
            (
                "block_table",
                lambda t: np.ascontiguousarray(t[:, :1]),
                "fewer than max_seqlen_k",
            ),
        ],
        ids=["table_entry_out_of_range", "kv_len_past_max", "table_too_narrow"],
    )
    def test_the_gate_rejects_a_broken_index_buffer(self, name, values, error):
        """The negative side of the gate above: it reads the table and lengths."""
        problem, arrays = self._unified(self.PAGED)
        buf = arrays[name]._buf
        arrays[name] = _HostArray(R.Buffer(values(buf.host).astype(np.int32), "i32"))
        with pytest.raises(ValueError, match=error):
            self._validate(problem, arrays)

    def test_the_gate_rejects_a_wrong_shape_lse(self):
        problem, arrays = self._unified(self.PAGED)
        arrays["lse"] = _HostArray(R._zeros((3, 4, 1), "fp32"))
        with pytest.raises(ValueError, match="lse"):
            self._validate(problem, arrays)

    VARLEN = {"varlen": {"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}}

    @pytest.mark.parametrize(
        "values",
        [lambda cu: cu - np.array([0, 0, 1]), lambda cu: cu[[0, 2, 1]]],
        ids=["last_is_not_total_q", "not_monotonic"],
    )
    def test_the_gate_rejects_broken_query_offsets(self, values):
        problem, arrays = self._unified(self.VARLEN)
        cu = arrays["cu_seqlens_q"]._buf.host
        arrays["cu_seqlens_q"] = _HostArray(R._ints(values(cu)))
        with pytest.raises(ValueError, match="cu_seqlens_q"):
            self._validate(problem, arrays)

    DENSE_PIN = {"algorithm": "attention_dense_grid", "spec_id": "gfx950_dense_grid"}

    def _dense(self, **over):
        from dispatch.attention import dispatch_attention

        spec = _spec(expert=self.DENSE_PIN, **over)
        req, s, logical = self._bufs(spec, "gfx950")
        kernel_spec = dispatch_attention(req).spec.kernel_spec
        bufs = R.fwd_buffers("dense", spec, s, req, logical)
        return kernel_spec, s, bufs, {n: _HostArray(b) for n, b in bufs.items()}

    @staticmethod
    def _validate_dense(kernel_spec, arrays):
        from kernels.common.attention_dense_spec import validate_dense_launch

        validate_dense_launch(
            kernel_spec,
            **{n: arrays[n] for n in ("q", "k", "v", "out")},
            lse=arrays.get("lse"),
            cu_seqlens_q=arrays.get("cu_seqlens_q"),
            cu_seqlens_kv=arrays.get("cu_seqlens_kv"),
        )

    @pytest.mark.parametrize("lse", [False, True], ids=["no_lse", "lse"])
    def test_dense_buffers_pass_the_dense_gate(self, lse):
        """A pinned dense kernel's own checks accept the buffers: q / k / v /
        out shapes and the LSE contract, ``[B, Hq, Sq, 1]``."""
        kernel_spec, _s, bufs, arrays = self._dense(
            seq_len={"q": 128, "kv": 128}, mask="causal", fwd={"lse": lse}
        )
        assert kernel_spec.emit_lse is lse
        self._validate_dense(kernel_spec, arrays)
        if lse:
            assert bufs["lse"].host.shape == (2, 4, 128, 1)

    def test_the_dense_gate_rejects_an_lse_without_its_unit_dim(self):
        kernel_spec, s, _bufs, arrays = self._dense(
            seq_len={"q": 128, "kv": 128}, mask="causal", fwd={"lse": True}
        )
        arrays["lse"] = _HostArray(R._zeros(s.shape("lse"), "fp32"))
        with pytest.raises(ValueError, match="lse shape"):
            self._validate_dense(kernel_spec, arrays)

    def test_dense_outputs_unpack_to_logical(self):
        spec = _spec(seq_len={"q": 24, "kv": 24}, fwd={"lse": True})
        _req, s, _logical = self._bufs(spec, "gfx950")
        host = {"out": _filled(s.shape("out")), "lse": _filled((2, 4, 24, 1))}
        out, lse = R._fwd_outputs("dense", s, host)
        assert np.array_equal(out, host["out"])
        assert lse.shape == s.shape("lse")
        assert np.array_equal(lse, host["lse"][..., 0])

    def test_the_dense_varlen_gate_rejects_a_kv_length_off_its_tile(self):
        """With a varlen kernel spec (which today's dense candidates do not
        build; ``run`` refuses that selection) the offsets check reads the KV
        lengths: one that is not a multiple of ``block_n`` is refused."""
        import dataclasses

        from kernels.common._attention_dense_varlen import validate_varlen_offsets

        kernel_spec, _s, _bufs, _arrays = self._dense(
            seq_len={"q": 256, "kv": 256}, mask="causal"
        )
        varlen = dataclasses.replace(kernel_spec, varlen=True, ragged=False)
        block_m, block_n = varlen.block_m, varlen.block_n
        cu_q = R._ints([0, block_m, 2 * block_m])
        for lens_kv, ok in (
            ((block_n, block_n), True),
            ((block_n, block_n + 1), False),
        ):
            cu_kv = R._ints([0, lens_kv[0], sum(lens_kv)])
            call = lambda: validate_varlen_offsets(  # noqa: E731
                varlen, _HostArray(cu_q), _HostArray(cu_kv),
                q_tokens=2 * block_m, kv_tokens=sum(lens_kv), device=0,
            )  # fmt: skip
            if ok:
                call()
            else:
                with pytest.raises(ValueError, match="cu_seqlens_kv"):
                    call()

    def test_unified_varlen_lengths(self):
        spec = _spec(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        assert bufs["cu_seqlens_q"].host.tolist() == [0, 3, 8]
        assert bufs["seqused_k"].host.tolist() == [7, 9]
        assert R._unified_problem(req, sum(s.lens_q)).total_q == 8

    def test_unified_lse_is_token_major(self):
        spec = _spec(fwd={"lse": True})
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        assert bufs["lse"].host.shape == (48, 4, 1)

    @pytest.mark.parametrize(
        "arch, kv", [("gfx942", "fp8e4m3fnuz"), ("gfx950", "fp8e4m3")]
    )
    def test_fp8_kv_is_stored_in_the_arch_encoding(self, arch, kv):
        spec = _spec(fp8={"kv": True}, kv_cache={"paged": True})
        req = tailor(spec, arch=arch)["fwd"].request
        assert R._kv_dtype(spec, req) == kv

    def test_fnuz_fp8_buffers_pass_the_unified_gate(self):
        """gfx942's FP8 K / V cache is stored as e4m3 FNUZ bytes, the element
        type the unified binding expects there."""
        spec = _spec(fp8={"kv": True}, kv_cache={"paged": True, "page_size": 16})
        req, s, logical = self._bufs(spec, "gfx942")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        assert bufs["k"].dtype == bufs["v"].dtype == "fp8e4m3fnuz"
        problem = R._unified_problem(req, sum(s.lens_q))
        self._validate(problem, {n: _HostArray(b) for n, b in bufs.items()})

    def test_inputs_are_rounded_to_the_storage_type(self):
        spec = _spec()
        _req, _s, logical = self._bufs(spec, "gfx950")
        assert np.array_equal(round_to(logical["q"], "bf16"), logical["q"])

    def test_a_given_input_of_the_wrong_shape_is_refused(self):
        spec = _spec()
        s = R.logical_shapes(spec)
        with pytest.raises(ValueError, match=r"tensors\['q'\]"):
            R._inputs(s, {"q": np.zeros((1, 2))}, {"q": "bf16"}, seed=0)

    def test_sinks_are_in_the_query_dtype(self):
        spec = _spec(sinks=True)
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        assert bufs["sinks"].dtype == "bf16"

    def test_unified_outputs_unpack_to_logical(self):
        spec = _spec(fwd={"lse": True})
        req, s, _logical = self._bufs(spec, "gfx950")
        host = {"out": _filled((48, 4, 64)), "lse": _filled((48, 4, 1))}
        out, lse = R._fwd_outputs("unified_route", s, host)
        assert np.array_equal(out[1, 0], host["out"][24])
        assert np.array_equal(lse[1, :, 0], host["lse"][24, :, 0])

    def test_dense_varlen_is_token_major(self):
        """Dense kernels read varlen Q / K / V / O as packed tokens with int32
        ``cu_seqlens_q`` / ``cu_seqlens_kv`` and write LSE ``[total_q, Hq, 1]``."""
        spec = _spec(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]},
                     fwd={"lse": True})  # fmt: skip
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("dense", spec, s, req, logical)
        assert set(bufs) == {
            "q",
            "out",
            "k",
            "v",
            "cu_seqlens_q",
            "cu_seqlens_kv",
            "lse",
        }
        assert bufs["q"].host.shape == (8, 4, 64)
        assert bufs["k"].host.shape == (16, 2, 64)
        assert bufs["cu_seqlens_kv"].host.tolist() == [0, 7, 16]
        assert bufs["lse"].host.shape == (8, 4, 1)
        host = {"out": _filled((8, 4, 64)), "lse": _filled((8, 4, 1))}
        out, lse = R._fwd_outputs("dense", s, host)
        assert np.array_equal(out, host["out"])
        assert np.array_equal(lse[:, 1], host["lse"][:, 1, 0])

    def test_dense_refuses_paged_and_bhsd(self):
        for over in ({"kv_cache": {"paged": True}}, {"layout": "bhsd"}):
            spec = _spec(**over)
            req, s, logical = self._bufs(spec, "gfx950")
            with pytest.raises(R.NotRunnable, match="dense kernels read bshd"):
                R.fwd_buffers("dense", spec, s, req, logical)


class TestFwdAbiChoice:
    def _result(self, name, algorithm, spec):
        return SimpleNamespace(
            candidate=SimpleNamespace(name=name, algorithm=algorithm), spec=spec
        )

    def test_unified_route_algorithms(self):
        r = self._result(
            "attention_unified_2d", "unified_2d", SimpleNamespace(path="2d")
        )
        assert R._fwd_abi(r, "gfx950") == "unified_route"

    def test_tuned_unified(self):
        spec = SimpleNamespace(path="3d", kernel_spec=object())
        r = self._result("attention_gfx950_u3d_splitkv_seg2_t1xb", "tuning", spec)
        assert R._fwd_abi(r, "gfx950") == "unified_tuned"

    def test_dense(self):
        spec = SimpleNamespace(path="dense")
        r = self._result("attention_gfx950_dense_grid", "dense", spec)
        assert R._fwd_abi(r, "gfx950") == "dense"

    @pytest.mark.parametrize("arch", ["gfx1100", "gfx1151", "gfx1201"])
    @pytest.mark.parametrize("algorithm", ["wmma_fmha_fwd_v2", "wmma_fmha_decode"])
    @pytest.mark.parametrize("layout", ["dense", "ragged", "paged"])
    def test_rdna_abi_is_the_kernel_spec_layout(self, arch, algorithm, layout):
        spec = SimpleNamespace(layout=layout, dense_q=False, seqused_q=False)
        r = self._result("attention_rdna_wmma", algorithm, spec)
        assert R._fwd_abi(r, arch) == f"rdna_{layout}"

    @pytest.mark.parametrize("flag", ["dense_q", "seqused_q"])
    def test_rdna_tensor_forms_run_does_not_build(self, flag):
        spec = SimpleNamespace(layout="paged", **{flag: True})
        r = self._result("attention_rdna_wmma_prefill", "wmma_fmha_fwd_v2", spec)
        with pytest.raises(R.NotRunnable, match=flag):
            R._fwd_abi(r, "gfx1151")

    def test_an_unknown_rdna_candidate_is_not_run(self):
        spec = SimpleNamespace(layout="dense")
        r = self._result("attention_rdna_other", "other", spec)
        with pytest.raises(R.NotRunnable, match="no tensor builder for RDNA"):
            R._fwd_abi(r, "gfx1151")

    def test_anything_else_is_not_run_yet(self):
        r = self._result("attention_gfx1250_wmma", "wmma", SimpleNamespace())
        with pytest.raises(R.NotRunnable, match="no tensor builder.*gfx1250_wmma"):
            R._fwd_abi(r, "gfx1250")


class _HostTensor(_HostArray):
    """:class:`_HostArray` with the torch-like surface the RDNA bindings read
    (``shape``, ``dtype``, ``stride()``, ``data_ptr()``), as a
    :class:`rocke.runtime.DeviceArray` has."""

    @property
    def shape(self):
        return self.info().shape

    @property
    def dtype(self):
        return self.info().dtype

    def stride(self, dim=None):
        strides = self.info().strides
        return strides if dim is None else strides[dim]

    def data_ptr(self):
        return self.info().data_ptr


class TestRdnaBuffers:
    """``run``'s RDNA packing passes the RDNA binding's own gate
    (``_rdna_validate_and_collect``: shapes, dtypes, strides, alignment, the
    page table and the device check) for each layout and kernel, and the mask
    that gate hands the kernel is the band the reference computes."""

    CASES = {
        "decode_dense_causal": ({"mask": "causal"}, "rdna_dense"),
        "decode_bhsd_lse": ({"layout": "bhsd", "fwd": {"lse": True}}, "rdna_dense"),
        "decode_ragged_lse": (
            {
                "varlen": {"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]},
                "fwd": {"lse": True},
            },
            "rdna_ragged",
        ),
        "decode_paged_lse": (
            {
                "seq_len": {"q": 1, "kv": 40},
                "kv_cache": {"paged": True, "page_size": 16},
                "fwd": {"lse": True},
            },
            "rdna_paged",
        ),
        "decode_paged_sinks": (
            {
                "seq_len": {"q": 1, "kv": 256},
                "kv_cache": {"paged": True},
                "sinks": True,
            },
            "rdna_paged",
        ),
        "prefill_dense_lse": (
            {
                "seq_len": {"q": 256, "kv": 256},
                "mask": "causal",
                "fwd": {"lse": True},
            },
            "rdna_dense",
        ),
        "prefill_ragged_lse": (
            {
                "varlen": {"seq_lens_q": [200, 300], "seq_lens_kv": [200, 300]},
                "mask": "causal",
                "fwd": {"lse": True},
            },
            "rdna_ragged",
        ),
        "prefill_paged_lse": (
            {
                "seq_len": {"q": 256, "kv": 512},
                "kv_cache": {"paged": True, "page_size": 16},
                "fwd": {"lse": True},
            },
            "rdna_paged",
        ),
        "prefill_window": (
            {
                "seq_len": {"q": 256, "kv": 256},
                "mask": {"type": "sliding_window", "left": 8, "right": 4},
            },
            "rdna_dense",
        ),
        "prefill_fp8_kv": (
            {"seq_len": {"q": 256, "kv": 256}, "fp8": {"kv": True}},
            "rdna_dense",
        ),
        "prefill_alibi_causal": (
            {"seq_len": {"q": 256, "kv": 384}, "mask": "causal", "alibi": True},
            "rdna_dense",
        ),
        "prefill_strided_lse": (
            {
                "seq_len": {"q": 256, "kv": 256},
                "layout": _padded_strides(2, 4, 2, 256, 256, 64, 64),
                "mask": "causal",
                "fwd": {"lse": True},
            },
            "rdna_dense",
        ),
        "prefill_bias_per_head": (
            {
                "seq_len": {"q": 256, "kv": 256},
                "mask": "causal",
                "bias": {"broadcast": "per_head"},
            },
            "rdna_dense",
        ),
        "decode_paged_bias": (
            {
                "seq_len": {"q": 1, "kv": 256},
                "kv_cache": {"paged": True},
                "bias": {"broadcast": "full", "dtype": "bf16"},
            },
            "rdna_paged",
        ),
        "decode_paged_alibi": (
            {
                "seq_len": {"q": 1, "kv": 256},
                "kv_cache": {"paged": True},
                "mask": "causal",
                "alibi": True,
            },
            "rdna_paged",
        ),
    }

    @staticmethod
    def _packed(over):
        from dispatch.attention import dispatch_attention

        spec = _spec(**over)
        req = tailor(spec, arch="gfx1151")["fwd"].request
        result = dispatch_attention(req)
        abi = R._fwd_abi(result, "gfx1151")
        s = R.logical_shapes(spec)
        kv = R._kv_dtype(spec, req)
        names = {"q": spec.dtype, "k": kv, "v": kv}
        if spec.sinks:
            names["sinks"] = spec.dtype
        logical = R._inputs(s, {}, names, seed=0)
        if spec.alibi:
            logical["alibi_slopes"] = R.alibi_slopes(s.heads_q)
        if spec.bias is not None:
            logical["attn_bias"] = R._attn_bias(spec, s, {}, 0)
        bufs = R.fwd_buffers(abi, spec, s, req, logical)
        return spec, req, result, abi, s, {n: _HostTensor(b) for n, b in bufs.items()}

    @pytest.mark.parametrize("name", list(CASES))
    def test_buffers_pass_the_rdna_binding_gate(self, name):
        from dispatch.attention.bindings import _rdna_validate_and_collect

        over, abi = self.CASES[name]
        _, req, result, got, _, arrays = self._packed(over)
        assert got == abi
        values = _rdna_validate_and_collect(req, result.spec, arrays)
        assert values["Q"] is arrays["q"] and values["O"] is arrays["out"]
        if req.emit_lse:
            assert values["LSE"] is arrays["lse"]
        if req.use_attn_bias:
            assert values["attn_bias_ptr"] is arrays["attn_bias"]
        if req.use_alibi:
            assert arrays["alibi_slopes"].dtype == "fp32"
            assert arrays["alibi_slopes"].shape == (req.nhead_q,)

    @pytest.mark.parametrize("name", list(CASES))
    def test_the_kernel_mask_is_the_reference_band(self, name):
        from dispatch.attention.gfx1151 import mask_arguments

        spec, req, *_ = self._packed(self.CASES[name][0])
        bottom_right, left, right = mask_arguments(req)
        band = R.reference_band(spec)
        assert (left, right) == (band["left_bound"], band["right_bound"])
        if (left, right) != (-1, -1):  # alignment only matters with a bound
            assert bottom_right == (not band["top_left"])

    def test_a_host_array_fails_the_device_check(self):
        """A host operand next to device ones is refused (the device check
        reads a described array's ordinal; ``None`` is host memory)."""
        from dispatch.attention.bindings import _rdna_validate_and_collect

        _, req, result, _, _, arrays = self._packed(self.CASES["prefill_dense_lse"][0])

        class _OnHost(_HostTensor):
            def info(self):
                return self._buf.info(data_ptr=self._ptr, device=None)

        arrays["k"] = _OnHost(arrays["k"]._buf)
        with pytest.raises(ValueError, match="share one device"):
            _rdna_validate_and_collect(req, result.spec, arrays)

    @pytest.mark.parametrize("name", ["prefill_dense_lse", "prefill_ragged_lse"])
    def test_outputs_unpack_to_the_logical_shapes(self, name):
        _, _, _, abi, s, arrays = self._packed(self.CASES[name][0])
        host = {n: arrays[n].values() for n in ("out", "lse")}
        out, lse = R._fwd_outputs(abi, s, host)
        assert out.shape == s.shape("out")
        assert lse.shape == s.shape("lse")


def _bwd_request_doc(**fields):
    """A Form B backward-only request document (gfx950 general request)."""
    body = {
        "b": 2, "h_q": 8, "h_k": 2, "h_v": 4, "s_q": 24, "s_kv": 40,
        "d_qk": 64, "d_v": 64, "dtype": "bf16", "right_bound": 0,
        "bottom_right": True, "scale": 0.125,
    }  # fmt: skip
    body.update(fields)
    return {
        "schema_version": 1,
        "id": "bwd-split-heads",
        "request": {
            "bwd": {"type": "AttnBwdRequest", "arch": "gfx950", "fields": body}
        },
    }


class TestExplicitStrides:
    LAYOUT = _padded_strides(2, 4, 2, 24, 40, 64, 64)

    def test_logical_arrays_are_bhsd_with_the_spec_strides(self):
        s = R.logical_shapes(_spec(layout=self.LAYOUT))
        assert s.layout == "bhsd"
        assert s.shape("q") == (2, 4, 24, 64)
        assert s.strides == {k: tuple(v) for k, v in self.LAYOUT["strides"].items()}

    def test_a_strided_buffer_places_each_element_at_its_offset(self):
        values = _filled((2, 4, 24, 64))
        strides = tuple(self.LAYOUT["strides"]["q"])
        buf = R.strided_buffer(values, "bf16", strides)
        assert buf.view_shape == values.shape and buf.view_strides == strides
        for idx in ((0, 0, 0, 0), (1, 3, 23, 63), (1, 2, 5, 7)):
            offset = sum(i * st for i, st in zip(idx, strides))
            assert buf.host[offset] == values[idx]
        live = sum(1 for _ in np.ndindex(values.shape))
        assert np.count_nonzero(buf.host) == live - 1  # element 0 is 0.0

    def test_rdna_dense_tensors_carry_the_spec_strides(self):
        spec = _spec(layout=self.LAYOUT)
        req = tailor(spec, arch="gfx1151")["fwd"].request
        assert req.tensor_layout == "bhsd"
        s = R.logical_shapes(spec)
        logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        bufs = R.fwd_buffers("rdna_dense", spec, s, req, logical)
        for name, operand in (("q", "q"), ("k", "k"), ("v", "v"), ("out", "o")):
            assert bufs[name].view_strides == s.strides[operand], name

    @pytest.mark.parametrize("abi", ["unified_route", "unified_tuned", "dense"])
    def test_other_forwards_refuse_the_strides(self, abi):
        """The unified forwards read packed tokens and the dense ones bshd: run
        refuses rather than time a layout the kernel never read."""
        spec = _spec(layout=self.LAYOUT)
        req = tailor(spec, arch="gfx950")["fwd"].request
        s = R.logical_shapes(spec)
        logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        with pytest.raises(R.NotRunnable, match="strides"):
            R.fwd_buffers(abi, spec, s, req, logical)


class TestAdditiveBias:
    @pytest.mark.parametrize(
        "broadcast, shape",
        [
            ("full", (2, 4, 24, 40)),
            ("per_batch", (2, 1, 24, 40)),
            ("per_head", (1, 4, 24, 40)),
            ("shared", (1, 1, 24, 40)),
        ],
    )
    def test_shape_follows_the_broadcast(self, broadcast, shape):
        spec = _spec(bias={"broadcast": broadcast})
        s = R.logical_shapes(spec)
        assert R.bias_shape(spec, s) == shape
        assert R._attn_bias(spec, s, {}, 0).shape == shape

    def test_key_lengths_pad_with_minus_infinity(self):
        spec = _spec(
            bias={"broadcast": "per_batch"}, inputs={"bias_key_lengths": [40, 17]}
        )
        bias = R._attn_bias(spec, R.logical_shapes(spec), {}, 0)
        assert np.isfinite(bias[0]).all()
        assert np.isfinite(bias[1, :, :, :17]).all()
        assert np.isneginf(bias[1, :, :, 17:]).all()

    def test_a_batch_broadcast_bias_cannot_take_different_lengths(self):
        spec = _spec(
            bias={"broadcast": "shared"}, inputs={"bias_key_lengths": [40, 17]}
        )
        with pytest.raises(R.NotRunnable, match="bias_key_lengths"):
            R._attn_bias(spec, R.logical_shapes(spec), {}, 0)

    def test_a_q_dtype_bias_is_rounded(self):
        spec = _spec(bias={"dtype": "bf16"})
        bias = R._attn_bias(spec, R.logical_shapes(spec), {}, 0)
        np.testing.assert_array_equal(bias, round_to(bias, "bf16"))

    def test_the_callers_bias_is_used_and_checked(self):
        spec = _spec(bias={"broadcast": "shared"})
        s = R.logical_shapes(spec)
        mine = np.full((1, 1, 24, 40), 0.25, np.float32)
        np.testing.assert_array_equal(
            R._attn_bias(spec, s, {"attn_bias": mine}, 0), mine
        )
        with pytest.raises(ValueError, match="attn_bias"):
            R._attn_bias(spec, s, {"attn_bias": mine[0]}, 0)
        assert "attn_bias" in R._given_tensors(spec, {"fwd"}, {"attn_bias": mine})

    def test_the_forward_buffer_takes_the_bias_dtype(self):
        for dtype, want in (("fp32", "fp32"), ("bf16", "bf16")):
            spec = _spec(bias={"dtype": dtype})
            req = tailor(spec, arch="gfx950")["fwd"].request
            s = R.logical_shapes(spec)
            logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
            logical["attn_bias"] = R._attn_bias(spec, s, {}, 0)
            bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
            assert bufs["attn_bias"].dtype == want
            assert bufs["attn_bias"].view_shape == (2, 4, 24, 40)

    def test_the_route_broadcasts_size_one_axes(self):
        buf = R._float_buffer(np.zeros((2, 1, 24, 40), np.float32), "fp32")
        got = R._route_bias(_HostTensor(buf))
        assert (
            got["additive_bias_batch_stride"],
            got["additive_bias_head_stride"],
            got["additive_bias_sq_stride"],
        ) == (24 * 40, 0, 40)

    def test_the_reference_adds_the_bias(self):
        spec = _spec(bias={"broadcast": "per_head"}, mask="none")
        s = R.logical_shapes(spec)
        logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        logical["attn_bias"] = R._attn_bias(spec, s, {}, 0)
        band = R.reference_band(spec)
        o, _ = R._reference_fwd(spec, s, logical, 0.125, band=band)
        q = logical["q"][1, 3].astype(np.float64)  # batch 1, query 3: [H, D]
        k = logical["k"][1].astype(np.float64)  # [Skv, Hkv, D]
        v = logical["v"][1].astype(np.float64)
        h = 2  # query head 2 reads KV head 1
        scores = 0.125 * k[:, 1] @ q[h] + logical["attn_bias"][0, h, 3]
        p = np.exp(scores - scores.max())
        want = (p / p.sum()) @ v[:, 1]
        np.testing.assert_allclose(o[24 + 3, h], want, rtol=1e-9)


class TestPagedBackward:
    CASES = {
        "fixed": {"batch": 2, "seq_len": {"q": 96, "kv": 200}},
        "varlen": {"varlen": {"seq_lens_q": [30, 64], "seq_lens_kv": [100, 180]}},
    }

    def _bufs(self, arch, over):
        body = dict(
            BASE,
            heads={"q": 8, "kv": 2},
            head_dim=128,
            mask="causal",
            kv_cache={"paged": True, "page_size": 64},
            bwd={},
            **over,
        )
        spec = load_spec(body)
        tailored = tailor(spec, arch=arch)["bwd"]
        s = R.logical_shapes(spec)
        names = ("q", "k", "v", "out", "do", "lse")
        logical = {n: _filled(s.shape(n)) for n in names}
        R._bwd_runnable(tailored)
        return (s, logical, *R.paged_bwd_buffers(spec, s, tailored.request, logical))

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    @pytest.mark.parametrize("name", list(CASES))
    def test_the_replanned_request_accepts_the_buffers(self, arch, name):
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )
        from kernels.common.attention_bwd_unified_run import (
            check_attn_bwd_unified_inputs,
        )

        s, _logical, bufs, req, table = self._bufs(arch, self.CASES[name])
        result = dispatch_attention_bwd(req)
        assert result.candidate.algorithm == "unified"
        check_attention_bwd_tensors(result, R.bwd_tensor_meta(bufs))
        check_attn_bwd_unified_inputs(
            req.problem,
            cu_seqlens_q=bufs["cu_seqlens_q"].host,
            seq_lens_kv=bufs["seq_lens_kv"].host,
            block_table=table,
        )
        assert req.problem.num_blocks == bufs["k_cache"].host.shape[0]
        assert req.problem.bt_stride == table.shape[1]

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    @pytest.mark.parametrize("name", list(CASES))
    def test_an_exported_tailored_request_runs_unedited(self, arch, name):
        """``tailor`` -> ``request_document`` -> ``load_request`` keeps the
        pool ``tailor`` sized, and ``run`` builds and checks its tensors in it
        without a ``NotRunnable`` (the varlen case needs the zero page)."""
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )
        from dispatch.attention_spec.request_input import load_request, request_document
        from kernels.common.attention_bwd_unified_run import (
            check_attn_bwd_unified_inputs,
        )

        spec = load_spec(
            dict(
                BASE,
                heads={"q": 8, "kv": 2},
                head_dim=128,
                mask="causal",
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
                **self.CASES[name],
            )
        )
        tailored = tailor(spec, arch=arch)
        doc = load_request(request_document(tailored, spec=spec))
        req = doc.bwd.request
        assert req.problem.num_blocks == tailored["bwd"].request.problem.num_blocks
        R._bwd_runnable(tailor(doc)["bwd"])
        shapes = R.request_shapes(doc)
        logical = {
            n: _filled(shapes.shape(n)) for n in ("q", "k", "v", "out", "do", "lse")
        }
        bufs, packed_req, table = R.paged_bwd_buffers(doc, shapes, req, logical)
        assert packed_req is req
        assert bufs["k_cache"].host.shape[0] == req.problem.num_blocks
        check_attention_bwd_tensors(
            dispatch_attention_bwd(packed_req), R.bwd_tensor_meta(bufs)
        )
        check_attn_bwd_unified_inputs(
            req.problem,
            cu_seqlens_q=bufs["cu_seqlens_q"].host,
            seq_lens_kv=bufs["seq_lens_kv"].host,
            block_table=table,
        )
        for kv in ("k", "v"):
            np.testing.assert_array_equal(
                R.unpage(shapes, bufs[f"{kv}_cache"].host, table, kv), logical[kv]
            )

    @pytest.mark.parametrize("name", list(CASES))
    def test_unpage_inverts_the_cache(self, name):
        s, logical, bufs, _req, table = self._bufs("gfx950", self.CASES[name])
        back = R.unpage(s, bufs["k_cache"].host, table, "k")
        for b in range(s.batch):
            n = s.lens_kv[b]
            np.testing.assert_array_equal(
                s.rows(back, "k", b), s.rows(logical["k"], "k", b)[:n]
            )

    def test_q_side_tensors_are_tokens(self):
        s, logical, bufs, *_ = self._bufs("gfx950", self.CASES["fixed"])
        np.testing.assert_array_equal(bufs["q"].host, s.tokens(logical["q"], "q"))
        assert bufs["lse"].host.shape == (2 * 96, 8)
        assert not bufs["dk_cache"].host.any() and not bufs["dq"].host.any()

    def test_a_non_packed_form_b_request_is_refused(self):
        spec = load_spec(
            dict(
                BASE,
                heads={"q": 8, "kv": 2},
                head_dim=128,
                batch=2,
                seq_len={"q": 96, "kv": 200},
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
            )
        )
        tailored = tailor(spec, arch="gfx950")["bwd"]
        p = tailored.request.problem
        strided = dict(p.strides or {}, q=(8 * 128 + 64, 128, 1))
        req = dataclasses.replace(
            tailored.request, problem=dataclasses.replace(p, strides=strided)
        )
        with pytest.raises(R.NotRunnable, match="q strides"):
            R._bwd_runnable(dataclasses.replace(tailored, request=req))

    @pytest.mark.parametrize(
        "field, value",
        [
            ("block_table_dtype", "int64"),
            ("cu_seqlens_dtype", "int64"),
            ("seq_lens_dtype", "int64"),
            ("block_table_dims", (2, 7)),
        ],
    )
    def test_index_tensors_run_does_not_build_are_refused(self, field, value):
        """``run`` builds int32 index tensors and a [num_seqs,
        max_blocks_per_seq] table; a request asking for others is refused,
        naming the field, before anything is built."""
        spec = load_spec(
            dict(
                BASE,
                batch=2,
                seq_len={"q": 64, "kv": 128},
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
            )
        )
        tailored = tailor(spec, arch="gfx950")["bwd"]
        R._bwd_runnable(tailored)
        p = dataclasses.replace(tailored.request.problem, **{field: value})
        req = dataclasses.replace(tailored.request, problem=p)
        with pytest.raises(R.NotRunnable, match=f"^{field}: "):
            R._bwd_runnable(dataclasses.replace(tailored, request=req))

    def test_form_b_shapes_without_runtime_lengths_are_even(self):
        p = SimpleNamespace(
            num_seqs=2, h_q=8, h_kv=2, d_qk=128, d_v=128, total_q=192,
            max_seqlen_q=96, max_seqlen_kv=200,
        )  # fmt: skip
        s = R._paged_bwd_shapes(p, None)
        assert (s.lens_q, s.lens_kv, s.varlen) == ((96, 96), (200, 200), False)
        with pytest.raises(R.NotRunnable, match="seq_lens_q"):
            R._paged_bwd_shapes(SimpleNamespace(**{**vars(p), "total_q": 150}), None)
        rt = SimpleNamespace(seq_lens_q=(50, 100), seq_lens_kv=(120, 200))
        s = R._paged_bwd_shapes(SimpleNamespace(**{**vars(p), "total_q": 150}), rt)
        assert (s.lens_q, s.varlen) == ((50, 100), True)

    @pytest.mark.parametrize("num_blocks", [5, 20])  # 4 live pages + a zero page
    @pytest.mark.parametrize("bt_stride", [None, 7])
    def test_form_b_keeps_reserved_pool_and_table_geometry(self, num_blocks, bt_stride):
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )
        from dispatch.attention_spec.request_input import load_request, request_document

        spec = load_spec(
            dict(
                BASE,
                batch=2,
                seq_len={"q": 64, "kv": 128},
                mask="causal",
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
            )
        )
        raw = request_document(tailor(spec, arch="gfx950"))
        raw["request"]["bwd"]["fields"].update(
            num_blocks=num_blocks,
            max_blocks_per_seq=5,
            bt_stride=bt_stride,
        )
        doc = load_request(raw)
        req = doc.bwd.request
        shapes = R.request_shapes(doc)
        logical = {
            n: _filled(shapes.shape(n)) for n in ("q", "k", "v", "out", "do", "lse")
        }
        bufs, packed_req, table = R.paged_bwd_buffers(doc, shapes, req, logical)
        assert packed_req is req
        assert table.shape == (2, 5 if bt_stride is None else bt_stride)
        assert bufs["k_cache"].host.shape == (num_blocks, 64, 2, 64)
        check_attention_bwd_tensors(
            dispatch_attention_bwd(packed_req), R.bwd_tensor_meta(bufs)
        )
        for name in ("k", "v"):
            np.testing.assert_array_equal(
                R.unpage(shapes, bufs[f"{name}_cache"].host, table, name), logical[name]
            )
        # Unused slots name one page no sequence owns, and it holds zeros.
        live = {int(x) for x in table[:, :2].ravel()}
        unused = {int(x) for x in table[:, 2:].ravel()}
        assert len(live) == 4 and len(unused) == 1 and not live & unused
        assert not bufs["k_cache"].host[unused.pop()].any()

    def _form_b_doc(self, **fields):
        from dispatch.attention_spec.request_input import load_request, request_document

        spec = load_spec(
            dict(
                BASE,
                batch=2,
                seq_len={"q": 64, "kv": 128},
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
            )
        )
        raw = request_document(tailor(spec, arch="gfx950"))
        raw["request"]["bwd"]["fields"].update(fields)
        return load_request(raw)

    def test_form_b_pool_of_exactly_the_live_pages_runs_when_rows_are_full(self):
        """2 x 128 keys in pages of 64 fill both slots of every row: no slot
        names a zero page, so the 4 live pages are the whole pool."""
        doc = self._form_b_doc()
        p = doc.bwd.request.problem
        assert (p.num_blocks, p.max_blocks_per_seq) == (4, 2)
        R._bwd_runnable(tailor(doc)["bwd"])
        table, zero_page, num_pages = R._request_bwd_table(p, R.request_shapes(doc))
        assert zero_page is None and num_pages == 4
        assert sorted(table.ravel().tolist()) == [0, 1, 2, 3]

    def test_form_b_pool_without_a_needed_zero_page_is_refused(self):
        """A third table slot per row is unused, so it needs a zero page."""
        doc = self._form_b_doc(num_blocks=4, max_blocks_per_seq=3)
        with pytest.raises(R.NotRunnable, match=r"one zero page.*\(5\)"):
            R._bwd_runnable(tailor(doc)["bwd"])

    def test_form_b_pool_that_requires_shared_pages_is_refused_before_launch(self):
        from dispatch.attention_spec.request_input import load_request, request_document

        spec = load_spec(
            dict(
                BASE,
                batch=2,
                seq_len={"q": 64, "kv": 128},
                kv_cache={"paged": True, "page_size": 64},
                bwd={},
            )
        )
        raw = request_document(tailor(spec, arch="gfx950"))
        raw["request"]["bwd"]["fields"]["num_blocks"] = 3
        doc = load_request(raw)
        with pytest.raises(R.NotRunnable, match="num_blocks.*4 disjoint pages"):
            R._bwd_runnable(tailor(doc)["bwd"])


class TestPackedQkvBackward:
    def _bufs(self, arch="gfx950"):
        spec = load_spec(
            dict(BASE, heads={"q": 4}, batch=2, seq_len={"q": 24}, mask="causal",
                 layout="packed_qkv", bwd={})
        )  # fmt: skip
        tailored = tailor(spec, arch=arch)["bwd"]
        s = R.logical_shapes(spec)
        logical = {n: _filled(s.shape(n)) for n in ("q", "k", "v", "out", "do", "lse")}
        return (
            s,
            logical,
            tailored,
            R.bwd_buffers(spec, s, tailored.request.problem, logical),
        )

    def test_logical_arrays_are_bshd(self):
        s, *_ = self._bufs()
        assert (s.layout, s.packed_qkv, s.shape("q")) == ("bshd", True, (2, 24, 4, 64))

    def test_q_k_v_are_views_of_one_buffer(self):
        _s, logical, _t, bufs = self._bufs()
        for i, (role, base) in enumerate(
            (("q", "qkv"), ("k", "qkv"), ("v", "qkv"),
             ("dq", "dqkv"), ("dk", "dqkv"), ("dv", "dqkv"))
        ):  # fmt: skip
            assert bufs[role].base == base
            assert bufs[role].host is bufs[base].host
            assert bufs[role].offset == (i % 3) * 4 * 64
        for name in ("q", "k", "v"):
            buf = bufs[name]
            view = np.lib.stride_tricks.as_strided(
                buf.host.reshape(-1)[buf.offset :],
                shape=buf.view_shape,
                strides=tuple(x * 4 for x in buf.view_strides),
            )
            np.testing.assert_array_equal(view.transpose(0, 2, 1, 3), logical[name])

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    def test_the_request_accepts_the_views(self, arch):
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )

        _s, _logical, tailored, bufs = self._bufs(arch)
        meta = R.bwd_tensor_meta(bufs)
        assert "qkv" not in meta and "dqkv" not in meta
        assert meta["k"].nbytes == (bufs["qkv"].host.size - 4 * 64) * 2
        check_attention_bwd_tensors(dispatch_attention_bwd(tailored.request), meta)

    def test_the_view_info_starts_at_the_offset(self):
        _s, _logical, _t, bufs = self._bufs()
        info = bufs["v"].info(data_ptr=4096)
        assert info.data_ptr == 4096 + 2 * 4 * 64 * 2
        assert info.backed_elements == bufs["qkv"].host.size - 2 * 4 * 64


class TestDistinctKvHeads:
    """A Form B backward with ``h_k != h_v``: V and dV get their own head count."""

    def _doc(self, **fields):
        from dispatch.attention_spec.request_input import load_request

        return load_request(_bwd_request_doc(**fields))

    def test_v_side_takes_h_v(self):
        s = R.request_shapes(self._doc())  # no strides: bhsd
        assert s.shape("k") == s.shape("dk") == (2, 2, 40, 64)
        assert s.shape("v") == s.shape("dv") == (2, 4, 40, 64)
        assert s.shape("q") == (2, 8, 24, 64)

    def test_equal_heads_keep_one_count(self):
        assert R.request_shapes(self._doc(h_v=2)).heads_v is None

    def test_the_request_accepts_the_buffers(self):
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )

        doc = self._doc()
        s = R.request_shapes(doc)
        names = ("q", "k", "v", "out", "do", "dq", "dk", "dv", "lse")
        logical = {n: _filled(s.shape(n)) for n in names}
        problem = doc.bwd.request.problem
        bufs = R.bwd_buffers(doc, s, problem, logical)
        assert bufs["v"].view_shape[1] == bufs["dv"].view_shape[1] == 4  # [B, H, S, D]
        check_attention_bwd_tensors(
            dispatch_attention_bwd(doc.bwd.request), R.bwd_tensor_meta(bufs)
        )


class TestBackwardBuffers:
    CASES = [
        {"batch": 2, "seq_len": {"q": 24, "kv": 40}},
        {"batch": 2, "seq_len": {"q": 24, "kv": 40}, "layout": "bhsd"},
        {"varlen": {"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}},
        {
            "batch": 2,
            "seq_len": {"q": 24, "kv": 40},
            "layout": _padded_strides(2, 4, 2, 24, 40, 64, 64),
        },
    ]
    IDS = ["bshd", "bhsd", "varlen", "strides"]

    def _bufs(self, **over):
        spec = load_spec(dict(BASE, bwd={}, **over))
        req = tailor(spec, arch="gfx950")["bwd"].request
        s = R.logical_shapes(spec)
        names = ("q", "k", "v", "out", "do", "dq", "dk", "dv", "lse")
        logical = {n: _filled(s.shape(n)) for n in names}
        return spec, req, s, logical, R.bwd_buffers(spec, s, req.problem, logical)

    @pytest.mark.parametrize("over", CASES, ids=IDS)
    def test_the_request_accepts_the_buffers(self, over):
        from dispatch.attention_bwd.registry import (
            check_attention_bwd_tensors,
            dispatch_attention_bwd,
        )

        _spec_, req, _s, _logical, bufs = self._bufs(**over)
        check_attention_bwd_tensors(
            dispatch_attention_bwd(req), R.bwd_tensor_meta(bufs)
        )

    @pytest.mark.parametrize("over", CASES, ids=IDS)
    def test_views_carry_the_tailored_strides(self, over):
        spec, _req, s, _logical, bufs = self._bufs(**over)
        for role, want in bwd_strides(spec).items():
            if s.varlen:  # THD views are [T, H, D]: (token, head, dim)
                want = (want[2], want[1], want[3])
            assert bufs[role].view_strides == want, role

    def test_the_bshd_view_reads_the_logical_element(self):
        _spec_, _req, _s, logical, bufs = self._bufs(
            batch=2, seq_len={"q": 24, "kv": 40}
        )
        q = bufs["q"]
        b, h, t, d = 1, 3, 5, 7
        offset = sum(i * st for i, st in zip((b, h, t, d), q.view_strides))
        assert q.host.reshape(-1)[offset] == logical["q"][b, t, h, d]

    def test_the_lse_keeps_its_values_in_the_request_strides(self):
        _spec_, _req, _s, logical, bufs = self._bufs(
            batch=2, seq_len={"q": 24, "kv": 40}
        )
        lse = bufs["lse"]
        view = np.lib.stride_tricks.as_strided(
            lse.host, shape=lse.view_shape, strides=[st * 4 for st in lse.view_strides]
        )
        assert np.array_equal(view, logical["lse"])

    def test_the_lse_is_placed_through_the_plan_strides(self, monkeypatch):
        """A non-dense LSE layout from the plan (token-major, padded batches):
        every logical element lands at the plan's offset, so a builder that
        ignored ``lse_kernarg_strides`` and wrote a dense LSE fails."""
        import kernels.common.attention_bwd_plan as plan

        strides = (24 * 4 + 5, 1, 4)  # (batch, head, token); Hq 4, Sq 24
        monkeypatch.setattr(plan, "lse_kernarg_strides", lambda problem: strides)
        _spec_, _req, _s, logical, bufs = self._bufs(
            batch=2, seq_len={"q": 24, "kv": 40}
        )
        lse = bufs["lse"]
        assert lse.view_strides == strides
        flat = lse.host.reshape(-1)
        for b, h, t in ((0, 0, 0), (1, 3, 23), (1, 2, 7), (0, 1, 11)):
            offset = b * strides[0] + h * strides[1] + t * strides[2]
            assert flat[offset] == logical["lse"][b, h, t]

    def test_thd_offsets_are_element_offsets(self):
        *_rest, bufs = self._bufs(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        assert bufs["offsets_q"].host.tolist() == [0, 3 * 4 * 64, 8 * 4 * 64]
        assert bufs["offsets_kv"].host.tolist() == [0, 7 * 2 * 64, 16 * 2 * 64]

    def test_an_i32_offset_past_2_31_is_refused(self):
        # Hkv 8, D 128: two 2^20-token sequences end at element 2^31.
        with pytest.raises(ValueError, match="offsets_kv.*do not fit i32"):
            R._ints([0, 2**30, 2**31], "i32", name="offsets_kv")

    def test_bwd_buffers_refuse_a_thd_offset_past_2_31(self, monkeypatch):
        """Through ``bwd_buffers``: KV token rows of 1024 elements and two
        2^20-token sequences put the last offset at 2^31, past an i32 request's
        offsets (the arrays stay small; only the lengths are long)."""
        import kernels.common.attention_bwd_plan as plan

        monkeypatch.setattr(plan, "lse_kernarg_strides", lambda problem: (0, 1, 8))
        spec = load_spec(dict(BASE, heads={"q": 8, "kv": 8}, head_dim=128, bwd={},
                              varlen={"seq_lens_q": [1, 1],
                                      "seq_lens_kv": [2**20, 2**20]}))  # fmt: skip
        s = R.logical_shapes(spec)
        logical = {n: np.zeros((2, 8, 128), np.float32)
                   for n in ("q", "k", "v", "out", "do", "dq", "dk", "dv")}  # fmt: skip
        logical["lse"] = np.zeros((2, 8), np.float32)
        problem = SimpleNamespace(ragged_offset_dtype="int32")
        with pytest.raises(ValueError, match="offsets_kv.*do not fit i32"):
            R.bwd_buffers(spec, s, problem, logical)

    @pytest.mark.parametrize(
        "name, values, match",
        [
            ("offsets_q", lambda o: o[[0, 2, 1]], "decreases"),
            ("offsets_kv", lambda o: o + np.array([0, 1, 1]), "whole token"),
            ("offsets_kv", lambda o: o + 2 * 64, "ends at token 17"),  # 1 token on
        ],
        ids=["not_monotonic", "not_a_whole_token", "past_the_token_extent"],
    )
    def test_a_broken_thd_offset_is_refused(self, name, values, match):
        """The backward kernels' own length check runs on the offsets
        ``bwd_buffers`` builds: each mutation is refused."""
        _spec_, req, s, _logical, bufs = self._bufs(
            varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}
        )
        R.check_bwd_offsets(req.problem, s, bufs)  # the built offsets pass
        broken = dict(bufs)
        host = bufs[name].host
        broken[name] = R.Buffer(values(host).astype(host.dtype), bufs[name].dtype)
        with pytest.raises(ValueError, match=match):
            R.check_bwd_offsets(req.problem, s, broken)

    def test_bwd_buffers_runs_the_offset_check(self, monkeypatch):
        """``bwd_buffers`` itself checks the offsets it builds (a direct caller,
        such as a benchmark harness, gets the check too)."""
        seen = []
        monkeypatch.setattr(
            R, "check_bwd_offsets", lambda problem, s, bufs: seen.append(bufs)
        )
        *_rest, bufs = self._bufs(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        assert len(seen) == 1
        assert seen[0]["offsets_kv"] is bufs["offsets_kv"]

    def test_a_wrong_shape_out_or_lse_is_refused(self):
        spec = load_spec(dict(BASE, batch=2, seq_len={"q": 24}, bwd={}))
        tailored = tailor(spec, arch="gfx950")["bwd"]
        s = R.logical_shapes(spec)
        given = {"out": np.zeros((1, 2)), "lse": np.zeros(s.shape("lse"))}
        with pytest.raises(ValueError, match=r"tensors\['out'\]"):
            R._run_bwd(tailored, s, given, None, seed=0, iters=0, warmup=0, batches=1)


class TestIndexBuffers:
    def test_an_index_buffer_must_hold_its_width(self):
        with pytest.raises(ValueError, match="i32 buffer: holds int64"):
            R._encode(np.arange(4, dtype=np.int64), "i32")

    def test_ints_builds_the_width_it_names(self):
        assert R._ints([1, 2], "i64").host.dtype == np.int64
        assert R._ints([1, 2]).host.dtype == np.int32


class TestReferenceBand:
    @pytest.mark.parametrize(
        "mask, want",
        [
            ("none", (-1, -1, True)),
            ("causal", (-1, 0, False)),
            ({"type": "causal", "align": "top_left"}, (-1, 0, True)),
            ({"type": "sliding_window", "left": 8}, (7, 0, False)),
            ({"type": "sliding_window", "left": 8, "right": 4}, (7, 4, False)),
            ({"type": "sliding_window", "left": 8, "right": None}, (7, -1, False)),
        ],
    )
    def test_spec_mask_to_reference_bounds(self, mask, want):
        band = R.reference_band(_spec(mask=mask))
        assert (band["left_bound"], band["right_bound"], band["top_left"]) == want

    def test_a_window_of_l_keeps_l_keys(self):
        """Given the mapped bounds, the reference keeps exactly ``L`` keys per
        row (the diagonal included) for a spec ``left = L``."""
        from rocke.numeric.sdpa_reference import sdpa_reference

        spec = _spec(
            batch=1, seq_len={"q": 6}, heads={"q": 1}, head_dim=8,
            mask={"type": "sliding_window", "left": 3},
        )  # fmt: skip
        q = np.zeros((6, 1, 8))
        k = np.zeros((6, 1, 8))
        v = np.zeros((6, 1, 8))
        v[:, 0, :6] = np.eye(6)
        o, _lse = sdpa_reference(
            q, k, v, q_offsets=(0, 6), kv_offsets=(0, 6), **R.reference_band(spec)
        )
        # Uniform scores: each row averages the one-hot rows of the keys it keeps.
        assert (o[:, 0, :6] > 0).sum(axis=1).tolist() == [1, 2, 3, 3, 3, 3]


@pytest.mark.parametrize(
    "mask, lens",
    [
        ("causal", {"seq_len": {"q": 12, "kv": 5}}),
        ({"type": "causal", "align": "top_left"}, {"seq_len": {"q": 12, "kv": 5}}),
        ({"type": "sliding_window", "left": 2}, {"seq_len": {"q": 12, "kv": 5}}),
        ({"type": "sliding_window", "left": 2, "right": None,
          "align": "top_left"}, {"seq_len": {"q": 9, "kv": 12}}),
        ({"type": "sliding_window", "left": 3, "right": 2},
         {"varlen": {"seq_lens_q": [7, 2], "seq_lens_kv": [3, 9]}}),
        ("none", {"seq_len": {"q": 6, "kv": 4}}),
    ],
    ids=["causal_br", "causal_tl", "window_br", "window_tl_open", "varlen", "none"],
)  # fmt: skip
def test_dead_rows_are_the_reference_empty_rows(mask, lens):
    """``_dead_query_rows`` re-derives the band; it must name exactly the rows
    whose reference LSE is ``-inf`` (no key in the mask)."""
    from rocke.numeric.sdpa_reference import sdpa_reference

    spec = _spec(mask=mask, **lens)
    s = R.logical_shapes(spec)
    logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
    _o, lse = sdpa_reference(
        *(s.tokens(logical[n], n) for n in ("q", "k", "v")),
        q_offsets=s.cu_q, kv_offsets=s.cu_kv, **R.reference_band(spec),
    )  # fmt: skip
    empty = np.isneginf(lse).all(axis=1)
    assert np.array_equal(R._dead_query_rows(spec, s), empty)


class TestMaxAbsError:
    def test_finite_cells_are_compared(self):
        assert R.max_abs_error(np.array([1.0, 2.5]), np.array([1.0, 2.0])) == 0.5

    def test_matching_empty_rows_are_ignored(self):
        assert (
            R.max_abs_error(np.array([-np.inf, 1.0]), np.array([-np.inf, 1.0])) == 0.0
        )

    def test_a_finite_value_for_an_empty_row_fails(self):
        assert R.max_abs_error(np.array([0.0]), np.array([-np.inf])) == float("inf")

    def test_a_nan_output_fails(self):
        assert R.max_abs_error(np.array([np.nan]), np.array([1.0])) == float("inf")

    @pytest.mark.parametrize("got", [np.nan, np.inf])
    def test_nan_or_plus_inf_for_an_empty_row_fails(self, got):
        assert R.max_abs_error(np.array([got, 1.0]), np.array([-np.inf, 1.0])) == (
            float("inf")
        )


class TestNotRunnable:
    @pytest.mark.parametrize(
        "over, field",
        [
            ({"bias": {}, "bwd": {}}, "bias"),
            ({"bias": {}, "varlen": {"seq_lens_q": [3, 5]}}, "bias"),
            ({"alibi": True, "bwd": {}}, "alibi"),
        ],
    )
    def test_features_without_inputs_raise(self, over, field):
        with pytest.raises(R.NotRunnable, match=field):
            R._not_runnable(_spec(**over))

    def test_a_forward_alibi_is_runnable(self):
        R._not_runnable(_spec(alibi=True))

    def test_a_forward_bias_is_runnable(self):
        R._not_runnable(_spec(bias={}))

    @pytest.mark.parametrize(
        "over, field", [({"alibi": True}, "alibi"), ({"bias": {}}, "bias")]
    )
    def test_the_backward_builder_refuses_them(self, over, field):
        spec = load_spec(dict(BASE, batch=2, seq_len={"q": 24}, bwd={}, **over))
        s = R.logical_shapes(spec)
        logical = {n: np.zeros(s.shape(n), np.float32)
                   for n in ("q", "k", "v", "out", "do", "lse")}  # fmt: skip
        with pytest.raises(R.NotRunnable, match=field):
            R.bwd_buffers(spec, s, SimpleNamespace(), logical)

    def test_overlapping_strides_are_refused(self):
        layout = _padded_strides(2, 4, 2, 24, 40, 64, 64)
        layout["strides"]["k"][0] = 0  # both batches read one K
        with pytest.raises(R.NotRunnable, match="k strides"):
            R.logical_shapes(_spec(layout=layout))

    def test_a_dense_kernel_refuses_explicit_strides(self):
        spec = _spec(layout=_padded_strides(2, 4, 2, 24, 40, 64, 64))
        with pytest.raises(R.NotRunnable, match="explicit strides"):
            R._check_dense_tensors("dense", spec, R.logical_shapes(spec))

    def test_not_runnable_is_a_not_implemented_error(self):
        assert issubclass(R.NotRunnable, NotImplementedError)


class TestTolerance:
    def test_the_values_are_the_hipdnn_tables(self):
        """``run``'s copies of the hipDNN test tolerances cannot drift."""
        from tests.sdpa.bwd_cases import ROW_FLOOR_BWD, TOLERANCE_BWD, kv_growth
        from tests.sdpa.helpers import TOLERANCE_LSE

        assert R._TOLERANCE == {
            dtype: (t["atol"], t["rtol"]) for dtype, t in TOLERANCE_BWD.items()
        }
        assert R._LSE_TOLERANCE == tuple(TOLERANCE_LSE)
        assert R._ROW_FLOOR == ROW_FLOOR_BWD
        for kv in (1, 1024, 4096, 131072):
            case = SimpleNamespace(lens=lambda kv=kv: ([1], [kv]))
            assert R.kv_growth(kv) == kv_growth(case)

    def test_fp8_kv_takes_its_dtype_values(self):
        fp8 = _spec(fp8={"kv": True}, kv_cache={"paged": True})
        assert R.default_tolerance(fp8) == R.default_tolerance(_spec())

    def test_the_bound_scales_with_the_reference(self):
        tol = (1e-3, 2.5e-2)
        assert R.tolerance_bound(np.array([0.1]), tol, 512) == pytest.approx(
            1e-3 + 2.5e-3
        )
        assert R.tolerance_bound(np.array([-np.inf, 10.0]), tol, 512) == (
            pytest.approx(1e-3 + 0.25)
        )

    def test_only_the_backward_bound_grows_with_the_kv_length(self):
        tol = (0.0, 1e-2)
        want = np.array([1.0])
        assert R.tolerance_bound(want, tol, 4096, "fwd") == pytest.approx(1e-2)
        assert R.tolerance_bound(want, tol, 4096, "bwd") == pytest.approx(2e-2)

    def test_the_backward_growth_is_capped_at_one_half(self):
        want = np.array([1.0])
        assert R.tolerance_bound(want, (0.0, 2.5e-2), 1 << 30, "bwd") == 0.5

    def test_lse_bounds_are_per_element(self):
        bounds = R.lse_bounds(np.array([0.0, 10.0, -np.inf]))
        assert bounds[:2] == pytest.approx([1e-2, 1e-2 + 0.1])
        assert bounds[2] == np.inf


def test_dense_varlen_needs_a_varlen_kernel_spec():
    """A dense selection launches varlen tensors only when its kernel spec is
    varlen (today's dense candidates build a non-varlen spec)."""
    assert not R._dense_varlen(
        SimpleNamespace(kernel_spec=SimpleNamespace(varlen=False))
    )
    assert R._dense_varlen(SimpleNamespace(kernel_spec=SimpleNamespace(varlen=True)))
    assert not R._dense_varlen(SimpleNamespace())


class TestUnifiedRouteLaunch:
    """The production unified route reuses one prepared split-KV execution
    across timed launches (as strided_decode and the decode benchmarks do), and
    launches per call on the other paths; it reports the path it takes."""

    def _launch(self, monkeypatch, path):
        import kernels.common.attention_unified as au

        calls = {"prepare": 0, "run": 0, "launch": 0, "close": 0}

        class _Execution:
            def launch(self):
                calls["launch"] += 1

            def close(self):
                calls["close"] += 1

        def prepare(**arguments):
            calls["prepare"] += 1
            assert arguments["backend"] == "auto"
            return _Execution()

        def run(**arguments):
            calls["run"] += 1

        monkeypatch.setattr(au, "auto_launch_path", lambda problem, arch: path)
        monkeypatch.setattr(au, "prepare_unified_attention_torch", prepare)
        monkeypatch.setattr(au, "run_unified_attention_torch", run)
        request, shapes, arrays = self._arrays()
        launch, close, launched = R._unified_route_launch(
            request, shapes, arrays, {"softmax_scale": 0.125}
        )
        assert launched == path
        for _ in range(3):
            launch()
        if close is not None:
            close()
        return calls

    @staticmethod
    def _arrays():
        spec = _spec(kv_cache={"paged": True, "page_size": 16})
        request = tailor(spec, arch="gfx950")["fwd"].request
        shapes = R.logical_shapes(spec)
        logical = R._inputs(shapes, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        bufs = R.fwd_buffers("unified_route", spec, shapes, request, logical)
        return request, shapes, {n: _HostArray(b) for n, b in bufs.items()}

    def test_a_broken_table_is_refused_before_any_launch(self, monkeypatch):
        """``run``'s own buffers pass the unified binding's gate on the way in
        (above); a table entry past the pool is refused before prepare / launch."""
        import kernels.common.attention_unified as au

        def must_not_run(**arguments):
            raise AssertionError("launched past the gate")

        monkeypatch.setattr(au, "auto_launch_path", lambda problem, arch: "3d")
        monkeypatch.setattr(au, "prepare_unified_attention_torch", must_not_run)
        monkeypatch.setattr(au, "run_unified_attention_torch", must_not_run)
        request, shapes, arrays = self._arrays()
        table = arrays["block_table"]._buf.host.copy()
        table[0, 0] = 999
        arrays["block_table"] = _HostArray(R.Buffer(table, "i32"))
        with pytest.raises(ValueError, match="outside"):
            R._unified_route_launch(request, shapes, arrays, {"softmax_scale": 0.1})

    def test_split_kv_is_prepared_once_and_closed(self, monkeypatch):
        calls = self._launch(monkeypatch, "3d")
        assert calls == {"prepare": 1, "run": 0, "launch": 3, "close": 1}

    @pytest.mark.parametrize("path", ["2d", "scalar"])
    def test_other_paths_launch_per_call(self, monkeypatch, path):
        calls = self._launch(monkeypatch, path)
        assert calls == {"prepare": 0, "run": 3, "launch": 0, "close": 0}


class TestAlibi:
    def test_power_of_two_heads_take_the_geometric_schedule(self):
        np.testing.assert_allclose(
            R.alibi_slopes(8), [2.0 ** -(i + 1) for i in range(8)], rtol=1e-7
        )

    def test_other_head_counts_extend_from_the_next_power(self):
        slopes = R.alibi_slopes(12)
        np.testing.assert_allclose(slopes[:8], R.alibi_slopes(8), rtol=1e-7)
        np.testing.assert_allclose(slopes[8:], R.alibi_slopes(16)[0::2][:4], rtol=1e-7)
        assert slopes.dtype == np.float32 and slopes.shape == (12,)

    @pytest.mark.parametrize("top_left", [True, False])
    def test_the_bias_is_slope_times_key_minus_context(self, top_left):
        spec = _spec(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        s = R.logical_shapes(spec)
        slopes = R.alibi_slopes(s.heads_q)
        bias = R.alibi_bias(s, slopes, top_left=top_left)
        assert bias.shape == (2, s.heads_q, 5, 9)
        for b, (q_len, kv_len) in enumerate(zip(s.lens_q, s.lens_kv)):
            ctx = 0 if top_left else kv_len - q_len
            for h in (0, s.heads_q - 1):
                want = slopes[h] * (np.arange(9) - ctx)
                for q in range(q_len):  # not a function of the query row
                    np.testing.assert_allclose(bias[b, h, q], want)

    def test_zero_slopes_leave_the_reference_unchanged(self):
        spec = _spec(mask="causal")
        s = R.logical_shapes(spec)
        logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        plain = R._reference_fwd(spec, s, logical, 0.125)
        zero = dict(logical, alibi_slopes=np.zeros(s.heads_q, np.float32))
        with_zero = R._reference_fwd(spec, s, zero, 0.125)
        np.testing.assert_array_equal(plain[0], with_zero[0])

    def test_slopes_change_the_reference(self):
        spec = _spec(mask="causal")
        s = R.logical_shapes(spec)
        logical = R._inputs(s, {}, {"q": "bf16", "k": "bf16", "v": "bf16"}, seed=0)
        plain = R._reference_fwd(spec, s, logical, 0.125)
        sloped = dict(logical, alibi_slopes=R.alibi_slopes(s.heads_q))
        assert not np.allclose(plain[0], R._reference_fwd(spec, s, sloped, 0.125)[0])

    def test_caller_slopes_are_checked(self):
        s = R.logical_shapes(_spec(alibi=True))
        good = np.linspace(0.1, 0.4, s.heads_q)
        np.testing.assert_array_equal(
            R._slopes(s, {"alibi_slopes": good}), good.astype(np.float32)
        )
        with pytest.raises(ValueError, match="shape"):
            R._slopes(s, {"alibi_slopes": np.zeros(s.heads_q + 1)})
        with pytest.raises(ValueError, match="finite"):
            R._slopes(s, {"alibi_slopes": np.full(s.heads_q, np.nan)})

    def test_slopes_are_a_given_tensor_only_with_alibi(self):
        assert R._given_tensors(_spec(alibi=True), {"fwd"}, {"alibi_slopes": [0.1]})
        with pytest.raises(ValueError, match="alibi_slopes"):
            R._given_tensors(_spec(), {"fwd"}, {"alibi_slopes": [0.1]})


# ------------------------------------------------------------ baseline inputs


class TestBaselineInputs:
    """``baseline_inputs`` is the draw ``run`` launches with, so a benchmark
    baseline times and checks the same data."""

    def _spec(self, **body):
        return load_spec(
            {"schema_version": 1, "dtype": "bf16", "batch": 2, "heads": {"q": 4, "kv": 2},
             "seq_len": {"q": 8, "kv": 12}, "head_dim": 16, "fwd": {}, **body}
        )  # fmt: skip

    def test_forward_is_runs_draw(self):
        spec = self._spec(sinks=True, alibi=True, mask={"type": "causal"})
        got = R.baseline_inputs(spec, "fwd", arch="gfx950", num_cus=256, seed=9)
        shapes = R.logical_shapes(spec)
        want = R._inputs(shapes, {}, {"q": "bf16", "k": "bf16", "v": "bf16",
                                      "sinks": "bf16"}, seed=9)  # fmt: skip
        for name, values in want.items():
            np.testing.assert_array_equal(got.arrays[name], values)
        np.testing.assert_array_equal(got.arrays["alibi_slopes"], R.alibi_slopes(4))
        assert got.band == R.reference_band(spec) and got.softcap is None

    def test_fp8_kv_is_rounded_to_the_arch_encoding(self):
        spec = self._spec(fp8={"kv": True})
        assert R.baseline_inputs(spec, "fwd", arch="gfx942", num_cus=304).dtypes[
            "k"
        ] == ("fp8e4m3fnuz")
        assert R.baseline_inputs(spec, "fwd", arch="gfx950", num_cus=256).dtypes[
            "k"
        ] == ("fp8e4m3")

    def test_backward_draws_with_the_next_seed(self):
        spec = self._spec(bwd={})
        got = R.baseline_inputs(spec, "bwd", arch="gfx950", num_cus=256, seed=3)
        want = R._inputs(R.logical_shapes(spec), {},
                         {n: "bf16" for n in ("q", "k", "v", "do")}, seed=4)  # fmt: skip
        for name, values in want.items():
            np.testing.assert_array_equal(got.arrays[name], values)

    def test_reference_is_logical(self):
        spec = self._spec(mask={"type": "causal"})
        got = R.baseline_inputs(spec, "fwd", arch="gfx950", num_cus=256)
        o, lse = got.reference_fwd()
        assert o.shape == (2, 8, 4, 16) and lse.shape == (2, 4, 8)
        assert np.isfinite(o).all()

    def test_a_missing_block_is_refused(self):
        with pytest.raises(SpecError):
            R.baseline_inputs(self._spec(), "bwd", arch="gfx950")


class TestInputStd:
    """``inputs.std`` sets the standard deviation of named random inputs; it is
    a data hint, not part of the problem's identity."""

    _BODY = {"schema_version": 1, "dtype": "fp16", "batch": 1, "heads": {"q": 2},
             "seq_len": {"q": 64, "kv": 64}, "head_dim": 32, "fwd": {}}  # fmt: skip

    def test_named_inputs_take_the_given_std(self):
        from dispatch.attention_spec.spec import spec_identity

        plain = load_spec(self._BODY)
        small = load_spec({**self._BODY, "inputs": {"std": {"q": 0.2, "k": 0.2}}})
        assert spec_identity(plain, "fwd") == spec_identity(small, "fwd")
        a = R.baseline_inputs(plain, "fwd", arch="gfx950", num_cus=256, seed=1)
        b = R.baseline_inputs(small, "fwd", arch="gfx950", num_cus=256, seed=1)
        assert np.std(b.arrays["q"]) == pytest.approx(0.2, rel=0.05)
        assert np.std(b.arrays["k"]) == pytest.approx(0.2, rel=0.05)
        # Unnamed inputs keep their default draw.
        np.testing.assert_array_equal(a.arrays["v"], b.arrays["v"])

    @pytest.mark.parametrize(
        "std", [{}, {"x": 1.0}, {"q": 0}, {"q": -1.0}, {"q": True}, {"q": "big"}]
    )
    def test_bad_std_is_refused(self, std):
        with pytest.raises(SpecError, match="std"):
            load_spec({**self._BODY, "inputs": {"std": std}})

    def test_std_round_trips_through_json(self):
        spec = load_spec({**self._BODY, "inputs": {"std": {"v": 0.3, "q": 2}}})
        assert spec.to_json()["inputs"] == {"std": {"q": 2.0, "v": 0.3}}
        assert load_spec(spec.to_json()) == spec

    def test_a_request_document_takes_std(self):
        import json
        from pathlib import Path

        from dispatch.attention_spec.inputs import load_input

        path = Path(R.__file__).parent / "examples" / "request_decode_paged.json"
        doc = json.loads(path.read_text())
        doc["inputs"] = {"seed": 3, "std": {"q": 0.2}}
        loaded = load_input(doc)
        assert dict(loaded.inputs.std) == {"q": 0.2}
