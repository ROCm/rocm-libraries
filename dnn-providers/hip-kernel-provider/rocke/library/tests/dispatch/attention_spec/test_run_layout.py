# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``run()``'s host side, without a GPU: logical shapes, packing into each
kernel ABI, the backward tensor contract and the reference mask mapping.

The launches are GPU-only (``test_run_numeric.py``); every buffer they upload
is built here and checked against the kernels' own host validators.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from dispatch.attention_spec import load_spec
from dispatch.attention_spec import run as R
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

    @pytest.mark.parametrize(
        "layout",
        ["packed_qkv", {"strides": {n: [24 * 256, 64, 256, 1] for n in "qkvo"}}],
        ids=["packed_qkv", "strides"],
    )
    def test_other_layouts_are_not_run_yet(self, layout):
        spec = _spec(layout=layout, heads={"q": 4, "kv": 4}, seq_len={"q": 24})
        with pytest.raises(NotImplementedError, match="layout"):
            R.logical_shapes(spec)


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

    def test_shapes_and_identity_table(self):
        _s, _k, cache, table = self._cache()
        assert cache.shape == (2 * 3, 16, 2, 64)
        assert table.tolist() == [[0, 1, 2], [3, 4, 5]]
        assert table.dtype == np.int32

    def test_rows_land_in_their_pages(self):
        _s, k, cache, table = self._cache()
        page, row = divmod(37, 16)
        assert np.array_equal(cache[table[1, page], row], k[1, 37])

    def test_the_tail_past_each_sequence_is_zero(self):
        _s, _k, cache, table = self._cache()
        assert not cache[table[0, -1], 40 - 32 :].any()

    def test_varlen_sequences_page_their_own_rows(self):
        _s, k, cache, table = self._cache(
            page=4, varlen={"seq_lens_q": [2, 3], "seq_lens_kv": [5, 6]}
        )
        assert table.shape == (2, 2)
        assert np.array_equal(cache[table[1, 1], 1], k[5 + 5])


class _HostArray:
    """A host stand-in :class:`rocke.runtime.device_array.DescribedArray` for a
    :class:`run.Buffer`: the validators read its ``info()``."""

    def __init__(self, buf):
        self._buf = buf

    def info(self):
        return self._buf.info()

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
        logical = R._inputs(spec, s, {}, names, seed=0)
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
        from dispatch.attention.bindings import validate_tuning_attention_tensors

        spec = _spec(**over)
        req, s, logical = self._bufs(spec, "gfx950")
        bufs = R.fwd_buffers("unified_route", spec, s, req, logical)
        problem = R._unified_problem(req, sum(s.lens_q))
        # Every shape / dtype / layout check passes; only the device check
        # (host stand-ins) is left to fail.
        with pytest.raises(ValueError, match="HIP/CUDA device"):
            validate_tuning_attention_tensors(
                problem, {n: _HostArray(b) for n, b in bufs.items()},
                validate_contents=False,
            )  # fmt: skip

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

    def test_fnuz_fp8_is_not_run_yet(self):
        spec = _spec(fp8={"kv": True}, kv_cache={"paged": True})
        req = tailor(spec, arch="gfx942")["fwd"].request
        with pytest.raises(NotImplementedError, match="FNUZ"):
            R._kv_dtype(spec, req)

    def test_inputs_are_rounded_to_the_storage_type(self):
        spec = _spec()
        _req, _s, logical = self._bufs(spec, "gfx950")
        assert np.array_equal(R._rounded(logical["q"], "bf16"), logical["q"])

    def test_a_given_input_of_the_wrong_shape_is_refused(self):
        spec = _spec()
        s = R.logical_shapes(spec)
        with pytest.raises(ValueError, match=r"tensors\['q'\]"):
            R._inputs(spec, s, {"q": np.zeros((1, 2))}, {"q": "bf16"}, seed=0)

    @pytest.mark.parametrize(
        "over, layout, keys",
        [
            ({}, "dense", {"q", "k", "v", "out"}),
            ({"varlen": {"seq_lens_q": [3, 5]}}, "ragged",
             {"q", "k", "v", "out", "cu_seqlens_q", "cu_seqlens_k"}),
            ({"kv_cache": {"paged": True}, "seq_len": {"q": 1, "kv": 40}}, "paged",
             {"q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table"}),
        ],
    )  # fmt: skip
    def test_rdna_buffers_follow_the_request_layout(self, over, layout, keys):
        spec = _spec(**over)
        req, s, logical = self._bufs(spec, "gfx1151")
        assert req.layout == layout
        assert set(R.fwd_buffers("rdna", spec, s, req, logical)) == keys

    def test_rdna_dense_keeps_the_logical_layout(self):
        spec = _spec()
        req, s, logical = self._bufs(spec, "gfx1151")
        bufs = R.fwd_buffers("rdna", spec, s, req, logical)
        assert np.array_equal(bufs["q"].host, logical["q"])

    def test_sinks_are_in_the_query_dtype(self):
        spec = _spec(sinks=True)
        req, s, logical = self._bufs(spec, "gfx1151")
        assert R.fwd_buffers("rdna", spec, s, req, logical)["sinks"].dtype == "bf16"

    def test_unified_outputs_unpack_to_logical(self):
        spec = _spec(fwd={"lse": True})
        req, s, _logical = self._bufs(spec, "gfx950")
        host = {"out": _filled((48, 4, 64)), "lse": _filled((48, 4, 1))}
        out, lse = R._fwd_outputs("unified_route", s, req, host)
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
        out, lse = R._fwd_outputs("dense", s, req, host)
        assert np.array_equal(out, host["out"])
        assert np.array_equal(lse[:, 1], host["lse"][:, 1, 0])

    def test_dense_still_refuses_paged_and_bhsd(self):
        for over in ({"kv_cache": {"paged": True}}, {"layout": "bhsd"}):
            spec = _spec(**over)
            req, s, logical = self._bufs(spec, "gfx950")
            with pytest.raises(NotImplementedError, match="dense kernels"):
                R.fwd_buffers("dense", spec, s, req, logical)

    def test_rdna_token_lse_unpacks_from_head_major(self):
        spec = _spec(varlen={"seq_lens_q": [3, 5]}, fwd={"lse": True})
        req, s, _logical = self._bufs(spec, "gfx1151")
        host = {"out": _filled((8, 4, 64)), "lse": _filled((4, 8))}
        _out, lse = R._fwd_outputs("rdna", s, req, host)
        assert np.array_equal(lse, host["lse"].T)


class TestFwdAbiChoice:
    def _result(self, name, algorithm, spec):
        return SimpleNamespace(
            candidate=SimpleNamespace(name=name, algorithm=algorithm), spec=spec
        )

    def test_unified_route_algorithms(self):
        r = self._result(
            "attention_unified_2d", "unified_2d", SimpleNamespace(path="2d")
        )
        assert R._fwd_abi(r) == "unified_route"

    def test_tuned_unified(self):
        spec = SimpleNamespace(path="3d", kernel_spec=object())
        r = self._result("attention_gfx950_u3d_splitkv_seg2_t1xb", "tuning", spec)
        assert R._fwd_abi(r) == "unified_tuned"

    def test_dense(self):
        spec = SimpleNamespace(path="dense")
        r = self._result("attention_gfx950_dense_grid", "dense", spec)
        assert R._fwd_abi(r) == "dense"

    def test_rdna(self):
        r = self._result("attention_rdna_wmma_decode", "wmma", SimpleNamespace())
        assert R._fwd_abi(r) == "rdna"

    def test_anything_else_is_not_run_yet(self):
        r = self._result("attention_gfx1250_wmma", "wmma", SimpleNamespace())
        with pytest.raises(NotImplementedError, match="attention_gfx1250_wmma"):
            R._fwd_abi(r)


class TestBackwardBuffers:
    CASES = [
        {"batch": 2, "seq_len": {"q": 24, "kv": 40}},
        {"batch": 2, "seq_len": {"q": 24, "kv": 40}, "layout": "bhsd"},
        {"varlen": {"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}},
    ]
    IDS = ["bshd", "bhsd", "varlen"]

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

    def test_thd_offsets_are_element_offsets(self):
        *_rest, bufs = self._bufs(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]})
        assert bufs["offsets_q"].host.tolist() == [0, 3 * 4 * 64, 8 * 4 * 64]
        assert bufs["offsets_kv"].host.tolist() == [0, 7 * 2 * 64, 16 * 2 * 64]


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


class TestNotRunnable:
    @pytest.mark.parametrize(
        "over, field", [({"alibi": True}, "alibi"), ({"bias": {}}, "bias")]
    )
    def test_features_without_inputs_raise(self, over, field):
        with pytest.raises(NotImplementedError, match=field):
            R._not_runnable(_spec(**over))


class TestTolerance:
    def test_fp8_kv_is_looser(self):
        fp8 = _spec(fp8={"kv": True}, kv_cache={"paged": True})
        assert R.default_tolerance(fp8, "fwd") > R.default_tolerance(_spec(), "fwd")

    def test_backward_is_looser_than_forward(self):
        spec = load_spec(dict(BASE, batch=1, seq_len={"q": 8}, bwd={}))
        assert R.default_tolerance(spec, "bwd") > R.default_tolerance(spec, "fwd")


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
    across timed launches (as production callers and the decode benchmark do),
    and launches per call on the other paths."""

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
        spec = _spec(kv_cache={"paged": True, "page_size": 16})
        request = tailor(spec, arch="gfx950")["fwd"].request
        arrays = dict.fromkeys(
            ("q", "k", "v", "out", "cu_seqlens_q", "seqused_k", "block_table")
        )
        launch, close = R._unified_route_launch(
            request, R.logical_shapes(spec), arrays, {"softmax_scale": 0.125}
        )
        for _ in range(3):
            launch()
        if close is not None:
            close()
        return calls

    def test_split_kv_is_prepared_once_and_closed(self, monkeypatch):
        calls = self._launch(monkeypatch, "3d")
        assert calls == {"prepare": 1, "run": 0, "launch": 3, "close": 1}

    @pytest.mark.parametrize("path", ["2d", "scalar"])
    def test_other_paths_launch_per_call(self, monkeypatch, path):
        calls = self._launch(monkeypatch, path)
        assert calls == {"prepare": 0, "run": 3, "launch": 0, "close": 0}
