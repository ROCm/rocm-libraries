# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``tailor_bwd``: spec -> ``AttentionBwdRequest`` (CPU only)."""

from __future__ import annotations

import dataclasses
import math
import re
from types import SimpleNamespace

import pytest
from pathlib import Path
from unittest import mock

from dispatch.attention_bwd.registry import AttentionBwdRequest, dispatch_attention_bwd
from dispatch.attention_spec import SpecError, Strides, load_spec
from dispatch.attention_spec import target as target_mod
from dispatch.attention_spec.tailor_bwd import (
    bwd_band_fields,
    bwd_strides,
    general_request,
    tailor_bwd,
    unified_request,
)
from kernels.common.attention_bwd_plan import AttnBwdRequest
from kernels.common.attention_bwd_unified_plan import AttnBwdUnifiedRequest
from rocke.numeric.sdpa_reference import keep

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)

B, HQ, HKV, SQ, D = 2, 8, 2, 64, 128


def _spec(**fields):
    base = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": B,
        "heads": {"q": HQ, "kv": HKV},
        "seq_len": {"q": SQ},
        "head_dim": D,
        "bwd": {},
        "target": {"arch": "gfx950"},
    }
    base.update(fields)
    return load_spec({k: v for k, v in base.items() if v is not None})


def _varlen(**fields):
    fields.setdefault("varlen", {"seq_lens_q": [5, 64, 17]})
    return _spec(batch=None, seq_len=None, **fields)


def _problem(spec, **kwargs):
    return tailor_bwd(spec, **kwargs).problem


class TestRequestType:
    def test_dense_is_the_general_request(self):
        req = tailor_bwd(_spec())
        assert isinstance(req, AttentionBwdRequest)
        assert type(req.problem) is AttnBwdRequest
        assert (req.arch, req.algorithm, req.spec_id) == ("gfx950", "auto", "auto")

    def test_varlen_is_the_general_request_in_thd(self):
        assert _problem(_varlen()).layout == "thd"

    def test_paged_is_the_unified_request(self):
        req = tailor_bwd(_spec(kv_cache={"paged": True}))
        assert type(req.problem) is AttnBwdUnifiedRequest
        assert req.paged

    def test_a_spec_without_bwd_is_an_error(self):
        with pytest.raises(SpecError, match=r"^bwd: "):
            tailor_bwd(_spec(bwd=None, fwd={}))


class TestShape:
    def test_dense_shape(self):
        p = _problem(_spec(seq_len={"q": 64, "kv": 96}, head_dim={"qk": 128, "v": 64}))
        assert (p.b, p.h_q, p.h_k, p.h_v) == (B, HQ, HKV, HKV)
        assert (p.s_q, p.s_kv, p.d_qk, p.d_v) == (64, 96, 128, 64)
        assert (p.dtype, p.layout) == ("bf16", "dense")
        assert (p.max_total_q, p.max_total_kv) == (None, None)

    def test_varlen_shape(self):
        p = _problem(
            _varlen(varlen={"seq_lens_q": [5, 64, 17], "seq_lens_kv": [9, 70, 1]})
        )
        assert (p.b, p.s_q, p.s_kv) == (3, 64, 70)
        assert (p.max_total_q, p.max_total_kv) == (86, 80)


_VARLEN = {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": [5, 64, 17]}}
_ANY_STRIDES = {"strides": {n: [1, 2, 3, 4] for n in ("q", "k", "v", "o")}}

# Layout combinations bwd_strides would lay out wrongly, and the field each
# breaks. The spec rejects every one when it is built.
_UNSTRIDABLE = {
    "varlen_packed_qkv": ({**_VARLEN, "layout": "packed_qkv"}, "only 'bshd'"),
    "varlen_bhsd": ({**_VARLEN, "layout": "bhsd"}, "only 'bshd'"),
    "varlen_strides": ({**_VARLEN, "layout": _ANY_STRIDES}, "cannot be combined"),
    "packed_qkv_gqa": (
        {"layout": "packed_qkv", "heads": {"q": HQ, "kv": HKV}},
        "heads.kv == heads.q",
    ),
    "packed_qkv_head_dim_v": (
        {
            "layout": "packed_qkv",
            "heads": {"q": HQ, "kv": HQ},
            "head_dim": {"qk": D, "v": 64},
        },
        "head_dim.v == head_dim.qk",
    ),
    "packed_qkv_seq_len_kv": (
        {
            "layout": "packed_qkv",
            "heads": {"q": HQ, "kv": HQ},
            "seq_len": {"q": SQ, "kv": SQ + 32},
        },
        "seq_len.kv == seq_len.q",
    ),
}


class TestStrides:
    """Strides are always explicit: an unset request stride means BHSD, while the
    spec's default layout is bshd."""

    @pytest.mark.parametrize("name", sorted(_UNSTRIDABLE))
    def test_a_layout_the_strides_cannot_express_never_reaches_tailoring(self, name):
        """Varlen with a layout other than bshd, and packed_qkv with GQA,
        Dqk != Dv or Skv != Sq, would get strides that misread the shared
        buffer. The spec rejects each one, whether loaded or replaced."""
        fields, match = _UNSTRIDABLE[name]
        with pytest.raises(SpecError, match=rf"^layout: .*{re.escape(match)}"):
            _spec(**fields)
        valid = _spec(**{k: v for k, v in fields.items() if k != "layout"})
        layout = fields["layout"]
        if isinstance(layout, dict):
            layout = Strides(**{n: tuple(v) for n, v in layout["strides"].items()})
        with pytest.raises(SpecError, match=rf"^layout: .*{re.escape(match)}"):
            dataclasses.replace(valid, layout=layout)

    @pytest.mark.parametrize("name", sorted(_UNSTRIDABLE))
    def test_bwd_strides_refuses_a_layout_it_cannot_express(self, name):
        """The last gate before the request: a spec that skipped the validator
        (forced past the frozen dataclass) is refused, not re-laid-out."""
        fields, match = _UNSTRIDABLE[name]
        spec = _spec(**{k: v for k, v in fields.items() if k != "layout"})
        layout = fields["layout"]
        if isinstance(layout, dict):
            layout = Strides(**{n: tuple(v) for n, v in layout["strides"].items()})
        object.__setattr__(spec, "layout", layout)
        with pytest.raises(SpecError, match=rf"^layout: .*{re.escape(match)}"):
            bwd_strides(spec)
        with pytest.raises(SpecError, match=r"^layout: "):
            tailor_bwd(spec)

    @staticmethod
    def _all(p):
        return {
            n: p.tensor_strides(n) for n in ("q", "k", "v", "o", "do", "dq", "dk", "dv")
        }

    def test_default_bshd(self):
        st = self._all(_problem(_spec()))
        assert st["q"] == st["dq"] == st["o"] == st["do"] == (SQ * HQ * D, D, HQ * D, 1)
        assert (
            st["k"] == st["dk"] == st["v"] == st["dv"] == (SQ * HKV * D, D, HKV * D, 1)
        )

    def test_bhsd(self):
        st = self._all(_problem(_spec(layout="bhsd")))
        assert st["q"] == st["do"] == (HQ * SQ * D, SQ * D, D, 1)
        assert st["k"] == st["dv"] == (HKV * SQ * D, SQ * D, D, 1)

    def test_every_tensor_is_written(self):
        assert set(_problem(_spec()).strides) == {
            "q",
            "k",
            "v",
            "o",
            "do",
            "dq",
            "dk",
            "dv",
        }
        assert set(_problem(_varlen()).strides) == {
            "q",
            "k",
            "v",
            "o",
            "do",
            "dq",
            "dk",
            "dv",
        }

    def test_v_side_uses_the_v_head_dim(self):
        st = self._all(_problem(_spec(head_dim={"qk": 128, "v": 64})))
        assert st["q"] == (SQ * HQ * 128, 128, HQ * 128, 1)
        assert st["o"] == st["do"] == (SQ * HQ * 64, 64, HQ * 64, 1)
        assert st["v"] == st["dv"] == (SQ * HKV * 64, 64, HKV * 64, 1)

    def test_explicit_strides_and_gradients_follow_their_input(self):
        q, k, v, o = [1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]
        st = self._all(
            _problem(_spec(layout={"strides": {"q": q, "k": k, "v": v, "o": o}}))
        )
        assert st["q"] == st["dq"] == tuple(q)
        assert st["k"] == st["dk"] == tuple(k)
        assert st["v"] == st["dv"] == tuple(v)
        assert st["o"] == st["do"] == tuple(o)

    def test_packed_qkv(self):
        st = self._all(_problem(_spec(layout="packed_qkv", heads={"q": 4})))
        packed = (SQ * 3 * 4 * D, D, 3 * 4 * D, 1)
        for name in ("q", "k", "v", "dq", "dk", "dv"):
            assert st[name] == packed, name
        assert st["o"] == st["do"] == (SQ * 4 * D, D, 4 * D, 1)

    def test_varlen_is_packed_tokens(self):
        st = self._all(_problem(_varlen(head_dim={"qk": 128, "v": 64})))
        assert st["q"] == (0, 128, HQ * 128, 1)
        assert st["k"] == (0, 128, HKV * 128, 1)
        assert st["v"] == st["dv"] == (0, 64, HKV * 64, 1)
        assert st["o"] == (0, 64, HQ * 64, 1)


# The spec's masks as (JSON, expected (left_bound, right_bound, bottom_right)).
_MASKS = [
    ("none", (-1, -1, False)),
    ("causal", (-1, 0, True)),
    ({"type": "causal", "align": "top_left"}, (-1, 0, False)),
    ({"type": "sliding_window", "left": 1}, (0, 0, True)),
    ({"type": "sliding_window", "left": 16}, (15, 0, True)),
    (
        {"type": "sliding_window", "left": 16, "right": 3, "align": "top_left"},
        (15, 3, False),
    ),
    ({"type": "sliding_window", "left": None, "right": 3}, (-1, 3, True)),
    ({"type": "sliding_window", "left": 4, "right": None}, (3, -1, True)),
]


def _spec_keeps(mask, i, j, s_q, s_kv):
    """The README's mask meaning, written out independently of the code."""
    if mask.type == "none":
        return True
    diag = i if mask.align == "top_left" else i + s_kv - s_q
    if mask.type == "causal":
        return j <= diag
    if mask.left is not None and j <= diag - mask.left:
        return False
    if mask.right is not None and j > diag + mask.right:
        return False
    return True


class TestMask:
    @pytest.mark.parametrize("mask, band", _MASKS, ids=lambda m: str(m))
    def test_band_fields(self, mask, band):
        p = _problem(_spec(mask=mask))
        assert (p.left_bound, p.right_bound, p.bottom_right) == band
        assert p.resolved_band() == band

    @pytest.mark.parametrize("mask, band", _MASKS, ids=lambda m: str(m))
    def test_deprecated_causal_booleans_are_never_set(self, mask, band):
        p = _problem(_spec(mask=mask))
        assert (p.causal, p.causal_bottom_right) == (False, False)

    @pytest.mark.parametrize("mask, _", _MASKS, ids=lambda m: str(m))
    @pytest.mark.parametrize("s_q, s_kv", [(6, 6), (3, 9), (9, 4)])
    def test_band_keeps_the_keys_the_spec_names(self, mask, _, s_q, s_kv):
        """The request's FlashAttention window (``W + 1`` keys) and the spec's
        hipDNN window (``L`` keys) keep the same keys, on the rocKE reference."""
        spec = _spec(mask=mask)
        f = bwd_band_fields(spec.mask)
        diagonal = "bottom_right" if f["bottom_right"] else "top_left"
        for i in range(s_q):
            for j in range(s_kv):
                got = keep(i, j, s_q, s_kv, diagonal, f["left_bound"], f["right_bound"])
                assert got == _spec_keeps(spec.mask, i, j, s_q, s_kv), (i, j)

    @pytest.mark.parametrize("mask, band", _MASKS, ids=lambda m: str(m))
    def test_unified_takes_the_same_band(self, mask, band):
        p = _problem(_spec(mask=mask, kv_cache={"paged": True}))
        assert (p.left_bound, p.right_bound, p.bottom_right) == band


class TestFeatures:
    def test_defaults(self):
        p = _problem(_spec())
        assert p.scale == pytest.approx(1 / math.sqrt(D))
        assert (p.has_bias, p.want_dbias, p.dropout, p.deterministic) == (
            False,
            False,
            0.0,
            False,
        )
        assert (p.alibi, p.fp8, p.paged, p.other_features) == (False, False, False, ())
        assert (p.lse_dims, p.lse_strides) == ((), ())

    def test_fields(self):
        p = _problem(
            _spec(
                scale=0.5,
                bias={"broadcast": "per_head"},
                bwd={"dbias": True, "deterministic": True},
                dropout={"p": 0.1},
                alibi=True,
                fp8={"kv": True},
            )
        )
        assert (p.scale, p.has_bias, p.want_dbias, p.deterministic) == (
            0.5,
            True,
            True,
            True,
        )
        assert (p.dropout, p.alibi, p.fp8) == (0.1, True, True)

    @pytest.mark.parametrize(
        "fields, other",
        [
            ({"sinks": True}, ("sinks",)),
            ({"softcap": 30.0}, ("softcap",)),
            ({"sinks": True, "softcap": 30.0}, ("sinks", "softcap")),
        ],
    )
    def test_general_request_carries_unsupported_features_for_the_predicate(
        self, fields, other
    ):
        """No field for them: other_features, which the predicate declines, so
        the feature is never dropped."""
        spec = _spec(**fields)
        assert _problem(spec).other_features == other
        with pytest.raises(ValueError, match=r"^UNSUPPORTED_FEATURE"):
            dispatch_attention_bwd(tailor_bwd(spec))

    def test_unified_request_has_sink_and_softcap_fields(self):
        p = _problem(_spec(kv_cache={"paged": True}, sinks=True, softcap=30.0))
        assert (p.sinks, p.softcap) == (True, 30.0)
        assert _problem(_spec(kv_cache={"paged": True})).softcap == 0.0


class TestPaged:
    def test_shape(self):
        spec = _spec(
            batch=None,
            seq_len=None,
            varlen={"seq_lens_q": [1, 3], "seq_lens_kv": [33, 64]},
            kv_cache={"paged": True, "page_size": 16},
            head_dim={"qk": 128, "v": 64},
        )
        p = _problem(spec)
        assert (p.num_seqs, p.h_q, p.h_kv, p.d_qk, p.d_v) == (2, HQ, HKV, 128, 64)
        assert (p.total_q, p.max_seqlen_q, p.max_seqlen_kv) == (4, 3, 64)
        # 3 + 4 live pages plus a zero page for row 0's unused fourth slot.
        assert (p.page, p.num_blocks, p.max_blocks_per_seq) == (16, 3 + 4 + 1, 4)

    def test_full_rows_need_no_zero_page(self):
        """Equal lengths fill every table slot, so the pool is the live pages."""
        p = _problem(_spec(kv_cache={"paged": True, "page_size": 32}))
        assert p.num_blocks == B * p.max_blocks_per_seq

    def test_uniform_lengths(self):
        p = _problem(_spec(kv_cache={"paged": True, "page_size": 32}))
        assert (p.num_seqs, p.total_q, p.num_blocks, p.max_blocks_per_seq) == (
            B,
            B * SQ,
            B * 2,
            2,
        )

    def test_block_table_is_not_asserted_injective(self):
        assert _problem(_spec(kv_cache={"paged": True})).block_table_injective is False

    def test_strides(self):
        p = _problem(
            _spec(
                kv_cache={"paged": True, "page_size": 16}, head_dim={"qk": 128, "v": 64}
            )
        )
        assert p.tensor_strides("q") == (HQ * 128, 128, 1)
        assert p.tensor_strides("do") == (HQ * 64, 64, 1)
        assert p.tensor_strides("k") == (16 * HKV * 128, HKV * 128, 128, 1)
        assert p.tensor_strides("dv") == (16 * HKV * 64, HKV * 64, 64, 1)

    def test_paged_needs_token_major_q(self):
        with pytest.raises(SpecError, match=r"^layout: "):
            tailor_bwd(_spec(kv_cache={"paged": True}, layout="bhsd"))

    def test_each_request_builder_takes_only_its_own_kind_of_spec(self):
        """Called directly, neither builder turns the other's spec into a request."""
        with pytest.raises(SpecError, match=r"^kv_cache: "):
            general_request(_spec(kv_cache={"paged": True}))
        with pytest.raises(SpecError, match=r"^kv_cache: "):
            unified_request(_spec())


class TestTarget:
    def test_arch_is_required(self):
        with mock.patch.object(target_mod, "detected_arch", return_value=None):
            with pytest.raises(SpecError, match=r"^target\.arch: required"):
                tailor_bwd(_spec(target=None))

    def test_device_arch_is_the_fallback(self):
        with mock.patch.object(target_mod, "detected_arch", return_value="gfx942"):
            req = tailor_bwd(_spec(target=None))
        assert (req.arch, req.problem.num_cus) == ("gfx942", None)

    def test_arguments_override_the_spec(self):
        req = tailor_bwd(
            _spec(target={"arch": "gfx942", "num_cus": 304}), arch="GFX950:sramecc+"
        )
        assert (req.arch, req.problem.num_cus) == ("gfx950", 304)
        req = tailor_bwd(_spec(target=None), arch="gfx942", num_cus=80)
        assert (req.arch, req.problem.num_cus) == ("gfx942", 80)

    def test_num_cus_reaches_both_requests(self):
        spec = _spec(target={"arch": "gfx950", "num_cus": 256})
        assert _problem(spec).num_cus == 256
        assert (
            _problem(
                _spec(
                    target={"arch": "gfx950", "num_cus": 256}, kv_cache={"paged": True}
                )
            ).num_cus
            == 256
        )
        assert _problem(_spec()).num_cus is None


class TestExpert:
    def test_pins(self):
        req = tailor_bwd(
            _spec(expert={"algorithm": "dense", "spec_id": "attn_bwd_dense"})
        )
        assert (req.algorithm, req.spec_id) == ("dense", "attn_bwd_dense")

    def test_unknown_algorithm(self):
        with pytest.raises(SpecError, match=r"^expert\.algorithm: backward algorithms"):
            tailor_bwd(_spec(expert={"algorithm": "unified_2d"}))

    @pytest.mark.parametrize("pin", [{"tuning_id": "t"}, {"knobs": {"block_m": 64}}])
    def test_tuning_pins_are_rejected_not_dropped(self, pin):
        with pytest.raises(SpecError, match=r"^expert\.(tuning_id|knobs): "):
            tailor_bwd(_spec(expert=pin))


class TestExamplesDispatch:
    @pytest.mark.parametrize("name", ["bwd_dense", "bwd_varlen", "train_step"])
    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    def test_backward_examples_select_a_kernel(self, name, arch):
        spec = load_spec(EXAMPLES / f"{name}.json")
        result = dispatch_attention_bwd(tailor_bwd(spec, arch=arch))
        assert result.candidate.name.startswith("attention_bwd_")


# --- census parity --------------------------------------------------------------
#
# The backward census cells are what the rocKE backward benchmark runs, through
# ``request_for_cell``, which tailors the cell's spec and takes strides and
# alignment from the device tensors. A spec written by hand for each cell must
# tailor to the same problem and so select the same kernel.


def _census_cells():
    from benchmarks.common.attention_bwd_bench import census_cells, load_census

    return census_cells(load_census())


def _spec_for_cell(cell):
    mask = {
        "none": "none",
        "causal_tl": {"type": "causal", "align": "top_left"},
        "causal_br": "causal",
        "swa": {"type": "sliding_window", "left": cell.window, "right": 0},
    }[cell.mask]
    fields = {
        "schema_version": 1,
        "dtype": cell.dtype,
        "heads": {"q": cell.hq, "kv": cell.hkv},
        "head_dim": cell.d,
        "mask": mask,
        "bwd": {},
    }
    if cell.is_thd:
        fields["varlen"] = {
            "seq_lens_q": list(cell.seqlens),
            "seq_lens_kv": list(cell.kv_lengths),
        }
    else:
        fields.update(
            batch=cell.b, seq_len={"q": cell.sq, "kv": cell.skv}, layout=cell.layout
        )
    return load_spec(fields)


def _cell_tensors(cell):
    """Stand-ins for ``make_problem``'s tensors: its packed strides (bshd is a
    transposed ``[B, S, H, D]``, thd ``[T, H, D]``) and a 16-byte base pointer."""

    def t(h, s):
        d = cell.d
        if cell.is_thd:
            st = (h * d, d, 1)
        elif cell.layout == "bhsd":
            st = (h * s * d, s * d, d, 1)
        else:
            st = (s * h * d, d, h * d, 1)
        shape = (
            (sum(cell.seqlens if s == cell.sq else cell.kv_lengths), h, d)
            if cell.is_thd
            else (cell.b, h, s, d)
        )
        return SimpleNamespace(
            shape=shape,
            stride=lambda st=st: st,
            data_ptr=lambda: 16,
            dtype="torch.int32",
        )

    q_side = t(cell.hq, cell.sq)
    kv_side = t(cell.hkv, cell.skv)
    out = {n: q_side for n in ("q", "o", "do", "dq")}
    out.update({n: kv_side for n in ("k", "v", "dk", "dv")})
    out["offsets_q"] = q_side
    return out


_SHAPE_FIELDS = (
    "b",
    "h_q",
    "h_k",
    "h_v",
    "s_q",
    "s_kv",
    "d_qk",
    "d_v",
    "dtype",
    "layout",
    "strides",
    "max_total_q",
    "max_total_kv",
)


@pytest.fixture(scope="module")
def census_cells():
    cells = _census_cells()
    assert cells, "the backward census is empty"
    return [
        c
        for c in cells
        if c.stage_vec == 8 and c.padded_q is None and c.padded_kv is None
    ]


def test_census_cells_are_covered(census_cells):
    """Every census cell is a plain packed cell, so none is skipped below."""
    assert len(census_cells) == len(_census_cells())


def test_census_parity(census_cells):
    from benchmarks.common.attention_bwd_rocke_arm import request_for_cell

    for cell in census_cells:
        scale = 1.0 / math.sqrt(cell.d)
        want = request_for_cell(cell, _cell_tensors(cell), scale=scale)
        got = tailor_bwd(_spec_for_cell(cell), arch="gfx950").problem
        for f in _SHAPE_FIELDS:
            assert getattr(got, f) == getattr(want, f), (cell.id, f)
        assert got.resolved_band() == want.resolved_band(), cell.id
        assert got.scale == pytest.approx(want.scale), cell.id
        assert got.tensor_alignment == want.tensor_alignment, cell.id


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_census_routing_is_unchanged(census_cells, arch):
    """The tailored request selects the census request's kernel: candidate,
    route and spec hash (THD cells included: both state the packed token
    spans)."""
    from benchmarks.common.attention_bwd_rocke_arm import request_for_cell

    for cell in census_cells:
        want_req = request_for_cell(
            cell, _cell_tensors(cell), scale=1.0 / math.sqrt(cell.d)
        )
        want = dispatch_attention_bwd(AttentionBwdRequest(problem=want_req, arch=arch))
        got = dispatch_attention_bwd(tailor_bwd(_spec_for_cell(cell), arch=arch))
        assert (got.candidate.name, got.spec.route, got.spec.route_tag) == (
            want.candidate.name,
            want.spec.route,
            want.spec.route_tag,
        ), cell.id
        assert got.kernel_id.spec_hash == want.kernel_id.spec_hash, cell.id


def test_request_normalizes():
    """The tailored request is plain data (``explain`` reports it)."""
    req = tailor_bwd(_spec())
    assert req.normalized()["problem"]["strides"]
    assert dataclasses.is_dataclass(req.problem)
