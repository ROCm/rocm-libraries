# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``tailor_fwd`` / ``tailor``: spec -> ``AttentionRequest`` (CPU only)."""

from __future__ import annotations

import dataclasses
from unittest import mock

import pytest

from dispatch.attention import (
    ATTENTION_REGISTRY,
    AttentionMaskType,
    dispatch_attention,
)
from dispatch.attention.common import AttentionBand, normalize_band
from dispatch.attention.gfx1151 import mask_arguments
from dispatch.attention_spec import SpecError, load_spec
from dispatch.attention_spec import target as target_mod
from dispatch.attention_spec.explain import explain_fwd
from dispatch.attention_spec.tailor import Tailored, tailor
from dispatch.attention_spec.tailor_fwd import fwd_declines, tailor_fwd
from kernels.common.fmha_fwd_fp8 import fp8_is_fnuz
from rocke.runtime import hip_module
from rocke.numeric.sdpa_reference import keep

BAND = ("gfx942", "gfx950", "gfx1250")
RDNA = ("gfx1151", "gfx1201")


def _spec(**fields):
    base = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": 2,
        "heads": {"q": 8, "kv": 2},
        "seq_len": {"q": 256},
        "head_dim": 128,
        "fwd": {},
        "target": {"arch": "gfx950", "num_cus": 256},
    }
    base.update(fields)
    return load_spec({k: v for k, v in base.items() if v is not None})


def _req(arch="gfx950", **fields):
    return tailor_fwd(_spec(**fields), arch=arch)


class TestShape:
    def test_dense(self):
        r = _req(seq_len={"q": 64, "kv": 96}, head_dim={"qk": 128, "v": 64})
        assert (r.batch, r.nhead_q, r.nhead_k) == (2, 8, 2)
        assert (r.seqlen_q, r.seqlen_k, r.hdim_q, r.hdim_v) == (64, 96, 128, 64)
        assert (r.arch, r.dtype, r.num_cus) == ("gfx950", "bf16", 256)

    def test_varlen_uses_the_maxima(self):
        r = _req(
            batch=None,
            seq_len=None,
            varlen={"seq_lens_q": [5, 64, 17], "seq_lens_kv": [9, 70, 1]},
        )
        assert (r.batch, r.seqlen_q, r.seqlen_k) == (3, 64, 70)

    def test_no_forward_block(self):
        with pytest.raises(SpecError, match=r"^fwd: "):
            tailor_fwd(_spec(fwd=None, bwd={}))


class TestLayout:
    """Band arches: always ``auto`` (the unified candidates' ABI). RDNA: explicit."""

    @pytest.mark.parametrize("arch", BAND)
    @pytest.mark.parametrize(
        "fields",
        [
            {},
            {"layout": "bhsd"},
            {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": [5, 9]}},
            {"kv_cache": {"paged": True, "page_size": 32}},
        ],
        ids=["bshd", "bhsd", "varlen", "paged"],
    )
    def test_band_arches_keep_auto(self, arch, fields):
        r = _req(arch, **fields)
        assert (r.layout, r.tensor_layout) == ("auto", "auto")

    @pytest.mark.parametrize("arch", RDNA)
    @pytest.mark.parametrize(
        "fields, layout, tensor_layout",
        [
            ({}, "dense", "bshd"),
            ({"layout": "bhsd"}, "dense", "bhsd"),
            (
                {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": [5, 9]}},
                "ragged",
                "auto",
            ),
            ({"kv_cache": {"paged": True, "page_size": 32}}, "paged", "auto"),
        ],
    )
    def test_rdna_is_explicit(self, arch, fields, layout, tensor_layout):
        r = _req(arch, **fields)
        assert (r.layout, r.tensor_layout) == (layout, tensor_layout)

    @pytest.mark.parametrize("arch", BAND + RDNA)
    def test_page_size(self, arch):
        assert _req(arch, kv_cache={"paged": True, "page_size": 64}).kv_block_size == 64

    @pytest.mark.parametrize("arch", BAND)
    def test_dense_layout_does_not_move_the_route(self, arch):
        """A bhsd spec tailors the request a bshd spec does (the band arches'
        unified ABI takes either), so both select the same kernel."""
        bshd = _req(arch, layout="bshd", mask="causal")
        assert _req(arch, layout="bhsd", mask="causal") == bshd
        assert _spec(layout="bhsd").layout != _spec(layout="bshd").layout


# The spec's masks: (JSON, band-arch fields, RDNA mask_arguments).
_MASKS = [
    (
        "none",
        {"mask_type": 0, "sliding_window": 0, "right_bound": -1},
        (False, -1, -1),
    ),
    # Square with fixed lengths: top-left on the band arches (see TestSquareCausal).
    ("causal", {"mask_type": 1}, (True, -1, 0)),
    ({"type": "causal", "align": "top_left"}, {"mask_type": 1}, (False, -1, 0)),
    (
        {"type": "sliding_window", "left": 16},
        {
            "mask_type": 3,
            "sliding_window": 16,
            "right_bound": 0,
            "diagonal_alignment": 1,
        },
        (True, 15, 0),
    ),
    (
        {"type": "sliding_window", "left": 1, "right": 3, "align": "top_left"},
        {
            "mask_type": 3,
            "sliding_window": 1,
            "right_bound": 3,
            "diagonal_alignment": 0,
        },
        (False, 0, 3),
    ),
    (
        {"type": "sliding_window", "left": None, "right": 3},
        {
            "mask_type": 3,
            "sliding_window": 0,
            "right_bound": 3,
            "diagonal_alignment": 1,
        },
        (True, -1, 3),
    ),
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
    @pytest.mark.parametrize("mask, fields, _", _MASKS, ids=lambda m: str(m))
    @pytest.mark.parametrize("arch", BAND)
    def test_band_fields(self, mask, fields, _, arch):
        r = _req(arch, mask=mask)
        for name, value in fields.items():
            assert int(getattr(r, name)) == value, name
        assert (r.window_left, r.window_right, r.window_bottom_right) == (
            None,
            None,
            False,
        )

    @pytest.mark.parametrize("mask, _, args", _MASKS, ids=lambda m: str(m))
    @pytest.mark.parametrize("arch", RDNA)
    def test_rdna_runtime_mask(self, mask, _, args, arch):
        """The RDNA kernels' runtime mask, as they read it from the request."""
        r = _req(arch, mask=mask)
        assert mask_arguments(r) == args
        assert (int(r.right_bound), r.diagonal_alignment) == (-1, None)

    @pytest.mark.parametrize("mask, _, __", _MASKS, ids=lambda m: str(m))
    @pytest.mark.parametrize("s_q, s_kv", [(6, 6), (3, 9), (9, 4)])
    def test_both_conventions_keep_the_keys_the_spec_names(
        self, mask, _, __, s_q, s_kv
    ):
        """Band arches: ``AttentionBand`` (W keys). RDNA: FlashAttention's window
        (``W + 1`` keys) on the rocKE reference. Both keep the spec's keys."""
        spec = _spec(mask=mask, seq_len={"q": s_q, "kv": s_kv})
        band = normalize_band(tailor_fwd(spec, arch="gfx950"))
        assert isinstance(band, AttentionBand)
        bottom_right, left, right = mask_arguments(tailor_fwd(spec, arch="gfx1151"))
        diagonal = "bottom_right" if bottom_right else "top_left"
        for i in range(s_q):
            for j in range(s_kv):
                want = _spec_keeps(spec.mask, i, j, s_q, s_kv)
                d = i + (0 if band.top_left else s_kv - s_q)
                got_band = (band.left_bound is None or d - j < band.left_bound) and (
                    band.right_bound is None or j <= d + band.right_bound
                )
                if spec.mask.type != "none":  # a full band's alignment is moot
                    assert got_band == want, ("band", i, j)
                assert keep(i, j, s_q, s_kv, diagonal, left, right) == want, (
                    "rdna",
                    i,
                    j,
                )


class TestSquareCausal:
    """Bottom-right causal on a square problem with fixed lengths keeps the
    top-left keys; the band arches tailor it top-left, as hipDNN classifies it
    (``causal_tl``), so the spec and hipDNN launch the same gfx950 kernel."""

    @pytest.mark.parametrize("arch", BAND)
    def test_folds_to_top_left(self, arch):
        assert _req(arch, mask="causal").mask_type == AttentionMaskType.TOP_LEFT_CAUSAL

    @pytest.mark.parametrize("arch", BAND)
    @pytest.mark.parametrize(
        "fields",
        [
            {"seq_len": {"q": 64, "kv": 96}},
            {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": [5, 9]}},
            {"kv_cache": {"paged": True, "page_size": 32}},
        ],
        ids=["not_square", "varlen", "paged"],
    )
    def test_moving_diagonal_stays_bottom_right(self, arch, fields):
        r = _req(arch, mask="causal", **fields)
        assert r.mask_type == AttentionMaskType.BOTTOM_RIGHT_CAUSAL

    @pytest.mark.parametrize("arch", RDNA)
    def test_rdna_keeps_the_alignment(self, arch):
        """The RDNA kernels take the alignment as a runtime argument of one code
        object, so nothing is folded there."""
        assert mask_arguments(_req(arch, mask="causal")) == (True, -1, 0)


class TestFeatures:
    def test_defaults(self):
        r = _req()
        flags = (
            "use_sinks",
            "use_alibi",
            "use_softcap",
            "use_fp8",
            "fp8_fnuz",
            "use_attn_bias",
            "emit_lse",
        )
        assert not any(getattr(r, f) for f in flags)
        assert (r.algorithm, r.spec_id, r.tuning_id, r.tuning_knobs) == (
            "auto",
            "auto",
            "auto",
            (),
        )

    def test_flags(self):
        r = _req(
            sinks=True,
            alibi=True,
            softcap=30.0,
            bias={"dtype": "bf16"},
            fwd={"lse": True},
        )
        assert (r.use_sinks, r.use_alibi, r.use_softcap, r.use_attn_bias) == (
            True,
            True,
            True,
            True,
        )
        assert (r.attn_bias_dtype, r.emit_lse) == ("q", True)
        assert _req(bias={}).attn_bias_dtype == "f32"

    def test_backward_forces_lse(self):
        assert _req(bwd={}).emit_lse is True

    @pytest.mark.parametrize(
        "arch, fnuz",
        [("gfx942", True), ("gfx950", False), ("gfx1151", False), ("gfx1250", False)],
    )
    def test_fp8_encoding_follows_the_arch(self, arch, fnuz):
        assert fp8_is_fnuz(arch) is fnuz
        r = _req(arch, fp8={"kv": True})
        assert (r.use_fp8, r.fp8_fnuz) == (True, fnuz)

    def test_expert_pins(self):
        r = _req(
            expert={
                "algorithm": "unified_2d",
                "spec_id": "s",
                "tuning_id": "t",
                "knobs": {"b": 2, "a": 1},
            }
        )
        assert (r.algorithm, r.spec_id, r.tuning_id) == ("unified_2d", "s", "t")
        assert r.tuning_knobs == (("a", 1), ("b", 2))

    @pytest.mark.parametrize(
        "fields, field",
        [
            ({"dropout": {"p": 0.1}}, "dropout"),
            ({"layout": "packed_qkv", "heads": {"q": 8}}, "layout"),
        ],
    )
    def test_declines(self, fields, field):
        (decline,) = fwd_declines(_spec(**fields))
        assert decline.startswith(f"{field}: NOT_YET_IMPLEMENTED: ")

    def test_fp8_on_an_unknown_arch_is_an_error(self):
        """No silent OCP guess: an arch with no known FP8 encoding is refused."""
        with pytest.raises(SpecError, match=r"^target\.arch: gfx9999"):
            _req("gfx9999", fp8={"kv": True})


class TestTarget:
    def test_arguments_and_spec(self):
        assert _req("GFX942:sramecc+").arch == "gfx942"
        assert tailor_fwd(_spec(), num_cus=80).num_cus == 80

    @pytest.mark.parametrize("arch", BAND + RDNA)
    def test_unset_cu_count_stays_unset(self, arch):
        """0 = dispatch resolves it, with each candidate family's own default;
        tailoring never picks one number for all of them."""
        r = tailor_fwd(_spec(target={"arch": arch}))
        assert r.num_cus == 0
        assert tailor(_spec(target={"arch": arch}))["fwd"].num_cus is None
        assert explain_fwd(_spec(target={"arch": arch}))["target"]["num_cus"] is None

    def test_detected_device(self):
        with mock.patch.object(target_mod, "detected_arch", return_value="gfx942"):
            assert tailor_fwd(_spec(target=None)).arch == "gfx942"
        with mock.patch.object(target_mod, "detected_arch", return_value=None):
            with pytest.raises(SpecError, match=r"^target\.arch: required"):
                tailor_fwd(_spec(target=None))


def _raise_no_gpu(*_args, **_kwargs):
    raise RuntimeError("no GPU (simulated)")


@pytest.fixture
def no_gpu():
    """Every device query the CU resolvers make fails, as on a CPU-only box,
    whatever the runner's own device is."""
    with (
        mock.patch.object(hip_module, "get_device_arch", side_effect=_raise_no_gpu),
        mock.patch.object(hip_module, "get_device_num_cus", side_effect=_raise_no_gpu),
        mock.patch.object(
            hip_module, "get_device_target_id", side_effect=_raise_no_gpu
        ),
    ):
        yield


def _dense_pins(arch: str) -> list[dict[str, str]]:
    """The ``expert`` pin of each opt-in dense candidate on ``arch``."""
    return [
        {"algorithm": c.algorithm, "spec_id": c.spec_id}
        for c in sorted(ATTENTION_REGISTRY.for_arch(arch), key=lambda c: c.name)
        if "dense" in c.algorithm
    ]


_CU_GRID = [
    {
        "dtype": dtype,
        "batch": b,
        "heads": {"q": 8, "kv": kv_heads},
        "seq_len": {"q": q, "kv": kv},
        "mask": mask,
    }
    for dtype in ("bf16", "fp16")
    for kv_heads in (8, 2)
    for b in (1, 16)
    for q, kv in ((128, 128), (512, 512), (1, 1024), (1024, 4096))
    for mask in ("causal", "none")
]


class TestCuCountRouting:
    """An unset CU count routes as dispatch routes ``num_cus = 0``: explain's
    verdict, candidate and kernel equal a direct dispatch of the tailored
    request with the count cleared, on every band arch, unpinned and pinned to
    each dense spec (whose candidates read 0 as their own persistent-grid
    size). A regression guard: today tailoring leaves the count at 0, so the
    two sides agree by construction; a tailor that fills in a count (as an
    earlier revision did with the generic 120) makes the gfx942 / gfx950
    dense pins diverge here."""

    @pytest.mark.parametrize("arch", BAND)
    def test_explain_matches_dispatch_of_an_unset_count(self, arch, no_gpu):
        from dispatch.attention_spec.explain import _kernel_name

        pins = [None, *_dense_pins(arch)]
        checked = 0
        for pin in pins:
            for fields in _CU_GRID:
                spec = _spec(target={"arch": arch}, expert=pin, **fields)
                info = explain_fwd(spec)
                req = dataclasses.replace(tailor_fwd(spec), num_cus=0)
                try:
                    result = dispatch_attention(req)
                except ValueError as ex:
                    assert not info["supported"] and info["reason"] == str(ex), (
                        pin,
                        fields,
                    )
                    continue
                if not info["supported"]:
                    # Dispatch admits it; only the mask check may decline.
                    assert info["reason"].startswith("mask: "), (pin, fields)
                    continue
                sel = info["selected"]
                path = str(getattr(result.spec, "path", "") or "")
                assert (sel["candidate"], sel["kernel"]) == (
                    result.candidate.name,
                    _kernel_name(result, path),
                ), (pin, fields)
                checked += 1
        assert checked  # the grid reaches at least one kernel


class TestTailor:
    def test_one_record_per_direction(self):
        out = tailor(_spec(bwd={}, scale=0.5))
        assert set(out) == {"fwd", "bwd"}
        assert all(isinstance(t, Tailored) for t in out.values())
        assert (out["fwd"].scale, out["bwd"].scale) == (0.5, 0.5)
        assert (out["fwd"].arch, out["bwd"].arch) == ("gfx950", "gfx950")
        assert (out["fwd"].num_cus, out["bwd"].num_cus) == (256, 256)
        unset = tailor(_spec(bwd={}, target={"arch": "gfx950"}))
        assert (unset["fwd"].num_cus, unset["bwd"].num_cus) == (None, None)
        assert out["fwd"].request.emit_lse is True

    def test_declines_ride_along(self):
        assert tailor(_spec(dropout={"p": 0.1}))["fwd"].declines == (
            "dropout: NOT_YET_IMPLEMENTED: no forward kernel implements dropout",
        )


# --- routing ------------------------------------------------------------------------
#
# One spec on each side of each production routing decision, at a fixed CU count
# (target = 4 x 64 CTAs). The rules live in ``UnifiedAttentionProblem.select_path``
# (kernels/common/attention_unified.py): Skv <= 512 -> 2D; a sliding window -> 2D;
# otherwise 2D only when its CTAs fill the target; and short paged decode -> 3D
# per arch (``_decode_prefers_3d``).


def _route(arch, **fields):
    base = {
        "seq_len": {"q": 16},
        "heads": {"q": 8},
        "batch": 1,
        "mask": "causal",
        "target": {"arch": arch, "num_cus": 64},
    }
    base.update(fields)
    info = explain_fwd(_spec(**base))
    assert info["supported"], info["reason"]
    return info["selected"]["path"]


_PAGED_DECODE = {
    "batch": 4,
    "seq_len": {"q": 1, "kv": 256},
    "kv_cache": {"paged": True, "page_size": 16},
}


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
class TestRoutingBoundaries:
    def test_skv_threshold(self, arch):
        assert _route(arch, seq_len={"q": 16, "kv": 512}) == "2d"
        assert _route(arch, seq_len={"q": 16, "kv": 513}) == "3d"

    def test_cu_threshold(self, arch):
        assert _route(arch, seq_len={"q": 16, "kv": 4096}) == "3d"
        assert _route(arch, batch=64, seq_len={"q": 1024, "kv": 4096}) == "2d"

    def test_decode_override(self, arch):
        assert _route(arch, **_PAGED_DECODE) == "3d"
        assert (
            _route(
                arch, **{**_PAGED_DECODE, "kv_cache": {"paged": True, "page_size": 32}}
            )
            == "2d"
        )

    def test_sliding_window_forces_2d(self, arch):
        assert _route(arch, seq_len={"q": 16, "kv": 8192}) == "3d"
        assert (
            _route(
                arch,
                seq_len={"q": 16, "kv": 8192},
                mask={"type": "sliding_window", "left": 1024},
            )
            == "2d"
        )


def test_decode_override_head_size_cohort():
    """gfx950's decode-3D cohort is D in {128, 256}; gfx942's includes 64."""
    assert _route("gfx950", head_dim=64, **_PAGED_DECODE) == "2d"
    assert _route("gfx942", head_dim=64, **_PAGED_DECODE) == "3d"


class TestRdnaRouting:
    @pytest.mark.parametrize("arch", RDNA)
    @pytest.mark.parametrize(
        "fields, candidate",
        [
            ({"mask": "causal", "seq_len": {"q": 1024}}, "attention_rdna_wmma_prefill"),
            (
                {
                    "batch": None,
                    "seq_len": None,
                    "varlen": {"seq_lens_q": [100, 700]},
                    "mask": "causal",
                },
                "attention_rdna_wmma_prefill",
            ),
            ({**_PAGED_DECODE, "mask": "causal"}, "attention_rdna_wmma_decode"),
            (
                {
                    "seq_len": {"q": 1024},
                    "mask": {
                        "type": "sliding_window",
                        "left": 64,
                        "right": 8,
                        "align": "top_left",
                    },
                },
                "attention_rdna_wmma_prefill",
            ),
        ],
        ids=["prefill", "varlen", "paged_decode", "window"],
    )
    def test_reaches_the_wmma_candidates(self, arch, fields, candidate):
        info = explain_fwd(_spec(**fields), arch=arch)
        assert info["supported"], info["reason"]
        assert info["selected"]["candidate"] == candidate
