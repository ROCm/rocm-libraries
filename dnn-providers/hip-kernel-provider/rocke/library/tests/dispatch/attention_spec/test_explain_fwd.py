# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``explain_fwd`` / ``supports_fwd`` and the combined ``explain`` / ``supports``."""

from __future__ import annotations

import json

import pytest
from pathlib import Path

from dispatch.attention_spec import SpecError, load_spec
from dispatch.attention_spec.explain import explain, explain_fwd, supports, supports_fwd
from dispatch.attention_spec.request_input import load_request, request_document
from dispatch.attention_spec.tailor import tailor

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)


def _spec(**fields):
    base = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": 2,
        "heads": {"q": 32, "kv": 8},
        "seq_len": {"q": 1024},
        "head_dim": 128,
        "mask": "causal",
        "fwd": {},
        "target": {"arch": "gfx950", "num_cus": 256},
    }
    base.update(fields)
    return load_spec({k: v for k, v in base.items() if v is not None})


class TestSupported:
    def test_shape(self):
        info = explain_fwd(_spec())
        assert set(info) == {
            "direction",
            "target",
            "request",
            "declines",
            "candidates",
            "supported",
            "reason",
            "selected",
        }
        assert (
            info["direction"],
            info["supported"],
            info["reason"],
            info["declines"],
        ) == ("fwd", True, "ok", [])
        assert info["target"] == {"arch": "gfx950", "num_cus": 256}
        assert set(info["selected"]) == {
            "candidate",
            "algorithm",
            "spec_id",
            "path",
            "kernel",
            "kernel_id",
            "explanation",
        }
        assert json.loads(json.dumps(info)) == info

    def test_unified_path_and_launched_kernel(self):
        sel = explain_fwd(_spec())["selected"]
        assert (sel["candidate"], sel["path"]) == ("attention_unified_2d", "2d")
        assert sel["kernel"].startswith("rocke_uattn2d_tiled_d128")
        sel = explain_fwd(
            _spec(seq_len={"q": 1, "kv": 4096}, kv_cache={"paged": True})
        )["selected"]
        assert (sel["candidate"], sel["path"], sel["kernel"]) == (
            "attention_unified_3d",
            "3d",
            "3d",
        )

    def test_standalone_kernel_name(self):
        sel = explain_fwd(_spec(), arch="gfx1151")["selected"]
        assert (sel["candidate"], sel["path"]) == ("attention_rdna_wmma_prefill", "")
        assert sel["kernel"].startswith("rocke_wmma_fmha_fwd_v2_bf16_d128")

    def test_supports(self):
        assert supports_fwd(_spec()) == (True, "ok")


class TestDeclined:
    def test_spec_feature_without_a_request_field(self):
        info = explain_fwd(_spec(dropout={"p": 0.1}))
        assert (info["supported"], info["reason"]) == (
            False,
            "dropout: NOT_YET_IMPLEMENTED: no forward kernel implements dropout",
        )
        assert "selected" not in info

    def test_kernel_decline(self):
        """The band arches' production route does not declare softcap."""
        ok, why = supports_fwd(_spec(softcap=30.0))
        assert not ok and "softcap" in why

    def test_unsupported_source_fields(self):
        info = explain_fwd(_spec(), unsupported=["block_mask: no field"])
        assert (info["supported"], info["unsupported"]) == (
            False,
            ["block_mask: no field"],
        )


class TestKernelName:
    def test_fp8_prefill_names_the_split_kv_kernel_auto_runs(self):
        """gfx942 has no FP8 tiled 2D kernel: the dispatcher's path is 2D, but
        the production ``auto`` route runs FP8 K/V prefill on split-KV."""
        sel = explain_fwd(
            _spec(
                seq_len={"q": 2048, "kv": 4096},
                kv_cache={"paged": True},
                fp8={"kv": True},
                target={"arch": "gfx942", "num_cus": 304},
            )
        )["selected"]
        assert (sel["candidate"], sel["path"], sel["kernel"]) == (
            "attention_unified_2d",
            "2d",
            "3d",
        )

    def test_pinned_tuning_spec_names_its_own_kernel(self):
        from dispatch.attention import dispatch_attention
        from dispatch.attention_spec.tailor_fwd import tailor_fwd

        spec_id = "gfx942_u2d_narrow_nw1_mw16_t1xb_llvm"
        spec = _spec(
            expert={"algorithm": "unified_tuning", "spec_id": spec_id},
            target={"arch": "gfx942", "num_cus": 304},
        )
        sel = explain_fwd(spec)["selected"]
        pinned = dispatch_attention(tailor_fwd(spec)).spec
        assert sel["candidate"] == f"attention_{spec_id}"
        assert sel["kernel"] == pinned.kernel_name()
        # Not the default route's kernel for the same problem.
        default = explain_fwd(_spec(target={"arch": "gfx942", "num_cus": 304}))
        assert sel["kernel"] != default["selected"]["kernel"]


class TestMaskTheKernelComputes:
    """Admission is not enough: the selected kernel must keep the keys the
    spec's mask names (hipDNN's SDPA gates make the same check)."""

    @pytest.mark.parametrize("arch", ["gfx942", "gfx1250", "gfx90a"])
    def test_full_attention_where_the_kernels_are_causal_only(self, arch):
        info = explain_fwd(
            _spec(mask="none", seq_len={"q": 64}, target={"arch": arch, "num_cus": 304})
        )
        assert info["supported"] is False
        assert info["reason"].startswith("mask: ")
        assert "for the spec's full attention" in info["reason"]

    @pytest.mark.parametrize(
        "mask",
        [
            {"type": "causal", "align": "top_left"},
            {"type": "sliding_window", "left": 8, "right": 4},
            {"type": "sliding_window", "left": 8, "align": "top_left"},
        ],
        ids=["top_left_cross_length", "window", "top_left_window"],
    )
    def test_gfx90a_bands_other_than_bottom_right_causal(self, mask):
        info = explain_fwd(
            _spec(
                mask=mask,
                seq_len={"q": 64, "kv": 96},
                target={"arch": "gfx90a", "num_cus": 104},
            )
        )
        assert info["supported"] is False
        assert info["reason"].startswith("mask: ")

    @pytest.mark.parametrize("arch", ["gfx942", "gfx90a"])
    def test_same_keys_in_another_form_is_served(self, arch):
        """Square, fixed lengths: top-left causal keeps the bottom-right keys;
        and a bottom-right causal window is what these kernels compute."""
        for mask in (
            {"type": "causal", "align": "top_left"},
            {"type": "sliding_window", "left": 8},
        ):
            info = explain_fwd(
                _spec(
                    mask=mask, seq_len={"q": 64}, target={"arch": arch, "num_cus": 304}
                )
            )
            assert info["supported"], (mask, info["reason"])

    @pytest.mark.parametrize("arch", ["gfx942", "gfx1250", "gfx90a"])
    @pytest.mark.parametrize(
        "lengths",
        [
            {
                "batch": None,
                "seq_len": None,
                "varlen": {"seq_lens_q": [64, 17], "seq_lens_kv": [64, 40]},
            },
            {"seq_len": {"q": 64}, "kv_cache": {"paged": True, "page_size": 16}},
        ],
        ids=["varlen", "paged"],
    )
    def test_square_maxima_without_fixed_lengths_is_declined(self, arch, lengths):
        """Square maxima are not square sequences: with varlen lengths or a KV
        cache (per-sequence context lengths) top-left causal keeps other keys
        than the bottom-right causal these kernels compute (``fixed_lengths``)."""
        spec = _spec(
            mask={"type": "causal", "align": "top_left"},
            target={"arch": arch, "num_cus": 304},
            **lengths,
        )
        assert spec.max_seq_q == spec.max_seq_kv and not spec.fixed_lengths
        info = explain_fwd(spec)
        assert info["supported"] is False
        assert info["reason"].startswith("mask: "), info["reason"]
        assert info["reason"].endswith("for the spec's left=None right=0 top_left")

    def test_gfx950_serves_every_band(self):
        for mask in ("none", {"type": "sliding_window", "left": 8, "right": 4}):
            assert explain_fwd(_spec(mask=mask))["supported"]


class TestCombined:
    def test_one_entry_per_direction(self):
        info = explain(_spec(bwd={}))
        assert set(info) == {"fwd", "bwd"}
        assert info["fwd"]["request"]["emit_lse"] is True
        assert supports(_spec(bwd={})) == (True, "ok")

    def test_forward_selection_keeps_training_lse_and_expert_pin(self):
        spec = _spec(bwd={}, expert={"algorithm": "unified_2d"})
        info = explain(spec, directions=("fwd",))
        assert tuple(info) == ("fwd",)
        assert info["fwd"]["supported"], info["fwd"]["reason"]
        assert info["fwd"]["request"]["emit_lse"] is True
        assert info["fwd"]["request"]["algorithm"] == "unified_2d"
        tailored = tailor(spec, directions=("fwd",))
        assert tuple(tailored) == ("fwd",)
        assert tailored["fwd"].spec is spec
        assert tailored["fwd"].request.emit_lse is True
        assert tailored["fwd"].request.algorithm == "unified_2d"
        # The pin belongs to forward, so evaluating backward would fail.
        for entry_point in (explain, tailor):
            with pytest.raises(SpecError, match=r"^expert\.algorithm:"):
                entry_point(spec, directions=("bwd",))

    @pytest.mark.parametrize("entry_point", [explain, tailor])
    @pytest.mark.parametrize("form", ["spec", "request"])
    def test_selection_uses_owner_order_and_accepts_generators(self, entry_point, form):
        spec = _spec(bwd={})
        owner = (
            spec
            if form == "spec"
            else load_request(request_document(tailor(spec), spec=spec))
        )
        selected = entry_point(owner, directions=iter(("bwd", "fwd", "bwd")))
        assert tuple(selected) == ("fwd", "bwd")
        fwd = entry_point(owner, directions={"fwd"})["fwd"]
        if entry_point is explain:
            assert fwd == selected["fwd"]
            assert fwd["request"]["emit_lse"] is True
        else:
            assert fwd.request == selected["fwd"].request
            assert fwd.identity == selected["fwd"].identity
            assert fwd.request.emit_lse is True

    @pytest.mark.parametrize("entry_point", [explain, tailor])
    @pytest.mark.parametrize(
        "directions,reason",
        [
            ("fwd", "not a string"),
            ([], "at least one block"),
            (["bwd"], "no such block"),
            (["unknown"], "no such block"),
            (1, "iterable of block names"),
            ([1], "block names must be strings"),
        ],
    )
    def test_invalid_direction_selection(self, entry_point, directions, reason):
        with pytest.raises(SpecError, match=reason):
            entry_point(_spec(), directions=directions)

    def test_first_declined_direction_is_named(self):
        ok, why = supports(_spec(bwd={"deterministic": True}))
        assert not ok and why.startswith("bwd: DETERMINISTIC")
        ok, why = supports(_spec(dropout={"p": 0.1}, bwd={}))
        assert not ok and why.startswith("fwd: dropout")

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1151"])
    @pytest.mark.parametrize(
        "name",
        sorted(
            p.stem
            for p in EXAMPLES.glob("*.json")
            if not p.stem.startswith(("spec_list", "request_"))
        ),
    )
    def test_examples_explain(self, name, arch):
        """Every example explains on every target; all but softcap_sinks (no
        band-arch softcap) run there."""
        info = explain(load_spec(EXAMPLES / f"{name}.json"), arch=arch, num_cus=256)
        assert json.loads(json.dumps(info)) == info
        ok = all(i["supported"] for i in info.values())
        assert ok == (name != "softcap_sinks" or arch == "gfx1151"), info


class TestVarlenKernelName:
    def test_selected_kernel_uses_the_real_query_token_count(self, monkeypatch):
        """The unified route launches a varlen spec with ``total_q =
        sum(seq_lens_q)``; explain must name the kernel for that problem."""
        import dispatch.attention_spec.explain as E

        seen = []
        real = E.kernel_name

        def spy(result, path, total_q=None):
            seen.append(total_q)
            return real(result, path, total_q)

        monkeypatch.setattr(E, "kernel_name", spy)
        spec = load_spec(EXAMPLES / "varlen_prefill.json")
        info = explain_fwd(spec, arch="gfx950", num_cus=256)
        assert info["supported"], info["reason"]
        assert seen == [512 + 1024 + 2048]


class TestRdnaExplicitWindowBand:
    """``asked_band_for_request`` reads the RDNA ``window_*`` fields with the
    defaults the RDNA kernels define (``gfx1151._window_bounds`` /
    ``mask_arguments``), so a valid request is not declined with ``mask:``."""

    @pytest.mark.parametrize(
        "fields, want",
        [
            # causal kind + window_left, window_right unset: right = 0, kind's alignment
            (dict(mask_type="BOTTOM_RIGHT_CAUSAL", window_left=127), (128, 0, "BR")),
            (dict(mask_type="TOP_LEFT_CAUSAL", window_left=63), (64, 0, "TL")),
            # causal kind with an unbounded left side is plain causal
            (dict(mask_type="BOTTOM_RIGHT_CAUSAL", window_left=-1), (None, 0, "BR")),
            # sliding window + window_left, window_right unset: right = 0
            (dict(mask_type="SLIDING_WINDOW", window_left=31), (32, 0, "TL")),
            (
                dict(
                    mask_type="SLIDING_WINDOW", window_left=31, window_bottom_right=True
                ),
                (32, 0, "BR"),
            ),
            # an explicit window_right = -1 keeps the right side unbounded
            (
                dict(mask_type="SLIDING_WINDOW", window_left=31, window_right=-1),
                (32, None, "TL"),
            ),
            (dict(mask_type="NO_MASK", window_right=16), (None, 16, "TL")),
        ],
    )
    def test_matches_the_rdna_kernel_band(self, fields, want):
        from dispatch.attention import AttentionMaskType, AttentionRequest
        from dispatch.attention.common import Alignment, AttentionBand
        from dispatch.attention.gfx1151 import mask_arguments
        from dispatch.attention_spec.explain import asked_band_for_request
        from rocke.numeric.sdpa_reference import window_to_hipdnn_left

        fields = dict(fields, mask_type=AttentionMaskType[fields["mask_type"]])
        req = AttentionRequest(
            batch=1,
            nhead_q=8,
            nhead_k=8,
            seqlen_q=1024,
            seqlen_k=1024,
            hdim_q=64,
            hdim_v=64,
            dtype="fp16",
            arch="gfx1151",
            **fields,
        )
        align = {"BR": Alignment.BOTTOM_RIGHT, "TL": Alignment.TOP_LEFT}
        asked = asked_band_for_request(req)
        assert asked == AttentionBand(want[0], want[1], align[want[2]])
        bottom_right, left, right = mask_arguments(req)
        assert asked == AttentionBand(
            window_to_hipdnn_left(left),
            None if right < 0 else right,
            Alignment.BOTTOM_RIGHT if bottom_right else Alignment.TOP_LEFT,
        )
