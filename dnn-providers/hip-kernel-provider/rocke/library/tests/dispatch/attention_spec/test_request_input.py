# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Form B (request input form) tests: validation, identity, round-trip, explain,
stubbed run(), CLI ``tailor``, and benchmark harness mixed lists (no GPU)."""

from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pytest
from pathlib import Path

from benchmarks.common import attention_spec_bench as B
from dispatch.attention import AttentionMaskType, AttentionRequest
from dispatch.attention_bwd.registry import AttentionBwdRequest
from dispatch.attention_spec import cli, load_spec, spec_identity
from dispatch.attention_spec.explain import explain, supports
from dispatch.attention_spec.inputs import load_input, load_inputs
from dispatch.attention_spec.request_input import (
    RequestDoc,
    RequestRuntime,
    from_request,
    is_request_document,
    load_request,
    request_document,
    request_identity,
    resolve_request_target,
)
from dispatch.attention_spec.run import (
    DirectionRun,
    NotRunnable,
    request_reference_band,
    request_shapes,
    run,
)
from dispatch.attention_spec.spec import Inputs, SpecError
from dispatch.attention_spec.tailor import tailor
from kernels.common.attention_bwd_plan import AttnBwdRequest
from kernels.common.attention_bwd_unified_plan import AttnBwdUnifiedRequest

EXAMPLES = (
    Path(__file__).resolve().parents[3] / "dispatch" / "attention_spec" / "examples"
)
_PACKAGE = EXAMPLES.parent
_REQUEST_SCHEMA = json.loads(
    (_PACKAGE / "schema_request_v1.json").read_text(encoding="utf-8")
)
FORM_B_EXAMPLES = sorted(EXAMPLES.glob("request_*.json"))
FORM_A_EXAMPLES = sorted(
    p
    for p in EXAMPLES.glob("*.json")
    if not p.name.startswith(("spec_list", "request_"))
)


def _fwd_doc(**field_overrides):
    fields = {
        "batch": 2,
        "nhead_q": 8,
        "nhead_k": 4,
        "seqlen_q": 64,
        "seqlen_k": 64,
        "hdim_q": 128,
        "hdim_v": 128,
        "dtype": "bf16",
        "arch": "gfx950",
        "mask_type": "BOTTOM_RIGHT_CAUSAL",
    }
    fields.update(field_overrides)
    return {
        "schema_version": 1,
        "id": "req-fwd",
        "request": {
            "fwd": {
                "type": "AttentionRequest",
                "scale": 0.08838834764831843,
                "fields": fields,
            }
        },
    }


def _bwd_doc(**field_overrides):
    fields = {
        "b": 2,
        "h_q": 8,
        "h_k": 4,
        "h_v": 4,
        "s_q": 64,
        "s_kv": 64,
        "d_qk": 128,
        "d_v": 128,
        "dtype": "bf16",
        "right_bound": 0,
        "bottom_right": True,
        "scale": 0.08838834764831843,
    }
    fields.update(field_overrides)
    return {
        "schema_version": 1,
        "id": "req-bwd",
        "request": {
            "bwd": {
                "type": "AttnBwdRequest",
                "arch": "gfx950",
                "fields": fields,
            }
        },
    }


def _both_doc(*, emit_lse: bool = True, bwd_overrides: dict | None = None):
    fwd = _fwd_doc(emit_lse=emit_lse)["request"]["fwd"]
    bwd = _bwd_doc(**(bwd_overrides or {}))["request"]["bwd"]
    return {
        "schema_version": 1,
        "id": "req-both",
        "request": {"fwd": fwd, "bwd": bwd},
    }


# ----------------------------------------------------------------- validation


class TestValidation:
    def test_valid_fwd_bwd_and_both(self):
        fwd = load_request(_fwd_doc())
        assert fwd.directions == ("fwd",)
        bwd = load_request(_bwd_doc())
        assert bwd.directions == ("bwd",)
        both = load_request(_both_doc())
        assert both.directions == ("fwd", "bwd")

    def test_unknown_field_rejected_with_path(self):
        doc = _fwd_doc(mystery=1)
        with pytest.raises(SpecError) as info:
            load_request(doc)
        assert info.value.path == "request.fwd.fields.mystery"

        bdoc = _bwd_doc(mystery=1)
        with pytest.raises(SpecError) as info:
            load_request(bdoc)
        assert info.value.path == "request.bwd.fields.mystery"

    def test_mixing_form_a_and_form_b_rejected(self):
        doc = {**_fwd_doc(), "dtype": "bf16", "heads": {"q": 8}}
        with pytest.raises(SpecError) as info:
            load_input(doc)
        assert info.value.path == "request"
        assert "cannot be combined" in info.value.message

    def test_missing_forward_scale_rejected(self):
        doc = _fwd_doc()
        del doc["request"]["fwd"]["scale"]
        with pytest.raises(SpecError) as info:
            load_request(doc)
        assert info.value.path == "request.fwd.scale"

    def test_bad_enum_name_and_raw_int_mask_rejected(self):
        for bad in ("CAUSAL", 2, True):
            with pytest.raises(SpecError) as info:
                load_request(_fwd_doc(mask_type=bad))
            assert info.value.path == "request.fwd.fields.mask_type"

    def test_nhead_k_not_dividing_nhead_q_names_path(self):
        with pytest.raises(SpecError) as info:
            load_request(_fwd_doc(nhead_q=8, nhead_k=3))
        assert info.value.path == "request.fwd.fields.nhead_k"

        with pytest.raises(SpecError) as info:
            load_request(_bwd_doc(h_q=8, h_k=3, h_v=4))
        assert info.value.path == "request.bwd.fields.h_k"

    def test_emit_lse_false_with_bwd_rejected(self):
        with pytest.raises(SpecError) as info:
            load_request(_both_doc(emit_lse=False))
        assert info.value.path == "request.fwd.fields.emit_lse"

    def test_fwd_bwd_shape_disagreement_rejected(self):
        with pytest.raises(SpecError) as info:
            load_request(_both_doc(bwd_overrides={"s_kv": 128}))
        assert info.value.path == "request.bwd.fields"
        assert "disagree" in info.value.message

    @pytest.mark.parametrize("unified", [False, True])
    @pytest.mark.parametrize(
        "overrides, field",
        [
            ({"right_bound": -1}, "mask band"),
            ({"left_bound": 7}, "mask band"),
            ({"scale": 0.25}, "scale"),
            ({"scale_is_device_tensor": True}, "scale_is_device_tensor"),
            ({"has_bias": True}, "has_bias"),
            ({"alibi": True}, "alibi"),
            ({"fp8": True}, "fp8"),
            ({"dropout": 0.25}, "dropout"),
            ({"other_features": ["block_mask"]}, "other_features"),
            ({"k_dtype": "fp16"}, "k_dtype"),
            ({"v_dtype": "fp16"}, "v_dtype"),
            ({"o_dtype": "fp16"}, "o_dtype"),
        ],
    )
    def test_fwd_bwd_semantic_disagreement_rejected(self, unified, overrides, field):
        raw = self._both_with_bwd_type(unified)
        raw["request"]["bwd"]["fields"].update(overrides)
        with pytest.raises(SpecError, match=f"disagree on {field}"):
            load_request(raw)
        fwd = load_request(
            {"schema_version": 1, "request": {"fwd": raw["request"]["fwd"]}}
        )
        bwd = load_request(
            {"schema_version": 1, "request": {"bwd": raw["request"]["bwd"]}}
        )
        with pytest.raises(SpecError, match=f"disagree on {field}"):
            from_request(
                fwd=fwd.fwd.request,
                bwd=bwd.bwd.request,
                scale=fwd.fwd.scale,
                fwd_runtime=fwd.fwd.runtime,
                bwd_runtime=bwd.bwd.runtime,
            )

    @staticmethod
    def _both_with_bwd_type(unified):
        raw = _both_doc()
        if unified:
            raw["request"]["bwd"] = {
                "type": "AttnBwdUnifiedRequest",
                "arch": "gfx950",
                "fields": {
                    "num_seqs": 2,
                    "h_q": 8,
                    "h_kv": 4,
                    "d_qk": 128,
                    "d_v": 128,
                    "total_q": 128,
                    "max_seqlen_q": 64,
                    "max_seqlen_kv": 64,
                    "page": 32,
                    "num_blocks": 4,
                    "max_blocks_per_seq": 2,
                },
                "runtime": {"seq_lens_q": [64, 64], "seq_lens_kv": [64, 64]},
            }
        return raw

    @pytest.mark.parametrize("unified", [False, True])
    @pytest.mark.parametrize(
        "fwd_field, bwd_field",
        [
            ("use_sinks", "sinks"),
            ("use_softcap", "softcap"),
            ("use_qq_bias", "qq_bias"),
        ],
    )
    def test_fwd_bwd_score_features_must_match(self, unified, fwd_field, bwd_field):
        raw = self._both_with_bwd_type(unified)
        raw["request"]["fwd"]["fields"][fwd_field] = True
        with pytest.raises(SpecError, match=f"disagree on {bwd_field}"):
            load_request(raw)
        if unified:
            raw["request"]["bwd"]["fields"][bwd_field] = (
                10.0 if bwd_field == "softcap" else True
            )
        else:
            raw["request"]["bwd"]["fields"]["other_features"] = [bwd_field]
        assert load_request(raw).directions == ("fwd", "bwd")

    @pytest.mark.parametrize("unified", [False, True])
    def test_equivalent_bands_default_scale_and_separate_packing(self, unified):
        raw = self._both_with_bwd_type(unified)
        raw["request"]["fwd"]["fields"]["mask_type"] = "TOP_LEFT_CAUSAL"
        raw["request"]["bwd"]["fields"]["scale"] = None
        doc = load_request(raw)
        assert doc.fwd.scale == doc.bwd.request.problem.resolved_scale()
        # Dense forward can share logical O/LSE with independently paged backward.
        assert doc.fwd.runtime is None
        if unified:
            assert doc.fwd.request.kv_block_size != doc.bwd.request.problem.page

    def test_deprecated_causal_and_explicit_window_bands_resolve(self):
        raw = _both_doc(bwd_overrides={"causal": True, "right_bound": -1})
        assert load_request(raw).directions == ("fwd", "bwd")
        raw = _both_doc(bwd_overrides={"left_bound": 7})
        raw["request"]["fwd"]["fields"].update(
            mask_type="SLIDING_WINDOW",
            window_left=7,
            window_right=0,
            window_bottom_right=True,
        )
        assert load_request(raw).directions == ("fwd", "bwd")

    @pytest.mark.parametrize("unified", [False, True])
    def test_alignment_uses_actual_sequence_lengths(self, unified):
        raw = self._both_with_bwd_type(unified)
        raw["request"]["fwd"]["fields"].update(
            layout="ragged", mask_type="TOP_LEFT_CAUSAL"
        )
        runtime = {"seq_lens_q": [32, 64], "seq_lens_kv": [32, 64]}
        raw["request"]["fwd"]["runtime"] = copy.deepcopy(runtime)
        raw["request"]["bwd"]["runtime"] = copy.deepcopy(runtime)
        if unified:
            raw["request"]["bwd"]["fields"]["total_q"] = 96
        else:
            raw["request"]["bwd"]["fields"]["layout"] = "thd"
        assert load_request(raw).directions == ("fwd", "bwd")
        # Equal maxima do not make the first sequence square.
        for direction in ("fwd", "bwd"):
            raw["request"][direction]["runtime"]["seq_lens_kv"][0] = 48
        with pytest.raises(SpecError, match="disagree on mask band"):
            load_request(raw)

    def test_alignment_disagreement_on_rectangular_fixed_lengths(self):
        raw = _both_doc(bwd_overrides={"s_kv": 128})
        raw["request"]["fwd"]["fields"].update(
            seqlen_k=128, mask_type="TOP_LEFT_CAUSAL"
        )
        with pytest.raises(SpecError, match="disagree on mask band"):
            load_request(raw)

    def test_fixed_and_runtime_lengths_must_agree(self):
        raw = self._both_with_bwd_type(True)
        raw["request"]["bwd"]["runtime"]["seq_lens_kv"][0] = 32
        with pytest.raises(SpecError, match="disagree on runtime.seq_lens_kv"):
            load_request(raw)

    def test_padding_bias_hint_rejected_at_json_and_python_boundary(self):
        raw = _fwd_doc()
        raw["inputs"] = {"bias_key_lengths": [32, 64]}
        with pytest.raises(SpecError, match="inputs.bias_key_lengths"):
            load_request(raw)
        entry = load_request(_fwd_doc()).fwd
        inputs = Inputs(bias_key_lengths=(32, 64))
        with pytest.raises(SpecError, match="inputs.bias_key_lengths"):
            RequestDoc(fwd=entry, inputs=inputs)
        with pytest.raises(SpecError, match="inputs.bias_key_lengths"):
            from_request(fwd=entry.request, scale=entry.scale, inputs=inputs)

    def test_unknown_type_rejected(self):
        doc = _fwd_doc()
        doc["request"]["fwd"]["type"] = "MysteryRequest"
        with pytest.raises(SpecError) as info:
            load_request(doc)
        assert info.value.path == "request.fwd.type"

        bdoc = _bwd_doc()
        bdoc["request"]["bwd"]["type"] = "MysteryBwd"
        with pytest.raises(SpecError) as info:
            load_request(bdoc)
        assert info.value.path == "request.bwd.type"

    def test_device_fill_listed_in_filled_and_conflicts_rejected(self, monkeypatch):
        import dispatch.attention_spec.request_input as RI

        doc_dict = _fwd_doc()
        del doc_dict["request"]["fwd"]["fields"]["arch"]
        doc = load_request(doc_dict)
        assert doc.fwd.request.arch == ""

        monkeypatch.setattr(RI, "detected_arch", lambda: "gfx950")
        resolved = resolve_request_target(doc)
        assert resolved.fwd.request.arch == "gfx950"
        assert resolved.filled == ("request.fwd.fields.arch",)

        # Passing arch and num_cus fills both unset fields.
        resolved2 = resolve_request_target(doc, arch="gfx942", num_cus=304)
        assert resolved2.fwd.request.arch == "gfx942"
        assert resolved2.fwd.request.num_cus == 304
        assert resolved2.filled == (
            "request.fwd.fields.arch",
            "request.fwd.fields.num_cus",
        )

        # Conflicting arch on an already-pinned Form B doc fails loudly.
        pinned = load_request(_fwd_doc(arch="gfx950", num_cus=256))
        with pytest.raises(SpecError, match="conflicting"):
            resolve_request_target(pinned, arch="gfx942")
        with pytest.raises(SpecError, match="conflicting"):
            resolve_request_target(pinned, num_cus=128)

    def test_from_request_python_objects(self):
        fwd_req = AttentionRequest(
            batch=2,
            nhead_q=8,
            nhead_k=4,
            seqlen_q=64,
            seqlen_k=64,
            hdim_q=128,
            hdim_v=128,
            arch="gfx950",
            dtype="bf16",
            mask_type=AttentionMaskType.BOTTOM_RIGHT_CAUSAL,
            emit_lse=True,
        )
        bwd_req = AttentionBwdRequest(
            problem=AttnBwdRequest(
                b=2,
                h_q=8,
                h_k=4,
                h_v=4,
                s_q=64,
                s_kv=64,
                d_qk=128,
                d_v=128,
                dtype="bf16",
                right_bound=0,
                bottom_right=True,
                scale=0.1,
            ),
            arch="gfx950",
        )
        doc = from_request(fwd=fwd_req, bwd=bwd_req, scale=0.1, id="py-obj")
        assert doc.directions == ("fwd", "bwd")
        assert load_request(doc.to_json()) == doc


# -------------------------------------------------------------------- runtime


class TestRuntime:
    def test_ragged_and_paged_require_runtime_lengths(self):
        for layout in ("ragged", "paged"):
            doc = _fwd_doc(layout=layout)
            with pytest.raises(SpecError) as info:
                load_request(doc)
            assert info.value.path == "request.fwd.runtime"

    def test_dense_rejects_runtime_lengths(self):
        doc = _fwd_doc(layout="dense")
        doc["request"]["fwd"]["runtime"] = {
            "seq_lens_q": [64, 64],
            "seq_lens_kv": [64, 64],
        }
        with pytest.raises(SpecError) as info:
            load_request(doc)
        assert info.value.path == "request.fwd.runtime"

    def test_runtime_bounds_checked_against_fields(self):
        doc = _fwd_doc(layout="ragged", batch=2, seqlen_q=64, seqlen_k=64)
        # Wrong count
        bad = copy.deepcopy(doc)
        bad["request"]["fwd"]["runtime"] = {"seq_lens_q": [64], "seq_lens_kv": [64, 64]}
        with pytest.raises(SpecError, match="batch"):
            load_request(bad)
        # Max mismatch
        bad2 = copy.deepcopy(doc)
        bad2["request"]["fwd"]["runtime"] = {
            "seq_lens_q": [32, 48],
            "seq_lens_kv": [64, 64],
        }
        with pytest.raises(SpecError, match="seqlen_q"):
            load_request(bad2)

    def test_bwd_thd_and_unified_runtime_checks(self):
        # THD requires runtime
        thd = _bwd_doc(layout="thd", max_total_q=100, max_total_kv=100)
        with pytest.raises(SpecError) as info:
            load_request(thd)
        assert info.value.path == "request.bwd.runtime"

        # Exceeding max_total_q fails
        thd["request"]["bwd"]["runtime"] = {
            "seq_lens_q": [64, 64],
            "seq_lens_kv": [32, 64],
        }
        with pytest.raises(SpecError, match="max_total_q"):
            load_request(thd)

        # Valid THD succeeds
        thd["request"]["bwd"]["runtime"]["seq_lens_q"] = [36, 64]
        assert load_request(thd).bwd.runtime.seq_lens_q == (36, 64)

        # Dense bwd rejects runtime lengths
        dense = _bwd_doc(layout="dense")
        dense["request"]["bwd"]["runtime"] = {
            "seq_lens_q": [64, 64],
            "seq_lens_kv": [64, 64],
        }
        with pytest.raises(SpecError) as info:
            load_request(dense)
        assert info.value.path == "request.bwd.runtime"

        # AttnBwdUnifiedRequest requires runtime matching total_q
        uni = {
            "schema_version": 1,
            "request": {
                "bwd": {
                    "type": "AttnBwdUnifiedRequest",
                    "arch": "gfx950",
                    "fields": {
                        "num_seqs": 2,
                        "h_q": 8,
                        "h_kv": 4,
                        "d_qk": 128,
                        "d_v": 128,
                        "total_q": 96,
                        "max_seqlen_q": 64,
                        "max_seqlen_kv": 64,
                        "page": 16,
                        "num_blocks": 8,
                        "max_blocks_per_seq": 4,
                    },
                    "runtime": {"seq_lens_q": [32, 64], "seq_lens_kv": [32, 64]},
                }
            },
        }
        assert isinstance(load_request(uni).bwd.request.problem, AttnBwdUnifiedRequest)
        uni["request"]["bwd"]["runtime"]["seq_lens_q"] = [40, 64]
        with pytest.raises(SpecError, match="total_q"):
            load_request(uni)


# ------------------------------------------------------------------- identity


class TestIdentity:
    def test_request_identity_disjoint_from_spec_identity_and_order_independent(self):
        spec = load_spec(EXAMPLES / "train_step.json")
        doc_a = load_request(
            request_document(tailor(spec, arch="gfx950", num_cus=256), spec=spec)
        )
        # Re-order keys in JSON and verify identical hash.
        raw = doc_a.to_json()
        reordered = dict(reversed(list(raw.items())))
        reordered["request"] = dict(reversed(list(raw["request"].items())))
        reordered["request"]["fwd"]["fields"] = dict(
            reversed(list(raw["request"]["fwd"]["fields"].items()))
        )
        doc_b = load_request(reordered)

        assert request_identity(doc_a) == request_identity(doc_b)
        assert request_identity(doc_a, "fwd") == request_identity(doc_b, "fwd")
        assert request_identity(doc_a, "bwd") == request_identity(doc_b, "bwd")
        assert request_identity(doc_a) != spec_identity(spec)
        assert request_identity(doc_a, "fwd") != spec_identity(spec, "fwd")
        assert request_identity(doc_a, "bwd") != spec_identity(spec, "bwd")

        # Tailored.identity returns the matching identity for each form.
        assert tailor(spec, arch="gfx950", num_cus=256)[
            "fwd"
        ].identity == spec_identity(spec, "fwd")
        assert tailor(doc_a)["fwd"].identity == request_identity(doc_a, "fwd")


# --------------------------------------------------- round-trip & explain


class TestRoundTripAndExplain:
    @pytest.mark.parametrize("arch", ["gfx942", "gfx950", "gfx1151"])
    @pytest.mark.parametrize(
        "path", FORM_A_EXAMPLES, ids=[p.stem for p in FORM_A_EXAMPLES]
    )
    def test_tailor_round_trip_matches_explain(self, path, arch):
        spec = load_spec(path)
        t_a = tailor(spec, arch=arch, num_cus=256)
        declined = {d: t.declines for d, t in t_a.items() if t.declines}
        if declined:
            with pytest.raises(
                SpecError, match="cannot export declined features"
            ) as info:
                request_document(t_a, spec=spec)
            direction = next(iter(declined))
            assert info.value.path == f"request.{direction}"
            assert all(reason in info.value.message for reason in declined[direction])
            return
        raw_doc = request_document(t_a, spec=spec)
        assert is_request_document(raw_doc)
        doc = load_request(raw_doc)
        t_b = tailor(doc)
        for d in spec.directions:
            assert t_b[d].request == t_a[d].request
            assert t_b[d].scale == pytest.approx(t_a[d].scale)

        exp_a = explain(spec, arch=arch, num_cus=256)
        exp_b = explain(doc)
        for d in spec.directions:
            assert exp_b[d]["form"] == "request"
            assert exp_b[d]["filled"] == []
            assert "declines" not in exp_b[d]
            assert exp_b[d]["supported"] == exp_a[d]["supported"]
            if exp_a[d]["supported"]:
                assert exp_b[d]["selected"] == exp_a[d]["selected"]

    def test_form_b_mask_mismatch_is_a_mask_decline(self):
        # gfx942 unified kernels compute bottom-right causal only; full NO_MASK
        # must be declined with a "mask:" reason.
        doc = load_request(_fwd_doc(arch="gfx942", mask_type="NO_MASK", num_cus=304))
        info = explain(doc)["fwd"]
        assert not info["supported"]
        assert info["reason"].startswith("mask:")
        ok, why = supports(doc)
        assert not ok and "mask:" in why

    def test_explain_lists_filled_fields(self):
        raw = _fwd_doc()
        del raw["request"]["fwd"]["fields"]["arch"]
        doc = load_request(raw)
        info = explain(doc, arch="gfx950", num_cus=256)["fwd"]
        assert info["supported"]
        assert info["filled"] == [
            "request.fwd.fields.arch",
            "request.fwd.fields.num_cus",
        ]

    def test_committed_request_examples_are_current(self):
        for base_name in ("train_step", "decode_paged"):
            spec = load_spec(EXAMPLES / f"{base_name}.json")
            want = request_document(tailor(spec, arch="gfx950", num_cus=256), spec=spec)
            got = json.loads(
                (EXAMPLES / f"request_{base_name}.json").read_text(encoding="utf-8")
            )
            assert got == want

    @pytest.mark.parametrize("seed", [None, 17])
    def test_request_export_preserves_input_distributions(self, seed):
        spec = dataclasses.replace(
            load_spec(EXAMPLES / "train_step.json"),
            inputs=Inputs(seed=seed, std={"q": 0.125, "k": 0.25, "do": 0.75}),
        )
        tailored = tailor(spec, arch="gfx950", num_cus=256)
        raw = request_document(tailored)
        assert raw["inputs"] == spec.inputs.to_json()
        doc = load_request(raw)
        assert doc.inputs == spec.inputs
        assert request_document(tailor(doc))["inputs"] == raw["inputs"]

    def test_request_export_refuses_padding_bias_hints(self):
        spec = load_spec(EXAMPLES / "train_step.json").to_json()
        spec["bias"] = {"dtype": "fp32"}
        spec["inputs"] = {"seed": 17, "bias_key_lengths": [32] * spec["batch"]}
        spec = load_spec(spec)
        with pytest.raises(SpecError, match="inputs.bias_key_lengths.*padding-bias"):
            request_document(tailor(spec, arch="gfx950", num_cus=256))

    @pytest.mark.parametrize(
        "overrides, reason",
        [
            ({"dropout": {"p": 0.25}}, "dropout"),
            ({"layout": "packed_qkv", "heads": {"q": 8, "kv": 8}}, "layout"),
        ],
    )
    def test_request_export_refuses_declined_features(self, overrides, reason):
        raw = load_spec(EXAMPLES / "train_step.json").to_json()
        raw.update(overrides)
        spec = load_spec(raw)
        tailored = tailor(spec, arch="gfx950", num_cus=256)
        assert tailored["fwd"].declines
        with pytest.raises(
            SpecError, match=f"cannot export declined features: {reason}"
        ):
            request_document(tailored)


# -------------------------------------------------------------- stubbed run()


class TestRunFormB:
    def test_request_shapes_and_reference_band(self):
        # Ragged forward
        ragged = _fwd_doc(layout="ragged", batch=2, seqlen_q=64, seqlen_k=128)
        ragged["request"]["fwd"]["runtime"] = {
            "seq_lens_q": [16, 64],
            "seq_lens_kv": [32, 128],
        }
        r_doc = load_request(ragged)
        rs = request_shapes(r_doc)
        assert rs.varlen and rs.lens_q == (16, 64) and rs.lens_kv == (32, 128)
        band = request_reference_band(tailor(r_doc)["fwd"])
        assert band == {"left_bound": -1, "right_bound": 0, "top_left": False}

        # Paged uniform decode (as generated from decode_paged.json)
        p_doc = load_request(EXAMPLES / "request_decode_paged.json")
        ps = request_shapes(p_doc)
        assert not ps.varlen and ps.batch == 16 and ps.max_q == 1 and ps.max_kv == 8192

        # Dense bhsd backward
        b_doc = load_request(_bwd_doc())
        bs = request_shapes(b_doc)
        assert not bs.varlen and bs.layout == "bhsd"
        assert request_reference_band(tailor(b_doc)["bwd"]) == {
            "left_bound": -1,
            "right_bound": 0,
            "top_left": False,
        }

    @pytest.mark.parametrize(
        "override, match",
        [
            ({"use_qq_bias": True}, "use_qq_bias"),
            ({"use_softcap": True}, "cap value"),
            ({"kv_layout": "strided"}, "kv_layout"),
        ],
    )
    def test_run_refuses_unrunnable_request_fields(self, override, match):
        doc = load_request(_fwd_doc(**override))
        with pytest.raises(NotRunnable, match=match):
            run(doc)

    def test_a_form_b_bias_is_full_in_the_named_dtype(self):
        import dispatch.attention_spec.run as R

        for name, want in (("f32", "fp32"), ("q", "bf16")):
            doc = load_request(_fwd_doc(use_attn_bias=True, attn_bias_dtype=name))
            R._not_runnable(doc)
            s = request_shapes(doc)
            bias = R._attn_bias(doc, s, {}, 0)
            assert R._doc_bias_dtype(doc) == want
            assert bias.shape == (s.batch, s.heads_q, s.max_q, s.max_kv)

    def test_run_feeds_forward_into_backward_on_form_b(self, monkeypatch):
        import dispatch.attention_spec.run as R

        doc = load_request(_both_doc(bwd_overrides={"s_q": 64, "s_kv": 64}))
        shapes = request_shapes(doc)
        seen_bwd_fwd: list[DirectionRun | None] = []

        monkeypatch.setattr(R, "detected_arch", lambda: "gfx950")
        monkeypatch.setattr(R, "_fwd_selection", lambda t, s: ("fake", "unified_route"))

        def fake_fwd(t, s, given, **kw):
            q = np.zeros(s.shape("q"), dtype=np.float32)
            k = np.zeros(s.shape("k"), dtype=np.float32)
            v = np.zeros(s.shape("v"), dtype=np.float32)
            o = np.ones(s.shape("out"), dtype=np.float32) * 0.25
            lse = np.ones(s.shape("lse"), dtype=np.float32) * 1.5
            return DirectionRun(
                direction="fwd",
                candidate="cand_fwd",
                algorithm="alg",
                path="2d",
                kernels=("kf",),
                us=1.0,
                max_abs={},
                tolerance={},
                passed=None,
                outputs={"q": q, "k": k, "v": v, "out": o, "lse": lse},
            )

        def fake_bwd(t, s, given, fwd_res, **kw):
            seen_bwd_fwd.append(fwd_res)
            return DirectionRun(
                direction="bwd",
                candidate="cand_bwd",
                algorithm="general",
                path="general",
                kernels=("kb",),
                us=2.0,
                max_abs={},
                tolerance={},
                passed=None,
                outputs={"lse": fwd_res.outputs["lse"]},
            )

        monkeypatch.setattr(R, "_run_fwd", fake_fwd)
        monkeypatch.setattr(R, "_run_bwd", fake_bwd)
        res = run(doc)
        assert set(res) == {"fwd", "bwd"}
        assert seen_bwd_fwd[0] is res["fwd"]
        assert np.array_equal(res["bwd"].outputs["lse"], res["fwd"].outputs["lse"])


# ------------------------------------------------------------ CLI & harness


class TestCliAndHarness:
    def test_cli_tailor_validate_explain_and_mixed_list(self, tmp_path, capsys):
        # Single file tailor -> stdout & --out
        out_file = tmp_path / "tailored.json"
        rc = cli.main(
            [
                "tailor",
                str(EXAMPLES / "train_step.json"),
                "--arch",
                "gfx950",
                "--num-cus",
                "256",
                "--out",
                str(out_file),
            ]
        )
        assert rc == cli.EXIT_OK
        loaded = load_input(out_file)
        assert isinstance(loaded, RequestDoc)

        # Tailor rejects Form B with exit 2.
        assert (
            cli.main(["tailor", str(out_file), "--arch", "gfx950"]) == cli.EXIT_INVALID
        )
        assert "Form B" in capsys.readouterr().err

        # Mixed spec list: defaults apply to Form A only, Form B ignores defaults.
        mixed = tmp_path / "mixed.json"
        mixed.write_text(
            json.dumps(
                {
                    "schema": "rocke_attention_specs/v1",
                    "defaults": {
                        "schema_version": 1,
                        "dtype": "bf16",
                        "batch": 2,
                        "heads": {"q": 8, "kv": 4},
                        "seq_len": {"q": 64},
                        "head_dim": 128,
                    },
                    "specs": [
                        {"id": "form_a", "fwd": {}},
                        {**json.loads(out_file.read_text()), "id": "form_b"},
                    ],
                }
            )
        )
        entries = load_inputs(mixed)
        assert len(entries) == 2
        assert not isinstance(entries[0][1], RequestDoc)
        assert isinstance(entries[1][1], RequestDoc)

        assert cli.main(["validate", str(mixed)]) == cli.EXIT_OK
        capsys.readouterr()
        assert (
            cli.main(["explain", str(mixed), "--arch", "gfx950", "--num-cus", "256"])
            == cli.EXIT_OK
        )
        capsys.readouterr()

    def test_bench_mixed_list_form_b_rows_and_sweep_pins(
        self, tmp_path, monkeypatch, capsys
    ):
        import dispatch.attention_spec.run as R

        form_b_dict = json.loads(
            (EXAMPLES / "request_decode_paged.json").read_text(encoding="utf-8")
        )
        mixed = tmp_path / "mixed.json"
        mixed.write_text(
            json.dumps(
                {
                    "schema": "rocke_attention_specs/v1",
                    "specs": [
                        {
                            "schema_version": 1,
                            "id": "form_a",
                            "dtype": "bf16",
                            "batch": 1,
                            "heads": {"q": 8, "kv": 4},
                            "seq_len": {"q": 1, "kv": 512},
                            "head_dim": 128,
                            "mask": "causal",
                            "kv_cache": {"paged": True},
                            "fwd": {},
                        },
                        {**form_b_dict, "id": "form_b"},
                    ],
                }
            )
        )
        assert (
            B.main([str(mixed), "--arch", "gfx950", "--num-cus", "256", "--list-only"])
            == 0
        )
        assert "2 runs, 2 served" in capsys.readouterr().out

        def fake_run(spec, **kw):
            (d,) = kw["directions"]
            return {
                d: DirectionRun(
                    direction=d,
                    candidate="cand",
                    algorithm="alg",
                    path="3d",
                    kernels=("k1",),
                    us=10.0,
                    max_abs={"out": 0.001},
                    tolerance={"out": 0.03},
                    passed=True,
                    samples_us=(20.0, 10.0, 10.0),
                )
            }

        monkeypatch.setattr(R, "run", fake_run)
        out = tmp_path / "rows.jsonl"
        rc = B.main(
            [
                str(mixed),
                "--arch",
                "gfx950",
                "--num-cus",
                "256",
                "--no-isolate",
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert len(rows) == 2
        row_a, row_b = rows
        assert "spec_identity" in row_a and "request_identity" not in row_a
        assert row_b["form"] == "request"
        assert "request_identity" in row_b and "spec_identity" not in row_b
        assert row_b["tflops"] and row_b["tflops"] > 0

        # Sweep mode pins algorithm / spec_id / tuning_id on Form B requests.
        doc_b = load_request(EXAMPLES / "request_decode_paged.json")
        pinned = B.sweep_pins(
            B.Job("b", doc_b, "fwd"),
            arch="gfx950",
            num_cus=256,
            candidate_prefix="attention_gfx950_u2d",
        )
        tuned = [j for j in pinned if "tuning_id" in (j.pins or {})]
        assert tuned
        pinned_doc = tuned[0].run_spec()
        assert isinstance(pinned_doc, RequestDoc)
        assert pinned_doc.fwd.request.tuning_id == tuned[0].pins["tuning_id"]
        selected = explain(pinned_doc)["fwd"]["selected"]
        assert selected["kernel_id"]["tuning_id"] == tuned[0].pins["tuning_id"]


class TestHardeningGuards:
    """Trust-boundary guards: duplicate keys, strict types, arch validation, list envelopes."""

    def test_duplicate_json_key_is_rejected(self):
        raw = (EXAMPLES / "request_decode_paged.json").read_text(encoding="utf-8")
        dup = raw.replace(
            '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,', 1
        )
        with pytest.raises(SpecError, match="duplicate key"):
            load_request(dup)

    @pytest.mark.parametrize("bad_version", [True, 1.0, 2, "1"])
    def test_schema_version_must_be_strict_int_1(self, bad_version):
        doc = _fwd_doc()
        doc["schema_version"] = bad_version
        with pytest.raises(SpecError) as exc:
            load_request(doc)
        assert exc.value.path == "schema_version"

    @pytest.mark.parametrize("bad_scale", [True, 0, -0.5, float("nan"), float("inf")])
    def test_forward_scale_rejects_bool_nonpos_and_nonfinite(self, bad_scale):
        doc = _fwd_doc()
        doc["request"]["fwd"]["scale"] = bad_scale
        with pytest.raises(SpecError) as exc:
            load_request(doc)
        assert exc.value.path == "request.fwd.scale"

    def test_inputs_bias_key_lengths_rejected_on_form_b(self):
        doc = _fwd_doc()
        doc["inputs"] = {"seed": 3, "bias_key_lengths": [8, 8]}
        with pytest.raises(SpecError) as exc:
            load_request(doc)
        assert exc.value.path == "inputs.bias_key_lengths"

    @pytest.mark.parametrize("bad_id", ["", 5])
    def test_empty_or_non_string_id_rejected(self, bad_id):
        doc = _fwd_doc()
        doc["id"] = bad_id
        with pytest.raises(SpecError) as exc:
            load_request(doc)
        assert exc.value.path == "id"

    @pytest.mark.parametrize("bad_top", [[], "not-an-object", 42])
    def test_non_object_top_level_rejected(self, bad_top, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text(json.dumps(bad_top), encoding="utf-8")
        for loader in (load_request, load_input, load_inputs):
            with pytest.raises(SpecError):
                loader(p)

    @pytest.mark.parametrize("key", ["meta", "defaults"])
    @pytest.mark.parametrize("bad_val", [[], False, 0, ""])
    def test_load_inputs_rejects_non_object_meta_or_defaults(self, key, bad_val):
        payload = {
            "schema": "rocke_attention_specs/v1",
            key: bad_val,
            "specs": [_fwd_doc()],
        }
        with pytest.raises(SpecError) as exc:
            load_inputs(payload)
        assert exc.value.path == key

    def test_load_inputs_rejects_duplicate_id_across_mixed_forms(self):
        form_a = {
            "schema_version": 1,
            "id": "dup",
            "dtype": "bf16",
            "batch": 1,
            "heads": {"q": 8, "kv": 4},
            "seq_len": {"q": 16},
            "head_dim": 128,
            "fwd": {},
        }
        form_b = {**_fwd_doc(), "id": "dup"}
        with pytest.raises(SpecError) as exc:
            load_inputs(
                {"schema": "rocke_attention_specs/v1", "specs": [form_a, form_b]}
            )
        assert exc.value.path == "specs[1].id"

    @pytest.mark.parametrize("bad_arch", ["gfx950:junk", "gfx950 x", "not-an-arch"])
    def test_malformed_target_id_rejected_on_form_b(self, bad_arch):
        fwd = _fwd_doc(arch=bad_arch)
        with pytest.raises(SpecError) as exc:
            load_request(fwd)
        assert exc.value.path == "request.fwd.fields.arch"

        bwd = _bwd_doc()
        bwd["request"]["bwd"]["arch"] = bad_arch
        with pytest.raises(SpecError) as exc:
            load_request(bwd)
        assert exc.value.path == "request.bwd.arch"

        doc = load_request(_fwd_doc(arch=""))
        with pytest.raises(SpecError) as exc:
            resolve_request_target(doc, arch=bad_arch)
        assert exc.value.path == "target.arch"


class TestPagedBackwardGeometry:
    """The paged backward's table geometry is checked whether or not the
    document names an arch (it does not depend on one)."""

    @staticmethod
    def _doc(arch, **fields):
        bwd = {
            "type": "AttnBwdUnifiedRequest",
            "fields": {
                "num_seqs": 2, "h_q": 8, "h_kv": 4, "d_qk": 128, "d_v": 128,
                "total_q": 128, "max_seqlen_q": 64, "max_seqlen_kv": 128,
                "page": 64, "num_blocks": 4, "max_blocks_per_seq": 2, **fields,
            },
            "runtime": {"seq_lens_q": [64, 64], "seq_lens_kv": [128, 128]},
        }  # fmt: skip
        if arch is not None:
            bwd["arch"] = arch
        return {"schema_version": 1, "request": {"bwd": bwd}}

    @pytest.mark.parametrize("arch", [None, "gfx950"])
    def test_a_valid_table_loads(self, arch):
        assert load_request(self._doc(arch)).directions == ("bwd",)

    @pytest.mark.parametrize("arch", [None, "gfx950"])
    @pytest.mark.parametrize(
        "fields, path",
        [
            ({"page": 40}, "request.bwd.fields.page"),
            ({"max_blocks_per_seq": 1}, "request.bwd.fields.max_blocks_per_seq"),
            ({"bt_stride": 1}, "request.bwd.fields.bt_stride"),
        ],
        ids=["page", "short_table", "overlapping_rows"],
    )
    def test_a_bad_table_is_refused_at_load(self, arch, fields, path):
        if "page" in fields:  # keep the table long enough for 128 keys
            fields = dict(fields, max_blocks_per_seq=4, num_blocks=8)
        with pytest.raises(SpecError) as exc:
            load_request(self._doc(arch, **fields))
        assert exc.value.path == path

    @pytest.mark.parametrize("field", ["cu_seqlens_dtype", "seq_lens_dtype"])
    def test_wide_length_tensors_are_refused_without_an_arch(self, field):
        with pytest.raises(SpecError, match="(SEQ_LEN|RAGGED)_FORMAT"):
            load_request(self._doc(None, **{field: "int64"}))

    @pytest.mark.parametrize("bt_stride", [0, -1])
    def test_a_non_positive_row_stride_is_refused(self, bt_stride):
        doc = self._doc(None, num_seqs=1, total_q=64, num_blocks=2, bt_stride=bt_stride)
        doc["request"]["bwd"]["runtime"] = {"seq_lens_q": [64], "seq_lens_kv": [128]}
        with pytest.raises(SpecError) as exc:
            load_request(doc)
        assert exc.value.path == "request.bwd.fields.bt_stride"

    def test_one_sequence_may_have_a_short_row_stride(self):
        doc = self._doc(None, num_seqs=1, total_q=64, num_blocks=2, bt_stride=1)
        doc["request"]["bwd"]["runtime"] = {"seq_lens_q": [64], "seq_lens_kv": [128]}
        assert load_request(doc).bwd.request.problem.bt_stride == 1

    def test_filling_the_arch_validates_again(self, monkeypatch):
        """``resolve_request_target`` re-runs the structural checks on the arch
        it fills, as the forward does."""
        import dispatch.attention_spec.request_input as RI

        doc = load_request(self._doc(None))
        seen = []
        real = RI._validate_bwd_structural

        def spy(problem, arch, algorithm):
            seen.append(arch)
            return real(problem, arch, algorithm)

        monkeypatch.setattr(RI, "_validate_bwd_structural", spy)
        filled = resolve_request_target(doc, arch="gfx942")
        assert filled.bwd.request.arch == "gfx942" and seen == ["gfx942"]


class TestRequestSchemaMatchesDataclasses:
    """schema_request_v1.json stays in step with the internal request dataclasses."""

    @pytest.mark.parametrize(
        "cls, def_name, required_const",
        [
            (AttentionRequest, "fwd_entry", "_FWD_REQUIRED"),
            (AttnBwdRequest, "bwd_general_entry", "_BWD_GENERAL_REQUIRED"),
            (AttnBwdUnifiedRequest, "bwd_unified_entry", "_BWD_UNIFIED_REQUIRED"),
        ],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_request_schema_fields_and_required_match_dataclasses(
        self, cls, def_name, required_const
    ):
        import dispatch.attention_spec.request_input as RI

        fields_schema = _REQUEST_SCHEMA["$defs"][def_name]["properties"]["fields"]
        assert set(fields_schema["properties"]) == {
            f.name for f in dataclasses.fields(cls)
        }
        assert set(fields_schema["required"]) == set(getattr(RI, required_const))

    @pytest.mark.parametrize(
        "def_name, required_const",
        [
            ("fwd_entry", "_FWD_REQUIRED"),
            ("bwd_general_entry", "_BWD_GENERAL_REQUIRED"),
            ("bwd_unified_entry", "_BWD_UNIFIED_REQUIRED"),
        ],
    )
    def test_request_schema_minimums_match_the_validator(
        self, def_name, required_const
    ):
        """The loader refuses a required size field <= 0 (and a set
        ``bt_stride`` <= 0), so the schema says ``minimum: 1`` for each."""
        import dispatch.attention_spec.request_input as RI

        props = _REQUEST_SCHEMA["$defs"][def_name]["properties"]["fields"]["properties"]
        names = list(getattr(RI, required_const))
        if def_name == "bwd_unified_entry":
            names.append("bt_stride")
        assert {n: props[n].get("minimum") for n in names} == dict.fromkeys(names, 1)

    def test_request_schema_enums_and_constants_match_code(self):
        import dispatch.attention_spec.request_input as RI

        assert _REQUEST_SCHEMA["properties"]["schema_version"]["const"] == 1
        mask_enum = _REQUEST_SCHEMA["$defs"]["fwd_entry"]["properties"]["fields"][
            "properties"
        ]["mask_type"]["enum"]
        assert mask_enum == list(AttentionMaskType.__members__)
        runtime_enum = _REQUEST_SCHEMA["$defs"]["runtime"]["properties"]["layout"][
            "enum"
        ]
        assert runtime_enum == list(RI._RUNTIME_LAYOUTS)

    @pytest.mark.parametrize("path", FORM_B_EXAMPLES, ids=lambda p: p.name)
    def test_form_b_examples_match_request_schema(self, path):
        jsonschema = pytest.importorskip("jsonschema")
        obj = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.validate(obj, _REQUEST_SCHEMA)
