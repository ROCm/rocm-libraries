# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``explain_bwd`` / ``supports_bwd`` (CPU only: dispatch plans, it does not launch)."""

from __future__ import annotations

import json

import pytest
from unittest import mock

from dispatch.attention_spec import load_spec
from dispatch.attention_spec import target as target_mod
from dispatch.attention_spec.explain import explain, explain_bwd, supports_bwd
from dispatch.attention_spec.tailor import tailor


def _spec(**fields):
    base = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": 2,
        "heads": {"q": 8, "kv": 2},
        "seq_len": {"q": 256},
        "head_dim": 128,
        "mask": "causal",
        "bwd": {},
        "target": {"arch": "gfx950", "num_cus": 256},
    }
    base.update(fields)
    return load_spec({k: v for k, v in base.items() if v is not None})


class TestSupported:
    def test_shape(self):
        info = explain_bwd(_spec())
        assert set(info) == {
            "direction",
            "target",
            "request",
            "candidates",
            "supported",
            "reason",
            "selected",
        }
        assert (info["direction"], info["supported"], info["reason"]) == (
            "bwd",
            True,
            "ok",
        )
        assert info["target"] == {"arch": "gfx950", "num_cus": 256}
        assert set(info["selected"]) == {
            "candidate",
            "algorithm",
            "route",
            "route_tag",
            "perf_status",
            "kernel_id",
            "explanation",
        }
        assert (
            info["selected"]["candidate"]
            == f"attention_bwd_{info['selected']['algorithm']}_gfx950"
        )
        assert info["selected"]["kernel_id"]["arch"] == "gfx950"

    def test_is_json(self):
        info = explain_bwd(_spec())
        assert json.loads(json.dumps(info)) == info

    def test_every_declared_candidate_is_listed(self):
        names = {c["name"] for c in explain_bwd(_spec())["candidates"]}
        assert names == {
            f"attention_bwd_{a}_gfx950" for a in ("general", "dense", "unified")
        }

    def test_paged_selects_unified(self):
        info = explain_bwd(_spec(kv_cache={"paged": True, "page_size": 16}))
        assert info["selected"]["algorithm"] == "unified"
        assert info["request"]["entry"] == "unified"

    def test_supports(self):
        assert supports_bwd(_spec()) == (True, "ok")

    def test_backward_selection_does_not_apply_forward_pins(self):
        spec = _spec(fwd={}, expert={"algorithm": "general"})
        with (
            mock.patch(
                "dispatch.attention_spec.explain.tailor_fwd",
                side_effect=AssertionError("forward must not be explained"),
            ),
            mock.patch(
                "dispatch.attention_spec.tailor.tailor_fwd",
                side_effect=AssertionError("forward must not be tailored"),
            ),
        ):
            info = explain(spec, directions=("bwd",))
            tailored = tailor(spec, directions=("bwd",))
        assert tuple(info) == ("bwd",)
        assert info["bwd"]["supported"], info["bwd"]["reason"]
        assert info["bwd"]["selected"]["algorithm"] == "general"
        assert tuple(tailored) == ("bwd",)
        assert tailored["bwd"].spec is spec
        assert tailored["bwd"].request.algorithm == "general"
        assert info["bwd"] == explain_bwd(spec)


class TestDeclined:
    @pytest.mark.parametrize(
        "fields, code",
        [
            ({"softcap": 30.0}, "UNSUPPORTED_FEATURE"),
            ({"bwd": {"deterministic": True}}, "DETERMINISTIC"),
            ({"head_dim": {"qk": 128, "v": 64}}, "DQK_NE_DV"),
        ],
    )
    def test_kernel_declines_lead_with_the_reason_code(self, fields, code):
        info = explain_bwd(_spec(**fields))
        assert info["supported"] is False
        assert info["reason"].startswith(f"{code}: ")
        assert "selected" not in info
        assert not any(c["admits"] for c in info["candidates"])
        assert supports_bwd(_spec(**fields)) == (False, info["reason"])

    def test_arch_without_backward(self):
        info = explain_bwd(_spec(target={"arch": "gfx1100"}))
        assert info["supported"] is False
        assert info["candidates"] == []
        assert info["reason"].startswith("target.arch: gfx1100 has no backward kernel")
        assert "gfx950" in info["reason"]

    def test_unsupported_source_fields_decline(self):
        info = explain_bwd(_spec(), unsupported=["padding_mask: run-time lengths"])
        assert info["supported"] is False
        assert info["unsupported"] == ["padding_mask: run-time lengths"]
        assert (
            info["reason"]
            == "not representable as a spec: padding_mask: run-time lengths"
        )
        assert info["candidates"]  # still reported

    def test_spec_the_request_cannot_carry(self):
        with mock.patch.object(target_mod, "detected_arch", return_value=None):
            got = supports_bwd(_spec(target=None))
        assert got == (
            False,
            "target.arch: required to tailor without a device (give target.arch or pass arch=)",
        )

    def test_arch_argument(self):
        info = explain_bwd(_spec(target=None), arch="gfx942", num_cus=304)
        assert info["target"] == {"arch": "gfx942", "num_cus": 304}
