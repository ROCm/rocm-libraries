# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``explain_fwd`` / ``supports_fwd`` and the combined ``explain`` / ``supports``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dispatch.attention_spec import load_spec
from dispatch.attention_spec.explain import explain, explain_fwd, supports, supports_fwd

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
            "dropout: no forward kernel implements dropout",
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


class TestCombined:
    def test_one_entry_per_direction(self):
        info = explain(_spec(bwd={}))
        assert set(info) == {"fwd", "bwd"}
        assert info["fwd"]["request"]["emit_lse"] is True
        assert supports(_spec(bwd={})) == (True, "ok")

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
            if not p.stem.startswith("spec_list")
        ),
    )
    def test_examples_explain(self, name, arch):
        """Every example explains on every target; all but softcap_sinks (no
        band-arch softcap) run there."""
        info = explain(load_spec(EXAMPLES / f"{name}.json"), arch=arch, num_cus=256)
        assert json.loads(json.dumps(info)) == info
        ok = all(i["supported"] for i in info.values())
        assert ok == (name != "softcap_sinks" or arch == "gfx1151"), info
