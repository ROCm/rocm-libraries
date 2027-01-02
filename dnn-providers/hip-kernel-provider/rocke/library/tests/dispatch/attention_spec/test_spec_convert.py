# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The benchmark shape-file converters (``benchmarks/common/attention_spec_convert``).

Each source: a sample in, the spec out, ``explain`` answers it; a field with no
spec equivalent fails loudly. The committed ``benchmarks/specs/`` lists are the
converters' current output and every one validates. Set ``ROCKE_SHAPE_LINES``
to an ``attention <json>`` shape-list file to round-trip a full corpus.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from benchmarks.common import attention_spec_convert as C
from benchmarks.common.attention_spec_convert import ConversionError
from dispatch.attention_spec.explain import explain
from dispatch.attention_spec.spec import load_spec, load_spec_list
from rocke.assets import shape_utils_dir


def _spec(body):
    return load_spec(body)


def _served(spec, arch, direction):
    return explain(spec, arch=arch, num_cus=256)[direction]["supported"]


# ------------------------------------------------------------------ census


_CELL = {
    "id": "c", "model": "m", "d": 128, "hq": 32, "hkv": 8, "b": 2, "sq": 512,
    "skv": 512, "mask": "causal_tl", "window": None, "dtype": "bf16",
    "layout": "bshd", "seqlens": None, "weight": 1.0, "tag": "primary", "core": True,
}  # fmt: skip


class TestCensus:
    def test_every_committed_cell_converts_and_is_served(self):
        specs = C.census_specs().specs
        assert len(specs) == len(
            json.loads(C.SPECS_DIR.joinpath("bwd_census.json").read_text())["specs"]
        )
        assert all(s.directions == ("bwd",) for s in specs)
        assert _served(specs[0], "gfx950", "bwd")

    @pytest.mark.parametrize(
        "mask, window, want",
        [
            ("none", None, "none"),
            ("causal_tl", None, {"type": "causal", "align": "top_left"}),
            ("causal_br", None, "causal"),
            ("swa", 4096, {"type": "sliding_window", "left": 4096, "right": 0,
                           "align": "bottom_right"}),
        ],
    )  # fmt: skip
    def test_masks(self, mask, window, want):
        body = C.census_to_spec({**_CELL, "mask": mask, "window": window})
        assert _spec(body).mask.to_json() == want

    def test_thd_is_varlen(self):
        body = C.census_to_spec(
            {**_CELL, "layout": "thd", "b": 3, "seqlens": [5, 9, 2]}
        )
        spec = _spec(body)
        assert spec.varlen.seq_lens_q == (5, 9, 2) and spec.batch is None

    def test_bhsd_layout_is_kept(self):
        assert _spec(C.census_to_spec({**_CELL, "layout": "bhsd"})).layout == "bhsd"

    @pytest.mark.parametrize(
        "extra, field",
        [
            ({"hv": 4}, "hv"),
            ({"padded_q": [1, 2]}, "padded_q"),
            ({"stage_vec": 4}, "stage_vec"),
            ({"new_key": 1}, "new_key"),
            ({"window": 64}, "window"),
            ({"mask": "swa", "window": None}, "window"),
            ({"mask": "swa", "window": -4}, "window"),
            ({"seqlens_kv": [1, 2]}, "seqlens_kv"),
            ({"layout": "thd", "seqlens": None}, "seqlens"),
        ],
    )
    def test_unrepresentable_fields_fail_loudly(self, extra, field):
        with pytest.raises(ConversionError, match=field):
            C.census_to_spec({**_CELL, **extra})

    def test_swa_missing_window_key_raises_conversion_error(self):
        cell = {k: v for k, v in _CELL.items() if k != "window"}
        cell["mask"] = "swa"
        with pytest.raises(ConversionError, match="window"):
            C.census_to_spec(cell)


# --------------------------------------------------------------- UA NDJSON

_UA = {
    "call_idx": 3, "kind": "2d", "ALL_DECODE": False, "q_shape": [1100, 32, 128],
    "k_shape": [100, 16, 8, 128], "v_shape": [100, 16, 8, 128],
    "block_table_shape": [3, 40], "num_seqs": 3, "num_query_heads": 32,
    "num_kv_heads": 8, "num_queries_per_kv": 4, "head_size": 128,
    "block_size": 16, "max_seqlen_q": 512, "max_seqlen_k": 600,
    "softmax_scale": 1 / math.sqrt(128), "softcap": 0.0, "window_size": [-1, -1],
    "has_sinks": False, "has_alibi": False, "has_output_scale": False,
    "q_dtype": "torch.bfloat16", "k_dtype": "torch.bfloat16",
    "v_dtype": "torch.bfloat16", "out_dtype": "torch.bfloat16",
}  # fmt: skip


class TestUA:
    def test_record(self):
        spec = _spec(C.ua_to_spec("f:1", _UA))
        assert spec.varlen.seq_lens_q == (512, 222, 366)  # first pinned at max_seqlen_q
        assert spec.varlen.seq_lens_kv == (600, 600, 600)
        assert spec.kv_cache.page_size == 16 and spec.scale is None
        assert spec.mask.to_json() == "causal"
        assert _served(spec, "gfx950", "fwd")

    def test_uniform_lengths_are_batch_and_seq_len(self):
        rec = {**_UA, "q_shape": [3, 32, 128], "max_seqlen_q": 1}
        spec = _spec(C.ua_to_spec("f:1", rec))
        assert spec.batch == 3 and spec.seq_len.q == 1 and spec.seq_len.kv == 600

    def test_window_counts_the_diagonal(self):
        rec = {**_UA, "window_size": [127, 0]}
        assert _spec(C.ua_to_spec("f:1", rec)).mask.left == 128

    def test_scale_softcap_sinks(self):
        rec = {**_UA, "softmax_scale": 0.5, "softcap": 30.0, "has_sinks": True}
        spec = _spec(C.ua_to_spec("f:1", rec))
        assert (spec.scale, spec.softcap, spec.sinks) == (0.5, 30.0, True)

    def test_fp8_format_must_match_the_arch(self):
        ocp = {
            **_UA,
            "k_dtype": "torch.float8_e4m3fn",
            "v_dtype": "torch.float8_e4m3fn",
        }
        assert _spec(C.ua_to_spec("f:1", ocp)).fp8.kv
        fnuz = {
            **ocp,
            "k_dtype": "torch.float8_e4m3fnuz",
            "v_dtype": "torch.float8_e4m3fnuz",
        }
        with pytest.raises(ConversionError, match="FNUZ"):
            C.ua_to_spec("f:1", fnuz)
        with pytest.raises(ConversionError, match="gfx950"):
            C.ua_to_spec("f:1", fnuz, arch="gfx950")
        assert _spec(C.ua_to_spec("f:1", fnuz, arch="gfx942")).fp8.kv
        with pytest.raises(ConversionError, match="gfx942"):
            C.ua_to_spec("f:1", ocp, arch="gfx942")

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"has_output_scale": True}, "output scale"),
            ({"has_output_scale": "false"}, "bool"),
            ({"has_sinks": "false"}, "bool"),
            ({"has_alibi": 1}, "bool"),
            ({"softcap": -1.0}, "softcap"),
            ({"surprise": 1}, "surprise"),
            ({"q_shape": [2, 32, 128]}, "empty query"),
            ({"num_seqs": 0}, "num_seqs"),
            ({"window_size": [3, 5]}, "window"),
            ({"q_dtype": "torch.float32"}, "dtype"),
            ({"out_dtype": "torch.float16"}, "dtype"),
            ({"v_dtype": "torch.float16"}, "differ"),
            ({"k_dtype": "torch.float16", "v_dtype": "torch.float16"}, "k / v dtype"),
        ],
    )
    def test_unrepresentable(self, extra, match):
        with pytest.raises(ConversionError, match=match):
            C.ua_to_spec("f:1", {**_UA, **extra})

    def test_unknown_arch_fp8_raises_conversion_error(self):
        ocp = {
            **_UA,
            "k_dtype": "torch.float8_e4m3fn",
            "v_dtype": "torch.float8_e4m3fn",
        }
        with pytest.raises(ConversionError, match="unknown arch"):
            C.ua_to_spec("f:1", ocp, arch="gfx000")

    def test_empty_file_raises_conversion_error(self, tmp_path):
        empty = tmp_path / "empty.json"
        empty.write_text("\n")
        with pytest.raises(ConversionError, match="no item converted"):
            C.ua_specs([empty])

    def test_file(self, tmp_path):
        path = tmp_path / "ua.json"
        path.write_text(
            json.dumps(_UA) + "\n\n" + json.dumps({**_UA, "call_idx": 4}) + "\n"
        )
        specs = C.ua_specs([path]).specs
        assert [s.labels["source"] for s in specs] == ["ua.json:1", "ua.json:3"]
        assert len({s.id for s in specs}) == 2  # duplicate ids get a suffix


# ------------------------------------------------------------ decode shapes

_SHAPE = {"batch": 4, "seqlen_q": 1, "seqlen_k": 2048, "dtype": "bf16", "label": "a"}
_MODEL = {"model": "M", "num_query_heads": 32, "num_kv_heads": 8, "head_size": 128,
          "block_size": 16}  # fmt: skip


class TestDecode:
    @pytest.mark.parametrize(
        "document",
        [
            {"models": [{**_MODEL, "shapes": [_SHAPE]}]},
            {"meta": _MODEL, "shapes": [_SHAPE]},
            [{**_MODEL, **_SHAPE}],
        ],
    )
    def test_three_forms_give_one_spec(self, tmp_path, document):
        path = tmp_path / "shapes.json"
        path.write_text(json.dumps(document))
        (spec,) = C.decode_specs([path]).specs
        assert spec.batch == 4 and spec.seq_len.kv == 2048
        assert spec.kv_cache.page_size == 16 and spec.mask.to_json() == "causal"
        assert spec.id == "a" and spec.labels["model"] == "M"
        assert _served(spec, "gfx950", "fwd")

    def test_window_sinks_fp8(self):
        shape = {**_MODEL, **_SHAPE, "sliding_window": 128, "use_sinks": True,
                 "use_fp8": True}  # fmt: skip
        spec = _spec(C.decode_to_spec("x", shape))
        assert spec.mask.left == 128 and spec.sinks and spec.fp8.kv
        with pytest.raises(ConversionError, match="FNUZ"):
            C.decode_to_spec("x", {**shape, "fp8_fnuz": True}, arch="gfx950")

    @pytest.mark.parametrize("missing", ["head_size", "dtype", "seqlen_q"])
    def test_missing_field(self, missing):
        shape = {k: v for k, v in {**_MODEL, **_SHAPE}.items() if k != missing}
        with pytest.raises(ConversionError, match=missing):
            C.decode_to_spec("x", shape)

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"sliding_window": -4}, "sliding_window"),
            ({"use_sinks": "false"}, "bool"),
            ({"use_fp8": 1}, "bool"),
            ({"fp8_fnuz": True}, "fp8_fnuz without use_fp8"),
        ],
    )
    def test_malformed_fields_rejected(self, extra, match):
        with pytest.raises(ConversionError, match=match):
            C.decode_to_spec("x", {**_MODEL, **_SHAPE, **extra})


# ---------------------------------------------------------------- gfx1151


class TestGfx1151:
    _EXPECTED_SKIPPED = {
        "qqbias_f16_d128_prefill_ragged",
        "qqbias_f16_d128_dense",
        "paged_decode_fully_masked_row",
        "ragged_fully_masked_zero_kv",
        "combo_window_qqbias_ragged_f16_d64",
    }

    def test_suite(self):
        from benchmarks.gfx1151.attention.cases import CASES

        lenient = C.gfx1151_specs(strict=False)
        skipped = {u["item"] for u in lenient.meta["unconverted"]}
        assert skipped == self._EXPECTED_SKIPPED
        assert len(lenient.specs) + len(skipped) == len(CASES)
        with pytest.raises(ConversionError, match="qq_bias"):
            C.gfx1151_specs()
        assert all(_served(s, "gfx1151", "fwd") for s in lenient.specs)

    def test_mapping(self):
        from benchmarks.gfx1151.attention.cases import SdpaCase

        case = SdpaCase(
            name="n", group="g", dtype="fp16", batch=2, seqlen_q=4, seqlen_k=8,
            heads_q=4, heads_kv=2, head_dim=64, layout="paged",
            mask="causal_topleft", block_size=16, window=3, softcap=5.0,
            q_lengths=(4, 2), k_lengths=(8, 6), seed=7,
        )  # fmt: skip
        spec = _spec(C.gfx1151_to_spec(case))
        assert spec.mask.to_json() == {
            "type": "sliding_window", "left": 3, "right": 0, "align": "top_left"
        }  # fmt: skip
        assert spec.varlen.seq_lens_kv == (8, 6) and spec.kv_cache.page_size == 16
        assert spec.softcap == 5.0 and spec.inputs.seed == 7


# ------------------------------------------------------------ dense prefill


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_prefill_pins_the_dense_kernels(arch):
    specs = C.dense_prefill_specs(
        arch, mode=C.DENSE_MODES[arch], pins=C.DENSE_PINS[arch]
    ).specs
    assert specs and all(s.expert is not None for s in specs)
    for s in specs:
        info = explain(s, arch=arch, num_cus=256)["fwd"]
        assert info["supported"], (arch, s.id, info.get("reason"))
        assert info["selected"]["spec_id"] == s.expert.spec_id, (arch, s.id)


def test_dense_prefill_takes_a_comma_list_of_modes():
    def modes(mode):
        return [
            s.labels["mode"] for s in C.dense_prefill_specs("gfx942", mode=mode).specs
        ]

    both = modes("swa,persistent")
    assert set(both) == {"swa", "persistent"}
    assert both == modes("swa") + modes("persistent")
    # gfx942's "all" leaves out swa and persistent; the committed list adds them.
    assert not {"swa", "persistent"} & set(modes("all"))
    assert {"swa", "persistent"} <= set(modes(C.DENSE_MODES["gfx942"]))


def test_gfx942_dense_persistent_mode_pins_the_persistent_grid():
    from dispatch.attention_spec.run import _fwd_selection, logical_shapes
    from dispatch.attention_spec.tailor import tailor

    specs = C.dense_prefill_specs(
        "gfx942", mode="persistent", pins=C.DENSE_PINS["gfx942"]
    ).specs
    assert specs
    for s in specs:
        assert dict(s.expert.knobs) == {"persistent": True}
        tailored = tailor(s, arch="gfx942", num_cus=304)["fwd"]
        result, _abi = _fwd_selection(tailored, logical_shapes(s))
        assert dict(result.spec.knobs)["persistent"] is True, s.id


def test_dense_prefill_invalid_mode_raises_conversion_error():
    with pytest.raises(ConversionError, match="mode"):
        C.dense_prefill_specs("gfx950", mode="bogus")
    assert C.main(["dense-prefill", "--arch", "gfx950", "--mode", "bogus"]) == 2


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_prefill_uses_the_script_default_shape(arch):
    """The converted list times the shapes the dense script times by default
    (a different head count would make the parity comparison meaningless)."""
    specs = C.dense_prefill_specs(arch).specs
    # gqa_causal runs at the defaults; mha / gqa_nonpow2 name their own heads
    gqa = [s for s in specs if s.labels.get("variant") == "gqa_causal"]
    assert gqa
    for s in gqa:
        assert (s.heads.q, s.heads.kv, s.head_dim.qk, s.dtype) == (128, 8, 128, "bf16")


def test_dense_shape_records_refuse_fp8():
    with pytest.raises(ConversionError, match="bf16 or fp16"):
        C.dense_shape_records("gfx950", dtype="fp8")


def test_emit_shapes_cli(tmp_path):
    out = tmp_path / "s.jsonl"
    assert C.main(["emit-shapes", "--arch", "gfx942", "-o", str(out)]) == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert lines == C.dense_shape_records("gfx942")
    assert {r["variant"].split("/")[0] for r in lines} == {
        "causal", "mha", "gqa", "full", "swa", "persistent"
    }  # fmt: skip


# -------------------------------------------------------------- shape lines

_SHAPE_LINE = {
    "B": 2, "D": 128, "Hkv": 8, "Hq": 32, "Skv": 4096, "Sq": 4096, "block": 64,
    "dtype": "bf16", "idx": 7, "mask": "causal", "model": "Llama-3-8B",
    "priority": "P0", "suite": "regular", "variant": "v",
}  # fmt: skip

_SHAPE_LINE_CASES = [
    {},
    {"mask": "full", "Sq": 1, "block": 16},
    {"mask": "swin", "window": 4096, "Sq": 8192, "Skv": 8192},
    {"B": 1, "varlen": True, "doc_mask": True, "document_lengths": [512, 512, 3072]},
    {"B": 1, "varlen": True, "doc_mask": True},  # default 1:1:2:4:8 split
    {"kv_dtype": "fp8", "sinks": True},
    {"direction": "bwd"},
    {"lse": True},
    {"has_alibi": True},
    {"bias": "padding", "bias_lengths": [4000, 3000]},
    {"bias": "shared", "bias_lengths": [4000]},
    {"tensor_layout": "bhsd"},
    {"dropout_p": 0.1},
    {"softcap": 30.0},
]


class TestShapeLines:
    @pytest.mark.parametrize("extra", _SHAPE_LINE_CASES)
    def test_round_trip(self, extra):
        case = {**_SHAPE_LINE, **extra}
        spec = _spec(C.shape_line_to_spec(case))
        assert spec.kv_cache.page_size == case["block"]
        back = C.spec_to_shape_line(spec)
        if case.get("varlen") and "document_lengths" not in case:
            back.pop("document_lengths")  # derived split
        for key, value in case.items():
            if key in ("idx",):
                continue
            assert back.get(key) == value, key

    def test_default_split(self):
        case = {
            **_SHAPE_LINE,
            "B": 1,
            "Sq": 8192,
            "Skv": 8192,
            "varlen": True,
            "doc_mask": True,
        }
        spec = _spec(C.shape_line_to_spec(case))
        assert spec.varlen.seq_lens_q == (512, 512, 1024, 2048, 4096)

    def test_block_default_is_64(self):
        case = {k: v for k, v in _SHAPE_LINE.items() if k != "block"}
        assert _spec(C.shape_line_to_spec(case)).kv_cache.page_size == 64

    def test_labels(self):
        spec = _spec(C.shape_line_to_spec({**_SHAPE_LINE, "requires_arch": "gfx950"}))
        assert spec.id == "shape_7"
        assert (
            spec.labels["priority"] == "P0" and spec.labels["requires_arch"] == "gfx950"
        )

    @pytest.mark.parametrize(
        "extra, match",
        [
            ({"has_output_scale": True}, "output scale"),
            ({"surprise": 1}, "surprise"),
            ({"mask": "swin"}, "window"),
            ({"mask": "causal", "window": -4}, "window"),
            ({"block": 0}, "block"),
            ({"block": -16}, "block"),
            ({"softcap": -1.0}, "softcap"),
            ({"dropout_p": -0.1}, "dropout_p"),
            ({"dropout_p": 1.0}, "dropout_p"),
            ({"sinks": "false"}, "bool"),
            ({"has_alibi": "false"}, "bool"),
            ({"lse": 1}, "bool"),
            ({"kv_dtype": "int8"}, "kv_dtype"),
            ({"direction": "bwd", "lse": True}, "lse"),
            ({"varlen": True}, "packed"),
            ({"bias_lengths": [1]}, "bias_lengths"),
        ],
    )
    def test_unrepresentable(self, extra, match):
        with pytest.raises(ConversionError, match=match):
            C.shape_line_to_spec({**_SHAPE_LINE, **extra})

    def test_invalid_spec_and_all_refused_wrapped(self, tmp_path):
        bad_spec = tmp_path / "bad_spec.txt"
        bad_spec.write_text(
            "attention " + json.dumps({**_SHAPE_LINE, "Hq": 7, "Hkv": 8}) + "\n"
        )
        with pytest.raises(ConversionError, match="not a valid spec"):
            C.shape_line_specs(bad_spec)
        with pytest.raises(ConversionError, match="no item converted; first:"):
            C.shape_line_specs(bad_spec, strict=False)

    def test_lines(self, tmp_path):
        path = tmp_path / "shapes.txt"
        path.write_text(
            "# comment\n\nattention " + json.dumps(_SHAPE_LINE) + "\n"
            "attention "
            + json.dumps({**_SHAPE_LINE, "idx": 8, "has_output_scale": True})
            + "\n"
        )
        lenient = C.shape_line_specs(path, strict=False)
        assert [s.id for s in lenient.specs] == ["shape_7"]
        assert lenient.meta["unconverted"][0]["item"] == "shapes.txt:4"
        path.write_text("gemm {}\n")
        with pytest.raises(ConversionError, match="not an attention line"):
            C.read_shape_lines(path)

    @pytest.mark.skipif(
        not os.environ.get("ROCKE_SHAPE_LINES"),
        reason="set ROCKE_SHAPE_LINES to an attention shape-list file",
    )
    def test_the_whole_corpus_round_trips(self):
        path = Path(os.environ["ROCKE_SHAPE_LINES"])
        converted = 0
        for item, case in C.read_shape_lines(path):
            try:
                spec = _spec(C.shape_line_to_spec(case, item=item))
            except ValueError:
                continue  # reported by shape_line_specs(strict=False)
            back = C.spec_to_shape_line(spec)
            for key, value in case.items():
                if key == "document_lengths" or not value:
                    continue
                assert back.get(key) == value, (item, key)
            converted += 1
        assert converted


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_prefill2d_variants_pin_registered_configurations(arch):
    import dataclasses

    from dispatch.attention_spec.spec import Expert

    pins = C.prefill2d_variant_pins(arch)
    assert pins["prod"] is None and {"combo", "fallback"} <= set(pins)
    assert not set(pins) & set(C.PREFILL2D_DROPPED_VARIANTS)
    specs = load_spec_list(C.SPECS_DIR / f"ua_prefill_{arch}.json").specs
    for variant, pin in pins.items():
        if pin is None:
            continue
        assert pin["spec_id"].startswith(f"{arch}_u2d_"), variant
        served = [
            s.id
            for s in specs
            if explain(dataclasses.replace(s, expert=Expert(**pin)), arch=arch,
                       num_cus=256)["fwd"]["supported"]
        ]  # fmt: skip
        assert served, (arch, variant)


_COMBO_BODY = {
    "schema_version": 1, "dtype": "bf16", "batch": 1, "heads": {"q": 64, "kv": 8},
    "seq_len": {"q": 512}, "head_dim": 64, "mask": "causal",
    "kv_cache": {"paged": True, "page_size": 16}, "sinks": True, "fwd": {},
}  # fmt: skip


class TestPrefill2dComboPins:
    """The combo variants pin the scripts' combo knobs, not just the geometry:
    the geometry alone runs the transposed QK without the scalar softmax
    state, which is a different kernel from the one the scripts measured."""

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    def test_combo_adds_the_script_knobs_over_the_default_tuning(self, arch):
        body = dict(_COMBO_BODY, dtype="fp16" if arch == "gfx942" else "bf16")
        pin = C.prefill2d_variant_pin(arch, "combo", body)
        geometry = C.prefill2d_variant_pins(arch)["combo"]
        assert {k: pin[k] for k in geometry} == geometry
        assert C.PREFILL2D_COMBO_KNOBS[arch].items() <= pin["knobs"].items()
        assert pin["knobs"]["use_transposed_mask_once"] is True
        assert pin["knobs"]["use_transposed_mask_limit"] is True
        assert "use_fast_paged_kv_desc" not in pin["knobs"]  # page 16

    def test_a_sliding_window_leaves_the_mask_knobs_off(self):
        body = dict(_COMBO_BODY, mask={"type": "sliding_window", "left": 128})
        knobs = C.prefill2d_variant_pin("gfx950", "combo", body)["knobs"]
        assert "use_transposed_mask_once" not in knobs
        assert "use_transposed_mask_limit" not in knobs
        assert knobs["use_transposed_scalar_state"] is True

    def test_fast_paged_kv_only_on_the_shape_the_kernels_admit(self):
        body = dict(_COMBO_BODY, kv_cache={"paged": True, "page_size": 32})
        pin = C.prefill2d_variant_pin
        assert pin("gfx950", "combo", body)["knobs"]["use_fast_paged_kv_desc"]
        assert "use_fast_paged_kv_desc" not in pin("gfx950", "combo_nw2", body)["knobs"]
        fp16 = dict(body, dtype="fp16")
        assert "use_fast_paged_kv_desc" not in pin("gfx950", "combo", fp16)["knobs"]

    def test_the_default_tuning_knobs_are_kept(self):
        """combo_t4's default tuning single-buffers K to fit LDS; the pin
        keeps that under the combo knobs."""
        body = dict(_COMBO_BODY, head_dim=128, heads={"q": 32, "kv": 8})
        body["kv_cache"] = {"paged": True, "page_size": 64}
        knobs = C.prefill2d_variant_pin("gfx950", "combo_t4", body)["knobs"]
        assert knobs["use_k_single_buffer"] is True

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    def test_other_variants_keep_the_geometry_pin(self, arch):
        pins = C.prefill2d_variant_pins(arch)
        for variant in ("prod", "fallback"):
            assert C.prefill2d_variant_pin(arch, variant, _COMBO_BODY) == pins[variant]

    @pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
    def test_every_committed_spec_takes_the_knobs_where_the_geometry_runs(self, arch):
        """Wherever the geometry pin is served, the knobbed pin is too, and
        it builds the scalar softmax state."""
        import dataclasses

        from dispatch.attention import dispatch_attention
        from dispatch.attention_spec.spec import Expert
        from dispatch.attention_spec.tailor import tailor

        raw = json.loads((C.SPECS_DIR / f"ua_prefill_{arch}.json").read_text())
        pins = C.prefill2d_variant_pins(arch)

        def selected(body, pin):
            spec = dataclasses.replace(load_spec(body), expert=Expert(**pin))
            fwd = tailor(spec, arch=arch)["fwd"]
            if fwd.declines:
                return None
            try:
                return dispatch_attention(fwd.request).spec.kernel_spec
            except ValueError:
                return None

        for variant in (v for v in pins if v.startswith("combo")):
            for body in raw["specs"]:
                if selected(body, pins[variant]) is None:
                    continue
                kernel = selected(body, C.prefill2d_variant_pin(arch, variant, body))
                assert kernel is not None, (variant, body["id"])
                assert kernel.use_transposed_scalar_state, (variant, body["id"])


# ----------------------------------------------------- the committed lists


def test_the_committed_lists_match_regeneration():
    from dispatch.attention_spec.spec import spec_identity

    fresh = C.in_tree_spec_lists()
    for name, want in fresh.items():
        got = load_spec_list(C.SPECS_DIR / name)
        want_ids = [s.id for s in want.specs]
        got_ids = [s.id for s in got.specs]
        assert got_ids == want_ids, f"{name}: spec id diff"
        want_hashes = [spec_identity(s) for s in want.specs]
        got_hashes = [spec_identity(s) for s in got.specs]
        assert got_hashes == want_hashes, f"{name}: spec_identity diff"
        assert got.meta.get("unconverted", []) == want.meta.get("unconverted", []), name


@pytest.mark.parametrize(
    "filename, arch, direction",
    [
        ("bwd_census.json", "gfx950", "bwd"),
        ("dense_prefill_gfx942.json", "gfx942", "fwd"),
        ("dense_prefill_gfx950.json", "gfx950", "fwd"),
        ("decode_gfx942.json", "gfx942", "fwd"),
        ("decode_gfx950.json", "gfx950", "fwd"),
        ("ua_prefill_gfx942.json", "gfx942", "fwd"),
        ("ua_prefill_gfx950.json", "gfx950", "fwd"),
        ("ua_prefill_gfx1250.json", "gfx1250", "fwd"),
        ("gfx1151_sdpa.json", "gfx1151", "fwd"),
    ],
)
def test_every_committed_list_is_served_on_its_arch(filename, arch, direction):
    spec_list = load_spec_list(C.SPECS_DIR / filename)
    assert spec_list.specs
    declined = [
        (s.id, explain(s, arch=arch, num_cus=256)[direction].get("reason"))
        for s in spec_list.specs
        if not explain(s, arch=arch, num_cus=256)[direction]["supported"]
    ]
    assert not declined, f"{filename} on {arch}: {declined[:5]}"


def test_cli(tmp_path, capsys):
    out = tmp_path / "census.json"
    assert C.main(["census", "-o", str(out)]) == 0
    assert load_spec_list(out).specs
    bad = tmp_path / "bad.txt"
    bad.write_text("attention " + json.dumps({**_SHAPE_LINE, "surprise": 1}) + "\n")
    assert C.main(["shape-lines", str(bad)]) == 2
    assert "surprise" in capsys.readouterr().err
    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert C.main(["ua", str(empty)]) == 2


@pytest.mark.skipif(
    not shape_utils_dir().is_dir(),
    reason="the platform dsl_docs tree is not installed beside the library",
)
def test_distribute_lens_matches_the_ua_shape_utils_copy():
    """The converter's query split is a copy of ``_ua_shape_utils``'s (that one
    imports torch and lives in the platform tree, which may not import the
    library), so pin the two to the same lengths."""
    import ast

    tree = ast.parse((shape_utils_dir() / "_ua_shape_utils.py").read_text())
    (fn,) = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_distribute_lens"
    ]
    namespace: dict = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<copy>", "exec"), namespace)
    theirs = namespace["_distribute_lens"]
    for total in (0, 1, 5, 17, 100, 1023, 4096):
        for num_seqs in (1, 2, 3, 7, 16):
            for cap in (0, 1, 9, 64, 512, 5000):
                args = (total, num_seqs, cap)
                assert C._distribute_lens(*args) == theirs(*args), args
