# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The benchmark shape-file converters (``benchmarks/common/attention_spec_convert``).

Each source: a sample in, the spec out, ``explain`` answers it; a field with no
spec equivalent fails loudly. The committed ``benchmarks/specs/`` lists are the
converters' current output and every one validates. Set ``ROCKE_SOLERA_SHAPES``
to Solera's ``attention_shapes_llm.txt`` to round-trip the whole corpus.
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
        [({"hv": 4}, "hv"), ({"padded_q": [1, 2]}, "padded_q"),
         ({"stage_vec": 4}, "stage_vec"), ({"new_key": 1}, "new_key"),
         ({"window": 64}, "window")],
    )  # fmt: skip
    def test_unrepresentable_fields_fail_loudly(self, extra, field):
        with pytest.raises(ConversionError, match=field):
            C.census_to_spec({**_CELL, **extra})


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
        [({"has_output_scale": True}, "output scale"), ({"surprise": 1}, "surprise"),
         ({"q_shape": [2, 32, 128]}, "empty query"), ({"window_size": [3, 5]}, "window")],
    )  # fmt: skip
    def test_unrepresentable(self, extra, match):
        with pytest.raises(ConversionError, match=match):
            C.ua_to_spec("f:1", {**_UA, **extra})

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

    def test_missing_field(self):
        shape = {k: v for k, v in {**_MODEL, **_SHAPE}.items() if k != "head_size"}
        with pytest.raises(ConversionError, match="head_size"):
            C.decode_to_spec("x", shape)


# ---------------------------------------------------------------- gfx1151


class TestGfx1151:
    def test_suite(self):
        from benchmarks.gfx1151.attention.cases import CASES

        lenient = C.gfx1151_specs(strict=False)
        skipped = {u["item"] for u in lenient.meta["unconverted"]}
        assert len(lenient.specs) + len(skipped) == len(CASES)
        assert {c.name for c in CASES if c.qq_bias} <= skipped
        with pytest.raises(ConversionError, match="qq_bias"):
            C.gfx1151_specs()
        assert all(_served(s, "gfx1151", "fwd") for s in lenient.specs[:5])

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
    specs = C.dense_prefill_specs(arch, pins=C.DENSE_PINS[arch]).specs
    assert specs and all(s.expert is not None for s in specs)
    selected = explain(specs[0], arch=arch, num_cus=256)["fwd"]["selected"]
    assert selected["spec_id"] == specs[0].expert.spec_id


def _argparse_defaults(path: Path) -> dict:
    """``add_argument("--x", default=...)`` literals of a script, without
    importing it (the dense benchmarks import torch)."""
    import ast

    out = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "add_argument"
            and node.args
            and isinstance(node.args[0], ast.Constant)
        ):
            for kw in node.keywords:
                if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                    out[node.args[0].value] = kw.value.value
    return out


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_dense_prefill_uses_the_script_default_shape(arch):
    """The converted list times the shapes the dense script times by default
    (a different head count would make the parity comparison meaningless)."""
    script = (
        Path(C.__file__).parents[1]
        / arch
        / "attention/prefill/benchmark_dense_prefill_live.py"
    )
    want = _argparse_defaults(script)
    specs = C.dense_prefill_specs(arch).specs
    # gqa_causal runs at the defaults; mha / gqa_nonpow2 name their own heads
    gqa = [s for s in specs if s.labels.get("variant") == "gqa_causal"]
    assert gqa
    for s in gqa:
        assert (s.heads.q, s.heads.kv, s.head_dim.qk, s.dtype) == (
            want["--hq"],
            want["--hkv"],
            want["--d"],
            want["--dtype"],
        ), s.id


# ------------------------------------------------------------------ Solera

_SOLERA = {
    "B": 2, "D": 128, "Hkv": 8, "Hq": 32, "Skv": 4096, "Sq": 4096, "block": 64,
    "dtype": "bf16", "idx": 7, "mask": "causal", "model": "Llama-3-8B",
    "priority": "P0", "suite": "regular", "variant": "v",
}  # fmt: skip

_SOLERA_CASES = [
    {},
    {"mask": "full", "Sq": 1, "block": 16},
    {"mask": "swin", "window": 4096, "Sq": 8192, "Skv": 8192},
    {"B": 1, "varlen": True, "doc_mask": True, "document_lengths": [512, 512, 3072]},
    {"B": 1, "varlen": True, "doc_mask": True},  # Solera's default split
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


class TestSolera:
    @pytest.mark.parametrize("extra", _SOLERA_CASES)
    def test_round_trip(self, extra):
        case = {**_SOLERA, **extra}
        spec = _spec(C.solera_to_spec(case))
        assert spec.kv_cache.page_size == case["block"]
        back = C.spec_to_solera(spec)
        if case.get("varlen") and "document_lengths" not in case:
            back.pop("document_lengths")  # the split Solera itself derives
        for key, value in case.items():
            if key in ("idx",):
                continue
            assert back.get(key) == value, key

    def test_default_split_matches_solera(self):
        case = {
            **_SOLERA,
            "B": 1,
            "Sq": 8192,
            "Skv": 8192,
            "varlen": True,
            "doc_mask": True,
        }
        spec = _spec(C.solera_to_spec(case))
        assert spec.varlen.seq_lens_q == (512, 512, 1024, 2048, 4096)

    def test_block_default_is_solera_s_not_the_spec_s(self):
        case = {k: v for k, v in _SOLERA.items() if k != "block"}
        assert _spec(C.solera_to_spec(case)).kv_cache.page_size == 64

    def test_labels(self):
        spec = _spec(C.solera_to_spec({**_SOLERA, "requires_arch": "gfx950"}))
        assert spec.id == "solera_7"
        assert (
            spec.labels["priority"] == "P0" and spec.labels["requires_arch"] == "gfx950"
        )

    @pytest.mark.parametrize(
        "extra, match",
        [({"has_output_scale": True}, "output scale"), ({"surprise": 1}, "surprise"),
         ({"mask": "swin"}, "window"), ({"kv_dtype": "int8"}, "kv_dtype"),
         ({"direction": "bwd", "lse": True}, "lse"), ({"varlen": True}, "packed"),
         ({"bias_lengths": [1]}, "bias_lengths")],
    )  # fmt: skip
    def test_unrepresentable(self, extra, match):
        with pytest.raises(ConversionError, match=match):
            C.solera_to_spec({**_SOLERA, **extra})

    def test_lines(self, tmp_path):
        path = tmp_path / "shapes.txt"
        path.write_text(
            "# comment\n\nattention " + json.dumps(_SOLERA) + "\n"
            "attention "
            + json.dumps({**_SOLERA, "idx": 8, "has_output_scale": True})
            + "\n"
        )
        lenient = C.solera_specs(path, strict=False)
        assert [s.id for s in lenient.specs] == ["solera_7"]
        assert lenient.meta["unconverted"][0]["item"] == "shapes.txt:4"
        path.write_text("gemm {}\n")
        with pytest.raises(ConversionError, match="not an attention line"):
            C.read_solera_lines(path)

    @pytest.mark.skipif(
        not os.environ.get("ROCKE_SOLERA_SHAPES"),
        reason="set ROCKE_SOLERA_SHAPES to Solera's attention_shapes_llm.txt",
    )
    def test_the_whole_corpus_round_trips(self):
        path = Path(os.environ["ROCKE_SOLERA_SHAPES"])
        converted = 0
        for item, case in C.read_solera_lines(path):
            try:
                spec = _spec(C.solera_to_spec(case, item=item))
            except ValueError:
                continue  # reported by solera_specs(strict=False)
            back = C.spec_to_solera(spec)
            for key, value in case.items():
                if key == "document_lengths" or not value:
                    continue
                assert back.get(key) == value, (item, key)
            converted += 1
        assert converted


# ----------------------------------------------------- the committed lists


def test_the_committed_lists_are_current():
    stale = C.regenerate(check=True)
    assert not stale, (
        f"stale: {stale}; run `python -m benchmarks.common.attention_spec_convert "
        "regenerate`"
    )


@pytest.mark.parametrize(
    "path", sorted(C.SPECS_DIR.glob("*.json")), ids=lambda p: p.name
)
def test_every_committed_list_validates(path):
    assert load_spec_list(path).specs


def test_cli(tmp_path, capsys):
    out = tmp_path / "census.json"
    assert C.main(["census", "-o", str(out)]) == 0
    assert load_spec_list(out).specs
    bad = tmp_path / "bad.txt"
    bad.write_text("attention " + json.dumps({**_SOLERA, "surprise": 1}) + "\n")
    assert C.main(["solera", str(bad)]) == 2
    assert "surprise" in capsys.readouterr().err
