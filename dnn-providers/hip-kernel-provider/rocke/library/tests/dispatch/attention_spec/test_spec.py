# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The attention spec format: loading, validation, defaults, identity (host only)."""

from __future__ import annotations

import ast
import dataclasses
import json
import math
from pathlib import Path

import pytest

import dispatch.attention_spec as attention_spec
from dispatch.attention_spec import (
    SCHEMA_VERSION,
    SPEC_LIST_SCHEMA,
    AttentionSpec,
    Bias,
    BwdBlock,
    Dropout,
    Expert,
    Fp8,
    FwdBlock,
    HeadDim,
    Heads,
    Inputs,
    KvCache,
    Mask,
    SeqLen,
    SpecError,
    Strides,
    Target,
    Varlen,
    load_spec,
    load_spec_list,
    spec_identity,
)
from dispatch.attention_spec.spec import (
    ALIGNMENTS,
    BIAS_BROADCASTS,
    BIAS_DTYPES,
    DEFAULT_ALIGN,
    DEFAULT_PAGE_SIZE,
    DTYPES,
    LAYOUTS,
    MASK_TYPES,
)

_PACKAGE = Path(attention_spec.__file__).resolve().parent
_EXAMPLES = sorted(
    p
    for p in (_PACKAGE / "examples").glob("*.json")
    if not p.name.startswith("request_")
)
_SCHEMA = json.loads((_PACKAGE / "schema_v1.json").read_text())


def _base(**overrides):
    """A minimal valid forward spec as a JSON dict; ``None`` drops a key."""
    spec = {
        "schema_version": 1,
        "dtype": "bf16",
        "batch": 2,
        "heads": {"q": 8},
        "seq_len": {"q": 128},
        "head_dim": 64,
        "fwd": {},
    }
    spec.update(overrides)
    return {k: v for k, v in spec.items() if v is not None}


def _error(obj) -> SpecError:
    with pytest.raises(SpecError) as info:
        load_spec(obj)
    return info.value


class TestRequiredFields:
    @pytest.mark.parametrize("name", ["schema_version", "dtype", "heads", "head_dim"])
    def test_missing_required_field_is_named(self, name):
        """Each always-required field, when missing, is named in the error path."""
        spec = _base()
        del spec[name]
        assert _error(spec).path == name

    @pytest.mark.parametrize("name", ["batch", "seq_len"])
    def test_missing_uniform_shape_field_is_named(self, name):
        """Without varlen, batch and seq_len are each required."""
        spec = _base()
        del spec[name]
        assert _error(spec).path == name

    def test_missing_heads_q_is_named(self):
        """heads.q has no default."""
        assert _error(_base(heads={"kv": 2})).path == "heads.q"

    def test_neither_direction_block_is_an_error(self):
        """A spec that runs nothing is rejected."""
        error = _error(_base(fwd=None))
        assert "'fwd' block" in error.message

    def test_null_direction_block_means_absent(self):
        """A null block is the same as an absent one."""
        error = _error(_base(fwd=None, bwd=None) | {"fwd": None})
        assert "'fwd' block" in error.message

    def test_wrong_schema_version_is_rejected(self):
        """Only schema_version 1 exists."""
        assert _error(_base(schema_version=2)).path == "schema_version"


class TestUnknownKeys:
    def test_unknown_top_level_key(self):
        """An unknown key is never ignored."""
        error = _error(_base(causal=True))
        assert error.path == "causal"
        assert "unknown field" in error.message

    def test_unknown_nested_key_names_full_path(self):
        """The error path includes the enclosing object."""
        assert _error(_base(heads={"q": 8, "k": 2})).path == "heads.k"

    @pytest.mark.parametrize(
        "key, block", [("lse", "fwd"), ("deterministic", "bwd"), ("dbias", "bwd")]
    )
    def test_direction_key_outside_its_block(self, key, block):
        """A direction-specific key at the top level points at its block."""
        error = _error(_base(**{key: True}))
        assert error.path == key
        assert f"'{block}' block" in error.message

    def test_direction_key_in_the_other_block(self):
        """``lse`` belongs to fwd, not bwd."""
        assert _error(_base(bwd={"lse": True})).path == "bwd.lse"

    def test_duplicate_json_key_is_rejected(self):
        """json.loads keeps the last duplicate silently; the loader does not."""
        text = json.dumps(_base())[:-1] + ', "dtype": "fp16"}'
        error = _error(text)
        assert (error.path, error.message) == ("", "duplicate key 'dtype'")

    def test_nested_duplicate_key_does_not_claim_a_wrong_path(self):
        """The decoder has no path context, so a nested duplicate names only the key."""
        text = json.dumps(_base()).replace('{"q": 8}', '{"q": 8, "q": 4}')
        error = _error(text)
        assert (error.path, error.message) == ("", "duplicate key 'q'")


class TestTypes:
    @pytest.mark.parametrize(
        "overrides, path, message",
        [
            ({"batch": True}, "batch", "must be an integer"),
            ({"batch": 2.0}, "batch", "must be an integer"),
            ({"batch": 0}, "batch", "must be >= 1"),
            ({"schema_version": True}, "schema_version", "must be an integer"),
            ({"schema_version": 1.0}, "schema_version", "must be an integer"),
            ({"heads": 8}, "heads", "must be an object"),
            ({"heads": {"q": "8"}}, "heads.q", "must be an integer"),
            ({"head_dim": 0}, "head_dim.qk", "must be >= 1"),
            ({"dtype": "fp32"}, "dtype", "must be one of"),
            ({"scale": 0}, "scale", "must be > 0"),
            ({"scale": "0.1"}, "scale", "must be a number"),
            ({"scale": True}, "scale", "must be a number"),
            ({"scale": float("inf")}, "scale", "must be finite"),
            ({"softcap": 0.0}, "softcap", "must be > 0"),
            ({"alibi": 1}, "alibi", "must be true or false"),
            ({"layout": "bsdh"}, "layout", "must be one of"),
            (
                {"layout": {"strides": {k: [1, 2, 3] for k in "qkvo"}}},
                "layout.strides.q",
                "must be 4 strides",
            ),
            (
                {
                    "layout": {
                        "strides": {
                            "q": 5,
                            "k": [1, 1, 1, 1],
                            "v": [1, 1, 1, 1],
                            "o": [1, 1, 1, 1],
                        }
                    }
                },
                "layout.strides.q",
                "must be 4 strides",
            ),
            ({"fwd": {"lse": "yes"}}, "fwd.lse", "must be true or false"),
            ({"dropout": {"p": 1.0}}, "dropout.p", "must be in [0, 1)"),
            ({"target": {"arch": "not-an-arch"}}, "target.arch", "must be a gfx arch"),
            ({"target": {"arch": "gfx950:junk"}}, "target.arch", "must be a gfx arch"),
            ({"target": {"arch": "gfx950 x"}}, "target.arch", "must be a gfx arch"),
            ({"target": {"num_cus": 0}}, "target.num_cus", "must be >= 1"),
            ({"id": ""}, "id", "must be a non-empty string"),
            ({"id": 5}, "id", "must be a non-empty string"),
            ({"labels": ["a"]}, "labels", "must be an object"),
            ({"labels": {"a": {1, 2}}}, "labels.a", "must be plain JSON"),
            ({"labels": {1: "x"}}, "labels", "keys must be strings"),
            (
                {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": []}},
                "varlen.seq_lens_q",
                "must be a non-empty list",
            ),
            (
                {"batch": None, "seq_len": None, "varlen": {"seq_lens_q": 3}},
                "varlen.seq_lens_q",
                "must be a non-empty list",
            ),
        ],
    )
    def test_malformed_value_names_its_path(self, overrides, path, message):
        """A malformed value is rejected with its JSON path and reason, never coerced."""
        error = _error(_base(**overrides))
        assert error.path == path
        assert message in error.message

    def test_nan_is_rejected(self):
        """NaN is not JSON; Python's decoder accepts it unless told not to."""
        text = json.dumps(_base(scale=1.0)).replace("1.0", "NaN")
        with pytest.raises(SpecError):
            load_spec(text)

    def test_gqa_heads_must_divide(self):
        """heads.q must be a multiple of heads.kv."""
        assert _error(_base(heads={"q": 8, "kv": 3})).path == "heads.q"


class TestDefaults:
    def test_heads_kv_defaults_to_q(self):
        assert load_spec(_base()).heads.kv == 8

    def test_seq_len_kv_defaults_to_q(self):
        assert load_spec(_base()).seq_len.kv == 128

    def test_head_dim_v_defaults_to_qk(self):
        assert load_spec(_base()).head_dim.v == 64

    def test_varlen_kv_defaults_to_q(self):
        spec = load_spec(_base(batch=None, seq_len=None, varlen={"seq_lens_q": [3, 5]}))
        assert spec.varlen.seq_lens_kv == (3, 5)

    def test_layout_defaults_to_bshd(self):
        assert load_spec(_base()).layout == "bshd"

    def test_mask_defaults_to_none(self):
        assert load_spec(_base()).mask == Mask("none")

    def test_scale_defaults_to_inverse_sqrt_head_dim_qk(self):
        spec = load_spec(_base(head_dim={"qk": 192, "v": 128}))
        assert spec.scale is None
        assert spec.softmax_scale == 1.0 / math.sqrt(192)

    def test_explicit_scale_wins(self):
        assert load_spec(_base(scale=1.0)).softmax_scale == 1.0

    def test_page_size_defaults_to_16(self):
        assert load_spec(_base(kv_cache={"paged": True})).kv_cache.page_size == 16

    def test_bias_defaults(self):
        assert load_spec(_base(bias={})).bias == Bias("full", "fp32")

    def test_bwd_block_defaults(self):
        assert load_spec(_base(bwd={})).bwd == BwdBlock(
            deterministic=False, dbias=False
        )

    def test_fwd_lse_defaults_off(self):
        assert load_spec(_base()).fwd == FwdBlock(lse=False)


class TestMask:
    def test_causal_is_bottom_right(self):
        """The bare string ``causal`` is bottom-right aligned."""
        assert load_spec(_base(mask="causal")).mask == Mask(
            "causal", align="bottom_right"
        )

    def test_top_left_causal_is_explicit(self):
        spec = load_spec(_base(mask={"type": "causal", "align": "top_left"}))
        assert spec.mask.align == "top_left"

    def test_window_right_defaults_to_zero(self):
        spec = load_spec(_base(mask={"type": "sliding_window", "left": 64}))
        assert (spec.mask.left, spec.mask.right) == (64, 0)

    def test_window_null_right_is_unbounded(self):
        spec = load_spec(
            _base(mask={"type": "sliding_window", "left": 64, "right": None})
        )
        assert spec.mask.right is None

    def test_window_left_must_be_positive(self):
        """left counts keys including the diagonal, so 0 keeps nothing."""
        error = _error(_base(mask={"type": "sliding_window", "left": 0}))
        assert str(error) == "mask.left: must be >= 1, got 0"

    def test_window_bounded_only_at_diagonal_is_causal(self):
        """One meaning, one spelling: left unbounded + right 0 is causal."""
        spec = load_spec(
            _base(mask={"type": "sliding_window", "left": None, "right": 0})
        )
        assert spec.mask == Mask.causal()

    def test_unbounded_window_is_none(self):
        spec = load_spec(
            _base(mask={"type": "sliding_window", "left": None, "right": None})
        )
        assert spec.mask == Mask("none")

    def test_window_object_without_left_is_rejected(self):
        """A window must say its left bound; it never silently becomes causal."""
        error = _error(_base(mask={"type": "sliding_window"}))
        assert error.path == "mask.left"

    def test_bare_sliding_window_string_is_rejected(self):
        """A window without bounds is ambiguous as a string."""
        assert _error(_base(mask="sliding_window")).path == "mask"

    def test_causal_rejects_bounds(self):
        assert _error(_base(mask={"type": "causal", "left": 4})).path == "mask.left"

    def test_none_rejects_align(self):
        assert (
            _error(_base(mask={"type": "none", "align": "top_left"})).path
            == "mask.align"
        )


class TestShapeForms:
    def test_varlen_excludes_batch(self):
        spec = _base(seq_len=None, varlen={"seq_lens_q": [4]})
        assert _error(spec).path == "batch"

    def test_varlen_excludes_seq_len(self):
        spec = _base(batch=None, varlen={"seq_lens_q": [4]})
        assert _error(spec).path == "seq_len"

    def test_varlen_derives_batch_and_maxima(self):
        spec = load_spec(
            _base(
                batch=None,
                seq_len=None,
                varlen={"seq_lens_q": [3, 9], "seq_lens_kv": [10, 4]},
            )
        )
        assert (spec.batch_size, spec.max_seq_q, spec.max_seq_kv) == (2, 9, 10)

    def test_varlen_kv_count_must_match(self):
        spec = _base(
            batch=None, seq_len=None, varlen={"seq_lens_q": [3, 9], "seq_lens_kv": [3]}
        )
        assert _error(spec).path == "varlen.seq_lens_kv"

    def test_varlen_needs_bshd(self):
        spec = _base(
            batch=None, seq_len=None, varlen={"seq_lens_q": [4]}, layout="bhsd"
        )
        assert _error(spec).path == "layout"

    def test_packed_qkv_needs_mha(self):
        assert (
            _error(_base(layout="packed_qkv", heads={"q": 8, "kv": 2})).path == "layout"
        )

    def test_explicit_strides(self):
        strides = {"q": [0, 64, 512, 1]} | {k: [1, 2, 3, 4] for k in "kvo"}
        spec = load_spec(_base(layout={"strides": strides}))
        assert spec.layout == Strides(
            (0, 64, 512, 1), (1, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4)
        )

    def test_strides_need_every_operand(self):
        assert (
            _error(_base(layout={"strides": {"q": [1, 2, 3, 4]}})).path
            == "layout.strides.k"
        )


class TestDirectionBlocks:
    def test_fwd_only(self):
        assert load_spec(_base()).directions == ("fwd",)

    def test_bwd_only(self):
        assert load_spec(_base(fwd=None, bwd={})).directions == ("bwd",)

    def test_both_run_forward_first(self):
        assert load_spec(_base(bwd={})).directions == ("fwd", "bwd")

    def test_dbias_needs_bias(self):
        assert _error(_base(bwd={"dbias": True})).path == "bwd.dbias"


class TestOffFeatures:
    """An off feature has one spelling, None, so it cannot split the identity."""

    @pytest.mark.parametrize(
        "name, value",
        [
            ("kv_cache", {"paged": False}),
            ("fp8", {"kv": False}),
            ("dropout", {"p": 0}),
            ("target", {}),
        ],
    )
    def test_off_value_is_none(self, name, value):
        assert getattr(load_spec(_base(**{name: value})), name) is None

    def test_page_size_without_paging_is_rejected(self):
        error = _error(_base(kv_cache={"page_size": 32}))
        assert error.path == "kv_cache.page_size"

    def test_bias_dtype_must_be_fp32_or_spec_dtype(self):
        assert _error(_base(dtype="bf16", bias={"dtype": "fp16"})).path == "bias.dtype"

    def test_bias_key_lengths_need_one_per_batch_entry(self):
        spec = _base(bias={"broadcast": "per_batch"}, inputs={"bias_key_lengths": [5]})
        assert _error(spec).path == "inputs.bias_key_lengths"


class TestTarget:
    @pytest.mark.parametrize(
        "arch",
        [
            "gfx950",
            "GFX950",
            "gfx950:sramecc+:xnack-",
            "gfx1250-strict",
            "gfx11-generic",
            "gfx1151",
        ],
    )
    def test_arch_matches_canonical_arch(self, arch):
        """The spec stores the arch exactly as dispatch's canonical_arch does."""
        from dispatch.attention.common import canonical_arch

        assert load_spec(_base(target={"arch": arch})).target.arch == canonical_arch(
            arch
        )


class TestRoundTrip:
    @pytest.mark.parametrize("path", _EXAMPLES, ids=lambda p: p.name)
    def test_example_json_round_trip_is_lossless(self, path):
        """to_json -> load_spec gives an equal spec (and the JSON is plain)."""
        for spec in _specs_in(path):
            again = load_spec(json.loads(json.dumps(spec.to_json())))
            assert again == spec

    def test_every_field_round_trips(self):
        """A spec using every optional field survives to_json."""
        spec = load_spec(
            _base(
                head_dim={"qk": 192, "v": 128},
                heads={"q": 8, "kv": 2},
                seq_len={"q": 64, "kv": 256},
                scale=0.1,
                mask={
                    "type": "sliding_window",
                    "left": 32,
                    "right": 4,
                    "align": "top_left",
                },
                kv_cache={"paged": True, "page_size": 64},
                bias={"broadcast": "per_batch", "dtype": "bf16"},
                alibi=True,
                softcap=30.0,
                sinks=True,
                dropout={"p": 0.1},
                fp8={"kv": True},
                fwd={"lse": True},
                bwd={"deterministic": True, "dbias": True},
                target={"arch": "gfx950", "num_cus": 256},
                expert={
                    "algorithm": "unified",
                    "spec_id": "s",
                    "tuning_id": "t",
                    "knobs": {"a": 1},
                },
                id="x",
                label="y",
                labels={"model": "m", "priority": 1},
                inputs={"seed": 7, "bias_key_lengths": [64, 32]},
            )
        )
        assert load_spec(spec.to_json()) == spec

    def test_python_construction_matches_json(self):
        """The dataclasses validate and default exactly as the loader does."""
        built = AttentionSpec(
            dtype="bf16",
            heads=Heads(8),
            head_dim=HeadDim(64),
            batch=2,
            seq_len=SeqLen(128),
            fwd=FwdBlock(),
        )
        assert built == load_spec(_base())

    def test_python_construction_validates(self):
        with pytest.raises(SpecError) as info:
            AttentionSpec(
                dtype="bf16",
                heads=Heads(8),
                head_dim=HeadDim(64),
                batch=2,
                seq_len=SeqLen(128),
                fwd=FwdBlock(),
                mask=Mask.sliding_window(0),
            )
        assert info.value.path == "left"

    def test_spec_is_hashable(self):
        spec = load_spec(_base(expert={"knobs": {"k": [1, 2]}}, labels={"a": {"b": 1}}))
        assert hash(spec) == hash(load_spec(spec.to_json()))


class TestIdentity:
    def test_normalized_ignores_non_problem_fields(self):
        """expert, id, label, labels and inputs never change the computation."""
        plain = load_spec(_base(bias={}))
        decorated = load_spec(
            _base(
                bias={},
                expert={"algorithm": "unified"},
                id="a",
                label="b",
                labels={"suite": "c"},
                inputs={"seed": 3},
            )
        )
        assert plain.normalized() == decorated.normalized()
        assert spec_identity(plain) == spec_identity(decorated)

    def test_identity_is_stable_across_spellings(self):
        """Defaults written out, a default scale and key order give one identity."""
        terse = load_spec(_base(mask="causal"))
        verbose = load_spec(
            dict(
                reversed(
                    list(
                        _base(
                            heads={"q": 8, "kv": 8},
                            head_dim={"qk": 64, "v": 64},
                            seq_len={"q": 128, "kv": 128},
                            layout="bshd",
                            scale=1.0 / math.sqrt(64),
                            mask={"type": "causal", "align": "bottom_right"},
                            kv_cache={"paged": False},
                            fwd={"lse": False},
                            alibi=False,
                        ).items()
                    )
                )
            )
        )
        assert spec_identity(terse) == spec_identity(verbose)

    def test_identity_separates_problems(self):
        assert spec_identity(load_spec(_base())) != spec_identity(
            load_spec(_base(batch=3))
        )

    def test_identity_includes_the_scale(self):
        assert spec_identity(load_spec(_base())) != spec_identity(
            load_spec(_base(scale=1.0))
        )

    def test_backward_identity_ignores_the_forward_block(self):
        """Adding fwd to a case keeps its backward identity."""
        bwd_only = load_spec(_base(fwd=None, bwd={}))
        both = load_spec(_base(bwd={}))
        assert spec_identity(bwd_only, "bwd") == spec_identity(both, "bwd")
        assert spec_identity(bwd_only) != spec_identity(both)

    def test_backward_turns_the_forward_lse_on(self):
        """With bwd present the forward writes the LSE, so its identity says so."""
        both = load_spec(_base(bwd={}))
        assert both.normalized("fwd")["fwd"] == {"lse": True}
        fwd_lse = load_spec(_base(fwd={"lse": True}))
        assert spec_identity(fwd_lse, "fwd") == spec_identity(both, "fwd")
        assert spec_identity(load_spec(_base()), "fwd") != spec_identity(both, "fwd")

    def test_identity_includes_the_target(self):
        """Routing depends on the device, so the target is part of the problem."""
        plain = load_spec(_base())
        pinned = load_spec(_base(target={"arch": "gfx950", "num_cus": 256}))
        assert spec_identity(plain) != spec_identity(pinned)

    def test_direction_identity_needs_that_direction(self):
        with pytest.raises(SpecError):
            spec_identity(load_spec(_base()), "bwd")

    def test_identity_is_a_sha256_hex_digest(self):
        identity = spec_identity(load_spec(_base()))
        assert len(identity) == 64 and int(identity, 16) >= 0


def _list(**overrides):
    obj = {
        "schema": "rocke_attention_specs/v1",
        "defaults": {k: v for k, v in _base().items() if k not in ("batch",)},
        "specs": [{"id": "a", "batch": 1}, {"id": "b", "batch": 4, "bwd": {}}],
    }
    obj.update(overrides)
    return obj


class TestSpecList:
    def test_defaults_are_deep_merged(self):
        specs = load_spec_list(_list(specs=[{"batch": 1, "heads": {"kv": 2}}])).specs
        assert specs[0].heads == Heads(8, 2)

    def test_entry_value_wins(self):
        specs = load_spec_list(_list()).specs
        assert [s.batch for s in specs] == [1, 4]
        assert [s.directions for s in specs] == [("fwd",), ("fwd", "bwd")]

    def test_null_removes_a_default(self):
        specs = load_spec_list(
            _list(specs=[{"batch": 1, "fwd": None, "bwd": {}}])
        ).specs
        assert specs[0].directions == ("bwd",)

    def test_error_names_the_entry(self):
        with pytest.raises(SpecError) as info:
            load_spec_list(_list(specs=[{"batch": 1}, {"batch": 0}]))
        assert info.value.path == "specs[1].batch"

    def test_duplicate_ids_are_rejected(self):
        with pytest.raises(SpecError) as info:
            load_spec_list(
                _list(specs=[{"id": "a", "batch": 1}, {"id": "a", "batch": 2}])
            )
        assert info.value.path == "specs[1].id"

    def test_wrong_schema_tag_is_rejected(self):
        with pytest.raises(SpecError) as info:
            load_spec_list(_list(schema="rocke_attention_specs/v2"))
        assert info.value.path == "schema"

    @pytest.mark.parametrize("key", ["meta", "defaults"])
    @pytest.mark.parametrize("value", [[], False, 0, ""])
    def test_non_object_meta_or_defaults_is_rejected(self, key, value):
        """A falsy non-object is malformed, not an empty object."""
        with pytest.raises(SpecError) as info:
            load_spec_list(_list(**{key: value}))
        assert info.value.path == key

    def test_null_meta_and_defaults_are_absent(self):
        assert (
            load_spec_list(_list(meta=None, specs=[_base(id="a")], defaults=None)).meta
            == {}
        )

    def test_list_round_trip(self):
        spec_list = load_spec_list(_list(meta={"m": 1}))
        again = load_spec_list(spec_list.to_json())
        assert again == spec_list


def _specs_in(path: Path):
    obj = json.loads(path.read_text())
    if "schema" in obj:
        return load_spec_list(path).specs
    return (load_spec(path),)


class TestExamples:
    def test_examples_exist(self):
        assert _EXAMPLES

    @pytest.mark.parametrize("path", _EXAMPLES, ids=lambda p: p.name)
    def test_example_loads(self, path):
        assert _specs_in(path)

    @pytest.mark.parametrize("path", _EXAMPLES, ids=lambda p: p.name)
    def test_example_matches_schema(self, path):
        """The JSON Schema accepts every example (skipped without jsonschema)."""
        jsonschema = pytest.importorskip("jsonschema")
        obj = json.loads(path.read_text())
        if "schema" in obj:
            list_schema = dict(
                _SCHEMA["$defs"]["spec_list"], **{"$defs": _SCHEMA["$defs"]}
            )
            jsonschema.validate(obj, list_schema)
            for spec in load_spec_list(path).specs:
                jsonschema.validate(spec.to_json(), _SCHEMA)
        else:
            jsonschema.validate(obj, _SCHEMA)


def _schema_keys(node) -> set[str]:
    """The property names of a schema node (the object branch of a oneOf)."""
    if "properties" in node:
        return set(node["properties"])
    for branch in node.get("oneOf", []):
        if "properties" in branch:
            return set(branch["properties"])
    raise AssertionError(f"no object properties in {node}")


class TestSchemaMatchesDataclasses:
    """schema_v1.json documents the format; it must name the same fields."""

    @pytest.mark.parametrize(
        "cls, schema_node",
        [
            (AttentionSpec, None),
            (Heads, "heads"),
            (HeadDim, "head_dim"),
            (SeqLen, "seq_len"),
            (Varlen, "varlen"),
            (Strides, "strides"),
            (Mask, "mask"),
            (KvCache, "kv_cache"),
            (Bias, "bias"),
            (Dropout, "dropout"),
            (Fp8, "fp8"),
            (FwdBlock, "fwd"),
            (BwdBlock, "bwd"),
            (Target, "target"),
            (Expert, "expert"),
            (Inputs, "inputs"),
        ],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_field_names_match(self, cls, schema_node):
        node = _SCHEMA if schema_node is None else _SCHEMA["$defs"][schema_node]
        assert _schema_keys(node) == {f.name for f in dataclasses.fields(cls)}

    def test_required_fields_match(self):
        assert set(_SCHEMA["required"]) == {
            "schema_version",
            "dtype",
            "heads",
            "head_dim",
        }


def _defs(name):
    return _SCHEMA["$defs"][name]


def _object_branch(node):
    if "properties" in node:
        return node
    return next(b for b in node["oneOf"] if "properties" in b)


class TestSchemaMatchesSpecFacts:
    """Every enum, constant and default the schema states is spec.py's (stdlib only,
    so it runs where jsonschema is not installed)."""

    @pytest.mark.parametrize(
        "schema_value, spec_value",
        [
            (lambda: _SCHEMA["properties"]["schema_version"]["const"], SCHEMA_VERSION),
            (lambda: _SCHEMA["properties"]["dtype"]["enum"], list(DTYPES)),
            (
                lambda: _SCHEMA["properties"]["layout"]["oneOf"][0]["enum"],
                list(LAYOUTS),
            ),
            (
                lambda: _defs("mask")["oneOf"][0]["enum"],
                [t for t in MASK_TYPES if t != "sliding_window"],
            ),
            (
                lambda: _object_branch(_defs("mask"))["properties"]["type"]["enum"],
                list(MASK_TYPES),
            ),
            (
                lambda: _object_branch(_defs("mask"))["properties"]["align"]["enum"],
                list(ALIGNMENTS),
            ),
            (
                lambda: _object_branch(_defs("mask"))["properties"]["align"]["default"],
                DEFAULT_ALIGN,
            ),
            (
                lambda: _defs("kv_cache")["properties"]["page_size"]["default"],
                DEFAULT_PAGE_SIZE,
            ),
            (
                lambda: _defs("bias")["properties"]["broadcast"]["enum"],
                list(BIAS_BROADCASTS),
            ),
            (lambda: _defs("bias")["properties"]["dtype"]["enum"], list(BIAS_DTYPES)),
            (
                lambda: _defs("spec_list")["properties"]["schema"]["const"],
                SPEC_LIST_SCHEMA,
            ),
        ],
        ids=[
            "schema_version",
            "dtype",
            "layout",
            "mask_string",
            "mask_type",
            "mask_align",
            "mask_align_default",
            "page_size_default",
            "bias_broadcast",
            "bias_dtype",
            "spec_list_schema",
        ],
    )
    def test_fact_matches(self, schema_value, spec_value):
        assert schema_value() == spec_value

    @pytest.mark.parametrize(
        "cls, schema_node",
        [
            (AttentionSpec, None),
            (KvCache, "kv_cache"),
            (Bias, "bias"),
            (Fp8, "fp8"),
            (FwdBlock, "fwd"),
            (BwdBlock, "bwd"),
        ],
        ids=lambda v: getattr(v, "__name__", v),
    )
    def test_defaults_match_the_dataclass(self, cls, schema_node):
        """A default the schema states is the dataclass field's default."""
        node = _SCHEMA if schema_node is None else _defs(schema_node)
        field_defaults = {
            f.name: f.default
            for f in dataclasses.fields(cls)
            if f.default is not dataclasses.MISSING and f.default is not None
        }
        stated = {
            name: prop["default"]
            for name, prop in node["properties"].items()
            if "default" in prop and name in field_defaults
        }
        assert stated
        assert stated == {name: field_defaults[name] for name in stated}

    # One valid instance of each object; deleting a key must fail exactly when the
    # schema lists it as required.
    _SAMPLES = {
        "heads": {"q": 8, "kv": 2},
        "head_dim": {"qk": 64, "v": 32},
        "seq_len": {"q": 4, "kv": 8},
        "varlen": {"seq_lens_q": [4], "seq_lens_kv": [8]},
        "mask": {"type": "causal", "align": "top_left"},
        # page_size needs paged (a cross-field rule, not a required key), so the
        # kv_cache sample carries only paged.
        "kv_cache": {"paged": True},
        "bias": {"broadcast": "per_head", "dtype": "fp32"},
        "dropout": {"p": 0.1},
        "target": {"arch": "gfx950", "num_cus": 256},
    }

    @pytest.mark.parametrize(
        "node, key",
        [(node, key) for node, sample in _SAMPLES.items() for key in sample],
    )
    def test_required_matches_the_validator(self, node, key):
        required = set(_object_branch(_defs(node)).get("required", ()))
        sample = dict(self._SAMPLES[node])
        del sample[key]
        # varlen replaces batch + seq_len.
        shape = {"batch": None, "seq_len": None} if node == "varlen" else {}
        try:
            load_spec(_base(**{node: sample}, **shape))
        except SpecError as error:
            assert key in required, f"{node}.{key} is required by spec.py: {error}"
        else:
            assert (
                key not in required
            ), f"schema requires {node}.{key}; spec.py does not"

    def test_schema_requires_left_on_a_window(self):
        """spec.py requires mask.left on a sliding_window; the schema says so too."""
        rule = _object_branch(_defs("mask"))["allOf"][0]
        assert rule["if"]["properties"]["type"]["const"] == "sliding_window"
        assert rule["then"]["required"] == ["left"]
        assert _error(_base(mask={"type": "sliding_window"})).path == "mask.left"


class TestStdlibOnly:
    def test_spec_module_imports_only_the_stdlib_and_rocke(self):
        """spec.py must stay shippable in rocke: no dispatch, kernels or torch."""
        import sys

        tree = ast.parse((_PACKAGE / "spec.py").read_text())
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.level == 0, f"relative import of {node.module}"
                imported.add(node.module.split(".")[0])
        non_stdlib = {
            name
            for name in imported
            if name not in sys.stdlib_module_names and name != "rocke"
        }
        assert not non_stdlib, non_stdlib


class TestImportResolution:
    def test_the_package_is_the_librarys_not_the_test_directorys(self):
        """tests/dispatch/attention_spec must not shadow dispatch.attention_spec."""
        assert (_PACKAGE / "spec.py").is_file()
        assert (_PACKAGE.parents[1] / "kernels").is_dir()
