# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import schema_coverage  # noqa: E402

pytest.importorskip("yaml")

GRAPH_FBS = """
include "data_types.fbs";
include "tensor_attributes.fbs";
include "toy_attributes.fbs";
attribute "cache_ignore";
union NodeAttributes { ToyAttributes }
table Node {
    name: string (cache_ignore);
    compute_data_type: DataType;
    attributes: NodeAttributes;
}
table Graph {
    name: string (cache_ignore);
    tensors: [TensorAttributes];
    nodes: [Node];
}
root_type Graph;
"""

DATA_TYPES_FBS = """
enum DataType : byte {
    UNSET = 0,
    FLOAT = 1,
    HALF = 2,
}
"""

TENSOR_FBS = """
include "data_types.fbs";
attribute "cache_uid_key";
table TensorAttributes {
    uid: long (cache_uid_key);
    data_type: DataType;
    dims: [long];
    virtual: bool;
    alignment: long = 16;
}
"""

TOY_FBS = """
include "data_types.fbs";
enum ToyMode : byte {
    UNSET = 0,
    ADD = 1, // Adds
    MUL = 2,
}
table ToyAttributes {
    operation: ToyMode;
    in_tensor_uid: long;
    scale: float = null;
}
"""

MODEL = """
operation: Toy
axes:
  - id: dtype
    base: fp32
    values:
      - {id: fp32, usage: common}
      - {id: fp16, usage: common}
  - id: mode
    base: add
    values:
      - {id: add, usage: common}
      - {id: mul, usage: common}
rules: []
data_types:
  fp32: float
  fp16: half
tensors:
  - {id: X, uid: 0, dims: ["4"], strides: ["1"], dtype: dtype}
bindings:
  operation: {by: mode, values: {add: add, mul: mul}}
exclusions:
  - {field: ToyMode.UNSET, category: not_applicable, reason: "not an operation"}
  - {field: DataType.UNSET, category: not_applicable, reason: "not a data type"}
tiers: {quick: 1, standard: 1, comprehensive: 1, full: 1}
"""

TEMPLATE = {
    "name": "",
    "nodes": [
        {
            "type": "ToyAttributes",
            "name": "toy",
            "compute_data_type": "float",
            "inputs": {"in_tensor_uid": "${case.X.uid}"},
            "parameters": {"operation": "${case.operation}", "scale": None},
        }
    ],
    "tensors": [
        {
            "uid": "${case.X.uid}",
            "data_type": "${case.X.data_type}",
            "dims": "${case.X.dims}",
            "virtual": False,
            "alignment": 16,
        }
    ],
}


def make_tree(root, model=MODEL, template=None, toy_fbs=TOY_FBS):
    schemas = root / schema_coverage.SCHEMA_DIR
    schemas.mkdir(parents=True, exist_ok=True)
    (schemas / "graph.fbs").write_text(GRAPH_FBS, encoding="utf-8")
    (schemas / "data_types.fbs").write_text(DATA_TYPES_FBS, encoding="utf-8")
    (schemas / "tensor_attributes.fbs").write_text(TENSOR_FBS, encoding="utf-8")
    (schemas / "toy_attributes.fbs").write_text(toy_fbs, encoding="utf-8")
    pack = root / schema_coverage.MODELS_DIR / "toy"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "model.yaml").write_text(model, encoding="utf-8")
    (pack / "model.graph-template.json").write_text(
        json.dumps(TEMPLATE if template is None else template), encoding="utf-8"
    )
    return root


def run(root, rev=None, details=False):
    out = io.StringIO()
    rc = schema_coverage.run("toy", str(root), rev, details, out)
    return rc, out.getvalue()


def test_clean_pack_passes_with_each_status(tmp_path):
    rc, text = run(make_tree(tmp_path), details=True)
    assert rc == 0, text
    assert "BOUND    ToyAttributes.operation\n" in text
    assert "DEFAULT  ToyAttributes.scale\n" in text
    assert "DEFAULT  TensorAttributes.alignment\n" in text
    assert "BOUND    Node.compute_data_type: constant\n" in text
    assert "EXCLUDED ToyMode.UNSET: not_applicable: not an operation\n" in text
    assert "SKIPPED  TensorAttributes.uid\n" in text
    assert "SKIPPED  Graph.name\n" in text
    assert (
        "EXCLUSIONS op=toy not_applicable=2 reference_unsupported=0 "
        "blocked_by_framework=0 forms: field=2 rule=0 hybrid=0\n"
        "SUMMARY op=toy fields: bound=8 excluded=0 default=3 gaps=0 skipped=3; "
        "enum values: bound=4 excluded=2 gaps=0; errors=0"
    ) in text


def test_new_schema_field_is_a_gap(tmp_path):
    fbs = TOY_FBS.replace(
        "scale: float = null;", "scale: float = null;\n    new_knob: int;"
    )
    rc, text = run(make_tree(tmp_path, toy_fbs=fbs))
    assert rc == 1
    assert "GAP      ToyAttributes.new_knob: not in model.graph-template.json" in text


def test_new_enum_value_is_a_gap_until_excluded(tmp_path):
    fbs = TOY_FBS.replace("MUL = 2,", "MUL = 2,\n    SUB = 3")
    rc, text = run(make_tree(tmp_path, toy_fbs=fbs))
    assert rc == 1
    assert "GAP      ToyMode.SUB: no binding or template value gives it" in text
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions:\n"
        "  - {field: ToyMode.SUB, category: not_applicable, "
        'reason: "not in the model"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model, toy_fbs=fbs))
    assert rc == 0, text


def test_template_key_that_is_not_a_field_is_an_error(tmp_path):
    template = json.loads(json.dumps(TEMPLATE))
    params = template["nodes"][0]["parameters"]
    params["operatoin"] = params.pop("operation")
    rc, text = run(make_tree(tmp_path, template=template))
    assert rc == 1
    assert "template key 'operatoin' is not a field of ToyAttributes" in text
    assert "GAP      ToyAttributes.operation" in text


def test_unused_binding_is_an_error(tmp_path):
    model = MODEL.replace("bindings:\n", 'bindings:\n  knob: {literal: "1"}\n')
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "model binding 'knob' names no field in model.graph-template.json" in text


def test_placeholder_without_binding_is_an_error(tmp_path):
    template = json.loads(json.dumps(TEMPLATE))
    template["nodes"][0]["parameters"]["scale"] = "${case.scale_value}"
    rc, text = run(make_tree(tmp_path, template=template))
    assert rc == 1
    assert "placeholder names no binding 'scale_value'" in text


def test_hook_binding_counts_as_bound(tmp_path):
    template = json.loads(json.dumps(TEMPLATE))
    template["nodes"][0]["parameters"]["scale"] = "${case.scale_value}"
    hooks = tmp_path / schema_coverage.HOOKS_DIR / "toy"
    hooks.mkdir(parents=True)
    (hooks / "Hooks.cpp").write_text(
        'out.bindings["scale_value"] = "0.5";\n', encoding="utf-8"
    )
    rc, text = run(make_tree(tmp_path, template=template), details=True)
    assert rc == 0, text
    assert "BOUND    ToyAttributes.scale\n" in text


def test_hook_enum_values_come_from_upper_case_literals(tmp_path):
    model = MODEL.replace("  operation: {by: mode, values: {add: add, mul: mul}}\n", "")
    template = json.loads(json.dumps(TEMPLATE))
    template["nodes"][0]["parameters"]["operation"] = "${case.toy_op}"
    hooks = tmp_path / schema_coverage.HOOKS_DIR / "toy"
    hooks.mkdir(parents=True)
    (hooks / "Hooks.cpp").write_text(
        'out.bindings["toy_op"] = mode == "mul" ? "ADD" : "ADD";\n', encoding="utf-8"
    )
    rc, text = run(make_tree(tmp_path, model=model, template=template))
    assert rc == 1
    assert "GAP      ToyMode.MUL" in text
    assert "ToyMode.ADD" not in text


def test_bound_and_excluded_value_prints_a_note(tmp_path):
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions:\n"
        "  - {field: ToyMode.MUL, category: blocked_by_framework, "
        'needs: "a fill", reason: "partly modelled"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 0, text
    assert "NOTE     ToyMode.MUL: bound, but exclusions also lists it\n" in text


def test_bad_exclusions_are_errors(tmp_path):
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions:\n"
        '  - {field: ToyAttributes.gone, category: not_applicable, reason: "removed"}\n'
        "  - {field: ToyMode.MUL}\n",
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "exclusions names 'ToyAttributes.gone'" in text
    assert "exclusions entry 'ToyMode.MUL': needs a reason" in text


def test_exclusion_categories_are_counted(tmp_path):
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions:\n"
        "  - {field: ToyAttributes.scale, category: blocked_by_framework, "
        'needs: "a scale axis", reason: "always unset"}\n'
        "  - {field: TensorAttributes.alignment, category: reference_unsupported, "
        'reason: "no reference reads it"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model), details=True)
    assert rc == 0, text
    assert (
        "EXCLUSIONS op=toy not_applicable=2 reference_unsupported=1 "
        "blocked_by_framework=1 forms: field=4 rule=0 hybrid=0\n"
    ) in text
    assert (
        "EXCLUDED ToyAttributes.scale: blocked_by_framework (needs a scale axis): "
        "always unset\n"
    ) in text
    assert (
        "EXCLUDED TensorAttributes.alignment: reference_unsupported: "
        "no reference reads it\n"
    ) in text


@pytest.mark.parametrize(
    "entry, error",
    [
        ('{field: ToyMode.UNSET, reason: "r"}', "category must be one of"),
        (
            '{field: ToyMode.UNSET, category: unsupported, reason: "r"}',
            "got 'unsupported'",
        ),
        (
            "{field: ToyMode.UNSET, category: not_applicable}",
            "needs a reason",
        ),
        (
            '{field: ToyMode.UNSET, category: blocked_by_framework, reason: "r"}',
            "blocked_by_framework needs a 'needs' text",
        ),
    ],
)
def test_bad_exclusion_categories_are_errors(tmp_path, entry, error):
    model = MODEL.replace(
        '  - {field: ToyMode.UNSET, category: not_applicable, reason: "not an operation"}\n',
        f"  - {entry}\n",
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "ERROR    exclusions entry 'ToyMode.UNSET': " in text
    assert error in text


def test_rule_form_entry_is_counted_and_not_checked_against_the_schema(tmp_path):
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions:\n"
        "  - {id: NO-FP16-MUL, forbid: {dtype: fp16, mode: mul}, "
        'category: reference_unsupported, reason: "r"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model), details=True)
    assert rc == 0, text
    assert (
        "EXCLUSIONS op=toy not_applicable=2 reference_unsupported=1 "
        "blocked_by_framework=0 forms: field=2 rule=1 hybrid=0\n"
    ) in text
    assert "NO-FP16-MUL" not in text


def test_hybrid_entry_makes_the_value_dead_and_excluded(tmp_path):
    hybrid = (
        "  - {field: ToyMode.MUL, id: NO-MUL, forbid: {mode: mul}, "
        'category: reference_unsupported, reason: "r"}\n'
    )
    model = MODEL.replace("exclusions:\n", "exclusions:\n" + hybrid)
    rc, text = run(make_tree(tmp_path, model=model), details=True)
    assert rc == 0, text
    assert "EXCLUDED ToyMode.MUL: reference_unsupported: r\n" in text
    assert "forms: field=2 rule=0 hybrid=1\n" in text
    assert "NOTE" not in text

    field_only = (
        "  - {field: ToyMode.MUL, category: reference_unsupported, " 'reason: "r"}\n'
    )
    model = MODEL.replace("exclusions:\n", "exclusions:\n" + field_only)
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 0, text
    assert "NOTE     ToyMode.MUL: bound, but exclusions also lists it\n" in text


NO_REFERENCE_KEY = (
    "reference is not a key of an exclusion: reference_unsupported means the GPU "
    "reference cannot check it"
)


@pytest.mark.parametrize(
    "entry, error",
    [
        (
            '{category: reference_unsupported, reason: "r"}',
            "give field, forbid, or both",
        ),
        (
            "{id: X, forbid: {dtype: fp16}, requires: {then: {mode: mul}}, "
            'category: reference_unsupported, reason: "r"}',
            "exclusion entries take forbid only",
        ),
        (
            "{id: X, forbid: {dtype: fp16}, only: {dtype: fp16}, "
            'category: reference_unsupported, reason: "r"}',
            "exclusion entries take forbid only",
        ),
        (
            "{id: X, forbid: {dtype: fp16}, gpus: [gfx942], "
            'category: reference_unsupported, reason: "r"}',
            "exclusion entries take forbid only",
        ),
        (
            '{id: X, forbid: {dtype: fp16}, category: not_applicable, reason: "r"}',
            "a combination that no graph can hold is a rule",
        ),
        (
            "{id: X, forbid: {dtype: fp16}, category: blocked_by_framework, "
            'needs: "n", reason: "r"}',
            "a rule-form entry must be reference_unsupported",
        ),
        (
            '{forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"}',
            "needs an id",
        ),
        (
            "{field: ToyMode.MUL, forbid: {mode: mul}, "
            'category: reference_unsupported, reason: "r"}',
            "needs an id",
        ),
        (
            "{field: ToyMode.MUL, id: X, forbid: {mode: mul, dtype: fp16}, "
            'category: reference_unsupported, reason: "r"}',
            "the forbid of a hybrid entry must name exactly one axis in each map",
        ),
        (
            "{field: ToyMode.MUL, category: reference_unsupported, "
            'reference: [gpu], reason: "r"}',
            NO_REFERENCE_KEY,
        ),
        (
            "{id: X, forbid: {dtype: fp16}, category: reference_unsupported, "
            'reference: [cpu], reason: "r"}',
            NO_REFERENCE_KEY,
        ),
        (
            "{field: ToyMode.MUL, id: X, forbid: {mode: mul}, "
            'category: reference_unsupported, reference: [gpu, cpu], reason: "r"}',
            NO_REFERENCE_KEY,
        ),
        (
            '{id: X, forbid: [], category: reference_unsupported, reason: "r"}',
            "forbid must be a map of axis to values",
        ),
        (
            "{field: ToyMode.MUL, id: X, forbid: [], "
            'category: reference_unsupported, reason: "r"}',
            "forbid must be a map of axis to values",
        ),
        (
            '{id: X, forbid: {dtype: fp16}, category: reference_unsupported, reason: ""}',
            "needs a reason",
        ),
        (
            '{id: "", forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"}',
            "needs an id",
        ),
        (
            '{id: [X], forbid: {dtype: fp16}, category: reference_unsupported, reason: "r"}',
            "needs an id",
        ),
        (
            '{id: X, forbid: {dytpe: fp16}, category: reference_unsupported, reason: "r"}',
            "forbid names unknown axis 'dytpe'",
        ),
        (
            '{id: X, forbid: {dtype: f16}, category: reference_unsupported, reason: "r"}',
            "forbid names unknown value 'f16' of axis 'dtype'",
        ),
    ],
)
def test_bad_exclusion_entries_are_errors(tmp_path, entry, error):
    model = MODEL.replace("exclusions:\n", f"exclusions:\n  - {entry}\n")
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert error in text


def test_hybrid_entry_may_be_blocked_by_framework(tmp_path):
    entry = (
        "  - {field: ToyMode.MUL, id: NO-MUL, forbid: {mode: mul}, "
        'category: blocked_by_framework, needs: "a fill", reason: "r"}\n'
    )
    model = MODEL.replace("exclusions:\n", "exclusions:\n" + entry)
    rc, text = run(make_tree(tmp_path, model=model), details=True)
    assert rc == 0, text
    assert "forms: field=2 rule=0 hybrid=1\n" in text


def test_exclusions_that_is_not_a_list_is_an_error(tmp_path):
    model = MODEL.replace(
        "exclusions:\n",
        "exclusions: {id: X, forbid: {dtype: fp16}, "
        'category: reference_unsupported, reason: "r"}\n'
        "kept:\n",
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "exclusions must be a list of entries" in text


def test_gap_keys_on_a_model_rule_are_an_error(tmp_path):
    model = MODEL.replace(
        "rules: []",
        "rules:\n  - {id: NO-FP16, forbid: {dtype: fp16}, category: reference_unsupported}",
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "rules entry 'NO-FP16': category, reference and needs are not keys" in text


def test_falsey_exclusions_value_is_an_error(tmp_path):
    for value in ("{}", "''", "0", "false", "~"):
        model = MODEL.replace("exclusions:\n", f"exclusions: {value}\nkept:\n")
        rc, text = run(make_tree(tmp_path, model=model))
        assert rc == 1, value
        assert "exclusions must be a list of entries" in text, value


def _rule_entry(entry_id, reason):
    return (
        f"  - {{id: {entry_id}, forbid: {{dtype: fp16, mode: mul}}, "
        f"category: reference_unsupported, reason: {reason}}}\n"
    )


@pytest.mark.parametrize(
    "entry_id, reason, error",
    [
        ("null", '"r"', "needs an id"),
        ("~", '"r"', "needs an id"),
        ("X", "null", "needs a reason"),
        ("X", "~", "needs a reason"),
    ],
)
def test_plain_null_id_or_reason_is_an_error(tmp_path, entry_id, reason, error):
    entry = _rule_entry(entry_id, reason)
    model = MODEL.replace("exclusions:\n", "exclusions:\n" + entry)
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert error in text


@pytest.mark.parametrize(
    "entry_id, reason",
    [('"null"', '"r"'), ("!!int 0", '"r"'), ("X", "!!int 17"), ("X", '"null"')],
)
def test_quoted_null_and_tagged_scalars_are_text(tmp_path, entry_id, reason):
    entry = _rule_entry(entry_id, reason)
    model = MODEL.replace("exclusions:\n", "exclusions:\n" + entry)
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 0, text


def test_size_class_predicate_is_valid(tmp_path):
    classes = (
        "size_classes:\n"
        "  base: small\n"
        "  classes:\n"
        '    - {id: small, usage: common, values: {N: "1"}}\n'
        '    - {id: medium, usage: rare, values: {N: "2"}}\n'
    )
    entry = (
        "  - {id: NO-MEDIUM, forbid: {size_class: medium, dtype: fp16}, "
        'category: reference_unsupported, reason: "r"}\n'
    )
    model = MODEL.replace("exclusions:\n", classes + "exclusions:\n" + entry)
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 0, text


def test_old_key_is_not_read(tmp_path):
    model = MODEL.replace("exclusions:\n", "schema_exclusions:\n")
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "schema_exclusions is not a key of a model: the key is exclusions" in text


def test_dead_value_does_not_cover_an_enum_value(tmp_path):
    model = MODEL.replace("rules: []", "rules:\n  - {id: NO-MUL, forbid: {mode: mul}}")
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "GAP      ToyMode.MUL" in text


def test_rev_reads_schemas_from_git(tmp_path):
    root = make_tree(tmp_path)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(git[:3] + ["init", "-q"], check=True)
    subprocess.run(git + ["add", "."], check=True)
    subprocess.run(git + ["commit", "-q", "-m", "toy"], check=True)
    rc_head, head = run(root, rev="HEAD")
    rc_tree, tree = run(root)
    assert rc_head == rc_tree == 0
    assert head.splitlines()[1:] == tree.splitlines()[1:]
    fbs = root / schema_coverage.SCHEMA_DIR / "toy_attributes.fbs"
    fbs.write_text(
        TOY_FBS.replace("scale: float = null;", "scale: float = null; extra: int;")
    )
    assert run(root)[0] == 1
    assert run(root, rev="HEAD")[0] == 0


def test_unknown_op_is_a_usage_error(tmp_path, capsys):
    make_tree(tmp_path)
    assert schema_coverage.main(["--op", "nope", "--root", str(tmp_path)]) == 2
    assert "no model pack for op 'nope'" in capsys.readouterr().err


@pytest.mark.parametrize("op", ["sdpa_fwd", "sdpa_bwd", "pointwise", "conv_fwd"])
def test_repository_packs_cover_their_schema(op):
    out = io.StringIO()
    rc = schema_coverage.run(op, str(schema_coverage.ROOT), None, False, out)
    assert rc == 0, out.getvalue()
