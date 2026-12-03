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
schema_exclusions:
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
        "blocked_by_framework=0\n"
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
        "schema_exclusions:\n",
        "schema_exclusions:\n"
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
        "schema_exclusions:\n",
        "schema_exclusions:\n"
        "  - {field: ToyMode.MUL, category: blocked_by_framework, "
        'needs: "a fill", reason: "partly modelled"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 0, text
    assert "NOTE     ToyMode.MUL: bound, but schema_exclusions also lists it\n" in text


def test_bad_exclusions_are_errors(tmp_path):
    model = MODEL.replace(
        "schema_exclusions:\n",
        "schema_exclusions:\n"
        '  - {field: ToyAttributes.gone, category: not_applicable, reason: "removed"}\n'
        "  - {field: ToyMode.MUL}\n",
    )
    rc, text = run(make_tree(tmp_path, model=model))
    assert rc == 1
    assert "schema_exclusions names 'ToyAttributes.gone'" in text
    assert "needs a field and a reason" in text


def test_exclusion_categories_are_counted(tmp_path):
    model = MODEL.replace(
        "schema_exclusions:\n",
        "schema_exclusions:\n"
        "  - {field: ToyAttributes.scale, category: blocked_by_framework, "
        'needs: "a scale axis", reason: "always unset"}\n'
        "  - {field: TensorAttributes.alignment, category: reference_unsupported, "
        'reference: [gpu, cpu], reason: "no reference reads it"}\n',
    )
    rc, text = run(make_tree(tmp_path, model=model), details=True)
    assert rc == 0, text
    assert (
        "EXCLUSIONS op=toy not_applicable=2 reference_unsupported=1 "
        "blocked_by_framework=1\n"
    ) in text
    assert (
        "EXCLUDED ToyAttributes.scale: blocked_by_framework (needs a scale axis): "
        "always unset\n"
    ) in text
    assert (
        "EXCLUDED TensorAttributes.alignment: reference_unsupported (gpu, cpu): "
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
            '{field: ToyMode.UNSET, category: reference_unsupported, reason: "r"}',
            "needs a non-empty reference list",
        ),
        (
            "{field: ToyMode.UNSET, category: reference_unsupported, "
            'reference: [npu], reason: "r"}',
            "reference must list gpu or cpu",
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
    assert "ERROR    schema_exclusions entry 'ToyMode.UNSET': " in text
    assert error in text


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
