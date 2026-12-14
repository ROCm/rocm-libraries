#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check that a model runner pack covers the FlatBuffers schema of its operation.

Run it after you edit an operation's .fbs file, its model.yaml or its model.graph-template.json:

  schema_coverage.py --op pointwise [--rev <git rev>] [--details]

The tool reads graph.fbs (Graph and Node), tensor_attributes.fbs, data_types.fbs and the .fbs
file of each node type in the template, with their includes. It reads them from the working
tree, or with --rev from that git revision. The model pack always comes from the working tree.
Fields with the cache_ignore or cache_uid_key attribute are skipped.

Each remaining field of Graph, Node, TensorAttributes and the node tables gets one status:
  bound     a template placeholder sets it, or the template sets a value other than the default
  excluded  model.yaml exclusions lists it with a category and a reason
  default   the template writes the schema default value
  gap       none of the above: the template does not mention the field
Each value of an enum that a checked field uses is bound (the model or template can give it),
excluded, or a gap.

Each entry of `exclusions` has a category: not_applicable (not part of the operation),
reference_unsupported (the GPU reference cannot check it) or blocked_by_framework (a feature that
the GPU reference checks but the runner cannot generate; `needs` says what is missing). An entry
has one of three forms: a field-form entry names a schema field or enum value with `field`; a
rule-form entry names a combination with `id` and `forbid`, and no schema field; a hybrid entry
has `field` and a one-term `forbid`, so the value is excluded and the model never generates it.
The tool counts the entries of every form, and checks only `field` against the schema. An entry
has no `reference` key. The EXCLUSIONS line counts the entries of each category and of each form.

Errors: a template key that is not a schema field, a placeholder that names no binding or
tensor, a model binding that no template field uses, and an exclusion entry that names nothing
in the schema, has no reason, has a missing or unknown category, needs or id, has a `reference`
key, or has a combination of keys that none of the three forms allows.

Exit code 0 means no gaps and no errors, 1 means gaps or errors, 2 a usage or read error.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
CATEGORIES = ("not_applicable", "reference_unsupported", "blocked_by_framework")
_NO_REFERENCE_KEY = (
    "reference is not a key of an exclusion: reference_unsupported means the GPU reference "
    "cannot check it"
)
SCHEMA_DIR = "projects/hipdnn/flatbuffers_sdk/schemas"
MODELS_DIR = "dnn-providers/integration-tests/models"
HOOKS_DIR = "dnn-providers/integration-tests/src/model-runner/ops"

SKIP_ATTRIBUTES = {"cache_ignore", "cache_uid_key"}
SCALAR_TYPES = {
    "bool",
    "byte",
    "ubyte",
    "short",
    "ushort",
    "int",
    "uint",
    "float",
    "long",
    "ulong",
    "double",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
    "float32",
    "float64",
}
# Template JSON keys that carry a schema field under another name.
KEY_ALIASES = {
    ("Node", "type"): "attributes",
    ("TensorAttributes", "value_type"): "value",
}
NODE_FIELDS = {"type", "name", "compute_data_type"}
PLACEHOLDER = re.compile(r"^\$\{case\.([^}]+)\}$")


class UsageError(Exception):
    pass


@dataclass
class SchemaField:
    name: str
    type: str
    default: str | None
    attributes: list[str]

    @property
    def skipped(self):
        return bool(SKIP_ATTRIBUTES.intersection(self.attributes))

    @property
    def base_type(self):
        return self.type[1:-1].split(":")[0] if self.type.startswith("[") else self.type


@dataclass
class Schema:
    enums: dict[str, list[str]] = field(default_factory=dict)
    tables: dict[str, list[SchemaField]] = field(default_factory=dict)
    table_files: dict[str, str] = field(default_factory=dict)


def strip_comments(text):
    return "\n".join(line.split("//", 1)[0] for line in text.splitlines())


def parse_fbs(text, path, schema):
    """Add the enums and tables of one .fbs text to `schema`; return its include names."""
    clean = strip_comments(text)
    for m in re.finditer(r"\benum\s+(\w+)\s*:\s*\w+\s*\{([^{}]*)\}", clean):
        names = []
        for entry in m.group(2).split(","):
            name = entry.split("=", 1)[0].strip()
            if name:
                names.append(name)
        schema.enums[m.group(1)] = names
    for m in re.finditer(r"\btable\s+(\w+)\s*(?:\([^()]*\))?\s*\{([^{}]*)\}", clean):
        fields = []
        for stmt in m.group(2).split(";"):
            stmt = " ".join(stmt.split())
            if not stmt:
                continue
            fm = re.match(
                r"^(\w+)\s*:\s*([^=(]+?)\s*(?:=\s*([^(]+?)\s*)?(?:\(([^)]*)\))?$", stmt
            )
            if fm is None:
                raise UsageError(f"{path}: cannot read field declaration '{stmt}'")
            attributes = [
                a.strip() for a in (fm.group(4) or "").split(",") if a.strip()
            ]
            fields.append(
                SchemaField(fm.group(1), fm.group(2).strip(), fm.group(3), attributes)
            )
        schema.tables[m.group(1)] = fields
        schema.table_files[m.group(1)] = path
    return re.findall(r'^\s*include\s+"([^"]+)"\s*;', clean, re.MULTILINE)


class Source:
    """Reads repository files from the working tree, or from a git revision."""

    def __init__(self, root, rev=None):
        self.root = Path(root)
        self.rev = rev

    def read(self, relpath):
        if self.rev is None:
            path = self.root / relpath
            if not path.is_file():
                raise UsageError(f"cannot read {path}")
            return path.read_text(encoding="utf-8")
        result = subprocess.run(
            ["git", "-C", str(self.root), "show", f"{self.rev}:{relpath}"],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise UsageError(
                f"git show {self.rev}:{relpath} failed: {result.stderr.strip()}"
            )
        return result.stdout


def load_schema(source, node_types):
    schema = Schema()
    seen = set()

    def load(name):
        if name in seen:
            return
        seen.add(name)
        relpath = f"{SCHEMA_DIR}/{name}"
        for include in parse_fbs(source.read(relpath), relpath, schema):
            load(include)

    graph_text = source.read(f"{SCHEMA_DIR}/graph.fbs")
    graph_includes = re.findall(
        r'^\s*include\s+"([^"]+)"\s*;', strip_comments(graph_text), re.MULTILINE
    )
    seen.add("graph.fbs")
    parse_fbs(graph_text, f"{SCHEMA_DIR}/graph.fbs", schema)
    for name in ("data_types.fbs", "tensor_attributes.fbs"):
        load(name)
    for node_type in node_types:
        for include in graph_includes:
            text = strip_comments(source.read(f"{SCHEMA_DIR}/{include}"))
            if re.search(
                rf"\btable\s+{re.escape(node_type)}\s*(?:\([^()]*\))?\s*\{{", text
            ):
                load(include)
                break
        else:
            raise UsageError(
                f"no schema file included by graph.fbs defines table {node_type}"
            )
    return schema


def model_dir_name(op):
    return op[0] + op[1:].replace("_", "-")


def load_yaml(text, path):
    try:
        import yaml
    except ImportError as e:
        raise UsageError("PyYAML is needed: pip install pyyaml") from e
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise UsageError(f"{path}: {e}") from e


def load_text_yaml(text, path):
    """Like load_yaml, but a non-null scalar stays its text, as in the loader; null stays null."""
    try:
        import yaml
    except ImportError as e:
        raise UsageError("PyYAML is needed: pip install pyyaml") from e

    class TextLoader(yaml.SafeLoader):
        pass

    TextLoader.yaml_implicit_resolvers = {}
    TextLoader.add_implicit_resolver(
        "tag:yaml.org,2002:null",
        re.compile(r"^(?:~|null|Null|NULL|)$"),
        ["~", "n", "N", ""],
    )
    for tag in ("int", "float", "bool", "timestamp"):
        TextLoader.add_constructor(
            f"tag:yaml.org,2002:{tag}",
            lambda loader, node: loader.construct_scalar(node),
        )
    try:
        return yaml.load(text, Loader=TextLoader)  # nosec B506
    except yaml.YAMLError as e:
        raise UsageError(f"{path}: {e}") from e


def loader_axes(declared):
    """Axis id to value ids, as the loader sees them: the axes, then the size classes and tiers."""
    axes = {}
    for axis in declared.get("axes") or []:
        if isinstance(axis, dict) and isinstance(axis.get("id"), str):
            axes[axis["id"]] = [
                v.get("id") for v in axis.get("values") or [] if isinstance(v, dict)
            ]
    sizes = declared.get("size_classes")
    if isinstance(sizes, dict):
        classes = [
            c.get("id") for c in sizes.get("classes") or [] if isinstance(c, dict)
        ]
        tiers = [
            t.get("id")
            for t in declared.get("shape_tiers") or []
            if isinstance(t, dict)
        ]
        axes["size_class"] = classes + tiers
    return axes


def hook_binding_names_and_literals(root):
    """Binding names that operation hooks set, and the upper-case string literals in the hook sources.

    Hooks write enum values by their schema names, which are upper case.
    """
    names, literals = set(), set()
    hooks = Path(root) / HOOKS_DIR
    if hooks.is_dir():
        for path in sorted(hooks.rglob("*.cpp")):
            text = path.read_text(encoding="utf-8")
            names.update(re.findall(r'bindings\["(\w+)"\]', text))
            literals.update(re.findall(r'"([A-Z][A-Z0-9_]*)"', text))
    return names, literals


class ModelView:
    """The parts of model.yaml that decide which values a placeholder can give."""

    def __init__(self, model):
        self.model = model or {}
        self.axes = {}
        for axis in self.model.get("axes") or []:
            self.axes[axis["id"]] = [str(v["id"]) for v in axis.get("values") or []]
        self.dead = self._dead_values()
        self.tensors = {t["id"]: t for t in self.model.get("tensors") or []}
        self.bindings = self.model.get("bindings") or {}
        self.data_types = {
            str(k): str(v) for k, v in (self.model.get("data_types") or {}).items()
        }

    def _dead_values(self):
        dead = {}
        rules, entries = self.model.get("rules"), self.model.get("exclusions")
        records = (rules if isinstance(rules, list) else []) + (
            entries if isinstance(entries, list) else []
        )
        for rule in records:
            forbid = rule.get("forbid") if isinstance(rule, dict) else None
            terms = forbid if isinstance(forbid, list) else [forbid] if forbid else []
            for term in terms:
                if isinstance(term, dict) and len(term) == 1:
                    ((axis, values),) = term.items()
                    values = values if isinstance(values, list) else [values]
                    dead.setdefault(axis, set()).update(str(v) for v in values)
        return dead

    def live_values(self, axis):
        return [
            v for v in self.axes.get(axis, []) if v not in self.dead.get(axis, set())
        ]

    def binding_literals(self, name):
        entry = self.bindings.get(name)
        if not isinstance(entry, dict):
            return set()
        if "literal" in entry:
            return {str(entry["literal"])}
        out = set()
        listed = entry.get("values") or {}
        live = self.live_values(entry.get("by"))
        for value_id in live:
            if value_id in listed and not isinstance(listed[value_id], list):
                out.add(str(listed[value_id]))
        if "default" in entry and (any(v not in listed for v in live) or not live):
            out.add(str(entry["default"]))
        return out

    def tensor_dtypes(self, tensor_id):
        dtype = self.tensors[tensor_id].get("dtype")
        ids = (
            [str(dtype["value"])]
            if isinstance(dtype, dict)
            else self.live_values(dtype)
        )
        return {self.data_types.get(i, i) for i in ids}


@dataclass
class FieldUse:
    bound: bool = False
    constant: bool = False
    default: bool = False
    values: set = field(default_factory=set)
    places: list = field(default_factory=list)


def literal_is_default(value, schema_field, schema):
    base = schema_field.base_type
    default = schema_field.default
    if schema_field.type.startswith("[") or (
        base not in SCALAR_TYPES and base not in schema.enums
    ):
        return value is None or value == []
    if default is None or default == "null":
        if default == "null":
            return value is None
        if base == "bool":
            return value is False
        if base in schema.enums:
            first = schema.enums[base][0] if schema.enums[base] else None
            return (
                isinstance(value, str) and first is not None and value.upper() == first
            )
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value == 0
        )
    if base == "bool":
        return value is (default == "true")
    if base in schema.enums:
        return isinstance(value, str) and value.upper() == default.upper()
    try:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and float(value) == float(default)
        )
    except ValueError:
        return False


class Checker:
    def __init__(self, schema, template, model, hook_names, hook_literals):
        self.schema = schema
        self.template = template
        self.model = ModelView(model)
        self.hook_names = hook_names
        self.hook_literals = hook_literals
        self.uses = {}
        self.errors = []
        self.used_bindings = set()
        self.node_tables = []

    def table_field(self, table, key):
        name = KEY_ALIASES.get((table, key), key)
        for f in self.schema.tables.get(table, []):
            if f.name == name:
                return f
        return None

    def placeholder_values(self, expr, where):
        """Check one placeholder expression; return the literal values it can give."""
        values = set()
        for part in expr.split("|"):
            if "." in part:
                tensor_id, attr = part.split(".", 1)
                if tensor_id not in self.model.tensors:
                    self.errors.append(
                        f"{where}: placeholder names unknown tensor '{tensor_id}'"
                    )
                elif attr not in ("dims", "strides", "data_type", "uid", "ref"):
                    self.errors.append(
                        f"{where}: placeholder names unknown tensor field '{attr}'"
                    )
                elif attr == "data_type":
                    values |= self.model.tensor_dtypes(tensor_id)
            elif part in self.model.bindings:
                self.used_bindings.add(part)
                values |= self.model.binding_literals(part)
            elif part in self.hook_names:
                values |= self.hook_literals
            else:
                self.errors.append(f"{where}: placeholder names no binding '{part}'")
        return values

    def record(self, table, key, value, where):
        schema_field = self.table_field(table, key)
        if schema_field is None:
            self.errors.append(
                f"{where}: template key '{key}' is not a field of {table}"
            )
            return
        use = self.uses.setdefault((table, schema_field.name), FieldUse())
        use.places.append(where)
        m = PLACEHOLDER.match(value) if isinstance(value, str) else None
        if m is not None:
            use.bound = True
            use.values |= self.placeholder_values(m.group(1), where)
            return
        if isinstance(value, str) and "${case." in value:
            self.errors.append(f"{where}: a placeholder must be the whole JSON string")
            return
        if isinstance(value, str):
            use.values.add(value)
        if literal_is_default(value, schema_field, self.schema):
            use.default = True
        else:
            use.constant = True

    def mark_bound(self, table, name, present):
        use = self.uses.setdefault((table, name), FieldUse())
        use.places.append(name)
        if present:
            use.bound = True
        else:
            use.default = True

    def walk(self):
        if not isinstance(self.template, dict):
            self.errors.append(
                "model.graph-template.json: the top level must be an object"
            )
            return
        for key, value in self.template.items():
            if key == "nodes":
                self.mark_bound("Graph", key, bool(value))
                for i, node in enumerate(value or []):
                    self.walk_node(node, f"nodes[{i}]")
            elif key == "tensors":
                self.mark_bound("Graph", key, bool(value))
                for i, tensor in enumerate(value or []):
                    for tkey, tvalue in tensor.items():
                        self.record(
                            "TensorAttributes", tkey, tvalue, f"tensors[{i}].{tkey}"
                        )
            else:
                self.record("Graph", key, value, key)

    def walk_node(self, node, where):
        table = node.get("type")
        if table not in self.schema.tables:
            self.errors.append(f"{where}.type: '{table}' is not a schema table")
            return
        if table not in self.node_tables:
            self.node_tables.append(table)
        for key, value in node.items():
            if key == "type":
                self.mark_bound("Node", "attributes", True)
            elif key in NODE_FIELDS:
                self.record("Node", key, value, f"{where}.{key}")
            elif isinstance(value, dict):
                for akey, avalue in value.items():
                    self.record(table, akey, avalue, f"{where}.{key}.{akey}")
            else:
                self.errors.append(
                    f"{where}: template key '{key}' is not a field of Node"
                )


@dataclass
class Item:
    name: str
    status: str
    note: str = ""
    also_excluded: bool = False


def check(source, root, op):
    model_dir = Path(root) / MODELS_DIR / model_dir_name(op)
    model_path = model_dir / "model.yaml"
    template_path = model_dir / "model.graph-template.json"
    if not model_path.is_file() or not template_path.is_file():
        raise UsageError(f"no model pack for op '{op}' in {model_dir}")
    model_text = model_path.read_text(encoding="utf-8")
    model = load_yaml(model_text, model_path)
    declared = load_text_yaml(model_text, model_path) or {}
    try:
        template = json.loads(template_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise UsageError(f"{template_path}: {e}") from e

    node_types = [
        n.get("type") for n in template.get("nodes") or [] if isinstance(n, dict)
    ]
    node_types = list(dict.fromkeys(t for t in node_types if t))
    if not node_types:
        raise UsageError(f"{template_path}: no node with a 'type'")
    schema = load_schema(source, node_types)
    hook_names, hook_literals = hook_binding_names_and_literals(root)
    checker = Checker(schema, template, model, hook_names, hook_literals)
    checker.walk()

    errors = list(checker.errors)
    for name in model.get("bindings") or {}:
        if name not in checker.used_bindings:
            errors.append(
                f"model binding '{name}' names no field in model.graph-template.json"
            )

    if "schema_exclusions" in declared:
        errors.append(
            "schema_exclusions is not a key of a model: the key is exclusions"
        )
    for rule in declared.get("rules") or []:
        if isinstance(rule, dict) and any(
            key in rule for key in ("category", "reference", "needs")
        ):
            errors.append(
                f"rules entry '{rule.get('id')}': category, reference and needs are not "
                "keys of a rule: declare reference gaps under exclusions:"
            )
    entries = declared.get("exclusions", [])
    if not isinstance(entries, list):
        errors.append("exclusions must be a list of entries")
        entries = []
    axes = loader_axes(declared)
    exclusions, categories = {}, []
    forms = {"field": 0, "rule": 0, "hybrid": 0}
    for entry in entries:
        form, name, category, problem = exclusion_entry(entry, axes)
        if problem:
            label = f"'{name}'" if name else repr(entry)
            errors.append(f"exclusions entry {label}: {problem}")
            continue
        forms[form] += 1
        categories.append(entry["category"])
        if form == "rule":
            continue
        if name in exclusions:
            errors.append(f"exclusions lists '{name}' twice")
        exclusions[name] = f"{category}: {entry['reason']}"

    tables = ["Graph", "Node", "TensorAttributes"] + checker.node_tables
    fields, skipped, enum_users = [], [], {}
    for table in tables:
        for f in schema.tables[table]:
            name = f"{table}.{f.name}"
            if f.skipped:
                skipped.append(name)
                continue
            use = checker.uses.get((table, f.name))
            if f.base_type in schema.enums:
                enum_users.setdefault(f.base_type, set())
                if use is not None:
                    enum_users[f.base_type] |= use.values
            if use is not None and (use.bound or use.constant):
                note = "" if use.bound else "constant"
                if name in exclusions:
                    note = (
                        (note + "; " if note else "")
                        + "partly excluded: "
                        + exclusions[name]
                    )
                fields.append(Item(name, "bound", note, name in exclusions))
            elif name in exclusions:
                fields.append(Item(name, "excluded", exclusions[name]))
            elif use is not None and use.default:
                fields.append(Item(name, "default"))
            else:
                fields.append(Item(name, "gap", "not in model.graph-template.json"))

    enum_items = []
    for enum in sorted(enum_users):
        produced = {str(v).upper() for v in enum_users[enum]}
        for value in schema.enums[enum]:
            name = f"{enum}.{value}"
            if value.upper() in produced:
                note = (
                    "partly excluded: " + exclusions[name] if name in exclusions else ""
                )
                enum_items.append(Item(name, "bound", note, name in exclusions))
            elif name in exclusions:
                enum_items.append(Item(name, "excluded", exclusions[name]))
            else:
                enum_items.append(
                    Item(name, "gap", "no binding or template value gives it")
                )

    known = {i.name for i in fields} | set(skipped) | {i.name for i in enum_items}
    for name in exclusions:
        if name not in known:
            errors.append(
                f"exclusions names '{name}', which is not a checked field or "
                "enum value"
            )
    category_counts = {c: 0 for c in CATEGORIES}
    for name in categories:
        category_counts[name] += 1
    return node_types, skipped, fields, enum_items, errors, category_counts, forms


def exclusion_entry(entry, axes):
    """Classify an `exclusions` entry.

    Gives (form, name, category text, error). The error is empty when the entry is valid.
    """
    if not isinstance(entry, dict):
        return "", "", "", "is not a map"
    has_field, has_forbid = "field" in entry, "forbid" in entry
    name = str(entry.get("field") or entry.get("id") or "")
    if not has_field and not has_forbid:
        return "", name, "", "give field, forbid, or both"
    form = "hybrid" if has_field and has_forbid else "field" if has_field else "rule"
    if has_field and not (isinstance(entry["field"], str) and entry["field"].strip()):
        return "", name, "", "needs a field"
    if "reference" in entry:
        return "", name, "", _NO_REFERENCE_KEY
    reason = entry.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "", name, "", "needs a reason"
    category, problem = exclusion_category(entry)
    if problem:
        return "", name, "", problem
    if has_forbid:
        problem = forbid_problem(entry, form, axes)
        if problem:
            return "", name, "", problem
    return form, name, category, ""


def forbid_problem(entry, form, axes):
    """The error of the `forbid` side of a rule-form or hybrid entry, or an empty text."""
    if any(key in entry for key in ("requires", "only", "gpus")):
        return "exclusion entries take forbid only"
    if entry["category"] == "not_applicable":
        return "a combination that no graph can hold is a rule"
    if form == "rule" and entry["category"] == "blocked_by_framework":
        return "a rule-form entry must be reference_unsupported"
    entry_id = entry.get("id")
    if not isinstance(entry_id, str) or not entry_id.strip():
        return "needs an id"
    forbid = entry["forbid"]
    terms = forbid if isinstance(forbid, list) else [forbid]
    if not terms or any(not isinstance(t, dict) or not t for t in terms):
        return "forbid must be a map of axis to values, or a list of such maps"
    if form == "hybrid" and any(len(t) != 1 for t in terms):
        return "the forbid of a hybrid entry must name exactly one axis in each map"
    for term in terms:
        for axis, values in term.items():
            if axis not in axes:
                return f"forbid names unknown axis '{axis}'"
            for value in values if isinstance(values, list) else [values]:
                if not isinstance(value, str) or value not in axes[axis]:
                    return f"forbid names unknown value '{value}' of axis '{axis}'"
    return ""


def exclusion_category(entry):
    """The category text of an exclusion and an error message, which is empty when it is valid."""
    category = entry.get("category")
    if category not in CATEGORIES:
        return "", f"category must be one of {', '.join(CATEGORIES)}, got {category!r}"
    if category == "blocked_by_framework":
        needs = entry.get("needs")
        if not isinstance(needs, str) or not needs.strip():
            return "", "blocked_by_framework needs a 'needs' text"
        return f"{category} (needs {needs})", ""
    return category, ""


def counts(items):
    return {
        s: sum(1 for i in items if i.status == s)
        for s in ("bound", "excluded", "default", "gap")
    }


def run(op, root, rev, details, out):
    source = Source(root, rev)
    node_types, skipped, fields, enum_items, errors, category_counts, forms = check(
        source, root, op
    )
    where = f"git revision {rev}" if rev else "the working tree"
    print(
        f"schema coverage of op {op} (node {', '.join(node_types)}), schemas from {where}",
        file=out,
    )
    for item in fields + enum_items:
        if details or item.status == "gap":
            note = f": {item.note}" if item.note else ""
            print(f"{item.status.upper():8} {item.name}{note}", file=out)
        elif item.also_excluded:
            print(
                f"NOTE     {item.name}: bound, but exclusions also lists it",
                file=out,
            )
    if details:
        for name in skipped:
            print(f"SKIPPED  {name}", file=out)
    for error in errors:
        print(f"ERROR    {error}", file=out)
    print(
        f"EXCLUSIONS op={op} "
        + " ".join(f"{c}={n}" for c, n in category_counts.items())
        + " forms: "
        + " ".join(f"{f}={n}" for f, n in forms.items()),
        file=out,
    )
    fc, ec = counts(fields), counts(enum_items)
    print(
        f"SUMMARY op={op} fields: bound={fc['bound']} excluded={fc['excluded']} "
        f"default={fc['default']} gaps={fc['gap']} skipped={len(skipped)}; enum values: "
        f"bound={ec['bound']} excluded={ec['excluded']} gaps={ec['gap']}; errors={len(errors)}",
        file=out,
    )
    return 1 if fc["gap"] or ec["gap"] or errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--op", required=True, help="operation, for example sdpa_fwd")
    parser.add_argument("--rev", help="read the .fbs files from this git revision")
    parser.add_argument(
        "--details", action="store_true", help="print every field and value"
    )
    parser.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        return run(args.op, args.root, args.rev, args.details, sys.stdout)
    except UsageError as e:
        print(f"schema_coverage: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
