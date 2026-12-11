# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Operations for `jitkc-tools run`: what a kernel computes, its references and its tolerance classes.

A descriptor's "op" names an operation and binds the kernel's params, struct fields and knobs to the operation's
roles. Operations live in the library, one JSON file per operation in ops/ (jitkc's root; directories on
$JITKC_OPS are searched first), with their references in jitkc_run/refs.py:

  {"schema": "jitkc.op/v0", "name": "rmsnorm", "doc": "...",
   "scalars": {"rows": "int", "cols": "int", "eps": "float"},          role -> int | float | bool
   "tensors": {"x": {"dims": ["rows", "cols"], "io": "in", "init": ["uniform", -1, 1]},
               "y": {"dims": ["rows", "cols"], "io": "out", "class": "norm", "reduction": "cols", "when": "1"}},
   "derive": {"P": "(H + 2 * pad_h - R) // stride_h + 1"},             roles computed when the problem omits them
   "flops": "3 * rows * cols",                                         for TFLOP/s in the timing record
   "smoke": {"rows": 64, "cols": 4096, "eps": 1e-6},                   the problem when none is given; a list:
                                                                       the first one the kernel computes
   "reference": "refs.rmsnorm", "torch_reference": "refs.rmsnorm_torch"}

Tensor dims are in the operation's logical axis order; "layout" (optional) is the default memory order of those
axes, outermost first (a channels-last conv input [N, C, H, W] has layout [0, 2, 3, 1]), used for kernel stride
params the problem leaves open. "io": in | out | inout; outputs carry their tolerance class
(kb/policy/tolerances.json), the reduction length that scales it, and "when" (outputs compared only when it holds).
"init" is the input range: uniform lo hi | normal sd | int lo hi | const v (default uniform -1 1, int 0 2).
Expressions in an operation are Python arithmetic over role names (jitkc_run.expr).

An operation not in the library is defined by a run file: <kernel>.run.py beside the descriptor (or
<op>.py / <kernel>.run.py in a directory on $JITKC_RUN_SPECS) with OPERATION = {the same fields} and its reference
functions, named by "reference" / "torch_reference" (bare names are the run file's own functions).

A run file without OPERATION is a kernel run spec, for a descriptor without "op": the operation is the kernel
itself, its roles the kernel's own names (TENSORS shapes packed in memory order, DERIVED over problem and knobs,
PROBLEM, HOOKS, OP / OUTPUTS, REDUCTION, INIT, FLOPS, reference(t, p, k), torch_reference(t, p, k, torch)).
--tensors / --derive / --op build one on the command line.
"""
import ast
import importlib.util
import json
import os
import sys
import types

from . import expr, refs

HERE = os.path.dirname(os.path.abspath(__file__))
B_ROOT = os.path.dirname(os.path.dirname(HERE))
LIBRARY = os.path.join(B_ROOT, "ops")
SCHEMA = "jitkc.op/v0"
SUFFIX = ".run.py"
TOP_KEYS = {
    "schema",
    "name",
    "doc",
    "scalars",
    "tensors",
    "derive",
    "flops",
    "smoke",
    "reference",
    "torch_reference",
}
TENSOR_KEYS = {"dims", "layout", "io", "class", "reduction", "when", "init", "doc"}


class OpError(ValueError):
    pass


class Operation:
    """One operation. `legacy`: a kernel run spec (roles are the kernel's names; reference(t, p, k))."""

    def __init__(self, name, path=None):
        self.name, self.path = name, path
        self.doc = ""
        self.scalars = {}
        self.tensors = {}
        self.derive = {}
        self.flops = None
        self.smoke = {}
        self.smokes = [{}]
        self.reference = None
        self.torch_reference = None
        self.legacy = False
        self.hooks = {}
        self.module = None

    @property
    def has_cpu(self):
        return callable(self.reference)

    @property
    def has_torch(self):
        return callable(self.torch_reference)

    def outputs(self, env):
        """{role: tolerance class} of the outputs compared for this problem."""
        out = {}
        for r, t in self.tensors.items():
            if t.get("io") not in ("out", "inout"):
                continue
            when = t.get("when")
            if when is not None and not expr.evaluate(when, env):
                continue
            out[r] = t.get("class")
        return out


def _resolve_fn(ref, module, what, where):
    if ref is None:
        return None
    if not isinstance(ref, str):
        raise OpError("%s: %s must be a function name" % (where, what))
    if ref.startswith("refs."):
        fn = getattr(refs, ref[5:], None)
    else:
        fn = getattr(module, ref, None) if module else None
    if not callable(fn):
        raise OpError("%s: %s %r is not a function" % (where, what, ref))
    return fn


def from_dict(d, path, module=None):
    """An Operation from its JSON fields (validated)."""
    where = path or "operation"
    if not isinstance(d, dict):
        raise OpError("%s: an operation is a JSON object" % where)
    unknown = sorted(set(d) - TOP_KEYS)
    if unknown:
        raise OpError("%s: unknown key(s) %s" % (where, ", ".join(unknown)))
    if d.get("schema", SCHEMA) != SCHEMA:
        raise OpError("%s: schema must be %r" % (where, SCHEMA))
    if not isinstance(d.get("name"), str) or not d["name"].isidentifier():
        raise OpError("%s: needs a name (an identifier)" % where)
    op = Operation(d["name"], path)
    op.module = module
    op.doc = d.get("doc", "")
    op.scalars = dict(d.get("scalars", {}))
    for n, ty in op.scalars.items():
        if ty not in ("int", "float", "bool"):
            raise OpError("%s: scalar %r type must be int, float or bool" % (where, n))
    for r, t in d.get("tensors", {}).items():
        unknown = sorted(set(t) - TENSOR_KEYS)
        if unknown:
            raise OpError(
                "%s: tensor %r: unknown key(s) %s" % (where, r, ", ".join(unknown))
            )
        if r in op.scalars:
            raise OpError("%s: %r is both a scalar and a tensor role" % (where, r))
        dims = t.get("dims")
        if not isinstance(dims, list) or not dims:
            raise OpError("%s: tensor %r needs dims" % (where, r))
        lay = t.get("layout")
        if lay is not None and sorted(lay) != list(range(len(dims))):
            raise OpError(
                "%s: tensor %r layout must be a permutation of its %d axes"
                % (where, r, len(dims))
            )
        if t.get("io", "in") not in ("in", "out", "inout"):
            raise OpError("%s: tensor %r io must be in, out or inout" % (where, r))
        op.tensors[r] = dict(t, io=t.get("io", "in"))
    op.derive = dict(d.get("derive", {}))
    op.flops = d.get("flops")
    smoke = d.get("smoke", {})
    op.smokes = [dict(x) for x in (smoke if isinstance(smoke, list) else [smoke])]
    op.smoke = op.smokes[0] if op.smokes else {}
    names = set(op.scalars)
    for text in (
        [e for t in op.tensors.values() for e in t["dims"]]
        + list(op.derive.values())
        + [
            t[k]
            for t in op.tensors.values()
            for k in ("reduction", "when")
            if isinstance(t.get(k), str)
        ]
        + ([op.flops] if isinstance(op.flops, str) else [])
    ):
        try:
            missing = expr.names(text) - names
        except SyntaxError as e:
            raise OpError("%s: bad expression %r: %s" % (where, text, e.msg))
        if missing:
            raise OpError(
                "%s: expression %r reads unknown role(s) %s"
                % (where, text, ", ".join(sorted(missing)))
            )
    for sm in op.smokes:
        bad = sorted(set(sm) - names)
        if bad:
            raise OpError(
                "%s: smoke problem sets unknown role(s) %s" % (where, ", ".join(bad))
            )
    op.reference = _resolve_fn(d.get("reference"), module, "reference", where)
    op.torch_reference = _resolve_fn(
        d.get("torch_reference"), module, "torch_reference", where
    )
    return op


def library_dirs():
    return [x for x in os.environ.get("JITKC_OPS", "").split(os.pathsep) if x] + [
        LIBRARY
    ]


def library():
    """{name: path} of every operation in the library ($JITKC_OPS first)."""
    out = {}
    for d in reversed(library_dirs()):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if f.endswith(".json"):
                    out[f[:-5]] = os.path.join(d, f)
    return out


def load_library_op(name):
    path = library().get(name)
    if not path:
        return None
    d = json.load(open(path))
    if d.get("name") != name:
        raise OpError(
            "%s: names operation %r (file name says %r)" % (path, d.get("name"), name)
        )
    return from_dict(d, path)


def spec_dirs():
    return [d for d in os.environ.get("JITKC_RUN_SPECS", "").split(os.pathsep) if d]


def find_run_file(names, desc_dir=None):
    """$JITKC_RUN_SPECS first (<name>.run.py or <name>.py for each name), then <name>.run.py beside the descriptor."""
    for d in spec_dirs():
        for n in names:
            for f in (n + SUFFIX, n + ".py"):
                p = os.path.join(d, f)
                if os.path.exists(p):
                    return p
    if desc_dir:
        for n in names:
            p = os.path.join(desc_dir, n + SUFFIX)
            if os.path.exists(p):
                return p
    return None


def _exec(path):
    s = importlib.util.spec_from_file_location(
        "jitkc_run_run_" + os.path.basename(path).split(".")[0], path
    )
    mod = importlib.util.module_from_spec(s)
    # No __pycache__ beside the kernel: run files live in kernel directories.
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        s.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = dont_write
    mod.__file__ = path
    return mod


def _shape_exprs(text):
    """'rows, cols' or ['rows', 'cols'] -> ['rows', 'cols']."""
    if isinstance(text, (list, tuple)):
        return [str(t) for t in text]
    tree = ast.parse("(" + str(text) + ",)", mode="eval").body
    return [ast.unparse(e) for e in tree.elts]


def from_kernel_spec(name, mod, path):
    """A kernel run spec (module or namespace with TENSORS, ...) as an Operation over the kernel's names."""
    op = Operation(name, path)
    op.legacy = True
    op.module = mod
    g = lambda a, dflt: getattr(mod, a, dflt)  # noqa: E731
    outputs = g("OUTPUTS", None) or {}
    red = g("REDUCTION", None)
    for n, shape in g("TENSORS", {}).items():
        t = {"dims": _shape_exprs(shape), "io": None}
        if n in g("INIT", {}):
            t["init"] = list(g("INIT", {})[n])
        t["class"] = outputs.get(n) or g("OP", None)
        t["reduction"] = red.get(n) if isinstance(red, dict) else red
        t["listed"] = n in outputs
        op.tensors[n] = t
    op.outputs_listed = bool(outputs)
    op.derive = dict(g("DERIVED", {}))
    op.smoke = dict(g("PROBLEM", {}))
    op.smokes = [op.smoke]
    op.flops = g("FLOPS", None)
    op.hooks = dict(g("HOOKS", {}))
    op.default_class = g("OP", None)
    op.reference = g("reference", None) if callable(g("reference", None)) else None
    op.torch_reference = (
        g("torch_reference", None) if callable(g("torch_reference", None)) else None
    )
    return op


def load_run_file(path, desc_name):
    """The Operation a run file defines: OPERATION (an operation) or a kernel run spec."""
    mod = _exec(path)
    if hasattr(mod, "OPERATION"):
        return from_dict(mod.OPERATION, path, mod)
    return from_kernel_spec(desc_name, mod, path)


def resolve(
    desc_name, op_name, desc_dir, tensors=None, derive=None, op_class=None, init=None
):
    """The operation for a kernel: (Operation or None, bound).

    bound: the descriptor's "op" names it (library first, then a run file defining it). Otherwise a run file
    beside the descriptor (or on $JITKC_RUN_SPECS) gives a kernel run spec or an operation over the kernel's names,
    and --tensors / --derive / --op / --init extend or build one."""
    if op_name:
        op = load_library_op(op_name)
        if op is None:
            path = find_run_file([op_name, desc_name], desc_dir)
            if not path:
                raise OpError(
                    "operation %r is neither in the library (%s) nor defined by a run file (%s%s beside the "
                    "descriptor or on $JITKC_RUN_SPECS)"
                    % (op_name, ", ".join(library_dirs()), desc_name, SUFFIX)
                )
            op = load_run_file(path, desc_name)
            if op.legacy or op.name != op_name:
                raise OpError(
                    "%s: must define OPERATION %r (the descriptor's op)"
                    % (path, op_name)
                )
        if tensors or derive:
            raise OpError(
                "--tensors / --derive apply to a kernel without an operation; this one computes %r"
                % op_name
            )
        return op, True
    path = find_run_file([desc_name], desc_dir)
    if path:
        op = load_run_file(path, desc_name)
    elif tensors or derive or op_class:
        op = from_kernel_spec(desc_name, types.SimpleNamespace(), None)
    else:
        return None, False
    if op.legacy and (tensors or derive or op_class or init):
        ns = types.SimpleNamespace(
            TENSORS=dict(
                {n: t["dims"] for n, t in op.tensors.items()}, **(tensors or {})
            ),
            DERIVED=dict(op.derive, **(derive or {})),
            OP=op_class or op.default_class,
            OUTPUTS={n: t["class"] for n, t in op.tensors.items() if t.get("listed")}
            or None,
            PROBLEM=op.smoke,
            INIT=dict(
                {n: t["init"] for n, t in op.tensors.items() if "init" in t},
                **(init or {})
            ),
            REDUCTION=next(
                (t["reduction"] for t in op.tensors.values() if t.get("reduction")),
                None,
            ),
            HOOKS=op.hooks,
            FLOPS=op.flops,
            reference=op.reference,
            torch_reference=op.torch_reference,
        )
        op = from_kernel_spec(desc_name, ns, op.path)
    return op, False


def run_files_under(roots):
    """{descriptor path: run file} for every descriptor under `roots` with a <name>.run.py beside it."""
    out = {}
    for root in roots:
        for d, _, files in os.walk(root):
            for f in files:
                if f.endswith(".jitkcd.json"):
                    stem = f[: -len(".jitkcd.json")]
                    if stem + SUFFIX in files:
                        out[os.path.join(d, f)] = os.path.join(d, stem + SUFFIX)
    return dict(sorted(out.items()))


def runnable_under(roots):
    """Descriptors under `roots` that jitkc-tools run can check: those naming an operation, and those with a run file."""
    out = set(run_files_under(roots))
    for root in roots:
        for d, _, files in os.walk(root):
            for f in files:
                if f.endswith(".jitkcd.json"):
                    p = os.path.join(d, f)
                    try:
                        if "op" in json.load(open(p)):
                            out.add(p)
                    except ValueError:
                        pass
    return sorted(out)
