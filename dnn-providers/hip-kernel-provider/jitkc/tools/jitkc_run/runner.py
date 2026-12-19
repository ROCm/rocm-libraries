# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""`jitkc-tools run`: launch, check and time one variant, driven by the descriptor and the operation it names.

Phases (record["phase"] says how far a run got):
  validate  descriptor, knob names and domains, constraints, the operation and its binding (problem roles ->
            kernel args, knobs the problem sets), tensors (the descriptor's against the operation's),
            applicability, fusion request, oracle availability. No compile, no GPU.
  compile   candidate (and reference variant); kernargs and launch dims bound with placeholder
            pointers, so launch-time failures surface here. Still no GPU.
  inputs    seeded inputs and the CPU / torch reference, computed before the GPU lock.
  gpu       under the GPU lock: allocate, upload, launch, download, time (interleaved, warm).
  check     after the lock is released: compare against the oracle with the policy tolerance.
Everything that can fail without a GPU fails before the lock is taken.
"""
import json
import math
import os
import shlex
import shutil
import statistics
import sys
import time

import numpy as np

from . import capi, dtypes, expr, fusion as fz, ops as opsmod, oracle
from .lock import GpuLock

SCHEMA = "jitkc.run/v0"


class RunError(RuntimeError):
    """status: the C API status name ("unsupported" is a decline) when a C API call failed, else None."""

    def __init__(self, phase, stage, message, status=None):
        self.phase, self.stage, self.message, self.status = (
            phase,
            stage,
            message,
            status,
        )
        super().__init__("%s/%s: %s" % (phase, stage, message))


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return str(v)
    return v


def target_runs_on(target, arch):
    """Can a code object for `target` run on device `arch`?"""
    if not arch:
        return True
    if target == arch:
        return True
    if target.endswith("-generic"):
        fam = target[: -len("-generic")]
        if fam == "gfx9-4":
            return arch in ("gfx942", "gfx950")
        if fam == "gfx10-3":
            return arch.startswith("gfx103")
        if fam == "gfx10-1":
            return arch.startswith("gfx101")
        return arch.startswith(fam) and len(arch) == len(fam) + 2
    return False


# --------------------------------------------------------------------------------------------- tensors
_packed = opsmod.packed_strides


def _live(t):
    """Extents and strides, with the stride of an axis of extent 1 (never stepped) ignored."""
    return (
        list(t["dims"]),
        [0 if d == 1 else s for d, s in zip(t["dims"], t["strides"])],
    )


def _storage(t):
    """Elements a tensor spans: 1 + sum((extent - 1) * stride), or 0 when an extent is 0."""
    if any(d == 0 for d in t["dims"]):
        return 0
    return 1 + sum((d - 1) * s for d, s in zip(t["dims"], t["strides"]))


def _expand(template, knobs):
    """A param type with ${knob} references replaced by the knob values."""
    for k, v in knobs.items():
        template = template.replace("${%s}" % k, str(v))
    return template


# --------------------------------------------------------------------------------------------- plan
class Plan:
    """Everything resolved before any GPU work."""

    def __init__(self, a):
        self.a = a
        self.record = {
            "schema": SCHEMA,
            "ok": False,
            "phase": "validate",
            "descriptor": os.path.abspath(a.descriptor),
            "target": a.target,
            "seed": a.seed,
        }

    # ---- validate
    def validate(self):
        a, r = self.a, self.record
        if not os.path.exists(a.descriptor):
            raise RunError(
                "validate", "descriptor", "no such descriptor: %s" % a.descriptor
            )
        self.desc = json.load(open(a.descriptor))
        try:
            self.api = capi.Api(a.build)
        except (capi.JitkcError, OSError) as e:
            raise RunError("validate", "setup", str(e))
        r["compiler"] = {"library": self.api.path, "build_id": self.api.build_id()}
        if self.api.target_facts(a.target) is None:
            raise RunError(
                "validate", "target", "jitkc does not support target %r" % a.target
            )
        try:
            self.kern = self.api.load(a.descriptor)
        except capi.JitkcError as e:
            raise RunError("validate", e.stage, e.message, e.status)
        self.name = self.kern.schema["name"]
        r["kernel"] = self.name
        schema_knobs = {k["name"]: k for k in self.kern.schema["knobs"]}
        unknown = sorted(set(a.knobs) - set(schema_knobs))
        if unknown:
            raise RunError(
                "validate",
                "knobs",
                "unknown knob(s) %s; %s has: %s"
                % (
                    ", ".join(unknown),
                    self.name,
                    ", ".join(
                        "%s %s" % (n, k.get("values")) for n, k in schema_knobs.items()
                    ),
                ),
            )
        params = self.kern.schema["params"]
        self.ptr_params = [p for p in params if dtypes.pointee(p["type"])]
        self.val_names = (
            []
        )  # every runtime scalar: scalar params (host-only included) and struct fields
        for p in params:
            if dtypes.pointee(p["type"]):
                continue
            if p.get("fields"):
                self.val_names += [f["name"] for f in p["fields"]]
            else:
                self.val_names.append(p["name"])
        self.ptypes = {p["name"]: p["type"] for p in params}
        for p in params:
            for f in p.get("fields", []):
                self.ptypes[f["name"]] = f["type"]
        op_decl = self.kern.schema.get("op")
        try:
            self.op, self.bound = opsmod.resolve(
                self.name,
                op_decl["name"] if op_decl else None,
                os.path.dirname(os.path.abspath(a.descriptor)),
                a.tensors,
                a.derive,
                a.op,
            )
        except (opsmod.OpError, SyntaxError) as e:
            raise RunError("validate", "operation", str(e))
        if self.op is None:
            self.op = opsmod.Operation(
                self.name
            )  # the kernel's own tensors; no reference
        r["operation"] = {
            "name": self.op.name,
            "source": self.op.path,
            "bound": self.bound,
        }
        # The smoke problems in order (the caller's values on top): the first one this kernel computes.
        first_error = None
        for smoke in self.op.smokes if self.bound else [self.op.smoke]:
            try:
                self._validate_problem(smoke, op_decl, schema_knobs)
                break
            except RunError as e:
                if not self.bound or e.stage not in (
                    "operation",
                    "problem",
                    "applicability",
                    "tensors",
                ):
                    raise
                first_error = first_error or e
        else:
            raise first_error
        self.outputs = self._outputs()
        self.check_kind = self._oracle_kind()
        r["oracle"] = {"kind": self.check_kind}
        if self.check_kind in ("cpu", "torch") and any(
            c is None for c in self.outputs.values()
        ):
            raise RunError(
                "validate",
                "oracle",
                "the operation gives no tolerance class for every output (class / OP / OUTPUTS)",
            )
        return self

    def _validate_problem(self, smoke, op_decl, schema_knobs):
        a, r = self.a, self.record
        knobs = dict(a.knobs)
        if self.bound:
            knobs = self._problem_from(smoke, op_decl, schema_knobs, knobs)
        else:
            self.roles = dict(smoke)
            self.roles.update(a.problem)
        try:
            self.kn = self.kern.knobs(knobs)
            self.kern.check(self.kn, a.target)
        except capi.JitkcError as e:
            raise RunError("validate", e.stage, e.message, e.status)
        self.knobs = {
            n: knobs.get(n, k.get("default")) for n, k in schema_knobs.items()
        }
        r["knobs"] = self.knobs
        if self.bound:
            self._args_from_op()
        else:
            self._args_from_kernel_names()
        self._tensors()
        missing = [n for n in self.val_names if self.scalars.get(n) is None]
        # fusion request
        self.fusion = None
        if a.fusion:
            self.fusion = (
                a.fusion if isinstance(a.fusion, dict) else json.loads(a.fusion)
            )
            missing += [n for n in fz.scalar_params(self.fusion) if n not in self.env]
        if missing:
            raise RunError(
                "validate",
                "problem",
                "no value for param(s) %s: pass them in --problem%s"
                % (
                    ", ".join(missing),
                    (
                        " (the operation %s binds no value to them)" % self.op.name
                        if self.bound
                        else ""
                    ),
                ),
            )
        self.env.update(self.scalars)
        r["problem"] = {k: self.roles[k] for k in sorted(self.roles)}
        r["args"] = {k: self.scalars[k] for k in self.val_names}
        try:
            self.kern.check_args(self.kn, a.target, self.scalars)
        except capi.JitkcError as e:
            raise RunError("validate", e.stage, e.message, e.status)

    def _problem_from(self, smoke, op_decl, schema_knobs, knobs):
        """Roles: the smoke problem, the caller's values, knobs the caller set that bind a role, then derived roles.
        Returns the knobs with those the problem determines (op.bind on a knob) filled in.
        """
        a, op = self.a, self.op
        given = {
            k: v for k, v in a.problem.items() if k in op.scalars and v is not None
        }
        self.overrides = {k: v for k, v in a.problem.items() if k not in op.scalars}
        roles = dict(smoke)
        roles.update(given)
        bind = op_decl.get("bind", {})
        fixed = set(given)
        for kname, text in bind.items():
            if (
                kname in schema_knobs
                and kname in a.knobs
                and text in op.scalars
                and text not in given
            ):
                roles[text] = a.knobs[kname]
                fixed.add(text)
        # A required equality of two roles carries a fixed value over a smoke default ("stride_w == stride_h"
        # after the caller set the stride knob), so the smoke problem yields to what the caller chose.
        pairs = [
            r.split("==") for r in op_decl.get("require", []) if r.count("==") == 1
        ]
        pairs = [(x.strip(), y.strip()) for x, y in pairs]
        pairs = [(x, y) for x, y in pairs if x in op.scalars and y in op.scalars]
        changed = True
        while changed:
            changed = False
            for x, y in pairs + [(y, x) for x, y in pairs]:
                if x in fixed and y not in fixed and x in roles:
                    roles[y] = roles[x]
                    fixed.add(y)
                    changed = True
        try:
            roles = op.complete(roles)
        except expr.ExprError as x:
            raise RunError("validate", "problem", "operation %s: %s" % (op.name, x))
        except opsmod.OpError as x:
            raise RunError("validate", "problem", str(x))
        for k, v in a.problem.items():
            if k in op.scalars and v is None:
                roles.pop(k, None)
        missing = sorted(n for n in op.scalars if roles.get(n) is None)
        if missing:
            raise RunError(
                "validate",
                "problem",
                "no value for role(s) %s of %s: pass them in --problem"
                % (", ".join(missing), op.name),
            )
        for n, ty in op.scalars.items():
            if ty == "int" and isinstance(roles[n], float) and roles[n].is_integer():
                roles[n] = int(roles[n])
        self.roles = roles
        self.env = dict(roles)
        try:
            first = self.kern.bind_op(roles, None, a.target)
        except capi.JitkcError as e:
            raise RunError("validate", "operation", e.message)
        knobs = dict(knobs)
        for kname in schema_knobs:
            v = first.get(kname)
            if v is None:
                continue
            if kname in a.knobs and a.knobs[kname] != v:
                raise RunError(
                    "validate",
                    "operation",
                    "knob %s = %s, but this %s problem needs %s = %s (op.bind %r)"
                    % (
                        kname,
                        json.dumps(a.knobs[kname]),
                        op.name,
                        kname,
                        json.dumps(v),
                        bind.get(kname),
                    ),
                )
            knobs[kname] = v
        return knobs

    def _args_from_op(self):
        try:
            values = self.kern.bind_op(self.roles, self.kn, self.a.target)
        except capi.JitkcError as e:
            raise RunError("validate", "operation", e.message)
        self.scalars = {n: values.get(n) for n in self.val_names}
        for k, v in self.overrides.items():
            if k in self.scalars:
                self.scalars[k] = v
            else:
                self.env[k] = v  # e.g. a fusion request's scalar
        self.ptr_role = {}
        for p in self.ptr_params:
            role = values.get(p["name"])
            if role not in self.op.tensors:
                raise RunError(
                    "validate",
                    "operation",
                    "pointer param %s reads %r, which is not a tensor of %s (%s)"
                    % (p["name"], role, self.op.name, ", ".join(self.op.tensors)),
                )
            self.ptr_role[p["name"]] = role
        self.env.update(self.knobs)
        self.env.update(self.roles)

    def _args_from_kernel_names(self):
        """No operation binding: the problem is in the kernel's own names; DERIVED (a kernel run spec) fills the rest."""
        env = dict(self.knobs)
        env.update(self.roles)
        for n, e in self.op.derive.items():
            if n not in self.roles:
                try:
                    env[n] = expr.evaluate(e, env)
                except expr.ExprError as x:
                    raise RunError("validate", "problem", str(x))
        self.env = env
        self.scalars = {n: env.get(n) for n in self.val_names}
        self.ptr_role = {p["name"]: p["name"] for p in self.ptr_params}
        keep = list(self.roles) + list(self.op.derive) + list(self.op.scalars)
        self.roles = {k: env[k] for k in keep if k in env}

    def _tensors(self):
        """Each tensor role's extents and element strides (logical axes), element type and direction.

        A pointer param with a descriptor tensor gives them in kernel terms; strides that are a bare scalar param
        with no value take the operation's default layout (packed). With an operation the kernel's dims must match
        the operation's for this problem. A role no param describes takes the operation's dims and layout; a kernel
        run spec's tensors are packed in the order given."""
        sch = {p["name"]: p for p in self.kern.schema["params"]}
        self.tensors = {}
        role_dims = {}
        for role, t in self.op.tensors.items():
            try:
                role_dims[role] = [int(expr.evaluate(e, self.env)) for e in t["dims"]]
            except expr.ExprError as x:
                if self.bound:
                    raise RunError(
                        "validate",
                        "tensors",
                        "operation %s tensor %s: %s" % (self.op.name, role, x),
                    )
        known = {n: v for n, v in self.scalars.items() if v is not None}
        res = self._resolve(known)
        assigned = {}
        # A param bound through an expression (LSE: write_lse != 0 ? "lse" : "o") stands in for a role its view does
        # not fit when the problem does not use its own: its view describes nothing, and its stride params take the
        # packed strides of its own dims.
        bind = (self.kern.schema.get("op") or {}).get("bind", {})
        self.stand_ins = set()
        for p in self.ptr_params:
            n, role = p["name"], self.ptr_role[p["name"]]
            kt = res["tensors"].get(n)
            if kt is None or (self.op.legacy and n in self.op.tensors):
                continue
            if any(d is None for d in kt["dims"]):
                raise RunError(
                    "validate",
                    "tensors",
                    "tensor of %s: a dim names a param with no value (%s)"
                    % (n, sch[n]["tensor"]["dims"]),
                )
            text = bind.get(n, n)
            if (
                self.bound
                and not str(text).isidentifier()
                and role_dims.get(role) != kt["dims"]
            ):
                self.stand_ins.add(n)
                packed = _packed(kt["dims"])
            else:
                packed = self._role_strides(role, role_dims.get(role, kt["dims"]))
            texts = sch[n]["tensor"].get("strides", [])
            for i, s in enumerate(kt["strides"]):
                if s is None:
                    name = texts[i] if i < len(texts) else None
                    if name not in self.scalars or self.scalars.get(name) is not None:
                        raise RunError(
                            "validate",
                            "tensors",
                            "tensor of %s: stride %r names a param with no value"
                            % (n, name),
                        )
                    if assigned.get(name, packed[i]) != packed[i]:
                        raise RunError(
                            "validate",
                            "tensors",
                            "stride param %s would need both %s and %s"
                            % (name, assigned[name], packed[i]),
                        )
                    assigned[name] = packed[i]
        if assigned:
            self.scalars.update(assigned)
            known.update(assigned)
            res = self._resolve(known)
        # Pointer params with a descriptor tensor describe their role; the others read a role described by
        # another param, or take the operation's dims and layout.
        described = lambda n: (  # noqa: E731
            res["tensors"].get(n) is not None
            and not (self.op.legacy and n in self.op.tensors)
            and n not in self.stand_ins
        )
        for p in sorted(self.ptr_params, key=lambda p: not described(p["name"])):
            n, role = p["name"], self.ptr_role[p["name"]]
            ty = dtypes.pointee(_expand(p["type"], self.knobs))
            if described(n):
                kt = res["tensors"][n]
                if self.bound and role in role_dims and kt["dims"] != role_dims[role]:
                    raise RunError(
                        "validate",
                        "tensors",
                        "%s addresses %s %s as %s, but this %s problem has %s %s"
                        % (
                            self.name,
                            role,
                            sch[n]["tensor"]["dims"],
                            kt["dims"],
                            self.op.name,
                            role,
                            role_dims[role],
                        ),
                    )
                cand = {
                    "dims": kt["dims"],
                    "strides": kt["strides"],
                    "type": ty,
                    "io": self._io(role, p),
                    "param": n,
                }
                want = self.op.strides(role, self.roles) if self.bound else None
                if want is not None and _live(cand) != _live(
                    {"dims": kt["dims"], "strides": want}
                ):
                    raise RunError(
                        "validate",
                        "tensors",
                        "%s addresses %s with strides %s, but this %s problem has %s strides %s"
                        % (self.name, role, kt["strides"], self.op.name, role, want),
                    )
                prev = self.tensors.get(role)
                if prev is not None and _live(prev) != _live(cand):
                    raise RunError(
                        "validate",
                        "tensors",
                        "%s and %s read %s with different extents or strides"
                        % (prev["param"], n, role),
                    )
                self.tensors.setdefault(role, cand)
            elif role not in self.tensors:
                if role not in role_dims:
                    raise RunError(
                        "validate",
                        "tensors",
                        "no shape for pointer param %r: give it a tensor in the descriptor, an operation, or "
                        '--tensors \'{"%s": "..."}\'' % (n, n),
                    )
                self.tensors[role] = {
                    "dims": role_dims[role],
                    "strides": self._role_strides(role, role_dims[role]),
                    "type": ty,
                    "io": self._io(role, p),
                    "param": n,
                }
        # tensors in the order of the params that read them (inputs are drawn in this order)
        order = []
        for p in self.ptr_params:
            if self.ptr_role[p["name"]] not in order:
                order.append(self.ptr_role[p["name"]])
        self.tensors = {role: self.tensors[role] for role in order}
        r = self.record
        r["tensors"] = {
            role: {"dims": t["dims"], "strides": t["strides"], "type": t["type"]}
            for role, t in self.tensors.items()
        }

    def _role_strides(self, role, dims):
        """A role's element strides: the problem's stride roles (operations with them), else packed in its layout."""
        if self.op.legacy or role not in self.op.tensors:
            return _packed(dims)
        want = self.op.strides(role, self.roles)
        if want is not None:
            return want
        try:
            return _packed(dims, self.op.layout_order(role, self.roles))
        except opsmod.OpError as e:
            raise RunError("validate", "tensors", str(e))

    def _resolve(self, known):
        try:
            return self.kern.resolve(self.kn, self.a.target, known)
        except capi.JitkcError as e:
            raise RunError("validate", e.stage, e.message, e.status)

    def _io(self, role, p):
        io = self.op.tensors.get(role, {}).get("io")
        if io:
            return io
        return "out" if p.get("writeonly") else "in" if p.get("readonly") else "inout"

    def _outputs(self):
        if self.op.legacy:
            outs = {
                n: t["class"] for n, t in self.op.tensors.items() if t.get("listed")
            }
            if not outs:
                outs = {
                    role: None for role, t in self.tensors.items() if t["io"] != "in"
                }
            default = getattr(self.op, "default_class", None)
            return {
                n: (c or (self.op.tensors.get(n, {}).get("class")) or default)
                for n, c in outs.items()
            }
        if not self.op.tensors:
            return {
                role: self.a.op for role, t in self.tensors.items() if t["io"] != "in"
            }
        try:
            return self.op.outputs(self.env)
        except expr.ExprError as x:
            raise RunError("validate", "oracle", str(x))

    def _oracle_kind(self):
        c = self.a.check
        what = (
            "operation %s" % self.op.name
            if self.bound
            else "%s (no operation)" % self.name
        )
        if c == "auto":
            if self.op.has_cpu:
                return "cpu"
            if self.op.has_torch and _torch_available():
                return "torch"
            raise RunError(
                "validate",
                "oracle",
                "no reference for %s: name an operation in the descriptor (op), or use "
                "--check variant:'{knobs}' / --check artifact:PREFIX / --check none"
                % what,
            )
        if c == "cpu" and not self.op.has_cpu:
            raise RunError("validate", "oracle", "%s has no reference" % what)
        if c == "torch":
            if not self.op.has_torch:
                raise RunError("validate", "oracle", "%s has no torch reference" % what)
            if not _torch_available():
                raise RunError(
                    "validate", "oracle", "torch is not importable in this interpreter"
                )
        if c.startswith("variant:"):
            self.ref_knobs = dict(self.knobs, **json.loads(c[len("variant:") :]))
            return "variant"
        if c.startswith("artifact:"):
            self.ref_prefix = c[len("artifact:") :]
            for ext in (".co", ".json"):
                if not os.path.exists(self.ref_prefix + ext):
                    raise RunError(
                        "validate",
                        "oracle",
                        "no %s%s (write it with jitkc compile -o PREFIX)"
                        % (self.ref_prefix, ext),
                    )
            return "artifact"
        if c not in ("cpu", "torch", "none"):
            raise RunError("validate", "oracle", "unknown --check %r" % c)
        return c

    # ---- compile
    def compile(self):
        a, r = self.a, self.record
        r["phase"] = "compile"
        fjson = json.dumps(self.fusion) if self.fusion else None
        t0 = time.monotonic()
        try:
            self.art = self.kern.compile(
                self.kn, a.target, fjson, emit=("isa",) if a.emit_isa else ()
            )
        except capi.JitkcError as e:
            raise RunError("compile", e.stage, e.message, e.status)
        r["compile_ms"] = round((time.monotonic() - t0) * 1e3, 1)
        r["key"] = self.art.key
        r["resources"] = self.art.meta.get("resources")
        if self.art.meta.get("warnings"):
            r["warnings"] = self.art.meta["warnings"]
        self.types = {p["name"]: p["type"] for p in self.art.meta["params"]}
        for p in self.ptr_params:
            if dtypes.pointee(self.types[p["name"]]) is None:
                raise RunError(
                    "compile",
                    "params",
                    "param %s is not a pointer in the artifact" % p["name"],
                )
            t = self.tensors[self.ptr_role[p["name"]]]
            if t.get("param") == p["name"] or t.get("type") is None:
                t["type"] = dtypes.pointee(self.types[p["name"]])
        # fusion-added pointer params: sized from the hook coordinates
        self.hooks = {h["name"]: h for h in self.art.meta.get("hooks", [])}
        self.fusion_ptrs = {}
        if self.fusion:
            self.hook_coords = {}
            for hname in self.fusion.get("hooks", {}):
                if hname in self.hooks:
                    self.hook_coords[hname] = self._coords(hname)
            try:
                sizes = fz.operand_sizes(self.fusion, self.hook_coords, self.env)
            except (fz.FusionError, KeyError) as x:
                raise RunError("compile", "fusion", str(x))
            for n, ty in fz.tensor_params(self.fusion).items():
                if n in self.tensors:
                    raise RunError(
                        "compile",
                        "fusion",
                        "fusion param %s has the name of a tensor of %s"
                        % (n, self.op.name),
                    )
                size = sizes.get(n, 1)
                self.tensors[n] = {
                    "dims": [size],
                    "strides": [1],
                    "type": ty,
                    "io": "in",
                    "param": n,
                }
                self.fusion_ptrs[n] = n
        self.ref_art = None
        if self.check_kind == "variant":
            try:
                kn = self.kern.knobs(self.ref_knobs)
                self.kern.check(kn, a.target)
                self.ref_art = self.kern.compile(kn, a.target, fjson)
            except capi.JitkcError as e:
                raise RunError("compile", "reference_variant:" + e.stage, e.message)
            r["oracle"]["reference_knobs"] = self.ref_knobs
            r["oracle"]["reference_key"] = self.ref_art.key
        elif self.check_kind == "artifact":
            try:
                self.ref_art = capi.Artifact.from_files(self.api, self.ref_prefix)
            except capi.JitkcError as e:
                raise RunError("compile", "reference_artifact:" + e.stage, e.message)
            r["oracle"]["reference_key"] = self.ref_art.key
        # bind with placeholder pointers: applicability, kernargs and launch dims fail here, not on the GPU
        fake_role = {role: (i + 1) << 24 for i, role in enumerate(self.tensors)}
        fake = self._ptrs(fake_role)
        for art in filter(None, (self.art, self.ref_art)):
            try:
                art.bind(fake, self._all_scalars())
            except capi.JitkcError as e:
                raise RunError("compile", e.stage, e.message, e.status)
        kargs, grid, block, lds = self.art.bind(fake, self._all_scalars())
        r["launch"] = {"grid": list(grid), "workgroup": list(block), "dynamic_lds": lds}
        if a.dry_run:
            # the packed kernel arguments, with each tensor's placeholder pointer
            r["kernargs"] = {"hex": kargs.hex(), "pointers": fake_role}
        r["bytes"] = int(sum(self._nbytes(role) for role in self.tensors))
        if a.max_bytes and r["bytes"] > a.max_bytes:
            raise RunError(
                "compile",
                "memory",
                "problem needs %d bytes of device memory (> --max-bytes %d)"
                % (r["bytes"], a.max_bytes),
            )
        return self

    def _ptrs(self, by_role):
        """Kernel pointer args from per-role buffers."""
        out = {p["name"]: by_role[self.ptr_role[p["name"]]] for p in self.ptr_params}
        out.update({n: by_role[n] for n in self.fusion_ptrs})
        return out

    def _all_scalars(self):
        s = dict(self.scalars)
        if self.fusion:
            for n in fz.scalar_params(self.fusion):
                s[n] = self.env[n]
        return s

    def _mem_order(self, role):
        """The role's axes outermost first (by stride, logical order breaking ties)."""
        t = self.tensors[role]
        return sorted(range(len(t["dims"])), key=lambda i: -t["strides"][i])

    def _coords(self, hook):
        """Coordinate arrays of a hook over its tensor's index grid, in memory order (outermost first).

        The hook's coords name the tensor's axes outermost first; with fewer coords than axes, the first one is
        the row-major index over the leading axes (a conv output's pixel m = ((n * Z + z) * P + p) * Q + q). A
        kernel run spec's HOOKS give the coordinates as expressions over the axis indices i0, i1, ... instead.
        """
        h = self.hooks[hook]
        role = self.ptr_role.get(h["param"], h["param"])
        t = self.tensors[role]
        order = self._mem_order(role)
        shape = [t["dims"][i] for i in order]
        grid = np.ogrid[tuple(slice(0, d) for d in shape)]
        if self.op.legacy:
            spec_c = self.op.hooks.get(hook)
            if spec_c is None:
                raise RunError(
                    "compile",
                    "fusion",
                    "the run spec of %s gives no coordinates for hook %r (HOOKS)"
                    % (self.name, hook),
                )
            env = dict(self.env, **{"i%d" % i: g for i, g in enumerate(grid)})
            out = {}
            for c in h["coords"]:
                if c not in spec_c:
                    raise RunError(
                        "compile",
                        "fusion",
                        "spec HOOKS[%r] lacks coordinate %r" % (hook, c),
                    )
                out[c] = np.broadcast_to(expr.evaluate(spec_c[c], env), shape)
            return out
        coords = h["coords"]
        lead = len(shape) - len(coords) + 1
        if lead < 1:
            raise RunError(
                "compile",
                "fusion",
                "hook %r has %d coords but its tensor %s has %d axes"
                % (hook, len(coords), role, len(shape)),
            )
        flat = np.zeros([1] * len(shape), dtype=np.int64)
        for i in range(lead):
            flat = flat * shape[i] + grid[i]
        axes = [flat] + list(grid[lead:])
        return {c: np.broadcast_to(v, shape) for c, v in zip(coords, axes)}

    def _view(self, role, storage):
        """The role's logical array over its storage (a flat float64 / int64 array)."""
        t = self.tensors[role]
        it = storage.itemsize
        return np.lib.stride_tricks.as_strided(
            storage,
            shape=tuple(t["dims"]),
            strides=tuple(s * it for s in t["strides"]),
            writeable=False,
        )

    def _to_mem(self, role, logical):
        return np.transpose(logical, self._mem_order(role))

    def _from_mem(self, role, mem):
        return np.transpose(mem, np.argsort(self._mem_order(role)))

    # ---- inputs and references (CPU, before the lock)
    def inputs(self):
        r = self.record
        r["phase"] = "inputs"
        rng = np.random.default_rng(self.a.seed)
        self.host = {}  # role -> (storage as stored: float64 / int64, elem type)
        for role in self.tensors:
            t = self.tensors[role]
            if t["io"] == "out":
                continue
            ty = t["type"]
            init = (self.op.tensors.get(role) or {}).get("init") or (
                ("uniform", -1.0, 1.0) if ty in dtypes.FLOATS else ("int", 0, 2)
            )
            n = _storage(t)
            kind = init[0]
            if kind == "uniform":
                v = rng.uniform(init[1], init[2], size=n)
            elif kind == "normal":
                v = rng.normal(0.0, init[1], size=n)
            elif kind == "int":
                v = rng.integers(init[1], init[2], size=n)
            elif kind == "const":
                v = np.full(n, init[1])
            else:
                raise RunError(
                    "inputs", "init", "unknown init kind %r for %s" % (kind, role)
                )
            self.host[role] = (
                dtypes.round_to(v, ty) if ty in dtypes.FLOATS else v.astype(np.int64),
                ty,
            )
        # prologue hooks change what the kernel reads: x' = round(chain(x)). The chain runs in the hook's
        # compute type (the descriptor's "compute", f32 by default) and the kernel converts the result back
        # to the tensor's storage type (one round to nearest even), as a kernel that hands the hook its
        # loaded values does.
        self.ref_inputs = {
            role: np.array(self._view(role, v)) for role, (v, _) in self.host.items()
        }
        if self.fusion:
            compute = {
                p.get("name"): p.get("compute", "f32")
                for p in (getattr(self, "desc", None) or {})
                .get("fusion", {})
                .get("prologues", [])
            }
            for hname, chain in self.fusion.get("hooks", {}).items():
                h = self.hooks.get(hname)
                if h and h["kind"] == "prologue":
                    role = self.ptr_role.get(h["param"], h["param"])
                    ty = self.tensors[role]["type"]
                    ct = compute.get(hname, "f32")
                    mem = fz.apply_chain(
                        chain,
                        dtypes.round_to(self._to_mem(role, self.ref_inputs[role]), ct),
                        self.hook_coords[hname],
                        self.env,
                        self.ref_inputs,
                    )
                    self.ref_inputs[role] = self._from_mem(
                        role, dtypes.round_to(dtypes.round_to(mem, ct), ty)
                    )
        self.reference = None
        t0 = time.monotonic()
        tin = {
            role: v
            for role, v in self.ref_inputs.items()
            if role not in self.fusion_ptrs
        }
        if self.check_kind == "cpu":
            if self.op.legacy:
                self.reference = self.op.reference(
                    dict(tin), dict(self.env), dict(self.knobs)
                )
            else:
                self.reference = self.op.reference(dict(tin), dict(self.roles))
        elif self.check_kind == "torch":
            import torch

            tt = {
                n: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64))
                for n, v in tin.items()
            }
            if self.op.legacy:
                out = self.op.torch_reference(
                    tt, dict(self.env), dict(self.knobs), torch
                )
            else:
                out = self.op.torch_reference(tt, dict(self.roles), torch)
            self.reference = {
                n: v.detach().cpu().double().numpy() for n, v in out.items()
            }
        if self.reference is not None:
            self.reference = {
                n: np.asarray(v, dtype=np.float64) for n, v in self.reference.items()
            }
            if self.fusion:
                for hname, chain in self.fusion.get("hooks", {}).items():
                    h = self.hooks.get(hname)
                    role = self.ptr_role.get(h["param"], h["param"]) if h else None
                    if h and h["kind"] == "epilogue" and role in self.reference:
                        mem = fz.apply_chain(
                            chain,
                            self._to_mem(role, self.reference[role]),
                            self.hook_coords[hname],
                            self.env,
                            self.ref_inputs,
                        )
                        self.reference[role] = self._from_mem(role, mem)
            missing = [o for o in self.outputs if o not in self.reference]
            if missing:
                raise RunError(
                    "inputs",
                    "reference",
                    "the reference returned no %s" % ", ".join(missing),
                )
        r["reference_ms"] = round((time.monotonic() - t0) * 1e3, 1)
        return self

    # ---- GPU
    def gpu(self):
        from . import hip as hipmod

        a, r = self.a, self.record
        r["phase"] = "gpu"
        sides = [("candidate", self.art)] + (
            [("reference", self.ref_art)] if self.ref_art else []
        )
        lk = GpuLock(a.lock_path, enabled=not a.no_lock)
        try:
            with lk:
                # HIP is initialised only under the lock: its runtime threads are not idle while a process waits.
                try:
                    H = hipmod.Hip(a.device)
                except OSError as e:
                    raise RunError("gpu", "hip", str(e))
                r["device"] = {
                    "index": a.device,
                    "arch": H.arch,
                    "arch_full": H.arch_full,
                    "hip": H.path,
                }
                if not target_runs_on(a.target, H.arch):
                    raise RunError(
                        "gpu",
                        "target",
                        "a %s code object cannot run on device %d (%s)"
                        % (a.target, a.device, H.arch),
                    )
                self.dev_out = {}
                launches = {}
                for side, art in sides:
                    bufs = self._alloc(H)
                    kargs, grid, block, lds = art.bind(
                        self._ptrs(bufs), self._all_scalars()
                    )
                    launches[side] = H.load(art.code_object(), art.symbol).bind(
                        kargs, grid, block, lds
                    )
                    launches[side]()
                    H.sync()
                    self.dev_out[side] = {
                        role: np.array(
                            self._view(
                                role,
                                dtypes.decode(
                                    H.download(bufs[role], self._nbytes(role)),
                                    self.tensors[role]["type"],
                                ),
                            )
                        )
                        for role in self.outputs
                    }
                if a.time:
                    r["time"] = _time(H, launches, a)
                for l in launches.values():
                    l.unload()
                H.free_all()
        except hipmod.HipError as e:
            raise RunError("gpu", "hip", str(e))
        r["gpu_lock"] = lk.as_dict()
        return self

    def _nbytes(self, role):
        t = self.tensors[role]
        return _storage(t) * dtypes.itemsize(t["type"])

    def _alloc(self, H):
        bufs = {}
        for role in self.tensors:
            nb = max(1, self._nbytes(role))
            bufs[role] = H.malloc(nb)
            if role in self.host:
                v, ty = self.host[role]
                H.upload(bufs[role], dtypes.encode(v, ty))
            else:
                H.memset(
                    bufs[role], 0xFF, nb
                )  # unwritten elements read back as NaN / -1
        return bufs

    # ---- check
    def check(self):
        a, r = self.a, self.record
        r["phase"] = "check"
        cand = self.dev_out["candidate"]
        res, ok = {}, True
        if self.check_kind == "none":
            r["check"] = {"skipped": True}
            r["ok"] = True
            return self
        for n, cls in self.outputs.items():
            got = cand[n]
            t = self.tensors[n]["type"]
            red = (self.op.tensors.get(n) or {}).get("reduction")
            nred = int(expr.evaluate(red, self.env)) if red else None
            acc = (self.op.tensors.get(n) or {}).get("acc")
            acc = expr.evaluate(acc, self.env) if acc else None
            entry = {"dtype": t, "class": cls}
            if acc:
                entry["acc"] = acc
            if self.check_kind in ("cpu", "torch"):
                ref = self.reference[n]
                tol, row = oracle.tolerance(
                    cls, t, acc=acc, n=nred, descriptor=a.descriptor
                )
                # an f64 reference of rounded inputs: its own error is ~n * 2^-53 relative
                budget = oracle.ErrorBudget(tol, (nred or 1) * 2.0**-52)
                entry["certifies"] = "tolerance"
            else:
                ref = self.dev_out["reference"][n]
                entry["bit_diffs"] = (
                    int(np.sum(dtypes.encode(got, t) != dtypes.encode(ref, t)))
                    if t in dtypes.FLOATS
                    else int(np.sum(got != ref))
                )
                if cls:
                    tol, row = oracle.tolerance(
                        cls, t, acc=acc, n=nred, descriptor=a.descriptor
                    )
                else:
                    tol, row = 0.0, None
                if a.exact or not cls:
                    budget = None
                else:
                    budget = oracle.ErrorBudget(tol, a.baseline_bound)
                entry["certifies"] = (
                    "tolerance"
                    if a.baseline_bound > 0
                    else "agreement (pseudo-oracle: no baseline bound given)"
                )
            m = oracle.relmax1(got, ref)
            entry.update(m)
            entry["n"] = nred
            if np.size(got) == 0:
                # nothing compared: an output with no elements proves nothing about the kernel
                entry["ok"] = False
                entry["error"] = "no elements to compare"
            elif budget:
                entry["budget"] = budget.as_dict()
                entry["ok"] = m["nonfinite"] == 0 and budget.ok(m["max_err"])
            else:
                entry["ok"] = entry.get("bit_diffs", 1) == 0
            ok &= entry["ok"]
            res[n] = entry
        if not res:
            # every output's `when` false, or an operation that lists none: the run checked nothing
            raise RunError("check", "oracle", "no output compared")
        r["check"] = {"oracle": self.check_kind, "metric": "relmax1", "outputs": res}
        r["ok"] = bool(ok)
        return self

    def repro(self, d):
        """One directory, one command: descriptor, kernel file, modules, knobs, problem, fusion, repro.sh."""
        os.makedirs(d, exist_ok=True)
        src = os.path.dirname(os.path.abspath(self.a.descriptor))
        shutil.copy(self.a.descriptor, d)
        if getattr(self, "desc", None) and self.desc.get("kernel"):
            shutil.copy(os.path.join(src, self.desc["kernel"]), d)
        if os.path.exists(
            oracle.kernel_policy.test_file(self.a.descriptor)
        ):  # the kernel's tolerance rows
            shutil.copy(oracle.kernel_policy.test_file(self.a.descriptor), d)
        op = getattr(self, "op", None)
        if op is not None and op.path:
            sub = "specs" if op.path.endswith(".py") else "ops"
            os.makedirs(os.path.join(d, sub), exist_ok=True)
            shutil.copy(op.path, os.path.join(d, sub))
        args = {
            "knobs": self.a.knobs,
            "problem": self.a.problem,
            "fusion": self.fusion if hasattr(self, "fusion") else None,
            "target": self.a.target,
            "seed": self.a.seed,
            "check": self.a.check,
        }
        json.dump(
            _jsonable(args),
            open(os.path.join(d, "args.json"), "w", newline="\n"),
            indent=1,
        )
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        name = os.path.basename(self.a.descriptor)
        cmd = [
            '"$PY"',
            shlex.quote(os.path.join(here, "jitkc-tools")),
            "run",
            "$HERE/" + name,
            "--target",
            self.a.target,
            "--knobs",
            "'%s'" % json.dumps(self.a.knobs),
            "--problem",
            "'%s'" % json.dumps(_jsonable(self.a.problem)),
            "--seed",
            str(self.a.seed),
            "--check",
            "'%s'" % self.a.check,
        ]
        if args["fusion"]:
            json.dump(
                args["fusion"],
                open(os.path.join(d, "fusion.json"), "w", newline="\n"),
                indent=1,
            )
            cmd += ["--fusion", "@$HERE/fusion.json"]
        # Where this run found jitkc, as defaults the caller overrides (a later --build in "$@" wins): its build
        # directory, and the locations it had in the environment. A host build (the hip kernel provider's
        # superbuild) keeps the worker away from the library, so JITKC_WORKER_PATH is how the library finds it.
        # The library's own variable is kept only for a run without --build, so a --build given to the script is
        # not silently overridden by it.
        if getattr(self.a, "build", None):
            cmd += ["--build", shlex.quote(os.path.abspath(self.a.build))]
        located = ["JITKC_WORKER_PATH"]
        if not getattr(self.a, "build", None):
            located += ["JITKC_LIB", "JITKC_BUILD"]
        defaults = "".join(
            '[ -n "${%s:-}" ] || %s=%s; export %s\n'
            % (k, k, shlex.quote(os.environ[k]), k)
            for k in located
            if os.environ.get(k)
        )
        open(os.path.join(d, "repro.sh"), "w", newline="\n").write(
            "#!/bin/sh\n"
            "# jitkc-tools run reproducer: the Python that wrote it (JITKC_PYTHON overrides it; python3 when it is\n"
            "# gone), the build and jitkc locations this run used (each overridable; or pass --build DIR)\n"
            'HERE=$(cd "$(dirname "$0")" && pwd)\n'
            'PY=${JITKC_PYTHON:-}\n[ -n "$PY" ] || PY=%s\n'
            % shlex.quote(sys.executable)
            + '[ -x "$PY" ] || PY=python3\n'
            + defaults
            + "JITKC_RUN_SPECS=$HERE/specs JITKC_OPS=$HERE/ops exec "
            + " ".join(cmd)
            + ' "$@"\n'
        )
        os.chmod(os.path.join(d, "repro.sh"), 0o755)
        return d


def _torch_available():
    try:
        import importlib.util

        return importlib.util.find_spec("torch") is not None
    except Exception:
        return False


# --------------------------------------------------------------------------------------------- timing
def _time(H, launches, a):
    """Interleaved warm timing. Per round and side: idle, warm-up for >= warm_ms, then `reps` samples of a
    batch of launches between two events (batch sized to >= sample_ms); the round's value is the median
    sample. Rounds alternate the side order. staged: each batch is queued behind a stream wait on a host
    flag, so the GPU sees the whole batch at once (no host launch gaps; hipDNN-style staged timing).
    """
    names = list(launches)
    stream = H.stream() if a.timing == "staged" else None
    flag = None
    if a.timing == "staged":
        import ctypes

        hp = ctypes.c_void_p()
        H.ok(H.lib.hipHostMalloc(ctypes.byref(hp), 64, 0x2), "hipHostMalloc")
        dp = ctypes.c_void_p()
        H.ok(
            H.lib.hipHostGetDevicePointer(ctypes.byref(dp), hp, 0),
            "hipHostGetDevicePointer",
        )
        flag = (ctypes.cast(hp, ctypes.POINTER(ctypes.c_uint32)), dp, [0])
    e0, e1 = H.event(), H.event()
    clock = {"timer": "events"}

    def batch(l, n):
        """Mean time per launch (ms) of n back-to-back launches."""
        if flag is not None:
            host, dev, gen = flag
            gen[0] += 1
            H.ok(
                H.lib.hipStreamWaitValue32(stream, dev, gen[0], 0, 0xFFFFFFFF),
                "hipStreamWaitValue32",
            )
        H.sync() if flag is None else None
        t0 = time.perf_counter()
        H.ok(H.lib.hipEventRecord(e0, stream), "hipEventRecord")
        for _ in range(n):
            l(stream)
        H.ok(H.lib.hipEventRecord(e1, stream), "hipEventRecord")
        if flag is not None:
            t0 = (
                time.perf_counter()
            )  # staged: the GPU starts the whole queued batch at the release
            flag[0][0] = flag[2][0]
        ev = H.elapsed_ms(e0, e1)
        host = (time.perf_counter() - t0) * 1e3
        if clock["timer"] == "events" and not (ev > 0):
            # Seen on WSL: hipEventElapsedTime returns 0 for any span (even a 256 MB hipMemset in plain C++).
            clock["timer"] = "host"
            clock["why"] = (
                "hipEventElapsedTime returned %r for %d launches; host clock (sync + perf_counter) instead"
                % (ev, n)
            )
        return (ev if clock["timer"] == "events" else host) / n

    deadline = time.monotonic() + a.time_budget_s
    # calibrate the batch size per side (twice: the first call may switch the timer)
    per = {}
    for s in names:
        launches[s](stream)
        H.sync()
        batch(launches[s], 1)
        t1 = batch(launches[s], 3)
        n = max(1, min(a.max_batch, int(a.sample_ms / max(t1, 1e-3))))
        if a.timing == "staged":
            n = min(n, 256)
        per[s] = n
    rounds = {s: [] for s in names}
    for rd in range(a.rounds):
        order = names if rd % 2 == 0 else names[::-1]
        for s in order:
            H.sync()
            if a.idle_ms:
                time.sleep(a.idle_ms / 1e3)
            tw = time.monotonic()
            while (time.monotonic() - tw) * 1e3 < a.warm_ms:
                launches[s](stream)
                H.sync()
            samples = []
            for _ in range(a.reps):
                samples.append(batch(launches[s], per[s]))
                if time.monotonic() > deadline:
                    break
            rounds[s].append(statistics.median(samples))
        if time.monotonic() > deadline:
            break
    out = {
        "protocol": {
            "timing": a.timing,
            "timer": clock["timer"],
            "timer_note": clock.get("why"),
            "rounds": len(rounds[names[0]]),
            "reps": a.reps,
            "warm_ms": a.warm_ms,
            "sample_ms": a.sample_ms,
            "idle_ms": a.idle_ms,
            "batch": per,
            "order": "alternating",
        }
    }
    for s in names:
        v = rounds[s]
        out[s] = {
            "median_us": round(statistics.median(v) * 1e3, 3),
            "min_us": round(min(v) * 1e3, 3),
            "max_us": round(max(v) * 1e3, 3),
            "rounds_us": [round(x * 1e3, 3) for x in v],
        }
    if "reference" in rounds:
        ratios = [r_ / c_ for c_, r_ in zip(rounds["candidate"], rounds["reference"])]
        out["speedup_vs_reference"] = round(statistics.median(ratios), 4)
        out["speedup_doc"] = (
            "median over rounds of reference time / candidate time (paired per round)"
        )
    if stream is not None:
        H.lib.hipStreamDestroy(stream)
    return out


# --------------------------------------------------------------------------------------------- entry
def run(a):
    """a: an argparse-style namespace (see cli.py). Returns (exit code, record)."""
    p = Plan(a)
    rec = p.record
    try:
        p.validate()
        if a.validate_only:
            rec.update(ok=True, phase="validated")
            return 0, _jsonable(rec)
        p.compile()
        if a.dry_run:
            rec.update(ok=True, phase="compiled")
            return 0, _jsonable(rec)
        p.inputs()
        p.gpu()
        p.check()
        _rates(p)
        rec["phase"] = "done"
        code = 0 if rec["ok"] else 1
    except RunError as e:
        rec["error"] = {"phase": e.phase, "stage": e.stage, "message": e.message}
        if e.status:
            rec["error"]["status"] = e.status
        code = 2 if e.phase in ("validate", "compile") else 3
    except (oracle.PolicyError, expr.ExprError, fz.FusionError, opsmod.OpError) as e:
        rec["error"] = {"phase": rec.get("phase"), "stage": "policy", "message": str(e)}
        code = 2
    if a.repro and (code != 0 or a.repro_always):
        rec["repro"] = p.repro(a.repro)
    return code, _jsonable(rec)


def _rates(p):
    t = p.record.get("time")
    if not t:
        return
    us = t["candidate"]["median_us"]
    if us > 0:
        t["candidate"]["gb_per_s"] = round(p.record["bytes"] / (us * 1e3), 2)
        if p.op.flops:
            t["candidate"]["tflop_per_s"] = round(
                expr.evaluate(p.op.flops, p.env) / (us * 1e6), 3
            )
