# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""NumPy interpreter of jitkc.fusion/v0 chains (kb/language/fusion.md), for references of fused variants.

A hook's value is a tensor (the hook's param); its coordinates are NumPy index arrays the run spec
derives from the tensor's axes (the hook's coords; a kernel run spec's HOOKS). Ops run in float64; the runner rounds a prologue's
result to the hook's compute type and then once to the input's storage type, as a kernel that hands the hook its loaded values
does; epilogues run on the accumulator before output rounding.
"""
import math

import numpy as np

try:
    from scipy.special import erf as _erf  # noqa: F401
except Exception:  # pragma: no cover - scipy is optional
    _erf = np.vectorize(math.erf, otypes=[np.float64])

UNARY = {
    "identity": lambda v: v,
    "neg": lambda v: -v,
    "abs": np.abs,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "rsqrt": lambda v: 1.0 / np.sqrt(v),
    "recip": lambda v: 1.0 / v,
    "erf": lambda v: _erf(v),
    "sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v)),
    "tanh": np.tanh,
    "silu": lambda v: v / (1.0 + np.exp(-v)),
    "gelu": lambda v: 0.5
    * v
    * (1.0 + np.tanh(0.7978845608028654 * (v + 0.044715 * v**3))),
    "gelu_erf": lambda v: 0.5 * v * (1.0 + _erf(v / math.sqrt(2.0))),
}
UNARY["gelu_tanh"] = UNARY["gelu"]
BINARY = {
    "add": np.add,
    "sub": np.subtract,
    "mul": np.multiply,
    "div": np.divide,
    "min": np.minimum,
    "max": np.maximum,
}


class FusionError(ValueError):
    pass


def tensor_params(request):
    """Pointer params a request adds: name -> element type."""
    from .dtypes import pointee

    return {
        p["name"]: pointee(p["type"])
        for p in request.get("params", [])
        if pointee(p["type"])
    }


def scalar_params(request):
    from .dtypes import pointee

    return {
        p["name"]: p["type"]
        for p in request.get("params", [])
        if not pointee(p["type"])
    }


def _offsets(rhs, coords, env):
    idx = rhs.get("index", [])
    if not idx:
        return np.zeros((), dtype=np.int64)
    strides = rhs.get("strides", [1] if len(idx) == 1 else None)
    if strides is None or len(strides) != len(idx):
        raise FusionError(
            "tensor operand %s: %d coordinates need %d strides"
            % (rhs.get("param"), len(idx), len(idx))
        )
    off = 0
    for c, s in zip(idx, strides):
        if c not in coords:
            raise FusionError(
                "tensor operand %s indexed by %r, which the hook does not have"
                % (rhs["param"], c)
            )
        s = env[s] if isinstance(s, str) else s
        off = off + np.asarray(coords[c], dtype=np.int64) * int(s)
    return np.asarray(off, dtype=np.int64)


def operand_sizes(request, hook_coords, env):
    """Element count each fusion tensor param needs: 1 + the largest offset any hook reads."""
    sizes = {}
    for hook, chain in request.get("hooks", {}).items():
        coords = hook_coords.get(hook)
        for op in chain:
            rhs = op.get("rhs")
            if isinstance(rhs, dict) and "index" in rhs:
                if coords is None:
                    raise FusionError(
                        "hook %r: the run spec gives no coordinates for it (spec HOOKS)"
                        % hook
                    )
                off = _offsets(rhs, coords, env)
                sizes[rhs["param"]] = max(
                    sizes.get(rhs["param"], 1), int(np.max(off)) + 1
                )
    return sizes


def _value(x, env, tensors, coords, what):
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, dict) and "param" in x:
        if "index" in x:
            t = tensors[x["param"]]
            return t.reshape(-1)[_offsets(x, coords, env)]
        if x["param"] not in env:
            raise FusionError(
                "%s: by-value fusion param %r has no value (give it in --problem)"
                % (what, x["param"])
            )
        return float(env[x["param"]])
    raise FusionError("%s: bad operand %r" % (what, x))


def apply_chain(chain, v, coords, env, tensors):
    """v (float64 array) -> chain(v). coords: name -> index array broadcastable to v."""
    v = np.asarray(v, dtype=np.float64)
    for op in chain:
        name = op["op"]
        a = lambda k, d=None: (
            _value(op[k], env, tensors, coords, name) if k in op else d
        )  # noqa: E731
        if name == "relu":
            lo, hi, slope = a("lo", 0.0), a("hi"), a("slope", 0.0)
            r = np.where(v <= lo, slope * (v - lo) + lo, v)
            v = np.where(v >= hi, hi, r) if hi is not None else r
        elif name == "clamp":
            v = np.minimum(np.maximum(v, a("lo")), a("hi"))
        elif name == "elu":
            al = a("alpha", 1.0)
            v = np.where(v > 0, v, al * (np.exp(np.minimum(v, 0)) - 1.0))
        elif name == "softplus":
            be = a("beta", 1.0)
            bv = be * v
            v = (np.maximum(bv, 0) + np.log1p(np.exp(-np.abs(bv)))) / be
        elif name == "swish":
            be = a("beta", 1.0)
            v = v / (1.0 + np.exp(-be * v))
        elif name in UNARY:
            with np.errstate(all="ignore"):
                v = UNARY[name](v)
        elif name in BINARY:
            r = _value(op["rhs"], env, tensors, coords, name)
            with np.errstate(all="ignore"):
                v = BINARY[name](r, v) if op.get("reverse") else BINARY[name](v, r)
        else:
            raise FusionError("fusion op %r has no reference implementation" % name)
    return v
