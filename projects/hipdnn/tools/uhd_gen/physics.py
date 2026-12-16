# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Derived ("physics") features a proposed recipe adds for the operations it recognises.

A tree splits on one feature at a time and cannot multiply two, so the quantities a kernel's
speed actually follows -- a convolution's implicit-GEMM sizes, its groups, its work tiles -- are
out of its reach when it sees only raw tensor dims. These expressions compute them from fields
every graph of the operation already publishes, in the expression language the runtime
evaluates, so training and prediction compute the same values and a stored dataset needs no
new collection.

Raw dims are also positional: `dims[3]` is W on a 2-D convolution, H on a 3-D one and absent on
a 1-D one. The convolution family reads each spatial axis counted from the innermost one, so a
1-D or 2-D graph reads as a 3-D graph whose missing outer axes are 1, and computes the derived
sizes from those axes.

Each family is a guard and a dict of name -> expression; the guard makes a graph of another
operation read `ABSENT` instead of failing. None reads a device field: a single-SKU corpus has
no variation in one, and generation refuses a computed expression over a constant device field.

The families are written once for every graph of their operation: a convolution in any
direction, 1-D, 2-D or 3-D. An engine publishes only the fields of the graphs it serves (a 2-D
forward convolution has no `dx` and no `dims[4]`), and a recipe may read only what it
publishes, so `derived_features` specializes each expression to the published names: a
fallback whose field is never published becomes its default, a presence test of one becomes
false, and a branch that cannot be taken goes. On every graph that publishes only those names
the specialized expression reads the same value as the written one. A feature that specializes
to a constant (the depth axis of a 2-D-only corpus) cannot split a tree and is left out.
"""
from __future__ import annotations

import pandas as pd

#: What a derived feature reads on a graph of another operation; outside every real value.
ABSENT = -1

_NODE = "$graph.nodes[0]"

#: Tensor roles of a convolution node, by the name each direction gives them: the activation
#: (x, or dx for backward data), the filter (w, or dw for backward weights) and the output
#: side (y, or dy for both backward directions).
_ACTIVATION = ("x", "dx")
_FILTER = ("w", "dw")
_OUTPUT = ("y", "dy")

#: Convolution parameter arrays, and the value a missing axis takes.
_PARAMETERS = {"stride": 1, "dilation": 1, "pre_padding": 0, "post_padding": 0}


def _first(references, default) -> dict:
    """The first of `references` a graph publishes, else `default`."""
    expression = default
    for reference in reversed(references):
        expression = {"value_or_default": [reference, expression]}
    return expression


def _product(*factors) -> dict:
    return {"*": list(factors)}


def _ratio(numerator, denominator) -> dict:
    return {"/": [numerator, denominator]}


def _present(*paths: str) -> dict:
    return {"present": list(paths)}


def _if(condition, then, otherwise) -> dict:
    return {"if": [condition, then, otherwise]}


def _convolution() -> tuple[dict, dict]:
    """Axis-aligned geometry and the implicit-GEMM view of a convolution, for forward,
    backward-data and backward-weights, 1-D, 2-D and 3-D alike.

    Activations are [N, C, (D,) (H,) W] and the filter [K, C/groups, (T,) (R,) S]; a spatial
    axis the graph's rank lacks reads 1, and a parameter axis it lacks reads its identity.
    """

    def dim(roles, index, default=0):
        return _first([f"{_NODE}.{role}.dims[{index}]" for role in roles], default)

    def has_dim(index):
        return {
            "or": [
                _present(f"{_NODE}.{role}.dims[{index}]")
                for role in _ACTIVATION + _FILTER + _OUTPUT
            ]
        }

    three_d = has_dim(4)
    two_d = has_dim(3)

    def by_rank(three, two, one):
        return _if(three_d, three, _if(two_d, two, one))

    def spatial(roles):
        """(depth, height, width) of a tensor role, counted from the innermost axis."""
        return (
            by_rank(dim(roles, 2), 1, 1),
            by_rank(dim(roles, 3), dim(roles, 2), 1),
            by_rank(dim(roles, 4), dim(roles, 3), dim(roles, 2)),
        )

    def parameter(name, identity):
        """(depth, height, width) of a parameter array, `identity` on an axis it lacks."""

        def at(index):
            return _first([f"{_NODE}.{name}[{index}]"], identity)

        return (
            by_rank(at(0), identity, identity),
            by_rank(at(1), at(0), identity),
            by_rank(at(2), at(1), at(0)),
        )

    x_d, x_h, x_w = spatial(_ACTIVATION)
    w_t, w_r, w_s = spatial(_FILTER)
    y_d, y_h, y_w = spatial(_OUTPUT)

    features = {
        "conv.spatial_rank": by_rank(3, 2, 1),
        "conv.in_d": x_d,
        "conv.in_h": x_h,
        "conv.in_w": x_w,
        "conv.filter_t": w_t,
        "conv.filter_r": w_r,
        "conv.filter_s": w_s,
        "conv.out_d": y_d,
        "conv.out_h": y_h,
        "conv.out_w": y_w,
    }
    params = {}
    for name, identity in _PARAMETERS.items():
        params[name] = parameter(name, identity)
        for axis, value in zip("dhw", params[name]):
            features[f"conv.{name}_{axis}"] = value

    batch = dim(_ACTIVATION, 0)
    cin_per_group = dim(_FILTER, 1)
    groups = _ratio(dim(_ACTIVATION, 1), cin_per_group)
    cout_per_group = _ratio(dim(_FILTER, 0), groups)
    spatial_in = _product(x_d, x_h, x_w)
    spatial_out = _product(y_d, y_h, y_w)
    filter_elems = _product(w_t, w_r, w_s)

    weights_grad = _present(f"{_NODE}.dw.dims[0]")
    data_grad = _present(f"{_NODE}.dx.dims[0]")

    def by_direction(forward, backward_data, backward_weights):
        return _if(
            weights_grad, backward_weights, _if(data_grad, backward_data, forward)
        )

    gemm_m = by_direction(
        _product(batch, spatial_out), _product(batch, spatial_in), cout_per_group
    )
    gemm_n = by_direction(
        cout_per_group, cin_per_group, _product(cin_per_group, filter_elems)
    )
    gemm_k = by_direction(
        _product(cin_per_group, filter_elems),
        _product(cout_per_group, filter_elems),
        _product(batch, spatial_out),
    )

    def alignment(value):
        """How many of 2, 4, ... 64 divide `value`: 6 is 64-aligned, 0 is odd."""
        return {
            "+": [
                {"if": [{"divisible": [value, n]}, 1, 0]} for n in (2, 4, 8, 16, 32, 64)
            ]
        }

    unit = {
        "and": [
            {"==": [value, 1]} for value in (*params["stride"], *params["dilation"])
        ]
    }
    features.update(
        {
            "conv.gemm_m": gemm_m,
            "conv.gemm_n": gemm_n,
            "conv.gemm_k": gemm_k,
            "conv.groups": groups,
            "conv.cin_per_group": cin_per_group,
            "conv.cout_per_group": cout_per_group,
            "conv.filter_elems": filter_elems,
            "conv.in_spatial": spatial_in,
            "conv.out_spatial": spatial_out,
            "conv.tiles_128": _product(
                groups, {"ceil_div": [gemm_m, 128]}, {"ceil_div": [gemm_n, 128]}
            ),
            "conv.gemm_mn_over_k": _ratio(_product(gemm_m, gemm_n), gemm_k),
            "conv.cin_alignment": alignment(cin_per_group),
            "conv.cout_alignment": alignment(cout_per_group),
            "conv.depthwise": _if({"==": [cin_per_group, 1]}, 1, 0),
            "conv.pointwise": _if({"==": [filter_elems, 1]}, 1, 0),
            "conv.3x3_unit_stride": _if(
                {
                    "and": [
                        {"==": [w_r, 3]},
                        {"==": [w_s, 3]},
                        {"==": [w_t, 1]},
                        unit,
                    ]
                },
                1,
                0,
            ),
        }
    )
    is_convolution = {"or": [_present(f"{_NODE}.{role}.dims[0]") for role in _FILTER]}
    return is_convolution, features


_BATCHNORM_FLOPS = [
    "graph.flops_by_type.BatchnormAttributes",
    "graph.flops_by_type.BatchnormBackwardAttributes",
    "graph.flops_by_type.BatchnormInferenceAttributes",
    "graph.flops_by_type.BatchnormInferenceAttributesVarianceExt",
]


def _batchnorm() -> tuple[dict, dict]:
    """Channel count and per-channel reduction length, which set a batchnorm's parallelism.
    A spatial axis the graph's rank lacks ([N, C] or [N, C, L]) reads 1."""
    x = [f"{_NODE}.x.dims[{i}]" for i in range(5)]
    is_batchnorm = {
        ">": [
            {"+": [{"value_or_default": ["$" + name, 0]} for name in _BATCHNORM_FLOPS]},
            0,
        ]
    }
    return is_batchnorm, {
        "batchnorm.channels": x[1],
        "batchnorm.reduction_length": _product(
            x[0], *({"value_or_default": [x[i], 1]} for i in (2, 3, 4))
        ),
    }


def _publishes(*columns: str):
    """A frame holds the family when any row publishes one of `columns`."""
    return lambda frame: any(
        column in frame.columns and frame[column].notna().any() for column in columns
    )


#: Each family: whether a training frame holds the operation, and its (guard, features).
_FAMILIES = (
    (_publishes("graph.nodes[0].w.dims[0]", "graph.nodes[0].dw.dims[0]"), _convolution),
    (
        lambda frame: any(
            column in frame.columns
            and (pd.to_numeric(frame[column], errors="coerce") > 0).any()
            for column in _BATCHNORM_FLOPS
        ),
        _batchnorm,
    ),
)


class _Missing:
    """A reference to a field no graph of the training rows publishes: on every one of them
    it reads unresolved."""


_MISSING = _Missing()


def _specialize(expression, published: set[str]):
    """`expression` as it evaluates on graphs publishing only `published`: equal value on
    each, with no reference outside it, or `_MISSING` where the value depends on a reference
    outside it in a way no expression without that reference can state (the feature is then
    left out)."""
    if isinstance(expression, str):
        if expression.startswith("$"):
            return expression if expression[1:] in published else _MISSING
        return expression
    if isinstance(expression, list):
        items = [_specialize(item, published) for item in expression]
        return _MISSING if any(item is _MISSING for item in items) else items
    if not isinstance(expression, dict) or len(expression) != 1:
        return expression
    ((operator, raw),) = expression.items()
    args = [
        _specialize(arg, published) for arg in (raw if isinstance(raw, list) else [raw])
    ]
    if operator == "value_or_default":
        # An unpublished first argument always falls back; an unpublished fallback is
        # unresolved exactly when the first argument is, which no expression can say.
        if args[0] is _MISSING:
            return args[1]
        return _MISSING if args[1] is _MISSING else {operator: args}
    if operator == "present":
        return False if any(arg is _MISSING for arg in args) else {operator: args}
    if operator == "not_present":
        kept = [arg for arg in args if arg is not _MISSING]
        return {operator: kept} if kept else True
    if operator in ("if", "?:"):
        kept = []
        for index in range(0, len(args) - 1, 2):
            condition, result = args[index], args[index + 1]
            if condition is False:
                continue
            if condition is True:
                if result is _MISSING:
                    return _MISSING
                return {operator: [*kept, result]} if kept else result
            if condition is _MISSING or result is _MISSING:
                return _MISSING
            kept += [condition, result]
        if len(args) % 2 == 0:
            # No else: no condition holding reads unresolved, as written.
            return {operator: kept} if kept else _MISSING
        otherwise = args[-1]
        if otherwise is _MISSING:
            return _MISSING
        # Every outcome one literal, under conditions that always resolve (a presence test,
        # or an and/or of them, never reads unresolved): the value is that literal on every
        # graph.
        outcomes = [*kept[1::2], otherwise]
        if all(_always_resolves(condition) for condition in kept[0::2]) and all(
            isinstance(outcome, (bool, int, float))
            and type(outcome) is type(otherwise)
            and outcome == otherwise
            for outcome in outcomes
        ):
            return otherwise
        return {operator: [*kept, otherwise]} if kept else otherwise
    if operator in ("and", "or"):
        decides, neutral = (False, True) if operator == "and" else (True, False)
        if any(arg is decides for arg in args):
            return decides
        kept = [arg for arg in args if arg is not neutral]
        if any(arg is _MISSING for arg in kept):
            return _MISSING
        if not kept:
            return neutral
        return kept[0] if len(kept) == 1 else {operator: kept}
    return _MISSING if any(arg is _MISSING for arg in args) else {operator: args}


def _always_resolves(condition) -> bool:
    """Whether `condition` resolves on every graph: a presence test, or an and/or of them."""
    if isinstance(condition, bool):
        return True
    if not isinstance(condition, dict) or len(condition) != 1:
        return False
    ((operator, args),) = condition.items()
    if operator in ("present", "not_present"):
        return True
    if operator in ("and", "or"):
        return all(_always_resolves(arg) for arg in args)
    return False


def _references_a_field(expression) -> bool:
    if isinstance(expression, str):
        return expression.startswith("$")
    if isinstance(expression, dict):
        return any(_references_a_field(value) for value in expression.values())
    if isinstance(expression, list):
        return any(_references_a_field(value) for value in expression)
    return False


def derived_features(frame: pd.DataFrame, published: set[str] | None = None) -> dict:
    """name -> expression for every family the training frame holds, in a fixed order,
    specialized to `published` (default: the frame's columns some row binds) and guarded by
    the family's operation. A feature that specializes to a constant, or that cannot be
    stated without an unpublished field, is left out."""
    if published is None:
        published = {column for column in frame.columns if frame[column].notna().any()}
    features = {}
    for holds, family in _FAMILIES:
        if not holds(frame):
            continue
        guard, family_features = family()
        for name, expression in family_features.items():
            specialized = _specialize(expression, published)
            if specialized is _MISSING or not _references_a_field(specialized):
                continue
            features[name] = _specialize(_if(guard, expression, ABSENT), published)
    return features
