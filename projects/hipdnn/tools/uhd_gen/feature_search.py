# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Search what to add to a baseline feature recipe, judged by the error the model is judged by.

The baseline is the recipe a run uses without a search (`generate`'s default proposal; for
`feature-search`, every published column the exclusion rules pass and the presence flags).
The candidates are canonical jsonexpr expressions over the published columns -- padding,
ratios, stride order, grid counts, rounding up to the tiers a catalog offers, a node's tensors
read as the extents a kernel tiles (a convolution's implicit GEMM), their tile counts and fills,
workgroup grids and the waves they make on the arch's compute units, and, for a catalog ranker,
a problem extent against a kernel's tile field (its tile count and how full its last tile is).
The search never removes a baseline feature.

Every score is the loss the shipped model is judged by: mean top-1 regret over the problems
of a catalog ranker, or the mean absolute relative error of an engine estimate. The training
graphs are dealt into folds; the gate's folds (GATE_FOLDS) take no part in selection. On the
other folds a LightGBM fit ranks the candidates by gain (a catalog ranker's on the label less
its problem's mean: what orders a problem's configurations), and grouped cross-validation
scores the baseline plus each prefix of that ranking on a ladder of sizes. The best prefix, if it
beats the baseline by more than SELECT_Z standard errors, is fitted with the adapter the
recipe will train (`tree_data` or `mlp_data`) beside the baseline on the selection folds,
and both are scored on the gate fold, GATE_REPEATS times with different seeds. It replaces the
baseline only if, with each recipe's losses averaged over the refits, it wins by more than
GATE_Z standard errors, and every refit gains by GATE_REFIT_Z of its own standard errors;
otherwise the search returns the baseline. Standard errors are
over graphs, the losses of a graph's problems averaged first. The result is a canonical
features-signature array, usable as `uhd_gen generate --feature-signature`.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import logging
import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus_io import write_json
from .coverage import device_field_coverage
from .evaluate import regret_of
from .features import (
    derive_categorical_encoding,
    evaluate_feature_rows,
    feature_reference,
)
from .optional import guarded_read, safe_signature
from .proposal import presence_flag, search_inputs, settle_omissions

logger = logging.getLogger(__name__)

SCHEMA = "uhd_gen.feature_search/2"
RECIPE = "recipe.json"
REPORT = "feature_search_report.json"
SUMMARY = "feature_search_report.md"

PAD_MULTIPLES = (8, 16, 32, 64, 128)
#: Grid tiles when the catalog names no tile-like field.
FALLBACK_TILES = (64, 128)
#: A catalog field that names a tile: block_m, tile_n, ...
_TILE_FIELD = re.compile(r"(^|_)(block|tile)(_|$)")
#: Distinct numeric values a catalog field may hold and still name tiers.
TIER_VALUES = (2, 64)
#: More candidates than this are refused, not sampled.
MAX_CANDIDATES = 2000
#: The graphs are dealt into this many folds; the gate's take no part in the selection.
FOLDS = 5
GATE_FOLDS = (FOLDS - 1,)
#: Prefix sizes of the gain ranking that cross-validation scores (a shorter ranking is
#: scored whole in place of the sizes it does not reach).
LADDER = (4, 8, 16, 32, 64, 128)
#: The best prefix goes to the gate only if its cross-validated gain over the baseline
#: exceeds this many standard errors...
SELECT_Z = 1.0
#: ...and replaces the baseline only if its gain on the gate fold exceeds this many, the
#: losses averaged over GATE_REPEATS refits of both recipes seeded GATE_SEED_STRIDE apart,
#: and every refit's own gain exceeds GATE_REFIT_Z of its standard errors.
GATE_Z = 2.0
GATE_REPEATS = 2
GATE_REFIT_Z = 1.0
GATE_SEED_STRIDE = 1000
#: The adapters a search is scored for, spelled as `generate --adapter` spells them.
#: `linear_data` is absent: it fits a per-problem slowdown that no recipe search scores.
SEARCH_ADAPTERS = ("tree_data", "mlp_data")
#: What a search scores: a catalog ranker's regret, or an engine estimate's error.
LOSSES = ("regret", "relative_error")
#: The templates the search adds; base columns and presence flags are the baseline's.
ADDED_TEMPLATES = (
    "pad",
    "ratio",
    "stride_order",
    "grid",
    "tier",
    "tile",
    "extent",
    "extent_tile",
    "workgroup",
    "wave",
)
#: The tiles an extent is cut into: how many it takes, and how full the last one is.
EXTENT_TILES = (16, 32, 64, 128, 256)
#: The (M, N) macro tiles a two-extent workgroup grid is cut into: square, or twice as long
#: on the M side.
MACRO_TILES = ((256, 256), (256, 128), (128, 128), (128, 64), (64, 64))
#: The tiles a one-axis workgroup grid cuts its axis into.
AXIS_TILES = (64, 128, 256)
#: Compute units per arch, the literal a workgroup grid is divided into waves by: an
#: expression may not read a device field that never varies in the corpus, and a per-arch
#: model's rows hold one device. An arch absent here gets no wave candidates.
CU_COUNTS = {"gfx942": 304, "gfx950": 256, "gfx1100": 96, "gfx1101": 60, "gfx1201": 64}
DEFAULT_BOOST_ROUNDS = 500

_DIMS = re.compile(r"(.*?)\.?dims\[(\d+)\]")
_STRIDES = re.compile(r"(.*?)\.?strides\[(\d+)\]")


@dataclass(frozen=True)
class Candidate:
    """One feature: its signature entry and its value on every training row."""

    name: str
    entry: object
    template: str
    values: np.ndarray


def _canonical(entry) -> str:
    return (
        entry
        if isinstance(entry, str)
        else json.dumps(entry, sort_keys=True, separators=(",", ":"))
    )


def _literal(value: float):
    """A JSON number the evaluator reads back as the same value."""
    return int(value) if float(value).is_integer() else float(value)


def _digest(values: np.ndarray) -> bytes:
    """A key equal for two columns exactly when their values are."""
    return hashlib.blake2b(values.tobytes(), digest_size=16).digest()


class _Pool:
    """The candidates, deduplicated by expression and bounded."""

    def __init__(self, bound: int) -> None:
        self.bound = bound
        self.candidates: list[Candidate] = []
        self.stats: dict[str, collections.Counter] = {}
        self._names: set[str] = set()
        #: values -> the candidates that have exactly them
        self._equal: dict[bytes, list[str]] = {}

    def add(self, template: str, entry, values: np.ndarray) -> str | None:
        """Admit `entry`; its name, or None if it is constant or not finite on some row. An
        expression already admitted is admitted once. Candidates that are different
        expressions are all kept, though their values are equal on the rows: nothing in the
        rows says the two differ where they would be read."""
        stats = self.stats.setdefault(template, collections.Counter())
        stats["generated"] += 1
        if not np.isfinite(values).all():
            stats["non_finite"] += 1
            return None
        if values.min() == values.max():
            stats["constant"] += 1
            return None
        name = _canonical(entry)
        if name in self._names:
            stats["duplicate"] += 1
            return name
        if len(self.candidates) >= self.bound:
            raise ValueError(
                f"the search has more than {self.bound} candidate features "
                f"({self.counts()}); refusing rather than sampling. Raise --max-candidates, "
                "or narrow the published columns (`feature-search --columns`; `generate` "
                "skips the search when it is given --features or --feature-signature)"
            )
        digest = _digest(values)
        self._equal.setdefault(digest, []).append(name)
        self._names.add(name)
        self.candidates.append(Candidate(name, entry, template, values))
        stats["kept"] += 1
        return name

    def counts(self) -> dict[str, int]:
        return {name: stat["kept"] for name, stat in self.stats.items()}

    def equal_candidates(self) -> list[list[str]]:
        """The groups of candidates whose values are equal on every row."""
        return sorted(sorted(names) for names in self._equal.values() if len(names) > 1)


def _column_values(frame: pd.DataFrame, name: str, encoding: dict) -> np.ndarray:
    """A column as the evaluator reads it: numbers as they are, a string column as the codes
    `encoding` (`derive_categorical_encoding`) assigns, an absent binding as NaN."""
    codes = encoding.get(feature_reference(name))
    series = frame[name]
    if codes is None:
        return series.to_numpy(dtype=np.float64)
    return series.map(codes).to_numpy(dtype=np.float64)


class _Term:
    """An expression and its values on the rows, built together so they cannot disagree."""

    def __init__(self, expr, values: np.ndarray) -> None:
        self.expr, self.values = expr, values

    def ceil_div(self, divisor: float) -> "_Term":
        return _Term(
            {"ceil_div": [self.expr, _literal(divisor)]},
            np.ceil(self.values / divisor),
        )

    def mod(self, divisor: float) -> "_Term":
        return _Term(
            {"%": [self.expr, _literal(divisor)]}, np.fmod(self.values, divisor)
        )

    def times(self, literal: float) -> "_Term":
        return _Term(
            {"*": [self.expr, _literal(literal)]}, self.values * float(literal)
        )

    def over(self, other: "_Term") -> "_Term":
        with np.errstate(divide="ignore", invalid="ignore"):
            values = self.values / other.values
        return _Term({"/": [self.expr, other.expr]}, values)

    def over_positive(self, other: "_Term", otherwise: float) -> "_Term":
        """`self / other` where `other` is positive, else `otherwise`. The evaluator's `/`
        declines on a zero divisor, and `if` evaluates only the branch it takes."""
        positive = other.values > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.where(positive, self.values / other.values, float(otherwise))
        return _Term(
            {
                "if": [
                    {">": [other.expr, 0]},
                    {"/": [self.expr, other.expr]},
                    _literal(otherwise),
                ]
            },
            values,
        )

    def log2(self) -> "_Term":
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.log2(self.values)
        return _Term({"log2": [self.expr]}, values)

    @property
    def is_guarded(self) -> bool:
        """Whether this reads an optional feature through its default."""
        return isinstance(self.expr, dict) and "value_or_default" in self.expr


def _product(terms: list[_Term]) -> _Term:
    values = terms[0].values
    for term in terms[1:]:
        values = values * term.values
    return _Term({"*": [term.expr for term in terms]}, values)


def _is_integral(values: np.ndarray) -> bool:
    return bool(np.all(values == np.floor(values)))


def _derived_candidates(
    pool: _Pool,
    frame: pd.DataFrame,
    columns: list[str],
    representative: dict[str, str],
    catalog_values: dict[str, list[float]],
    tiles: list[int],
    stats: dict,
    column_terms: dict[str, _Term],
    wave_cu: int | None = None,
) -> None:
    """Add the pad, ratio, stride-order, grid and tier templates over the base columns that
    the pool kept (`representative`: column name -> its candidate's name), then the tile
    template and the extent, extent-tile, workgroup and wave templates (`wave_cu`: the
    compute units a workgroup grid is divided into waves by, or None for no waves).

    A column's term is its signature entry: a bare `$name`, or `value_or_default` of it where
    the column is an optional feature, so every expression built on it reads it guarded.
    """
    by_name = {candidate.name: candidate for candidate in pool.candidates}

    def term(name: str) -> _Term:
        candidate = by_name[name]
        return _Term(candidate.entry, candidate.values)

    # The dim columns: `...dims[<k>]` with integer values that vary, by tensor role. Each
    # role reads its own dims, whether or not another tensor's equal them on the rows.
    roles: dict[str, list[tuple[int, str]]] = {}
    for name in sorted(representative):
        match = _DIMS.fullmatch(name)
        if match:
            values = by_name[representative[name]].values
            if _is_integral(values):
                roles.setdefault(match.group(1), []).append(
                    (int(match.group(2)), representative[name])
                )
    all_dims = sorted({name for dims in roles.values() for _, name in dims})
    role_of = {}
    for role, dims in sorted(roles.items()):
        for _, name in dims:
            role_of.setdefault(name, role)

    for name in all_dims:
        dim = term(name)
        top = dim.values.max()
        for multiple in PAD_MULTIPLES:
            if multiple >= top:
                continue
            padded = dim.ceil_div(multiple).times(multiple)
            pool.add("pad", padded.expr, padded.values)
            # An optional dim reads its default (-1) where unbound, which pads to 0: a full
            # tensor is the fill there, as if nothing were padded.
            fill = dim.over_positive(padded, 1) if dim.is_guarded else dim.over(padded)
            pool.add("pad", fill.expr, fill.values)
            remainder = dim.mod(multiple)
            pool.add("pad", remainder.expr, remainder.values)

    for first, second in itertools.combinations(all_dims, 2):
        if role_of[first] != role_of[second]:
            ratio = term(first).over(term(second))
            pool.add("ratio", ratio.expr, ratio.values)

    # Stride order: which of two adjacent axes of a tensor is the outer one (head-major or
    # token-major), as strides[i] > strides[i+1] for each pair before the innermost stride.
    strides: dict[str, list[tuple[int, str]]] = {}
    for name in sorted(columns):
        match = _STRIDES.fullmatch(name)
        if match:
            strides.setdefault(match.group(1), []).append((int(match.group(2)), name))

    def stride(name: str) -> _Term | None:
        # The column itself, whatever else its values equal.
        if frame[name].map(lambda value: isinstance(value, str)).any():
            return None
        return column_terms[name]

    for role, members in sorted(strides.items()):
        if len(members) < 3:
            continue
        members.sort()
        for (_, outer), (_, inner) in zip(members[:-2], members[1:-1]):
            first, second = stride(outer), stride(inner)
            if first is not None and second is not None:
                order = _Term(
                    {">": [first.expr, second.expr]},
                    (first.values > second.values).astype(np.float64),
                )
                pool.add("stride_order", order.expr, order.values)

    cu = None
    if "device.cu_count" in frame.columns:
        coverage = device_field_coverage(
            frame[[c for c in ("device", "device.cu_count") if c in frame.columns]]
        )
        if coverage["fields"]["device.cu_count"]["varies"]:
            cu = _Term("$device.cu_count", frame["device.cu_count"].to_numpy(float))
    # A grid: the tiles of one non-innermost axis times the extents of the tensor's other
    # non-innermost axes (the innermost axis is the contiguous one: it is read along, not
    # tiled across the launch).
    every_dim: dict[str, set[int]] = {}
    for name in columns:
        match = _DIMS.fullmatch(name)
        if match:
            every_dim.setdefault(match.group(1), set()).add(int(match.group(2)))
    for role, dims in sorted(roles.items()):
        if len(every_dim[role]) < 3:
            continue
        innermost = _innermost(role, every_dim[role], strides, column_terms)
        members = sorted({name for index, name in dims if index != innermost})
        for name in members:
            dim = term(name)
            others = [term(other) for other in members if other != name]
            for tile in tiles:
                if tile >= dim.values.max():
                    continue
                grid = _product(others + [dim.ceil_div(tile)])
                pool.add("grid", grid.expr, grid.values)
                if cu is not None:
                    waves = grid.over(cu)
                    pool.add("grid", waves.expr, waves.values)
    stats["grid_per_cu"] = (
        "added" if cu is not None else "skipped: device.cu_count absent or constant"
    )

    for field, values in sorted(catalog_values.items()):
        # A 0/1 flag, or a ladder with one value above 1, rounds to nothing but itself.
        ladder = sorted(values)
        if sum(1 for value in ladder if value > 1) < 2:
            continue
        for name in all_dims:
            dim = term(name)
            if ladder[-1] < dim.values.min() or ladder[0] >= dim.values.max():
                continue
            chain: list = []
            for value in ladder:
                chain += [{"<=": [dim.expr, _literal(value)]}, _literal(value)]
            conditions = [dim.values <= value for value in ladder]
            rounded = _Term(
                {"if": [*chain, dim.expr]},
                np.select(conditions, [float(value) for value in ladder], dim.values),
            )
            pool.add("tier", rounded.expr, rounded.values)
            fill = dim.over(rounded)
            pool.add("tier", fill.expr, fill.values)
    _tile_candidates(pool, columns, column_terms, stats)
    _extent_candidates(pool, columns, column_terms, strides, wave_cu)


def _innermost(
    role: str,
    indices,
    strides: dict[str, list[tuple[int, str]]],
    column_terms: dict[str, _Term],
) -> int:
    """The contiguous axis of a tensor: the one whose stride is 1 on every row, else the
    last."""
    innermost = max(indices)
    for index, stride_column in strides.get(role, ()):
        if np.all(column_terms[stride_column].values == 1):
            innermost = index
    return innermost


def _whole(term: _Term) -> bool:
    """Whether `term` is read bare and holds integers of at least 1 on every row."""
    return not term.is_guarded and _is_integral(term.values) and term.values.min() >= 1


def _varies(term: _Term) -> bool:
    return bool(term.values.min() < term.values.max())


def _tile_candidates(
    pool: _Pool, columns: list[str], column_terms: dict[str, _Term], stats: dict
) -> None:
    """The tile template: a problem extent against a kernel's tile field, for a catalog
    ranker, whose rows are one problem's configurations.

    A tile field is a `kernel.*` column holding integers of at least 1, two or more of them
    above 1 (bm, bn, bk...). An extent is a tensor dim, or a tensor's product of all its dims
    but one (a convolution's GEMM view: N*H*W of the output is its M); every dim of such a
    tensor must be read bare and hold integers of at least 1. For each pair, the tile count
    `ceil_div(extent, field)` and the fill of the tiles `extent / (ceil_div(extent, field) *
    field)`: what orders the configurations of one problem, which the raw dims and fields
    give a tree only as a sawtooth it cannot fit."""

    fields = [
        name
        for name in sorted(columns)
        if name.startswith("kernel.")
        and _whole(column_terms[name])
        and len(np.unique(column_terms[name].values[column_terms[name].values > 1]))
        >= 2
    ]
    stats["tile_fields"] = fields
    if not fields:
        return
    tensors: dict[str, dict[int, str]] = {}
    for name in sorted(columns):
        match = _DIMS.fullmatch(name)
        if match:
            tensors.setdefault(match.group(1), {})[int(match.group(2))] = name
    extents: list[_Term] = []
    for role, dims in sorted(tensors.items()):
        terms = [column_terms[dims[index]] for index in sorted(dims)]
        usable = [term for term in terms if _whole(term)]
        extents += [term for term in usable if term.values.min() < term.values.max()]
        if len(usable) == len(terms) >= 3:
            for skipped in range(len(terms)):
                rest = _product(
                    [t for place, t in enumerate(terms) if place != skipped]
                )
                if rest.values.min() < rest.values.max():
                    extents.append(rest)
    for extent in extents:
        for name in fields:
            field = column_terms[name]
            count = _Term(
                {"ceil_div": [extent.expr, field.expr]},
                np.ceil(extent.values / field.values),
            )
            pool.add("tile", count.expr, count.values)
            fill = extent.over(_product([count, field]))
            pool.add("tile", fill.expr, fill.values)


def _extent_candidates(
    pool: _Pool,
    columns: list[str],
    column_terms: dict[str, _Term],
    strides: dict[str, list[tuple[int, str]]],
    cu: int | None,
) -> None:
    """The extent, extent-tile, workgroup and wave templates: a node's tensors read as the
    extents a kernel tiles and launches over (a convolution's implicit GEMM, an attention's
    query tiles), whatever the operation.

    Only dims read bare and holding integers of at least 1 take part (`_whole`); a tensor
    is read as a whole only if every one of its dims, `dims[0]` on, does, and one shaped
    like an earlier tensor on every row (an attention's output like its query) is left out.
    Of extents equal on every row, the first is offered. The extents:

    - a quotient `a / b` of two dims of different tensors that is a whole number on every
      row and varies (a convolution's group count `C / (C/g)`): of quotients equal on every
      row only the first (by tensor, then dim), and none equal to a dim;
    - a per-group dim `d / q` of a quotient `q` that divides `d` on every row, unless `d`
      is one of `q`'s own dims or a dim of the node already holds its values (`K / g`);
    - a tensor's product of all its dims but one, over its dims and over the view of it
      with one dim per group (a GEMM's M is N*H*W of the output; its K is C/g*R*S);
    - a GEMM pair: a tensor's product of all its dims but `j` against the first extent by
      name of another tensor (a dim, or a per-group dim) equal to `dims[j]`, or to
      `dims[j] / q` for a quotient `q`, on every row: their product and the log2 of their
      ratio.

    Each dim, per-group dim and product also gives its log2, and for each EXTENT_TILES `t`
    below its largest value its tile count `ceil_div(e, t)` and the fill of its tiles
    `e / (ceil_div(e, t) * t)` (extent_tile). The workgroups: a GEMM pair cut into each of
    MACRO_TILES, times its quotient if it has one, and each non-innermost axis of a tensor
    cut into each AXIS_TILES tile times the tensor's other non-innermost axes. With `cu`,
    the compute units of the arch, each workgroup grid also gives its waves `w / cu` and how
    full its last wave is, `w / (ceil_div(w, cu) * cu)`."""
    tensors: dict[str, dict[int, str]] = {}
    for name in sorted(columns):
        match = _DIMS.fullmatch(name)
        if match:
            tensors.setdefault(match.group(1), {})[int(match.group(2))] = name
    dims = {
        role: {
            index: column_terms[name]
            for index, name in found.items()
            if _whole(column_terms[name])
        }
        for role, found in sorted(tensors.items())
    }
    whole_roles, shapes = [], set()
    for role in list(dims):
        indices = sorted(dims[role])
        if indices != sorted(tensors[role]) or indices != list(range(len(indices))):
            continue
        shape = tuple(_digest(dims[role][index].values) for index in indices)
        if shape in shapes:
            del dims[role]
            continue
        shapes.add(shape)
        whole_roles.append(role)
    flat = [
        (role, index, term)
        for role, found in dims.items()
        for index, term in sorted(found.items())
    ]
    held = {_digest(term.values) for _, _, term in flat}

    quotients: list[tuple[set, _Term]] = []
    for (role_a, index_a, a), (role_b, index_b, b) in itertools.permutations(flat, 2):
        if role_a == role_b or not _varies(b):
            continue
        quotient = a.over(b)
        if not (_is_integral(quotient.values) and _varies(quotient)):
            continue
        key = _digest(quotient.values)
        if key in held:
            continue
        held.add(key)
        quotients.append(({(role_a, index_a), (role_b, index_b)}, quotient))
        pool.add("extent", quotient.expr, quotient.values)

    # role -> (index, per-group dim)
    per_group: dict[str, list[tuple[int, _Term]]] = {}
    dim_values = {_digest(term.values) for _, _, term in flat}
    for role, index, dim in flat:
        for owners, quotient in quotients:
            if (role, index) in owners:
                continue
            part = dim.over(quotient)
            if (
                _is_integral(part.values)
                and _varies(part)
                and _digest(part.values) not in dim_values
            ):
                per_group.setdefault(role, []).append((index, part))

    sizes = [term for _, _, term in flat if _varies(term)]
    sizes += [part for parts in per_group.values() for _, part in parts]
    whole_tensors: dict[str, list[_Term]] = {}
    products: dict[tuple[str, int], _Term] = {}
    for role in whole_roles:
        found = dims[role]
        if len(found) < 3:
            continue
        view = [found[index] for index in range(len(found))]
        whole_tensors[role] = view
        views = [(None, view)] + [
            (index, view[:index] + [part] + view[index + 1 :])
            for index, part in per_group.get(role, ())
        ]
        for replaced, terms in views:
            for skipped in range(len(terms)):
                if skipped == replaced:
                    continue
                kept = [t for place, t in enumerate(terms) if place != skipped]
                rest = _product(kept)
                if not _varies(rest):
                    continue
                sizes.append(rest)
                if replaced is None:
                    products[(role, skipped)] = rest

    offered: set[bytes] = set()
    for size in sizes:
        if _digest(size.values) in offered:
            continue
        offered.add(_digest(size.values))
        pool.add("extent", size.expr, size.values)
        log = size.log2()
        pool.add("extent", log.expr, log.values)
        top = size.values.max()
        for tile in EXTENT_TILES:
            if tile >= top:
                continue
            count = size.ceil_div(tile)
            pool.add("extent_tile", count.expr, count.values)
            fill = size.over(count.times(tile))
            pool.add("extent_tile", fill.expr, fill.values)

    def workgroups(grid: _Term) -> None:
        pool.add("workgroup", grid.expr, grid.values)
        if cu is not None:
            count = grid.over(_Term(cu, np.full(len(grid.values), float(cu))))
            pool.add("wave", count.expr, count.values)
            fill = grid.over(grid.ceil_div(cu).times(cu))
            pool.add("wave", fill.expr, fill.values)

    # The N side of a GEMM pair: another tensor's dim or per-group dim, first by name.
    sides = sorted(
        [(role, term) for role, _, term in flat]
        + [(role, part) for role, parts in per_group.items() for _, part in parts],
        key=lambda side: _canonical(side[1].expr),
    )
    for (role, skipped), rest in sorted(products.items()):
        axis = dims[role][skipped]
        for quotient in [None, *(quotient for _, quotient in quotients)]:
            if quotient is None:
                target = axis.values
            else:
                target = axis.values / quotient.values
                if not _is_integral(target):
                    continue
            side = next(
                (
                    term
                    for other, term in sides
                    if other != role and np.array_equal(term.values, target)
                ),
                None,
            )
            if side is None:
                continue
            pair = _product([rest, side])
            pool.add("extent", pair.expr, pair.values)
            aspect = rest.over(side).log2()
            pool.add("extent", aspect.expr, aspect.values)
            for tile_m, tile_n in MACRO_TILES:
                if tile_m >= rest.values.max() or tile_n >= side.values.max():
                    continue
                tiles = [rest.ceil_div(tile_m), side.ceil_div(tile_n)]
                workgroups(_product(tiles if quotient is None else [quotient, *tiles]))

    for role, view in sorted(whole_tensors.items()):
        innermost = _innermost(role, range(len(view)), strides, column_terms)
        members = [index for index in range(len(view)) if index != innermost]
        for index in members:
            axis = view[index]
            if not _varies(axis):
                continue
            others = [view[other] for other in members if other != index]
            for tile in AXIS_TILES:
                if tile < axis.values.max():
                    workgroups(_product(others + [axis.ceil_div(tile)]))


def _column_terms(
    frame: pd.DataFrame,
    names: list[str],
    guards: dict[str, object],
    executable: str | None,
) -> dict[str, _Term]:
    """Each published column as the signature reads it. A column in `guards` (an optional
    feature, with the default a model reads for it when unbound) is
    `value_or_default($name, default)`, and its values are the shared evaluator's on every
    row, the ones that leave it unbound included; any other column is read bare."""
    guarded = sorted(name for name in names if name in guards)
    bare = [name for name in names if name not in guards]
    encoding = derive_categorical_encoding(frame, bare)
    terms = {
        name: _Term("$" + name, _column_values(frame, name, encoding)) for name in bare
    }
    if guarded:
        entries = [guarded_read("$" + name, guards[name]) for name in guarded]
        _, values = evaluate_feature_rows(frame, entries, {}, executable)
        matrix = np.asarray(values, dtype=np.float64).reshape(len(frame), len(entries))
        terms.update(
            (name, _Term(entry, matrix[:, place]))
            for place, (name, entry) in enumerate(zip(guarded, entries))
        )
    return terms


def build_candidates(
    frame: pd.DataFrame,
    columns: list[str],
    presence_columns: list[str],
    catalog_values: dict[str, list[float]] | None,
    max_candidates: int,
    tiles: list[int] = FALLBACK_TILES,
    guards: dict[str, object] | None = None,
    feature_evaluator: str | None = None,
    arch: str | None = None,
) -> tuple[_Pool, dict]:
    """(pool, details): the base columns and presence flags, then the derived templates.

    `guards` maps an optional column to the default it is read with when unbound; every
    candidate over it reads it through `value_or_default`. `arch` is the one arch of the
    rows: its CU_COUNTS entry divides the workgroup grids into waves, and without one (no
    arch, or one CU_COUNTS lacks) the wave template is skipped and says why."""
    pool = _Pool(max_candidates)
    details: dict = {}
    representative: dict[str, str] = {}
    terms = _column_terms(
        frame, [*columns, *presence_columns], guards or {}, feature_evaluator
    )
    for name in sorted(columns):
        kept = pool.add("base", terms[name].expr, terms[name].values)
        if kept is not None:
            representative[name] = kept
    for name in sorted(presence_columns):
        # Whether the tensor is bound, never its identifier's value; a guarded identifier
        # reads -1 (the sentinel an absent tensor has) where it is unbound.
        flag = presence_flag(name, (guards or {}).get(name))
        pool.add("presence", flag, (terms[name].values != -1).astype(float))
    details["constant_columns"] = sorted(
        name for name in columns if name not in representative
    )
    details["grid_tiles"] = list(tiles)
    wave_cu = CU_COUNTS.get(arch) if arch else None
    if wave_cu is not None:
        details["waves"] = f"added: {arch} has {wave_cu} compute units"
    else:
        details["waves"] = (
            f"skipped: no compute-unit count for {arch} in CU_COUNTS"
            if arch
            else "skipped: the rows name no one arch"
        )
        logger.info("feature search: the wave template is %s", details["waves"])
    _derived_candidates(
        pool,
        frame,
        columns,
        representative,
        catalog_values or {},
        list(tiles),
        details,
        terms,
        wave_cu,
    )
    return pool, details


def tile_sizes(catalog_values: dict) -> tuple[list[int], str]:
    """(tiles, source): the integer values of the catalog's tile-like fields (block_m, tile_n,
    ...), else FALLBACK_TILES."""
    found = sorted(
        {
            int(value)
            for field, values in catalog_values.items()
            if _TILE_FIELD.search(field)
            for value in values
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
            and float(value).is_integer()
            and value > 1
        }
    )
    return (found, "catalog") if found else (list(FALLBACK_TILES), "fallback")


def _tier_fields(catalog_values: dict) -> tuple[dict, dict]:
    """(fields that name tiers, why the others do not): 2 to 64 distinct numeric values."""
    usable, skipped = {}, {}
    low, high = TIER_VALUES
    for field, values in sorted(catalog_values.items()):
        numbers = {
            float(value)
            for value in values
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
        if len(numbers) == len(set(map(str, values))) and low <= len(numbers) <= high:
            usable[field] = sorted(numbers)
        else:
            skipped[field] = f"not {low}..{high} distinct numeric values"
    return usable, skipped


def catalog_values_from_tree(tree: Path, engine: str | None) -> dict[str, list]:
    """The numeric metadata values of an engine's KDP kernels, by field.

    `engine` is a UED name or id; None reads every kernel in the tree."""
    from .provenance import load_descriptor_tree

    index = load_descriptor_tree(tree)
    identities = {engine}
    for identity, (_, ued) in index["ued"].items():
        if engine in (identity, ued.get("name")):
            identities.add(identity)
    values: dict[str, set] = {}
    for _, kdp in index["kdp"].values():
        if engine is not None and kdp.get("engine") not in identities:
            continue
        for kernel in kdp.get("kernelDescriptors", []):
            for field, value in (kernel.get("metadata") or {}).items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    values.setdefault(field, set()).add(value)
    return {field: sorted(found) for field, found in sorted(values.items())}


def _folds(group_ids: np.ndarray, seed: int, folds: int) -> np.ndarray:
    """A fold per row: whole problems, shuffled by `seed`, dealt round-robin."""
    problems = np.unique(group_ids)
    order = np.random.default_rng(seed).permutation(len(problems))
    fold_of_problem = np.empty(len(problems), dtype=np.int64)
    fold_of_problem[order] = np.arange(len(problems)) % folds
    return fold_of_problem[np.searchsorted(problems, group_ids)]


class _Trainer:
    """Fits the model a recipe is scored with on the log of the target and predicts it:
    LightGBM with `train`'s parameters (`tree_data`), or the MLP ensemble `train` fits
    (`mlp_data`, with the caller's `fit_mlp` options, its members included, and whole graphs
    held out for its early stopping). One network alone is too noisy to gate on: its seed
    moves the regret about as much as a recipe does."""

    def __init__(self, boost_rounds: int, mlp_options: dict | None, seed: int) -> None:
        self.boost_rounds, self.seed = boost_rounds, seed
        self.mlp_options = dict(mlp_options or {})
        self.fits = 0

    def tree(self, matrix: np.ndarray, label: np.ndarray, seed: int | None = None):
        import lightgbm

        from .train_uhd import TREE_PARAMS

        self.fits += 1
        params = {
            **TREE_PARAMS,
            "seed": self.seed if seed is None else seed,
            "deterministic": True,
            "force_row_wise": True,
        }
        return lightgbm.train(
            params,
            lightgbm.Dataset(matrix, label, params={"verbose": -1}),
            num_boost_round=self.boost_rounds,
        )

    def predict(
        self,
        adapter: str,
        matrix: np.ndarray,
        label: np.ndarray,
        groups: np.ndarray,
        train: np.ndarray,
        test: np.ndarray,
        seed: int | None = None,
    ) -> np.ndarray:
        """The log target predicted on rows `test` by `adapter` fitted on rows `train`,
        seeded `seed` (default: the search's)."""
        seed = self.seed if seed is None else seed
        if adapter == "tree_data":
            return self.tree(matrix[train], label[train], seed).predict(matrix[test])
        from .mlp import fit_mlp

        self.fits += 1
        ensemble, _ = fit_mlp(
            matrix[train],
            label[train],
            **{**self.mlp_options, "seed": seed},
            groups=groups[train],
        )
        return ensemble.predict(np.asarray(matrix[test], dtype=np.float64))


class _Loss:
    """The loss a model is judged by, per graph (a graph's problems on several devices
    averaged): the top-1 regret of a catalog ranker (`evaluate.regret_of` of the row its
    prediction ranks first among a problem's rows, ties to the first row as `evaluate`
    breaks them; a problem with one row is not scored), or the absolute relative error of an
    engine estimate's predicted metric."""

    def __init__(
        self,
        kind: str,
        measured: np.ndarray,
        objective: str,
        graphs: np.ndarray,
        problems: np.ndarray | None,
    ) -> None:
        if kind not in LOSSES:
            raise ValueError(f"the loss must be one of {LOSSES}; got {kind!r}")
        if kind == "regret" and problems is None:
            raise ValueError("a regret needs the problem each row belongs to")
        self.kind, self.measured, self.objective = kind, measured, objective
        self.graphs, self.problems = graphs, problems

    def per_graph(self, rows: np.ndarray, predicted: np.ndarray) -> np.ndarray:
        """The mean loss of each graph among `rows` (ordered by graph id) from `predicted`,
        the log target predicted on them."""
        measured, graphs = self.measured[rows], self.graphs[rows]
        if self.kind == "relative_error":
            losses = np.abs(np.exp(predicted) - measured) / measured
            owners = graphs
        else:
            problems = self.problems[rows]
            key = -predicted if self.objective == "max" else predicted
            order = np.lexsort((np.arange(len(rows)), key, problems))
            ordered = problems[order]
            starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
            ends = np.r_[starts[1:], len(order)]
            losses, owners = [], []
            for start, end in zip(starts, ends):
                if end - start < 2:
                    continue
                values = measured[order[start:end]]
                oracle = values.max() if self.objective == "max" else values.min()
                losses.append(
                    regret_of(float(values[0]), float(oracle), self.objective)
                )
                owners.append(graphs[order[start]])
            losses, owners = np.asarray(losses), np.asarray(owners, dtype=np.int64)
        _, inverse = np.unique(owners, return_inverse=True)
        return np.bincount(inverse, weights=losses) / np.bincount(inverse)


def _paired(baseline: np.ndarray, candidate: np.ndarray) -> tuple[float, float]:
    """(mean, standard error) over graphs of the fall in loss from the baseline to the
    candidate. One graph has no spread to estimate: its error is infinite, so no gain
    counts."""
    difference = baseline - candidate
    count = len(difference)
    error = float(difference.std(ddof=1) / math.sqrt(count)) if count > 1 else math.inf
    return float(difference.mean()), error


def _baseline_values(
    frame: pd.DataFrame, baseline: list, executable: str | None
) -> np.ndarray:
    """The baseline recipe on every row, through the shared evaluator, with the categorical
    encoding `train` derives from the same rows."""
    encoding = derive_categorical_encoding(
        frame, [entry[1:] for entry in baseline if isinstance(entry, str)]
    )
    _, values = evaluate_feature_rows(frame, baseline, encoding, executable)
    return np.asarray(values, dtype=np.float64).reshape(len(frame), len(baseline))


def _cross_validate(
    trainer: _Trainer,
    loss: _Loss,
    matrix: np.ndarray,
    label: np.ndarray,
    fold_of: np.ndarray,
) -> np.ndarray:
    """Per-graph loss of LightGBM over the selection folds (every fold but the gate's), each
    fold predicted by a fit on the other selection folds."""
    selection = np.flatnonzero(~np.isin(fold_of, GATE_FOLDS))
    predicted = np.empty(len(selection))
    for fold in range(FOLDS):
        if fold in GATE_FOLDS:
            continue
        held = fold_of[selection] == fold
        predicted[held] = trainer.predict(
            "tree_data",
            matrix,
            label,
            loss.graphs,
            selection[~held],
            selection[held],
        )
    return loss.per_graph(selection, predicted)


def search_features(
    frame: pd.DataFrame,
    *,
    columns: list[str],
    presence_columns: list[str] = (),
    target: str,
    objective: str,
    groups: pd.Series,
    problems: pd.Series | None = None,
    baseline: list | None = None,
    catalog_values: dict | None = None,
    catalog_source: str | None = None,
    seed: int = 0,
    max_candidates: int = MAX_CANDIDATES,
    omitted: list = (),
    feature_evaluator: str | None = None,
    adapter: str = "tree_data",
    boost_rounds: int = DEFAULT_BOOST_ROUNDS,
    mlp_options: dict | None = None,
    guards: dict[str, object] | None = None,
    arch: str | None = None,
) -> dict:
    """Search what to add to `baseline` over the training rows `frame`; the report, whose
    `recipe` is the features signature: `baseline` itself, or `baseline` plus the derived
    features that won the gate.

    `columns` are the published columns the search may read (already past the exclusion
    rules), `presence_columns` the tensor identifiers it may read only as presence flags,
    `guards` the optional ones among them with the default a model reads when unbound (rows
    that leave them unbound stay in the frame and take it, as the runtime does), `groups`
    the graph each row belongs to: every fold holds whole graphs, so a graph's rows on
    several devices never fall on both sides. `problems` (a catalog ranker's: graph and
    device) makes the loss the top-1 regret within each problem in the `objective`'s
    direction; without it the loss is the relative error of the predicted target. Every
    model fits the log of the target.

    `baseline` defaults to the base columns and presence flags. `seed` deals the folds and
    seeds every fit. `adapter` is the model the recipe will train, and the gate fits it;
    LightGBM ranks and cross-validates the candidates whatever the adapter. `arch`, the
    one arch of the rows, names the compute units the wave template divides by."""
    from .train_uhd import TREE_PARAMS

    started = time.monotonic()
    if adapter not in SEARCH_ADAPTERS:
        raise ValueError(
            f"the search scores a {' or '.join(SEARCH_ADAPTERS)} model, not {adapter!r}"
        )
    measured = pd.to_numeric(frame[target], errors="coerce").to_numpy(dtype=np.float64)
    rows = np.isfinite(measured) & (measured > 0)
    if not rows.any():
        raise ValueError(f"no training row has a positive {target}")
    unusable = int((~rows).sum())
    frame, groups, measured = frame[rows], groups[rows], measured[rows]
    group_ids = pd.factorize(groups)[0]
    if group_ids.max() + 1 < FOLDS:
        raise ValueError(
            f"the search needs at least {FOLDS} training graphs for its {FOLDS} folds; "
            f"got {group_ids.max() + 1}"
        )
    problem_ids = None if problems is None else pd.factorize(problems[rows])[0]
    if problem_ids is not None and not (np.bincount(problem_ids) > 1).any():
        raise ValueError(
            "no problem has two rows to rank, so there is no regret to score; an engine "
            "estimate's rows are scored by their relative error"
        )
    loss = _Loss(
        "relative_error" if problems is None else "regret",
        measured,
        objective,
        group_ids,
        problem_ids,
    )
    tiers, skipped_fields = _tier_fields(catalog_values or {})
    tiles, tile_source = tile_sizes(catalog_values or {})
    pool, details = build_candidates(
        frame,
        list(columns),
        list(presence_columns),
        tiers,
        max_candidates,
        tiles,
        guards,
        feature_evaluator,
        arch,
    )
    candidates = pool.candidates
    if baseline is None:
        anchors = [c for c in candidates if c.template in ("base", "presence")]
        if not anchors:
            raise ValueError("every published column is constant on the training rows")
        baseline = [c.entry for c in anchors]
        base_matrix = np.column_stack([c.values for c in anchors])
    else:
        baseline = list(baseline)
        base_matrix = _baseline_values(frame, baseline, feature_evaluator)
    in_baseline = {_canonical(entry) for entry in baseline}
    offered = [
        c
        for c in candidates
        if c.template in ADDED_TEMPLATES and c.name not in in_baseline
    ]
    label = np.log(measured)
    fold_of = _folds(group_ids, seed, FOLDS)
    selection = np.flatnonzero(~np.isin(fold_of, GATE_FOLDS))
    gate = np.flatnonzero(np.isin(fold_of, GATE_FOLDS))
    trainer = _Trainer(boost_rounds, mlp_options, seed)
    logger.info(
        "feature search: %d row(s), %d graph(s), baseline %d feature(s), %d candidate(s) "
        "to add %s",
        len(frame),
        group_ids.max() + 1,
        len(baseline),
        len(offered),
        pool.counts(),
    )

    ranking, gains, ladder, selected, gate_report = [], [], [], None, None
    if offered:
        # Rank the candidates by their gain in one fit on the selection folds. A catalog
        # ranker's fit reads the label less its problem's mean: what orders one problem's
        # rows, not what tells big problems from small ones, which the regret never sees.
        screen = np.hstack(
            [base_matrix, np.column_stack([c.values for c in offered])]
        ).astype(np.float32)
        screened = label
        if problem_ids is not None:
            means = np.bincount(problem_ids, weights=label) / np.bincount(problem_ids)
            screened = label - means[problem_ids]
        booster = trainer.tree(screen[selection], screened[selection])
        gains = booster.feature_importance("gain")[len(baseline) :]
        ranking = sorted(
            (place for place in range(len(offered)) if gains[place] > 0),
            key=lambda place: (-gains[place], offered[place].name),
        )
        del screen
    if ranking:
        sizes = sorted({min(size, len(ranking)) for size in LADDER})
        base_losses = _cross_validate(trainer, loss, base_matrix, label, fold_of)
        best = None
        for size in sizes:
            matrix = np.hstack(
                [
                    base_matrix,
                    np.column_stack([offered[p].values for p in ranking[:size]]),
                ]
            )
            losses = _cross_validate(trainer, loss, matrix, label, fold_of)
            gain, error = _paired(base_losses, losses)
            step = {
                "added": size,
                "cv_loss": float(losses.mean()),
                "baseline_cv_loss": float(base_losses.mean()),
                "gain": gain,
                "gain_se": error,
            }
            ladder.append(step)
            logger.info(
                "feature search ladder: +%d feature(s), cv loss %.5f (baseline %.5f), "
                "gain %+.5f +- %.5f",
                size,
                step["cv_loss"],
                step["baseline_cv_loss"],
                gain,
                error,
            )
            if best is None or step["cv_loss"] < best["cv_loss"]:
                best = step
        if best["gain"] > SELECT_Z * best["gain_se"]:
            selected = best
    added: list[int] = []
    if selected is not None:
        trial = ranking[: selected["added"]]
        candidate_matrix = np.hstack(
            [base_matrix, np.column_stack([offered[p].values for p in trial])]
        )
        # Each repeat refits both recipes with its own seed. The standard error over graphs
        # holds a fit fixed, and a fit's own luck (an MLP's early stop) moves every graph at
        # once: the gate scores each recipe's per-graph loss averaged over the refits, and
        # every refit must show the gain on its own (one MLP refit can carry it all).
        repeats, totals = [], {"baseline": 0.0, "candidate": 0.0}
        for repeat in range(GATE_REPEATS):
            fit_seed = seed + GATE_SEED_STRIDE * repeat
            scored = {}
            for name, matrix in (
                ("baseline", base_matrix),
                ("candidate", candidate_matrix),
            ):
                predicted = trainer.predict(
                    adapter, matrix, label, group_ids, selection, gate, fit_seed
                )
                scored[name] = loss.per_graph(gate, predicted)
                totals[name] = totals[name] + scored[name] / GATE_REPEATS
            gain, error = _paired(scored["baseline"], scored["candidate"])
            repeats.append(
                {
                    "seed": fit_seed,
                    "baseline_loss": float(scored["baseline"].mean()),
                    "candidate_loss": float(scored["candidate"].mean()),
                    "gain": gain,
                    "gain_se": error,
                }
            )
            logger.info(
                "feature search gate (%s, seed %d): baseline %.5f, candidate %.5f, "
                "gain %+.5f +- %.5f",
                adapter,
                fit_seed,
                repeats[-1]["baseline_loss"],
                repeats[-1]["candidate_loss"],
                gain,
                error,
            )
        gain, error = _paired(totals["baseline"], totals["candidate"])
        passed = gain > GATE_Z * error and all(
            r["gain"] > GATE_REFIT_Z * r["gain_se"] for r in repeats
        )
        gate_report = {
            "model": adapter,
            "graphs": int(len(totals["baseline"])),
            "baseline_loss": float(totals["baseline"].mean()),
            "candidate_loss": float(totals["candidate"].mean()),
            "gain": gain,
            "gain_se": error,
            "z": GATE_Z,
            "refit_z": GATE_REFIT_Z,
            "passed": passed,
            "repeats": repeats,
        }
        logger.info(
            "feature search gate (%s, %d refits averaged): gain %+.5f +- %.5f: %s",
            adapter,
            GATE_REPEATS,
            gain,
            error,
            "passed" if passed else "failed, keeping the baseline",
        )
        if passed:
            added = trial
    recipe = baseline + [offered[p].entry for p in added]
    if added:
        verify_recipe(
            [offered[p].entry for p in added],
            [offered[p] for p in added],
            frame,
            feature_evaluator,
        )
    if not offered:
        decision = "baseline: no candidate to add"
    elif not ranking:
        decision = "baseline: no candidate has any gain"
    elif selected is None:
        decision = (
            f"baseline: no prefix beats it by {SELECT_Z:g} standard error(s) in "
            "cross-validation"
        )
    elif not added:
        decision = f"baseline: the gate gain is within {GATE_Z:g} standard errors"
    else:
        decision = f"searched: {len(added)} feature(s) added, the gate passed"

    def described(place: int) -> dict:
        return {
            "feature": offered[place].name,
            "template": offered[place].template,
            "gain": float(gains[place]),
        }

    return {
        "schema": SCHEMA,
        "target": target,
        "objective": objective,
        "loss": loss.kind,
        "rows": len(frame),
        "rows_without_positive_target": unusable,
        "graphs": int(group_ids.max() + 1),
        "seed": seed,
        "folds": FOLDS,
        "gate_folds": list(GATE_FOLDS),
        "model": {
            "screen": "tree_data",
            "cross_validation": "tree_data",
            "gate": adapter,
            "lightgbm": TREE_PARAMS,
            "boost_rounds": boost_rounds,
            "mlp_options": {
                k: list(v) if isinstance(v, tuple) else v
                for k, v in trainer.mlp_options.items()
            },
        },
        "exclusions": settle_omissions(omitted, recipe),
        "catalog": {
            "source": catalog_source,
            "tier_fields": tiers,
            "skipped_fields": skipped_fields,
            "note": (
                None
                if tiers
                else "no catalog field with 2..64 numeric values: the tier template was skipped"
            ),
        },
        "candidates": {
            "total": len(candidates),
            "offered": len(offered),
            "by_template": {
                template: dict(stat) for template, stat in sorted(pool.stats.items())
            },
            "constant_columns": details["constant_columns"],
            "equal_candidates": pool.equal_candidates(),
            "grid_per_cu": details["grid_per_cu"],
            "waves": details["waves"],
            "grid_tiles": {"tiles": details["grid_tiles"], "source": tile_source},
            "tile_fields": details.get("tile_fields", []),
        },
        "baseline": {"features": len(baseline)},
        "ranking": [described(place) for place in ranking],
        "ladder": ladder,
        "selected": selected,
        "gate": gate_report,
        "decision": decision,
        "chosen": "searched" if added else "baseline",
        "final": {
            "features": len(recipe),
            "added": [described(place) for place in added],
        },
        "model_fits": trainer.fits,
        "wall_seconds": time.monotonic() - started,
        "recipe": recipe,
    }


def verify_recipe(
    recipe: list, kept: list[Candidate], frame: pd.DataFrame, executable: str | None
) -> None:
    """Every row of the recipe through the shared evaluator, against the values the search
    scored: the search's arithmetic must be the runtime's."""
    encoding = derive_categorical_encoding(
        frame, [entry[1:] for entry in recipe if isinstance(entry, str)]
    )
    _, values = evaluate_feature_rows(frame, recipe, encoding, executable)
    expected = np.column_stack([candidate.values for candidate in kept])
    actual = np.asarray(values, dtype=np.float64)
    wrong = ~np.all(np.isclose(actual, expected, rtol=1e-9, atol=0), axis=0)
    if wrong.any():
        names = [kept[c].name for c in np.flatnonzero(wrong)]
        raise ValueError(
            f"the shared evaluator disagrees with the search on {names}; refusing the recipe"
        )


def write_search(report: dict, directory: Path) -> dict[str, Path]:
    """`recipe.json`, the full report and its Markdown summary under `directory`."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        "recipe": directory / RECIPE,
        "report": directory / REPORT,
        "summary": directory / SUMMARY,
    }
    for path, value in (
        (paths["recipe"], report["recipe"]),
        (paths["report"], report),
    ):
        write_json(path, value)
    paths["summary"].write_text(_summary(report), encoding="utf-8", newline="\n")
    return paths


def search_summary(report: dict, paths: dict[str, Path]) -> dict:
    """What `generation_manifest.json` records of a search: what it chose and why."""
    return {
        "report": str(paths["report"]),
        "recipe": str(paths["recipe"]),
        "loss": report["loss"],
        "candidates": report["candidates"]["total"],
        "offered": report["candidates"]["offered"],
        "by_template": {
            template: stat.get("kept", 0)
            for template, stat in report["candidates"]["by_template"].items()
        },
        "baseline_features": report["baseline"]["features"],
        "features": len(report["recipe"]),
        "chosen": report["chosen"],
        "decision": report["decision"],
        "selected": report["selected"],
        "gate": report["gate"],
        "added": [entry["feature"] for entry in report["final"]["added"]],
        "wall_seconds": report["wall_seconds"],
    }


def _summary(report: dict) -> str:
    loss = (
        "mean top-1 regret per problem"
        if report["loss"] == "regret"
        else "mean absolute relative error"
    )
    lines = [
        "# Feature search",
        "",
        f"- target: `{report['target']}` ({report['objective']}), scored by {loss}, "
        f"averaged per graph; {report['folds']} folds by graph (seed {report['seed']}), "
        f"folds {report['gate_folds']} the gate",
        f"- rows: {report['rows']} in {report['graphs']} graphs",
        f"- baseline: {report['baseline']['features']} features",
        f"- candidates: {report['candidates']['total']}, {report['candidates']['offered']} "
        "to add: "
        + ", ".join(
            f"{template} {stat.get('kept', 0)}"
            for template, stat in report["candidates"]["by_template"].items()
        ),
        f"- exclusions: {len(report['exclusions'])} column(s) "
        + ", ".join(
            sorted(
                {
                    f"{reason}"
                    for reason in (e.get("reason") for e in report["exclusions"])
                    if reason
                }
            )
        ),
        f"- decision: {report['decision']}",
        f"- wall time: {report['wall_seconds']:.0f} s, {report['model_fits']} model fits",
    ]
    if report["catalog"]["note"]:
        lines.append(f"- catalog: {report['catalog']['note']}")
    lines.append(f"- waves: {report['candidates']['waves']}")
    if report["ladder"]:
        lines += [
            "",
            "Cross-validation (LightGBM, selection folds):",
            "",
            "| added | cv loss | baseline cv loss | gain | gain se |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {step['added']} | {step['cv_loss']:.5f} | {step['baseline_cv_loss']:.5f} "
            f"| {step['gain']:+.5f} | {step['gain_se']:.5f} |"
            for step in report["ladder"]
        ]
    gate = report["gate"]
    if gate:
        lines += [
            "",
            f"Gate ({gate['model']}, folds {report['gate_folds']}, {gate['graphs']} graphs): "
            f"refits averaged, gain {gate['gain']:+.5f} +- {gate['gain_se']:.5f}, "
            f"{'passed' if gate['passed'] else 'failed'} (needs {gate['z']:g} standard errors "
            f"and {gate['refit_z']:g} on every refit):",
            "",
            "| seed | baseline loss | candidate loss | gain | gain se |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {r['seed']} | {r['baseline_loss']:.5f} | {r['candidate_loss']:.5f} "
            f"| {r['gain']:+.5f} | {r['gain_se']:.5f} |"
            for r in gate["repeats"]
        ]
    if report["final"]["added"]:
        lines += ["", "| added feature | template | gain |", "|---|---|---|"]
        lines += [
            f"| `{entry['feature']}` | {entry['template']} | {entry['gain']:.1f} |"
            for entry in report["final"]["added"]
        ]
    return "\n".join(lines) + "\n"


def add_search_budget_arguments(parser: argparse.ArgumentParser) -> None:
    """The bounds of a search, which `feature-search` and `generate --feature-search` take
    alike."""
    parser.add_argument(
        "--max-candidates",
        type=int,
        default=MAX_CANDIDATES,
        help=f"Refuse a search over more candidates (default: {MAX_CANDIDATES})",
    )


def add_feature_search_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input",
        required=True,
        help="Training rows: a collected .csv/.json corpus or the published .parquet "
        "(never the evaluation slice)",
    )
    parser.add_argument(
        "--target",
        default="tflops",
        help="The measurement column whose log the search explains (default: tflops)",
    )
    parser.add_argument(
        "--objective",
        choices=("min", "max"),
        default="max",
        help="Whether the target is minimised or maximised: the direction a regret picks "
        "the best row in (default: max)",
    )
    parser.add_argument(
        "--loss",
        choices=LOSSES,
        default="regret",
        help="What the search scores: the top-1 regret within each problem (a graph on a "
        "device), for a catalog ranker, or the relative error of the predicted target, for "
        "an engine estimate (default: regret)",
    )
    parser.add_argument(
        "--baseline",
        metavar="JSON_FILE",
        help="The features signature the search adds to (default: every published column "
        "past the exclusion rules, and the presence flags)",
    )
    parser.add_argument(
        "--knobs",
        nargs="+",
        default=[],
        help="Kernel fields the recipe may read (the shipping UED's knobs); the tile "
        "template pairs them with the problem's extents (default: none)",
    )
    parser.add_argument(
        "--group-by",
        nargs="+",
        help="Columns that together identify a graph: rows that agree on all of them stay on "
        "one side of every fold, whatever order they are listed in (default: benchmark, "
        "so a graph measured on several devices stays whole)",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        help="Published columns the search may read (default: the keys of the rows' "
        "`features` column)",
    )
    parser.add_argument(
        "--catalog-values",
        metavar="JSON_FILE",
        help='A JSON file {"field": [values...]} of the values a catalog field takes, '
        "for the tier template",
    )
    parser.add_argument(
        "--descriptor-tree",
        help="Read the catalog values from the metadata of this tree's KDP kernels",
    )
    parser.add_argument(
        "--engine",
        help="With --descriptor-tree: the UED name or id whose kernels count (default: all)",
    )
    parser.add_argument(
        "--arch",
        help="The arch whose compute units (CU_COUNTS) the wave template divides workgroup "
        "grids by (default: the rows' `arch` column when it holds one; else no waves)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Deals the graphs into folds and seeds every fit; `generate --feature-search` "
        "passes its own --seed (default: 0)",
    )
    parser.add_argument(
        "--adapter",
        choices=SEARCH_ADAPTERS,
        default="tree_data",
        help="The model the recipe will train, spelled as `generate --adapter` spells it: "
        "the gate fits it (default: tree_data)",
    )
    parser.add_argument(
        "--num-boost-round",
        type=int,
        default=DEFAULT_BOOST_ROUNDS,
        help=f"LightGBM rounds of every fit (default: {DEFAULT_BOOST_ROUNDS})",
    )
    add_search_budget_arguments(parser)
    parser.add_argument(
        "--feature-evaluator", help="Shared hipdnn_uhd_features executable"
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="New directory for recipe.json, the report and its summary",
    )


def _graph_keys(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """One id per distinct combination of `columns`, numbered by first appearance: rows that
    agree on all of them share a graph, whatever order the columns are listed in."""
    columns = list(dict.fromkeys(columns))
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"--group-by columns absent from the rows: {missing}")
    return frame.groupby(columns, sort=False, dropna=False).ngroup()


def run_feature_search(args: argparse.Namespace) -> int:
    from .correctness import measured_rows
    from .corpus_io import read_corpus_frame
    from .evaluate import resolve_grouping

    try:
        output = Path(args.output_dir).resolve()
        if output.exists():
            raise ValueError("--output-dir must not exist")
        if args.catalog_values and args.descriptor_tree:
            raise ValueError(
                "--catalog-values and --descriptor-tree both name the catalog"
            )
        frame, _ = measured_rows(read_corpus_frame(Path(args.input)), args.target)
        frame = frame.reset_index(drop=True)
        published = set(args.columns or ())
        if not published and "features" in frame.columns:
            # A row publishes only the features it binds: the union over the rows.
            published = set().union(*map(json.loads, frame["features"]))
        if not published:
            raise ValueError(
                "the rows name no published columns: pass --columns, or rows with a "
                "`features` column"
            )
        missing = sorted(published - set(frame.columns))
        if missing:
            raise ValueError(f"published columns absent from the rows: {missing}")
        # Folds hold whole graphs. By default a graph is its benchmark, so one measured on
        # several devices is never on both sides of a split; --group-by names the columns
        # that together identify one.
        keys = _graph_keys(frame, args.group_by or [resolve_grouping(frame).columns[0]])
        problems = None
        if args.loss == "regret":
            # A problem is a graph on a device, as `evaluate` groups one.
            device = [
                c for c in resolve_grouping(frame).columns[1:] if c in frame.columns
            ]
            problems = keys.astype(str)
            for column in device:
                problems = problems + "\x1f" + frame[column].astype(str)
        # No metric: every optional feature is guarded, whichever model reads the recipe.
        columns, identifiers, guards, omitted = search_inputs(
            frame, published, args.knobs, args.knobs, None, args.feature_evaluator
        )
        if args.catalog_values:
            catalog = json.loads(Path(args.catalog_values).read_text(encoding="utf-8"))
            source = str(Path(args.catalog_values).resolve())
        elif args.descriptor_tree:
            catalog = catalog_values_from_tree(Path(args.descriptor_tree), args.engine)
            source = str(Path(args.descriptor_tree).resolve())
        else:
            catalog, source = {}, None
        arch = args.arch
        if arch is None and "arch" in frame.columns:
            arches = frame["arch"].astype(str).str.split(":").str[0].unique()
            arch = arches[0] if len(arches) == 1 else None
        baseline = (
            # Read as `train` reads it: an optional feature some rows leave unbound goes
            # through value_or_default, or the shared evaluator refuses those rows.
            safe_signature(
                json.loads(Path(args.baseline).read_text(encoding="utf-8")),
                None,
                args.feature_evaluator,
            )[0]
            if args.baseline
            else None
        )
        report = search_features(
            frame,
            columns=columns,
            presence_columns=identifiers,
            guards=guards,
            target=args.target,
            objective=args.objective,
            groups=keys,
            problems=problems,
            baseline=baseline,
            catalog_values=catalog,
            catalog_source=source,
            seed=args.seed,
            max_candidates=args.max_candidates,
            omitted=omitted,
            feature_evaluator=args.feature_evaluator,
            adapter=args.adapter,
            boost_rounds=args.num_boost_round,
            arch=arch,
        )
        paths = write_search(report, output)
    except (OSError, TypeError, ValueError, KeyError) as error:
        logger.error("%s", error)
        return 1
    print(
        f"Searched {len(report['recipe'])} feature(s) ({report['decision']}): "
        f"{paths['recipe']}"
    )
    return 0
