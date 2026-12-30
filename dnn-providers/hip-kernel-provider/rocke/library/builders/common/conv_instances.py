# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every shipped conv kernel, one at a time: catalog, shapes, build, run, reference.

The shipped convolution kernels are the records of the instance catalogs in
``dispatch/grouped_convolution_instances/`` (``<arch>_<direction>.json``). This
module walks them one instance at a time and takes each through the code the
provider ships with:

* :func:`catalogs` / :func:`catalog_instances` read the catalog files
  (:func:`dispatch.grouped_convolution.load_instance_list`), so a record added
  to a catalog is an instance here with no other change. :class:`ConvInstance`
  is one record; its :attr:`~ConvInstance.id` is stable across catalog edits
  (it ends in the identity's hash, not the record's position).
* :func:`smallest_shapes` derives small problems the instance accepts from its
  own acceptance rule: the dispatcher's admission of the pinned instance
  (``candidate.admits``: the AOT binary's capability check, the direct
  families' knob re-validation, the launch bounds). It starts from the probe
  problem the binary is built against (:func:`kernels.conv.aot_jobs._probe_problem`,
  :func:`kernels.conv.direct_aot_jobs.probe_problem`) and shrinks one extent
  at a time while admission still holds. No corpus and no realistic shapes.
* :func:`build` dispatches the shape with the instance pinned
  (``spec_id=<label>``, :func:`dispatch.grouped_convolution.dispatch_conv_grouped`),
  takes the dispatcher's launch plan (:func:`~dispatch.grouped_convolution.launch_plan_for`)
  and lowers every kernel the plan launches -- the instance and its helpers,
  each from the job ``--compile-all`` builds its identity from -- to LLVM IR
  for COMGR. Host only: no GPU and no compile.
* :func:`compile` turns a :class:`BuiltKernel` into code objects with COMGR,
  for any arch on any host.
* :func:`run` launches every step of the plan on the current GPU (which must
  be of the instance's arch) and returns the output; :func:`reference` is the
  float64 CPU reference of :mod:`builders.common.conv_reference`;
  :func:`judge` holds every output element to its own forward-error bound
  (:func:`error_bound`: one rounded store, the fp32 sum, the additions made
  in the output dtype) and refuses an output that was not written, or a
  reference of zeros that any output would match.

Example (a gfx950 GPU)::

    inst = catalog_instances("gfx950", "fwd")[0]
    for shape in smallest_shapes(inst):
        built = build(inst, shape)
        inputs = make_inputs(inst, shape)
        got = run(compile(built), inputs)
        verdict = judge(built, inputs, got, tol=5e-2)
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import json
import os
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from dispatch import grouped_convolution as gc
from kernels.common.conv_implicit_gemm import ConvProblem
from kernels.conv.kernel_identity import KernelIdentity

__all__ = [
    "BOUND_SAFETY",
    "DEFAULT_SEED",
    "EXACT_PRODUCT_DTYPES",
    "POISON",
    "SMALLEST_NORMAL",
    "UNIT_ROUNDOFF",
    "BuiltKernel",
    "CompiledKernel",
    "ConvInstance",
    "ConvShape",
    "InstanceShapeError",
    "Verdict",
    "admits",
    "buffer_sizes",
    "build",
    "catalog_instances",
    "catalogs",
    "check",
    "compare",
    "compare_to_bound",
    "compile",
    "error_bound",
    "instance_by_id",
    "instances",
    "judge",
    "kernel_def",
    "make_inputs",
    "output_additions",
    "output_buffer",
    "output_dtype",
    "read_instance_ids",
    "reduction_length",
    "reference",
    "reference_magnitude",
    "run",
    "smallest_shape",
    "smallest_shapes",
]

#: The catalog files: ``<arch>_<direction>.json`` in the dispatcher's folder.
_CATALOG_DIR = Path(gc.__file__).resolve().with_name("grouped_convolution_instances")
_CATALOG_NAME = re.compile(r"(?P<arch>gfx[0-9a-z]+)_(?P<direction>fwd|dgrad|wgrad)")

#: Seed of :func:`make_inputs`.
DEFAULT_SEED = 20261218


# ---------------------------------------------------------------------------
# Catalogs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvInstance:
    """One catalog record: a shipped kernel.

    ``index`` is the record's position in its catalog file, ``record`` its
    sparse JSON record and ``identity`` the AOT identity it spells (the key
    its binary is built and dispatched under).
    """

    arch: str
    direction: str
    index: int
    algorithm: str
    dtype: str
    record: Mapping[str, Any] = field(compare=False, hash=False)
    identity: KernelIdentity

    @property
    def label(self) -> str:
        """The identity's lossless name: the dispatcher's ``spec_id``."""
        return self.identity.label()

    @property
    def id(self) -> str:
        """``<arch>/<direction>/<algorithm>/<dtype>/<hash>``: readable, and
        stable while the catalog grows (the hash is the identity's, so a
        record keeps its id when others are added or reordered)."""
        return (
            f"{self.arch}/{self.direction}/{self.algorithm}/{self.dtype}/"
            f"{self.identity.stable_hash()[:10]}"
        )


def catalogs() -> list[tuple[str, str]]:
    """``(arch, direction)`` of every catalog file, sorted."""
    found = []
    for path in _CATALOG_DIR.glob("*.json"):
        m = _CATALOG_NAME.fullmatch(path.stem)
        if m is not None:
            found.append((m["arch"], m["direction"]))
    return sorted(found)


@functools.cache
def _catalog(arch: str, direction: str) -> tuple[ConvInstance, ...]:
    lst = gc.load_instance_list(_CATALOG_DIR / f"{arch}_{direction}.json")
    return tuple(
        ConvInstance(
            arch=arch,
            direction=direction,
            index=i,
            algorithm=identity.algorithm,
            dtype=identity.dtype_a,
            record=lst.record(identity),
            identity=identity,
        )
        for i, identity in enumerate(lst.identities)
    )


def catalog_instances(arch: str, direction: str) -> list[ConvInstance]:
    """The instances of ``arch``'s ``direction`` catalog, in file order."""
    return list(_catalog(arch, direction))


def instance_by_id(instance_id: str) -> ConvInstance:
    """The instance whose :attr:`~ConvInstance.id` (or label) is ``instance_id``."""
    for arch, direction in catalogs():
        for inst in _catalog(arch, direction):
            if instance_id in (inst.id, inst.label):
                return inst
    raise KeyError(f"no catalog instance {instance_id!r}")


def read_instance_ids(path: Path) -> frozenset[str]:
    """The instance ids (or labels) listed in ``path``: one per line, blank
    lines and ``#`` comments ignored."""
    ids = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            ids.add(line)
    return frozenset(ids)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------


class InstanceShapeError(ValueError):
    """An instance no small shape can be derived for, with why."""


@dataclass(frozen=True)
class ConvShape:
    """A 2-D grouped convolution: NHWC activations, KYXC filter, ``C`` and
    ``K`` the totals over ``G`` groups. A dgrad or wgrad shape describes the
    same convolution as its forward one."""

    N: int
    C: int
    K: int
    Hi: int
    Wi: int
    Y: int
    X: int
    G: int = 1
    stride_h: int = 1
    stride_w: int = 1
    pad_h: int = 0
    pad_w: int = 0
    dilation_h: int = 1
    dilation_w: int = 1

    @property
    def cpg(self) -> int:
        return self.C // self.G

    @property
    def kpg(self) -> int:
        return self.K // self.G

    def problem(self) -> ConvProblem:
        return ConvProblem(
            N=self.N,
            Hi=self.Hi,
            Wi=self.Wi,
            C=self.C,
            K=self.K,
            Y=self.Y,
            X=self.X,
            sH=self.stride_h,
            sW=self.stride_w,
            pH=self.pad_h,
            pW=self.pad_w,
            dH=self.dilation_h,
            dW=self.dilation_w,
            groups=self.G,
        )

    def request(self, instance: ConvInstance) -> gc.ConvGroupedRequest:
        """The dispatcher request of this shape with ``instance`` pinned, at
        the LLVM flavor its binary is built for."""
        return gc.ConvGroupedRequest(
            N=self.N,
            C=self.C,
            K=self.K,
            Hi=self.Hi,
            Wi=self.Wi,
            Y=self.Y,
            X=self.X,
            G=self.G,
            stride_h=self.stride_h,
            stride_w=self.stride_w,
            pad_h=self.pad_h,
            pad_w=self.pad_w,
            dilation_h=self.dilation_h,
            dilation_w=self.dilation_w,
            arch=instance.arch,
            dtype=instance.dtype,
            direction=instance.direction,
            spec_id=instance.label,
            llvm_flavor=instance.identity.llvm_flavor,
        )

    def short(self) -> str:
        geometry = (
            f"f{self.Y}x{self.X}-s{self.stride_h}x{self.stride_w}"
            f"-p{self.pad_h}x{self.pad_w}-d{self.dilation_h}x{self.dilation_w}"
        )
        return f"n{self.N}-c{self.C}-k{self.K}-g{self.G}-{self.Hi}x{self.Wi}-{geometry}"


@functools.cache
def _candidates(direction: str) -> dict[str, Any]:
    return {c.name: c for c in gc.conv_grouped_candidates(direction)}


def _candidate(instance: ConvInstance):
    try:
        return _candidates(instance.direction)[instance.label]
    except KeyError:
        raise InstanceShapeError(
            f"{instance.id} is in its catalog but not registered with the dispatcher"
        ) from None


def admits(instance: ConvInstance, shape: ConvShape) -> tuple[bool, str]:
    """The dispatcher's verdict on running ``instance`` on ``shape``."""
    try:
        return _candidate(instance).admits(shape.request(instance))
    except (ValueError, ZeroDivisionError) as e:
        return False, str(e)


def _probe_shape(instance: ConvInstance) -> ConvShape:
    """The problem ``instance``'s binary is built against (the probe of the
    job ``--compile-all`` builds it from), as a shape."""
    ident = instance.identity
    if ident.is_direct:
        from kernels.conv.direct_aot_jobs import (
            DirectCaps,
            direct_job_for_identity,
            probe_problem,
        )

        job = direct_job_for_identity(ident)
        knobs = json.loads(ident.knobs) if ident.knobs else {}
        caps = DirectCaps(**job.caps) if isinstance(job.caps, dict) else job.caps
        p = probe_problem(caps, ident.dtype_a, ident.algorithm, knobs)
        return ConvShape(
            N=p.N,
            C=p.groups * p.cpg,
            K=p.groups * p.kpg,
            Hi=p.H,
            Wi=p.W,
            Y=p.KH,
            X=p.KW,
            G=p.groups,
            stride_h=p.stride,
            stride_w=p.stride,
            pad_h=p.PAD,
            pad_w=p.PAD_W,
            dilation_h=p.dil_h,
            dilation_w=p.dil_w,
        )
    from kernels.conv.aot_jobs import _probe_problem, job_for_identity

    job = job_for_identity(ident)
    p = _probe_problem(job.direction, job.caps)
    if p.is_3d:
        raise InstanceShapeError(f"{instance.id}: a 3-D instance (2-D shapes only)")
    return ConvShape(
        N=p.N,
        C=p.C,
        K=p.K,
        Hi=p.Hi,
        Wi=p.Wi,
        Y=p.Y,
        X=p.X,
        G=p.groups,
        stride_h=p.sH,
        stride_w=p.sW,
        pad_h=p.pH,
        pad_w=p.pW,
        dilation_h=p.dH,
        dilation_w=p.dW,
    )


def _out_extent(size: int, filt: int, stride: int, pad: int, dil: int) -> int:
    return (size + 2 * pad - (filt - 1) * dil - 1) // stride + 1


def _taps_covered(size: int, filt: int, stride: int, pad: int, dil: int) -> bool:
    """Whether every filter tap reads an in-bounds input for some output."""
    out = _out_extent(size, filt, stride, pad, dil)
    rows = [o * stride - pad for o in range(max(out, 0))]
    return all(any(0 <= r + tap * dil < size for r in rows) for tap in range(filt))


def _grid_of(instance: ConvInstance, shape: ConvShape) -> tuple[int, int, int]:
    """Launch grid of ``instance``'s own kernel on ``shape``."""
    plan = gc.launch_plan_for(shape.request(instance), _spec(instance))
    for step in plan.steps:
        if step.identity == instance.identity:
            return tuple(step.grid)
    return tuple(plan.steps[-1].grid)


@functools.cache
def _specs(direction: str) -> dict[str, gc.ConvInstanceSpec]:
    return {
        spec.name: spec
        for spec in gc.registered_conv_grouped_instances(None, direction=direction)
    }


def _spec(instance: ConvInstance) -> gc.ConvInstanceSpec:
    try:
        return _specs(instance.direction)[instance.label]
    except KeyError:
        raise InstanceShapeError(
            f"{instance.id} is not registered with the dispatcher"
        ) from None


#: The values one extent is shrunk through, smallest first.
_LADDER = tuple(
    sorted(
        set(range(1, 17))
        | {20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256}
        | {320, 384, 448, 512, 640, 768, 1024, 2048, 4096}
    )
)


def _with_dim(s: ConvShape, dim: str, v: int) -> ConvShape:
    """``s`` with one extent set (``cpg`` / ``kpg`` per group)."""
    if dim == "cpg":
        return replace(s, C=v * s.G)
    if dim == "kpg":
        return replace(s, K=v * s.G)
    if dim == "G":
        return replace(s, G=v, C=s.cpg * v, K=s.kpg * v)
    return replace(s, **{dim: v})


def _shrink(start: ConvShape, keep) -> ConvShape:
    """A locally smallest shape below ``start`` for which ``keep`` holds:
    each extent in turn takes the smallest ladder value that keeps it, until
    none moves. ``N``, ``Hi``, ``Wi``, ``G`` and the per-group channel counts
    shrink; the filter geometry stays ``start``'s."""

    shape = start
    for _ in range(4):
        moved = False
        for dim in ("N", "G", "cpg", "kpg", "Hi", "Wi"):
            current = getattr(shape, dim)
            for v in _LADDER:
                if v >= current:
                    break
                trial = _with_dim(shape, dim, v)
                if keep(trial):
                    shape, moved = trial, True
                    break
        if not moved:
            break
    return shape


# ---------------------------------------------------------------------------
# What the second shape has to exercise
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rule:
    """A property the second shape should have, so a kernel path the
    smallest shapes never enter runs: ``holds`` judges a shape, ``grow``
    proposes larger (or re-shaped) ones from a shape that lacks it."""

    name: str
    holds: Any
    grow: Any


def _grown(s: ConvShape, dims: Sequence[str], steps: int = 12) -> Iterator[ConvShape]:
    """``s`` with one of ``dims`` raised through the next ``steps`` ladder values."""
    for dim in dims:
        current = getattr(s, dim)
        for v in [v for v in _LADDER if v > current][:steps]:
            yield _with_dim(s, dim, v)


def _nudged(s: ConvShape, dims: Sequence[str], by: int = 3) -> Iterator[ConvShape]:
    """``s`` with one of ``dims`` moved by 1 .. ``by`` either way."""
    for dim in dims:
        for d in range(1, by + 1):
            for v in (getattr(s, dim) + d, getattr(s, dim) - d):
                if v >= 1:
                    yield _with_dim(s, dim, v)


def _axis_reached(
    direction: str, size: int, filt: int, stride: int, pad: int, dil: int
) -> bool:
    """Whether every output index of one axis takes at least one product:
    an input row some filter tap reads (dgrad), an output row whose window
    is not all padding (fwd), a filter tap that reads the image (wgrad)."""
    out = max(_out_extent(size, filt, stride, pad, dil), 0)
    if direction == "dgrad":
        read = {o * stride - pad + t * dil for o in range(out) for t in range(filt)}
        return all(r in read for r in range(size))
    if direction == "fwd":
        return all(
            any(0 <= o * stride - pad + t * dil < size for t in range(filt))
            for o in range(out)
        )
    return _taps_covered(size, filt, stride, pad, dil)


def _unreached(direction: str, s: ConvShape) -> bool:
    """Whether some output element takes no product at all: its value is
    zero, and a kernel or plan that never stores it leaves it unwritten."""
    return not (
        _axis_reached(direction, s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h)
        and _axis_reached(direction, s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w)
    )


def _unreaching(direction: str, s: ConvShape) -> Iterator[ConvShape]:
    """Shapes proposed for an element nothing reaches: the extents moved
    (a strided axis whose last rows no window covers), then, where the
    dispatcher takes the geometry, a stride past the filter (dgrad: rows
    between the windows) or padding wider than the filter's reach (fwd: an
    output window that is all padding), on one axis at a time."""
    yield from (
        replace(s, Hi=s.Hi + dh, Wi=s.Wi + dw)
        for dh in (0, 1, 2, 3)
        for dw in (0, 1, 2, 3)
        if dh or dw
    )
    for k in (1, 2):
        for axis in ("w", "h"):
            filt = s.X if axis == "w" else s.Y
            dil = s.dilation_w if axis == "w" else s.dilation_h
            if direction == "dgrad":
                geometry = {f"stride_{axis}": filt + 1, f"pad_{axis}": 0}
            elif direction == "fwd":
                geometry = {f"pad_{axis}": (filt - 1) * dil + 1}
            else:
                continue
            yield replace(s, Hi=s.Hi * k, Wi=s.Wi * k, **geometry)


def _out_hw(s: ConvShape) -> tuple[int, int]:
    return (
        _out_extent(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h),
        _out_extent(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w),
    )


def _far_edge(size: int, filt: int, stride: int, pad: int, dil: int) -> bool:
    """Whether the far edge of the axis is one a kernel can get wrong: with
    padding, the last output's window ends on the last padding element (it
    reads the far padding as far as the near side is padded); without, at a
    stride above one, the last rows lie past every window (their gradient
    is zero, and someone has to write it)."""
    rest = (size + 2 * pad - (filt - 1) * dil - 1) % stride
    return rest == 0 if pad else stride == 1 or rest != 0


#: Asymmetric geometries tried for an instance the dispatcher admits on any
#: filter geometry (the implicit-GEMM families): stride, padding and dilation
#: differ between the axes, so a kernel that uses one axis' value on the other
#: is wrong somewhere.
_ASYMMETRIC_GEOMETRIES = tuple(
    dict(zip(("stride_h", "stride_w", "pad_h", "pad_w", "dilation_h", "dilation_w"), g))
    for g in (
        (2, 1, 1, 2, 1, 2),
        (1, 2, 2, 1, 2, 1),
        (2, 1, 1, 0, 1, 1),
        (1, 1, 1, 0, 2, 1),
    )
)


def _knobs(instance: ConvInstance) -> dict[str, Any]:
    ident = instance.identity
    return json.loads(ident.knobs) if ident.is_direct and ident.knobs else {}


def _split_degree(instance: ConvInstance, s: ConvShape) -> int:
    """The split-K degree the launch plan runs an implicit-GEMM wgrad
    instance at on ``s`` (its grid z is groups / group_merge times it)."""
    groups = max(1, s.G // max(1, instance.identity.group_merge))
    return _grid_of(instance, s)[2] // groups


def _rules(instance: ConvInstance) -> list[_Rule]:
    """The properties the second shape should have, in the order they are
    taken on; :func:`smallest_shapes` keeps each one the dispatcher admits
    a shape for. Each closes a way a wrong kernel passed on the smallest
    shapes:

    * every filter tap reads the image (a family probed on a one-column
      image leaves the other columns' weight gradient at zero);
    * an output element no product reaches (:func:`_unreached`): a dgrad
      input row no window covers, a forward output whose window is all
      padding. Its value is zero and has to be stored; the poison fails a
      kernel or plan that leaves it. (Its wgrad form, a filter tap that
      reads only padding, cannot hold beside the rule above.)
    * the reduction loop runs at least two iterations (a K loop that drops
      every tile after the first);
    * ``cpg != kpg`` (an input channel offset computed from ``kpg``);
    * asymmetric stride, padding and dilation, for a family that takes any
      geometry (one axis' value used on the other);
    * the channel axis tiled with a partial last tile, and the rows of one
      image tiled with a full tile and a halo of real rows after it (a tail
      or halo path the batch axis alone never reaches);
    * a split-capable wgrad binary launched split;
    * the far edge of both axes reached (:func:`_far_edge`), and distinct H
      and W.
    """
    ident = instance.identity
    direction = instance.direction
    rules: list[_Rule] = [
        _Rule(
            "every tap",
            lambda s: _taps_covered(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h)
            and _taps_covered(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w),
            lambda s: _grown(s, ["Wi", "Hi"]),
        )
    ]
    unreached = _Rule(
        "an element nothing reaches",
        lambda s: _unreached(direction, s),
        lambda s: _unreaching(direction, s),
    )
    if not ident.is_direct:
        rules.append(
            _Rule(
                "geometry",
                lambda s: (s.stride_h, s.pad_h, s.dilation_h)
                != (s.stride_w, s.pad_w, s.dilation_w),
                lambda s: (
                    replace(s, Hi=s.Hi * k, Wi=s.Wi * k, **g)
                    for g in _ASYMMETRIC_GEOMETRIES
                    for k in (1, 2)
                ),
            )
        )
        rules.append(unreached)
        tk, tm, tn = ident.tile_k, ident.tile_m, ident.tile_n
        if direction == "fwd":
            rules.append(
                _Rule(
                    "depth",
                    lambda s: s.cpg * s.Y * s.X > tk,
                    lambda s: _grown(s, ["cpg"]),
                )
            )
        elif direction == "dgrad":
            rules.append(
                _Rule("depth", lambda s: s.kpg > tk, lambda s: _grown(s, ["kpg"]))
            )
        else:
            rules.append(
                _Rule(
                    "depth",
                    lambda s: s.N * _out_hw(s)[0] * _out_hw(s)[1] > 2 * tk,
                    lambda s: _grown(s, ["Hi", "Wi"]),
                )
            )
    else:
        rules.append(unreached)
        knobs = _knobs(instance)
        if knobs.get("ck"):
            ck = int(knobs["ck"])
            rules.append(
                _Rule("depth", lambda s: s.cpg > ck, lambda s: _grown(s, ["cpg"]))
            )
    rules.append(
        _Rule("cpg!=kpg", lambda s: s.cpg != s.kpg, lambda s: _grown(s, ["kpg", "cpg"]))
    )
    if not ident.is_direct:
        # The GEMM's channel axis: N of fwd (kpg) and dgrad (cpg), M of wgrad.
        tile, dim = {"fwd": (tn, "kpg"), "dgrad": (tn, "cpg"), "wgrad": (tm, "kpg")}[
            direction
        ]
        rules.append(
            _Rule(
                "channel tail",
                lambda s: getattr(s, dim) % tile != 0,
                lambda s: itertools.chain(_nudged(s, [dim], by=4), _grown(s, [dim])),
            )
        )
        if direction != "wgrad":
            # GEMM rows of one image (output pixels of fwd, input pixels of
            # dgrad): a full M tile with the row below it and one more pixel
            # still in the image, the tile ending inside an image row.
            def gemm_hw(s: ConvShape) -> tuple[int, int]:
                return _out_hw(s) if direction == "fwd" else (s.Hi, s.Wi)

            rules.append(
                _Rule(
                    "image rows",
                    lambda s: gemm_hw(s)[0] * gemm_hw(s)[1] > tm + gemm_hw(s)[1] + 1,
                    lambda s: _grown(s, ["Hi", "Wi"]),
                )
            )
            rules.append(
                _Rule(
                    "tile inside a row",
                    lambda s: tm % gemm_hw(s)[1] != 0,
                    lambda s: (
                        taller
                        for narrower in _nudged(s, ["Wi"], by=4)
                        for taller in (narrower, *_grown(narrower, ["Hi"], 8))
                    ),
                )
            )
    else:
        knobs = _knobs(instance)
        if knobs.get("tile_k"):
            tkk = int(knobs["tile_k"])
            rules.append(
                _Rule(
                    "channel tail",
                    lambda s: s.kpg % tkk != 0,
                    lambda s: itertools.chain(
                        _nudged(s, ["kpg"], by=8), _grown(s, ["kpg"])
                    ),
                )
            )
        rows = max(
            (
                int(knobs[k])
                for k in ("block_h", "tile_h", "rows_per_seg", "rows_per_chunk")
                if isinstance(knobs.get(k), int)
            ),
            default=0,
        )
        if rows > 1:
            # The rows a tile produces (dgrad: input rows) or reduces (wgrad).
            def image_rows(s: ConvShape) -> bool:
                return (s.Hi if direction == "dgrad" else _out_hw(s)[0]) > rows

            rules.append(
                _Rule("image rows", image_rows, lambda s: _grown(s, ["Hi"], 16))
            )
    if (
        direction == "wgrad"
        and not ident.is_direct
        and (ident.split_k > 1 or ident.two_stage)
    ):
        rules.append(
            _Rule(
                "split",
                lambda s: _split_degree(instance, s) >= 2,
                lambda s: _grown(s, ["Hi", "Wi"]),
            )
        )
    rules.append(
        _Rule(
            "far edge",
            lambda s: _far_edge(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h)
            and _far_edge(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w),
            lambda s: (
                replace(s, Hi=s.Hi + dh, Wi=s.Wi + dw)
                for dh in (0, -1, 1, -2, 2, -3, 3)
                for dw in (0, -1, 1, -2, 2, -3, 3)
                if (dh or dw) and s.Hi + dh >= 1 and s.Wi + dw >= 1
            ),
        )
    )
    rules.append(
        _Rule(
            "H != W",
            lambda s: s.Hi != s.Wi and _out_hw(s)[0] != _out_hw(s)[1],
            lambda s: _nudged(s, ["Wi", "Hi"]),
        )
    )
    return rules


def _take_rules(
    start: ConvShape, rules: Sequence[_Rule], fits
) -> tuple[ConvShape, list[_Rule]]:
    """``start`` grown until it has as many of ``rules`` (in order) as the
    dispatcher admits, and the rules it has: a rule no proposed shape that
    ``fits`` (with the rules already taken) has is dropped, not forced."""
    taken: list[_Rule] = []
    shape = start
    for rule in rules:
        if rule.holds(shape):
            taken.append(rule)
            continue
        for trial in rule.grow(shape):
            if fits(trial) and rule.holds(trial) and all(r.holds(trial) for r in taken):
                shape = trial
                taken.append(rule)
                break
    return shape, taken


#: Batches, image rows and columns tried when the probe problem itself is
#: refused: a family only offered where most of its padded tile (batch tiles
#: included) is real work, or where its tile width is one a sweep of that
#: width would try.
_START_BATCHES = (1, 2, 4, 8)
_START_ROWS = (4, 8, 12, 16, 24, 32, 48, 64)
_START_COLS = tuple(range(8, 513, 8))


def _admitted_start(instance: ConvInstance, probe: ConvShape) -> ConvShape:
    """An admitted shape to shrink from: the probe problem, with a batch of
    two when that is admitted too; when the probe is refused, the smallest
    rescaled batch, image and channel count of the probe's geometry that is
    admitted."""
    ok, why = admits(instance, probe)
    if ok:
        batched = replace(probe, N=max(2, probe.N))
        return batched if admits(instance, batched)[0] else probe
    tried = sorted(
        (
            replace(probe, N=n, Hi=h, Wi=w, C=probe.C * c, K=probe.K * k)
            for n in _START_BATCHES
            for h in _START_ROWS
            for w in _START_COLS
            for c in (1, 2, 4)
            for k in (1, 2, 4)
        ),
        key=lambda s: (s.N * s.Hi * s.Wi * (s.C + s.K), s.N, s.Hi, s.Wi),
    )
    for shape in tried:
        if admits(instance, shape)[0]:
            return shape
    raise InstanceShapeError(
        f"{instance.id}: the dispatcher refuses its own probe problem "
        f"{probe.short()} ({why}) and every rescaled image of it"
    )


def smallest_shapes(instance: ConvInstance) -> list[ConvShape]:
    """Small shapes ``instance`` accepts, smallest first: one or two.

    Both are admitted by the dispatcher. The first keeps the probe's filter
    geometry and is the smallest the shrink finds that still has a batch of
    two, two groups (when the probe is grouped), an output of at least two
    rows and columns, and every filter tap reading the image. The second,
    when it differs, also spans at least two workgroups on every grid axis
    the probe spans several on (a full tile next to a partial one), and has
    every property of :func:`_rules` the dispatcher admits a shape with: a
    reduction loop of two iterations or more, ``cpg != kpg``, asymmetric
    geometry where the family takes any, partial channel tiles, row tiles
    within one image, a split-K launch of a split-capable wgrad binary, the
    far edges reached, distinct H and W. It is grown from the probe to have
    them, then shrunk as far as they hold.

    Raises :class:`InstanceShapeError` naming why when none can be derived
    (an unbuildable identity, a probe the dispatcher refuses, ...).
    """
    try:
        probe = _probe_shape(instance)
    except LookupError as e:
        raise InstanceShapeError(f"{instance.id}: no build job: {e}") from None
    probe = _admitted_start(instance, probe)
    p_ho = _out_extent(probe.Hi, probe.Y, probe.stride_h, probe.pad_h, probe.dilation_h)
    p_wo = _out_extent(probe.Wi, probe.X, probe.stride_w, probe.pad_w, probe.dilation_w)
    floors = {
        "N": min(2, probe.N),
        "G": min(2, probe.G),
        "Ho": min(2, p_ho),
        "Wo": min(2, p_wo),
    }
    taps_h = _taps_covered(
        probe.Hi, probe.Y, probe.stride_h, probe.pad_h, probe.dilation_h
    )
    taps_w = _taps_covered(
        probe.Wi, probe.X, probe.stride_w, probe.pad_w, probe.dilation_w
    )

    def small(s: ConvShape) -> bool:
        ho = _out_extent(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h)
        wo = _out_extent(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w)
        if s.N < floors["N"] or s.G < floors["G"]:
            return False
        if ho < floors["Ho"] or wo < floors["Wo"]:
            return False
        if taps_h and not _taps_covered(s.Hi, s.Y, s.stride_h, s.pad_h, s.dilation_h):
            return False
        if taps_w and not _taps_covered(s.Wi, s.X, s.stride_w, s.pad_w, s.dilation_w):
            return False
        return admits(instance, s)[0]

    first = _shrink(probe, small)
    probe_grid = _grid_of(instance, probe)

    def spans(s: ConvShape) -> bool:
        if not small(s):
            return False
        grid = _grid_of(instance, s)
        return all(g >= 2 for g, pg in zip(grid, probe_grid) if pg >= 2)

    start, taken = _take_rules(probe, _rules(instance), spans)

    def exercises(s: ConvShape) -> bool:
        return spans(s) and all(rule.holds(s) for rule in taken)

    second = _shrink(start, exercises)
    return [first] if second == first else [first, second]


def smallest_shape(instance: ConvInstance) -> ConvShape:
    """The first of :func:`smallest_shapes`."""
    return smallest_shapes(instance)[0]


# ---------------------------------------------------------------------------
# Build and compile
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _llvm_flavor(flavor: str) -> Iterator[None]:
    """Lower to ``flavor`` inside (the flavor an identity is built for)."""
    previous = os.environ.get("ROCKE_LLVM_FLAVOR")
    os.environ["ROCKE_LLVM_FLAVOR"] = flavor
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("ROCKE_LLVM_FLAVOR", None)
        else:
            os.environ["ROCKE_LLVM_FLAVOR"] = previous


def kernel_def(identity: KernelIdentity):
    """The kernel IR of one AOT identity, built from the job ``--compile-all``
    builds it from (the dispatcher's ``build`` for an instance; the same jobs
    for the helpers a plan launches)."""
    from kernels.conv.aot_jobs import job_for_identity, kernel_for_job
    from kernels.conv.direct_aot_jobs import (
        direct_job_for_identity,
        direct_kernel_for_job,
    )

    with _llvm_flavor(identity.llvm_flavor):
        if identity.is_direct:
            job = direct_job_for_identity(identity)
            return direct_kernel_for_job(job, identity.arch, identity.dtype_a)[0]
        job = job_for_identity(identity)
        return kernel_for_job(job, identity.arch, identity.dtype_a)[0]


@dataclass(frozen=True)
class BuiltKernel:
    """An instance built for one shape, on the host: the pinned dispatch
    request, the dispatcher's launch plan and, for every kernel the plan
    launches, its COMGR input (LLVM IR text, ISA name, options)."""

    instance: ConvInstance
    shape: ConvShape
    request: gc.ConvGroupedRequest
    plan: gc.ConvLaunchPlan
    kernels: Mapping[KernelIdentity, Any]

    @property
    def main(self):
        """The COMGR input of the instance's own kernel."""
        return self.kernels[self.instance.identity]

    @property
    def kernel_name(self) -> str:
        return self.main.kernel_name

    @property
    def isa(self) -> str:
        return self.main.isa

    @property
    def llvm_text(self) -> str:
        return self.main.llvm_text


def build(instance: ConvInstance, shape: ConvShape) -> BuiltKernel:
    """Dispatch ``shape`` with ``instance`` pinned, take its launch plan and
    lower every kernel of the plan. Host only: no GPU, no COMGR compile.
    Lowered by the Python engine, whose IR the C++ engine's is held
    byte-identical to.

    Raises ``ValueError`` when the dispatcher refuses the pinned request.
    """
    from rocke.helpers.compile import lower_kernel_for_comgr

    request = shape.request(instance)
    result = gc.dispatch_conv_grouped(request)
    spec = result.spec
    if spec.name != instance.label:
        raise ValueError(f"dispatch picked {spec.name}, not the pinned instance")
    plan = gc.launch_plan_for(request, spec)
    kernels: dict[KernelIdentity, Any] = {}
    for step in plan.steps:
        ident = step.identity
        if ident is None or ident in kernels:
            continue
        with _llvm_flavor(ident.llvm_flavor):
            kernel = result.build() if ident == spec.identity else kernel_def(ident)
            kernels[ident] = lower_kernel_for_comgr(
                kernel, arch=ident.arch, backend="python"
            )
    if instance.identity not in kernels:
        raise ValueError(f"the launch plan of {instance.id} does not launch it")
    return BuiltKernel(instance, shape, request, plan, kernels)


@dataclass(frozen=True)
class CompiledKernel:
    """A :class:`BuiltKernel` and the code object of each of its kernels."""

    built: BuiltKernel
    code_objects: Mapping[KernelIdentity, bytes]


def _older_compiler_note(flavor: str) -> str:
    """Why a compile of ``flavor`` IR may fail here: the loaded COMGR's LLVM
    is older than the flavor's, or ``""``."""
    from rocke.runtime.comgr import loaded_compiler_info

    info = loaded_compiler_info()
    if info is None or info.llvm_version is None:
        return ""
    loaded = info.llvm_version[0]
    if loaded >= int(flavor.removeprefix("llvm")):
        return ""
    return (
        f" (the instance is lowered for {flavor}; the loaded COMGR is LLVM "
        f"{loaded}: ROCKE_COMGR_LIB selects a newer one)"
    )


def compile(built: BuiltKernel) -> CompiledKernel:
    """Compile every kernel of ``built`` with COMGR (any arch, any host).

    A failure names the kernel and, when the loaded COMGR is older than the
    LLVM flavor the instance is lowered for, says so.
    """
    from rocke.helpers.compile import compile_comgr_input

    code_objects = {}
    for ident, comgr_input in built.kernels.items():
        try:
            code_objects[ident] = compile_comgr_input(comgr_input)
        except RuntimeError as e:
            raise RuntimeError(
                f"COMGR failed on {comgr_input.kernel_name} of {built.instance.id}"
                f"{_older_compiler_note(ident.llvm_flavor)}: {e}"
            ) from e
    return CompiledKernel(built, code_objects)


# ---------------------------------------------------------------------------
# Inputs, run, reference
# ---------------------------------------------------------------------------


def _operand_shapes(shape: ConvShape) -> dict[str, tuple[int, ...]]:
    p = shape.problem()
    return {
        "x": (p.N, p.Hi, p.Wi, p.C),
        "y": (p.N, p.Ho, p.Wo, p.K),
        "dy": (p.N, p.Ho, p.Wo, p.K),
        "dx": (p.N, p.Hi, p.Wi, p.C),
        "w": (p.K, p.Y, p.X, p.cpg),
        "dw": (p.K, p.Y, p.X, p.cpg),
        "dw16": (p.K, p.Y, p.X, p.cpg),
    }


#: Input and output buffers of each direction (the dispatcher's operand names).
_IO = {
    "fwd": (("x", "w"), "y"),
    "dgrad": (("dy", "w"), "dx"),
    "wgrad": (("dy", "x"), "dw"),
}


def make_inputs(
    instance: ConvInstance, shape: ConvShape, seed: int = DEFAULT_SEED
) -> dict[str, np.ndarray]:
    """Uniform ``[-1, 1)`` inputs of ``instance``'s direction, stored in its
    dtype, from ``seed``."""
    from rocke.numeric import storage

    rng = np.random.default_rng(seed)
    shapes = _operand_shapes(shape)
    return {
        name: storage.encode(rng.uniform(-1.0, 1.0, shapes[name]), instance.dtype)
        for name in _IO[instance.direction][0]
    }


def reference(
    instance: ConvInstance, shape: ConvShape, inputs: Mapping[str, np.ndarray]
) -> np.ndarray:
    """The float64 output :mod:`builders.common.conv_reference` computes from
    the stored ``inputs``."""
    return _reference(instance, shape, inputs, magnitude=False)


def reference_magnitude(
    instance: ConvInstance, shape: ConvShape, inputs: Mapping[str, np.ndarray]
) -> np.ndarray:
    """The same convolution of the inputs' absolute values: for each output
    element, the sum of ``|a| |b|`` over the products it sums -- the scale
    of the rounding error any order of that sum can make."""
    return _reference(instance, shape, inputs, magnitude=True)


def _reference(
    instance: ConvInstance,
    shape: ConvShape,
    inputs: Mapping[str, np.ndarray],
    *,
    magnitude: bool,
) -> np.ndarray:
    from rocke.numeric import storage

    from builders.common.conv_reference import (
        conv_dgrad_reference,
        conv_fwd_reference,
        conv_wgrad_reference,
    )

    v = {name: storage.decode(a, instance.dtype) for name, a in inputs.items()}
    if magnitude:
        v = {name: np.abs(a) for name, a in v.items()}
    p = shape.problem()
    if instance.direction == "fwd":
        return conv_fwd_reference(v["x"], v["w"], p)
    if instance.direction == "dgrad":
        return conv_dgrad_reference(v["dy"], v["w"], p)
    return conv_wgrad_reference(v["x"], v["dy"], p)


def output_buffer(built: BuiltKernel) -> str:
    """The buffer the plan's last step writes: the direction's output."""
    return built.plan.steps[-1].buffers[2]


def buffer_sizes(built: BuiltKernel) -> dict[str, int]:
    """Bytes of every buffer the launch plan of ``built`` names: the
    direction's inputs in the instance's storage dtype, the output in the
    dtype the plan stores it in, the plan's workspaces and, when the plan
    indexes sub-GEMMs, ``sub_gemms`` (its i32 table). :func:`run` allocates
    exactly these."""
    from rocke.numeric import storage

    plan = built.plan
    inst = built.instance
    shapes = _operand_shapes(built.shape)
    element = storage.host_dtype(inst.dtype).itemsize
    sizes = {
        name: int(np.prod(shapes[name])) * element for name in _IO[inst.direction][0]
    }
    out_name = output_buffer(built)
    out_dtype = plan.buffer_dtypes.get(out_name, inst.dtype)
    sizes[out_name] = (
        int(np.prod(shapes[out_name])) * storage.host_dtype(out_dtype).itemsize
    )
    sizes.update({name: int(n) for name, n in plan.workspaces.items()})
    if plan.num_sub_gemms:
        sizes["sub_gemms"] = np.dtype(np.int32).itemsize * len(plan.sub_gemm_table)
    return sizes


#: Fill byte of a buffer the plan writes whole: NaN in every float dtype, so an
#: element that is never written fails the comparison.
POISON = 0xFF


def run(compiled: CompiledKernel, inputs: Mapping[str, np.ndarray]) -> np.ndarray:
    """Run every step of the plan on the current GPU; return the decoded
    output.

    Inputs are copied in; the output and scratch start as :data:`POISON`
    bytes unless the plan accumulates into them (``zero_outputs`` /
    ``zero_workspaces``), which start at zero as the plan requires.
    """
    from rocke.numeric import storage
    from rocke.runtime import synchronize_and_release
    from rocke.runtime.hip_module import Runtime
    from rocke.runtime.host_buffers import as_u8_buffer
    from rocke.runtime.launcher import KernelLauncher, LaunchConfig

    built = compiled.built
    plan = built.plan
    inst = built.instance
    out_name = output_buffer(built)
    out_dtype = plan.buffer_dtypes.get(out_name, inst.dtype)
    out_host = np.empty(
        _operand_shapes(built.shape)[out_name], dtype=storage.host_dtype(out_dtype)
    )
    sizes = buffer_sizes(built)
    for name, a in inputs.items():
        if a.nbytes != sizes.get(name):
            raise ValueError(
                f"input {name} of {inst.id} has {a.nbytes} bytes, the plan "
                f"sizes it {sizes.get(name)}"
            )
    named = {n for step in plan.steps for n in step.buffers if n is not None}
    unsized = named - set(sizes)
    if unsized:
        raise ValueError(f"the plan of {inst.id} names unsized buffers {unsized}")
    table = None
    if plan.num_sub_gemms:
        table = np.array(plan.sub_gemm_table, dtype=np.int32)
    zeroed = set(plan.zero_outputs) | set(plan.zero_workspaces)
    rt = Runtime()
    ptrs: dict[str, int] = {}
    launchers: list[KernelLauncher] = []
    try:
        for name, nbytes in sizes.items():
            ptrs[name] = rt.alloc(nbytes)
        for name, a in inputs.items():
            rt.memcpy_h2d(ptrs[name], as_u8_buffer(a), a.nbytes)
        if table is not None:
            rt.memcpy_h2d(ptrs["sub_gemms"], table.ctypes.data, table.nbytes)
        for name in set(sizes) - set(inputs) - {"sub_gemms"}:
            rt.memset(ptrs[name], 0 if name in zeroed else POISON, sizes[name])
        for step in plan.steps:
            launcher = KernelLauncher(
                hsaco=compiled.code_objects[step.identity],
                kernel_name=built.kernels[step.identity].kernel_name,
                signature=list(step.signature),
            )
            launchers.append(launcher)
            launcher(
                plan.values(step, ptrs, sizes),
                config=LaunchConfig(grid=step.grid, block=step.block, fence=True),
            )
        synchronize_and_release(0)
        rt.memcpy_d2h(as_u8_buffer(out_host), ptrs[out_name], out_host.nbytes)
    finally:
        synchronize_and_release(0)
        for launcher in launchers:
            launcher.unload()
        for ptr in ptrs.values():
            rt.free(ptr)
    return storage.decode(out_host, out_dtype)


@dataclass(frozen=True)
class Verdict:
    """A comparison's answer: ``passed``, the ``error`` (peak-relative for
    :func:`compare`, the worst error over its bound for
    :func:`compare_to_bound`) and, when it failed, ``why``."""

    passed: bool
    error: float
    why: str = ""


def compare(got: np.ndarray, ref: np.ndarray, *, tol: float) -> Verdict:
    """Judge ``got`` against the float64 ``ref``: every element finite (an
    element left at :data:`POISON` is NaN), neither all zeros (a reference of
    zeros passes any output that stayed zero; an all-zero output is a kernel
    that wrote nothing into a zeroed buffer), and the peak-relative error
    ``max|got - ref| / max(max|ref|, 1)`` below ``tol`` -- the bound of the
    ``--verify`` drivers."""
    from rocke.numeric.compare import peak_relative_error

    refused = _refuse(got, ref)
    if refused is not None:
        return refused
    error = peak_relative_error(got, ref, floor=1.0)
    if not error < tol:
        flat = int(np.abs(got - ref).argmax())
        where = np.unravel_index(flat, got.shape)
        return Verdict(
            False,
            error,
            f"error {error:.3g} >= {tol:g} (worst at {tuple(int(i) for i in where)}: "
            f"got {float(got.flat[flat]):.4g}, want {float(ref.flat[flat]):.4g})",
        )
    return Verdict(True, error)


#: Unit roundoff ``u`` of each output storage dtype: half an ulp, relative,
#: the most one round-to-nearest store can move a value (``2**-p`` for ``p``
#: bits of precision, the implicit one included).
UNIT_ROUNDOFF = {"fp16": 2.0**-11, "bf16": 2.0**-8, "fp32": 2.0**-24}
#: The smallest normal number of each output dtype: a result the store
#: flushes to zero is off by less than this.
SMALLEST_NORMAL = {"fp16": 2.0**-14, "bf16": 2.0**-126, "fp32": 2.0**-126}
#: The safety factor on :func:`error_bound`, whose terms are already worst
#: cases: a correctly rounded store reaches its half ulp on some elements of
#: every output, so the bound keeps a quarter of it as margin -- while a
#: store that truncates (up to a whole ulp) still exceeds it.
BOUND_SAFETY = 1.25
#: Input dtypes whose products an fp32 accumulator holds exactly (11 or 8
#: significand bits each), so a product adds no rounding of its own.
EXACT_PRODUCT_DTYPES = ("fp16", "bf16")


def output_dtype(built: BuiltKernel) -> str:
    """The storage dtype of the plan's output buffer."""
    return built.plan.buffer_dtypes.get(output_buffer(built), built.instance.dtype)


def reduction_length(direction: str, shape: ConvShape) -> int:
    """How many products one output element sums (at most): ``cpg*Y*X``
    (fwd), ``kpg*Y*X`` (dgrad), ``N*Ho*Wo`` (wgrad)."""
    if direction == "fwd":
        return shape.cpg * shape.Y * shape.X
    if direction == "dgrad":
        return shape.kpg * shape.Y * shape.X
    ho, wo = _out_hw(shape)
    return shape.N * ho * wo


def output_additions(built: BuiltKernel) -> int:
    """The split-K degree ``k`` of a plan that accumulates into a zeroed
    16-bit output, else 0 (the output is written once, or accumulated in
    fp32). It is the multiplier of the ``u A_i`` charge of
    :func:`error_bound`: the roundings of the splits' partial sums ``p_j``
    into the output, of which there are two kinds, in total at most ``k``
    times ``u A_i``:

    * each split converts its fp32 partial to the output dtype, off by at
      most ``u |p_j|``; the splits partition the products of the element, so
      ``sum_j |p_j| <= A_i`` and the ``k`` conversions together are off by
      at most ``u A_i`` (not ``k u A_i``);
    * each atomic add rounds the running sum once, off by at most ``u`` times
      its size, and a running sum is at most ``(1 + u) A_i``; the first add
      onto the zeroed output is exact, so ``k - 1`` adds are off by at most
      ``(k - 1) u (1 + u) A_i`` (an add's error is carried through the later
      ones unchanged, never grown). The ``u^2`` part is inside
      :data:`BOUND_SAFETY`.
    """
    plan = built.plan
    if (
        output_buffer(built) in plan.zero_outputs
        and output_dtype(built) != "fp32"
        and plan.split_k > 1
    ):
        return plan.split_k
    return 0


def error_bound(
    built: BuiltKernel,
    inputs: Mapping[str, np.ndarray],
    ref: np.ndarray | None = None,
) -> np.ndarray | None:
    """The forward-error bound of every output element of ``built`` run on
    ``inputs``, or None where the inputs' products are not exact in fp32
    (fp32 / tf32 inputs; :func:`compare`'s peak bound applies there).

    For element ``i`` with reference ``r_i`` and magnitude ``A_i``
    (:func:`reference_magnitude`), out dtype unit roundoff ``u``::

        s (u |r_i| + (n u32 + k u) A_i) + smallest normal

    ``u |r_i|``: one round-to-nearest store of the fp32 sum (a store that
    truncates is off by up to twice that, and fails). ``n u32 A_i``: an fp32
    sum of ``n`` exact products in any order (:func:`reduction_length`).
    ``k u A_i``: the ``k`` split-K partials rounded into the output dtype
    (:func:`output_additions`): ``u A_i`` for the ``k`` conversions together,
    ``(k - 1) u A_i`` for the ``k - 1`` rounded additions. ``s`` is
    :data:`BOUND_SAFETY`; the smallest normal covers a flush to zero.
    Nothing here is fitted to a kernel's measured error.
    """
    inst = built.instance
    dtype = output_dtype(built)
    if inst.dtype not in EXACT_PRODUCT_DTYPES or dtype not in UNIT_ROUNDOFF:
        return None
    if ref is None:
        ref = reference(inst, built.shape, inputs)
    u = UNIT_ROUNDOFF[dtype]
    n = reduction_length(inst.direction, built.shape)
    acc = n * UNIT_ROUNDOFF["fp32"] + output_additions(built) * u
    a = reference_magnitude(inst, built.shape, inputs)
    return BOUND_SAFETY * (u * np.abs(ref) + acc * a) + SMALLEST_NORMAL[dtype]


def _refuse(got: np.ndarray, ref: np.ndarray) -> Verdict | None:
    """The refusals every comparison makes first: a shape mismatch, an
    element left at :data:`POISON` (NaN) or not finite, an all-zero
    reference or output."""
    if got.shape != ref.shape:
        return Verdict(False, float("inf"), f"shape {got.shape} != {ref.shape}")
    finite = np.isfinite(got)
    if not finite.all():
        bad = int((~finite).sum())
        return Verdict(
            False, float("inf"), f"{bad} of {got.size} elements unwritten or not finite"
        )
    if not np.any(ref):
        return Verdict(False, float("inf"), "the reference is all zeros")
    if not np.any(got):
        return Verdict(False, float("inf"), "the output is all zeros")
    return None


def compare_to_bound(got: np.ndarray, ref: np.ndarray, bound: np.ndarray) -> Verdict:
    """Judge ``got`` element by element: :func:`compare`'s refusals, then
    ``|got - ref| <= bound`` everywhere. The verdict's ``error`` is the
    largest ``|got - ref| / bound`` (passes at 1 or below)."""
    refused = _refuse(got, ref)
    if refused is not None:
        return refused
    ratio = np.abs(got - ref) / bound
    error = float(ratio.max())
    if not error <= 1.0:
        flat = int(ratio.argmax())
        where = tuple(int(i) for i in np.unravel_index(flat, got.shape))
        over = int((ratio > 1.0).sum())
        return Verdict(
            False,
            error,
            f"{over} of {got.size} elements over their error bound, worst "
            f"{error:.3g}x at {where}: got {float(got.flat[flat]):.6g}, want "
            f"{float(ref.flat[flat]):.6g} +- {float(bound.flat[flat]):.3g}",
        )
    return Verdict(True, error)


def judge(
    built: BuiltKernel,
    inputs: Mapping[str, np.ndarray],
    got: np.ndarray,
    *,
    tol: float,
) -> Verdict:
    """Judge the output ``got`` of ``built`` run on ``inputs``: against the
    per-element :func:`error_bound` where it applies, else peak-relative
    within ``tol`` (:func:`compare`)."""
    ref = reference(built.instance, built.shape, inputs)
    bound = error_bound(built, inputs, ref)
    if bound is None:
        return compare(got, ref, tol=tol)
    return compare_to_bound(got, ref, bound)


def check(
    instance: ConvInstance, shape: ConvShape, *, tol: float, seed: int = DEFAULT_SEED
) -> Verdict:
    """Build, compile and run ``instance`` on ``shape`` and :func:`judge` the
    output (a GPU of the instance's arch); ``tol`` where the per-element
    bound does not apply."""
    inputs = make_inputs(instance, shape, seed)
    built = build(instance, shape)
    return judge(built, inputs, run(compile(built), inputs), tol=tol)


def instances(
    selected: Sequence[tuple[str, str]] | None = None,
) -> list[ConvInstance]:
    """Every instance of the ``selected`` catalogs (default: all)."""
    return [
        inst
        for arch, direction in (selected if selected is not None else catalogs())
        for inst in _catalog(arch, direction)
    ]
