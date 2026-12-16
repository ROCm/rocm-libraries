# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""rocKE's shape-generic Winograd ``F(mh x mw, 3 x 3)`` pipeline for the gfx950 conv AOT engines.

The Winograd pipeline of ``benchmarks/common/benchmark_winograd_aot.py`` is a chain of
AOT binaries over NHWC tensors: K1 filter transform (``w -> U``), K2a per-pixel input
maxima (bf16 prescale, split form only), K2 input transform (``x -> V``), K3 a grouped
1x1 implicit-GEMM conv (``V x U -> M``, one group per Winograd bin) and K4 output
transform (``M -> y``). The engines run it as one multi-launch kernel whose
``instance_id`` is the pipeline's label::

    winograd-<io>-F<mh>x<mw>-op=<operand>-ps=<0|1>-k1=<K1>[-k2a=<K2a>]-k2=<K2>
        -k3=implicit:<K3>-k4=<K4>

(the label ``run_case`` prints). Every launch is built from the label: K1 / K2a / K2 /
K4 are the transform specs of :mod:`kernels.common.conv_winograd_fwd_rt` named by
their kernel names, K3 the implicit-GEMM spec of its config (``k3_spec``). The forward
engine takes labels whose K1 reads a forward filter; the dgrad engine takes labels
whose K1 reads the dgrad's own filter (``_dg``): a dense stride-1 3x3 dgrad runs as
the forward over dY with padding ``2 * dilation - pad`` (``dgrad_problem``).

:func:`winograd_plan` is the launch plan of one instance on one problem (grids,
blocks, kernargs, workspace layout); the engines restate it in C++
(``packs/ConvWinogradGeometry.hpp``) and ``tools/winograd_harness.py`` proves the two
agree. K2 binaries built with ``nchw`` read X in NCHW directly (no X transpose).
"""

from __future__ import annotations

import dataclasses
import functools
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from rocke.core.ir import KernelDef

_ARCH = "gfx950"
_WAVE_SIZE = 64
_DTYPES = ("fp16", "bf16")
#: ``kernel_family`` of a Winograd instance (layout NCHW, as the engines' other
#: label-carried families: 2 native NCHW, 3 flex).
KERNEL_FAMILY_WINOGRAD = 4
LAYOUT = "NCHW"
#: Workspace region alignment (U, V, M, e in that order).
WS_ALIGN = 256
#: The launches of an instance, in order; ``k2a`` only for a split-prescale label.
LAUNCHES = ("k1", "k2a", "k2", "k3", "k4")

_LABEL = re.compile(
    r"^winograd-(?P<io>fp16|bf16)-F(?P<mh>\d)x(?P<mw>\d)-op=(?P<op>fp16|bf16)"
    r"-ps=(?P<ps>[01])-k1=(?P<k1>[A-Za-z0-9_]+)(?:-k2a=(?P<k2a>[A-Za-z0-9_]+))?"
    r"-k2=(?P<k2>[A-Za-z0-9_]+)-k3=implicit:(?P<k3>[A-Za-z0-9_]+)-k4=(?P<k4>[A-Za-z0-9_]+)$"
)
_K3 = re.compile(
    r"^wino_rt_k3i_(?P<dt>fp16|bf16)_(?P<tm>\d+)x(?P<tn>\d+)x(?P<tk>\d+)_w(?P<wm>\d+)x(?P<wn>\d+)"
    r"_a(?P<wt>\d+)_(?P<pipe>[a-z0-9]+)_(?P<epi>[a-z]+)_va(?P<va>\d)_vc(?P<vc>\d)$"
)


@dataclass(frozen=True)
class Gfx950ConvWinogradAotSpec:
    """One Winograd instance of a gfx950 conv AOT engine: ``instance_id`` is the
    pipeline label; the other fields restate what the engine's matcher reads."""

    instance_id: str
    dtype: str = "fp16"
    wave_size: int = _WAVE_SIZE
    layout: str = LAYOUT
    kernel_family: int = KERNEL_FAMILY_WINOGRAD


@dataclass(frozen=True)
class WinogradLabel:
    io: str
    mh: int
    mw: int
    op: str
    ps: bool
    k1: str
    k2a: Optional[str]
    k2: str
    k3: str
    k4: str


def strip_label(text: str) -> str:
    """A label as profiles print it: ``route:`` prefix and `` @...`` suffix removed."""
    text = text.strip().split(" @")[0]
    return text[len("route:") :] if text.startswith("route:") else text


def parse_label(instance_id: str) -> Optional[WinogradLabel]:
    m = _LABEL.match(instance_id)
    if not m:
        return None
    return WinogradLabel(
        m["io"], int(m["mh"]), int(m["mw"]), m["op"], m["ps"] == "1",
        m["k1"], m["k2a"], m["k2"], m["k3"], m["k4"],
    )  # fmt: skip


@functools.lru_cache(maxsize=1)
def _stage_specs() -> Dict[str, object]:
    from kernels.common import conv_winograd_fwd_rt as W

    specs = list(W.aot_stage_specs())
    specs += list(getattr(W, "aot_nchw_input_specs", lambda: [])())
    return {s.kernel_name(): s for s in specs}


def stage_spec(name: str):
    """The transform spec a kernel name names (the AOT grid's), or None."""
    return _stage_specs().get(name)


@dataclass(frozen=True)
class K3Config:
    cfg: tuple
    dtype: str
    va: int
    vc: int

    @property
    def tile_m(self) -> int:
        return self.cfg[0]

    @property
    def tile_n(self) -> int:
        return self.cfg[1]

    @property
    def block(self) -> int:
        return self.cfg[3] * self.cfg[4] * _WAVE_SIZE


def k3_config(name: str, arch: str = _ARCH) -> Optional[K3Config]:
    """The implicit-GEMM K3 config a ``wino_rt_k3i_*`` name names, or None."""
    from benchmarks.common.benchmark_winograd_conv import k3_configs, k3_label

    m = _K3.match(name)
    if not m:
        return None
    tag = f"{m['tm']}x{m['tn']}x{m['tk']}_w{m['wm']}x{m['wn']}_a{m['wt']}_{m['pipe']}_{m['epi']}"
    for cfg in k3_configs(arch):
        if k3_label(cfg) == tag:
            return K3Config(tuple(cfg), m["dt"], int(m["va"]), int(m["vc"]))
    return None


def k3_spec(conf: K3Config, arch: str = _ARCH):
    from types import SimpleNamespace

    from benchmarks.common.benchmark_winograd_conv import k3_spec as _k3_spec

    return _k3_spec(conf.cfg, SimpleNamespace(cpg=conf.va, kpg=conf.vc), conf.dtype, arch)


def label_reason(instance_id: str, arch: str = _ARCH) -> Optional[str]:
    """Why ``instance_id`` is not a packageable Winograd instance, or None."""
    from kernels.common import conv_winograd_fwd_rt as W

    if arch != _ARCH:
        return f"Winograd instances are packaged for {_ARCH}, not {arch!r}"
    lab = parse_label(instance_id)
    if lab is None:
        return "not a Winograd pipeline label"
    op, ps = W.pipeline_dtypes((lab.mh, lab.mw), lab.io)
    if lab.ps != ps:
        return f"prescale {int(lab.ps)} disagrees with the tile/dtype rule ({int(ps)})"
    if lab.op not in (op, "fp16"):
        return f"operand {lab.op} not allowed for {lab.io} F{lab.mh}x{lab.mw}"
    tile = (lab.mh, lab.mw)
    for key in ("k1", "k2", "k4") + (("k2a",) if lab.k2a else ()):
        spec = stage_spec(getattr(lab, key))
        if spec is None:
            return f"{key} {getattr(lab, key)} is not an AOT transform binary"
        if spec.io_dtype != lab.io:
            return f"{key} io dtype {spec.io_dtype} != {lab.io}"
        if key != "k2a" and ((spec.mh, spec.mw) != tile or spec.operand_dtype != lab.op):
            return f"{key} tile / operand disagree with the label"
    k1, k2, k4 = stage_spec(lab.k1), stage_spec(lab.k2), stage_spec(lab.k4)
    if k1.stage != "K1" or k2.stage != "K2" or k4.stage != "K4":
        return "stage kinds out of order"
    if lab.k2a and stage_spec(lab.k2a).stage != "K2a":
        return "k2a is not a K2a binary"
    if k2.prescale != lab.ps or k4.prescale != lab.ps:
        return "K2 / K4 prescale disagree with the label"
    if lab.ps and not k2.fused and not lab.k2a:
        return "a split-prescale K2 needs K2a"
    if lab.k2a and (not lab.ps or k2.fused):
        return "K2a only with a split-prescale K2"
    conf = k3_config(lab.k3, arch)
    if conf is None:
        return f"K3 {lab.k3} is not a config of the AOT grid"
    if conf.dtype != lab.op:
        return "K3 dtype != operand dtype"
    if conf.cfg[7] == "default" and conf.vc != 1:
        return "a default-epilogue K3 stores scalars (vc 1)"
    return None


def mirror_label(instance_id: str) -> Optional[str]:
    """The other 16-bit I/O dtype's pipeline with the same transform knobs, when every
    binary of it is in the AOT grid: fp16 -> bf16 turns on the prescale for tiles with a
    side >= 4 (fused K2 at the smallest block of the grid's, else split); None when no
    such pipeline exists."""
    from kernels.common import conv_winograd_fwd_rt as W

    lab = parse_label(instance_id)
    if lab is None:
        return None
    io = "bf16" if lab.io == "fp16" else "fp16"
    op, ps = W.pipeline_dtypes((lab.mh, lab.mw), io)
    if lab.op == "bf16":
        op = "fp16"
    k1, k2, k4 = stage_spec(lab.k1), stage_spec(lab.k2), stage_spec(lab.k4)
    rep = dict(io_dtype=io, operand_dtype=op)
    nk1 = dataclasses.replace(k1, **rep)
    nk4 = dataclasses.replace(k4, prescale=ps, **rep)
    if k2.nchw and ps:
        return None
    if ps and not lab.ps:
        nk2 = dataclasses.replace(k2, prescale=True, fused=False, block_size=256,
                                  lds=(0, 0), tiles_per_thread=1, **rep)  # fmt: skip
        nk2a = W.RtPrescaleSpec(io, nk2.vec)
    elif lab.ps and not ps:
        nk2 = dataclasses.replace(k2, prescale=False, fused=False, block_size=256, **rep)
        nk2a = None
    else:
        nk2 = dataclasses.replace(k2, **rep)
        nk2a = W.RtPrescaleSpec(io, stage_spec(lab.k2a).vec) if lab.k2a else None
    names = [s.kernel_name() for s in (nk1, nk2, nk4)]
    if any(stage_spec(n) is None for n in names):
        return None
    if nk2a is not None and stage_spec(nk2a.kernel_name()) is None:
        return None
    k3 = lab.k3.replace(f"wino_rt_k3i_{lab.op}_", f"wino_rt_k3i_{op}_", 1)
    k2a = f"-k2a={nk2a.kernel_name()}" if nk2a is not None else ""
    out = (
        f"winograd-{io}-F{lab.mh}x{lab.mw}-op={op}-ps={int(ps)}-k1={names[0]}{k2a}"
        f"-k2={names[1]}-k3=implicit:{k3}-k4={names[2]}"
    )
    return out if label_reason(out) is None else None


def is_dgrad(instance_id: str) -> bool:
    lab = parse_label(instance_id)
    return bool(lab) and bool(stage_spec(lab.k1).dgrad)


def launches(instance_id: str) -> Tuple[str, ...]:
    lab = parse_label(instance_id)
    return tuple(k for k in LAUNCHES if k != "k2a" or lab.k2a)


# ---------------------------------------------------------------------------
# Builders (hkp_pack): one per launch, all taking the instance's spec.
# ---------------------------------------------------------------------------


def _spec_reason(spec, arch: str) -> Optional[str]:
    if not isinstance(spec, Gfx950ConvWinogradAotSpec):
        return "expected Gfx950ConvWinogradAotSpec"
    if spec.layout != LAYOUT or spec.kernel_family != KERNEL_FAMILY_WINOGRAD:
        return f"layout / kernel_family is not {LAYOUT} / {KERNEL_FAMILY_WINOGRAD}"
    if spec.wave_size != _WAVE_SIZE:
        return f"wave size {spec.wave_size} is not {_WAVE_SIZE}"
    why = label_reason(spec.instance_id, arch)
    if why:
        return why
    if parse_label(spec.instance_id).io != spec.dtype:
        return "dtype disagrees with the label"
    return None


def _check(spec, arch: str, launch: str) -> WinogradLabel:
    why = _spec_reason(spec, arch)
    if why:
        raise ValueError(f"invalid Winograd instance: {why}")
    if launch not in launches(spec.instance_id):
        raise ValueError(f"the instance has no {launch} launch")
    return parse_label(spec.instance_id)


def _supports(spec, arch: str, launch: str) -> Tuple[bool, str]:
    why = _spec_reason(spec, arch)
    if why:
        return False, why
    if launch not in launches(spec.instance_id):
        return False, f"the instance has no {launch} launch"
    return True, "ok"


def _build_transform(spec, arch: str, launch: str) -> KernelDef:
    from kernels.common import conv_winograd_fwd_rt as W

    lab = _check(spec, arch, launch)
    return W.build_stage(stage_spec(getattr(lab, launch)), arch=arch)


def supports_gfx950_conv_winograd_aot_k1(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> Tuple[bool, str]:
    return _supports(spec, arch, "k1")


def build_gfx950_conv_winograd_aot_k1(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """K1: the filter transform ``w -> U``."""
    return _build_transform(spec, arch, "k1")


def supports_gfx950_conv_winograd_aot_k2a(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> Tuple[bool, str]:
    return _supports(spec, arch, "k2a")


def build_gfx950_conv_winograd_aot_k2a(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """K2a: per-pixel input maxima (split bf16 prescale)."""
    return _build_transform(spec, arch, "k2a")


def supports_gfx950_conv_winograd_aot_k2(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> Tuple[bool, str]:
    return _supports(spec, arch, "k2")


def build_gfx950_conv_winograd_aot_k2(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """K2: the input transform ``x -> V``."""
    return _build_transform(spec, arch, "k2")


def supports_gfx950_conv_winograd_aot_k4(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> Tuple[bool, str]:
    return _supports(spec, arch, "k4")


def build_gfx950_conv_winograd_aot_k4(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """K4: the output transform ``M -> y``."""
    return _build_transform(spec, arch, "k4")


def supports_gfx950_conv_winograd_aot_k3(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> Tuple[bool, str]:
    ok, why = _supports(spec, arch, "k3")
    if not ok:
        return ok, why
    from kernels.common.conv_implicit_gemm import is_valid_spec

    s = k3_spec(k3_config(parse_label(spec.instance_id).k3, arch), arch)
    if s is None or not is_valid_spec(s, arch)[0]:
        return False, "the K3 config is not a valid implicit-GEMM spec"
    return True, "ok"


def build_gfx950_conv_winograd_aot_k3(
    spec: Gfx950ConvWinogradAotSpec, *, arch: str = _ARCH
) -> KernelDef:
    """K3: the grouped 1x1 implicit-GEMM conv ``V x U -> M`` (one group per bin)."""
    from kernels.common.conv_implicit_gemm import build_implicit_gemm_conv

    lab = _check(spec, arch, "k3")
    return build_implicit_gemm_conv(k3_spec(k3_config(lab.k3, arch), arch), arch=arch)


# ---------------------------------------------------------------------------
# The launch plan (the reference the C++ restates)
# ---------------------------------------------------------------------------


def _align(n: int) -> int:
    return (n + WS_ALIGN - 1) // WS_ALIGN * WS_ALIGN


def dgrad_problem(problem):
    """The forward a dense stride-1 3x3 dgrad runs as (``benchmark_winograd_aot``)."""
    p = problem
    return dataclasses.replace(
        p, Hi=p.Ho, Wi=p.Wo, C=p.K, K=p.C, pH=2 * p.dH - p.pH, pW=2 * p.dW - p.pW
    )


def dgrad_reason(problem) -> Optional[str]:
    p = problem
    if p.is_3d or (p.Y, p.X) != (3, 3):
        return "dgrad: 3x3 2-D only"
    if (p.sH, p.sW) != (1, 1):
        return "dgrad: stride 1 only"
    if p.groups != 1:
        return "dgrad: dense only"
    if not (0 <= p.pH <= 2 * p.dH and 0 <= p.pW <= 2 * p.dW):
        return "dgrad: padding 0..2 x dilation only"
    return None


def winograd_plan(instance_id: str, problem, direction: str, x_nchw: bool) -> dict:
    """The launch plan of ``instance_id`` on ``problem`` (a ``ConvProblem`` of the
    engine's direction, NHWC tensors except an NCHW X when ``x_nchw``): ``{"chunks",
    "workspace": {U, V, M, e: (offset, bytes)}, "ws_bytes", "x_chunk", "y_chunk",
    "steps": [(launch, chunk, grid, block, [(arg, value)])]}`` where a pointer argument's
    value is ``("buf", name, offset)``. Raises ``ValueError`` when the instance cannot
    run the problem."""
    from kernels.common import conv_winograd_fwd_rt as W
    from kernels.common.conv_args import ConvArgs

    why = label_reason(instance_id)
    if why:
        raise ValueError(why)
    lab = parse_label(instance_id)
    k1, k2, k4 = stage_spec(lab.k1), stage_spec(lab.k2), stage_spec(lab.k4)
    k2a = stage_spec(lab.k2a) if lab.k2a else None
    if direction == "dgrad":
        if not k1.dgrad:
            raise ValueError("the dgrad engine runs labels with a dgrad K1")
        why = dgrad_reason(problem)
        if why:
            raise ValueError(why)
        problem = dgrad_problem(problem)
    elif direction != "fwd" or k1.dgrad:
        raise ValueError("the forward engine runs labels with a forward K1")
    if k2.nchw != x_nchw:
        raise ValueError("K2 input layout disagrees with X")
    p = problem
    tile = (lab.mh, lab.mw)
    chunks = None
    for c in range(1, p.N + 1):
        if p.N % c:
            continue
        sub = dataclasses.replace(p, N=p.N // c)
        geo = W.RtGeometry(sub, *tile, x_nchw=x_nchw)
        if geo.check(lab.ps):
            continue
        t, g, cg, kg = geo.num_tiles, geo.n2 * p.groups, p.cpg, p.K // p.groups
        if 2 * max(t * g * cg, g * kg * cg, t * g * kg) < 2**31:
            chunks = c
            break
    if chunks is None:
        raise ValueError("no batch split fits the 32-bit offsets")
    sub = dataclasses.replace(p, N=p.N // chunks)
    geo = W.RtGeometry(sub, *tile, x_nchw=x_nchw)
    sizes = geo.buffer_bytes(lab.ps)
    ws, off = {}, 0
    for k in ("U", "V", "M", "e"):
        n = max(sizes[k], 4)
        ws[k] = (off, n)
        off = _align(off + n)
    buf_of = {"w": "w", "u": "U", "x": "x", "v": "V", "e": "e", "mm": "M", "m": "M", "y": "y"}
    bsize = dict(sizes, U=ws["U"][1], V=ws["V"][1], M=ws["M"][1], e=ws["e"][1])

    def stage_step(launch, spec, chunk):
        grid, block, vals = W.stage_launch(spec, geo)
        args = []
        for a in W.stage_signature(spec):
            nm = a["name"]
            if nm in vals:
                args.append((nm, int(vals[nm])))
            elif nm.endswith("_bytes"):
                args.append((nm, int(bsize[buf_of[nm[: -len("_bytes")]]])))
            else:
                buf = buf_of[nm]
                o = chunk * sizes[buf] if buf in ("x", "y") else 0
                args.append((nm, ("buf", buf, o)))
        return (launch, chunk, tuple(int(g) for g in grid), int(block), args)

    # K3: the grouped 1x1 GEMM conv over the tiles (benchmark_winograd_aot.bind_k3).
    conf = k3_config(lab.k3)
    from kernels.common._conv_implicit_gemm_common import ConvProblem

    gp = ConvProblem(N=geo.num_tiles, Hi=1, Wi=1, C=geo.n2 * p.C, K=geo.n2 * p.K,
                     Y=1, X=1, groups=geo.n2 * p.groups)  # fmt: skip
    if gp.cpg % conf.va or gp.kpg % conf.vc:
        raise ValueError("K3 vector widths do not divide C / K per group")
    k3grid = (-(-gp.N_gemm // conf.tile_n), -(-gp.M // conf.tile_m), gp.groups)
    if min(k3grid) <= 0 or k3grid[0] > 65535 or k3grid[1] > 65535 or k3grid[2] > 65535:
        raise ValueError(f"K3 grid {k3grid} not launchable")
    vals = ConvArgs.from_problem(gp, tile_m=conf.tile_m, tile_n=conf.tile_n).to_launch_values(
        0, 0, 0, bsize["V"], bsize["U"], bsize["M"]
    )
    from kernels.common.conv_abi import conv_args_signature

    k3args = []
    for a in conv_args_signature(conf.dtype, is_3d=False):
        nm = a["name"]
        ptr = {"A": "V", "B": "U", "D": "M"}.get(nm)
        k3args.append((nm, ("buf", ptr, 0)) if ptr else (nm, int(vals[nm])))
    steps = [stage_step("k1", k1, 0)]
    for i in range(chunks):
        if k2a is not None:
            steps.append(stage_step("k2a", k2a, i))
        steps.append(stage_step("k2", k2, i))
        steps.append(("k3", i, k3grid, conf.block, k3args))
        steps.append(stage_step("k4", k4, i))
    return {
        "chunks": chunks,
        "workspace": ws,
        "ws_bytes": off,
        "x_chunk": sizes["x"],
        "y_chunk": sizes["y"],
        "steps": steps,
    }
