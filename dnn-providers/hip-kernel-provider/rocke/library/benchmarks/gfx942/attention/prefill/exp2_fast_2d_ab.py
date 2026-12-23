#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A/B sweep that selects the gfx942 tiled 2D bodies whose ``use_exp2_fast`` default is
on.

The rule lives in ``kernels.common.attention_unified`` as the table
``_GFX942_2D_EXP2_FAST_BODIES`` (body key -> group sizes). This script regenerates
that table from measurements on a gfx942 part with 304 compute units. Run it with
``ROCKE_BACKEND=python``, ``ROCKE_LLVM_FLAVOR=llvm24`` and a ``ROCKE_COMGR_LIB`` that
names the COMGR of the compiler pinned in CI, the same one in ``export`` and in
``run``.  The script
does not use torch.

An A/B arm pair is the production factory spec of a paged unified request with the
knob off (arm A, ``au._tiled_spec_from_problem(problem, "gfx942",
overrides={"use_exp2_fast": False})``) and the same spec with only ``use_exp2_fast``
on (arm B). The factory turns the knob on by default for the adopted bodies, so both
arms are built explicitly and the body of a shape is read from the knob-off spec.
A' is arm A's code object loaded a second time: the noise control. A *body* is the
spec's resolved geometry (``au._gfx942_2d_spec_body``); the block size is part of it.
The decision for a body is:

* at least 4 shapes measured;
* every arm passed its numeric gate before and after the timing, in every attempt;
* knob-on output is bitwise equal to knob-off on the ordinary inputs;
* A and A' agree within 1 percent;
* no scratch or VGPR spill growth in the knob-on code object of any shape of the body
  (``isa --all`` output, which ``analyze`` requires for every timed shape). SGPR
  spill lanes are not counted: an SGPR spilled to a VGPR lane costs no scratch
  memory, and the lane register is counted in the VGPR total the A/B times already
  include. The rule is judged at the compiler the sweep ran with, the CI-pinned
  one, and at no other: a compiler older than the sweep's may spill more or less
  and was not timed;
* the bootstrap 95 percent interval of the median of per-shape median ratios lies
  above 1.0, and no shape has an interval wholly below 1.0.

A flipped body is on at every group size if it was measured at three or more group
sizes and every one of them is ahead (``None`` in the table), otherwise only at the
group sizes it was measured at.

``export`` records the compiler and reuses a cached code object only when it was built
by the same compiler from the same emitted IR; ``run`` refuses code objects exported
by another compiler, and ``analyze`` refuses attempts that mix compilers or that
timed different code objects of one shape (each record carries the ``sha256`` of the
two it timed). The statistics are the ones of
``benchmarks.common.attention_ab_stats``. The script imports ``benchmarks`` and
``tests`` (the library's test helpers), so run it from the source tree with the
library installed editable.

The table was decided over three shape lists. ``base`` is the candidate list thinned
to at most eight shapes per body, ``extra`` adds shapes for the thinly covered
bodies (sinks, windows, head size 256) and ``extra2`` adds shapes for the bf16 head
size 128 bodies where ``base`` showed a shape that was behind. ``analyze`` takes the
union of all three lists and every result directory.

Steps (``<out>`` is a scratch directory and ``<L>`` one of the lists ``base``,
``extra`` and ``extra2``; run the first four steps once per list, every file and
directory carrying the list name, then ``analyze`` once over all of them):

    python exp2_fast_2d_ab.py shapes  --list <L> --out <out>/shapes_<L>.json
    python exp2_fast_2d_ab.py export  --shapes <out>/shapes_<L>.json \\
                                      --out <out>/hsaco_<L>
    python exp2_fast_2d_ab.py isa     --out <out>/hsaco_<L> --all \\
                                      --json-out <out>/isa_<L>.json
    python exp2_fast_2d_ab.py run     --shapes <out>/shapes_<L>.json \\
                                      --cache <out>/hsaco_<L> --attempt <n> \\
                                      --out <out>/results_<L>/attempt_<n>.json
    python exp2_fast_2d_ab.py analyze \\
                  --dir <out>/results_base <out>/results_extra <out>/results_extra2 \\
                  --shapes <out>/shapes_base.json <out>/shapes_extra.json \\
                           <out>/shapes_extra2.json \\
                  --isa <out>/isa_base.json <out>/isa_extra.json \\
                        <out>/isa_extra2.json \\
                  --out <out>/analysis.json

``run`` times the stage A and stage B shapes of the list (``--stages A B``, the
default); stage B holds the decode, head size 256 and head size 128 sinks bodies, six
of which are in the table, so a run that drops them regenerates 21 of the 27 rows.
``isa --all`` reads the resources of every exported arm pair, so the spill gate sees
every shape that is timed; ``isa`` with shape ids reads only those.

``shapes`` and ``export`` run on the CPU, ``run`` on the GPU (one fresh process per
attempt, at least five attempts), ``analyze`` on the CPU. A few shapes are in both
``base`` and ``extra``; ``analyze`` merges the attempts of a shape id, so the overlap
only adds samples. ``analyze`` prints the regenerated ``_GFX942_2D_EXP2_FAST_BODIES``
entries and, under their own heading, the rows of the C initializer
``k_gfx942_2d_exp2_fast_bodies`` in ``attention_unified_selectors.cpp`` in that file's
own format; paste both into their tables, with the A/B tables going into the ticket
rather than the repository. ``test_gfx942_2d_exp2fast_c_table.py`` compares the two
tables row by row and ``test_attention_selector_cpp_parity.py`` the decisions they
take, so a row that drifts between the copies fails there.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import time
import zlib
from itertools import accumulate
from pathlib import Path

# The dense A/B driver reads the same module, so the two share one home for the
# medians, percentiles, paired ratios and the compiler check.
from benchmarks.common import attention_ab_stats as STATS

ARCH = "gfx942"
# The shape lists of the in-tree gfx942 prefill benchmarks sit beside this script.
HERE = Path(__file__).resolve().parent
KNOB = "use_exp2_fast"
NUM_CUS_EXPECTED = 304
# Bootstrap resamples: per shape (its paired rounds) and per body (its shapes).
SHAPE_BOOT = 2000
BODY_BOOT = 10000


def _llvm_tool(name):
    """An LLVM tool of the sweep's toolchain: on ``PATH``, else in ``$ROCM_PATH/llvm/bin``
    when ``ROCM_PATH`` is set, else in ``llvm/bin`` beside the loaded COMGR library
    (the CI toolchain keeps its tools there). No install location is assumed."""
    found = shutil.which(name)
    if found:
        return found
    roots = []
    if os.environ.get("ROCM_PATH"):
        roots.append(Path(os.environ["ROCM_PATH"]) / "llvm" / "bin")
    from rocke.runtime.comgr import loaded_compiler_info

    info = loaded_compiler_info()
    if info is not None and info.comgr_path:
        roots.append(Path(info.comgr_path).resolve().parent / "llvm" / "bin")
    for root in roots:
        if (root / name).is_file():
            return str(root / name)
    raise SystemExit(
        f"{name} not found on PATH, in $ROCM_PATH/llvm/bin or beside the loaded COMGR "
        "library; put the toolchain's llvm/bin on PATH"
    )


def compiler_record():
    """The loaded compiler as a plain dict (``rocke.runtime.comgr.CompilerInfo``): the
    identity ``attention_ab_stats.compiler_key`` compares. Raises where no COMGR is
    loaded, since an export or a run without it could not be tied to its binaries."""
    from rocke.runtime.comgr import loaded_compiler_info

    info = loaded_compiler_info()
    if info is None:
        raise SystemExit("no COMGR is loaded: the compiler identity cannot be recorded")
    return dataclasses.asdict(info)


# ---------------------------------------------------------------------------
# Shapes
# ---------------------------------------------------------------------------
def _shape(hq, hkv, d, bs, dtype, seqs, sw=0, sinks=False, origin=""):
    q, k = seqs[0]
    tag = f"h{hq}kv{hkv}d{d}b{bs}_{dtype}_n{len(seqs)}_q{q}k{k}"
    if sw:
        tag += f"_sw{sw}"
    if sinks:
        tag += "_sink"
    return {
        "id": tag,
        "hq": hq,
        "hkv": hkv,
        "d": d,
        "bs": bs,
        "dtype": dtype,
        "seqs": [list(s) for s in seqs],
        "sw": sw,
        "sinks": sinks,
        "origin": origin,
    }


def candidates():
    """Every candidate request: the in-tree gfx942 bench JSONs, then a model grid."""
    out = []
    dmap = {"torch.bfloat16": "bf16", "torch.float16": "fp16"}
    for f, tag in (
        ("aiter_ua_prefill_bench.json", "aiter"),
        ("gpt_oss_sink_prefill_shapes.json", "gptoss"),
        ("gpt_oss_sink_prefill_batched.json", "gptoss_b"),
    ):
        for line in open(HERE / f):
            if not line.strip():
                continue
            r = json.loads(line)
            dt = dmap.get(r.get("q_dtype"))
            if dt is None:
                continue
            ws = r.get("window_size", [-1, -1])
            sw = ws[0] + 1 if ws and ws[0] >= 0 else 0
            out.append(
                _shape(
                    r["num_query_heads"],
                    r["num_kv_heads"],
                    r["head_size"],
                    r["block_size"],
                    dt,
                    [(r["max_seqlen_q"], r["max_seqlen_k"])] * r["num_seqs"],
                    sw=sw,
                    sinks=bool(r.get("has_sinks")),
                    origin=tag,
                )
            )
    for dt in ("bf16", "fp16"):
        for d, heads, bs in (
            (64, (64, 8), 32),
            (64, (32, 4), 16),
            (128, (32, 8), 16),
            (128, (64, 8), 64),
            (128, (40, 40), 16),
        ):
            for n, s in (
                (1, 256),
                (1, 512),
                (1, 768),
                (1, 1024),
                (1, 4096),
                (4, 1024),
                (16, 512),
                (16, 2048),
            ):
                out.append(
                    _shape(heads[0], heads[1], d, bs, dt, [(s, s)] * n, origin="grid")
                )
        for d, heads in ((64, (64, 8)), (128, (32, 8))):
            for n in (1, 8, 64):
                for kv in (256, 512):
                    out.append(
                        _shape(
                            heads[0], heads[1], d, 64, dt, [(1, kv)] * n, origin="dec"
                        )
                    )
        out.append(_shape(32, 8, 64, 16, dt, [(8192, 8192)], sw=4096, origin="grid_sw"))
        out.append(
            _shape(64, 8, 64, 16, dt, [(2048, 2048)], sinks=True, origin="grid_sink")
        )
        out.append(
            _shape(32, 8, 128, 64, dt, [(2048, 2048)], sinks=True, origin="grid_sink")
        )
        for q in (2048, 4096):
            out.append(_shape(16, 2, 256, 16, dt, [(q, q)], origin="grid_d256"))
    for s in (1024, 4096):
        for dt in ("bf16",):
            out.append(
                _shape(32, 8, 128, 64, dt, [(s, s)], sinks=True, origin="grid_sink")
            )
    return out


# bf16, head size 128 shapes of the ``extra2`` list: (query heads, KV heads, block
# size, sequences, query rows = key rows).
_EXTRA2 = (
    (16, 16, 16, 1, 256),
    (16, 16, 16, 1, 512),
    (16, 16, 16, 4, 512),
    (16, 16, 16, 16, 512),
    (32, 8, 16, 4, 512),
    (32, 32, 16, 1, 256),
    (32, 32, 16, 1, 512),
    (32, 32, 16, 1, 768),
    (32, 32, 16, 4, 512),
    (32, 32, 16, 16, 512),
    (40, 8, 16, 1, 256),
    (40, 8, 16, 1, 512),
    (40, 8, 16, 1, 768),
    (40, 8, 16, 4, 512),
    (40, 8, 16, 16, 512),
    (40, 40, 16, 4, 512),
    (64, 8, 16, 1, 256),
    (64, 8, 16, 1, 512),
    (64, 8, 16, 1, 768),
    (64, 8, 16, 4, 512),
    (64, 8, 16, 16, 512),
    (128, 8, 16, 1, 256),
    (128, 8, 16, 1, 512),
    (128, 8, 16, 1, 768),
    (128, 8, 16, 4, 512),
    (128, 8, 16, 16, 512),
    (16, 16, 64, 1, 256),
    (16, 16, 64, 1, 512),
    (16, 16, 64, 4, 512),
    (16, 16, 64, 16, 512),
    (28, 4, 64, 1, 4096),
    (28, 4, 64, 1, 8192),
    (32, 8, 64, 1, 256),
    (32, 8, 64, 1, 768),
    (32, 8, 64, 1, 1024),
    (32, 8, 64, 1, 2048),
    (32, 8, 64, 1, 8192),
    (32, 8, 64, 4, 512),
    (32, 8, 64, 16, 512),
    (32, 32, 64, 1, 256),
    (32, 32, 64, 1, 768),
    (32, 32, 64, 1, 1024),
    (32, 32, 64, 1, 2048),
    (32, 32, 64, 1, 4096),
    (32, 32, 64, 4, 512),
    (32, 32, 64, 16, 512),
    (40, 8, 64, 1, 256),
    (40, 8, 64, 1, 768),
    (40, 8, 64, 1, 1024),
    (40, 8, 64, 1, 2048),
    (40, 8, 64, 1, 4096),
    (40, 8, 64, 1, 8192),
    (40, 8, 64, 4, 512),
    (40, 8, 64, 16, 512),
    (40, 40, 64, 1, 256),
    (40, 40, 64, 1, 768),
    (40, 40, 64, 1, 1024),
    (40, 40, 64, 1, 2048),
    (40, 40, 64, 1, 4096),
    (40, 40, 64, 1, 8192),
    (40, 40, 64, 4, 512),
    (40, 40, 64, 16, 512),
    (64, 4, 64, 1, 512),
    (64, 4, 64, 1, 4096),
    (64, 4, 64, 1, 8192),
    (64, 8, 64, 1, 1024),
    (64, 8, 64, 1, 2048),
    (64, 8, 64, 1, 8192),
    (64, 8, 64, 4, 512),
    (64, 8, 64, 4, 1024),
    (64, 8, 64, 16, 2048),
    (128, 8, 64, 1, 256),
    (128, 8, 64, 1, 768),
    (128, 8, 64, 1, 1024),
    (128, 8, 64, 1, 2048),
    (128, 8, 64, 1, 4096),
    (128, 8, 64, 4, 512),
    (128, 8, 64, 16, 512),
)


def extra_candidates():
    """Shapes giving the thinly covered bodies (sinks, window, head size 256) at least
    4 shapes each."""
    out = []
    for dt in ("bf16", "fp16"):
        for q in (1024, 2048, 4096):
            out.append(
                _shape(64, 8, 64, 16, dt, [(q, q)] * 4, sinks=True, origin="extra")
            )
            out.append(
                _shape(64, 8, 64, 16, dt, [(q, q)] * 2, sinks=True, origin="extra")
            )
            out.append(
                _shape(64, 8, 64, 16, dt, [(q, q)], sinks=True, sw=128, origin="extra")
            )
            out.append(_shape(32, 8, 128, 64, dt, [(q, q)], sinks=True, origin="extra"))
            out.append(_shape(64, 8, 128, 64, dt, [(q, q)], sinks=True, origin="extra"))
        for sw in (128, 1024, 4096):
            for q in (2048, 4096, 8192):
                out.append(_shape(32, 8, 64, 16, dt, [(q, q)], sw=sw, origin="extra"))
        for heads in ((16, 2), (32, 4)):
            for q in (1024, 2048, 4096, 8192):
                out.append(
                    _shape(heads[0], heads[1], 256, 16, dt, [(q, q)], origin="extra")
                )
    return out


def extra2_candidates():
    """Shapes for the bf16 head size 128 bodies where the ``base`` list showed a shape
    that was behind: more query lengths, batch sizes and group sizes at both block
    sizes.
    """
    return [
        _shape(hq, hkv, 128, bs, "bf16", [(q, q)] * n, origin="extra2")
        for hq, hkv, bs, n, q in _EXTRA2
    ]


def body_key(spec):
    """Coarse cohort of a knob-off spec: its kernel name without the group and
    block-size tokens, plus the effective tile."""
    n = spec.kernel_name().replace("rocke_uattn2d_tiled_", "")
    n = re.sub(r"_g\d+(?=_|$)", "", n)
    n = re.sub(r"_h\d+kv\d+(?=_|$)", "", n)
    n = re.sub(r"_b\d+(?=_|$)", "", n)
    n = re.sub(r"_t\d+(?=_|$)", "", n)
    return f"{n}_T{spec.tile_size_eff}"


def off_spec(au, problem):
    """The factory spec with ``use_exp2_fast`` off, whatever the factory default is."""
    return au._tiled_spec_from_problem(problem, ARCH, overrides={KNOB: False})


def body_fine_key(spec):
    return f"b{spec.block_size}|" + body_key(spec)


def group_label(sh, spec):
    """Kind of the body a shape resolves to, for reporting. ``A1``..``A7`` are the
    prefill bodies (``A1`` fp16 and ``A2`` bf16 head size 128 wide transposed, ``A3``
    bf16 and ``A4`` fp16 head size 64 wide transposed, ``A5`` head size 128 narrow,
    ``A6`` narrow, ``A7`` narrow with a window or four waves); ``B_decode``,
    ``B_d256`` and ``B_d128_sinks`` are the bodies measured as a second stage."""
    q = sh["seqs"][0][0]
    flash = spec.use_mfma_32x32x8 and spec.use_transposed_qk_32x32
    if q == 1:
        return "B_decode"
    if sh["d"] == 256:
        return "B_d256"
    if flash:
        if sh["d"] == 128:
            return "A1" if sh["dtype"] == "fp16" else "A2"
        return "A3" if sh["dtype"] == "bf16" else "A4"
    if sh["d"] == 128:
        return "B_d128_sinks" if sh["sinks"] else "A5"
    if sh["sw"] or spec.num_warps == 4:
        return "A7"
    return "A6"


SHAPE_LISTS = {
    "base": candidates,
    "extra": extra_candidates,
    "extra2": extra2_candidates,
}


def build_shapes(list_name="base", cap_fine=8, cap_dec=4):
    """Route every candidate of a list through the factory; keep 2D main-builder shapes
    on the LLVM backend. The ``base`` list is thinned to at most ``cap_fine`` shapes per
    body spread over (q, n, heads), always keeping the extreme cells; the other lists
    are kept whole. A shape's body is read from its knob-off spec.
    """
    import kernels.common.attention_unified as au

    au._RESOLVED_ATTENTION_ARCH = ARCH
    seen = set()
    keep = {}
    dropped = []
    for sh in SHAPE_LISTS[list_name]():
        key = (
            sh["hq"],
            sh["hkv"],
            sh["d"],
            sh["bs"],
            sh["dtype"],
            tuple(map(tuple, sh["seqs"])),
            sh["sw"],
            sh["sinks"],
        )
        if key in seen:
            continue
        seen.add(key)
        problem = make_problem(au, sh, NUM_CUS_EXPECTED)
        path = problem.select_path(ARCH)
        if path != "2d":
            dropped.append({"id": sh["id"], "why": path})
            continue
        if au._gfx942_4warp_fast(problem, ARCH):
            dropped.append({"id": sh["id"], "why": "4warp gqa builder"})
            continue
        backend = au._select_2d_compile_backend(problem, ARCH)
        if backend != "llvm":
            dropped.append({"id": sh["id"], "why": f"backend {backend}"})
            continue
        spec = off_spec(au, problem)
        sh = dict(
            sh,
            body=body_key(spec),
            body_fine=body_fine_key(spec),
            group=group_label(sh, spec),
            kernel=spec.kernel_name(),
        )
        sh["stage"] = "A" if sh["group"].startswith("A") else "B"
        keep.setdefault(sh["body_fine"], []).append(sh)
    out = []
    for fine, lst in sorted(keep.items()):
        if list_name != "base":
            out += lst
            continue
        cap = cap_dec if lst[0]["group"] == "B_decode" else cap_fine
        lst.sort(
            key=lambda s: (
                s["seqs"][0][0],
                len(s["seqs"]),
                s["hq"],
                s["hkv"],
                s["sw"],
                s["id"],
            )
        )
        if len(lst) > cap:
            idx = sorted({round(i * (len(lst) - 1) / (cap - 1)) for i in range(cap)})
            lst = [lst[i] for i in idx]
        out += lst
    return out, dropped


def num_blocks_of(sh):
    return sum(-(-kv // sh["bs"]) for _, kv in sh["seqs"]) + 8


def make_problem(au, sh, num_cus):
    seqs = sh["seqs"]
    return au.UnifiedAttentionProblem(
        total_q=sum(q for q, _ in seqs),
        num_seqs=len(seqs),
        num_query_heads=sh["hq"],
        num_kv_heads=sh["hkv"],
        head_size=sh["d"],
        block_size=sh["bs"],
        max_seqlen_q=max(q for q, _ in seqs),
        max_seqlen_k=max(k for _, k in seqs),
        dtype=sh["dtype"],
        sliding_window=sh["sw"],
        use_sinks=sh["sinks"],
        num_cus=num_cus,
        num_kv_blocks=num_blocks_of(sh),
    )


def arm_specs(au, problem):
    """Arm A (knob off) and arm B (knob on): the factory spec, differing only in the
    knob."""
    base = off_spec(au, problem)
    knob = au._tiled_spec_from_problem(problem, ARCH, overrides={KNOB: True})
    diff = [
        f.name
        for f in dataclasses.fields(base)
        if getattr(base, f.name) != getattr(knob, f.name)
    ]
    assert diff == [KNOB], f"arms differ in {diff}"
    assert not base.use_exp2_fast and knob.use_exp2_fast
    return base, knob


def spec_key(spec, backend):
    return hashlib.sha256((repr(spec) + "|" + backend).encode()).hexdigest()[:16]


def build_kernel(spec, backend):
    from kernels import build_unified_attention_2d_tiled

    assert backend == "llvm", backend
    return build_unified_attention_2d_tiled(spec, arch=ARCH)


def ir_sha256(kernel):
    """Digest of the kernel's emitted IR: what the builders of this tree produce for
    the spec, before any compiler sees it."""
    from rocke.core.ir_print import print_ir

    return hashlib.sha256(print_ir(kernel).encode()).hexdigest()


def compile_kernel_object(kernel):
    from rocke.helpers.compile import compile_kernel

    art = compile_kernel(kernel, arch=ARCH, capture_ir_text=False)
    return art.hsaco, art.kernel_name


def _import_au():
    import kernels.common.attention_unified as au

    return au


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def _export_one(args):
    outdir, key, sh, num_cus, which, compiler = args
    au = _import_au()
    # A forkserver or spawn worker does not inherit the parent's arch pin.
    au._RESOLVED_ATTENTION_ARCH = ARCH
    problem = make_problem(au, sh, num_cus)
    base, knob = arm_specs(au, problem)
    backend = au._select_2d_compile_backend(problem, ARCH)
    spec = base if which == "A" else knob
    path = Path(outdir) / f"{key}.hsaco"
    meta = Path(outdir) / f"{key}.json"
    kernel = build_kernel(spec, backend)
    ir_digest = ir_sha256(kernel)
    # The key names the spec and the backend only. A cached code object is reused
    # only when it was built by this compiler from this tree's IR for the spec.
    if path.exists() and meta.exists():
        cached = json.loads(meta.read_text())
        if (
            STATS.compiler_key(cached.get("compiler")) == STATS.compiler_key(compiler)
            and cached.get("ir_sha256") == ir_digest
        ):
            return key, cached, "cached"
    t0 = time.time()
    hsaco, kname = compile_kernel_object(kernel)
    path.write_bytes(hsaco)
    info = {
        "kernel_name": kname,
        "backend": backend,
        "sha256": hashlib.sha256(hsaco).hexdigest(),
        "ir_sha256": ir_digest,
        "compiler": compiler,
        "secs": time.time() - t0,
    }
    meta.write_text(json.dumps(info))
    return key, info, "compiled"


def cmd_export(a):
    import concurrent.futures as cf

    au = _import_au()
    shapes = json.loads(Path(a.shapes).read_text())
    au._RESOLVED_ATTENTION_ARCH = ARCH
    compiler = compiler_record()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = {}
    index = {}
    dropped = []
    for sh in shapes:
        problem = make_problem(au, sh, a.num_cus)
        path = problem.select_path(ARCH)
        if path != "2d":
            dropped.append({"id": sh["id"], "path": path})
            continue
        base, knob = arm_specs(au, problem)
        backend = au._select_2d_compile_backend(problem, ARCH)
        assert backend == "llvm" and not au._gfx942_4warp_fast(problem, ARCH), sh["id"]
        ka, kb = spec_key(base, backend), spec_key(knob, backend)
        index[sh["id"]] = {"A": ka, "B": kb, "backend": backend}
        jobs.setdefault(ka, (str(out), ka, sh, a.num_cus, "A", compiler))
        jobs.setdefault(kb, (str(out), kb, sh, a.num_cus, "B", compiler))
    print(
        f"{len(shapes)} shapes, {len(index)} route to 2d, {len(dropped)} dropped, "
        f"{len(jobs)} unique code objects",
        flush=True,
    )
    info = {}
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for key, meta, st in ex.map(_export_one, list(jobs.values())):
            info[key] = meta
            print(
                f"  {key} {st} {meta['backend']} {meta['kernel_name'][:90]} "
                f"{meta.get('secs', 0):.1f}s",
                flush=True,
            )
    # Per-arm names must differ (a cache alias would make the A/B vacuous).
    for sid, ent in index.items():
        assert info[ent["A"]]["kernel_name"] != info[ent["B"]]["kernel_name"], sid
        assert (
            info[ent["A"]]["sha256"] != info[ent["B"]]["sha256"]
        ), f"identical code object {sid}"
        ent["kernel_name_A"] = info[ent["A"]]["kernel_name"]
        ent["kernel_name_B"] = info[ent["B"]]["kernel_name"]
    (out / "index.json").write_text(
        json.dumps(
            {
                "index": index,
                "dropped": dropped,
                "objects": info,
                "compiler": compiler,
                "num_cus": a.num_cus,
            },
            indent=1,
        )
    )
    print("compiler:", compiler)


# ---------------------------------------------------------------------------
# isa
# ---------------------------------------------------------------------------
def elf_of(hsaco_path):
    """The AMDGPU ELF of a code object; a hipcc one is a clang offload bundle."""
    p = Path(hsaco_path)
    if not p.read_bytes().startswith(b"__CLANG_OFFLOAD_BUNDLE__"):
        return p
    out = p.with_suffix(".elf")
    if not out.exists():
        subprocess.run(
            [
                _llvm_tool("clang-offload-bundler"),
                "--unbundle",
                "--type=o",
                "--targets=hipv4-amdgcn-amd-amdhsa--gfx942",
                f"--input={p}",
                f"--output={out}",
            ],
            check=True,
            capture_output=True,
        )
    return out


def _disasm(hsaco_path):
    hsaco_path = elf_of(hsaco_path)
    objdump = _llvm_tool("llvm-objdump")
    txt = subprocess.run(
        [objdump, "-d", str(hsaco_path)], capture_output=True, text=True, check=True
    ).stdout
    return txt


_INST = re.compile(r"^\t(?P<text>[^/]*?)\s*//\s*(?P<addr>[0-9A-Fa-f]{8,16}):")
_TGT = re.compile(r"<[^+>]+\+0x(?P<off>[0-9a-fA-F]+)>")


def kv_loop(txt):
    """The backward loop whose body holds the most MFMAs (the KV loop): the branch
    targets are `<kernel+0xOFF>` comments, the instruction address the `// ADDR:` one.
    """
    base = None
    insts = []
    for ln in txt.splitlines():
        m = re.match(r"^([0-9a-f]+) <[^>]+>:", ln)
        if m and base is None:
            base = int(m.group(1), 16)
            continue
        m = _INST.match(ln)
        if m:
            insts.append((int(m.group("addr"), 16), m.group("text").strip(), ln))
    best = None
    for i, (addr, text, ln) in enumerate(insts):
        if not text.startswith("s_cbranch") and not text.startswith("s_branch"):
            continue
        t = _TGT.search(ln)
        if not t:
            continue
        tgt = base + int(t.group("off"), 16)
        if tgt >= addr:
            continue
        seg = [x[1] for x in insts if tgt <= x[0] <= addr]
        mfma = sum(1 for x in seg if "v_mfma" in x)
        if best is None or mfma > best[0]:
            best = (mfma, tgt, addr, seg)
    return best


def isa_counts(seg):
    def n(pred):
        return sum(1 for x in seg if pred(x))

    ops = [x.split()[0] for x in seg]
    valu = sum(
        1
        for o in ops
        if o.startswith("v_")
        and not o.startswith("v_mfma")
        and not o.startswith("v_accvgpr")
    )
    return {
        "insts": len(seg),
        "v_mfma": n(lambda x: "v_mfma" in x),
        "valu_non_mfma": valu,
        "v_exp_f32": n(lambda x: x.startswith("v_exp_f32")),
        "v_cndmask": n(lambda x: x.startswith("v_cndmask")),
        "v_ldexp_f32": n(lambda x: x.startswith("v_ldexp_f32")),
        "cmp_m126": n(lambda x: x.startswith("v_cmp") and "0xc2fc0000" in x),
        "add_64": n(lambda x: x.startswith("v_add_f32") and "0x42800000" in x),
        "mul_2m64": n(lambda x: x.startswith("v_mul_f32") and "0x1f800000" in x),
        "s_waitcnt": n(lambda x: x.startswith("s_waitcnt")),
        "ds_read": n(lambda x: x.startswith("ds_read")),
        "sched_barrier": n(lambda x: x.startswith("s_sched_barrier")),
    }


def res_of(hsaco_path):
    from rocke.analysis.isa import analyze_hsaco

    a = analyze_hsaco(
        elf_of(hsaco_path),
        objdump=_llvm_tool("llvm-objdump"),
        readelf=_llvm_tool("llvm-readelf"),
    )
    r = a.resources
    return {
        "vgpr": r.vgpr_count,
        "agpr": r.agpr_count,
        "sgpr": r.sgpr_count,
        "lds": r.lds_bytes,
        "scratch": r.scratch_bytes,
        "raw": dict(r.raw),
    }


def cmd_isa(a):
    d = Path(a.out)
    idx = json.loads((d / "index.json").read_text())
    ids = sorted(idx["index"]) if a.all else a.ids
    if not ids:
        raise SystemExit("isa: give shape ids or --all")
    res = {}
    for sid in ids:
        ent = idx["index"][sid]
        row = {}
        for arm in ("A", "B"):
            p = d / f"{ent[arm]}.hsaco"
            txt = _disasm(p)
            best = kv_loop(txt)
            row[arm] = {"loop": isa_counts(best[3]) if best else None, "res": res_of(p)}
            if a.dump:
                (d / f"{ent[arm]}.s").write_text(txt)
                if best:
                    (d / f"{ent[arm]}.kvloop.s").write_text("\n".join(best[3]))
        res[sid] = row
        print(sid, json.dumps(row, indent=1))
    Path(a.json_out).write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------
# run (GPU)
# ---------------------------------------------------------------------------
def make_inputs(sh, seed):
    """Host inputs of one shape: values rounded to the dtype (``*_f32`` keeps them as
    f32 for the reference), the random page order and the sequence tables."""
    import numpy as np
    from rocke.numeric import storage

    rng = np.random.default_rng(seed)
    nb = num_blocks_of(sh)
    total_q = sum(q for q, _ in sh["seqs"])

    def half(shape):
        stored = storage.encode(
            rng.standard_normal(shape).astype(np.float32), sh["dtype"]
        )
        return stored, storage.decode(stored, sh["dtype"]).astype(np.float32)

    q, q_f32 = half((total_q, sh["hq"], sh["d"]))
    k, k_f32 = half((nb, sh["bs"], sh["hkv"], sh["d"]))
    v, v_f32 = half((nb, sh["bs"], sh["hkv"], sh["d"]))
    pages = [-(-kv // sh["bs"]) for _, kv in sh["seqs"]]
    perm = rng.permutation(nb).astype(np.int32)
    bt = np.zeros((len(pages), max(pages)), np.int32)
    off = 0
    for i, c in enumerate(pages):
        bt[i, :c] = perm[off : off + c]
        off += c
    cu = np.array([0, *accumulate(q_ for q_, _ in sh["seqs"])], np.int32)
    seqk = np.array([kv for _, kv in sh["seqs"]], np.int32)
    sinks = sinks_f32 = None
    if sh["sinks"]:
        sinks, sinks_f32 = half((sh["hq"],))
    return dict(
        q=q,
        k=k,
        v=v,
        bt=bt,
        cu=cu,
        seqk=seqk,
        sinks=sinks,
        q_f32=q_f32,
        k_f32=k_f32,
        v_f32=v_f32,
        sinks_f32=sinks_f32,
    )


def reference_rows(sh, inp, seed, nsel=3, rows_per=48):
    """f32 reference of sampled query rows of up to ``nsel`` sequences (all heads):
    the first and last rows of the sequence and random ones between."""
    import numpy as np

    seqs = sh["seqs"]
    n = len(seqs)
    sel = sorted({0, n // 2, n - 1})[:nsel]
    rng = random.Random(seed)
    hq, hkv, d, bs = sh["hq"], sh["hkv"], sh["d"], sh["bs"]
    g = hq // hkv
    scale = d**-0.5
    picks = []
    refs = []
    for s in sel:
        ql, kl = seqs[s]
        pos = set(range(min(8, ql))) | set(range(max(0, ql - 8), ql))
        while len(pos) < min(rows_per, ql):
            pos.add(rng.randrange(ql))
        pos = np.array(sorted(pos))
        pages = inp["bt"][s, : -(-kl // bs)]
        keys = inp["k_f32"][pages].reshape(-1, hkv, d)[:kl]
        values = inp["v_f32"][pages].reshape(-1, hkv, d)[:kl]
        q0 = int(inp["cu"][s])
        queries = inp["q_f32"][q0 + pos].reshape(len(pos), hkv, g, d)
        diag = pos + (kl - ql)
        kk = np.arange(kl)
        visible = kk[None, :] <= diag[:, None]
        if sh["sw"]:
            visible &= (diag[:, None] - kk[None, :]) < sh["sw"]
        visible = np.repeat(visible, g, axis=0)  # row (r, g) -> r * g + gi
        out = np.empty((len(pos), hkv, g, d), np.float32)
        for h in range(hkv):
            sc = (queries[:, h].reshape(-1, d) @ keys[:, h].T) * scale
            sc = np.where(visible, sc, -np.inf)
            if sh["sinks"]:
                sink = np.tile(inp["sinks_f32"][h * g : (h + 1) * g], len(pos))[:, None]
                sc = np.concatenate([sc, sink], axis=1)
            sc = np.exp(sc - sc.max(axis=1, keepdims=True))
            sc /= sc.sum(axis=1, keepdims=True)
            if sh["sinks"]:
                sc = sc[:, :-1]
            out[:, h] = (sc @ values[:, h]).reshape(len(pos), g, d)
        picks.append(q0 + pos)
        refs.append(out.reshape(len(pos), hq, d))
    return np.concatenate(picks), np.concatenate(refs)


def cmd_run(a):
    import numpy as np
    from rocke.numeric import storage
    from rocke.runtime import KernelLauncher, LaunchConfig
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.hip_module import (
        get_device_arch,
        get_device_name,
        get_device_num_cus,
    )
    from rocke.runtime.launcher import time_launches

    au = _import_au()
    au._RESOLVED_ATTENTION_ARCH = ARCH
    from tests._attention_tolerance import attention_tolerance

    d = Path(a.cache)
    idx = json.loads((d / "index.json").read_text())
    shapes = {s["id"]: s for s in json.loads(Path(a.shapes).read_text())}
    num_cus = get_device_num_cus()
    assert num_cus == idx["num_cus"] == NUM_CUS_EXPECTED, (num_cus, idx["num_cus"])
    ci = compiler_record()
    # A run that times code objects another compiler built would read as a code change.
    STATS.check_same_compiler(
        {"export": {"compiler": idx.get("compiler")}, "run": {"compiler": ci}}, "export"
    )
    rec = {
        "attempt": a.attempt,
        "device": get_device_name(),
        "gcn_arch": get_device_arch(),
        "num_cus": num_cus,
        "compiler": ci,
        "export_compiler": idx.get("compiler"),
        "start": time.strftime("%Y-%m-%d %H:%M:%S"),
        "shapes": {},
    }
    want = (
        [s for s in a.ids]
        if a.ids
        else [i for i in idx["index"] if shapes[i]["stage"] in a.stages]
    )
    if a.cohorts:
        want = [i for i in want if shapes[i]["body"] in a.cohorts]
    if a.groups:
        want = [i for i in want if shapes[i]["group"] in a.groups]
    t_start = time.time()
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    for n_done, sid in enumerate(want):
        if a.deadline and time.time() > a.deadline:
            rec["stopped_at"] = sid
            print("deadline reached; stopping", flush=True)
            break
        sh = shapes[sid]
        ent = idx["index"][sid]
        problem = make_problem(au, sh, num_cus)
        base, knob = arm_specs(au, problem)
        backend = au._select_2d_compile_backend(problem, ARCH)
        assert (spec_key(base, backend), spec_key(knob, backend)) == (
            ent["A"],
            ent["B"],
        ), "spec drift since export"
        ck = au._tiled_cache_key(problem, ARCH)
        meta = au._get_2d_launch_meta(problem, ck, arch=ARCH)
        cfg = LaunchConfig(grid=meta.grid, block=meta.block)
        sig = au.tiled_2d_signature(ARCH, problem.dtype)

        def launcher(arm, ent=ent, sig=sig):
            key = ent[arm]
            m = json.loads((d / f"{key}.json").read_text())
            return KernelLauncher(
                hsaco=(d / f"{key}.hsaco").read_bytes(),
                kernel_name=m["kernel_name"],
                signature=sig,
            )

        L = {"A": launcher("A"), "Ap": launcher("A"), "B": launcher("B")}
        inp = make_inputs(sh, seed=zlib.crc32(sid.encode()) & 0xFFFF)
        ptsel, ref = reference_rows(sh, inp, seed=1, rows_per=a.ref_rows)
        tol = attention_tolerance(sh["dtype"])
        bound = tol.bound(ref.astype(np.float64))
        enc = lambda x: DeviceArray(x, sh["dtype"])  # noqa: E731
        q, k, v = enc(inp["q"]), enc(inp["k"]), enc(inp["v"])
        bt_d = DeviceArray(inp["bt"])
        cu_d, seqk_d = DeviceArray(inp["cu"]), DeviceArray(inp["seqk"])
        sinks_d = None if inp["sinks"] is None else enc(inp["sinks"])
        nan = storage.encode(
            np.full(inp["q_f32"].shape, np.nan, np.float32), sh["dtype"]
        )
        outs = {arm: DeviceArray(nan.copy(), sh["dtype"]) for arm in L}

        def values(arm, problem=problem, meta=meta, sh=sh):
            return au._attn_values(
                problem=problem,
                q=q,
                k=k,
                v=v,
                out=outs[arm],
                cu_seqlens_q=cu_d,
                seqused_k=seqk_d,
                softmax_scale=sh["d"] ** -0.5,
                block_table=bt_d,
                softcap=0.0,
                sinks=sinks_d,
                bt_stride=bt_d.stride(0),
                include_bt_stride=True,
                alibi_slopes=None,
                qq_bias=None,
                qq_bias_stride_0=0,
                include_qq_bias_stride=True,
                kv_addr_limit=meta.kv_addr_limit,
            )

        V = {arm: values(arm) for arm in L}

        def result(arm):
            return storage.decode(outs[arm].values(), sh["dtype"]).astype(np.float32)

        def gate(arm):
            o = result(arm)
            fin = bool(np.isfinite(o).all())
            diff = np.abs(o[ptsel].astype(np.float64) - ref)
            ratio = float((diff / bound).max())
            rel_l2 = float(
                np.sqrt((diff**2).sum()) / np.sqrt((ref.astype(np.float64) ** 2).sum())
            )
            l2_lim = 1e-2 if sh["dtype"] == "bf16" else 2e-3
            return {
                "finite": fin,
                "max_err_over_bound": ratio,
                "rel_l2": rel_l2,
                "ok": fin and ratio <= 1.0 and rel_l2 <= l2_lim,
                "max_abs": float(diff.max()),
            }

        # Cold run of each arm (discarded), then the pre-timing numeric gate.
        for arm in L:
            L[arm](V[arm], config=cfg)
        pre = {arm: gate(arm) for arm in L}
        stored_a, stored_b = outs["A"].values(), outs["B"].values()
        same = bool(np.array_equal(stored_a, stored_b))
        nd = int((stored_a != stored_b).sum())
        maxd = float(np.nanmax(np.abs(result("A") - result("B"))))
        t_est = time_launches(
            lambda: L["A"](V["A"], config=cfg), warmup=1, iters=3, stream=0
        )
        iters = max(a.min_iters, min(a.max_iters, int(a.target_ms / max(t_est, 1e-4))))
        samples = []
        for rnd in range(a.rounds):
            for half, order in enumerate((("A", "B", "Ap"), ("Ap", "B", "A"))):
                for arm in order:
                    ms = time_launches(
                        lambda arm=arm: L[arm](V[arm], config=cfg),
                        warmup=2,
                        iters=iters,
                        stream=0,
                    )
                    samples.append([rnd, half, arm, ms])
        post = {arm: gate(arm) for arm in L}
        rec["shapes"][sid] = {
            "cohort": sh["body"],
            "body_fine": sh["body_fine"],
            "group": sh["group"],
            "stage": sh["stage"],
            "backend": backend,
            "iters": iters,
            "grid": list(meta.grid),
            "block": list(meta.block),
            "kernel_A": ent["kernel_name_A"],
            "kernel_B": ent["kernel_name_B"],
            # The code objects this record timed: ``analyze`` pools the attempts of a
            # shape id and refuses a pool whose attempts timed different ones.
            "sha256_A": idx["objects"][ent["A"]]["sha256"],
            "sha256_B": idx["objects"][ent["B"]]["sha256"],
            "pre": pre,
            "post": post,
            "A_eq_B_bitwise": same,
            "A_B_ndiff": nd,
            "A_B_maxabs": maxd,
            "samples": samples,
        }
        tA = sum(s[3] for s in samples if s[2] == "A") / sum(
            1 for s in samples if s[2] == "A"
        )
        tB = sum(s[3] for s in samples if s[2] == "B") / sum(
            1 for s in samples if s[2] == "B"
        )
        ok = all(pre[arm]["ok"] and post[arm]["ok"] for arm in L)
        print(
            f"[{n_done + 1}/{len(want)}] {sid} gate={'ok' if ok else 'FAIL'} "
            f"bit_eq={same} "
            f"A={tA:.4f}ms B={tB:.4f}ms r={tA/tB:.4f} iters={iters}",
            flush=True,
        )
        if (n_done + 1) % 10 == 0:
            outp.write_text(json.dumps(rec))
    rec["end"] = time.strftime("%Y-%m-%d %H:%M:%S")
    rec["wall_s"] = time.time() - t_start
    outp.write_text(json.dumps(rec))


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------
def boot_ci(vals, n_boot=BODY_BOOT, seed=0):
    """``(median, lo, hi)``: the median of ``vals`` and the 95 percent bootstrap
    interval of that median."""
    pool = STATS.bootstrap_medians(vals, n_boot, random.Random(seed))
    return (
        STATS.median(vals),
        STATS.percentile(pool, STATS.CI_LOW),
        STATS.percentile(pool, STATS.CI_HIGH),
    )


def paired(shape_rec):
    """Per (round, half) of one shape's samples: ``base / B`` with base the geometric
    mean of the half's A and A' times, and the control ``A / A'``. Both come from
    ``attention_ab_stats.paired_ratios``; a ratio above 1 means knob on is faster."""
    measurements = [
        {"round": 2 * rnd + half, "arm": arm, "us": ms}
        for rnd, half, arm, ms in shape_rec["samples"]
    ]
    a_over_b = STATS.paired_ratios(measurements, "A", "B")
    ap_over_b = STATS.paired_ratios(measurements, "Ap", "B")
    control = STATS.paired_ratios(measurements, "A", "Ap")
    assert len(a_over_b) == len(ap_over_b) == len(control), "incomplete round"
    return [math.sqrt(x * y) for x, y in zip(a_over_b, ap_over_b)], control


def load_shapes(paths):
    """The shapes of several shape files by id."""
    return {s["id"]: s for path in paths for s in json.loads(Path(path).read_text())}


def adopted_groups(ratios_by_group):
    """The group sizes a flipped body is on at: ``None`` (every group size) when it was
    measured at three or more group sizes and every one is ahead, else the group
    sizes it was measured at and is ahead at. ``ratios_by_group`` maps a group size to
    the median ratios (``> 1`` is ahead) of the body's shapes at it."""
    ahead = {g: STATS.median(v) > 1.0 for g, v in ratios_by_group.items()}
    if len(ahead) >= 3 and all(ahead.values()):
        return None
    return sorted(g for g, win in ahead.items() if win)


def adopted_table(rows, fine, shape_by_id):
    """The table entries of the bodies whose default flips: ``[key, groups]`` with
    ``groups`` None (every group size) or the group sizes the body is ahead at."""
    au = _import_au()
    au._RESOLVED_ATTENTION_ARCH = ARCH
    entries = []
    for fine_key, verdict in sorted(fine.items()):
        if not verdict["flips"]:
            continue
        key = None
        ratios = {}
        for r in rows:
            if r["body_fine"] != fine_key:
                continue
            sh = shape_by_id[r["id"]]
            spec = off_spec(au, make_problem(au, sh, NUM_CUS_EXPECTED))
            key = key or au._gfx942_2d_spec_body(spec)
            assert key == au._gfx942_2d_spec_body(spec), (fine_key, r["id"])
            ratios.setdefault(sh["hq"] // sh["hkv"], []).append(r["ratio"])
        entries.append([list(key), adopted_groups(ratios)])
    return entries


SPILL_FIELDS = ("vgpr_spill_count",)


def load_isa(paths):
    """The ``isa`` records of several lists by shape id. A shape in two lists carries
    one record: the two must agree."""
    isa = {}
    for path in paths:
        for sid, row in json.loads(Path(path).read_text()).items():
            if sid in isa and isa[sid] != row:
                raise ValueError(f"the isa files disagree on shape {sid}")
            isa[sid] = row
    return isa


def check_isa_coverage(isa, timed_ids):
    """Raise unless ``isa`` holds the resources of both arms of every timed shape.

    The spill rule reads them, so a shape without them would pass it unchecked."""
    missing = sorted(set(timed_ids) - set(isa))
    if missing:
        raise ValueError(f"no isa record for timed shapes: {', '.join(missing)}")
    incomplete = sorted(
        sid
        for sid in timed_ids
        for arm in ("A", "B")
        if not _has_resources((isa[sid].get(arm) or {}).get("res"))
    )
    if incomplete:
        raise ValueError(
            f"isa records without scratch bytes for both arms: {', '.join(incomplete)}"
        )


def _has_resources(res):
    return (
        isinstance(res, dict)
        and isinstance(res.get("scratch"), int)
        and isinstance(res.get("raw"), dict)
    )


def spill_growth(isa, shape_by_id):
    """Bodies whose knob-on code object spills more than knob off, from ``isa``
    records (shape id -> record).

    Scratch bytes or VGPR spill count rising in any shape disqualifies that shape's
    fine body (the unit of the table) and its coarse cohort (reporting). SGPR spill
    lanes are not counted: the lane register is counted in the VGPR total, which the
    A/B times already include. Judged at the compiler of the sweep only.
    Returns ``{"body_fine": {key: why}, "cohort": {key: why}}``.
    """
    disq = {"body_fine": {}, "cohort": {}}
    for sid, row in isa.items():
        ra, rb = row["A"]["res"], row["B"]["res"]
        grew = [
            f"{name} {va} -> {vb}"
            for name, va, vb in (
                ("scratch", ra["scratch"], rb["scratch"]),
                *((k, ra["raw"].get(k, 0), rb["raw"].get(k, 0)) for k in SPILL_FIELDS),
            )
            if vb > va
        ]
        if grew and sid in shape_by_id:
            why = f"{sid}: {', '.join(grew)}"
            disq["body_fine"][shape_by_id[sid]["body_fine"]] = why
            disq["cohort"][shape_by_id[sid]["body"]] = why
    return disq


def record_label(index, att):
    """A name that is unique to one attempt record of an ``analyze`` input: its
    position in the input, the file it was read from (``cmd_analyze`` records it as
    ``source``) and its attempt number. Result directories of different lists, or of
    different compilers, reuse attempt numbers, so the number alone names nothing."""
    source = f" of {att['source']}" if att.get("source") else ""
    return f"record {index}{source} (attempt {att['attempt']})"


def check_compilers(atts):
    """Refuse attempts timed with, or code objects exported by, different compilers.

    Every attempt record, however its attempt number repeats across result
    directories, records the compiler of its export and of its run, and each of the
    records is checked."""
    arms = {}
    for index, att in enumerate(atts):
        label = record_label(index, att)
        arms[f"export of {label}"] = {"compiler": att.get("export_compiler")}
        arms[f"run of {label}"] = {"compiler": att.get("compiler")}
    for label, meta in arms.items():
        if not isinstance(meta["compiler"], dict):
            raise ValueError(f"{label}: no compiler is recorded")
    STATS.check_same_compiler(arms, next(iter(arms)))


def shape_row(sid, attempts):
    """One timed shape from its attempts ``[(attempt, record)]``: the paired median
    ratio and control with their bootstrap intervals, and the numeric gates.

    Every attempt names the code objects it timed (``sha256_A``, ``sha256_B``) and
    all of a shape's attempts must name the same ones: runs of two trees' exports, or
    of a re-exported cache, would otherwise pool unseen."""
    for field in ("sha256_A", "sha256_B"):
        for att, rec in attempts:
            if not rec.get(field):
                raise ValueError(f"{sid}: {att} records no {field}")
        if len({rec[field] for _, rec in attempts}) > 1:
            raise ValueError(
                f"{sid}: attempts timed different code objects ({field}): "
                + ", ".join(f"{att} {rec[field][:12]}" for att, rec in attempts)
            )
    r_all, c_all = [], []
    att_ratio = {}
    gate_ok = True
    bit_eq = True
    for att, rec in attempts:
        r, c = paired(rec)
        r_all += r
        c_all += c
        att_ratio[att] = STATS.median(r)
        gate_ok &= all(
            rec["pre"][k]["ok"] and rec["post"][k]["ok"] for k in ("A", "Ap", "B")
        )
        bit_eq &= rec["A_eq_B_bitwise"]
    m, lo, hi = boot_ci(r_all, SHAPE_BOOT)
    cm, clo, chi = boot_ci(c_all, SHAPE_BOOT)
    first = attempts[0][1]
    return {
        "id": sid,
        "cohort": first["cohort"],
        "body_fine": first["body_fine"],
        "group": first["group"],
        "stage": first["stage"],
        "n": len(r_all),
        "attempts": len(attempts),
        "ratio": m,
        "lo": lo,
        "hi": hi,
        "ctrl": cm,
        "ctrl_lo": clo,
        "ctrl_hi": chi,
        "gate_ok": gate_ok,
        "bit_eq": bit_eq,
        "att_ratio": att_ratio,
        "backend": first["backend"],
        "kernel_A": first["kernel_A"],
        "ms_A": STATS.median(
            [s[3] for _, rec in attempts for s in rec["samples"] if s[2] == "A"]
        ),
    }


def body_verdict(rows, disqualified):
    """The adoption rule for one body (or cohort): its shape rows -> the verdict.

    In order: a spill-growth disqualification, a knob-on output that is not bitwise
    equal to knob off, fewer than 4 shapes, a numeric gate or an A/A' control
    (within 1 percent) that fails, then the bootstrap interval of the median of the
    per-shape median ratios: wholly above 1.0 is a win, wholly below a loss, else
    neutral. The default flips only for a win in which no shape's own interval is
    wholly below 1.0."""
    ratios = [r["ratio"] for r in rows]
    m, lo, hi = boot_ci(ratios)
    cm, clo, chi = boot_ci([r["ctrl"] for r in rows])
    att_ids = sorted({k for r in rows for k in r["att_ratio"]})
    per_att = {
        k: STATS.median([r["att_ratio"][k] for r in rows if k in r["att_ratio"]])
        for k in att_ids
    }
    lose = [r["id"] for r in rows if r["hi"] < 1.0]
    win = [r["id"] for r in rows if r["lo"] > 1.0]
    gates = all(r["gate_ok"] for r in rows)
    bitwise = all(r["bit_eq"] for r in rows)
    control_ok = 0.99 <= clo and chi <= 1.01
    valid = gates and control_ok
    if disqualified:
        verdict = "disqualified (spill)"
    elif not bitwise:
        verdict = "rejected (not bitwise)"
    elif len(rows) < 4:
        verdict = "not decided (<4 shapes)"
    elif not valid:
        verdict = "invalid (gate or A/A' control)"
    elif lo > 1.0:
        verdict = "win"
    elif hi < 1.0:
        verdict = "loss"
    else:
        verdict = "neutral"
    return {
        "n_shapes": len(rows),
        "median": m,
        "lo": lo,
        "hi": hi,
        "geomean": STATS.geomean(ratios),
        "ctrl": cm,
        "ctrl_lo": clo,
        "ctrl_hi": chi,
        "control_within_1pct": control_ok,
        "per_attempt": per_att,
        "n_shape_win": len(win),
        "n_shape_loss": len(lose),
        "n_shape_neutral": len(rows) - len(win) - len(lose),
        "loss_shapes": lose,
        "gates_ok": gates,
        "all_bitwise_equal": bitwise,
        "valid": valid,
        "verdict": verdict,
        "flips": verdict == "win" and not lose,
        "disqualified": disqualified,
    }


def analyze_results(atts, shape_by_id, isa):
    """Everything ``analyze`` decides, from the attempt records, the shapes by id and
    the ``isa`` records: the shape rows, the verdict of every cohort and fine body,
    and the table entries of the bodies that flip."""
    check_compilers(atts)
    shapes = {}
    for index, att in enumerate(atts):
        label = record_label(index, att)
        for sid, rec in att["shapes"].items():
            shapes.setdefault(sid, []).append((label, rec))
    check_isa_coverage(isa, shapes)
    rows = [shape_row(sid, lst) for sid, lst in shapes.items()]
    out = {"rows": rows, "cohorts": {}, "fine": {}}
    disq = spill_growth(isa, shape_by_id)
    for field, dest in (("cohort", "cohorts"), ("body_fine", "fine")):
        groups = {}
        for r in rows:
            groups.setdefault(r[field], []).append(r)
        for body in sorted(groups):
            res = body_verdict(groups[body], disq[field].get(body))
            res["groups"] = sorted({r["group"] for r in groups[body]})
            out[dest][body] = res
    out["table"] = adopted_table(rows, out["fine"], shape_by_id)
    return out


def cpp_table_rows(table):
    """The rows of ``k_gfx942_2d_exp2_fast_bodies`` (``attention_unified_selectors.cpp``)
    for ``(body key, group sizes)`` entries, in that file's format: the body struct
    ``{dtype, head size, block size, waves, tile, rows per wave, register-P, sinks,
    windowed, flash}``, then the zero-terminated group list or ``G942_ANY``."""
    rows = []
    for key, groups in table:
        dtype, head, block, waves, tile, rows_per_wave, *flags, flash = key
        if groups is not None and len(groups) > 3:
            raise ValueError(f"the C table holds three group sizes, got {groups}")
        listed = (
            "G942_ANY"
            if groups is None
            else "{" + ", ".join(str(g) for g in (*groups, 0, 0, 0)[:3]) + "}"
        )
        bools = ", ".join("true" if f else "false" for f in flags)
        rows.append(
            f'{{{{"{dtype}", {head}, {block}, {waves}, {tile}, {rows_per_wave}, '
            f'{bools}, "{flash}"}}, {listed}}},'
        )
    return rows


def cmd_analyze(a):
    shape_by_id = load_shapes(a.shapes)
    atts = []
    for d in a.dir:
        for p in sorted(Path(d).glob("attempt_*.json")):
            atts.append({**json.loads(p.read_text()), "source": str(p)})
    out = analyze_results(atts, shape_by_id, load_isa(a.isa))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("== _GFX942_2D_EXP2_FAST_BODIES")
    for key, groups in out["table"]:
        print(f"    {tuple(key)!r}: {None if groups is None else tuple(groups)!r},")
    print("== k_gfx942_2d_exp2_fast_bodies (attention_unified_selectors.cpp)")
    for row in cpp_table_rows(out["table"]):
        print(f"    {row}")
    for dest in ("cohorts", "fine"):
        print(f"== {dest}")
        for coh, c in out[dest].items():
            print(
                f"{coh[:70]:70} {c['n_shapes']:3d} {c['median']:7.4f} "
                f"[{c['lo']:.4f},{c['hi']:.4f}] gm={c['geomean']:.4f} "
                f"A/Ap={c['ctrl']:.4f} W/N/L={c['n_shape_win']}/"
                f"{c['n_shape_neutral']}/{c['n_shape_loss']} "
                f"gate={c['gates_ok']} bit={c['all_bitwise_equal']} "
                f"{c['verdict']} flip={c['flips']}"
            )


def cmd_shapes(a):
    shapes, dropped = build_shapes(a.list)
    Path(a.out).write_text(json.dumps(shapes, indent=1))
    Path(a.out).with_suffix(".dropped.json").write_text(json.dumps(dropped, indent=1))
    import collections

    c = collections.Counter(s["body_fine"] for s in shapes)
    for k, v in sorted(c.items()):
        print(v, k)
    print(len(shapes), "shapes ->", a.out, f"({len(dropped)} dropped)")


def build_parser():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("shapes")
    s.add_argument("--out", required=True)
    s.add_argument(
        "--list",
        choices=sorted(SHAPE_LISTS),
        default="base",
        help="the candidate list; only base is thinned",
    )
    s.set_defaults(f=cmd_shapes)
    s = sp.add_parser("export")
    s.add_argument("--shapes", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--num-cus", type=int, default=304)
    s.add_argument("--jobs", type=int, default=24)
    s.set_defaults(f=cmd_export)
    s = sp.add_parser("isa")
    s.add_argument("--out", required=True)
    s.add_argument("--json-out", required=True)
    s.add_argument("--dump", action="store_true")
    s.add_argument("--all", action="store_true", help="every exported arm pair")
    s.add_argument("ids", nargs="*")
    s.set_defaults(f=cmd_isa)
    s = sp.add_parser("run")
    s.add_argument("--shapes", required=True)
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--attempt", type=int, required=True)
    s.add_argument("--stages", nargs="+", default=["A", "B"])
    s.add_argument("--cohorts", nargs="*", help="body keys")
    s.add_argument("--groups", nargs="*", help="A1..A7, B_*")
    s.add_argument("--ids", nargs="*")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--target-ms", type=float, default=30.0)
    s.add_argument(
        "--ref-rows", type=int, default=48, help="reference rows per sampled sequence"
    )
    s.add_argument("--min-iters", type=int, default=8)
    s.add_argument("--max-iters", type=int, default=400)
    s.add_argument(
        "--deadline",
        type=float,
        default=0.0,
        help="unix time after which no new shape starts",
    )
    s.set_defaults(f=cmd_run)
    s = sp.add_parser("analyze")
    s.add_argument("--dir", required=True, nargs="+")
    s.add_argument("--out", required=True)
    s.add_argument(
        "--shapes",
        required=True,
        nargs="+",
        help="the shapes file of every list measured (base, extra, extra2)",
    )
    s.add_argument(
        "--isa",
        required=True,
        nargs="+",
        help="isa.json of every list (isa --all), covering every timed shape; a body "
        "whose knob-on scratch or VGPR spill count grows is disqualified",
    )
    s.set_defaults(f=cmd_analyze)
    return ap


def main():
    a = build_parser().parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
