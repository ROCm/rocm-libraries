# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tiled N-D permute: canonicalisation, planner, validity, IR shape, device numerics.

The CPU tests check the host-side algebra (axis merging against numpy, the
planner's tile choice, one case per validity refusal, the swizzle bijection and
the static bank model), where every element lands when a lockstep CPU model runs
the emitted IR, and that the kernel lowers to the intended instruction mix
(16-byte global and LDS accesses, ``v_perm_b32`` for the 16-bit in-register
transpose). The device tests run every dtype and stage on random bit patterns
(NaN payloads included; a permute must move bits exactly), ragged thread
counts, a persistent tile loop with a remainder, and one tensor past 2^31
elements (64-bit tile bases).
"""

from __future__ import annotations

import dataclasses
import itertools
import random
import re

import numpy as np
import pytest

from rocke.instances.common import permute_tiled as PT

DOC_ROWS = [
    ((8192, 8192), (1, 0)),
    ((8192, 8192), (0, 1)),
    ((512, 1024, 1024), (2, 0, 1)),
    ((512, 1024, 1024), (1, 0, 2)),
    ((64, 256, 112, 112), (0, 2, 3, 1)),
    ((64, 256, 112, 112), (2, 1, 0, 3)),
    ((32, 64, 64, 64, 32), (0, 4, 1, 3, 2)),
    ((32, 64, 64, 64, 32), (3, 2, 1, 0, 4)),
    ((16, 32, 32, 32, 16, 16), (0, 3, 1, 5, 2, 4)),
    ((16, 32, 32, 32, 16, 16), (4, 3, 2, 1, 0, 5)),
]
DTYPES = ("f16", "bf16", "f32", "f64")


# ---------------------------------------------------------------- canonicalisation


def _np_perm(shape, perm):
    x = np.arange(int(np.prod(shape))).reshape(shape)
    return np.ascontiguousarray(np.transpose(x, perm)).ravel()


@pytest.mark.parametrize("seed", range(40))
def test_canonicalize_moves_every_element_like_numpy(seed):
    rng = random.Random(seed)
    r = rng.randint(1, 6)
    shape = tuple(rng.choice((1, 2, 3, 4)) for _ in range(r))
    perm = list(range(r))
    rng.shuffle(perm)
    cs, cp = PT.canonicalize_permute(shape, perm)
    assert int(np.prod(cs)) == int(np.prod(shape))
    # adjacent output axes are never adjacent-in-order input axes after merging
    for d in range(len(cp) - 1):
        assert cp[d + 1] != cp[d] + 1
    assert all(e > 1 for e in cs) or cs == (1,)
    np.testing.assert_array_equal(_np_perm(shape, perm), _np_perm(cs, cp))


def test_canonicalize_examples():
    assert PT.canonicalize_permute((512, 1024, 1024), (2, 0, 1)) == (
        (524288, 1024),
        (1, 0),
    )
    assert PT.canonicalize_permute((64, 256, 112, 112), (0, 2, 3, 1)) == (
        (64, 256, 12544),
        (0, 2, 1),
    )
    assert PT.canonicalize_permute((8192, 8192), (0, 1)) == ((67108864,), (0,))
    assert PT.canonicalize_permute((1, 1), (1, 0)) == ((1,), (0,))
    with pytest.raises(ValueError):
        PT.canonicalize_permute((2, 3), (0, 0))


# ---------------------------------------------------------------- planner / validity


@pytest.mark.parametrize("shape,perm", DOC_ROWS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("arch", ("gfx950", "gfx942", "gfx1151"))
def test_plan_is_valid_and_vectorised_on_doc_rows(shape, perm, dtype, arch):
    sp = PT.plan_permute_tiled(shape, perm, dtype, arch)
    ok, why = PT.is_valid_spec(sp, arch)
    assert ok, why
    # every listed problem gets full 16-byte accesses on both sides
    assert sp.vec * sp.elem_bytes == 16
    from rocke.core.arch import ArchTarget

    assert ArchTarget.from_gfx(arch).fits_lds(sp.tile_elems * sp.elem_bytes)


@pytest.mark.parametrize("dtype", ("f16", "f32"))
def test_auto_stage_uses_gather_for_odd_extents(dtype):
    # innermost extents 10 / 6: the transpose path is limited to 4- or 8-byte
    # accesses, the gather stage moves whole 16-byte vectors along the runs
    sp = PT.plan_permute_tiled(
        (8, 10, 6, 10), (0, 2, 1, 3), dtype, "gfx950", run_bytes=512
    )
    assert sp.stage == "gather"
    assert sp.vec * sp.elem_bytes == 16
    assert sp.run_in % sp.vec == 0 and sp.run_out % sp.vec == 0
    lds = PT.plan_permute_tiled(
        (8, 10, 6, 10), (0, 2, 1, 3), dtype, "gfx950", stage="lds"
    )
    assert lds.vec * lds.elem_bytes < 16


def test_planner_defaults_and_overrides():
    sp = PT.plan_permute_tiled((8192, 8192), (1, 0), "f16", "gfx950", use_tuned=False)
    assert sp.nt == "both" and sp.grid_order in ("in", "out", "both")
    kn = PT.plan_permute_tiled((8192, 8192), (1, 0), "f16", "gfx950", run_bytes=512)
    assert (
        kn.grid_order == PT.DEFAULT_GRID_ORDER
    )  # knob-driven plans keep the fixed defaults
    assert PT.plan_permute_tiled((8192, 8192), (1, 0), "f16", "gfx1151").nt == "none"
    o = PT.plan_permute_tiled(
        (8192, 8192), (1, 0), "f16", "gfx950", nt="none", grid_order="in"
    )
    assert (o.nt, o.grid_order) == ("none", "in")


def test_tuned_table_entries_are_valid():
    for arch, table in PT.TUNED_CONFIGS.items():
        for (es, shape, perm), knobs in table.items():
            dt = {2: "f16", 4: "f32", 8: "f64"}[es]
            sp = PT.tuned_spec(shape, perm, dt, arch)
            assert sp is not None, (arch, shape, perm, knobs)
            assert PT.plan_permute_tiled(shape, perm, dt, arch) == sp


def test_default_tile_always_divides_the_extents():
    # an innermost-axis trim used to halve 5 -> 2 (f64, 2048-byte runs, 4 KiB tiles): an invalid tile
    shape, perm = PT.canonicalize_permute((5, 8, 1000, 1, 1, 1), (4, 2, 1, 3, 0, 5))
    t = PT.default_tile(shape, perm, "f64", 2048, 4096)
    assert all(shape[a] % t[a] == 0 for a in range(len(shape))), t
    PT.plan_permute_tiled(
        (5, 8, 1000, 1, 1, 1),
        (4, 2, 1, 3, 0, 5),
        "f64",
        "gfx950",
        run_bytes=2048,
        max_tile_bytes=4096,
    )
    rng = random.Random(5)
    ext = (1, 2, 3, 5, 6, 7, 9, 10, 12, 15, 24, 30, 56, 100, 112, 224, 1000)
    for _ in range(400):
        r = rng.randint(1, 6)
        sh = [rng.choice(ext) for _ in range(r)]
        pm = list(range(r))
        rng.shuffle(pm)
        cs, cp = PT.canonicalize_permute(sh, pm)
        for dt in ("f16", "f32", "f64"):
            for rb, mt in ((64, 4096), (2048, 4096), (512, 32768)):
                t = PT.default_tile(cs, cp, dt, rb, mt)
                assert all(cs[a] % t[a] == 0 for a in range(len(cs))), (
                    cs,
                    cp,
                    dt,
                    rb,
                    mt,
                    t,
                )


_BASE = PT.PermuteTiledSpec(
    x_shape=(256, 512), perm=(1, 0), tile=(64, 64), dtype="f16", block_size=64
)

# One case per refusal of ``is_valid_spec``: ``(spec changes, arch, reason)``.
# Each reason is matched, so a case refused by an earlier check does not hide a
# refusal that no longer fires.
REFUSALS = {
    "arch": ({}, "gfx000", r"gfx000"),
    "dtype": ({"dtype": "f8"}, "gfx950", r"unsupported dtype 'f8'"),
    "rank 0": (
        {"x_shape": (), "perm": (), "tile": ()},
        "gfx950",
        r"rank 0 outside 1\.\.16",
    ),
    "rank above the cap": (
        {"x_shape": (2,) * 17, "perm": tuple(range(17)), "tile": (2,) * 17},
        "gfx950",
        r"rank 17 outside 1\.\.16",
    ),
    "float extent": (
        {"x_shape": (256.0, 512)},
        "gfx950",
        r"x_shape\[0\]=256\.0, expected an int",
    ),
    "float perm": ({"perm": (1.0, 0)}, "gfx950", r"perm\[0\]=1\.0, expected an int"),
    "bool tile": (
        {"tile": (True, 64)},
        "gfx950",
        r"tile\[0\]=True, expected an int",
    ),
    "float block_size": (
        {"block_size": 64.0},
        "gfx950",
        r"block_size=64\.0, expected an int",
    ),
    "bool tiles_per_cta": (
        {"tiles_per_cta": True},
        "gfx950",
        r"tiles_per_cta=True, expected an int",
    ),
    "bad perm": ({"perm": (0, 0)}, "gfx950", r"not a permutation of range\(2\)"),
    "tile rank": ({"tile": (64,)}, "gfx950", r"tile rank 1 != x_shape rank 2"),
    "extent": (
        {"x_shape": (0, 512)},
        "gfx950",
        r"x_shape must be positive",
    ),
    "tile does not divide": (
        {"tile": (48, 64)},
        "gfx950",
        r"tile\[0\]=48 does not divide x_shape\[0\]=256",
    ),
    "tile 0": ({"tile": (0, 64)}, "gfx950", r"tile\[0\]=0 does not divide"),
    "stage": ({"stage": "dma"}, "gfx950", r"unknown stage 'dma'"),
    "grid_order": ({"grid_order": "zig"}, "gfx950", r"unknown grid_order 'zig'"),
    "nt": ({"nt": "all"}, "gfx950", r"unknown nt 'all'"),
    "nt arch": ({"nt": "both"}, "gfx1151", r"streaming hint not validated on gfx1151"),
    "block": ({"block_size": 96}, "gfx950", r"block_size 96 not in"),
    "regs": (
        {"tile": (256, 512), "stage": "reg"},
        "gfx950",
        r"vectors per thread > 64",
    ),
    "lds": (
        {"x_shape": (512, 1024), "tile": (512, 512), "block_size": 1024},
        "gfx950",
        r"LDS tile 524288 B exceeds gfx950 capacity",
    ),
    "gather swizzle": (
        {"stage": "gather", "swizzle_k": 4, "swizzle_shift": 4},
        "gfx950",
        r"the gather stage has no LDS swizzle",
    ),
    "swizzle k": (
        {"swizzle_k": 3, "swizzle_shift": 2},
        "gfx950",
        r"swizzle_k 3 must be a power of two",
    ),
    "swizzle shift": (
        {"swizzle_k": 16, "swizzle_shift": 2},
        "gfx950",
        r"swizzle \(k=16, shift=2\) is not a bijection",
    ),
    "swizzle chunks": (
        {"x_shape": (8, 5), "tile": (8, 5), "swizzle_k": 2, "swizzle_shift": 4},
        "gfx950",
        r"swizzle \(k=2, shift=4\) is not a bijection on 40 chunks",
    ),
    "span": (
        {"x_shape": (2, 2**31), "tile": (2, 8)},
        "gfx950",
        r"in-tile offset span exceeds 2\^31 elements",
    ),
    "skew": ({"skew": "zig"}, "gfx950", r"unknown skew 'zig'"),
    "tail": ({"tail": "pad"}, "gfx950", r"unknown tail 'pad'"),
    "tiles_per_cta": ({"tiles_per_cta": 0}, "gfx950", r"tiles_per_cta must be >= 1"),
    "grid": (
        {"x_shape": (2**35,), "perm": (0,), "tile": (8,)},
        "gfx950",
        r"grid exceeds 2\^31 CTAs",
    ),
}


def test_validity_base_is_valid():
    assert PT.is_valid_spec(_BASE) == (True, "ok")


@pytest.mark.parametrize("why", sorted(REFUSALS))
def test_validity_refusals(why):
    changes, arch, reason = REFUSALS[why]
    ok, got = PT.is_valid_spec(dataclasses.replace(_BASE, **changes), arch)
    assert not ok, why
    assert re.search(reason, got), (why, got)


@pytest.mark.parametrize(
    "x_shape, perm, message",
    [
        ((8.5, 5), (1, 0), r"x_shape\[0\]=8\.5, expected an int"),
        ((8, 5), (True, 0), r"perm\[0\]=True, expected an int"),
    ],
)
def test_plan_refuses_non_integer_extents(x_shape, perm, message):
    # int() would truncate 8.5 to 8 and plan a kernel for another tensor
    with pytest.raises(TypeError, match=message):
        PT.plan_permute_tiled(x_shape, perm, "f16", "gfx950")


def test_plan_refuses_a_bool_tile():
    with pytest.raises(ValueError, match=r"tile\[0\]=True, expected an int"):
        PT.plan_permute_tiled((8, 5), (1, 0), "f16", "gfx950", tile=(True, 5))


def test_kernel_name_separates_two_digit_perm_axes():
    # rank 13: "1" "10" "11" "0" and "11" "0" "1" "10" join to the same digits
    rest = tuple(range(2, 10)) + (12,)
    a = PT.PermuteTiledSpec(
        x_shape=(2,) * 13, perm=(1, 10, 11, 0) + rest, tile=(2,) * 13
    )
    b = dataclasses.replace(a, perm=(11, 0, 1, 10) + rest)
    assert a.kernel_name() != b.kernel_name()


@pytest.mark.parametrize("shape,perm", DOC_ROWS)
def test_swizzle_is_a_bijection(shape, perm):
    sp = PT.plan_permute_tiled(shape, perm, "f16", "gfx950")
    if sp.swizzle_k <= 1:
        return
    chunks = sp.tile_elems // sp.vec
    k, sh = sp.swizzle_k, sp.swizzle_shift
    img = {c ^ ((c >> sh) & (k - 1)) for c in range(chunks)}
    assert img == set(range(chunks))


def test_bank_model_prefers_swizzle_on_square_transpose():
    sp = PT.PermuteTiledSpec(
        x_shape=(8192, 8192), perm=(1, 0), tile=(64, 64), dtype="f16", block_size=64
    )
    plain = PT.lds_bank_cost(sp)
    k, sh = PT.best_swizzle(sp)
    assert k > 1
    assert (
        PT.lds_bank_cost(dataclasses.replace(sp, swizzle_k=k, swizzle_shift=sh)) < plain
    )


# ---------------------------------------------------------------- CPU element placement

_BINOPS = {
    "arith.add": np.add,
    "arith.mul": np.multiply,
    "arith.div": np.floor_divide,  # the operands are never negative here
    "arith.mod": np.mod,
    "arith.lshr": np.right_shift,
    "arith.and": np.bitwise_and,
    "arith.xor": np.bitwise_xor,
    "arith.smin": np.minimum,
}
_CMPS = {
    "lt": np.less,
    "le": np.less_equal,
    "gt": np.greater,
    "ge": np.greater_equal,
    "eq": np.equal,
    "ne": np.not_equal,
}


def _simulate(sp):
    """Run the emitted IR of ``sp`` on the CPU and return the flat output.

    Executes each CTA's threads in lockstep over the kernel's ops (the barrier
    is the program order). The input holds each element's flat index, so the
    output names the source of every element it holds, and ``-1`` marks one no
    thread wrote. Out-of-range global or LDS accesses fail the run.
    """
    k = PT.build_permute_tiled(sp, "gfx950")
    bs, es = sp.block_size, sp.elem_bytes
    tid = np.arange(bs, dtype=np.int64)
    mem = {
        "X": np.arange(PT._prod(sp.x_shape), dtype=np.int64),
        "Y": np.full(PT._prod(sp.x_shape), -1, dtype=np.int64),
    }

    def access(buf, idx, mask, vec):
        idx = idx[:, None] + np.arange(vec)
        assert ((idx[mask] >= 0) & (idx[mask] < buf.size)).all(), "out of range"
        return np.where(mask[:, None], idx, 0)

    for bid in range(sp.n_ctas):
        env = {}
        lds = None

        def val(v):
            return (
                ("ptr", v.param.name, np.zeros(bs, np.int64)) if v.param else env[id(v)]
            )

        def run(region, mask):
            nonlocal lds
            for op in region.ops:
                o = [val(v) for v in op.operands]
                a = op.attrs
                n = op.name
                r = None
                if n == "gpu.thread_id":
                    r = tid
                elif n == "gpu.block_id":
                    r = np.full(bs, bid, np.int64)
                elif n == "arith.constant":
                    r = np.full(bs, int(a["value"]), np.int64)
                elif n in _BINOPS:
                    r = _BINOPS[n](o[0], o[1])
                elif n == "arith.sext":
                    r = o[0]
                elif n == "arith.cmp":
                    r = _CMPS[a["pred"]](o[0], o[1])
                elif n == "tile.smem_alloc":
                    lds = np.full(sp.tile_elems, -1, np.int64)
                    r = ("lds",)
                elif n == "tile.global_ptr_add":
                    _, name, base = o[0]
                    assert (o[1] % es == 0).all()
                    r = ("ptr", name, base + o[1] // es)
                elif n in ("memref.global_load_typed", "memref.global_load_vN"):
                    _, name, base = o[0]
                    vec = a.get("vec", 1)
                    r = mem[name][access(mem[name], base + o[1], mask, vec)]
                    r = r[:, 0] if n.endswith("typed") else r
                elif n in ("memref.global_store_typed", "memref.global_store_vN"):
                    _, name, base = o[0]
                    vec = a.get("vec", 1)
                    idx = access(mem[name], base + o[1], mask, vec)
                    v = o[2].reshape(bs, vec)
                    mem[name][idx[mask]] = v[mask]
                elif n in ("tile.smem_store", "tile.smem_store_vN"):
                    vec = a.get("vec", 1)
                    idx = access(lds, o[1], mask, vec)
                    lds[idx[mask]] = o[2].reshape(bs, vec)[mask]
                elif n == "tile.smem_load_vN":
                    r = lds[access(lds, o[1], mask, a["vec"])]
                elif n == "vector.extract":
                    r = o[0][:, a["index"]]
                elif n == "vector.pack":
                    r = np.stack(o, axis=1)
                elif n == "tile.sync":
                    pass
                elif n == "scf.if":
                    run(op.regions[0], mask & o[0])
                else:
                    raise AssertionError(f"no CPU model of op {n!r}")
                if r is not None:
                    env[id(op.result)] = r

        run(k.body, np.ones(bs, dtype=bool))
    return mem["Y"]


PLACEMENT = [
    # vec 1 with an LDS swizzle: the store must swizzle like the phase-2 load
    dict(shape=(8, 5), perm=(1, 0), stage="lds", swizzle=(2, 1)),
    dict(shape=(8, 5), perm=(1, 0), stage="lds", swizzle=(4, 2)),
    dict(shape=(8, 5), perm=(1, 0), stage="lds", swizzle=(8, 3)),
    dict(shape=(6, 5, 4), perm=(2, 0, 1), stage="lds", swizzle=(2, 1)),
    dict(shape=(8, 5), perm=(1, 0), stage="lds"),
    dict(shape=(8, 5), perm=(1, 0), stage="reg"),
    # vec > 1: planner swizzle, the gather and register stages, persistent tiles
    dict(shape=(64, 96), perm=(1, 0), stage="lds", block_size=64),
    dict(shape=(16, 24, 32), perm=(2, 0, 1), stage="lds", tiles_per_cta=3),
    dict(
        shape=(32, 48),
        perm=(1, 0),
        stage="lds",
        tile=(16, 16),
        tiles_per_cta=4,
        block_size=64,
    ),
    dict(shape=(6, 10, 14), perm=(2, 0, 1), stage="gather"),
    dict(shape=(16, 24, 32), perm=(1, 0, 2), stage="reg", grid_order="both"),
]


@pytest.mark.parametrize("case", PLACEMENT, ids=lambda c: f"{c['shape']}-{c['stage']}")
@pytest.mark.parametrize("tail", ("clamp", "guard"))
def test_cpu_element_placement(case, tail):
    case = dict(case)
    shape, perm = case.pop("shape"), case.pop("perm")
    sp = PT.plan_permute_tiled(shape, perm, "f16", "gfx950", **case)
    sp = dataclasses.replace(sp, tail=tail)
    assert PT.is_valid_spec(sp)[0]
    if "swizzle" in case:
        assert (sp.swizzle_k, sp.swizzle_shift) == case["swizzle"]
    y = _simulate(sp)
    ref = _np_perm(shape, perm)
    assert int((y != ref).sum()) == 0, sp.kernel_name()


# ---------------------------------------------------------------- IR / ISA


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stage", ("lds", "reg"))
def test_build_ir(dtype, stage):
    sp = PT.plan_permute_tiled(
        (64, 128, 96), (2, 0, 1), dtype, "gfx950", stage=stage, tiles_per_cta=3
    )
    k = PT.build_permute_tiled(sp, "gfx950")
    assert k.name == sp.kernel_name()
    names = [p.name for p in k.params]
    assert names == ["X", "Y"]


def _objdump():
    import os
    import shutil

    for c in (
        os.environ.get("LLVM_OBJDUMP"),
        os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "llvm/bin/llvm-objdump"),
        shutil.which("llvm-objdump"),
    ):
        if c and os.path.isfile(c):
            return c
    return None


def _isa(sp, arch="gfx950"):
    import subprocess
    import tempfile
    from pathlib import Path

    from rocke.helpers.compile import compile_kernel
    from rocke.runtime import comgr

    objdump = _objdump()
    if objdump is None:
        pytest.skip("llvm-objdump not found (LLVM_OBJDUMP / ROCM_PATH / PATH)")
    try:
        comgr._resolve_lib()
    except comgr.ComgrError as e:
        pytest.skip(f"COMGR not loadable: {str(e)[:200]}")
    hsaco = compile_kernel(PT.build_permute_tiled(sp, arch), arch=arch).hsaco
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "perm.hsaco"
        path.write_bytes(hsaco)
        return subprocess.run(
            [objdump, "-d", f"--mcpu={arch}", str(path)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout


def test_isa_uses_16_byte_accesses_and_byte_permutes():
    sp = PT.plan_permute_tiled(
        (8192, 8192),
        (1, 0),
        "f16",
        "gfx950",
        run_bytes=128,
        max_tile_bytes=8192,
        block_size=64,
    )
    isa = _isa(sp)
    assert isa.count("global_load_dwordx4") == 8
    assert isa.count("global_store_dwordx4") == 8
    assert isa.count("ds_write_b128") == 8
    assert isa.count("ds_read_b128") == 8
    assert isa.count("v_perm_b32") >= 32


# ---------------------------------------------------------------- device numerics

try:
    from rocke.runtime.hip_module import get_device_arch

    _ARCH = get_device_arch(0)
except Exception:  # noqa: BLE001
    _ARCH = None

device = pytest.mark.skipif(_ARCH is None, reason="no HIP device")


def _run(sp, x, arch):
    """Permute the host array ``x`` on the device; returns the flat output."""
    from rocke.core.ir import PtrType
    from rocke.helpers.compile import compile_kernel
    from rocke.runtime.device_array import DeviceArray
    from rocke.runtime.launcher import (
        KernelLauncher,
        LaunchConfig,
        synchronize_and_release,
    )

    k = PT.build_permute_tiled(sp, arch)
    art = compile_kernel(k, arch=arch, capture_ir_text=False)
    sig = [
        {
            "name": p.name,
            "type": (
                p.type.name if p.type.name.startswith("ptr<") else f"ptr<{p.type.name}>"
            ),
        }
        for p in k.params
        if isinstance(p.type, PtrType)
    ]
    L = KernelLauncher(hsaco=art.hsaco, kernel_name=k.name, signature=sig)
    X = DeviceArray(x)
    Y = DeviceArray(np.full(x.size, 0x55, dtype=x.dtype))
    L.bind(
        {"X": X.data_ptr(), "Y": Y.data_ptr()},
        config=LaunchConfig(
            grid=PT.permute_tiled_grid(sp), block=(sp.block_size, 1, 1)
        ),
    )()
    synchronize_and_release()
    return Y.read()


def _bits(shape, es, seed=0):
    """Random bit patterns of ``es``-byte elements (NaN payloads included)."""
    rng = np.random.default_rng(seed)
    if es == 8:
        hi = rng.integers(-(2**31), 2**31, shape, dtype=np.int64)
        lo = rng.integers(0, 2**32, shape, dtype=np.int64)
        return (hi << 32) | lo
    lim = 2 ** (8 * es - 1)
    return rng.integers(-lim, lim, shape, dtype={2: np.int16, 4: np.int32}[es])


def _permuted(x, perm):
    """``x`` permuted by ``perm``, flat (the reference of :func:`_run`)."""
    return np.ascontiguousarray(np.transpose(x, perm)).reshape(-1)


SMALL = [
    ((256, 512), (1, 0)),
    ((64, 128, 96), (2, 0, 1)),
    ((32, 64, 64), (1, 0, 2)),
    ((4, 32, 16, 16, 32), (0, 4, 1, 3, 2)),
    ((8, 16, 16, 16, 32), (3, 2, 1, 0, 4)),
    ((2, 16, 8, 8, 16, 16), (0, 3, 1, 5, 2, 4)),
    ((2, 16, 8, 8, 16, 16), (4, 3, 2, 1, 0, 5)),
    ((4, 32, 56, 112), (0, 2, 3, 1)),
    ((4, 32, 14, 112), (2, 1, 0, 3)),
    ((3, 5, 7), (2, 1, 0)),
    ((8, 10, 6, 10), (0, 2, 1, 3)),
    ((4, 12, 6, 6, 8, 8), (1, 3, 5, 0, 2, 4)),
    ((6, 12, 4, 10), (2, 0, 3, 1)),
    ((5, 24, 40), (2, 1, 0)),
]


@pytest.mark.gpu
@device
@pytest.mark.parametrize("shape,perm", SMALL)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("stage", ("lds", "reg", "gather", None))
def test_device_bit_exact(shape, perm, dtype, stage):
    es = PT.ELEM_BYTES[dtype]
    x = _bits(shape, es)
    ref = _permuted(x, perm)
    sp = PT.plan_permute_tiled(shape, perm, dtype, _ARCH, stage=stage)
    y = _run(sp, x, _ARCH)
    assert int((y != ref).sum()) == 0, sp.kernel_name()


@pytest.mark.gpu
@device
@pytest.mark.parametrize("tpc", (2, 3))
@pytest.mark.parametrize("go", ("in", "out"))
@pytest.mark.parametrize("tail", ("clamp", "guard"))
def test_device_persistent_loop_with_remainder(tpc, go, tail):
    shape, perm = (26, 64, 96), (2, 0, 1)
    x = _bits(shape, 2, seed=3)
    ref = _permuted(x, perm)
    sp = PT.plan_permute_tiled(
        shape,
        perm,
        "f16",
        _ARCH,
        tiles_per_cta=tpc,
        grid_order=go,
        tile=(128, 96),
        block_size=1024 if _ARCH != "gfx1151" else 512,
    )
    sp = dataclasses.replace(sp, tail=tail)
    assert sp.n_tiles % tpc  # the last CTA runs a partial tile loop
    y = _run(sp, x, _ARCH)
    assert int((y != ref).sum()) == 0


@pytest.mark.gpu
@device
@pytest.mark.parametrize("tail", ("clamp", "guard"))
@pytest.mark.parametrize("stage", ("lds", "reg", "gather"))
def test_device_ragged_thread_count(tail, stage):
    # 56 phase-1 units with 64 threads: clamped lanes redo the last unit, guarded lanes skip it
    shape, perm = (4, 32, 14, 112), (2, 1, 0, 3)
    sp = PT.PermuteTiledSpec(
        x_shape=shape,
        perm=perm,
        tile=(4, 1, 1, 112),
        dtype="f16",
        block_size=64,
        stage=stage,
        tail=tail,
    )
    assert PT.is_valid_spec(sp, _ARCH)[0]
    assert sp.phase1_units % sp.block_size
    x = _bits(shape, 2, seed=5)
    ref = _permuted(x, perm)
    y = _run(sp, x, _ARCH)
    assert int((y != ref).sum()) == 0


@pytest.mark.gpu
@device
@pytest.mark.skipif(
    _ARCH not in ("gfx950", "gfx942"), reason="needs a large-memory CDNA device"
)
@pytest.mark.parametrize("stage", ("lds", "reg", "gather"))
@pytest.mark.parametrize("big_side", ("out", "in"))
def test_device_beyond_2_pow_31_elements(stage, big_side):
    # 2^31 + 2^17 f16 elements (4.3 GB per tensor): the output (big_side="out") or the input
    # (big_side="in") tile bases pass 2^31 bytes
    n = 2**27 + 2**13
    shape, perm = ((16, n), (1, 0)) if big_side == "out" else ((n, 16), (1, 0))
    sp = PT.plan_permute_tiled(
        shape, perm, "f16", _ARCH, stage=stage, run_bytes=256, max_tile_bytes=8192
    )
    assert sp.stage == stage
    x = _bits(shape, 2, seed=9)
    y = _run(sp, x, _ARCH)
    ref = _permuted(x, perm)
    tail = 2**20
    assert int((y[-tail:] != ref[-tail:]).sum()) == 0
    assert int((y != ref).sum()) == 0
    del x, y, ref


@pytest.mark.gpu
@device
@pytest.mark.parametrize("skew", ("none", "diag", "hash"))
@pytest.mark.parametrize("go", ("in", "out", "both"))
@pytest.mark.parametrize(
    "shape,perm",
    [
        ((8, 16, 16, 16, 32), (3, 2, 1, 0, 4)),
        ((64, 128, 96), (2, 0, 1)),
        ((2, 16, 8, 8, 16, 16), (0, 3, 1, 5, 2, 4)),
        ((26, 64, 96), (2, 0, 1)),
    ],
)
def test_device_grid_skew_is_a_bijection(skew, go, shape, perm):
    x = _bits(shape, 2, seed=11)
    ref = _permuted(x, perm)
    sp = PT.plan_permute_tiled(
        shape,
        perm,
        "f16",
        _ARCH,
        grid_order=go,
        tiles_per_cta=3,
        run_bytes=256,
        max_tile_bytes=4096,
    )
    sp = dataclasses.replace(sp, skew=skew)
    if (
        len(shape) > 3 and skew != "none"
    ):  # 3-D cases canonicalise to a 2-D transpose, one grid axis
        assert PT.skew_axes(sp) is not None
    y = _run(sp, x, _ARCH)
    assert int((y != ref).sum()) == 0


def test_grid_walk_both_puts_both_fast_axes_last():
    sp = PT.PermuteTiledSpec(
        x_shape=(32, 64, 64, 64, 32),
        perm=(3, 2, 1, 0, 4),
        tile=(4, 1, 1, 4, 32),
        dtype="f16",
        block_size=64,
        grid_order="both",
    )
    # input-fastest grid axis 3 (D chunks), output-fastest grid axis 0 (A chunks)
    assert PT.grid_walk(sp)[-2:] == [0, 3]
    assert sorted(PT.grid_walk(sp)) == list(range(5))


def test_rank_above_eight_is_planned():
    # GETT operand packs of rank-5 contractions have 10 modes
    shape = (2, 4, 4, 6, 4, 8, 4, 8, 6, 10)
    perm = (1, 3, 5, 7, 9, 0, 2, 4, 6, 8)
    sp = PT.plan_permute_tiled(shape, perm, "f16", "gfx950")
    assert PT.is_valid_spec(sp)[0]
    assert sp.rank == 10


@pytest.mark.gpu
@device
def test_device_rank_ten():
    shape = (2, 2, 2, 3, 2, 4, 2, 4, 3, 10)
    perm = (1, 3, 5, 7, 9, 0, 2, 4, 6, 8)
    x = _bits(shape, 2, seed=13)
    ref = _permuted(x, perm)
    y = _run(PT.plan_permute_tiled(shape, perm, "f16", _ARCH), x, _ARCH)
    assert int((y != ref).sum()) == 0
