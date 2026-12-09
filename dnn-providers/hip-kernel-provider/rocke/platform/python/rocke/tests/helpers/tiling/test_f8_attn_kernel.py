# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""F8 step 5: `GroupStore`, `G2R.emit_global`, `AccToOperand.build`, `HeadTileMap` with runtime extents,
and the gfx942 attention kernel `atom_attn_fwd`. CPU only (the GPU gate is `runs/f8_attn_*.py`).
"""

from __future__ import annotations

import hashlib
import pathlib

import pytest

from rocke.analysis.exposure import exposure
from rocke.core.ir import F16, F32
from rocke.tiling.copy import G2R
from rocke.tiling.epilogue import AccLayout, GroupStore
from rocke.tiling.grid import HeadTileMap
from rocke.tiling.mma_atom import AccToOperand, MmaAtom

from rocke.tests.helpers.tiling.test_f8_movers import Lane


def _acc32():
    return AccLayout.for_atom(MmaAtom("gfx942", F16, F16, F32, (32, 32, 8), (32, 32)))


def test_g2r_global_form():
    calls = []

    class B(Lane):
        def global_load_vN(self, ptr, index, dtype, n, align=None):
            calls.append((ptr, index, n, align))
            return "v"

    assert G2R(8).emit_global(B(), "q", 12, F16, align=8) == "v"
    assert calls == [("q", 12, 4, 8)]


def test_acc_to_operand_build_keeps_the_value_cast_order():
    log = []

    class B(Lane):
        def cast_f32_to(self, v, t):
            log.append(("cast", v))
            return v

        def vec_pack(self, elems, t):
            log.append(("pack", tuple(elems)))
            return tuple(elems)

    mma = MmaAtom("gfx942", F16, F16, F32, (32, 32, 8), (32, 32))
    feed = AccToOperand(_acc32(), mma, tiles=2)

    def value(t, r):
        log.append(("value", t, r))
        return (t, r)

    out = feed.build(B(), 5, value, F16)
    assert out == tuple(
        (1, 4 + j) for j in range(4)
    )  # step 5: tile 1, registers 4 .. 7
    assert log == sum(
        ([("value", 1, 4 + j), ("cast", (1, 4 + j))] for j in range(4)), []
    ) + [("pack", out)]


def test_group_store_addresses_and_values():
    stores = []

    class B(Lane):
        def fmul(self, a, b):
            return a * b

        def cast_f32_to(self, v, t):
            return v

        def vec_extract(self, v, i):
            return v[i]

        def vec_pack(self, elems, t):
            return list(elems)

        def global_store_vN(self, ptr, addr, value, n, align=None):
            stores.append((addr, value, n, align))

    acc = _acc32()
    lane = 37
    b = B()
    parts = acc.lane_parts(b, lane)
    accs = [[100 * i + r for r in range(16)] for i in range(4)]
    GroupStore(acc, F16).emit(b, "o", 1000, parts, accs, 2)
    assert len(stores) == 4 * 4  # 4 accumulators x 4 groups of 4 rows
    row0 = acc.coords_int(lane, 0)[0]  # lane half * 4
    want = [
        (
            1000 + 32 * i + 8 * g + row0,
            [2 * (100 * i + g * 4 + j) for j in range(4)],
            4,
            8,
        )
        for i in range(4)
        for g in range(4)
    ]
    assert stores == want
    with pytest.raises(ValueError, match="divide"):
        GroupStore(acc, F16, width=3)


def test_head_tile_map_runtime_extents():
    m = HeadTileMap(
        "bt_hkv_minor", blocks=4, heads_q=8, heads_kv=2, batch=1, reverse=True
    )
    b = Lane()
    b.ids = (0, 5, 1)
    # Runtime values replace the constants; the result is the same when they hold the same numbers.
    got = m.emit(b, dict(heads_kv=2, gqa=4, blocks=4))
    assert got == m.item_of(0, 5, 1)
    assert m.kv_head(b, 7, 4) == 1 and m.kv_head(b, 7) == 1


# -- the kernel -------------------------------------------------------------------------------------
def _build(causal, B=1, Sq=512, Skv=512, Hq=4, Hkv=4):
    from rocke.kernels.attention.atom_attn_fwd import build_atom_attn_fwd

    return build_atom_attn_fwd(B, Sq, Skv, Hq, Hkv, arch="gfx942", causal=causal)


@pytest.mark.parametrize("causal", [False, True])
def test_kernel_abi_and_grid(causal):
    kern, grid = _build(causal, B=2, Sq=1024, Skv=2048, Hq=8, Hkv=2)
    assert [p.name for p in kern.params] == [
        "q_ptr",
        "k_ptr",
        "v_ptr",
        "o_ptr",
        "scale",
        "batch",
        "seqlen_q",
        "seqlen_kv",
        "num_query_heads",
        "num_kv_heads",
    ]
    assert tuple(grid) == ((2, 8, 4) if causal else (4, 8, 2))
    assert kern.attrs["max_workgroup_size"] == 512


def test_kernel_ir_does_not_depend_on_the_shape():
    """The shape is a kernel parameter: two shapes give one code object (the launcher caches on it)."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    def text(**kw):
        kern, _ = _build(True, **kw)
        return hashlib.sha1(
            lower_kernel_to_llvm(kern, arch="gfx942").encode()
        ).hexdigest()

    assert text(B=1, Sq=512, Skv=512, Hq=4, Hkv=4) == text(
        B=3, Sq=2048, Skv=1024, Hq=16, Hkv=2
    )


def test_kernel_refuses_a_bad_shape():
    with pytest.raises(ValueError, match="multiple"):
        _build(False, Sq=100)
    with pytest.raises(ValueError, match="multiple"):
        _build(False, Hq=6, Hkv=4)
    with pytest.raises(NotImplementedError):
        from rocke.kernels.attention.atom_attn_fwd import build_atom_attn_fwd

        build_atom_attn_fwd(1, 256, 64, 1, 1, arch="gfx950")


def test_kernel_exposure_is_recorded():
    """The kernel file still writes index arithmetic with builder ops (step 8 thins it). The test pins the
    present counts, so a change is a deliberate update."""
    src = (
        pathlib.Path(__file__).resolve().parents[3]
        / "kernels"
        / "attention"
        / "atom_attn_fwd.py"
    ).read_text()
    m = exposure(src)
    assert (m.e2, m.e4) == (0, 1)
    assert m.e1 <= 49 and m.e3 <= 7
