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
from rocke.tiling.predicate import CausalMask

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


@pytest.mark.parametrize("module", ["atom_attn_fwd", "atom_attn_fwd_gfx950"])
def test_builder_and_runner_guards(module):
    import importlib

    m = importlib.import_module(f"rocke.kernels.attention.{module}")
    build = getattr(m, "build_" + module)
    arch = "gfx942" if module == "atom_attn_fwd" else "gfx950"
    for scale in (-0.1, 0.0, 100.0, float("nan")):
        with pytest.raises(ValueError, match="scale must be in"):
            m.check_scale(scale)
    m.check_scale(128**-0.5)
    m.check_scale(16.0)
    with pytest.raises(ValueError, match="positive multiple"):
        build(1, 0, 64, 1, 1, arch=arch)
    with pytest.raises(ValueError, match="positive multiple"):
        build(1, 256, 0, 1, 1, arch=arch)
    with pytest.raises(
        ValueError, match="32-bit offsets"
    ):  # 64 * 32768 * 8 * 128 * 2 bytes = 4 GiB of K
        build(64, 256, 32768, 8, 8, arch=arch)


def test_atoms_refuse_a_target_without_the_instruction():
    """The kernels hold no arch check: the atoms refuse a target that lacks an instruction."""
    from rocke.kernels.attention.atom_attn_fwd_gfx950 import build_atom_attn_fwd_gfx950

    with pytest.raises(ValueError, match="no MMA instruction found"):
        build_atom_attn_fwd_gfx950(1, 256, 64, 1, 1, arch="gfx942")


@pytest.mark.parametrize("name", ["atom_attn_fwd", "atom_attn_fwd_gfx950"])
def test_attention_kernels_expose_no_instruction_detail(name):
    """E1 (raw builder calls), E2 (wait literals), E3 (address literals) and E4 (arch branches) are 0, as for
    the GEMM atom kernels (`test_wp7_exit_atoms`)."""
    src = (
        pathlib.Path(__file__).resolve().parents[3]
        / "kernels"
        / "attention"
        / f"{name}.py"
    ).read_text()
    m = exposure(src)
    assert (m.e1, m.e2, m.e3, m.e4) == (0, 0, 0, 0), m.where


# -- plumbing atoms of step 8 -------------------------------------------------------------------------
def test_wave_lanes_and_tokens():
    from rocke.tiling.grid import WaveLanes

    for tid in (0, 5, 63, 64, 100, 511):
        lanes = WaveLanes(half_cols=8).emit(Lane(), tid)
        lane = tid % 64
        assert (lanes.wave, lanes.lane, lanes.lane_m, lanes.lane_h, lanes.d_base) == (
            tid // 64,
            lane,
            lane % 32,
            lane // 32,
            8 * (lane // 32),
        )
        assert lanes.token(Lane(), 1000) == 1000 + lane % 32


def test_head_matrix_offsets():
    from rocke.tiling.tensors import HeadMatrix

    t, b = HeadMatrix(128, F16), Lane()
    stride = t.token_stride(b, 16)
    assert stride == 2048
    base = t.head_base(b, 3, 4096, 5, stride)  # batch 3, head 5
    assert base == 3 * 4096 * 2048 + 5 * 128
    assert t.row(b, base, 7, stride) == base + 7 * 2048
    # Two forms of the byte size, one value.
    assert (
        t.nbytes(b, 3, 4096, token_stride=stride)
        == t.nbytes(b, 3, 4096, heads=16)
        == 3 * 4096 * 2048 * 2
    )


def test_query_origin_block_count_ratio():
    b = Lane()
    assert HeadTileMap.query_origin(b, 3, 5, 256, 32) == 3 * 256 + 5 * 32
    assert [HeadTileMap.block_count(b, n, 256) for n in (256, 257, 1024)] == [1, 2, 4]
    assert HeadTileMap.ratio(b, 16, 4) == 4


def test_kloop_helpers_and_diagonal_split():
    from rocke.tiling.pipeline import KLoop

    b = Lane()
    assert KLoop.count(b, 4096, 64) == 64 and KLoop.first(b, 3, 64) == 192
    acc = _acc32()
    mask = CausalMask(acc, 64)
    diag = mask.diag_start(b, 5, 256)  # query block 5: KV tiles from 5 * 4
    assert diag == 20
    assert mask.body_end(b, diag, 64) == 20 and mask.body_end(b, diag, 12) == 12
    assert mask.tail_start(b, 20) == 20 and mask.tail_start(b, 0) == 1


def test_operand_loads_and_reads():
    from rocke.tiling.copy import MmaOperandLoad, MmaOperandVReader
    from rocke.tiling.lds_tile import RowXor, make_lds_tile

    loads = []

    class B(Lane):
        def global_load_vN(self, ptr, index, dtype, n, align=None):
            loads.append((index, n, align))
            return index

    packs = MmaOperandLoad(4, step_elems=16, lane_bytes=16, dtype=F16).load(
        B(), "q", 1000, 8
    )
    assert packs == [1000 + 16 * s + 8 for s in range(4)]
    assert [(n, a) for _i, n, a in loads] == [(8, 16)] * 4

    tile = make_lds_tile(128, 64, F16, row_xor=RowXor(15, 2))
    reads = []

    class R(Lane):
        def smem_load_vN(self, buf, slot, row, col, dtype=None, n=1):
            reads.append((slot, row, col, n))

    MmaOperandVReader(tile, step_elems=8, width=4).read(
        R(), "V", 0, 5, 4, dim_tile=2, k_step=3
    )
    row, key0 = 32 * 2 + 5, 8 * 3 + 4
    assert reads == [(0, row, key0 ^ ((row & 15) << 2), 4)]


def test_qk_product_scores():
    from rocke.tiling.lds_tile import make_lds_tile
    from rocke.tiling.mma_atom import QkProduct

    mma = MmaAtom("gfx942", F16, F16, F32, (32, 32, 8), (32, 32))
    qk = QkProduct(
        mma,
        make_lds_tile(64, 128, F16, pad=8),
        n_sub=2,
        steps=16,
        step_elems=8,
        width=4,
    )
    log = []

    class B(Lane):
        def zero_vec(self, t, n):
            return ("zero", n)

        def smem_load_vN(self, buf, slot, row, col, dtype=None, n=1):
            log.append(("read", row, col, n))
            return ("k", row, col)

        def vec_extract(self, v, i):
            return (v, i)

        def fmul(self, a, b):
            return ("mul", a, b)

        def mma(self, op, a, b, acc):
            log.append(("mma", a, b))
            return ("acc", len(log))

    out = qk.scores(B(), "K", 0, 3, 4, [f"q{s}" for s in range(16)], scale="sc")
    assert len(out) == 2 and all(len(x) == 16 for x in out)
    assert out[0][0][0] == "mul" and out[0][0][2] == "sc"
    reads = [e for e in log if e[0] == "read"]
    assert (
        reads[0] == ("read", 3, 4, 4)
        and reads[1] == ("read", 3, 8 + 4, 4)
        and reads[16][1] == 32 + 3
    )
    assert sum(1 for e in log if e[0] == "mma") == 32
