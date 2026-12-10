# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The 16x16x16 WMMA atom and register-staged LDS accesses of the wave32
WMMA direct convolutions (forward and data gradient) on RDNA.

The direct WMMA kernels were written for gfx1250: TDM moves every operand
tile into LDS and every K step is one 16x16x32 WMMA. RDNA has neither. There
the kernels stage a chunk through registers instead (vector buffer loads
issued before the chunk ahead is multiplied, stored to LDS after it, with the
padding and the tile edges masked to zero), and issue the 16x16x16 atom.

Each target family with a register-staged path has one layout row here:

==========  =======================  ======================================
family      A / B halves per lane    lane ``l`` holds
==========  =======================  ======================================
gfx12_rdna  8 (K = 16)               K ``(l // 16) * 8 + i``
gfx11_rdna  16 (K = 16)              K ``i``; lanes 16..31 repeat 0..15
==========  =======================  ======================================

K is a reduction, so a kernel may permute it freely as long as A and B agree:
each lane reads ``frag`` consecutive K elements at ``lane_k0``. The
accumulator holds column ``l % 16`` of the 16x16 tile; its row ``i`` is
``(l // 16) * 8 + i`` on gfx12 RDNA (as on gfx1250) and ``2 * i + l // 16``
on gfx11 RDNA (the rows interleave across the lane halves). A target family
without a row here keeps refusing the register-staged path.

A weight block read along the wrong axis is transposed in registers
(:func:`transpose8`) before it is stored, so every fragment read stays one
16-byte LDS read.

The C++ engine mirrors this module in
``library/cpp/instances/common/conv_wmma_rdna.cpp`` (``rocke_rdna_*``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from rocke.core.arch import ArchTarget
from rocke.core.ir import I32, IRBuilder, Type, Value, VectorType

__all__ = [
    "OOB_VOFF",
    "RDNA_LDS_BYTES",
    "RDNA_STAGED_FAMILIES",
    "RDNA_WMMA_K",
    "RdnaWmmaAtom",
    "rdna_wmma_atom",
    "rdna_wmma_reason",
    "read_frag",
    "stage_acc",
    "transpose8",
]

# Byte offset of a masked lane's buffer access: past any tensor the validators
# admit (< 2**31 bytes), with room for a uniform offset (no 32-bit wrap), so
# the buffer returns zeros for a load and drops a store.
OOB_VOFF = -(1 << 31)
# K of the RDNA fp16 / bf16 WMMA atom.
RDNA_WMMA_K = 16
# LDS of one workgroup on RDNA.
RDNA_LDS_BYTES = 65536
# Target families with a register-staged layout row (see the module table):
# A / B halves per lane of the 16x16x16 atom.
RDNA_STAGED_FAMILIES = {"gfx12_rdna": 8, "gfx11_rdna": 16}


@dataclass(frozen=True)
class RdnaWmmaAtom:
    """The 16x16x16 fp32-accumulating WMMA of an RDNA target."""

    op: object  # rocke.core.arch.MmaOp
    frag: int  # A / B halves per lane: 8 (gfx12 RDNA) or 16 (gfx11 RDNA)

    @property
    def split_k(self) -> bool:
        """The two lane halves hold disjoint K halves (gfx12 RDNA)."""
        return self.frag * 2 == RDNA_WMMA_K

    @property
    def rows_interleaved(self) -> bool:
        """Accumulator row ``i`` is ``2 * i + l // 16`` (gfx11 RDNA)."""
        return not self.split_k


def _ab(dtype: str) -> str:
    return "bf16" if dtype == "bf16" else "f16"


def rdna_wmma_reason(target: ArchTarget, arch: str, dtype: str) -> str | None:
    """Why ``target`` has no register-staged 16x16x16 WMMA for conv ``dtype``
    (None if it has): no layout row for its family, or no such atom."""
    if target.target_family not in RDNA_STAGED_FAMILIES:
        return f"no register-staged WMMA layout on {arch}"
    ab = _ab(dtype)
    if not target.mma.has_shape(
        family="wmma", a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=16, n=16, k=16
    ):
        return f"missing wmma_f32_16x16x16_{ab} on {arch}"
    return None


def rdna_wmma_atom(arch: str, dtype: str) -> RdnaWmmaAtom:
    """The 16x16x16 WMMA of ``arch`` for conv ``dtype`` ("fp16" / "bf16")."""
    target = ArchTarget.from_gfx(arch)
    why = rdna_wmma_reason(target, arch, dtype)
    if why is not None:
        raise ValueError(why)
    ab = _ab(dtype)
    op = target.mma.op_for_shape(
        family="wmma", a_dtype=ab, b_dtype=ab, c_dtype="fp32", m=16, n=16, k=16
    )
    return RdnaWmmaAtom(op=op, frag=RDNA_STAGED_FAMILIES[target.target_family])


def read_frag(
    b: IRBuilder,
    smem: Value,
    c0: Value,
    addr: Value,
    io_type: Type,
    frag: int = 8,
) -> Value:
    """One lane's A / B fragment: the ``frag`` consecutive halves at LDS
    element ``addr`` (one 16-byte read for 8, two concatenated for 16)."""
    lo = b.smem_load_vN(smem, c0, addr, dtype=io_type, n=8)
    if frag == 8:
        return lo
    hi = b.smem_load_vN(smem, c0, b.add(addr, b.const_i32(8)), dtype=io_type, n=8)
    return b.vec_concat(lo, hi)


def stage_acc(
    b: IRBuilder,
    smem: Value,
    c0: Value,
    row_base: Value,
    col0: Value,
    lhalf: Value,
    val: Value,
    interleaved: bool = False,
) -> None:
    """Store one lane's 8 accumulator rows (already cast to the I/O type) of a
    16-row tile whose row 0 is LDS element ``row_base + col0``: rows
    ``8 * lhalf .. + 7`` are contiguous, one 16-byte store; with
    ``interleaved`` (gfx11 RDNA) the rows are ``2 * i + lhalf``, eight 2-byte
    stores."""
    if not interleaved:
        col = b.add(col0, b.mul(lhalf, b.const_i32(8)))
        b.smem_store_vN(smem, [c0, b.add(row_base, col)], val, n=8)
        return
    base = b.add(row_base, b.add(col0, lhalf))
    for i in range(8):
        b.smem_store_vN(
            smem, [c0, b.add(base, b.const_i32(2 * i))], b.vec_extract(val, i), n=1
        )


def transpose8(b: IRBuilder, rows: Sequence[Value], elem: Type) -> list[Value]:
    """Transpose eight ``<8 x elem>`` (2-byte) rows: output ``j`` is element
    ``j`` of every row. 32 ``v_perm_b32``: dword ``e`` of output ``j`` pairs
    element ``j`` of rows ``2e`` and ``2e + 1``."""
    words = [b.vec_bitcast(r, VectorType(I32, 4)) for r in rows]
    w = [[b.vec_extract(x, d) for d in range(4)] for x in words]
    out = []
    for j in range(8):
        d, sel = j // 2, (0x07060302 if j % 2 else 0x05040100)
        dw = [b.byte_perm(w[2 * e + 1][d], w[2 * e][d], sel) for e in range(4)]
        out.append(b.vec_bitcast(b.vec_pack(dw, I32), VectorType(elem, 8)))
    return out
