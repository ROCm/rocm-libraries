# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""K permutations: one wide LDS read that feeds several matrix atoms.

The dot product does not change when A and B use the same permutation of K. A kernel uses this to read
wide. On gfx942 one 16-byte `ds_read_b128` gives a lane 8 consecutive K values, and the 16 x 16 x 16
f16 atom takes 4 K per lane. Two atoms share the read: atom `a` takes the lane's values
`4a .. 4a + 3`. Instruction K `i = 4g + j` of atom `a` then holds logical K `8g + 4a + j` for K group
`g` and lane value `j`.

`KPermutation` is that map, with one row per atom of the read. It is a bijection of the K span of all
the atoms together. `check_k_pack` applies it to the canonical A and B layouts of the atom and asks the
existing `mma_pair_k_aligned` whether A and B still hold the same K at every instruction K. The same
permutation on both operands passes. A permutation on one operand only does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from .transforms import Diagnostic, mma_pair_k_aligned


@dataclass(frozen=True)
class KPermutation:
    """`table[atom][instruction K] = logical K`, a bijection over `atoms * atom_k` values."""

    table: Tuple[Tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not self.table or any(len(row) != len(self.table[0]) for row in self.table):
            raise ValueError("a KPermutation needs one equally long row per atom")
        flat = [k for row in self.table for k in row]
        if sorted(flat) != list(range(len(flat))):
            raise ValueError(
                f"a KPermutation must visit every K in 0..{len(flat) - 1} exactly once, got {flat}"
            )

    @property
    def atoms(self) -> int:
        return len(self.table)

    @property
    def atom_k(self) -> int:
        return len(self.table[0])

    @classmethod
    def identity(cls, atoms: int, atom_k: int) -> "KPermutation":
        return cls(
            tuple(tuple(a * atom_k + i for i in range(atom_k)) for a in range(atoms))
        )

    @classmethod
    def split_read(
        cls, groups: int, atom_k_per_lane: int, atoms_per_read: int
    ) -> "KPermutation":
        """One read of `atoms_per_read * atom_k_per_lane` consecutive K values per lane feeds
        `atoms_per_read` atoms. `groups` is the number of K groups of the atom (lane // 16 on a wave of
        64: 4). Instruction K `i = atom_k_per_lane * g + j` of atom `a` holds logical K
        `atoms_per_read * atom_k_per_lane * g + atom_k_per_lane * a + j`."""
        graph = cls.graph(groups, atom_k_per_lane, atoms_per_read)
        return cls(
            tuple(
                tuple(
                    graph.evaluate((a, i))[0] for i in range(groups * atom_k_per_lane)
                )
                for a in range(atoms_per_read)
            )
        )

    @staticmethod
    def graph(groups: int, atom_k_per_lane: int, atoms_per_read: int):
        """The permutation of `split_read` as a coordinate graph `(atom, k) -> logical`, from the
        existing node kinds: `unmerge` cuts `k` into `(g, j)` and `embed` weighs them.
        """
        from .tensor_transforms import (
            embed,
            inputs,
            make_transform_graph,
            outputs,
            unmerge,
        )

        return make_transform_graph(
            inputs(atom=atoms_per_read, k=groups * atom_k_per_lane),
            unmerge("k", ("g", "j"), (groups, atom_k_per_lane)),
            embed(
                ("g", "atom", "j"),
                "logical",
                (atoms_per_read * atom_k_per_lane, atom_k_per_lane, 1),
            ),
            outputs("logical"),
        )

    def apply(self, canon, atom: int, *, k_axis: int = 1) -> Dict[tuple, tuple]:
        """The forward map `{(lane, register) -> coordinate}` with the K label of atom `atom`
        replaced by its logical K. `canon` is the atom's canonical layout (an encoding or a map).
        """
        from .transforms._core import as_forward_map

        row = self.table[atom]
        out = {}
        for key, coord in as_forward_map(canon).items():
            out[key] = coord[:k_axis] + (row[coord[k_axis]],) + coord[k_axis + 1 :]
        return out


def check_k_pack(
    a_canon,
    b_canon,
    perm_a: KPermutation,
    perm_b: KPermutation | None = None,
    *,
    k_axis: int = 1,
) -> Diagnostic:
    """Gate: after A is relabelled by `perm_a` and B by `perm_b` (default: the same as A), does every
    atom of the read still pair equal K labels? Returns the first non-`ok` `Diagnostic` of
    `mma_pair_k_aligned`, or an `ok` one. A and B must use permutations of the same shape.
    """
    perm_b = perm_a if perm_b is None else perm_b
    if (perm_a.atoms, perm_a.atom_k) != (perm_b.atoms, perm_b.atom_k):
        return Diagnostic(
            "error",
            f"A permutes {perm_a.atoms} atoms of K {perm_a.atom_k} and B permutes {perm_b.atoms} atoms "
            f"of K {perm_b.atom_k}: the two operands must share one read shape",
        )
    for atom in range(perm_a.atoms):
        d = mma_pair_k_aligned(
            perm_a.apply(a_canon, atom, k_axis=k_axis),
            perm_b.apply(b_canon, atom, k_axis=k_axis),
            a_canon=a_canon,
            b_canon=b_canon,
            k_axis=k_axis,
        )
        if d.severity != "ok":
            return Diagnostic(d.severity, f"atom {atom} of the read: {d.message}")
    return Diagnostic(
        "ok",
        f"A and B use the same K permutation over {perm_a.atoms} atoms of K {perm_a.atom_k}",
    )
