# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""`KPermutation` and `check_k_pack`: one wide read feeding several atoms. CPU only."""

from __future__ import annotations

import pytest

from rocke.core.ir import F16, F32, FP8E4M3
from rocke.tiling.kpack import KPermutation, check_k_pack
from rocke.tiling.mma.mma_operation import TileMma
from rocke.tiling.mma.warp_encoding import canonical_layouts


def canon(shape, dtype, target):
    mma = TileMma(shape, a=dtype, b=dtype, c=F32, target=target)
    a, b, _ = canonical_layouts(mma.plan.traits, mma.subtiles)
    return a, b


def test_the_gfx942_f16_split_read_is_the_documented_map():
    perm = KPermutation.split_read(groups=4, atom_k_per_lane=4, atoms_per_read=2)

    # instruction K i = 4g + j of atom a holds logical K 8g + 4a + j
    for a in range(2):
        for g in range(4):
            for j in range(4):
                assert perm.table[a][4 * g + j] == 8 * g + 4 * a + j
    assert (perm.atoms, perm.atom_k) == (2, 16)


def test_the_graph_and_the_table_agree_and_visit_every_k_once():
    graph = KPermutation.graph(4, 4, 2)

    values = sorted(graph.evaluate((a, k))[0] for a in range(2) for k in range(16))

    assert values == list(range(32))


def test_gfx942_f16_both_operands_permuted_alike_is_sound():
    a, b = canon((16, 16, 16), F16, "gfx942")
    perm = KPermutation.split_read(4, 4, 2)

    assert check_k_pack(a, b, perm).severity == "ok"


def test_gfx942_f8_both_operands_permuted_alike_is_sound():
    """The f8 atom takes 8 K per lane; one 16-byte read feeds two of them."""
    a, b = canon((16, 16, 32), FP8E4M3, "gfx942")
    perm = KPermutation.split_read(4, 8, 2)

    assert (perm.atoms, perm.atom_k) == (2, 32)
    assert check_k_pack(a, b, perm).severity == "ok"


def test_permuting_one_operand_only_is_refused():
    a, b = canon((16, 16, 16), F16, "gfx942")
    perm = KPermutation.split_read(4, 4, 2)
    identity = KPermutation.identity(2, 16)

    d = check_k_pack(a, b, perm, identity)

    assert d.severity != "ok"
    assert d.message.startswith("atom 0 of the read:")


def test_two_different_permutations_are_refused():
    a, b = canon((16, 16, 16), F16, "gfx942")
    perm = KPermutation.split_read(4, 4, 2)
    swapped = KPermutation(tuple(reversed(perm.table)))

    assert check_k_pack(a, b, perm, swapped).severity != "ok"


def test_operands_must_share_one_read_shape():
    a, b = canon((16, 16, 16), F16, "gfx942")

    d = check_k_pack(
        a, b, KPermutation.split_read(4, 4, 2), KPermutation.identity(1, 16)
    )

    assert d.severity == "error" and "share one read shape" in d.message


def test_one_atom_per_read_is_the_identity_and_is_sound_on_gfx950():
    a, b = canon((16, 16, 32), F16, "gfx950")
    perm = KPermutation.split_read(4, 8, 1)

    assert perm == KPermutation.identity(1, 32)
    assert check_k_pack(a, b, perm).severity == "ok"


def test_a_table_that_repeats_a_k_is_refused():
    with pytest.raises(ValueError, match="exactly once"):
        KPermutation(((0, 1, 2, 3), (3, 4, 5, 6)))
    with pytest.raises(ValueError, match="equally long"):
        KPermutation(((0, 1), (2,)))
