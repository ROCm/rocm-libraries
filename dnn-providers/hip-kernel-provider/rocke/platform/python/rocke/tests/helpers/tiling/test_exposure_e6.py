# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""E6, the decision count of `rocke.analysis.exposure` (follow-up item F7, AICK-3607). CPU only."""

from __future__ import annotations

import pathlib

import pytest

from rocke.analysis.exposure import decisions, exposure

PY = pathlib.Path(__file__).resolve().parents[3]
ATOMS = PY / "kernels" / "gemm"
CONTROLS = PY / "helpers" / "tiling" / "kernels"

SRC = """
from rocke.tiling.mma_atom import KPack
SWIZZLE = {64: XorSwizzle(128, 0, 0)}
K_SWAP = {64: False, 128: True}
LAYOUTS = {"TN": ("k", "k")}

def build(b, M, *, stages: int = 2, group_m=None, xor_on="chunk", n_waves=4):
    if M % 16:
        raise ValueError(f"M {M % 16}")
    n_thr = 64 * n_waves
    k = KPack(16, 8)
    x = b.const_i32(12)
    b.param("A", None, align=16)
    b.s_waitcnt(vmcnt=3)
    pipe = Ring(b, stages=stages, dma_pos="pre")
    reader = Reader(k_swap=True)
    block_align = 8 if stages == 2 else 0
    return 2 * stages

def run_build(M):
    return M * 1000
"""


def test_decisions_counts_each_class():
    d = decisions(SRC)
    assert d.counts == {"W": 1, "S": 2, "T": 2, "P": 2, "F": 2, "H": 2, "L": 3}, d.where
    assert d.total == 14 and exposure(SRC).e6 == 14
    texts = {(c, t) for c, _, t in d.where}
    assert ("P", "stages=2") in texts and ("P", "dma_pos='pre'") in texts
    assert ("F", "xor_on='chunk'") in texts
    assert ("S", "k_swap=True") in texts
    # `group_m=None` lets the atom decide; host code (`run_*`) and the raise check do not count.
    assert not any("group_m" in t or "1000" in t or "% 16" in t for _, _, t in d.where)


def test_decisions_of_one_function_keeps_the_tables_it_reads():
    src = SRC + "\ndef other(b):\n    return 32 * 2\n"
    whole = decisions(src)
    one = decisions(src, functions=["build"])
    assert whole.counts["H"] == one.counts["H"] + 1
    assert (
        one.counts["S"] == 1 and one.counts["T"] == 0
    )  # tables not read by `build` drop
    with pytest.raises(ValueError, match="no top-level function"):
        decisions(src, functions=["nope"])


# E6 per atom kernel file and per control function at `eb038df52ee` + F7. A change in an atom kernel
# that moves a decision into or out of kernel code changes these numbers: update them on purpose.
ATOM_E6 = {
    "atom_k64": 17,
    "atom_k32": 17,
    "atom_dma": 24,
    "atom_dma_f8": 15,
    "atom_gemm_bias_act": 33,
}
CONTROL_E6 = {
    ("tiling_gemm_gfx942", ("build_gfx942_gemm_k64",)): 102,
    ("tiling_gemm_gfx942", ("build_gfx942_gemm",)): 95,
    (
        "tiling_gemm_general",
        ("build_dma_gemm", "_swizzled_lds_reader", "_wide_store", "_concat_all"),
    ): 139,
    ("tiling_gemm_general_f8", ("build_dma_gemm_f8", "_lds_store")): 74,
}


@pytest.mark.parametrize("name", sorted(ATOM_E6))
def test_atom_kernel_e6(name):
    d = decisions((ATOMS / f"{name}.py").read_text())
    assert d.counts["W"] == 0, d.where
    assert d.total == ATOM_E6[name], d.where


@pytest.mark.parametrize("key", sorted(CONTROL_E6))
def test_control_function_e6(key):
    module, funcs = key
    d = decisions((CONTROLS / f"{module}.py").read_text(), functions=funcs)
    assert d.total == CONTROL_E6[key], d.counts
