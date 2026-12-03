# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for `rocke.analysis.hot_loop`.

The synthetic tests build an `llvm-objdump` listing from a list of instructions. They need no
tool and no GPU. The compile test builds one real gfx942 kernel and reads its code object.
"""

import pytest

from rocke.analysis import diff_hot_loops, find_hot_loop, find_hot_loops, kernel_counts
from rocke.analysis.hot_loop import classify

BASE = 0x1800


def listing(symbol, insts, base=BASE):
    """Return objdump text. Each item is `text` or `(text, target_index)` for a branch."""
    lines = [f"{base:016x} <{symbol}>:"]
    for i, item in enumerate(insts):
        text, target = (item, None) if isinstance(item, str) else item
        addr = base + 4 * i
        tail = f"// {addr:016X}: BF850000"
        if target is not None:
            off = 4 * target
            tail += f" <{symbol}+0x{off:x}>" if off else f" <{symbol}>"
        lines.append(f"\t{text:<50} {tail}")
    return "\n".join(lines)


def simple_gemm_loop():
    # index: 0 prologue, 1..9 loop body, 10 epilogue
    return [
        "s_mov_b32 s0, 0",
        "buffer_load_dwordx4 v[0:3], v4, s[8:11], 0 offen lds",
        "ds_read_b128 v[4:7], v8",
        "v_mfma_f32_16x16x32_f16 v[0:3], v[4:7], v[8:11], v[0:3]",
        "v_mfma_f32_16x16x32_f16 v[0:3], v[4:7], v[8:11], v[0:3]",
        "v_add_u32 v1, v2, v3",
        "s_waitcnt vmcnt(0)",
        "s_barrier",
        "s_add_i32 s0, s0, 1",
        ("s_cbranch_scc1 -9", 1),
        "buffer_store_dwordx4 v[0:3], v4, s[8:11], 0 offen",
    ]


def test_classify_names_each_instruction_family():
    assert classify("v_mfma_f32_16x16x16_f16") == "MFMA"
    assert classify("ds_read_b128") == "DSR"
    assert classify("ds_write_b64") == "DSW"
    assert classify("ds_bpermute_b32") == "DSX"
    assert classify("buffer_load_dwordx4", "v[0:3], v4, s[8:11], 0 offen") == "VLD"
    assert classify("buffer_load_dword", "v1, s[8:11], 0 offen lds") == "DMA"
    assert classify("buffer_store_dwordx4") == "VST"
    assert classify("s_waitcnt", "vmcnt(0)") == "WAIT"
    assert classify("s_barrier") == "BAR"
    assert classify("s_cbranch_scc1") == "BR"
    assert classify("v_add_u32") == "VALU"
    assert classify("s_add_i32") == "SALU"
    assert classify("v_accvgpr_read_b32") == "ACC"


def test_hot_loop_is_the_body_of_the_backward_branch():
    loop = find_hot_loop(listing("k", simple_gemm_loop()))

    assert loop is not None
    assert loop.symbol == "k"
    assert loop.start == BASE + 4 * 1
    assert loop.end == BASE + 4 * 9
    assert len(loop.lines) == 9
    assert loop.counts == {
        "MFMA": 2,
        "DSR": 1,
        "DMA": 1,
        "VALU": 1,
        "SALU": 1,
        "WAIT": 1,
        "BAR": 1,
        "BR": 1,
    }
    # The prologue and the epilogue are not part of the loop.
    assert "VST" not in loop.counts


def test_signature_run_length_encodes_the_class_order():
    loop = find_hot_loop(listing("k", simple_gemm_loop()))

    assert loop.signature() == "DMA DSR MFMAx2 VALU WAIT BAR SALU BR"


def test_zero_target_offset_is_a_loop_to_the_symbol_start():
    insts = [
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",
        "s_add_i32 s0, s0, 1",
        ("s_cbranch_scc1 -3", 0),
    ]
    loop = find_hot_loop(listing("k", insts))

    assert loop is not None
    assert loop.start == BASE


def test_loop_without_matrix_instructions_is_not_a_hot_loop():
    insts = ["s_add_i32 s0, s0, 1", "v_add_u32 v1, v2, v3", ("s_cbranch_scc1 -3", 0)]

    assert find_hot_loop(listing("k", insts)) is None


def test_forward_branch_is_not_a_loop():
    insts = [
        ("s_cbranch_scc1 1", 2),
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",
        "s_endpgm",
    ]

    assert find_hot_loops(listing("k", insts)) == {}


def test_two_back_edges_to_one_head_make_one_loop():
    # The first back-edge is in the middle of the body; the loads sit after it.
    insts = [
        "s_mov_b32 s0, 0",  # 0
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",  # 1 head
        ("s_cbranch_scc0 -2", 1),  # 2 first back-edge
        "buffer_load_dwordx4 v[0:3], v4, s[8:11], 0 offen lds",  # 3
        "s_waitcnt vmcnt(0)",  # 4
        ("s_branch -5", 1),  # 5 second back-edge
        "s_endpgm",  # 6
    ]
    loop = find_hot_loop(listing("k", insts))

    assert loop.start == BASE + 4 * 1
    assert loop.end == BASE + 4 * 5
    assert loop.counts["DMA"] == 1


def test_unrolled_kernel_has_no_loop_and_reports_whole_kernel_counts():
    insts = [
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",
        "s_barrier",
        "s_endpgm",
    ]
    text = listing("k", insts)

    assert find_hot_loop(text) is None
    assert kernel_counts(text) == {"MFMA": 2, "BAR": 1, "SALU": 1}


def test_inner_loop_wins_over_the_loop_that_contains_it():
    insts = [
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",  # 0 outer only
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",  # 1 inner
        "ds_read_b128 v[4:7], v8",  # 2 inner
        ("s_cbranch_scc1 -3", 1),  # 3 inner branch
        "v_mfma_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]",  # 4 outer only
        ("s_cbranch_scc1 -6", 0),  # 5 outer branch
    ]
    loop = find_hot_loop(listing("k", insts))

    assert loop.start == BASE + 4
    assert loop.end == BASE + 4 * 3
    assert loop.counts["MFMA"] == 1


def test_loops_of_two_symbols_are_reported_separately():
    a = listing("a", simple_gemm_loop(), base=0x1000)
    b = listing("b", simple_gemm_loop(), base=0x2000)

    loops = find_hot_loops(a + "\n" + b)

    assert sorted(loops) == ["a", "b"]
    assert loops["b"].start == 0x2000 + 4
    assert find_hot_loop(a + "\n" + b) is None  # two kernels: the caller must name one
    assert find_hot_loop(a + "\n" + b, "b").symbol == "b"


def test_stats_reuses_parse_isa_on_the_loop_body():
    loop = find_hot_loop(listing("k", simple_gemm_loop()))

    assert loop.stats.mfma == 2
    assert loop.stats.ds_read == 1
    assert loop.stats.s_barrier == 1


def test_diff_is_empty_for_equal_loops_and_names_each_difference():
    base = find_hot_loop(listing("k", simple_gemm_loop()))
    changed = simple_gemm_loop()
    changed.insert(3, "v_mfma_f32_16x16x32_f16 v[0:3], v[4:7], v[8:11], v[0:3]")
    changed.insert(3, "v_add_u32 v1, v2, v3")
    # Keep the branch target consistent: it still points at index 1 and the loop grows by two.
    changed[-2] = ("s_cbranch_scc1 -11", 1)
    cand = find_hot_loop(listing("k", changed))

    assert diff_hot_loops(base, base) == []
    diff = diff_hot_loops(base, cand)
    assert "MFMA: 2 -> 3" in diff
    assert any(d.startswith("VALU: 1 -> 2") for d in diff)
    # A VALU tolerance of 100% accepts the extra VALU instruction but not the extra MFMA.
    assert diff_hot_loops(base, cand, valu_tolerance=1.0) == ["MFMA: 2 -> 3"]


@pytest.mark.parametrize("arch", ["gfx942"])
def test_real_kernel_has_a_hot_loop(arch, tmp_path):
    """A real code object: the parser must find the K loop of a small gfx942 GEMM."""
    try:
        from rocke.analysis.hot_loop import _find_tool, hot_loop_of_hsaco

        _find_tool("llvm-objdump")
        _find_tool("llvm-readelf")
    except FileNotFoundError:
        pytest.skip("llvm-objdump or llvm-readelf is missing")
    from rocke.helpers.compile import compile_kernel
    from rocke.helpers.tiling.kernels.tiling_gemm_gfx942 import (
        build_gfx942_gemm_k64,
        select_config_gfx942,
    )

    cfg = select_config_gfx942(1024, 1024, 1024)
    cfg.pop("k64", None)
    kernel, _ = build_gfx942_gemm_k64(1024, 1024, 1024, **cfg)
    art = compile_kernel(kernel, arch=arch)
    data = art.hsaco if isinstance(art.hsaco, bytes) else open(art.hsaco, "rb").read()
    path = tmp_path / "k.hsaco"
    path.write_bytes(data)

    loop = hot_loop_of_hsaco(path)

    assert loop is not None
    assert loop.counts.get("MFMA", 0) >= 8
    assert loop.counts.get("BAR", 0) >= 1
    assert loop.counts.get("DSR", 0) >= 1
    assert loop.stats.mfma == loop.counts["MFMA"]
