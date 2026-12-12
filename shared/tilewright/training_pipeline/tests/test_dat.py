# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import json
import re
from pathlib import Path

import msgpack
import pytest

from bench_fakes import LIBRARY_STEM, OTHER_STEM, solution, write_logic
from lib import audit, dat
from lib import hipblaslt_launch as hl
from lib import kernel_identity as ki

BBS_NN = (
    "TensileLibrary_BB_BB_HA_Bias_SAV_Type_BB_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx950"
)


def test_filename_decoding_keeps_mx_and_scalar_f8_apart():
    assert dat.parse_scale_mode(LIBRARY_STEM + ".dat") == 3
    assert dat.parse_scale_mode(OTHER_STEM + ".dat.zlib") == 1
    assert dat.parse_scale_mode(BBS_NN + ".dat") == 0
    assert dat.parse_scale_mode("unrelated.dat") is None
    mxf4 = "TensileLibrary_F4F4_BF4_HA_MXAE8B32_MXBE8B32_Bias_SAV_UA_Type_F4B_HPA"
    assert dat.parse_scale_mode(mxf4 + "_Contraction_l_Alik_Bljk_Cijk_Dijk.dat") == 3
    # The MX libraries that also take scalar A and B scales, one of f32 output,
    # are block-scaled; the scalar-scaled F8 library of f32 output is not.
    tail = "_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1250.dat"
    for head in (
        "TensileLibrary_F8F8_SF8_HA_MXAE8B32_MXBE8B32_Bias_SAB_SAV_UA_Type_F8S_HPA",
        "TensileLibrary_F4F4_BF4_HA_MXAE8B32_MXBE8B32_Bias_SAB_SAV_UA_Type_F4B_HPA",
    ):
        assert dat.parse_scale_mode(head + tail) == 3, head
    scalar = "TensileLibrary_F8F8_SF8_HA_Bias_SAB_SAV_UA_Type_F8S_HPA"
    assert dat.parse_scale_mode(scalar + tail) != 3


def test_a_stem_names_the_mx_block_of_each_block_scaled_operand():
    assert dat.stem_mx_blocks(LIBRARY_STEM) == {"A": 32, "B": 32}
    assert dat.stem_mx_blocks(OTHER_STEM) == {}
    assert dat.stem_mx_blocks(BBS_NN) == {}
    head, tail = "TensileLibrary_F4F4_BF4_HA_", "_Bias_UA_Type_F4B_HPA_Contraction_l"
    for blocks, want in (
        ("MXAE5M3B16_MXBE5M3B16", {"A": 16, "B": 16}),
        ("MXAF8B16_MXBF8B16", {"A": 16, "B": 16}),
        ("MXAE8B32", {"A": 32}),
    ):
        assert dat.stem_mx_blocks(head + blocks + tail) == want, blocks
    # XFloat32's `_MX_` names no block.
    xf32 = "TensileLibrary_SS_SS_HA_Bias_SAV_MX_UA_Type_SS_Contraction_l_Alik_Bljk"
    assert dat.stem_mx_blocks(xf32 + "_Cijk_Dijk_gfx950") == {}


def test_mx_block_sizes():
    assert dat.mx_block_size_for_scale_mode(None) == 0
    assert dat.mx_block_size_for_scale_mode(1) == 0
    assert dat.mx_block_size_for_scale_mode(3) == 32
    assert dat.mx_block_size_for_scale_mode(4) == 16
    sizes = [dat.mx_block_size_for_scale_mode(m) for m in (5, 6, 7, 8)]
    assert sizes == [32, 16, 32, 16]
    assert dat.mx_block_size_for_scale_mode(1001) == 32
    assert dat.mx_block_size_for_scale_mode(999) == 0


def test_contraction_logic_names_and_stems():
    assert dat.is_tensile_contraction_logic(LIBRARY_STEM + ".dat")
    assert dat.is_tensile_contraction_logic(LIBRARY_STEM + ".dat.zlib")
    assert not dat.is_tensile_contraction_logic("TensileLibrary_lazy_gfx1250.dat")
    assert not dat.is_tensile_contraction_logic(LIBRARY_STEM + ".yaml")
    assert dat.logic_stem(LIBRARY_STEM + ".dat.zlib") == LIBRARY_STEM
    assert dat.logic_stem(LIBRARY_STEM + ".dat") == LIBRARY_STEM


def test_kernel_dat_info_fields():
    info = dat.kernel_dat_info(
        solution(7, 3, (256, 128, 64), nta=4, ntb=2, occupancy=2, grvw=(8, 4), gwvw=2)
    )
    attributes = info.pop("attributes")
    assert set(attributes) == set(dat.ATTRIBUTE_NAMES) | {dat.WORKSPACE_SIZE_PER_ELEM_C}
    assert (attributes["non_temporal_a"], attributes["gwvw_c"]) == (4, 2)
    assert attributes[dat.WORKSPACE_SIZE_PER_ELEM_C] == 0
    assert info == {
        "sol_idx_global": 7,
        "sol_idx_local": 3,
        "kernel_name": "Cijk_Alik_Bljk_F8BS_MT256x128x64_MI16x16x1_SN_TEST",
        "mt_m": 256,
        "mt_n": 128,
        "mt_k": 64,
        "mi_m": 16,
        "mi_n": 16,
        "mi_k": 128,
        "occupancy": 2,
        "cache_hints_a": 4,
        "cache_hints_b": 2,
        "grvw_a": 8,
        "grvw_b": 4,
        "gwvw_d": 2,
        "tdm_inst": 0,
    }


@pytest.mark.parametrize("mi", [(0, 0, 0, 0), (0, 0, 0), ()])
def test_dot2_kernels_get_the_runtime_matrix_instruction(mi):
    info = dat.kernel_dat_info(solution(1, 0, mi=mi))
    assert (info["mi_m"], info["mi_n"], info["mi_k"]) == dat.DOT2_MI == (1, 1, 64)


@pytest.mark.parametrize(
    "temporal, expected", [((0, 0), (0, 0)), ((1, 2), (4, 0)), ((3, 1), (4, 4))]
)
def test_temporal_hints_replace_nontemporal(temporal, expected):
    sol = solution(1, 0, nta=2, ntb=2)
    sol["sizeMapping"].update(
        hasTemporalHint=True, temporalHintA=temporal[0], temporalHintB=temporal[1]
    )
    info = dat.kernel_dat_info(sol)
    assert (info["cache_hints_a"], info["cache_hints_b"]) == expected
    a = info["attributes"]
    assert (a["non_temporal_a"], a["non_temporal_b"], a["has_temporal_hint"]) == (
        2,
        2,
        1,
    )
    assert (a["temporal_hint_a"], a["temporal_hint_b"]) == temporal


TDM_CASES = json.loads(
    (Path(__file__).resolve().parent / "data" / "tdm_identity_cases.json").read_text()
)


def test_the_shared_tdm_cases_name_the_identity_rule():
    from lib import kernel_identity as ki

    assert TDM_CASES["rule"] == ki.IDENTITY_RULE


@pytest.mark.parametrize("case", TDM_CASES["cases"], ids=lambda c: c["name"][-34:])
def test_tdm_inst_and_canonical_names_follow_the_shared_cases(case):
    from lib import kernel_identity as ki

    sol = dict(solution(1, 0), name=case["name"])
    if case["tdm_inst_parameter"] is not None:
        sol["sizeMapping"]["tdmInst"] = case["tdm_inst_parameter"]
    if case.get("error"):
        with pytest.raises(ValueError, match="^solution 1: "):
            dat.kernel_dat_info(sol)
        return
    assert dat.tdm_inst(sol) == case["tdm_inst"]
    assert dat.canonical_name(case["name"], case["tdm_inst"]) == case["canonical_name"]
    if case["tdm_inst_parameter"] is None:
        assert dat.canonical_name(case["name"]) == case["canonical_name"]
    info = dat.kernel_dat_info(sol)
    assert info["tdm_inst"] == case["tdm_inst"]
    assert ki.canonical_name(info) == case["canonical_name"]


@pytest.mark.parametrize(
    "tdm, hints", [(0, (4, 4)), (1, (0, 4)), (2, (4, 0)), (3, (0, 0))]
)
def test_operands_the_tensor_data_mover_loads_have_no_cache_hint(tdm, hints):
    """Whether the temporal hint or the non-temporal field gives the hint,
    and whether the name or the sizeMapping gives TDMInst, a loaded
    operand's cache hint is 0; its attributes keep what the file says."""
    temporal = solution(1, 0, nta=2, ntb=2)
    temporal["name"] += f"_TDMI{tdm}_THA1_THB3"
    temporal["sizeMapping"].update(
        hasTemporalHint=True, temporalHintA=1, temporalHintB=3
    )
    plain = solution(2, 0, nta=4, ntb=4, tdmInst=tdm)
    for sol in (temporal, plain):
        info = dat.kernel_dat_info(sol)
        assert (info["cache_hints_a"], info["cache_hints_b"]) == hints
        assert info["tdm_inst"] == tdm
    a = dat.kernel_dat_info(temporal)["attributes"]
    assert (a["temporal_hint_a"], a["temporal_hint_b"], a["has_temporal_hint"]) == (
        1,
        3,
        1,
    )
    assert dat.kernel_dat_info(plain)["attributes"]["non_temporal_a"] == 4


def _cache_hint_cases():
    path = Path(__file__).resolve().parent / "data" / "tdm_cache_hint_cases.tsv"
    rows = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            name, *values = line.split()
            assert len(values) == 8, line
            rows.append((name, *(int(v) for v in values)))
    return rows


@pytest.mark.parametrize("case", _cache_hint_cases(), ids=lambda c: c[0][-34:])
def test_cache_hints_follow_the_cases_tensilelite_reads(case):
    """tests/data/tdm_cache_hint_cases.tsv, which TensileLite's tests read
    with TilewrightRanker::makeConfig: the TDMInst a solution name spells
    and the cache hints of A and B the engine gets."""
    name, temporal, hint_a, hint_b, nta, ntb, tdm, cache_a, cache_b = case
    sol = dict(solution(1, 0, nta=nta, ntb=ntb), name=name)
    if temporal:
        sol["sizeMapping"].update(
            hasTemporalHint=True, temporalHintA=hint_a, temporalHintB=hint_b
        )
    assert dat.tdm_inst(sol) == tdm
    assert dat.tdm_inst_of_name(name) == tdm or (
        tdm == 0 and dat.tdm_inst_of_name(name) is None
    )
    info = dat.kernel_dat_info(sol)
    assert (info["cache_hints_a"], info["cache_hints_b"]) == (cache_a, cache_b)


@pytest.mark.parametrize("occ, expected", [(-1, 1), (0, 1), (1, 1), (4, 4)])
def test_occupancy_is_clamped(occ, expected):
    assert dat.kernel_dat_info(solution(1, 0, occupancy=occ))["occupancy"] == expected


def test_read_plain_and_compressed_logic(tmp_path):
    sols = [solution(10, 0), solution(11, 1)]
    plain = write_logic(tmp_path / (LIBRARY_STEM + ".dat"), sols)
    packed = write_logic(tmp_path / (OTHER_STEM + ".dat.zlib"), sols)
    assert dat.read_tensile_logic(plain)["solutions"][1]["index"] == 11
    assert dat.read_tensile_logic(packed)["solutions"][0]["index"] == 10
    bad = tmp_path / "bad_Contraction.dat"
    bad.write_bytes(b"\xc1not msgpack")
    assert dat.read_tensile_logic(bad) is None


def test_library_logic_path_and_kernels(tmp_path):
    with pytest.raises(FileNotFoundError):
        dat.library_logic_path(tmp_path, LIBRARY_STEM)
    write_logic(
        tmp_path / (LIBRARY_STEM + ".dat.zlib"), [solution(5, 1), solution(3, 0)]
    )
    assert dat.library_logic_path(tmp_path, LIBRARY_STEM).name.endswith(".dat.zlib")
    kernels = dat.load_library_kernels(tmp_path, LIBRARY_STEM)
    assert [k["sol_idx_global"] for k in kernels] == [5, 3]


def test_the_kernel_pool_is_the_prediction_table(tmp_path):
    sols = [solution(i, i, (64 * (i + 1), 64, 64)) for i in range(6)]
    path = write_logic(tmp_path / (LIBRARY_STEM + ".dat"), sols, table=[4, 2, 5, 3])
    assert dat.prediction_table(dat.read_tensile_logic(path)) == [4, 2, 5, 3]
    kernels = dat.load_library_kernels(tmp_path, LIBRARY_STEM)
    assert [k["sol_idx_global"] for k in kernels] == [4, 2, 5, 3]
    assert [k["mt_m"] for k in kernels] == [320, 192, 384, 256]
    index = dat.load_kernel_index(tmp_path, library_stem=LIBRARY_STEM)
    assert sorted(index.by_index) == list(range(6))
    assert dat.prediction_table({"solutions": []}) is None


def _two_prediction_rows(first, second):
    rows = [
        {"predicate": {"type": "PredictionMatching"}, "library": lib}
        for lib in (
            {"type": "Prediction", "table": first},
            {"type": "Prediction", "table": second},
        )
    ]
    return {"type": "Problem", "rows": rows}


def test_identical_prediction_tables_are_one_pool():
    doc = {"library": _two_prediction_rows([3, 1], [3, 1])}
    assert dat.prediction_table(doc) == [3, 1]


@pytest.mark.parametrize(
    "library, message",
    [
        (_two_prediction_rows([3, 1], [1, 3]), "2 different Prediction tables"),
        ({"type": "Prediction", "table": [1, 1]}, "repeats a solution index"),
        ({"type": "Prediction", "table": [{"index": 1}]}, "not a list of indices"),
        ({"type": "Prediction", "table": [True]}, "not a list of indices"),
        ({"type": "Prediction", "table": 5}, "not a list of indices"),
        ({"type": "Prediction", "table": [1, 9]}, "does not hold, e.g. 9"),
    ],
)
def test_prediction_tables_the_pipeline_cannot_follow(tmp_path, library, message):
    doc = {"solutions": [solution(1, 0), solution(2, 1)], "library": library}
    (tmp_path / (LIBRARY_STEM + ".dat")).write_bytes(msgpack.packb(doc))
    with pytest.raises(ValueError, match=f"{LIBRARY_STEM}.dat: .*{message}"):
        dat.load_library_kernels(tmp_path, LIBRARY_STEM)


def test_load_kernel_index_modes(tmp_path):
    write_logic(tmp_path / (LIBRARY_STEM + ".dat"), [solution(1, 0), solution(2, 1)])
    write_logic(tmp_path / (OTHER_STEM + ".dat"), [solution(2, 0), solution(9, 1)])
    (tmp_path / (BBS_NN + ".dat")).write_bytes(b"\xc1broken")

    by_stem = dat.load_kernel_index(tmp_path, library_stem=LIBRARY_STEM)
    assert sorted(by_stem.by_index) == [1, 2]
    assert by_stem.files == [LIBRARY_STEM + ".dat"]

    everything = dat.load_kernel_index(tmp_path)
    assert sorted(everything.by_index) == [1, 2, 9]
    assert everything.duplicate_indices == 1
    assert everything.unreadable == [BBS_NN + ".dat"]

    mx_only = dat.load_kernel_index(tmp_path, scale_mode=3)
    assert sorted(mx_only.by_index) == [1, 2]
    assert mx_only.skipped_scale_mode == 2

    (tmp_path / (OTHER_STEM + ".dat")).write_bytes(b"\xc1broken")
    with pytest.raises(ValueError):
        dat.load_kernel_index(tmp_path, library_stem=OTHER_STEM)


def test_sig_from_row():
    row = {
        "mt_m": "256",
        "mt_n": "128",
        "mt_k": "64",
        "mi_m": "16",
        "mi_n": "16",
        "mi_k": "128",
        "cache_hints_a": "4",
        "cache_hints_b": "",
    }
    assert dat.sig_from_row(row) == (256, 128, 64, 16, 16, 128, 4, 0)


# ── kernel attributes ────────────────────────────────────────────────────────

SCALAR_ATTRIBUTES = [
    ("wave_num", "waveNum"),
    ("gwvw_c", "gwvwC"),
    ("stagger_u", "staggerU"),
    ("stagger_u_mapping", "staggerUMapping"),
    ("global_split_u_pgr", "globalSplitUPGR"),
    ("global_split_u", "globalSplitU"),
    ("stagger_stride_shift", "staggerStrideShift"),
    ("workgroup_mapping", "workGroupMapping"),
    ("workgroup_mapping_xcc", "workGroupMappingXCC"),
    ("workgroup_mapping_xcc_group", "workGroupMappingXCCGroup"),
    ("global_split_u_coalesced", "globalSplitUCoalesced"),
    ("global_split_u_wgm_round_robin", "globalSplitUWorkGroupMappingRoundRobin"),
    ("pack_batch_dims", "packBatchDims"),
    ("pack_summation_dims", "packSummationDims"),
    ("magic_div_alg", "magicDivAlg"),
    ("prefetch_across_persistent", "prefetchAcrossPersistent"),
    ("persistent_kernel", "persistentKernel"),
    ("persistent_kernel_along_batch", "persistentKernelAlongBatch"),
    ("source_kernel", "sourceKernel"),
    ("global_accumulation", "globalAccumulation"),
    ("adaptive_gemm_gsua", "adaptiveGemmGSUA"),
    ("activation_fused", "activationFused"),
    ("prefetch_global_read", "PrefetchGlobalRead"),
    ("math_clocks_unrolled_loop", "MathClocksUnrolledLoop"),
    ("non_temporal_a", "nonTemporalA"),
    ("non_temporal_b", "nonTemporalB"),
    ("temporal_hint_a", "temporalHintA"),
    ("temporal_hint_b", "temporalHintB"),
    ("temporal_hint_d", "temporalHintD"),
    ("has_temporal_hint", "hasTemporalHint"),
    ("adaptive_gemm_ntab", "adaptiveGemmNTAB"),
    ("custom_main_loop_scheduling", "customMainLoopScheduling"),
    ("use_subtile_impl", "useSubtileImpl"),
    ("source_swap", "SourceSwap"),
    ("non_temporal_d", "NonTemporalD"),
    ("wave_separate_global_read_a", "WaveSeparateGlobalReadA"),
    ("wave_separate_global_read_b", "WaveSeparateGlobalReadB"),
    ("unroll_loop_swap_global_read_order", "UnrollLoopSwapGlobalReadOrder"),
    ("direct_to_vgpr_a", "DirectToVgprA"),
    ("direct_to_vgpr_b", "DirectToVgprB"),
    ("num_loads_coalesced_a", "NumLoadsCoalescedA"),
    ("num_loads_coalesced_b", "NumLoadsCoalescedB"),
    ("vector_width_a", "VectorWidthA"),
    ("vector_width_b", "VectorWidthB"),
    ("local_split_u", "LocalSplitU"),
    ("direct_to_lds_a", "DirectToLdsA"),
    ("direct_to_lds_b", "DirectToLdsB"),
    ("expert_scheduling_mode", "ExpertSchedulingMode"),
]
VECTOR_ATTRIBUTES = [
    (("work_group_x", "work_group_y", "work_group_z"), "workGroup"),
    (("thread_tile_x", "thread_tile_y", "thread_tile_z"), "threadTile"),
    (("wave_group_0", "wave_group_1"), "WaveGroup"),
    (("cluster_dim_x", "cluster_dim_y", "cluster_dim_z"), "clusterDim"),
]
POLICY_ATTRIBUTES = ("stream_k_atomic", "tile_processing_strategy", "work_assignment")
BOOL_KEYS = {
    "globalSplitUCoalesced",
    "globalSplitUWorkGroupMappingRoundRobin",
    "persistentKernelAlongBatch",
    "sourceKernel",
    "activationFused",
    "hasTemporalHint",
    "useSubtileImpl",
    "SourceSwap",
    "DirectToVgprA",
    "DirectToVgprB",
    "DirectToLdsA",
    "DirectToLdsB",
}
OPTIONAL_DEFAULTS = {
    "pack_batch_dims": 0,
    "pack_summation_dims": 0,
    "magic_div_alg": 1,
    "stream_k_atomic": 0,
    "tile_processing_strategy": 0,
    "work_assignment": 0,
    "prefetch_across_persistent": 0,
    "persistent_kernel": 0,
    "persistent_kernel_along_batch": 0,
    "adaptive_gemm_gsua": 0,
    "activation_fused": 1,
    "temporal_hint_a": 0,
    "temporal_hint_b": 0,
    "temporal_hint_d": 0,
    "has_temporal_hint": 0,
    "adaptive_gemm_ntab": 0,
    "use_subtile_impl": 0,
    "source_swap": 0,
    "expert_scheduling_mode": 0,
    "cluster_dim_x": 1,
    "cluster_dim_y": 1,
    "cluster_dim_z": 1,
}


def test_attribute_names_are_the_engine_interface_set():
    names = [n for n, _k in SCALAR_ATTRIBUTES] + list(POLICY_ATTRIBUTES)
    names += [n for ns, _k in VECTOR_ATTRIBUTES for n in ns]
    assert len(names) == len(set(names)) == 62
    assert set(dat.ATTRIBUTE_NAMES) == set(names)
    assert len(dat.ATTRIBUTE_NAMES) == 62
    assert all(n and n == n.lower() for n in dat.ATTRIBUTE_NAMES)


RANKER_HPP = (
    Path(__file__).resolve().parents[4]
    / "projects/hipblaslt/tensilelite/include/Tensile/TilewrightRanker.hpp"
)


@pytest.mark.skipif(
    not RANKER_HPP.is_file(), reason="no TensileLite tilewright adapter"
)
def test_tensilelite_hands_the_engine_the_same_attribute_names():
    added = re.findall(r'\badd\("(\w+)",', RANKER_HPP.read_text())
    assert added == list(dat.ATTRIBUTE_NAMES)


def test_every_attribute_comes_from_its_size_mapping_key():
    sol = solution(1, 0)
    sm = sol["sizeMapping"]
    expected = {}
    for i, (name, key) in enumerate(SCALAR_ATTRIBUTES):
        value = bool(i % 2) if key in BOOL_KEYS else 100 + i
        sm[key] = value
        expected[name] = int(value)
    for j, (names, key) in enumerate(VECTOR_ATTRIBUTES):
        sm[key] = [1000 * (j + 1) + e for e in range(len(names))]
        expected.update(zip(names, sm[key]))
    sm.update(tileProcessingStrategy="StreamK", workAssignment="Hybrid")
    sm["streamKAtomic"] = 1
    expected.update(stream_k_atomic=1, tile_processing_strategy=2, work_assignment=2)
    # The launch-only attributes the sizeMapping implies: its partial-tile
    # element size, and the atomic fix-up's static obstacle.
    expected.update({dat.WORKSPACE_SIZE_PER_ELEM_C: 0, dat.USO_STATIC_OBSTACLE: 1})
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert attributes == expected
    assert all(type(v) is int for v in attributes.values())


def test_absent_optional_keys_take_the_cpp_defaults():
    attributes = dat.kernel_dat_info(solution(1, 0))["attributes"]
    assert {k: attributes[k] for k in OPTIONAL_DEFAULTS} == OPTIONAL_DEFAULTS
    assert attributes["work_group_x"] == 256 and attributes["wave_group_1"] == 2


def test_absent_required_keys_take_the_cpp_defaults_and_are_counted(tmp_path):
    sol = solution(3, 0)
    for key in ("waveNum", "threadTile", "WaveGroup", "gwvwC", "PrefetchGlobalRead"):
        del sol["sizeMapping"][key]
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert (attributes["wave_num"], attributes["thread_tile_z"]) == (0, 0)
    assert (attributes["wave_group_0"], attributes["wave_group_1"]) == (0, 0)
    assert (attributes["gwvw_c"], attributes["prefetch_global_read"]) == (1, 2)
    assert dat.missing_size_mapping_keys(sol["sizeMapping"]) == [
        "waveNum",
        "threadTile",
        "gwvwC",
        "PrefetchGlobalRead",
        "WaveGroup",
    ]
    assert dat.missing_size_mapping_keys(solution(4, 1)["sizeMapping"]) == []
    write_logic(tmp_path / (LIBRARY_STEM + ".dat"), [sol, solution(4, 1)])
    index = dat.load_kernel_index(tmp_path, library_stem=LIBRARY_STEM)
    assert index.missing_keys == {
        "PrefetchGlobalRead": 1,
        "WaveGroup": 1,
        "gwvwC": 1,
        "threadTile": 1,
        "waveNum": 1,
    }


def test_vector_keys_pad_short_lists_with_the_defaults():
    sol = solution(1, 0, workGroup=[64], clusterDim=[2, 4])
    a = dat.kernel_dat_info(sol)["attributes"]
    assert (a["work_group_x"], a["work_group_y"], a["work_group_z"]) == (64, 0, 0)
    assert (a["cluster_dim_x"], a["cluster_dim_y"], a["cluster_dim_z"]) == (2, 4, 1)


@pytest.mark.parametrize(
    "keys, expected",
    [
        ({}, (0, 0, 0)),
        ({"streamK": 0}, (0, 0, 0)),
        ({"streamK": 0, "streamKAtomic": 1}, (0, 0, 0)),
        ({"streamK": 3}, (0, 2, 0)),
        ({"streamK": 3, "streamKAtomic": 1}, (1, 2, 0)),
        ({"streamK": 4}, (0, 2, 1)),
        ({"streamK": 5}, (0, 2, 2)),
        ({"streamK": 3, "streamKForceDPOnly": 1}, (0, 1, 0)),
        ({"streamKForceDPOnly": 0}, (0, 0, 0)),
        (
            {"streamK": 4, "tileProcessingStrategy": "StreamK"},
            (0, 2, 1),
        ),
        ({"streamK": 0, "workAssignment": "Hybrid"}, (0, 0, 0)),
        ({"tileProcessingStrategy": "DataParallel"}, (0, 1, 0)),
        (
            {
                "tileProcessingStrategy": "StreamK",
                "workAssignment": "DynamicWorkQueue",
                "streamKAtomic": 1,
            },
            (1, 2, 1),
        ),
        ({"tileProcessingStrategy": "None", "workAssignment": "Hybrid"}, (0, 0, 0)),
    ],
)
def test_legacy_stream_k_keys_normalize_like_tensilelite(keys, expected):
    a = dat.kernel_dat_info(solution(1, 0, **keys))["attributes"]
    assert tuple(a[n] for n in POLICY_ATTRIBUTES) == expected


@pytest.mark.parametrize(
    "keys, message",
    [
        ({"streamK": 1}, "unsupported legacy streamK mode"),
        ({"streamK": 3, "tileProcessingStrategy": "None"}, "conflicting"),
        ({"streamK": 4, "workAssignment": "Hybrid"}, "conflicting"),
        ({"streamKForceDPOnly": 2}, "must be 0 or 1"),
        ({"streamKForceDPOnly": 1, "streamK": 4}, "requires non-atomic streamK 3"),
        (
            {"streamKForceDPOnly": 1, "streamK": 3, "streamKAtomic": 1},
            "requires non-atomic streamK 3",
        ),
        ({"tileProcessingStrategy": "Bogus"}, "is not one of"),
        ({"workAssignment": 1}, "is not one of"),
        ({"tileProcessingStrategy": "StreamK", "streamKAtomic": 2}, "must be 0 or 1"),
        ({"streamKAtomic": 1}, "requires tileProcessingStrategy StreamK"),
        (
            {"tileProcessingStrategy": "DataParallel", "workAssignment": "Hybrid"},
            "StaticGrid only",
        ),
        ({"workGroupMapping": "8"}, "is not an integer"),
        ({"waveNum": 1 << 63}, "does not fit in int64"),
        ({"sourceKernel": 2}, "is not a bool"),
        ({"workGroup": 256}, "is not a list"),
    ],
)
def test_size_mappings_tensilelite_rejects_raise(keys, message):
    with pytest.raises(ValueError, match=f"^solution 9: .*{message}"):
        dat.kernel_dat_info(solution(9, 0, **keys))


def test_unreadable_solutions_fail_a_library_and_skip_a_directory_file(tmp_path):
    write_logic(tmp_path / (LIBRARY_STEM + ".dat"), [solution(1, 0)])
    write_logic(tmp_path / (OTHER_STEM + ".dat"), [solution(2, 0, streamK=2)])
    with pytest.raises(ValueError, match=f"{OTHER_STEM}.dat: solution 2: "):
        dat.load_library_kernels(tmp_path, OTHER_STEM)
    with pytest.raises(ValueError, match="unsupported legacy streamK mode"):
        dat.load_kernel_index(tmp_path, library_stem=OTHER_STEM)
    index = dat.load_kernel_index(tmp_path)
    assert sorted(index.by_index) == [1] and index.files == [LIBRARY_STEM + ".dat"]
    assert index.invalid == [
        f"{OTHER_STEM}.dat: solution 2: unsupported legacy streamK mode 2"
    ]


def test_kernel_attribute_file_round_trip(tmp_path):
    kernels = {
        7: dat.kernel_dat_info(solution(7, 0, workGroupMapping=-3)),
        2: dat.kernel_dat_info(solution(2, 1, streamK=4)),
    }
    path = tmp_path / dat.KERNELS_FILE
    dat.write_kernel_attributes(path, kernels, LIBRARY_STEM)
    got = dat.read_kernel_attributes(path)
    assert got == {sid: info["attributes"] for sid, info in kernels.items()}
    assert got[7]["workgroup_mapping"] == -3 and got[2]["work_assignment"] == 1
    doc = json.loads(path.read_text())
    assert doc["library_stem"] == LIBRARY_STEM
    assert doc["attribute_names"] == list(dat.ATTRIBUTE_NAMES)
    assert list(doc["kernels"]) == ["2", "7"]
    for bad in (
        '{"attribute_names": ["a"], "kernels": {"1": [1, 2]}}',
        '{"attribute_names": ["a", "a"], "kernels": {"1": [1, 2]}}',
        '{"attribute_names": ["", "b"], "kernels": {"1": [1, 2]}}',
        '{"attribute_names": ["a"], "kernels": {"1": ["x"]}}',
        '{"kernels": {}}',
        "[]",
    ):
        path.write_text(bad)
        with pytest.raises(ValueError, match="not a kernel attribute file"):
            dat.read_kernel_attributes(path)


@pytest.mark.parametrize(
    "custom, hand_written",
    [
        (None, False),
        ({}, False),
        ({"name": ""}, False),
        ({"name": "Custom_Cijk_K", "generated": True}, False),
        ({"name": "Custom_Cijk_K", "generated": False}, True),
        ({"name": "Custom_Cijk_K"}, True),
    ],
)
def test_kernels_written_by_hand_carry_the_launch_attribute(custom, hand_written):
    """TensileLite takes a solution's kernel for hand-written when its
    customKernel names one and does not say it was generated (absent: not
    generated)."""
    sol = solution(7, 3, tileProcessingStrategy="StreamK")
    if custom is not None:
        sol["customKernel"] = custom
    assert dat.is_hand_written(sol) is hand_written
    attributes = dat.kernel_dat_info(sol)["attributes"]
    extra = {dat.HAND_WRITTEN} if hand_written else set()
    extra.add(dat.WORKSPACE_SIZE_PER_ELEM_C)
    assert set(attributes) == set(dat.ATTRIBUTE_NAMES) | extra
    assert attributes.get(dat.HAND_WRITTEN) == (1 if hand_written else None)


def test_launch_only_attributes_come_from_the_solution():
    """The per-tile extras and the stagger from internalArgsSupport, the
    partial-tile element size from the sizeMapping; absent where they say
    nothing."""
    sol = solution(7, 3, tileProcessingStrategy="StreamK", workspaceSizePerElemC=4)
    sol["internalArgsSupport"] = {"perTileExtraIters": True, "staggerU": True}
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert attributes[dat.PER_TILE_EXTRA_ITERS] == 1
    assert attributes[dat.WORKSPACE_SIZE_PER_ELEM_C] == 4
    assert attributes[dat.ROW_UNIFORM_STAGGER] == 1
    assert dat.USO_STATIC_OBSTACLE not in attributes
    # A persistent kernel without per-tile extras clamps its stagger under a
    # uniform summation order; a non-persistent one keeps it.
    sol["internalArgsSupport"] = {"perTileExtraIters": False, "staggerU": True}
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert dat.PER_TILE_EXTRA_ITERS not in attributes
    assert dat.ROW_UNIFORM_STAGGER not in attributes
    plain = solution(8, 4)
    plain["internalArgsSupport"] = {"staggerU": True}
    assert dat.kernel_dat_info(plain)["attributes"][dat.ROW_UNIFORM_STAGGER] == 1
    del plain["sizeMapping"]["workspaceSizePerElemC"]
    assert dat.WORKSPACE_SIZE_PER_ELEM_C not in dat.kernel_dat_info(plain)["attributes"]
    v3_only = set(hl.LAUNCH_ATTRIBUTES_V3[len(hl.LAUNCH_ATTRIBUTES) :])
    v4_only = set(hl.LAUNCH_ATTRIBUTES_V4[len(hl.LAUNCH_ATTRIBUTES_V3) :])
    assert set(dat.LAUNCH_ONLY_ATTRIBUTES) == (
        {dat.HAND_WRITTEN, dat.ROW_UNIFORM_STAGGER, dat.USO_DECLARED}
        | v3_only
        | (v4_only - set(hl.CLUSTER_ATTRIBUTES))
        | {dat.CLUSTER_UNSUPPORTED}
    )


def _spatial_cluster_solution(**problem_type):
    """A Stream-K solution of the spatial-cluster layout as the built library
    holds it: persistent loop args version 2 and kernel argument version 3."""
    sol = solution(
        7,
        3,
        tileProcessingStrategy="StreamK",
        workspaceSizePerElemC=4,
        clusterDim=[2, 1, 1],
    )
    sol["internalArgsSupport"] = {"version": 3, "persistentLoopArgsVersion": 2}
    sol["problemType"] = dict(problem_type)
    return sol


def test_spatial_cluster_attributes_come_from_the_built_solution():
    """A Stream-K kernel of the spatial-cluster layout carries the layout, its
    unit of K above one, and TensileLite's terms for a tree-only reduction and
    for refusing it; no other kernel carries any of them."""
    cluster = {
        dat.PERSISTENT_LOOP_ARGS_VERSION,
        dat.SK_K_GRANULARITY,
        dat.CLUSTER_TREE_ONLY,
        dat.CLUSTER_UNSUPPORTED,
    }

    def attrs(sol):
        return dat.kernel_dat_info(sol)["attributes"]

    plain = attrs(_spatial_cluster_solution())
    assert cluster & set(plain) == {dat.PERSISTENT_LOOP_ARGS_VERSION}
    assert plain[dat.PERSISTENT_LOOP_ARGS_VERSION] == dat.SPATIAL_CLUSTER_LAYOUT
    assert hl.spatial_cluster_kernel(plain) and hl.spatial_cluster_errors(plain) == []
    for key in ("sparse", "useGradient", "useInitialStridesCD"):
        assert attrs(_spatial_cluster_solution(**{key: 1}))[dat.CLUSTER_TREE_ONLY] == 1
    subtile = _spatial_cluster_solution()
    subtile["sizeMapping"]["useSubtileImpl"] = True
    assert attrs(subtile)[dat.CLUSTER_TREE_ONLY] == 1
    for problem_type in ({"outputAmaxD": True}, {"useGradient": True, "useBias": 1}):
        refused = attrs(_spatial_cluster_solution(**problem_type))
        assert refused[dat.CLUSTER_UNSUPPORTED] == 1
        assert hl.spatial_cluster_errors(refused)
    old = _spatial_cluster_solution()
    old["internalArgsSupport"]["version"] = 2
    assert attrs(old)[dat.CLUSTER_UNSUPPORTED] == 1
    del old["internalArgsSupport"]["version"]
    assert attrs(old)[dat.CLUSTER_UNSUPPORTED] == 1
    mx = _spatial_cluster_solution(mxScaleFormat=1)
    mx["sizeMapping"]["depthU"] = 64
    assert attrs(mx)[dat.SK_K_GRANULARITY] == 4
    for strategy, layout in (("StreamK", 0), ("DataParallel", 1), ("DataParallel", 2)):
        other = solution(8, 4, tileProcessingStrategy=strategy, clusterDim=[2, 1, 1])
        other["internalArgsSupport"] = {
            "version": 3,
            "persistentLoopArgsVersion": layout,
        }
        assert not cluster & set(attrs(other)), (strategy, layout)


@pytest.mark.parametrize(
    "custom, declared",
    [
        ({"name": "Custom_Cijk_K", "uniformSummationOrder": True}, True),
        ({"name": "Custom_Cijk_K", "uniformSummationOrder": False}, False),
        ({"name": "Custom_Cijk_K"}, False),
        ({"name": "Cijk_K", "generated": True, "uniformSummationOrder": True}, False),
    ],
)
def test_a_kernel_written_by_hand_may_declare_a_uniform_summation_order(
    custom, declared
):
    """customKernel.uniformSummationOrder, of a kernel written by hand only
    (absent: not declared)."""
    sol = solution(7, 3)
    sol["customKernel"] = custom
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert attributes.get(dat.USO_DECLARED) == (1 if declared else None)


MX_OK = {"mxBlockA": 32, "mxBlockB": 32, "mxScaleFormat": 1}


@pytest.mark.parametrize(
    "token, size_mapping, problem_type",
    [
        (
            "StreamKAtomic",
            {"streamKAtomic": 1, "tileProcessingStrategy": "StreamK"},
            {},
        ),
        ("UseInitialStridesCD", {}, {"useInitialStridesCD": True}),
        ("PackedC0Index", {"packBatchDims": 1}, {}),
        ("PackedC1Index", {"packBatchDims": 2}, {}),
        ("PackedC0Index", {"packBatchDims": 3}, {}),
        ("WaveSplitK", {"workGroup": [64, 1, 4], "LocalSplitU": 1}, {}),
        ("MXScaleFormat", {}, dict(MX_OK, mxScaleFormat=0)),
        ("MXScaleFormat", {}, dict(MX_OK, mxScaleFormat=3)),
        ("MXBlockSize", {}, dict(MX_OK, mxBlockB=16)),
        ("MXMatrixInstK", {"matrixInstruction": [16, 16, 64, 1], "depthU": 256}, MX_OK),
        (
            "MXScaleSwizzleGranule",
            {"matrixInstruction": [16, 16, 128, 1], "depthU": 384},
            MX_OK,
        ),
        (
            "MXScaleSwizzleGranule",
            {"matrixInstruction": [16, 16, 128, 1], "depthU": 96},
            MX_OK,
        ),
        ("UseInitialStridesCD", {"packBatchDims": 1}, {"useInitialStridesCD": True}),
        (None, {"workGroup": [64, 1, 4], "LocalSplitU": 4}, {}),
        (None, {"matrixInstruction": [16, 16, 128, 1], "depthU": 256}, MX_OK),
        # Stream-K cuts these in whole scale epochs of two and four iterations.
        (None, {"matrixInstruction": [16, 16, 128, 1], "depthU": 128}, MX_OK),
        (None, {"matrixInstruction": [16, 16, 128, 1], "depthU": 64}, MX_OK),
        # In-memory swizzled scales (format 2) meet no MX clause; the
        # host-preswizzled ones (format 1) meet each.
        (None, {}, dict(MX_OK, mxScaleFormat=2)),
        (
            "MXBlockSize",
            {"matrixInstruction": [16, 16, 64, 1], "depthU": 96},
            dict(MX_OK, mxBlockB=16),
        ),
        (
            None,
            {"matrixInstruction": [16, 16, 64, 1], "depthU": 96},
            dict(MX_OK, mxBlockB=16, mxScaleFormat=2),
        ),
        (None, {}, {"mxScaleFormat": 2}),
    ],
)
def test_the_uniform_summation_order_obstacle_is_tensilelites_first(
    token, size_mapping, problem_type
):
    """The first clause of TensileLite's streamKUniformSummationOrderObstacle
    the solution meets, by its position in USO_STATIC_OBSTACLES."""
    sol = solution(7, 3, **size_mapping)
    sol["problemType"] = problem_type
    position = 0 if token is None else hl.USO_STATIC_OBSTACLES.index(token) + 1
    assert dat.uso_static_obstacle(sol) == position
    attributes = dat.kernel_dat_info(sol)["attributes"]
    assert attributes.get(dat.USO_STATIC_OBSTACLE) == (position or None)


@pytest.mark.parametrize(
    "depth_u, scale_format, unit",
    [(128, 1, 2), (64, 1, 4), (256, 1, 1), (512, 1, 1), (96, 1, 1), (0, 1, 1)]
    + [(128, 0, 1), (128, 2, 1), (128, None, 1)],
)
def test_stream_k_hands_out_k_in_whole_scale_epochs(depth_u, scale_format, unit):
    """skKGranularity(): the iterations of one scale epoch of the
    host-preswizzled MX layout when depthU divides it, one otherwise."""
    sol = solution(7, 3, depthU=depth_u)
    sol["problemType"] = {} if scale_format is None else {"mxScaleFormat": scale_format}
    assert dat.k_granularity(sol) == unit


def test_kernel_attribute_files_carry_the_launch_only_attributes(tmp_path):
    a = solution(5, 0, tileProcessingStrategy="StreamK", workspaceSizePerElemC=4)
    a["internalArgsSupport"] = {"perTileExtraIters": True}
    b = solution(7, 1, packBatchDims=1)
    kernels = {5: dat.kernel_dat_info(a), 7: dat.kernel_dat_info(b)}
    path = tmp_path / dat.KERNELS_FILE
    dat.write_kernel_attributes(path, kernels, LIBRARY_STEM)
    doc = json.loads(path.read_text())
    assert doc[dat.LAUNCH_ATTRIBUTES_KEY] == {
        "5": {dat.PER_TILE_EXTRA_ITERS: 1, dat.WORKSPACE_SIZE_PER_ELEM_C: 4},
        "7": {dat.WORKSPACE_SIZE_PER_ELEM_C: 0, dat.USO_STATIC_OBSTACLE: 3},
    }
    assert dat.read_kernel_attributes(path) == {
        sid: info["attributes"] for sid, info in kernels.items()
    }
    for bad in ({"9": {}}, {"5": {"unknown": 1}}, {"5": {dat.HAND_WRITTEN: 1}}, []):
        path.write_text(json.dumps(dict(doc, **{dat.LAUNCH_ATTRIBUTES_KEY: bad})))
        with pytest.raises(ValueError, match="not a kernel attribute file"):
            dat.read_kernel_attributes(path)


def test_launch_only_attributes_change_no_kernel_id_or_digest():
    """Kernel ids and audit digests, which records written before these
    attributes keep, read none of the launch-only attributes."""
    sol = _spatial_cluster_solution(mxScaleFormat=1, sparse=1)
    sol["sizeMapping"]["depthU"] = 128
    sol["internalArgsSupport"].update(perTileExtraIters=True, staggerU=True, version=2)
    sol["customKernel"] = {
        "name": sol["name"],
        "generated": False,
        "uniformSummationOrder": True,
    }
    info = dat.kernel_dat_info(sol)
    assert set(dat.LAUNCH_ONLY_ATTRIBUTES) - {dat.USO_STATIC_OBSTACLE} <= set(
        info["attributes"]
    )
    bare = dict(
        info,
        attributes={
            k: v
            for k, v in info["attributes"].items()
            if k not in dat.LAUNCH_ONLY_ATTRIBUTES
        },
    )
    assert ki.kernel_id(info) == ki.kernel_id(bare)
    assert audit.kernel_digest(info) == audit.kernel_digest(bare)


def test_kernel_attribute_files_list_the_kernels_written_by_hand(tmp_path):
    hand = solution(5, 0, tileProcessingStrategy="StreamK")
    hand["customKernel"] = {"name": hand["name"], "generated": False}
    declared = solution(6, 2)
    declared["customKernel"] = {"name": declared["name"], "uniformSummationOrder": True}
    kernels = {
        5: dat.kernel_dat_info(hand),
        6: dat.kernel_dat_info(declared),
        7: dat.kernel_dat_info(solution(7, 1)),
    }
    path = tmp_path / dat.KERNELS_FILE
    dat.write_kernel_attributes(path, kernels, LIBRARY_STEM)
    doc = json.loads(path.read_text())
    assert doc["attribute_names"] == list(dat.ATTRIBUTE_NAMES)
    assert doc[dat.HAND_WRITTEN] == [5, 6]
    got = dat.read_kernel_attributes(path)
    assert got == {sid: info["attributes"] for sid, info in kernels.items()}
    assert got[5][dat.HAND_WRITTEN] == 1 and dat.HAND_WRITTEN not in got[7]
    assert got[6][dat.USO_DECLARED] == 1 and dat.USO_DECLARED not in got[5]
    dat.write_kernel_attributes(path, {7: kernels[7]}, LIBRARY_STEM)
    assert dat.HAND_WRITTEN not in json.loads(path.read_text())
    for bad in ([9], [True], [5.0], "5", {"5": 1}):
        path.write_text(json.dumps(dict(doc, **{dat.HAND_WRITTEN: bad})))
        with pytest.raises(ValueError, match="not a kernel attribute file"):
            dat.read_kernel_attributes(path)
