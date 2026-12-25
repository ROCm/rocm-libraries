################################################################################
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
################################################################################
"""Phase G0 smoke test — proves the CPU-only codegen-emit harness works and is
deterministic, and records compact kernel-identity results.

The emit itself is what drives coverage of ``KernelWriterAssembly`` /
``KernelWriter``; this single gfx942 kernel already exercises thousands of lines
of the emitter. Identity snapshots record kernel selection and status. Tests
that protect a particular generated behavior assert a focused source pattern
instead of hashing all compiler-dependent instructions.
"""

import os
import shutil

import pytest

from codegen_harness import (
    canonicalize_asm,
    emit_kernels_from_logic,
    normalize_cluster_barrier_labels,
)
from config_harness import (
    _select_benchmark_problem,
    assert_config_emits,
    benchmark_problem_fingerprint,
    benchmark_problem_fingerprints,
    emit_kernels_from_config,
    golden_digest,
    sgpr_hazards,
)
from tensilelite.Common.Architectures import gfxToIsa
from rocisa_test_state import preserve_rocisa_kernel_state

pytestmark = pytest.mark.unit

# A small, self-contained logic file already shipped as a fixture for the
# LibraryIO suite (gfx942, HSS/BH GEMM). 1 solution -> 1 assembly kernel.
_LOGIC = os.path.join(
    os.path.dirname(__file__),
    "..",
    "LibraryIO",
    "data",
    "logic_gfx942_HSS_BH.yaml",
)

_CONFIG = os.path.join(
    os.path.dirname(__file__),
    "data",
    "test_data",
    "_designed",
    "gfx950",
    "subtile3_gr_variants.yaml",
)


def _pin_rocisa(arch, wavefront):
    from rocisa import rocIsa

    isa = gfxToIsa(arch)
    assert isa is not None, f"unrecognized test architecture: {arch}"
    ri = rocIsa.getInstance()
    ri.init(isa, shutil.which("amdclang++") or "/usr/bin/amdclang++")
    ri.setKernel(isa, wavefront)
    return ri


def test_emit_produces_assembly():
    """The harness emits non-trivial assembly for the fixture kernel."""
    results = emit_kernels_from_logic(_LOGIC)
    assert len(results) == 1
    base, src, err = results[0]
    assert err == 0
    assert src and len(src.splitlines()) > 1000
    # Sanity: it is real AMDGCN assembly for the expected target.
    assert ".amdgcn_target" in src
    assert "gfx942" in src
    assert base.startswith("Cijk_")


def test_emit_is_deterministic():
    """Two independent emits are byte-identical after canonicalization."""
    a = emit_kernels_from_logic(_LOGIC)
    b = emit_kernels_from_logic(_LOGIC)
    assert [t[0] for t in a] == [t[0] for t in b]
    assert [t[1] for t in a] == [t[1] for t in b]


def test_config_emit_is_deterministic():
    """Config-driven emits are stable without a throwaway warm-up."""
    a = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx950")
    b = emit_kernels_from_config(_CONFIG, limit=1, arch="gfx950")
    assert a == b


@pytest.mark.parametrize(
    "emit,kwargs",
    [
        (emit_kernels_from_logic, {"logic_path": _LOGIC}),
        (emit_kernels_from_config, {"config_path": _CONFIG, "limit": 1, "arch": "gfx950"}),
    ],
    ids=["logic", "config"],
)
def test_emit_restores_callers_rocisa_kernel(emit, kwargs):
    """Logic/config harnesses must not leak their target ISA to callers."""
    with preserve_rocisa_kernel_state():
        ri = _pin_rocisa("gfx1250", 32)
        before = ri.getKernel()

        results = emit(**kwargs)

        after = ri.getKernel()
        assert results
        assert tuple(after.isa) == tuple(before.isa)
        assert after.wavefrontSize == before.wavefrontSize


def test_canonicalize_neutralizes_random_labels():
    """The canonicalizer maps random label suffixes to stable ids and is
    idempotent."""
    raw = (
        "s_cbranch_scc0 label_NoBranch_T8JHFHKM7BO5OHXW\n"
        "label_NoBranch_T8JHFHKM7BO5OHXW:\n"
        "s_branch label_Done_S4FDBQ587JJL6NOU\n"
        "label_Done_S4FDBQ587JJL6NOU:\n"
    )
    canon = canonicalize_asm(raw)
    assert "T8JHFHKM7BO5OHXW" not in canon
    assert canon.count("_LBL0") == 2  # def + reference preserved as a pair
    assert canon.count("_LBL1") == 2
    assert canonicalize_asm(canon) == canon  # idempotent


def test_normalize_cluster_barrier_labels():
    labels = [
        ("label_ClusterAIDSplitN", "label_ClusterAIDSplitN"),
        ("label_TDMGlobalOffsetA", "label_TDMGlobalOffsetA"),
        ("label_TDMGlobalOffsetA_1", "label_TDMGlobalOffsetA_1"),
        ("label_skipCBPreSignal_aB3dE6gH9jK2mN5p", "label_skipCBPreSignal_L0"),
        ("label_InitCIterWmma_label_skipCBPreSignal_aB3dE6gH9jK2mN5p_0",
         "label_InitCIterWmma_label_skipCBPreSignal_L0_0"),
        ("label_skipCBPreSignal_LCL_0123456789ABCDEF", "label_skipCBPreSignal_LCL_L1"),
        ("label_Inner_CBWaveNz_zY8xW7vU6tS5rQ4p", "label_Inner_CBWaveNz_L2"),
        ("label_Other_CBWaveNz_zY8xW7vU6tS5rQ4p", "label_Other_CBWaveNz_L2"),
        ("label_skipCBPreSignal_init0", "label_skipCBPreSignal_init0"),
        ("label_skipCBPreSignal_0123456789ABCDE", "label_skipCBPreSignal_0123456789ABCDE"),
        ("label_skipCBPreSignal_0123456789ABCDEFG", "label_skipCBPreSignal_0123456789ABCDEFG"),
        ("label_skipCBPreSignal_0123456789ABCDEg_named", "label_skipCBPreSignal_0123456789ABCDEg_named"),
    ]
    raw = "".join(f"s_branch {label}\n{label}:\n" for label, _ in labels)
    expected = "".join(f"s_branch {label}\n{label}:\n" for _, label in labels)
    assert normalize_cluster_barrier_labels(raw) == expected


def test_config_source_patterns_observe_named_instruction(monkeypatch):
    results = [
        (
            "Cijk_kernel",
            '.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\n'
            "v_cvt_f32_i32 v0, v0\n" + "s_nop 0\n" * 50,
            0,
        )
    ]
    monkeypatch.setattr("config_harness.emit_kernels_from_config", lambda *args, **kwargs: results)

    assert_config_emits(
        "unused.yaml",
        "gfx942",
        validate_source=True,
        required_source_patterns=(("integer-to-float conversion", r"^v_cvt_f32_i32\b"),),
    )


def test_config_source_patterns_reject_missing_instruction(monkeypatch):
    results = [
        (
            "Cijk_kernel",
            '.amdgcn_target "amdgcn-amd-amdhsa--gfx942"\n'
            "v_mov_b32 v0, v0\n" + "s_nop 0\n" * 50,
            0,
        )
    ]
    monkeypatch.setattr("config_harness.emit_kernels_from_config", lambda *args, **kwargs: results)

    with pytest.raises(AssertionError, match="integer-to-float conversion"):
        assert_config_emits(
            "unused.yaml",
            "gfx942",
            validate_source=True,
            required_source_patterns=(("integer-to-float conversion", r"^v_cvt_f32_i32\b"),),
        )


def test_config_emit_smoke_accepts_expected_statuses(monkeypatch):
    results = [("kernel-ok", "", 0), ("kernel-error", "", -2)]
    monkeypatch.setattr("config_harness.emit_kernels_from_config", lambda *args, **kwargs: results)

    assert_config_emits("unused.yaml", "gfx942", expected_statuses={0: 1, -2: 1})


def test_config_emit_smoke_rejects_unexpected_error(monkeypatch):
    results = [("kernel-ok", "", 0), ("kernel-error", "", -2)]
    monkeypatch.setattr("config_harness.emit_kernels_from_config", lambda *args, **kwargs: results)

    with pytest.raises(AssertionError, match="emitter statuses"):
        assert_config_emits("unused.yaml", "gfx942", expected_statuses={0: 2})


def test_config_emit_smoke_rejects_wrong_kernel_count(monkeypatch):
    results = [("kernel-a", "", 0), ("kernel-b", "", 0)]
    monkeypatch.setattr("config_harness.emit_kernels_from_config", lambda *args, **kwargs: results)

    with pytest.raises(AssertionError, match="emitter statuses"):
        assert_config_emits("unused.yaml", "gfx942", expected_statuses={0: 1})


def test_config_emit_forwards_expected_fork_count(monkeypatch):
    def emit(*_args, **kwargs):
        assert kwargs["expected_fork_count"] == 12
        return [("kernel", "", 0)]

    monkeypatch.setattr("config_harness.emit_kernels_from_config", emit)
    assert_config_emits(
        "unused.yaml", "gfx942", expected_fork_count=12, expected_statuses={0: 1}
    )


def test_config_harness_selects_problem_entry():
    first = [{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": []}]
    second = [{"OperationType": "GEMM", "DataType": "H"}, {"ForkParameters": []}]

    assert _select_benchmark_problem([first, second], "config.yaml", 0, None) == first
    assert _select_benchmark_problem([first, second], "config.yaml", 1, None) == second


def test_problem_fingerprint_selection_survives_reordering():
    first = [{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": []}]
    selected = [{"OperationType": "GEMM", "DataType": "H"}, {"ForkParameters": []}]
    fingerprint = benchmark_problem_fingerprint(selected)

    assert _select_benchmark_problem([first, selected], "config.yaml", 0, fingerprint) == selected
    assert _select_benchmark_problem([selected, first], "config.yaml", 0, fingerprint) == selected


def test_problem_fingerprint_ignores_runtime_problem_sizes():
    first = [
        {"OperationType": "GEMM", "DataType": "S"},
        {
            "ForkParameters": [{"DepthU": [32]}],
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [64, 64, 1, 64]}]}],
        },
    ]
    second = [
        first[0],
        {
            "ForkParameters": [{"DepthU": [32]}],
            "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [128, 64, 1, 64]}]}],
        },
    ]

    assert benchmark_problem_fingerprint(first) == benchmark_problem_fingerprint(second)


def test_problem_fingerprint_observes_solution_generation_inputs():
    first = [{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": [{"DepthU": [32]}]}]
    second = [{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": [{"DepthU": [64]}]}]

    assert benchmark_problem_fingerprint(first) != benchmark_problem_fingerprint(second)


def test_benchmark_problem_fingerprints_lists_indexes(monkeypatch):
    entries = [
        [{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": []}],
        [{"OperationType": "GEMM", "DataType": "H"}, {"ForkParameters": []}],
    ]
    monkeypatch.setattr("config_harness._load_config", lambda _path: {"BenchmarkProblems": entries})

    assert benchmark_problem_fingerprints("config.yaml") == [
        (0, benchmark_problem_fingerprint(entries[0])),
        (1, benchmark_problem_fingerprint(entries[1])),
    ]


def test_problem_fingerprint_selection_rejects_missing_group():
    entries = [[{"OperationType": "GEMM", "DataType": "S"}, {"ForkParameters": []}]]
    available = benchmark_problem_fingerprint(entries[0])

    with pytest.raises(ValueError, match=rf"does not exist.*{available}"):
        _select_benchmark_problem(entries, "config.yaml", 0, "not-present")


@pytest.mark.parametrize(
    "src,expected",
    [
        ("v_readfirstlane_b32 s0, v0\nlabel_A:\nv_mov_b32 v1, s0\n", 1),
        ("v_readlane_b32 s4, v0, 0\ns_add_u32 s4, s4, 1\nlabel_skip:  /// tail\nv_mov_b32 v1, s4\n", 1),
        ("v_readfirstlane_b32 s0, v0\ns_cbranch_scc1 label_T\ns_nop 4\nlabel_T:\nv_mov_b32 v1, s0\n", 1),
        ("v_readfirstlane_b32 s0, v0\ns_branch label_T\nv_mov_b32 v1, s0\nlabel_T:\ns_nop 0\nv_mov_b32 v1, s0\n", 0),
    ],
    ids=["fall-through-label", "commented-label", "branch-target", "after-s_branch"],
)
def test_sgpr_hazards_follow_control_flow(src, expected):
    assert len(sgpr_hazards(src)) == expected


@pytest.mark.parametrize(
    "src,expected",
    [
        ("v_readfirstlane_b32 s8, v0\ns_nop 3\nbuffer_load_dword v1, v2, s[0:3], s8 offen\n", 1),
        ("v_readfirstlane_b32 s8, v0\ns_nop 4\nbuffer_load_dword v1, v2, s[0:3], s8 offen\n", 0),
        ("v_readfirstlane_b32 s0, v0\ns_nop 2\nv_readlane_b32 s1, v1, s0\n", 1),
        ("v_readfirstlane_b32 s0, v0\ns_nop 3\nv_readlane_b32 s1, v1, s0\n", 0),
    ],
    ids=["vmem-4-waits", "vmem-5-waits", "lane-select-3-waits", "lane-select-4-waits"],
)
def test_sgpr_hazards_wait_states(src, expected):
    assert len(sgpr_hazards(src)) == expected


def test_sgpr_hazards_resolve_chained_set():
    src = ".set sgprA, 4\n.set sgprB, sgprA+1\nv_readfirstlane_b32 s5, v0\nv_mov_b32 v1, s[sgprB]\n"
    assert len(sgpr_hazards(src)) == 1


@pytest.mark.parametrize(
    "src",
    [
        "v_readfirstlane_b32 s[sgprA], v0\n",
        "v_readfirstlane_b32 s5, v0\nv_mov_b32 v1, s[sgprA]\n",
        ".set sgprA, 5\n.set sgprA, UNDEF\nv_mov_b32 v1, s[sgprA]\n",
    ],
    ids=["unknown-writer", "unknown-reader", "undefined-reader"],
)
def test_sgpr_hazards_reject_unresolved_operand(src):
    with pytest.raises(ValueError, match="unresolved SGPR operand"):
        sgpr_hazards(src)


def test_emit_golden_digest(snapshot):
    """Pin the order-invariant golden (kernel identity + emit success).

    The full assembly text is not hashed; coverage comes from running the emit.
    """
    results = emit_kernels_from_logic(_LOGIC)
    assert golden_digest(results) == snapshot
