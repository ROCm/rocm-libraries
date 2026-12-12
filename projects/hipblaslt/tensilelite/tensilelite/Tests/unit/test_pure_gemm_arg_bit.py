# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pure-gemm host bit (gfx1250 codegen).

For a single call the host sets bit 29 of the first common kernarg dword (the gemm count;
ArgType is bits 30-31) when beta == 0, the bias / scaleAlphaVec pointers are null and the
activation is none. A CompactLoopStore kernel with the pure-gemm store pass copies the bit
into ArgType at entry; when it is set, endSummation skips the epilogue kernarg loads and the
final store pass branches to the pure pass before the epilogue flag reads them. Any other
kernel is unchanged, even when the solution claims the capability.
"""

import difflib
import pathlib
import re
import sys

import pytest
import yaml

from codegen_harness import canonicalize_asm
from config_harness import emit_kernels_from_config


pytestmark = pytest.mark.unit

BIT_CMP = "s_bitcmp1_b32 s[sgprArgType], 29"
PRO_AND = "s_and_b32 s[sgprArgType], 0x20000000"


def _config(fused=True, cls=True, extra=()):
    # bf16 TN, TDM + SIA4 + PGR2 + PLR1, DepthU 128, cluster 2x2.
    fork = [
        {"MatrixInstruction": [[16, 16, 32, 1, 1, 2, 2, 2, 2]]},
        {"WorkGroup": [[32, 4, 1]]},
        {"DepthU": [128]},
        {"LdsBlockSizePerPadA": [256]},
        {"LdsBlockSizePerPadB": [256]},
        {"PrefetchLocalRead": [1]},
        {"PrefetchGlobalRead": [2]},
        {"ScheduleIterAlg": [4]},
        {"TDMInst": [3]},
        {"TransposeLDS": [1]},
        {"LdsPadA": [8]},
        {"LdsPadB": [8]},
        {"GlobalReadVectorWidthA": [1]},
        {"GlobalReadVectorWidthB": [1]},
        {"VectorWidthA": [1]},
        {"VectorWidthB": [1]},
        {"LocalReadVectorWidth": [8]},
        {"StoreVectorWidth": [-1]},
        {"MIArchVgpr": [True]},
        {"InitCIterWmma": [1]},
        {"WavefrontSize": [32]},
        {"ExpandPointerSwap": [False]},
        {"ClusterDim": [[2, 2]]},
        {"ActivationFuncCall": [True]},
        {"CompactLoopStore": [cls]},
    ]
    fork = [p for p in fork if next(iter(p)) not in dict(extra)] + [{k: [v]} for k, v in extra]
    problem = {
        "OperationType": "GEMM", "DataType": "b", "DestDataType": "b", "ComputeDataType": "s",
        "HighPrecisionAccumulate": True, "TransposeA": True, "TransposeB": False, "UseBeta": True,
        "Batched": True, "SupportUserArgs": True,
    }
    final = [{"ProblemSizes": [{"Exact": [720, 432, 1, 1248]}]}]
    if fused:
        problem.update(UseBias=1, BiasDataTypeList=["s", "b"], UseScaleAlphaVec=1, Activation=True,
                       ActivationType="hipblaslt_all")
        final += [{"BiasTypeArgs": ["s"]}, {"ActivationArgs": [[{"Enum": "none"}]]}]
    return {
        "GlobalParameters": {"Architecture": "gfx1250", "PrintLevel": 0},
        "BenchmarkProblems": [[problem, {
            "InitialSolutionParameters": None,
            "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
            "ForkParameters": fork,
            "BenchmarkFinalParameters": final,
        }]],
    }


def _stableLabels(src):
    # StinkyTofu suffixes labels with a random 16-char [0-9a-zA-Z] hash, which
    # canonicalize_asm only renames when it happens to be all [A-Z0-9]. Run this
    # first, on the raw source, so every hash takes the same path in both emits.
    ids = {}
    return re.sub(r"_[A-Za-z0-9]{16}(?![A-Za-z0-9])", lambda m: ids.setdefault(m.group(0), f"_L{len(ids)}"), src)


def _emit(tmp_path, config, name):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    results = emit_kernels_from_config(path, limit=1, arch="gfx1250", canonical=False)
    assert len(results) == 1
    _, assembly, error = results[0]
    assert error == 0
    return canonicalize_asm(_stableLabels(assembly))


def _solution_module():
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    return sys.modules["tensilelite.SolutionStructs.Solution"]


def _capability(monkeypatch, value):
    monkeypatch.setattr(_solution_module(), "_supportPureGemmArgBit", lambda state: value)


def _code(asm):
    """Instruction / label lines without comments and metadata."""
    out = []
    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith((".", "/*", "*")):
            continue
        out.append(line)
    return out


_CLUSTER_BARRIER_HASH = re.compile(r"(label_skipCBPreSignal_(?:LCL_)?)([A-Za-z0-9]{16})(?![A-Za-z0-9])")


def _force_cluster_barrier_hashes(monkeypatch, prefixes):
    """Replace the Nth emit's random cluster-barrier hashes with ``prefixes[N]`` (14 chars) plus a
    two-digit index. Returns how many hashes each emit had, so a caller can check the rewrite ran."""
    import tensilelite.create_library.run as run

    real = run.processKernelSource
    counts = []

    def forced(*args, **kwargs):
        res = real(*args, **kwargs)
        prefix = prefixes[len(counts)]
        ids = {}
        src = _CLUSTER_BARRIER_HASH.sub(
            lambda m: m.group(1) + ids.setdefault(m.group(2), f"{prefix}{len(ids):02d}"), res.src)
        counts.append(len(ids))
        return res._replace(src=src)

    monkeypatch.setattr(run, "processKernelSource", forced)
    return counts


def test_capability_derivation():
    sol = _solution_module()
    from tensilelite.Activation import ActivationType

    def state(**over):
        pt = {"Gradient": False, "UseE": False, "UseScaleAB": "", "UseScaleCD": False, "OutputAmaxD": False,
              "Sparse": 0, "UseGateResidual": False, "OutputPeerD": False, "UseBias": 1, "UseScaleAlphaVec": 1,
              "ActivationType": ActivationType("hipblaslt_all")}
        pt.update(over.pop("problem", {}))
        s = {"KernelLanguage": "Assembly", "CompactLoopStore": True, "GlobalSplitU": 1,
             "InternalSupportParams": {"UseUniversalArgs": True}, "StoreRemapVectorWidth": 0, "AdaptiveGemmGSUA": 0,
             "ActivationFused": True, "TileProcessingStrategy": "None", "WorkAssignment": "StaticGrid",
             "ProblemType": pt}
        s.update(over)
        return s

    assert sol._supportPureGemmArgBit(state())
    assert sol._supportPureGemmArgBit(state(GlobalSplitU=-1))
    assert not sol._supportPureGemmArgBit(state(CompactLoopStore=False))
    assert not sol._supportPureGemmArgBit(state(GlobalSplitU=0))
    assert not sol._supportPureGemmArgBit(state(problem={"UseBias": 0, "UseScaleAlphaVec": 0,
                                                         "ActivationType": ActivationType("none")}))
    assert not sol._supportPureGemmArgBit(state(problem={"ActivationType": ActivationType("relu")}))
    assert not sol._supportPureGemmArgBit(state(problem={"OutputPeerD": True}))
    assert not sol._supportPureGemmArgBit(state(problem={"UseE": True}))
    assert not sol._supportPureGemmArgBit(state(InternalSupportParams={"UseUniversalArgs": False}))
    assert not sol._supportPureGemmArgBit(state(_GlobalAccumulation="MultipleBufferSingleKernel"))


@pytest.mark.parametrize("gsu", [1, -1])
def test_cls1_pure_pass_kernel_takes_the_bit(tmp_path, gsu):
    asm = _emit(tmp_path, _config(extra=[("GlobalSplitU", gsu), ("GlobalSplitUAlgorithm", "MultipleBuffer")]),
                "pgab.yaml")
    assert "GW_Pure" in asm
    # Prologue: the bit is kept in ArgType (no s_load, no wait).
    assert asm.count(PRO_AND) == 1
    # endSummation: skip the store-kernarg loads before the first of them.
    skip = asm.index(BIT_CMP)
    target = re.match(r"\s*s_cbranch_scc1 (label_(?:SkipStoreSgprLoad|GSU)\w*)", asm[asm.index("\n", skip) + 1:]).group(1)
    join = asm.index(target + ":")
    loads = asm[skip:join]
    assert "s_load_b256" in loads and "LoadExternalEpilogueStruct" in loads
    # Final store pass: branch on the bit before the epilogue flag reads the kernargs.
    gw = asm.index("label_GW_NoPureBit:")
    assert asm.rfind(BIT_CMP, 0, gw) > join
    assert gw < asm.index("pure-gemm flag == 1 ?")
    # One endSummation + store pass per loop exit (optimized / ordinary NLL).
    assert asm.count(BIT_CMP) == 2 * len(re.findall(r"^label_GW_NoPureBit(_\d+)?:", asm, re.M)) == 4


# The hashes are random. About 1 in 6,000 is all [A-Z0-9], so also force that shape into
# one emit at a time (emit 0 is the bit kernel, emit 1 the base).
@pytest.mark.parametrize("prefixes", [None, ("mixedCaseHash0", "UPPERCASEHASH0"),
                                      ("UPPERCASEHASH0", "mixedCaseHash0")],
                         ids=["random", "all_caps_in_base", "all_caps_in_bit"])
def test_bit_only_adds_code(tmp_path, monkeypatch, prefixes):
    counts = _force_cluster_barrier_hashes(monkeypatch, prefixes) if prefixes else None
    config = _config()
    bit = _code(_emit(tmp_path, config, "pgab_on.yaml"))
    _capability(monkeypatch, False)
    base = _code(_emit(tmp_path, config, "pgab_off.yaml"))
    removed, added = [], []
    for line in difflib.ndiff(base, bit):
        if line.startswith("- "):
            removed.append(line[2:])
        elif line.startswith("+ "):
            added.append(line[2:])
    # Only the ArgType copy goes.
    assert len(removed) == 1 and removed[0].startswith("s_mov_b32 s[sgprArgType]"), removed
    assert sum(BIT_CMP in l for l in added) == 4 and sum(PRO_AND in l for l in added) == 1
    assert len(added) <= 40, added
    if prefixes:
        assert len(counts) == 2 and all(counts), counts


@pytest.mark.parametrize("case", ["cls0_fused", "cls1_pure_problem", "cls1_srvw", "cls1_data_parallel"])
def test_other_kernels_identical(tmp_path, monkeypatch, case):
    # Even with the capability forced on, a kernel without the pure pass emits no bit code.
    config = {
        "cls0_fused": lambda: _config(cls=False),
        "cls1_pure_problem": lambda: _config(fused=False),
        "cls1_srvw": lambda: _config(extra=[("StoreRemapVectorWidth", 4)]),
        "cls1_data_parallel": lambda: _config(extra=[("TileProcessingStrategy", "DataParallel")]),
    }[case]()
    _capability(monkeypatch, True)
    forced = _emit(tmp_path, config, "pgab_forced.yaml")
    _capability(monkeypatch, False)
    off = _emit(tmp_path, config, "pgab_off.yaml")
    assert BIT_CMP not in forced and PRO_AND not in forced
    assert _code(forced) == _code(off)


# ---- PureGemmCall client sweep: the tox yaml runs the same fused kernels as a pure call (bit 1),
# an epilogue call (bit 0) and a pure call with beta 1 (bit 0). ----

def _pure_call_benchmark(final_args):
    from tensilelite.BenchmarkStructs import BenchmarkProcess

    return BenchmarkProcess(
        {"OperationType": "GEMM", "DataType": "s", "UseBias": 1, "BiasDataTypeList": ["s"], "UseScaleAlphaVec": 1},
        {"BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [64, 64, 64]}]}, {"BiasTypeArgs": ["s"]}] + final_args},
        False, gfxName="gfx1250")


@pytest.mark.parametrize("modes", [None, ["Pure"], ["Epilogue", "Pure", "PureBetaOne"]])
def test_pure_call_modes_are_runtime_arguments(modes):
    process = _pure_call_benchmark([] if modes is None else [{"PureGemmCall": modes}])
    assert [step.pureGemmCallModes for step in process] == [modes]


@pytest.mark.parametrize("modes", [[], ["Pure", "Pure"], ["Fused"], "Pure"])
def test_invalid_pure_call_modes_are_rejected(modes, capsys):
    with pytest.raises(SystemExit):
        _pure_call_benchmark([{"PureGemmCall": modes}])
    assert "PureGemmCall must be a non-empty list of distinct modes" in capsys.readouterr().out


def test_pure_call_config_overrides(tmp_path):
    from tensilelite.ClientWriter import _pureGemmCallConfig

    ini = tmp_path / "ClientParameters.ini"
    original = ("problem-size=64,64,1,64\nuse-bias=1\nuse-scaleAlphaVec=1\nactivation-type=Hipblaslt_all\n"
                "activation-enum-args=Relu\ninit-beta=One\n" f"results-file={tmp_path / 'results.csv'}\n")
    ini.write_text(original)
    expect = {"Epilogue": ("1", "1", "Relu", "One"), "Pure": ("0", "0", "None", "Zero"), "PureBetaOne": ("0", "0", "None", "One")}
    for index, (mode, (bias, sav, act, beta)) in enumerate(expect.items()):
        values = dict(l.split("=", 1) for l in open(_pureGemmCallConfig(str(ini), mode, index == 0)).read().splitlines())
        assert (values["use-bias"], values["use-scaleAlphaVec"], values["activation-enum-args"], values["init-beta"]) == (bias, sav, act, beta)
        assert values["activation-type"] == "Hipblaslt_all" and values["problem-size"] == "64,64,1,64"
        results = "results.csv" if index == 0 else f"results_PureGemmCall{mode}.csv"
        assert values["results-file"] == str(tmp_path / results)
    assert ini.read_text() == original


def test_tox_yaml_runs_all_pure_call_modes():
    from tensilelite.BenchmarkStructs import BenchmarkProcess

    path = pathlib.Path(__file__).resolve().parents[1] / "common/gemm/gfx12/pure_gemm_arg_bit_gfx1250.yaml"
    config = yaml.safe_load(path.read_text())
    (problem, benchmark), = config["BenchmarkProblems"]
    step, = BenchmarkProcess(problem, benchmark, False, gfxName="gfx1250")
    assert step.pureGemmCallModes == ["Epilogue", "Pure", "PureBetaOne"]
    assert problem["UseBias"] and problem["UseScaleAlphaVec"] and problem["Activation"]


def test_host_and_kernel_use_the_same_bit():
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    header = pathlib.Path(__file__).resolve().parents[3] / "include/Tensile/ContractionSolution.hpp"
    if not header.is_file():
        pytest.skip("C++ headers are not part of this installation")
    m = re.search(r"PureGemmArgBit\s*=\s*1u\s*<<\s*(\d+)\s*;", header.read_text())
    assert m and int(m.group(1)) == KernelWriterAssembly.PureGemmArgBit
