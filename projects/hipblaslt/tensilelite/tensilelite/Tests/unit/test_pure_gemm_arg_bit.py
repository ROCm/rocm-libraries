# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pure-gemm host bit (gfx1250 codegen).

The host sets bit 29 of the first common kernarg dword (the gemm count; ArgType is bits
30-31) when beta == 0, the bias / scaleAlphaVec pointers are null and the activation is none
(a grouped call with host arguments: every gemm). A CompactLoopStore kernel with the
pure-gemm store pass copies the bit into ArgType at entry; when it is set, endSummation skips
the epilogue kernarg loads (OutputPeerD still loads the peer D distance) and the store
branches to the pure pass before the epilogue flag reads them. The test is made per store:
a MultipleBufferSingleKernel kernel takes the bit only in its optimized NLL store. Grouped
kernels with the capability clear the bit from the gemm count. Any other kernel is
unchanged, even when the solution claims the capability.
"""

import difflib
import pathlib
import re
import sys

import pytest
import yaml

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


def _emit(tmp_path, config, name):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(config))
    results = emit_kernels_from_config(path, limit=1, arch="gfx1250")
    assert len(results) == 1
    _, assembly, error = results[0]
    assert error == 0
    return assembly


def _solution_module():
    import tensilelite.SolutionStructs.Solution  # noqa: F401
    return sys.modules["tensilelite.SolutionStructs.Solution"]


def _capability(monkeypatch, value):
    monkeypatch.setattr(_solution_module(), "_supportPureGemmArgBit", lambda state: value)


# getUniqueNamePrefix labels end in a random 16-character suffix.
_UNIQUE = re.compile(r"(?<=_)[A-Za-z0-9]{16}(?=_|:|$|\s)")


def _code(asm):
    """Instruction / label lines without comments, metadata and unique-label suffixes."""
    out = []
    for line in asm.splitlines():
        line = line.split("//")[0].strip()
        if not line or line.startswith((".", "/*", "*")):
            continue
        out.append(_UNIQUE.sub("U", line))
    return out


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
    # OutputPeerD: a set bit still loads the peer D distance.
    assert sol._supportPureGemmArgBit(state(problem={"OutputPeerD": True}))
    assert sol._supportPureGemmArgBit(state(problem={"GroupedGemm": True}))
    assert not sol._supportPureGemmArgBit(state(problem={"UseE": True}))
    assert not sol._supportPureGemmArgBit(state(InternalSupportParams={"UseUniversalArgs": False}))
    # MultipleBufferSingleKernel: the optimized NLL store (GSU == 1) has the pure pass.
    assert sol._supportPureGemmArgBit(state(GlobalSplitU=-1, _GlobalAccumulation="MultipleBufferSingleKernel"))
    assert not sol._supportPureGemmArgBit(state(GlobalSplitU=-1, AdaptiveGemmGSUA=1))
    # Persistent kernels run with GlobalSplitU 0.
    assert sol._supportPureGemmArgBit(state(GlobalSplitU=0, TileProcessingStrategy="StreamK"))
    assert sol._supportPureGemmArgBit(state(GlobalSplitU=0, TileProcessingStrategy="StreamK",
                                            WorkAssignment="DynamicWorkQueue"))
    assert sol._supportPureGemmArgBit(state(GlobalSplitU=0, TileProcessingStrategy="DataParallel"))
    assert not sol._supportPureGemmArgBit(state(GlobalSplitU=0, TileProcessingStrategy="StreamK",
                                                CompactLoopStore=False))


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


def test_bit_only_adds_code(tmp_path, monkeypatch):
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


@pytest.mark.parametrize("case", ["cls0_fused", "cls1_pure_problem", "cls1_srvw", "cls0_stream_k"])
def test_other_kernels_identical(tmp_path, monkeypatch, case):
    # Even with the capability forced on, a kernel without the pure pass emits no bit code.
    config = {
        "cls0_fused": lambda: _config(cls=False),
        "cls1_pure_problem": lambda: _config(fused=False),
        "cls1_srvw": lambda: _config(extra=[("StoreRemapVectorWidth", 4)]),
        "cls0_stream_k": lambda: _config(cls=False, extra=_persistent("StreamK")),
    }[case]()
    _capability(monkeypatch, True)
    forced = _emit(tmp_path, config, "pgab_forced.yaml")
    _capability(monkeypatch, False)
    off = _emit(tmp_path, config, "pgab_off.yaml")
    assert BIT_CMP not in forced and PRO_AND not in forced
    assert _code(forced) == _code(off)


# ---- Persistent kernels: the store kernargs are reloaded on every tile, so the bit saves the
# load and its wait per tile. ArgType keeps the bit across the persistent loop. ----

ZERO_LABEL = "label_PureBitZeroStoreSgpr"


def _persistent(strategy, assignment="StaticGrid"):
    return [("TileProcessingStrategy", strategy), ("WorkAssignment", assignment), ("ClusterDim", [1, 1])]


def _dp_pure_pass(monkeypatch, enabled):
    """Give DataParallel kernels the pure pass or take it away (develop has none; PR #16943 adds
    it with this gate), leaving every other kernel alone."""
    from tensilelite.ExecutionPolicy import isPersistentDataParallel
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    terms = KernelWriterAssembly.pureGemmEpilogueTerms

    def gated(self, kernel, gsuLimit, gsuBackup):
        if not isPersistentDataParallel(kernel):
            return terms(self, kernel, gsuLimit, gsuBackup)
        return terms(self, kernel, gsuLimit, 1) if enabled else None

    monkeypatch.setattr(KernelWriterAssembly, "pureGemmEpilogueTerms", gated)


def _diff(base, bit):
    """Removed / added lines, ignoring the instruction prefetches whose PC offsets move."""
    removed, added = [], []
    for line in difflib.ndiff(base, bit):
        if line[2:].startswith("s_prefetch_inst_pc_rel"):
            continue
        if line.startswith("- "):
            removed.append(line[2:])
        elif line.startswith("+ "):
            added.append(line[2:])
    return removed, added


def _skip_target(asm, at):
    """Label the s_cbranch_scc1 after the endSummation bit test at *at* jumps to."""
    return re.match(r"\s*s_cbranch_scc1 (label_\w+)", asm[asm.index("\n", at) + 1:]).group(1)


@pytest.mark.parametrize("assignment", ["StaticGrid", "DynamicWorkQueue"])
def test_stream_k_zeroes_the_store_kernargs(tmp_path, assignment):
    asm = _emit(tmp_path, _config(extra=_persistent("StreamK", assignment)), "pgab_sk.yaml")
    assert "GW_Pure" in asm and "label_SK_Store:" in asm
    assert asm.count(PRO_AND) == 1
    ends = [m.start() for m in re.finditer(re.escape(BIT_CMP), asm)]
    assert ends
    for at in ends:
        # endSummation: a set bit jumps over the loads to the zeroing block.
        assert _skip_target(asm, at) == ZERO_LABEL
    zero = asm.index(ZERO_LABEL + ":")
    block = asm[zero:asm.index("label_SkipStoreSgprLoad:", zero)].splitlines()[1:]
    assert block and all(re.match(r"s_mov_b(32|64) s\[sgpr\w+", l) and l.split("//")[0].rstrip().endswith(", 0")
                         for l in block), block
    for name in ("AddressBias", "AddressScaleAlphaVec", "ActivationType"):
        assert any("sgpr%s+0" % name in l for l in block), name
    # No branch before the prelude: the flag computed from the zeroed kernargs selects the pure
    # pass after the StreamK store branches (fixup / partials), as for a pure call without the bit.
    assert "GW_NoPureBit" not in asm
    assert asm.index("label_SK_Store:") < asm.index("pure-gemm flag == 1 ?") < asm.index("label_GW_Pure:")


def test_stream_k_bit_only_adds_code(tmp_path, monkeypatch):
    config = _config(extra=_persistent("StreamK"))
    bit = _code(_emit(tmp_path, config, "pgab_sk_on.yaml"))
    _capability(monkeypatch, False)
    base = _code(_emit(tmp_path, config, "pgab_sk_off.yaml"))
    removed, added = _diff(base, bit)
    assert len(removed) == 1 and removed[0].startswith("s_mov_b32 s[sgprArgType]"), removed
    assert sum(BIT_CMP in l for l in added) >= 1 and sum(PRO_AND in l for l in added) == 1
    assert all(l.startswith(("s_", "label_PureBitZeroStoreSgpr", "label_SkipStoreSgprLoad")) for l in added), added
    assert len(added) <= 40, added


def test_data_parallel_without_pure_pass_ignores_the_bit(tmp_path, monkeypatch):
    # The capability is a superset: a DataParallel kernel without the pure pass emits no bit code.
    _dp_pure_pass(monkeypatch, False)
    config = _config(extra=_persistent("DataParallel"))
    _capability(monkeypatch, True)
    forced = _emit(tmp_path, config, "pgab_dp_forced.yaml")
    _capability(monkeypatch, False)
    off = _emit(tmp_path, config, "pgab_dp_off.yaml")
    assert "GW_Pure" not in forced and BIT_CMP not in forced and PRO_AND not in forced
    assert _code(forced) == _code(off)


def test_data_parallel_branches_before_the_prelude(tmp_path, monkeypatch):
    # DataParallel has no store branches, so (with the pure pass) a set bit skips the loads and
    # enters the pure pass before the bias / ScaleAlphaVec prelude, like a non-persistent kernel.
    _dp_pure_pass(monkeypatch, True)
    config = _config(extra=_persistent("DataParallel"))
    asm = _emit(tmp_path, config, "pgab_dp.yaml")
    assert "GW_Pure" in asm and ZERO_LABEL not in asm
    assert asm.count(PRO_AND) == 1
    first = asm.index(BIT_CMP)
    target = _skip_target(asm, first)
    assert target.startswith("label_SkipStoreSgprLoad")
    join = asm.index(target + ":")
    assert "s_load_b" in asm[first:join]
    gw = asm.index("label_GW_NoPureBit:")
    assert join < gw < asm.index("num_records = (Address == 0)", join)
    assert gw < asm.index("pure-gemm flag == 1 ?")

    _capability(monkeypatch, False)
    removed, added = _diff(_code(_emit(tmp_path, config, "pgab_dp_off.yaml")), _code(asm))
    assert len(removed) == 1 and removed[0].startswith("s_mov_b32 s[sgprArgType]"), removed
    assert len(added) <= 40, added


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
    assert len(config["BenchmarkProblems"]) == 6
    modes = []
    for problem, benchmark in config["BenchmarkProblems"]:
        step, = BenchmarkProcess(problem, benchmark, False, gfxName="gfx1250")
        modes.append(step.pureGemmCallModes)
    # Problem 3 (bias N + ScaleAlphaVec 2) runs Pure calls only: its fused calls hit a known develop issue.
    assert modes == [["Epilogue", "Pure", "PureBetaOne"]] * 2 + [["Pure"]] + [["Epilogue", "Pure", "PureBetaOne"]] * 3
    problem = config["BenchmarkProblems"][0][0]
    assert problem["UseBias"] and problem["UseScaleAlphaVec"] and problem["Activation"]


def test_host_and_kernel_use_the_same_bit():
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly

    header = pathlib.Path(__file__).resolve().parents[3] / "include/Tensile/ContractionSolution.hpp"
    if not header.is_file():
        pytest.skip("C++ headers are not part of this installation")
    m = re.search(r"PureGemmArgBit\s*=\s*1u\s*<<\s*(\d+)\s*;", header.read_text())
    assert m and int(m.group(1)) == KernelWriterAssembly.PureGemmArgBit


# ---- OutputPeerD: the pure pass stores the peer D too, so a set bit loads the peer D distance
# (and nothing else) instead of skipping every store kernarg. ----

KEPT_LABEL = "label_PureBitLoadStoreSgpr"


def _with_problem(config, **problem):
    config["BenchmarkProblems"][0][0].update(problem)
    return config


def _peer_d_config(fused=True):
    return _with_problem(_config(fused=fused, extra=[("ClusterDim", [1, 1])]), OutputPeerD=True)


def _sgpr_offsets(loads):
    """{sgpr: kernarg byte offset} of the s_load_bX lines in *loads*."""
    out = {}
    for m in re.finditer(r"s_load_b(\d+) s(?:\[(\d+):\d+\]|(\d+)), s\[sgprKernArgAddress:sgprKernArgAddress\+1\], (\d+)", loads):
        first = int(m.group(2) or m.group(3))
        for i in range(int(m.group(1)) // 32):
            out[first + i] = int(m.group(4)) + 4 * i
    return out


def test_output_peer_d_bit_loads_only_the_peer_distance(tmp_path):
    asm = _emit(tmp_path, _peer_d_config(), "pgab_peer.yaml")
    assert "GW_Pure" in asm and asm.count(PRO_AND) == 1
    peer = int(re.search(r"^\.set sgprDeltaPeerD, (\d+)", asm, re.M).group(1))
    ends = [m.start() for m in re.finditer(re.escape(BIT_CMP) + r"[^\n]*\n\s*s_cbranch_scc1 " + KEPT_LABEL, asm)]
    assert ends
    for at in ends:
        label = _skip_target(asm, at)
        # The kernarg layout path: between the ArgType == 2 test and the user-args struct path.
        normal = asm[at:asm.index("s_branch label_LoadExternalEpilogueStructEnd", at)]
        block = asm[asm.index(label + ":") + len(label) + 1:]
        block = block[:re.search(r"^label_", block, re.M).start()]
        lines = [l.split("//")[0].strip() for l in block.splitlines() if l.split("//")[0].strip()]
        assert lines and all(l.startswith("s_load_b") for l in lines), lines
        kept = _sgpr_offsets(block)
        # Exactly the two DeltaPeerD dwords, at the offsets the full load reads them from.
        assert sorted(kept) == [peer, peer + 1]
        full = _sgpr_offsets(normal)
        assert all(full[s] == kept[s] for s in kept), (kept, full)
    # The final store pass then branches to the pure pass before the prelude.
    assert "label_GW_NoPureBit" in asm and ZERO_LABEL not in asm


def test_output_peer_d_bit_only_adds_code(tmp_path, monkeypatch):
    config = _peer_d_config()
    bit = _code(_emit(tmp_path, config, "pgab_peer_on.yaml"))
    _capability(monkeypatch, False)
    base = _code(_emit(tmp_path, config, "pgab_peer_off.yaml"))
    removed, added = _diff(base, bit)
    assert len(removed) == 1 and removed[0].startswith("s_mov_b32 s[sgprArgType]"), removed
    assert all(l.startswith(("s_", "label_")) for l in added), added
    loads = [l for l in added if l.startswith("s_load")]
    assert loads and all(re.match(r"s_load_b(32|64) s", l) for l in loads), loads
    assert len(added) <= 50, added


# ---- Grouped gemm: a grouped call with host arguments sets the bit when every gemm is pure. The
# bit sits in the gemm count, so grouped kernels with the capability clear it from the count
# (also when they ignore the bit), before the gemm search reads it. ----

COUNT_MASK = "gemm count without the pure-gemm bit"


def _grouped_config(fused=True):
    return _with_problem(_config(fused=fused, extra=[("ClusterDim", [1, 1])]), GroupedGemm=True)


def _count_mask_checks(asm):
    count = re.search(r"s_and_b32 (s\d+), 0x3fffffff, s\w+\s+// Get nums of gemm", asm).group(1)
    mask = [l for l in asm.splitlines() if COUNT_MASK in l]
    assert len(mask) == 1 and mask[0].startswith("s_and_b32 %s, 0x1fffffff, %s" % (count, count)), mask
    at = asm.index(COUNT_MASK)
    assert at < asm.index("if gemm_count is 1?")
    return at


def test_grouped_kernel_takes_the_bit_and_clears_it_from_the_count(tmp_path):
    asm = _emit(tmp_path, _grouped_config(), "pgab_gg.yaml")
    assert "GW_Pure" in asm and BIT_CMP in asm
    at = _count_mask_checks(asm)
    assert asm.index(PRO_AND) < at, "the bit is copied into ArgType before it leaves the count"
    assert "label_GW_NoPureBit" in asm


def test_grouped_kernel_without_pure_pass_still_clears_the_count(tmp_path, monkeypatch):
    # The capability is a superset of the codegen; for a grouped call the host sets the bit
    # whenever the solution claims it, so the count must not carry it either way.
    config = _grouped_config(fused=False)
    _capability(monkeypatch, True)
    forced = _emit(tmp_path, config, "pgab_gg_forced.yaml")
    assert "GW_Pure" not in forced and BIT_CMP not in forced and PRO_AND not in forced
    _count_mask_checks(forced)
    _capability(monkeypatch, False)
    off = _emit(tmp_path, config, "pgab_gg_off.yaml")
    assert COUNT_MASK not in off
    removed, added = _diff(_code(off), _code(forced))
    assert not removed and len(added) == 1 and added[0].startswith("s_and_b32 s") and "0x1fffffff" in added[0], added


def test_non_grouped_kernel_keeps_the_count(tmp_path):
    assert COUNT_MASK not in _emit(tmp_path, _config(), "pgab_single.yaml")


# ---- MultipleBufferSingleKernel: the GSU != 1 store has no pure pass, but GSU kernels emit the
# optimized NLL (GSU == 1, beta 0, alpha 1, full tile) with its own store as a GSU=1 copy, which
# has it. Only that endSummation and that store take the bit. ----

def _mbsk_config(gsu=-1):
    return _config(extra=[("GlobalSplitU", gsu), ("GlobalSplitUAlgorithm", "MultipleBufferSingleKernel"),
                          ("ClusterDim", [1, 1])])


# A static GSU 1 kernel is MultipleBufferSingleKernel too.
@pytest.mark.parametrize("gsu", [-1, 1])
def test_mbsk_takes_the_bit_only_in_the_optimized_nll_store(tmp_path, gsu):
    asm = _emit(tmp_path, _mbsk_config(gsu), "pgab_mbsk.yaml")
    assert asm.count(PRO_AND) == 1
    opt, end = asm.index("label_Summation_End_OptNLL:"), asm.index("label_OptNLL_End:")
    bits = [m.start() for m in re.finditer(re.escape(BIT_CMP), asm)]
    # The optimized NLL's endSummation and its store; the ordinary NLL loads as before.
    assert len(bits) == 2 and all(opt < b < end for b in bits), bits
    assert opt < asm.index("label_GW_NoPureBit") < asm.index("label_GW_Pure:") < end
    # The bit skips the epilogue kernargs only: the GSU workspace kernargs are still loaded.
    join = asm.index(_skip_target(asm, bits[0]) + ":")
    assert "s[sgprAddressTD:sgprAddressTD+1]" in asm[join:asm.index("s_wait_kmcnt", join)]


def test_mbsk_bit_only_adds_code(tmp_path, monkeypatch):
    config = _mbsk_config()
    bit = _code(_emit(tmp_path, config, "pgab_mbsk_on.yaml"))
    _capability(monkeypatch, False)
    base = _code(_emit(tmp_path, config, "pgab_mbsk_off.yaml"))
    removed, added = _diff(base, bit)
    assert len(removed) == 1 and removed[0].startswith("s_mov_b32 s[sgprArgType]"), removed
    assert sum(BIT_CMP in l for l in added) == 2 and sum(PRO_AND in l for l in added) == 1
    assert all(l.startswith(("s_", "label_")) for l in added), added
    assert len(added) <= 40, added


# ---- The tox yamls that run these kernels as pure calls (PureGemmCall [Epilogue, Pure, PureBetaOne]) must reach the
# bit paths: every pure pass has its host-bit branch (StreamK: the zero block). ----

_TESTS = pathlib.Path(__file__).resolve().parents[1] / "common"


def _problem_kernels(name, index, limit=None, skipErrors=False):
    results = emit_kernels_from_config(_TESTS / name, limit=limit, arch="gfx1250", problem_index=index)
    if skipErrors:  # kernels that already fail codegen on develop
        results = [r for r in results if r[2] == 0]
    assert results and all(error == 0 for _, _, error in results)
    return [asm for _, asm, _ in results]


def _stores(asm):
    pures = len(re.findall(r"^label_GW_Pure(_\d+)?:", asm, re.M))
    return pures, len(re.findall(r"^label_GW_NoPureBit(_\d+)?:", asm, re.M))


def _every_store_takes_the_bit(kernels):
    for asm in kernels:
        pures, branches = _stores(asm)
        assert pures and pures == branches and asm.count(PRO_AND) == 1


HUB = "gemm/gfx12/pure_gemm_arg_bit_gfx1250.yaml"


def test_hub_non_persistent_kernels_take_the_bit():
    # MultipleBuffer (GSU 1 / 2 / -1 share it), MultipleBufferSingleKernel, LocalSplitU 2; two tiles.
    kernels = _problem_kernels(HUB, 0)
    assert len(kernels) == 6
    _every_store_takes_the_bit(kernels)
    mbsk = [asm for asm in kernels if "OptNLL_MBSK" in asm]
    assert len(mbsk) == 2
    for asm in mbsk:
        opt, end = asm.index("label_Summation_End_OptNLL:"), asm.index("label_OptNLL_End:")
        bits = [m.start() for m in re.finditer(re.escape(BIT_CMP), asm)]
        assert len(bits) == 2 and all(opt < b < end for b in bits)


def test_hub_stream_k_kernels_take_the_bit():
    # StaticGrid, DynamicWorkQueue, Hybrid, LocalSplitU 2, PrefetchAcrossPersistent; two tiles each.
    kernels = _problem_kernels(HUB, 1)
    assert len(kernels) == 10
    for asm in kernels:
        assert asm.count(PRO_AND) == 1
        assert "label_SK_Store:" in asm and ZERO_LABEL + ":" in asm and "GW_NoPureBit" not in asm


# bias N + ScaleAlphaVec 2 + activation 'all'; AtomicDest (ScaleAlphaVec); GSU -1 SingleBuffer
@pytest.mark.parametrize("index", [2, 3, 5])
def test_hub_epilogue_variants_take_the_bit(index):
    _every_store_takes_the_bit(_problem_kernels(HUB, index))


def test_hub_grouped_kernels_take_the_bit():
    kernels = _problem_kernels(HUB, 4)
    assert len(kernels) == 4
    _every_store_takes_the_bit(kernels)
    for asm in kernels:
        _count_mask_checks(asm)


def test_pointer_array_problem_takes_the_bit():
    _every_store_takes_the_bit(_problem_kernels("gemm/gfx12/tdm_general_batched_gfx1250.yaml", 1))


def test_peer_d_problem_takes_the_bit():
    kernels = _problem_kernels("dpx/gfx1250/output_peer_d_gfx1250.yaml", 1)
    _every_store_takes_the_bit(kernels)
    assert all(KEPT_LABEL + ":" in asm for asm in kernels)


def test_bf16_cls_aid_runs_pure_calls_on_pure_pass_kernels():
    # StreamK on a spatial cluster, MultipleBuffer and MultipleBufferSingleKernel at GSU -1.
    config = yaml.safe_load((_TESTS / "gemm/gfx12/bf16_CLS_AID_gfx1250.yaml").read_text())
    for _, benchmark in config["BenchmarkProblems"]:
        assert {"PureGemmCall": ["Epilogue", "Pure", "PureBetaOne"]} in benchmark["BenchmarkFinalParameters"]
    kernels = _problem_kernels("gemm/gfx12/bf16_CLS_AID_gfx1250.yaml", 0, limit=40, skipErrors=True)
    with_pass = [asm for asm in kernels if _stores(asm)[0]]
    assert with_pass and any("label_SK_Store:" in asm for asm in with_pass)
    for asm in with_pass:
        if "label_SK_Store:" in asm:
            assert ZERO_LABEL + ":" in asm
        else:
            assert BIT_CMP in asm
