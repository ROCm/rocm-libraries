# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""UseLoopModel inside the persistent loop: what is accepted, and what the tile boundary emits.

Every mode is here: plain DataParallel, StreamK, PrefetchAcrossPersistent (PAP), ClusterDim and
ReuseAcrossPersistent (RAP). The first half emits every kernel of ``ulm_persistent_gfx1250.yaml``;
the second compares RAP with the kernels of the other scheduler.

The loop model's fences and waits stop at the end of a tile, so the boundary is the scaffold's to
order: the close has to finish this tile's LDS reads on every wave before the next tile's loads
write the same buffers, and the setup has to put every pointer back where the prologue expects it.
StreamK adds the work unit's start and length, PAP the bank its early load went to, ClusterDim the
handshake between workgroups, and RAP a second tile body that must not touch the resident registers.
"""

from collections import Counter
import copy
from pathlib import Path
import re

import pytest

import config_harness
from tensilelite.Common.Capabilities import makeIsaInfoMap
from tensilelite.Common.GlobalParameters import assignGlobalParameters, defaultSolution
from tensilelite.Common.Types import DebugConfig
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Problem import ProblemType
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
    matrixInstructionToMIParameters,
)
from tensilelite.Toolchain.Component import Assembler
from tensilelite.Toolchain.Validators import validateToolchain

pytestmark = pytest.mark.unit

_CONFIG = Path(__file__).resolve().parents[1] / "common/gemm/gfx12/ulm_persistent_gfx1250.yaml"

# (entry, size group) of the YAML -> how many kernels of each mode it has to generate.
_GROUPS = {
    "bf16_nt": (0, 0, {"DP": 8, "SK": 8, "DP+PAP": 8, "SK+PAP": 8}),
    "bf16_nt_cluster": (0, 1, {"DP+cluster": 6, "DP+PAP+cluster": 4, "SK+cluster": 12}),
    "bf16_nt_pap_vavg": (0, 2, {"DP+PAP": 3, "SK+PAP": 3}),
    "f8_no_drain": (1, 0, {"DP": 2, "SK": 2, "SK+cluster": 8}),
    "tail_loop": (2, 0, {"DP": 2, "SK": 2, "SK+cluster": 2}),
    "pap_tail_loop": (3, 0, {"DP+PAP": 2, "SK+PAP": 2}),
    "mx": (4, 0, {"DP": 4, "SK": 4, "DP+PAP": 2, "SK+PAP": 2, "SK+cluster": 8, "DP+PAP+cluster": 4}),
    "mx_vavg": (4, 1, {"DP": 7, "SK": 7}),
    "mx_pap_vavg": (4, 2, {"DP+PAP": 1, "SK+PAP": 1}),
    "mx_rap_vavg": (4, 3, {"DP+RAP": 12, "DP+PAP+RAP": 12}),
    "mx_wmma_factor": (4, 4, {
        "DP": 4, "SK": 4, "DP+PAP": 4, "SK+PAP": 4, "SK+cluster": 4, "DP+PAP+cluster": 4,
    }),
    "mx_rap_wmma_factor": (4, 5, {"DP+RAP": 8, "DP+PAP+RAP": 8}),
    "epilogue_lds": (5, 0, {"DP": 4, "SK": 4, "DP+PAP": 2, "SK+PAP": 2, "SK+cluster": 4}),
}


def _having(*modes, without=()):
    """The groups with a kernel in all of `modes` and none of `without`."""
    def match(mode):
        parts = mode.split("+")
        return all(m in parts for m in modes) and not any(m in parts for m in without)
    return pytest.mark.parametrize(
        "kernels", [name for name, (_, _, counts) in _GROUPS.items() if any(map(match, counts))],
        indirect=True), match


class _Kernel:
    def __init__(self, state, name, source):
        self.state, self.name, self.source = state, name, source
        parts = ["SK" if state["TileProcessingStrategy"] == "StreamK" else "DP"]
        parts += ["PAP"] * bool(state["PrefetchAcrossPersistent"])
        parts += ["cluster"] * (list(state["ClusterDim"]) != [1, 1])
        parts += ["RAP"] * bool(state["ReuseAcrossPersistent"])
        self.mode = "+".join(parts)
        self.lines = [line.strip() for line in source.splitlines()]
        self.code = [_code(line) for line in self.lines]
        start = self.code.index("label_PersistentLoopStart:")
        close = self.code.index("label_PersistentLoopClose:")
        end = self.code.index("label_KernelEnd:")
        assert start < close < end
        # The tile from the loop label to the close, and the close up to the exit.
        self.tile, self.tile_code = self.lines[start:close], self.code[start:close]
        self.close_code = self.code[close:end]


def _code(line):
    return line.split("//")[0].strip()


@pytest.fixture(scope="module")
def kernels(request):
    """{mode: [kernel]} of one size group of the YAML; every fork has to generate."""
    from tensilelite.create_library.run import generateKernelObjectsFromSolutions

    entry, size_group, counts = _GROUPS[request.param]
    assembler, iim = config_harness._toolchain_for("gfx1250")
    emitted = {}
    with config_harness._isolated_globals_with_isa(iim):
        solutions = config_harness._solutions_from_config_unguarded(
            _CONFIG, assembler, iim, problem_index=entry, size_group_index=size_group,
            expected_fork_count=sum(counts.values()))
        writer = KernelWriterAssembly(assembler, DebugConfig())
        for state in generateKernelObjectsFromSolutions(solutions):
            name, source, error = config_harness._emit_one(writer, state, False, False)
            assert error == 0, (name, error)
            kernel = _Kernel(state, name, source)
            emitted.setdefault(kernel.mode, []).append(kernel)
    assert {mode: len(found) for mode, found in emitted.items()} == counts, \
        "a configuration was rejected or merged"
    return request.param, emitted


def _pick(kernels, match):
    picked = [kernel for mode, found in kernels[1].items() if match(mode) for kernel in found]
    assert picked
    return picked


def test_every_size_group_of_the_yaml_is_emitted_here():
    problems = config_harness._load_config(_CONFIG)["BenchmarkProblems"]
    assert Counter(entry for entry, _, _ in _GROUPS.values()) == \
        {entry: len(problem) - 1 for entry, problem in enumerate(problems)}


_ANY, _any = _having()
_CLOSES, _closes = _having("DP", without=("cluster", "RAP"))
_PLAIN, _plain = _having("DP", without=("PAP", "cluster", "RAP"))
_DP_PAP, _dp_pap = _having("DP", "PAP", without=("cluster", "RAP"))
_SK, _sk = _having("SK")
_CLUSTER, _cluster = _having("cluster")


@_ANY
def test_the_loop_model_emits_the_whole_pipeline_inside_the_tile(kernels):
    for k in _pick(kernels, _any):
        inside = sum("<GIR:" in line for line in k.tile)
        assert inside and inside == sum("<GIR:" in line for line in k.lines), k.name


@_ANY
def test_pap_and_the_tail_loop_are_emitted_exactly_where_they_are_asked_for(kernels):
    group, _ = kernels
    for k in _pick(kernels, _any):
        primed = any(line.startswith("label_SK_PrefetchPrimedMerge") for line in k.code)
        assert primed == ("PAP" in k.mode), k.name
        assert ("label_TailLoopBeginL:" in k.tile_code) == group.endswith("tail_loop"), k.name


@pytest.mark.parametrize("kernels", ["bf16_nt_pap_vavg"], indirect=True)
def test_no_trip_refills_a_register_between_two_of_its_reads(kernels):
    """A ring as deep as the trip's two chunks refills a register before its first read or after its
    last. The drain once kept the unordered refills: tiles after the first read the next K."""
    register = re.compile(r"v\[vgprValu([AB]_X\d+_I0)(?:\+(\d+))?")
    for k in _pick(kernels, _any):
        for label in ("label_LoopBeginL:", "label_LoopEndL:"):
            start = k.tile_code.index(label) + 1
            reads, loads = {}, {}
            for i, line in enumerate(k.tile_code[start:]):
                if line.startswith("label_") and "InitCIterWmma" not in line:
                    break
                found = loads if line.startswith("ds_load") else \
                    reads if line.startswith("v_wmma") else None
                if found is not None:
                    for buffer, offset in register.findall(line):
                        found.setdefault((buffer, int(offset or 0) // 8), []).append(i)
            whole = [tc for tc in "AB" if k.state["VgprAlloc" + tc] == 2 * k.state["VgprGroup" + tc]]
            checked = {unit: at for unit, at in loads.items() if unit[0][0] in whole}
            assert checked, (k.name, label)
            for unit, at in checked.items():
                assert not any(reads[unit][0] < i < reads[unit][-1] for i in at), (k.name, label, unit)


@_CLOSES
def test_the_close_orders_this_tile_reads_before_the_next_tile_loads(kernels):
    for k in _pick(kernels, _closes):
        back = next(i for i, line in enumerate(k.close_code) if "label_PersistentLoopStart" in line)
        before = k.close_code[:back]
        assert "s_wait_dscnt 0" in before, k.name
        assert before.index("s_wait_dscnt 0") < before.index("s_barrier_signal -1") \
            < before.index("s_barrier_wait -1"), k.name
        if _dp_pap(k.mode):
            # The next tile's load is in flight, and waiting for it here would undo the prefetch.
            assert not any(line.startswith("s_wait_tensorcnt") for line in before), k.name


@_PLAIN
def test_every_tile_rebuilds_the_load_descriptor_before_its_first_load(kernels):
    """The steady loop swaps the LDS address and may have disabled the load; both must be undone."""
    group, _ = kernels
    for k in _pick(kernels, _plain):
        body = k.tile_code
        setup = body[:next(i for i, line in enumerate(body) if line.startswith("tensor_load_to_lds"))]
        assert any(re.fullmatch(r"s_mov_b32 s\[sgprtdmAGroup0\+0\], 1", line) for line in setup), k.name
        assert any(re.match(r"s_mov_b32 s\[sgprtdmAGroup0\+1\],", line) for line in setup), k.name
        assert not any(re.match(r"ds_(load|store)", line) for line in setup), k.name
        if group == "f8_no_drain":
            assert any(re.fullmatch(r"s_cmov_b32 s\[sgprtdmAGroup0\+0\], 0", line) for line in body), k.name


@_PLAIN
def test_every_tile_rebuilds_the_read_pointers_before_its_first_read(kernels):
    for k in _pick(kernels, _plain):
        body = k.tile_code
        setup = body[:next(i for i, line in enumerate(body) if line.startswith("ds_load"))]
        for operand in "AB":
            pointer = re.compile(r"v_\w+ v\[vgprLocalReadAddr%s(\+0)?(-\d+)?\], (.*)" % operand)
            writes = [m.group(3) for m in map(pointer.match, setup) if m]
            assert writes, (k.name, operand)
            assert any("LocalRead" not in sources for sources in writes), \
                (k.name, operand, "only adjusts the last tile's pointer")


@_DP_PAP
def test_pap_cold_load_is_skipped_when_primed_and_tile_setup_runs_after_merge(kernels):
    for k in _pick(kernels, _dp_pap):
        body, code = k.tile, k.tile_code
        skip_br = next(i for i, line in enumerate(code)
                       if line.startswith("s_cbranch_scc1") and "label_SK_PrefetchPrimedMerge" in line)
        merge = code.index("label_SK_PrefetchPrimedMerge:")
        shadow = next(i for i in range(merge + 1, len(code))
                      if code[i].startswith(("label_ShadowInitStart:", "ds_load")))
        cold_region, post_merge = body[skip_br + 1:merge], body[merge + 1:shadow]

        # The skipped region only loads chunk 0: a primed tile needs the swap and the increment too.
        assert any(_code(line).startswith("tensor_load_to_lds") for line in cold_region), k.name
        assert not any("mark swap" in line or "mark gr_increment" in line for line in cold_region), k.name

        assert any(_code(line) == "s_mov_b32 s[sgprPersistentPrefetchState], 0" for line in post_merge), k.name
        assert any("mark swap" in line for line in post_merge), k.name
        assert any("mark gr_increment" in line for line in post_merge) \
            == any("label_skipPGR" in line for line in code), k.name


@_DP_PAP
def test_pap_prefetch_has_gir_war_barrier_and_saves_lds_bank(kernels):
    group, _ = kernels
    for k in _pick(kernels, _dp_pap):
        code = k.tile_code
        skip_lbl = code.index("label_PersistentSkipPrefetch:")
        skip_br = max(i for i in range(skip_lbl) if "label_PersistentSkipPrefetch" in code[i])
        pref_region, pref_code = k.tile[skip_br + 1:skip_lbl], code[skip_br + 1:skip_lbl]

        tloads = [i for i, line in enumerate(pref_code) if line.startswith("tensor_load_to_lds")]
        assert len(tloads) == (2 if group.startswith("mx") else 1), k.name
        assert all("<GIR: tensor_load" in pref_region[i] for i in tloads), k.name
        assert any("GIR fence (WAR)" in line for line in pref_region[:tloads[0]]), k.name

        # The state carries the primed bit and the bank the load went to.
        assert "s_mov_b32 s[sgprPersistentPrefetchState], 1" in pref_code, k.name
        assert any(line.startswith("s_or_b32 s[sgprPersistentPrefetchState], s[sgprPersistentPrefetchState],")
                   for line in pref_code), k.name


@_DP_PAP
def test_pap_restores_bank_on_primed_entry_and_isolates_separate_tail_loop(kernels):
    group, _ = kernels
    for k in _pick(kernels, _dp_pap):
        # A primed tile starts on the bank PAP loaded: the descriptor and the read pointers move.
        restore = k.tile_code[:k.tile_code.index("label_SkipPapBankRestore:")]
        moved = ["sgprtdmAGroup0+1", "vgprLocalReadAddrA"]
        if group.startswith("mx"):
            moved += ["sgprtdmMXSAGroup0+1", "vgprLocalReadAddrMXSA"]
        for register in moved:
            assert any(register in line for line in restore), (k.name, register)

        if group == "pap_tail_loop":
            assert "label_PapResetTailDescriptor:" in k.tile_code, k.name
            assert "label_PapTailDescriptorDone:" in k.tile_code, k.name


@_SK
def test_streamk_runs_the_work_unit_and_writes_partial_tiles(kernels):
    """The loop model emits the loop of a whole tile; the scaffold gives it the unit's start and length."""
    for k in _pick(kernels, _sk):
        body = k.tile_code
        load = next(i for i, line in enumerate(body) if line.startswith("tensor_load_to_lds"))
        assert any(line.startswith("s_sub_u32 s[sgprLoopCounterL]") and "sgprStreamKLocalEnd" in line
                   and "sgprStreamKLocalStart" in line for line in body), k.name
        assert any(line.startswith("s_mul_i32") and "sgprStreamKLocalStart" in line
                   for line in body[:load]), (k.name, "the first load ignores the unit's start")
        assert any(line.startswith("s_cmp") and "sgprStreamKLocalEnd" in line for line in k.code), k.name
        assert any(line.startswith("label_SK_Partials") for line in k.code), k.name


@_CLUSTER
def test_cluster_handshake_skeleton_is_emitted(kernels):
    for k in _pick(kernels, _cluster):
        for label in ("SkipSignal", "SkipZeroIterClusterWait", "SkipTileSignal"):
            assert f"label_PersistentMC_{label}:" in k.code, k.name
        assert "s_barrier_signal -3" in k.tile_code and "s_barrier_wait -3" in k.tile_code, k.name


@_CLUSTER
def test_pap_cluster_handoff_keeps_workgroup_rendezvous_before_cluster_signal(kernels):
    for k in _pick(kernels, _cluster):
        code = k.code
        if "PAP" not in k.mode:
            assert "label_PersistentMC_SkipPapSignal:" not in code, k.name
            assert "label_SK_PrefetchPrimedClusterWait:" not in code, k.name
            continue

        primed = code.index("label_SK_PrefetchPrimedClusterWait:")
        assert "s_barrier_wait -3" in code[primed:code.index("label_SK_PrefetchPrimedMerge:")], k.name

        # Drain ds_read and rendezvous the workgroup (-1) before wave 0 signals the cluster (-3), so
        # no peer can multicast into LDS that another wave of this workgroup is still reading.
        skip = code.index("label_PersistentMC_SkipPapSignal:")
        window = code[max(0, skip - 16):skip + 4]
        order = [window.index(f"s_barrier_{op} {scope}") for scope in (-1, -3) for op in ("signal", "wait")]
        assert order == sorted(order), (k.name, window)


def _survivors(capsys, **overrides):
    """The first configuration of the YAML with `overrides`: (solutions left, reject output)."""
    from tensilelite.BenchmarkBuild import runBuildStages
    from tensilelite.BenchmarkProblems import _candidateSolutionStages
    from tensilelite.BenchmarkStructs import BenchmarkProcess, constructForkPermutations
    from tensilelite.Common.Types import makeDebugConfig

    assembler, iim = config_harness._toolchain_for("gfx1250")
    config = config_harness._load_config(_CONFIG)
    problem = config["BenchmarkProblems"][0]
    debug = makeDebugConfig(config["GlobalParameters"])
    with config_harness._isolated_globals_with_isa(iim):
        process = BenchmarkProcess(problem[0], problem[1], False)
        step = process[0]
        fork = {**next(iter(constructForkPermutations(step.forkParams, step.paramGroups))), **overrides}
        stages = _candidateSolutionStages(process.problemType, step.constantParams, [fork],
                                          assembler, debug, iim)
        solutions = runBuildStages([stages], 1)[0].result()
    return solutions, capsys.readouterr().out


def test_the_plain_persistent_loop_is_accepted(capsys):
    solutions, out = _survivors(capsys)
    assert len(solutions) == 1, out


@pytest.mark.parametrize("cluster_dim", [[2, 1], [2, 2]], ids=["2x1", "2x2"])
def test_clustered_persistent_loop_is_accepted(capsys, cluster_dim):
    solutions, out = _survivors(capsys, ClusterDim=cluster_dim)
    assert len(solutions) == 1, out


@pytest.mark.parametrize("overrides, reason", [
    ({"PrefetchAcrossPersistent": 1, "TDMSplitA": 1},
     "UseLoopModel not supported with PrefetchAcrossPersistent with TDMSplit"),
    ({"PrefetchAcrossPersistent": 1, "HalfPLR": 1, "SuppressNoLoadLoop": True},
     "UseLoopModel not supported with PrefetchAcrossPersistent with SuppressNoLoadLoop"),
    ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "DynamicWorkQueue"},
     "UseLoopModel not supported with a persistent kernel without StaticGrid"),
    ({"TileProcessingStrategy": "StreamK", "WorkAssignment": "Hybrid"},
     "UseLoopModel not supported with a persistent kernel without StaticGrid"),
    ({"TileProcessingStrategy": "StreamK", "ReuseAcrossPersistent": 1},
     "ReuseAcrossPersistent requires DataParallel/StaticGrid"),
    ({"TileProcessingStrategy": "StreamK", "ClusterDim": [2, 2], "PrefetchAcrossPersistent": 1},
     "StreamK spatial clustering requires PrefetchAcrossPersistent=0"),
    ({"ClusterDim": [2, 2], "ReuseAcrossPersistent": 1},
     "Persistent spatial clustering does not support ReuseAcrossPersistent"),
], ids=["pap_tdmsplit", "pap_snll", "streamk_dynamic", "streamk_hybrid", "streamk_rap",
        "streamk_cluster_pap", "cluster_rap"])
def test_what_the_loop_model_does_not_cover_is_rejected(capsys, overrides, reason):
    solutions, out = _survivors(capsys, **overrides)
    assert not solutions
    assert reason in out, out


# ReuseAcrossPersistent. The fill tile and the reuse tile are two bodies in one persistent loop.
# These build a solution directly, so that the same configuration can also be emitted without the
# loop model and compared.

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))
_ISA = (12, 5, 0)
_MI_F8 = [16, 16, 128, 1, 1, 4, 4, 2, 2]
_MI_BF16 = [16, 16, 32, 1, 1, 4, 4, 2, 2]

_BASE_CFG = {
    "ISA": _ISA,
    "WorkGroup": [16, 16, 1],
    "WavefrontSize": 32,
    "DepthU": 256,
    "AssertSummationElementMultiple": 256,
    "KernelLanguage": "Assembly",
    "ScheduleIterAlg": 4,
    "TileProcessingStrategy": "DataParallel",
    "WorkAssignment": "StaticGrid",
    "WorkGroupMapping": 1,
    "ReuseAcrossPersistent": 1,
    "PrefetchAcrossPersistent": 0,
    "PrefetchGlobalRead": 2,
    "PrefetchLocalRead": 1,
    "TDMInst": 3,
    "TDMFuse": 0,
    "SourceSwap": True,
    "ExpandPointerSwap": False,
    "InnerUnroll": 1,
    "StaggerU": 0,
    "InitCIterWmma": 1,
    "GlobalSplitU": 0,
    "GlobalSplitUAlgorithm": "MultipleBuffer",
    "TransposeLDS": -1,
    "LdsPadA": -1,
    "LdsPadB": -1,
    "LdsBlockSizePerPadA": -1,
    "LdsBlockSizePerPadB": -1,
    "1LDSBuffer": 0,
    "VectorWidthA": -1,
    "VectorWidthB": -1,
    "StoreVectorWidth": -1,
    "GlobalReadVectorWidthA": -1,
    "GlobalReadVectorWidthB": -1,
    "LocalReadVectorWidth": -1,
    "LDSTrInst": False,
    "UseSubtileImpl": False,
    "StoreRemapVectorWidth": 0,
    "DirectToVgprA": False,
    "DirectToVgprB": False,
    "DirectToVgprSparseMetadata": False,
    "ForceDisableShadowInit": True,
    "UseSgprForGRO": 0,
    "HalfPLR": 0,
    "_HalfPLR": 0,
}


def _pt_f8():
    return ProblemType(
        dict(
            OperationType="GEMM",
            DataType="F8",
            DestDataType="s",
            ComputeDataType="s",
            HighPrecisionAccumulate=True,
            TransposeA=True,
            TransposeB=False,
            UseBeta=True,
            Batched=True,
        ),
        False,
    )


def _pt_bf16():
    return ProblemType(
        dict(
            OperationType="GEMM",
            DataType="B",
            DestDataType="s",
            ComputeDataType="s",
            HighPrecisionAccumulate=True,
            TransposeA=True,
            TransposeB=False,
            UseBeta=True,
            Batched=True,
        ),
        False,
    )


def _pt_mx(mxb=32):
    return ProblemType(
        dict(
            OperationType="GEMM",
            DataType="F8",
            DestDataType="s",
            ComputeDataType="s",
            HighPrecisionAccumulate=True,
            TransposeA=True,
            TransposeB=False,
            UseBeta=True,
            Batched=True,
            MXBlockA=mxb,
            MXBlockB=mxb,
            DataTypeA="F8",
            DataTypeB="F8",
            DataTypeE="E8",
            MXTypeA="E8",
            MXTypeB="E8",
        ),
        False,
    )


@pytest.fixture(scope="module")
def env():
    asm_path = validateToolchain("/opt/rocm/lib/llvm/bin/amdclang++")
    iim = makeIsaInfoMap([_ISA], asm_path)
    assignGlobalParameters({"CodeObjectVersion": "default"}, iim)
    assembler = Assembler(asm_path, "default", True)
    return iim, assembler


def _emit(env, pt, mi, extra, ulm):
    iim, assembler = env
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    cfg = dict(_BASE_CFG)
    cfg["ProblemType"] = pt
    cfg["MatrixInstruction"] = mi
    cfg["UseLoopModel"] = ulm
    cfg.update(extra)
    cfg.update(matrixInstructionToMIParameters(mi, _ISA, 32, pt, cfg["WorkGroup"], iim))
    sol = Solution(
        cfg,
        splitGSU=False,
        printSolutionRejectionReason=True,
        printIndexAssignmentInfo=False,
        isaInfoMap=iim,
        assembler=assembler,
    )
    assert sol.get("Valid") is True, f"unexpected reject (ulm={ulm}): {extra}"
    kernel = sol.getKernels()[0]
    writer = KernelWriterAssembly(assembler, DebugConfig())
    err, src = writer.getSourceFileString(kernel)
    assert err == 0
    return kernel, src


def _split_rap_sections(src):
    i_head = src.index("label_PersistentLoopStart:")
    i_iter_n = src.index("label_RAP_IterN:")
    i_join = src.index("label_RAP_StoreJoin:")
    i_close = src.index("label_PersistentLoopClose:")
    assert i_head < i_iter_n < i_join < i_close
    return src[i_head:i_iter_n], src[i_iter_n:i_join]


def _dyn_counts(sec):
    """Dynamic instruction counts along one InitCIterWmma arm."""
    in_init_c = False
    out = {"bar": 0, "tdm": 0, "ds": 0, "wmma": 0, "gl2": 0}
    for line in sec.splitlines():
        s = line.strip()
        if s.endswith(":") and not s.startswith("//"):
            lab = s[:-1]
            if lab.startswith("label_InitCIterWmma_label_LoopBeginL"):
                in_init_c = True
            elif lab.startswith(("label_LoopBeginL", "label_InitCIterWmma_target")):
                in_init_c = False
            continue
        if in_init_c or not s or s.startswith(("//", ";", ".")):
            continue
        op = s.split()[0]
        if op == "s_barrier_signal":
            out["bar"] += 1
        elif op == "tensor_load_to_lds":
            out["tdm"] += 1
        elif op.startswith("ds_load"):
            out["ds"] += 1
        elif op.startswith("v_wmma"):
            out["wmma"] += 1
        elif op in ("global_prefetch_b8", "flat_prefetch_b8"):
            out["gl2"] += 1
    return out


def _eval_sym(expr, syms):
    def repl(m):
        w = m.group(0)
        return str(syms[w]) if w in syms else w

    return int(eval(re.sub(r"[A-Za-z_]\w*", repl, expr.strip())))


def _parse_vrange(tok, syms, msb_offset=0):
    tok = tok.strip().split()[0]
    m = re.match(r"v\[([^:\]]+):([^\]]+)\]", tok)
    if m:
        lo, hi = _eval_sym(m.group(1), syms), _eval_sym(m.group(2), syms)
        base = 0 if lo >= 256 else msb_offset
        return set(range(base + lo, base + hi + 1))
    m = re.match(r"v\[([^\]]+)\]", tok)
    if m:
        v = _eval_sym(m.group(1), syms)
        return {(0 if v >= 256 else msb_offset) + v}
    m = re.match(r"v(\d+)$", tok)
    if m:
        v = int(m.group(1))
        return {(0 if v >= 256 else msb_offset) + v}
    return set()


def _extract_vgpr_io(sec, syms_init):
    syms = dict(syms_init)
    ds_dst = set()
    src0, src1, sc0, sc1 = set(), set(), set(), set()
    seq0, seq1 = [], []
    chain0, chain1 = {}, {}
    msb = 0
    in_init_c = False
    for line in sec.splitlines():
        s = line.split("//")[0].strip()
        if not s or s.startswith(";"):
            continue
        m = re.match(r"\.set\s+(\w+)\s*,\s*(.+)$", s)
        if m:
            try:
                syms[m.group(1)] = _eval_sym(m.group(2), syms)
            except Exception:
                pass
            continue
        if s.startswith("."):
            continue
        if s.endswith(":"):
            lab = s[:-1]
            if lab.startswith("label_InitCIterWmma_label_LoopBeginL"):
                in_init_c = True
            elif lab.startswith(("label_LoopBeginL", "label_InitCIterWmma_target")):
                in_init_c = False
            continue
        if in_init_c:
            continue
        if s.startswith("s_set_vgpr_msb"):
            msb = int(s.split()[1], 0)
            continue
        dst_msb = ((msb >> 6) & 3) * 256
        if s.startswith("ds_load"):
            ds_dst |= _parse_vrange(s.split(None, 1)[1].split(",")[0], syms, dst_msb)
        elif s.startswith("v_wmma"):
            args = [a.strip() for a in s.split(None, 1)[1].split(",")]
            r0 = _parse_vrange(args[1], syms, ((msb >> 0) & 3) * 256)
            r1 = _parse_vrange(args[2], syms, ((msb >> 2) & 3) * 256)
            src0 |= r0
            src1 |= r1
            seq0.append(min(r0))
            seq1.append(min(r1))
            acc = min(_parse_vrange(args[0], syms, dst_msb))
            chain0.setdefault(acc, []).append(min(r0))
            chain1.setdefault(acc, []).append(min(r1))
            if s.startswith("v_wmma_scale") and len(args) >= 6:
                sc0 |= _parse_vrange(args[4], syms, 0)
                sc1 |= _parse_vrange(args[5], syms, 0)
    return ds_dst, src0, src1, sc0, sc1, (seq0, chain0), (seq1, chain1)


def _seed_syms(src):
    syms = {}
    for line in src.splitlines():
        m = re.match(r"\s*\.set\s+(\w+)\s*,\s*([^/]+)", line)
        if m:
            try:
                syms[m.group(1)] = _eval_sym(m.group(2), syms)
            except Exception:
                pass
    return syms


def _assert_resident_dataflow(pt, extra, s1, same_schedule=True):
    """FILL loads every resident register, REUSE loads none of them, and each accumulator takes the
    same ones in the same order in both. `same_schedule` also holds the order across accumulators.
    SourceSwap=True, so src0 is B and src1 is A. Returns how many registers each operand reads:
    (resident, other)."""
    fill1, reuse1 = _split_rap_sections(s1)
    syms = _seed_syms(s1[: s1.index("label_RAP_IterN:")])
    f_ds, f_s0, f_s1, f_sc0, f_sc1, f_seq0, f_seq1 = _extract_vgpr_io(fill1, syms)
    r_ds, r_s0, r_s1, r_sc0, r_sc1, r_seq0, r_seq1 = _extract_vgpr_io(reuse1, syms)

    rap = extra.get("ReuseAcrossPersistent", 1)
    if rap == 1:
        res_f, res_r = f_s1, r_s1
        nr_f, nr_r = f_s0, r_s0
        res_seq_f, res_seq_r = f_seq1, r_seq1
        res_sc_f, res_sc_r = f_sc1, r_sc1
    else:
        res_f, res_r = f_s0, r_s0
        nr_f, nr_r = f_s1, r_s1
        res_seq_f, res_seq_r = f_seq0, r_seq0
        res_sc_f, res_sc_r = f_sc0, r_sc0

    assert not (res_f - f_ds), "FILL WMMA reads resident data VGPR not filled by ds_load"
    assert res_r == res_f, "REUSE WMMA resident data VGPR set differs from FILL"
    assert res_seq_r[1] == res_seq_f[1], "an accumulator takes other resident VGPRs in REUSE than in FILL"
    if same_schedule:
        assert res_seq_r[0] == res_seq_f[0], "REUSE WMMA resident data VGPR order differs from FILL"
    assert not (r_ds & res_f), "REUSE ds_load clobbers resident data VGPR"
    assert not (nr_f - f_ds) and not (nr_r - r_ds), "non-resident data VGPR missing ds_load"

    if res_sc_f:
        assert res_sc_r == res_sc_f, "REUSE WMMA resident scale VGPR set differs from FILL"
        assert not (r_ds & res_sc_f), "REUSE ds_load clobbers resident scale VGPR"
        # 1D MX (block=128) loads 1 b32 per 4-VGPR group (+3) and unpacks into +0..+3;
        # standard (32) and 2D MX ([128, 128]) load every read scale VGPR directly.
        if pt["MXBlockA"] == 128:
            base = min(res_sc_f)
            expected_loads = {v for v in res_sc_f if (v - base) % 4 == 3}
            assert not (expected_loads - f_ds), "FILL missing 1D MX b32 scale ds_load"
        else:
            assert not (res_sc_f - f_ds), "FILL WMMA reads resident scale VGPR not filled by ds_load"
    return len(res_f), len(nr_f)


_PARITY_CASES = [
    pytest.param(_pt_f8(), _MI_F8, {}, id="fp8_rap1_pgr2"),
    pytest.param(_pt_f8(), _MI_F8, {"ReuseAcrossPersistent": 2}, id="fp8_rap2_pgr2"),
    pytest.param(_pt_f8(), _MI_F8, {"PrefetchGlobalRead": 1}, id="fp8_rap1_pgr1"),
    pytest.param(_pt_f8(), _MI_F8, {"PrefetchLocalRead": 0}, id="fp8_rap1_plr0"),
    pytest.param(_pt_f8(), _MI_F8, {"PrefetchGL2": 1}, id="fp8_rap1_gl2"),
    pytest.param(_pt_f8(), _MI_F8, {"TDMFuse": 1}, id="fp8_rap1_tdmfuse1"),
    pytest.param(
        _pt_bf16(),
        _MI_BF16,
        {"DepthU": 64, "AssertSummationElementMultiple": 64},
        id="bf16_rap1_pgr2",
    ),
    pytest.param(
        _pt_bf16(),
        _MI_BF16,
        {"DepthU": 64, "AssertSummationElementMultiple": 64, "ReuseAcrossPersistent": 2},
        id="bf16_rap2_pgr2",
    ),
    pytest.param(
        _pt_bf16(),
        _MI_BF16,
        {"DepthU": 64, "AssertSummationElementMultiple": 16},
        id="bf16_rap1_tail_folding",
    ),
    pytest.param(
        _pt_bf16(),
        [16, 16, 32, 1, 1, 4, 2, 1, 4],
        {
            "DepthU": 128,
            "AssertSummationElementMultiple": 128,
            "WorkGroup": [32, 4, 1],
            "LoopIters": 4,
            "ClusterLocalRead": 0,
        },
        id="bf16_rap1_loop_iters4_clr0",
    ),
    pytest.param(_pt_mx(32), _MI_F8, {}, id="mxfp8_rap1"),
    pytest.param(_pt_mx(32), _MI_F8, {"ReuseAcrossPersistent": 2}, id="mxfp8_rap2"),
    pytest.param(_pt_mx([128, 128]), _MI_F8, {}, id="mx2d_rap1"),
    pytest.param(_pt_mx([128]), _MI_F8, {}, id="mx1d_rap1"),
    pytest.param(
        _pt_f8(),
        [16, 16, 128, 1, 1, 2, 16, 2, 2],
        {"AssertSummationElementMultiple": 128},
        id="fp8_64x512_large_lds",
    ),
]


@pytest.mark.parametrize("pt, mi, extra", _PARITY_CASES)
def test_ulm1_rap_matches_ulm0_and_preserves_resident_dataflow(env, pt, mi, extra):
    k0, s0 = _emit(env, pt, mi, extra, ulm=False)
    k1, s1 = _emit(env, pt, mi, extra, ulm=True)

    # 1. Resident K-tile count and LDS budget match ULM0 exactly.
    assert k1["_RAPNumResidentKTiles"] == k0["_RAPNumResidentKTiles"]
    lds0 = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", s0).group(1))
    lds1 = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", s1).group(1))
    assert lds1 == lds0

    fill0, reuse0 = _split_rap_sections(s0)
    fill1, reuse1 = _split_rap_sections(s1)
    f0, r0 = _dyn_counts(fill0), _dyn_counts(reuse0)
    f1, r1 = _dyn_counts(fill1), _dyn_counts(reuse1)

    # 2. Dynamic ds_load, v_wmma, and GL2 prefetch counts match ULM0 in both FILL and REUSE.
    assert f1["ds"] == f0["ds"] and r1["ds"] == r0["ds"]
    assert f1["wmma"] == f0["wmma"] and r1["wmma"] == r0["wmma"]
    assert f1["gl2"] == f0["gl2"] and r1["gl2"] == r0["gl2"]

    # 3. Clean disjoint CFG arms: entry edge before first FILL tensor_load, unconditional
    #    s_branch to RAP_StoreJoin at end of FILL, and zero redundant REUSE prologue barriers.
    fill1_code = [l.split("//")[0].strip() for l in fill1.splitlines()]
    first_tdm = next(i for i, l in enumerate(fill1_code) if l.startswith("tensor_load_to_lds"))
    assert any(
        l == "s_cbranch_scc0 label_RAP_IterN" for l in fill1_code[:first_tdm]
    ), "missing pre-TDM CFG edge into label_RAP_IterN"
    assert "s_branch label_RAP_StoreJoin" in fill1_code[first_tdm:]

    if extra.get("TDMFuse", 0) == 1:
        # TDMFuse=1 splits A and B into separate TDM ops; ULM1 drops all dead loads.
        R = k1["_RAPNumResidentKTiles"]
        assert f1["tdm"] == 2 * R
        assert r1["tdm"] == R
        assert r1["bar"] <= r0["bar"]
    else:
        assert f1["tdm"] == f0["tdm"] and r1["tdm"] == r0["tdm"]
        # REUSE must never carry extra prologue barriers beyond FILL.
        assert r1["bar"] == f1["bar"]

    # 4. GIR tags cover both FILL and REUSE inside the persistent tile.
    assert "<GIR:" in fill1 and "<GIR:" in reuse1

    # 5. Resident VGPR dataflow across FILL and REUSE.
    _assert_resident_dataflow(pt, extra, s1)


@pytest.mark.parametrize(
    "mi, rap",
    [
        pytest.param([16, 16, 128, 1, 1, 2, 8, 2, 2], 1, id="mx2d_64x256_rap1"),
        pytest.param([16, 16, 128, 1, 1, 8, 2, 2, 2], 2, id="mx2d_256x64_rap2"),
    ],
)
def test_ulm1_rap_2d_mx_respects_vgpr_budget(env, mi, rap):
    """2D MX under UseLoopModel allocates one slot per MIWaveTileMXS (un-divided by
    VectorWidthMXS), so rapMaxResidentKTiles must price mxsPerBlock accordingly and
    stay within the 1024-VGPR architectural limit."""
    k1, s1 = _emit(
        env,
        _pt_mx([128, 128]),
        mi,
        {"ReuseAcrossPersistent": rap},
        ulm=True,
    )
    vgprs = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", s1).group(1))
    assert vgprs <= 1024
    assert k1["_RAPNumResidentKTiles"] >= 8
    fill1, reuse1 = _split_rap_sections(s1)
    assert "<GIR:" in fill1 and "<GIR:" in reuse1
    assert _dyn_counts(reuse1)["bar"] == _dyn_counts(fill1)["bar"]


_PAP_PARITY_CASES = [
    pytest.param(_pt_f8(), _MI_F8, {"PrefetchAcrossPersistent": 1}, id="fp8_pap_rap1_pgr2"),
    pytest.param(
        _pt_f8(),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "ReuseAcrossPersistent": 2},
        id="fp8_pap_rap2_pgr2",
    ),
    pytest.param(
        _pt_f8(),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "PrefetchGlobalRead": 1},
        id="fp8_pap_rap1_pgr1",
    ),
    pytest.param(
        _pt_f8(),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "PrefetchLocalRead": 0},
        id="fp8_pap_rap1_plr0",
    ),
    pytest.param(
        _pt_f8(),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "PrefetchGL2": 1},
        id="fp8_pap_rap1_gl2",
    ),
    pytest.param(
        _pt_f8(),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "TDMFuse": 1},
        id="fp8_pap_rap1_tdmfuse1",
    ),
    pytest.param(
        _pt_bf16(),
        _MI_BF16,
        {
            "PrefetchAcrossPersistent": 1,
            "DepthU": 64,
            "AssertSummationElementMultiple": 64,
        },
        id="bf16_pap_rap1_pgr2",
    ),
    pytest.param(
        _pt_bf16(),
        _MI_BF16,
        {
            "PrefetchAcrossPersistent": 1,
            "DepthU": 64,
            "AssertSummationElementMultiple": 64,
            "ReuseAcrossPersistent": 2,
        },
        id="bf16_pap_rap2_pgr2",
    ),
    pytest.param(_pt_mx(32), _MI_F8, {"PrefetchAcrossPersistent": 1}, id="mxfp8_pap_rap1"),
    pytest.param(
        _pt_mx(32),
        _MI_F8,
        {"PrefetchAcrossPersistent": 1, "ReuseAcrossPersistent": 2},
        id="mxfp8_pap_rap2",
    ),
    pytest.param(_pt_mx([128, 128]), _MI_F8, {"PrefetchAcrossPersistent": 1}, id="mx2d_pap_rap1"),
    pytest.param(_pt_mx([128]), _MI_F8, {"PrefetchAcrossPersistent": 1}, id="mx1d_pap_rap1"),
]


def _assert_pap_section_invariants(sec, label):
    """Verify PAP cold-load / tile-setup / bank-restore / GIR-fenced prefetch invariants."""
    lines = sec.splitlines()
    code = [l.split("//")[0].strip() for l in lines]

    # 1. PAP LDS bank restore runs before the primed skip merge.
    restore_idx = next(
        i for i, l in enumerate(code) if re.match(r"label_SkipPapBankRestore(_\d+)?:", l)
    )
    merge_idx = next(
        i for i, l in enumerate(code) if re.match(r"label_SK_PrefetchPrimedMerge(_\d+)?:", l)
    )
    assert restore_idx < merge_idx, f"{label}: SkipPapBankRestore must precede PrimedMerge"

    # 2. Cold chunk-0 tensor_load sits inside the primed skip branch; TILE_SETUP gr_increment
    #    sits after the merge so both primed and cold paths advance the descriptor.
    assert any(
        l.startswith("tensor_load_to_lds") for l in code[restore_idx:merge_idx]
    ), f"{label}: missing cold chunk-0 tensor_load before SK_PrefetchPrimedMerge"
    assert any(
        "mark gr_increment" in l for l in lines[merge_idx : merge_idx + 15]
    ), f"{label}: missing post-merge TILE_SETUP gr_increment"

    # 3. Next-tile PAP prefetch sits before PersistentSkipPrefetch with a GIR WAR fence and
    #    encodes its LDS bank into sgprPersistentPrefetchState.
    skip_pap_idx = next(
        i for i, l in enumerate(code) if re.match(r"label_PersistentSkipPrefetch(_\d+)?:", l)
    )
    assert merge_idx < skip_pap_idx, f"{label}: PrimedMerge must precede PersistentSkipPrefetch"
    pap_tail = lines[max(merge_idx, skip_pap_idx - 40) : skip_pap_idx]
    pap_tail_code = code[max(merge_idx, skip_pap_idx - 40) : skip_pap_idx]
    pap_tdm_rel = max(
        i for i, l in enumerate(pap_tail_code) if l.startswith("tensor_load_to_lds")
    )
    assert any(
        "GIR fence" in l and "WAR" in l for l in pap_tail[:pap_tdm_rel]
    ), f"{label}: missing GIR WAR fence before PAP prefetch tensor_load"
    assert any(
        "encode PAP LDS bank" in l for l in pap_tail
    ), f"{label}: missing PAP LDS bank save into sgprPersistentPrefetchState"


@pytest.mark.parametrize("pt, mi, extra", _PAP_PARITY_CASES)
def test_ulm1_pap_rap_matches_ulm0_and_preserves_invariants(env, pt, mi, extra):
    k0, s0 = _emit(env, pt, mi, extra, ulm=False)
    k1, s1 = _emit(env, pt, mi, extra, ulm=True)

    # 1. Resident K-tile count, LDS budget, and VGPR budget.
    assert k1["_RAPNumResidentKTiles"] == k0["_RAPNumResidentKTiles"]
    lds0 = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", s0).group(1))
    lds1 = int(re.search(r"\.amdhsa_group_segment_fixed_size\s+(\d+)", s1).group(1))
    assert lds1 == lds0
    vgprs1 = int(re.search(r"\.amdhsa_next_free_vgpr\s+(\d+)", s1).group(1))
    assert vgprs1 <= 1024

    fill0, reuse0 = _split_rap_sections(s0)
    fill1, reuse1 = _split_rap_sections(s1)
    f0, r0 = _dyn_counts(fill0), _dyn_counts(reuse0)
    f1, r1 = _dyn_counts(fill1), _dyn_counts(reuse1)

    # 2. Dynamic ds_load, v_wmma, and GL2 prefetch counts match ULM0 in both FILL and REUSE.
    assert f1["ds"] == f0["ds"] and r1["ds"] == r0["ds"]
    assert f1["wmma"] == f0["wmma"] and r1["wmma"] == r0["wmma"]
    assert f1["gl2"] == f0["gl2"] and r1["gl2"] == r0["gl2"]

    # 3. Clean disjoint CFG arms and barrier parity.
    fill1_code = [l.split("//")[0].strip() for l in fill1.splitlines()]
    first_tdm = next(i for i, l in enumerate(fill1_code) if l.startswith("tensor_load_to_lds"))
    assert any(
        l == "s_cbranch_scc0 label_RAP_IterN" for l in fill1_code[:first_tdm]
    ), "missing pre-TDM CFG edge into label_RAP_IterN"
    assert "s_branch label_RAP_StoreJoin" in fill1_code[first_tdm:]

    if extra.get("TDMFuse", 0) == 1:
        assert r1["tdm"] < f1["tdm"]
        assert r1["bar"] <= r0["bar"]
        # TDMFuse=1 reuse PAP prefetch must check both batch and M-tile before NULLing A,
        # and align dormant tdmAGroup0's LDS bank to active tdmBGroup0's bank.
        assert "sgprRAPResidentBatch" in reuse1 and "sgprRAPResidentMTile" in reuse1
        assert "RAP PAP: select active descriptor's LDS bank" in reuse1
    else:
        assert f1["tdm"] == f0["tdm"] and r1["tdm"] == r0["tdm"]
        # REUSE must never carry extra prologue barriers beyond FILL.
        assert r1["bar"] == f1["bar"]

    # 4. PAP cold-load, tile-setup, bank-restore, and GIR-fenced prefetch in both FILL and REUSE.
    assert "<GIR:" in fill1 and "<GIR:" in reuse1
    _assert_pap_section_invariants(fill1, "FILL")
    _assert_pap_section_invariants(reuse1, "REUSE")

    # 5. PersistentLoopClose drains ds_loads only (never waits on in-flight PAP tensor_load).
    close = s1[s1.index("label_PersistentLoopClose:") : s1.index("label_KernelEnd:")]
    close_code = [l.split("//")[0].strip() for l in close.splitlines()]
    back = next(i for i, l in enumerate(close_code) if "label_RAP_IterN" in l)
    before = close_code[:back]
    assert "s_wait_dscnt 0" in before
    assert not any(l.startswith("s_wait_tensorcnt") for l in before)
    assert before.index("s_wait_dscnt 0") < before.index("s_barrier_signal -1") < before.index(
        "s_barrier_wait -1"
    )

    # 6. Resident VGPR dataflow across FILL and REUSE.
    _assert_resident_dataflow(pt, extra, s1)


def _dials(**sides):
    return {name + side: value for side, values in sides.items()
            for name, value in zip(("PrefetchLocalRead", "VgprGroup", "VgprAlloc"), values)}


@pytest.mark.parametrize("pap", [0, 1], ids=["pap0", "pap1"])
@pytest.mark.parametrize("rap", [1, 2], ids=["rap1", "rap2"])
@pytest.mark.parametrize("pt, mi, extra", [
    pytest.param(_pt_mx(32), _MI_F8, {}, id="mxfp8"),
    pytest.param(_pt_bf16(), _MI_BF16, {"DepthU": 64, "AssertSummationElementMultiple": 64}, id="bf16"),
])
def test_vgpr_group_and_alloc_leave_the_resident_block_whole(env, pt, mi, extra, rap, pap):
    """The resident operand holds every k-tile, so its VgprGroup only changes how the block is cut
    and its VgprAlloc derives to the whole block. The other operand's ring follows both."""
    extra = {**extra, "ReuseAcrossPersistent": rap, "PrefetchAcrossPersistent": pap}
    resident, other = "AB" if rap == 1 else "BA"

    def emit(**sides):
        config = {**extra, **_dials(**sides)}
        kernel, source = _emit(env, pt, mi, config, ulm=True)
        registers = _assert_resident_dataflow(pt, config, source, same_schedule=False)
        return kernel["_RAPNumResidentKTiles"], *registers

    ktiles, block, ring = whole = emit()
    # (PrefetchLocalRead, VgprGroup, VgprAlloc)
    for dial in ((1, 1, -1), (1, 2, -1), (2, 2, -1), (4, 4, -1)):
        assert emit(**{resident: dial}) == whole, dial
    for dial, size in (((1, 2, 2), ring // 2), ((1, 1, 4), ring * 2), ((1, 2, 3), ring * 3 // 4)):
        assert emit(**{other: dial}) == (ktiles, block, size), dial
    assert emit(**{resident: (4, 4, -1), other: (4, 4, 5)}) == (ktiles, block, ring * 5 // 8)


@pytest.mark.parametrize("rap", [1, 2], ids=["rap1", "rap2"])
@pytest.mark.parametrize("pt, mi, extra", [
    pytest.param(_pt_mx(32), _MI_F8, {}, id="mxfp8"),
    pytest.param(_pt_bf16(), _MI_BF16, {"DepthU": 64, "AssertSummationElementMultiple": 64}, id="bf16"),
])
def test_rap_derives_resident_vgpr_alloc_and_rejects_a_conflict(env, capsys, pt, mi, extra, rap):
    """VgprAlloc{resident} derives to ring_period * R under VgprGroup and WmmaFactor and round-trips;
    a stated one that disagrees is rejected."""
    from tensilelite.Components.LocalRead import LocalReadMFMA
    from tensilelite.Components.LoopModel.Theta import thetaFromState
    from tensilelite.LoopModel import geometry
    from tensilelite.SolutionStructs.Naming import getSolutionNameFull

    iim, assembler = env
    asmCaps = iim[_ISA].asmCaps
    resident = "A" if rap == 1 else "B"

    def derive(overrides, valid=True):
        defaultSolution.clear()
        defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
        cfg = dict(_BASE_CFG)
        cfg["ProblemType"] = pt
        cfg["MatrixInstruction"] = mi
        cfg["UseLoopModel"] = True
        cfg.update(extra)
        cfg["ReuseAcrossPersistent"] = rap
        cfg.update(overrides)
        cfg.update(matrixInstructionToMIParameters(mi, _ISA, 32, pt, cfg["WorkGroup"], iim))
        sol = Solution(
            cfg, splitGSU=False, printSolutionRejectionReason=True,
            printIndexAssignmentInfo=False, isaInfoMap=iim, assembler=assembler,
        )
        assert sol["Valid"] == valid, overrides
        return sol

    def expected_va(sol):
        spans = {
            mxs: LocalReadMFMA.getMxsTileSpanInfo(sol._state, mxs, tile01, asmCaps)
            for mxs, tile01 in (("MXSA", 0), ("MXSB", 1))
            if sol["ProblemType"]["MXBlock" + mxs[-1]]
        }
        theta, _depths = thetaFromState(sol._state, {"asmCaps": asmCaps}, mxsSpans=spans)
        return geometry.ring_period(theta, theta.op(resident)) * sol["_RAPNumResidentKTiles"]

    factor_cases = [
        {},
        {"VgprGroup" + resident: 2},
        {"WmmaFactorM": 2},
        {"WmmaFactorN": 2},
        {"WmmaFactorK": 2},
        {"WmmaFactorM": 2, "WmmaFactorN": 2, "WmmaOuterOrder": 3},
        {"WmmaFactorM": 2, "WmmaFactorN": 2, "WmmaOuterOrder": 3, "VgprGroup" + resident: 2},
    ]
    for overrides in factor_cases:
        sol = derive(overrides)
        want = expected_va(sol)
        assert sol["VgprAlloc" + resident] == want, (overrides, sol["VgprAlloc" + resident], want)
        # Re-deriving from serialized public state must preserve VgprAlloc, HalfPLR and name.
        # Clear the flags the way LibraryIO does, or the constructor derives nothing.
        pub = {k: copy.deepcopy(v) for k, v in sol._state.items() if not k.startswith("_")}
        pub["AssignedDerivedParameters"] = False
        pub["AssignedProblemIndependentDerivedParameters"] = False
        rt = Solution(
            pub, splitGSU=False, printSolutionRejectionReason=True,
            printIndexAssignmentInfo=False, isaInfoMap=iim, assembler=assembler,
        )
        assert rt["Valid"], overrides
        assert rt["VgprAlloc" + resident] == want
        assert rt["HalfPLR"] == sol["HalfPLR"], overrides
        assert rt["PrefetchLocalRead"] == sol["PrefetchLocalRead"], overrides
        assert getSolutionNameFull(rt._state, False) == getSolutionNameFull(sol._state, False)

    # A stated resident VgprAlloc is the reuse size or a conflict; it is never replaced.
    for group in (1, 2):
        dials = {"VgprGroup" + resident: group}
        size = derive(dials)["VgprAlloc" + resident]
        # Stating the full size is the same kernel as deriving it: both hold everything, CLR=1.
        auto, stated = derive(dials), derive({**dials, "VgprAlloc" + resident: size})
        assert stated["VgprAlloc" + resident] == size
        assert auto["ClusterLocalRead" + resident] == stated["ClusterLocalRead" + resident] == 1
        assert getSolutionNameFull(auto._state, False) == getSolutionNameFull(stated._state, False)
        for va in {1, 2, 3, 4, 8, size - 1, size + 1} - {size}:
            capsys.readouterr()
            derive({**dials, "VgprAlloc" + resident: va}, valid=False)
            assert "VgprAlloc%s=%d; got %d" % (resident, size, va) in capsys.readouterr().out

    # The kernel-wide scalar may be 0 for the streamed operand; the resident one is still 1.
    assert derive({"ClusterLocalRead": 0})["ClusterLocalRead" + resident] == 1
    capsys.readouterr()
    derive({"ClusterLocalRead" + resident: 0}, valid=False)
    assert "ClusterLocalRead%s=1; got 0" % resident in capsys.readouterr().out

    # RAP does not alter PrefetchLocalRead: solution_dials sets the scalar to max(PLRA, PLRB).
    for side in "AB":
        for plr in (1, 2):
            sol = derive({"PrefetchLocalRead": 1, "VgprGroup" + side: 2, "PrefetchLocalRead" + side: plr})
            assert (sol["PrefetchLocalRead"], sol["PrefetchLocalRead" + side]) == (max(1, plr), plr)

    # HalfPLR and the equivalent (VG=2, PLR=2k, VA=2k+1) dials are both rejected under RAP.
    for half in (1, 2, 3):
        capsys.readouterr()
        derive({"HalfPLR": half}, valid=False)
        assert "ReuseAcrossPersistent does not support HalfPLR" in capsys.readouterr().out, half
    for side in "AB":
        capsys.readouterr()
        derive({"PrefetchLocalRead" + side: 2, "VgprGroup" + side: 2, "VgprAlloc" + side: 3}, valid=False)
        assert "ReuseAcrossPersistent does not support HalfPLR" in capsys.readouterr().out, side
