# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectStoreEpilogue: a guarded lean bf16 store ahead of the generic post-loop epilogue.

Covers the runtime-term helper, the validation limits, the kernel name, the emitted guard and arm on
the seven target MXFP8 gfx950 configs, and that a kernel without the parameter is unchanged.
"""

import re
from copy import deepcopy
from types import SimpleNamespace

import pytest
import yaml

from config_harness import assert_assembles, emit_kernels_from_config

from tensilelite.Activation import ActivationType
from tensilelite.Common import DataDirection
from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.KernelWriterAssembly import KernelWriterAssembly
from tensilelite.SolutionStructs.Naming import getKernelNameMin
from tensilelite.SolutionStructs.Solution import Solution

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Terms helper.
# ---------------------------------------------------------------------------

def _termsKernel(**problem):
  pt = {"UseBeta": True, "UseScaleAlphaVec": 1, "UseScaleAB": "Scalar",
        "ActivationType": ActivationType("hipblaslt_all")}
  pt.update(problem)
  return {"ProblemType": pt, "ActivationFused": True}


def _terms(kernel, useBias=DataDirection.READ):
  writer = SimpleNamespace(states=SimpleNamespace(useBias=useBias))
  return KernelWriterAssembly.directStoreEpilogueTerms(writer, kernel)


def test_terms_all_features():
  assert _terms(_termsKernel()) == ["Beta", "AddressBias", "AddressScaleAlphaVec", "ActivationType",
                                    "AddressScaleA", "AddressScaleB"]


@pytest.mark.parametrize("problem, useBias, absent", [
  ({"UseBeta": False}, DataDirection.READ, "Beta"),
  ({}, DataDirection.NONE, "AddressBias"),
  ({"UseScaleAlphaVec": 0}, DataDirection.READ, "AddressScaleAlphaVec"),
  ({"ActivationType": ActivationType("none")}, DataDirection.READ, "ActivationType"),
  ({"UseScaleAB": ""}, DataDirection.READ, "AddressScaleA"),
])
def test_terms_follow_the_features_present(problem, useBias, absent):
  terms = _terms(_termsKernel(**problem), useBias)
  assert absent not in terms


def test_terms_unfused_activation_has_no_activation_term():
  kernel = _termsKernel()
  kernel["ActivationFused"] = False
  assert "ActivationType" not in _terms(kernel)


# ---------------------------------------------------------------------------
# Validation.
# ---------------------------------------------------------------------------

def _state(**over):
  pt = {"DataTypeA": DataType("float8"), "DataTypeB": DataType("float8"),
        "DestDataType": DataType("bfloat16"), "ComputeDataType": DataType("float"),
        "HighPrecisionAccumulate": True, "MXBlockA": 32, "MXBlockB": 32,
        "UseScaleAB": "", "UseScaleAlphaVec": 0, "ActivationType": ActivationType("hipblaslt_all")}
  pt.update(over.pop("ProblemType", {}))
  s = {"ISA": (9, 5, 0), "UseSubtileImpl": True, "WavefrontSize": 64, "GlobalSplitU": 0,
       "_GlobalAccumulation": None, "BufferStore": True, "LocalSplitU": 1, "StoreRemapVectorWidth": 0,
       "PostLoopStoreInNll": False, "ActivationFused": True, "StreamK": 0,
       "TileProcessingStrategy": "DataParallel", "ProblemType": pt}
  s.update(over)
  return s


def test_validation_accepts_the_baseline():
  assert Solution.directStoreEpilogueUnmet(_state()) == []


@pytest.mark.parametrize("name, over, needle", [
  ("not subtile", dict(UseSubtileImpl=False), "UseSubtileImpl"),
  ("not gfx950", dict(ISA=(9, 4, 2)), "gfx950"),
  ("PLSIN on", dict(PostLoopStoreInNll=True), "PostLoopStoreInNll"),
  ("GSU 1", dict(GlobalSplitU=1), "GlobalSplitU=0"),
  ("StreamK", dict(StreamK=3, TileProcessingStrategy="StreamK"), "StreamK"),
  ("fp32 D", dict(ProblemType={"DestDataType": DataType("float")}), "bf16 D"),
  ("bf16 inputs", dict(ProblemType={"DataTypeA": DataType("bfloat16"),
                                    "DataTypeB": DataType("bfloat16")}), "MXFP8"),
  ("fixed activation", dict(ProblemType={"ActivationType": ActivationType("relu")}), "ActivationType"),
  ("gradient", dict(ProblemType={"Gradient": True}), "Gradient"),
  ("vector scaleAB", dict(ProblemType={"UseScaleAB": "Vector"}), "Vector"),
])
def test_validation_rejects(name, over, needle):
  unmet = Solution.directStoreEpilogueUnmet(_state(**over))
  assert unmet and any(needle in u for u in unmet), unmet


def test_assign_is_a_noop_when_off():
  s = _state(UseSubtileImpl=False, DirectStoreEpilogue=False)
  assert Solution.assignDirectStoreEpilogue(s, False)


def test_assign_rejects_with_actionable_message(capsys):
  s = _state(UseSubtileImpl=False, DirectStoreEpilogue=True)
  assert not Solution.assignDirectStoreEpilogue(s, True)
  assert "set DirectStoreEpilogue=False" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Naming.
# ---------------------------------------------------------------------------

def _namedKernel(**over):
  kernel = deepcopy(defaultSolution)
  kernel["ProblemType"] = {
      "OperationIdentifier": "Cijk_Alik_Bljk", "DataType": DataType("float8"),
      "DataTypeA": DataType("float8"), "DataTypeB": DataType("float8"),
      "DestDataType": DataType("bfloat16"), "ComputeDataType": 0, "MXBlockA": 32, "MXBlockB": 32,
      "TransposeA": True, "TransposeB": False, "GroupedGemm": False, "UseBeta": False, "UseBias": 0}
  kernel.update(AssignedDerivedParameters=True, PostLoopStoreInNll=False, UseSubtileImpl=True,
                MacroTile0=16, MacroTile1=16, DepthU=1024, MatrixInstM=16, MatrixInstN=16, MatrixInstB=1,
                MatrixInstruction=[16, 16, 128, 1], MIWaveTile=[1, 1], WorkGroup=[16, 4, 1],
                NumThreads=64, ISA=(9, 5, 0))
  kernel.update(over)
  return kernel


def test_name_marks_only_the_enabled_kernel():
  on = getKernelNameMin(_namedKernel(DirectStoreEpilogue=True), False)
  off = getKernelNameMin(_namedKernel(DirectStoreEpilogue=False), False)
  assert "DSE1" in on
  assert "DSE" not in off


def test_name_off_equals_absent():
  absent = _namedKernel()
  absent.pop("DirectStoreEpilogue", None)
  assert getKernelNameMin(absent, False) == getKernelNameMin(_namedKernel(DirectStoreEpilogue=False), False)


# ---------------------------------------------------------------------------
# Codegen on the seven target configs.
# ---------------------------------------------------------------------------

# Mirrors the GlobalParameters of the subtile_mxfp8_direct_store*.yaml files.
_GP = {"SyncsPerBenchmark": 0, "NumElementsToValidate": -1, "MinimumRequiredVersion": "5.0.0",
       "PrintLevel": 1, "Device": 0, "CMakeBuildType": "Release", "KernelTime": True,
       "MaxWorkspaceSize": 13421772800, "DataInitTypeA": 3, "DataInitTypeB": 3, "DataInitTypeC": 0,
       "DataInitTypeAlpha": 1, "DataInitTypeBeta": 0, "DataInitTypeBias": 3,
       "DataInitTypeScaleAlphaVec": 3, "DataInitTypeMXSA": 3, "DataInitTypeMXSB": 3,
       "MXScaleFormat": 1, "BoundsCheck": 0, "KeepBuildTmp": False, "RotatingBufferSize": 0,
       "CpuThreads": 1}

# Mirrors the shipped-shape ProblemType of the subtile_mxfp8_direct_store_full.yaml file.
_PROBLEM = {"OperationType": "GEMM", "DataType": "F8", "DestDataType": "b", "ComputeDataType": "s",
            "HighPrecisionAccumulate": True, "MXBlockA": 32, "MXBlockB": 32, "TransposeA": True,
            "TransposeB": False, "UseBeta": True, "Batched": True, "UseBias": 1,
            "BiasDataTypeList": ["s", "b"], "Activation": True, "ActivationType": "hipblaslt_all",
            "UseScaleAB": "Scalar", "UseScaleAlphaVec": 1, "SupportUserArgs": True}

_FIXED_FORKS = [{"AssertSummationElementMultiple": [32]}, {"AssertFree0ElementMultiple": [1]},
                {"GlobalReadVectorWidthA": [16]}, {"GlobalReadVectorWidthB": [16]},
                {"GlobalSplitU": [0]}, {"MXLoadInst": ["BufferLoad"]}, {"StaggerU": [0]},
                {"StoreVectorWidth": [4]}, {"TileProcessingStrategy": ["DataParallel"]},
                {"WorkAssignment": ["StaticGrid"]}, {"TransposeLDS": [1]}, {"UseSubtileImpl": [True]},
                {"VectorWidthA": [1]}, {"VectorWidthB": [1]}, {"WorkGroupMapping": [1]},
                {"WorkGroupMappingXCC": [1]}]

# name: (problem overrides, MatrixInstruction, DepthU, PGR, PLR, WorkGroup, extra forks).
_CONFIGS = {
  "mt16x16x1024_pgr1": ({}, [16, 16, 128, 1, 1, 1, 1, 1, 1], 1024, 1, 1, [16, 4, 1], {}),
  "mt16x16x512_pgr3_swizzled": ({"SwizzleTensorA": True}, [16, 16, 128, 1, 1, 1, 1, 1, 1], 512, 3, 2,
                                [16, 4, 1], {}),
  "mt32x16x256_pgr3_ntd4": ({}, [16, 16, 128, 1, 1, 2, 1, 1, 1], 256, 3, 1, [16, 4, 1],
                            {"NonTemporalD": 4}),
  "mt32x32x1024_4w": ({}, [16, 16, 128, 1, 1, 1, 1, 2, 2], 1024, 1, 2, [64, 4, 1], {}),
  "mt32x32x1024_4w_1020": ({"MXBlockA": [32, 32]}, [16, 16, 128, 1, 1, 1, 1, 2, 2], 1024, 1, 2,
                           [64, 4, 1], {}),
  "mt48x16x256_nonpow2": ({}, [16, 16, 128, 1, 1, 3, 1, 1, 1], 256, 3, 1, [16, 4, 1], {}),
  "mt96x32x256_4w": ({}, [16, 16, 128, 1, 1, 3, 1, 2, 2], 256, 3, 1, [64, 4, 1], {}),
  "mt256x256x256_4w": ({}, [16, 16, 128, 1, 1, 8, 8, 2, 2], 256, 1, 1, [64, 4, 1], {}),
  # No shipped or YAML solution combines the two, so this is its only coverage.
  "mt32x32x256_pgr2_dtva": ({"SwizzleTensorA": True}, [16, 16, 128, 1, 1, 1, 1, 2, 2], 256, 2, 1,
                            [64, 4, 1], {"DirectToVgprA": True, "DirectToLds": 1, "PostLoopStoreInNll": False,
                                         "AssertSummationElementMultiple": 128,
                                         "AssertFree0ElementMultiple": 16}),
}
_DTVA_CONFIG = "mt32x32x256_pgr2_dtva"


def _config(name, directStore):
  problem, mi, depthU, pgr, plr, wg, extra = _CONFIGS[name]
  # An extra fork replaces the fixed fork of the same name.
  forks = [{"MatrixInstruction": [mi]}, {"DepthU": [depthU]}, {"PrefetchGlobalRead": [pgr]},
           {"PrefetchLocalRead": [plr]}, {"WorkGroup": [wg]}]
  forks += [fork for fork in deepcopy(_FIXED_FORKS) if next(iter(fork)) not in extra]
  forks += [{k: [v]} for k, v in extra.items()]
  if directStore is not None:
    forks.append({"DirectStoreEpilogue": [directStore]})
  pt = dict(_PROBLEM, **problem)
  return {"GlobalParameters": _GP, "BenchmarkProblems": [[pt, {
      "InitialSolutionParameters": None, "BenchmarkCommonParameters": [{"KernelLanguage": ["Assembly"]}],
      "ForkParameters": forks, "BenchmarkJoinParameters": None,
      "BenchmarkFinalParameters": [{"ProblemSizes": [{"Exact": [1152, 128, 1, 5120]}]},
                                   {"BiasTypeArgs": ["s", "b"]},
                                   {"ActivationArgs": [[{"Enum": "none"}]]}]}]]}


_cache = {}


def _emit(tmp_path_factory, name, directStore):
  key = (name, directStore)
  if key in _cache:
    return _cache[key]
  path = tmp_path_factory.mktemp("dse") / "k.yaml"
  path.write_text(yaml.safe_dump(_config(name, directStore)))
  results = emit_kernels_from_config(str(path), limit=1, arch="gfx950")
  assert results, "the config must produce a kernel"
  base, src, err = results[0]
  assert err == 0
  _cache[key] = (base, src)
  return _cache[key]


@pytest.fixture(params=[name for name in _CONFIGS if name != _DTVA_CONFIG])
def configName(request):
  return request.param


def _arm(src):
  """The direct arm: from its first comment up to the generic epilogue label."""
  start = src.index("DirectStoreEpilogue: lean D store")
  return src[start:src.index("label_GenericEpilogue:")]


def test_guard_and_labels(tmp_path_factory, configName):
  _, src = _emit(tmp_path_factory, configName, True)
  guard = src[src.index("DirectStoreEpilogue guard"):src.index("DirectStoreEpilogue: lean D store")]
  for needle in ("s_cmpk_eq_u32 s[sgprBeta], 0", "AddressBias == 0", "AddressScaleAlphaVec == 0",
                 "s_cmpk_eq_u32 s[sgprActivationType], 0", "AddressScaleA == 0", "AddressScaleB == 0",
                 "full tile in M", "full tile in N", "label_GenericEpilogue"):
    assert needle in guard, needle
  assert src.count("label_GenericEpilogue:") == 1
  assert src.count("label_DirectStoreEnd:") == 1


def test_generic_epilogue_is_still_emitted(tmp_path_factory, configName):
  _, src = _emit(tmp_path_factory, configName, True)
  tail = src[src.index("label_GenericEpilogue:"):src.index("label_DirectStoreEnd:")]
  assert "activationType == 3" in tail
  assert "Beta == 0" in tail


def test_direct_arm_has_no_bias_lds_or_activation(tmp_path_factory, configName):
  _, src = _emit(tmp_path_factory, configName, True)
  arm = _arm(src)
  assert "buffer_store" in arm
  for banned in ("sgprActivationType", "sgprAddressBias", "sgprAddressScaleAlphaVec", "ds_write",
                 "ds_read", "buffer_load"):
    assert banned not in arm, banned


# Branch targets of the bounds checks the guard proves dead: align8 masks, paired-store fallbacks and
# quick exits. The labels themselves may still be placed, as in the fused full-tile store.
_BOUNDS_NEEDLES = ("label_align8", "label_subtile_scalar_fallback", "label_subtile_all_stores_end",
                   "label_subtile_skip_store")


def test_direct_arm_has_no_bounds_checks(tmp_path_factory, configName):
  _, src = _emit(tmp_path_factory, configName, True)
  arm = _arm(src)
  assert "buffer_store" in arm
  for banned in _BOUNDS_NEEDLES:
    assert not re.search(r"^\s*s_\w*branch\w*\s+.*%s" % banned, arm, re.M), banned
  for banned in ("SubtileMGuard", "SubtileNGuard"):
    assert banned not in arm, banned


def test_arm_adds_no_bounds_checks_to_the_kernel(tmp_path_factory, configName):
  # The arm hands the writer back unchanged, so the whole kernel carries exactly the bounds checks of
  # the same kernel without the parameter: all of them are in the generic epilogue.
  _, on = _emit(tmp_path_factory, configName, True)
  _, off = _emit(tmp_path_factory, configName, None)
  for needle in ("SubtileMGuard", "SubtileNGuard", "label_subtile_scalar_fallback", "label_align8"):
    assert on.count(needle) == off.count(needle), needle


def test_on_kernel_assembles(tmp_path_factory, configName):
  base, src = _emit(tmp_path_factory, configName, True)
  assert_assembles(src, base)


def test_direct_to_vgpr_a_kernel_keeps_the_direct_arm_and_assembles(tmp_path_factory):
  base, src = _emit(tmp_path_factory, _DTVA_CONFIG, True)
  assert "_DTVA1_" in src and "_DSE1_" in src
  assert src.count("label_GenericEpilogue:") == 1
  assert src.count("label_DirectStoreEnd:") == 1
  assert "buffer_store" in _arm(src)
  assert_assembles(src, base)


# ---------------------------------------------------------------------------
# Default off.
# ---------------------------------------------------------------------------

def test_explicit_false_equals_absent(tmp_path_factory):
  name = "mt16x16x1024_pgr1"
  assert _emit(tmp_path_factory, name, False) == _emit(tmp_path_factory, name, None)


def test_off_kernel_has_no_direct_arm(tmp_path_factory, configName):
  base, src = _emit(tmp_path_factory, configName, None)
  assert "DSE" not in base
  for needle in ("DirectStore", "GenericEpilogue", "lean D store"):
    assert needle not in src, needle


# ---------------------------------------------------------------------------
# Guard wait.
# ---------------------------------------------------------------------------

def test_guard_waits_for_the_kernargs_it_reads(tmp_path_factory, configName):
  # The epilogue kernargs are loaded lazily; reading them before the wait sees stale registers.
  _, src = _emit(tmp_path_factory, configName, True)
  guard = src[src.index("DirectStoreEpilogue guard"):src.index("DirectStoreEpilogue: lean D store")]
  wait = next(line for line in guard.splitlines() if "wait for the epilogue kern args the guard reads" in line)
  assert wait.startswith("s_waitcnt lgkmcnt(0)")
  assert guard.index(wait) < guard.index("s_cmpk_eq_u32 s[sgprBeta], 0")
