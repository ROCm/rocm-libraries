# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DirectStoreEpilogue: a guarded lean bf16 store ahead of the generic post-loop epilogue.

Covers the runtime-term helper, the validation limits, the kernel name, the emitted guard and arm on
the four target MXFP8 gfx950 configs, and that a kernel without the parameter is unchanged.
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
  assert terms  # every other feature still contributes


def test_terms_unfused_activation_has_no_activation_term():
  kernel = _termsKernel()
  kernel["ActivationFused"] = False
  assert "ActivationType" not in _terms(kernel)


def test_terms_scale_ab_adds_both_pointers():
  terms = _terms(_termsKernel())
  assert terms[-2:] == ["AddressScaleA", "AddressScaleB"]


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
  assert "set DirectStoreEpilogue=False" in capsys.readouterr().out + str(s.get("Valid", ""))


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
# Codegen on the four target configs.
# ---------------------------------------------------------------------------

_GP = {"SyncsPerBenchmark": 0, "NumElementsToValidate": -1, "MinimumRequiredVersion": "5.0.0",
       "PrintLevel": 1, "Device": 0, "CMakeBuildType": "Release", "KernelTime": True,
       "MaxWorkspaceSize": 13421772800, "DataInitTypeA": 3, "DataInitTypeB": 3, "DataInitTypeC": 0,
       "DataInitTypeAlpha": 1, "DataInitTypeBeta": 0, "DataInitTypeBias": 3,
       "DataInitTypeScaleAlphaVec": 3, "DataInitTypeMXSA": 3, "DataInitTypeMXSB": 3,
       "MXScaleFormat": 1, "BoundsCheck": 0, "KeepBuildTmp": False, "RotatingBufferSize": 0,
       "CpuThreads": 1}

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

# name: (problem overrides, MatrixInstruction, DepthU, PGR, PLR, WorkGroup, extra forks)
_CONFIGS = {
  "mt16x16x1024_pgr1": ({}, [16, 16, 128, 1, 1, 1, 1, 1, 1], 1024, 1, 1, [16, 4, 1], {}),
  "mt16x16x512_pgr3_swizzled": ({"SwizzleTensorA": True}, [16, 16, 128, 1, 1, 1, 1, 1, 1], 512, 3, 2,
                                [16, 4, 1], {}),
  "mt32x16x256_pgr3_ntd4": ({}, [16, 16, 128, 1, 1, 2, 1, 1, 1], 256, 3, 1, [16, 4, 1],
                            {"NonTemporalD": 4}),
  "mt32x32x1024_4w_1020": ({"MXBlockA": [32, 32]}, [16, 16, 128, 1, 1, 1, 1, 2, 2], 1024, 1, 2,
                           [64, 4, 1], {}),
}


def _config(name, directStore):
  problem, mi, depthU, pgr, plr, wg, extra = _CONFIGS[name]
  forks = [{"MatrixInstruction": [mi]}, {"DepthU": [depthU]}, {"PrefetchGlobalRead": [pgr]},
           {"PrefetchLocalRead": [plr]}, {"WorkGroup": [wg]}] + deepcopy(_FIXED_FORKS)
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


@pytest.fixture(params=list(_CONFIGS))
def configName(request):
  return request.param


def _arm(src):
  """The text between the guard and the DirectStoreEnd join."""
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


def test_direct_arm_is_shorter_than_the_generic_tail(tmp_path_factory, configName):
  _, src = _emit(tmp_path_factory, configName, True)
  count = lambda text: len(re.findall(r"^\s*[sv]_\w+|^\s*buffer_\w+", text, re.M))
  tail = src[src.index("label_GenericEpilogue:"):src.index("label_DirectStoreEnd:")]
  assert count(_arm(src)) < count(tail)


def test_on_kernel_assembles(tmp_path_factory, configName):
  base, src = _emit(tmp_path_factory, configName, True)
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


def test_on_kernel_gets_its_own_name(tmp_path_factory):
  name = "mt16x16x1024_pgr1"
  on, _ = _emit(tmp_path_factory, name, True)
  off, _ = _emit(tmp_path_factory, name, None)
  assert on != off
