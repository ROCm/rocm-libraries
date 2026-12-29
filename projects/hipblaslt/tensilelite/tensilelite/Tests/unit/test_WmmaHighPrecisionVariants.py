# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""FAST_ACCUM variants: Default, FlipNegate and DoubleStep logic files of the 8-bit float types."""
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from rocisa.enum import DataTypeEnum

from logic_corpus import needs_logic_corpus, require_logic_file
from tensilelite import WmmaHighPrecisionVariants as variants
from tensilelite.Common.DataType import DataType
from tensilelite.Contractions import ProblemPredicate, Solution

GFX1250 = "gfx1250"


def problemType(a, b, sparse=0):
  def dataType(is8bit):
    return SimpleNamespace(is8bitFloat=lambda: is8bit)
  return {"DataTypeA": dataType(a), "DataTypeB": dataType(b), "Sparse": sparse}


@pytest.mark.parametrize("a,b,architecture,expected", [
  (True, True, GFX1250, True),
  (True, False, GFX1250, False),   # F8 x F4
  (False, True, GFX1250, False),
  (True, True, "gfx1250:xnack+", True),
  (True, True, "gfx1250-strict", False),   # gets only the Default kernels
  (True, True, "gfx950", False),
])
def test_only_gfx1250_with_two_8bit_operands(a, b, architecture, expected):
  assert variants.hasVariants(problemType(a, b), architecture) == expected


def test_types_with_variants_match_the_host_library():
  table = (Path(__file__).parent / "test_data" / "fast_accum_variant_types.inc").read_text()
  rows = re.findall(r"^FAST_ACCUM_TYPES\((\w+), (\w+), (\w+), (true|false)\)$", table, re.M)
  assert len(rows) == table.count("\nFAST_ACCUM_TYPES(") > 0
  for device, a, b, expected in rows:
    types = {"DataTypeA": DataType(getattr(DataTypeEnum, a).value), "DataTypeB": DataType(getattr(DataTypeEnum, b).value)}
    for sparse in (0, 1):
      assert variants.hasVariants({**types, "Sparse": sparse}, device) == (expected == "true" and not sparse), (device, a, b)


def test_default_library_keeps_its_file_name():
  assert [variants.placeholderSuffix(v) for v in (None, 0, "FlipNegate", "DoubleStep")] == ["", "", "_WHPFN", "_WHPDS"]


@pytest.mark.parametrize("name,values,defaults,expected", [
  ("f.yaml", [{}, {}], None, 0),
  ("f_WHPFN.yaml", [{"WmmaHiPrec": "FlipNegate"}] * 2, None, "FlipNegate"),
  ("f_WHPDS.yaml", [{}, {}], {"WmmaHiPrec": "DoubleStep"}, "DoubleStep"),
])
def test_the_file_states_its_variant(name, values, defaults, expected):
  assert variants.fileVariant(values, defaults, name) == expected


@pytest.mark.parametrize("name,values,message", [
  ("f_WHPFN.yaml", [{"WmmaHiPrec": "FlipNegate"}, {}], "must share one"),
  ("f_WHPX.yaml", [{"WmmaHiPrec": "X"}], "no FAST_ACCUM setting"),
  ("f.yaml", [{"WmmaHiPrec": "FlipNegate"}], "must end in _WHPFN"),
  ("f_WHPFN.yaml", [{"WmmaHiPrec": "DoubleStep"}], "must end in _WHPDS"),
  ("f_WHPFN.yaml", [{}], "must not end in"),    # would join the Default library
])
def test_a_file_with_an_unclear_variant_stops_the_build(name, values, message):
  with pytest.raises(ValueError, match=message):
    variants.fileVariant(values, None, name)


@pytest.mark.parametrize("architecture,typeB", [("gfx1250-strict", "Float8"), (GFX1250, "Float4")])
@pytest.mark.parametrize("name,solutions,defaults,message", [
  ("f.yaml", [{}], None, None),
  ("f.yaml", [{"WmmaHiPrec": 0}], {"WmmaHiPrec": 0}, None),
  ("f_WHPFN.yaml", [{}], None, "is named _WHPFN"),
  ("f.yaml", [{}, {"WmmaHiPrec": "FlipNegate"}], None, "holds WmmaHiPrec"),
  ("f.yaml", [{}], {"WmmaHiPrec": "DoubleStep"}, "holds WmmaHiPrec"),
])
def test_a_type_without_variants_refuses_precise_kernels(architecture, typeB, name, solutions, defaults, message):
  from tensilelite import LibraryIO
  f8, scale = DataTypeEnum.Float8.value, DataTypeEnum.E8.value
  b = getattr(DataTypeEnum, typeB).value
  data = {"ArchitectureName": architecture, "Solutions": solutions, "DefaultSolution": defaults,
          "ProblemType": {"OperationType": "GEMM", "HighPrecisionAccumulate": True,
                          "DataType": f8, "DataTypeA": f8, "DataTypeB": b, "MacDataTypeA": f8, "MacDataTypeB": b,
                          "DestDataType": DataTypeEnum.Float.value, "ComputeDataType": DataTypeEnum.Float.value,
                          "DataTypeMXSA": scale, "DataTypeMXSB": scale, "MXBlockA": 32, "MXBlockB": 32}}
  if message is None:
    assert LibraryIO.fastAccumVariant(data, name) is None
  else:
    with pytest.raises(ValueError, match=message):
      LibraryIO.fastAccumVariant(data, name)


def test_a_variant_kernel_without_its_tag_stops_the_build():
  variants.checkKernelName("Cijk_kernel_WHPFN", "FlipNegate", "f.yaml")
  with pytest.raises(ValueError, match="_WHPFN"):
    variants.checkKernelName("Cijk_kernel", "FlipNegate", "f.yaml")


@pytest.mark.parametrize("present,missing", [
  ((), ["f_WHPFN.yaml", "f_WHPDS.yaml"]), (("f_WHPFN.yaml",), ["f_WHPDS.yaml"]), (("f_WHPFN.yaml", "f_WHPDS.yaml"), []),
])
def test_missing_variant_files_are_reported(tmp_path, present, missing):
  from tensilelite.logic.valid_corpus_consistency import find_missing_fast_accum_variants
  header = "- {MinimumRequiredVersion: 5.0.0}\n- gfx1250\n- gfx1250\n- [Device 73f0]\n- {DataType: 15, DataTypeA: 15, DataTypeB: %d}\n- []\n"
  files = []
  for name, typeB in [("f.yaml", 15), ("f4.yaml", 4)] + [(n, 15) for n in present]:
    files.append(tmp_path / name)
    files[-1].write_text(header % typeB)
  found = find_missing_fast_accum_variants(files, tmp_path)
  assert len(found) == bool(missing)
  assert all(n in found[0] for n in missing)


def test_a0_files_need_no_variant_files(tmp_path):
  from tensilelite.logic.valid_corpus_consistency import find_missing_fast_accum_variants
  path = tmp_path / "f.yaml"
  path.write_text("- {MinimumRequiredVersion: 5.0.0}\n- gfx1250-strict\n- gfx1250-strict\n- [Device 73f0]\n"
                  "- {DataType: 15, DataTypeA: 15, DataTypeB: 15}\n- []\n")
  assert find_missing_fast_accum_variants([path], tmp_path) == []


@needs_logic_corpus
@pytest.mark.parametrize("architecture,expected", [("gfx1250", 0), ("gfx1250-strict", None)])
def test_default_files_are_restricted_only_where_variants_exist(architecture, expected):
  # A restricted Default library refuses FAST_ACCUM 0, so gfx1250-strict would find no kernel for it.
  from tensilelite import LibraryIO
  path = require_logic_file(
    f"{architecture}/{architecture}/GridBased/{architecture}_Cijk_Alik_Bljk_F8HS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs.yaml")
  assert LibraryIO.fastAccumVariant(LibraryIO.read(str(path), True), str(path)) == expected


def test_a_variant_file_without_its_default_is_reported(tmp_path):
  from tensilelite.logic.valid_corpus_consistency import find_missing_fast_accum_variants
  orphan = tmp_path / "f_WHPFN.yaml"
  orphan.write_text("")
  found = find_missing_fast_accum_variants([orphan], tmp_path)
  assert len(found) == 1 and "f_WHPFN.yaml needs f.yaml" in found[0]


@needs_logic_corpus
@pytest.mark.parametrize("strategy", ["None", "StreamK"])
def test_every_variant_builds_with_and_without_streamk(strategy):
  import copy
  from tensilelite import LibraryIO
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.Common.Capabilities import makeIsaInfoMap
  from tensilelite.SolutionStructs.Solution import Solution as SolutionState
  from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
  from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

  path = str(require_logic_file(
    "gfx1250/gfx1250/GridBased/gfx1250_Cijk_Alik_Bljk_F8HS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs_WHPFN.yaml"))
  cxx = validateToolchain("amdclang++")
  assembler = makeAssemblyToolchain(cxx, validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER), "default").assembler
  info = makeIsaInfoMap([gfxToIsa("gfx1250")], cxx)
  parsed = LibraryIO.parseLibraryLogicData(
    LibraryIO.read(path, True), path, assembler, False, False, False, info, True, "FlipNegate")
  base = LibraryIO.LibraryLogic._make(parsed).solutions[0]

  valid = {}
  for variant in variants.VARIANTS:
    state = copy.deepcopy(dict(base._state))
    state.update(WmmaHiPrec=variant, TileProcessingStrategy=strategy, WorkAssignment="StaticGrid",
                 _PersistentLoop=strategy == "StreamK",
                 AssignedProblemIndependentDerivedParameters=False, AssignedDerivedParameters=False)
    valid[variant] = SolutionState(
      state, False, False, False, assembler, info, "", raiseProblemTypeOnTypeMismatch=False)["Valid"]
  assert all(valid.values()), valid


def test_solution_carries_the_variant_predicate():
  solution = Solution()
  solution.problemPredicate = ProblemPredicate.And([ProblemPredicate("CEqualsD"), ProblemPredicate("BetaZero")])
  solution.sizeMapping = SimpleNamespace(wmmaHighPrecisionVariant=None)
  solution.restrictToWmmaHighPrecisionVariant(variants.libraryValue("DoubleStep"))
  added = solution.problemPredicate.value[-1]
  assert (added.tag, added.value) == ("WmmaHighPrecisionVariantEqual", 2)
  assert len(solution.problemPredicate.value) == 3
  assert solution.sizeMapping.wmmaHighPrecisionVariant == 2


@needs_logic_corpus
@pytest.mark.parametrize("name,variant", [
  ("F8HS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs", 0),
  ("F8HS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs_WHPFN", "FlipNegate"),
  ("F8HS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs_WHPDS", "DoubleStep"),
  ("B8HS_BH_Bias_HA_S_SAB_SAV_UserArgs_WHPFN", "FlipNegate"),
  ("F8F4SS_MXAE8B32_MXBE8B32_BH_Bias_HA_S_UserArgs", None),
])
def test_logic_file_builds_the_library_of_its_variant(name, variant):
  from tensilelite.Common.Architectures import gfxToIsa
  from tensilelite.Common.Capabilities import makeIsaInfoMap
  from tensilelite.create_library.run import _parseLogicFileForLibrary
  from tensilelite.Toolchain.Assembly import makeAssemblyToolchain
  from tensilelite.Toolchain.Validators import ToolchainDefaults, validateToolchain

  path = require_logic_file(f"gfx1250/gfx1250/GridBased/gfx1250_Cijk_Alik_Bljk_{name}.yaml")
  cxx = validateToolchain("amdclang++")
  assembler = makeAssemblyToolchain(cxx, validateToolchain(ToolchainDefaults.OFFLOAD_BUNDLER), "default").assembler
  info = makeIsaInfoMap([gfxToIsa("gfx1250")], cxx)
  args = (str(path), assembler, False, False, False, info, True)

  expected = None if variant is None else variants.libraryValue(variant)
  for libraryName, library in _parseLogicFileForLibrary(True, *args).library.lazyLibraries.items():
    assert ("_WHP" in libraryName) == bool(variant)
    assert variants.placeholderSuffix(variant) in libraryName
    for solution in library.solutions.values():
      assert solution.sizeMapping.wmmaHighPrecisionVariant == expected

  # Without variants only the Default file is built, for every request.
  only = _parseLogicFileForLibrary(False, *args)
  assert (only is None) == bool(variant)
  if only:
    assert all(s.sizeMapping.wmmaHighPrecisionVariant is None
               for l in only.library.lazyLibraries.values() for s in l.solutions.values())
