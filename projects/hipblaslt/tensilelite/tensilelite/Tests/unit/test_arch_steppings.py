# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Unit tests for the gfx1250 stepping split via a distinct architecture name.

gfx1250 ships in two steppings that report the same ISA but are separate compiler
targets. v0 is modelled as the architecture name ``gfx1250-strict``; v1 keeps the
plain ``gfx1250`` name. Both canonicalize to ``IsaVersion(12,5,0)``, so the
stepping is invisible below the build's capability map and has to be carried by
name to reach the assembler as ``-mcpu=gfx1250-strict``. Getting that wrong is not
cosmetic: the two targets emit different ELF machine codes (0xEB and 0x49) and
their code objects will not load on each other's silicon.

Because the two steppings are indistinguishable by ISA, the assembler-probed
capability table cannot tell them apart. The v0 deltas are therefore *declared*
in ``ARCH_CAP_OVERRIDES`` and applied on top of the probed caps, which turns the
two silicon differences v0 has to express -- no TDM-multicast, no fp4 32x16 WMMA
-- into ordinary capability reads in Solution derivation.

There is deliberately no solution parameter and no kernel-name difference: one
build targets exactly one stepping, so same-named kernels never coexist.

The tests that derive real solutions need gfx1250 capabilities (``amdclang++``
targeting gfx1250) and are skipped when the toolchain is unavailable.
"""

import copy
import importlib
import inspect
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from tensilelite.Common.Architectures import (
    _REPORTED_ARCH_RE,
    SUPPORTED_GFX,
    SUPPORTED_ISA,
    archMacroNames,
    archNameForIsa,
    architectureMap,
    baseArchName,
    expandAllArchitectures,
    gfxToIsa,
    isaToGfx,
    steppingArchOf,
)
from tensilelite import GpuArch
from tensilelite.CustomYamlLoader import archMatch
from tensilelite.Common.Capabilities import applyArchCapOverrides
from tensilelite.Common.GlobalParameters import defaultSolution
from tensilelite.Common.Types import IsaInfo, IsaVersion
from tensilelite.SolutionStructs.Naming import getKernelNameMin, getSolutionNameMin
from tensilelite.SolutionStructs.Solution import Solution
from tensilelite.SolutionStructs.Validators.MatrixInstruction import validateMIParameters
from toolchain_test_helpers import (
    copy_isa_info_map,
    shared_assembler,
    shared_isa_info_map,
    shared_isa_info_map_or_skip,
)

pytestmark = pytest.mark.unit

# The `codegen_harness` helper (shared by the characterization codegen suites)
# lives in a sibling directory that is not on sys.path for this test root, so the
# codegen test adds it lazily inside `_emit` below.
_CODEGEN_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "characterization", "_codegen"
)

GFX1250 = "gfx1250"
GFX1250_STRICT = "gfx1250-strict"
ISA_GFX1250 = IsaVersion(12, 5, 0)
# Its own ISA tuple and no strict stepping: nothing below the name has to tell
# it apart from another target.
GFX1251 = "gfx1251"
ISA_GFX1251 = IsaVersion(12, 5, 1)

# The two capabilities v0 lacks. Absent from the probed table, so every consumer
# reads them with a True default and no other architecture changes behavior.
# HasTDMMulticast is architectural (archCaps); HasWMMA_f4_32x16 is an opcode (asmCaps).
CAP_MULTICAST = "HasTDMMulticast"
CAP_FP4_32X16 = "HasWMMA_f4_32x16"
# A probed archCap v0 shares with v1 (present in the table, NOT overridden: v0
# has the same XNACK-replay hazard and keeps the drain).
CAP_XCNT = "RequiresXCntForVolatileVMEM"
# Bit position of DISABLE_XDL_ARB_STALL in SCHED_MODE; -1 where the field is absent.
CAP_ARB_STALL_OFFSET = "WmmaArbStallBitOffset"

FP4_32X16_REASON = "does not support the fp4 32x16 matrix-instruction shape"
UNSUPPORTED_32X16_F8F6F4 = (
    "Invalid WMMA configuration: MatrixInstruction [32, 16, 128, 1] with input data types"
)

_PRISTINE_DEFAULT_SOLUTION = copy.deepcopy(dict(defaultSolution))


# =========================================================================== #
# Architecture registration. No toolchain needed.
# =========================================================================== #
def test_gfx1250_strict_is_registered_as_an_architecture():
    """``--architecture gfx1250-strict`` must survive the build driver's allow-list."""
    assert GFX1250_STRICT in architectureMap


def test_both_steppings_canonicalize_to_the_gfx1250_compiler_target():
    """The whole design rests on this asymmetry: the arch name carries the
    stepping, the ISA tuple does not, so anything derived from the tuple can only
    ever say gfx1250. That is why the requested name, not the ISA, is what reaches
    the compiler target and the output subtree."""
    assert gfxToIsa(GFX1250_STRICT) == ISA_GFX1250
    assert gfxToIsa(GFX1250) == ISA_GFX1250
    assert isaToGfx(gfxToIsa(GFX1250_STRICT)) == GFX1250


def test_gfx1250_strict_is_absent_from_the_isa_derived_names():
    """``SUPPORTED_GFX`` -- what ``all`` expands to -- is derived from ISA tuples,
    so it can name only one architecture per ISA, and for (12,5,0) that one is
    gfx1250. The stepping is a bring-up target and must be requested by name."""
    assert GFX1250_STRICT not in SUPPORTED_GFX
    assert GFX1250 in SUPPORTED_GFX


def test_generated_source_is_guarded_on_both_steppings_macros():
    """Generated helper-kernel source is guarded on the macro clang predefines,
    which is named after the compiler target, not the ISA. Guarding on the
    ISA-derived ``__gfx1250__`` alone drops the code from every strict build."""
    assert archMacroNames(ISA_GFX1250) == ["__gfx1250__", "__gfx1250_strict__"]


@pytest.mark.parametrize("isa", [isa for isa in SUPPORTED_ISA if isa != ISA_GFX1250])
def test_every_other_isa_still_names_exactly_one_macro(isa):
    """gfx1250 is the only ISA two architectures share, so the guard other
    architectures get is unchanged -- including gfx942 and gfx950, whose xnack
    spellings must collapse to one macro rather than repeat it."""
    assert archMacroNames(isa) == ["__" + isaToGfx(isa) + "__"]


def test_an_isa_naming_no_architecture_yields_no_macro():
    """``all`` has no ISA, and matching it would emit a macro no compilation
    defines -- a guard that silently never fires."""
    assert archMacroNames(None) == []


def test_all_covers_the_steppings_of_the_architectures_it_covers():
    """``all`` means every supported architecture, and a stepping is one. Leaving
    it out made the default build -- ``install.sh`` passes ``all`` -- ship no
    gfx1250-strict code objects at all, on a request that named everything."""
    assert expandAllArchitectures(["all"]) == SUPPORTED_GFX + [GFX1250_STRICT]


def test_a_stepping_named_beside_all_is_absorbed_rather_than_repeated():
    """It is covered now, so naming it too says nothing new; repeating it would
    hand the partitioner a duplicate and buy a third build run for it."""
    assert expandAllArchitectures(["all", GFX1250_STRICT]) == SUPPORTED_GFX + [GFX1250_STRICT]


def test_all_expansion_does_not_duplicate_covered_architectures():
    assert expandAllArchitectures(["all", "gfx942"]) == SUPPORTED_GFX + [GFX1250_STRICT]


def test_expansion_is_a_passthrough_without_the_all_keyword():
    assert expandAllArchitectures([GFX1250_STRICT, "gfx942"]) == [GFX1250_STRICT, "gfx942"]


def test_only_steppings_of_covered_architectures_are_supported():
    """``architectureMap`` is the source of stepping names, and it carries
    entries that are not steppings at all -- ``all`` among them. Reading it
    without that filter would put the keyword into the expansion of itself."""
    from tensilelite.Common.Architectures import supportedSteppings

    steppings = supportedSteppings()
    assert steppings == [GFX1250_STRICT]
    assert all(steppingArchOf(s) in SUPPORTED_GFX for s in steppings)


@pytest.mark.parametrize("spec", ["gfx950[cu=64]", "gfx942:xnack+", "gfx942[id=74a0]"])
def test_all_absorbs_qualified_specs_of_architectures_it_covers(spec):
    """Only names ``all`` genuinely cannot express may survive it. A predicate or
    xnack spec names an architecture the expansion already covers, so keeping it
    would both change behavior for architectures unrelated to the stepping split
    and hand the predicate splitter a duplicate of that architecture."""
    assert expandAllArchitectures(["all", spec]) == SUPPORTED_GFX + [GFX1250_STRICT]


@pytest.mark.parametrize("padding", ["", " ", "\t"])
def test_all_tolerates_empty_entries(padding):
    """cmake joins GPU_TARGETS with ``;``, so an empty element arrives here as an
    empty spec (``--architecture=all;``). Everything beside ``all`` used to be
    discarded, empty entries included; keeping only genuinely uncoverable names
    must not turn that into a hard build failure, since the predicate splitter
    rejects any spec it cannot recognize."""
    assert expandAllArchitectures(["all", padding]) == SUPPORTED_GFX + [GFX1250_STRICT]


@pytest.mark.parametrize("padding", ["", " ", "\t"])
def test_empty_entries_are_dropped_without_the_all_keyword(padding):
    """``GPU_TARGETS=gfx1250-strict;`` arrives as a trailing empty spec too, and there is
    no ``all`` to absorb it: the list is returned verbatim, so the empty entry
    reaches the predicate splitter and fails the build on a request that is
    otherwise valid."""
    assert expandAllArchitectures([GFX1250_STRICT, padding]) == [GFX1250_STRICT]


@pytest.mark.parametrize("keyword", [" all", "all ", "\tall"])
def test_all_is_recognized_despite_surrounding_whitespace(keyword):
    """Membership was tested on the raw entry while the filter compared the
    stripped one, so a padded keyword skipped expansion and was handed to the
    predicate splitter as an architecture named ``all``."""
    assert expandAllArchitectures([keyword]) == SUPPORTED_GFX + [GFX1250_STRICT]


# =========================================================================== #
# The capability-override mechanism itself. No toolchain needed: the override
# step only rewrites dict entries, so a synthetic capability map exercises it.
# =========================================================================== #
def _synthetic_iim():
    """An ISA map with the two v0-sensitive caps absent, as the probe leaves them."""
    return {ISA_GFX1250: IsaInfo({"SupportedISA": True}, {}, {}, {})}


def test_overrides_turn_off_both_strict_capabilities():
    iim = _synthetic_iim()
    applyArchCapOverrides(iim, [GFX1250_STRICT])
    assert iim[ISA_GFX1250].archCaps[CAP_MULTICAST] is False
    assert iim[ISA_GFX1250].asmCaps[CAP_FP4_32X16] is False


def test_gfx1250_leaves_both_capabilities_at_their_default():
    """v1 declares no overrides, so the caps stay absent and consumers'
    ``get(..., True)`` default keeps today's behavior."""
    iim = _synthetic_iim()
    applyArchCapOverrides(iim, [GFX1250])
    assert CAP_MULTICAST not in iim[ISA_GFX1250].archCaps
    assert CAP_FP4_32X16 not in iim[ISA_GFX1250].asmCaps


def test_unknown_arch_name_is_ignored_by_the_override_step():
    """Names without declared deltas must pass through untouched rather than
    raising, since every build passes its full requested-arch list."""
    iim = _synthetic_iim()
    applyArchCapOverrides(iim, ["gfx942", "gfx950"])
    assert iim[ISA_GFX1250].asmCaps == {"SupportedISA": True}


def test_mixed_stepping_build_is_rejected():
    """Both names key the same IsaVersion, so a single capability map cannot
    describe both; combined with identical kernel names a mixed build would
    silently emit one stepping's kernels under the other's caps."""
    # Matched on the conflict wording, not just the name: the same function also
    # raises for a requested stepping absent from the map, and either message
    # would otherwise satisfy this test.
    with pytest.raises(ValueError, match="share ISA"):
        applyArchCapOverrides(_synthetic_iim(), [GFX1250, GFX1250_STRICT])


@pytest.mark.parametrize("spec", ["gfx1250-strict[cu=64]", "gfx1250-strict[id=1250]"])
def test_predicated_stepping_still_gets_its_overrides(spec):
    """``--gpu-targets`` accepts a predicate on any architecture and forwards the
    spec verbatim, so the lookup has to see past it. Missing here is the worst
    case the split can produce: the build is accepted, reports v0, and derives
    every solution under the shipping stepping's capabilities."""
    iim = _synthetic_iim()
    applyArchCapOverrides(iim, [spec])
    assert iim[ISA_GFX1250].archCaps[CAP_MULTICAST] is False
    assert iim[ISA_GFX1250].asmCaps[CAP_FP4_32X16] is False


def test_predicated_stepping_still_conflicts_with_the_other_stepping():
    """The mixed-build guard compares declared deltas, so a predicate that hides
    the deltas also hides the conflict."""
    with pytest.raises(ValueError, match="share ISA"):
        applyArchCapOverrides(_synthetic_iim(), [GFX1250, "gfx1250-strict[cu=64]"])


def test_repeating_one_stepping_is_not_a_conflict():
    """Only *differing* capabilities conflict. A name repeated by the caller, and
    two qualified variants of one architecture (which share an ISA and declare no
    deltas), must both still build."""
    applyArchCapOverrides(_synthetic_iim(), [GFX1250_STRICT, GFX1250_STRICT])
    applyArchCapOverrides(_synthetic_iim(), ["gfx942:xnack+", "gfx942:xnack-"])


def test_requested_stepping_missing_from_the_capability_map_is_an_error():
    """Silently skipping would hand v0 the shipping stepping's capabilities --
    the one outcome the override step exists to prevent -- so a map that cannot
    carry the declared deltas has to fail loudly."""
    with pytest.raises(ValueError, match=GFX1250_STRICT):
        applyArchCapOverrides({}, [GFX1250_STRICT])


# =========================================================================== #
# Shared toolchain harness (real gfx1250 caps + assembler). The base solution is
# the MXFP4 (F4/F4/S) TN config from ``mxf4_gfx1250.yaml``; each test flips only
# MatrixInstruction / ClusterDim, and selects an stepping by capability map.
# =========================================================================== #
@pytest.fixture(scope="module")
def gfx1250_cxx():
    """The compiler the capability probe assembles with, or a clean skip."""
    from tensilelite.Toolchain.Validators import validateToolchain

    try:
        return validateToolchain("amdclang++")
    except (ValueError, FileNotFoundError) as e:
        pytest.skip(f"amdclang++ is unavailable: {e}")


# This module keeps its own ``gfx1250_iim`` rather than using the shared one from
# conftest.py, for three reasons:
#   * The shared map is the raw probe and is read-only. These tests pin what an entry
#     point produces for ``--architecture gfx1250``: the probe followed by
#     ``applyArchCapOverrides``. That function rewrites the map in place, so it has to
#     run on a private copy (``copy_isa_info_map``), never on the shared object.
#   * ``gfx1250_strict_iim`` below derives from this map (a copy plus the strict
#     deltas), and the tests assert that probe-then-override composition.
#   * Today gfx1250 declares no overrides, so the copy equals the shared map. Running
#     the real sequence here keeps the tests honest if gfx1250 ever gains a delta; with
#     the shared map they would silently stop covering it.
# It requests ``gfx1250_cxx`` so that a machine without amdclang++ skips the module
# cleanly.
@pytest.fixture(scope="module")
def gfx1250_iim(gfx1250_cxx):
    """v1: exactly what an entry point produces for ``--architecture gfx1250``."""
    iim = copy_isa_info_map(shared_isa_info_map_or_skip("gfx1250"))
    applyArchCapOverrides(iim, [GFX1250])
    return iim


@pytest.fixture(scope="module")
def gfx1250_strict_iim(gfx1250_iim):
    """v0: the same two steps an entry point runs for ``--architecture gfx1250-strict``.

    Routed through the production override function rather than hand-patching
    keys, so the fixture cannot drift from what a real v0 build sees.
    """
    iim = copy.deepcopy(gfx1250_iim)
    applyArchCapOverrides(iim, [GFX1250_STRICT])
    return iim


def test_probe_leaves_both_capabilities_absent_for_the_override_to_set(gfx1250_iim):
    """The premise the ``True`` defaults in Solution rest on: the real assembler
    probe never reports these keys, so v1 is byte-identical to before the split
    and v0 is the only architecture that changes behavior."""
    assert CAP_MULTICAST not in gfx1250_iim[ISA_GFX1250].archCaps
    assert CAP_FP4_32X16 not in gfx1250_iim[ISA_GFX1250].asmCaps


def test_overrides_apply_on_top_of_really_probed_capabilities(gfx1250_strict_iim):
    """Probe-then-override composed on a real capability map, not a synthetic one."""
    info = gfx1250_strict_iim[ISA_GFX1250]
    assert info.archCaps[CAP_MULTICAST] is False
    assert info.asmCaps[CAP_FP4_32X16] is False
    # Probed entries survive the override, which only adds the declared keys.
    assert info.asmCaps["SupportedISA"]
    assert "HasWMMA" in info.asmCaps


def test_xcnt_is_a_really_probed_archcap_strict_inherits(gfx1250_iim):
    """RequiresXCntForVolatileVMEM is a key rocisa really probes (True by
    default). v0 shares gfx1250's XNACK-replay hazard, so it deliberately does
    NOT override this cap and inherits the probed default -- keeping the drain.
    (HasTDMMulticast also lives in archCaps but is a fill-missing key, guarded by
    the absent-key test above.)"""
    assert CAP_XCNT in gfx1250_iim[ISA_GFX1250].archCaps


def test_wmma_arb_stall_bit_offset_is_declared_per_arch(gfx1250_cxx, gfx1250_iim):
    """DISABLE_XDL_ARB_STALL sits at a different bit on different arches, so the
    offset is declared per arch and -1 means the field is absent. rocisa keeps its
    own table; stinkytofu's copy is pinned separately in test_comgr.py."""
    assert gfx1250_iim[ISA_GFX1250].archCaps[CAP_ARB_STALL_OFFSET] == 2
    absent = IsaVersion(12, 0, 0)
    iim = shared_isa_info_map(absent)
    assert iim[absent].archCaps[CAP_ARB_STALL_OFFSET] == -1


@pytest.fixture(scope="module")
def _gp_gfx1250(gfx1250_iim):
    from tensilelite.Common.GlobalParameters import assignGlobalParameters, globalParameters
    from tensilelite.Common.ValidParameters import validParameters

    saved_gp = copy.deepcopy(dict(globalParameters))
    saved_vp = copy.deepcopy(dict(validParameters))
    saved_ds = copy.deepcopy(dict(defaultSolution))
    defaultSolution.clear()
    defaultSolution.update(copy.deepcopy(_PRISTINE_DEFAULT_SOLUTION))
    assignGlobalParameters({}, gfx1250_iim)
    yield
    globalParameters.clear()
    globalParameters.update(saved_gp)
    validParameters.clear()
    validParameters.update(saved_vp)
    defaultSolution.clear()
    defaultSolution.update(saved_ds)


def _problem_type():
    return {
        "OperationType": "GEMM",
        "DataType": "F4",
        "DestDataType": "s",
        "ComputeDataType": "s",
        "HighPrecisionAccumulate": True,
        "TransposeA": True,  # TN
        "TransposeB": False,
        "UseBeta": True,
        "Batched": True,
        "StridedBatched": True,
        "MXBlockA": 32,
        "MXBlockB": 32,
        "DataTypeMXSA": "f8",
        "DataTypeMXSB": "f8",
    }


def _make_params(iim, mi, **overrides):
    from tensilelite.SolutionStructs.Validators.MatrixInstruction import (
        matrixInstructionToMIParameters,
    )

    problem_type = _problem_type()
    problem_type.update(overrides.pop("ProblemType", {}))

    params = {
        "ProblemType": problem_type,
        "ISA": ISA_GFX1250,
        "MatrixInstruction": mi,
        "WavefrontSize": 32,
        "DepthU": 128,
        "KernelLanguage": "Assembly",
        "PrefetchGlobalRead": 2,
        "PrefetchLocalRead": 1,
        "ScheduleIterAlg": 0,
        "StaggerU": 0,
        "GlobalSplitU": 1,
        "InnerUnroll": 1,
        "TransposeLDS": 1,
        "LdsPadA": -1,
        "LdsPadB": -1,
        "LdsBlockSizePerPadA": -1,
        "LdsBlockSizePerPadB": -1,
        "1LDSBuffer": 0,
        "VectorWidthA": 1,
        "VectorWidthB": -1,
        "StoreVectorWidth": -1,
        "GlobalReadVectorWidthA": 32,
        "GlobalReadVectorWidthB": 32,
        "LocalReadVectorWidth": 32,
        "SourceSwap": True,
        "ExpandPointerSwap": False,
        "GlobalSplitUAlgorithm": "MultipleBuffer",
        "TDMInst": 3,
        "LDSTrInst": False,
        "StreamK": 0,
        "StreamKForceDPOnly": 0,
        "PrefetchAcrossPersistent": 0,
        "PrefetchGL2": 0,
        "UseSubtileImpl": False,
        "StoreRemapVectorWidth": 0,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToVgprSparseMetadata": False,
        "WorkGroupMapping": 1,
        "ClusterLocalRead": 0,
        "UseSgprForGRO": 0,
        "ForceDisableShadowInit": True,
        "WaveSeparateGlobalReadA": 0,
        "WaveSeparateGlobalReadB": 0,
        "GlobalReadPerMfma": 1.0,
        "LocalWritePerMfma": -1,
        "AssertSummationElementMultiple": 32,
    }
    params.update(overrides)
    params.update(
        matrixInstructionToMIParameters(
            mi, ISA_GFX1250, params["WavefrontSize"], problem_type, None, iim
        )
    )
    return params


def _derive(iim, capsys, mi, **overrides):
    # The assembler comes from shared_assembler() here, not from a fixture: a
    # session-scoped fixture is set up before the module-scoped gfx1250_cxx, so on a
    # machine without amdclang++ it would raise an error instead of skipping.
    sol = Solution(_make_params(iim, mi, **overrides), False, True, False, shared_assembler(), iim)
    return sol, capsys.readouterr().out


def _rejects_in_mi_validator(sol, iim, capsys):
    """Run the standalone MatrixInstruction validator and return its rejection text."""
    assert validateMIParameters(sol, iim, True) is False
    return capsys.readouterr().out


# =========================================================================== #
# fp4 32x16 gating.
# =========================================================================== #
FP4_32X16_MI = [32, 16, 128, 1, 1, 2, 1, 2, 1]


def test_fp4_32x16_accepted_on_gfx1250(_gp_gfx1250, gfx1250_iim, capsys):
    sol, out = _derive(gfx1250_iim, capsys, FP4_32X16_MI)
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert FP4_32X16_REASON not in out
    # Anchor the physical-vs-effective distinction: SourceSwap=True transposes the
    # effective MatrixInstM to 16 while the physical MIBlock[0] stays 32. This is
    # what makes the reject test below a genuine test of MIBlock gating.
    assert sol["MIBlock"][0] == 32 and sol["MIBlock"][1] == 16
    assert sol["MatrixInstM"] == 16 and sol["MatrixInstN"] == 32


def test_fp4_32x16_rejected_on_gfx1250_strict(_gp_gfx1250, gfx1250_strict_iim, capsys):
    """v0 lacks the fp4 32x16 WMMA opcode.

    With SourceSwap=True the effective MatrixInstM is 16, so a guard on
    MatrixInstM==32 would NOT fire here -- this only passes because the guard
    uses the physical MIBlock[0]==32.
    """
    sol, out = _derive(gfx1250_strict_iim, capsys, FP4_32X16_MI)
    assert sol.get("Valid") is False
    assert FP4_32X16_REASON in out


# gfx1250-strict's 16x16 fp4 acceptance (the restriction is specific to 32x16) is covered by
# test_multicast_forced_off_on_gfx1250_strict below, which derives a valid 16x16 v0
# solution -- so no separate 16x16-accept test is needed.


def test_fp4_32x16_rejected_on_gfx1250_strict_without_source_swap(
    _gp_gfx1250, gfx1250_iim, gfx1250_strict_iim, capsys
):
    """The other half of the SourceSwap space, and a real shipped shape
    (streamk/gfx1250/sk_mxf4gemm_tdm_ext.yaml is 32x16 fp4 with SourceSwap false).

    Here the effective dims equal the physical ones, so this passes under either
    gate -- together with the SourceSwap=True case above it pins that the gate
    covers both, which only the physical MIBlock does. The v1 leg keeps the
    rejection attributable to the stepping rather than to the config.
    """
    v1, _ = _derive(gfx1250_iim, capsys, FP4_32X16_MI, SourceSwap=False)
    assert v1.get("Valid") is True, "SourceSwap=False 32x16 fp4 must derive on v1"

    sol, out = _derive(
        gfx1250_strict_iim, capsys, FP4_32X16_MI, SourceSwap=False
    )
    assert sol["MIBlock"][0] == 32 and sol["MIBlock"][1] == 16
    assert sol.get("Valid") is False
    assert FP4_32X16_REASON in out


MIXED_MAC = {"DataType": "F8", "MacDataTypeA": "F8", "MacDataTypeB": "F4",
             "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"}

# The mixed-operand shape needs the vector widths the shipped config uses
# (sk_mxf8f4gemm_tdm.yaml: all three auto, DepthU 256, no SourceSwap). With the
# fp4 base's fixed widths it is rejected on *both* steppings -- F8 wants
# lrvwA == 16 while F4 wants lrvwB == 32, and one LocalReadVectorWidth cannot be
# both -- which would make the reject below prove nothing about the stepping.
MIXED_MAC_PARAMS = dict(
    GlobalReadVectorWidthA=-1,
    GlobalReadVectorWidthB=-1,
    LocalReadVectorWidth=-1,
    DepthU=256,
    SourceSwap=False,
    TransposeLDS=-1,
)


def test_mixed_mac_type_fp4_32x16_rejected_by_mi_validator(
    _gp_gfx1250, gfx1250_iim, capsys
):
    """A mixed fp8/fp4 operand pair has no 32x16 opcode either.

    The existing MatrixInstruction validator should reject it through the
    StinkyTofu mnemonic table, not through a separate Solution-level dtype rule.
    """
    sol, out = _derive(
        gfx1250_iim, capsys, FP4_32X16_MI, ProblemType=dict(MIXED_MAC), **MIXED_MAC_PARAMS
    )
    assert sol.get("Valid") is True, out
    out = _rejects_in_mi_validator(sol, gfx1250_iim, capsys)
    assert UNSUPPORTED_32X16_F8F6F4 in out
    assert "v_wmma_scale_f32_32x16x128_f8f6f4" in out


@pytest.mark.parametrize("data_type", ["F6", "B6", "F8", "B8"])
def test_non_fp4_32x16_rejected_on_gfx1250(_gp_gfx1250, gfx1250_iim, capsys, data_type):
    """v_wmma_scale_f32_32x16x128_f4 is the only 32x16 opcode and accepts only fp4.

    Rocisa must name fp6/fp8 requests as the missing f8f6f4 opcode so the existing
    validateMIParameters/unsupportedMatrixInstructionMnemonic path rejects them.
    """
    sol, out = _derive(
        gfx1250_iim, capsys, FP4_32X16_MI,
        ProblemType={"DataType": data_type, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"},
        **MIXED_MAC_PARAMS,
    )
    assert sol.get("Valid") is True, out
    out = _rejects_in_mi_validator(sol, gfx1250_iim, capsys)
    assert UNSUPPORTED_32X16_F8F6F4 in out
    assert "v_wmma_scale_f32_32x16x128_f8f6f4" in out


# =========================================================================== #
# TDM-multicast gating (ClusterDim != [1,1], StreamK == 0).
# =========================================================================== #
MULTICAST_MI = [16, 16, 128, 1, 1, 2, 2, 2, 2]


def test_multicast_on_for_gfx1250(_gp_gfx1250, gfx1250_iim, capsys):
    sol, out = _derive(gfx1250_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1])
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["Multicast"] is True
    assert sol["ClusterBarrier"] is True


def test_multicast_forced_off_on_gfx1250_strict(_gp_gfx1250, gfx1250_strict_iim, capsys):
    """v0 has no TDM-multicast, but clustering itself stays valid."""
    sol, out = _derive(gfx1250_strict_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1])
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["Multicast"] is False
    # ClusterBarrier is a separate feature v0 supports; it must stay enabled.
    assert sol["ClusterBarrier"] is True


_PGR0_CLUSTER_REASON = "ClusterDim != [1, 1] requires PrefetchGlobalRead >= 1"


@pytest.mark.parametrize("cluster_dim", [[2, 1], [2, 2]])
def test_pgr0_with_cluster_dim_rejected(_gp_gfx1250, gfx1250_iim, capsys, cluster_dim):
    """PGR0 has no run-up load, so the cluster handshake would hang the main loop."""
    sol, out = _derive(
        gfx1250_iim, capsys, MULTICAST_MI, ClusterDim=cluster_dim, PrefetchGlobalRead=0
    )
    assert sol.get("Valid") is False, out
    assert _PGR0_CLUSTER_REASON in out, out


@pytest.mark.parametrize("pgr", [1, 2])
def test_pgr_ge1_with_cluster_dim_accepted(_gp_gfx1250, gfx1250_iim, capsys, pgr):
    sol, out = _derive(
        gfx1250_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1], PrefetchGlobalRead=pgr
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert sol["ClusterBarrier"] is True


def test_pgr0_without_cluster_dim_not_rejected_by_cluster_rule(
    _gp_gfx1250, gfx1250_iim, capsys
):
    """The rule keys on ClusterDim; a plain PGR0 kernel must never cite it."""
    _, out = _derive(
        gfx1250_iim, capsys, MULTICAST_MI, ClusterDim=[1, 1], PrefetchGlobalRead=0
    )
    assert _PGR0_CLUSTER_REASON not in out, out


def test_sk_multicast_loads_forced_off_on_gfx1250_strict(
    _gp_gfx1250, gfx1250_strict_iim, capsys
):
    """SK3 ForceDPOnly cluster stays Valid on the stepping; multicast is off."""
    from tensilelite.Common import streamKCluster, streamKMulticast

    sol, out = _derive(
        gfx1250_strict_iim, capsys, MULTICAST_MI,
        ClusterDim=[2, 1], StreamK=3, StreamKForceDPOnly=1, GlobalSplitU=0,
    )
    assert sol.get("Valid") is True, f"expected accept, rejected with: {out!r}"
    assert streamKCluster(sol)
    assert sol["Multicast"] is False
    assert streamKMulticast(sol) is False
    assert sol["ClusterBarrier"] is True


# =========================================================================== #
# Naming invariant. The steppings are separate builds, so their kernels must NOT
# be named apart -- an stepping token in the name would desynchronize the shipped
# library logic (which stores KernelNameMin at tuning time) from the emitted
# symbol. This fails loudly if anyone reintroduces one.
# =========================================================================== #
def test_kernel_names_identical_across_steppings(
    _gp_gfx1250, gfx1250_iim, gfx1250_strict_iim, capsys
):
    v1, _ = _derive(gfx1250_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1])
    v0, _ = _derive(gfx1250_strict_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1])
    assert v1.get("Valid") is True and v0.get("Valid") is True
    # Derived state genuinely differs, so this is not a vacuous comparison.
    assert v1["Multicast"] != v0["Multicast"]
    assert getKernelNameMin(v1, False) == getKernelNameMin(v0, False)
    assert getSolutionNameMin(v1, False) == getSolutionNameMin(v0, False)


# =========================================================================== #
# End-to-end codegen split. Every TDM-multicast emission site gates on the
# derived ``kernel["Multicast"]``, so the capability override drives the codegen
# difference with no new codegen branch.
# =========================================================================== #
# Multicast is purely descriptor-driven: the ONLY writer of the descriptor's
# multicast bit is the `setMulticastMask` component (Components/TensorDataMover.py),
# which reads the `MulticastMask*` sgprs. `MulticastMask` appears as a non-comment
# `.set sgprMulticastMask*` directive, so it survives DisableAsmComments and
# canonicalize_asm.
MULTICAST_MARKERS = ("MulticastMask", "multicast mask")


def _emit(archName):
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )

    if _CODEGEN_DIR not in sys.path:
        sys.path.insert(0, _CODEGEN_DIR)
    from codegen_harness import (
        _init_rocisa_for,
        _isolated_globals,
        _prepare_kernel,
        canonicalize_asm,
        get_assembler,
        get_isa_info_map,
        normalize_cluster_barrier_labels,
    )

    asm = get_assembler()
    iim = copy.deepcopy(get_isa_info_map())
    if not iim[ISA_GFX1250].asmCaps["SupportedISA"]:
        pytest.skip("amdclang++ in this environment does not support gfx1250")
    applyArchCapOverrides(iim, [archName])

    # Solution derivation + assignGlobalParameters mutate process-global state
    # (globalParameters / validParameters); isolate so this never leaks.
    with _isolated_globals():
        sol = Solution(
            _make_params(iim, MULTICAST_MI, ClusterDim=[2, 1]),
            False,
            True,
            False,
            asm,
            iim,
        )
        assert sol.get("Valid") is True, f"{archName} base solution unexpectedly rejected"

        kernels = generateKernelObjectsFromSolutions([sol])
        assert len(kernels) == 1
        kernel = kernels[0]
        assert kernel["Multicast"] is (archName != GFX1250_STRICT)

        kwa = KernelWriterAssembly(asm, DebugConfig())
        ri = _init_rocisa_for(kernel)
        _prepare_kernel(kernel, False)
        res = processKernelSource(kwa, ri.getData(), ri.getOutputOptions(), False, kernel)
        return canonicalize_asm(normalize_cluster_barrier_labels(res.src)), res.err


def test_gfx1250_emits_multicast_gfx1250_strict_does_not(gfx1250_cxx):
    v1_src, v1_err = _emit(GFX1250)
    v0_src, v0_err = _emit(GFX1250_STRICT)
    assert v1_err == 0 and v0_err == 0

    assert any(m in v1_src for m in MULTICAST_MARKERS), (
        "gfx1250 with ClusterDim!=[1,1] should emit multicast mask setup"
    )
    assert not any(m in v0_src for m in MULTICAST_MARKERS), (
        "gfx1250-strict must not emit any multicast instructions"
    )
    assert v1_src != v0_src


# =========================================================================== #
# XNACK-replay drain (``s_wait_xcnt``). Unlike multicast, this is a codegen-time
# arch capability, not a solution parameter, so it does not travel through
# ``applyArchCapOverrides``/``isaInfoMap``. The kernel writer reads
# ``RequiresXCntForVolatileVMEM`` straight from the rocisa singleton
# (``ti.getArchCaps()``), which is keyed by ISA (12,5,0) and cannot tell
# gfx1250's steppings apart. v0 shares the same XNACK-replay hazard as v1, so it
# keeps the drain: ``RequiresXCntForVolatileVMEM`` is intentionally NOT in gfx1250-strict's
# ARCH_CAP_OVERRIDES. The test derives on the gfx1250 (gfx1250) capability map and
# emits the same kernel under both stepping signals to pin that v0 no longer
# drops the drain -- both must emit it, in equal number.
# =========================================================================== #
_STREAMK_CONFIG = os.path.join(
    _CODEGEN_DIR, "data", "test_data", "_designed", "gfx1250", "streamk.yaml"
)

# StreamK tags every XNACK-replay drain with this fixed comment (its
# ``preVolatileVmem`` call sites in Components/StreamK.py). Counting the marker
# isolates the drain exactly, independent of any other ``s_wait_xcnt`` a pass
# might emit, so the v1-vs-v0 comparison cannot be confounded.
_XCNT_DRAIN_MARKER = "drain xnacks before volatile VMEM"


def _emit_streamk_srcs(stepping, *, caps_from_map=False):
    """Emit the gfx1250 StreamK config's kernels, optionally under a v0 stepping.

    The config is arch-agnostic, so a gfx1251 spec emits the same kernels for
    gfx1251: the ISA the spec names selects the toolchain map.

    Mirrors ``config_harness.emit_kernels_from_config`` but sets
    ``globalParameters["StinkyTofuArchName"]`` inside the isolated globals so the
    codegen seam sees the stepping (the harness never sets it). Returns the list
    of canonicalized assembly strings.
    """
    if _CODEGEN_DIR not in sys.path:
        sys.path.insert(0, _CODEGEN_DIR)
    import codegen_harness as ch
    import config_harness as cfgh
    from tensilelite.Common.GlobalParameters import globalParameters
    from tensilelite.Common.Types import DebugConfig
    from tensilelite.KernelWriterAssembly import KernelWriterAssembly
    from tensilelite.SolutionStructs.Naming import getKernelFileBase
    from tensilelite.create_library.run import (
        generateKernelObjectsFromSolutions,
        processKernelSource,
    )

    isa = gfxToIsa(stepping or GFX1250)
    assembler, iim = cfgh._toolchain_for(isaToGfx(isa))
    iim = copy_isa_info_map(iim)
    if caps_from_map:
        applyArchCapOverrides(iim, [stepping or GFX1250])
    if not iim[isa].asmCaps["SupportedISA"]:
        pytest.skip(f"amdclang++ in this environment does not support {isaToGfx(isa)}")

    srcs = []
    with cfgh._isolated_globals_with_isa(iim):
        globalParameters["StinkyTofuArchName"] = "" if caps_from_map else (stepping or "")
        sols = cfgh._solutions_from_config_unguarded(
            _STREAMK_CONFIG, assembler, iim, limit_solutions=8
        )
        kernels = generateKernelObjectsFromSolutions(sols)
        kernels = sorted(kernels, key=lambda k: getKernelFileBase(False, k))[:8]
        kwa = KernelWriterAssembly(assembler, DebugConfig())
        for kernel in kernels:
            ri = ch._init_rocisa_for(kernel)
            ch._prepare_kernel(kernel, False)
            res = processKernelSource(
                kwa, ri.getData(), ri.getOutputOptions(), False, kernel
            )
            srcs.append(ch.canonicalize_asm(res.src))
    return srcs


def test_gfx1250_strict_streamk_keeps_the_xcnt_drain(gfx1250_cxx):
    """The XNACK-replay drain is gated on ``RequiresXCntForVolatileVMEM``. v0
    shares gfx1250's hazard and does NOT override that cap, so it must keep the
    drain. Emitting the *same* StreamK kernel under v1 vs v0 and counting the
    drain marker isolates exactly the drain: v1 must keep it (the ``> 0`` check
    guards against a vacuous pass) and v0 must keep every one too."""
    v1_srcs = _emit_streamk_srcs(stepping=None)
    v1_drains = sum(s.count(_XCNT_DRAIN_MARKER) for s in v1_srcs)
    v0_drains = sum(s.count(_XCNT_DRAIN_MARKER) for s in _emit_streamk_srcs(stepping=GFX1250_STRICT))
    # A strict build must not leave its MTypeNC or other target overrides in
    # the backend cache and change a later ordinary build in this process.
    assert _emit_streamk_srcs(stepping=None) == v1_srcs
    assert v1_drains > 0, (
        "gfx1250 (gfx1250) StreamK should emit the XNACK-replay drain; without it "
        "the gfx1250-strict assertion below would pass vacuously"
    )
    assert v0_drains == v1_drains, (
        f"gfx1250 v0 must keep every RequiresXCntForVolatileVMEM drain "
        f"(v1 drains={v1_drains}, v0 drains={v0_drains})"
    )


# =========================================================================== #
# Round-trip. The stepping lives in the build's capability map, not in the
# solution, so a re-parsed solution re-derives Multicast from whichever map the
# reading build uses. That is inherent to having no solution parameter; this
# pins it as a known property rather than leaving it a latent surprise.
# =========================================================================== #
def test_multicast_rederived_from_build_caps_after_yaml_roundtrip(
    _gp_gfx1250, gfx1250_iim, gfx1250_strict_iim, capsys, tmp_path
):
    from tensilelite import LibraryIO
    from tensilelite.SolutionStructs import ProblemSizes

    sol, out = _derive(gfx1250_strict_iim, capsys, MULTICAST_MI, ClusterDim=[2, 1])
    assert sol.get("Valid") is True, f"base solution rejected: {out!r}"
    assert sol["Multicast"] is False

    problemSizes = ProblemSizes(sol["ProblemType"], [{"Exact": [128, 128, 1, 128]}])
    path = str(tmp_path / "solutions.yaml")
    LibraryIO.writeSolutions(path, problemSizes, None, None, [sol])
    data = LibraryIO.read(path)

    # ISA round-trips as a plain list; Solution construction normalizes it back to
    # the tuple the capability map is keyed by, which is what the re-derivation
    # below relies on.
    assert data[-1]["ISA"] == list(ISA_GFX1250)

    _sizes, parsed = LibraryIO.parseSolutionsData(
        data,
        path,
        shared_assembler(),
        splitGSU=False,
        printSolutionRejectionReason=True,
        printIndexAssignmentInfo=False,
        isaInfoMap=gfx1250_strict_iim,
    )
    capsys.readouterr()
    assert len(parsed) == 1
    assert parsed[0].get("Valid") is True
    assert parsed[0]["Multicast"] is False

    # The discriminating half: re-read the *same* v0-written file under the v1
    # capability map. Multicast comes back True, which shows the value is derived
    # from the reading build's caps rather than restored from the file.
    _sizes, reparsed = LibraryIO.parseSolutionsData(
        LibraryIO.read(path),
        path,
        shared_assembler(),
        splitGSU=False,
        printSolutionRejectionReason=True,
        printIndexAssignmentInfo=False,
        isaInfoMap=gfx1250_iim,
    )
    capsys.readouterr()
    assert reparsed[0]["Multicast"] is True


# =========================================================================== #
# Entry-point wiring.
#
# Everything above proves the override mechanism works *when called*. These prove
# the production entry points actually call it, which nothing else in the repo
# does: deleting the `applyArchCapOverrides` calls leaves the rest of this file
# (and the TensileCreateLibrary characterization suites) green, because a missing
# override simply leaves the capability map at gfx1250's values -- the exact
# silent failure the feature exists to prevent.
#
# Both tests stub the whole pipeline, so they need no toolchain and no GPU.
# =========================================================================== #
def _stub_iim():
    """What `makeIsaInfoMap` returns for a gfx1250 build, minus the real probe."""
    return {ISA_GFX1250: IsaInfo({"SupportedISA": True}, {}, {}, {})}


@pytest.fixture
def restore_global_parameters():
    from tensilelite.Common.GlobalParameters import globalParameters

    saved = copy.deepcopy(dict(globalParameters))
    yield globalParameters
    globalParameters.clear()
    globalParameters.update(saved)


def _write_min_config(tmp_path, **globalParams):
    import yaml

    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "GlobalParameters": {
                    "MinimumRequiredVersion": "5.0.0",
                    **globalParams,
                },
                "BenchmarkProblems": [],
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def _stub_tensile_pipeline(monkeypatch, captured):
    """Stubs every expensive step of `main()` and captures what the benchmark
    pipeline is handed. Mirrors the stub set in test_tensile_backend_config.py."""
    import types

    TensileModule = importlib.import_module("tensilelite.run")

    monkeypatch.setattr(
        TensileModule, "validateToolchain", lambda *a: ("cxx", "cc", "bundler")
    )
    monkeypatch.setattr(
        TensileModule,
        "makeAssemblyToolchain",
        lambda *a, **kw: types.SimpleNamespace(assembler="assembler"),
    )
    monkeypatch.setattr(
        TensileModule,
        "makeSourceToolchain",
        lambda *a, **kw: types.SimpleNamespace(compiler="compiler"),
    )
    monkeypatch.setattr(
        TensileModule, "makeIsaInfoMap", lambda _isas, _compiler: _stub_iim()
    )
    monkeypatch.setattr(TensileModule, "assignGlobalParameters", lambda *a, **kw: None)
    monkeypatch.setattr(TensileModule, "argUpdatedGlobalParameters", lambda _args: {})
    monkeypatch.setattr(
        TensileModule,
        "makeDebugConfig",
        lambda *_a, **_kw: types.SimpleNamespace(
            splitGSU=False,
            printSolutionRejectionReason=False,
            printIndexAssignmentInfo=False,
        ),
    )

    def _capture(config, outputPath, asmToolchain, srcToolchain, isaInfoMap, *a, **kw):
        captured["isaInfoMap"] = isaInfoMap
        captured["archNames"] = kw.get("archNames")

    monkeypatch.setattr(TensileModule, "executeStepsInConfig", _capture)
    return TensileModule


def test_tensile_entry_point_applies_the_strict_overrides(
    monkeypatch, tmp_path, restore_global_parameters
):
    """``Tensile --gpu-targets gfx1250-strict`` must reach the benchmark pipeline with
    v0 capabilities. This is the only channel the stepping travels through."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path)

    TensileModule.main(
        [config, str(tmp_path / "out"), "--gpu-targets", GFX1250_STRICT]
    )

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert info.archCaps[CAP_MULTICAST] is False
    assert info.asmCaps[CAP_FP4_32X16] is False


def test_tensile_entry_point_leaves_gfx1250_capabilities_untouched(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The same path for v1 must not invent either key, so a plain gfx1250 build
    is byte-identical to one from before the split."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path)

    TensileModule.main([config, str(tmp_path / "out"), "--gpu-targets", GFX1250])

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert CAP_MULTICAST not in info.archCaps
    assert CAP_FP4_32X16 not in info.asmCaps


# --------------------------------------------------------------------------- #
# `GlobalParameters: Architecture:` in the config. The key predates the split
# and appears in 120 configs, where it was silently ignored. It is the only
# place a config can state an stepping, since the ISA does not distinguish them,
# so it selects the stepping -- and nothing else, to keep those 120 unchanged.
# --------------------------------------------------------------------------- #
def test_config_architecture_selects_the_stepping(
    monkeypatch, tmp_path, restore_global_parameters
):
    """A config alone must be able to ask for v0, without the caller having to
    remember ``--gpu-targets``."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path, Architecture=GFX1250_STRICT, ISA=[[12, 5, 0]])

    TensileModule.main([config, str(tmp_path / "out")])

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert info.archCaps[CAP_MULTICAST] is False
    assert info.asmCaps[CAP_FP4_32X16] is False
    assert captured["archNames"] == [GFX1250_STRICT]


def test_config_architecture_of_the_shipping_stepping_adds_nothing(
    monkeypatch, tmp_path, restore_global_parameters
):
    """What all 120 pre-existing configs say. Honouring the key must leave them
    deriving exactly what they derived when it was ignored."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path, Architecture=GFX1250, ISA=[[12, 5, 0]])

    TensileModule.main([config, str(tmp_path / "out")])

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert CAP_MULTICAST not in info.archCaps
    assert CAP_FP4_32X16 not in info.asmCaps


def test_gpu_targets_overrides_the_config_architecture(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The flag is the more specific statement of intent, so a config tuned for v0
    must still be buildable for v1 without editing it."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path, Architecture=GFX1250_STRICT, ISA=[[12, 5, 0]])

    TensileModule.main([config, str(tmp_path / "out"), "--gpu-targets", GFX1250])

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert CAP_MULTICAST not in info.archCaps
    assert captured["archNames"] == [GFX1250]


def test_config_architecture_for_an_isa_not_being_built_is_ignored(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The key does not select the ISA, so a name for an ISA this build does not
    cover cannot be adopted -- that would apply an unrelated architecture's
    capabilities. Ignoring it is what happened before the key was honoured."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path, Architecture="gfx942", ISA=[[12, 5, 0]])

    TensileModule.main([config, str(tmp_path / "out")])

    assert captured["archNames"] == []
    assert CAP_MULTICAST not in captured["isaInfoMap"][ISA_GFX1250].archCaps


def test_config_architecture_naming_an_stepping_of_another_isa_is_rejected(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The one case where silently ignoring the name is not acceptable: it asks
    for an stepping, and ignoring it builds the shipping one instead."""
    TensileModule = _stub_tensile_pipeline(monkeypatch, {})
    config = _write_min_config(tmp_path, Architecture=GFX1250_STRICT, ISA=[[9, 4, 2]])

    with pytest.raises(ValueError) as excinfo:
        TensileModule.main([config, str(tmp_path / "out")])

    assert GFX1250_STRICT in str(excinfo.value)


@pytest.mark.parametrize("arch", ["gfx1250v1", "gfx1250V0", "gfx1250v", "gfx1250v0"])
def test_unrecognized_config_architecture_is_rejected(
    monkeypatch, tmp_path, restore_global_parameters, arch
):
    """The same near-miss names ``--gpu-targets`` rejects: each resolves to
    (12,5,0) by the ISA regex alone, so without a name check the config would
    quietly build the shipping stepping."""
    TensileModule = _stub_tensile_pipeline(monkeypatch, {})
    config = _write_min_config(tmp_path, Architecture=arch, ISA=[[12, 5, 0]])

    with pytest.raises(ValueError) as excinfo:
        TensileModule.main([config, str(tmp_path / "out")])

    assert arch in str(excinfo.value)


def test_mixed_steppings_in_the_config_architecture_are_rejected(
    monkeypatch, tmp_path, restore_global_parameters
):
    """One build is one stepping, whichever layer asked for both."""
    TensileModule = _stub_tensile_pipeline(monkeypatch, {})
    config = _write_min_config(
        tmp_path, Architecture=f"{GFX1250};{GFX1250_STRICT}", ISA=[[12, 5, 0]]
    )

    with pytest.raises(ValueError):
        TensileModule.main([config, str(tmp_path / "out")])


@pytest.mark.parametrize(
    "detected,expected",
    [
        (GFX1250_STRICT, {"gfx1250-strict_Cijk_A.yaml"}),
        (GFX1250, {"gfx1250_Cijk_A.yaml"}),
        ("gfx942", {"aquavanjaram_Cijk_A.yaml"}),
    ],
)
def test_the_summation_step_selects_exactly_one_steppings_logic_files(
    tmp_path, detected, expected
):
    """``gfx1250-strict`` is a literal prefix extension of ``gfx1250``, so the
    unanchored glob this step used to run matched both. On plain gfx1250 silicon
    that benchmarked the other stepping's solutions -- against code objects the
    agent cannot load -- and wrote the resulting model back into its logic files.
    Every logic filename is ``<codename>_...``, so the separator separates them."""
    import glob

    from tensilelite.Common.Architectures import gfxToSwCodename

    for name in (
        "gfx1250_Cijk_A.yaml",
        "gfx1250-strict_Cijk_A.yaml",
        "aquavanjaram_Cijk_A.yaml",
    ):
        (tmp_path / name).touch()

    pattern = os.path.join(str(tmp_path), "{}_*".format(gfxToSwCodename(detected)))
    assert {os.path.basename(p) for p in glob.glob(pattern)} == expected


# =========================================================================== #
# Which tool is asked, and what is kept of its answer. `GpuArch` is the source
# the rest of Tensile names architectures from, so what it decides here is what
# ends up in file names, directory names and `-mcpu`.
# =========================================================================== #
def _fakeTool(path, *lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + "".join(f"echo {line}\n" for line in lines))
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def rocmRoot(tmp_path, monkeypatch):
    """An empty ROCM_PATH, with nothing of interest left on PATH."""
    root = tmp_path / "rocm"
    root.mkdir()
    monkeypatch.setenv("ROCM_PATH", str(root))
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))
    return root


@pytest.mark.parametrize("layout", ["llvm/bin", "lib/llvm/bin"])
def test_amdgpu_arch_is_found_in_either_install_layout(rocmRoot, layout):
    """ROCm puts it under llvm/bin; TheRock and the Windows SDK under lib/llvm/bin."""
    _fakeTool(rocmRoot / layout / "amdgpu-arch", "gfx950")

    assert GpuArch.detect_gpu_archs() == ["gfx950"]


def test_the_install_is_searched_ahead_of_PATH(rocmRoot, tmp_path, monkeypatch):
    """Both amdgpu-arch layouts have to be tried before PATH is consulted at all.

    Resolving one layout the whole way to PATH before trying the next would let
    a stray amdgpu-arch beat the one inside the install ROCM_PATH names -- and
    the two layouts differ only by a "lib" prefix, so the miss is routine. A
    test pointing ROCM_PATH at a fixture would then be answered by the real
    machine, which is how this was found.
    """
    strayDir = tmp_path / "stray"
    _fakeTool(strayDir / "amdgpu-arch", "gfx942")
    monkeypatch.setenv("PATH", str(strayDir))

    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch", GFX1250_STRICT)

    assert GpuArch.detect_gpu_archs() == [GFX1250_STRICT]


def test_PATH_still_answers_when_the_install_has_neither_layout(rocmRoot, tmp_path, monkeypatch):
    strayDir = tmp_path / "stray"
    _fakeTool(strayDir / "amdgpu-arch", "gfx942")
    monkeypatch.setenv("PATH", str(strayDir))

    assert GpuArch.detect_gpu_archs() == ["gfx942"]


def test_the_stepping_suffix_survives_the_probe(rocmRoot):
    """gfx1250 and gfx1250-strict reject each other's code objects, so a name
    truncated to its hex part is not a smaller answer, it is a wrong one."""
    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch", GFX1250_STRICT)

    assert GpuArch.detect_gpu_archs() == [GFX1250_STRICT]
    assert GpuArch.detect_gpu_arch() == GFX1250_STRICT


# --- from the name a host reports to the target the build is asked for --------
#
# The two are different vocabularies: a probe names a configuration, GPU_TARGETS
# names a build target checked against a fixed list. These cover the failure
# that separating them was written for -- `invoke build-client` on a gfx950 node,
# where amdgpu-arch answers gfx950:sramecc+:xnack- and configure rejects the
# whole string, having only gfx950 and gfx950:xnack+ on its list.


@pytest.mark.parametrize(
    "reported,target",
    [
        ("gfx950:sramecc+:xnack-", "gfx950"),
        ("gfx942:sramecc+:xnack+", "gfx942"),
        ("gfx90a:xnack-", "gfx90a"),
        ("gfx950", "gfx950"),
        (f"{GFX1250_STRICT}:xnack-", GFX1250_STRICT),
        (f"{GFX1250}:sramecc+:xnack-", GFX1250),
    ],
)
def test_target_features_are_not_part_of_the_cmake_target(reported, target):
    """Features describe the agent, and the build adds the ones it wants itself."""
    assert GpuArch.cmake_gpu_target(reported) == target


@pytest.mark.parametrize("reported", [GFX1250, GFX1250_STRICT])
def test_the_stepping_survives_into_the_cmake_target(reported):
    """Trimming the name to its hex part here would build the other stepping,
    whose code objects the silicon rejects -- the opposite of the feature case,
    which is why one split cannot serve both."""
    assert GpuArch.cmake_gpu_target(reported) == reported


def test_every_device_is_reported_in_enumeration_order(rocmRoot):
    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch", "gfx950", "gfx942")

    assert GpuArch.detect_gpu_archs() == ["gfx950", "gfx942"]
    assert GpuArch.detect_gpu_arch() == "gfx950"


def test_repeated_devices_are_each_reported(rocmRoot):
    """One entry per agent, not per distinct architecture.

    Callers index this positionally to answer "what is device N", so collapsing
    a homogeneous four-GPU box to one entry makes every device but 0 undetectable.
    """
    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch", "gfx950", "gfx950", "gfx950")

    assert GpuArch.detect_gpu_archs() == ["gfx950", "gfx950", "gfx950"]


def test_a_list_valued_ROCM_PATH_is_searched_entry_by_entry(rocmRoot, tmp_path, monkeypatch):
    """ROCM_PATH holds an os.pathsep-separated list often enough that
    validateToolchain splits it -- and a box with two ROCm SDKs installed is
    both when it does and when picking the wrong one picks the wrong stepping.
    Reading it as a single directory name matches nothing and falls to PATH.
    """
    strayDir = tmp_path / "stray"
    _fakeTool(strayDir / "amdgpu-arch", "gfx942")
    monkeypatch.setenv("PATH", str(strayDir))

    second = tmp_path / "rocm-strict"
    _fakeTool(second / "lib/llvm/bin/amdgpu-arch", GFX1250_STRICT)
    monkeypatch.setenv("ROCM_PATH", os.pathsep.join([str(rocmRoot), str(second)]))

    assert GpuArch.detect_gpu_archs() == [GFX1250_STRICT]


def test_a_GPU_less_machine_reports_nothing(rocmRoot):
    """gfx000 is the placeholder such a host enumerates, not an architecture."""
    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch", GpuArch._PLACEHOLDER_ARCH)

    assert GpuArch.detect_gpu_archs() == []
    assert GpuArch.detect_gpu_arch() is None


def test_rocminfo_answers_when_amdgpu_arch_cannot(rocmRoot):
    """amdgpu-arch needs a device it can open, so it is not always the one that
    answers; rocminfo names the agent in a line this parses."""
    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch")  # runs, prints nothing
    _fakeTool(
        rocmRoot / "bin/rocminfo",
        "'  Name:                    {}'".format(GFX1250_STRICT),
    )

    assert GpuArch.detect_gpu_archs() == [GFX1250_STRICT]


def test_no_ROCm_at_all_is_reported_differently_from_no_GPU(rocmRoot, capsys):
    """Both answer None, and the two need different things done about them."""
    assert GpuArch.detect_gpu_arch() is None
    assert "Please install ROCm" in capsys.readouterr().err

    _fakeTool(rocmRoot / "lib/llvm/bin/amdgpu-arch")

    assert GpuArch.detect_gpu_arch() is None
    assert "Failed to detect" in capsys.readouterr().err


def _detectionReturning(monkeypatch, stdout, returncode=0):
    """Detection with the enumerator fallback wired to ``stdout``.

    ``detect_gpu_archs`` is silenced because it is consulted first: left alone it
    answers from the real device on any machine with a GPU, and the fixture would
    never be reached.

    The pin variables are cleared for the same reason: they reorder the sources,
    so a machine that happens to set one would otherwise change what these tests
    are measuring. Tests about the pins set them back.
    """
    import tensilelite.Common.Architectures as Arch

    class _Proc:
        pass

    _Proc.returncode = returncode
    _Proc.stdout = stdout
    monkeypatch.delenv("HSA_OVERRIDE_GFX_VERSION", raising=False)
    monkeypatch.delenv("ROCM_TARGET_LST", raising=False)
    monkeypatch.setattr(Arch, "detect_gpu_archs", lambda: [])
    monkeypatch.setattr(Arch, "run", lambda *a, **k: _Proc())
    return Arch


def test_the_stepping_survives_detection(monkeypatch):
    """The name used to be rebuilt from its ISA, and the two steppings share
    (12,5,0), so the rebuild reported gfx1250 for a gfx1250-strict agent. They
    reject each other's code objects, so that answer was silently wrong. What
    the tool said is now what detection reports.
    """
    Arch = _detectionReturning(monkeypatch, GFX1250_STRICT.encode() + b"\n")

    assert Arch.detectGlobalCurrentArch(0, "/my/enum") == GFX1250_STRICT
    # The ISA is still derivable from it, so the older callers are unaffected.
    assert tuple(Arch.detectGlobalCurrentISA(0, "/my/enum")) == ISA_GFX1250


def test_the_enumerator_is_asked_before_the_hardware(monkeypatch):
    """It is the only source that reads a target.lst or HSA_OVERRIDE_GFX_VERSION
    pin -- amdgpu-arch and rocminfo answer from the hardware. That is how a
    sandboxed image or a near-miss card is built for, so asking the hardware
    first would discard the pin without a word. It is also the tool
    --rocm-agent-enumerator names, which would otherwise do nothing.
    """
    Arch = _detectionReturning(monkeypatch, b"gfx90a\n")
    monkeypatch.setattr(Arch, "detect_gpu_archs", lambda: ["gfx942"])

    assert Arch.detectGlobalCurrentArch(0, "/my/enum") == "gfx90a"
    assert Arch.detectHostGfxArchs() == ["gfx90a"]


def test_the_hardware_answers_when_the_enumerator_cannot(monkeypatch):
    """The enumerator needs the render group and a device it can open, so it is
    not always the one that answers. Such a host used to fail detection outright.
    """
    Arch = _detectionReturning(monkeypatch, b"")
    monkeypatch.setattr(Arch, "detect_gpu_archs", lambda: ["gfx942"])

    assert Arch.detectGlobalCurrentArch(0, "/my/enum") == "gfx942"


def test_every_device_stays_addressable_on_a_homogeneous_box(monkeypatch):
    """Detection answers "what is device N" positionally, so the list it indexes
    has to keep one entry per agent. De-duplicating it first collapses a
    four-GPU box to a single entry, and `-d 1` upwards then fails to detect at
    all -- which is the ordinary way to tune on one GPU of a multi-GPU node.
    """
    Arch = _detectionReturning(monkeypatch, (GFX1250_STRICT + "\n").encode() * 4)

    for deviceId in range(4):
        assert Arch.detectGlobalCurrentArch(deviceId, "/my/enum") == GFX1250_STRICT

    # The set-shaped question still gets a set-shaped answer.
    assert Arch.detectHostGfxArchs() == [GFX1250_STRICT]


def test_a_mixed_box_names_each_device_separately(monkeypatch):
    """The two steppings cannot be told apart by ISA, so an index that slipped
    would hand one device the other's compiler target with nothing to catch it."""
    Arch = _detectionReturning(
        monkeypatch, "gfx950\n{}\ngfx1250\n".format(GFX1250_STRICT).encode()
    )

    assert Arch.detectGlobalCurrentArch(0, "/my/enum") == "gfx950"
    assert Arch.detectGlobalCurrentArch(1, "/my/enum") == GFX1250_STRICT
    assert Arch.detectGlobalCurrentArch(2, "/my/enum") == "gfx1250"


def test_a_labelled_enumerator_line_still_yields_its_architecture(monkeypatch):
    """hipinfo, the enumerator on Windows, prints properties as `key: value`.
    Splitting such a line at its colon to strip target features would keep the
    label and drop the name, leaving Windows with no detection at all."""
    Arch = _detectionReturning(monkeypatch, b"gcnArchName:                gfx1100\n")

    assert Arch.detectGlobalCurrentArch(0, "hipinfo") == "gfx1100"


def test_target_features_are_still_stripped_from_a_reported_name(monkeypatch):
    """The reason the colon was being split on in the first place."""
    Arch = _detectionReturning(monkeypatch, b"gfx942:sramecc+:xnack-\ngfx950[cu=64]\n")

    assert Arch.detectGlobalCurrentArch(0, "/my/enum") == "gfx942"
    assert Arch.detectGlobalCurrentArch(1, "/my/enum") == "gfx950"


def test_detection_falls_back_to_the_enumerator_when_nothing_else_answers(monkeypatch):
    """amdgpu-arch needs a device it can open and rocminfo needs the render
    group, so the enumerator is kept as the last source rather than dropped."""
    Arch = _detectionReturning(monkeypatch, b"gfx942\n")

    assert Arch.detectGlobalCurrentArch(0, "rocm_agent_enumerator") == "gfx942"


def test_detection_reports_the_architecture_the_enumerator_named(monkeypatch):
    """amdgpu-arch and rocminfo both print the full name; it is Tensile that used
    to throw it away by round-tripping through the ISA."""
    Arch = _detectionReturning(monkeypatch, b"gfx1250-strict\n")

    assert Arch.detectGlobalCurrentArch(0, "amdgpu-arch") == GFX1250_STRICT
    # The ISA is still derivable from it, so the older callers are unaffected.
    assert tuple(Arch.detectGlobalCurrentISA(0, "amdgpu-arch")) == ISA_GFX1250


def test_detection_refuses_a_name_that_only_looks_like_a_stepping(monkeypatch):
    """gfxToIsa runs a regex that stops at the first non-hex character, so
    gfx1250v1 resolves to (12,5,0) too. Accepting it on the strength of its ISA
    would build it as gfx1250 without a word; there is no such architecture, so
    failing loudly is the only honest answer."""
    Arch = _detectionReturning(monkeypatch, b"gfx1250v1\n")

    # Matched on the message: a bare `Exception` would also be satisfied by an
    # OSError out of `run`, which is a different failure entirely.
    with pytest.raises(Exception, match="Failed to detect current architecture"):
        Arch.detectGlobalCurrentArch(0, "amdgpu-arch")


def test_detection_failure_still_raises(monkeypatch):
    Arch = _detectionReturning(monkeypatch, b"", returncode=5)

    with pytest.raises(Exception, match="Failed to detect current architecture"):
        Arch.detectGlobalCurrentArch(0, "amdgpu-arch")


def test_auto_detect_tunes_for_the_architecture_it_found(
    monkeypatch, tmp_path, restore_global_parameters
):
    """With neither --gpu-targets nor ISA:, the enumerator is the only statement of
    what to build, and it names the architecture. Keeping only its ISA would tune
    gfx1250-strict silicon under gfx1250's capabilities and then build code
    objects that silicon rejects -- on the one path that runs on the very hardware
    it is tuning for."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    monkeypatch.setattr(
        TensileModule, "detectGlobalCurrentArch", lambda *a, **kw: GFX1250_STRICT
    )
    config = _write_min_config(tmp_path)

    TensileModule.main([config, str(tmp_path / "out")])

    assert captured["archNames"] == [GFX1250_STRICT]
    info = captured["isaInfoMap"][ISA_GFX1250]
    assert info.archCaps[CAP_MULTICAST] is False
    assert info.asmCaps[CAP_FP4_32X16] is False


def test_auto_detect_on_the_base_architecture_is_unchanged(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The regression guard: detection reporting a name rather than an ISA must
    leave every architecture that does not share one deriving exactly what it
    derived before."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    monkeypatch.setattr(
        TensileModule, "detectGlobalCurrentArch", lambda *a, **kw: GFX1250
    )
    config = _write_min_config(tmp_path)

    TensileModule.main([config, str(tmp_path / "out")])

    assert captured["archNames"] == [GFX1250]
    info = captured["isaInfoMap"][ISA_GFX1250]
    assert CAP_MULTICAST not in info.archCaps
    assert CAP_FP4_32X16 not in info.asmCaps


def test_auto_detect_still_rejects_a_misspelt_config_architecture(
    monkeypatch, tmp_path, restore_global_parameters
):
    """Auto-detect supplying the name must not cost the config its spellcheck.
    The key no longer decides which architecture is built here, but a typo in it
    is still a mistake worth reporting rather than silently dropping."""
    TensileModule = _stub_tensile_pipeline(monkeypatch, {})
    monkeypatch.setattr(
        TensileModule, "detectGlobalCurrentArch", lambda *a, **kw: GFX1250
    )
    config = _write_min_config(tmp_path, Architecture="gfx1250-stict")

    with pytest.raises(ValueError) as excinfo:
        TensileModule.main([config, str(tmp_path / "out")])

    assert "gfx1250-stict" in str(excinfo.value)


def test_tensile_entry_point_records_the_requested_names(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The tuning flow re-spawns TensileCreateLibrary for the client library, and
    the ISA cannot say which stepping this build is for. The requested names have
    to reach the steps so that the re-spawn can ask for the right one."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path)

    TensileModule.main(
        [config, str(tmp_path / "out"), "--gpu-targets", GFX1250_STRICT]
    )

    assert captured["archNames"] == [GFX1250_STRICT]


# Deliberately malformed inputs, not spellings this project uses: a suffix that is
# not a registered name, the wrong case, and a truncated suffix. The only correct
# spellings are GFX1250 and GFX1250_STRICT.
@pytest.mark.parametrize("target", ["gfx1250v1", "gfx1250V0", "gfx1250v", "gfx1250v0"])
def test_unknown_gpu_target_is_rejected(
    monkeypatch, tmp_path, restore_global_parameters, target
):
    """Every one of these resolves to ISA (12,5,0) through ``gfxToIsa`` (the regex
    stops at the first non-hex character), so an ISA check alone accepts them and
    silently builds v1. A typo in an stepping name must not produce the other
    stepping."""
    TensileModule = _stub_tensile_pipeline(monkeypatch, {})
    config = _write_min_config(tmp_path)

    with pytest.raises(ValueError, match=target):
        TensileModule.main([config, str(tmp_path / "out"), "--gpu-targets", target])


@pytest.mark.parametrize(
    "target",
    [
        "gfx942:sramecc+:xnack-",
        "gfx90a:sramecc+:xnack-",
        "gfx950[cu=64]",
        "gfx942[id=74a0]",
    ],
)
def test_qualified_gpu_targets_stay_accepted(
    monkeypatch, tmp_path, restore_global_parameters, target
):
    """Guarding against stepping typos must not narrow what a GPU target may be.
    The first two are the target-ID form ``rocm_agent_enumerator -v`` prints and a
    user copy-pastes from ``offload-arch``; the last two are the predicate form
    ``--architecture`` accepts. All four resolved to an ISA before the stepping
    split, so rejecting them would be a regression -- and would make the two
    flags disagree about what a GPU target is."""
    captured = {}
    TensileModule = _stub_tensile_pipeline(monkeypatch, captured)
    config = _write_min_config(tmp_path)

    TensileModule.main([config, str(tmp_path / "out"), "--gpu-targets", target])

    assert captured["archNames"] == [target]


def _logicFileName(architectureName, scheduleName, tag=""):
    return f"{scheduleName}_{architectureName}{tag}.yaml"


def _run_createlibrary(monkeypatch, tmp_path, arch, logicFiles=()):
    """Drives ``create_library.run.main()`` for one requested architecture with
    every expensive step stubbed. ``logicFiles`` writes minimal logic files
    (arch name, schedule name) into the logic dir; the real glob and filter run,
    so the selection observed is the production wiring's.

    A request covering two architectures that share an ISA takes the fan-out
    instead, which ``run()`` returns straight after: the groups are recorded and
    the spawning stubbed out, since the real one would hand a child pytest's own
    argv. Stubbed unconditionally so no test can spawn a build by accident.
    """
    from unittest.mock import MagicMock

    import tensilelite.create_library.run as RunModule

    logic_dir = tmp_path / "logic"
    logic_dir.mkdir()
    for architectureName, scheduleName, *tag in logicFiles:
        # The filter reads only the third sequence item (CustomYamlLoader's
        # load_logic_gfx_arch), so a full logic file is not needed to exercise
        # it; the ScheduleName is written anyway to keep the file well formed.
        (logic_dir / _logicFileName(architectureName, scheduleName, *tag)).write_text(
            "- {MinimumRequiredVersion: 4.33.0}\n"
            f"- {scheduleName}\n"
            f"- {architectureName}\n"
        )
    captured = {}
    writeSignature = inspect.signature(RunModule.writeSolutionsAndKernelsTCL)

    class _Stop(Exception):
        """Ends run() once both observations are made, so the test does not have
        to stub the whole tail of the function."""

    def _capture_gp(_arguments, isaInfoMap):
        captured["isaInfoMap"] = isaInfoMap

    def _capture_archs(*args, **kwargs):
        # Bound by name against the real signature, captured above before the
        # patch: the argument's position is an implementation detail of
        # writeSolutionsAndKernelsTCL and reading it positionally makes this
        # break confusingly when that signature grows.
        captured["cmdlineArchs"] = writeSignature.bind(*args, **kwargs).arguments[
            "cmdlineArchs"
        ]
        raise _Stop

    monkeypatch.setattr(
        RunModule,
        "parseArguments",
        lambda: {
            "PrintLevel": 1,
            "OutputPath": str(tmp_path / "out"),
            "CxxCompiler": "/fake/hipcc",
            "CCompiler": "/fake/hipcc",
            "OffloadBundler": "/fake/clang-offload-bundler",
            "Assembler": "/fake/assembler",
            "CodeObjectVersion": "4",
            "BuildIdKind": "sha1",
            "AsmDebug": False,
            "AsanBuild": False,
            "Architecture": arch,
            "LogicPath": str(logic_dir),
            "LogicFormat": "yaml",
            "LibraryFormat": "msgpack",
            "CpuThreads": 1,
            "LazyLibraryLoading": True,
            "GenSolTable": False,
            "Experimental": False,
            "LogicFilter": "*",
            "DisableAsmComments": False,
            "UseCompression": False,
            "KeepBuildTmp": False,
        },
    )
    monkeypatch.setattr(RunModule, "setVerbosity", lambda *a, **kw: None)
    monkeypatch.setattr(
        RunModule,
        "validateToolchain",
        lambda *a: ("/fake/hipcc", None, "/fake/bundler", None),
    )
    monkeypatch.setattr(RunModule, "makeIsaInfoMap", lambda _isas, _cxx: _stub_iim())
    monkeypatch.setattr(RunModule, "assignGlobalParameters", _capture_gp)
    monkeypatch.setattr(RunModule, "makeAssemblyToolchain", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(RunModule, "makeSourceToolchain", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(RunModule, "KernelWriterAssembly", lambda *a, **kw: MagicMock())
    def _capture_logic_files(logicFiles, *a, **kw):
        captured["logicFiles"] = [Path(f).name for f in logicFiles]
        return ([], {GFX1250: MagicMock(solutions={}, lazyLibraries={})}, {})

    monkeypatch.setattr(
        RunModule, "generateLogicDataAndSolutions", _capture_logic_files
    )
    monkeypatch.setattr(
        RunModule, "generateKernelObjectsFromSolutions", lambda *a, **kw: []
    )
    monkeypatch.setattr(RunModule, "generateKernelHelperObjects", lambda *a, **kw: [])
    monkeypatch.setattr(RunModule, "copyStaticFiles", lambda *a, **kw: [])
    monkeypatch.setattr(RunModule, "writeSolutionsAndKernelsTCL", _capture_archs)

    monkeypatch.setattr(
        RunModule,
        "_buildGroupsSeparately",
        lambda groups, _jobs, argv=None: captured.__setitem__("groups", groups),
    )

    try:
        RunModule.main()
    except _Stop:
        pass

    return captured


def test_createlibrary_entry_point_applies_the_strict_overrides(
    monkeypatch, tmp_path, restore_global_parameters
):
    """``TensileCreateLibrary --architecture=gfx1250-strict`` must derive its solutions
    under v0 capabilities; this is the second of the two entry points, and it
    reaches the capability map by a different route than ``main()``."""
    captured = _run_createlibrary(monkeypatch, tmp_path, GFX1250_STRICT)

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert info.archCaps[CAP_MULTICAST] is False
    assert info.asmCaps[CAP_FP4_32X16] is False


def test_createlibrary_entry_point_forwards_the_requested_name(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The stepping name has to reach the kernel writers intact: it is what they
    hand ``--offload-arch``, and it is the only thing that decides the ELF machine
    code the code objects carry. Normalizing it to gfx1250 here would assemble the
    whole build for silicon that cannot load it."""
    captured = _run_createlibrary(monkeypatch, tmp_path, GFX1250_STRICT)

    assert captured["cmdlineArchs"] == [GFX1250_STRICT]


def test_createlibrary_entry_point_hands_stinkytofu_the_stepping_name(
    monkeypatch, tmp_path, restore_global_parameters
):
    """StinkyTofu picks its cost table, and KernelWriter the scaled-WMMA
    workaround, by this name; the shared ISA would give them gfx1250's."""
    from tensilelite.Common.GlobalParameters import globalParameters

    _run_createlibrary(monkeypatch, tmp_path, GFX1250_STRICT)

    assert globalParameters["StinkyTofuArchName"] == GFX1250_STRICT


def test_createlibrary_entry_point_leaves_gfx1250_capabilities_untouched(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The same route for a plain gfx1250 build must invent neither key, so this
    entry point is byte-identical to before the split as well."""
    captured = _run_createlibrary(monkeypatch, tmp_path, GFX1250)

    info = captured["isaInfoMap"][ISA_GFX1250]
    assert CAP_MULTICAST not in info.archCaps
    assert CAP_FP4_32X16 not in info.asmCaps
    assert captured["cmdlineArchs"] == [GFX1250]


# One logic tree holds both steppings' tuning, so every selection test below
# runs against a directory holding both: what has to be pinned is the partition,
# not that a lone file survives. Each entry is (ArchitectureName, ScheduleName),
# and each stepping declares its own name -- the two are separate architectures
# here, and sharing an ISA is not enough to make them share tuning.
_ARCH_LOGIC = (GFX1250, GFX1250)
_STRICT_LOGIC = (GFX1250_STRICT, GFX1250_STRICT)
_OTHER_ARCH_LOGIC = ("gfx942", "aquavanjaram")


def test_strict_build_selects_only_the_steppings_logic(
    monkeypatch, tmp_path, restore_global_parameters
):
    """Excluding the base architecture's own logic is the half that fails
    silently: those solutions were selected under capabilities the stepping does
    not have, and the build would report success having shipped them.

    It rests on ``archMatch`` comparing whole names -- a prefix match would let
    a request for ``gfx1250-strict`` claim ``gfx1250``'s logic as well.
    """
    captured = _run_createlibrary(
        monkeypatch, tmp_path, GFX1250_STRICT, logicFiles=[_ARCH_LOGIC, _STRICT_LOGIC]
    )

    assert captured["logicFiles"] == [_logicFileName(*_STRICT_LOGIC)]


def test_gfx1250_build_selects_only_the_architectures_logic(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The mirror, and the isolation gfx1250 needs: gfx1250-strict's logic sits
    in the same tree, so a plain gfx1250 build globs it up unless the declared
    architecture excludes it. It would otherwise ship strict-derived solutions
    in every gfx1250 library built after the stepping lands.
    """
    captured = _run_createlibrary(
        monkeypatch, tmp_path, GFX1250, logicFiles=[_ARCH_LOGIC, _STRICT_LOGIC]
    )

    assert captured["logicFiles"] == [_logicFileName(*_ARCH_LOGIC)]


def test_all_build_fans_out_to_cover_the_stepping(
    monkeypatch, tmp_path, restore_global_parameters
):
    """``all`` is the default distribution build -- ``install.sh`` passes it --
    and it covers the stepping, which no single run can name beside the
    architecture it steps from. So it must reach the selection twice, once per
    group, rather than once with the stepping quietly dropped: dropped, the
    default build ships no gfx1250-strict code objects at all.

    What each of those runs then selects is pinned by the two tests above.
    """
    captured = _run_createlibrary(
        monkeypatch,
        tmp_path,
        "all",
        logicFiles=[_ARCH_LOGIC, _STRICT_LOGIC, _OTHER_ARCH_LOGIC],
    )

    groups = captured["groups"]
    assert len(groups) == 2
    assert GFX1250 in groups[0] and "gfx942" in groups[0]
    assert groups[1] == [GFX1250_STRICT]


def test_stepping_selection_spares_other_architectures(
    monkeypatch, tmp_path, restore_global_parameters
):
    """A multi-architecture build that includes the stepping must still consume
    every other architecture's logic. Tightening the name comparison to exclude
    the stepping's base is what could take these with it.
    """
    captured = _run_createlibrary(
        monkeypatch,
        tmp_path,
        f"gfx942_{GFX1250_STRICT}",
        logicFiles=[_ARCH_LOGIC, _STRICT_LOGIC, _OTHER_ARCH_LOGIC],
    )

    assert sorted(captured["logicFiles"]) == sorted(
        [_logicFileName(*_STRICT_LOGIC), _logicFileName(*_OTHER_ARCH_LOGIC)]
    )


def test_strict_build_ignores_an_unrelated_architectures_logic_files(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The control for the rule above: it must stay a match on the requested
    name, not degrade into accepting whatever logic is on disk."""
    captured = _run_createlibrary(
        monkeypatch, tmp_path, GFX1250_STRICT, logicFiles=[_OTHER_ARCH_LOGIC]
    )

    assert captured["logicFiles"] == []


# =========================================================================== #
# Tuning flow. `Tensile` re-spawns `TensileCreateLibrary` to build the client
# library from the logic it just tuned. That re-spawn is a fresh process whose
# only statement of what to build is `--architecture=`, so it is the one place
# the stepping can be lost after being correctly applied everywhere else.
# =========================================================================== #
def test_client_library_is_rebuilt_for_the_requested_stepping():
    assert archNameForIsa(ISA_GFX1250, [GFX1250_STRICT]) == GFX1250_STRICT


def test_client_library_target_falls_back_to_the_isa_derived_name():
    """The ISA and auto-detect entry paths never learn a name, so the ISA-derived
    target stays the default rather than the lookup being mandatory. An empty
    list, an explicit None, and an omitted argument all have to behave that way."""
    assert archNameForIsa(ISA_GFX1250, []) == GFX1250
    assert archNameForIsa(ISA_GFX1250, None) == GFX1250
    assert archNameForIsa(ISA_GFX1250) == GFX1250


def test_client_library_target_ignores_names_from_other_architectures():
    """A multi-architecture build must not label this ISA with an unrelated
    requested name; the lookup is keyed by ISA, not by position."""
    assert archNameForIsa(ISA_GFX1250, ["gfx942"]) == GFX1250


def test_client_library_target_ignores_qualifiers_of_other_architectures():
    """Only a stepping needs a name the ISA cannot express. Forwarding a requested
    qualifier verbatim would rebuild the client library for one xnack setting where
    an xnack-agnostic code object is wanted -- and since the library directory and
    the .co filter both still resolve, that surfaces when the device loads it, not
    at build time."""
    assert archNameForIsa(IsaVersion(9, 4, 2), ["gfx942:xnack+"]) == "gfx942"


def test_client_library_target_keeps_the_stepping_under_a_predicate():
    """The predicate is dropped -- the re-spawn resolves logic files itself, and an
    unqualified name is what every other architecture already gets here -- but the
    stepping must survive, or the tuning flow rebuilds the client library for the
    shipping stepping while reporting the stepping."""
    assert archNameForIsa(ISA_GFX1250, ["gfx1250-strict[cu=64]"]) == GFX1250_STRICT


def test_client_library_target_picks_the_name_matching_the_rebuilt_isa():
    """A multi-architecture build (``--gpu-targets 'gfx942;gfx1250-strict'`` is allowed,
    the ISAs differ) must resolve the name for the ISA actually being rebuilt.
    Taking the sole requested name, or the first one, would rebuild gfx1250-strict's
    client library against the shipping stepping the moment a second architecture is
    asked for -- silently, since the name it lands on is still a valid target."""
    both = ["gfx942", GFX1250_STRICT]

    assert archNameForIsa(ISA_GFX1250, both) == GFX1250_STRICT
    # The other ISA rebuilds gfx942, which needs no alias, so the gfx1250-strict
    # name in the same list must not follow it there.
    assert archNameForIsa(IsaVersion(9, 4, 2), both) == "gfx942"


def test_client_writer_receives_the_requested_names(monkeypatch, tmp_path):
    """The names travel as an argument rather than through globalParameters, so
    nothing else can clobber them; this pins the single hop between the entry point
    and the re-spawn."""
    import types

    TensileModule = importlib.import_module("tensilelite.run")

    captured = {}
    monkeypatch.setattr(
        TensileModule.ClientWriter,
        "main",
        lambda *a, **kw: captured.update(kw),
    )

    TensileModule.executeStepsInConfig(
        {"LibraryClient": None},
        tmp_path,
        types.SimpleNamespace(assembler="assembler"),
        types.SimpleNamespace(compiler="compiler"),
        _stub_iim(),
        "cc",
        types.SimpleNamespace(),
        0,
        {},
        archNames=[GFX1250_STRICT],
    )

    assert captured["archNames"] == [GFX1250_STRICT]


# =========================================================================== #
# Logic-file architecture names. A logic file declares the architecture it was
# tuned for, and gfx1250-strict declares itself -- it is not gfx1250 tuning with
# a tag on it. That is what makes the two agree: masterLibraries is keyed by the
# declared name and the per-architecture writes are keyed by the requested name,
# so a file that declared the ISA-derived name instead would key a library no
# write ever addresses, and the build would ship an empty subtree in silence.
# =========================================================================== #
SCHEDULE_NAME = "Aldebaran_Cijk_Ailk_Bljk_SB"


@pytest.fixture
def _restore_type_mismatch_collector():
    """``generateLogicDataAndSolutions`` resets Solution.py's module-level type
    mismatch collector and replaces it with its own aggregate. Sibling suites reset
    it in setup rather than teardown, so today nothing breaks -- restore it anyway
    rather than depend on that."""
    from tensilelite.SolutionStructs.Solution import (
        getTypeMismatchCollector,
        mergeTypeMismatchCollector,
        resetTypeMismatchCollector,
    )

    saved = copy.deepcopy(getTypeMismatchCollector())
    yield
    resetTypeMismatchCollector()
    mergeTypeMismatchCollector(saved)


def _generateLogicData(monkeypatch, *architectureNames):
    """Runs the real merge loop over one synthetic parsed logic file per name.

    Built as the real ``LibraryIO.LibraryLogic`` rather than a bare tuple, so the
    stub cannot drift from the parser's contract and a refactor from positional to
    field access does not look like a production failure.
    """
    from unittest.mock import MagicMock

    import tensilelite.LibraryIO as LibraryIO
    import tensilelite.create_library.run as RunModule

    libraries = {}
    parsed = []
    for name in architectureNames:
        libraries[name] = MagicMock(solutions={}, lazyLibraries={})
        parsed.append(
            LibraryIO.LibraryLogic(
                schedule=SCHEDULE_NAME,
                architecture=name,
                problemType=MagicMock(),
                solutions=[],
                exactLogic=None,
                library=libraries[name],
                typeMismatches={},
            )
        )
    monkeypatch.setattr(RunModule, "ParallelMap2", lambda _fn, _iter, *a, **kw: parsed)
    args = {
        "Architecture": GFX1250,
        "CodeObjectVersion": "4",
        "LazyLibraryLoading": True,
        "GenSolTable": False,
    }
    result = RunModule.generateLogicDataAndSolutions(
        ["fake.yaml"] * len(parsed), args, MagicMock(), _stub_iim()
    )
    return result, libraries


@pytest.mark.parametrize(
    "stepping, architecture",
    sorted((n, steppingArchOf(n)) for n in architectureMap if steppingArchOf(n)),
)
def test_logic_file_naming_the_stepping_keys_its_own_library(
    monkeypatch, _restore_type_mismatch_collector, stepping, architecture
):
    """A stepping is an architecture here, so its logic keys a library of its own
    rather than merging into its base's. Sharing a key is the failure to avoid:
    the two are tuned under different capabilities, and one write would land on
    whichever name the writes happen to be gated on.

    Driven from the alias table so a second stepping is covered the day it is
    added, not the day someone remembers this test.
    """
    (_, masterLibraries, _), _ = _generateLogicData(monkeypatch, stepping)

    assert list(masterLibraries) == [stepping]
    assert architecture not in masterLibraries


def test_logic_file_naming_the_architecture_is_accepted(
    monkeypatch, _restore_type_mismatch_collector
):
    """The control: the base architecture's own logic still keys its own library,
    unaffected by the stepping sharing its ISA."""
    (_, masterLibraries, _), _ = _generateLogicData(monkeypatch, GFX1250)

    assert list(masterLibraries) == [GFX1250]


def test_fallback_logic_is_still_merged_and_popped(
    monkeypatch, _restore_type_mismatch_collector
):
    """``fallback`` is the one architecture name deliberately designed not to name
    an architecture, so it is what an over-broad guard breaks first.

    Paired with a real architecture on purpose: alone, the fallback handling is a
    merge over an empty loop followed by a pop, so an empty result cannot tell
    "handled" apart from "silently discarded".
    """
    (_, masterLibraries, _), libraries = _generateLogicData(
        monkeypatch, GFX1250, "fallback"
    )

    assert list(masterLibraries) == [GFX1250]
    libraries[GFX1250].merge.assert_called_once_with(libraries["fallback"])


# =========================================================================== #
# The one place the ISA-derived name is still the right answer: the Processor
# predicate inside the master library. The runtime derives its own Processor by
# substring match on the agent name, so a gfx1250-strict agent reports
# Processor::gfx1250 -- there is no gfx1250-strict enumerator in AMDGPU.hpp, and
# the msgpack loader hard-fails on an enum name its table does not list. The two
# steppings are kept apart by their directories, not by this predicate.
# =========================================================================== #
def _hardwareRowFor(arch):
    from unittest.mock import MagicMock

    from tensilelite.SolutionLibrary import MasterSolutionLibrary

    return MasterSolutionLibrary.hardware(
        {"ArchitectureName": arch, "CUCount": None},
        MagicMock(),
        "TensileLibrary_lazy",
        lazyLibrary=True,
    )


def test_a_steppings_predicate_names_the_architecture_it_shares_an_isa_with():
    """Writing "gfx1250-strict" here would make the .dat unloadable: the enum
    table in Serialization/Predicates.hpp has no such case, and the loader turns
    an unlisted name into a null library and a bare "Could not initialize Tensile
    library" with no mention of the cause."""
    lib, _ = _hardwareRowFor(GFX1250_STRICT)

    processor = lib.rows[0]["predicate"].value
    assert processor.tag == "Processor"
    assert processor.value == GFX1250

    # Identical to the base architecture's, which is what lets one runtime
    # Processor value serve both steppings.
    baseLib, _ = _hardwareRowFor(GFX1250)
    assert baseLib.rows[0]["predicate"].value.value == GFX1250


def test_a_steppings_placeholder_name_carries_the_stepping():
    """The sibling invariant, and the reason the two must not be unified: the
    shard filename does take the requested name, so TensileCreateLibrary's Mapping
    filter (``endswith("_" + archName)``) keeps the stepping's entries. Predicate
    and filename deliberately disagree."""
    _, placeholderName = _hardwareRowFor(GFX1250_STRICT)

    assert placeholderName == "TensileLibrary_lazy_" + GFX1250_STRICT


# =========================================================================== #
# Architecture identity. gfx1250 and gfx1250-strict share ISA 12.5.0, so the ISA
# names neither the compiler target, nor the code object, nor the output subtree.
# archNamesByIsa() carries the requested name to all three. It is the identity
# for every architecture that does not share its ISA, which is what keeps their
# output byte-identical.
# =========================================================================== #
def test_arch_names_by_isa_is_identity_for_ordinary_archs():
    """An ordinary build maps every ISA back to the name it was asked for, so
    threading the map through the writers cannot move or rename a single
    non-stepping artifact."""
    from tensilelite.Common.Architectures import SUPPORTED_ISA, archNamesByIsa

    for isa in SUPPORTED_ISA:
        if isa == ISA_GFX1250:
            continue
        name = isaToGfx(isa)
        assert archNamesByIsa([name]) == {isa: name}


def test_arch_names_by_isa_names_the_stepping_not_its_base():
    """The whole point: 12.5.0 resolves to whichever of the two architectures was
    requested, so a strict build never falls back onto gfx1250's name."""
    from tensilelite.Common.Architectures import archNamesByIsa

    assert archNamesByIsa([GFX1250_STRICT]) == {ISA_GFX1250: GFX1250_STRICT}
    assert archNamesByIsa([GFX1250]) == {ISA_GFX1250: GFX1250}


def test_arch_names_by_isa_drops_qualifiers_and_predicates():
    """Qualifiers name an architecture the ISA already describes; forwarding
    gfx942:xnack+ to --offload-arch would pin the code object to one xnack setting
    instead of leaving it xnack-agnostic. Predicates are resolved elsewhere."""
    from tensilelite.Common.Architectures import archNamesByIsa

    assert archNamesByIsa(["gfx942:xnack+", "gfx942:xnack-"]) == {
        gfxToIsa("gfx942"): "gfx942"
    }
    assert archNamesByIsa([GFX1250_STRICT + "[cu=64]"]) == {
        ISA_GFX1250: GFX1250_STRICT
    }


def test_a_build_matching_no_logic_files_says_so(
    monkeypatch, tmp_path, capsys, restore_global_parameters
):
    """It otherwise exits 0 having written a subtree with no master and no
    Mapping, and the only trace is a zero in the log that looks like every other
    zero-match build. A strict build is the likely victim: it is the one whose
    logic lives in a tree of its own, so a path or filter mistake matches nothing
    at all rather than merely less than expected."""
    _run_createlibrary_to_writes(
        monkeypatch, tmp_path, GFX1250_STRICT, GFX1250_STRICT, "prefix_" + GFX1250_STRICT
    )

    warning = capsys.readouterr().out
    assert "No logic files matched" in warning, warning
    assert GFX1250_STRICT in warning, warning


def test_arch_names_by_isa_rejects_two_architectures_sharing_one_isa():
    """One key cannot name both. Keeping either silently would give the master and
    the mapping the requested names -- those loops iterate the names -- while the
    assembler target, the code object filename and its subtree all resolved
    through this one key, so one architecture would ship a library whose kernels
    were assembled for, and written under, the other."""
    from tensilelite.Common.Architectures import archNamesByIsa

    with pytest.raises(ValueError, match="share ISA"):
        archNamesByIsa([GFX1250, GFX1250_STRICT])
    # A predicate must not be able to hide the conflict.
    with pytest.raises(ValueError, match="share ISA"):
        archNamesByIsa([GFX1250_STRICT + "[cu=64]", GFX1250])


# =========================================================================== #
# Scratch space. The runs covering two architectures that share an ISA write one
# output directory, so each has to keep its intermediates to itself: kernel
# basenames are derived from the ISA, making them identical across the two while
# the machine code inside differs.
# =========================================================================== #
def test_two_steppings_get_different_scratch_directories():
    """The collision this exists to prevent: same output directory, same kernel
    basenames, different machine code."""
    from tensilelite.create_library.run import buildTmpDir

    assert buildTmpDir("/out/Tensile", [GFX1250]) != buildTmpDir(
        "/out/Tensile", [GFX1250_STRICT]
    )


def test_scratch_directory_ignores_order_and_qualifiers():
    """One run's scratch has to resolve to one directory however its
    architectures were spelled, or the cleanup would not find what the writer
    made."""
    from tensilelite.create_library.run import buildTmpDir

    assert buildTmpDir("/out/Tensile", ["gfx942", GFX1250]) == buildTmpDir(
        "/out/Tensile", [GFX1250, "gfx942"]
    )
    assert buildTmpDir("/out/Tensile", ["gfx942:xnack+", "gfx942:xnack-"]) == (
        buildTmpDir("/out/Tensile", ["gfx942"])
    )


def test_scratch_stays_under_the_output_directory():
    """It is removed with rmtree, so the tag must not be able to steer that
    anywhere but inside build_tmp."""
    from tensilelite.create_library.run import buildTmpDir

    path = buildTmpDir("/out/Tensile", [GFX1250_STRICT])

    assert path.parent == Path("/out/Tensile/build_tmp")
    assert path.name.isascii() and "/" not in path.name and ".." not in path.name


def test_scratch_keeps_its_old_name_when_no_stepping_was_asked_for():
    """Every architecture set that could be built before steppings existed has to
    land where it always did, or upgrading orphans the scratch of every build in
    flight and every tool that reaches into it by path."""
    from tensilelite.create_library.run import buildTmpDir

    for archs in ([], ["gfx942"], ["gfx942", "gfx950", "gfx1200"], ["gfx942:xnack+"]):
        assert buildTmpDir("/out/Tensile", archs) == Path("/out/Tensile/build_tmp/TENSILE")


def test_only_the_stepping_side_of_a_shared_isa_is_renamed():
    """The two runs covering a shared ISA never occupy one group, so naming only
    the stepping's group apart is enough to separate them -- and it leaves the
    other run on the path it had."""
    from tensilelite.create_library.run import buildTmpDir

    assert buildTmpDir("/out/Tensile", [GFX1250]) == Path("/out/Tensile/build_tmp/TENSILE")
    assert buildTmpDir("/out/Tensile", [GFX1250_STRICT]) == (
        Path(f"/out/Tensile/build_tmp/TENSILE-{GFX1250_STRICT}")
    )


def test_scratch_name_survives_an_output_path_with_no_stem():
    """Path("/").stem is empty, and "<root>" / "" is "<root>" -- the run would
    take the shared parent as its own scratch and rmtree a sibling's work."""
    from tensilelite.create_library.run import buildTmpDir

    for outputPath in ("/", ""):
        path = buildTmpDir(outputPath, [GFX1250_STRICT])
        assert path.name and path.parent.name == "build_tmp"


def test_scratch_name_ignores_architectures_the_table_does_not_know():
    """An architecture spec is free text and gfxToIsa reads only the leading gfx
    digits, so "gfx1250/.." parses as a stepping. The name reaches rmtree, so
    only names the table vouches for may reach the name."""
    from tensilelite.create_library.run import buildTmpDir

    for hostile in ("gfx1250/..", "gfx1250-../..", "gfx1250 ", "../gfx1250-x"):
        path = buildTmpDir("/out/Tensile", [hostile])
        assert path.parent == Path("/out/Tensile/build_tmp")
        assert "/" not in path.name and ".." not in path.name


def test_gfx_names_that_spell_no_version_are_not_an_error():
    """buildTmpDir asks whether a spec is a stepping, so gfxToIsa has to answer
    for anything a user can type. The hex digits its pattern accepts are not all
    parseable as a version, and the promise it makes for those is None."""
    from tensilelite.Common.Architectures import gfxToIsa

    assert gfxToIsa("gfx1250") == (12, 5, 0)
    assert gfxToIsa("gfx90a") == (9, 0, 10)
    for unparseable in ("gfxabc", "gfxa00", "gfxbeef"):
        assert gfxToIsa(unparseable) is None


def _scratch_tree(tmp_path, archs):
    """An output directory holding this run's scratch and a sibling's, both
    populated, so a cleanup that takes too much is visible as the sibling's
    file disappearing."""
    from tensilelite.create_library.run import buildTmpDir, buildTmpRoot

    mine = buildTmpDir(tmp_path / "Tensile", archs)
    sibling = buildTmpRoot(tmp_path / "Tensile") / "SIBLING"
    for d in (mine, sibling):
        d.mkdir(parents=True)
        (d / "kernel.s").write_text("")
    return mine, sibling


def test_a_solo_run_reclaims_the_whole_scratch_tree(tmp_path):
    """Nothing else is writing here, so the tree goes whole -- which is also what
    reclaims scratch an earlier build left under a name this run never uses."""
    from tensilelite.create_library.run import buildTmpRoot, removeScratch

    mine, sibling = _scratch_tree(tmp_path, [GFX1250_STRICT])

    assert removeScratch(tmp_path / "Tensile", mine) is True
    assert not sibling.exists()
    assert not buildTmpRoot(tmp_path / "Tensile").exists()


def test_a_fanned_out_child_leaves_its_siblings_scratch_alone(monkeypatch, tmp_path):
    """The whole reason the children are marked: a sibling group is assembling
    into the same parent right now, and kernel basenames come from the ISA, so
    taking the parent would delete files a live build is still writing."""
    from tensilelite.create_library import run as Run

    mine, sibling = _scratch_tree(tmp_path, [GFX1250_STRICT])
    monkeypatch.setenv(Run._GROUP_BUILD_ENV, "1")

    assert Run.removeScratch(tmp_path / "Tensile", mine) is True
    assert not mine.exists()
    assert (sibling / "kernel.s").is_file()
    # The parent stays for whichever of the two finishes last.
    assert Run.buildTmpRoot(tmp_path / "Tensile").is_dir()


def test_the_last_child_out_takes_the_shared_parent(monkeypatch, tmp_path):
    """Left behind by every child that is not last, the parent would otherwise
    survive every fan-out as an empty directory in the output tree."""
    from tensilelite.create_library import run as Run

    mine, sibling = _scratch_tree(tmp_path, [GFX1250_STRICT])
    shutil.rmtree(sibling)
    monkeypatch.setenv(Run._GROUP_BUILD_ENV, "1")

    assert Run.removeScratch(tmp_path / "Tensile", mine) is True
    assert not Run.buildTmpRoot(tmp_path / "Tensile").exists()


def test_a_run_that_wrote_no_scratch_says_so_rather_than_removing_something(tmp_path):
    """The caller reports the absence, so it has to be distinguishable from a
    successful removal rather than inferred from the directory being gone."""
    from tensilelite.create_library.run import buildTmpDir, removeScratch

    assert removeScratch(
        tmp_path / "Tensile", buildTmpDir(tmp_path / "Tensile", [GFX1250_STRICT])
    ) is False


# =========================================================================== #
# MatchTable naming. Multi-group builds share a working directory and each
# child restarts solution re-indexing from 0, so a stepping child writing plain
# MatchTable.yaml would overwrite the base group's lookup table. Solo runs keep
# MatchTable.yaml so single-arch tuning tools work unchanged.
# =========================================================================== #


def test_match_table_name_suffixes_only_stepping_group_builds(monkeypatch):
    """Solo runs always write MatchTable; group builds suffix only stepping groups."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups
    from tensilelite.create_library import run as Run

    monkeypatch.delenv(Run._GROUP_BUILD_ENV, raising=False)
    for archs in ([], ["gfx942"], [GFX1250], [GFX1250_STRICT], [f"{GFX1250_STRICT}:xnack-"]):
        assert Run.matchTableName(archs) == "MatchTable"

    monkeypatch.setenv(Run._GROUP_BUILD_ENV, "1")
    for base_archs in ([], ["gfx942"], [GFX1250], SUPPORTED_GFX):
        assert Run.matchTableName(base_archs) == "MatchTable"

    for stepping_archs in (
        [GFX1250_STRICT],
        [f"{GFX1250_STRICT}:xnack-"],
        [f"{GFX1250_STRICT}[cu=64]"],
    ):
        assert Run.matchTableName(stepping_archs) == f"MatchTable_{GFX1250_STRICT}"

    all_names = [Run.matchTableName(g) for g in isaCollisionFreeGroups(["all"])]
    assert set(all_names) == {"MatchTable", f"MatchTable_{GFX1250_STRICT}"}

    for hostile in ("gfx1250/..", "gfx1250-../..", "../gfx1250-x"):
        assert Run.matchTableName([hostile]) == "MatchTable"


def test_generate_logic_data_writes_the_group_scoped_match_table(monkeypatch, tmp_path):
    """Group children write distinct tables; solo runs clean stale suffixed tables."""
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from tensilelite.create_library import run as Run

    monkeypatch.chdir(tmp_path)
    written = {}
    monkeypatch.setattr(
        Run.LibraryIO,
        "write",
        lambda name, data, *a, **kw: written.__setitem__(name, dict(data)),
    )

    def _fake_parsed(arch_name, src_name, local_idx):
        orig = MagicMock()
        orig.get.return_value = None
        sol = SimpleNamespace(
            index=99, srcName=src_name, libraryLogicIndex=local_idx, originalSolution=orig
        )
        lib = SimpleNamespace(solutions={0: sol}, lazyLibraries={}, version=None)
        return (None, arch_name, None, None, None, lib, {})

    def _run_group(arch_spec, parsed_entries, *, group_build=True, gen_sol_table=True):
        if group_build:
            monkeypatch.setenv(Run._GROUP_BUILD_ENV, "1")
        else:
            monkeypatch.delenv(Run._GROUP_BUILD_ENV, raising=False)
        monkeypatch.setattr(
            Run, "ParallelMap2", lambda _fn, _it, _msg, return_as=None: iter(parsed_entries)
        )
        args = {
            "Architecture": arch_spec,
            "LazyLibraryLoading": True,
            "CodeObjectVersion": "4",
            "GenSolTable": gen_sol_table,
        }
        Run.generateLogicDataAndSolutions(["dummy.yaml"] * len(parsed_entries), args, None, {})

    sibling_table = tmp_path / f"MatchTable_{GFX1250_STRICT}.yaml"
    sibling_table.write_text("{}\n")
    _run_group(GFX1250, [_fake_parsed(GFX1250, "gfx1250_logic.yaml", 7)])
    assert sibling_table.is_file()
    _run_group(GFX1250_STRICT, [_fake_parsed(GFX1250_STRICT, "gfx1250_strict_logic.yaml", 3)])
    assert written == {
        "MatchTable": {0: ["gfx1250_logic.yaml", 7]},
        f"MatchTable_{GFX1250_STRICT}": {0: ["gfx1250_strict_logic.yaml", 3]},
    }

    written.clear()
    _run_group(GFX1250_STRICT, [])
    assert written == {f"MatchTable_{GFX1250_STRICT}": {}}

    written.clear()
    _run_group(
        GFX1250_STRICT,
        [_fake_parsed(GFX1250_STRICT, "solo_strict.yaml", 1)],
        group_build=False,
    )
    assert written == {"MatchTable": {0: ["solo_strict.yaml", 1]}}
    assert not sibling_table.exists()

    written.clear()
    _run_group(GFX1250_STRICT, [], gen_sol_table=False)
    assert written == {}


def test_multi_group_parent_cleans_stale_match_tables_only_when_gen_sol_table(
    monkeypatch, tmp_path
):
    """main() removes stale MatchTable_*.yaml before multi-group dispatch only
    when GenSolTable=True."""
    from tensilelite.create_library import run as Run

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Run, "validateToolchain", lambda *a: ("/c++", "/cc", "/b", "/as"))
    dispatched = []
    monkeypatch.setattr(
        Run, "_buildGroupsSeparately", lambda groups, _jobs, _argv: dispatched.append(groups)
    )

    def _run_parent(gen_sol_table):
        monkeypatch.setattr(
            Run,
            "parseArguments",
            lambda _argv=None: {
                "PrintLevel": 1,
                "OutputPath": str(tmp_path / "out"),
                "CxxCompiler": "/c++",
                "CCompiler": "/cc",
                "OffloadBundler": "/b",
                "Assembler": "/as",
                "Architecture": f"{GFX1250};{GFX1250_STRICT}",
                "GenSolTable": gen_sol_table,
                "CpuThreads": 1,
            },
        )
        Run.main(["--architecture", f"{GFX1250};{GFX1250_STRICT}"])

    stale = tmp_path / f"MatchTable_{GFX1250_STRICT}.yaml"
    stale.write_text("{}\n")
    _run_parent(gen_sol_table=False)
    assert stale.is_file()
    _run_parent(gen_sol_table=True)
    assert not stale.exists()
    assert len(dispatched) == 2


# =========================================================================== #
# Assembly target id. rocisa writes the .amdgcn_target directive from the ISA
# alone, which for a stepping spells the architecture it steps from -- while the
# build assembles it with -mcpu=<stepping>. The assembler rejects that pairing,
# so the directive is rewritten before the file reaches it.
# =========================================================================== #
_DIRECTIVE = '.amdgcn_target "amdgcn-amd-amdhsa--{}"'


def test_the_target_id_is_rewritten_to_the_stepping(tmp_path):
    """Without this the assembler refuses the file outright: the base target id
    names a processor that is not valid for the stepping's subarch."""
    from tensilelite.create_library.run import _alignAmdgcnTargetToStepping

    asm = tmp_path / "k0.s"
    asm.write_text(f"{_DIRECTIVE.format(GFX1250)}\n  s_endpgm\n")

    _alignAmdgcnTargetToStepping(asm, ISA_GFX1250, GFX1250_STRICT)

    assert _DIRECTIVE.format(GFX1250_STRICT) in asm.read_text()
    assert _DIRECTIVE.format(GFX1250) not in asm.read_text()
    # Only the directive is touched; the kernel body is not this function's.
    assert "s_endpgm" in asm.read_text()


def test_an_ordinary_architectures_assembly_is_left_byte_identical(tmp_path):
    """Every architecture but a stepping already agrees with the ISA-derived
    name, so this must be provably inert for them -- it runs on every .s the
    build emits."""
    from tensilelite.create_library.run import _alignAmdgcnTargetToStepping

    isa = gfxToIsa("gfx942")
    asm = tmp_path / "k0.s"
    original = f"{_DIRECTIVE.format('gfx942')}\n  s_endpgm\n"
    asm.write_text(original)
    before = asm.stat().st_mtime_ns

    _alignAmdgcnTargetToStepping(asm, isa, "gfx942")

    assert asm.read_text() == original
    # Not rewritten with identical content either: the file is not reopened at
    # all, so a build that only reassembles what changed is not invalidated.
    assert asm.stat().st_mtime_ns == before


def test_assembly_with_no_target_directive_is_left_alone(tmp_path):
    """The directive is rocisa's to emit, and a helper kernel that carries none
    must not acquire one -- nor make the rewrite an error."""
    from tensilelite.create_library.run import _alignAmdgcnTargetToStepping

    asm = tmp_path / "helper.s"
    asm.write_text("  s_endpgm\n")

    _alignAmdgcnTargetToStepping(asm, ISA_GFX1250, GFX1250_STRICT)

    assert asm.read_text() == "  s_endpgm\n"


def test_only_the_first_target_directive_is_rewritten(tmp_path):
    """One .s is one code object with one target. A second directive means the
    file is not what this rewrite assumes, and silently retargeting all of them
    would turn that into a code object claiming a target it was not built for."""
    from tensilelite.create_library.run import _alignAmdgcnTargetToStepping

    asm = tmp_path / "k0.s"
    asm.write_text(f"{_DIRECTIVE.format(GFX1250)}\n{_DIRECTIVE.format(GFX1250)}\n")

    _alignAmdgcnTargetToStepping(asm, ISA_GFX1250, GFX1250_STRICT)

    text = asm.read_text()
    assert text.count(_DIRECTIVE.format(GFX1250_STRICT)) == 1
    assert text.count(_DIRECTIVE.format(GFX1250)) == 1


def test_the_assembler_retarget_leaves_a_stepping_directive_alone(tmp_path):
    """The assembler retargets every source it is handed, including one this
    module already rewrote. Matching only the leading hex of the processor made
    it keep `-strict` as a tail and add the target again -- `gfx1250-strict-strict`,
    which the assembler rejects as a malformed target id."""
    from tensilelite.Toolchain.Component import Assembler

    asm = tmp_path / "k0.s"
    original = (
        f"{_DIRECTIVE.format(GFX1250_STRICT)}\n"
        f"\tamdhsa.target: amdgcn-amd-amdhsa--{GFX1250_STRICT}\n"
    )
    asm.write_text(original)
    before = asm.stat().st_mtime_ns

    Assembler._retargetAssemblySource(GFX1250_STRICT, str(asm))

    assert asm.read_text() == original
    assert asm.stat().st_mtime_ns == before


def test_the_two_retargets_compose_to_a_single_suffix(tmp_path):
    """The build runs both on each stepping kernel: this module's directive
    rewrite while writing it, then the assembler's before assembling it. Either
    alone is covered above; this is the order they actually run in."""
    from tensilelite.create_library.run import _alignAmdgcnTargetToStepping
    from tensilelite.Toolchain.Component import Assembler

    asm = tmp_path / "k0.s"
    asm.write_text(
        f"{_DIRECTIVE.format(GFX1250)}\n"
        f"\tamdhsa.target: amdgcn-amd-amdhsa--{GFX1250}\n"
    )

    _alignAmdgcnTargetToStepping(asm, ISA_GFX1250, GFX1250_STRICT)
    Assembler._retargetAssemblySource(GFX1250_STRICT, str(asm))

    text = asm.read_text()
    assert _DIRECTIVE.format(GFX1250_STRICT) in text
    assert f"amdhsa.target: amdgcn-amd-amdhsa--{GFX1250_STRICT}\n" in text
    assert "-strict-strict" not in text


def test_the_assembler_retarget_keeps_features_after_a_stepping(tmp_path):
    """A stepping name and a feature suffix are separate axes: the hyphen belongs
    to the processor, the colon starts what the retarget carries over."""
    from tensilelite.Toolchain.Component import Assembler

    asm = tmp_path / "k0.s"
    asm.write_text(_DIRECTIVE.format(f"{GFX1250_STRICT}:xnack+") + "\n")

    Assembler._retargetAssemblySource(GFX1250_STRICT, str(asm))

    assert asm.read_text() == _DIRECTIVE.format(f"{GFX1250_STRICT}:xnack+") + "\n"


# =========================================================================== #
# Partitioning. One run cannot name two architectures sharing an ISA, so the
# build asks isaCollisionFreeGroups how many runs it takes to cover what was
# requested. The groups feed one run each, all writing one output directory.
# =========================================================================== #
def test_ordinary_architectures_all_fit_in_one_group():
    """Nothing collides among them, so the partitioning has to stay invisible:
    one group means one run, which is what every build did before steppings
    existed."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups

    assert isaCollisionFreeGroups(["gfx942", "gfx950", "gfx1200"]) == [
        ["gfx942", "gfx950", "gfx1200"]
    ]
    assert isaCollisionFreeGroups([]) == []


def test_a_stepping_and_its_base_land_in_different_groups():
    """The pairing archNamesByIsa rejects is exactly the one that must split."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups

    assert isaCollisionFreeGroups([GFX1250, GFX1250_STRICT]) == [
        [GFX1250],
        [GFX1250_STRICT],
    ]
    # Requested order is kept, so neither is privileged.
    assert isaCollisionFreeGroups([GFX1250_STRICT, GFX1250]) == [
        [GFX1250_STRICT],
        [GFX1250],
    ]


def test_qualified_specs_of_one_architecture_are_not_split():
    """They share an ISA *and* a name, so one run covers both. Splitting them
    would double a build that has no collision in it at all."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups

    assert isaCollisionFreeGroups(["gfx942:xnack+", "gfx942:xnack-"]) == [
        ["gfx942:xnack+", "gfx942:xnack-"]
    ]


def test_specs_come_back_out_of_a_group_unchanged():
    """Groups are handed to a build as-is, so a spec has to survive whole. A
    predicate carries commas of its own, which is what makes the separator
    between specs a matter of correctness rather than taste."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups

    spec = "gfx942[id=74a0,cu=80]"
    assert isaCollisionFreeGroups([spec, "gfx950"]) == [[spec, "gfx950"]]
    # A predicate must not hide a collision either.
    assert isaCollisionFreeGroups([GFX1250_STRICT + "[cu=64]", GFX1250]) == [
        [GFX1250_STRICT + "[cu=64]"],
        [GFX1250],
    ]


def test_every_group_is_one_archNamesByIsa_accepts():
    """The partitioning is only useful if each group can actually be built, which
    is what archNamesByIsa raising on a group would deny."""
    from tensilelite.Common.Architectures import archNamesByIsa, isaCollisionFreeGroups

    for group in isaCollisionFreeGroups(["all", GFX1250_STRICT]):
        archNamesByIsa(group)


def test_all_is_expanded_before_partitioning():
    """``all`` cannot name a stepping, so a request for both arrives as the
    keyword beside a name it does not cover; the stepping has to survive into its
    own group rather than be absorbed or dropped."""
    from tensilelite.Common.Architectures import isaCollisionFreeGroups

    groups = isaCollisionFreeGroups(["all", GFX1250_STRICT])

    assert len(groups) == 2
    assert GFX1250 in groups[0] and "gfx942" in groups[0]
    assert groups[1] == [GFX1250_STRICT]


# =========================================================================== #
# Fan-out. Each group is handed to its own process, because a run settles
# arch-dependent state process-wide. The children are this same entry point
# re-invoked, so what they are handed has to be a faithful narrowing of what
# this process was handed.
# =========================================================================== #
PARENT_ARGV = [
    "--architecture=gfx1250;gfx1250-strict",
    "--cxx-compiler=/opt/rocm/bin/amdclang++",
    "--jobs=64",
    "--disable-asm-comments",
    "/src/library",
    "/build/Tensile",
    "HIP",
]


def _spawnedCommands(monkeypatch, groups, argv=PARENT_ARGV, requestedJobs=-1):
    """The argv and environment of every child _buildGroupsSeparately starts.

    ``requestedJobs`` is the parsed ``CpuThreads``; -1 is its default, meaning
    "the whole pool budget".
    """
    from tensilelite.create_library import run as Run

    spawned = []

    class _Proc:
        def wait(self):
            return 0

        def poll(self):
            return 0

    def _popen(cmd, env=None):
        spawned.append((cmd, env))
        return _Proc()

    # The dispatcher's command line, so a child built from sys.argv instead of
    # the argv handed in would carry the command name.
    monkeypatch.setattr(Run.sys, "argv", ["tensilelite", "create-library"] + argv)
    monkeypatch.setattr(Run.subprocess, "Popen", _popen)
    # Pinned so the job split is the machine-independent part of the arithmetic.
    monkeypatch.setattr(Run, "_cpuCount", lambda: 128)
    Run._buildGroupsSeparately(groups, requestedJobs, argv)
    return spawned


def test_each_group_is_built_for_exactly_the_architectures_it_holds(monkeypatch):
    spawned = _spawnedCommands(monkeypatch, [[GFX1250, "gfx942"], [GFX1250_STRICT]])

    archArgs = [[t for t in cmd if t.startswith("--architecture=")] for cmd, _ in spawned]

    assert archArgs == [
        ["--architecture=gfx1250;gfx942"],
        ["--architecture=gfx1250-strict"],
    ]


def test_everything_the_caller_asked_for_survives_into_the_children(monkeypatch):
    """A group is the same build, only narrower. Anything dropped here is a
    setting that silently stops applying the moment a stepping is requested."""
    spawned = _spawnedCommands(monkeypatch, [[GFX1250], [GFX1250_STRICT]])

    for cmd, _ in spawned:
        # The three leading tokens are the interpreter and -m entry point.
        passedThrough = [
            t for t in cmd[3:] if not t.startswith(("--architecture=", "--jobs="))
        ]
        assert passedThrough == [
            "--cxx-compiler=/opt/rocm/bin/amdclang++",
            "--disable-asm-comments",
            "/src/library",
            "/build/Tensile",
            "HIP",
        ]


@pytest.mark.parametrize("argument_source", ["list", "tuple", "sys.argv"])
def test_entry_point_forwards_arguments_into_group_builds(monkeypatch, tmp_path, argument_source):
    """In-process calls must not hand children the benchmark's command line."""
    from unittest.mock import MagicMock
    from tensilelite.create_library import run as Run

    argv = [
        "--architecture=gfx1250;gfx1250-strict",
        "--jobs=8",
        "--disable-asm-comments",
        str(tmp_path / "logic"),
        str(tmp_path / "out"),
        "HIP",
    ]
    original = list(argv)
    if argument_source == "sys.argv":
        monkeypatch.setattr(sys, "argv", ["TensileCreateLibrary", *argv])
        explicit = None
    else:
        monkeypatch.setattr(sys, "argv", ["Tensile", "/host/config.yaml", "/host/out"])
        explicit = tuple(argv) if argument_source == "tuple" else argv

    spawned = []

    def popen(cmd, env=None):
        spawned.append(cmd)
        return MagicMock(wait=lambda: 0, poll=lambda: 0)

    monkeypatch.setattr(Run.subprocess, "Popen", popen)
    monkeypatch.setattr(Run, "validateToolchain", lambda *args: ("cxx", None, "bundler", None))
    monkeypatch.setattr(Run, "setVerbosity", lambda value: None)
    monkeypatch.setattr(Run, "_cpuCount", lambda: 128)

    Run.main(explicit)

    assert spawned == [
        [sys.executable, "-m", "tensilelite.create_library", "--disable-asm-comments",
         str(tmp_path / "logic"), str(tmp_path / "out"), "HIP",
         f"--architecture={arch}", "--jobs=4"]
        for arch in (GFX1250, GFX1250_STRICT)
    ]
    assert argv == original


def test_the_requested_parallelism_is_split_across_the_groups(monkeypatch):
    """Each group is a whole build, so passing the count through unchanged would
    spend it per group and oversubscribe the machine by the number of groups.

    The count comes from the parsed argument, not from re-reading argv: argparse
    accepts ``-j=8`` and any unambiguous abbreviation of ``--jobs``, and a
    scanner that misses one hands the group an invented number instead.
    """
    spawned = _spawnedCommands(
        monkeypatch, [[GFX1250], [GFX1250_STRICT]], requestedJobs=64
    )

    for cmd, _ in spawned:
        assert "--jobs=32" in cmd
        assert "--jobs=64" not in cmd


def test_the_larger_group_gets_the_larger_share(monkeypatch):
    """The split that actually happens is lopsided: a stepping collides with the
    one architecture it steps from, so it builds alone while every other
    architecture goes in the other group. Splitting evenly would run that group at
    half speed and leave half the machine idle as soon as the single-architecture
    group finishes."""
    spawned = _spawnedCommands(
        monkeypatch,
        [["gfx942", "gfx950", "gfx1200"], [GFX1250_STRICT]],
        requestedJobs=64,
    )

    jobs = [t for cmd, _ in spawned for t in cmd if t.startswith("--jobs=")]
    assert jobs == ["--jobs=48", "--jobs=16"]
    # Still bounded by what the caller asked for, so the machine is not
    # oversubscribed the way one count per group would do.
    assert sum(int(j.split("=")[1]) for j in jobs) <= 64


def test_disabled_threading_survives_the_split(monkeypatch):
    """0 means "no threading", not "a number to divide" -- 0 // n is 0 either way,
    but rounding it up to 1 would start a worker the caller switched off."""
    spawned = _spawnedCommands(
        monkeypatch, [[GFX1250], [GFX1250_STRICT]], requestedJobs=0
    )

    for cmd, _ in spawned:
        assert "--jobs=0" in cmd


def test_children_can_import_tensile(monkeypatch):
    """The children are started with -m, which does not inherit the sys.path
    edit that bin/TensileCreateLibrary makes when Tensile is not installed."""
    import tensilelite

    spawned = _spawnedCommands(monkeypatch, [[GFX1250], [GFX1250_STRICT]])
    packageRoot = str(Path(tensilelite.__file__).resolve().parent.parent)

    for _, env in spawned:
        assert packageRoot in env["PYTHONPATH"].split(os.pathsep)


def test_children_are_told_they_share_a_scratch_parent(monkeypatch):
    """Scratch cleanup is the one place a group build must behave differently: a
    child may take only its own subdirectory, because a sibling is writing into
    the same parent. Every other run reclaims the whole tree, so the children
    have to be marked or a fan-out would delete a live sibling's scratch."""
    from tensilelite.create_library import run as Run

    spawned = _spawnedCommands(monkeypatch, [[GFX1250], [GFX1250_STRICT]])

    for _, env in spawned:
        assert env[Run._GROUP_BUILD_ENV] == "1"


def test_a_failed_group_is_not_swallowed(monkeypatch):
    """A group that fails while the other succeeds has to fail the run: a zero
    exit here lets the build be stamped with one stepping's library missing."""
    from tensilelite.create_library import run as Run

    class _Proc:
        def __init__(self, rc):
            self._rc = rc

        def wait(self):
            return self._rc

        def poll(self):
            return self._rc

    returnCodes = iter([0, 1])
    monkeypatch.setattr(
        Run.subprocess, "Popen", lambda cmd, env=None: _Proc(next(returnCodes))
    )

    with pytest.raises(SystemExit):
        Run._buildGroupsSeparately([[GFX1250], [GFX1250_STRICT]], -1, PARENT_ARGV)


def test_the_attached_form_of_the_jobs_flag_is_replaced_too(monkeypatch):
    """``-j8`` is one token, so the scan that drops ``-j 8`` does not see it.
    Left in, it would be the count the child actually ran with -- the whole
    request, per group, on a machine already running both."""
    argv = ["--architecture=gfx1250;gfx1250-strict", "-j8", "/src", "/out", "HIP"]
    spawned = _spawnedCommands(
        monkeypatch, [[GFX1250], [GFX1250_STRICT]], argv=argv, requestedJobs=8
    )

    for cmd, _ in spawned:
        assert "-j8" not in cmd
        assert "--jobs=4" in cmd


def test_a_number_is_not_mistaken_for_the_jobs_flag(monkeypatch):
    """The attached form is recognized by its digits, so a token that merely
    starts with ``-j`` and is not a count has to survive: dropping it would
    silently unset an option the caller asked for."""
    argv = ["--architecture=gfx1250;gfx1250-strict", "-jit", "/src", "/out", "HIP"]
    spawned = _spawnedCommands(monkeypatch, [[GFX1250_STRICT]], argv=argv)

    assert "-jit" in spawned[0][0]


def test_windows_caps_the_thread_count_it_shares_out(monkeypatch):
    """The count is split among the groups, so it has to start from what this
    process could actually wait on. The Windows scheduler bounds that at 61
    handles, which CPUThreadCount already respects."""
    from tensilelite.create_library import run as Run

    # Standalone: no pytest-xdist workers or pod request shrinking the budget.
    monkeypatch.delenv("PYTEST_XDIST_WORKER_COUNT", raising=False)
    monkeypatch.delenv("KUBE_CPU_REQUEST", raising=False)
    monkeypatch.setattr(Run.os, "name", "nt")
    monkeypatch.setattr(Run.os, "cpu_count", lambda: 128)

    assert Run._cpuCount() == 61


@pytest.mark.parametrize(
    "affinity, workers, kube, budget",
    [
        (64, None, None, 64),  # standalone: every CPU, as before
        (25, "4", None, 12),  # one of 4 pytest-xdist workers on 25 CPUs
        (192, None, "25", 25),  # a pod that sees the whole node but requested 25
    ],
)
def test_the_groups_share_the_pool_budget_of_one_process(
    monkeypatch, affinity, workers, kube, budget
):
    """The groups build in place of this one process, so together they get what
    CPUThreadCount would give it: under pytest-xdist or a pod's CPU request that
    is less than the machine, and counting the machine would oversubscribe it."""
    from tensilelite.create_library import run as Run

    Parallel = importlib.import_module("tensilelite.Common.Parallel")
    monkeypatch.setattr(Parallel.os, "sched_getaffinity", lambda pid: set(range(affinity)))
    monkeypatch.setattr(Parallel, "lokyCpuCount", lambda: affinity)
    monkeypatch.setattr(Parallel, "_cgroupMemoryLimit", lambda: None)
    for name, value in (("PYTEST_XDIST_WORKER_COUNT", workers), ("KUBE_CPU_REQUEST", kube)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)

    assert Run._cpuCount() == budget
    groups = [[GFX1250], [GFX1250_STRICT]]
    assert Run._jobsPerGroup(-1, groups) == [budget // 2] * 2
    assert Run._jobsPerGroup(100, groups) == [budget // 2] * 2


def test_a_child_still_running_is_stopped_when_a_spawn_fails(monkeypatch):
    """A spawn can fail for reasons that have nothing to do with the build (fork
    under memory pressure). The groups already started would otherwise keep
    writing into the output directory after the parent has given up."""
    from tensilelite.create_library import run as Run

    terminated = []

    class _Running:
        def poll(self):
            return None

        def terminate(self):
            terminated.append(self)

        def wait(self):
            return 0

    started = iter([_Running(), OSError("cannot fork")])

    def _popen(cmd, env=None):
        nxt = next(started)
        if isinstance(nxt, OSError):
            raise nxt
        return nxt

    monkeypatch.setattr(Run.subprocess, "Popen", _popen)

    with pytest.raises(OSError):
        Run._buildGroupsSeparately([[GFX1250], [GFX1250_STRICT]], -1, PARENT_ARGV)

    assert len(terminated) == 1


def test_a_dispatched_build_hands_its_children_only_its_own_arguments(
    monkeypatch, tmp_path
):
    """``tensilelite create-library`` and ``python -m tensilelite create-library``
    leave the command name in sys.argv. A request for two architectures that share
    an ISA (gfx1250 and gfx1250-strict) splits into one child per group, and a
    child handed that name would take it for its LogicPath and shift every
    positional after it."""
    from types import SimpleNamespace

    from tensilelite import cli

    Run = importlib.import_module("tensilelite.create_library.run")
    outputPath = str(tmp_path / "out")
    argv = [f"--architecture={GFX1250};{GFX1250_STRICT}", "/src/library", outputPath, "HIP"]
    spawned = []

    class _Proc:
        def wait(self):
            return 0

        def poll(self):
            return 0

    def _popen(cmd, env=None):
        spawned.append(cmd)
        return _Proc()

    monkeypatch.setattr(Run.sys, "argv", ["tensilelite", "create-library"] + argv)
    monkeypatch.delenv(Run._GROUP_BUILD_ENV, raising=False)
    monkeypatch.setattr(Run, "setVerbosity", lambda *a, **kw: None)
    monkeypatch.setattr(
        Run,
        "validateToolchain",
        lambda *a: ("/fake/hipcc", None, "/fake/bundler", None),
    )
    # Replaced on the module rather than patched on subprocess itself: a
    # failing assertion here reaches the report hook in Tests/conftest.py, which
    # runs a real subprocess of its own.
    monkeypatch.setattr(Run, "subprocess", SimpleNamespace(Popen=_popen))

    assert cli.main(["create-library"] + argv) == 0

    assert len(spawned) == 2
    for cmd in spawned:
        assert cmd[1:3] == ["-m", "tensilelite.create_library"]
        assert "create-library" not in cmd
        assert cmd[3:6] == ["/src/library", outputPath, "HIP"]


def test_the_architecture_flag_is_replaced_whatever_its_spelling(monkeypatch):
    """Replaced, not merely overridden. argparse's last-wins would pick the
    appended one either way, so what this pins is that the child's target does
    not rest on that: its command line says one architecture, the one it builds.
    """
    argv = ["--architecture", "gfx1250;gfx1250-strict", "/src", "/out", "HIP"]
    spawned = _spawnedCommands(monkeypatch, [[GFX1250_STRICT]], argv=argv)

    cmd = spawned[0][0]

    assert "--architecture" not in cmd
    assert "gfx1250;gfx1250-strict" not in cmd
    assert "--architecture=gfx1250-strict" in cmd


def _run_createlibrary_to_writes(
    monkeypatch, tmp_path, arch, masterKey, mappingValue, shardNames=(), keepBuildTmp=True
):
    """Drives ``run()`` all the way through the per-arch master/mapping write loops
    with the heavy steps stubbed, capturing every ``LibraryIO.write`` path and the
    arguments handed to ``writeSolutionsAndKernelsTCL``. Unlike ``_run_createlibrary``
    this does not stop early, so the output-naming of the writes is what is pinned.

    ``shardNames`` populates the master library's ``lazyLibraries`` so the shard
    write loop (``writeMsl``) actually runs; the ``ParallelMap2`` stub invokes the
    callable rather than swallowing it, so the shard routing is exercised too.

    ``keepBuildTmp`` is the parsed ``--keep-build-tmp``; set it False to reach the
    scratch cleanup, which the stubbed writer stands in for by creating the
    directory a real one would have filled.
    """
    from unittest.mock import MagicMock

    import tensilelite.create_library.run as RunModule

    logic_dir = tmp_path / "logic"
    logic_dir.mkdir()
    captured = {"writes": [], "wsk": {}}
    writeSignature = inspect.signature(RunModule.writeSolutionsAndKernelsTCL)

    lazyLibraries = {name: MagicMock() for name in shardNames}

    def _iim(isas, _cxx):
        return {isa: IsaInfo({"SupportedISA": True}, {}, {}, {}) for isa in isas}

    def _wsk(*args, **kwargs):
        bound = writeSignature.bind(*args, **kwargs)
        bound.apply_defaults()
        cmdlineArchs = bound.arguments["cmdlineArchs"]
        captured["wsk"]["cmdlineArchs"] = cmdlineArchs
        scratch = RunModule.buildTmpDir(bound.arguments["outputPath"], cmdlineArchs)
        scratch.mkdir(parents=True, exist_ok=True)
        (scratch / "kernel.s").write_text("")
        captured["scratch"] = scratch
        return (0, [], [])

    def _glds(logicFiles, *a, **kw):
        return ([], {masterKey: MagicMock(lazyLibraries=lazyLibraries)}, {0: mappingValue})

    def _capture_write(filename, *a, **kw):
        captured["writes"].append(str(filename))

    monkeypatch.setattr(
        RunModule,
        "parseArguments",
        lambda: {
            "PrintLevel": 1,
            "OutputPath": str(tmp_path / "out"),
            "CxxCompiler": "/fake/hipcc",
            "CCompiler": "/fake/hipcc",
            "OffloadBundler": "/fake/clang-offload-bundler",
            "Assembler": "/fake/assembler",
            "CodeObjectVersion": "4",
            "BuildIdKind": "sha1",
            "AsmDebug": False,
            "AsanBuild": False,
            "Architecture": arch,
            "LogicPath": str(logic_dir),
            "LogicFormat": "yaml",
            "LibraryFormat": "msgpack",
            "CpuThreads": 1,
            "LazyLibraryLoading": True,
            "GenSolTable": False,
            "Experimental": False,
            "LogicFilter": "*",
            "DisableAsmComments": False,
            "UseCompression": False,
            "KeepBuildTmp": keepBuildTmp,
        },
    )
    monkeypatch.setattr(RunModule, "setVerbosity", lambda *a, **kw: None)
    monkeypatch.setattr(
        RunModule,
        "validateToolchain",
        lambda *a: ("/fake/hipcc", None, "/fake/bundler", None),
    )
    monkeypatch.setattr(RunModule, "makeIsaInfoMap", _iim)
    monkeypatch.setattr(RunModule, "assignGlobalParameters", lambda *a, **kw: None)
    monkeypatch.setattr(RunModule, "makeAssemblyToolchain", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(RunModule, "makeSourceToolchain", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(RunModule, "KernelWriterAssembly", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(RunModule, "generateLogicDataAndSolutions", _glds)
    monkeypatch.setattr(
        RunModule, "generateKernelObjectsFromSolutions", lambda *a, **kw: []
    )
    monkeypatch.setattr(RunModule, "generateKernelHelperObjects", lambda *a, **kw: [])
    monkeypatch.setattr(RunModule, "copyStaticFiles", lambda *a, **kw: [])
    monkeypatch.setattr(RunModule, "writeSolutionsAndKernelsTCL", _wsk)
    monkeypatch.setattr(RunModule, "passPostKernelInfoToLibrary", lambda *a, **kw: None)
    monkeypatch.setattr(
        RunModule, "ParallelMap2", lambda fn, it, *a, **kw: [fn(*x) for x in it]
    )
    monkeypatch.setattr(RunModule, "state", lambda x: x)
    monkeypatch.setattr(RunModule.LibraryIO, "write", _capture_write)

    RunModule.main()
    return captured


def test_strict_build_writes_master_and_mapping_into_its_own_subtree(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The runtime forms both the subtree and the filename from the architecture
    the driver reports, which for v0 silicon is gfx1250-strict -- so both must
    carry the stepping. A master written as TensileLibrary_lazy_gfx1250 into
    library/gfx1250-strict/ is a file no lookup ever asks for."""
    captured = _run_createlibrary_to_writes(
        monkeypatch, tmp_path, GFX1250_STRICT, GFX1250_STRICT, "prefix_" + GFX1250_STRICT
    )

    writes = captured["writes"]
    assert any(
        w.endswith(f"library/{GFX1250_STRICT}/TensileLibrary_lazy_{GFX1250_STRICT}")
        for w in writes
    ), writes
    assert any(
        w.endswith(
            f"library/{GFX1250_STRICT}/TensileLiteLibrary_lazy_{GFX1250_STRICT}_Mapping"
        )
        for w in writes
    ), writes
    # Nothing for this build may fall back into the base architecture's subtree.
    assert not any(f"library/{GFX1250}/" in w for w in writes), writes


def test_a_strict_builds_shards_route_to_its_subtree_under_its_own_name(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The shards are the actual kernel payload: a master in library/gfx1250-strict/
    whose shards landed in library/gfx1250/ is the silent-empty-library failure
    this whole design exists to prevent. The shard name comes from the master's
    own name, so it carries the stepping too."""
    shard = "TensileLibrary_lazy_" + GFX1250_STRICT + "_0"
    captured = _run_createlibrary_to_writes(
        monkeypatch,
        tmp_path,
        GFX1250_STRICT,
        GFX1250_STRICT,
        "prefix_" + GFX1250_STRICT,
        shardNames=(shard,),
    )

    writes = captured["writes"]
    assert any(
        w.endswith(f"library/{GFX1250_STRICT}/{shard}") for w in writes
    ), writes
    assert not any(f"library/{GFX1250}/" in w for w in writes), writes


def test_strict_build_hands_its_own_name_to_the_code_object_builders(
    monkeypatch, tmp_path
):
    """run() -> writer -> the two builders is the chain that routes every .co and
    .hsaco. The writer must resolve the requested name itself: the assembly builder
    gets it keyed by ISA (its kernels carry only ISAs), the source builder gets the
    command line verbatim and reads it back off the bundler's targets."""
    from unittest.mock import MagicMock

    import tensilelite.create_library.run as RunModule

    seen = {}
    srcSignature = inspect.signature(RunModule.buildSourceCodeObjectFiles)

    def _asm(*a, **kw):
        seen["asm"] = kw.get("archNames")
        return []

    def _src(*a, **kw):
        bound = srcSignature.bind(*a, **kw)
        bound.apply_defaults()
        seen["src"] = bound.arguments["cmdlineArchs"]
        return []

    monkeypatch.setattr(RunModule, "buildAssemblyCodeObjectFiles", _asm)
    monkeypatch.setattr(RunModule, "buildSourceCodeObjectFiles", _src)
    monkeypatch.setattr(RunModule, "ParallelMap2", lambda *a, **kw: [])
    monkeypatch.setattr(RunModule, "writeHelpers", lambda *a, **kw: None)
    monkeypatch.setattr(RunModule, "rocisa", MagicMock())

    RunModule.writeSolutionsAndKernelsTCL(
        str(tmp_path),          # outputPath
        MagicMock(),            # asmToolchain
        MagicMock(),            # srcToolchain
        [],                     # solutions
        [],                     # kernels
        [],                     # kernelHelperObjs
        MagicMock(),            # kernelWriterAssembly
        [GFX1250_STRICT],       # cmdlineArchs
    )

    assert seen["asm"] == {ISA_GFX1250: GFX1250_STRICT}
    assert seen["src"] == [GFX1250_STRICT]


def test_strict_build_threads_its_own_name_to_the_kernel_writer(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The .co and helper kernels are routed by the writer, not this loop, so the
    requested name has to reach it intact rather than collapsing to gfx1250."""
    captured = _run_createlibrary_to_writes(
        monkeypatch, tmp_path, GFX1250_STRICT, GFX1250_STRICT, "prefix_" + GFX1250_STRICT
    )

    assert captured["wsk"]["cmdlineArchs"] == [GFX1250_STRICT]


def test_ordinary_build_output_paths_are_unchanged(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The regression guard: a gfx942 build must write exactly where it does today,
    so the naming change is provably inert for every architecture but the
    stepping."""
    captured = _run_createlibrary_to_writes(
        monkeypatch, tmp_path, "gfx942", "gfx942", "prefix_gfx942"
    )

    writes = captured["writes"]
    assert any(
        w.endswith("library/gfx942/TensileLibrary_lazy_gfx942") for w in writes
    ), writes
    assert any(
        w.endswith("library/gfx942/TensileLiteLibrary_lazy_gfx942_Mapping")
        for w in writes
    ), writes
    assert captured["wsk"]["cmdlineArchs"] == ["gfx942"]


def test_a_solo_build_clears_the_scratch_it_filled(
    monkeypatch, tmp_path, restore_global_parameters
):
    """The cleanup has to find what the writer made. Both name the directory
    through buildTmpDir, but the writer runs before the architecture list is
    narrowed to the supported subset -- narrowing drops the stepping, which would
    rename the directory and leave the real one behind."""
    from tensilelite.create_library.run import buildTmpRoot

    captured = _run_createlibrary_to_writes(
        monkeypatch,
        tmp_path,
        GFX1250_STRICT,
        GFX1250_STRICT,
        "prefix_" + GFX1250_STRICT,
        keepBuildTmp=False,
    )

    assert not captured["scratch"].exists()
    assert not buildTmpRoot(tmp_path / "out").exists()


def test_a_build_asked_to_keep_its_scratch_keeps_it(
    monkeypatch, tmp_path, restore_global_parameters
):
    """--keep-build-tmp exists to be able to look at the .s files afterwards, so
    the stepping rename must not cost the flag its meaning."""
    captured = _run_createlibrary_to_writes(
        monkeypatch, tmp_path, GFX1250_STRICT, GFX1250_STRICT, "prefix_" + GFX1250_STRICT
    )

    assert (captured["scratch"] / "kernel.s").is_file()


def test_a_fanned_out_build_clears_only_its_own_scratch(
    monkeypatch, tmp_path, restore_global_parameters
):
    """End to end, through run() rather than the cleanup alone: this is the case
    where a sibling process is writing into the same parent, and a build that
    reclaimed the parent would delete the other stepping's kernels mid-build."""
    from tensilelite.create_library import run as Run

    sibling = Run.buildTmpRoot(tmp_path / "out") / "OUT"
    sibling.mkdir(parents=True)
    (sibling / "kernel.s").write_text("")
    monkeypatch.setenv(Run._GROUP_BUILD_ENV, "1")

    captured = _run_createlibrary_to_writes(
        monkeypatch,
        tmp_path,
        GFX1250_STRICT,
        GFX1250_STRICT,
        "prefix_" + GFX1250_STRICT,
        keepBuildTmp=False,
    )

    assert not captured["scratch"].exists()
    assert (sibling / "kernel.s").is_file()


def test_the_scratch_an_older_layout_left_is_reclaimed(
    monkeypatch, tmp_path, restore_global_parameters
):
    """A build_tmp beside the output directory is where an earlier layout put its
    scratch; it is nobody's now, and left alone it never goes away."""
    legacy = tmp_path / "library" / "build_tmp"
    legacy.mkdir(parents=True)
    (legacy / "kernel.s").write_text("")

    _run_createlibrary_to_writes(
        monkeypatch,
        tmp_path,
        GFX1250_STRICT,
        GFX1250_STRICT,
        "prefix_" + GFX1250_STRICT,
        keepBuildTmp=False,
    )

    assert not legacy.exists()


# =========================================================================== #
# Toolchain destination routing. Code objects and helper kernels are fanned out
# into library/<arch>/ by the assembly and source builders. The assembly builder
# groups kernels by the ISA they canonicalize to, so it is the one place that
# cannot recover the architecture on its own and has to be told.
# =========================================================================== #
def test_assembly_co_carries_the_stepping_in_both_subtree_and_filename(tmp_path):
    """The default (non-lazy) code object is named after the architecture, and the
    runtime looks it up by the name the driver reports. Deriving it from the ISA
    would write TensileLibrary_gfx1250.co for a build no gfx1250 agent can use."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain.Assembly import buildAssemblyCodeObjectFiles

    coFiles = buildAssemblyCodeObjectFiles(
        MagicMock(),
        MagicMock(),
        [{"ISA": ISA_GFX1250, "BaseName": "k0"}],
        tmp_path,
        tmp_path,
        compress=True,
        archNames={ISA_GFX1250: GFX1250_STRICT},
    )

    assert len(coFiles) == 1
    assert str(coFiles[0]).endswith(
        f"{GFX1250_STRICT}/TensileLibrary_{GFX1250_STRICT}.co"
    ), coFiles
    assert (tmp_path / GFX1250_STRICT).is_dir()
    assert not (tmp_path / GFX1250).exists()


def test_assembly_shard_keeps_its_recorded_name_in_the_stepping_subtree(tmp_path):
    """A lazy shard is named by the master library that references it, so the
    builder must not rename it -- only the subtree it lands in is the builder's
    to choose."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain.Assembly import buildAssemblyCodeObjectFiles

    shard = "TensileLibrary_lazy_" + GFX1250_STRICT + "_0"
    coFiles = buildAssemblyCodeObjectFiles(
        MagicMock(),
        MagicMock(),
        [{"ISA": ISA_GFX1250, "BaseName": "k0", "codeObjectFile": shard}],
        tmp_path,
        tmp_path,
        compress=True,
        archNames={ISA_GFX1250: GFX1250_STRICT},
    )

    assert len(coFiles) == 1
    assert str(coFiles[0]).endswith(f"{GFX1250_STRICT}/{shard}.co"), coFiles


def test_assembly_co_is_unchanged_for_ordinary_archs(tmp_path):
    from unittest.mock import MagicMock

    from tensilelite.Toolchain.Assembly import buildAssemblyCodeObjectFiles

    kernel = {
        "ISA": gfxToIsa("gfx942"),
        "BaseName": "k0",
        "codeObjectFile": "TensileLibrary_lazy_gfx942",
    }
    coFiles = buildAssemblyCodeObjectFiles(
        MagicMock(), MagicMock(), [kernel], tmp_path, tmp_path, compress=True
    )

    assert len(coFiles) == 1
    assert str(coFiles[0]).endswith("gfx942/TensileLibrary_lazy_gfx942.co"), coFiles


# =========================================================================== #
# Compiler target. A stepping shares its ISA with the architecture it steps, so
# the target cannot be derived from the ISA a kernel canonicalizes to; the
# requested name is carried down to -mcpu and to the bundle entry instead.
# =========================================================================== #
def test_strict_is_assembled_for_its_own_target(monkeypatch):
    from tensilelite.Toolchain import Component as ComponentMod

    captured = []
    monkeypatch.setattr(ComponentMod, "_getVersion", lambda *a, **k: None)
    monkeypatch.setattr(ComponentMod, "_invoke", lambda args, desc: captured.append(args))
    assembler = ComponentMod.Assembler(Path("amdclang++"), 5)
    assembler(GFX1250_STRICT, 32, "k.s", "k.o")
    assembler(GFX1250, 32, "k.s", "k.o")

    strictArgs, baseArgs = captured
    assert f"-mcpu={GFX1250_STRICT}" in strictArgs, strictArgs
    # -mcpu decides the ELF machine code, and it is the only thing that differs;
    # the stepping keeps gfx1250's +real-true16.
    assert [a.replace(GFX1250_STRICT, GFX1250) for a in strictArgs] == baseArgs


def _compressTargetOf(tmp_path, isa, archNames=None):
    from unittest.mock import MagicMock

    from tensilelite.Toolchain.Assembly import buildAssemblyCodeObjectFiles

    bundler = MagicMock()
    kernel = {"ISA": isa, "BaseName": "k0", "codeObjectFile": "TensileLibrary_lazy_x"}
    buildAssemblyCodeObjectFiles(
        MagicMock(), bundler, [kernel], tmp_path, tmp_path, compress=True,
        archNames=archNames,
    )
    return bundler.compress.call_args[0][2]


def test_assembly_bundle_is_tagged_with_the_target_it_was_built_for(tmp_path):
    """The runtime unbundles only the entry matching the agent it is loading onto,
    so a strict bundle tagged gfx1250 yields no code object at all."""
    from tensilelite.Common.Architectures import archNamesByIsa

    assert _compressTargetOf(
        tmp_path, ISA_GFX1250, archNames=archNamesByIsa([GFX1250_STRICT])
    ) == GFX1250_STRICT
    assert _compressTargetOf(tmp_path, gfxToIsa("gfx942")) == "gfx942"


def _run_build_source(tmp_path, monkeypatch, bundlerTarget, cmdlineArchs):
    from unittest.mock import MagicMock

    from tensilelite.Toolchain import Source as SourceMod

    monkeypatch.setenv("TENSILE_DISABLE_HELPER_CACHE", "1")
    monkeypatch.setenv("TENSILE_DISABLE_HELPER_PCH", "1")
    monkeypatch.setattr(SourceMod.shutil, "move", lambda s, d: None)

    bundler = MagicMock()
    bundler.targets = lambda objPath: [bundlerTarget]
    kernelPath = tmp_path / "Kernels.cpp"
    kernelPath.write_text("")

    return SourceMod.buildSourceCodeObjectFiles(
        MagicMock(),
        bundler,
        tmp_path / "lib",
        tmp_path / "tmpobj",
        tmp_path / "inc",
        kernelPath,
        cmdlineArchs,
    )


def test_source_helper_co_is_named_by_the_target_it_was_compiled_for(
    tmp_path, monkeypatch
):
    """The helper kernel is compiled with --offload-arch=gfx1250-strict, so the
    bundler reports that target back and both the subtree and the filename follow
    it -- no separate map is needed, and none may override it."""
    coPaths = _run_build_source(
        tmp_path, monkeypatch, GFX1250_STRICT, [GFX1250_STRICT]
    )

    assert len(coPaths) == 1
    assert str(coPaths[0]).endswith(
        f"{GFX1250_STRICT}/Kernels.so-000-{GFX1250_STRICT}.hsaco"
    ), coPaths


def test_source_helper_co_is_unchanged_for_ordinary_archs(tmp_path, monkeypatch):
    coPaths = _run_build_source(tmp_path, monkeypatch, "gfx942", ["gfx942"])

    assert len(coPaths) == 1
    assert str(coPaths[0]).endswith("gfx942/Kernels.so-000-gfx942.hsaco"), coPaths


# =========================================================================== #
# Helper kernel cache. The entry is keyed on the command line, which now spells
# the two steppings differently, so they no longer share one entry and the
# subtree names inside it round trip unchanged.
# =========================================================================== #
HELPER_HSACO = f"Kernels.so-000-{GFX1250_STRICT}.hsaco"


def test_the_two_steppings_do_not_share_a_cache_entry(tmp_path, monkeypatch):
    """Sharing an entry would let a gfx1250 build restore code objects assembled
    for gfx1250-strict, whose ELF machine code no gfx1250 agent will load."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain import HelperKernelCache as HKC

    monkeypatch.setattr(HKC, "_STATIC_HEADER_FILES", ())
    (tmp_path / "Kernels.cpp").write_text("")
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "Kernels.h").write_text("")

    compiler = MagicMock(path=Path("amdclang++"))
    compiler.default_args = [compiler.path]

    keys = {
        HKC._computeCacheKey(tmp_path / "Kernels.cpp", inc, [arch], compiler)
        for arch in (GFX1250, GFX1250_STRICT)
    }
    assert len(keys) == 2


def _cacheAfterAStrictStore(tmp_path, monkeypatch):
    """Runs a strict build's cache miss and subsequent store, and returns the cache
    root."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain import HelperKernelCache as HKC

    monkeypatch.setattr(HKC, "_computeCacheKey", lambda *a, **kw: "KEY")
    cacheRoot = tmp_path / "cache"
    monkeypatch.setenv("TENSILE_HELPER_CACHE_DIR", str(cacheRoot))
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_CACHE", raising=False)

    libDir = tmp_path / "libstrict" / GFX1250_STRICT
    libDir.mkdir(parents=True)
    (libDir / HELPER_HSACO).write_text("data")

    cache = HKC.HelperKernelCache()
    hit, _ = cache.restore(
        tmp_path / "Kernels.cpp",
        tmp_path / "inc",
        [GFX1250_STRICT],
        MagicMock(),
        tmp_path / "libstrict",
    )
    assert not hit
    cache.store([str(libDir / HELPER_HSACO)])
    return cacheRoot


def test_helper_cache_stores_the_stepping_subtree_under_its_own_name(
    tmp_path, monkeypatch
):
    """The stored layout mirrors the install layout, and the install layout for a
    strict build is library/gfx1250-strict/. Rewriting it to the base name would
    make the entry restore into the wrong subtree."""
    cacheRoot = _cacheAfterAStrictStore(tmp_path, monkeypatch)

    assert (cacheRoot / "KEY" / GFX1250_STRICT / HELPER_HSACO).is_file()
    assert not (cacheRoot / "KEY" / GFX1250).exists()


def test_a_strict_builds_cache_entry_restores_into_the_stepping_subtree(
    tmp_path, monkeypatch
):
    """The end-to-end consequence: a second strict build in the same workspace
    hits the cache and must get its helper kernel back in library/gfx1250-strict/."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain import HelperKernelCache as HKC

    _cacheAfterAStrictStore(tmp_path, monkeypatch)

    cache = HKC.HelperKernelCache()
    hit, coPaths = cache.restore(
        tmp_path / "Kernels.cpp",
        tmp_path / "inc",
        [GFX1250_STRICT],
        MagicMock(),
        tmp_path / "libnext",
    )

    assert hit
    assert [str(p) for p in coPaths] == [
        str(tmp_path / "libnext" / GFX1250_STRICT / HELPER_HSACO)
    ]


def test_helper_cache_store_is_unchanged_for_ordinary_archs(tmp_path, monkeypatch):
    """The regression guard: the stored layout is the directory layout, exactly as
    before."""
    from unittest.mock import MagicMock

    from tensilelite.Toolchain import HelperKernelCache as HKC

    monkeypatch.setattr(HKC, "_computeCacheKey", lambda *a, **kw: "KEY")
    cacheRoot = tmp_path / "cache"
    monkeypatch.setenv("TENSILE_HELPER_CACHE_DIR", str(cacheRoot))
    monkeypatch.delenv("TENSILE_DISABLE_HELPER_CACHE", raising=False)

    libDir = tmp_path / "lib" / "gfx942"
    libDir.mkdir(parents=True)
    (libDir / "Kernels.so-000-gfx942.hsaco").write_text("data")

    cache = HKC.HelperKernelCache()
    cache.restore(
        tmp_path / "Kernels.cpp",
        tmp_path / "inc",
        ["gfx942"],
        MagicMock(),
        tmp_path / "lib",
    )
    cache.store([str(libDir / "Kernels.so-000-gfx942.hsaco")])

    assert (cacheRoot / "KEY" / "gfx942" / "Kernels.so-000-gfx942.hsaco").is_file()


# =========================================================================== #
# The helper-kernel generators' auto-detect path.
#
# amax_generator/softmax_generator/layer_norm_generator take the architecture from
# --arch; when it is missing they fall back to asking the device. That branch
# lives in `if __name__ == '__main__'`, so it is only reachable by running the
# module as a script, which is why these spawn one (`python -m`, the way the
# device-library build runs them) rather than importing it.
# =========================================================================== #
_TENSILELITE = Path(__file__).resolve().parents[3]


def _rocmShimReporting(tmp_path, arch):
    """A ROCM_PATH whose detection tools all name ``arch``.

    amdgpu-arch has to be here too, not just the enumerator: detection asks it
    first, and a shim that left it out would fall through to the real one on
    PATH and answer from the machine running the test. The tools are shimmed
    through ROCM_PATH rather than PATH because both resolvers look under the
    ROCm install first; everything else the script needs is still found on PATH.

    rocminfo is shimmed for the same reason, and is the one tool here that is
    asked in its own format: it is consulted to put back a stepping the other
    two truncate, and it is read for indented ``Name:`` lines rather than bare
    ones. Left out, it would report this machine's stepping onto whatever
    architecture the caller asked for.
    """
    root = tmp_path / "rocm"
    # The package resolves its toolchain from the ROCm install alone (PATH is not
    # searched), so the shim links the real compiler tools in. The detection tools
    # are shimmed below and, being written second, replace any same-named link.
    realRoot = Path(os.environ.get("ROCM_PATH", "/opt/rocm"))
    for sub in ("bin", "lib/llvm/bin"):
        realDir = realRoot / sub
        if realDir.is_dir():
            (root / sub).mkdir(parents=True, exist_ok=True)
            for entry in realDir.iterdir():
                if entry.is_file() and os.access(entry, os.X_OK):
                    (root / sub / entry.name).symlink_to(entry)
    for relative, body in (
        ("bin/offload-arch", f"echo {arch}"),
        ("lib/llvm/bin/offload-arch", f"echo {arch}"),
        ("bin/rocm_agent_enumerator", f"echo {arch}"),
        ("lib/llvm/bin/amdgpu-arch", f"echo {arch}"),
        ("bin/rocminfo", f'echo "  Name:                    {arch}"'),
    ):
        tool = root / relative
        tool.parent.mkdir(parents=True, exist_ok=True)
        tool.unlink(missing_ok=True)
        tool.write_text(f"#!/bin/sh\n{body}\n")
        tool.chmod(tool.stat().st_mode | stat.S_IEXEC)
    (root / ".info").mkdir(parents=True, exist_ok=True)
    (root / ".info" / "version").write_text("7.2.4\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "generator", ["amax_generator", "softmax_generator", "layer_norm_generator"]
)
@pytest.mark.parametrize("reported", [GFX1250, GFX1250_STRICT])
def test_the_generators_build_for_the_architecture_the_device_reported(
    tmp_path, generator, reported
):
    """Both steppings report ISA (12,5,0), so a generator that kept only the ISA
    would build gfx1250 on either and hand the strict device code it rejects.
    The gfx1250 case is the regression fence: naming the architecture must not
    change what an ordinary architecture builds."""
    out = tmp_path / "kernel.s"
    # PREPEND, do not replace: the generator also imports rocisa, which an uninstalled
    # tree supplies through the caller's PYTHONPATH. Erasing it hides rocisa from the child.
    env = dict(
        os.environ,
        ROCM_PATH=str(_rocmShimReporting(tmp_path, reported)),
        PYTHONPATH=os.pathsep.join(
            p for p in (str(_TENSILELITE), os.environ.get("PYTHONPATH", "")) if p),
    )

    result = subprocess.run(
        [sys.executable, "-m", f"tensilelite._extops.{generator}", "--arch", "", "-o", str(out)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert f'.amdgcn_target "amdgcn-amd-amdhsa--{reported}"' in out.read_text()


# --- every architecture still parses the way it always did --------------------
#
# Giving one ISA two names changed the parsing every architecture goes through,
# not just the stepping's, so these sweep all of them. The regression they exist
# to catch is a legacy architecture quietly resolving differently, which no
# gfx1250 test would notice.


def _spellings(name):
    """Every spelling CMake may put in GPU_TARGETS for one architecture."""
    if ":" in name:
        return [name]
    return [name, f"{name}:xnack+", f"{name}:xnack-", f"{name}[cu=64]", f"{name}[id=74a0]"]


_ARCH_NAMES = sorted(n for n in architectureMap if n != "all")
_BARE_NAMES = sorted({baseArchName(n) for n in _ARCH_NAMES})
_ALL_SPECS = [(baseArchName(n), s) for n in _ARCH_NAMES for s in _spellings(n)]
_SPEC_IDS = [s for _, s in _ALL_SPECS]


@pytest.mark.parametrize("bare,spec", _ALL_SPECS, ids=_SPEC_IDS)
def test_an_architecture_matches_its_own_logic_header(bare, spec):
    """A header naming the architecture claims every spelling of a request for it.

    Logic file headers carry a bare name, so the qualifier and the predicate have
    to come off the request before the comparison, or tuning is dropped for a
    target that asked for it with either. Paired with the next test: this one
    catches a filter tightened until it drops real files, that one catches a
    filter loosened until "gfx1250" claims "gfx1250-strict". Neither alone would
    have caught the regression they were written for.
    """
    assert archMatch(bare, [spec]) is True


@pytest.mark.parametrize("bare,spec", _ALL_SPECS, ids=_SPEC_IDS)
def test_an_architecture_claims_no_other_architectures_request(bare, spec):
    """No header claims a request for a different architecture.

    Whole-name, not prefix: "gfx1250" is a prefix of "gfx1250-strict", and the
    two are separate compiler targets whose code objects will not load on each
    other's silicon.
    """
    for other in _BARE_NAMES:
        if other == bare:
            continue
        assert archMatch(other, [spec]) is False, f"{other!r} wrongly claimed {spec!r}"


@pytest.mark.parametrize("bare,spec", _ALL_SPECS, ids=_SPEC_IDS)
def test_qualifiers_and_predicates_do_not_change_the_isa(bare, spec):
    """Target features and predicates describe a configuration, not a target."""
    assert gfxToIsa(spec) == gfxToIsa(bare)


@pytest.mark.parametrize("bare,spec", _ALL_SPECS, ids=_SPEC_IDS)
def test_base_arch_name_strips_both_qualifier_and_predicate(bare, spec):
    assert baseArchName(spec) == bare


@pytest.mark.parametrize(
    "name", [n for n in _BARE_NAMES if n != "gfx1250-strict"]
)
def test_only_the_stepping_reports_a_base_architecture(name):
    """A name that merely looks like a stepping must not answer.

    If it did, the architecture it names would be built under another's
    capability overrides.
    """
    assert steppingArchOf(name) is None


@pytest.mark.parametrize(
    "reported",
    ["gfx942", "gfx90a", "gfx1250", "gfx1250-strict",
     "gfx9-4-generic", "gfx12-5-generic", "gfx10-3-generic"],
)
def test_a_reported_name_is_captured_whole(reported):
    """The stepping suffix survives detection.

    rocm_agent_enumerator's own regex stops at the hyphen group it was written
    for, so it answers "gfx1250" for a gfx1250-strict agent -- a name Tensile
    accepts, which is why that truncation is silent rather than an error.
    """
    m = _REPORTED_ARCH_RE.search(f"  Name:   {reported}  ")
    assert m is not None and m.group(0) == reported


@pytest.mark.parametrize("reported", ["gfx942:sramecc+:xnack-", "gfx90a:xnack+"])
def test_target_features_are_not_part_of_the_captured_name(reported):
    assert _REPORTED_ARCH_RE.search(reported).group(0) == reported.split(":")[0]


def test_the_isa_regex_reads_only_the_leading_hex_digits():
    """gfxToIsa stops at the first non-hex character, by design and by hazard.

    By design, because a stepping has to resolve to the ISA it shares. By hazard,
    because a name that merely looks like one resolves too: "gfx1250v1" answers
    (12,5,0), which is why detection filters against architectureMap rather than
    trusting the parse.
    """
    assert gfxToIsa("gfx1250v1") == gfxToIsa("gfx1250")
    assert "gfx1250v1" not in architectureMap


@pytest.mark.parametrize("name", _BARE_NAMES)
def test_every_known_architecture_resolves_to_an_isa(name):
    assert gfxToIsa(name) is not None


def test_a_name_cannot_smuggle_a_path_separator():
    """Names become directory components, so a parse must not yield a path.

    gfxToIsa reads the leading digits and ignores the rest, so "gfx1250/.."
    parses as an ISA; what stops it is that architectureMap does not vouch for it.
    """
    assert gfxToIsa("gfx1250/..") == gfxToIsa("gfx1250")
    assert "gfx1250/.." not in architectureMap
    assert not re.fullmatch(r"[A-Za-z0-9_.+-]+", "gfx1250/..")


# ``Architecture:`` beside a detected name. The enumerator reads the hardware,
# and gfx1250 and gfx1250:xnack- are one chip under two driver configurations,
# so it reports the bare name for both -- the config is the only place the mode
# can be said. It may qualify what was detected, and nothing else.


def _fromConfig(configArchitecture, isaList, archNames):
    from tensilelite.run import archNamesFromConfig

    return archNamesFromConfig(configArchitecture, isaList, list(archNames))


@pytest.mark.parametrize(
    "detected,configured",
    [
        (GFX1250, f"{GFX1250}:xnack-"),
        (GFX1250, f"{GFX1250}:xnack+"),
        (GFX1250_STRICT, f"{GFX1250_STRICT}:xnack-"),
        ("gfx942", "gfx942:xnack-"),
    ],
)
def test_config_may_qualify_the_detected_architecture(detected, configured):
    """Without this the qualifier is unsayable: detection cannot report it, and
    the only other way to be heard is ``ISA:``, which skips detection entirely
    and with it the guard against tuning one stepping on the other's hardware."""
    assert _fromConfig(configured, [gfxToIsa(detected)], [detected]) == [configured]


@pytest.mark.parametrize(
    "detected,configured",
    [
        (GFX1250, GFX1250_STRICT),          # a stepping of the detected ISA
        (GFX1250_STRICT, GFX1250),          # ... and the other way round
        (GFX1250, f"{GFX1250_STRICT}:xnack-"),
        (GFX1250, "gfx942:xnack-"),         # a different architecture entirely
    ],
)
def test_config_cannot_replace_the_detected_architecture(detected, configured):
    """Only a qualifier on the detected name is taken. Anything else is passed
    over, so the config cannot tune one stepping on the other's hardware."""
    assert _fromConfig(configured, [gfxToIsa(detected)], [detected]) == [detected]


def test_config_qualifier_is_taken_from_the_entry_that_matches():
    """``Architecture:`` is a list, and only the entry naming what was detected
    has anything to say about it."""
    configured = f"gfx942:xnack-;{GFX1250}:xnack-;{GFX1250_STRICT}"
    assert _fromConfig(configured, [ISA_GFX1250], [GFX1250]) == [f"{GFX1250}:xnack-"]


def test_config_architecture_is_still_validated_beside_a_detected_name():
    """Passed over is not unread: a typo is reported rather than ignored."""
    with pytest.raises(ValueError, match="Unrecognized Architecture in config"):
        _fromConfig("gfx1250v1", [ISA_GFX1250], [GFX1250])


def test_config_architecture_without_detection_is_unchanged():
    """The ``ISA:`` path hands in no name, so entries are appended as before."""
    assert _fromConfig(f"{GFX1250}:xnack-", [ISA_GFX1250], []) == [f"{GFX1250}:xnack-"]
    assert _fromConfig(GFX1250_STRICT, [ISA_GFX1250], []) == [GFX1250_STRICT]


# The xnack- entries are keyed on the qualified name, a second override layer on
# top of whatever the bare name declares. Nothing above reaches that layer, so
# these pin it directly: revert applyArchCapOverrides to a base-name-only lookup
# and every drain comes back with the rest of the suite still green.

CAP_XNACK_REPLAY = "EnableXnackReplay"


def _iim_with_replay_on():
    """An ISA map as probed for gfx1250: replay on, the stepping caps absent."""
    return {ISA_GFX1250: IsaInfo({"SupportedISA": True}, {CAP_XNACK_REPLAY: True}, {}, {})}


@pytest.mark.parametrize("spec", ["gfx1250:xnack-", "gfx1250-strict:xnack-"])
def test_xnack_minus_clears_replay(spec):
    iim = _iim_with_replay_on()
    applyArchCapOverrides(iim, [spec])
    assert iim[ISA_GFX1250].archCaps[CAP_XNACK_REPLAY] is False


def test_xnack_minus_layers_on_top_of_the_stepping_deltas():
    """Both layers land: the stepping's own caps and the xnack mode."""
    iim = _iim_with_replay_on()
    applyArchCapOverrides(iim, ["gfx1250-strict:xnack-"])
    caps = iim[ISA_GFX1250]
    assert caps.archCaps[CAP_XNACK_REPLAY] is False
    assert caps.archCaps[CAP_MULTICAST] is False
    assert caps.asmCaps[CAP_FP4_32X16] is False


def test_predicate_does_not_hide_the_qualified_override():
    """A predicate selects hardware, not capabilities, so it cannot change which
    override applies -- the lookup drops it before matching."""
    iim = _iim_with_replay_on()
    applyArchCapOverrides(iim, ["gfx1250:xnack-[cu=64]"])
    assert iim[ISA_GFX1250].archCaps[CAP_XNACK_REPLAY] is False


def test_bare_and_xnack_minus_together_are_refused():
    """One ISA entry cannot describe both xnack modes, so the qualified spec
    would silently disarm the bare one. Refuse the pairing instead."""
    with pytest.raises(ValueError, match="different"):
        applyArchCapOverrides(_iim_with_replay_on(), [GFX1250, "gfx1250:xnack-"])


@pytest.mark.parametrize(
    "specs",
    [
        [GFX1250],
        ["gfx1250:xnack-"],
        [GFX1250, "gfx1250[cu=64]"],          # same caps, predicate only
        ["gfx942:xnack+", "gfx942:xnack-"],   # no overrides on either side
    ],
)
def test_combinations_with_one_capability_set_are_allowed(specs):
    applyArchCapOverrides(_iim_with_replay_on(), specs)


# compilerTargetOf asks the compiler rather than consulting a table, so that the
# stripping is a compatibility measure and not a permanent property of the
# architecture: the day a toolchain accepts the qualified target, the spec must
# reach it intact and behave exactly like gfx942:xnack- does today. These pin
# that contract from both sides by standing in for the answer.


def _withProbeAnswering(monkeypatch, accepted):
    """Make the target-ID probe return `accepted(targetId)` without a compiler.

    Returns the stand-in compiler path and the function under test, which this
    module does not import at the top level.
    """
    import tensilelite.Common.Architectures as Arch

    monkeypatch.setattr(Arch, "_targetIdAccepted", lambda compiler, targetId: accepted(targetId))
    return "/stand-in/amdclang++", Arch.compilerTargetOf


@pytest.mark.parametrize(
    "spec", ["gfx1250:xnack-", f"{GFX1250_STRICT}:xnack-", "gfx942:xnack-"]
)
def test_a_toolchain_that_takes_the_qualified_target_keeps_it(monkeypatch, spec):
    """Nothing in the tree has to change when the compiler gains the target."""
    compiler, compilerTargetOf = _withProbeAnswering(monkeypatch, lambda t: True)
    assert compilerTargetOf(spec, compiler) == spec


@pytest.mark.parametrize(
    "spec,expected",
    [
        ("gfx1250:xnack-", GFX1250),
        (f"{GFX1250_STRICT}:xnack-", GFX1250_STRICT),
        ("gfx1250:sramecc+:xnack-", "gfx1250:sramecc+"),  # only the xnack token goes
    ],
)
def test_a_toolchain_that_refuses_it_drops_only_the_xnack_token(monkeypatch, spec, expected):
    compiler, compilerTargetOf = _withProbeAnswering(monkeypatch, lambda t: "xnack" not in t)
    assert compilerTargetOf(spec, compiler) == expected


def test_a_target_refused_for_another_reason_stays_refused(monkeypatch):
    """Dropping xnack has to be what makes it acceptable, or the spec is left as
    given so the real compile reports the real error."""
    compiler, compilerTargetOf = _withProbeAnswering(monkeypatch, lambda t: False)
    assert compilerTargetOf("gfx9999:xnack-", compiler) == "gfx9999:xnack-"


def test_without_a_compiler_every_spec_is_left_alone():
    """No compiler to ask means nothing is probed and nothing dropped. The
    toolchain characterization stubs rely on this to name files without a
    subprocess."""
    from tensilelite.Common.Architectures import compilerTargetOf

    for spec in (GFX1250, GFX1250_STRICT, "gfx942:xnack+", "gfx1250:xnack-"):
        assert compilerTargetOf(spec) == spec


# Capabilities come from a per-ISA cache, and some backends hand back the live
# dicts rather than copies. Per-build overrides are applied to what makeIsaInfoMap
# returns, so if that is the cache, one build's overrides outlive it: a
# gfx1250:xnack- run would leave EnableXnackReplay=False behind for an
# unqualified run after it, in the same process, with nothing reporting it.


class _SharedCacheIsa:
    """A backend that hands back its live cap dicts, as the StinkyTofu adaptor does."""

    def __init__(self):
        self.archCaps = {"EnableXnackReplay": True, CAP_MULTICAST: True, "MTypeNC": False}
        self.asmCaps = {"SupportedISA": True, CAP_FP4_32X16: True}
        self.regCaps = {}
        self.asmBugs = {}

    # Both spellings: makeIsaInfoMap probes the ISAs concurrently through
    # initMany, and a stub answering only init would fail for that reason
    # rather than for the aliasing these tests are about.
    def init(self, *_args, **_kwargs):
        pass

    def initMany(self, *_args, **_kwargs):
        pass

    def getIsaInfo(self, _isa):
        return self  # same object, same dicts, every call


def _withSharedCacheBackend(monkeypatch):
    import tensilelite.Common.Capabilities as Caps

    backend = _SharedCacheIsa()
    monkeypatch.setattr(Caps.rocisa, "rocIsa", type("_", (), {"getInstance": lambda: backend}))
    return backend


def test_the_capability_map_does_not_alias_the_backend_cache(monkeypatch):
    backend = _withSharedCacheBackend(monkeypatch)
    from tensilelite.Common.Capabilities import makeIsaInfoMap

    iim = makeIsaInfoMap([ISA_GFX1250], "/stand-in/amdclang++")
    assert iim[ISA_GFX1250].archCaps is not backend.archCaps
    assert iim[ISA_GFX1250].asmCaps is not backend.asmCaps


@pytest.mark.parametrize("target", ["gfx1250:xnack-", "gfx1250-strict:xnack-"])
def test_overrides_do_not_outlive_the_build_that_asked_for_them(monkeypatch, target):
    backend = _withSharedCacheBackend(monkeypatch)
    from tensilelite.Common.Capabilities import applyArchCapOverrides, makeIsaInfoMap

    first = makeIsaInfoMap([ISA_GFX1250], "/stand-in/amdclang++")
    applyArchCapOverrides(first, [target])
    assert first[ISA_GFX1250].archCaps["EnableXnackReplay"] is False
    assert first[ISA_GFX1250].archCaps["MTypeNC"] is ("strict" in target)

    # A second build in the same process must see the probed values again.
    second = makeIsaInfoMap([ISA_GFX1250], "/stand-in/amdclang++")
    assert second[ISA_GFX1250].archCaps["EnableXnackReplay"] is True
    assert second[ISA_GFX1250].archCaps["MTypeNC"] is False
    assert second[ISA_GFX1250].archCaps[CAP_MULTICAST] is True
    assert second[ISA_GFX1250].asmCaps[CAP_FP4_32X16] is True


@pytest.mark.parametrize("target", [
    "gfx1251",
    "gfx1251:xnack+",
    "gfx1251:xnack-",
    "gfx1251:xnack-:sramecc+[cu=64]",
])
def test_no_gfx1251_spelling_overrides_the_probed_memory_type(monkeypatch, target):
    """gfx1251 has no strict stepping, so the probe alone answers MTypeNC and a
    qualifier or predicate on the name must not reach gfx1250-strict's delta."""
    _withSharedCacheBackend(monkeypatch)
    from tensilelite.Common.Capabilities import applyArchCapOverrides, makeIsaInfoMap

    iim = makeIsaInfoMap([ISA_GFX1251], "/stand-in/amdclang++")
    applyArchCapOverrides(iim, [target])
    assert iim[ISA_GFX1251].archCaps["MTypeNC"] is False


# ---------------------------------------------------------------------------
# The xnack qualifier on the two paths that carry a build's identity onward:
# the argument handed to the re-spawned TensileCreateLibrary, and the benchmark
# cache key. Each drops the qualifier somewhere it matters, and each drops it
# silently -- the bare name is a valid name, so nothing downstream can tell it
# was meant to say more.
# ---------------------------------------------------------------------------


def test_rebuild_target_restores_the_qualifier_for_the_respawned_build():
    from tensilelite.ClientWriter import rebuildTargetGfx

    # gfxName is bare, because it names the directory the rebuild fills; the
    # argument that tells the rebuild what to be must not be.
    assert rebuildTargetGfx(GFX1250, [GFX1250 + ":xnack-"]) == GFX1250 + ":xnack-"
    assert (
        rebuildTargetGfx(GFX1250_STRICT, [GFX1250_STRICT + ":xnack-"])
        == GFX1250_STRICT + ":xnack-"
    )


def test_rebuild_target_drops_the_predicate_but_not_the_qualifier():
    from tensilelite.ClientWriter import rebuildTargetGfx

    # A predicate selects hardware and says nothing about capabilities, so it is
    # not this process's to forward; the qualifier selects capabilities and is.
    assert (
        rebuildTargetGfx(GFX1250, [GFX1250 + ":xnack-[cu=64]"]) == GFX1250 + ":xnack-"
    )


def test_rebuild_target_leaves_an_unqualified_request_alone():
    from tensilelite.ClientWriter import rebuildTargetGfx

    assert rebuildTargetGfx(GFX1250, [GFX1250]) == GFX1250
    assert rebuildTargetGfx(GFX1250, None) == GFX1250
    # A request naming a different architecture must not qualify this one.
    assert rebuildTargetGfx(GFX1250, [GFX1250_STRICT + ":xnack-"]) == GFX1250


def _cacheKey(archNames):
    from tensilelite.BenchmarkProblems import _computeCacheKey, _CACHE_FIELDS

    step = type("Step", (), {attr: () for attr in _CACHE_FIELDS.values()})()
    # cmdLineArchs is what archNamesByIsa produced: bare for both requests,
    # which is exactly why it cannot tell them apart on its own.
    return _computeCacheKey(step, [GFX1250], archNames)


def test_benchmark_cache_separates_the_two_xnack_modes():
    # Same benchmark parameters, same compiler target, different code objects:
    # without this the second run executes the first's kernels, and an
    # unqualified run can end up on kernels built without the drains it needs.
    assert _cacheKey([GFX1250]) != _cacheKey([GFX1250 + ":xnack-"])


def test_benchmark_cache_shares_an_entry_across_predicates():
    # A predicate picks which card to run on; it changes nothing in a code
    # object, so splitting the entry would only lose cache hits.
    assert _cacheKey([GFX1250 + ":xnack-"]) == _cacheKey([GFX1250 + ":xnack-[cu=64]"])


def test_benchmark_cache_key_is_unchanged_without_a_qualifier():
    """An unqualified build must keep the key it had before this field existed.

    The field is absent, not empty: a dict that never gains the key hashes as it
    always did, so every existing cache survives. An empty value would move the
    key for builds that never mention xnack, to distinguish nothing.
    """
    import hashlib
    import json
    from tensilelite.BenchmarkProblems import (
        _CACHE_FIELDS,
        _CACHE_KEY_LEN,
        _KERNEL_NAMING_VERSION,
        _computeCacheKey,
    )

    def keyBeforeThisField(cmdLineArchs):
        fields = {f: () for f in _CACHE_FIELDS}
        fields["KernelNamingVersion"] = _KERNEL_NAMING_VERSION
        fields["_Architectures"] = ",".join(sorted(cmdLineArchs))
        canonical = json.dumps(fields, sort_keys=True, default=str)
        return hashlib.sha256(canonical.encode()).hexdigest()[:_CACHE_KEY_LEN]

    step = type("Step", (), {attr: () for attr in _CACHE_FIELDS.values()})()
    for cmdLineArchs, requested in (
        (["gfx942:xnack+", "gfx942:xnack-"], ["gfx942"]),  # gfxToVariants expansion
        ([GFX1250], [GFX1250]),
        ([GFX1250_STRICT], [GFX1250_STRICT]),
    ):
        assert _computeCacheKey(step, cmdLineArchs, requested) == keyBeforeThisField(
            cmdLineArchs
        )


def test_benchmark_cache_key_mutation_without_the_requested_names():
    """Dropping the requested names collapses the two modes onto one entry."""
    from tensilelite.BenchmarkProblems import _computeCacheKey, _CACHE_FIELDS

    step = type("Step", (), {attr: () for attr in _CACHE_FIELDS.values()})()
    # The pre-fix call: cmdLineArchs only, which archNamesByIsa had made bare.
    # Both modes reach it spelled alike, so it cannot tell them apart.
    preFix = _computeCacheKey(step, [GFX1250])
    assert preFix == _computeCacheKey(step, [GFX1250])
    # The bare run still hashes that way -- its caches are untouched -- while
    # the qualified one no longer lands on the same entry.
    assert _cacheKey([GFX1250]) == preFix
    assert _cacheKey([GFX1250 + ":xnack-"]) != preFix


# ---------------------------------------------------------------------------
# A hand-written qualifier is the one spec nothing else has already validated,
# and the base name stays valid however the suffix is misspelled -- so a typo
# reaches the capability lookup, misses, and leaves the build in the mode the
# config asked it to leave.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    [GFX1250, GFX1250 + ":xnack-", GFX1250 + ":xnack+", GFX1250 + ":xnack-[cu=64]",
     GFX1250 + ":xnack-:sramecc+", GFX1250_STRICT + ":xnack-"],
)
def test_target_id_qualifiers_accepts_every_well_formed_spec(spec):
    from tensilelite.Common.Architectures import verifyTargetIdQualifiers

    verifyTargetIdQualifiers(spec)  # must not raise


@pytest.mark.parametrize(
    "spec, match",
    [
        (GFX1250 + ":xnack--", "Unknown target ID qualifier"),
        (GFX1250 + ":xnack", "Unknown target ID qualifier"),
        (GFX1250 + ":xnck-", "Unknown target ID qualifier"),
        (GFX1250 + ":XNACK-", "Unknown target ID qualifier"),
        (GFX1250 + ":xnack-:xnack+", "Repeated xnack qualifier"),
        (GFX1250 + ":xnack-:xnack-", "Repeated xnack qualifier"),
        (GFX1250 + ":sramecc+:sramecc-", "Repeated sramecc qualifier"),
    ],
)
def test_target_id_qualifiers_rejects_a_misspelling_or_a_repeat(spec, match):
    from tensilelite.Common.Architectures import verifyTargetIdQualifiers

    with pytest.raises(ValueError, match=match):
        verifyTargetIdQualifiers(spec)


def test_config_architecture_rejects_a_misspelled_qualifier():
    """The config is where this matters: nothing downstream can catch it."""
    from tensilelite.Common.Architectures import ARCH_CAP_OVERRIDES
    from tensilelite.run import archNamesFromConfig

    isaList = [ISA_GFX1250]
    assert archNamesFromConfig(GFX1250 + ":xnack-", isaList, []) == [GFX1250 + ":xnack-"]

    with pytest.raises(ValueError, match="Unknown target ID qualifier"):
        archNamesFromConfig(GFX1250 + ":xnack--", isaList, [])

    # Why it has to be caught here: the typo names no override, so the build
    # would have run with replay left on -- the opposite of what was asked.
    assert GFX1250 + ":xnack-" in ARCH_CAP_OVERRIDES
    assert GFX1250 + ":xnack--" not in ARCH_CAP_OVERRIDES


def test_xnack_is_stripped_by_exact_match_not_by_prefix(monkeypatch):
    """A misspelled qualifier must survive to be refused, not be stripped.

    compilerTargetOf drops the xnack token only to reach a target the compiler
    will take. A prefix match also eats ``xnack-typo``, so the spec comes back
    as bare gfx1250 -- which the compiler accepts, leaving the build on the
    default replay mode with nothing to report. Checked against a toolchain that
    refuses every xnack-qualified id, which is the one that makes the fallback
    run at all.
    """
    import tensilelite.Common.Architectures as Arch

    monkeypatch.setattr(Arch, "_targetIdAccepted", lambda compiler, target: ":xnack" not in target)

    assert Arch._withoutXnack(GFX1250 + ":xnack-") == GFX1250
    assert Arch._withoutXnack(GFX1250 + ":xnack+") == GFX1250
    assert Arch._withoutXnack(GFX1250 + ":xnack-:sramecc+") == GFX1250 + ":sramecc+"
    for typo in (":xnack-typo", ":xnackfoo", ":xnack"):
        assert Arch._withoutXnack(GFX1250 + typo) == GFX1250 + typo
        # ... and so the spec reaches the compiler untouched rather than
        # degrading to a name that happens to be valid.
        assert Arch.compilerTargetOf(GFX1250 + typo, "cc") == GFX1250 + typo
    assert Arch.compilerTargetOf(GFX1250 + ":xnack-", "cc") == GFX1250


# ---------------------------------------------------------------------------
# A qualifier is worth forwarding only where it selects an override. One that
# selects nothing still reaches the compiler, and there it costs the
# xnack-agnostic code object without buying any capability.
# ---------------------------------------------------------------------------


def test_rebuild_target_drops_a_qualifier_that_selects_no_override():
    from tensilelite.ClientWriter import rebuildTargetGfx

    # gfx942 has no entry in ARCH_CAP_OVERRIDES, so :xnack+ changes nothing in
    # the re-spawned build -- while --offload-arch would pin the source kernels
    # to xnack+, which the bare name leaves loadable under either mode.
    assert rebuildTargetGfx("gfx942", ["gfx942:xnack+"]) == "gfx942"
    assert rebuildTargetGfx("gfx942", ["gfx942:xnack-"]) == "gfx942"
    # gfx1250:xnack- does select one, so it still goes.
    assert rebuildTargetGfx(GFX1250, [GFX1250 + ":xnack-"]) == GFX1250 + ":xnack-"
    assert rebuildTargetGfx(GFX1250, [GFX1250 + ":xnack-[cu=64]"]) == GFX1250 + ":xnack-"


def test_benchmark_cache_key_ignores_a_qualifier_that_selects_no_override():
    from tensilelite.BenchmarkProblems import _computeCacheKey, _CACHE_FIELDS

    step = type("Step", (), {attr: () for attr in _CACHE_FIELDS.values()})()
    bare = _computeCacheKey(step, ["gfx942"], ["gfx942"])
    # Same objects either way, so the entry stays shared rather than being
    # retired for a configuration whose caches are still good.
    assert _computeCacheKey(step, ["gfx942"], ["gfx942:xnack+"]) == bare
    assert _computeCacheKey(step, ["gfx942"], ["gfx942:xnack-"]) == bare
    # A bare stepping is in the override table too, but it is an architecture --
    # _Architectures already tells those apart, so it must not move the key.
    strictBare = _computeCacheKey(step, [GFX1250_STRICT], [GFX1250_STRICT])
    assert strictBare == _computeCacheKey(step, [GFX1250_STRICT])


def test_cap_override_key_ignores_everything_but_the_xnack_mode():
    from tensilelite.Common.Architectures import ARCH_CAP_OVERRIDES, capOverrideKeyOf

    key = GFX1250 + ":xnack-"
    assert key in ARCH_CAP_OVERRIDES
    # Order, an unrelated qualifier and a predicate each say nothing about the
    # xnack mode, so none of them may decide whether the override is found.
    for spelling in (key, key + ":sramecc+", GFX1250 + ":sramecc+:xnack-", key + "[cu=64]"):
        assert capOverrideKeyOf(spelling) == key
    assert capOverrideKeyOf(GFX1250) == GFX1250
    assert capOverrideKeyOf(GFX1250_STRICT) == GFX1250_STRICT


def test_cap_overrides_reach_a_spec_with_a_second_qualifier():
    from tensilelite.Common.Capabilities import applyArchCapOverrides
    from tensilelite.Common.Types import IsaInfo

    for spec in (GFX1250 + ":xnack-", GFX1250 + ":xnack-:sramecc+",
                 GFX1250 + ":sramecc+:xnack-"):
        iim = {ISA_GFX1250: IsaInfo({}, {"EnableXnackReplay": True}, {}, {})}
        applyArchCapOverrides(iim, [spec])
        assert iim[ISA_GFX1250].archCaps["EnableXnackReplay"] is False, spec


def test_config_rejects_two_entries_settling_the_detected_arch_differently():
    from tensilelite.run import archNamesFromConfig

    isaList = [ISA_GFX1250]
    # Order decided the mode before: one spelling tuned with replay on, the
    # reverse with it off, and neither said so.
    for cfg in (f"{GFX1250}:xnack-;{GFX1250}", f"{GFX1250};{GFX1250}:xnack-"):
        with pytest.raises(ValueError, match="different xnack modes"):
            archNamesFromConfig(cfg, isaList, [GFX1250])
    # Two spellings of one mode are not a conflict; a predicate is not a mode.
    assert archNamesFromConfig(
        f"{GFX1250}:xnack-;{GFX1250}:xnack-[cu=64]", isaList, [GFX1250]
    ) == [GFX1250 + ":xnack-[cu=64]"]


def test_all_absorbs_a_qualifier_that_changes_nothing():
    """`all` already covers the architecture; a mode it does not alter is noise."""
    base = expandAllArchitectures(["all"])
    for spec in ("gfx942:xnack+", "gfx942:xnack-", GFX1250_STRICT):
        assert expandAllArchitectures(["all", spec]) == base, spec


def test_all_keeps_a_qualifier_that_selects_an_override():
    """...and one that does alter it is a different build, not a spelling.

    Absorbed, `all;gfx1250:xnack-` quietly built gfx1250 with replay on -- the
    opposite of what the second entry asked for. Kept, it reaches the guard that
    refuses one architecture under two capability sets.
    """
    expanded = expandAllArchitectures(["all", GFX1250 + ":xnack-"])
    assert GFX1250 + ":xnack-" in expanded
    assert GFX1250 in expanded

    iim = {ISA_GFX1250: IsaInfo({}, {"EnableXnackReplay": True}, {}, {})}
    with pytest.raises(ValueError, match="share ISA"):
        applyArchCapOverrides(iim, [a for a in expanded if a.startswith(GFX1250)])


def test_config_allows_two_entries_with_the_same_effective_capabilities():
    """Only a differing xnack *mode* is a conflict, not a differing spelling.

    gfx942:xnack+ and gfx942:xnack- select no capability override at all, so a
    capability comparison would call them equivalent -- but the compiler takes
    them as distinct target IDs and the helper kernels differ, so picking one by
    position is the thing being refused.
    """
    from tensilelite.run import archNamesFromConfig

    isa942 = [gfxToIsa("gfx942")]
    with pytest.raises(ValueError, match="different xnack modes"):
        archNamesFromConfig("gfx942:xnack+;gfx942:xnack-", isa942, ["gfx942"])
    # One mode named twice is not a conflict, however it is spelled.
    assert archNamesFromConfig(
        "gfx942:xnack+;gfx942:xnack+[cu=64]", isa942, ["gfx942"]
    ) == ["gfx942:xnack+[cu=64]"]


@pytest.mark.parametrize("caps_from_map", [False, True], ids=["writer-target", "solution-caps"])
@pytest.mark.parametrize("target,mtype_nc", [
    ("gfx1250", False),
    ("gfx1250:xnack-", False),
    ("gfx1250-strict", True),
    ("gfx1250-strict:xnack-:sramecc+[cu=64]", True),
    ("gfx1251", False),
    ("gfx1251:xnack+", False),
])
def test_streamk_fences_follow_target_memory_types(gfx1250_cxx, target, mtype_nc, caps_from_map):
    """Exercise both channels that carry a shared-ISA target into the real writer."""
    srcs = _emit_streamk_srcs(target, caps_from_map=caps_from_map)
    assert srcs
    for src in srcs:
        invalidations = re.findall(r"global_inv scope:(SCOPE_\w+)", src)
        assert len(invalidations) >= 2  # polling and successful-acquire sites remain
        assert set(invalidations) == {"SCOPE_DEV" if mtype_nc else "SCOPE_SE"}
        assert ("global_wb scope:SCOPE_DEV" in src) is mtype_nc
        # Flags stay device-scoped VMEM operations; changing cache invalidation
        # scope must not select the SMEM flag policy or narrow the memory accesses.
        assert re.search(r"buffer_load\w* .*scope:SCOPE_DEV.*get flag", src)
        assert re.search(r"buffer_store\w* .*scope:SCOPE_DEV.*flag", src)
        assert _XCNT_DRAIN_MARKER in src
        producer = src[:src.index("// store all data before setting flag")]
        assert re.search(r"s_wait_loadcnt 0.*s_wait_storecnt 0.*s_barrier_signal -1.*s_barrier_wait -1\s*$",
                         producer, re.DOTALL)
        assert src.count("// wait for data store") == 3
        assert src.count("// acquire: wait for global_inv") == len(invalidations)


@pytest.mark.parametrize("isa", [ISA_GFX1250, ISA_GFX1251], ids=[GFX1250, GFX1251])
@pytest.mark.parametrize("mtype_nc", [None, True, False], ids=["missing", "nc", "coherent"])
def test_streamk_fence_policy_keeps_completion_waits(gfx1250_cxx, mtype_nc, isa):
    from types import SimpleNamespace
    import rocisa
    from tensilelite.Components.StreamK import StreamKMemoryOrderingDevScopeFences

    caps = {} if mtype_nc is None else {"MTypeNC": mtype_nc}
    writer = SimpleNamespace(states=SimpleNamespace(archCaps=caps))
    rocisa.rocIsa.getInstance().init(isa, str(gfx1250_cxx), False)
    rocisa.rocIsa.getInstance().setKernel(isa, 32)
    ordering = StreamKMemoryOrderingDevScopeFences()
    release = str(ordering.releaseFence(writer))
    acquire = str(ordering.acquireFence(writer))
    instructions = [line.split("//")[0].strip() for line in release.splitlines() if line.strip()]
    if mtype_nc is False:
        assert instructions == ["s_wait_loadcnt 0", "s_wait_storecnt 0"]
        assert "global_inv scope:SCOPE_SE" in acquire
    else:
        assert instructions == ["s_wait_loadcnt 0", "s_wait_storecnt 0",
                                "global_wb scope:SCOPE_DEV", "s_wait_loadcnt 0", "s_wait_storecnt 0"]
        assert "global_inv scope:SCOPE_DEV" in acquire
    assert acquire.index("global_inv") < acquire.index("s_wait_loadcnt 0")


@pytest.mark.parametrize("spec", ["gfx1250:xnack+", "gfx1250-strict:xnack+", "gfx1251:xnack+"])
def test_the_asan_xnack_mode_is_registered_as_a_spec_of_its_own(spec):
    """Nothing in Python writes these, which is exactly why they need pinning.

    A device ASAN build names the mode rather than leaving it to the driver, so
    the spec arrives from cmake and no caller here spells it -- it reads as a
    dead entry to anyone tidying the map. Dropping it configures cleanly and
    then fails inside TensileCreateLibrary, because the two checks between a
    request and codegen do not ask the same question: Tensile.py checks
    baseArchName, which a qualified spec passes on the strength of its base
    alone, while splitArchsFromPredicates matches the spec as written.
    """
    from tensilelite.Common.Architectures import splitArchsFromPredicates

    archs, _ = splitArchsFromPredicates([spec])
    assert archs == [spec]
