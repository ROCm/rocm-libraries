# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The C++ record builder has to stay on the Python builder.

solutionFromState and Solution.FromOriginalState are maintained together.
A field added on the Python side has to show up here, or this test fails.
Updating the checked-in record then fails SolutionRecord in tensilelite-tests
until the C++ builder emits the same lines. There is no Python binding: the
two tests share the files in test_data/solution_records and nothing else.

Each case of test_data/solution_records/fixtures.yaml is a derived state, the
map FromOriginalState and solutionFromState read: a base state of states/ with
the edits the case lists (solution_state_fixtures.py). The files built from it
are checked in:

  <name>.record.txt          one line per field of the library record
  <name>.predicates.yaml     the three predicate trees with their values, in
                             the {type, index, value} form state() gives them

The tensilelite-tests build writes each state as <name>.msgpack and the trees
as <name>.predicates.msgpack, because the C++ test has no YAML parser.
SolutionRecord builds the record from the msgpack, writes it with
MessagePackWriteSolutionData and compares the predicate trees node by node, so
a threshold, an operand or a feature the C++ builder drops fails there. Both
tests list the cases of fixtures.yaml, so adding one needs no change to either.

The gfx950-plain state is the custom.config block of a generated kernel. The
other bases come from derive_solution_records.py, which runs a real library
logic file or benchmark config through the Python derivation. The cases
together have to cover the ones listed in
test_fixtures_cover_the_predicate_families, so a swapped operand or an unread
feature cannot hide behind a symmetric kernel.
"""

import contextlib
import io
import json
import copy
import pickle
from types import SimpleNamespace

import pytest
import yaml

from solution_state_fixtures import fixtures, records_dir
from solution_state_fixtures import state as derived_state
from tensilelite.Common import IsaVersion, state
from tensilelite.Common.DataType import DataType
from tensilelite.Common.GlobalParameters import globalParameters
from tensilelite.Contractions import Solution
from tensilelite.SolutionStructs.Solution import Solution as OriginalSolution

pytestmark = pytest.mark.unit

FIXTURES = sorted(fixtures())


def _json(value):
    return json.dumps(value, separators=(",", ":"))


def _built(derived):
    """Solution.RecordFromOriginalState, the part of FromOriginalState the library write reads."""
    with contextlib.redirect_stdout(io.StringIO()):
        return Solution.RecordFromOriginalState(copy.deepcopy(derived))


def _linear_model(model):
    # The defaults the library loader gives a key the record leaves out.
    return {
        "slope": float(model.get("slope", 1.0)),
        "intercept": float(model.get("intercept", 0.0)),
        "max": float(model.get("max", 1000.0)),
    }


def _problem_type(problemType):
    """state() of the problem type, with the two DataType lists as names.

    An explicit list holds enum values and a default list holds DataTypes, so
    state() gives one as numbers and the other as names.
    """
    rv = state(problemType)
    for key in ("biasDataTypeWhiteList", "gateResidualDataTypeWhiteList"):
        rv[key] = [DataType(item).toName() for item in getattr(problemType, key)]
    return rv


def library_record(derived):
    """The library record FromOriginalState builds from one derived state, as the library reads it."""
    solution = _built(derived)
    # FromOriginalState leaves these unset without SolutionNameMin,
    # KernelNameMin or SolutionIndex. ContractionSolution has no unset value,
    # and applyNaming and FixSolutionIndices set them before a library write.
    name = "" if solution.name is None else solution.name
    kernelName = getattr(solution, "kernelName", "")
    index = 0 if solution.index is None else solution.index
    return {
        "solutionName": name,
        "kernelName": kernelName,
        "sizeMapping": state(solution.sizeMapping),
        "internalArgsSupport": state(solution.internalArgsSupport),
        "problemType": _problem_type(solution.problemType),
        "customKernel": state(solution.customKernel),
        "debugKernel": solution.debugKernel,
        "libraryLogicIndex": solution.libraryLogicIndex,
        "index": index,
        "solutionUid": solution.solutionUid,
        "ideals": {int(key): float(value) for key, value in solution.ideals.items()},
        "linearModel": _linear_model(solution.linearModel),
    }


def predicate_payload(derived):
    """Predicate arguments, not only their types. A threshold change fails this."""
    solution = _built(derived)
    return {
        "problem": state(solution.problemPredicate),
        "task": state(solution.taskPredicate),
        "hardware": state(solution.hardwarePredicate),
    }


def record_lines(record):
    lines = []

    def emit(prefix, value):
        if isinstance(value, dict) and value:
            for key, item in value.items():
                emit(f"{prefix}.{key}" if prefix else str(key), item)
        else:
            lines.append(f"{prefix}={_json(value)}")

    for key, value in record.items():
        emit(key, value)
    return lines


@pytest.mark.parametrize("name", FIXTURES)
def test_python_builder_matches_checked_in_record(name):
    derived = derived_state(name)
    expected = (records_dir() / f"{name}.record.txt").read_text().splitlines()
    assert record_lines(library_record(derived)) == expected


@pytest.mark.parametrize("name", FIXTURES)
def test_predicate_arguments_match_checked_in_payload(name):
    derived = derived_state(name)
    path = records_dir() / f"{name}.predicates.yaml"
    with path.open() as handle:
        expected = yaml.safe_load(handle)
    assert predicate_payload(derived) == expected


def _predicate_types(node):
    found = []
    if isinstance(node, dict):
        if "type" in node:
            found.append(node["type"])
        for item in node.values():
            found.extend(_predicate_types(item))
    elif isinstance(node, list):
        for item in node:
            found.extend(_predicate_types(item))
    return found


def _predicate_values(node, kind):
    if isinstance(node, dict):
        if node.get("type") == kind:
            yield node["value"]
        for item in node.values():
            yield from _predicate_values(item, kind)
    elif isinstance(node, list):
        for item in node:
            yield from _predicate_values(item, kind)


def test_fixtures_cover_the_predicate_families():
    """A fixture set of symmetric kernels cannot tell A from B or M from N.

    Each case below is one way a C++ builder can be wrong and still match a
    square, default-feature kernel. A fixture that stops covering a case fails
    here, not silently in the C++ comparison.
    """
    states = {name: derived_state(name) for name in FIXTURES}
    payloads = {name: predicate_payload(state) for name, state in states.items()}

    def problem(state):
        return state["ProblemType"]

    def some(test):
        return [name for name, state in states.items() if test(state)]

    assert some(lambda s: s["MacroTile0"] != s["MacroTile1"]), "no non-square tile"
    assert some(lambda s: s["MacroTile0"] >= 128 or s["MacroTile1"] >= 128), "no large tile"
    assert some(
        lambda s: s["GlobalReadVectorWidthA"] != s["GlobalReadVectorWidthB"]
    ), "GlobalReadVectorWidthA is always B"
    assert len({s["DepthU"] for s in states.values()}) >= 3, "DepthU barely varies"
    assert some(lambda s: problem(s)["DataTypeA"] != problem(s)["DataTypeB"]), "A type is B type"
    assert len({tuple(s["ISA"]) for s in states.values()}) >= 4, "too few architectures"

    assert some(lambda s: problem(s).get("MXBlockA", 0) > 0), "no MX kernel"
    assert some(lambda s: s.get("MXScaleFormat", "NoSwizzle") != "NoSwizzle"), "no MX scale format"
    assert some(
        lambda s: problem(s).get("MXBlockA", 0) > 0
        and problem(s).get("MXBlockFreeA", 1) != problem(s).get("MXBlockFreeB", 1)
    ), "MXBlockFree is always 1 or the same for A and B"
    assert some(
        lambda s: len(problem(s).get("ScaleBlockSizesA", [])) > 1
        and problem(s).get("Int4EncodingA") == "UnsignedBias8"
    ), "no int4 kernel with several group sizes and UnsignedBias8"
    assert some(lambda s: problem(s).get("StochasticRounding")), "no stochastic rounding"
    assert some(lambda s: s.get("TileProcessingStrategy") == "StreamK"), "no StreamK kernel"
    assert some(lambda s: s.get("ReuseAcrossPersistent")), "no ReuseAcrossPersistent kernel"
    assert some(
        lambda s: s["InternalSupportParams"].get("PersistentLoopArgsVersion") == 2
    ), "no PersistentLoopArgsVersion 2 kernel"
    assert some(
        lambda s: s["InternalSupportParams"].get("SupportOccupancyProbe")
    ), "no occupancy probe"

    persistent = ("StreamK", "DataParallel")
    assert some(
        lambda s: s["GlobalSplitU"] > 1 and s.get("TileProcessingStrategy") not in persistent
    ), "no GlobalSplitU above 1 with GlobalSplitUCheckMinK"
    assert some(lambda s: s["GlobalSplitU"] == -1), "no GlobalSplitU -1"
    assert some(
        lambda s: s["GlobalSplitU"] > 1 and s.get("_GlobalAccumulation") != "MultipleBuffer"
    ), "no GlobalSplitU above 1 that adds DeterministicMode"
    assert some(
        lambda s: s.get("TileProcessingStrategy") == "StreamK" and s.get("StreamKAtomic") == 1
    ), "no StreamKAtomic 1"
    assert some(
        lambda s: not s["EnableMatrixInstruction"] and s.get("SynchronizerSizeCheck")
    ), "no SynchronizerSizeCheck without matrix instructions"
    assert some(lambda s: s["KernelLanguage"] == "Source"), "no source kernel"

    assert some(lambda s: not problem(s).get("UseBeta", True)), "no kernel without beta"
    assert some(
        lambda s: problem(s).get("UseBias") and "BiasDataTypeList" not in problem(s)
    ), "no bias with the default type list"
    assert some(lambda s: problem(s).get("BiasSrc", "D") != "D"), "BiasSrc is always D"
    assert some(lambda s: problem(s).get("UseE")), "no UseE"
    assert some(
        lambda s: problem(s).get("UseGateResidual") and "GateResidualDataTypeList" not in problem(s)
    ), "no gate residual with the default type list"

    assert some(
        lambda s: tuple(s["ISA"]) == (9, 5, 0)
        and isinstance(s.get("DeviceNames"), list)
        and len(s["DeviceNames"]) > 1
        and any(name != name.lower() for name in s["DeviceNames"])
    ), "no gfx950 kernel with several DeviceNames, one upper-case"
    assert some(lambda s: s.get("CUCount")), "no CUCount"
    assert some(lambda s: s["SpaceFillingAlgo"]), "no space-filling workgroup mapping"
    assert some(
        lambda s: problem(s).get("MXBlockA", 0) != problem(s).get("MXBlockB", 0)
        and problem(s).get("DataTypeMXSA") != problem(s).get("DataTypeMXSB")
    ), "MXBlock and the MX scale type are always the same for A and B"

    assert some(lambda s: problem(s).get("Sparse")), "no sparse kernel"
    assert some(lambda s: problem(s).get("MetadataLayout")), "no MetadataLayout"
    assert some(lambda s: problem(s).get("Gradient")), "no gradient"
    assert some(lambda s: problem(s).get("UseScaleCD")), "no UseScaleCD"
    assert some(lambda s: problem(s).get("OutputAmaxD")), "no OutputAmaxD"
    assert some(lambda s: problem(s).get("OutputPeerD")), "no OutputPeerD"
    assert any(
        {"type": "PeerDCheck", "value": True} in payload["problem"]["value"]
        for payload in payloads.values()
    ), "no PeerDCheck set to true"
    assert some(lambda s: problem(s).get("F32XdlMathOp", 0) != 0), "F32XdlMathOp is always Float"
    assert some(lambda s: problem(s)["ComputeDataType"] != 0), "the compute type is always Float"
    assert some(lambda s: problem(s).get("ScaleZeroPointA")), "no ScaleZeroPointA"
    assert some(
        lambda s: problem(s).get("Int4EncodingA") == "Signed" and problem(s).get("ScaleBlockSizesA")
    ), "no int4 kernel with an explicit Signed encoding"

    types = {name: set(_predicate_types(payload)) for name, payload in payloads.items()}
    assert any("Or" in kinds for kinds in types.values()), "no Or predicate"
    assert any("ScaleBlockSizeA" in kinds for kinds in types.values())
    assert any("GlobalSplitUCheckMinK" in kinds for kinds in types.values())
    for kind in (
        "DeterministicMode",
        "BetaZero",
        "CUCount",
        "PciChipId",
        "AIGreaterThanEqual",
        "AILessThanEqual",
        "Free0SizeMultiple",
        "Free1SizeMultiple",
        "BoundSizeMultiple",
        "SizeEqual",
        "SizeGreaterThan",
        "SizeLessThan",
        "StrideAEqual",
        "StrideBEqual",
        "StrideCEqual",
        "StrideDEqual",
        "BatchSizeEqual",
        "CDStridesEqual",
        "GemmA2AShape",
        "A2AGemmShape",
    ):
        assert any(kind in kinds for kinds in types.values()), f"no {kind} predicate"
    assert any(
        "Or" in _predicate_types(payload["hardware"]) for payload in payloads.values()
    ), "no Or of chip ids"
    assert any(
        {"type": "SwizzleTensorA", "value": True} in payload["problem"]["value"]
        for payload in payloads.values()
    ), "no SwizzleTensorA predicate set to true"

    gl2 = [
        value
        for payload in payloads.values()
        for value in _predicate_values(payload["problem"], "GL2PrefetchSAddrOffsetLimitCheck")
    ]
    assert gl2, "no GL2PrefetchSAddrOffsetLimitCheck predicate"
    for a, b in (
        ("TLUA", "TLUB"),
        ("DepthUA", "DepthUB"),
        ("ClusterMT0", "ClusterMT1"),
        ("MXBlockA", "MXBlockB"),
        ("MXBlockFreeA", "MXBlockFreeB"),
    ):
        assert any(value[a] != value[b] for value in gl2), f"GL2 prefetch {a} is always {b}"
    assert any(value["Metadata"] for value in gl2), "no GL2 prefetch with metadata"

    def gl2_prefetch(s):
        return s.get("PrefetchGL2", 0) > 0 and s.get("PrefetchGL2SAddr")

    assert some(
        lambda s: gl2_prefetch(s) and s["MacroTile0"] != s["MacroTile1"]
    ), "no GL2 prefetch on a non-square tile"
    assert [
        name
        for name, state in states.items()
        if state.get("PrefetchGL2", 0) > 0
        and not state.get("PrefetchGL2SAddr")
        and not any(
            _predicate_values(payloads[name]["problem"], "GL2PrefetchSAddrOffsetLimitCheck")
        )
    ], "no PrefetchGL2 without PrefetchGL2SAddr"
    assert some(
        lambda s: gl2_prefetch(s)
        and s.get("enableTDMMetadata")
        and problem(s).get("Sparse") == 2
        and s["ClusterDim"][0] != s["ClusterDim"][1]
        and s["_DepthUMetadata"] != s["DepthU"]
        and problem(s).get("TLUMetadata") != problem(s)["TLUA"]
    ), "no GL2 prefetch with metadata fields that differ from the A and B ones"
    assert some(
        lambda s: gl2_prefetch(s) and problem(s).get("MXBlockFreeB", 1) < 1
    ), "no GL2 prefetch with an MXBlockFree below 1"

    formats = {
        name: list(_predicate_values(payload["problem"], "MXScaleFormatEquals"))
        for name, payload in payloads.items()
    }
    assert {1, 3}.issubset(
        {value for values in formats.values() for value in values}
    ), "no MXScaleFormatEquals with a loose and an exact format"
    for only, other in (("MXBlockA", "MXBlockB"), ("MXBlockB", "MXBlockA")):
        assert [
            name
            for name, state in states.items()
            if problem(state).get(only, 0) and not problem(state).get(other, 0) and formats[name]
        ], f"no MXScaleFormatEquals with only {only}"
    assert [
        name
        for name, state in states.items()
        if not problem(state).get("MXBlockA", 0)
        and not problem(state).get("MXBlockB", 0)
        and not formats[name]
    ], "no kernel without MX scales"
    assert any("AlphaValue" in kinds for kinds in types.values()), "no AlphaValue predicate"

    mappings = [library_record(state)["sizeMapping"] for state in states.values()]
    for key in (
        "adaptiveGemm",
        "temporalHintD",
        "PrefetchLocalRead",
        "HalfPLR",
        "PrefetchGL2",
        "TDMInst",
        "Multicast",
        "a2aSubRounds",
    ):
        assert len({mapping[key] for mapping in mappings}) > 1, f"sizeMapping {key} never varies"
    assert some(lambda s: problem(s).get("FusedA2A") == "GemmA2A"), "no GemmA2A"
    assert some(lambda s: problem(s).get("FusedA2A") == "A2AGemm"), "no A2AGemm"
    bounds = [item["type"] for item in payloads["gfx950-plain-a2a-gemm-bounds"]["problem"]["value"]]
    assert bounds.index("SizeEqual") < bounds.index("A2AGemmShape"), bounds


def test_record_holds_every_solution_state_key():
    """A field added to Solution.StateKeys has to reach the record and the C++ comparison."""
    record = library_record(derived_state("gfx950-plain"))
    renamed = {"name": "solutionName"}
    # The predicate trees are compared through <name>.predicates.yaml.
    trees = {"problemPredicate", "taskPredicate", "hardwarePredicate"}
    assert {renamed.get(key, key) for key in Solution.StateKeys} == set(record) | trees


@pytest.mark.parametrize(
    "stored, uid",
    [
        ("0uR2wCMAxx2r", 366142972527246757),
        ("0UR2wCMAxx2r", 366142972527246757),
        ("0uLygHa16AHYF", (1 << 64) - 1),
    ],
)
def test_state_holds_the_stored_solution_uid(stored: str, uid: int) -> None:
    """The library metadata carries the UID the logic YAML stores, not a new one.

    Args:
        stored: The SolutionUID text of the state.
        uid: The value it decodes to.
    """
    derived = derived_state("gfx950-plain")
    derived["SolutionUID"] = stored
    record = _built(derived)
    assert state(record)["solutionUid"] == uid
    assert record.solutionUidStored is True
    assert "solutionUidStored" not in state(record)


def test_state_draws_a_solution_uid_when_none_is_stored() -> None:
    """A state without a SolutionUID gets a new, non-zero one, marked as drawn."""
    derived = derived_state("gfx950-plain")
    del derived["SolutionUID"]
    record = _built(derived)
    assert state(record)["solutionUid"] != 0
    assert record.solutionUidStored is False
    assert "solutionUidStored" not in state(record)


@pytest.mark.parametrize("stored", ["0uR2w-CMAxx2r", "0uLygHa16AHYG", 5])
def test_bad_solution_uid_names_the_logic_file(stored: object) -> None:
    """A SolutionUID the codec rejects fails with the logic file in the message.

    Args:
        stored: A SolutionUID value decode_solution_uid rejects.
    """
    derived = derived_state("gfx950-plain")
    derived["SolutionUID"] = stored
    with contextlib.redirect_stdout(io.StringIO()):
        with pytest.raises(ValueError, match=r"^logic/x\.yaml: bad SolutionUID: "):
            Solution.RecordFromOriginalState(derived, "logic/x.yaml")


@pytest.mark.parametrize(
    "name, edit",
    [
        ("gfx1250-streamk-cluster-rap-probe", lambda s: s.update(ClusterDim=[1, 3])),
        ("gfx1151-int4", lambda s: s["ProblemType"].update(Int4EncodingA="Unsigned")),
    ],
    ids=["cluster-1x3", "int4-unsigned"],
)
def test_builds_records_solution_from_state_rejects(name, edit):
    """SolutionState.hpp lists the states solutionFromState rejects and this builder accepts."""
    derived = derived_state(name)
    edit(derived)
    library_record(derived)


@pytest.mark.parametrize(
    "packed, a, b",
    [
        ("Float8BFloat8", "Float8", "BFloat8"),
        ("BFloat8Float8", "BFloat8", "Float8"),
        ("Float8BFloat8_fnuz", "Float8_fnuz", "BFloat8_fnuz"),
        ("BFloat8Float8_fnuz", "BFloat8_fnuz", "Float8_fnuz"),
    ],
)
def test_packed_fp8_type_splits_into_a_and_b(packed, a, b):
    """No fixture reaches the split; SolutionState.PackedFp8OperandsSplitIntoAAndB checks C++."""
    derived = derived_state("gfx950-plain")
    problem = derived["ProblemType"]
    for key in ("DataTypeA", "DataTypeB", "MacDataTypeA", "MacDataTypeB"):
        del problem[key]
    problem["DataType"] = DataType(packed).value
    record = library_record(derived)["problemType"]
    assert (record["aType"], record["bType"]) == (a, b)
    assert (record["computeInputTypeA"], record["computeInputTypeB"]) == (packed, packed)


@pytest.mark.parametrize("declared", (True, False))
def test_custom_kernel_uniform_summation_order_is_recorded(declared):
    derived = derived_state("gfx950-plain")
    derived["CustomKernel"]["uniformSummationOrder"] = declared
    record = library_record(derived)
    assert record["customKernel"]["uniformSummationOrder"] is declared
    assert f"customKernel.uniformSummationOrder={_json(declared)}" in record_lines(record)


def test_record_from_original_state_solution_index_conversion():
    from tensilelite import Contractions

    derived = derived_state("gfx950-plain")
    derived.pop("SolutionIndex", None)
    assert Contractions.Solution.RecordFromOriginalState(dict(derived)).libraryLogicIndex == -1

    d_str = dict(derived, SolutionIndex=" 17 ")
    assert Contractions.Solution.RecordFromOriginalState(d_str).libraryLogicIndex == 17

    for bad in (None, True, False, 3.5):
        with pytest.raises(ValueError):
            Contractions.Solution.RecordFromOriginalState(dict(derived, SolutionIndex=bad))


def test_predicate_fast_dispatch_preserves_dynamic_errors_and_order():
    from tensilelite import Contractions

    derived = derived_state("gfx950-plain")
    pt = Contractions.ProblemType.FromOriginalState(derived["ProblemType"])

    # Dynamic ProblemPredicate error branches must still raise RuntimeError.
    with pytest.raises(RuntimeError, match="Unknown assertion key"):
        Contractions.ProblemPredicate.FromOriginalState(dict(derived, AssertBogusKey=1), pt)
    with pytest.raises(RuntimeError, match="Unknown Multiple Value"):
        Contractions.ProblemPredicate.FromOriginalState(dict(derived, CustomFooMultiple=2), pt)
    # Value 1 on an unrecognized *Multiple key is still ignored.
    p_ok = Contractions.ProblemPredicate.FromOriginalState(dict(derived, CustomFooMultiple=1), pt)
    assert p_ok == Contractions.ProblemPredicate.FromOriginalState(derived, pt)

    # TaskPredicate emits WorkspaceCheck before LaunchLimits and raises on bad value.
    tp = Contractions.TaskPredicate.FromOriginalState(dict(derived, _WorkspaceSizePerElemC=4), pt)
    assert tp.tag == "And"
    assert tp.value[0].tag == "WorkspaceCheck"
    assert tp.value[1].tag == "LaunchLimits"
    with pytest.raises(TypeError):
        Contractions.TaskPredicate.FromOriginalState(dict(derived, _WorkspaceSizePerElemC=None), pt)


@pytest.fixture
def refresh_generator(monkeypatch):
    config = derived_state("gfx942-streamk-atomic-gsu")
    config.update(WorkAssignment="DynamicWorkQueue", StreamKAtomic=0, GlobalSplitU=1)
    isa = IsaVersion(*config["ISA"])
    assembler = SimpleNamespace(code_object_version="5", rocm_version=None)
    isa_info = {isa: SimpleNamespace(asmCaps={"SupportedISA": True, "HasSAtomic": True})}
    monkeypatch.setitem(globalParameters, "PrintLDSLayout", False)

    def construct(state, print_rejections=False):
        return OriginalSolution(
            state, False, print_rejections, False, assembler, isa_info, "logic/x.yaml"
        )

    generator = construct(config)
    assert generator["Valid"] is True
    return generator, construct


def test_refresh_matches_reconstruction_after_record_creation(refresh_generator, capsys):
    generator, construct = refresh_generator
    before = generator.getAttributes()
    support = before["InternalSupportParams"]
    devices = before["DeviceNames"]
    before.update(
        PrefetchGlobalReadA=0,
        PrefetchGlobalReadB=0,
        PostLoopStoreInNll=True,
        AssertSizeEqual={0: 64},
        AssertSizeGreaterThan={1: 32},
        AssertSizeLessThan={3: 256},
        AssertAnySizeLessThan={0: 128, 1: 128},
        AssertTensorBytesLessThan=1048576,
        BatchSizeEqual=1,
    )
    support["SupportStreamKArrivalFixup"] = False
    support["SupportStreamKDynamicUnevenParts"] = False
    generator._name = "cached name"
    Solution.RecordFromOriginalState(before, generator.srcName)
    capsys.readouterr()

    expected = construct(copy.deepcopy(before), print_rejections=True)
    expected_output = capsys.readouterr().out
    assert generator.tryRefreshForLibrary(True) is True
    assert capsys.readouterr().out == expected_output
    assert "equal pair (0, 0)" in expected_output
    assert generator._name is None
    assert generator.getAttributes() is not before
    assert generator["InternalSupportParams"] is not support
    assert generator["DeviceNames"] is not devices
    assert generator["PostLoopStoreInNll"] is False
    assert generator["InternalSupportParams"]["SupportStreamKArrivalFixup"] is True
    assert generator["InternalSupportParams"]["SupportStreamKDynamicUnevenParts"] is True
    assert pickle.dumps(generator.getAttributes()) == pickle.dumps(expected.getAttributes())


@pytest.mark.parametrize(
    "key,value",
    [
        ("KernelLanguage", "Source"),
        ("Valid", False),
        ("AssignedDerivedParameters", False),
        ("AssignedProblemIndependentDerivedParameters", 1),
        ("NoReject", True),
        ("CustomKernel", {"name": "handwritten"}),
        ("CustomKernel", {"name": "generated", "generated": True}),
        ("CustomKernelName", "legacy"),
        ("CustomKernelSizePredicate", [{"tag": "SizeEqual", "index": 0, "value": 64}]),
        ("StreamK", 4),
        ("_PersistentLoop", 1),
        ("InternalSupportParams", {}),
    ],
)
def test_ineligible_refresh_preserves_generator(refresh_generator, key, value, capsys):
    generator, _ = refresh_generator
    generator[key] = value
    generator._name = "cached name"
    before = generator.getAttributes()
    snapshot = pickle.dumps(before)
    capsys.readouterr()

    assert generator.tryRefreshForLibrary(True) is False
    assert generator.getAttributes() is before
    assert pickle.dumps(before) == snapshot
    assert generator._name == "cached name"
    assert capsys.readouterr().out == ""


def test_ineligible_refresh_preserves_legacy_argument_layout(refresh_generator):
    generator, _ = refresh_generator
    before = generator.getAttributes()
    generator["WorkAssignment"] = "StaticGrid"
    generator["TileProcessingStrategy"] = "DataParallel"
    generator["InternalSupportParams"]["KernArgsVersion"] = 2
    snapshot = pickle.dumps(before)

    assert generator.tryRefreshForLibrary(False) is False
    assert generator.getAttributes() is before
    assert pickle.dumps(before) == snapshot


def test_refresh_propagates_normalization_error(refresh_generator):
    generator, construct = refresh_generator
    generator["TileProcessingStrategy"] = "invalid"
    before = generator.getAttributes()
    snapshot = pickle.dumps(before)

    with pytest.raises(ValueError, match="TileProcessingStrategy must be") as expected:
        construct(copy.deepcopy(before))
    with pytest.raises(expected.type) as actual:
        generator.tryRefreshForLibrary(False)
    assert str(actual.value) == str(expected.value)
    assert generator.getAttributes() is before
    assert pickle.dumps(before) == snapshot


def test_refresh_preserves_rejection_diagnostic(refresh_generator, capsys):
    generator, construct = refresh_generator
    before = generator.getAttributes()
    before.update(PrefetchGlobalReadA=1, SolutionIndex=-1)
    capsys.readouterr()

    expected = construct(copy.deepcopy(before), print_rejections=True)
    expected_output = capsys.readouterr().out
    assert generator.tryRefreshForLibrary(True) is True
    assert capsys.readouterr().out == expected_output
    assert "must both be set or both omitted" in expected_output
    assert generator["Valid"] is expected["Valid"] is False
    assert before["Valid"] is True


def test_refresh_propagates_indexed_rejection(refresh_generator, capsys):
    generator, construct = refresh_generator
    before = generator.getAttributes()
    before.update(PrefetchGlobalReadA=1, SolutionIndex=17)
    capsys.readouterr()

    with pytest.raises(Exception, match="Any rejection of a LibraryLogic is not expected") as expected:
        construct(copy.deepcopy(before), print_rejections=True)
    expected_output = capsys.readouterr().out
    with pytest.raises(expected.type) as actual:
        generator.tryRefreshForLibrary(True)
    assert str(actual.value) == str(expected.value)
    assert capsys.readouterr().out == expected_output
    assert generator.getAttributes() is before
    assert before["Valid"] is True


def write_fixture(name):
    """The golden files of one case. Each C++ comparison reads them back."""
    derived = derived_state(name)
    directory = records_dir()
    lines = record_lines(library_record(derived))
    (directory / f"{name}.record.txt").write_text("\n".join(lines) + "\n")
    payload = predicate_payload(derived)
    (directory / f"{name}.predicates.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    return len(lines)


if __name__ == "__main__":
    # Regenerates the checked-in files after a deliberate Python change, or after
    # a base state or fixtures.yaml changed. The C++ test then fails until
    # solutionFromState builds the new record and predicate trees.
    for name in FIXTURES:
        print(name, write_fixture(name))
