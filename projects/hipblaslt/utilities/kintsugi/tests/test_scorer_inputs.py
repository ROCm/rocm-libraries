# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The scorer's inputs are TensileLite's whole type table, MX block sizes, and the same fields
the runtime gives Origami when it ranks a Prediction library, compared one by one."""

import re
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import scoring

from .advisor_cases import needs_generator

HIPBLASLT = Path(__file__).resolve().parents[3]
HOST = HIPBLASLT / "tensilelite" / "include" / "Tensile"
ORIGAMI = HIPBLASLT.parents[1] / "shared" / "origami"
SHAPE = {"m": 3000, "n": 500, "k": 7000, "batch": 2}


def _native():
    try:
        return scoring.native_module()[0]
    except (ValueError, ImportError, OSError):
        return None


NATIVE = _native()
TYPES = [dict(row) for row in NATIVE.data_types()] if NATIVE else []
IDS = {row["name"]: row["id"] for row in TYPES}
ARCHS = [str(name) for name in NATIVE.architectures()] if NATIVE else []
needs_scorer = pytest.mark.skipif(NATIVE is None, reason="requires the current origami-score")


def source(path):
    if not path.is_file():
        pytest.skip(f"requires {path.name} in the checkout")
    return path.read_text()


def code(text):
    """C++ source with its comments blanked, so that no check reads a comment as code. A
    string literal is kept whole."""
    return re.sub(
        r'"(?:\\.|[^"\\\n])*"|//[^\n]*|/\*.*?\*/',
        lambda found: found.group(0) if found.group(0).startswith('"') else " ",
        text,
        flags=re.S,
    )


def braces(text, start):
    """The text inside the first braces at or after ``start``, and the place after them."""
    start = text.index("{", start) + 1
    depth, place = 1, start
    while depth:
        depth += {"{": 1, "}": -1}.get(text[place], 0)
        place += 1
    return text[start : place - 1], place


def device(arch):
    recorded = next((dict(d) for d in NATIVE.reference_devices() if d["arch"] == arch), None)
    return recorded or {
        "kind": "properties",
        "arch": arch,
        "multiProcessorCount": 96,
        "sharedMemPerBlock": 65536,
        "regsPerBlock": 131072,
        "l2CacheSize": 4194304,
        "clockRate": 2400000,
        "memoryClockRate": 1600000,
        "numXccs": None,
        "pciChipId": None,
        "uniformSummationOrder": 1,
    }


def runtime_conversion():
    """The runtime's own type conversion (datatypeToAnalyticalDatatype), as a mapping from
    TensileLite name to Origami name, read from its source."""
    text = code(source(HOST / "UtilsOrigami.hpp"))
    body, _ = braces(text, text.index("datatypeToAnalyticalDatatype("))
    return dict(
        re.findall(r"case rocisa::DataType::(\w+):\s*return origami::data_type_t::(\w+);", body)
    )


def initializer(text, opening):
    """The designated-initializer field names of the braces that follow ``opening``, with the
    fields of a nested initializer returned under its own name."""
    body, _ = braces(text, text.index(opening) + len(opening))
    fields, nested, level, last = [], {}, 0, None
    for match in re.finditer(r"[{}]|\.(\w+)\s*=", body):
        token = match.group(0)
        if token == "{":
            level += 1
        elif token == "}":
            level -= 1
        elif level == 0:
            last = match.group(1)
            fields.append(last)
        elif level == 1 and last is not None:
            nested.setdefault(last, []).append(match.group(1))
    return fields, nested


def kernel(**changes):
    """A kernel as the host's loader holds it (the serialized size-mapping names)."""
    base = {
        "index": 3,
        "macroTile": [64, 128, 1],
        "depthU": 256,
        "matrixInstruction": [16, 16, 128, 1],
        "workGroup": [256, 1, 1],
        "customMainLoopScheduling": 0,
        "CUOccupancy": 3,
        "workGroupMapping": 8,
        "workGroupMappingXCC": 1,
        "workGroupMappingXCCGroup": -1,
        "nonTemporalA": 0,
        "nonTemporalB": 0,
        "NonTemporalD": 0,
        "workspaceSizePerElemC": 0,
        "globalAccumulation": 0,
        "globalSplitU": 1,
        "grvwA": 2,
        "grvwB": 4,
        "gwvwD": 8,
        "VectorWidthA": 1,
        "VectorWidthB": 2,
        "LocalSplitU": 1,
        "DirectToVgprA": False,
        "DirectToVgprB": False,
        "DirectToLdsA": False,
        "DirectToLdsB": False,
        "WavefrontSize": 64,
        "WaveGroup": [2, 4],
        "PrefetchGlobalRead": 2,
    }
    return dict(base, **changes)


def inputs(scorer, record):
    """What ``scorer`` ranks the loader record ``record`` with at SHAPE."""
    return NATIVE.rank_inputs(scorer.target, scorer.problem_type, record, SHAPE)


def problem_type(a, b, dest="Float", *, mac_a=None, mac_b=None, **fields):
    """A logic file's problem type with type ids for the storage types ``a`` and ``b``, and
    for the MAC types where they differ."""
    out = {
        "DataType": IDS[mac_a or a],
        "DataTypeA": IDS[a],
        "DataTypeB": IDS[b],
        "MacDataTypeA": IDS[mac_a or a],
        "MacDataTypeB": IDS[mac_b or b],
        "DestDataType": IDS[dest],
        "ComputeDataType": IDS["Float"],
        "TransposeA": True,
        "TransposeB": False,
    }
    out.update(fields)
    return out


# --- the type table --------------------------------------------------------------------------


@needs_scorer
def test_the_type_table_is_tensilelites_joined_to_origamis():
    enum = source(HIPBLASLT / "tensilelite" / "rocisa" / "rocisa" / "include" / "enum.hpp")
    body = enum[enum.index("enum class DataType") :]
    named = [item.strip() for item in body[body.index("{") + 1 : body.index("}")].split(",")]
    named = [item for item in named if item and item != "Count" and not item.startswith("None")]
    assert [(row["id"], row["name"]) for row in TYPES] == list(enumerate(named))
    origami = set(
        re.findall(
            r'case data_type_t::(\w+): return "\1";', source(ORIGAMI / "src/origami/types.cpp")
        )
    )
    converted = runtime_conversion()
    for row in TYPES:
        name = row["name"]
        # A represented type is the Origami type of the same name. An excluded one has no
        # Origami type (types.cpp), and the runtime's own conversion throws for it too.
        assert row["origami"] == (name if name in origami else None), row
        assert (name in converted) == (row["origami"] is not None), name
        if row["origami"]:
            assert converted[name] == row["origami"]
            assert row["bits"] == round(8 * row["bytes"]), row
        else:
            assert row["bits"] is None and row["operand_a"] is None and row["operand_b"] is None
    excluded = sorted(row["name"] for row in TYPES if row["origami"] is None)
    # The MX scale types are never an operand. Origami names no half-precision complex type.
    assert excluded == ["ComplexBFloat16", "ComplexHalf", "E5M3", "E8"]
    assert {"Float4", "Float6", "BFloat6", "Int4", "ComplexFloat"} <= set(origami)
    # A mixed type names operand A's type, then B's.
    for row in TYPES:
        pair = (row["operand_a"], row["operand_b"])
        if row["origami"] and pair != (row["origami"], row["origami"]):
            assert row["name"] == pair[0].removesuffix("_fnuz") + pair[1], row
    assert not re.search(r"case \d+:", source(ORIGAMI / "edit_delta" / "bindings.cpp"))
    assert scoring.data_types() == TYPES


def test_the_python_type_codes_are_tensilelites():
    """The space module's type codes are rocisa's enum, in both directions, read from its header
    (no built module needed, so a checkout never skips this)."""
    from ..space import origami

    enum = source(HIPBLASLT / "tensilelite" / "rocisa" / "rocisa" / "include" / "enum.hpp")
    body = enum[enum.index("enum class DataType") :]
    named = [item.strip() for item in body[body.index("{") + 1 : body.index("}")].split(",")]
    named = [item for item in named if item and item != "Count" and not item.startswith("None")]
    assert origami.DATA_TYPES == {name: code for code, name in enumerate(named)}
    assert sorted(origami.DATA_TYPES.values()) == list(range(len(named)))
    if TYPES:
        assert origami.DATA_TYPES == IDS


@needs_scorer
def test_an_unknown_or_unconvertible_type_fails_by_name():
    profile = NATIVE.profile(ARCHS[0], device(ARCHS[0]))
    plain = problem_type("Float8", "Float8")
    # Every type field holds an id of the table, whether or not a ranking reads the field.
    typed = [key for key in dict(plain, DataTypeMXSA=0, DataTypeMXSB=0, F32XdlMathOp=0)]
    typed = [key for key in typed if scoring.is_type_field(key)]
    assert {"DataTypeMXSA", "ComputeDataType", "F32XdlMathOp", "MacDataTypeB"} <= set(typed)
    for key in typed:
        for bad in (len(TYPES), -1, 77, "Float8", 1.5):
            why = f"unsupported data type: {key} is not an id of TensileLite's type table"
            answer = NATIVE.rank_latency(profile, dict(plain, **{key: bad}), kernel(), SHAPE)
            assert answer["status"] == "unsupported" and why in answer["detail"], (key, bad)
            with pytest.raises(ValueError, match=re.escape(why)):
                NATIVE.rank_inputs(profile, dict(plain, **{key: bad}), kernel(), SHAPE)
    # An operand type Origami has no counterpart of (a scale type) is refused by name.
    for key in ("DataTypeA", "DataTypeB", "MacDataTypeA", "DestDataType"):
        why = f"Origami has no type for TensileLite's E8 (id {IDS['E8']})"
        answer = NATIVE.rank_latency(profile, dict(plain, **{key: IDS["E8"]}), kernel(), SHAPE)
        assert answer["status"] == "unsupported" and why in answer["detail"], key
        with pytest.raises(ValueError, match=re.escape(why)):
            NATIVE.rank_inputs(profile, dict(plain, **{key: IDS["E8"]}), kernel(), SHAPE)
    # A scale type in a scale field is in the table, so it is accepted.
    scaled = dict(plain, DataTypeMXSA=IDS["E8"], DataTypeMXSB=IDS["E5M3"])
    assert NATIVE.rank_latency(profile, scaled, kernel(), SHAPE)["status"] == "ok"
    # The native scorer takes a block size and a free extent as non-negative integers only.
    # It refuses a tile, a string, a negative number and a fraction by the field's name.
    for key, held in (("MXBlockA", plain), ("MXBlockFreeA", dict(plain, MXBlockA=32))):
        for block in ([8, 32], "32", -1, 2.5):
            answer = NATIVE.rank_latency(profile, dict(held, **{key: block}), kernel(), SHAPE)
            assert answer["status"] != "ok" and f"invalid {key}" in answer["detail"], (key, block)
    # Every type Origami names reaches the problem under its own name, as A, B and D.
    for row in TYPES:
        if row["origami"] is None:
            continue
        kind = dict(plain, DataTypeA=row["id"], DataTypeB=row["id"], DestDataType=row["id"])
        given = NATIVE.rank_inputs(profile, kind, kernel(), SHAPE)["problem"]
        assert given["a_dtype"] == row["operand_a"] and given["b_dtype"] == row["operand_b"]
        assert given["c_dtype"] == given["d_dtype"] == row["operand_a"]


def test_each_operand_pair_of_tensilelite_converts_or_is_refused_by_name():
    """Each operand pair of TensileLite's GEMM type catalog is asked as (A, B) and as (B, A).
    A pair of types Origami names converts through the scorer's table, and the capability
    report says whether A's type has a matrix instruction on the device. A pair with a type
    Origami does not name is refused by that name."""
    import importlib

    pytest.importorskip("tensilelite.Common.DataType", reason="requires TensileLite")
    if NATIVE is None:
        pytest.skip("requires the current origami-score")
    from tensilelite.Common.DataType import DataType

    catalog = importlib.import_module("tensilelite.SolutionStructs.Problem")._validGEMMTypes
    by_id = {row["id"]: row for row in TYPES}
    arch = next((a for a in ARCHS if "Float4" in NATIVE.instructions(a, device(a))), ARCHS[0])
    table = NATIVE.instructions(arch, device(arch))
    profile = NATIVE.profile(arch, device(arch))
    pairs = {(DataType(row[0]).value, DataType(row[1]).value) for row in catalog}
    assert len(pairs) > 12 and any(a != b for a, b in pairs)
    converted = 0
    for a, b in sorted(pairs | {(y, x) for x, y in pairs}):
        kind = {"DataType": a, "DataTypeA": a, "DataTypeB": b, "MacDataTypeA": a}
        kind.update(MacDataTypeB=b, DestDataType=IDS["Float"])
        report = scoring.capability(arch, kind, device=device(arch))
        missing = [by_id[code]["name"] for code in (a, b) if by_id[code]["operand_a"] is None]
        if missing:  # a catalog type Origami does not name is refused by that name
            assert report["status"] == "unscoreable"
            assert any(name in report["reason"] for name in missing), report
            continue
        given = NATIVE.rank_inputs(profile, kind, kernel(), SHAPE)["problem"]
        assert given["a_dtype"] == by_id[a]["operand_a"], (a, b)
        assert given["b_dtype"] == by_id[b]["operand_b"], (a, b)
        assert report["types"]["mi"] == given["mi_dtype"] == by_id[a]["operand_a"]
        assert (report["status"] == "scoreable") == (given["mi_dtype"] in table), (a, b, report)
        converted += 1
    assert converted > 12


# --- the same inputs as the runtime, field by field ------------------------------------------

CASES = {
    "fp16": dict(a="Half", b="Half", dest="Half"),
    "bf16 to fp32": dict(a="BFloat16", b="BFloat16"),
    "mixed fp8": dict(a="Float8", b="BFloat8", dest="BFloat16"),
    "mixed fnuz fp8": dict(a="BFloat8_fnuz", b="Float8_fnuz", dest="Half"),
    "narrow A": dict(a="Float4", b="Float8"),
    "narrow B": dict(a="Float8", b="Float4", dest="BFloat16"),
    "six-bit pair": dict(a="Float6", b="BFloat6"),
    "converted storage": dict(a="Half", b="Half", mac_a="Float8_fnuz", mac_b="Float8_fnuz"),
    "tf32": dict(a="Float", b="Float", F32XdlMathOp="XFloat32"),
    "fp64": dict(a="Double", b="Double", dest="Double"),
    "complex": dict(a="ComplexFloat", b="ComplexFloat", dest="ComplexFloat"),
    "int8": dict(a="Int8", b="Int8", dest="Int32"),
    "MX fp4": dict(a="Float4", b="Float4", MXBlockA=32, MXBlockB=32),
    "MX fp8 with fp6": dict(a="Float8", b="Float6", MXBlockA=32, MXBlockB=16),
    "MX scale tiles": dict(
        a="Float4", b="Float4", MXBlockA=32, MXBlockB=32, MXBlockFreeA=4, MXBlockFreeB=2
    ),
    "a free extent without a block": dict(a="Float8", b="Float8", MXBlockFreeA=4, MXBlockB=32),
}


def scale_elements(kind, side):
    """The operand elements one MX scale of ``side`` covers, as setOrigamiMXBlockSizes counts
    them. It is the block along K times the free extent, where a free extent that is missing
    or 0 counts as 1. An operand without a block has 0."""
    return kind.get(f"MXBlock{side}", 0) * max(kind.get(f"MXBlockFree{side}", 1), 1)


def as_the_runtime_builds_it(kind, policy):
    """origami::problem_t as PredictionLibrary.hpp fills it for this problem type and shape.
    It holds the tensors' types and the MAC type of A through the runtime's conversion, the launch
    policy, and the elements one MX scale covers (``scale_elements``)."""
    convert = runtime_conversion()
    name = {row["id"]: row["name"] for row in TYPES}
    tf32 = name.get(kind.get("F32XdlMathOp")) == "XFloat32"
    return {
        "size": [SHAPE["m"], SHAPE["n"], SHAPE["k"]],
        "batch": SHAPE["batch"],
        "num_cus": policy["num_cus"],
        "contention_unknown": policy["contention_unknown"],
        "a_transpose": "T" if kind["TransposeA"] else "N",
        "b_transpose": "T" if kind["TransposeB"] else "N",
        "a_dtype": convert[name[kind["DataTypeA"]]],
        "b_dtype": convert[name[kind["DataTypeB"]]],
        "c_dtype": convert[name[kind["DestDataType"]]],
        "d_dtype": convert[name[kind["DestDataType"]]],
        "mi_dtype": "XFloat32" if tf32 else convert[name[kind["MacDataTypeA"]]],
        "a_mx_block_size": scale_elements(kind, "A"),
        "b_mx_block_size": scale_elements(kind, "B"),
        "uniform_summation_order": policy["uniform_summation_order"],
    }


@needs_scorer
def test_the_problem_fields_are_the_ones_the_runtime_fills():
    library = code(source(HOST / "PredictionLibrary.hpp"))
    opening = "origami::problem_t origami_problem ="
    # The function that ranks a Prediction library holds the one initializer of the problem.
    ranking, _ = braces(library, library.index("findTopSolutions(MyProblem const& problem"))
    assert ranking.count(opening) == library.count(opening) == 1
    fields, _ = initializer(ranking, opening)
    # The initializer leaves the two MX fields to setOrigamiMXBlockSizes. The call is the
    # first statement that names the problem after it, in the same block, and the ranking
    # reads the problem only after that.
    _, end = braces(ranking, ranking.index(opening))
    rest = ranking[end:]
    named = re.search(r"\borigami_problem\b", rest)
    gap = rest[: named.start()]
    statement = rest[gap.rindex(";") + 1 : rest.index(";", named.start()) + 1]
    assert " ".join(statement.split()) == "setOrigamiMXBlockSizes(origami_problem, problem);"
    assert "{" not in gap and "}" not in gap
    assert re.search(r"origami::rank_configs\(\s*origami_problem\b", rest[named.end() :])
    utils = code(source(HOST / "UtilsOrigami.hpp"))
    signature = (
        "void setOrigamiMXBlockSizes(origami::problem_t& origamiProblem, const Problem& problem)"
    )
    setter, _ = braces(utils, utils.index(signature))
    scaled = re.findall(r"origamiProblem\.(\w+)\s*=", setter)
    assert scaled == ["a_mx_block_size", "b_mx_block_size"]
    fields += scaled
    arch = ARCHS[0]
    scorer = scoring.RuntimeScorer(arch, problem_type("Half", "Half"), device=device(arch))
    given = inputs(scorer, kernel())["problem"]
    assert sorted(fields) == sorted(given) and len(fields) == len(set(fields))
    # Where each field comes from at run time; the replay reads the same thing from the logic.
    for field, expression in {
        "a_dtype": "problem.a().dataType()",
        "b_dtype": "problem.b().dataType()",
        "c_dtype": "problem.c().dataType()",
        "d_dtype": "problem.d().dataType()",
        "mi_dtype": "miDataType",
        "num_cus": "smCountTarget()",
        "contention_unknown": "cuContentionUnknown()",
        "uniform_summation_order": "uniformSummationOrder() != 0",
        "a_transpose": "problem.transA()",
        "b_transpose": "problem.transB()",
    }.items():
        assert re.search(rf"\.{field}\s*=[^;]*?{re.escape(expression)}", ranking, re.S), field
    assert "datatypeToAnalyticalDatatype(problem.computeInputTypeA())" in ranking
    assert "problem.f32XdlMathOp() == rocisa::DataType::XFloat32" in ranking
    # The setter writes the count of ``scale_elements`` for each side, and the replay passes
    # the same numbers.
    for side in "AB":
        block, extent = f"problem.mxBlock{side}()", f"problem.mxBlockFree{side}()"
        product = f"{block} ? {block} * std::max<size_t>({extent}, 1) : 0;"
        written = rf"origamiProblem\.{side.lower()}_mx_block_size\s*=\s*" + r"\s*".join(
            re.escape(word) for word in product.split()
        )
        assert re.search(written, setter), side
    for blocks, elements in (
        (dict(MXBlockA=32, MXBlockB=16), (32, 16)),
        (dict(MXBlockA=32, MXBlockB=16, MXBlockFreeA=4, MXBlockFreeB=1), (128, 16)),
        (dict(MXBlockA=32, MXBlockB=16, MXBlockFreeA=0, MXBlockFreeB=8), (32, 128)),
        (dict(MXBlockA=0, MXBlockB=16, MXBlockFreeA=4), (0, 16)),
    ):
        carried = problem_type("Float4", "Float8", **blocks)
        carried = scoring.RuntimeScorer(arch, carried, device=device(arch))
        carried = inputs(carried, kernel())["problem"]
        assert (carried["a_mx_block_size"], carried["b_mx_block_size"]) == elements, blocks


@needs_scorer
@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("ordered", [False, True])
def test_the_scorer_inputs_match_the_runtimes_field_by_field(case, ordered):
    arch = ARCHS[0]
    spec = dict(CASES[case])
    kind = problem_type(spec.pop("a"), spec.pop("b"), spec.pop("dest", "Float"), **spec)
    if "F32XdlMathOp" in kind:
        kind["F32XdlMathOp"] = IDS[kind["F32XdlMathOp"]]
    policy = {"uniform_summation_order": ordered, "num_cus": 48}
    scorer = scoring.RuntimeScorer(arch, kind, device=device(arch), policy=policy)
    given = inputs(scorer, kernel())["problem"]
    expected = as_the_runtime_builds_it(kind, scorer.policy)
    assert given == expected, {k: (given[k], expected[k]) for k in given if given[k] != expected[k]}


@needs_scorer
def test_the_config_fields_are_the_ones_the_runtime_fills():
    utils = source(HOST / "UtilsOrigami.hpp")
    fields, nested = initializer(utils, "return origami::config_t")
    loader = source(HOST / "Serialization" / "PredictionLibrary.hpp")
    # The library loader sets two more after makeOrigamiConfig.
    assert "origami_config.workspace_size_per_elem_c" in loader
    assert "origami_config.tensile().stream_k_per_tile_extra_iters" in loader
    arch = ARCHS[0]
    scorer = scoring.RuntimeScorer(arch, problem_type("Half", "Half"), device=device(arch))
    stored = kernel(
        clusterDim=[2, 1],
        useSubtileImpl=True,
        LocalSplitU=2,
        DirectToVgprA=True,
        SourceSwap=True,
        workspaceSizePerElemC=4,
        nonTemporalA=4,
        TDMInst=3,
        perTileExtraIters=True,
        tileProcessingStrategy="StreamK",
        workAssignment="StaticGrid",
    )
    given = inputs(scorer, stored)["config"]
    assert sorted(fields) == sorted(given)
    assert sorted(nested["backend"] + ["stream_k_per_tile_extra_iters"]) == sorted(given["backend"])
    # Values, by what makeOrigamiConfig reads for each.
    assert given["mt"] == [64, 128, 256] and given["mi"] == [16, 16, 128]
    assert given["occupancy"] == 3 and given["workgroup_mapping"] == 8 and given["index"] == 3
    assert (given["grvw_a"], given["grvw_b"], given["gwvw_d"]) == (2, 4, 8)
    assert (given["vector_width_a"], given["vector_width_b"]) == (1, 2)
    assert given["subtile"] is True and given["cache_hints_a"] == 4 and given["stream_k"] == 3
    assert given["cluster_dim"] == [2, 1, 1]
    assert given["workspace_size"] is None and given["workspace_size_per_elem_c"] == 4
    backend = given["backend"]
    assert (backend["wave_group_m"], backend["wave_group_n"]) == (2, 4)
    assert backend["wavefront_size"] == 64 and backend["local_split_u"] == 2
    assert backend["direct_to_vgpr_a"] is True and backend["direct_to_vgpr_b"] is False
    assert backend["source_swap"] is True and backend["tdm_inst"] == 3
    assert backend["stream_k_per_tile_extra_iters"] is True
    assert backend["temporal_hint_a"] == -1  # no temporal hint stored
    # A kernel without a matrix instruction ranks with the dot2 lane widths, as at run time.
    assert "origami::dim3_t mi = {1, 1, 64};" in utils
    assert inputs(scorer, kernel(matrixInstruction=[]))["config"]["mi"] == [1, 1, 64]
    assert inputs(scorer, kernel(CUOccupancy=0))["config"]["occupancy"] == 1


# --- the capability report -------------------------------------------------------------------


@needs_scorer
def test_capability_answers_for_every_architecture_and_type(monkeypatch):
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    seen = set()
    for arch in ARCHS:
        table = NATIVE.instructions(arch, device(arch))
        for row in TYPES:
            kind = scoring.problem_type_of(row["name"])
            report = scoring.capability(arch, kind, device=device(arch))
            assert report["status"] in ("scoreable", "unscoreable")
            assert (report["status"] == "scoreable") == (report["reason"] == ""), report
            listed = row["operand_a"] in table
            assert (report["status"] == "scoreable") == listed, (arch, row["name"], report)
            if row["origami"] is None:
                assert f"TensileLite's {row['name']}" in report["reason"]
            elif not listed:
                assert f"lists no matrix instruction for {row['operand_a']}" in report["reason"]
            else:
                assert report["types"]["mi"] == row["operand_a"] and report["instructions"]
                assert report["probe"]["status"] == "ok" and report["probe"]["mi_known"] is True
            seen.add(report["status"])
    assert seen == {"scoreable", "unscoreable"}
    # Without a device record the reason is the profile's, for that architecture.
    bare = next(a for a in ARCHS if not any(d["arch"] == a for d in NATIVE.reference_devices()))
    assert (
        "no device record for " + bare
        in scoring.capability(bare, scoring.problem_type_of("Half"))["reason"]
    )
    assert (
        "no Foo"
        in scoring.capability(ARCHS[0], scoring.problem_type_of("Foo"), device=device(ARCHS[0]))[
            "reason"
        ]
    )


def mx_pair():
    """An architecture Origami lists a 4-bit instruction for, and an MX operand pair on it."""
    arch = next((a for a in ARCHS if "Float4" in NATIVE.instructions(a, device(a))), None)
    if arch is None:
        pytest.skip("no architecture Origami lists a 4-bit instruction for")
    kind = scoring.problem_type_of(
        "Float4", "Float8", block_a=32, block_b=32, scale_a="E8", scale_b="E5M3", block_free_a=4
    )
    return arch, kind


@needs_scorer
def test_capability_of_an_mx_operand_pair():
    arch, kind = mx_pair()
    report = scoring.capability(arch, kind, device=device(arch))
    assert report["status"] == "scoreable", report
    assert report["types"] == {
        "a": "Float4",
        "b": "Float8",
        "c": "Float",
        "d": "Float",
        "mi": "Float4",
    }
    mx = report["mx"]
    assert mx["blocks"] == {"MXBlockA": 32, "MXBlockB": 32}
    # A's scale tile is 4 x 32, so the ranking is given 128 elements per scale.
    assert mx["ranking_inputs"] == {"a_mx_block_size": 128, "b_mx_block_size": 32}
    assert scoring.ranking_blocks(kind) == {"MXBlockA": 128, "MXBlockB": 32}
    # Whether the score reads a block size is measured by the ranking latency of the probed
    # kernel with the block and without it, at every probe size.
    m, n, k, _ = report["probe"]["matrix_instruction"]
    profile = NATIVE.profile(arch, device(arch))
    one = scoring.one_wave((m, n, k), int(profile.hardware["wavefront_size"]))
    scored = {
        key: IDS[value] if scoring.is_type_field(key) and isinstance(value, str) else value
        for key, value in kind.items()
    }
    measured = {}
    for key in scoring.MX_BLOCKS:
        pair = [
            [NATIVE.rank_latency(profile, t, one, shape)["us"] for shape in scoring.MX_PROBE_SHAPES]
            for t in (scored, dict(scored, **{key: 0}))
        ]
        measured[key] = pair[0] != pair[1]
    assert mx["read_by_the_score"] == measured
    unread = {key for key, read in measured.items() if not read}
    for key in unread:  # given to the ranking, and said not to be costed
        assert mx["not_modelled"][key] == scoring.MX_BLOCK_NOT_COSTED
    # What Origami's problem has no input for is named, not dropped. Its problem_t declares
    # the two block sizes, which already hold the free extent, and no field for a scale type
    # or a scale layout.
    fields = source(ORIGAMI / "include" / "origami" / "types.hpp")
    problem = fields[fields.index("struct problem_t") :]
    declared = re.sub(r"//[^\n]*", "", problem[: problem.index("\n};")])
    assert "a_mx_block_size" in declared and "b_mx_block_size" in declared
    assert not re.search(r"scale|swizzle|block_free", declared, re.I)
    assert set(mx["not_modelled"]) == set(scoring.MX_NOT_MODELLED) | unread
    assert set(scoring.MX_NOT_MODELLED) == {"DataTypeMXSA", "DataTypeMXSB", "MXScaleFormat"}
    assert (scoring.MX_BLOCKS, scoring.MX_BLOCK_FREE) == (
        ("MXBlockA", "MXBlockB"),
        ("MXBlockFreeA", "MXBlockFreeB"),
    )
    plain = scoring.capability(
        arch, scoring.problem_type_of("Float4", "Float8"), device=device(arch)
    )
    assert plain["status"] == "scoreable" and plain["mx"]["not_modelled"] == {}
    assert plain["mx"]["read_by_the_score"] == {"MXBlockA": False, "MXBlockB": False}
    # A scale type is not an operand type.
    scale = scoring.capability(arch, scoring.problem_type_of("E8", "Float8"), device=device(arch))
    assert scale["status"] == "unscoreable" and "TensileLite's E8" in scale["reason"]


@needs_scorer
def test_capability_reads_the_tile_form_of_an_mx_block():
    """TensileLite's tile form of a block is normalized by TensileLite's own function, and the
    ranking is given the block times the tile's free extent."""
    pytest.importorskip("tensilelite.Common.DataType", reason="requires TensileLite")
    from tensilelite.SolutionStructs.Problem import normalizeMXBlockTile

    arch, kind = mx_pair()
    assert kind["MXBlockFreeA"] == 4
    alone = {key: value for key, value in kind.items() if key != "MXBlockFreeA"}
    # A tile is [free, K] or [K]. It gives the free extent itself, so an extent that the
    # problem type holds beside the tile does not count.
    for tile, extent in (([8, 32], 8), ([32], 1)):
        for held in (alone, kind):
            state = dict(held, MXBlockA=tile)
            normalizeMXBlockTile(state, "A")
            assert (state["MXBlockA"], state["MXBlockFreeA"]) == (32, extent), tile
            assert scoring.ranking_blocks(state)["MXBlockA"] == 32 * extent, tile
            tiled = scoring.capability(arch, dict(held, MXBlockA=tile), device=device(arch))
            assert tiled["status"] == "scoreable" and tiled["mx"]["blocks"]["MXBlockA"] == 32
            assert tiled["mx"]["ranking_inputs"]["a_mx_block_size"] == 32 * extent, tile
    wrong = scoring.capability(arch, dict(kind, MXBlockA=[1, 2, 3]), device=device(arch))
    assert wrong["status"] == "unscoreable" and "MXBlockA" in wrong["reason"]


def test_every_mx_field_of_the_problem_type_is_classified():
    problem = pytest.importorskip("tensilelite.SolutionStructs.Problem")
    named = {k for k in problem._defaultProblemType if k.startswith(("MX", "DataTypeMX"))}
    assert {"MXBlockA", "MXBlockFreeB", "DataTypeMXSA"} <= named
    classified = (scoring.MX_BLOCKS, scoring.MX_BLOCK_FREE, scoring.MX_NOT_MODELLED)
    assert named <= {key for group in classified for key in group}, named
    assert sum(map(len, classified)) == len({key for group in classified for key in group})


# --- narrow operands reach the scorer from synthesis -----------------------------------------


@needs_generator
@needs_scorer
@pytest.mark.parametrize(
    "label, a, b",
    [("fp4xf8->f32/f32", "Float4", "Float8"), ("f8xfp4->bf16/f32", "Float8", "Float4")],
)
def test_narrow_operands_reach_the_scorer_from_synthesis(label, a, b):
    from kintsugi.advisor.zeroshot import coverage, synth

    arch = next((x for x in ARCHS if "Float4" in NATIVE.instructions(x, device(x))), None)
    if (
        arch is None
        or label not in coverage.candidates()
        or coverage._rule(arch, coverage.candidates()[label])
    ):
        pytest.skip("requires a target with 4-bit matrix instructions")
    synthesis = synth.Synthesis(arch, label, "NN", progress=lambda _m: None)
    seeding = synthesis.choose_mode()
    assert seeding["family"] == "mi", seeding
    given = seeding["scorer_inputs"]
    assert (given["a_dtype"], given["b_dtype"], given["mi_dtype"]) == (a, b, a)
    assert (given["a_mx_block_size"], given["b_mx_block_size"]) == (0, 0)  # a plain library
    assert seeding["matrix_instruction"][:3] in [
        row[:3] for row in NATIVE.instructions(arch, device(arch))[a]["instructions"]
    ]


@needs_generator
@needs_scorer
def test_a_stored_mx_stream_k_kernel_reaches_the_replay_as_the_loader_holds_it():
    """A stored MX Stream-K kernel names its scale layout in words. The replay reads it with
    TensileLite's ``mxScaleFormatId`` and its size mapping with TensileLite's conversion, as
    the host's loader does, so the kernel is admitted with uniform summation order on."""
    from kintsugi.advisor.zeroshot import coverage
    from kintsugi.advisor.zeroshot import oracle as oracle_module
    from kintsugi.advisor.zeroshot import synth
    from tensilelite.Contractions import SizeMapping, mxScaleFormatId

    found = None
    recorded = [str(d["arch"]) for d in NATIVE.reference_devices()]
    for arch in dict.fromkeys(recorded):
        for label, row in coverage.candidates().items():
            shapes = [s for s in coverage.mi_shapes(row["fields"]) if s[2] >= 128]
            if not shapes or coverage._rule(arch, row):
                continue
            ptype = dict(oracle_module.problem_type(label, "TN", False), MXBlockA=32, MXBlockB=32)
            try:
                oracle = oracle_module.Oracle(arch, ptype)
            except (oracle_module.ProblemRefused, oracle_module.ToolError):
                continue  # this target has no such problem type, or no toolchain here
            for shape in shapes:
                genome = dict(wt0=4, wt1=4, wg0=2, wg1=2, du=256, pgr=1, lds1=0, sk=0)
                params = dict(synth.mi_params(genome, shape), **coverage.MX_KERNEL)
                certificate = oracle.derive(params)
                if certificate.legal:
                    found = (arch, oracle, certificate)
                    break
            if found:
                break
        if found:
            break
    if found is None:
        pytest.skip("requires a target TensileLite derives an MX Stream-K kernel for")
    arch, oracle, certificate = found
    stored = {**certificate.state, "CUCount": None, "SolutionIndex": 0}
    kind = oracle_module.logic(arch, oracle, [])[0]["ProblemType"]
    record = scoring.loader_record(stored)
    assert isinstance(stored["MXScaleFormat"], str)  # a name, not the id the host compares
    assert record["mxScaleFormat"] == mxScaleFormatId(stored) != 0
    assert record["tileProcessingStrategy"] == "StreamK"
    sizes = [
        {"m": 4096, "n": 4096, "k": 4096, "batch": 1},
        {"m": 512, "n": 2048, "k": 8192, "batch": 1},
        {"m": 64, "n": 64, "k": 256, "batch": 1},
    ]
    for ordered in (False, True):
        scorer = scoring.RuntimeScorer(arch, kind, policy={"uniform_summation_order": ordered})
        assert scorer.admits([stored], sizes).all() and scorer.undecided == {}
        given = scorer.inputs(stored, sizes[0])
        assert given["problem"]["a_mx_block_size"] == given["problem"]["b_mx_block_size"] == 32
        # The config is the loader's size mapping, field by field.
        mapping, config = SizeMapping.FromOriginalState(stored), given["config"]
        assert config["mt"] == [mapping.macroTile[0], mapping.macroTile[1], mapping.depthU]
        assert config["mi"] == list(mapping.matrixInstruction[:3])
        assert (config["grvw_a"], config["grvw_b"]) == (mapping.grvwA, mapping.grvwB)
        assert config["gwvw_d"] == mapping.gwvwD
        assert config["occupancy"] == max(1, mapping.CUOccupancy)
        assert config["workgroup_mapping"] == mapping.workGroupMapping
        assert config["subtile"] == bool(mapping.useSubtileImpl) and config["stream_k"] == 3
        assert config["backend"]["local_split_u"] == mapping.LocalSplitU
        assert config["backend"]["prefetch_global_read"] == mapping.PrefetchGlobalRead
    # Read as a number from the stored field, the layout would be 0 and the kernel refused.
    unread = NATIVE.selection_refusals(scorer.target, kind, [dict(record, mxScaleFormat=0)], sizes)
    assert list(unread[0]) == ["MXScaleFormat"] * len(sizes)
