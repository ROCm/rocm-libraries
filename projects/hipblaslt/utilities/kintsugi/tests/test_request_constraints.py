# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Check a zero-shot request at parse, job submission and the frozen job record."""

import importlib
import json
import re
from dataclasses import fields
from pathlib import Path

import pytest
from kintsugi.advisor import problem_words, spec
from kintsugi.advisor.zeroshot import always_on, coverage, driver, oracle, shapes
from kintsugi.mcp import constraints, tools
from kintsugi.mcp.server import Server

from . import zeroshot_fakes as fakes
from .advisor_cases import HIPBLASLT, make_root, needs_generator

LIBRARY = HIPBLASLT / "library/src/amd_detail"
HEADER = (HIPBLASLT / "library/include/hipblaslt/hipblaslt.h").read_text()
BENCH = (HIPBLASLT / "clients/bench/src/client.cpp").read_text()
ARCH = "gfx1201"
FP16 = "f16->f16/f32"
BF16 = "bf16->bf16/f32"
MIXED = "f8->bf16/f32"
HALF = "f16->f16/f16"
FNUZ = "f8n->bf16/f32"
# What coverage.fields gives for these labels (compared with it below).
FIELDS = {
    FP16: dict(DataType="H", DestDataType="H", ComputeDataType="S", HighPrecisionAccumulate=True),
    BF16: dict(DataType="B", DestDataType="B", ComputeDataType="S", HighPrecisionAccumulate=True),
    MIXED: dict(DataType="F8", DestDataType="B", ComputeDataType="S", HighPrecisionAccumulate=True),
    HALF: dict(DataType="H", DestDataType="H", ComputeDataType="H", HighPrecisionAccumulate=False),
}
FNUZ_FIELDS = dict(FIELDS[MIXED], DataType="F8N")
TYPES = (("d_type", "d"), ("compute_type", "compute"))


@needs_generator
def test_the_fixture_labels_have_the_fields_of_the_typed_gemm_table():
    for label, expected in {**FIELDS, FNUZ: FNUZ_FIELDS}.items():
        assert coverage.fields(label) == expected


def test_batch_limit_and_default_match_the_matrix_layout_and_bench():
    handle = (LIBRARY / "rocblaslt/src/include/handle.h").read_text()
    bits, default = re.search(r"\bint(\d+)_t\s+batch_count\s*=\s*(\d+);", handle).groups()
    assert bits == re.search(r"value<int(\d+)_t>\(&arg\.batch_count\)", BENCH)[1]
    assert int(default) == spec.DEFAULT_BATCH
    assert re.search(r"HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 0,.*Default value is 1\.", HEADER)
    maximum = (1 << (int(bits) - 1)) - 1
    for batch in (1, 65537, maximum):
        size = dict(m=1, n=1, k=1, batch=batch)
        tools.check(tools.ZERO_SHOT_PROPERTIES["batch"], batch)
        tools.check(tools.REQUEST_PROPERTIES["problems"], [size])
        assert spec.problems_from([size, f"1x1x1x{batch}"]) == [size, size]
        assert spec.parse_text(f"fp16 batch_count={batch}").batch == batch
    for batch in (-1, 0, maximum + 1):
        with pytest.raises(ValueError, match=f"batch.*{maximum}"):
            spec.parse_text(f"fp16 batch {batch}")
        with pytest.raises(ValueError, match="batch"):
            tools.check(tools.REQUEST_PROPERTIES["problems"], [dict(size, batch=batch)])
        with pytest.raises(tools.InvalidArguments, match="batch"):
            tools.check(tools.TOOL_SCHEMAS["kintsugi_build_library"], {"batch": batch})


def sampler(monkeypatch, box):
    """Answer the request's query for a label. A worker asking by types keeps its own domain."""
    current = getattr(shapes, "domain", None)

    def domain(arch, label, **options):
        if not isinstance(label, str):
            return current(arch, label, **options)
        assert arch == ARCH
        return {"box": box(label)}

    monkeypatch.setattr(shapes, "domain", domain, raising=False)


@pytest.fixture
def server(tmp_path, monkeypatch):
    table = dict(FIELDS)
    fakes.install(monkeypatch, labels=table)
    monkeypatch.setattr(coverage, "fields", lambda label: dict(table[label]))
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    # Simulate a sampler without a batch axis and a driver serving only plain labels.
    sampler(monkeypatch, lambda label: {"m": [1, 64]})
    monkeypatch.setattr(coverage, "FORMS_BUILT", False, raising=False)
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    with fakes.session(tmp_path):
        server = fakes.server(tmp_path)
        server.table = table
        yield server


def serve(server, label, label_fields):
    """Add a served label with these ProblemType fields."""
    server.table[label] = label_fields
    coverage.matrix(ARCH).append(fakes.row(label))


def submit(server, **arguments):
    args = {"description": "library", "arch": ARCH, **arguments}
    parsed = server.handlers.call("kintsugi_parse_request", dict(args, mode="library"))
    job = server.handlers.call("kintsugi_build_library", dict(args, wait_seconds=30))
    return parsed, job


def named(field, questions):
    """Whether a question names a field as it is spelled, whole, so bias is not bias_source."""
    word = re.compile(rf"(?<![\w-]){re.escape(field)}(?![\w-])")
    return any(word.search(question) for question in questions)


def no_job(server, field, parsed, job):
    """One parse and one build of a request must ask the same questions and start nothing."""
    assert not parsed["ready"] and not server.jobs.jobs, job
    assert parsed["next_tool"] is None
    assert parsed["questions"] == job["needs_input"]
    assert named(field, job["needs_input"]), (field, job)
    return job["needs_input"]


def refused(server, field, **arguments):
    return no_job(server, field, *submit(server, **arguments))


def built(server, labels, **arguments):
    parsed, job = submit(server, **arguments)
    assert parsed["ready"] and job["state"] == "succeeded", (parsed, job)
    result = job["result"]
    directory = Path(result["out_dir"])
    scope = fakes.load(directory / "scope.json")
    saved = fakes.load(directory / "zero-shot-job.json")
    assert set(parsed["data_types"]["served"]) == set(labels)
    assert {lib["type"] for lib in result["libraries"]} == set(labels)
    assert scope["types"] == sorted(labels)
    assert scope == result["scope"] == saved["scope"]
    assert fakes.load(directory / "freeze.json")["scope"] == scope
    effective = result["effective_request"]
    assert parsed["effective_request"] == effective == saved["effective_request"]
    assert effective["types"] == scope["types"]
    assert effective["constraints"] == scope["constraints"]
    agrees(result)
    return result


def agrees(result):
    """No scheduled library contradicts a recorded field that the oracle sets for it."""
    assert result["libraries"]
    for library in result["libraries"]:
        problem = oracle.problem_type(library["type"], library["layout"], epilogue=False)
        for name, value in result["scope"]["constraints"].items():
            if constraints.PROBLEM_FIELDS.get(name, name) in problem:
                assert constraints._holds(name, value, problem, None), (library, name, value)
        if FIELDS.get(library["type"]):
            wanted = spec.GemmSpec(**{v: result["scope"]["constraints"].get(k) for k, v in TYPES})
            assert constraints._typed(problem, wanted, wanted), library


@pytest.mark.parametrize(
    "field,arguments",
    [
        ("scale_ab", {"all_types": True, "scale_ab": True}),
        ("scale_ab", {"description": "all types with A/B scaling"}),
        ("batch", {"a_type": "fp16", "batch": 32}),
        ("batch", {"description": "fp16 batch 32"}),
        ("grouped_gemm", {"a_type": "fp16", "grouped_gemm": True}),
        ("grouped_gemm", {"description": "fp16 grouped GEMM"}),
        ("amax_d", {"a_type": "fp16", "amax_d": True}),
        ("amax_d", {"description": "fp16 with AmaxD"}),
        ("scale_cd", {"a_type": "fp16", "scale_cd": True}),
        ("scale_cd", {"description": "fp16 with scale_cd"}),
    ],
)
def test_cannot_substitute_a_plain_library(server, field, arguments):
    refused(server, field, **arguments)


@pytest.mark.parametrize(
    "arguments",
    [
        {"all_types": True, "d_type": "bf16", "compute_type": "fp32"},
        {"description": "all types with bf16 output and fp32 compute"},
    ],
)
def test_all_types_with_output_and_compute_is_a_subset(server, arguments):
    result = built(server, [BF16, MIXED], **arguments)
    assert result["scope"]["all_types"] is False
    assert result["coverage"]["scope"] == "subset"
    stated = result["scope"]["constraints"]
    assert stated["d_type"] == "B" and stated["compute_type"] == "S"
    assert stated["all_types"] is True
    gate = server.handlers.call(
        "kintsugi_problem_type_support", {"job_id": next(iter(server.jobs.jobs))}
    )
    assert gate["scope"] == "subset"


# --- the catalogs a request is read against --------------------------------------------------


def test_every_parsed_field_has_an_input_or_is_parser_metadata():
    # The containers are traversed separately. A new scalar cannot hide in either dataclass.
    names = {f.name for f in fields(spec.Request)}
    metadata = {"assumptions", "questions", "stated"}
    nested = {"spec", "problem_fields"}
    schema = tools.TOOL_SCHEMAS["kintsugi_parse_request"]["properties"]
    assert names - metadata - nested - {"text"} == spec.REQUEST_FIELDS
    assert spec.REQUEST_FIELDS - {"no_gpu"} <= schema.keys()
    assert "description" in schema
    assert {f.name for f in fields(spec.GemmSpec)} == set(spec.SPEC_FIELDS.values())
    assert spec.SPEC_FIELDS.keys() <= tools.REQUEST_PROPERTIES.keys()
    # A field one word can state has a reader. Only the size list has none.
    readable = {*spec.SPEC_FIELDS, *spec.REQUEST_FIELDS} - {"problems"}
    assert readable <= spec._READERS.keys() <= schema.keys() | {"no_gpu"}


def _example(name, rule):
    examples = {
        "description": "fp16 library",
        "arch": ARCH,
        "target_efficiency": 0.8,
        "time_budget_s": 600,
        "problems": ["2x3x4"],
        "hardware": {"clock_ghz": 1},
        "required_settings": {"kernel_parameters": {"StreamK": 3}, "epilogue": []},
        "batch": 32,
        "compute_type": "fp32",
        "variants": ["amax"],
    }
    if name in examples:
        return examples[name]
    if "enum" in rule:
        return rule["enum"][0]
    if rule["type"] == "integer":
        return 1
    if rule["type"] == "boolean":
        return True
    return "E8" if "mx_" in name else "fp16"


@pytest.mark.parametrize("name", [*tools.REQUEST_PROPERTIES, *tools.LIBRARY_PROPERTIES])
def test_every_request_property_is_effective_or_gets_a_question(server, name):
    rule = tools.TOOL_SCHEMAS["kintsugi_build_library"]["properties"][name]
    value = _example(name, rule)
    arguments = {"a_type": "fp16"} if name != "all_types" else {}
    arguments[name] = value
    parsed, job = submit(server, **arguments)
    if "needs_input" in job:
        assert not parsed["ready"] and not server.jobs.jobs
        assert parsed["questions"] == job["needs_input"]
        assert any(name in question for question in job["needs_input"]), job
        assert named(name, job["needs_input"]), job
        return
    assert parsed["ready"] and job["state"] == "succeeded", job
    result = job["result"]
    expected = spec.type_char(value) if name in spec.TYPE_FIELDS else value
    assert parsed["effective_request"] == result["effective_request"]
    assert result["effective_request"]["constraints"][name] == expected
    assert result["scope"]["constraints"][name] == expected
    assert result["scope"]["types"] == sorted({row["type"] for row in result["libraries"]})
    for row in result["libraries"]:
        assert FIELDS[row["type"]]["DataType"] == "H" or name == "all_types"
        if name in ("d_type", "compute_type"):
            key = {"d_type": "DestDataType", "compute_type": "ComputeDataType"}[name]
            assert FIELDS[row["type"]][key] == expected
        if name in ("a_type", "b_type"):
            storage = FIELDS[row["type"]]
            key = {"a_type": "DataTypeA", "b_type": "DataTypeB"}[name]
            assert storage.get(key, storage["DataType"]) == expected
    if name == "required_settings":  # what the driver records of them, under the same names
        assert result["options"]["required_settings"] == expected
        assert "always_on" not in result["options"] and "always_on" not in result
    agrees(result)


@needs_generator
def test_every_problem_type_key_is_recognized_and_checked(server):
    problem = importlib.import_module("tensilelite.SolutionStructs.Problem")
    assert problem_words.WORDS.keys() == problem._defaultProblemType.keys()
    flags = {v: k for k, v in {**problem_words.SPEC_FLAGS, **problem_words.PROBLEM_FLAGS}.items()}
    # A bare type key carries no value, so it is recognized, and refused, under its own name.
    names = {**problem_words.KEY_FLAGS, **flags}
    started = set()
    for key in problem._defaultProblemType:
        name = names.get(key, key)
        words = f"fp16 with {key}"
        request = spec.parse_text(words)
        assert name in request.stated, key
        parsed, job = submit(server, description=words)
        if "needs_input" in job:
            no_job(server, name, parsed, job)
            continue
        # Honoured only as a value every scheduled library has.
        assert parsed["ready"] and job["state"] == "succeeded", (key, parsed, job)
        assert job["result"]["scope"]["constraints"][name] is True, key
        assert parsed["effective_request"] == job["result"]["effective_request"]
        agrees(job["result"])
        # A key the oracle leaves to TensileLite's default is that default in every library.
        defaults = constraints._defaults()
        assert defaults is problem._defaultProblemType
        for library in job["result"]["libraries"]:
            fields_ = oracle.problem_type(library["type"], library["layout"], epilogue=False)
            assert constraints._holds(name, True, fields_, defaults), (key, library)
            assert fields_.get(key, problem._defaultProblemType[key]) is True, (key, library)
        started.add(key)
        assert len(server.jobs.jobs) == 1, key
        server.jobs.jobs.clear()
    switches = {k for k, v in oracle.problem_type(FP16, "NN", False).items() if v is True}
    restated = {k for k, v in problem._defaultProblemType.items() if v is True}
    # TransposeB is true in half of the layouts of a type, so the driver cannot build it alone.
    assert started == (switches | restated) - {"TransposeB"}


@needs_generator
def test_a_word_for_one_value_names_a_value_tensilelite_knows():
    problem = importlib.import_module("tensilelite.SolutionStructs.Problem")
    source = Path(problem.__file__).read_text()
    for key, values in problem_words.VALUES.items():
        default = problem._defaultProblemType[key]
        for literal in values:
            if isinstance(default, bool):
                assert literal in ("True", "False")
            elif isinstance(default, int):
                assert literal.isdecimal() and int(literal) != default
            else:
                assert literal != default and literal in source


def _library_types():
    text = (LIBRARY / "include/hipblaslt_type_strings.hpp").read_text()
    body = text[
        text.index("string_to_hip_datatype(") : text.index("string_to_hipblas_computetype(")
    ]
    return sorted(set(re.findall(r'value == "(\w+)"', body)))


def _type_words():
    words = [word for word, _ in spec._TYPE_WORDS]
    fp8 = [word for word, char in spec._TYPE_WORDS if char in ("F8", "B8")]
    return [*words, *(w + "_r" for w in words), *(w + s for w in fp8 for s in ("_fnuz", "_fnuz_r"))]


@pytest.mark.parametrize("word", sorted({*_type_words(), *_library_types()}))
def test_a_type_word_means_the_same_in_prose_and_as_a_field(word):
    def read(**arguments):
        request = spec.from_arguments({"mode": "library", **arguments}, zero_shot=True)
        return request.spec.a, request.spec.d, request.problem_fields.get("mx")

    field = read(a_type=word, d_type=word)
    assert field == read(a_type=f" {word.upper()} ", d_type=word)
    assert field == read(description=f"library a_type={word}, d_type={word}")
    assert field[0] == spec.type_char(word)
    if word in _type_words():  # a short library name such as "h" is no word of a sentence
        role = read(description=f"library with {word} inputs and {word} output")
        assert role == field, role


def test_the_library_type_names_are_read():
    names = _library_types()
    assert {"f8_fnuz_r", "bf8_fnuz_r", "f32_c", "f6_r", "i4_r", "h"} <= set(names)
    expected = {"f8_fnuz_r": "F8N", "bf8_fnuz_r": "B8N", "f32_c": "C", "f64_c": "Z", "h": "H"}
    expected.update(f16_c="CH", bf16_c="CBF")
    assert set(expected) <= set(names)
    for name in names:
        assert spec.type_char(name) == expected.get(name, spec.type_char(name))


def _bench_options():
    return [name.split(",")[0] for name in re.findall(r'^\s*\("([\w,-]+)"', BENCH, re.M)]


def test_every_bench_option_names_a_field_or_has_a_reason():
    options = _bench_options()
    assert len(options) > 100 and len(set(options)) == len(options)
    named, unused = problem_words.BENCH_FIELDS, problem_words.BENCH_UNUSED
    assert not named.keys() & unused.keys()
    assert named.keys() | unused.keys() == set(options)
    assert set(named.values()) <= {*spec._READERS, *problem_words.WORDS, "problems"}
    assert all(reason and reason[0].islower() for reason in unused.values())


def _api_names():
    """The enumerators of hipblaslt.h and its matmul macros."""
    bodies = re.findall(r"typedef enum\s*\{(.*?)\}\s*\w+;", HEADER, re.S)
    names = [n for body in bodies for n in re.findall(r"^\s*(HIPBLASLT_\w+)\b", body, re.M)]
    return names + re.findall(r"^#define (HIPBLASLT_MATMUL_\w+)", HEADER, re.M)


def test_every_api_enumerator_names_fields_or_has_a_reason():
    names = _api_names()
    assert len(names) > 130 and "HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER" in names
    blocks = "HIPBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F"  # the one mixed-case name
    assert blocks in names and re.search(rf"{blocks} = \d+, */\*\*<Not supported yet\.", HEADER)
    assert "hipblaslt.h marks it as not supported yet" in problem_words.api(blocks)
    matched = set()
    known = {*spec._READERS, *problem_words.WORDS, "scale_ab_mode"}
    for name in names:
        short = name.upper().removeprefix("HIPBLASLT_")  # as problem_words.api reads it
        rules = [i for i, (rule, _) in enumerate(problem_words.API) if re.fullmatch(rule, short)]
        assert rules, name
        matched.add(rules[0])
        meaning = problem_words.api(name)
        assert meaning is not None, name
        assert isinstance(meaning, str) or meaning.keys() <= known, name
        assert (problem_words.unused(name) is None) == isinstance(meaning, dict)
    # No pattern outlives the enumerators it was written for.
    assert matched == set(range(len(problem_words.API)))
    assert problem_words.api("HIPBLASLT_EPILOGUE_TANH_EXT") is None


def test_an_epilogue_states_what_the_library_enables_for_it():
    utility = (LIBRARY / "rocblaslt/src/include/utility.hpp").read_text()
    host = (LIBRARY / "rocblaslt/src/tensile_host.cpp").read_text()

    def cases(source, function, end):
        body = source[source.index(function) :]
        return set(re.findall(r"case ROCBLASLT_EPILOGUE_(\w+):", body[: body.index(end)]))

    enabled = {
        "gradient": cases(utility, "inline bool is_grad_enabled", "return true;"),
        "aux": cases(utility, "inline bool is_e_enabled", "return true;"),
        "bias": cases(utility, "inline bool is_bias_enabled", "return true;"),
        "activation": cases(utility, "inline bool is_act_enabled", "return true;"),
    }
    assert cases(host, "getBiasSrc(rocblaslt_epilogue", "default:") == {"BGRADA", "BGRADB"}
    names = [name.split("_EPILOGUE_")[1] for name in _api_names() if "T_EPILOGUE_" in name]
    assert len(names) == 25
    for name in names:
        meaning = problem_words.api("HIPBLASLT_EPILOGUE_" + name)
        if isinstance(meaning, str):
            assert name == "SIGMOID" and name not in enabled["activation"]
            continue
        for flag, epilogues in enabled.items():
            assert meaning.get(flag, False) == (name in epilogues), (name, flag)
        assert meaning.get("bias_source") == {"BGRADA": "a", "BGRADB": "b"}.get(name)


# --- selectors in a description -----------------------------------------------------------


# The value a selector of the sweep below is read as, where it is not true.
READ_AS = {
    "MX block 32": 32,
    "B32E4M3": "F8",
    "MX scale type E5M3": "E5M3",
    "UE8M0": "E8",
    "MXScaleFormat=3": "3",
    "GemmA2A": "GemmA2A",
    "sparse B": "2",
    "pointer array": False,
    "sigmoid": "sigmoid",
    "relu and gelu": None,
}


@pytest.mark.parametrize(
    "words, field",
    [
        ("A/B scaling", "scale_ab"),
        ("scale A and B", "scale_ab"),
        ("scaleA", "scale_ab"),
        ("scaleB", "scale_ab"),
        ("amaxScaleA", "amaxScaleA"),
        ("amaxScaleB", "amaxScaleB"),
        ("device_scalar_alpha", "device_scalar_alpha"),
        ("scale_type", "scale_type"),
        ("C/D scaling", "scale_cd"),
        ("scaleC", "scale_cd"),
        ("scaleD", "scale_cd"),
        ("alpha vector", "scale_alpha_vector"),
        ("per-row alpha", "scale_alpha_vector"),
        ("scaleAlpha_vector", "scale_alpha_vector"),
        ("swizzled inputs", "swizzle_a"),
        ("swizzled inputs", "swizzle_b"),
        ("swizzled A", "swizzle_a"),
        ("swizzleB", "swizzle_b"),
        ("MX block 32", "mx_block_a"),
        ("MX8", "mx"),
        ("B32E4M3", "mx_scale_type_a"),
        ("MX scale type E5M3", "mx_scale_type_b"),
        ("UE8M0", "mx_scale_type_a"),
        ("MXScaleFormat=3", "MXScaleFormat"),
        ("bias", "bias"),
        ("activation", "activation"),
        ("auxiliary output", "aux"),
        ("gradient", "gradient"),
        ("grouped_gemm", "grouped_gemm"),
        ("hipblasLtGroupedMatrixLayoutCreate", "grouped_gemm"),
        ("amax_d", "amax_d"),
        ("gate residual", "UseGateResidual"),
        ("GemmA2A", "FusedA2A"),
        ("structured sparsity", "Sparse"),
        ("sparse B", "Sparse"),
        ("w4a16", "ScaleBlockSizesA"),
        ("compute_input_typeA", "MacDataTypeA"),
        ("stochastic rounding", "StochasticRounding"),
        ("pointer array", "StridedBatched"),
        ("sigmoid", "ActivationType"),
        ("relu and gelu", "activation_type"),
    ],
)
def test_public_problem_names_do_not_build_plain_fp16(server, words, field):
    parsed, job = submit(server, description=f"fp16 with {words}")
    questions = no_job(server, field, parsed, job)
    # The selector is read as the value the words give, true unless they name another one.
    expected = READ_AS.get(words, True)
    asked = job["effective_request"]["constraints"]
    if expected is None:  # with two activations no value is taken, and the question says so
        assert asked.get(field) is None and "several activations" in questions[0]
    else:
        assert asked[field] == expected and type(asked[field]) is type(expected), (words, asked)
    if field in problem_words.BENCH_UNUSED:
        assert problem_words.BENCH_UNUSED[field] in questions[0]


RESTATED = {"StridedBatched": True, "Int4EncodingA": "Signed"}  # as TensileLite defaults them


@pytest.mark.parametrize("defaults", [None, RESTATED, "tensilelite"])
def test_an_api_name_is_refused_with_its_reason_or_read_as_its_fields(
    server, monkeypatch, defaults
):
    if defaults != "tensilelite":
        monkeypatch.setattr(constraints, "_defaults", lambda: defaults)
    elif constraints._defaults() is not None:
        assert RESTATED.items() <= constraints._defaults().items()
    plain = set()
    for name in _api_names():
        meaning = problem_words.api(name)
        parsed, job = submit(server, description=f"fp16 with {name}")
        if isinstance(meaning, str):
            # The question names the enumerator in capitals, as the request records it.
            questions = no_job(server, name.upper(), parsed, job)
            assert meaning in questions[0]
            if "BLK128x128" in name:
                assert "128x128" in questions[0] and "not supported yet" in questions[0]
            continue
        # The fields it states, under the names a request records them by.
        stated = {
            problem_words.KEY_FLAGS.get(key, key) if isinstance(value, bool) else key: value
            for key, value in meaning.items()
        }
        if "needs_input" in job:
            assert stated, name
            for field, value in stated.items():
                questions = no_job(server, field, parsed, job)
                assert named(f"{field}={value}", questions), (name, questions)
            asked = job["effective_request"]["constraints"]
            assert {field: asked[field] for field in stated} == stated, (name, asked)
            continue
        # Built only without a field, or with fields every plain library already has.
        assert parsed["ready"] and job["state"] == "succeeded", (name, parsed, job)
        result = job["result"]
        assert parsed["effective_request"] == result["effective_request"]
        assert {lib["type"] for lib in result["libraries"]} == {FP16, HALF}, name
        recorded = result["scope"]["constraints"]
        assert recorded == result["effective_request"]["constraints"]
        assert {k: recorded[k] for k in stated} == stated, (name, recorded)
        assert set(recorded) == {"description", "arch", "mode", "a_type", *stated}, name
        agrees(result)
        plain.add(name.removeprefix("HIPBLASLT_"))
        server.jobs.jobs.clear()
    # A restated default needs TensileLite's defaults as evidence.
    restated = {"BATCH_MODE_STRIDED", "INT4_ENCODING_SIGNED_EXT"}
    assert plain == {"ORDER_COL", "EPILOGUE_DEFAULT"} | (
        restated if constraints._defaults() else set()
    )
    amax = "HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER"
    assert "amax_d" in refused(server, "amax_d", description=f"fp16 with {amax}")[0]
    result = built(server, [FP16, HALF], description="fp16 with HIPBLASLT_ORDER_COL")
    assert set(result["scope"]["constraints"]) == {"description", "arch", "mode", "a_type"}
    server.jobs.jobs.clear()
    name = "HIPBLASLT_FUTURE_NAME"
    question = refused(server, name, description=f"fp16 with {name}")[0]
    assert "cannot select by this field" in question


def test_a_bench_option_is_refused_with_its_reason_or_read_as_its_field(server):
    for name, reason in problem_words.BENCH_UNUSED.items():
        for words in (f"--{name}", f"{name}=2"):
            questions = refused(server, name, description=f"fp16 {words}")
            assert reason in questions[0], (words, questions)
    # A bare option a sentence would not hold by accident is a selector too.
    bare = {n for n in problem_words.BENCH_UNUSED if "_" in n or n[1:] != n[1:].lower()}
    assert {"amaxScaleA", "amaxScaleB", "device_scalar_alpha", "scale_type"} <= bare
    assert {"c_type", "activation_arg1", "activation_arg2"} <= bare
    for name in sorted(bare):
        questions = refused(server, name, description=f"fp16 with {name}")
        assert problem_words.BENCH_UNUSED[name] in questions[0], (name, questions)
    for name, field in problem_words.BENCH_FIELDS.items():
        arguments = {"description": f"fp16 --{name}=fp16", "arch": ARCH, "mode": "library"}
        parsed = server.handlers.call("kintsugi_parse_request", arguments)
        text = " ".join(parsed["questions"])
        # Applied to its field, or a question that names the option or the field.
        applied = field in parsed["stated"] or field in parsed["problem_fields"]
        assert applied or name in text or field in text, (name, parsed)
        assert applied or named(name, [text]) or named(field, [text]), (name, parsed)
    for name in spec.TYPE_FIELDS:  # with no other type in the sentence
        arguments = {"description": f"library --{name}=bf16", "arch": ARCH, "mode": "library"}
        parsed = server.handlers.call("kintsugi_parse_request", arguments)
        assert parsed["effective_request"]["constraints"][name] == "B", (name, parsed)


@pytest.mark.parametrize(
    "words",
    ["StreamK=3", "alpha=2", "c_equal_d=false", "sizem=64", "seed=7", "--verify", "lda=128"],
)
def test_a_selector_the_description_assigns_is_never_dropped(server, words):
    parsed, job = submit(server, description=f"fp16 with {words}")
    name = re.match(r"-*(\w+)", words)[1]
    if "needs_input" in job:
        assert parsed["questions"] == job["needs_input"] and not server.jobs.jobs
        assert any(name in question for question in job["needs_input"]), job
        assert named(name, job["needs_input"]), job
        return
    assert name in always_on.IN_PROCESS
    result = job["result"]
    assert result["options"]["required_settings"]["kernel_parameters"] == {name: 3}
    assert result["effective_request"]["required_settings"]["kernel_parameters"] == {name: 3}
    assert result["scope"]["constraints"][name] == "3"


def test_a_pin_in_the_description_must_agree_with_the_always_on_field(server):
    pins = {"kernel_parameters": {"StreamK": 4}}
    refused(server, "StreamK", description="fp16 StreamK=3", required_settings=pins)
    refused(server, "StreamK", description="fp16 StreamK=7")
    same = {"kernel_parameters": {"StreamK": 3}}
    parsed, job = submit(server, description="fp16 StreamK=3", required_settings=same)
    assert job["result"]["options"]["required_settings"]["kernel_parameters"] == {"StreamK": 3}


# --- a stated value is kept, compared and never reversed -----------------------------------------


def test_a_complex_output_type_is_not_read_as_its_real_prefix(server):
    label = "f32c->f32c/f32c"
    serve(server, label, dict(DataType="C", DestDataType="C", ComputeDataType="C"))
    prose = {"description": "library all_types=true, d_type=f32_c"}
    for arguments in (prose, {"d_type": "f32_c", "all_types": True}):
        result = built(server, [label], **arguments)
        assert result["scope"]["constraints"]["d_type"] == "C"
        server.jobs.jobs.clear()


def test_an_implicit_fp8_takes_the_encoding_the_target_computes(server, monkeypatch):
    serve(server, FNUZ, FNUZ_FIELDS)
    built(server, [MIXED], a_type="fp8")
    for arguments in ({"description": "library a_type=f8_fnuz_r"}, {"a_type": "f8_fnuz_r"}):
        result = built(server, [FNUZ], **arguments)
        assert result["scope"]["constraints"]["a_type"] == "F8N"
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"FNUZ"}))
    result = built(server, [FNUZ], a_type="fp8")
    assert result["scope"]["constraints"]["a_type"] == "F8"


def test_a_padded_mx_type_word_still_asks_for_mx(server):
    for word in ("mxfp8", " mxfp8", "MXFP8 "):
        refused(server, "mx", a_type=word)
    refused(server, "mx", description="library with mxfp8 inputs")


def _oracle_switches():
    """The true-or-false fields the oracle sets for every library, beside its label's own."""
    original, coverage.fields = coverage.fields, lambda label: {}
    try:
        found = oracle.problem_type("any", "NT", False)
    finally:
        coverage.fields = original
    return {key: value for key, value in found.items() if isinstance(value, bool)}


@pytest.mark.parametrize("key", sorted(_oracle_switches()))
@pytest.mark.parametrize("value", [True, False])
def test_a_field_the_oracle_sets_is_met_by_every_library_or_refused(server, key, value):
    arguments = {"description": f"fp16 {key}={str(value).lower()}"}
    name = problem_words.KEY_FLAGS.get(key, key)
    parsed, job = submit(server, **arguments)
    if key.startswith("Transpose"):
        # Each type serves the four layouts, and the driver cannot build half of them.
        assert "every supported transA/transB" in refused(server, name, **arguments)[0]
    elif "needs_input" in job:
        assert _oracle_switches()[key] is not value
        refused(server, name, **arguments)
    else:
        assert _oracle_switches()[key] is value and job["state"] == "succeeded"
        assert job["result"]["scope"]["constraints"][name] is value
        agrees(job["result"])


def test_a_layout_is_built_for_a_type_that_serves_only_that_layout(server):
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[FP16]["layouts"] = {"NT": {"status": "served"}, "TT": {"status": "served"}}
    for arguments in ({"description": "fp16 TransposeB=true"}, {"a_type": "fp16", "trans_b": True}):
        refused(server, "trans_b", **arguments)  # f16->f16/f16 still serves the four layouts
    rows[HALF]["layouts"] = {"NT": {"status": "served"}}
    result = built(server, [FP16, HALF], description="fp16 library, TransposeB=true")
    assert {lib["layout"] for lib in result["libraries"]} == {"NT", "TT"}
    assert result["scope"]["constraints"]["trans_b"] is True
    server.jobs.jobs.clear()
    # f16->f16/f32 holds it in NT only, and the driver would build TT with it.
    words = "fp16 library, transA=false transB=true"
    assert "would include TT" in refused(server, "trans_a", description=words)[0]
    refused(server, "trans_a", description="fp16 library TransposeA=true, NT layout")


@pytest.mark.parametrize(
    "field, args",
    [
        ("transpose", {"transpose": "NT"}),
        ("trans_b", {"trans_b": False}),
        ("trans_a", {"transpose": "NN", "trans_a": True}),
        ("bias", {"bias": False}),
        ("activation", {"description": "fp16 without activation"}),
        ("scale_ab", {"description": "fp16 with A/B scaling", "scale_ab": False}),
        ("mx", {"a_type": "mxfp8", "mx": False}),
        ("mx", {"all_types": True, "mx_scale_type_b": "E8"}),
        ("a_type", {"description": "bf16", "a_type": "fp16"}),
        ("a_type", {"description": "bf16 library a_type=fp16"}),
        ("batch", {"description": "fp16 batch 32", "batch": 1}),
        ("batch", {"description": "fp16 batch 1, batch 32"}),
        ("batch", {"description": "fp16, 32 batches"}),
        ("batch", {"description": "fp16 batch=1e3"}),
        ("batch", {"description": "fp16 batch 1e3"}),
        ("batch", {"description": "fp16 batch_count=1, batch=2"}),
        ("dimensions", {"description": "fp16 with K=4096"}),
        ("mode", {"description": "fp16, mode=gpu"}),
        ("mode", {"description": "fp16 library mode=gpu"}),
        ("mode", {"description": "fp16, analytical"}),
        ("arch", {"description": "fp16 for MI300X and " + ARCH}),
        ("arch", {"description": "fp16 on gfx942"}),
        ("all_types", {"description": "fp16 all_types=true, all_types=false"}),
        ("duration", {"description": "fp16, 10 minutes"}),
        ("duration", {"description": "bf16 for half an hour"}),
        ("time_budget_s", {"description": "fp16 within 10 minutes"}),
        ("kernel_count", {"description": "fp16 with 16 kernels"}),
        ("kernel_count", {"description": "fp16 as an 8-kernel library"}),
        ("kernel_count", {"description": "fp16 with a kernel limit of 12"}),
        ("max_kernels", {"description": "fp16 with at most 8 kernels"}),
        ("max_kernels", {"description": "fp16 max_kernels=10"}),
        ("grouped_gemm", {"description": "fp16 grouped GEMM, without grouped GEMM"}),
        ("grouped_gemm", {"description": "fp16 grouped_gemm=true, grouped_gemm=false"}),
        ("d_type", {"description": "fp8 d_type=bf16 d_type=fp8"}),
        ("d_type", {"description": "fp16 d_type=unknown"}),
        ("hardware", {"description": "fp16 hardware=fast"}),
        ("scale_ab", {"scale_ab": True, "required_settings": {"epilogue": ["UseScaleAB"]}}),
        ("UseScaleAlphaVec", {"description": "fp16 with UseScaleAlphaVec=5"}),
        ("Batched", {"description": "fp16 Batched=false"}),
        ("mx_block_a", {"description": "fp16 with MX block 32e1"}),
    ],
)
def test_false_or_conflicting_fields_never_disappear(server, field, args):
    if not ("description" in args or "all_types" in args):
        args = {"a_type": "fp16", **args}
    refused(server, field, **args)


def test_a_restated_default_starts_the_plain_library(server):
    restated = {
        "batch count 1": {"batch": spec.DEFAULT_BATCH},
        "with beta": {"UseBeta": True},
        "all_types=false": {"all_types": False},
        "Batched=true, UseBeta=true": {"Batched": True, "UseBeta": True},
    }
    for words, expected in restated.items():
        result = built(server, [FP16, HALF], description=f"fp16 library {words}")
        recorded = result["scope"]["constraints"]
        assert len(recorded) > 4
        assert {name: recorded[name] for name in expected} == expected, (words, recorded)
        server.jobs.jobs.clear()
    result = built(server, [FP16, HALF], description="fp16 with batch count 1")
    assert result["scope"]["constraints"]["batch"] == 1
    server.jobs.jobs.clear()
    result = built(server, [FP16, HALF], a_type="fp16", batch=1)
    assert result["scope"]["constraints"]["batch"] == 1


def test_batch_membership_is_checked_per_label(server, monkeypatch):
    sampler(monkeypatch, lambda label: {"batch": [1, 32 if label == MIXED else 16]})
    result = built(server, [MIXED], description="all types batch 32")
    assert result["scope"]["constraints"]["batch"] == 32
    assert not result["scope"]["all_types"]


def test_batch_outside_the_advertised_range_is_refused(server, monkeypatch):
    sampler(monkeypatch, lambda label: {"batch": [1, 8]})
    questions = refused(server, "batch", a_type="fp16", batch=32)
    assert "1 through 8" in questions[0]


def test_a_sampler_without_a_batch_axis_serves_the_default_count_only(server, monkeypatch):
    only = f"(batch count {spec.DEFAULT_BATCH})"  # the count the sampler does draw
    question = refused(server, "batch", a_type="fp16", batch=2)[0]
    assert "samples no batch count" in question and only in question
    built(server, [FP16, HALF], a_type="fp16", batch=spec.DEFAULT_BATCH)
    server.jobs.jobs.clear()
    with monkeypatch.context() as patch:  # a sampler that describes no domain at all
        patch.delattr(shapes, "domain")
        question = refused(server, "batch", a_type="fp16", batch=2)[0]
        assert "samples no batch count" in question and only in question
        question = refused(server, "batch", a_type="fp16", batch=32)[0]
        assert "samples no batch count" in question and only in question
        arguments = {"description": "fp16 library", "arch": ARCH, "batch": spec.DEFAULT_BATCH}
        assert server.handlers.call("kintsugi_parse_request", arguments)["ready"]


def test_no_gpu_and_mode_are_recorded_without_library_defaults(server):
    result = built(server, FIELDS, description="library for all types, CPU only")
    stated = result["scope"]["constraints"]
    assert stated["no_gpu"] and stated["mode"] == "library"
    assert result["scope"]["all_types"]
    assert not {"efficiency_reference", "basis", "time_budget_s", "target_efficiency"}.intersection(
        stated
    )


def test_all_types_applies_compute_even_when_the_output_matches(server):
    result = built(server, [FP16], all_types=True, d_type="fp16", compute_type="fp32")
    assert result["scope"]["all_types"] is False
    assert {row["type"] for row in result["libraries"]} == {FP16}


MX_LABEL = "f16->f16/f32.mx"
MX_BLOCKS = {"MXBlockA": 32, "MXBlockB": 32}
E4M3 = dict(MX_BLOCKS, DataTypeMXSA="F8", DataTypeMXSB="F8")
E8M0 = dict(MX_BLOCKS, DataTypeMXSA="E8", DataTypeMXSB="E8")


@needs_generator
@pytest.mark.parametrize("description", ["fp16 without MX", "fp16 mx=false", "fp16 without HPA"])
def test_a_disabled_field_selects_the_labels_without_it(server, description):
    # Over the plain labels alone; test_no_mx_does_not_request_mx adds an MX competitor.
    labels = [HALF] if "HPA" in description else [FP16, HALF]
    result = built(server, labels, description=description)
    stated = result["scope"]["constraints"]
    assert False in stated.values()
    name = "HighPrecisionAccumulate" if "HPA" in description else "mx"
    assert stated[name] is False
    # No MX case of these types exists to build or to leave out.
    assert "mx_cases" not in result["scope"] and "mx_cases" not in result["effective_request"]
    assert "mx_libraries" not in result or result["mx_libraries"] == []


@pytest.mark.parametrize(
    "defaults",
    [{"MXBlockA": 0, "MXBlockB": 0}, pytest.param("tensilelite", marks=needs_generator)],
)
def test_no_mx_does_not_request_mx(server, monkeypatch, defaults):
    if defaults != "tensilelite":
        monkeypatch.setattr(constraints, "_defaults", lambda: defaults)
    serve(server, MX_LABEL, dict(FIELDS[FP16], MXBlockA=32))
    for arguments in (
        {"description": "fp16 without MX"},
        {"description": "fp16 mx=false"},
        {"a_type": "fp16", "mx": False},
    ):
        result = built(server, [FP16, HALF], **arguments)
        assert result["scope"]["constraints"]["mx"] is False
        assert "mx_cases" not in result["scope"]
        server.jobs.jobs.clear()
    # The same label is the only library of a request for MX.
    result = built(server, [MX_LABEL], a_type="fp16", mx=True)
    assert result["scope"]["constraints"]["mx"] is True


def test_mx_block_and_scale_type_cannot_become_a_size_or_an_input_type(server):
    serve(server, MX_LABEL, dict(FIELDS[FP16], **E4M3))
    serve(server, "f16->f16/f32.e8", dict(FIELDS[FP16], **E8M0))  # the other scale type
    scales = {"mx_scale_type_a": "F8", "mx_scale_type_b": "F8"}
    blocks = {"mx_block_a": 32, "mx_block_b": 32}
    for description, expected in (
        ("all types with MX scale type E4M3", scales),
        ("all types B32E4M3", {**scales, **blocks}),
    ):
        result = built(server, [MX_LABEL], description=description)
        stated = result["scope"]["constraints"]
        assert stated["mx_scale_type_b"] == "F8"
        assert {name: stated[name] for name in expected} == expected, stated
        assert stated["mx"] is True and stated["all_types"] is True
        # Neither a size nor an input type was read out of the block or the scale type.
        assert not {"a_type", "b_type", "d_type", "problems", "dimensions", "batch"} & set(stated)
        assert not result["scope"]["all_types"] and result["coverage"]["scope"] == "subset"
        server.jobs.jobs.clear()
    result = built(server, [MX_LABEL], all_types=True, mx_scale_type_a="UE4M3", mx_block_b=32)
    stated = result["scope"]["constraints"]
    assert (stated["mx_scale_type_a"], stated["mx_block_b"], stated["mx"]) == ("F8", 32, True)
    server.jobs.jobs.clear()
    # A block size and a scale type that no served label has.
    refused(server, "mx_block_b", all_types=True, mx_scale_type_a="UE4M3", mx_block_b=16)
    refused(server, "mx_scale_type_a", description="all types B32E5M3")


@pytest.mark.parametrize(
    "words,label_fields,recorded",
    [
        ("grouped GEMM", {"GroupedGemm": True}, {"grouped_gemm": True}),
        ("AmaxD", {"OutputAmaxD": True}, {"amax_d": True}),
        (
            "swizzled A and B",
            {"SwizzleTensorA": True, "SwizzleTensorB": True},
            {"swizzle_a": True, "swizzle_b": True},
        ),
        ("C/D scaling", {"UseScaleCD": True}, {"scale_cd": True}),
        ("aux", {"UseE": True}, {"aux": True}),
        (
            "MX block 32 with E8 scales",
            {"MXBlockA": 32, "MXBlockB": 32, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"},
            {
                "mx": True,
                "mx_block_a": 32,
                "mx_block_b": 32,
                "mx_scale_type_a": "E8",
                "mx_scale_type_b": "E8",
            },
        ),
    ],
)
def test_served_fields_can_satisfy_problem_requests(server, words, label_fields, recorded):
    label = "f16->f16/f32.served"
    serve(server, label, dict(FIELDS[FP16], **label_fields))
    result = built(server, [label], description=f"fp16 with {words}")
    assert not result["scope"]["all_types"]
    stated = result["scope"]["constraints"]
    assert {name: stated[name] for name in recorded} == recorded, stated
    for library in result["libraries"]:
        problem = oracle.problem_type(library["type"], library["layout"], epilogue=False)
        assert label_fields.items() <= problem.items(), library


def test_converted_label_matches_storage_types_and_its_own_accumulator(server):
    converted = "f8.f16->f16/f32"
    serve(server, converted, dict(FIELDS[FP16], DataTypeA="F8", MacDataTypeA="H"))
    result = built(server, [FP16], a_type="fp16", compute_type="fp32")
    assert result["scope"]["constraints"]["compute_type"] == "S"
    server.jobs.jobs.clear()
    result = built(server, [converted], a_type="fp8", b_type="fp16", compute_type="fp32")
    stated = result["scope"]["constraints"]
    assert (stated["a_type"], stated["b_type"], stated["compute_type"]) == ("F8", "H", "S")
    server.jobs.jobs.clear()
    # The MAC type of the converted operand is not its storage type.
    refused(server, "b_type", a_type="fp16", b_type="fp8", compute_type="fp32")
    built(server, [MIXED], a_type="fp8", compute_type="fp32")


DEFAULTS = [
    {"UseScaleAB": "", "UseGateResidual": False},
    pytest.param("tensilelite", marks=needs_generator),
]


def _use(monkeypatch, defaults):
    if defaults != "tensilelite":
        monkeypatch.setattr(constraints, "_defaults", lambda: defaults)


@pytest.mark.parametrize("defaults", DEFAULTS)
def test_negative_flags_match_only_labels_without_the_feature(server, monkeypatch, defaults):
    _use(monkeypatch, defaults)
    serve(server, "f16->f16/f32.scaled", dict(FIELDS[FP16], UseScaleAB="Vector"))
    result = built(server, [FP16], a_type="fp16", compute_type="fp32", scale_ab=False)
    assert result["scope"]["constraints"]["scale_ab"] is False


@pytest.mark.parametrize("defaults", DEFAULTS)
def test_a_disabled_problem_type_key_matches_labels_without_it(server, monkeypatch, defaults):
    _use(monkeypatch, defaults)
    serve(server, "f16->f16/f32.gated", dict(FIELDS[FP16], UseGateResidual=True))
    result = built(server, [FP16, HALF], description="fp16 without gate residual")
    assert result["scope"]["constraints"]["UseGateResidual"] is False


def test_a_served_epilogue_is_a_requirement_even_if_the_default_epilogue_is_optional(server):
    label = "f16->f16/f32.bgrada"
    serve(server, label, dict(FIELDS[FP16], Gradient=True, UseBias=1, BiasSrc="A"))
    expected = {"gradient": True, "bias": True, "bias_source": "a"}
    for arguments in (
        dict(a_type="fp16", gradient=True, bias=True, bias_source="a"),
        dict(description="fp16 gradient with bias source A"),
    ):
        result = built(server, [label], **arguments)
        stated = result["scope"]["constraints"]
        assert {name: stated[name] for name in expected} == expected, stated
        assert result["coverage"]["scope"] == "subset" and not result["scope"]["all_types"]
        server.jobs.jobs.clear()
    # The plain libraries cannot stand in for it.
    refused(server, "bias_source", a_type="fp16", gradient=True, bias=True, bias_source="b")


def test_a_served_scaled_label_answers_a_scaling_request(server):
    label = "f8->bf16/f32.scalar"
    serve(server, label, dict(FIELDS[MIXED], UseScaleAB="Scalar"))
    result = built(server, [label], all_types=True, scale_ab=True, d_type="bf16")
    stated = result["scope"]["constraints"]
    assert stated["scale_ab"] is True and stated["d_type"] == "B"
    assert result["coverage"]["scope"] == "subset" and not result["scope"]["all_types"]


def test_a_default_bias_source_is_no_evidence_of_a_bias(server, monkeypatch):
    arguments = dict(a_type="fp16", bias_source="d", scale_ab=False)
    # Without TensileLite's default for it, no library is known to read its bias from D.
    for defaults in (None, {"UseBias": 0, "UseScaleAB": ""}):
        with monkeypatch.context() as patch:
            patch.setattr(constraints, "_defaults", lambda: defaults)
            questions = refused(server, "bias_source", **arguments)
            _, found, missing = questions[0].partition("o library the build generates has ")
            assert found and "bias_source=d" in missing, (defaults, questions)
            refused(server, "bias_source", a_type="fp16", bias_source="d")
    # With it, the default source is every library's. It states no bias vector.
    defaults = {"BiasSrc": "D", "UseBias": 0, "UseScaleAB": ""}
    monkeypatch.setattr(constraints, "_defaults", lambda: defaults)
    result = built(server, [FP16, HALF], **arguments)
    stated = result["scope"]["constraints"]
    assert stated["bias_source"] == "d" and stated["scale_ab"] is False
    assert "bias" not in stated
    server.jobs.jobs.clear()
    refused(server, "bias_source", a_type="fp16", bias_source="a", scale_ab=False)
    parsed, job = submit(server, a_type="fp16", bias=True, bias_source="d", scale_ab=False)
    questions = no_job(server, "bias", parsed, job)
    assert job["effective_request"]["constraints"]["bias"] is True
    assert named("bias=True", questions) and "cannot guarantee" in questions[0]


def test_cpu_only_intent_allows_a_library(server):
    result = built(server, FIELDS, description="all types without a GPU")
    assert result["scope"]["constraints"]["no_gpu"] is True


def test_variant_must_have_a_generation_path_not_just_a_legal_probe(server, monkeypatch):
    probe = {"type": MIXED, "variant": "scaleAB=Scalar", "status": "scoped"}
    monkeypatch.setitem(coverage._VARIANTS, ARCH, [probe])
    refused(server, "scale_ab", all_types=True, scale_ab=True)


def test_a_new_argument_without_a_consumer_cannot_start_a_job(server, monkeypatch):
    for schema in (
        tools.REQUEST_PROPERTIES,
        tools.TOOL_SCHEMAS["kintsugi_parse_request"]["properties"],
        tools.TOOL_SCHEMAS["kintsugi_build_library"]["properties"],
    ):
        monkeypatch.setitem(schema, "future_option", {"type": "boolean"})
    questions = refused(server, "future_option", a_type="fp16", future_option=False)
    assert "cannot select by this field" in questions[0]


def test_a_stated_name_without_a_field_cannot_start_a_job(server, monkeypatch):
    read = spec._read

    def reader(text, request, **options):
        read(text, request, **options).stated.append("future_marker")
        return request

    monkeypatch.setattr(spec, "_read", reader)
    questions = refused(server, "future_marker", description="fp16 library")
    assert "cannot select by this field" in questions[0]


# --- forms, the interface of a driver that builds variants --------------------------------------

CATALOG = {
    "UseScaleAB=Scalar": ({"UseScaleAB": "Scalar"}, {MIXED: ["NT"]}),
    "UseScaleAB=Vector": ({"UseScaleAB": "Vector"}, {FP16: ["NN"]}),
    "UseScaleCD": ({"UseScaleCD": True}, {FP16: ["NN"]}),
    "OutputAmaxD": ({"OutputAmaxD": True}, {BF16: ["TN"]}),
    "GroupedGemm": ({"GroupedGemm": True}, {FP16: ["NN", "TN"]}),
    "OutputPeerD": ({"OutputPeerD": True}, {FP16: ["NN"]}),
    "FusedA2A=A2AGemm": ({"FusedA2A": "A2AGemm"}, {BF16: ["NN"]}),
    "UseScaleAlphaVec=1": ({"UseScaleAlphaVec": 1}, {FP16: ["NN"]}),
    "DataTypeA=f32+DataTypeB=f32": ({"DataTypeA": "S", "DataTypeB": "S"}, {FP16: ["TN"]}),
    "Gradient+BiasSrc=A": ({"Gradient": True, "BiasSrc": "A"}, {FP16: ["NN"]}),
    "UseE": ({"UseE": True}, {FP16: ["NN"]}),
    "SwizzleTensorA+SwizzleTensorB": (
        {"SwizzleTensorA": True, "SwizzleTensorB": True},
        {FP16: ["TN"]},
    ),
    "MXBlockA=32": ({"MXBlockA": 32}, {FP16: ["TN"]}),
    "DataTypeA=f8": ({"DataTypeA": "F8"}, {FP16: ["NN"]}),
}
# The fields a form implies beside the ones its name sets. They are listed per type.
IMPLIED = {
    "DataTypeA=f32+DataTypeB=f32": {"MacDataTypeA": "H", "MacDataTypeB": "H"},
    "DataTypeA=f8": {"MacDataTypeA": "H"},
    "Gradient+BiasSrc=A": {"UseBias": 1},
    "UseE": {"Activation": True},
    "MXBlockA=32": {"MXBlockB": 32, "DataTypeMXSA": "E8", "DataTypeMXSB": "E8"},
}
REFUSED = {"FusedA2A=GemmA2A": "no kernel assembles it", "UseScaleAlphaVec=5": "not on this target"}


@pytest.fixture
def forms(server, monkeypatch):
    """A driver that lists buildable forms and takes them as ``variants``; the calls it got."""

    def buildable(arch, types):
        assert arch == ARCH and set(types) <= server.table.keys()
        kept = {}
        for name, (form_fields, labels) in CATALOG.items():
            scoped = {
                label: {"layouts": layouts, "fields": {**form_fields, **IMPLIED.get(name, {})}}
                for label, layouts in labels.items()
                if label in types
            }
            if scoped:
                kept[name] = {"fields": form_fields, "types": scoped}
        missing = {
            **{name: {"gap": {"reason": why, "pairs": 4}} for name, why in REFUSED.items()},
            **{
                name: {"gap": {"reason": "no kernel assembles it", "pairs": 4}}
                for name in CATALOG.keys() - kept.keys()
            },
        }
        return {
            "classes": {"example": {"forms": kept}} if kept else {},
            "not_buildable": {"example": missing},
        }

    def form_selection(names):
        if names is None or isinstance(names, dict):
            return names
        if names == "all":
            return {"all": True, "classes": [], "forms": []}
        unknown = set(names) - CATALOG.keys() - REFUSED.keys() - {"example"}
        if unknown:
            raise ValueError(f"{min(unknown)!r} is neither a form class nor a form")
        chosen = set(names)
        return {
            "all": False,
            "classes": sorted(chosen & {"example"}),
            "forms": sorted(chosen - {"example"}),
        }

    calls = []
    base = driver.build_all

    def build(arch, directory, *, variants=None, **kwargs):
        calls.append((kwargs["types"], variants))
        return base(arch, directory, **kwargs)

    monkeypatch.setattr(coverage, "FORMS_BUILT", True)
    monkeypatch.setattr(coverage, "buildable", buildable, raising=False)
    monkeypatch.setattr(coverage, "form_selection", form_selection, raising=False)
    monkeypatch.setattr(
        coverage, "job_forms", lambda job: job["scope"].get("variants"), raising=False
    )
    monkeypatch.setattr(driver, "build_all", build)
    return calls


def selected(*names):
    return {"all": False, "classes": [], "forms": sorted(names)}


def held(name, layout, label, **stated):
    """Whether a form's library of one layout holds the stated fields."""
    problem = oracle.problem_type(label, layout, False)
    problem = {**problem, **CATALOG[name][0], **IMPLIED.get(name, {})}
    defaults = constraints._defaults()
    return all(constraints._holds(k, v, problem, defaults) for k, v in stated.items())


@pytest.mark.parametrize(
    "arguments,labels,expected,recorded",
    [
        (
            {"description": "all types with A/B scaling"},
            [FP16, MIXED],
            ["UseScaleAB=Scalar", "UseScaleAB=Vector"],
            {"scale_ab": True},
        ),
        (
            {"all_types": True, "scale_ab": True, "d_type": "bf16"},
            [MIXED],
            ["UseScaleAB=Scalar"],
            {"scale_ab": True, "d_type": "B", "all_types": True},
        ),
        ({"description": "fp16 with scale_cd"}, [FP16], ["UseScaleCD"], {"scale_cd": True}),
        ({"description": "fp16 grouped GEMM"}, [FP16], ["GroupedGemm"], {"grouped_gemm": True}),
        ({"all_types": True, "amax_d": True}, [BF16], ["OutputAmaxD"], {"amax_d": True}),
        ({"description": "fp16 with peer D"}, [FP16], ["OutputPeerD"], {"OutputPeerD": True}),
        (
            {"description": "fp16 HIPBLASLT_MATMUL_DESC_C_SCALE_POINTER"},
            [FP16],
            ["UseScaleCD"],
            {"scale_cd": True},
        ),
        (
            {"description": "all types HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER"},
            [BF16],
            ["OutputAmaxD"],
            {"amax_d": True},
        ),
        ({"description": "all types --amaxD"}, [BF16], ["OutputAmaxD"], {"amax_d": True}),
        (
            {"description": "fp16 gradient with bias source A"},
            [FP16],
            ["Gradient+BiasSrc=A"],
            {"gradient": True, "bias_source": "a"},
        ),
        (
            {"description": "fp16 with HIPBLASLT_EPILOGUE_BGRADA"},
            [FP16],
            ["Gradient+BiasSrc=A"],
            {"gradient": True, "bias": True, "bias_source": "a"},
        ),
        (
            {"a_type": "fp16", "gradient": True, "bias": True, "bias_source": "a"},
            [FP16],
            ["Gradient+BiasSrc=A"],
            {"gradient": True, "bias": True, "bias_source": "a"},
        ),
        ({"description": "fp16 with aux"}, [FP16], ["UseE"], {"aux": True}),
        (
            {"description": "fp16 swizzled A and B"},
            [FP16],
            ["SwizzleTensorA+SwizzleTensorB"],
            {"swizzle_a": True, "swizzle_b": True},
        ),
        (
            {"description": "fp16 with MX block 32 with E8 scales"},
            [FP16],
            ["MXBlockA=32"],
            {"mx": True, "mx_block_a": 32, "mx_scale_type_b": "E8"},
        ),
        (
            {"description": "fp16 with UseScaleAlphaVec=1"},
            [FP16],
            ["UseScaleAlphaVec=1"],
            {"UseScaleAlphaVec": "1"},
        ),
        (
            {"description": "bf16 with A2AGemm"},
            [BF16],
            ["FusedA2A=A2AGemm"],
            {"FusedA2A": "A2AGemm"},
        ),
        ({"description": "bf16 with all-to-all"}, [BF16], ["FusedA2A=A2AGemm"], {"FusedA2A": True}),
        # A converted form stores what the request names. Its type stores something else.
        (
            {"description": "fp32 converted inputs with fp16 output"},
            [FP16],
            ["DataTypeA=f32+DataTypeB=f32"],
            {"a_type": "S", "d_type": "H", "MacDataTypeA": True},
        ),
        # With one converted operand the other keeps the type's storage, and both its MAC type.
        (
            {
                "description": "library with converted inputs",
                "a_type": "fp8",
                "b_type": "fp16",
                "compute_type": "fp32",
            },
            [FP16],
            ["DataTypeA=f8"],
            {"a_type": "F8", "b_type": "H", "compute_type": "S", "MacDataTypeA": True},
        ),
        (
            {"description": "fp16 grouped GEMM with HPA"},
            [FP16],
            ["GroupedGemm"],
            {"grouped_gemm": True, "HighPrecisionAccumulate": True},
        ),
    ],
)
def test_named_forms_reach_the_driver_for_only_matching_types(
    server, forms, arguments, labels, expected, recorded
):
    result = built(server, labels, **arguments)
    assert forms == [(sorted(labels), selected(*expected))]
    stated = result["scope"]["constraints"]
    assert recorded and {name: stated[name] for name in recorded} == recorded, stated
    assert all(type(stated[name]) is type(value) for name, value in recorded.items())
    assert result["effective_request"]["variants"] == selected(*expected)
    assert result["coverage"]["scope"] == "subset"
    assert any("beside the base libraries" in note for note in result["assumptions"])


@pytest.mark.parametrize(
    "field,arguments",
    [
        # A named value is compared, never widened to another value of the field.
        ("FusedA2A", {"description": "bf16 with GemmA2A and fp32 output"}),
        ("FusedA2A", {"description": "bf16 with GemmA2A"}),
        ("FusedA2A", {"description": "bf16 FusedA2A=GemmA2A"}),
        ("UseScaleAlphaVec", {"description": "fp16 with UseScaleAlphaVec=5"}),
        ("scale_ab_mode", {"description": "fp16 with scalar A/B scaling"}),
        ("bias_source", {"description": "fp16 with HIPBLASLT_EPILOGUE_BGRADB"}),
        # The form inherits its type's fields.
        ("HighPrecisionAccumulate", {"description": "fp16 grouped GEMM without HPA"}),
        # One form must hold all the fields together.
        ("scale_cd", {"all_types": True, "scale_ab": True, "scale_cd": True}),
        # A form is built in every layout it has a kernel for, beside its type's libraries.
        ("trans_a", {"description": "fp16 grouped GEMM TransposeA=false"}),
        ("trans_a", {"description": "fp16 with scale_cd, NN layout"}),
    ],
)
def test_a_form_that_differs_from_the_request_is_not_built(server, forms, field, arguments):
    refused(server, field, **arguments)
    assert not forms


def test_a_restated_default_is_no_evidence_of_a_problem_type_key(server, forms, monkeypatch):
    # A peer-D form that states StridedBatched=True is no library of a pointer-array request.
    strided = ({"OutputPeerD": True, "StridedBatched": True}, {FP16: ["NN"]})
    monkeypatch.setitem(CATALOG, "OutputPeerD", strided)
    refused(server, "StridedBatched", description="fp16 with pointer array")
    words = "fp16 with peer D and pointer array"
    questions = refused(server, "StridedBatched", description=words)
    assert named("StridedBatched=False", questions)
    assert not forms
    # One that states the pointer array is.
    pointers = ({"OutputPeerD": True, "StridedBatched": False}, {FP16: ["NN"]})
    monkeypatch.setitem(CATALOG, "OutputPeerD", pointers)
    result = built(server, [FP16], description=words)
    assert forms == [([FP16], selected("OutputPeerD"))]
    stated = result["scope"]["constraints"]
    assert stated["OutputPeerD"] is True and stated["StridedBatched"] is False


def test_a_refusal_names_what_the_probes_say(server, forms):
    question = refused(server, "FusedA2A", description="bf16 with GemmA2A")[0]
    assert "no kernel assembles it" in question and named(ARCH, [question])
    question = refused(server, "UseScaleAlphaVec", description="fp16 UseScaleAlphaVec=5")[0]
    assert "not on this target" in question and named(ARCH, [question])
    question = refused(server, "trans_a", description="fp16 grouped GEMM transA=false")[0]
    assert "would include TN" in question and named(ARCH, [question])


def test_a_form_library_holds_the_stated_fields_in_every_layout(server, forms):
    assert held("GroupedGemm", "NN", FP16, grouped_gemm=True, HighPrecisionAccumulate=True)
    assert not held("GroupedGemm", "TN", FP16, grouped_gemm=True, trans_a=False)
    assert held("FusedA2A=A2AGemm", "NN", BF16, FusedA2A="a2agemm", trans_b=False)
    assert not held("FusedA2A=A2AGemm", "NN", BF16, FusedA2A="GemmA2A")
    assert not held("UseScaleAlphaVec=1", "NN", FP16, UseScaleAlphaVec="5")
    assert held("UseScaleAlphaVec=1", "NN", FP16, scale_alpha_vector=True, UseScaleAlphaVec="1")
    assert held("MXBlockA=32", "TN", FP16, mx=True, mx_block_a=32, mx_scale_type_b="E8")
    assert not held("MXBlockA=32", "TN", FP16, mx_block_a="32e1")


def test_named_variants_are_added_to_the_selected_types(server, forms):
    labels = [FP16, HALF]
    selection = {"all": False, "classes": ["example"], "forms": ["GroupedGemm"]}
    result = built(server, labels, a_type="fp16", variants=["example", "GroupedGemm"])
    assert forms == [(sorted(labels), selection)]
    assert result["effective_request"]["variants"] == selection
    assert result["scope"]["constraints"]["variants"] == ["example", "GroupedGemm"]


def test_all_variants_keep_an_unrestricted_request_at_architecture_scope(server, forms):
    result = built(server, FIELDS, all_types=True, variants="all")
    selection = {"all": True, "classes": [], "forms": []}
    assert forms == [(None, selection)]
    assert result["scope"]["all_types"] and result["effective_request"]["variants"] == selection


def test_a_named_variant_needs_a_kernel_for_a_selected_type(server, forms):
    questions = refused(server, "variants", a_type="bf16", variants=["GroupedGemm"])
    assert "no kernel assembles it" in questions[0]
    assert not forms


def test_an_unknown_variant_name_is_invalid(server, forms):
    arguments = {"description": "fp16 library", "arch": ARCH, "variants": ["no"]}
    for tool in ("kintsugi_parse_request", "kintsugi_build_library"):
        with pytest.raises(tools.InvalidArguments, match="Invalid variants.*'no'"):
            server.handlers.call(tool, arguments)
    assert not forms and not server.jobs.jobs


def test_coverage_replays_the_jobs_required_forms_without_an_extra_option(
    server, forms, monkeypatch
):
    name = "GroupedGemm"
    selection = selected(name)
    rows = [{"type": FP16, "variant": name, "layouts": {"NN": "scoped"}}]
    monkeypatch.setitem(coverage._VARIANTS, ARCH, rows)
    report = coverage.report

    def gate(*args, forms=None, variant_list=None, **kwargs):
        result = report(*args, **kwargs)
        if forms:
            assert variant_list == rows
            result["forms"] = {"requested": forms}
        return result

    monkeypatch.setattr(coverage, "report", gate)
    parsed, job = submit(server, description="fp16 grouped GEMM")
    assert parsed["coverage"]["forms"]["requested"] == selection
    # A driver supporting named forms writes their normalized selection into the scope.
    result = job["result"]
    recorded = dict(result, scope=dict(result["scope"], variants=selection))
    monkeypatch.setattr(
        server.jobs.get(job["job_id"]), "describe", lambda: dict(job, result=recorded)
    )
    checked = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    assert checked["forms"]["requested"] == selection


@needs_generator
@pytest.mark.parametrize(
    "words, form, layouts",
    [
        ("fp16 library with grouped GEMM", "GroupedGemm", ("NN", "TN")),
        ("fp16 library with AmaxD", "OutputAmaxD", ("NN",)),
        ("fp16 library with scale_cd", "UseScaleCD", ("TT",)),
        # The MAC types a converted input implies are among the form's fields of that type.
        ("fp32 library with converted inputs", "DataTypeA=f32+DataTypeB=f32", ("TN",)),
    ],
)
def test_a_driver_that_builds_forms_schedules_the_form_a_request_states(
    tmp_path, monkeypatch, words, form, layouts
):
    """The real form list, plan and driver over the fake pool, once a driver builds forms."""
    axes = pytest.importorskip("kintsugi.advisor.zeroshot.axes")
    fakes.install(monkeypatch, labels=(FP16, BF16))
    found = axes.form_of(f"{FP16}+{form}")
    row = {
        "type": FP16,
        "variant": found.name,
        "class": found.cls,
        "label": f"{FP16}+{found.name}",
        "status": "scoped",
        "layouts": dict.fromkeys(layouts, "scoped"),
        "reasons": {},
    }
    monkeypatch.setattr(coverage, "variant_rows", lambda arch, *_, **__: [row])
    with fakes.session(tmp_path):
        server = fakes.server(tmp_path)
        parsed, job = submit(server, description=words)
        # A layout the form's libraries do not all have cannot be asked for alone.
        other = "T" if layouts[0][0] == "N" else "N"
        partial = {"description": f"{words}, transA={other}", "arch": ARCH, "mode": "library"}
        assert not server.handlers.call("kintsugi_parse_request", partial)["ready"]
    assert parsed["ready"] and job["state"] == "succeeded", (parsed, job)
    result = job["result"]
    assert result["scope"]["variants"] == result["effective_request"]["variants"]
    assert result["scope"]["variants"]["forms"] == [found.name]
    scheduled = {(lib["type"], lib["layout"]) for lib in result["libraries"]}
    assert {(row["label"], layout) for layout in layouts} <= scheduled
    stated = result["scope"]["constraints"]
    stated = {
        k: v for k, v in stated.items() if k in (*problem_words.PROBLEM_FLAGS, "MacDataTypeA")
    }
    assert stated
    defaults = constraints._defaults()
    for label, layout in scheduled:
        problem = oracle.problem_type(label, layout, False)
        holds = all(constraints._holds(k, v, problem, defaults) for k, v in stated.items())
        assert holds == (label == row["label"]), (label, layout)


# --- the shipped-library tools take none of this ---------------------------------------------------


def test_zero_shot_fields_are_not_arguments_of_the_shipped_library_tools(tmp_path):
    shared = ("kintsugi_find_logic", "kintsugi_rank_kernels", "kintsugi_optimize_gemm")
    for tool in shared:
        properties = tools.TOOL_SCHEMAS[tool]["properties"]
        assert not tools.ZERO_SHOT_PROPERTIES.keys() & properties.keys()
    server = Server(tmp_path)
    for name, rule in tools.ZERO_SHOT_PROPERTIES.items():
        arguments = {"description": "fp16 library", "arch": "gfx942", name: _example(name, rule)}
        for tool in shared:
            with pytest.raises(tools.InvalidArguments, match=f"{name} is not a known field"):
                server.handlers.call(tool, arguments)
        for tool in ("kintsugi_parse_request", "kintsugi_build_library"):
            with pytest.raises(tools.InvalidArguments, match=f"{name} applies to a zero-shot"):
                server.handlers.call(tool, arguments)
    assert not server.jobs.jobs


def test_a_problem_class_in_prose_stops_the_shipped_library_tools(tmp_path):
    root = make_root(tmp_path / "logic")
    server = Server(tmp_path / "work", logic_root=root)
    plain = {"description": "fp16 on gfx942"}
    assert server.handlers.call("kintsugi_find_logic", plain)["exact"] > 0
    for words in ("grouped GEMM", "AmaxD", "HIPBLASLT_EPILOGUE_BGRADA", "amaxScaleA", "c_equal_d"):
        arguments = {"description": f"fp16 on gfx942 with {words}", "problems": ["64x64x64"]}
        for tool in ("kintsugi_find_logic", "kintsugi_rank_kernels"):
            answer = server.handlers.call(tool, arguments)
            assert answer["needs_input"][0].startswith(tools.NO_SELECTOR), (tool, answer)


# --- a stated MX field is resolved against the MX cases built ---------------------------------

REAL_REPORT = coverage.report  # the gate itself; ``fakes.install`` replaces it for the builds
REAL_FIELDS = coverage.fields  # a form's fields; the ``server`` fixture reads its table only
FP4 = "fp4->f32/f32"


def mx_cases(*rows):
    """Set the MX matrix of ``ARCH`` to ``rows``, as ``mx.matrix`` gives them
    (``test_mx.mx_row``), and return their cases."""
    found = {}
    for row in rows:
        found.setdefault(row["type"], ([], {}))[0].append(row)
    coverage._MX[ARCH] = found
    return [row["case"] for row in rows]


def _mx_rows():
    from .test_mx import PRE, case, mx_row

    scaled = mx_row(case(MIXED, "TN", PRE, PRE))
    swizzled = mx_row(case(FP4, "TN", None, None, "swizzled", "swizzled"))
    fp4_scaled = mx_row(case(FP4, "TN", PRE, PRE))
    gap = mx_row(case(FP4, "NN", PRE, PRE), "gap", "scoring", "scoring: no 4-bit type")
    return scaled, swizzled, fp4_scaled, gap


def real_gate(server, monkeypatch):
    """The job's own gate, over libraries whose headers are those of their cases; an MX
    case's label is a form of its type, whose fields the generator's tables give."""
    from kintsugi.advisor.zeroshot import mx

    from .test_mx import logic_text

    def text(arch, label, layout, plan, uids):
        wanted = mx.parse_id(plan["case"]) if plan else mx.plain_case(label, layout)
        return logic_text(arch, wanted, uids)

    table = server.table
    monkeypatch.setattr(
        coverage,
        "fields",
        lambda label: dict(table[label]) if label in table else REAL_FIELDS(label),
    )
    monkeypatch.setattr(coverage, "report", REAL_REPORT)
    monkeypatch.setattr(fakes.Pool, "worker", fakes.worker(text=text))


@needs_generator
def test_a_request_for_mx_builds_the_served_cases_beside_the_base_libraries(server, monkeypatch):
    from kintsugi.advisor.zeroshot import mx

    scaled, _, _, _ = _mx_rows()
    names = mx_cases(scaled)
    real_gate(server, monkeypatch)
    for arguments in ({"a_type": "fp8", "mx": True}, {"description": "fp8 library with MX"}):
        result = built(server, [MIXED], **arguments)
        # The served case that holds mx=true, beside the type's base libraries.
        assert [row["mx"] for row in result["mx_libraries"]] == names
        assert {lib["layout"] for lib in result["libraries"]} == set(coverage.LAYOUTS)
        recorded = {"required": names, "excluded": []}
        assert result["scope"]["mx_cases"] == recorded
        assert result["effective_request"]["mx_cases"] == recorded
        assert mx.problem(mx.parse_id(names[0]))["MXBlockA"]
        assert result["verdict"] == {"status": "checks_passed", "reasons": []}, result["verdict"]
        assert result["coverage"]["mx"]["covered"] == names
        assert not result["coverage"]["architecture_complete"]
        server.jobs.jobs.clear()


@needs_generator
def test_a_request_for_mx_without_a_served_case_is_refused_with_the_stage(server):
    _, _, _, gap = _mx_rows()
    gap = dict(gap, type=MIXED, case=gap["case"].replace(FP4, MIXED))
    mx_cases(gap)
    (question,) = refused(server, "mx", a_type="fp8", mx=True)
    assert gap["case"] in question and "at the scoring stage" in question
    assert "no 4-bit type" in question


@needs_generator
def test_mx_false_seals_no_library_with_an_mx_block(server):
    from kintsugi.advisor.zeroshot import mx

    serve(server, FP4, REAL_FIELDS(FP4))
    scaled, swizzled, fp4_scaled, gap = _mx_rows()
    mx_cases(scaled, swizzled, fp4_scaled, gap)
    result = built(server, [*FIELDS, FP4], all_types=True, mx=False)
    saved = fakes.load(Path(result["out_dir"]) / "zero-shot-job.json")
    # An unscaled case of a 4-bit type has no MX block, so mx=false still builds it.
    assert [row["mx"] for row in saved["mx_libraries"]] == [swizzled["case"]]
    for row in saved["mx_libraries"]:
        assert not any(key.startswith("MXBlock") for key in mx.problem(mx.parse_id(row["mx"])))
    assert saved["scope"]["mx_cases"] == {
        "required": [swizzled["case"]],
        "excluded": sorted([scaled["case"], fp4_scaled["case"], gap["case"]]),
    }


@needs_generator
def test_a_scale_type_or_free_block_is_held_only_by_an_operand_with_a_block():
    defaults = constraints._defaults()
    a_only = {"MXBlockA": 32, "DataTypeMXSA": "E8"}
    both = dict(a_only, MXBlockB=32, DataTypeMXSB="E8")
    assert constraints._holds("mx_scale_type_a", "E8", a_only, defaults)
    assert not constraints._holds("mx_scale_type_b", "E8", a_only, defaults)
    assert constraints._holds("mx_scale_type_b", "E8", both, defaults)
    assert not constraints._holds("mx_block_free_b", True, a_only, defaults)


@needs_generator
def test_the_gate_replayed_from_the_record_follows_its_mx_scope(server, monkeypatch, tmp_path):
    serve(server, FP4, REAL_FIELDS(FP4))
    scaled, swizzled, fp4_scaled, gap = _mx_rows()
    mx_cases(scaled, swizzled, fp4_scaled, gap)
    real_gate(server, monkeypatch)
    parsed, job = submit(server, a_type="fp4", mx=False)
    assert job["state"] == "succeeded", job
    result = job["result"]
    recorded = result["scope"]["mx_cases"]
    assert recorded == {
        "required": [swizzled["case"]],
        "excluded": sorted([fp4_scaled["case"], gap["case"]]),
    }
    assert result["verdict"] == {"status": "checks_passed", "reasons": []}, result["verdict"]
    # An unrestricted probe still answers for every MX case of the architecture.
    probe = coverage.report(ARCH)
    assert any(gap["case"] in why for why in probe["reasons"])
    assert not probe["architecture_complete"]
    output = tmp_path / "gate.json"
    record = Path(result["out_dir"]) / "zero-shot-job.json"
    assert coverage.main(["--arch", ARCH, "--job", str(record), "--output", str(output)]) == 0
    tool = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    for gate in (fakes.load(output), tool):
        assert gate["passes"], gate["reasons"]
        assert gate["mx"]["required"] == gate["mx"]["covered"] == recorded["required"]
        assert gate["mx"]["excluded_by_scope"] == recorded["excluded"]
        # A case the request left out neither needs a library nor fails the job.
        for name in recorded["excluded"]:
            assert not any(name in why for why in gate["reasons"]), gate["reasons"]
        assert not gate["architecture_complete"]
        assert any("restricts its MX cases (2 excluded)" in i for i in gate["incomplete"])
    # A recorded restriction that is not the matrix's fails the replay with the driver's
    # validator, through the CLI and the MCP tool; one that is not the request's is malformed.
    saved = fakes.load(record)
    for name in ("scope", "effective_request"):
        saved[name]["mx_cases"]["required"].append("bogus")
    tampered = record.with_name("tampered.json")
    tampered.write_text(json.dumps(saved))
    assert coverage.main(["--arch", ARCH, "--job", str(tampered), "--output", str(output)]) == 1
    assert any(why.startswith("MX scope: ") for why in fakes.load(output)["reasons"])
    described = server.jobs.get(job["job_id"]).describe()
    monkeypatch.setattr(
        server.jobs.get(job["job_id"]), "describe", lambda: dict(described, result=saved)
    )
    tool = server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})
    assert not tool["passes"] and any(why.startswith("MX scope: ") for why in tool["reasons"])
    # A restriction in one of the two places only, either way, is a malformed job.
    clean = fakes.load(record)
    for name in ("scope", "effective_request"):
        broken = json.loads(json.dumps(clean))
        del broken[name]["mx_cases"]
        tampered.write_text(json.dumps(broken))
        assert coverage.main(["--arch", ARCH, "--job", str(tampered)]) == 2
        monkeypatch.setattr(
            server.jobs.get(job["job_id"]), "describe", lambda: dict(described, result=broken)
        )
        with pytest.raises(tools.InvalidArguments, match="effective request"):
            server.handlers.call("kintsugi_problem_type_support", {"job_id": job["job_id"]})


@needs_generator
def test_an_mx_case_that_contradicts_a_stated_layout_is_refused(server):
    serve(server, FP4, REAL_FIELDS(FP4))
    _, swizzled, _, _ = _mx_rows()  # a TN case
    mx_cases(swizzled)
    rows = {row["type"]: row for row in coverage.matrix(ARCH)}
    rows[FP4]["layouts"] = {"NN": {"status": "served"}}
    said = "every supported transA/transB"
    question = refused(server, said, a_type="fp4", mx=False, trans_a=False)
    assert swizzled["case"] in question[0]
    result = built(server, [FP4], a_type="fp4", mx=False)
    assert [row["mx"] for row in result["mx_libraries"]] == [swizzled["case"]]
    server.jobs.jobs.clear()
    # The case holds trans_a=true; the base library the job builds beside it does not.
    question = refused(server, said, a_type="fp4", mx=False, trans_a=True)
    assert f"{FP4} NN" in question[0] and swizzled["case"] not in question[0]


@needs_generator
def test_a_stated_b_scale_type_builds_only_the_cases_that_scale_b(server):
    from .test_mx import PRE, case, mx_row

    a_only, both = mx_row(case(MIXED, "TN", PRE, None)), mx_row(case(MIXED, "TN", PRE, PRE))
    mx_cases(a_only, both)
    result = built(server, [MIXED], a_type="fp8", mx_scale_type_b="E8")
    assert [row["mx"] for row in result["mx_libraries"]] == [both["case"]]
    assert result["scope"]["mx_cases"] == {"required": [both["case"]], "excluded": [a_only["case"]]}


@needs_generator
def test_a_report_with_an_mx_restriction_is_a_subset_and_never_raises(server):
    _, swizzled, fp4_scaled, _ = _mx_rows()
    serve(server, FP4, REAL_FIELDS(FP4))
    mx_cases(swizzled, fp4_scaled)
    restricted = {"required": [swizzled["case"]], "excluded": [fp4_scaled["case"]]}
    report = REAL_REPORT(ARCH, mx_cases=restricted)
    assert report["scope"] == "subset" and not report["architecture_complete"]
    assert REAL_REPORT(ARCH)["scope"] == "architecture"
    malformed = REAL_REPORT(ARCH, mx_cases={"required": [swizzled["case"]]})
    assert not malformed["passes"]
    assert any(why.startswith("MX scope: ") for why in malformed["reasons"])


def test_a_job_whose_mx_scope_is_not_its_requests_is_malformed():
    restricted = {"required": ["a"], "excluded": ["b"]}
    job = {"scope": {"mx_cases": restricted}, "effective_request": {"mx_cases": restricted}}
    assert coverage.job_mx_cases(job) == restricted
    job["effective_request"]["mx_cases"] = {"required": ["a"], "excluded": []}
    with pytest.raises(coverage.JobError, match="effective request"):
        coverage.job_mx_cases(job)
    for scope, effective in ((restricted, {}), ({}, restricted)):  # in one of them only
        job = {
            "scope": {"mx_cases": scope} if scope else {},
            "effective_request": {"mx_cases": effective} if effective else {},
        }
        with pytest.raises(coverage.JobError, match="effective request"):
            coverage.job_mx_cases(job)
    assert coverage.job_mx_cases({"scope": {}, "effective_request": {}}) is None
    assert coverage.job_mx_cases({"scope": {"mx_cases": restricted}}) == restricted
    with pytest.raises(coverage.JobError, match="must be"):
        coverage.job_mx_cases({"scope": {"mx_cases": {"required": ["a"]}}})
    with pytest.raises(coverage.JobError, match="must be an object"):
        coverage.job_mx_cases({"scope": {"mx_cases": restricted}, "effective_request": "{}"})


@needs_generator
def test_a_stated_b_free_block_builds_only_the_cases_that_scale_b(server):
    from .test_mx import PRE, case, mx_row

    a_only, both = mx_row(case(MIXED, "TN", PRE, None)), mx_row(case(MIXED, "TN", PRE, PRE))
    mx_cases(a_only, both)
    result = built(server, [MIXED], a_type="fp8", mx_block_free_b=1)
    assert [row["mx"] for row in result["mx_libraries"]] == [both["case"]]
    assert result["scope"]["mx_cases"] == {"required": [both["case"]], "excluded": [a_only["case"]]}
