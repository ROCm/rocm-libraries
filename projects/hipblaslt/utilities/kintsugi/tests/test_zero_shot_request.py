# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""In a zero-shot request every constraint the build cannot use is a question, in any wording,
and the parse response is the build's representation. CPU fakes only."""

from pathlib import Path

import pytest
from kintsugi.advisor import spec
from kintsugi.advisor.zeroshot import coverage, freeze, scoring, shapes
from kintsugi.mcp.server import Server
from kintsugi.mcp.tools import prompt

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
FP32, BF16 = "f32->f32/f32", "bf16->bf16/f32"
TABLE = {
    FP32: {
        "key": ["S", "S", "S", "S"],
        "fields": dict(DataType="S", DestDataType="S", ComputeDataType="S"),
    },
    BF16: {
        "key": ["B", "B", "B", "S"],
        "fields": dict(DataType="B", DestDataType="B", ComputeDataType="S"),
    },
}
ONE = f"an fp32 Origami library for {ARCH}"
EVERY = f"an Origami library of every data type for {ARCH}"
NORMAL_MODE_FIELDS = (
    "target_efficiency",
    "efficiency_reference",
    "basis",  # the key of efficiency_reference in records with earlier names
    "time_budget_s",
    "max_kernels",
    "backend",
    "compute_units",
)


def _server(tmp_path, monkeypatch, operand_bytes=None, **options):
    """A library-free server on the fake pool; ``server.starts`` lists the jobs it started.

    With ``operand_bytes`` the request reads its batch range from ``shapes.domain`` itself, on
    a device with that much memory, instead of from a declared range."""
    fakes.install(monkeypatch, labels=(FP32, BF16))
    monkeypatch.setattr(coverage, "candidates", lambda: TABLE)
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    domain = shapes.domain

    def sampled(arch, label, **options):
        # A request asks by label and gets batch counts 1 to 16. A worker asks by types.
        if isinstance(label, str):
            return {"box": {"batch": [1, 16]}}
        return domain(arch, label, **options)

    if operand_bytes is None:
        monkeypatch.setattr(shapes, "domain", sampled)
    else:
        device = {"N_CU": 80, "totalGlobalMem": operand_bytes}
        monkeypatch.delenv(shapes.MEMORY_SETTING, raising=False)
        monkeypatch.setattr(scoring, "native_module", lambda executable=None: (None, "fake"))
        monkeypatch.setattr(scoring, "profile", lambda module, arch: device)
    server = Server(tmp_path, library_free=True, **options)
    server.starts = []
    start = server.jobs.start

    def counted(*args, **kwargs):
        server.starts.append(args)
        return start(*args, **kwargs)

    monkeypatch.setattr(server.jobs, "start", counted)
    return server


def _parse(server, **arguments):
    return server.handlers.call("kintsugi_parse_request", dict(arguments, mode="library"))


def _build(server, **arguments):
    return server.handlers.call("kintsugi_build_library", dict(arguments, wait_seconds=60))


@pytest.mark.parametrize(
    "arguments, words",
    [
        ({"description": ONE + " for 2 hours"}, "duration"),
        ({"description": ONE + " for half an hour"}, "duration"),
        ({"description": ONE + " that takes half an hour"}, "time_budget_s"),
        ({"description": ONE + " with a cap of 8 kernels"}, "kernel_count"),
        ({"description": ONE + " as an 8-kernel library"}, "kernel_count"),
        ({"description": ONE + " with a kernel limit of 12"}, "kernel_count"),
        ({"description": ONE + " with batch count 32"}, "batch=32"),
        ({"description": ONE + " for N = 1"}, "dimensions"),
        ({"description": EVERY, "scale_ab": True}, "scale_ab"),
        ({"description": EVERY + " with MXFP8 block scaling"}, "all data types"),
        # A field stated twice with two values, in words or as a layout and its flag.
        ({"description": ONE + " with GemmA2A and A2AGemm"}, "several values for FusedA2A"),
        ({"description": ONE + " NN layout with TransposeA"}, "two values for trans_a"),
        # One value named beside its negation or its bare key is that value, which no library has.
        ({"description": ONE + " with GemmA2A, not A2AGemm"}, "cannot satisfy FusedA2A=GemmA2A"),
        (
            {"description": ONE + " --FusedA2A FusedA2A=GemmA2A"},
            "cannot satisfy FusedA2A=GemmA2A",
        ),
        # MX settings in words. The format has no selector; a block size and a scale type are read.
        ({"description": ONE + " with mx scale format"}, "Build without MXScaleFormat"),
        ({"description": ONE + " with mx block a 32"}, "mx_block_a=32"),
        ({"description": ONE + " with mxsa e8m0"}, "mx_scale_type_a=E8"),
    ],
)
def test_a_constraint_the_build_would_drop_is_a_question(tmp_path, monkeypatch, arguments, words):
    server = _server(tmp_path, monkeypatch)
    parsed = _parse(server, **arguments)
    assert not parsed["ready"] and any(words in question for question in parsed["questions"])
    built = _build(server, **arguments)
    assert any(words in question for question in built["needs_input"]), built
    assert "request" not in built and built["effective_request"]["source"] == "zero-shot"
    assert server.starts == []


@pytest.mark.parametrize(
    "description", [ONE, ONE + " with batch count 1", ONE + " with batch count 8", EVERY]
)
def test_a_request_without_such_a_constraint_starts_one_job(tmp_path, monkeypatch, description):
    server = _server(tmp_path, monkeypatch)
    parsed = _parse(server, description=description)
    assert parsed["ready"] and parsed["questions"] == [], parsed["questions"]
    job = _build(server, description=description)
    assert len(server.starts) == 1 and job["result"]["source"] == "zero-shot"
    expected = [FP32] if description != EVERY else [BF16, FP32]
    assert job["result"]["effective_request"]["types"] == expected


def test_the_batch_range_of_a_label_comes_from_its_storage_types(tmp_path, monkeypatch):
    """The request's own query goes from the label to its storage types to the device's memory."""
    # Packed A, B and D of a 1x1x1 GEMM take 12 bytes per batch in fp32 and 6 in bf16.
    server = _server(tmp_path, monkeypatch, operand_bytes=192)
    assert shapes.domain(ARCH, FP32)["box"]["batch"] == [1, 16]
    assert shapes.domain(ARCH, BF16)["box"]["batch"] == [1, 32]
    outside = {"description": ONE + " with batch count 17"}
    parsed = _parse(server, **outside)
    assert not parsed["ready"] and parsed["data_types"]["served"] == []
    assert any("batch=17" in q and "1 through 16" in q for q in parsed["questions"]), parsed
    assert _build(server, **outside)["needs_input"] == parsed["questions"]
    assert server.starts == []
    for description, batch, expected in (
        (ONE + " with batch count 16", 16, [FP32]),
        (EVERY + " with batch count 32", 32, [BF16]),  # fp32 holds 16 at most
    ):
        parsed = _parse(server, description=description)
        assert parsed["ready"] and parsed["data_types"]["served"] == expected, parsed
        job = _build(server, description=description)
        result = job["result"]
        assert result["effective_request"]["types"] == expected
        assert result["scope"]["constraints"]["batch"] == batch
        assert result["effective_request"]["constraints"]["batch"] == batch
    assert len(server.starts) == 2
    refused = _parse(server, description=EVERY + " with batch count 33")
    assert not refused["ready"]
    text = " ".join(refused["questions"])
    assert "1 through 16" in text and "1 through 32" in text


def test_a_batch_count_outside_the_range_of_the_device_is_a_question(tmp_path, monkeypatch):
    # 84 operand bytes hold seven fp32 GEMMs of 1x1x1, so batch count 8 is a question.
    server = _server(tmp_path, monkeypatch, operand_bytes=84)
    assert shapes.domain(ARCH, FP32)["box"]["batch"] == [1, 7]
    arguments = {"description": ONE + " with batch count 8"}
    parsed = _parse(server, **arguments)
    assert not parsed["ready"] and parsed["data_types"]["served"] == []
    assert any("batch=8" in q and "1 through 7" in q for q in parsed["questions"]), parsed
    built = _build(server, **arguments)
    assert built["needs_input"] == parsed["questions"]
    assert "request" not in built and built["effective_request"]["source"] == "zero-shot"
    assert server.starts == []
    job = _build(server, description=ONE + " with batch count 7")
    assert len(server.starts) == 1 and job["result"]["scope"]["constraints"]["batch"] == 7


@pytest.mark.parametrize(
    "arguments, expected",
    [
        ({"description": EVERY, "d_type": "bf16"}, [BF16]),
        ({"description": EVERY, "compute_type": "fp32"}, [BF16, FP32]),
        ({"description": EVERY + ", accumulating in fp32"}, [BF16, FP32]),
        ({"description": EVERY, "d_type": "fp32", "compute_type": "fp32"}, [FP32]),
    ],
)
def test_all_types_with_an_output_or_compute_type_builds_the_types_that_have_it(
    tmp_path, monkeypatch, arguments, expected
):
    server = _server(tmp_path, monkeypatch)
    parsed = _parse(server, **arguments)
    assert parsed["ready"] and parsed["data_types"]["served"] == expected[::-1][: len(expected)]
    job = _build(server, **arguments)
    assert len(server.starts) == 1
    assert job["result"]["effective_request"]["types"] == expected
    assert job["result"]["scope"]["all_types"] is False  # gated as a subset


def test_the_wording_rules_of_normal_mode_are_unchanged():
    def read(words):
        return spec.parse_text(f"an fp32 library for {ARCH} {words}")

    loose = read("for 2 hours")
    assert loose.time_budget_s == 600.0 and "time_budget_s" not in loose.stated
    assert "duration" in loose.stated
    budget = read("within 2 hours")
    assert budget.time_budget_s == 7200.0 and "duration" not in budget.stated
    cap = read("with at most 8 kernels")
    assert cap.max_kernels == 8 and "kernel_count" not in cap.stated
    loose = read("with a cap of 8 kernels")
    assert loose.max_kernels is None and "kernel_count" in loose.stated
    assert read("with batch count 8").batch == 8 and "batch" in read("with batch 8").stated
    # a type's digits and "a m" are neither a kernel count nor a duration
    for words in ("of fp8 kernels", "for a m by n gemm", "using bf16 solutions"):
        assert not {"duration", "kernel_count", "batch", "dimensions"} & set(read(words).stated)


def test_the_parse_response_is_the_build_representation(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    parsed = _parse(server, description=ONE)
    for key in NORMAL_MODE_FIELDS:
        assert key not in parsed and key not in parsed["effective_request"], key
    assert parsed["source"] == "zero-shot" and parsed["stated_but_unused"] == {}
    notes = " ".join(parsed["assumptions"])
    for words in (
        "600 seconds",
        "efficiency reference",
        "efficiency basis",
        "candidate kernel",
        "pool",
        "same as the input",
        "accumulator",
    ):
        assert words not in notes, words
    job = _build(server, description=ONE)
    assert job["result"]["effective_request"] == parsed["effective_request"]
    assert job["result"]["assumptions"] == parsed["assumptions"]


def test_stated_values_are_kept_apart_from_the_effective_request(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    words = ONE + " at 90% of the best kernel within 2 minutes"
    parsed = _parse(server, description=words)
    assert not parsed["ready"]
    assert parsed["stated_but_unused"] == {
        "target_efficiency": 0.9,
        "efficiency_reference": "best_kernel",
        "time_budget_s": 120.0,
    }
    for key in NORMAL_MODE_FIELDS:
        assert key not in parsed and key not in parsed["effective_request"], key


def test_an_unfinished_request_echoes_no_normal_mode_defaults(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    words = "an fp32 Origami library at 90% of peak"  # no architecture
    parsed = _parse(server, description=words)
    assert not parsed["ready"] and parsed["source"] == "zero-shot"
    assert any("architecture" in q for q in parsed["questions"])
    assert any("target_efficiency" in q for q in parsed["questions"])
    assert not set(NORMAL_MODE_FIELDS) & set(parsed)
    assert not any("600 seconds" in note for note in parsed["assumptions"])
    built = _build(server, description=words)
    assert built["needs_input"] == parsed["questions"] and "request" not in built
    assert server.starts == []


def test_a_normal_server_keeps_its_defaults(tmp_path):
    parsed = Server(tmp_path).handlers.call(
        "kintsugi_parse_request", {"description": "a bf16 NN library on gfx942"}
    )
    assert parsed["target_efficiency"] == 0.8 and parsed["efficiency_reference"] == "best_kernel"
    assert parsed["time_budget_s"] == 600.0 and "stated_but_unused" not in parsed
    assert "source" not in parsed and "effective_request" not in parsed


def test_the_epilogue_note_states_the_merged_settings(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch, always_on={"kernel_parameters": {"StreamK": 3}})
    # With the server default alone, the note names no epilogue setting beyond its heading.
    default = server.handlers._epilogue_note()
    assert default.startswith("epilogue: ")
    assert "post_selection" not in default and "epilogue" not in default[len("epilogue: ") :]
    parsed = _parse(server, description=ONE)
    said = "required_settings kernel_parameters {'StreamK': 3}"
    assert any(said in note for note in parsed["assumptions"])
    job = _build(server, description=ONE, required_settings={"epilogue": ["Activation"]})
    note = next(n for n in job["result"]["assumptions"] if n.startswith("epilogue:"))
    assert "required_settings epilogue ['Activation']" in note and "{'StreamK': 3}" in note
    merged = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["Activation"]}
    assert job["result"]["effective_request"]["required_settings"] == merged


def test_the_effective_request_is_sealed_in_the_frozen_record(tmp_path, monkeypatch):
    server = _server(tmp_path, monkeypatch)
    job = _build(server, description=ONE)
    out = Path(job["result"]["out_dir"])
    sealed = fakes.load(out / "zero-shot-job.json")["effective_request"]
    assert sealed == job["result"]["effective_request"]
    assert sealed["types"] == [FP32] and sealed["constraints"]["a_type"] == "S"
    # the record is inside the frozen set, so what the wrapper shows cannot drift from it
    check = freeze.verify(out)
    assert check["status"] == "verified" and check["digest"] == job["result"]["freeze"]["digest"]


def test_the_build_library_prompt_follows_the_server_mode(tmp_path):
    arguments = {"request": "fp32 on gfx1201"}
    normal = prompt("build-library", arguments)["messages"][0]["content"]["text"]
    assert "the coverage at the target, whether the budget sufficed" in normal
    get = {"name": "build-library", "arguments": arguments}
    zero_shot = Server(tmp_path, library_free=True).dispatch("prompts/get", get)
    text = zero_shot["messages"][0]["content"]["text"]
    assert "fp32 on gfx1201" in text and "kintsugi_build_library" in text
    assert "budget sufficed" not in text and "coverage at the target" not in text
    assert "CHECKS FAILED" in text and "no target, time budget or kernel cap" in text
    assert Server(tmp_path).dispatch("prompts/get", get)["messages"][0]["content"]["text"] == normal
