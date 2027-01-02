# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The MCP server, in process for the protocol and over stdio on the CPU for the three modes."""

import io
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from ..advisor import corpus, engine, gpu, jobs
from ..advisor.spec import GemmSpec, from_arguments
from ..advisor.zeroshot import coverage, driver, shapes
from ..mcp import tools as mcp_tools
from ..mcp.server import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    MAX_LINE_BYTES,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    Server,
    _verdict_line,
)
from ..mcp.server import arguments as server_arguments
from ..mcp.tools import PROMPTS, TOOLS
from . import zeroshot_fakes as fakes
from .advisor_cases import (
    BBS_TN,
    BIAS,
    calls,
    cpu_environment,
    fake_bench,
    fake_gpu,
    isolate_cache,
    make_root,
    needs_generator,
)

HELLO = {
    "protocolVersion": "2025-06-18",
    "capabilities": {},
    "clientInfo": {"name": "test", "version": "1"},
}

UTILITIES = Path(__file__).resolve().parents[2]
LIBRARY_REQUEST = (
    "Build me a complete Origami library for fp16 GEMM, NN layout, no bias, fp32 accumulate, on "
    "gfx942 with 80% or above performance without using any GPUs, within 2 minutes, use roofline"
)
EVERY_TYPE = "an Origami library of every data type for gfx1201"
# Int4 weights, stored as int4 and fp16 and multiplied as fp16.
CONVERTED = "gfx1150/Origami/gfx1150_Cijk_Alik_Bljk_I4H_HHS_BH_SABBG_UserArgs.yaml"
# A logic file in the list layout, fp16 with an activation.
LISTED = "gfx1201/Equality/gfx1201_Cijk_Ailk_Bljk_HHS_BH_HAS_UserArgs.yaml"
# A problem type as a logic file stores it, bf16 with a bias vector that follows D.
BIASED = dict(
    DataType=7,
    DestDataType=7,
    ComputeDataType=0,
    TransposeA=False,
    TransposeB=False,
    UseBias=1,
    BiasSrc="D",
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    return make_root(tmp_path / "logic")


def message(identifier, method, params=None):
    item = {"jsonrpc": "2.0", "id": identifier, "method": method}
    if params is not None:
        item["params"] = params
    return item


def call(identifier, name, arguments):
    return message(identifier, "tools/call", {"name": name, "arguments": arguments})


def ready(tmp_path, version="2025-06-18", **options):
    """A server past initialization."""
    server = Server(tmp_path, **options)
    reply = server.handle(message(0, "initialize", dict(HELLO, protocolVersion=version)))
    assert "result" in reply, reply
    server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"})
    return server


def lines(server, *items):
    """Serve raw lines and return the decoded replies."""
    output = io.BytesIO()
    data = b"".join(
        (item if isinstance(item, bytes) else json.dumps(item).encode()) + b"\n" for item in items
    )
    server.serve(io.BytesIO(data), output)
    return [json.loads(line) for line in output.getvalue().splitlines()]


def payload(response):
    """The tool's JSON document, checking that the text and structured forms agree."""
    result = response["result"]
    document = json.loads(result["content"][0]["text"])
    assert result["structuredContent"] == document
    return document


# --- protocol, in process -------------------------------------------------------------------


def test_initialize_lists_tools_and_prompts(tmp_path):
    server = Server(tmp_path)
    assert server.handle(message(9, "tools/list"))["error"]["code"] == INVALID_REQUEST
    reply = server.handle(
        message(
            1,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        )
    )["result"]
    assert reply["protocolVersion"] == "2025-03-26"
    assert set(reply["capabilities"]) == {"tools", "prompts"}
    assert "three modes" in reply["instructions"] and "never invent" in reply["instructions"]
    again = server.handle(message(2, "initialize", dict(HELLO, protocolVersion="2099-01-01")))
    assert again["error"]["code"] == INVALID_REQUEST  # initialized once
    newer = Server(tmp_path).handle(message(2, "initialize", dict(HELLO, protocolVersion="2099")))
    assert newer["result"]["protocolVersion"] == "2025-06-18"
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert server.handle(message(3, "ping")) == {"jsonrpc": "2.0", "id": 3, "result": {}}
    tools = server.handle(message(4, "tools/list"))["result"]["tools"]
    assert [tool["name"] for tool in tools] == [tool["name"] for tool in TOOLS]
    for tool in tools:
        assert tool["description"] and tool["inputSchema"]["type"] == "object"
        json.dumps(tool)
    prompts = server.handle(message(5, "prompts/list"))["result"]["prompts"]
    assert {item["name"] for item in prompts} == {item["name"] for item in PROMPTS}
    text = server.handle(
        message(
            6, "prompts/get", {"name": "build-library", "arguments": {"request": "bf16 on gfx950"}}
        )
    )["result"]["messages"][0]["content"]["text"]
    assert "bf16 on gfx950" in text and "kintsugi_build_library" in text
    assert "mode library" not in text  # the build tool has no mode argument
    sizes = {"name": "optimize-gemm", "arguments": {"request": "fp16 64x64x64"}}
    asked = server.handle(message(6, "prompts/get", sizes))["result"]
    text = asked["messages"][0]["content"]["text"]
    assert "this GEMM: fp16 64x64x64" in text and "kintsugi_optimize_gemm" in text
    assert "(gpu)" in text and "(analytical)" in text  # the mode is the person's to choose
    required = "prompt argument 'request' is required text"
    for arguments, said in (
        (None, required),
        ({}, required),
        ({"request": ""}, required),
        ({"request": 3}, required),
        ("text", "prompt arguments must be an object"),
        ({"other": "x"}, "unknown prompt arguments ['other']"),
        ({"request": "x" * 4001}, "prompt argument 'request' must be text"),
    ):
        bad = server.handle(
            message(7, "prompts/get", {"name": "build-library", "arguments": arguments})
        )
        assert bad["error"]["code"] == INVALID_PARAMS, arguments
        assert bad["error"]["message"] == said
    incomplete = Server(tmp_path).handle(
        message(1, "initialize", {"protocolVersion": "2025-06-18"})
    )
    assert incomplete["error"]["code"] == INVALID_PARAMS
    fresh = Server(tmp_path)
    for change, said in (
        ({"protocolVersion": 20250618}, "protocolVersion must be a string"),
        ({"capabilities": []}, "capabilities must be an object"),
        ({"clientInfo": "test"}, "clientInfo must name the client"),
        ({"clientInfo": {"name": 7, "version": "1"}}, "clientInfo must name the client"),
        ({"clientInfo": {"name": "test"}}, "clientInfo must give the client's version"),
    ):
        refused = fresh.handle(message(1, "initialize", dict(HELLO, **change)))["error"]
        assert (refused["code"], refused["message"]) == (INVALID_PARAMS, said)
    # A refused handshake negotiates nothing, so the next one is the first.
    assert "result" in fresh.handle(message(2, "initialize", HELLO))


def test_protocol_errors_are_json_rpc_errors(tmp_path, monkeypatch, capsys):
    server = ready(tmp_path)
    assert server.handle(message(1, "resources/list"))["error"]["code"] == METHOD_NOT_FOUND
    assert server.handle(call(2, "kintsugi_nothing", {}))["error"]["code"] == INVALID_PARAMS
    assert (
        server.handle(message(3, "prompts/get", {"name": "nope"}))["error"]["code"]
        == INVALID_PARAMS
    )
    assert (
        server.handle(message(4, "tools/call", ["not", "an", "object"]))["error"]["code"]
        == INVALID_PARAMS
    )
    assert server.handle({"jsonrpc": "1.0", "id": 5, "method": "ping"})["error"]["code"] == -32600
    for params in ({"name": 3}, {"name": "kintsugi_capabilities", "_meta": []}):
        assert server.handle(message(6, "tools/call", params))["error"]["code"] == INVALID_PARAMS
    # Each refusal again, and more, with the id and the message of the whole reply.
    token = {"name": "kintsugi_capabilities", "_meta": {"progressToken": 1.5}}
    for request, identifier, code, said in (
        (message(1, "resources/list"), 1, METHOD_NOT_FOUND, "Method not found: resources/list"),
        (call(2, "kintsugi_nothing", {}), 2, INVALID_PARAMS, "Unknown tool: 'kintsugi_nothing'"),
        (message(3, "prompts/get", {"name": "nope"}), 3, INVALID_PARAMS, "unknown prompt 'nope'"),
        (message(3, "prompts/get", {"name": 3}), 3, INVALID_PARAMS, "prompt name must be a string"),
        (
            message(4, "tools/call", ["not", "an", "object"]),
            4,
            INVALID_PARAMS,
            "params must be an object",
        ),
        ({"jsonrpc": "1.0", "id": 5, "method": "ping"}, None, INVALID_REQUEST, "Invalid Request"),
        ({"jsonrpc": "2.0", "id": 5}, 5, INVALID_REQUEST, "Invalid Request"),  # names no method
        (message(6, "tools/call", {"name": 3}), 6, INVALID_PARAMS, "Unknown tool: 3"),
        (
            message(6, "tools/call", {"name": "kintsugi_capabilities", "_meta": []}),
            6,
            INVALID_PARAMS,
            "_meta must be an object",
        ),
        (
            message(6, "tools/call", token),
            6,
            INVALID_PARAMS,
            "progressToken must be a string or an integer",
        ),
        (
            message(6, "tools/call", dict(token, _meta={"progressToken": True})),
            6,
            INVALID_PARAMS,
            "progressToken must be a string or an integer",
        ),
        (call(7, "kintsugi_job", ["library-1"]), 7, INVALID_PARAMS, "arguments must be an object"),
        # Null arguments are no arguments, so the tool misses the one it requires.
        (call(7, "kintsugi_job", None), 7, INVALID_PARAMS, "arguments.job_id is required"),
    ):
        error = {"code": code, "message": said}
        assert server.handle(request) == {"jsonrpc": "2.0", "id": identifier, "error": error}
    assert server.handle({"jsonrpc": "2.0", "method": "no/such/notification"}) is None
    for answer in ({"result": {}}, {"error": {"code": INTERNAL_ERROR, "message": "no"}}):
        # A response to a request this server never sent is not a request, so it gets no reply.
        assert server.handle({"jsonrpc": "2.0", "id": 1, **answer}) is None
    null = {"jsonrpc": "2.0", "id": 8, "method": "ping", "params": None}
    assert server.handle(null) == {"jsonrpc": "2.0", "id": 8, "result": {}}
    output = io.BytesIO()
    server.serve(io.BytesIO(b"{not json\n\n"), output)
    assert json.loads(output.getvalue())["error"]["code"] == PARSE_ERROR
    # A result JSON cannot carry is neither persisted nor sent. The request gets an error.
    job = server.jobs.start("analytical", lambda job: {"gflops": float("nan")}, wait=30)
    kept = job.describe()
    assert kept["state"] == "succeeded" and kept["persisted"]["file"] is None
    assert kept["persisted"]["error"].startswith("ValueError") and not any(job.directory.iterdir())
    (reply,) = lines(server, call(9, "kintsugi_job", {"job_id": job.id}))
    unsent = {"code": INTERNAL_ERROR, "message": "unserializable reply: ValueError"}
    assert reply == {"jsonrpc": "2.0", "id": 9, "error": unsent}

    def broken(*arguments):
        raise AssertionError("secret/path")

    # A tool that fails in an unforeseen way gets an error for its request, and the server goes on.
    monkeypatch.setattr(server.handlers, "call", broken)
    crashed = {"code": INTERNAL_ERROR, "message": "internal error (AssertionError)"}
    assert server.handle(call(10, "kintsugi_capabilities", {})) == {
        "jsonrpc": "2.0",
        "id": 10,
        "error": crashed,
    }
    assert "secret/path" in capsys.readouterr().err  # the traceback is the operator's
    assert server.handle(message(11, "ping")) == {"jsonrpc": "2.0", "id": 11, "result": {}}


def test_malformed_input_never_stops_the_server(tmp_path):
    server = ready(tmp_path)
    replies = lines(
        server,
        b'{"jsonrpc":"2.0","id":1e400,"method":"ping"}',
        b'{"jsonrpc":"2.0","id":"\\ud800","method":"ping"}',
        b'{"jsonrpc":"2.0","id":1,"id":2,"method":"ping"}',
        b"[" * 100000,
        {"jsonrpc": "2.0", "id": True, "method": "ping"},
        {"jsonrpc": "2.0", "id": None, "method": "ping"},
        {"jsonrpc": "2.0", "id": [1], "method": "ping"},
        [{"jsonrpc": "2.0", "id": 8, "method": "ping"}],  # no batches under 2025-06-18
        {"jsonrpc": "2.0", "id": 9, "method": "ping"},
    )
    codes = [reply.get("error", {}).get("code") for reply in replies]
    assert codes == [PARSE_ERROR] * 4 + [INVALID_REQUEST] * 4 + [None]
    assert [reply.get("error", {}).get("message") for reply in replies] == [
        *["Parse error"] * 4,
        *["id must be a string or an integer"] * 3,
        "batches are not supported by this protocol",
        None,
    ]
    assert all(reply["id"] is None for reply in replies[:-1])
    assert replies[-1] == {"jsonrpc": "2.0", "id": 9, "result": {}}
    # A well-formed request on a line longer than the server reads is refused; the next is served.
    long = b'{"jsonrpc":"2.0","id":8,"method":"ping"}' + b" " * MAX_LINE_BYTES
    refused, served = lines(server, long, {"jsonrpc": "2.0", "id": 10, "method": "ping"})
    unread = {"code": INVALID_REQUEST, "message": "request too large"}
    assert refused == {"jsonrpc": "2.0", "id": None, "error": unread}
    assert served == {"jsonrpc": "2.0", "id": 10, "result": {}}


def test_batches_follow_the_negotiated_version(tmp_path):
    server = ready(tmp_path, version="2025-03-26")
    replies = lines(
        server,
        [],
        [{"jsonrpc": "2.0", "id": 1, "method": "ping"}, {"jsonrpc": "2.0", "method": "x"}],
        [message(2, "initialize", HELLO), message(3, "ping")],
    )
    assert replies[0]["error"]["code"] == INVALID_REQUEST
    assert replies[0]["error"]["message"] == "empty batch"
    assert replies[1] == [{"jsonrpc": "2.0", "id": 1, "result": {}}]
    # The handshake is a request of its own; the rest of its batch is still answered.
    refused = {"code": INVALID_REQUEST, "message": "initialize in a batch"}
    assert replies[2] == [
        {"jsonrpc": "2.0", "id": 2, "error": refused},
        {"jsonrpc": "2.0", "id": 3, "result": {}},
    ]


def test_notifications_never_run_requests_and_requests_wait_for_initialize(tmp_path, monkeypatch):
    server = Server(tmp_path)
    called = []
    monkeypatch.setattr(server.handlers, "call", lambda *arguments: called.append(arguments))
    assert (
        server.handle({"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "x"}}) is None
    )
    early = server.handle(call(1, "kintsugi_capabilities", {}))
    assert (
        early["error"]["code"] == INVALID_REQUEST and "not initialized" in early["error"]["message"]
    )
    assert server.handle(message(2, "ping")) == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert called == []


# Each row has the tool, then its arguments with what the server says of them.
@pytest.mark.parametrize(
    "name, arguments",
    [
        ("kintsugi_parse_request", ({}, "arguments.description is required")),
        (
            "kintsugi_parse_request",
            ({"description": "fp16", "surprise": 1}, "arguments.surprise is not a known field"),
        ),
        (
            "kintsugi_parse_request",
            ({"description": "fp16", "bias": "false"}, "arguments.bias must be of type boolean"),
        ),
        (
            "kintsugi_parse_request",
            (
                {"description": "fp16", "logic_root": "/"},
                "arguments.logic_root is not a known field",
            ),
        ),
        (
            "kintsugi_optimize_gemm",
            ({"description": "fp16", "bench": "/bin/sh"}, "arguments.bench is not a known field"),
        ),
        (
            "kintsugi_optimize_gemm",
            (
                {"description": "fp16", "wait_seconds": "soon"},
                "arguments.wait_seconds must be of type number",
            ),
        ),
        (
            "kintsugi_optimize_gemm",
            (
                {"description": "fp16", "devices": "0,1"},
                "arguments.devices does not match ^[0-9]{1,3}$",
            ),
        ),
        (
            "kintsugi_optimize_gemm",
            (
                {"description": "fp16", "problems": [{"m": 1, "n": 1}]},
                "arguments.problems[0] matches no allowed form: arguments.problems[0] must be of "
                "type string; arguments.problems[0].k is required",
            ),
        ),
        (
            "kintsugi_build_library",
            (
                {"description": "fp16", "time_budget_s": 1e12},
                "arguments.time_budget_s must be at most 604800",
            ),
        ),
        (
            "kintsugi_build_library",
            (
                {"description": "fp16", "hardware": {"clock_ghz": -1}},
                "arguments.hardware.clock_ghz must be above 0",
            ),
        ),
        (
            "kintsugi_build_library",
            (
                {"description": "fp16", "max_kernels": True},
                "arguments.max_kernels must be of type integer",
            ),
        ),
        ("kintsugi_job", ({"job_id": 3}, "arguments.job_id must be of type string")),
        ("kintsugi_job", ({"job_id": ""}, "arguments.job_id has an invalid length")),
        (
            "kintsugi_parse_request",
            ({"description": "x" * 4001}, "arguments.description has an invalid length"),
        ),
        (
            "kintsugi_parse_request",
            (
                {"description": "fp16", "transpose": "XX"},
                "arguments.transpose must be one of NN, NT, TN, TT, nn, nt, tn, tt",
            ),
        ),
        (
            "kintsugi_optimize_gemm",
            (
                {"description": "fp16", "problems": ["1x1x1"] * 257},
                "arguments.problems has more than 256 items",
            ),
        ),
        # What only a server that reads no existing logic takes, and a report of nothing.
        (
            "kintsugi_parse_request",
            (
                {"description": "fp16", "required_settings": {}},
                "required_settings needs a library request on a server that reads no existing "
                "logic",
            ),
        ),
        (
            "kintsugi_build_library",
            (
                {"description": "fp16", "batch": 8},
                "batch applies to a zero-shot build: start the server with --no-existing-logic",
            ),
        ),
        ("kintsugi_problem_type_support", ({}, "give arch, job_id or both")),
    ],
)
def test_arguments_are_checked_against_the_schema_before_anything_runs(
    tmp_path, monkeypatch, name, arguments
):
    arguments, said = arguments
    server = ready(tmp_path / "work")
    started = []
    monkeypatch.setattr(server.jobs, "start", lambda *a, **k: started.append(a))
    reply = server.handle(call(1, name, arguments))
    assert reply["error"]["code"] == INVALID_PARAMS, reply
    assert reply["error"]["message"] == said
    work = tmp_path / "work"
    assert started == [] and (not work.exists() or not any(work.iterdir()))


def test_a_zero_shot_job_that_does_not_fit_the_call_is_refused(tmp_path):
    """A coverage report is for the architecture its job was built for."""
    server = ready(tmp_path)
    built = {"source": "zero-shot", "arch": "gfx1201"}
    job = server.jobs.start("library", lambda job: built, wait=30)
    assert job.describe()["state"] == "succeeded"
    asked = {"job_id": job.id, "arch": "gfx942"}
    reply = server.handle(call(1, "kintsugi_problem_type_support", asked))
    refused = {"code": INVALID_PARAMS, "message": f"job {job.id} is for gfx1201"}
    assert reply["error"] == refused


@pytest.mark.parametrize(
    "output_dir", ["/tmp/elsewhere", "../escape", "a/../../b", "taken", "link"]
)
def test_output_directories_stay_inside_the_work_directory(tmp_path, root, output_dir):
    said = {
        "taken": "output_dir 'taken' already holds files; name a new one",
        "link": "output_dir must name a directory inside the work directory",
    }
    work = tmp_path / "work"
    (work / "taken").mkdir(parents=True)
    (work / "taken" / "file.yaml").write_text("x", encoding="utf-8")
    (work / "link").symlink_to(tmp_path)
    server = ready(work, logic_root=str(root))
    reply = server.handle(
        call(
            1,
            "kintsugi_optimize_gemm",
            {
                "description": "fp16 NN gfx942 64x64x64 cpu only, roofline",
                "output_dir": output_dir,
                "wait_seconds": 0,
            },
        )
    )
    assert reply["error"]["code"] == INVALID_PARAMS, reply
    relative = "output_dir must be a relative path inside the work directory"
    assert reply["error"]["message"] == said.get(output_dir, relative)
    assert sorted(path.name for path in work.iterdir()) == ["link", "taken"]


@pytest.mark.parametrize(
    "description",
    [
        "fp16 NN gfx942 64x64x64 without using a GPU",
        "I do not have a GPU, 64x64x64 fp16 on gfx942",
        "do not benchmark on GPU, fp16 64x64x64 gfx942",
    ],
)
def test_a_refused_gpu_never_runs_the_benchmark(tmp_path, root, monkeypatch, description):
    fake_gpu(monkeypatch, tmp_path)
    bench, sweep = fake_bench(tmp_path, [])
    server = ready(tmp_path / "work", logic_root=str(root), bench=str(bench))
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", {"description": description})))
    assert parsed["mode"] == "analytical" and parsed["no_gpu"]
    forced = payload(
        server.handle(
            call(2, "kintsugi_optimize_gemm", {"description": description, "mode": "gpu"})
        )
    )
    assert "rules out a GPU" in " ".join(forced["needs_input"])
    work = tmp_path / "work"
    assert calls(sweep) == [] and (not work.exists() or not any(work.iterdir()))


def test_parse_request_says_what_to_ask(tmp_path):
    server = ready(tmp_path)
    vague = payload(
        server.handle(call(1, "kintsugi_parse_request", {"description": "make my GEMM fast"}))
    )
    assert not vague["ready"] and vague["next_tool"] is None
    assert len(vague["questions"]) == 3
    library = payload(
        server.handle(call(2, "kintsugi_parse_request", {"description": LIBRARY_REQUEST}))
    )
    assert library["ready"] and library["next_tool"] == "kintsugi_build_library"
    assert library["problem_type"]["a"] == "H" and library["problem_type"]["bias"] is False
    assert library["time_budget_s"] == 120 and library["backend"] == "roofline"
    for arguments, question in (
        (
            {"description": "Build a library for fp16 on gfx942 on my GPU"},
            "A library build runs on the CPU only. Build the library without a GPU (mode "
            "'library'), or time kernels on your GPU for given sizes (mode 'gpu')?",
        ),
        (
            {"description": "fp16 gfx942 64x64x64 without a GPU", "backend": "gpu"},
            "The request rules out a GPU but names the gpu backend: which backend?",
        ),
        (
            {"description": "fp16 on gfx942 64x64x64 cpu only --turbo"},
            "A server that reads the shipped logic cannot select by --turbo. Omit these fields?",
        ),
    ):
        asked = payload(server.handle(call(3, "kintsugi_parse_request", arguments)))
        assert not asked["ready"] and question in asked["questions"], asked["questions"]
    for words, field, value in (
        ("fp16 gfx942 1mx1kx512 cpu only", "problems", [dict(m=1 << 20, n=1024, k=512, batch=1)]),
        # A budget is the first run of durations, and never an empty one.
        ("library fp16 gfx942 within 20 minutes, retries of 5 seconds each", "time_budget_s", 1200),
        ("library fp16 gfx942 within 0 minutes", "time_budget_s", 600),
        ("library fp16 gfx942 with roofline, the roofline model", "backend", "roofline"),
    ):
        read = payload(server.handle(call(4, "kintsugi_parse_request", {"description": words})))
        assert read["ready"] and read[field] == value, (words, read["questions"], read[field])


@pytest.mark.parametrize(
    "arguments, error",
    [
        (
            {"description": "library fp16 gfx942 within 200 hours"},
            "ValueError: time budget must be in (0, 604800.0] seconds",
        ),
        (
            {"description": "library fp16 gfx942 at most 200,000 kernels"},
            "ValueError: max_kernels must be a positive integer",
        ),
        ({"description": "fp16 gfx942 2.5x4x4"}, "ValueError: '2.5' is not a whole number"),
        (
            {"description": "fp16 gfx942 batch 2.5"},
            "ValueError: batch must be an integer from 1 to 2147483647",
        ),
        (
            {"description": "gfx942 64x64x64", "a_type": "fp17"},
            "ValueError: Invalid a_type. unknown data type 'fp17'",
        ),
    ],
    ids=["time-budget", "kernel-cap", "size", "batch-count", "data-type"],
)
def test_a_request_the_reader_refuses_is_a_tool_error(tmp_path, arguments, error):
    """A value outside its bounds is refused with the reason, never clamped or dropped."""
    reply = ready(tmp_path).handle(call(1, "kintsugi_parse_request", arguments))
    assert reply["result"]["isError"] is True and payload(reply) == {"error": error}


def test_optimize_asks_for_the_mode_and_refuses_a_gpu_in_cpu_modes(tmp_path, root):
    server = ready(tmp_path, logic_root=str(root))
    asked = payload(
        server.handle(
            call(
                1,
                "kintsugi_optimize_gemm",
                {"arch": "gfx942", "a_type": "fp16", "problems": ["64x64x64"]},
            )
        )
    )
    assert "Which mode: 'gpu'" in asked["needs_input"][0]
    refused = payload(
        server.handle(
            call(
                2, "kintsugi_build_library", {"arch": "gfx942", "a_type": "fp16", "backend": "gpu"}
            )
        )
    )
    assert "runs no GPU" in refused["needs_input"][0]
    missing = payload(
        server.handle(call(3, "kintsugi_optimize_gemm", {"mode": "analytical", "a_type": "fp16"}))
    )
    assert any("architecture" in question for question in missing["needs_input"])
    sized = {"arch": "gfx942", "a_type": "fp16", "problems": ["64x64x64"], "backend": "gpu"}
    for identifier, tool, arguments, question in (
        (4, "kintsugi_rank_kernels", sized, "Ranking runs no GPU"),
        (
            5,
            "kintsugi_optimize_gemm",
            dict(sized, mode="analytical"),
            "Mode 'analytical' runs no GPU",
        ),
    ):
        asked = payload(server.handle(call(identifier, tool, arguments)))
        choose = f"{question}: choose roofline, origami-analytical or formocast."
        assert asked == {"needs_input": [choose]}
    unsized = payload(
        server.handle(call(6, "kintsugi_rank_kernels", {"arch": "gfx942", "a_type": "fp16"}))
    )
    assert unsized == {"needs_input": ["Which problem sizes (M, N, K and batch)?"]}
    assert server.jobs.jobs == {}
    # GPU mode without a bench to run is a job that ends in a question, before a GPU is looked for.
    benchless = ready(tmp_path / "benchless", logic_root=str(root), bench="no-such-hipblaslt-bench")
    job = payload(benchless.handle(call(7, "kintsugi_optimize_gemm", dict(sized, mode="gpu"))))
    assert job["state"] == "failed" and job["error"]["reason"] == "needs_input"
    assert job["error"]["questions"][0].startswith("hipblaslt-bench is not configured")


def test_capabilities_and_find_logic(tmp_path, root, monkeypatch):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    server = ready(tmp_path, logic_root=str(root))
    found = payload(server.handle(call(1, "kintsugi_capabilities", {})))
    assert found["logic_tree"]["architectures"] == {"gfx942": 3}
    assert found["logic_tree"]["unreadable_files"] == 0
    assert found["modes"]["gpu"]["runtime_edits"]["available"] is False
    empty = tmp_path / "empty"
    empty.mkdir()
    nothing = payload(
        ready(tmp_path / "w2", logic_root=str(empty)).handle(call(1, "kintsugi_capabilities", {}))
    )
    assert nothing["logic_tree"]["files"] == 0 and not nothing["modes"]["analytical"]["available"]
    assert found["backends"]["roofline"]["available"] is True
    assert found["backends"]["origami-analytical"]["available"] is False
    assert found["backends"]["auto"]["uses"] == "roofline"
    assert found["modes"]["analytical"]["available"] and found["modes"]["library"]["available"]
    logic = payload(
        server.handle(call(2, "kintsugi_find_logic", {"description": "bf16 with bias on gfx942"}))
    )
    assert logic["exact"] == 1 and logic["matches"][0]["logic_file"].endswith(
        "BBS_BH_Bias_UserArgs.yaml"
    )
    none = payload(server.handle(call(3, "kintsugi_find_logic", {"description": "fp32 gfx942"})))
    assert none["exact"] == 0 and none["matches"][0]["differences"]
    # One operand's type stands for both.
    by_b = {"arch": "gfx942", "b_type": "bf16", "bias": True}
    same = payload(server.handle(call(4, "kintsugi_find_logic", by_b)))
    assert same["requested"]["a"] == "B" and same["exact"] == 1
    assert same["matches"][0]["logic_file"] == logic["matches"][0]["logic_file"]
    sizes = [dict(m=64, n=64, k=64, batch=1), dict(m=4096, n=4096, k=1024, batch=1)]
    asked = {"arch": "gfx942", "a_type": "fp16", "transpose": "NN", "backend": "roofline"}
    ranked = payload(
        server.handle(call(5, "kintsugi_rank_kernels", dict(asked, problems=sizes, top=3)))
    )
    assert (ranked["kind"], ranked["evidence"]) == ("rank", "analytical")
    assert ranked["backend"]["name"] == "roofline" and ranked["prefilter"] is None
    assert [item["problem"] for item in ranked["ranking"]] == sizes
    for item in ranked["ranking"]:
        times = [candidate["predicted_us"] for candidate in item["candidates"]]
        assert len(times) == 3 and times == sorted(times)  # the three best, best first
        assert item["candidates"][0]["efficiency_vs_best_kernel"] == 1.0
        assert all(candidate["kernel"] and candidate["source"] for candidate in item["candidates"])
    assert server.jobs.jobs == {}  # ranking starts no job and writes no file


@needs_generator
def test_jobs_run_in_the_background_and_can_be_polled(tmp_path, root):
    server = ready(tmp_path, logic_root=str(root))
    started = payload(
        server.handle(
            call(1, "kintsugi_build_library", {"description": LIBRARY_REQUEST, "wait_seconds": 0})
        )
    )
    assert started["state"] in ("running", "succeeded") and started["job_id"].startswith("library-")
    deadline = time.monotonic() + 120
    status = started
    while status["state"] == "running" and time.monotonic() < deadline:
        status = payload(
            server.handle(call(2, "kintsugi_job", {"job_id": started["job_id"], "wait_seconds": 5}))
        )
    assert status["state"] == "succeeded", status
    assert status["result"]["target_met"] and status["progress"]
    assert (Path(status["directory"]) / "job.json").is_file()
    assert status["persisted"]["file"].endswith("job.json")
    unknown = server.handle(call(3, "kintsugi_job", {"job_id": "nope"}))
    assert unknown["result"]["isError"]


def test_job_ids_are_unique_and_failures_are_reported(tmp_path):
    first, second = jobs.Jobs(tmp_path), jobs.Jobs(tmp_path)
    one = first.start("library", lambda job: {"outcome": "built"}, wait=5)
    two = second.start("library", lambda job: {"outcome": "built"}, wait=5)
    assert one.id != two.id and one.directory != two.directory
    failed = first.start(
        "analytical",
        lambda job: {
            "outcome": "failed",
            "loader_check": {"reason": "loader_refused", "detail": "no"},
        },
        wait=5,
    )
    described = failed.describe()
    assert described["state"] == "failed" and described["error"]["reason"] == "loader_refused"

    def boom(job):
        raise KeyError("secret/path")

    internal = first.start("analytical", boom, wait=5).describe()
    assert internal["error"]["reason"] == "internal_error"
    assert "traceback" not in json.dumps(internal) and "secret/path" not in json.dumps(internal)
    # A failure the advisor names keeps its reason; a file in the way is a refusal.
    for raised, error in (
        (
            engine.Failed("no_checked_kernels", "only handwritten kernels"),
            {
                "type": "failed",
                "reason": "no_checked_kernels",
                "message": "only handwritten kernels",
            },
        ),
        (
            FileExistsError("x.yaml already exists"),
            {"type": "refused", "reason": "file_exists", "message": "x.yaml already exists"},
        ),
    ):

        def stops(job, raised=raised):
            raise raised

        assert first.start("analytical", stops, wait=5).describe()["error"] == error


def test_a_listener_that_fails_is_dropped_and_the_job_goes_on(tmp_path):
    heard = []

    def gone(message, count):
        heard.append(message)
        raise BrokenPipeError("the client went away")

    def talks(job):
        job.progress("one")
        job.progress("two")
        return {"outcome": "built"}

    job = jobs.Jobs(tmp_path).start("library", talks, wait=30, listener=gone)
    job.detach(gone)  # as the tool does when its request ends; the listener is gone already
    job = job.describe()
    assert job["state"] == "succeeded" and heard == ["one"]
    assert [item["message"] for item in job["progress"]] == ["one", "two"]


def test_a_server_runs_four_jobs_at_once_and_remembers_sixty_four_finished(tmp_path, monkeypatch):
    server = ready(tmp_path, logic_root=str(tmp_path))

    def poll(identifier):
        return server.handle(call(1, "kintsugi_job", {"job_id": identifier, "wait_seconds": 60}))

    # With 64 finished jobs the first can still be polled. The 65th pushes it out; its record
    # stays on disk.
    finished = [
        server.jobs.start("analytical", lambda job: {"outcome": "built"}, wait=30)
        for _ in range(64)
    ]
    assert payload(poll(finished[0].id))["state"] == "succeeded"
    server.jobs.start("analytical", lambda job: {"outcome": "built"}, wait=30)
    forgotten = poll(finished[0].id)
    assert forgotten["result"]["isError"] is True
    assert payload(forgotten)["error"].startswith(f"ValueError: unknown job '{finished[0].id}'")
    assert (finished[0].directory / "job.json").is_file()
    assert payload(poll(finished[1].id))["state"] == "succeeded"
    # Four jobs run at once. A fifth is refused, with what to do, and leaves nothing behind.
    release = threading.Event()
    monkeypatch.setattr(
        engine, "analytical", lambda *a, **k: release.wait(60) and {"outcome": "built"}
    )
    request = {"description": "fp16 NN gfx942 64x64x64 cpu only", "wait_seconds": 0}
    try:
        running = [
            payload(server.handle(call(2, "kintsugi_optimize_gemm", request))) for _ in range(4)
        ]
        assert [job["state"] for job in running] == ["running"] * 4
        known = set(server.jobs.jobs)
        refused = server.handle(call(3, "kintsugi_optimize_gemm", request))
        assert refused["result"]["isError"] is True
        busy = "RuntimeError: 4 jobs are already running; poll them with kintsugi_job and retry"
        assert payload(refused) == {"error": busy}
        assert set(server.jobs.jobs) == known
    finally:
        release.set()  # a failed check leaves no job waiting to write into this directory
    assert [payload(poll(job["job_id"]))["state"] for job in running] == ["succeeded"] * 4
    again = payload(
        server.handle(call(4, "kintsugi_optimize_gemm", dict(request, wait_seconds=60)))
    )
    assert again["state"] == "succeeded"


def test_a_failed_job_is_a_tool_error(tmp_path, monkeypatch):
    server = ready(tmp_path, logic_root=str(tmp_path))
    from ..advisor import engine as advisor_engine

    monkeypatch.setattr(
        advisor_engine,
        "analytical",
        lambda *a, **k: {
            "outcome": "failed",
            "loader_check": {"status": "refused", "detail": "no"},
        },
    )
    reply = server.handle(
        call(1, "kintsugi_optimize_gemm", {"description": "fp16 NN gfx942 64x64x64 cpu only"})
    )
    assert reply["result"]["isError"] is True and payload(reply)["state"] == "failed"


def test_a_server_without_a_logic_tree_says_so_in_every_tool(tmp_path, monkeypatch):
    isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    missing = tmp_path / "missing"
    server = ready(tmp_path / "work", logic_root=str(missing))
    said = f"No logic tree at {missing}. "
    found = payload(server.handle(call(1, "kintsugi_capabilities", {})))
    assert found["logic_tree"]["error"].startswith(said)
    assert found["note"] == "The logic tree has no readable logic file: no mode can run."
    assert not any(mode["available"] for mode in found["modes"].values())
    every = "Build a complete Origami library for all data types on gfx942, no GPU."
    parsed = payload(server.handle(call(2, "kintsugi_parse_request", {"description": every})))
    reason = parsed["data_types"]["error"]
    assert reason.startswith(said) and not parsed["ready"] and parsed["next_tool"] is None
    assert parsed["questions"] == [f"Kintsugi could not find the data types of gfx942: {reason}"]
    looked = server.handle(call(3, "kintsugi_find_logic", {"description": "fp16 on gfx942"}))
    assert looked["result"]["isError"] is True
    assert payload(looked)["error"].startswith(f"ValueError: {said}")
    sized = {"description": "fp16 NN gfx942 64x64x64 cpu only, roofline"}
    job = server.handle(call(4, "kintsugi_optimize_gemm", sized))
    assert job["result"]["isError"] is True and payload(job)["state"] == "failed"
    error = payload(job)["error"]
    assert (error["type"], error["reason"]) == ("ValueError", "error")
    assert error["message"].startswith(said)


def test_without_the_loader_a_file_is_written_and_reported_unchecked(tmp_path, root, monkeypatch):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    monkeypatch.setitem(sys.modules, "tensilelite.Kintsugi.logic_loader", None)  # not importable
    server = ready(tmp_path / "work", logic_root=str(root))
    found = payload(server.handle(call(1, "kintsugi_capabilities", {})))
    assert found["tensilelite_loader"]["available"] is False
    assert found["modes"]["analytical"]["available"] is True
    assert "their loader_check says 'unchecked'" in found["note"]
    shipped = corpus.read_logic(root / BIAS)["ExactLogic"][0][0]
    m, n, batch, k = shipped[:4]
    tuned = dict(m=m, n=n, k=k, batch=batch)
    narrow = dict(tuned, m=4)  # below the read vector width of every candidate kernel
    asked = {"arch": "gfx942", "a_type": "bf16", "bias": True, "backend": "roofline"}

    def choose(identifier, sizes):
        arguments = dict(asked, mode="analytical", problems=sizes, wait_seconds=120)
        job = payload(server.handle(call(identifier, "kintsugi_optimize_gemm", arguments)))
        assert job["state"] == "succeeded", job
        return job["result"], corpus.read_logic(job["result"]["logic_file"])

    result, written = choose(2, [tuned])
    assert (
        result["outcome"] == "written_not_loaded"
        and result["loader_check"]["status"] == "unchecked"
    )
    assert "not importable here" in result["loader_check"]["detail"]
    assert len(written["Solutions"]) == 1 and written["LibraryType"] == "Equality"
    # The written row has the form of the family's rows, leading dimensions included.
    assert [key for key, _ in written["ExactLogic"]] == [shipped]
    # A size no candidate kernel admits is named; the file holds the rest and is partial.
    result, written = choose(3, [tuned, narrow])
    assert result["outcome"] == "partial" and [key for key, _ in written["ExactLogic"]] == [shipped]
    unserved = {
        "problem": narrow,
        "kernel": None,
        "reason": "no candidate kernel serves this size",
    }
    assert result["sizes"][1] == unserved and result["sizes"][0]["kernel"]
    assert result["unscored"]["LeadingFree0SizesGreaterOrEqual 8"] == 2


def test_a_file_that_computes_in_other_types_than_it_stores_serves_no_request(
    tmp_path, monkeypatch
):
    isolate_cache(monkeypatch, tmp_path)
    tree = make_root(tmp_path / "logic", files=(CONVERTED,))
    server = ready(tmp_path / "work", logic_root=str(tree))
    stored = {"arch": "gfx1150", "a_type": "int4", "b_type": "fp16"}
    difference = "matrix arithmetic in H/H, not the storage types"
    found = payload(server.handle(call(1, "kintsugi_find_logic", stored)))
    assert found["exact"] == 0 and found["candidate_logic_files"] == []
    assert [(item["logic_file"], item["differences"]) for item in found["matches"]] == [
        (CONVERTED, [difference])
    ]
    # Without candidate kernels ranking asks, and a job that would write a file ends with the
    # same question.
    nearest = (
        "No shipped logic file of gfx1150 has this problem type. The nearest differ in: "
        f"{CONVERTED} ({difference}). Change the request to one of them, or tune the new problem "
        "type with TensileLite first."
    )
    sized = dict(stored, problems=["64x64x64"], backend="roofline")
    ranked = payload(server.handle(call(2, "kintsugi_rank_kernels", sized)))
    assert ranked == {"needs_input": [nearest]}
    job = server.handle(call(3, "kintsugi_optimize_gemm", dict(sized, mode="analytical")))
    assert job["result"]["isError"] is True
    error = payload(job)["error"]
    assert (error["reason"], error["questions"]) == ("needs_input", [nearest])
    assert [item["logic_file"] for item in error["nearest_logic"]] == [CONVERTED]


def test_a_logic_tree_serves_its_readable_files_to_the_devices_they_are_tuned_for(
    tmp_path, monkeypatch
):
    isolate_cache(monkeypatch, tmp_path)
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    tree = make_root(tmp_path / "logic", files=(BBS_TN, LISTED))
    (tree / "notes.txt").write_text("not a logic file", encoding="utf-8")
    # A file whose header is no YAML is counted, and serves no request.
    damaged = tree / Path(BBS_TN).parent / "damaged.yaml"
    damaged.write_text("ProblemType: [1, 2\nSolutions:\n", encoding="utf-8")
    server = ready(tmp_path / "work", logic_root=str(tree))
    found = payload(server.handle(call(1, "kintsugi_capabilities", {})))["logic_tree"]
    assert (found["files"], found["unreadable_files"]) == (2, 1)
    assert found["architectures"] == {"gfx1201": 1, "gfx950": 1}
    # A file in the list layout is read as one in the dict layout is.
    older = {"arch": "gfx1201", "a_type": "fp16"}
    (listed,) = payload(server.handle(call(2, "kintsugi_find_logic", older)))["matches"]
    assert listed["logic_file"] == LISTED and listed["problem_type"]["activation"] is True
    # The file is tuned for 256 compute units. It serves that device and a request that names
    # no count, not a device of another count.
    asked = {"arch": "gfx950", "a_type": "bf16", "transpose": "TN"}
    for units, files in ((None, [BBS_TN]), (256, [BBS_TN]), (304, [])):
        arguments = asked if units is None else dict(asked, compute_units=units)
        logic = payload(server.handle(call(2, "kintsugi_find_logic", arguments)))
        assert [item["logic_file"] for item in logic["matches"]] == files
        assert logic["exact"] == len(files)
    # A tree past the bound on what one scan reads is refused as a whole.
    monkeypatch.setattr(corpus, "MAX_FILES", 1)
    refused = payload(server.handle(call(3, "kintsugi_capabilities", {})))["logic_tree"]
    assert refused == {"error": f"The logic tree {tree.resolve()} holds more than 1 YAML files"}


def test_a_library_build_writes_into_the_directory_the_caller_names(tmp_path, monkeypatch):
    seen = []

    def build(request, directory, **options):
        seen.append((directory, directory.is_dir()))
        return {"outcome": "built"}

    monkeypatch.setattr(engine, "build_library", build)  # stands for the build itself
    work = tmp_path / "work"
    (tmp_path / "logic").mkdir()
    server = ready(work, logic_root=str(tmp_path / "logic"))
    arguments = {"description": LIBRARY_REQUEST, "output_dir": "library", "wait_seconds": 60}
    job = payload(server.handle(call(1, "kintsugi_build_library", arguments)))
    assert job["state"] == "succeeded" and seen == [((work / "library").resolve(), True)]
    assert Path(job["directory"]).parent == work  # the job's record stays in its own directory
    # A zero-shot build takes the same argument.
    fakes.install(monkeypatch)
    free = Server(tmp_path / "free", library_free=True)
    built = free.handlers.call("kintsugi_build_library", dict(arguments, description=EVERY_TYPE))
    out = (tmp_path / "free" / "library").resolve()
    assert Path(built["result"]["out_dir"]) == out and (out / "zero-shot-job.json").is_file()


def test_progress_ends_with_the_request_and_end_of_input_stops_jobs(tmp_path, monkeypatch):
    server = ready(tmp_path, logic_root=str(tmp_path))
    output = io.BytesIO()
    server.output = output
    running = []

    def slow(request, directory, progress=None, **options):
        progress("started")
        while True:  # runs until the server cancels it
            time.sleep(0.05)
            progress("still working")

    def keep(kind, function, **options):
        job = original(kind, function, **options)
        running.append(job)
        return job

    original = server.jobs.start
    monkeypatch.setattr(server.jobs, "start", keep)
    monkeypatch.setattr(engine, "build_library", slow)
    reply = server.handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "kintsugi_build_library",
                "arguments": {"description": LIBRARY_REQUEST, "wait_seconds": 0.3},
                "_meta": {"progressToken": 7},
            },
        }
    )
    assert payload(reply)["state"] == "running"
    job = running[0]
    assert job.listeners == []  # progress belonged to the request, which has ended
    sent = output.getvalue()
    assert b'"progressToken": 7' in sent or b'"progressToken":7' in sent
    time.sleep(0.3)
    assert output.getvalue() == sent
    server.serve(io.BytesIO(b""), io.BytesIO())  # end of input cancels running jobs
    assert job.done.wait(30) and job.describe()["error"]["reason"] == "cancelled"


# --- the three modes, end to end over stdio -------------------------------------------------


class Client:
    """A minimal MCP client of a server process, with deadlines on every read."""

    def __init__(self, *arguments, cwd, env, timeout=120):
        self.process = subprocess.Popen(
            [sys.executable, "-B", "-m", "kintsugi.mcp", *map(str, arguments)],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.next = 0
        self.timeout = timeout
        self.lines = queue.Queue()
        self.stderr = []
        self.notifications = []
        threading.Thread(
            target=self._pump, args=(self.process.stdout, self.lines), daemon=True
        ).start()
        threading.Thread(target=self._drain, daemon=True).start()

    @staticmethod
    def _pump(stream, sink):
        for line in iter(stream.readline, b""):
            sink.put(line)
        sink.put(None)

    def _drain(self):
        for line in iter(self.process.stderr.readline, b""):
            self.stderr.append(line.decode("utf-8", errors="replace"))

    def send(self, item):
        self.process.stdin.write((json.dumps(item) + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def request(self, method, params=None):
        self.next += 1
        self.send(message(self.next, method, params))
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                raise AssertionError(f"no reply to {method} in {self.timeout} s") from None
            assert line, "".join(self.stderr)[-2000:]
            reply = json.loads(line)  # every byte on stdout is a protocol message
            if "id" not in reply:
                assert reply["method"] == "notifications/progress", reply
                self.notifications.append(reply)
                continue
            assert reply["id"] == self.next, f"unexpected reply {reply}"
            return reply

    def tool(self, name, **arguments):
        return payload(self.request("tools/call", {"name": name, "arguments": arguments}))

    def until_done(self, job, timeout=300):
        deadline = time.monotonic() + timeout
        while job.get("state") == "running" and time.monotonic() < deadline:
            job = self.tool("kintsugi_job", job_id=job["job_id"], wait_seconds=10)
        return job

    def close(self):
        self.process.stdin.close()
        code = self.process.wait(timeout=60)
        self.process.stdout.close()
        self.process.stderr.close()
        return code


@needs_generator
def test_a_library_for_every_data_type_needs_no_type_question(tmp_path, root, monkeypatch):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    server = ready(tmp_path / "work", logic_root=str(root))
    text = "Build me a complete Origami library for all data types on gfx942, without any GPU."
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", {"description": text})))
    assert parsed["ready"] and parsed["all_types"] and not parsed["questions"]
    assert parsed["next_tool"] == "kintsugi_build_library"
    assert parsed["data_types"]["served"] == ["fp16", "bf16"]
    assert any(item["type"] == "fp32" for item in parsed["data_types"]["not_served"])
    started = payload(
        server.handle(
            call(2, "kintsugi_build_library", {"description": text, "time_budget_s": 120})
        )
    )
    status = started
    deadline = time.monotonic() + 240
    while status["state"] == "running" and time.monotonic() < deadline:
        status = payload(
            server.handle(call(3, "kintsugi_job", {"job_id": started["job_id"], "wait_seconds": 5}))
        )
    assert status["state"] == "succeeded", status
    result = status["result"]
    assert result["kind"] == "library-set" and result["outcome"] == "built"
    assert [row["type"] for row in result["data_types"]] == ["fp16", "bf16"]
    assert all(
        row["loader_check"] == "accepted" and row["kernels"] > 0 for row in result["data_types"]
    )
    # The structured field does the same; a type named beside it is a question.
    structured = payload(
        server.handle(
            call(
                4,
                "kintsugi_build_library",
                {"arch": "gfx942", "all_types": True, "a_type": "fp16"},
            )
        )
    )
    assert "fp16 and all data types" in structured["needs_input"][0]
    one_type = payload(
        server.handle(
            call(
                5,
                "kintsugi_optimize_gemm",
                {"description": text + " 64x64x64", "mode": "analytical"},
            )
        )
    )
    assert any("applies to a library build" in q for q in one_type["needs_input"])


def test_parsing_never_recommends_a_build_no_data_type_can_serve(tmp_path, root):
    server = ready(tmp_path / "work", logic_root=str(root))
    arguments = {
        "description": "Build a complete Origami library for all data types on gfx942, no GPU.",
        "d_type": "fp6",
    }
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", arguments)))
    assert parsed["all_types"] and parsed["data_types"]["served"] == []
    assert not parsed["ready"] and parsed["next_tool"] is None
    assert parsed["questions"][0].startswith("No data type has checked candidate kernels")
    assert "fp16:" in parsed["questions"][0]
    # The build says the same instead of starting a job that cannot succeed.
    built = payload(server.handle(call(2, "kintsugi_build_library", arguments)))
    assert built["needs_input"] == parsed["questions"]


@pytest.mark.parametrize("setting, value", [("variants", "all"), ("required_settings", {})])
def test_a_library_free_server_takes_build_settings_with_a_library_request_only(
    tmp_path, setting, value
):
    server = ready(tmp_path, library_free=True)
    arguments = {"description": "fp16 on gfx1201, 64x64x64", "mode": "analytical", setting: value}
    reply = server.handle(call(1, "kintsugi_parse_request", arguments))
    said = f"{setting} needs a library request on a server that reads no existing logic"
    assert reply["error"] == {"code": INVALID_PARAMS, "message": said}


def unanswered(*arguments, **options):
    """Stands for the generator or the scorer when it cannot answer for the target."""
    raise coverage.CoverageError("no toolchain")


UNMET = "Kintsugi cannot satisfy {} on gfx1201. {}. Change the request?"


@pytest.mark.parametrize(
    "stated, module, name, question",
    [
        (
            {},
            driver,
            "served_types",
            "Kintsugi cannot list the data types of gfx1201: no toolchain",
        ),
        (
            {"scale_ab": True},
            coverage,
            "buildable",
            UNMET.format("scale_ab=True", "The build cannot list its variants (no toolchain)"),
        ),
        (
            {"variants": "all"},
            coverage,
            "buildable",
            UNMET.format("variants=all", "The build cannot list its variants (no toolchain)"),
        ),
        (
            {"mx": True},
            coverage,
            "mx_matrix",
            UNMET.format("mx=True", "The build cannot list its MX cases (no toolchain)"),
        ),
        (
            {"batch": 8},
            shapes,
            "domain",
            UNMET.format(
                "batch=8",
                "A (the build cannot report the batch range it samples for a (no toolchain))",
            ),
        ),
    ],
    ids=["types", "field-variants", "named-variants", "mx-cases", "batch-range"],
)
def test_a_library_free_server_asks_when_it_cannot_check_what_a_request_states(
    tmp_path, monkeypatch, stated, module, name, question
):
    """A field the build could not be held to is a question at parse and at build, not a job."""
    fakes.install(monkeypatch)
    monkeypatch.setattr(module, name, unanswered)
    server = ready(tmp_path, library_free=True)
    arguments = dict(stated, description=EVERY_TYPE)
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", arguments)))
    assert (parsed["ready"], parsed["next_tool"], parsed["questions"]) == (False, None, [question])
    built = payload(server.handle(call(2, "kintsugi_build_library", arguments)))
    assert built["needs_input"] == [question] and server.jobs.jobs == {}


@pytest.mark.parametrize(
    "words, read, asked",
    [
        (
            "--transA T --transB N",
            {"problem_type.trans_a": True, "problem_type.trans_b": False},
            None,
        ),
        ("transpose=tn", {"problem_type.trans_a": True, "problem_type.trans_b": False}, None),
        ("--batch_count 8", {"batch": 8}, None),
        ("--GroupedGemm today", {"problem_fields.grouped_gemm": True}, None),
        (
            "transpose=XY",
            {"problem_type.trans_a": None},
            "Could not read transpose=XY in the description. Give transpose as a structured "
            "field?",
        ),
        (
            "with fp16 inputs and bf16 inputs",
            {"problem_type.a": "H"},
            "The description gives two values for a_type. Which type?",
        ),
    ],
    ids=["bench-layout", "assigned-layout", "bench-batch", "bare-key", "unread", "two-types"],
)
def test_a_zero_shot_description_states_fields_as_bench_options_and_assignments(
    tmp_path, words, read, asked
):
    """Each is applied or gets a question. No target is named, so no type is looked up."""
    server = ready(tmp_path, library_free=True)
    arguments = {"description": f"an Origami library {words}"}
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", arguments)))
    for path, value in read.items():
        found = parsed
        for key in path.split("."):
            found = found[key]
        assert found == value, path
    assert not parsed["ready"] and (asked is None or asked in parsed["questions"])


@pytest.mark.timing
@needs_generator
def test_three_modes_end_to_end_over_stdio(tmp_path, root):
    environment = cpu_environment()
    environment["KINTSUGI_CACHE_DIR"] = str(tmp_path / "cache")
    environment["KINTSUGI_SCORER"] = str(tmp_path / "no-origami-score")  # CPU, built-in model only
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(UTILITIES), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    )
    work = tmp_path / "work"
    bench, sweep = fake_bench(tmp_path, [])
    client = Client(
        "--work-dir",
        work,
        "--logic-root",
        root,
        "--bench",
        bench,
        "--wait",
        "1",
        cwd=tmp_path,
        env=environment,
    )
    try:
        hello = client.request("initialize", HELLO)
        assert hello["result"]["serverInfo"]["name"] == "hipblaslt-kintsugi"
        client.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        capabilities = client.tool("kintsugi_capabilities")
        assert capabilities["tensilelite_loader"]["available"] is True
        assert capabilities["backends"]["auto"]["uses"] == "roofline"

        # Mode 3 builds a complete Origami library from plain English, within its budget, no GPU.
        parsed = client.tool("kintsugi_parse_request", description=LIBRARY_REQUEST)
        assert parsed["ready"] and parsed["mode"] == "library"
        started = payload(
            client.request(
                "tools/call",
                {
                    "name": "kintsugi_build_library",
                    "arguments": {"description": LIBRARY_REQUEST},
                    "_meta": {"progressToken": "build"},
                },
            )
        )
        built = client.until_done(started)
        assert client.notifications and all(
            item["params"]["progressToken"] == "build" for item in client.notifications
        )
        assert built["state"] == "succeeded", built
        library = built["result"]
        assert library["target_met"] and library["budget"]["within_budget"]
        assert library["coverage"]["all_sizes_at_target"] and library["outcome"] == "built"
        assert library["loader_check"]["status"] == "accepted"
        assert library["backend"]["name"] == "roofline" and library["evidence"] == "analytical"
        assert Path(library["logic_file"]).is_relative_to(work)
        assert corpus.read_logic(library["logic_file"])["LibraryType"] == "Prediction"

        # Mode 2, CPU only with sizes given, writes a valid Equality YAML and runs nothing on a GPU.
        analytical = client.until_done(
            client.tool(
                "kintsugi_optimize_gemm",
                description="fp16 NN on gfx942 for 4096x4096x1024 and 512x512x8192, cpu only",
                output_dir="analytical",
            )
        )
        assert analytical["state"] == "succeeded", analytical
        result = analytical["result"]
        assert result["kind"] == "analytical" and result["loader_check"]["status"] == "accepted"
        assert Path(result["logic_file"]).parent == work / "analytical"
        assert [size["problem"]["k"] for size in result["sizes"]] == [1024, 8192]

        # Under GPU masks the server refuses mode 1 and runs nothing (see the in-process
        # test below for mode 1 against a stand-in bench).
        refused = client.until_done(
            client.tool(
                "kintsugi_optimize_gemm",
                mode="gpu",
                arch="gfx942",
                a_type="fp16",
                transpose="NN",
                problems=[{"m": 640, "n": 480, "k": 320}],
            )
        )
        assert refused["state"] == "failed" and refused["error"]["reason"] == "needs_input"
        assert "No GPU is visible" in refused["error"]["questions"][0]
        assert calls(sweep) == []
        # The list a client reads states the wait this server was started with.
        listed = client.request("tools/list")["result"]["tools"]
        starter = next(tool for tool in listed if tool["name"] == "kintsugi_build_library")
        waits = starter["inputSchema"]["properties"]["wait_seconds"]["description"]
        assert waits.endswith("(default 1)")
    finally:
        assert client.close() == 0


def test_the_cli_serves_mcp(tmp_path):
    environment = cpu_environment()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(UTILITIES), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    )
    process = subprocess.run(
        [sys.executable, "-B", "-m", "kintsugi", "mcp", "--work-dir", str(tmp_path)],
        input=(json.dumps(message(1, "ping")) + "\n").encode("utf-8"),
        capture_output=True,
        cwd=tmp_path,
        env=environment,
        timeout=60,
    )
    assert process.returncode == 0
    assert json.loads(process.stdout) == {"jsonrpc": "2.0", "id": 1, "result": {}}


@needs_generator
def test_gpu_mode_end_to_end_through_the_server(tmp_path, root, monkeypatch):
    """Mode 1 through the MCP handlers, against a stand-in bench and stubbed GPU discovery."""
    fake_gpu(monkeypatch, tmp_path)
    request = from_arguments(
        {"arch": "gfx942", "a_type": "fp16", "transpose": "NN", "problems": ["64x64x64"]}
    )
    kernel = engine.context(request, root).kernels[2]
    bench, sweep = fake_bench(
        tmp_path, [{"index": 4, "uid": kernel.solution["SolutionUID"], "us": 7.5}]
    )
    server = ready(tmp_path / "work", logic_root=str(root), bench=str(bench))
    measured = payload(
        server.handle(
            call(
                1,
                "kintsugi_optimize_gemm",
                {
                    "description": "most optimized fp16 NN kernel on gfx942, I have the GPU",
                    "problems": [{"m": 640, "n": 480, "k": 320}],
                    "devices": "0",
                    "wait_seconds": 120,
                },
            )
        )
    )
    assert measured["state"] == "succeeded", measured
    result = measured["result"]
    assert result["evidence"] == "measured" and result["backend"]["name"] == "gpu"
    assert result["sizes"][0]["chosen"]["kernel"] == kernel.name
    assert result["sizes"][0]["chosen"]["measured_us"] == 7.5
    assert result["loader_check"]["status"] == "accepted" and result["outcome"] == "built"
    assert len(calls(sweep)) == 1


def test_gpu_mode_times_the_epilogue_and_names_a_faster_kernel_outside_the_pool(
    tmp_path, root, monkeypatch
):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    fake_gpu(monkeypatch, tmp_path)
    logic = corpus.read_logic(root / BIAS)
    (m, n, batch, k, *_), (slot, _) = logic["ExactLogic"][0]
    uid = logic["Solutions"][slot]["SolutionUID"]
    # The second record is of a kernel that no logic file of the family holds.
    records = [{"index": 4, "uid": uid, "us": 9.5}, {"index": 9, "us": 3.0}]
    bench, sweep = fake_bench(tmp_path, records)
    server = ready(tmp_path / "work", logic_root=str(root), bench=str(bench))
    arguments = {
        "description": "bf16 NN with bias on gfx942, I have the GPU",
        "problems": [dict(m=m, n=n, k=k, batch=batch)],
        "devices": "0",
        "wait_seconds": 120,
    }
    measured = payload(server.handle(call(1, "kintsugi_optimize_gemm", arguments)))
    assert measured["state"] == "succeeded", measured
    (size,) = measured["result"]["sizes"]
    assert size["chosen"]["solution_uid"] == uid and size["chosen"]["measured_us"] == 9.5
    assert size["fastest_installed"]["index"] == 9
    assert "not a generator-checked kernel of this problem type's logic files" in size["note"]
    # The size is an exact row of the shipped file, whose edits a plain GEMM run cannot time.
    edits = size["runtime_edits"]
    assert edits["exact_row"] == 0 and Path(edits["logic_file"]).name == Path(BIAS).name
    assert edits["skipped"].startswith("kintsugi run times the plain GEMM of a row")
    (argv,) = calls(sweep)
    epilogue = argv[argv.index("--c_equal_d") + 1 : argv.index("--workspace")]
    assert epilogue == ["--bias_vector", "--bias_source", "d"]


def test_the_sweep_keeps_the_records_of_this_size_timed_on_this_device(tmp_path):
    """A record of another device, without a GPU timing or cut short never wins, however fast."""
    unusable = [
        {"index": 3, "us": 1.0, "cus": 100},
        {"index": 4, "us": 1.0, "timing": None},
        {"index": 5, "us": 0},
        {"index": 6, "us": 1.0, "timing": {"us": 1.0, "use_gpu_timer": False, "status": "stable"}},
        {"line": '{"schema": "hipblaslt-bench/1", "status": "ok"'},  # the line ends here
    ]
    usable = [
        {"index": 1, "uid": "0uSlower", "us": 9.0},
        {"index": 2, "uid": "0uFaster", "us": 7.0},
    ]
    blank = [{"line": ""}]  # an empty line is no record
    bench, _ = fake_bench(tmp_path, usable + blank + unusable)
    size = dict(m=64, n=32, k=16, batch=2)
    found = gpu.sweep(str(bench), BIASED, GemmSpec(), size, arch="gfx942", compute_units=304)
    assert [record["solution"]["uid"] for record in found["ok"]] == ["0uFaster", "0uSlower"]
    assert found["rejected"] == {
        "device has 100 CUs, the logic targets 304": 1,
        "no timing": 1,
        "no positive timing": 1,
        "not timed with the GPU timer": 1,
        "unknown record schema": 1,
    }
    assert (found["records"], found["failed"]) == (7, 5)


PLAIN = (
    "-m 64 -n 32 -k 16 --batch_count 2 --transA N --transB N --a_type bf16_r --b_type bf16_r "
    "--c_type bf16_r --d_type bf16_r --compute_type f32_r --alpha 1 --beta 0 --c_equal_d"
)


@pytest.mark.parametrize(
    "stored, asked, options",
    [
        ({}, {}, "--bias_vector --bias_source d"),
        ({"BiasSrc": "A"}, {}, "--bias_vector --bias_source a"),
        ({}, {"bias_source": "b"}, "--bias_vector --bias_source b"),
        ({"UseBias": 0, "Activation": True}, {"activation_type": "gelu"}, "--activation_type gelu"),
        ({"UseBias": 0, "UseE": True, "Gradient": True}, {}, "--use_e --gradient"),
        (
            {"UseBias": 0, "UseScaleAB": "Vector", "UseScaleAlphaVec": 1},
            {},
            "--scaleA 2 --scaleB 2 --scaleAlpha_vector",
        ),
    ],
    ids=["bias", "bias-from-a", "bias-as-asked", "activation", "aux-gradient", "scaling"],
)
def test_the_sweep_states_the_epilogue_its_logic_file_is_written_for(stored, asked, options):
    size = dict(m=64, n=32, k=16, batch=2)
    arguments = gpu.problem_arguments(dict(BIASED, **stored), GemmSpec(**asked), size)
    assert arguments == [*PLAIN.split(), *options.split()]


@pytest.mark.parametrize(
    "stored, error, said",
    [
        ({"Activation": True}, engine.NeedsInput, "Which activation should the GPU run time"),
        ({"UseScaleAB": "Block"}, ValueError, "cannot time UseScaleAB 'Block' here"),
        ({"BiasSrc": "E"}, ValueError, "cannot take its bias from 'e'"),
        ({"DataTypeA": 24}, ValueError, "hipblaslt-bench cannot describe this problem type"),
    ],
    ids=["activation", "block-scaling", "bias-source", "int4"],
)
def test_the_sweep_asks_or_refuses_where_the_bench_cannot_be_told(stored, error, said):
    size = dict(m=64, n=32, k=16, batch=2)
    with pytest.raises(error, match=said) as refused:
        gpu.problem_arguments(dict(BIASED, **stored), GemmSpec(), size)
    assert type(refused.value) is error  # a question is not a refusal


def test_each_wait_description_states_the_default_its_tool_uses():
    """Polling a job waits 0 s by default; only the tools that start a job wait for the server's
    --wait (50 s). A client reads these descriptions to decide how to call."""
    waits = {tool["name"]: tool["inputSchema"]["properties"].get("wait_seconds") for tool in TOOLS}
    assert "(default 0)" in waits["kintsugi_job"]["description"]
    starters = [name for name, wait in waits.items() if wait and name != "kintsugi_job"]
    assert starters
    for name in starters:
        assert "(default 50)" in waits[name]["description"]


def test_tools_list_states_the_wait_the_server_was_started_with(tmp_path, monkeypatch):
    """With --wait 3 the job-starting tools advertise 3 s in tools/list; polling stays at 0."""
    for name in [name for name in os.environ if name.startswith("KINTSUGI_")]:
        monkeypatch.delenv(name)  # the options default to the caller's settings
    assert server_arguments(["--wait", "3"]).wait == 3.0
    server = ready(tmp_path, default_wait=3.0)
    assert server.default_wait == 3.0
    tools = server.handle(message(1, "tools/list"))["result"]["tools"]
    waits = {tool["name"]: tool["inputSchema"]["properties"].get("wait_seconds") for tool in tools}
    assert "(default 0)" in waits["kintsugi_job"]["description"]
    starters = [name for name, wait in waits.items() if wait and name != "kintsugi_job"]
    assert sorted(starters) == ["kintsugi_build_library", "kintsugi_optimize_gemm"]
    for name in starters:
        assert "(default 3)" in waits[name]["description"]
        assert "(default 50)" not in waits[name]["description"]
    # The module-level schemas are unchanged.
    for tool in TOOLS:
        wait = tool["inputSchema"]["properties"].get("wait_seconds")
        if wait and tool["name"] != "kintsugi_job":
            assert "(default 50)" in wait["description"]


# --- the names a reply shows, and the names no call may use ---------------------------------


def test_every_mode_and_backend_says_what_it_does(tmp_path, root, monkeypatch):
    """No name is reported alone. A mode and a backend come with what they do, and a mode that
    is off with what it needs."""
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    reading = ready(tmp_path / "reading", logic_root=str(root))
    found = payload(reading.handle(call(1, "kintsugi_capabilities", {})))
    assert found["no_existing_logic"] is False and "no_existing_logic" not in found["logic_tree"]
    assert {name: mode["does"] for name, mode in found["modes"].items()} == mcp_tools.MODES
    assert {name: b["does"] for name, b in found["backends"].items()} == mcp_tools.BACKENDS
    assert set(found["modes"]["gpu"]) >= {"kernel_timing", "runtime_edits"}
    for name, mode in found["modes"].items():  # only a mode that is off states what it needs
        assert ("needs" in mode) is (not mode["available"]), name
    unread = ready(tmp_path / "unread", library_free=True)
    found = payload(unread.handle(call(1, "kintsugi_capabilities", {})))
    assert found["no_existing_logic"] is True and found["logic_tree"]["no_existing_logic"] is True
    assert "library_free" not in found and "library_free" not in found["logic_tree"]
    for name in ("gpu", "analytical"):
        mode = found["modes"][name]
        assert mode["available"] is False and mode["does"] == mcp_tools.MODES[name]
        assert mode["needs"].startswith("the logic tree") and "--no-existing-logic" in mode["needs"]
    assert {name: b["does"] for name, b in found["backends"].items()} == mcp_tools.BACKENDS
    library = found["modes"]["library"]
    assert library["does"].startswith(mcp_tools.MODES["library"])
    assert library["does"].endswith(mcp_tools.ZERO_SHOT)
    assert library["origami_ranking"] == {} and "zero_shot_native" not in library
    settings = library["required_settings"]
    assert set(settings) == {"server_default", "kernel_parameters", "epilogue"}
    assert settings["server_default"] == {"kernel_parameters": {}, "epilogue": []}


# Names the MCP surface does not have, each with the tool a caller of that name would want.
# None is served. A tool by such a name is unknown, and an argument, a setting or a value is
# refused by the schema.
FORMER_TOOLS = {
    "kintsugi_type_coverage": "kintsugi_problem_type_support",
    "kintsugi_challenge_sizes": "kintsugi_evaluation_sizes",
    "kintsugi_promotion_check": "kintsugi_acceptance_check",
}
# What each of these tools says of a call without arguments.
NO_ARGUMENTS = {
    "kintsugi_problem_type_support": "give arch, job_id or both",
    "kintsugi_evaluation_sizes": "arguments.job_id is required",
    "kintsugi_acceptance_check": "arguments.job_id is required",
}


def test_a_former_tool_name_is_an_unknown_tool(tmp_path):
    server = ready(tmp_path)
    listed = {tool["name"] for tool in server.handle(message(1, "tools/list"))["result"]["tools"]}
    assert listed == {tool["name"] for tool in TOOLS} and not listed & set(FORMER_TOOLS)
    assert set(FORMER_TOOLS.values()) <= listed
    for former, name in FORMER_TOOLS.items():
        by_former, by_name = (server.handle(call(2, tool, {})) for tool in (former, name))
        # The name that is no tool is refused as any unknown name is, over the protocol and in
        # a direct call.
        assert by_former["error"]["code"] == INVALID_PARAMS
        assert by_former["error"]["message"] == f"Unknown tool: {former!r}"
        with pytest.raises(KeyError) as no_tool:
            server.handlers.call(former, {})
        assert no_tool.value.args == (former,)
        # The tool itself refuses the same call for its arguments, alike over both.
        assert by_name["error"] == {"code": INVALID_PARAMS, "message": NO_ARGUMENTS[name]}, name
        with pytest.raises(mcp_tools.InvalidArguments) as direct:
            server.handlers.call(name, {})
        assert str(direct.value) == by_name["error"]["message"]
    unknown = server.handle(call(3, "kintsugi_no_such_tool", {}))
    assert unknown["error"]["code"] == INVALID_PARAMS
    assert unknown["error"]["message"] == "Unknown tool: 'kintsugi_no_such_tool'"


@pytest.mark.parametrize(
    "arguments, said",
    [
        ({"always_on": {}}, "arguments.always_on is not a known field"),
        ({"basis": "roofline"}, "arguments.basis is not a known field"),
        (
            {"required_settings": {"in_process": {}}},
            "arguments.required_settings.in_process is not a known field",
        ),
        (
            {"required_settings": {"post_selection": []}},
            "arguments.required_settings.post_selection is not a known field",
        ),
        (
            {"efficiency_reference": "pool"},
            "arguments.efficiency_reference must be one of best_kernel, roofline",
        ),
    ],
    ids=["always_on", "basis", "in_process", "post_selection", "pool"],
)
def test_a_former_argument_setting_or_value_is_refused(tmp_path, arguments, said):
    server = ready(tmp_path, library_free=True)
    asked = dict(arguments, description="an fp16 library on gfx1201")
    for identifier, tool in enumerate(("kintsugi_parse_request", "kintsugi_build_library"), 1):
        reply = server.handle(call(identifier, tool, asked))
        assert reply["error"] == {"code": INVALID_PARAMS, "message": said}, tool
    assert server.jobs.jobs == {}


@pytest.mark.parametrize(
    "arguments, said",
    [
        (
            {"always_on": {}, "required_settings": {}},
            "arguments.always_on is not a known field",
        ),
        (
            {"required_settings": {}, "always_on": {}},
            "arguments.always_on is not a known field",
        ),
        (
            {"required_settings": {"in_process": {}, "kernel_parameters": {}}},
            "arguments.required_settings.in_process is not a known field",
        ),
        (
            {"required_settings": {"kernel_parameters": {}, "in_process": {}}},
            "arguments.required_settings.in_process is not a known field",
        ),
        (
            {"required_settings": {"post_selection": [], "epilogue": []}},
            "arguments.required_settings.post_selection is not a known field",
        ),
        (
            {"required_settings": {"epilogue": [], "post_selection": []}},
            "arguments.required_settings.post_selection is not a known field",
        ),
        (
            {"basis": "pool", "efficiency_reference": "best_kernel"},
            "arguments.basis is not a known field",
        ),
        (
            {"efficiency_reference": "best_kernel", "basis": "pool"},
            "arguments.basis is not a known field",
        ),
    ],
    ids=["argument", "argument-reversed", "setting", "setting-reversed"]
    + ["epilogue", "epilogue-reversed", "reference", "reference-reversed"],
)
def test_a_value_under_both_of_its_names_is_refused(tmp_path, arguments, said):
    """The unknown name is not dropped for the current one beside it, in either order. The
    call is refused for it, over the protocol and in a direct call, and starts no job."""
    server = ready(tmp_path, library_free=True)
    asked = dict(arguments, description="an fp16 library on gfx1201")
    for identifier, tool in enumerate(("kintsugi_parse_request", "kintsugi_build_library"), 1):
        reply = server.handle(call(identifier, tool, asked))
        assert reply["error"] == {"code": INVALID_PARAMS, "message": said}, tool
        with pytest.raises(mcp_tools.InvalidArguments) as direct:
            server.handlers.call(tool, asked)
        assert str(direct.value) == said, tool
    assert server.jobs.jobs == {}


def test_the_schemas_hold_the_current_names_only():
    plan = mcp_tools.TOOL_SCHEMAS["kintsugi_evaluation_plan"]["properties"]
    assert "acceptance_criteria" in plan and "gates" not in plan
    for name in ("kintsugi_parse_request", "kintsugi_build_library"):
        properties = mcp_tools.TOOL_SCHEMAS[name]["properties"]
        assert "required_settings" in properties and "always_on" not in properties
        settings = properties["required_settings"]["properties"]
        assert set(settings) == {"kernel_parameters", "epilogue"}
        assert "basis" not in properties
        assert properties["efficiency_reference"]["enum"] == ["best_kernel", "roofline"]
    with pytest.raises(mcp_tools.InvalidArguments, match="arguments.gates is not a known field"):
        mcp_tools.check(
            mcp_tools.TOOL_SCHEMAS["kintsugi_evaluation_plan"], {"job_id": "library-1", "gates": {}}
        )


CRITERIA = {"criteria": {}}


@pytest.mark.parametrize(
    "arguments",
    [
        {"gates": CRITERIA},
        {"gates": {}},
        {"gates": CRITERIA, "acceptance_criteria": CRITERIA},
        {"acceptance_criteria": CRITERIA, "gates": CRITERIA},
    ],
    ids=["former", "former-empty", "both", "both-reversed"],
)
def test_the_evaluation_plan_refuses_the_former_name_of_its_criteria(tmp_path, arguments):
    """The dispatcher refuses it before the tool looks for the job, over the protocol and in a
    direct call, alone and beside the current name."""
    server = ready(tmp_path, library_free=True)
    asked = dict(arguments, job_id="library-1")
    said = "arguments.gates is not a known field"
    reply = server.handle(call(1, "kintsugi_evaluation_plan", asked))
    assert reply["error"] == {"code": INVALID_PARAMS, "message": said}
    with pytest.raises(mcp_tools.InvalidArguments) as direct:
        server.handlers.call("kintsugi_evaluation_plan", asked)
    assert str(direct.value) == said
    # By its current name alone the argument is taken. The tool is reached, and answers
    # about the job.
    taken = {"job_id": "library-1", "acceptance_criteria": CRITERIA}
    reply = server.handle(call(2, "kintsugi_evaluation_plan", taken))
    assert reply["error"]["code"] == INVALID_PARAMS
    assert reply["error"]["message"].startswith("unknown job 'library-1'")


def test_a_call_reaches_its_tool_with_the_arguments_as_given(tmp_path, monkeypatch):
    """Nothing is renamed or reworded on the way to a tool. A current name stays, and so does
    ``pool``, which is no value of the efficiency reference, wherever it is written."""
    server = ready(tmp_path, library_free=True)
    reached = []

    def tool(arguments, listener=None):
        reached.append(arguments)
        return {"reached": True}

    for name in ("parse_request", "build_library", "evaluation_plan"):
        monkeypatch.setattr(server.handlers, name, tool)
    settings = {"kernel_parameters": {"StreamK": 3}, "epilogue": ["UseBias"]}
    given = [
        ("kintsugi_build_library", {"description": "pool", "required_settings": settings}),
        ("kintsugi_parse_request", {"description": "pool", "efficiency_reference": "best_kernel"}),
        (
            "kintsugi_parse_request",
            {"description": "pool", "efficiency_reference": "roofline", "backend": "roofline"},
        ),
        ("kintsugi_evaluation_plan", {"job_id": "library-1", "acceptance_criteria": CRITERIA}),
    ]
    for count, (name, arguments) in enumerate(given, 1):
        # A copy is sent, so the tool must get an equal document, not the same one changed.
        reply = server.handle(call(count, name, json.loads(json.dumps(arguments))))
        assert payload(reply) == {"reached": True}, name
        assert len(reached) == 2 * count - 1 and reached[-1] == arguments, name
        assert server.handlers.call(name, json.loads(json.dumps(arguments))) == {"reached": True}
        assert len(reached) == 2 * count and reached[-1] == arguments, name
    # The same documents under names and a value the schemas do not have never reach the tool.
    asked = {"description": "pool"}
    earlier = {"in_process": {"StreamK": 3}, "post_selection": ["UseBias"]}
    unknown = "arguments.{} is not a known field".format
    former = [
        ("kintsugi_build_library", dict(asked, always_on=settings), unknown("always_on")),
        ("kintsugi_build_library", dict(asked, always_on=earlier), unknown("always_on")),
        (
            "kintsugi_build_library",
            dict(asked, required_settings=earlier),
            unknown("required_settings.in_process"),
        ),
        ("kintsugi_parse_request", dict(asked, basis="pool"), unknown("basis")),
        ("kintsugi_parse_request", dict(asked, basis="roofline"), unknown("basis")),
        (
            "kintsugi_parse_request",
            dict(asked, efficiency_reference="pool"),
            "arguments.efficiency_reference must be one of best_kernel, roofline",
        ),
        (
            "kintsugi_evaluation_plan",
            {"job_id": "library-1", "gates": CRITERIA},
            unknown("gates"),
        ),
    ]
    for name, arguments, said in former:
        refused = server.handle(call(9, name, arguments))
        assert refused["error"] == {"code": INVALID_PARAMS, "message": said}, name
        with pytest.raises(mcp_tools.InvalidArguments) as direct:
            server.handlers.call(name, arguments)
        assert str(direct.value) == said, name
    assert len(reached) == 2 * len(given)
    # Nor would one be renamed where a schema let it through. The tool gets every name and
    # value as it was written.
    monkeypatch.setitem(mcp_tools.TOOL_SCHEMAS, "kintsugi_parse_request", {"type": "object"})
    written = dict(asked, basis="pool", efficiency_reference="pool", backend="pool")
    written.update(always_on=earlier, gates=CRITERIA)
    reply = server.handle(call(10, "kintsugi_parse_request", json.loads(json.dumps(written))))
    assert payload(reply) == {"reached": True}
    assert len(reached) == 2 * len(given) + 1 and reached[-1] == written
    # The settings of a call, as it names them, are the ones a build carries.
    assert server.handlers._required_settings({"required_settings": settings}).as_dict() == settings


def test_the_efficiency_reference_is_taken_by_its_current_name_and_values_only(
    tmp_path, monkeypatch
):
    former, current = {"basis": "pool"}, {"efficiency_reference": "best_kernel"}
    unknown = {"code": INVALID_PARAMS, "message": "arguments.basis is not a known field"}
    server = ready(tmp_path)
    asked = {"description": "a bf16 NN library on gfx942"}

    def reply(identifier, **given):
        return server.handle(call(identifier, "kintsugi_parse_request", dict(asked, **given)))

    # A value given by the current name is the request's, and is stated.
    by_name = payload(reply(1, **current))
    assert by_name["efficiency_reference"] == "best_kernel" and "basis" not in by_name
    assert "efficiency_reference" in by_name["stated"] and "basis" not in by_name["stated"]
    roofline = payload(reply(2, efficiency_reference="roofline"))
    assert roofline["efficiency_reference"] == "roofline" and "basis" not in roofline
    assert "efficiency_reference" in roofline["stated"] and "basis" not in roofline["stated"]
    # Left out, it is the default, and is not stated.
    default = payload(reply(3))
    assert default["efficiency_reference"] == "best_kernel"
    assert "efficiency_reference" not in default["stated"] and "basis" not in default["stated"]
    # ``basis`` is refused, with either value, alone and beside the current name.
    assert reply(4, **former)["error"] == unknown
    assert reply(5, basis="roofline")["error"] == unknown
    assert reply(6, **former, **current)["error"] == unknown
    assert reply(7, **current, **former)["error"] == unknown
    # ``pool`` is not a value of the argument, nor of any other. It is refused where it is
    # written, and never read as another word.
    assert reply(8, efficiency_reference="pool")["error"] == {
        "code": INVALID_PARAMS,
        "message": "arguments.efficiency_reference must be one of best_kernel, roofline",
    }
    assert reply(9, backend="pool")["error"] == {
        "code": INVALID_PARAMS,
        "message": "arguments.backend must be one of auto, roofline, origami-analytical, "
        "formocast, gpu",
    }
    assert server.jobs.jobs == {}
    # A zero-shot build takes no efficiency reference. Its question names the argument, and
    # ``basis`` is refused there as well.
    fakes.install(monkeypatch)
    unread = Server(tmp_path / "unread", library_free=True)
    words = dict(current, description=EVERY_TYPE, mode="library")
    found = unread.handlers.call("kintsugi_parse_request", words)
    assert found["stated_but_unused"] == current and not found["ready"]
    assert any(q.startswith("Build without efficiency_reference?") for q in found["questions"])
    assert not any("basis" in question for question in found["questions"])
    with pytest.raises(mcp_tools.InvalidArguments) as refused:
        unread.handlers.call(
            "kintsugi_parse_request", dict(former, description=EVERY_TYPE, mode="library")
        )
    assert str(refused.value) == "arguments.basis is not a known field"


def test_the_verdict_line_prints_a_status_as_words():
    done = {"state": "succeeded", "result": {"verdict": {"status": "checks_passed", "reasons": []}}}
    assert _verdict_line(done) == "CHECKS PASSED"
    two = {"status": "two_words", "reasons": ["a", "b"]}
    failed = {"state": "checks_failed", "result": {"verdict": two}}
    assert _verdict_line(failed) == "TWO WORDS: a; b"
    assert _verdict_line({"state": "running", "result": {"verdict": two}}) is None


# A variable the server does not read, spelled in two parts. The guides' test takes every whole
# KINTSUGI_* string constant of the package for a variable the code reads.
FORMER_VARIABLE = "KINTSUGI_" + "LIBRARY_FREE"


@pytest.mark.parametrize(
    "environment, expected",
    [
        ({}, False),
        ({"KINTSUGI_NO_EXISTING_LOGIC": "1"}, True),
        ({"KINTSUGI_NO_EXISTING_LOGIC": "0"}, False),
        ({"KINTSUGI_NO_EXISTING_LOGIC": ""}, False),
        # The other variable is not read. Alone it asks for nothing.
        ({FORMER_VARIABLE: "1"}, False),
        ({FORMER_VARIABLE: "0"}, False),
        ({FORMER_VARIABLE: ""}, False),
        # With both set the variable decides, whatever the other one holds, and the server
        # starts.
        ({"KINTSUGI_NO_EXISTING_LOGIC": "0", FORMER_VARIABLE: "1"}, False),
        ({"KINTSUGI_NO_EXISTING_LOGIC": "1", FORMER_VARIABLE: "0"}, True),
        ({"KINTSUGI_NO_EXISTING_LOGIC": "1", FORMER_VARIABLE: "1"}, True),
        ({"KINTSUGI_NO_EXISTING_LOGIC": "", FORMER_VARIABLE: ""}, False),
    ],
    ids=["unset", "set", "zero", "empty", "former", "former-zero", "former-empty"]
    + ["both-off-on", "both-on-off", "both-on", "both-empty"],
)
def test_the_variable_decides_and_its_former_name_is_not_read(
    monkeypatch, capsys, environment, expected
):
    for name in ("KINTSUGI_NO_EXISTING_LOGIC", FORMER_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "-1")
    for name, value in environment.items():
        monkeypatch.setenv(name, value)
    assert server_arguments([]).no_existing_logic is expected
    # An option on the command line decides without the environment.
    assert server_arguments(["--no-existing-logic"]).no_existing_logic is True
    assert FORMER_VARIABLE not in capsys.readouterr().err


SETTINGS = '{"kernel_parameters": {"StreamK": 3}}'
FORMER_SETTINGS = '{"in_process": {"StreamK": 3}}'
# What ``always_on.parse`` says of a mapping it cannot take. The option says it of a document
# with any key that is no setting, such as an unknown name, a setting under two names or a
# misspelt one.
NOT_SETTINGS = "required_settings takes {'kernel_parameters': {...}, 'epilogue': [...]}"


@pytest.mark.parametrize(
    "given, said",
    [
        (["--library-free"], "unrecognized arguments: --library-free"),
        (
            ["--no-existing-logic", "--always-on", SETTINGS],
            f"unrecognized arguments: --always-on {SETTINGS}",
        ),
        (
            ["--no-existing-logic", "--required-settings", FORMER_SETTINGS],
            f"--required-settings: {NOT_SETTINGS}",
        ),
        # An unknown option beside the current one, in either order.
        (["--no-existing-logic", "--library-free"], "unrecognized arguments: --library-free"),
        (["--library-free", "--no-existing-logic"], "unrecognized arguments: --library-free"),
        (
            ["--no-existing-logic", "--required-settings", SETTINGS, "--always-on", SETTINGS],
            f"unrecognized arguments: --always-on {SETTINGS}",
        ),
        (
            ["--library-free", "--always-on", FORMER_SETTINGS, "--required-settings", SETTINGS],
            f"unrecognized arguments: --library-free --always-on {FORMER_SETTINGS}",
        ),
        # Both unknown options together, and the settings option without the other.
        (
            ["--library-free", "--always-on", FORMER_SETTINGS],
            f"unrecognized arguments: --library-free --always-on {FORMER_SETTINGS}",
        ),
        (
            ["--always-on", FORMER_SETTINGS],
            f"unrecognized arguments: --always-on {FORMER_SETTINGS}",
        ),
        # One setting under two names, and a key that is no setting.
        (
            [
                "--no-existing-logic",
                "--required-settings",
                '{"kernel_parameters": {"StreamK": 3}, "in_process": {"StreamK": 3}}',
            ],
            f"--required-settings: {NOT_SETTINGS}",
        ),
        (
            [
                "--no-existing-logic",
                "--required-settings",
                '{"epilogue": [], "post_selection": []}',
            ],
            f"--required-settings: {NOT_SETTINGS}",
        ),
        (
            ["--no-existing-logic", "--required-settings", '{"epilogue": [], "typo": 1}'],
            f"--required-settings: {NOT_SETTINGS}",
        ),
    ],
    ids=["flag", "settings", "setting-name"]
    + ["flag-beside", "flag-reversed", "settings-beside", "settings-reversed"]
    + ["both-former", "settings-alone", "setting-under-both", "epilogue-under-both", "unknown-key"],
)
def test_a_former_option_or_setting_name_is_refused(monkeypatch, capsys, given, said):
    """Not alone, not beside the current name in either order, and not with the same value
    twice."""
    for name in ("KINTSUGI_NO_EXISTING_LOGIC", FORMER_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "-1")
    with pytest.raises(SystemExit) as refused:
        server_arguments(given)
    assert refused.value.code == 2
    assert said in capsys.readouterr().err
    # The current names alone are taken.
    taken = server_arguments(["--no-existing-logic", "--required-settings", SETTINGS])
    assert taken.no_existing_logic is True
    assert taken.required_settings.as_dict() == {
        "kernel_parameters": {"StreamK": 3},
        "epilogue": [],
    }
    assert not hasattr(taken, "former_no_existing_logic")
    assert not hasattr(taken, "former_required_settings")


def test_an_operator_and_the_settings_reader_refuse_a_key_in_the_same_words(
    tmp_path, monkeypatch, capsys
):
    """One diagnostic for a mapping that is not the settings, from ``always_on.parse``, from
    the option and from a server's default."""
    from ..advisor.zeroshot import always_on

    for name in ("KINTSUGI_NO_EXISTING_LOGIC", FORMER_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.setenv(name, "-1")
    for document in ({"epilogue": [], "typo": 1}, {"typo": 1}):
        with pytest.raises(always_on.AlwaysOnError) as read:
            always_on.parse(document)
        assert str(read.value) == NOT_SETTINGS
        with pytest.raises(always_on.AlwaysOnError) as default:
            Server(tmp_path, library_free=True, always_on=document)
        assert str(default.value) == NOT_SETTINGS
        with pytest.raises(SystemExit):
            server_arguments(["--no-existing-logic", "--required-settings", json.dumps(document)])
        assert f"--required-settings: {NOT_SETTINGS}" in capsys.readouterr().err


def test_a_mode_that_is_off_says_what_it_needs_on_a_server_that_reads_logic(
    tmp_path, root, monkeypatch
):
    monkeypatch.setenv("KINTSUGI_SCORER", str(tmp_path / "missing-scorer"))
    monkeypatch.setattr(gpu, "bench_executable", lambda bench=None: None)  # no hipblaslt-bench
    logic = "a logic tree with a readable logic file"
    empty = tmp_path / "empty"
    empty.mkdir()
    nothing = ready(tmp_path / "nothing", logic_root=str(empty))
    modes = payload(nothing.handle(call(1, "kintsugi_capabilities", {})))["modes"]
    assert {name: mode["available"] for name, mode in modes.items()} == dict.fromkeys(modes, False)
    assert modes["analytical"]["needs"] == modes["library"]["needs"] == logic
    assert modes["gpu"]["needs"] == f"{logic}, hipblaslt-bench and a GPU"
    reading = ready(tmp_path / "reading", logic_root=str(root))
    modes = payload(reading.handle(call(1, "kintsugi_capabilities", {})))["modes"]
    assert modes["analytical"]["available"] and "needs" not in modes["analytical"]
    assert modes["gpu"]["available"] is False
    assert modes["gpu"]["needs"] == "hipblaslt-bench and a GPU"


def test_auto_names_the_backend_it_picks_for_the_architecture_asked(tmp_path, root, monkeypatch):
    from ..advisor import models

    scorer = tmp_path / "origami-score"
    scorer.write_text("#!/bin/sh\n")
    scorer.chmod(0o755)
    monkeypatch.setenv("KINTSUGI_SCORER", str(scorer))
    monkeypatch.setattr(models, "origami_modeled", lambda *arguments: ["gfx942"])
    server = ready(tmp_path / "work", logic_root=str(root))

    def auto(**arguments):
        return payload(server.handle(call(1, "kintsugi_capabilities", arguments)))["backends"][
            "auto"
        ]

    assert auto()["uses"] == auto(arch="gfx942")["uses"] == "origami-analytical"
    assert auto(arch="gfx1201")["uses"] == "roofline"  # an architecture origami-score lacks
    assert auto()["does"] == mcp_tools.BACKENDS["auto"]


@pytest.mark.parametrize("name", ["required_settings", "always_on"])
def test_parse_and_build_refuse_required_settings_alike_where_logic_is_read(tmp_path, name):
    """Also an empty value, since the argument is there. As ``always_on`` it is no argument
    of either tool."""
    server = ready(tmp_path)
    arguments = {"description": "a bf16 NN library on gfx942", name: {}}
    parsed = server.handle(call(1, "kintsugi_parse_request", arguments))
    built = server.handle(call(2, "kintsugi_build_library", arguments))
    assert parsed["error"]["code"] == built["error"]["code"] == INVALID_PARAMS
    if name == "required_settings":
        assert parsed["error"]["message"].startswith("required_settings needs a library request")
        assert built["error"]["message"].startswith(
            "required_settings applies to a zero-shot build"
        )
    else:
        unknown = "arguments.always_on is not a known field"
        assert parsed["error"]["message"] == built["error"]["message"] == unknown
    assert server.jobs.jobs == {}


def test_a_stated_hardware_override_is_listed_with_the_other_unused_values(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    server = ready(tmp_path, library_free=True)
    arguments = {"description": EVERY_TYPE, "hardware": {"clock_ghz": 1}, "max_kernels": 8}
    parsed = payload(server.handle(call(1, "kintsugi_parse_request", arguments)))
    assert parsed["stated_but_unused"] == {"max_kernels": 8, "hardware": {"clock_ghz": 1}}
    assert not parsed["ready"]
    for name in ("hardware", "max_kernels"):
        assert any(q.startswith(f"Build without {name}?") for q in parsed["questions"]), name


def test_tool_text_spells_each_schema_id_in_one_piece(tmp_path):
    listed = ready(tmp_path).handle(message(1, "tools/list"))["result"]["tools"]
    text = {tool["name"]: tool["description"] for tool in listed}
    for name in ("kintsugi_evaluation_methodology", "kintsugi_evaluation_plan"):
        assert "(schema kintsugi.eval-methodology/2)" in text[name], name
    # No identifier broken where a source line ended.
    assert not [name for name, said in text.items() if "- " in said.replace(" - ", "")]
