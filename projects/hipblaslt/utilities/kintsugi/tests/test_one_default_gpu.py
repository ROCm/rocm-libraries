# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Mode ``gpu`` gives the sweep and the edits it measures the request's workspace, else the
default evaluation methodology's. CPU stand-ins only."""

from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi.advisor import engine, gpu
from kintsugi.advisor.spec import from_arguments
from kintsugi.advisor.zeroshot import methodology
from kintsugi.mcp.tools import TOOLS

from .advisor_cases import calls, fake_bench, fake_gpu, needs_generator
from .test_mcp import call, payload, ready, root  # noqa: F401 - root is a fixture

SHIPPED = methodology.default_parameter("workspace", "workspace_bytes")
REQUEST = {
    "description": "most optimized fp16 NN kernel on gfx942, I have the GPU",
    "problems": [{"m": 640, "n": 480, "k": 320}],
    "devices": "0",
    "wait_seconds": 120,
}


def test_the_tool_takes_a_workspace():
    (tool,) = [tool for tool in TOOLS if tool["name"] == "kintsugi_optimize_gemm"]
    field = tool["inputSchema"]["properties"]["workspace_bytes"]
    assert (field["type"], field["minimum"]) == ("integer", 0)
    assert field["maximum"] == 2**64 - 1  # the bench's size_t
    assert "workspace_bytes" not in tool["inputSchema"]["required"]
    assert SHIPPED == 134217728


@needs_generator
@pytest.mark.parametrize("given", [None, 0, 268435456])
def test_a_request_gives_both_measurements_its_workspace(
    tmp_path, root, monkeypatch, given  # noqa: F811 - the fixture
):
    """Through the tool, the sweep's command states the request's workspace, zero too, or
    the default's when the request gives none, and the edits of an exact row get the same."""
    fake_gpu(monkeypatch, tmp_path)
    asked = from_arguments(
        {"arch": "gfx942", "a_type": "fp16", "transpose": "NN", "problems": ["64x64x64"]}
    )
    kernel = engine.context(asked, root).kernels[2]
    bench, sweep = fake_bench(
        tmp_path, [{"index": 4, "uid": kernel.solution["SolutionUID"], "us": 7.5}]
    )
    # the size as an exact row of a shipped file, so that its edits are asked for
    edits = []
    monkeypatch.setattr(gpu, "exact_row_of", lambda ctx, problem: (Path("row.yaml"), 0))
    monkeypatch.setattr(gpu, "_edits", lambda *passed: edits.append(passed) or {"skipped": "-"})
    server = ready(tmp_path / "work", logic_root=str(root), bench=str(bench))
    arguments = dict(REQUEST) if given is None else dict(REQUEST, workspace_bytes=given)
    measured = payload(server.handle(call(1, "kintsugi_optimize_gemm", arguments)))
    assert measured["state"] == "succeeded", measured
    (argv,) = calls(sweep)
    assert argv.count("--workspace") == 1
    assert argv[argv.index("--workspace") + 1] == str(SHIPPED if given is None else given)
    (passed,) = edits
    assert passed[-1] == given and passed[1] == 0  # the workspace, and the row it is for


def test_the_edits_of_a_row_are_measured_at_the_requests_workspace(tmp_path, monkeypatch):
    """From the ranking of a row to the ``run`` that measures, the workspace is passed on,
    zero too, and without one the run keeps its own default, which is the methodology's."""
    seen = {}
    ranked = [{"selector": "0:GlobalSplitU"}]
    monkeypatch.setattr(gpu, "graph_edits", lambda logic, row, work, **options: (ranked, None))
    monkeypatch.setattr(
        gpu, "measure_edits", lambda *passed, **options: seen.update(options) or {"status": "ok"}
    )
    device = SimpleNamespace(id="0")
    for given in (4096, 0, None):
        seen.clear()
        gpu._edits(Path("logic.yaml"), 0, tmp_path, "label", "bench", device, 3, None, print, given)
        assert seen["devices"] == "0"
        # a request's workspace is passed on; without one the call names no workspace
        assert seen.get("workspace", "not passed") == ("not passed" if given is None else given)
    monkeypatch.undo()
    runs = []

    def run(arguments, cwd, timeout):
        runs.append(list(arguments))  # as they are handed over
        return 0, {"measurements": []}, ""

    monkeypatch.setattr(gpu, "_kintsugi", run)
    for given in (None, 0, 268435456):
        gpu.measure_edits("logic.yaml", ["0:GlobalSplitU"], "bench", tmp_path, workspace=given)
    stated = [
        argv[argv.index("--workspace") + 1] if "--workspace" in argv else None for argv in runs
    ]
    assert stated == [None, "0", "268435456"]
    assert all(argv.count("--workspace") <= 1 and argv[0] == "run" for argv in runs)


@pytest.mark.parametrize(
    "given, problem",
    [
        (-1, "arguments.workspace_bytes"),
        (2**64, "arguments.workspace_bytes"),
        ("268435456", "arguments.workspace_bytes must be of type integer"),
        (1.5, "arguments.workspace_bytes must be of type integer"),
    ],
)
def test_a_workspace_that_is_no_size_is_refused(tmp_path, given, problem):
    server = ready(tmp_path / "work")
    reply = server.handle(call(1, "kintsugi_optimize_gemm", dict(REQUEST, workspace_bytes=given)))
    assert problem in str(reply), reply
