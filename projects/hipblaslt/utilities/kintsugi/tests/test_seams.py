# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Pin the seams an import graph does not show.

Two ways to start the MCP server, the child commands GPU mode runs, and the two command lines
of the parameter space. Each test records what holds so that a change to either side of a
seam shows up here.
"""

import json
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ..advisor import gpu
from ..cli import main
from .advisor_cases import cpu_environment, needs_generator
from .space_cases import CONFIG, FIXTURE, GENERATOR, UTILITIES, _cpu_only, requires_generator

PACKAGE = UTILITIES / "kintsugi"
needs_scorer = pytest.mark.skipif(
    not shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score")),
    reason="set KINTSUGI_SCORER or put origami-score on PATH",
)


# Launch paths --------------------------------------------------------------------------

# Puts both trees on the path, runs the entry point as the interpreter would, then reports
# what the process imported.
LAUNCH = """
import atexit, json, runpy, sys
report, kind, target, *roots = sys.argv[1:6]
del sys.argv[1:6]
sys.path[:0] = roots
atexit.register(lambda: open(report, "w").write(json.dumps(sorted(sys.modules))))
sys.argv[0] = target
if kind == "path":
    runpy.run_path(target, run_name="__main__")
else:
    runpy.run_module(target, run_name="__main__", alter_sys=True)
"""
SESSION = [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
]  # fmt: skip


def installed_helpers():
    """The TensileLite modules the benchmarks package installs beside Kintsugi.

    Read from hipBLASLt's install rules. These are what the server may load at startup, since
    an installation without the generator has nothing else of TensileLite.
    """
    rules = (UTILITIES.parent / "CMakeLists.txt").read_text(encoding="utf-8")
    files = re.findall(r'/tensilelite/tensilelite/([\w/]+)\.py"\s', rules)
    modules = {"tensilelite." + name.replace("/", ".") for name in files}
    packages = {name.rsplit(".", depth)[0] for name in modules for depth in (1, 2)}
    return modules | packages


def launch(tmp_path, name, kind, target, *arguments):
    """Start the server one way, list its tools and return them with the modules it loaded."""
    loaded = tmp_path / f"{name}.modules.json"
    process = subprocess.run(
        # -I and -S leave out the caller's PYTHONPATH and site-packages, so a third-party
        # import fails the launch and only this checkout's two trees are found.
        [sys.executable, "-ISB", "-c", LAUNCH, loaded, kind, target, UTILITIES, GENERATOR,
         *arguments, "--work-dir", tmp_path / name],
        input="".join(json.dumps(message) + "\n" for message in SESSION).encode(),
        capture_output=True,
        cwd=tmp_path,
        env=cpu_environment(),  # without any Kintsugi setting of the caller's
        timeout=120,
    )  # fmt: skip
    assert process.returncode == 0, process.stderr.decode()
    hello, listed = map(json.loads, process.stdout.splitlines())
    assert hello["result"]["serverInfo"]["name"] == "hipblaslt-kintsugi"
    return listed["result"]["tools"], set(json.loads(loaded.read_text(encoding="utf-8")))


def test_both_launch_paths_serve_the_same_tools_on_the_standard_library(tmp_path):
    """``python -m kintsugi.mcp`` and ``hipblaslt-kintsugi mcp`` start the same server.

    Neither needs a third-party package or the generator to start. The launcher goes through
    the command line, so it also loads the measurement and graph modules; the module path
    must not, which is what keeps a server that never measures small.
    """
    module_tools, module = launch(tmp_path, "module", "module", "kintsugi.mcp")
    launcher_tools, launcher = launch(
        tmp_path, "launcher", "path", str(PACKAGE / "hipblaslt-kintsugi"), "mcp"
    )
    assert module_tools == launcher_tools and module_tools  # names and input schemas
    for loaded in (module, launcher):
        top = {name.partition(".")[0] for name in loaded}
        assert top <= set(sys.stdlib_module_names) | {"kintsugi", "tensilelite", "__main__"}
        assert {name for name in loaded if name.startswith("tensilelite.")} <= installed_helpers()
    workbench = {"kintsugi.cli", "kintsugi.graph", "kintsugi.bench_runner"}
    assert workbench <= launcher and not workbench & module


# The child commands of GPU mode ----------------------------------------------------------

# Loaded by every child at startup. It gives one device without asking the host, and keeps
# its lock out of the directory real measurements share.
SITE = """
from pathlib import Path
from kintsugi import scheduler
scheduler.detect_devices = lambda requested=None: [scheduler.Device(requested or "0")]
scheduler._LOCK_ROOT = Path({locks!r})
"""
BENCH = """#!{python}
# Records each launch and fails before producing a result.
import json, os, sys
with open({calls!r}, "a") as log:
    log.write(json.dumps({{"argv": sys.argv[1:], "device": os.environ.get("HIP_VISIBLE_DEVICES")}}))
    log.write("\\n")
sys.exit(7)
"""


@pytest.mark.skipif(sys.version_info < (3, 11), reason="GPU mode starts its children with -P")
@needs_scorer
@needs_generator
def test_gpu_mode_child_commands_run_for_real(tmp_path, monkeypatch):
    """The preview and the measurement GPU mode starts, run as it starts them.

    Both are ``python -P -m kintsugi run`` in a fresh interpreter. The preview plans and
    forecasts the fixture's edits on the CPU. The measurement launches the bench on the
    chosen device; here the bench is a stand-in that fails, so the child reports the edit
    without an overlay. No GPU and no host device list is used. The children keep the
    caller's device masks and get one stand-in device from a ``sitecustomize``.
    """
    site = tmp_path / "site"
    site.mkdir()
    locks = tmp_path / "locks"
    (site / "sitecustomize.py").write_text(SITE.format(locks=str(locks)), encoding="utf-8")
    roots = [site, UTILITIES, GENERATOR, *filter(None, os.environ.get("PYTHONPATH", "").split(":"))]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(str(Path(root).resolve()) for root in roots))
    scorer = shutil.which(os.environ.get("KINTSUGI_SCORER", "origami-score"))
    monkeypatch.setenv("KINTSUGI_SCORER", str(Path(scorer).resolve()))
    started, real = [], gpu.run

    def run(command, **options):
        started.append(list(map(str, command)))
        return real([*_cpu_only(), *command], **options)

    monkeypatch.setattr(gpu, "run", run)

    preview = tmp_path / "preview"
    preview.mkdir()
    ranked, problem = gpu.graph_edits(FIXTURE, 0, preview, limit=2)
    assert problem is None, problem
    assert ranked and all(item["selector"].startswith("0:") for item in ranked)
    assert started[0][:5] == [sys.executable, "-P", "-m", "kintsugi", "run"]
    assert {"--dry-run", "--no-structure", "--graph-json", "--json"} <= set(started[0])

    calls = tmp_path / "calls"
    bench = tmp_path / "hipblaslt-bench"
    bench.write_text(BENCH.format(python=sys.executable, calls=str(calls)), encoding="utf-8")
    bench.chmod(bench.stat().st_mode | stat.S_IXUSR)
    work = tmp_path / "measure"
    work.mkdir()
    selector = ranked[0]["selector"]
    result = gpu.measure_edits(FIXTURE, [selector], bench, work, devices="0", timeout=120)

    command = started[1]
    assert "--dry-run" not in command and "--no-structure" in command
    for option, value in (("--bench", bench), ("--edit", selector), ("--devices", "0")):
        assert command[command.index(option) + 1] == str(value)
    launches = [json.loads(line) for line in calls.read_text(encoding="utf-8").splitlines()]
    assert launches and all(launch["device"] == "0" for launch in launches)
    assert "--output_json" in launches[0]["argv"]
    assert result["status"] == "error" and result["exit_code"] == 3, result
    assert [record["decision"] for record in result["measurements"]] == ["error"]
    assert result["overlay"] is None and not (work / "overlay.csv").exists()
    assert list(locks.rglob("*.lock"))  # the stand-in's lock, not the host's


# The two command lines of the parameter space ----------------------------------------------


def space(capsysbinary, *arguments):
    """Run ``hipblaslt-kintsugi space --json``; return its exit code and its output."""
    code = main(["space", *map(str, arguments), "--json"])
    return code, capsysbinary.readouterr().out


def planner_space(capsysbinary, *arguments):
    """Run ``python -m tensilelite.Kintsugi space`` in this process.

    Returns its exit code (0 when it returns), its output and its error text.
    """
    from tensilelite.Kintsugi.space.__main__ import main as planner

    code = 0
    try:
        planner(list(map(str, arguments)))
    except SystemExit as stopped:
        code = stopped.code
    captured = capsysbinary.readouterr()
    return code, captured.out, captured.err.decode()


@needs_generator
@pytest.mark.parametrize(
    "command",
    [
        ("catalog", "--arch", "gfx942"),
        ("light", "--logic", FIXTURE, "--slot", "1"),
        ("region", "--config", CONFIG, "--arch", "gfx942"),
        ("why", "--logic", FIXTURE, "--slot", "0", "--set", "DepthU=16"),
        ("moves", "--logic", FIXTURE, "--slot", "0", "--field", "DepthU"),
        (
            "slice",
            "--logic",
            FIXTURE,
            "--slot",
            "0",
            "--fields",
            "DepthU",
            "--values",
            "DepthU=16,32",
        ),
    ],
    ids=lambda command: command[0],
)
def test_both_space_command_lines_print_the_same_document(capsysbinary, command):
    """For the commands both have, ``--json`` here prints the bytes the planner prints."""
    requires_generator()
    code, document = space(capsysbinary, *command)
    assert code == 0 and json.loads(document)
    assert planner_space(capsysbinary, *command) == (0, document, "")


@needs_generator
def test_the_space_command_lines_differ_where_recorded(capsysbinary):
    """The two parsers disagree on subcommands, empty field names and failures."""
    requires_generator()
    # Each has subcommands the other lacks.
    code, refused = space(capsysbinary, "witnesses", "--logic", FIXTURE)
    assert code == 2 and "invalid choice: 'witnesses'" in json.loads(refused)["error"]
    for command in ("export", "evidence"):
        code, out, error = planner_space(capsysbinary, command, "--logic", FIXTURE)
        assert (code, out) == (2, b"") and f"invalid choice: '{command}'" in error

    # An empty name between commas is dropped by the planner's parser and refused by this one.
    trailing = ("slice", "--logic", FIXTURE, "--slot", "0", "--values", "DepthU=16")
    code, out, error = planner_space(capsysbinary, *trailing, "--fields", "DepthU,")
    assert code == 0 and json.loads(out)["kind"] == "slice"
    code, refused = space(capsysbinary, *trailing, "--fields", "DepthU,")
    assert code == 2 and "names a field twice or names none" in json.loads(refused)["error"]

    # A failure is a kintsugi.report/1 error document and exit code 2 here, and exit code 2
    # through argparse there, with the message on stderr and nothing on stdout.
    code, refused = space(capsysbinary, "light", "--logic", FIXTURE, "--slot", "9")
    refused = json.loads(refused)
    assert (
        code == 2 and refused["schema"] == "kintsugi.report/1" and "no slot 9" in refused["error"]
    )
    code, out, error = planner_space(capsysbinary, "light", "--logic", FIXTURE, "--slot", "9")
    assert (code, out) == (2, b"") and "no slot 9" in error


@needs_generator
@pytest.mark.parametrize(
    "gate, code",
    [
        ({"disagreements": 0, "complete": True, "shortfalls": []}, 0),
        ({"disagreements": 2, "complete": True, "shortfalls": []}, 1),
        ({"disagreements": 0, "complete": False, "shortfalls": ["Equality"]}, 3),
    ],
)
def test_parity_exits_alike_through_both_command_lines(capsysbinary, monkeypatch, gate, code):
    """The same sweep is returned here with the report's schema added and raised there without."""
    requires_generator()
    from tensilelite.Kintsugi.space import parity

    monkeypatch.setattr(parity, "sweep", lambda *args, **options: {"gate": dict(gate)})
    returned, document = space(capsysbinary, "parity", "--logic", FIXTURE)
    assert returned == code
    assert json.loads(document) == {"gate": gate, "schema": "kintsugi.space-parity/1"}
    raised, out, _ = planner_space(capsysbinary, "parity", "--logic", FIXTURE)
    assert raised == code and json.loads(out) == {"gate": gate}
