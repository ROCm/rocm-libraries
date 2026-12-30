# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run the two operator scripts, the library-free launcher and the MCP client, without a GPU.

The launcher's commands are checked through stand-ins for ``python3``, ``strace``, ``unshare``
and ``mount``, and with the real tools where they work. The client talks to a scripted server,
and through the launcher to the real one.
"""

import json
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from ..advisor.zeroshot import provenance
from . import conftest
from .test_launcher import install

PACKAGE = Path(__file__).resolve().parents[1]
UTILITIES = PACKAGE.parent
HIPBLASLT = UTILITIES.parent
LAUNCHER = PACKAGE / "scripts" / "mcp-server.sh"
CLIENT = PACKAGE / "scripts" / "mcp_client.py"
MASKS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
SERVER = ["-m", "kintsugi.mcp", "--no-existing-logic"]
TRACE = ["-f", "-y", "-e", "trace=%file,%process,chdir,fchdir", "-o"]


def executable(path, text):
    path.write_text(text, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


# The launcher ----------------------------------------------------------------------------

# Records the call and the variables the launcher sets; `then` is what the stand-in does next.
STAND_IN = """#!{python}
import json, os, sys
with open({log!r}, "a") as log:
    env = {{name: os.environ.get(name) for name in {kept!r}}}
    call = {{"tool": {name!r}, "argv": sys.argv[1:], "cwd": os.getcwd(), "env": env}}
    log.write(json.dumps(call) + "\\n")
{then}
"""
KEPT = (*MASKS, "PYTHONPATH", "OMP_NUM_THREADS")
PROBE = 'sys.exit({status} if sys.argv[1:3] == ["-P", "-c"] else 0)'
AFTER_OUTPUT = 'rest = sys.argv[sys.argv.index("-o") + 2 :]\nos.execvp(rest[0], rest)'
AFTER_FLAGS = "os.execvp(sys.argv[2], sys.argv[2:])"


def stand_ins(tmp_path, python=PROBE.format(status=0)):
    """A directory of stand-ins to put first on ``PATH``, and the log of their calls."""
    directory, log = tmp_path / "bin", tmp_path / "calls.jsonl"
    directory.mkdir()
    for name, then in (
        ("python3", python),
        ("strace", AFTER_OUTPUT),
        ("unshare", AFTER_FLAGS),
        ("mount", ""),
    ):
        text = STAND_IN.format(python=sys.executable, log=str(log), kept=KEPT, name=name, then=then)
        executable(directory / name, text)
    return directory, log


def launch(tmp_path, directory, *arguments, **variables):
    """Run the launcher with the stand-ins first on ``PATH``.

    The variables the launcher reads or sets come from ``variables`` alone, not from the
    environment of the test run.
    """
    own = (*KEPT, "KINTSUGI_ROCISA")
    environment = {name: value for name, value in os.environ.items() if name not in own}
    environment.update(PATH=f"{directory}{os.pathsep}{environment['PATH']}", **variables)
    return subprocess.run(
        [LAUNCHER, *arguments], cwd=tmp_path, env=environment, capture_output=True, timeout=120
    )


def calls(log, tool):
    """The recorded calls of one stand-in, without the launcher's probe of ``-P``."""
    recorded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    return [call for call in recorded if call["tool"] == tool and call["argv"][:2] != ["-P", "-c"]]


def test_launcher_starts_a_library_free_server_on_the_cpu(tmp_path):
    directory, log = stand_ins(tmp_path)
    rocisa = tmp_path / "rocisa-build"
    rocisa.mkdir()
    process = launch(
        tmp_path,
        directory,
        "--work-dir",
        "work",
        "--wait",
        "5",
        HIP_VISIBLE_DEVICES="0",
        KINTSUGI_ROCISA="rocisa-build",
        PYTHONPATH="/caller",
    )
    assert process.returncode == 0, process.stderr
    (server,) = calls(log, "python3")
    assert server["argv"] == ["-P", *SERVER, "--work-dir", "work", "--wait", "5"]
    assert server["cwd"] == str(tmp_path)  # relative options resolve where the caller is
    environment = server["env"]
    assert [environment[name] for name in MASKS] == ["-1", "-1", "-1"]
    assert environment["PYTHONPATH"].split(os.pathsep) == [
        str(UTILITIES),
        str(HIPBLASLT / "tensilelite"),
        str(rocisa),
        "/caller",
    ]
    assert environment["OMP_NUM_THREADS"] == "1"
    assert not calls(log, "strace") and not calls(log, "unshare")


def test_launcher_keeps_the_callers_thread_count_and_an_older_python(tmp_path):
    directory, log = stand_ins(tmp_path, python=PROBE.format(status=2))  # no -P before 3.11
    process = launch(tmp_path, directory, "--", "--help", OMP_NUM_THREADS="4")
    assert process.returncode == 0, process.stderr
    (server,) = calls(log, "python3")
    assert server["argv"] == [*SERVER, "--help"]  # after --, the server's own --help
    assert server["env"]["OMP_NUM_THREADS"] == "4"


def test_launcher_hides_devices_then_traces_the_server(tmp_path):
    directory, log = stand_ins(tmp_path)
    node, nodes = tmp_path / "node", tmp_path / "nodes"
    node.write_text("device")
    nodes.mkdir()
    process = launch(
        tmp_path,
        directory,
        "--hide-device",
        str(node),
        "--hide-device=nodes",
        "--hide-device",
        str(tmp_path / "absent"),
        "--trace",
        "trace.log",
        "--work-dir",
        "work",
    )
    assert process.returncode == 0, process.stderr
    (namespace,) = calls(log, "unshare")
    assert namespace["argv"][:3] == ["-rm", "bash", "-c"]
    # A node is covered by /dev/null, a directory by an empty one, an absent path by nothing.
    assert [call["argv"] for call in calls(log, "mount")] == [
        ["--bind", "/dev/null", str(node)],
        ["-t", "tmpfs", "-o", "ro", "tmpfs", "./nodes"],
    ]
    (tracer,) = calls(log, "strace")
    # The options attest's trace review needs (advisor/zeroshot/attest.py).
    assert tracer["argv"] == [*TRACE, "./trace.log", "python3", "-P", *SERVER, "--work-dir", "work"]
    (server,) = calls(log, "python3")
    assert server["argv"] == ["-P", *SERVER, "--work-dir", "work"]
    order = [json.loads(line)["tool"] for line in log.read_text().splitlines()]
    assert order == ["python3", "unshare", "mount", "mount", "strace", "python3"]


REPORT = """
if sys.argv[1:3] != ["-P", "-c"]:
    seen = {{"node": open({node!r}).read(), "nodes": os.listdir({nodes!r})}}
    json.dump(seen, open({report!r}, "w"))
"""


def test_hidden_devices_are_empty_for_the_server_only(tmp_path):
    try:
        probe = subprocess.run(["unshare", "-rm", "true"], capture_output=True, timeout=60)
    except OSError:
        probe = None
    if probe is None or probe.returncode:
        pytest.skip("requires unprivileged user and mount namespaces (unshare -rm)")
    node, nodes, report = tmp_path / "node", tmp_path / "nodes", tmp_path / "seen.json"
    node.write_text("device")
    nodes.mkdir()
    (nodes / "card0").write_text("device")
    directory, _ = stand_ins(
        tmp_path, python=REPORT.format(node=str(node), nodes=str(nodes), report=str(report))
    )
    for name in ("unshare", "mount"):  # the real ones
        (directory / name).unlink()
    process = launch(tmp_path, directory, "--hide-device", str(node), "--hide-device", str(nodes))
    assert process.returncode == 0, process.stderr
    assert json.loads(report.read_text()) == {"node": "", "nodes": []}
    assert node.read_text() == "device" and os.listdir(nodes) == ["card0"]


@pytest.mark.parametrize("name", ["|cat > marker", "!cat > marker", "-o", "trace"])
def test_a_trace_name_reaches_the_tracer_as_a_path(tmp_path, name):
    """strace pipes its output to a command when the ``-o`` value starts with ``|`` or ``!``."""
    directory, log = stand_ins(tmp_path)
    assert launch(tmp_path, directory, "--trace", name).returncode == 0
    assert calls(log, "strace")[0]["argv"][:6] == [*TRACE, f"./{name}"]
    absolute = str(tmp_path / name)
    assert launch(tmp_path, directory, f"--trace={absolute}").returncode == 0
    assert calls(log, "strace")[1]["argv"][:6] == [*TRACE, absolute]


def test_the_real_tracer_writes_a_file_and_runs_no_command(tmp_path):
    directory, _ = stand_ins(tmp_path)
    (directory / "strace").unlink()  # the real one, around the stand-in for python3
    probe = [shutil.which("strace") or "strace", "-f", "-o", os.devnull, sys.executable, "-c", ""]
    try:
        traced = subprocess.run(probe, capture_output=True, timeout=60).returncode == 0
    except OSError:
        traced = False
    if not traced:
        pytest.skip("requires an strace that may trace a child process")
    process = launch(tmp_path, directory, "--trace", "|cat > marker", "--", "--help")
    assert process.returncode == 0, process.stderr
    assert not (tmp_path / "marker").exists()
    assert "execve(" in (tmp_path / "|cat > marker").read_text()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--trace"],
        ["--hide-device"],
        ["--trace=", "--work-dir", "work"],
        ["--trace", "", "--work-dir", "work"],
        ["--hide-device", "", "--work-dir", "work"],
    ],
)
def test_launcher_refuses_an_option_without_its_value(tmp_path, arguments):
    directory, log = stand_ins(tmp_path)
    process = launch(tmp_path, directory, *arguments)
    assert process.returncode == 2 and b"needs a value" in process.stderr
    assert not log.exists()


def test_launcher_options_end_at_the_first_server_option(tmp_path):
    directory, log = stand_ins(tmp_path)
    arguments = ["--work-dir", "work", "--trace", "--help"]
    assert launch(tmp_path, directory, *arguments).returncode == 0
    assert calls(log, "python3")[0]["argv"] == ["-P", *SERVER, *arguments]
    assert not calls(log, "strace")


def test_scripts_explain_themselves_and_name_no_site(tmp_path):
    assert os.access(LAUNCHER, os.X_OK) and os.access(CLIENT, os.X_OK)
    directory, log = stand_ins(tmp_path)
    process = launch(tmp_path, directory, "--help")
    assert process.returncode == 0 and not log.exists()
    usage = process.stdout.decode()
    assert usage.startswith("Usage: mcp-server.sh")
    for word in ("--trace", "--hide-device", "KINTSUGI_ROCISA", "KINTSUGI_SCORER"):
        assert word in usage
    process = subprocess.run(
        [sys.executable, "-B", CLIENT, "--help"], capture_output=True, text=True, timeout=120
    )
    assert process.returncode == 0
    for word in ("--out", "--request-file", "--parse-only", "--poll", "--then", "SERVER COMMAND"):
        assert word in process.stdout
    guide = (PACKAGE / "docs" / "mcp-server.md").read_text(encoding="utf-8")
    for script in (LAUNCHER, CLIENT):
        assert f"scripts/{script.name}" in guide
        # No architecture or home directory. A site's values come in as parameters.
        assert not re.search(r"gfx\d|/home/", script.read_text(encoding="utf-8"))


def active(text):
    """CMake source without its line comments."""
    lines = []
    for line in text.splitlines():
        quoted = False
        for index, character in enumerate(line):
            if character == '"':
                quoted = not quoted
            elif character == "#" and not quoted:
                line = line[:index]
                break
        lines.append(line)
    return "\n".join(lines)


def package_rule(text):
    """The install rule of ``utilities/kintsugi`` in hipBLASLt's CMake source."""
    rules = re.findall(r"rocm_install\((.*?)\)", text, re.DOTALL)
    (rule,) = [rule for rule in rules if '/utilities/kintsugi"' in rule]
    return rule


def test_the_install_rule_excludes_the_scripts():
    """The scripts need a source checkout, so the benchmarks package leaves them out."""
    text = (HIPBLASLT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "scripts" in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(text)))
    disabled = text.replace('PATTERN "scripts" EXCLUDE', '# PATTERN "scripts" EXCLUDE')
    assert disabled != text
    assert "scripts" not in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(disabled)))


def test_the_install_rule_excludes_the_documentation_tree():
    """The reference generator under ``docs`` is Python, which the rule would otherwise install."""
    text = (HIPBLASLT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "docs" in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(text)))
    disabled = text.replace('PATTERN "docs" EXCLUDE', '# PATTERN "docs" EXCLUDE')
    assert disabled != text
    assert "docs" not in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(disabled)))


def test_the_install_rule_excludes_hidden_files():
    """A hidden directory in a checkout, such as a virtual environment, can hold Python, which
    the rule would otherwise install."""
    text = (HIPBLASLT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert ".*" in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(text)))
    disabled = text.replace('PATTERN ".*" EXCLUDE', '# PATTERN ".*" EXCLUDE')
    assert disabled != text
    assert ".*" not in re.findall(r'PATTERN "([^"]+)" EXCLUDE', package_rule(active(disabled)))


# Stages the package's install rule with file(INSTALL), the command that install(DIRECTORY)
# runs at install time. The function stands in for rocm-cmake's rocm_install and assumes
# that it hands a DIRECTORY rule to install unchanged. No project is configured.
STAGE = """
function(rocm_install)
    cmake_parse_arguments(PARSE_ARGV 0 RULE "" "DESTINATION;COMPONENT" "DIRECTORY")
    file(INSTALL ${{RULE_DIRECTORY}} DESTINATION "${{PREFIX}}/${{RULE_DESTINATION}}"
         ${{RULE_UNPARSED_ARGUMENTS}})
endfunction()
set(CMAKE_CURRENT_SOURCE_DIR "{source}")
set(CMAKE_INSTALL_DATADIR share)
rocm_install({rule})
"""


def cmake_staged(tmp_path, source):
    """Stage the package's install rule over the hipBLASLt tree at ``source`` with CMake.

    Returns the staged package directory and the files below it. Skips without cmake.
    """
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("requires cmake")
    text = (HIPBLASLT / "CMakeLists.txt").read_text(encoding="utf-8")
    script = tmp_path / "stage.cmake"
    script.write_text(STAGE.format(source=source.as_posix(), rule=package_rule(text)))
    process = subprocess.run(
        [cmake, f"-DPREFIX={tmp_path.as_posix()}", "-P", script], capture_output=True, timeout=300
    )
    assert process.returncode == 0, process.stderr
    installed = tmp_path / "share" / "hipblaslt" / "kintsugi"
    return installed, files_below(installed)


def files_below(directory):
    return {
        path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file()
    }


def test_cmake_installs_the_package_without_the_scripts(tmp_path):
    installed, files = cmake_staged(tmp_path, HIPBLASLT)
    assert (installed / "mcp" / "server.py").is_file()
    for name in ("scripts", "tests", "docs"):
        assert not (installed / name).exists()
    assert not [path for path in installed.rglob("*") if path.name in (LAUNCHER.name, CLIENT.name)]
    # The launcher and packaging tests stage the rule by reading it in Python
    # (test_launcher.install). CMake copies the same files.
    install(tmp_path / "python")
    assert files == files_below(tmp_path / "python" / "share" / "hipblaslt" / "kintsugi")


def test_cmake_applies_the_rule_to_a_tree_with_excluded_and_hidden_names(tmp_path):
    """The rule over a made-up package, so the result does not depend on what a checkout holds."""
    package = tmp_path / "source" / "utilities" / "kintsugi"
    kept = {"cli.py", "advisor/zeroshot/driver.py"}
    left_out = {
        ".hidden.py",
        ".venv/lib/module.py",
        "advisor/.cache/module.py",
        "advisor/__pycache__/engine.py",
        "advisor/notes.json",
        "docs/reference/conf.py",
        "scripts/mcp_client.py",
        "tests/test_cli.py",
        "README.md",
    }
    for name in kept | left_out:
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text("")
    installed, files = cmake_staged(tmp_path, tmp_path / "source")
    assert files == kept
    directories = {path.name for path in installed.rglob("*") if path.is_dir()}
    assert directories == {"advisor", "zeroshot"}


def test_scripts_and_docs_are_not_part_of_a_builds_source_identity(tmp_path):
    """A build records a digest of the package's sources. The operator scripts and the
    documentation tree are not in it."""
    listed = {path.relative_to(PACKAGE).as_posix() for path in provenance.source_files()}
    assert "mcp/server.py" in listed and CLIENT.is_file()
    assert not [name for name in listed if name.startswith(("scripts/", "docs/"))]
    left_out = ("scripts/client.py", "docs/reference/conf.py")
    for name in ("module.py", *left_out, "advisor/zeroshot/shipped_patterns.json"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}")
    before = provenance.sources(tmp_path)
    for name in left_out:
        (tmp_path / name).write_text("changed = True")
    assert provenance.sources(tmp_path) == before and before["files"] == 2


# The client ------------------------------------------------------------------------------

# Answers each tool call from a script that holds a list of answers per tool, the last one
# repeating. An answer can also say what the server does around it. "blank" writes an empty
# line first, "leaves" stops reading before it answers, "lingers" outlives the end of its input.
SCRIPTED_SERVER = """
import json, os, signal, sys

script = json.load(open(sys.argv[1]))
lingers = False


def send(message):
    sys.stdout.write(json.dumps(message) + "\\n")
    sys.stdout.flush()


for line in sys.stdin:
    message = json.loads(line)
    method, identifier = message["method"], message.get("id")
    if identifier is None:
        continue
    if method == "initialize":
        result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "stand-in", "version": "0"}}
    elif method == "tools/list":
        listed = script["tools"]  # a list is sent as it is
        if isinstance(listed, dict):
            listed = [{"name": name, "inputSchema": schema} for name, schema in listed.items()]
        result = {"tools": listed}
    else:
        params = message["params"]
        answers = script["answers"][params["name"]]
        answer = answers.pop(0) if len(answers) > 1 else answers[0]
        if "exit" in answer:
            sys.exit(answer["exit"])
        if "line" in answer:
            print(answer["line"], flush=True)
            continue
        if answer.get("blank"):
            print(flush=True)
        if answer.get("leaves"):  # the next request finds no reader
            os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        lingers = lingers or answer.get("lingers", False)
        if "reply" in answer:  # a response as given; "id": "same" echoes the request's ID
            reply = dict(answer["reply"])
            if reply.get("id") == "same":
                reply["id"] = identifier
            send(reply)
            continue
        token = params.get("_meta", {}).get("progressToken")
        if token is not None:
            send({"jsonrpc": "2.0", "method": "notifications/progress",
                  "params": {"progressToken": token, "progress": 1, "message": "started"}})
        document = answer["document"]
        content = [{"type": "text", "text": json.dumps(document)}]
        if "verdict" in answer:
            content.insert(0, {"type": "text", "text": answer["verdict"]})
        result = {"content": content, "isError": answer.get("failed", False),
                  "structuredContent": document}
    send({"jsonrpc": "2.0", "id": identifier, "result": result})
if lingers:
    signal.pause()
"""


def schema(*required, **properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(required),
        "additionalProperties": False,
    }


REQUEST = "an Origami library for every data type, for any size"
JOB = {"job_id": "library-1", "kind": "library"}
TEXT = {"type": "string"}
WAIT = {"type": "number", "minimum": 0, "maximum": 600}  # the bounds the real server advertises
TOOLS = {
    "kintsugi_capabilities": schema(arch=TEXT),
    "kintsugi_parse_request": schema("description", description=TEXT),
    "kintsugi_build_library": schema("description", description=TEXT, wait_seconds=WAIT),
    "kintsugi_job": schema("job_id", job_id=TEXT, wait_seconds=WAIT),
    "kintsugi_freeze_check": schema("job_id", job_id=TEXT),
    "kintsugi_evaluation_sizes": schema("job_id", job_id=TEXT, draws={"type": "integer"}),
    "kintsugi_evaluation_plan": schema("job_id", "methodology", job_id=TEXT, methodology={}),
}
# The answer for a job whose checks passed, with its document and the verdict line before it.
PASSED = {"document": {**JOB, "state": "succeeded"}, "verdict": "CHECKS PASSED"}
READY = {"ready": True, "mode": "library", "next_tool": "kintsugi_build_library", "questions": []}
ANSWERS = {
    "kintsugi_capabilities": [
        {"document": {"library_free": True, "modes": {"library": {"available": True}}}}
    ],
    "kintsugi_parse_request": [{"document": READY}],
    "kintsugi_build_library": [{"document": {**JOB, "state": "running"}}],
    "kintsugi_job": [
        {"document": {**JOB, "state": "running", "progress": [{"t": 1.0, "message": "[1/2]"}]}},
        PASSED,
    ],
    "kintsugi_freeze_check": [{"document": {"verified": True}}],
    "kintsugi_evaluation_sizes": [{"document": {**JOB, "cases": 16}}],
    "kintsugi_evaluation_plan": [{"document": {"plan_sha256": "0" * 64}}],
}
START = [
    ("kintsugi_capabilities", {}),
    ("kintsugi_parse_request", {"description": REQUEST}),
    ("kintsugi_build_library", {"description": REQUEST, "wait_seconds": 30}),
]
POLL = ("kintsugi_job", {"job_id": "library-1", "wait_seconds": 600})
CHECK = ("kintsugi_freeze_check", {"job_id": "library-1"})


class Run:
    """One run of the client, with its process, what it wrote and the tool calls it made."""

    def __init__(self, tmp_path, *arguments, server=None, tools=TOOLS, **answers):
        script = tmp_path / "script.json"
        script.write_text(json.dumps({"tools": tools, "answers": {**ANSWERS, **answers}}))
        scripted = tmp_path / "server.py"
        scripted.write_text(SCRIPTED_SERVER, encoding="utf-8")
        self.out = tmp_path / "out"
        if "--request-file" not in arguments:
            arguments = ("--request", REQUEST, *arguments)
        # The limit is the test. A client that waits for an answer that cannot come fails here.
        self.process = subprocess.run(
            [sys.executable, "-B", CLIENT, "--out", self.out, *arguments, "--"]
            + (server or [sys.executable, "-B", str(scripted), str(script)]),
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.status, self.stdout, self.stderr = (
            self.process.returncode,
            self.process.stdout,
            self.process.stderr,
        )

    def transcript(self):
        text = (self.out / "mcp-transcript.jsonl").read_text(encoding="utf-8")
        return [json.loads(line) for line in text.splitlines()]

    def calls(self):
        sent = [m["msg"] for m in self.transcript() if m["dir"] == "client->server"]
        return [
            (m["params"]["name"], m["params"]["arguments"])
            for m in sent
            if m["method"] == "tools/call"
        ]

    def saved(self, name):
        return json.loads((self.out / name).read_text(encoding="utf-8"))

    def records(self):
        return {path.name: path.read_bytes() for path in self.out.iterdir()}


def test_client_builds_polls_and_calls_the_later_tools(tmp_path):
    run = Run(
        tmp_path,
        "--poll",
        "7",
        "--then",
        "kintsugi_freeze_check",
        "--then",
        'kintsugi_evaluation_sizes={"draws": 16}',
        "--then",
        "kintsugi_capabilities",
    )
    assert run.status == 0, run.stderr
    poll = ("kintsugi_job", {"job_id": "library-1", "wait_seconds": 7})
    assert run.calls() == [
        *START,
        poll,
        poll,
        CHECK,
        ("kintsugi_evaluation_sizes", {"job_id": "library-1", "draws": 16}),
        ("kintsugi_capabilities", {}),  # takes no job_id, so none is added
    ]
    assert run.saved("capabilities.json")["library_free"] is True
    assert run.saved("parsed-request.json")["ready"] is True
    assert run.saved("build-result.json") == PASSED["document"]
    assert run.saved("kintsugi_freeze_check.json") == {"verified": True}
    assert run.saved("kintsugi_evaluation_sizes.json") == {**JOB, "cases": 16}
    # The job's first line stands alone; a poll's line starts with its time.
    for line in ("progress: started", "\njob library-1: running\n", "result: CHECKS PASSED"):
        assert line in run.stdout
    transcript = run.transcript()
    assert {m["dir"] for m in transcript} == {"client->server", "server->client", "meta"}
    assert transcript[-1]["msg"] == {"server_exit": 0}
    build = next(
        m["msg"]["params"]
        for m in transcript
        if m["msg"].get("params", {}).get("name") == "kintsugi_build_library"
    )
    assert build["_meta"] == {"progressToken": "build"}
    sent = [m["msg"] for m in transcript if m["dir"] == "client->server"]
    assert [m["method"] for m in sent[:3]] == [
        "initialize",
        "notifications/initialized",
        "tools/list",
    ]


@pytest.mark.parametrize(
    "last, line",
    [
        (
            {
                "document": {**JOB, "state": "checks_failed"},
                "verdict": "CHECKS FAILED: problem-type coverage: uncovered: f16->f16/f32 NN",
            },
            "result: CHECKS FAILED: problem-type coverage: uncovered: f16->f16/f32 NN",
        ),
        (
            {"document": {**JOB, "state": "failed"}, "verdict": "FAILED: no file", "failed": True},
            "result: FAILED: no file",
        ),
        ({"document": {**JOB, "state": "succeeded"}}, "result: succeeded"),
        # An empty line before the answer is skipped, not read as a message.
        ({**PASSED, "blank": True}, "result: CHECKS PASSED"),
    ],
)
def test_client_reports_how_the_job_ended(tmp_path, last, line):
    run = Run(tmp_path, "--then", "kintsugi_freeze_check", kintsugi_job=[last])
    assert run.status == (0 if last["document"]["state"] == "succeeded" else 1)
    assert line in run.stdout.splitlines()  # the server's verdict, verbatim
    assert run.saved("build-result.json") == last["document"]
    assert run.calls() == [*START, POLL, CHECK]  # the server decides what an unfinished job gets


def test_a_job_that_ends_within_the_build_call_is_not_polled(tmp_path):
    run = Run(tmp_path, kintsugi_build_library=[PASSED])
    assert run.status == 0 and run.calls() == START
    assert run.saved("build-result.json") == PASSED["document"]


def test_client_lines_say_what_each_step_found(tmp_path):
    run = Run(tmp_path)
    lines = run.stdout.splitlines()
    assert run.status == 0, run.stderr
    assert lines[0] == "server: stand-in 0"
    assert "request: ready to build (mode library, next tool kintsugi_build_library)" in lines
    start = lines.index("job library-1: running")
    # Each poll prints the time, the job with its state and the last progress line the server kept.
    polls = lines[start + 1 : start + 3]
    assert [line.split(" ", 1)[1] for line in polls] == [
        "job library-1: running; [1/2]",
        "job library-1: succeeded",
    ]
    assert all(re.fullmatch(r"\d\d:\d\d:\d\d", line.split(" ")[0]) for line in polls)
    assert lines[start + 3] == "result: CHECKS PASSED" and lines[-1] == "server exit status: 0"


def test_client_says_that_a_request_is_not_ready(tmp_path):
    answer = {"document": {"ready": False, "mode": "library", "questions": ["Which type?"]}}
    run = Run(tmp_path, kintsugi_parse_request=[answer])
    lines = run.stdout.splitlines()
    at = lines.index("request: not ready to build")
    assert lines[at + 1 : at + 3] == ["kintsugi_parse_request: the server asks:", "  - Which type?"]


def test_client_calls_a_request_ready_to_build_only_when_it_builds_it(tmp_path):
    """A request the server is ready to serve with another tool is not this client's to build."""
    other = {"ready": True, "mode": "analytical", "next_tool": "kintsugi_optimize_gemm"}
    run = Run(tmp_path, kintsugi_parse_request=[{"document": other}])
    assert run.status == 1 and "ready to build" not in run.stdout
    assert "this client builds libraries only" in run.stdout


TABLE = [
    "gfxX: 1 of 2 libraries built (0 passed the selection check), 1 failed; 4 kernels",
    "data type     NN       NT",
    "f16->f16/f32  built 4  failed",
]


def test_client_prints_the_support_table_then_how_the_job_ended(tmp_path):
    """The client prints the text lines of the record's support table as the server wrote them."""
    result = {"support_matrix": {"text": TABLE, "rows": []}}
    document = {**JOB, "state": "checks_failed", "result": result}
    answer = {"document": document, "verdict": "CHECKS FAILED: one failed"}
    run = Run(tmp_path, kintsugi_job=[answer])
    lines = run.stdout.splitlines()
    end = lines.index("result: CHECKS FAILED: one failed")
    assert lines[end - len(TABLE) : end] == TABLE
    assert " job library-1: checks_failed" in lines[end - len(TABLE) - 1]  # the last poll
    assert run.status == 1 and run.saved("build-result.json") == document


@pytest.mark.parametrize("stated", ["/work/library-1", None, "", 7])
def test_client_says_where_the_server_wrote_the_logic_files(tmp_path, stated):
    result = {"support_matrix": {"text": TABLE}, "out_dir": stated}
    document = {**JOB, "state": "succeeded", "result": result}
    run = Run(tmp_path, kintsugi_job=[{"document": document, "verdict": "CHECKS PASSED"}])
    lines = run.stdout.splitlines()
    end = lines.index("result: CHECKS PASSED")
    where = "logic files: /work/library-1 (on the server's host)"
    if stated == "/work/library-1":
        assert lines[end - 1] == where and lines[end - 1 - len(TABLE) : end - 1] == TABLE
    else:  # no directory stated, so no line, and the table still ends right before the result
        assert lines[end - len(TABLE) : end] == TABLE
        assert not any(line.startswith("logic files:") for line in lines)


@pytest.mark.parametrize(
    "result",
    [
        None,
        "text",
        {},
        {"support_matrix": None},
        {"support_matrix": {"rows": []}},
        {"support_matrix": {"text": "one string"}},
        {"support_matrix": {"text": ["a line", 1]}},
    ],
)
def test_client_prints_no_table_for_a_record_without_its_text(tmp_path, result):
    document = {**JOB, "state": "succeeded", **({} if result is None else {"result": result})}
    run = Run(tmp_path, kintsugi_job=[{"document": document, "verdict": "CHECKS PASSED"}])
    lines = run.stdout.splitlines()
    assert run.status == 0, run.stderr
    assert " job library-1: succeeded" in lines[lines.index("result: CHECKS PASSED") - 1]


@pytest.mark.parametrize(
    "tool, document, question, calls",
    [
        (
            "kintsugi_parse_request",
            {**READY, "ready": False, "questions": ["Which architecture?", "Which type?"]},
            "Which architecture?",
            START[:2],
        ),
        (
            "kintsugi_parse_request",
            {**READY, "ready": False},
            "the request is not ready",
            START[:2],
        ),
        # A sparse answer, because neither a mode nor a next tool is needed to ask.
        (
            "kintsugi_parse_request",
            {"ready": False, "questions": ["Which architecture?", "Which type?"]},
            "Which architecture?",
            START[:2],
        ),
        ("kintsugi_parse_request", {"ready": False}, "the request is not ready", START[:2]),
        # Ready only when the server says so.
        (
            "kintsugi_parse_request",
            {"mode": "library", "next_tool": "kintsugi_build_library"},
            "the request is not ready",
            START[:2],
        ),
        (
            "kintsugi_build_library",
            {"needs_input": ["Which architecture?"]},
            "Which architecture?",
            START,
        ),
    ],
)
def test_client_stops_at_a_question(tmp_path, tool, document, question, calls):
    run = Run(tmp_path, "--then", "kintsugi_freeze_check", **{tool: [{"document": document}]})
    assert run.status == 1 and run.calls() == calls
    assert f"{tool}: the server asks:\n  - {question}" in run.stdout
    assert not (run.out / "kintsugi_freeze_check.json").exists()


@pytest.mark.parametrize("arguments", [[], ["--parse-only"]])
@pytest.mark.parametrize(
    "answers, said, calls",
    [
        (
            {
                "kintsugi_parse_request": [
                    {
                        "document": {
                            "ready": True,
                            "mode": "analytical",
                            "next_tool": "kintsugi_optimize_gemm",
                        }
                    }
                ]
            },
            "mode analytical, next tool kintsugi_optimize_gemm: this client builds libraries only",
            START[:2],
        ),
        (
            {"kintsugi_parse_request": [{"document": {**READY, "next_tool": None}}]},
            "mode library, next tool None: this client builds libraries only",
            START[:2],
        ),
        (
            {
                "kintsugi_capabilities": [
                    {"document": {"modes": {"library": {"available": False, "needs": "a scorer"}}}}
                ]
            },
            'library mode is not available: {"available": false, "needs": "a scorer"}',
            START[:1],
        ),
        (
            {"kintsugi_capabilities": [{"document": {"modes": {}}}]},
            "library mode is not available: null",
            START[:1],
        ),
    ],
)
def test_client_builds_only_a_ready_library_request(tmp_path, arguments, answers, said, calls):
    run = Run(tmp_path, *arguments, **answers)
    assert run.status == 1 and said in run.stdout
    assert run.calls() == calls


def test_client_reads_the_request_from_a_file_and_can_stop_after_parsing(tmp_path):
    (tmp_path / "request.txt").write_text(f"\n{REQUEST}\n")
    run = Run(tmp_path, "--request-file", "request.txt", "--parse-only")
    assert run.status == 0, run.stderr
    assert run.calls() == START[:2]  # the request without the white space around it
    assert not (run.out / "build-result.json").exists()


# What the server offers, in the client's words. The payloads have the shapes that
# ``capabilities`` of mcp/tools.py answers with; their paths and architectures are made up.
BENCH_SOURCE = "server option --bench or KINTSUGI_BENCH"
NO_GPU = {
    "available": False,
    "does": "a measurement: hipblaslt-bench times the kernel on a GPU",
    "bench": None,
    "bench_source": BENCH_SOURCE,
    "device_nodes": [],
    "masked_by": list(MASKS),
    "likely_available": False,
}
A_GPU = {**NO_GPU, "available": True, "bench": "/opt/rocm/bin/hipblaslt-bench"}
A_GPU.update(device_nodes=["/dev/kfd"], masked_by=[], likely_available=True)
SCORER = {"available": True, "executable": "origami-score", "does": "Origami's model"}
NO_SCORER = {**SCORER, "available": False, "archs": []}
AUTO = (
    "origami-analytical for the archs origami-score models when it is installed, roofline otherwise"
)
ROOFLINE = {"available": True, "does": "a bound on a kernel's time", "kind": "analytical"}
BACKENDS = {
    "roofline": {**ROOFLINE, "archs": ["gfx1201", "gfx90a", "gfx942"]},
    "origami-analytical": {**SCORER, "archs": ["gfx1201", "gfx942", "gfx950"]},
    "formocast": {**SCORER, "archs": ["gfx942", "gfx950"]},
    "gpu": NO_GPU,
    "auto": {"uses": "origami-analytical", "does": "picks a backend", "detail": AUTO},
}
SAID_OF_BACKENDS = [
    "backend: roofline is available for gfx1201, gfx90a, gfx942",
    "backend: origami-analytical is available for gfx1201, gfx942, gfx950",
    "backend: formocast is available for gfx942, gfx950",
]
SAID_OF_NO_GPU = [
    "backend: gpu is not available: no GPU device node",
    "backend: gpu is not available: masked by HIP_VISIBLE_DEVICES, ROCR_VISIBLE_DEVICES, "
    "CUDA_VISIBLE_DEVICES",
    f"backend: gpu is not available: no bench program ({BENCH_SOURCE})",
]
EDITS_NEED = "hipblaslt-bench, a GPU, origami-score and TensileLite's loader"
LIBRARY_NEEDS = (
    "TensileLite's generator and origami-score's ranking module for the architecture "
    "(origami_ranking). The acceptance check after a GPU evaluation needs a CPU replay"
)
TREE = "this server reads no logic tree or built library (--no-existing-logic)"
UNREAD = "the logic tree, which this server does not read (--no-existing-logic)"
# A server that reads no existing logic, on a CPU node. The two modes that read the logic tree
# are off, the Origami backend is on, and the GPUs are hidden.
NO_EXISTING_LOGIC = {
    "no_existing_logic": True,
    "modes": {
        "analytical": {"available": False, "does": "chooses a kernel", "needs": UNREAD},
        "gpu": {"available": False, "does": "times the installed kernels", "needs": UNREAD},
        "library": {
            "available": True,
            "does": "builds an Origami (Prediction) library. Here the build is zero-shot",
            "origami_ranking": {"gfx1201": {"available": True, "module": "m.so", "detail": ""}},
            "source": "zero-shot",
            "needs": LIBRARY_NEEDS,
            "writes": "Origami (Prediction) logic YAML",
            "required_settings": {"server_default": {}, "kernel_parameters": {}, "epilogue": {}},
        },
    },
    "backends": BACKENDS,
    "logic_tree": {"no_existing_logic": True, "detail": TREE},
    "tensilelite_loader": {"available": True},
}
# A server that reads a logic tree, on a GPU host.
GPU_MODE = {
    "available": True,
    "does": "times the installed kernels on a GPU",
    "kernel_timing": {"available": True, "needs": "hipblaslt-bench and a GPU"},
    "runtime_edits": {"available": True, "needs": EDITS_NEED},
    "writes": "Equality logic YAML of measured winners",
}
WITH_A_TREE = {
    "no_existing_logic": False,
    "modes": {
        "analytical": {"available": True, "does": "chooses a kernel", "writes": "Equality"},
        "library": {"available": True, "does": "builds a library", "writes": "Origami"},
        "gpu": GPU_MODE,
    },
    "backends": {**BACKENDS, "gpu": A_GPU},
    "logic_tree": {"root": "/logic", "files": 12, "unreadable_files": 0, "architectures": {}},
    "tensilelite_loader": {"available": True},
}
# The same host without origami-score. The GPU mode times kernels, but cannot measure edits.
WITHOUT_A_SCORER = {
    **WITH_A_TREE,
    "modes": {
        **WITH_A_TREE["modes"],
        "gpu": {**GPU_MODE, "runtime_edits": {"available": False, "needs": EDITS_NEED}},
    },
    "backends": {
        "roofline": BACKENDS["roofline"],
        "origami-analytical": NO_SCORER,
        "formocast": NO_SCORER,
        "gpu": A_GPU,
        "auto": {"uses": "roofline", "does": "picks a backend", "detail": AUTO},
    },
}
# A logic-tree host without a GPU. The GPU mode is off and says what it needs.
GPU_MODE_OFF = {
    **GPU_MODE,
    "available": False,
    "kernel_timing": {"available": False, "needs": "hipblaslt-bench and a GPU"},
    "runtime_edits": {"available": False, "needs": EDITS_NEED},
}
WITHOUT_A_GPU = {
    **WITH_A_TREE,
    "modes": {
        **WITH_A_TREE["modes"],
        "gpu": {**GPU_MODE_OFF, "needs": "hipblaslt-bench and a GPU"},
    },
    "backends": {**BACKENDS, "gpu": {**A_GPU, "available": False, "device_nodes": []}},
}


@pytest.mark.parametrize(
    "capabilities, said",
    [
        (
            NO_EXISTING_LOGIC,
            [
                f"capabilities: {TREE}",
                "mode: library is available",
                f"mode: analytical is not available: it needs {UNREAD}",
                f"mode: gpu is not available: it needs {UNREAD}",
                *SAID_OF_BACKENDS,
                *SAID_OF_NO_GPU,
                f"backend: auto is {AUTO}",
            ],
        ),
        (
            WITH_A_TREE,
            [
                "capabilities: this server reads existing logic",
                "mode: analytical is available",
                "mode: library is available",
                "mode: gpu is available",
                *SAID_OF_BACKENDS,
                "backend: gpu is available",
                f"backend: auto is {AUTO}",
            ],
        ),
        # A part of a mode is not a mode, so the GPU mode's runtime edits are not reported.
        (
            WITHOUT_A_SCORER,
            [
                "capabilities: this server reads existing logic",
                "mode: analytical is available",
                "mode: library is available",
                "mode: gpu is available",
                "backend: roofline is available for gfx1201, gfx90a, gfx942",
                "backend: gpu is available",
                "backend: origami-analytical is not available",
                "backend: formocast is not available",
                f"backend: auto is {AUTO}",
            ],
        ),
        (
            WITHOUT_A_GPU,
            [
                "capabilities: this server reads existing logic",
                "mode: analytical is available",
                "mode: library is available",
                "mode: gpu is not available: it needs hipblaslt-bench and a GPU",
                *SAID_OF_BACKENDS,
                "backend: gpu is not available: no GPU device node",
                f"backend: auto is {AUTO}",
            ],
        ),
        # A server that states the fields by their other names (``library_free``,
        # ``resolves_to``, no rule for ``auto``), with a GPU it sees but cannot use. Each reason
        # it states is one line.
        (
            {
                "library_free": True,
                "modes": {"library": {"available": True}},
                "backends": {
                    "gpu": {**A_GPU, "available": False, "masked_by": ["HIP_VISIBLE_DEVICES"]},
                    "second-gpu": {"available": False, "bench": None, "device_nodes": ["/dev/dxg"]},
                    "auto": {"resolves_to": "roofline"},
                },
            },
            [
                "capabilities: this server reads no existing logic",
                "mode: library is available",
                "backend: gpu is not available: masked by HIP_VISIBLE_DEVICES",
                "backend: second-gpu is not available: no bench program",
                "backend: auto uses roofline",
            ],
        ),
        # ``no_existing_logic`` and ``uses`` win over the other names. ``auto`` without its
        # rule says what it uses.
        (
            {
                "no_existing_logic": False,
                "library_free": True,
                "modes": {"library": {"available": True}},
                "backends": {"auto": {"uses": "origami-analytical", "resolves_to": "roofline"}},
            },
            [
                "capabilities: this server reads existing logic",
                "mode: library is available",
                "backend: auto uses origami-analytical",
            ],
        ),
        # Values of the wrong type count as not stated. The client leaves out such a reason,
        # architecture list or note, says so for an availability or the logic flag, and reads
        # none of them as "no".
        (
            {
                "library_free": "yes",
                "modes": {
                    "analytical": {"available": "no"},
                    "gpu": None,
                    "sweep": {"available": False, "needs": 3, "masked_by": "all", "bench": 0},
                    "": {"available": False, "needs": " a  name\nof its own "},
                    "library": {"available": True, "archs": "gfx942"},
                },
                "backends": ["roofline"],
                "note": ["no text"],
            },
            [
                "capabilities: the server does not say whether it reads existing logic",
                "mode: library is available",
                "mode: analytical is listed without an availability",
                "mode: gpu is listed without an availability",
                "mode: sweep is not available",
                "mode: (unnamed) is not available: it needs a name of its own",
            ],
        ),
        (
            {"modes": {"library": {"available": True}}},
            [
                "capabilities: the server does not say whether it reads existing logic",
                "mode: library is available",
            ],
        ),
    ],
    ids=[
        "no-logic",
        "logic-tree",
        "no-scorer",
        "no-gpu",
        "other-names",
        "both-names",
        "wrong-types",
        "sparse",
    ],
)
def test_client_says_what_the_server_offers(tmp_path, capabilities, said):
    """Modes and backends in words, the available ones first, with the server's own reasons."""
    run = Run(tmp_path, "--parse-only", kintsugi_capabilities=[{"document": capabilities}])
    assert run.status == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines == [
        "server: stand-in 0",
        *said,
        "request: ready to build (mode library, next tool kintsugi_build_library)",
        "server exit status: 0",
    ]
    assert not [line for line in lines[1:-2] if len(line) > 116]
    assert "False" not in run.stdout and "None" not in "".join(lines[1:-2])


NO_GENERATOR = {**NO_EXISTING_LOGIC["modes"]["library"], "available": False}
NO_FILE = "a logic tree with a readable logic file"
NO_LOGIC = {"available": False, "does": "builds a library", "writes": "Origami", "needs": NO_FILE}


@pytest.mark.parametrize(
    "capabilities, said",
    [
        # No generator on a server that reads no existing logic. The long reason continues
        # indented.
        (
            {
                **NO_EXISTING_LOGIC,
                "modes": {**NO_EXISTING_LOGIC["modes"], "library": NO_GENERATOR},
                "tensilelite_loader": {"available": False, "detail": "ModuleNotFoundError"},
            },
            [
                f"capabilities: {TREE}",
                f"mode: analytical is not available: it needs {UNREAD}",
                f"mode: gpu is not available: it needs {UNREAD}",
                "mode: library is not available: it needs TensileLite's generator and "
                "origami-score's ranking module for the",
                "  architecture (origami_ranking). The acceptance check after a GPU evaluation "
                "needs a CPU replay",
                *SAID_OF_BACKENDS,
                *SAID_OF_NO_GPU,
                f"backend: auto is {AUTO}",
                "kintsugi_capabilities: library mode is not available: " + json.dumps(NO_GENERATOR),
            ],
        ),
        # A logic tree without a readable file, on a host that has the GPU, the bench and the
        # scorer. Every mode says the one thing it needs, and the server's note follows.
        (
            {
                **WITH_A_TREE,
                "modes": {
                    "analytical": {**NO_LOGIC, "does": "chooses a kernel", "writes": "Equality"},
                    "library": NO_LOGIC,
                    "gpu": {**GPU_MODE_OFF, "needs": NO_FILE},
                },
                "note": "The logic tree has no readable logic file: no mode can run.",
            },
            [
                "capabilities: this server reads existing logic",
                f"mode: analytical is not available: it needs {NO_FILE}",
                f"mode: library is not available: it needs {NO_FILE}",
                f"mode: gpu is not available: it needs {NO_FILE}",
                *SAID_OF_BACKENDS,
                "backend: gpu is available",
                f"backend: auto is {AUTO}",
                "note: The logic tree has no readable logic file: no mode can run.",
                "kintsugi_capabilities: library mode is not available: " + json.dumps(NO_LOGIC),
            ],
        ),
    ],
    ids=["no-generator", "no-logic-file"],
)
def test_client_says_why_it_cannot_build_before_it_stops(tmp_path, capabilities, said):
    """For a server without library mode, what it states, then the line the client stops with."""
    run = Run(tmp_path, kintsugi_capabilities=[{"document": capabilities}])
    assert run.status == 1 and run.calls() == START[:1]
    assert run.stdout.splitlines()[1:] == [*said, "server exit status: 0"]


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_client_can_always_print_what_the_server_says(tmp_path, monkeypatch, encoding):
    """A terminal escape, a lone surrogate and a character the output's encoding lacks are
    written as escapes, so the server's text neither moves the cursor nor stops the client."""
    monkeypatch.setenv("PYTHONIOENCODING", encoding)
    modes = {
        "gpu\x1b[2J": {"available": False, "needs": "a \ud800 GPU"},
        "library": {"available": True},
    }
    note = {"note": "caf\u00e9"} if encoding == "ascii" else {}
    capabilities = {"modes": modes, **note}
    run = Run(tmp_path, "--parse-only", kintsugi_capabilities=[{"document": capabilities}])
    assert run.status == 0, run.stderr
    assert run.stdout.splitlines() == [
        "server: stand-in 0",
        "capabilities: the server does not say whether it reads existing logic",
        "mode: library is available",
        "mode: gpu\\x1b[2J is not available: it needs a \\ud800 GPU",
        *(["note: caf\\xe9"] if note else []),
        "request: ready to build (mode library, next tool kintsugi_build_library)",
        "server exit status: 0",
    ]
    assert run.saved("capabilities.json") == capabilities  # the record keeps the text as sent


OTHER = {**JOB, "job_id": "library-2", "state": "succeeded"}
STUCK = {"code": -32603, "message": "stuck"}


@pytest.mark.parametrize(
    "answers, status, stdout, stderr",
    [
        # A JSON-RPC error, with the request's ID and without one.
        (
            {
                "kintsugi_freeze_check": [
                    {"reply": {"id": "same", "error": {"code": -32602, "message": "bad property"}}}
                ]
            },
            0,
            "result: CHECKS PASSED",
            'tools/call: {"code": -32602, "message": "bad property"}',
        ),
        (
            {
                "kintsugi_freeze_check": [
                    {
                        "reply": {
                            "jsonrpc": "2.0",  # the envelope the real server sends
                            "id": "same",
                            "error": {"code": -32602, "message": "bad property"},
                        }
                    }
                ]
            },
            0,
            "result: CHECKS PASSED",
            'tools/call: {"code": -32602, "message": "bad property"}',
        ),
        (
            {
                "kintsugi_parse_request": [
                    {"reply": {"id": None, "error": {"code": -32600, "message": "too large"}}}
                ]
            },
            0,
            "capabilities:",
            'tools/call: {"code": -32600, "message": "too large"}',
        ),
        # A response that answers nothing the client asked.
        (
            {"kintsugi_job": [{"reply": {"id": 99, "result": {"content": []}}}]},
            0,
            "\njob library-1: running\n",
            "tools/call: not an answer to request 6",
        ),
        ({"kintsugi_job": [{"reply": {"id": "same"}}]}, 0, "", "not an answer to request 6"),
        ({"kintsugi_job": [{"reply": {"id": "same", "result": []}}]}, 0, "", "not an answer to"),
        (
            {"kintsugi_job": [{"reply": {"id": "same", "result": {"content": "text"}}}]},
            0,
            "",
            "kintsugi_job: the result's content is not a list of blocks",
        ),
        # A tool's own error.
        (
            {"kintsugi_freeze_check": [{"document": {"error": "no freeze"}, "failed": True}]},
            0,
            'kintsugi_freeze_check failed: {"error": "no freeze"}',
            "",
        ),
        (
            {"kintsugi_job": [{"document": {"error": "unknown job"}, "failed": True}]},
            0,
            "",
            'kintsugi_job returned no job: {"error": "unknown job"}',
        ),
        (
            {"kintsugi_capabilities": [{"document": {"error": "probe"}, "failed": True}]},
            0,
            "",
            "kintsugi_capabilities failed",
        ),
        # No server, or a line that is no message.
        (
            {"kintsugi_job": [{"exit": 3}]},
            3,
            "\njob library-1: running\n",
            "no reply to tools/call",
        ),
        ({"kintsugi_job": [{"line": "a diagnostic"}]}, 0, "", "not a message: 'a diagnostic"),
        # An answer about another job, or an error flag on a job that did not fail.
        (
            {"kintsugi_job": [{"document": OTHER, "failed": True}]},
            0,
            "",
            "kintsugi_job answered for job library-2, not library-1",
        ),
        ({"kintsugi_job": [{"document": OTHER}]}, 0, "", "answered for job library-2"),
        (
            {"kintsugi_job": [{"document": {**JOB, "state": "succeeded"}, "failed": True}]},
            0,
            "",
            "kintsugi_job failed",
        ),
        ({"kintsugi_job": [{"document": {**JOB, "state": None}}]}, 0, "", "kintsugi_job failed"),
        (
            {"kintsugi_freeze_check": [{"document": {"job_id": "library-2", "verified": True}}]},
            0,
            "result: CHECKS PASSED",
            "kintsugi_freeze_check answered for job library-2, not library-1",
        ),
        # A line that is JSON but no message.
        ({"kintsugi_job": [{"line": "[1, 2]"}]}, 0, "", "not a message: '[1, 2]"),
        # A server that stops reading, so the next request cannot be sent.
        (
            {"kintsugi_parse_request": [{"document": READY, "leaves": True}]},
            0,
            "request: ready to build (mode library, next tool kintsugi_build_library)",
            "the server stopped before tools/call",
        ),
        # A server that outlives the end of its input is stopped, and how it ended is kept.
        (
            {"kintsugi_capabilities": [{"reply": {"id": "same", "error": STUCK}, "lingers": True}]},
            -signal.SIGTERM,
            "",
            'tools/call: {"code": -32603, "message": "stuck"}',
        ),
        # A later tool that asks instead of answering. Its question is shown and kept.
        (
            {"kintsugi_freeze_check": [{"document": {"needs_input": ["Which freeze?"]}}]},
            0,
            "kintsugi_freeze_check: the server asks:\n  - Which freeze?",
            "",
        ),
    ],
)
def test_client_fails_on_each_kind_of_error(tmp_path, answers, status, stdout, stderr):
    run = Run(tmp_path, "--then", "kintsugi_freeze_check", **answers)
    assert run.status == 1
    assert stdout in run.stdout and stderr in run.stderr
    if "kintsugi_freeze_check" in answers and "document" in answers["kintsugi_freeze_check"][0]:
        saved = answers["kintsugi_freeze_check"][0]["document"]
        assert run.saved("kintsugi_freeze_check.json") == saved
    if "kintsugi_job" in answers:  # no result is recorded for a job the answers do not describe
        assert not (run.out / "build-result.json").exists()
    assert run.transcript()[-1]["msg"] == {"server_exit": status}


@pytest.mark.parametrize(
    "arguments, tools, said",
    [
        (["--then", "kintsugi_promote"], TOOLS, "no tool named kintsugi_promote"),
        (
            [],
            {name: schema for name, schema in TOOLS.items() if name != "kintsugi_job"},
            "no tool named kintsugi_job",
        ),
        (["--poll", "601"], TOOLS, "kintsugi_job takes wait_seconds from 0 to 600, not 601"),
        (
            ["--then", 'kintsugi_evaluation_sizes={"drawz": 4}'],
            TOOLS,
            "kintsugi_evaluation_sizes takes no drawz",
        ),
        (
            ["--then", "kintsugi_evaluation_plan"],
            TOOLS,
            "kintsugi_evaluation_plan needs methodology",
        ),
        (
            [],
            {**TOOLS, "kintsugi_build_library": schema("description", description=TEXT)},
            "kintsugi_build_library takes no wait_seconds",
        ),
        ([], [3], "tools/list: the reply does not list tools"),
    ],
)
def test_client_finds_a_call_the_server_would_refuse_before_it_builds(
    tmp_path, arguments, tools, said
):
    run = Run(tmp_path, *arguments, tools=tools)
    assert run.status == 1 and said in run.stderr
    assert run.calls() == []


def test_client_reports_a_server_that_cannot_start(tmp_path):
    run = Run(tmp_path, server=[str(tmp_path / "absent-server")])
    assert run.status == 1 and "cannot start the server" in run.stderr


@pytest.mark.parametrize(
    "arguments",
    [
        ["--out", "out", "--request", REQUEST],
        ["--out", "out", "--request", REQUEST, "--"],
        ["--out", "out", "--request", " ", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--request-file", "request.txt", "--", "server"],
        ["--out", "out", "--request-file", "absent.txt", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--then", "kintsugi_job=[1]", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--then", "kintsugi_job=@absent", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--then", "../kintsugi_job", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--then=tool", "--then=tool", "--then=tool-2"]
        + ["--", "server"],
        ["--out", "out", "--request", REQUEST, "--then", "capabilities", "--", "server"],
        # The job is the one this session built.
        ["--out", "out", "--request", REQUEST, "--then", 'tool={"job_id": "library-0"}']
        + ["--", "server"],
        ["--out", "out", "--request", REQUEST, "--then", "tool=@with-job.json", "--", "server"],
        ["--out", "out", "--request", REQUEST, "--parse-only", "--then", "tool", "--", "server"],
        # A wait the server refuses would end a session whose job is running.
        *(
            ["--out", "out", "--request", REQUEST, f"--poll={poll}", "--", "server"]
            for poll in ("nan", "inf", "-inf", "-1", "0", "soon")
        ),
        ["--request", REQUEST, "--", "server"],
    ],
)
def test_client_usage_errors_start_nothing(tmp_path, arguments):
    (tmp_path / "with-job.json").write_text('{"draws": 4, "job_id": "library-0"}')
    process = subprocess.run(
        [sys.executable, "-B", CLIENT, *arguments], cwd=tmp_path, capture_output=True, timeout=120
    )
    assert process.returncode == 2 and b"usage:" in process.stderr
    assert not (tmp_path / "out").exists()


def test_client_refuses_an_output_directory_it_cannot_make(tmp_path):
    (tmp_path / "out").write_text("a file")
    run = Run(tmp_path)
    assert run.status == 2 and "--out:" in run.stderr
    assert (tmp_path / "out").read_text() == "a file"


def test_one_directory_records_one_session(tmp_path):
    first = Run(tmp_path, "--then", "kintsugi_freeze_check")
    assert first.status == 0, first.stderr
    records = first.records()
    waiting = {"kintsugi_parse_request": [{"document": {**READY, "ready": False}}]}
    again = Run(tmp_path, "--then", "kintsugi_freeze_check", **waiting)
    assert again.status == 2 and "holds an earlier session (mcp-transcript.jsonl" in again.stderr
    assert again.records() == records
    # One leftover answer is enough. It would sit beside the new session as if it were its own.
    for name in records:
        if name != "kintsugi_freeze_check.json":
            (first.out / name).unlink()
    again = Run(tmp_path, "--then", "kintsugi_freeze_check")
    assert again.status == 2 and "(kintsugi_freeze_check.json)" in again.stderr
    assert sorted(again.records()) == ["kintsugi_freeze_check.json"]
    # Files that are not records, such as the request, may be there already.
    (first.out / "kintsugi_freeze_check.json").rename(first.out / "request.txt")
    assert Run(tmp_path, "--then", "kintsugi_freeze_check").status == 0


def test_each_call_of_a_later_tool_keeps_its_answer(tmp_path):
    sizes = [{"document": {"cases": 4}}, {"document": {"cases": 8}}, {"document": {"cases": 16}}]
    run = Run(
        tmp_path,
        "--then",
        'kintsugi_evaluation_sizes={"draws": 4}',
        "--then",
        "kintsugi_freeze_check",
        "--then",
        'kintsugi_evaluation_sizes={"draws": 8}',
        "--then",
        "kintsugi_evaluation_sizes",
        kintsugi_evaluation_sizes=sizes,
    )
    assert run.status == 0, run.stderr
    assert run.saved("kintsugi_evaluation_sizes.json") == {"cases": 4}
    assert run.saved("kintsugi_evaluation_sizes-2.json") == {"cases": 8}
    assert run.saved("kintsugi_evaluation_sizes-3.json") == {"cases": 16}
    assert "kintsugi_evaluation_sizes: saved kintsugi_evaluation_sizes-2.json" in run.stdout


def test_later_tool_arguments_can_come_from_a_file(tmp_path):
    (tmp_path / "sizes.json").write_text('{"draws": 4}')
    run = Run(tmp_path, "--then", "kintsugi_evaluation_sizes=@sizes.json")
    assert run.status == 0, run.stderr
    assert run.calls()[-1] == ("kintsugi_evaluation_sizes", {"job_id": "library-1", "draws": 4})


@pytest.mark.parametrize(
    "text, saved",
    [('{"verified": true}', {"verified": True}), ("verified", "verified")],
    ids=["json", "words"],
)
def test_client_reads_an_answer_that_carries_text_alone(tmp_path, text, saved):
    """Without structured content the text is the document, as JSON if it parses, else as it is."""
    reply = {"id": "same", "result": {"content": [{"type": "text", "text": text}]}}
    run = Run(tmp_path, "--then", "kintsugi_freeze_check", kintsugi_freeze_check=[{"reply": reply}])
    assert run.status == 0, run.stderr
    assert run.saved("kintsugi_freeze_check.json") == saved


@pytest.mark.parametrize(
    "name, said",
    [
        ("mcp-transcript.jsonl", "cannot start the transcript:"),
        ("capabilities.json", "cannot write capabilities.json:"),
    ],
    ids=["transcript", "answer"],
)
def test_client_never_writes_a_record_through_a_link(tmp_path, name, said):
    out = tmp_path / "out"
    out.mkdir()
    (out / name).symlink_to(tmp_path / "elsewhere")  # dangling, so the directory holds no record
    run = Run(tmp_path)
    assert run.status == 1 and said in run.stderr
    assert not (tmp_path / "elsewhere").exists()


# Both, with the real server --------------------------------------------------------------


def real(tmp_path, *arguments):
    """Run the client through the launcher against the real server, on the CPU. The server
    needs NumPy, a declared test dependency, and these tests fail without it."""
    directory = tmp_path / "bin"
    directory.mkdir()
    executable(directory / "python3", f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    environment = {name: value for name, value in os.environ.items() if name not in MASKS}
    environment["PATH"] = f"{directory}{os.pathsep}{environment['PATH']}"
    return subprocess.run(
        [sys.executable, "-B", CLIENT, "--out", "out", *arguments]
        + ["--", LAUNCHER, "--work-dir", "out/work"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
    )


def library_mode(tmp_path):
    """Whether the real server could build a library, which needs the generator and the scorer.
    What it reports must be what this run has of them (``conftest.absent``), so a server that
    loses library mode with both present fails here."""
    capabilities = json.loads((tmp_path / "out" / "capabilities.json").read_text())
    assert capabilities["no_existing_logic"] is True
    assert capabilities["modes"]["analytical"]["available"] is False
    library = capabilities["modes"]["library"]
    assert library["available"] is (not conftest.absent()), (conftest.absent(), library)
    return library["available"]


def test_client_drives_the_real_server_through_the_launcher(tmp_path):
    """A request that names no architecture gets the server's questions."""
    process = real(tmp_path, "--request", "Build an Origami library")
    assert process.returncode == 1, process.stderr
    assert "server exit status: 0" in process.stdout
    parsed = tmp_path / "out" / "parsed-request.json"
    if library_mode(tmp_path):
        assert "kintsugi_parse_request: the server asks:" in process.stdout
        document = json.loads(parsed.read_text())
        assert document["ready"] is False and document["questions"]
    else:  # the client stops before it sends a request the server cannot build
        assert "kintsugi_capabilities: library mode is not available" in process.stdout
        assert not parsed.exists()
    # The guarded session closed its audit in the work directory the launcher was given.
    assert (tmp_path / "out" / "work" / "library-free-audit.json").is_file()


# The client asks the real server for more than its capabilities only when library mode is
# available. Each session below runs once and two tests read it. One checks what holds either
# way and the other, marked with this, what needs library mode.
needs_library_mode = pytest.mark.skipif(
    bool(conftest.absent()),
    reason="requires the TensileLite rocisa module and origami-score: "
    + "; ".join(conftest.absent().values()),
)


@pytest.fixture(scope="module")
def another_mode(tmp_path_factory):
    """The directory and the client run of a session whose request is for the analytical mode."""
    directory = tmp_path_factory.mktemp("another-mode")
    request = "fp16 NN gfx942 64x64x64 cpu only"
    return directory, real(directory, "--parse-only", "--request", request)


@pytest.fixture(scope="module")
def unreadable(tmp_path_factory):
    """A session whose request is longer than the server reads in one line."""
    directory = tmp_path_factory.mktemp("unreadable")
    (directory / "request.txt").write_text("x" * (1 << 22))
    return directory, real(directory, "--parse-only", "--request-file", "request.txt")


def test_the_client_stops_on_a_request_for_another_mode(another_mode):
    directory, process = another_mode
    assert process.returncode == 1, process.stderr
    library_mode(directory)  # the server reports what this run has


@needs_library_mode
def test_a_request_for_another_mode_is_not_ready_to_build(another_mode):
    directory, process = another_mode
    assert "mode analytical, next tool kintsugi_optimize_gemm" in process.stdout
    parsed = json.loads((directory / "out" / "parsed-request.json").read_text())
    assert parsed["ready"] is True  # ready, but for a tool this client does not call


def test_the_client_says_what_the_real_server_offers(another_mode):
    """The real server's answer in the client's words. The scripted payloads have its shape."""
    directory, process = another_mode
    said = process.stdout.replace("\n  ", " ").splitlines()  # a long line continues indented
    stated = json.loads((directory / "out" / "capabilities.json").read_text())
    assert said[1] == f"capabilities: {TREE}"
    for mode in ("analytical", "gpu"):
        assert f"mode: {mode} is not available: it needs {UNREAD}" in said
    needs = stated["modes"]["library"]["needs"]
    library = "available" if library_mode(directory) else f"not available: it needs {needs}"
    assert f"mode: library is {library}" in said
    # The launcher hides the GPUs, whatever the host has.
    assert f"backend: gpu is not available: masked by {', '.join(MASKS)}" in said
    for name in ("roofline", "origami-analytical", "formocast"):
        backend = stated["backends"][name]
        archs = ", ".join(backend["archs"])
        available = "available" + (f" for {archs}" if archs else "")
        state = available if backend["available"] else "not available"
        assert f"backend: {name} is {state}" in said
    assert f"backend: auto is {AUTO}" in said


def test_the_client_stops_on_a_request_the_real_server_cannot_read(unreadable):
    directory, process = unreadable
    assert process.returncode == 1
    library_mode(directory)  # the server reports what this run has


@needs_library_mode
def test_client_ends_when_the_real_server_refuses_a_request_it_cannot_read(unreadable):
    _, process = unreadable
    assert "request too large" in process.stderr
    assert "server exit status: 0" not in process.stdout  # the session ended on the error


def test_client_refuses_a_tool_or_argument_name_the_server_lacks_before_the_build(tmp_path):
    """The client checks a ``--then`` call against the names the server offers."""
    assert "kintsugi_evaluation_sizes" in TOOLS and "kintsugi_challenge_sizes" not in TOOLS
    unknown = Run(tmp_path, "--then", 'kintsugi_challenge_sizes={"draws": 4}')
    assert unknown.status == 1 and unknown.calls() == []
    assert "the server offers no tool named kintsugi_challenge_sizes" in unknown.stderr
    plan = schema("job_id", job_id=TEXT, acceptance_criteria={})
    tools = {**TOOLS, "kintsugi_evaluation_plan": plan}
    given = json.dumps({"gates": {"criteria": {"min_speedup": 1.0}}})
    (tmp_path / "argument").mkdir()
    run = Run(tmp_path / "argument", "--then", f"kintsugi_evaluation_plan={given}", tools=tools)
    assert run.status == 1 and run.calls() == []
    assert "kintsugi_evaluation_plan takes no gates" in run.stderr


@pytest.mark.parametrize(
    "offered, asked",
    [
        ("kintsugi_evaluation_sizes", "kintsugi_challenge_sizes"),
        ("kintsugi_challenge_sizes", "kintsugi_evaluation_sizes"),
    ],
    ids=["other-name-given", "other-name-offered"],
)
def test_client_never_calls_a_tool_by_another_name_than_the_one_given(tmp_path, offered, asked):
    """The client refuses, before the build, a tool the server offers only under another name.
    It never calls the tool by the server's name."""
    tools = {name: rule for name, rule in TOOLS.items() if name != "kintsugi_evaluation_sizes"}
    tools[offered] = schema("job_id", job_id=TEXT, draws={"type": "integer"})
    answers = {offered: [{"document": {**JOB, "cases": 4}}]}
    run = Run(tmp_path, "--then", f'{asked}={{"draws": 4}}', tools=tools, **answers)
    assert run.status == 1 and f"the server offers no tool named {asked}" in run.stderr
    assert run.calls() == []
    assert not list(run.out.glob("kintsugi_*.json"))  # and no record under either name
    # A tool the server offers under neither name is refused before the build as well.
    gone = {name: rule for name, rule in tools.items() if name != offered}
    (tmp_path / "refused").mkdir()
    refused = Run(tmp_path / "refused", "--then", asked, tools=gone)
    assert refused.status == 1 and f"the server offers no tool named {asked}" in refused.stderr
    assert refused.calls() == []


def test_client_never_gives_an_argument_another_name_than_the_one_given(tmp_path):
    """The client refuses, before the build, an argument the tool advertises only under another
    name. It never sends the argument under the server's name."""
    criteria = {"criteria": {"min_speedup": 1.0}}
    other = {**TOOLS, "kintsugi_evaluation_plan": schema("job_id", job_id=TEXT, gates={})}
    given = json.dumps({"acceptance_criteria": criteria})
    run = Run(tmp_path, "--then", f"kintsugi_evaluation_plan={given}", tools=other)
    assert run.status == 1 and run.calls() == []
    assert "kintsugi_evaluation_plan takes no acceptance_criteria" in run.stderr


def test_client_calls_a_tool_and_its_arguments_by_the_names_given(tmp_path):
    """What the server offers is called as it was given, with the job's ID added, and the
    record of the call keeps the tool's name."""
    sizes = {"kintsugi_evaluation_sizes": [{"document": {**JOB, "cases": 4}}]}
    run = Run(tmp_path, "--then", 'kintsugi_evaluation_sizes={"draws": 4}', **sizes)
    assert run.status == 0, run.stderr
    assert run.calls()[-1] == ("kintsugi_evaluation_sizes", {"job_id": "library-1", "draws": 4})
    assert run.saved("kintsugi_evaluation_sizes.json") == {**JOB, "cases": 4}
    criteria = {"criteria": {"min_speedup": 1.0}}
    plan = schema("job_id", job_id=TEXT, acceptance_criteria={})
    tools = {**TOOLS, "kintsugi_evaluation_plan": plan}
    given = json.dumps({"acceptance_criteria": criteria})
    (tmp_path / "argument").mkdir()
    run = Run(tmp_path / "argument", "--then", f"kintsugi_evaluation_plan={given}", tools=tools)
    assert run.status == 0, run.stderr
    called = ("kintsugi_evaluation_plan", {"job_id": "library-1", "acceptance_criteria": criteria})
    assert run.calls()[-1] == called
