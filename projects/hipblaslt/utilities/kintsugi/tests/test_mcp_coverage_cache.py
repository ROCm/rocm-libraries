# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The MCP server's ``--coverage-cache``. Every server keeps the matrix of
kintsugi_problem_type_support there, whether or not it reads existing logic. Server processes
over fake probes; CPU only."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import coverage

from .advisor_cases import cpu_environment

UTILITIES = Path(__file__).resolve().parents[2]
ARCH = "gfx0000"  # no such architecture, so its probes and digests are the fake ones
# Each kind of server, with its option and the name its client calls the tool by.
MODES = {
    "normal": ([], "kintsugi_problem_type_support"),
    "no-existing-logic": (["--no-existing-logic"], "kintsugi_problem_type_support"),
}
MARK = "coverage-cache-report "
WAIT = 300

# The server's ``main`` as the command runs it, up to the transport loop. In its place it
# reports the cache directory the session's first call finds, then makes that call, of the
# tool by the name it is given, over probes that are counted.
SERVER = """
import json
import sys

from kintsugi.mcp import server

MARK, ARCH, TOOL = sys.argv[1:4]
LABELS = {"a->a/a": {"key": ["A"] * 4}, "b->b/b": {"key": ["B"] * 4}}


def serve(self, *streams):
    from kintsugi.advisor.zeroshot import coverage

    found = coverage._cache_dir()
    probed = []

    def probe(arch, label, layout="NN"):
        probed.append((label, layout))
        verdict = {"status": "excluded", "served": False, "reason": "rule"}
        return dict(verdict, type=label, layout=layout, key=LABELS[label]["key"])

    coverage.preflight = lambda arch: None
    coverage.candidates = lambda: LABELS
    coverage.probe = probe
    coverage.layouts = lambda label: ("NN", "NT")
    coverage._same_kernel = lambda *args: None
    coverage.asm_caps = lambda arch: {"HasX": True}
    coverage.fp8_encodings = lambda arch: frozenset({"OCP"})
    coverage.scorer_digest = coverage.profile_digest = lambda arch: "fixed"
    coverage.generator_digest = coverage.source_digest = lambda: "fixed"
    coverage._MX[ARCH] = {}  # no MX case, so none is probed
    reply = self.call_tool({"name": TOOL, "arguments": {"arch": ARCH}})
    if reply["isError"]:
        raise SystemExit(reply["content"][0]["text"])
    report = reply["structuredContent"]
    said = {
        "cache_dir": None if found is None else str(found),
        "probes": len(probed),
        "report": {name: report[name] for name in ("arch", "candidates", "pairs", "excluded")},
    }
    print(MARK + json.dumps(said), file=sys.stderr)
    raise SystemExit(7)


server.Server.serve = serve
sys.exit(server.main(sys.argv[4:]))
"""


def start(tmp_path, mode, *arguments, environment=None):
    """What a server of ``mode`` reports, started in ``tmp_path`` with ``arguments``."""
    environ = cpu_environment()  # none of the caller's Kintsugi settings
    # The server starts in another directory, so the import path is absolute.
    inherited = filter(None, environ.get("PYTHONPATH", "").split(os.pathsep))
    environ["PYTHONPATH"] = os.pathsep.join(
        [str(UTILITIES), *(str(Path(entry).resolve()) for entry in inherited)]
    )
    environ.update(environment or {})
    options, tool = MODES[mode]
    command = [sys.executable, "-B", "-c", SERVER, MARK, ARCH, tool, "--work-dir", "work", *options]
    done = subprocess.run(
        [*command, *map(str, arguments)],
        cwd=tmp_path,
        env=environ,
        capture_output=True,
        text=True,
        timeout=WAIT,
    )
    said = [line for line in done.stderr.splitlines() if line.startswith(MARK)]
    assert done.returncode == 7 and len(said) == 1, done.stderr[-2000:]
    return json.loads(said[0][len(MARK) :])


def stored(directory):
    """The matrix files of a cache directory."""
    return sorted(Path(directory).glob("matrix-*.json"))


@pytest.mark.parametrize("mode", MODES)
def test_the_option_names_the_coverage_cache_of_every_server(tmp_path, mode):
    """The first server probes and stores the matrix where the option says; the next server,
    given the same directory, reads it and probes nothing."""
    cache = (tmp_path / "cache").resolve()
    first = start(tmp_path, mode, "--coverage-cache", "cache")  # relative to where it starts
    assert first["cache_dir"] == str(cache) and first["probes"] == 4
    assert first["report"]["arch"] == ARCH and first["report"]["candidates"] == 2
    assert len(stored(cache)) == 1
    assert start(tmp_path, mode, "--coverage-cache", cache) == dict(first, probes=0)


@pytest.mark.parametrize("mode", MODES)
def test_the_option_overrides_the_environments_directory(tmp_path, mode):
    named = {coverage.CACHE_ENV: str(tmp_path / "environment")}
    said = start(tmp_path, mode, "--coverage-cache", tmp_path / "option", environment=named)
    assert said["cache_dir"] == str((tmp_path / "option").resolve())
    assert len(stored(tmp_path / "option")) == 1 and not (tmp_path / "environment").exists()


@pytest.mark.parametrize("mode", MODES)
def test_a_directory_that_cannot_be_resolved_costs_only_the_probes(tmp_path, mode):
    """With a link that leads back to itself the server starts and probes, keeps nothing, and
    does not use the environment's directory instead."""
    loop, environment = tmp_path.resolve() / "loop", tmp_path / "environment"
    loop.symlink_to(loop)
    environment.mkdir()
    named = {coverage.CACHE_ENV: str(environment)}
    said = start(tmp_path, mode, "--coverage-cache", loop, environment=named)
    # No directory or, on a Python whose resolve() reports no loop, the link as it is.
    assert said["cache_dir"] in (None, str(loop)) and said["probes"] == 4
    assert loop.is_symlink() and not list(environment.iterdir())
    assert not list(tmp_path.rglob("matrix-*.json"))


@pytest.mark.parametrize("mode", MODES)
def test_without_the_option_the_cache_is_the_environments_or_none(tmp_path, mode):
    none = start(tmp_path, mode)
    assert none["cache_dir"] is None and none["probes"] == 4
    assert not list(tmp_path.rglob("matrix-*.json"))  # nothing is kept, so every server probes
    assert start(tmp_path, mode) == none
    named = {coverage.CACHE_ENV: str(tmp_path / "environment")}
    first = start(tmp_path, mode, environment=named)
    assert first == dict(none, cache_dir=named[coverage.CACHE_ENV])
    assert len(stored(tmp_path / "environment")) == 1
    assert start(tmp_path, mode, environment=named) == dict(first, probes=0)
