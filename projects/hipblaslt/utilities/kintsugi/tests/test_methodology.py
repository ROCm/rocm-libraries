# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The default GPU evaluation methodology, its overrides and replacement, and what a plan and
its results record of them; CPU fakes only."""

import copy
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from kintsugi import launch
from kintsugi.advisor import models
from kintsugi.advisor.spec import TYPE_BYTES
from kintsugi.advisor.zeroshot import evaluation, guard, methodology
from kintsugi.mcp import server as server_module
from kintsugi.mcp.server import Server, arguments
from kintsugi.mcp.tools import InvalidArguments

from . import zeroshot_fakes as fakes
from .advisor_cases import cpu_environment
from .test_mechanized import session_guard  # noqa: F401 - session_guard is the session fixture
from .test_mechanized import (  # noqa: F401 - session_guard is the session fixture
    BAR,
    LABEL,
    _challenge,
    _frozen_job,
    _record,
    _replay,
    _rows,
    _trace,
    _write,
)
from .test_mechanized import methodology as replacement

ARCH = "gfx1201"


def _source(path):
    """A hipBLASLt source file, read at import, since the tests run under a guard that denies it."""
    found = Path(__file__).resolve().parents[3] / path
    return found.read_text() if found.is_file() else None


CLIENT = _source("clients/bench/src/client.cpp")
HOST = _source("library/src/amd_detail/rocblaslt/src/tensile_host.cpp")
README = _source("clients/bench/README.md")
TYPE_STRINGS = _source("library/src/amd_detail/include/hipblaslt_type_strings.hpp")
INITIALIZATIONS = _source("clients/common/include/hipblaslt_datatype2string.hpp")
FLUSH_ON = {"settings": {"icache_flush": {"value": True}}}
SMALL = {"m": 64, "n": 64, "k": 64}
UTILITIES = Path(__file__).resolve().parents[2]
# What hipblaslt-bench --help prints for the options the default uses, written out here. No
# template is read to make it. test_the_capture_of_these_tests_is_the_in_tree_benchs compares
# it with the bench's README.
BENCH_HELP = """\
--sizem |-m <value>        Specific matrix size: the number of rows or columns in matrix.
--sizen |-n <value>        Specific matrix the number of rows or columns in matrix
--sizek |-k <value>        Specific matrix size: the number of columns in A and rows in B.
--alpha <value>            specifies the scalar alpha
--beta <value>             specifies the scalar beta
--a_type <value>           Precision of matrix A.
--b_type <value>           Precision of matrix B.
--c_type <value>           Precision of matrix C.
--d_type <value>           Precision of matrix D.
--compute_type <value>     Precision of computation.
--initialization <value>   Initialize matrix data.
--transA <value>           N = no transpose, T = transpose, C = conjugate
--transB <value>           N = no transpose, T = transpose, C = conjugate
--batch_count <value>      Number of matrices.
--iters |-i <value>        Iterations to run inside timing loop
--cold_iters |-j <value>   Cold Iterations to run before entering the timing loop
--algo_method <value>      Use different algorithm search API.
--requested_solution <value> Requested solution num.
--print_kernel_info        Print solution, kernel name, solution index and SolutionUID.
--rotating <value>         Use rotating memory blocks for each iteration, size in MB.
--use_gpu_timer            Use hipEventElapsedTime to profile elapsed time.
--flush                    Flush icache
--help |-h                 produces this help message
"""
# The options the default's run-time conditions state, as the same output lists them.
BENCH_HELP += """\
--lda <value>              Leading dimension of matrix A.
--ldb <value>              Leading dimension of matrix B.
--ldc <value>              Leading dimension of matrix C.
--ldd <value>              Leading dimension of matrix D.
--stride_a <value>         Specific stride of strided_batched matrix A, second dimension * leading dimension.
--stride_b <value>         Specific stride of strided_batched matrix B, second dimension * leading dimension.
--stride_c <value>         Specific stride of strided_batched matrix C, second dimension * leading dimension.
--stride_d <value>         Specific stride of strided_batched matrix D, second dimension * leading dimension.
--batch_mode <value>       Strided Batched GEMM or General Batched GEMM.
--activation_type <value>  Options: none, gelu, relu, swish, clamp
--bias_type <value>        Precision of bias vector.
--bias_source <value>      Choose bias source: a, b, d
--bias_vector              Apply bias vector
--scaleA <value>           Apply scale for A buffer.
--scaleB <value>           Apply scale for B buffer.
--scaleC <value>           Apply scale for C buffer.
--scaleD <value>           Apply scale for D buffer.
--scaleAlpha_vector        Apply scaleAlpha vector
--device_scalar_alpha      Read alpha as one scalar from device memory
--c_equal_d                C and D are stored in same memory
--workspace <value>        Set fixed workspace memory size (bytes) instead of using hipblaslt managed memory
"""
TIMING = methodology.default()["steps"]["timing"]["command"]
# What the default's conditions add to the timing command, written out here by condition.
DEFAULT_ARGUMENTS = {
    "beta": " --beta 1 --c_equal_d",
    "c_differs_from_d": " --beta 1",
    "c_equals_d": " --c_equal_d",
    "bias_f32_r": " --bias_vector --bias_type f32_r",
    "bias_f16_r": " --bias_vector --bias_type f16_r",
    "activation_gelu": " --activation_type gelu",
    "activation_relu": " --activation_type relu",
    "activation_silu": " --activation_type swish",
    "activation_clamp": " --activation_type clamp",
    "alpha_vector": " --scaleAlpha_vector",
    "alpha_device_scalar": " --device_scalar_alpha",
    "general_batched": " --batch_mode 1",
}


def _without(capture, option):
    """``capture`` without the line of ``option``."""
    return "".join(line for line in capture.splitlines(True) if not line.startswith(option + " "))


def _timing(old, new):
    """An override of the default timing command with ``old`` replaced by ``new``."""
    assert old in TIMING
    return {"steps": {"timing": {"command": TIMING.replace(old, new)}}}


def _setting(name, **entry):
    return {"settings": {name: entry}}


def _plan(server, job, **call):
    return server.handlers.call("kintsugi_evaluation_plan", dict(job_id=job["job_id"], **call))


def _planned(tmp_path, monkeypatch, server=None, **call):
    """A frozen job with a challenge set, planned with the default unless ``call`` says so."""
    monkeypatch.setattr(evaluation, "scorer_identity", lambda: fakes.SCORER_MODULE)
    monkeypatch.setattr(evaluation, "predict", _replay())
    monkeypatch.setattr(evaluation, "predict_baseline", fakes.baseline_replay)
    fakes.install(monkeypatch, labels=(LABEL,))
    server = fakes.server(tmp_path, **(server or {}))
    job = server.handlers.call(
        "kintsugi_build_library",
        {"description": f"an Origami library of every data type for {ARCH}", "wait_seconds": 60},
    )
    _challenge(server, job)
    out = Path(job["result"]["out_dir"])
    return server, job, out, _plan(server, job, **call)


def _stored(out):
    return json.loads((out / "evaluation/plan.json").read_text())


# --- the shipped default ---------------------------------------------------------------------


def test_the_default_is_complete_and_says_where_every_entry_comes_from():
    document = methodology.default()
    steps, settings, validation = methodology.check(document)
    assert validation == {"validated": False, "detail": "no bench --help capture"}
    # No document says how a result reports the request the bench issued.
    assert set(steps) == set(methodology.STEPS)
    assert set(settings) == set(methodology.SETTINGS) - {"request_capture"}
    values = {name: entry["value"] for name, entry in settings.items()}
    assert values["initialization"] == "trig_float" and values["rotating_buffer"] == 512
    assert values["icache_flush"] is False and values["gpu_timer"] is False
    assert values["iterations"] == {"target_ms": 100, "overhead_us": 6}
    assert values["warmup_iterations"] == {"iterations_divided_by": 1}
    assert values["aggregation"] == "geomean" and values["condition_sizes"] == 1
    # What no document states is labelled so; no shipped entry is an override.
    statuses = {name: entry["status"] for name, entry in {**steps, **settings}.items()}
    assert statuses == {
        "timing": "inferred",
        "library_load_proof": "inferred",
        "initialization": "owner-instruction",
        "rotating_buffer": "documented",
        "icache_flush": "inferred",
        "gpu_timer": "inferred",
        "iterations": "inferred",
        "warmup_iterations": "documented",
        "type_names": "documented",
        "library_dirs": "inferred",
        "load_evidence": "inferred",
        "uid_capture": "documented",
        "condition_sizes": "inferred",
        "aggregation": "documented",
    }
    stated = document["conditions"]
    assert all(len(entry["source"]) > 40 for entry in {**steps, **settings, **stated}.values())
    identity = methodology.default_identity()
    assert identity["version"] == 5 and identity["sha256"] == methodology.canonical(document)


def test_the_default_is_one_copy_without_an_architecture_or_a_dataset():
    text = methodology.DEFAULT_FILE.read_text()
    assert not re.search(r"gfx\d", text)

    def lists(value):
        if isinstance(value, dict):
            return any(lists(item) for item in value.values())
        return isinstance(value, list)

    # No list anywhere, so nothing here can hold the rows of an evaluation dataset.
    assert not lists(json.loads(text))


def test_synthesis_does_not_read_the_methodology():
    package = Path(methodology.__file__).parent
    readers = {
        path.name
        for path in package.glob("*.py")
        if re.search(r"\bmethodology\b", path.read_text())
    }
    assert readers == {"methodology.py", "evaluation.py", "acceptance.py", "conditions.py"}


def _options(source):
    """``{long name: takes a value}`` and the short names of the bench's option table."""
    found, short = {}, set()
    pattern = r'\("([A-Za-z_0-9]+)(?:,(\w))?",\s*(value<bool>|bool_switch|valueVec|value)?'
    for name, letter, kind in re.findall(pattern, source):
        # bool_switch is the parser's name for value<bool>, and neither reads a word.
        found[name] = kind not in ("value<bool>", "bool_switch")
        if letter:
            short.add(letter)
    return found, short


def test_every_flag_of_the_default_is_an_option_of_the_in_tree_bench():
    if CLIENT is None or README is None:
        pytest.skip("the bench sources are not checked out")
    options, short = _options(CLIENT)
    document = methodology.default()
    # {condition} renders the arguments of a condition, or nothing, so each is read on its own.
    command = document["steps"]["timing"]["command"].replace(" {condition}", "")
    tokens = re.sub(r"\{[^}]*\}", "VALUE", command).split()
    tokens = tokens[tokens.index("hipblaslt-bench") + 1 :]  # after the environment
    stated = [entry["arguments"] for entry in document["conditions"].values()]
    for words in (tokens, *(re.sub(r"\{[^}]*\}", "VALUE", found).split() for found in stated)):
        for index, token in enumerate(words):
            if not token.startswith("-"):
                continue
            valued = index + 1 < len(words) and not words[index + 1].startswith("-")
            if token.startswith("--"):
                # A flag that is given a value takes one; a bare flag is a switch.
                assert options.get(token[2:]) is valued, token
            else:
                assert token[1:] in short and valued, token
    for name, entry in document["settings"].items():
        if "flag" in entry:
            assert options.get(entry["flag"][2:]) is False, name  # a switch takes no value
    assert methodology.check(document, README)[2] == {
        "validated": True,
        "detail": "every flag is in the capture; not a bench command: library_load_proof",
    }
    initializations = re.search(r'"initialization",.*?"Options: ([^"]*)"', CLIENT, re.S)
    assert document["settings"]["initialization"]["value"] in initializations.group(1)


def test_the_capture_of_these_tests_is_the_in_tree_benchs():
    ours = methodology.Capture(BENCH_HELP).arity
    assert ours["--iters"] is True and ours["-i"] is True and ours["--flush"] is False
    if README is None:
        pytest.skip("the bench sources are not checked out")
    theirs = methodology.Capture(README).arity
    assert {option: theirs.get(option) for option in ours} == ours


def test_what_kintsugi_knows_of_the_bench_is_what_its_sources_say():
    bench = methodology.RUNNERS["hipblaslt-bench"]
    names = methodology.default()["settings"]["type_names"]["value"]
    for kind, table in names.items():
        assert all(name in bench.types[kind][char] for char, name in table.items())
    assert all(char in TYPE_BYTES for table in bench.types.values() for char in table)
    if CLIENT is None or TYPE_STRINGS is None or INITIALIZATIONS is None:
        pytest.skip("the bench sources are not checked out")
    options, _ = _options(CLIENT)
    long = {f"-{letter}": name for name, letter in re.findall(r'\("(\w+),(\w)"', CLIENT)}
    for option, placeholder in bench.options.items():
        name = option[2:] if option.startswith("--") else long[option]
        assert options[name] is True, option  # it takes a value
        assert bench.options[f"--{name}"] == placeholder  # an alias carries the same thing
    assert all(options[flag[2:]] is False for flag in bench.switches)
    for earlier, option in bench.legacy.items():  # the bench rewrites it before it parses
        assert fakes.rewrites(CLIENT, earlier, option)
        # The pin fails for a client that compares without assigning, or parses first.
        assert not fakes.rewrites(CLIENT.replace("argv[i] = b_c;", ""), earlier, option)
        assert not fakes.rewrites(CLIENT.replace("    fix_batch(argc, argv);", ""), earlier, option)
        assert option in bench.options and earlier[2:] not in options
    for name in ("iters", "cold_iters", "rotating"):  # signed 32-bit counts
        assert re.search(rf'\("{name}(,\w)?",\s*value<int32_t>', CLIENT), name
    assert all(high == 2**31 - 1 for _, high in bench.limits.values())
    parser = INITIALIZATIONS.split("string2hipblaslt_initialization(const std::string& value)")
    accepted = set(re.findall(r'value == "(\w+)"', parser[1].split("std::optional<")[0]))
    assert accepted == bench.names["initialization"]
    storage, compute = TYPE_STRINGS.split("string_to_hipblas_computetype(const")[:2]
    for kind, source in (("storage", storage), ("compute", compute)):
        assert all(f'"{n}"' in source for found in bench.types[kind].values() for n in found)
    for variable in bench.unset:
        assert f'getenv("{variable}")' in CLIENT
    # No argument is read as anything but an exact option name.
    assert "is not defined" in _source("clients/bench/include/program_options.hpp")


def test_the_library_loads_from_the_directory_the_bench_variable_names():
    bench = methodology.RUNNERS["hipblaslt-bench"]
    if HOST is None:
        pytest.skip("the library sources are not checked out")

    def bound(host):  # the library reads the variable and loads from the directory it names
        return re.search(
            r"const char\* (\w+) = \w*getenv\w*\(\"%s\", \w+\); if\(\1\) \{ "
            r"(?:if\([^{}]*\) \{[^{}]*\} )?path = \1; \}" % bench.library,
            " ".join(host.split()),
        )

    assert f'getenv_impl("{bench.library}"' in HOST  # the lookup is the environment getter's
    assert bound(HOST) and not bound(HOST.replace("path = env;", ""))
    assert not bound(HOST.replace("rocblaslt_secure_getenv_impl(", "strchr("))  # no lookup


def test_the_default_type_names_are_the_launchers_and_the_bench_parsers():
    names = methodology.default()["settings"]["type_names"]["value"]
    for char, name in launch.BENCH_TYPES.items():
        assert names["storage"][char] == name
    if TYPE_STRINGS is None:
        pytest.skip("the library sources are not checked out")
    storage, compute = TYPE_STRINGS.split("string_to_hipblas_computetype(const")[:2]
    assert all(f'"{name}"' in storage for name in names["storage"].values())
    assert all(f'"{name}"' in compute for name in names["compute"].values())


# --- default, overrides, replacement ---------------------------------------------------------


def test_without_a_choice_the_default_is_the_methodology():
    found = methodology.resolve()
    assert found["document"] == methodology.default()
    assert found["source"] == "built-in default" and found["overridden"] == []
    assert found["base"] == dict(methodology.default_identity(), by="default")
    assert found["overrides"] == [] and found["not_applied"] == []


def test_a_partial_override_changes_one_value_and_keeps_every_other_default():
    default = methodology.default()
    found = methodology.resolve(methodology.select(overrides=FLUSH_ON))
    document = found["document"]
    methodology.check(document)
    changed = document["settings"].pop("icache_flush")
    kept = default["settings"].pop("icache_flush")
    assert document == default
    # The flag and the note stay; the default's source does not describe the overridden value.
    assert changed == dict(kept, value=True, status="override", source="call override")
    assert found["source"] == "built-in default with overrides"
    assert found["overridden"] == [
        {"path": "settings.icache_flush.value", "from": False, "to": True, "by": "call"}
    ]
    assert methodology.default()["settings"]["icache_flush"]["value"] is False


def test_an_override_merges_into_a_value_and_keeps_a_source_it_states():
    patch = {
        "settings": {
            "iterations": {
                "value": {"target_ms": 50},
                "source": "lab note 7",
                "status": "documented",
            }
        }
    }
    found = methodology.resolve(methodology.select(overrides=patch))
    entry = found["document"]["settings"]["iterations"]
    assert entry["value"] == {"target_ms": 50, "overhead_us": 6}
    assert (entry["source"], entry["status"]) == ("lab note 7", "documented")
    paths = {change["path"]: change for change in found["overridden"]}
    assert paths["settings.iterations.value.target_ms"]["from"] == 100
    assert set(paths) == {
        "settings.iterations.value.target_ms",
        "settings.iterations.source",
        "settings.iterations.status",
    }
    # A rule replaced by a count is one change, and the count is every case's.
    fixed = methodology.resolve(
        methodology.select(overrides={"settings": {"iterations": {"value": 40}}})
    )
    assert fixed["document"]["settings"]["iterations"]["value"] == 40
    assert fixed["overridden"][0]["from"] == {"target_ms": 100, "overhead_us": 6}


def test_an_override_of_the_provenance_alone_is_recorded_and_not_relabelled():
    patch = {"settings": {"icache_flush": {"status": "documented", "source": "team wiki, p. 3"}}}
    found = methodology.resolve(methodology.select(overrides=patch))
    entry = found["document"]["settings"]["icache_flush"]
    assert (entry["value"], entry["status"], entry["source"]) == (
        False,
        "documented",
        "team wiki, p. 3",
    )
    assert {change["path"] for change in found["overridden"]} == {
        "settings.icache_flush.status",
        "settings.icache_flush.source",
    }
    same = methodology.resolve(
        methodology.select(overrides={"settings": {"rotating_buffer": {"value": 512}}})
    )
    assert same["source"] == "built-in default" and same["overridden"] == []
    assert same["document"] == methodology.default()


def test_the_servers_overrides_come_first_and_a_call_overrides_them():
    server = {
        "overrides": {
            "settings": {"rotating_buffer": {"value": 0}, "icache_flush": {"value": True}}
        }
    }
    call = {"settings": {"icache_flush": {"value": False}, "gpu_timer": {"value": True}}}
    found = methodology.resolve(methodology.select(overrides=call, server=server))
    settings = found["document"]["settings"]
    assert settings["rotating_buffer"]["value"] == 0
    assert settings["rotating_buffer"]["source"] == "server override"
    assert settings["icache_flush"]["value"] is False and settings["gpu_timer"]["value"] is True
    assert settings["icache_flush"]["source"] == "call override"
    assert [(c["path"], c["by"], c["from"], c["to"]) for c in found["overridden"]] == [
        ("settings.rotating_buffer.value", "server", 512, 0),
        ("settings.icache_flush.value", "server", False, True),
        ("settings.icache_flush.value", "call", True, False),
        ("settings.gpu_timer.value", "call", False, True),
    ]
    assert [layer["by"] for layer in found["overrides"]] == ["server", "call"]


def test_null_removes_an_entry_and_the_result_is_still_checked():
    command = methodology.default()["steps"]["timing"]["command"].replace("{gpu_timer} ", "")
    patch = {"settings": {"gpu_timer": None}, "steps": {"timing": {"command": command}}}
    found = methodology.resolve(methodology.select(overrides=patch))
    methodology.check(found["document"])
    assert "gpu_timer" not in found["document"]["settings"]
    removed = next(c for c in found["overridden"] if c["path"] == "settings.gpu_timer")
    assert removed["to"] is None and removed["from"]["flag"] == "--use_gpu_timer"
    assert found["document"]["steps"]["timing"]["status"] == "override"
    # Removing the setting alone leaves a command that uses it; a required one cannot go.
    for patch, words in (
        ({"settings": {"gpu_timer": None}}, "undeclared settings .'gpu_timer'"),
        ({"settings": {"initialization": None}}, "initialization: missing"),
    ):
        document = methodology.resolve(methodology.select(overrides=patch))["document"]
        with pytest.raises(methodology.EvaluationError, match=words):
            methodology.check(document)


def test_a_complete_methodology_replaces_the_default_and_the_servers_layers():
    document = replacement()
    server = {"overrides": FLUSH_ON, "methodology": None}
    found = methodology.resolve(methodology.select(document, server=server))
    assert found["document"] == document and found["overridden"] == []
    assert found["source"] == "replacement (call)"
    assert found["base"] == {
        "by": "call",
        "sha256": methodology.canonical(document),
        "document": document,
    }
    assert found["not_applied"] == ["server overrides"]
    with pytest.raises(methodology.EvaluationError, match="not both"):
        methodology.select(document, FLUSH_ON)
    # The server's own replacement is the base of a call's overrides.
    layered = methodology.resolve(
        methodology.select(overrides=FLUSH_ON, server={"methodology": document})
    )
    assert layered["source"] == "replacement (server)"  # the fixture's flush is already on
    off = {"settings": {"icache_flush": {"value": False}}}
    layered = methodology.resolve(
        methodology.select(overrides=off, server={"methodology": document})
    )
    assert layered["source"] == "replacement (server) with overrides"
    assert (
        layered["document"]["settings"]["rotating_buffer"]
        == document["settings"]["rotating_buffer"]
    )
    for bad in ([], "default", 3):
        with pytest.raises(
            methodology.EvaluationError, match="must be a kintsugi.eval-methodology/2"
        ):
            methodology.resolve(methodology.select(bad))


@pytest.mark.parametrize(
    "patch, words",
    [
        ([], "give an object"),
        ({"schema": methodology.SCHEMA}, "unknown section 'schema'"),
        ({"setting": {}}, "unknown section 'setting'"),
        ({"settings": []}, "settings must be an object"),
        (
            {"settings": {"flush": {"value": True}}},
            "unknown setting 'flush'; known: initialization",
        ),
        ({"steps": {"verify": {"command": "x"}}}, "unknown step 'verify'; known: timing"),
        ({"settings": {"icache_flush": True}}, "must be an object of fields"),
        ({"settings": {"icache_flush": {"valeu": True}}}, r"unknown fields \['valeu'\]"),
        ({"steps": {"timing": {"value": "x"}}}, r"unknown fields \['value'\]"),
    ],
)
def test_an_override_naming_something_unknown_is_refused(patch, words):
    with pytest.raises(methodology.EvaluationError, match="overrides refused: .*" + words):
        methodology.resolve(methodology.select(overrides=patch))


@pytest.mark.parametrize(
    "name, entry, words",
    [
        ("initialization", {"value": ""}, "initialization: no value"),
        ("initialization", {"value": 3}, "initialization: value must be a name"),
        # A value cannot carry a flag past the --help check.
        ("initialization", {"value": "hpl --verify"}, "initialization: value must be a name"),
        ("icache_flush", {"flag": "--flush --verify"}, "icache_flush: a switch names the one flag"),
        (
            "type_names",
            {"value": {"storage": {"S": "f32_r --verify"}}},
            "type_names: value must be",
        ),
        ("rotating_buffer", {"value": -1}, "rotating_buffer: value must be a non-negative"),
        ("rotating_buffer", {"value": "512"}, "rotating_buffer: value must be"),
        ("rotating_buffer", {"value": True}, "rotating_buffer: value must be"),
        ("icache_flush", {"value": "yes"}, "icache_flush: value must be true or false"),
        ("icache_flush", {"value": 1}, "icache_flush: value must be true or false"),
        ("icache_flush", {"flag": "flush"}, "icache_flush: a switch names the one flag"),
        ("rotating_buffer", {"flag": "--rotating"}, "only a true or false setting has a flag"),
        ("iterations", {"value": 0}, "iterations: value must be a positive integer"),
        ("iterations", {"value": 2.5}, "iterations: value must be"),
        ("iterations", {"value": {"target_ms": 0}}, "iterations: value must be"),
        ("iterations", {"value": {"target_s": 1}}, "iterations: value must be"),
        ("iterations", {"value": {"overhead_us": float("inf")}}, "iterations: value must be"),
        ("iterations", {"value": {"device": "fast"}}, "iterations: device holds"),
        ("iterations", {"value": {"device": {}}}, "iterations: device holds"),
        ("iterations", {"value": {"device": {"clock_ghz": 2.0}}}, "iterations: device holds"),
        ("iterations", {"value": {"device": {"hbm_gbps": 0}}}, "iterations: device.hbm_gbps"),
        (
            "iterations",
            {"value": {"device": {"peak_tflops": {"f16": "fast"}}}},
            "iterations: device.peak_tflops rates",
        ),
        # A class the device model never looks up would be recorded and change nothing.
        (
            "iterations",
            {"value": {"device": {"peak_tflops": {"fp32": 1}}}},
            "iterations: device.peak_tflops has no type class fp32; the classes are f64",
        ),
        ("iterations", {"value": {"target_ms": 1e307}}, "target_ms is not a positive number"),
        # What the bench cannot hold or does not accept.
        ("iterations", {"value": 2**31}, "setting iterations: the count is 1 to 2147483647"),
        ("warmup_iterations", {"value": 2**31}, "warmup_iterations: the count is 0 to"),
        ("rotating_buffer", {"value": 2**31}, "rotating_buffer: the count is 0 to 2147483647"),
        ("initialization", {"value": "not_a_mode"}, "initialization: the value is one of"),
        # A setting is rendered through the option that means it, under the name it has.
        (
            "icache_flush",
            {"value": True, "flag": "--use_gpu_timer"},
            "icache_flush: its flag is --flush",
        ),
        (
            "type_names",
            {"value": {"storage": {"F8": "f32_r"}}},
            "the storage name of F8 is f8_r, not f32_r",
        ),
        ("type_names", {"value": {"storage": {"Q": "q_r"}}}, "no storage name of Q is known"),
        ("icache_flush", {"flag": []}, "icache_flush: a switch names the one flag"),
        ("library_dirs", {"value": {"baseline": None}}, "library_dirs: value must be"),
        (
            "library_dirs",
            {"value": {"zero-shot": "lib", "baseline": "lib/"}},
            "library_dirs: value must be .*two different plain paths",
        ),
        ("load_evidence", {"value": 3}, "load_evidence: value must be a description"),
        ("warmup_iterations", {"value": -1}, "warmup_iterations: value must be"),
        ("warmup_iterations", {"value": {"iterations_divided_by": 0}}, "warmup_iterations: value"),
        ("warmup_iterations", {"value": {"times": 2}}, "warmup_iterations: value must be"),
        ("type_names", {"value": {"storage": {"S": 4}}}, "type_names: value must be"),
        ("uid_capture", {"value": False}, "uid_capture: value must be"),
        ("aggregation", {"value": "median"}, 'aggregation: value must be "geomean"'),
        ("iterations", {"status": "guessed"}, "iterations: status must be one of"),
        ("iterations", {"source": " "}, "iterations: no source"),
        ("iterations", {"note": 3}, "iterations: a note is text"),
    ],
)
def test_an_invalid_override_is_refused_once_merged(name, entry, words):
    found = methodology.resolve(methodology.select(overrides={"settings": {name: entry}}))
    with pytest.raises(methodology.EvaluationError, match="methodology refused: .*" + words):
        methodology.check(found["document"])


@pytest.mark.parametrize(
    "change, words",
    [
        ({"extra": 1}, r"unknown fields \['extra'\]"),
        (
            {"settings": {"verify": {"value": 1, "source": "s", "status": "inferred"}}},
            "setting verify: unknown",
        ),
        (
            {"steps": {"sweep": {"command": "c", "source": "s", "status": "inferred"}}},
            "step sweep: unknown",
        ),
        ({"steps": {"timing": {"bench": "no"}}}, "bench must be true or false"),
        ({"steps": {"timing": {"bench": False}}}, "timing: it is a bench command"),
        (
            {"steps": {"timing": {"command": "bench {m} {n} {k} {library_dir} {type} {layout}"}}},
            "does not bind initialization, rotating_buffer",
        ),
        (
            {"steps": {"library_load_proof": {"command": "sha256sum {library_dir} {iterations}"}}},
            "no value in this step",
        ),
        ({"steps": {"timing": {"command": "env -u"}}}, "env -u is followed by the name"),
        ({"steps": {"timing": {"command": "A=1 --flag"}}}, "the command names no executable"),
    ],
)
def test_a_methodology_naming_something_unknown_is_refused(change, words):
    document = methodology.default()
    for key, value in change.items():
        if isinstance(value, dict):
            for name, entry in value.items():
                document[key][name] = dict(document[key].get(name, {}), **entry)
        else:
            document[key] = value
    with pytest.raises(methodology.EvaluationError, match=words):
        methodology.check(document)


@pytest.mark.parametrize(
    "patch, words",
    [
        # A field that is not a plain name renders a word no check saw.
        (_timing("{initialization}", "{initialization:.0}"), "must be a plain {name}"),
        (_timing("{initialization}", "{initialization!d}"), "must be a plain {name}"),
        (_timing("{initialization}", "{initialization} {}"), "placeholder {} must be"),
        (_timing("{initialization}", "{initialization:{bogus}}"), "must be a plain {name}"),
        (_timing("{m}", "{m.real}"), "placeholder {m.real} must be a plain"),
        (_timing("{m}", "{0}"), "placeholder {0} must be a plain"),
        (_timing("{initialization}", "{{initialization}}"), "a doubled brace"),
        (_timing("{initialization}", "{initialization"), "malformed template"),
        # A word is one argument. An option and its value, or a quoted option, are not one.
        (_timing("--iters {iterations}", "--iters{iterations}"), "not the name of an option"),
        (_timing("--print_kernel_info", "'--unexpected'"), "not plain arguments"),
        (_timing("--print_kernel_info", "--print_kernel_info;true"), "not plain arguments"),
        (_timing("--alpha 1", "--alpha=1"), "the value of an option is the next word"),
        (_timing("--beta 0", "--beta 0 1"), "1: a value no option takes"),
        (_timing("{icache_flush}", "--rotating{icache_flush}"), "it stands alone"),
        (_timing("{icache_flush}", "{icache_flush}{gpu_timer}"), "it stands alone"),
        # An option of the bench carries the one setting it means.
        (
            _timing("--cold_iters {warmup_iterations}", "--cold_iters {iterations}"),
            "--cold_iters takes {warmup_iterations}",
        ),
        (_timing("--iters {iterations}", "-i 5 --splitk {iterations}"), "-i takes {iterations}"),
        (_timing("--iters {iterations}", "--splitk {iterations}"), "is the value of --iters or -i"),
        (_timing("{icache_flush}", "--flush"), "--flush is rendered by the setting icache_flush"),
        (_timing("-m {m}", "-m {n}"), "-m takes {m}"),
        # With the tuning variable set the bench flushes without its flag.
        (_timing("-u HIPBLASLT_TUNING_FILE ", ""), "starts with env -u HIPBLASLT_TUNING_FILE"),
        (
            _timing(
                "HIPBLASLT_TENSILE_LIBPATH", "HIPBLASLT_TUNING_FILE=t HIPBLASLT_TENSILE_LIBPATH"
            ),
            "starts with env -u HIPBLASLT_TUNING_FILE",
        ),
    ],
)
def test_a_command_the_bench_would_not_read_as_recorded_is_refused(patch, words):
    for capture in (None, BENCH_HELP):
        found = methodology.resolve(methodology.select(overrides=patch))
        with pytest.raises(methodology.EvaluationError) as refused:
            methodology.check(found["document"], capture)
        assert "methodology refused: step timing: " in str(refused.value)
        assert words in str(refused.value)


def test_the_capture_decides_the_options_a_command_may_emit():
    default = methodology.default()
    validated = {
        "validated": True,
        "detail": "every flag is in the capture; not a bench command: library_load_proof",
    }
    assert methodology.check(default, BENCH_HELP)[2] == validated
    # The flag of a switch that is off is in no command, so the capture need not hold it.
    for flag, name in (("--flush", "icache_flush"), ("--use_gpu_timer", "gpu_timer")):
        capture = _without(BENCH_HELP, flag)
        assert flag not in capture
        assert methodology.check(default, capture)[2] == validated
        on = methodology.resolve(methodology.select(overrides=_setting(name, value=True)))
        assert methodology.check(on["document"], BENCH_HELP)[2] == validated
        with pytest.raises(methodology.EvaluationError, match=f"flags absent .*'{flag}'"):
            methodology.check(on["document"], capture)
    for option in ("--iters", "--print_kernel_info", "-m"):
        with pytest.raises(methodology.EvaluationError, match="flags absent from the bench"):
            methodology.check(default, _without(BENCH_HELP, option).replace(" |-m", ""))
    # An option the bench lists is one on a line of its own, not a word of its prose.
    prose = _without(BENCH_HELP, "--print_kernel_info") + "see also --print_kernel_info\n"
    with pytest.raises(methodology.EvaluationError, match="flags absent .*print_kernel_info"):
        methodology.check(default, prose)
    added = methodology.resolve(
        methodology.select(overrides=_timing("--print_kernel_info", "--unexpected"))
    )
    methodology.check(added["document"])  # nothing to check it against
    with pytest.raises(methodology.EvaluationError, match="flags absent .*'--unexpected'"):
        methodology.check(added["document"], BENCH_HELP)
    # The earlier spelling of the batch count is the option the bench rewrites it to.
    earlier = methodology.resolve(
        methodology.select(overrides=_timing("--batch_count {batch}", "--batch {batch}"))
    )
    assert methodology.check(earlier["document"], BENCH_HELP)[2] == validated
    wrong = methodology.resolve(
        methodology.select(overrides=_timing("--batch_count {batch}", "--batch {m}"))
    )
    with pytest.raises(methodology.EvaluationError, match="--batch_count takes {batch}"):
        methodology.check(wrong["document"])
    # A negative number is a value, with an exponent in either case and with its sign.
    for number in ("-1", "-.5", "-1e-3", "-1E+2"):
        signed = methodology.resolve(
            methodology.select(overrides=_timing("--alpha 1", f"--alpha {number}"))
        )
        assert methodology.check(signed["document"], BENCH_HELP)[2] == validated
    # The capture says which options take a value.
    for patch, words in (
        (_timing("--print_kernel_info", "--print_kernel_info 1"), "takes no value .1."),
        (_timing("--alpha 1", "--alpha"), "--alpha takes a value"),
        (_timing("--requested_solution 1", "--requested_solution"), "takes a value"),
    ):
        found = methodology.resolve(methodology.select(overrides=patch))
        methodology.check(found["document"])
        with pytest.raises(methodology.EvaluationError, match=words):
            methodology.check(found["document"], BENCH_HELP)


@pytest.mark.parametrize(
    "command, words",
    [
        ("hipblaslt-bench --iters12964", "flags absent .*--iters12964"),
        ("hipblaslt-bench --initialization --algo_method heuristic", "--initialization takes a"),
        ("hipblaslt-bench --iters 5 --unexpected", "flags absent .*--unexpected"),
        ("hipblaslt-bench --iters 2147483648", "--iters 2147483648: the count is 1 to"),
        ("hipblaslt-bench --iters 0", "--iters 0: the count is 1 to 2147483647"),
        ("hipblaslt-bench -j 2147483648", "-j 2147483648: the count is 0 to"),
        ("hipblaslt-bench --flush true", "--flush takes no value"),
        ("hipblaslt-bench --iters 5 6", "6: a value no option takes"),
        ("env -u X A=1", "names no executable"),
    ],
)
def test_a_rendered_command_is_checked_word_by_word(command, words):
    capture = methodology.Capture(BENCH_HELP)
    assert re.search(words, "; ".join(methodology.rendered_problems(command, capture)))
    assert methodology.rendered_problems("hipblaslt-bench --iters 5 --flush", capture) == []
    # A runner Kintsugi does not know is read for its option names only.
    other = methodology.Capture("  --iters N\n  --fast\n")
    assert methodology.rendered_problems("mybench run --iters 5 6 --fast", other) == []
    assert "--slow" in methodology.rendered_problems("mybench --slow", other)[0]


def test_a_placeholder_can_render_a_group_of_options(monkeypatch):
    """With a case placeholder registered as standing alone, the template is accepted with
    it, and its words are checked like any other once the command is rendered."""
    monkeypatch.setattr(methodology, "CASE", (*methodology.CASE, "extra"))
    monkeypatch.setattr(methodology, "STANDALONE", {*methodology.STANDALONE, "extra"})
    patch = _timing("--print_kernel_info", "{extra} --print_kernel_info")
    document = methodology.resolve(methodology.select(overrides=patch))["document"]
    assert methodology.check(document, BENCH_HELP)[2]["validated"] is True
    glued = _timing("--print_kernel_info", "--beta{extra}")
    with pytest.raises(methodology.EvaluationError, match="{extra} is whole words or nothing"):
        methodology.check(methodology.resolve(methodology.select(overrides=glued))["document"])
    capture = methodology.Capture(BENCH_HELP + "--bias_vector  Apply bias vector\n")
    command = "env -u HIPBLASLT_TUNING_FILE hipblaslt-bench --iters 5 {} --print_kernel_info"
    assert methodology.rendered_problems(command.format(""), capture) == []
    assert methodology.rendered_problems(command.format("--bias_vector"), capture) == []
    for words, wrong in (
        ("--bias_vector 1", "--bias_vector takes no value"),
        ("--bias", "flags absent .*--bias"),
        ("--alpha", "--alpha takes a value"),
    ):
        assert re.search(
            wrong, "; ".join(methodology.rendered_problems(command.format(words), capture))
        )


def test_a_step_no_plan_renders_is_refused_not_dropped(tmp_path, monkeypatch):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    step = methodology.Step(frozenset(), per_case=False)
    monkeypatch.setitem(methodology.STEPS, "inventory", step)
    document = methodology.default()
    document["steps"]["inventory"] = {
        "command": "ls evaluation",
        "bench": False,
        "source": "operator note",
        "status": "inferred",
    }
    methodology.check(document)  # the document itself is complete
    with pytest.raises(evaluation.EvaluationError, match="no plan renders .* inventory"):
        evaluation.check_methodology(document)
    for tool, call in (
        ("kintsugi_evaluation_methodology", {}),
        ("kintsugi_evaluation_plan", {"job_id": job["job_id"]}),
    ):
        with pytest.raises(InvalidArguments, match="no plan renders the registered step inv"):
            server.handlers.call(tool, dict(call, methodology=document))
    assert not (out / "evaluation/plan.json").exists()


# The default's iteration rule and its type names read TensileLite's table of problem types
# for each case they render (methodology._problem_type). A test that renders a case of the
# default, or plans with it, carries the generator mark.


@pytest.mark.generator
def test_a_new_setting_needs_no_change_to_the_merge(monkeypatch):
    added = methodology.Setting(methodology._value(methodology._count, "a count"))
    monkeypatch.setitem(methodology.SETTINGS, "workspace_mb", added)
    document = methodology.default()
    document["settings"]["workspace_mb"] = {
        "value": 128,
        "source": "bench default",
        "status": "inferred",
    }
    document["steps"]["timing"]["command"] += " --workspace {workspace_mb}"
    monkeypatch.setattr(methodology, "_default_text", lambda: json.dumps(document))
    patch = {"settings": {"workspace_mb": {"value": 256}}}
    found = methodology.resolve(methodology.select(overrides=patch))
    methodology.check(found["document"])
    assert found["overridden"] == [
        {"path": "settings.workspace_mb.value", "from": 128, "to": 256, "by": "call"}
    ]
    values, _ = methodology.Rendering(found["document"], ARCH).case(LABEL, "NN", SMALL)
    assert values["workspace_mb"] == 256
    with pytest.raises(methodology.EvaluationError, match="workspace_mb: value must be a count"):
        methodology.check(
            methodology.resolve(
                methodology.select(overrides={"settings": {"workspace_mb": {"value": "big"}}})
            )["document"]
        )


# --- what the architecture and the problem derive --------------------------------------------


def _case(overrides=None, label=LABEL, size=SMALL, arch=ARCH, layout="NT"):
    found = methodology.resolve(methodology.select(overrides=overrides))
    methodology.check(found["document"])
    rendering = methodology.Rendering(found["document"], arch)
    values, per_case = rendering.case(label, layout, size)
    assert per_case.pop("library_dir") == values["library_dir"] == "evaluation/libraries/zero-shot"
    return values, per_case, rendering.derived


@pytest.mark.generator
@pytest.mark.parametrize(
    "label, names",
    [
        ("f32->f32/f32", ["f32_r", "f32_r", "f32_r", "f32_r", "f32_r"]),
        ("f32->f32/xf32", ["f32_r", "f32_r", "f32_r", "f32_r", "xf32_r"]),
        ("f16->f16/f32", ["f16_r", "f16_r", "f16_r", "f16_r", "f32_r"]),
        ("bf16->bf16/f32", ["bf16_r", "bf16_r", "bf16_r", "bf16_r", "f32_r"]),
        ("f8->b8/f32", ["f8_r", "f8_r", "bf8_r", "bf8_r", "f32_r"]),
        ("f8xb8->f8/f32", ["f8_r", "bf8_r", "f8_r", "f8_r", "f32_r"]),
        ("f8n->b8n/f32", ["f8_fnuz_r", "f8_fnuz_r", "bf8_fnuz_r", "bf8_fnuz_r", "f32_r"]),
        ("f64->f64/f64", ["f64_r", "f64_r", "f64_r", "f64_r", "f64_r"]),
    ],
)
def test_the_bench_names_of_a_problems_types_come_from_the_table(label, names):
    values, _, _ = _case(label=label)
    assert [values[name] for name in methodology.TYPE_NAMES] == names


@pytest.mark.generator
def test_a_type_without_a_bench_name_is_refused_not_guessed():
    with pytest.raises(methodology.EvaluationError, match="no bench name for the storage type F4"):
        _case(label="fp4->f32/f32")
    for count in ({}, {"settings": {"iterations": {"value": 3}}}):
        with pytest.raises(methodology.EvaluationError, match="a: it is not a problem type"):
            _case(count, label="a")
    named = {"settings": {"type_names": {"value": {"storage": {"F4": "f4_r"}}}}}
    values, _, _ = _case(named, label="fp4->f32/f32")
    assert values["a_type"] == "f4_r" and values["d_type"] == "f32_r"  # merged into the table


@pytest.mark.generator
def test_the_iteration_rule_sizes_each_case_from_the_architectures_device():
    values, per_case, derived = _case()
    device = models.hardware(ARCH)
    assert derived["arch"] == ARCH and derived["device"]["hbm_gbps"] == device.hbm_gbps
    assert derived["device"]["source"].startswith(device.source)
    flops, size = 2 * 64**3, 64 * 64 * 3  # one byte per element of A, B and D
    each = max(flops / (device.peak_tflops["f8"] * 1e12), size / (device.hbm_gbps * 1e9)) * 1e6 + 6
    assert per_case == {
        "iterations": math.ceil(100_000 / each),
        "warmup_iterations": math.ceil(100_000 / each),
    }
    assert 16_000 < per_case["iterations"] <= 16_667  # the overhead bounds a tiny case
    big = {"m": 30000, "n": 30000, "k": 30000}
    assert _case(size=big)[1] == {"iterations": 1, "warmup_iterations": 1}
    batched = _case(size=dict(m=2048, n=2048, k=2048, batch=8))[1]["iterations"]
    assert batched < _case(size=dict(m=2048, n=2048, k=2048))[1]["iterations"]
    # The other recorded warm-up, and a fixed warm-up.
    fifth = {"settings": {"warmup_iterations": {"value": {"iterations_divided_by": 5}}}}
    assert _case(fifth)[1]["warmup_iterations"] == math.ceil(per_case["iterations"] / 5)
    none = {"settings": {"warmup_iterations": {"value": 0}}}
    assert _case(none)[0]["warmup_iterations"] == 0
    assert values["icache_flush"] == "" and values["gpu_timer"] == ""
    assert _case(FLUSH_ON)[0]["icache_flush"] == "--flush"


@pytest.mark.generator
def test_a_count_or_a_device_overrides_the_rule():
    fixed = {"settings": {"iterations": {"value": 1000}}}
    values, per_case, derived = _case(fixed)
    assert per_case == {"iterations": 1000, "warmup_iterations": 1000}
    assert derived == {"arch": ARCH}  # no device limit was used
    slow = {"settings": {"iterations": {"value": {"device": {"peak_tflops": {"f8": 1.0}}}}}}
    size = {"m": 4096, "n": 4096, "k": 4096}
    _, per_case, derived = _case(slow, size=size)
    assert per_case["iterations"] < _case(size=size)[1]["iterations"]
    # One class's rate is laid over the nominal table, and the other classes keep theirs.
    nominal = models.hardware(ARCH)
    assert derived["device"]["peak_tflops"] == dict(nominal.peak_tflops, f8=1.0)
    assert derived["device"]["hbm_gbps"] == nominal.hbm_gbps
    assert derived["device"]["source"].endswith("with the rule's device on top")
    assert set(derived["device"]) == {"name", "hbm_gbps", "peak_tflops", "source", "use"}
    other = _case(slow, label="f16->f16/f32", size=size)[1]["iterations"]
    assert other == _case(label="f16->f16/f32", size=size)[1]["iterations"]


@pytest.mark.generator
def test_an_architecture_without_device_limits_needs_a_count_or_a_device():
    with pytest.raises(methodology.EvaluationError, match="no device limits for gfx0000"):
        _case(arch="gfx0000")
    assert _case({"settings": {"iterations": {"value": 30}}}, arch="gfx0000")[1]["iterations"] == 30
    for partial in ({"hbm_gbps": 100.0}, {"peak_tflops": {"f16": 8.0}}):
        given = {"settings": {"iterations": {"value": {"device": partial}}}}
        with pytest.raises(methodology.EvaluationError, match="no device limits for gfx0000"):
            _case(given, arch="gfx0000")
    device = {"hbm_gbps": 100.0, "peak_tflops": {"f16": 8.0}}
    given = {"settings": {"iterations": {"value": {"device": device}}}}
    _, per_case, derived = _case(given, arch="gfx0000")
    assert per_case["iterations"] > 1 and derived["device"]["source"] == "given with the rule"
    # Without a rate for the case's class, or a 16-bit one to derive it from, nothing is sized.
    device = {"hbm_gbps": 100.0, "peak_tflops": {"f32": 8.0}}
    given = {"settings": {"iterations": {"value": {"device": device}}}}
    with pytest.raises(methodology.EvaluationError, match="no peak rate for its type class"):
        _case(given, arch="gfx0000")


# --- the plan and the results ----------------------------------------------------------------


@pytest.mark.generator
def test_a_plan_without_a_methodology_uses_the_default(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, acceptance_criteria=BAR)
    document = _stored(out)
    record = document["methodology"]
    assert plan["methodology"]["source"] == record["source"] == "built-in default"
    assert record["document"] == methodology.default() and record["overridden"] == []
    assert record["base"] == dict(methodology.default_identity(), by="default")
    assert (
        record["sha256"]
        == methodology.canonical(record["document"])
        == plan["methodology"]["sha256"]
    )
    assert record["derived"]["device"]["name"] == models.hardware(ARCH).name
    assert "document" not in plan["methodology"]
    assert document["schema"] == "kintsugi.eval-plan/4"
    for entry in document["steps"]["timing"]:
        m, n, k, batch = entry["case"].split("@")[0].split(":")[2].split("x")
        trans_a, trans_b = entry["layout"]
        count = entry["iterations"]
        assert entry["warmup_iterations"] == count >= 1
        # Each side's command names the library directory of that side, and nothing else
        # tells the two apart.
        assert entry["library_dir"] == f"evaluation/libraries/{entry['side']}"
        # A case under a run-time condition is the same command with the condition's
        # arguments after it.
        stated = DEFAULT_ARGUMENTS[entry["condition"]] if entry.get("condition") else ""
        assert bool(stated) == (entry["sample"] == "condition")
        assert entry["options"] == (
            "env -u HIPBLASLT_TUNING_FILE -u TENSILE_SOLUTION_SELECTION_METHOD "
            "-u TENSILE_PREDICTION_LIB "
            f"HIPBLASLT_TENSILE_LIBPATH=evaluation/libraries/{entry['side']} hipblaslt-bench "
            f"-m {m} -n {n} -k {k} --batch_count {batch} --transA {trans_a} --transB {trans_b} "
            "--a_type f8_r --b_type f8_r --c_type bf8_r --d_type bf8_r --compute_type f32_r "
            "--alpha 1 --beta 0 --initialization trig_float --algo_method heuristic "
            f"--requested_solution 1 --rotating 512 --cold_iters {count} --iters {count} "
            "--print_kernel_info" + stated
        )
    proof = document["steps"]["library_load_proof"]
    # The command checks the frozen logic files; what shows the load is recorded on each side.
    assert proof["command"] == "sha256sum -c libraries.sha256"
    settings = methodology.default()["settings"]
    assert proof["evidence"] == {
        "collect": settings["load_evidence"]["value"],
        "library_dirs": {side: f"evaluation/libraries/{side}" for side in methodology.SIDES},
    }
    assert "HIPBLASLT_LOG_LEVEL=4" in proof["evidence"]["collect"]
    assert (
        "passes without a built library"
        in record["document"]["steps"]["library_load_proof"]["note"]
    )
    assert proof["libraries"] == (out / "libraries.sha256").read_text().splitlines()
    assert set(document["steps"]) == {"timing", "library_load_proof"}  # no step tests an output


@pytest.mark.generator
def test_overrides_reach_the_commands_and_the_plan_says_what_changed(tmp_path, monkeypatch):
    server = {"evaluation_overrides": {"settings": {"rotating_buffer": {"value": 256}}}}
    call = {"settings": {"icache_flush": {"value": True}, "iterations": {"value": 7}}}
    _, _, out, plan = _planned(tmp_path, monkeypatch, server=server, methodology_overrides=call)
    document = _stored(out)
    record = document["methodology"]
    assert plan["methodology"]["source"] == "built-in default with overrides"
    changed = [(c["path"], c["by"], c["to"]) for c in plan["methodology"]["overridden"]]
    assert changed == [
        ("settings.rotating_buffer.value", "server", 256),
        ("settings.icache_flush.value", "call", True),
        ("settings.iterations.value", "call", 7),
    ]
    assert record["overridden"] == plan["methodology"]["overridden"]
    assert [layer["by"] for layer in record["overrides"]] == ["server", "call"]
    for entry in document["steps"]["timing"]:
        assert "--rotating 256 --flush --cold_iters 7 --iters 7 " in entry["options"]
        assert "--initialization trig_float " in entry["options"]  # the rest of the default
    settings = record["document"]["settings"]
    untouched = set(settings) - {"rotating_buffer", "icache_flush", "iterations"}
    assert all(settings[name] == methodology.default()["settings"][name] for name in untouched)
    assert "device" not in record["derived"]


def test_a_replacement_is_planned_as_given_and_recorded_as_one(tmp_path, monkeypatch):
    server = {"evaluation_overrides": FLUSH_ON}
    _, _, out, plan = _planned(tmp_path, monkeypatch, server=server, methodology=replacement())
    record = _stored(out)["methodology"]
    assert plan["methodology"]["source"] == record["source"] == "replacement (call)"
    assert record["document"] == replacement() and record["base"]["by"] == "call"
    assert record["not_applied"] == plan["methodology"]["not_applied"] == ["server overrides"]
    assert all(e["options"].startswith("fakebench time ") for e in _stored(out)["steps"]["timing"])


@pytest.mark.generator
def test_each_side_reports_the_command_of_its_own_library(tmp_path, monkeypatch):
    dirs = {"zero-shot": "./lib-zero-shot", "baseline": "./lib-baseline"}
    call = _setting("library_dirs", value=dirs)
    server, job, out, plan = _planned(tmp_path, monkeypatch, methodology_overrides=call)
    receipt, timing = plan["plan_sha256"], _stored(out)["steps"]["timing"]
    for entry in timing:
        assert f"HIPBLASLT_TENSILE_LIBPATH={dirs[entry['side']]} " in entry["options"]
        assert entry["library_dir"] == dirs[entry["side"]]
    assert plan["methodology"]["overridden"][0]["path"] == "settings.library_dirs.value.zero-shot"
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]

    def mismatches(name, change):
        rows = _rows(out, receipt)
        for row in rows:
            if "options" in row:
                row["options"] = change(row["options"])
        found = _record(server, job, _write(out, rows, name=name), receipt)
        return [
            why
            for why in found["reasons"]
            if why.startswith("the command differs from the planned one")
        ]

    # With each side given the other's library, no row reports its planned command.
    swap = {dirs["zero-shot"]: dirs["baseline"], dirs["baseline"]: dirs["zero-shot"]}
    swapped = mismatches(
        "swapped", lambda text: re.sub(r"\./lib-[\w-]+", lambda m: swap[m[0]], text)
    )
    assert len(swapped) == len(timing)
    # The library unbound, as the template writes it.
    unbound = mismatches("unbound", lambda text: re.sub(r"\./lib-[\w-]+", "{library_dir}", text))
    assert len(unbound) == len(timing)
    # The right library and another argument.
    other = mismatches("argument", lambda text: text.replace("--rotating 512", "--rotating 256"))
    assert len(other) == len(timing)
    one = _rows(out, receipt)
    one[0]["options"] = one[0]["options"].replace("--alpha 1", "--alpha 2")
    found = _record(server, job, _write(out, one, name="one"), receipt)
    assert [why for why in found["reasons"] if "mismatch" in why or "differs" in why] == [
        f"the command differs from the planned one: {timing[0]['id']}"
    ]


@pytest.mark.generator
def test_a_count_the_bench_cannot_hold_publishes_no_plan(tmp_path, monkeypatch):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    # The rule is valid; what it gives a case is known only when the case is rendered.
    rule = _setting("iterations", value={"target_ms": 1e300, "overhead_us": 0})
    shown = server.handlers.call("kintsugi_evaluation_methodology", {"methodology_overrides": rule})
    assert shown["document"]["settings"]["iterations"]["value"]["target_ms"] == 1e300
    with pytest.raises(InvalidArguments, match=r"the timing command of .* refused: --cold_iters"):
        _plan(server, job, methodology_overrides=rule)
    with pytest.raises(InvalidArguments, match="the count is 1 to 2147483647"):
        _plan(server, job, methodology_overrides=rule)
    assert not (out / "evaluation/plan.json").exists()
    assert _plan(server, job)["methodology"]["source"] == "built-in default"


@pytest.mark.generator
@pytest.mark.parametrize(
    "call, words",
    [
        (
            {"methodology_overrides": {"settings": {"flush": {"value": True}}}},
            "unknown setting 'flush'",
        ),
        (
            {"methodology_overrides": _setting("icache_flush", value=True, flag="--use_gpu_timer")},
            "icache_flush: its flag is --flush",
        ),
        (
            {"methodology_overrides": _setting("type_names", value={"storage": {"F8": "f32_r"}})},
            "the storage name of F8 is f8_r, not f32_r",
        ),
        (
            {"methodology_overrides": _setting("initialization", value="not_a_mode")},
            "initialization: the value is one of",
        ),
        (
            {"methodology_overrides": _setting("iterations", value=2147483648)},
            "iterations: the count is 1 to 2147483647",
        ),
        (
            {"methodology_overrides": _setting("iterations", value={"target_ms": 1e307})},
            "target_ms is not a positive number",
        ),
        (
            {"methodology_overrides": _setting("icache_flush", flag=[])},
            "icache_flush: a switch names the one flag",
        ),
        (
            {"methodology_overrides": _timing("{initialization}", "{initialization:.0}")},
            "must be a plain {name}",
        ),
        (
            {"methodology_overrides": _timing("--iters {iterations}", "--iters{iterations}")},
            "not the name of an option",
        ),
        (
            {
                "methodology_overrides": _timing("--print_kernel_info", "--unexpected"),
                "bench_help": BENCH_HELP,
            },
            "flags absent from the bench --help capture: .'--unexpected'.",
        ),
        (
            {
                "methodology_overrides": _setting(
                    "iterations", value={"device": {"peak_tflops": {"fp32": 1}}}
                )
            },
            "has no type class fp32",
        ),
        (
            {"methodology_overrides": {"settings": {"rotating_buffer": {"value": -5}}}},
            "rotating_buffer: value must be",
        ),
        (
            {"methodology_overrides": {"steps": {"timing": {"command": "hipblaslt-bench --fast"}}}},
            "does not bind",
        ),
        ({"methodology_overrides": FLUSH_ON, "methodology": replacement()}, "not both"),
        (
            {"methodology": {"schema": "kintsugi.eval-methodology/1"}},
            "must be a kintsugi.eval-methodology/2",
        ),
        (
            {"methodology_overrides": FLUSH_ON, "bench_help": "usage: bench\n"},
            "flags absent from the bench --help",
        ),
    ],
)
def test_a_refused_methodology_publishes_no_plan(tmp_path, monkeypatch, call, words):
    server, job, out, _ = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,)), None, None, None
    server, job, out = server
    _challenge(server, job)
    with pytest.raises(InvalidArguments, match=words):
        _plan(server, job, **call)
    assert not (out / "evaluation/plan.json").exists()
    assert _plan(server, job)["methodology"]["source"] == "built-in default"


@pytest.mark.generator
def test_a_plan_whose_methodology_record_was_edited_is_never_read(tmp_path, monkeypatch):
    server, job, out, plan = _planned(tmp_path, monkeypatch, methodology_overrides=FLUSH_ON)
    path = out / "evaluation/plan.json"
    original = path.read_text()
    edits = {
        "source": lambda record: record.update(source="built-in default"),
        "overridden": lambda record: record.update(overridden=[]),
        "value": lambda record: record["document"]["settings"]["rotating_buffer"].update(value=0),
        "overrides": lambda record: record["overrides"][0]["document"]["settings"].update(
            gpu_timer={"value": True}
        ),
        "derived": lambda record: record["derived"]["device"].update(hbm_gbps=1.0),
    }
    path.chmod(0o644)
    for name, edit in edits.items():
        document = json.loads(original)
        edit(document["methodology"])
        path.write_text(json.dumps(document, indent=1) + "\n")
        with pytest.raises(evaluation.EvaluationError, match="changed after it was issued"):
            evaluation.check_plan(out, evaluation._verified(out)[1])
        acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
        assert acceptance["checks"]["plan"]["status"] == "fail", name
    path.write_text(original)
    assert evaluation.check_plan(out, evaluation._verified(out)[1])[1] == plan["plan_sha256"]
    # A plan made under another shipped default says so instead of being re-read as this one.
    shipped = methodology.default()
    shipped["settings"]["rotating_buffer"]["value"] = 1024
    monkeypatch.setattr(methodology, "_default_text", lambda: json.dumps(shipped))
    with pytest.raises(
        evaluation.EvaluationError, match="issued under default methodology version 5"
    ):
        evaluation.check_plan(out, evaluation._verified(out)[1])


@pytest.mark.generator
def test_the_results_and_the_promotion_check_carry_the_methodology(tmp_path, monkeypatch):
    call = {"settings": {"warmup_iterations": {"value": {"iterations_divided_by": 5}}}}
    helped = BENCH_HELP
    from kintsugi.advisor.zeroshot import attest

    traced = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: traced)
    server, job, out, plan = _planned(
        tmp_path,
        monkeypatch,
        acceptance_criteria=BAR,
        bench_help=helped,
        methodology_overrides=call,
    )
    assert attest.main([_trace(out, label=LABEL), "--job", str(out)]) == 0
    assert plan["flags_validated"] is True
    receipt = plan["plan_sha256"]
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    stored = fakes.load(out / "evaluation/results.json")
    assert stored["schema"] == "kintsugi.eval-results/4"
    found = stored["methodology"]
    assert found == recorded["methodology"]
    assert found["source"] == "built-in default with overrides"
    assert found["sha256"] == _stored(out)["methodology"]["sha256"]
    assert found["document"]["settings"]["warmup_iterations"]["status"] == "override"
    assert [c["path"] for c in found["overridden"]] == [
        "settings.warmup_iterations.value.iterations_divided_by"
    ]
    assert found["derived"]["device"]["hbm_gbps"] == models.hardware(ARCH).hbm_gbps
    assert "overrides" not in found and "base" not in found
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    # The default holds a value for every condition a stock library admits, so its plan is an
    # acceptance plan, and nothing keeps the job from passing the acceptance check.
    assert plan["label"] == "acceptance" and _stored(out)["diagnostic_reasons"] == []
    assert acceptance["passes"] and acceptance["not_passed"] == []
    assert acceptance["checks"]["plan"]["status"] == "pass"
    assert acceptance["checks"]["plan"]["detail"].endswith(
        "methodology: built-in default with overrides"
    )


@pytest.mark.generator
def test_a_condition_without_a_value_alone_keeps_complete_results_from_promotion(
    tmp_path, monkeypatch
):
    """The scenario of the test above with the default's condition values taken away."""
    call = {
        "settings": {"warmup_iterations": {"value": {"iterations_divided_by": 5}}},
        "conditions": {
            "alpha_host_scalar": None,
            "padded_leading_dimensions": {"parameters": None},
            "padded_batch_strides": {"parameters": None},
        },
    }
    from kintsugi.advisor.zeroshot import attest

    traced = {"status": "ok", "traced": True, "pid": 99, "comm": "strace"}
    monkeypatch.setattr(attest, "tracer", lambda _path=None: traced)
    server, job, out, plan = _planned(
        tmp_path,
        monkeypatch,
        acceptance_criteria=BAR,
        bench_help=BENCH_HELP,
        methodology_overrides=call,
    )
    assert attest.main([_trace(out, label=LABEL), "--job", str(out)]) == 0
    assert plan["flags_validated"] is True
    receipt = plan["plan_sha256"]
    recorded = _record(server, job, _write(out, _rows(out, receipt)), receipt)
    assert recorded["status"] == "checks_passed", recorded["reasons"][:5]
    acceptance = server.handlers.call("kintsugi_acceptance_check", {"job_id": job["job_id"]})
    # The conditions without a value make the plan diagnostic, and only that keeps the job
    # from passing the acceptance check.
    reasons = _stored(out)["diagnostic_reasons"]
    assert plan["label"] == "diagnostic" and reasons
    assert all(reason.startswith("methodology: ") for reason in reasons), reasons
    assert {reason.split(": ")[1] for reason in reasons} == {
        "alpha_host_scalar",
        "padded_leading_dimensions",
        "padded_batch_strides",
    }
    assert not acceptance["passes"] and acceptance["not_passed"] == ["plan"]
    assert acceptance["checks"]["plan"]["detail"].endswith(
        "methodology: built-in default with overrides"
    )


# --- the server, the tool and the command line -----------------------------------------------


def test_the_tool_shows_the_methodology_a_plan_would_use(tmp_path):
    server = Server(tmp_path, evaluation_overrides={"settings": {"rotating_buffer": {"value": 0}}})
    shown = server.handlers.call("kintsugi_evaluation_methodology", {})
    assert shown["source"] == "built-in default with overrides"
    assert shown["document"]["settings"]["rotating_buffer"]["value"] == 0
    assert shown["overridden"][0]["by"] == "server"
    assert shown["known"]["settings"]["gpu_timer"] == "optional"
    assert shown["known"]["settings"]["initialization"] == "required"
    assert shown["known"]["steps"] == ["timing", "library_load_proof"]
    assert shown["flags_validated"] is False and "override" in shown["statuses"]
    more = server.handlers.call(
        "kintsugi_evaluation_methodology",
        {"methodology_overrides": FLUSH_ON, "bench_help": BENCH_HELP},
    )
    assert [c["by"] for c in more["overridden"]] == ["server", "call"] and more["flags_validated"]
    with pytest.raises(InvalidArguments, match="unknown setting 'cache'"):
        server.handlers.call(
            "kintsugi_evaluation_methodology",
            {"methodology_overrides": {"settings": {"cache": {"value": 1}}}},
        )
    with pytest.raises(InvalidArguments, match="not a known field"):
        server.handlers.call("kintsugi_evaluation_methodology", {"overrides": {}})
    from kintsugi.mcp.tools import INSTRUCTIONS, listed_tools

    assert "kintsugi_evaluation_methodology" in INSTRUCTIONS
    assert "kintsugi_evaluation_methodology" in [tool["name"] for tool in listed_tools(50)]
    replaced = server.handlers.call(
        "kintsugi_evaluation_methodology", {"methodology": replacement()}
    )
    assert replaced["source"] == "replacement (call)"
    assert replaced["not_applied"] == ["server overrides"]


def _options_of(*argv):
    return arguments(["--work-dir", "work", *map(str, argv)])


def test_a_server_refuses_to_start_with_a_methodology_it_would_refuse(tmp_path):
    with pytest.raises(ValueError, match="evaluation methodology: .*unknown setting 'flush'"):
        Server(tmp_path, evaluation_overrides={"settings": {"flush": {"value": True}}})
    with pytest.raises(ValueError, match="rotating_buffer: value must be"):
        Server(tmp_path, evaluation_overrides={"settings": {"rotating_buffer": {"value": "x"}}})
    with pytest.raises(ValueError, match="must be a kintsugi.eval-methodology/2"):
        Server(tmp_path, evaluation_methodology={"schema": "other"})
    files = {"good": FLUSH_ON, "bad": {"settings": {"flush": {"value": 1}}}, "full": replacement()}
    for name, document in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document))
    options = _options_of(
        "--evaluation-overrides",
        tmp_path / "good.json",
        "--evaluation-methodology",
        tmp_path / "full.json",
    )
    layers = server_module.operator_methodology(options)
    assert layers == {"methodology": replacement(), "overrides": FLUSH_ON}
    assert server_module.operator_methodology(_options_of()) == {
        "methodology": None,
        "overrides": None,
    }
    (tmp_path / "broken.json").write_text("{")
    (tmp_path / "null.json").write_text("null")
    (tmp_path / "list.json").write_text("[]")
    # The second settings object would replace the first without a trace.
    (tmp_path / "twice.json").write_text(
        '{"settings": {"icache_flush": {"value": true}},'
        ' "settings": {"rotating_buffer": {"value": 128}}}'
    )
    (tmp_path / "endless.json").write_text('{"settings": {"rotating_buffer": {"value": Infinity}}}')
    (tmp_path / "large.json").write_text(" " * (methodology.MAX_DOCUMENT_BYTES + 1) + "{}")
    (tmp_path / "directory.json").mkdir()
    for name, words in (
        ("bad", "unknown setting 'flush'"),
        ("broken", "--evaluation-overrides is not JSON"),
        ("null", "--evaluation-overrides must be a JSON object, not NoneType"),
        ("list", "--evaluation-overrides must be a JSON object, not list"),
        ("twice", "--evaluation-overrides: duplicate JSON field 'settings'"),
        ("endless", "--evaluation-overrides: non-finite number"),
        ("large", "--evaluation-overrides is larger than"),
        ("directory", "--evaluation-overrides is not a regular file"),
        ("absent", "--evaluation-overrides cannot be read: FileNotFoundError"),
    ):
        options = _options_of("--evaluation-overrides", tmp_path / f"{name}.json")
        with pytest.raises(ValueError, match=words):
            server_module.operator_methodology(options)
    for name in ("null", "list", "twice"):
        options = _options_of("--evaluation-methodology", tmp_path / f"{name}.json")
        with pytest.raises(ValueError, match="--evaluation-methodology(: duplicate| must be)"):
            server_module.operator_methodology(options)
    # A null inside the object still removes an entry.
    assert methodology.parse(b'{"settings": {"gpu_timer": null}}') == {
        "settings": {"gpu_timer": None}
    }


def test_a_server_does_not_start_on_a_methodology_file_it_refuses(tmp_path):
    """The start-up path of a server that is not library-free. Each refused file ends it with
    the diagnostic, before it answers anything."""
    files = tmp_path / "files"
    files.mkdir()
    (files / "good.json").write_text(json.dumps(FLUSH_ON))
    (files / "bad.json").write_text(json.dumps({"settings": {"flush": {"value": 1}}}))
    (files / "broken.json").write_text("{")
    (files / "null.json").write_text("null")
    (files / "list.json").write_text("[]")
    (files / "twice.json").write_text(
        '{"settings": {"icache_flush": {"value": true}},'
        ' "settings": {"rotating_buffer": {"value": 128}}}'
    )
    (files / "endless.json").write_text('{"settings": {"rotating_buffer": {"value": Infinity}}}')
    (files / "large.json").write_text(" " * (methodology.MAX_DOCUMENT_BYTES + 1) + "{}")
    (files / "directory.json").mkdir()
    environment = cpu_environment()
    # The server starts in another directory, so the import path is absolute.
    inherited = filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(UTILITIES), *(str(Path(entry).resolve()) for entry in inherited)]
    )
    for name in ("KINTSUGI_EVALUATION_OVERRIDES", "KINTSUGI_EVALUATION_METHODOLOGY"):
        environment.pop(name, None)
    # A session that reads the logic tree, whatever is set.
    environment["KINTSUGI_NO_EXISTING_LOGIC"] = "0"
    ping = b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'

    def start(*extra):
        command = [sys.executable, "-B", "-m", "kintsugi", "mcp", "--work-dir", tmp_path / "work"]
        return subprocess.run(
            [*map(str, command), *map(str, extra)],
            input=ping,
            capture_output=True,
            cwd=tmp_path,
            env=environment,
            timeout=120,
        )

    refused = [
        ("--evaluation-overrides", name, f"--evaluation-overrides{words}")
        for name, words in (
            ("broken", " is not JSON"),
            ("null", " must be a JSON object, not NoneType"),
            ("list", " must be a JSON object, not list"),
            ("twice", ": duplicate JSON field 'settings'"),
            ("endless", ": non-finite number"),
            ("large", " is larger than"),
            ("directory", " is not a regular file"),
            ("absent", " cannot be read: FileNotFoundError"),
        )
    ]
    refused.append(("--evaluation-overrides", "bad", "unknown setting 'flush'"))
    refused += [
        ("--evaluation-methodology", "null", "--evaluation-methodology must be a JSON object"),
        ("--evaluation-methodology", "list", "--evaluation-methodology must be a JSON object"),
        ("--evaluation-methodology", "twice", "--evaluation-methodology: duplicate JSON field"),
    ]
    for option, name, words in refused:
        process = start(option, files / f"{name}.json")
        assert process.returncode != 0 and process.stdout == b"", (option, name)
        said = process.stderr.decode()
        assert "hipblaslt-kintsugi mcp: " in said and words in said, (option, name, said[-400:])
    # The same server with a file it accepts answers.
    process = start("--evaluation-overrides", files / "good.json")
    assert process.returncode == 0, process.stderr.decode()[-400:]
    assert json.loads(process.stdout) == {"jsonrpc": "2.0", "id": 1, "result": {}}


def test_the_environment_names_the_servers_methodology_files(tmp_path, monkeypatch):
    (tmp_path / "overrides.json").write_text(json.dumps(FLUSH_ON))
    monkeypatch.setenv("KINTSUGI_EVALUATION_OVERRIDES", str(tmp_path / "overrides.json"))
    options = arguments([])
    assert options.evaluation_overrides == tmp_path / "overrides.json"
    assert options.evaluation_methodology is None
    assert server_module.operator_methodology(options)["overrides"] == FLUSH_ON


def test_the_servers_methodology_files_are_read_under_the_sessions_deny_rules(
    tmp_path, monkeypatch, session_guard  # noqa: F811 - the fixture
):
    secret, work = tmp_path / "secret", tmp_path / "work"
    secret.mkdir()
    (secret / "overrides.json").write_text(json.dumps(FLUSH_ON))
    (tmp_path / "link.json").symlink_to(secret / "overrides.json")
    (tmp_path / "linked").symlink_to(secret)
    rules = guard.LibraryFree(denied_roots=[secret], allowed_roots=[work])
    refused = (
        secret / "overrides.json",
        tmp_path / "link.json",
        tmp_path / "linked/overrides.json",
    )
    earlier = guard.existing_children(tmp_path)
    opened = dict(session_guard.accessed)  # the session of these tests logs every open
    for option in ("--evaluation-overrides", "--evaluation-methodology"):
        for path in refused:
            # Parsing the arguments opens nothing, since the deny rules do not exist yet.
            options = _options_of("--no-existing-logic", option, path)
            with pytest.raises(ValueError, match=f"{option}: the file is denied to this session"):
                server_module.operator_methodology(options, rules)
    for name in ("KINTSUGI_EVALUATION_OVERRIDES", "KINTSUGI_EVALUATION_METHODOLOGY"):
        monkeypatch.setenv(name, str(tmp_path / "link.json"))
        with pytest.raises(ValueError, match="the file is denied to this session"):
            server_module.operator_methodology(_options_of("--no-existing-logic"), rules)
        monkeypatch.delenv(name)
    assert session_guard.accessed == opened  # no denied file was opened
    # A path the operator denies with KINTSUGI_DENY_PATHS, and what the work directory held
    # before the session, are denied the same way.
    options = _options_of("--evaluation-overrides", secret / "overrides.json")
    monkeypatch.setenv("KINTSUGI_DENY_PATHS", str(secret))
    rules = guard.LibraryFree(allowed_roots=[work])
    with pytest.raises(ValueError, match="denied to this session .inside the denied library root"):
        server_module.operator_methodology(options, rules)
    monkeypatch.delenv("KINTSUGI_DENY_PATHS")
    rules = guard.LibraryFree(denied_roots=earlier, allowed_roots=[tmp_path])
    with pytest.raises(ValueError, match="denied to this session"):
        server_module.operator_methodology(options, rules)
    assert session_guard.accessed == opened
    # A file no rule denies is read, and the read is in the session's audit.
    rules = guard.LibraryFree(denied_roots=[tmp_path / "other"], allowed_roots=[work])
    assert server_module.operator_methodology(options, rules)["overrides"] == FLUSH_ON
    assert (
        session_guard.accessed[str(secret / "overrides.json")]
        > opened[str(secret / "overrides.json")]
    )


def test_a_library_free_server_does_not_start_on_a_denied_methodology_file(tmp_path):
    work, denied = tmp_path / "work", tmp_path / "secret"
    work.mkdir()
    denied.mkdir()
    (denied / "overrides.json").write_text("not read, so not even parsed")
    environment = cpu_environment()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(UTILITIES), *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    )
    environment["KINTSUGI_DENY_PATHS"] = str(denied)
    command = [sys.executable, "-B", "-m", "kintsugi", "mcp", "--no-existing-logic"]
    command += ["--work-dir", work]
    ping = b'{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n'
    for extra in (
        ["--evaluation-overrides", str(denied / "overrides.json")],
        ["--evaluation-methodology", str(denied / "overrides.json")],
    ):
        process = subprocess.run(
            [*map(str, command), *extra],
            input=ping,
            capture_output=True,
            cwd=tmp_path,
            env=environment,
            timeout=120,
        )
        assert process.returncode != 0 and process.stdout == b""
        assert f"{extra[0]}: the file is denied to this session" in process.stderr.decode()
    environment["KINTSUGI_EVALUATION_OVERRIDES"] = str(denied / "overrides.json")
    process = subprocess.run(
        list(map(str, command)),
        input=ping,
        capture_output=True,
        cwd=tmp_path,
        env=environment,
        timeout=120,
    )
    assert process.returncode != 0 and process.stdout == b""
    assert "--evaluation-overrides: the file is denied" in process.stderr.decode()
    # The same server with a file it may read answers.
    (tmp_path / "overrides.json").write_text(json.dumps(FLUSH_ON))
    environment["KINTSUGI_EVALUATION_OVERRIDES"] = str(tmp_path / "overrides.json")
    process = subprocess.run(
        list(map(str, command)),
        input=ping,
        capture_output=True,
        cwd=tmp_path,
        env=environment,
        timeout=120,
    )
    assert process.returncode == 0, process.stderr.decode()[-400:]
    assert json.loads(process.stdout) == {"jsonrpc": "2.0", "id": 1, "result": {}}
    audit = json.loads((work / "library-free-audit.json").read_text())
    assert audit["violations"] == [] and audit["clean"] is True
    assert audit["events_checked"] >= 1  # the read of the file is one of them


@pytest.mark.generator
def test_the_command_line_plans_with_the_default_and_prints_the_methodology(
    tmp_path, monkeypatch, capsys
):
    server, job, out = _frozen_job(tmp_path, monkeypatch, labels=(LABEL,))
    _challenge(server, job)
    overrides = tmp_path / "overrides.json"
    overrides.write_text(json.dumps(FLUSH_ON))
    assert evaluation.main(["methodology", "--overrides", str(overrides)]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["source"] == "built-in default with overrides"
    assert shown["document"]["settings"]["icache_flush"]["value"] is True
    bad = tmp_path / "bad.json"
    for text, words in (
        (json.dumps({"settings": {"flush": {}}}), "unknown setting 'flush'"),
        # A file that is named is one object. null is not "no file".
        ("null", "--overrides must be a JSON object, not NoneType"),
        (
            '{"settings": {"icache_flush": {"value": true}},'
            ' "settings": {"rotating_buffer": {"value": 128}}}',
            "--overrides: duplicate JSON field 'settings'",
        ),
        (json.dumps(_setting("icache_flush", flag=[])), "a switch names the one flag"),
        (json.dumps(_setting("iterations", value={"target_ms": 1e307})), "target_ms is not"),
        (json.dumps(_timing("{initialization}", "{initialization!d}")), "must be a plain {name}"),
    ):
        bad.write_text(text)
        for command in (["methodology"], ["plan", str(out)]):
            assert evaluation.main([*command, "--overrides", str(bad)]) == 1
            assert words in capsys.readouterr().err
    bad.write_text("null")
    assert evaluation.main(["methodology", "--methodology", str(bad)]) == 1
    assert "--methodology must be a JSON object" in capsys.readouterr().err
    assert not (out / "evaluation/plan.json").exists()
    assert evaluation.main(["plan", str(out), "--overrides", str(overrides)]) == 0
    printed = capsys.readouterr().out
    assert "methodology: built-in default with overrides" in printed
    assert _stored(out)["methodology"]["overridden"][0]["path"] == "settings.icache_flush.value"


def test_the_default_document_is_not_shared_between_callers():
    first = methodology.default()
    first["settings"]["initialization"]["value"] = "hpl"
    assert methodology.default()["settings"]["initialization"]["value"] == "trig_float"
    found = methodology.resolve(methodology.select(overrides=copy.deepcopy(FLUSH_ON)))
    found["document"]["settings"]["rotating_buffer"]["value"] = 1
    assert methodology.resolve()["document"]["settings"]["rotating_buffer"]["value"] == 512
