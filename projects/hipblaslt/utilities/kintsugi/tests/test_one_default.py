# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""One default GPU evaluation methodology.

The workspace of a tuning launch and the bench's type names are read from the default
document, the client's default request is read from the client, and the guides' tables restate
the document. The tuning tools keep their own timing options and overlay request."""

import argparse
import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from kintsugi import bench_runner, graph, launch
from kintsugi.advisor import gpu
from kintsugi.advisor.zeroshot import conditions, evaluation, methodology
from kintsugi.cli import arguments as parsed

from .test_bench_runner import bench, calls, one, plan, replace  # noqa: F401 - two fixtures
from .test_cache_export import measured, together, untimed
from .test_conditions import REAL_TEXT, _patched

PACKAGE = Path(__file__).resolve().parents[1]
STORE = PACKAGE.parents[1] / "library/src/amd_detail/rocblaslt/src/include/TuningCacheStore.hpp"
REAL_DOCUMENT = methodology.DEFAULT_FILE.read_text()
DEFAULT = json.loads(REAL_DOCUMENT)
SHIPPED = {
    name: entry["parameters"]
    for name, entry in DEFAULT["conditions"].items()
    if "parameters" in entry
}
VALUES = {"padding": 0, "alpha": 1, "workspace_bytes": 134217728}
# The defaults of --workspace and --alpha, as the client's option table writes them.
WORKSPACE = "tuningEnv && tuningMaxWorkSpace ? atoi(tuningMaxWorkSpace) : 128 * 1024 * 1024"
ALPHA = "value<double>(&arg.alpha)->default_value(1.0)"
# A plain real GEMM, as a logic file's problem type and one of its sizes describe it.
PROBLEM_TYPE = {
    "DataType": "S",
    "DestDataType": "S",
    "ComputeDataType": "S",
    "TransposeA": False,
    "TransposeB": True,
}
SHAPE = {"m": 8, "n": 16, "k": 24, "batch": 2}


@pytest.fixture(autouse=True)
def _fresh_sources():
    conditions.clear_cache()
    yield
    conditions.clear_cache()


def _client(monkeypatch, old, new):
    """Serve the client's option table with ``old``, which it holds once, replaced."""
    assert REAL_TEXT("bench").count(old) == 1, old
    _patched(monkeypatch, {"bench": lambda text: text.replace(old, new)})


def _ship(monkeypatch, edit):
    """Ship the real default document after ``edit`` changed a copy of it."""
    document = json.loads(REAL_DOCUMENT)
    edit(document)
    monkeypatch.setattr(methodology, "_default_text", lambda: json.dumps(document))


def _known():
    return {found.setting or found.name: found for found in conditions.conditions()}


def _parser():
    parser = argparse.ArgumentParser()
    bench_runner.add_arguments(parser)
    return parser


def _help():
    return " ".join(_parser().format_help().split())  # argparse wraps the text


def _sweeps(monkeypatch):
    """The commands ``gpu.sweep`` would run, in a list that fills as it is called."""
    commands = []

    def run(command, **_):
        commands.append(command)
        return 0, b"", b""

    monkeypatch.setattr(gpu, "run", run)
    return commands


def _value(command, option):
    assert command.count(option) == 1, command  # stated once, so no later value replaces it
    return command[command.index(option) + 1]


# --- the default document is the one home ----------------------------------------------------


def test_the_default_document_is_the_one_home_of_each_parameter():
    assert SHIPPED == {
        "padded_leading_dimensions": {"padding": 0},
        "padded_batch_strides": {"padding": 0},
        "alpha_host_scalar": {"alpha": 1},
        "workspace": {"workspace_bytes": 134217728},
    }
    for name, parameters in SHIPPED.items():
        for key, value in parameters.items():
            assert methodology.default_parameter(name, key) == value
    with pytest.raises(KeyError):
        methodology.default_parameter("workspace", "padding")
    with pytest.raises(KeyError):
        methodology.default_parameter("beta", "beta")  # a condition without a parameter
    # by name, without any source of the client at hand
    assert conditions.BASE == VALUES


def test_every_bench_command_follows_the_default_document(monkeypatch):
    """With another document shipped, the workspace default of the tuning runs and of the
    sweep and the shipped values by name follow it. The overlay scalars do not."""
    sweeps = _sweeps(monkeypatch)

    def edit(document):
        document["conditions"]["workspace"]["parameters"]["workspace_bytes"] = 3145729
        document["conditions"]["alpha_host_scalar"]["parameters"]["alpha"] = 3
        timing = document["steps"]["timing"]
        assert " --alpha 1 --beta 0 " in timing["command"]
        timing["command"] = timing["command"].replace("--alpha 1 --beta 0", "--alpha 3 --beta 2")
        document["settings"]["type_names"]["value"]["storage"]["F4"] = "f4_r"  # a type it adds

    _ship(monkeypatch, edit)
    # the tuning runs
    assert _parser().parse_args([]).workspace == 3145729
    assert "(default: 3145729, the evaluation methodology's)" in _help()
    described = launch.problem(PROBLEM_TYPE, SHAPE)
    common = launch.common_args(described, _parser().parse_args([]).workspace)
    assert _value(common, "--workspace") == "3145729"
    # the sweep, with the arguments it builds for a real problem
    gpu.sweep("bench", PROBLEM_TYPE, None, SHAPE, arch="gfx942")
    assert _value(sweeps[0], "--workspace") == "3145729"
    # the types a tuning run supports are its own, so a type the document adds is not one
    names = launch.bench_types()
    assert tuple(names) == launch.REAL_TYPES and launch.BENCH_TYPES == names
    with pytest.raises(ValueError, match="unsupported TensileLite DataTypeA: 'F4'"):
        launch.problem({**PROBLEM_TYPE, "DataType": "F4"}, SHAPE)
    # the shipped values by name
    assert conditions.BASE == {"padding": 0, "alpha": 3, "workspace_bytes": 3145729}
    # the scalars of a tuning request are the runtime's overlay profile, not the document's
    for command in (common, sweeps[0], graph.bench_arguments(PROBLEM_TYPE, SHAPE)):
        assert (_value(command, "--alpha"), _value(command, "--beta")) == ("1", "0")
        assert command.count("--c_equal_d") == 1


@pytest.mark.parametrize("kind, other", [("storage", "compute"), ("compute", "storage")])
def test_the_type_names_of_every_command_are_read_from_the_document(monkeypatch, kind, other):
    """The tuning runs, the sweep and the graph name types from the default document, each of
    its two tables for its own arguments. One table here holds the bench's second spelling of
    S. Every builder reads it, which a table written in code would not, and refuses it,
    because the bench writes the first spelling back and a tuning run compares that echo."""
    sweeps = _sweeps(monkeypatch)
    assert methodology.BENCH.types[kind]["S"][:2] == ("f32_r", "s")

    def edit(document):
        document["settings"]["type_names"]["value"][kind]["S"] = "s"

    _ship(monkeypatch, edit)
    read = {"storage": launch.bench_types, "compute": launch.compute_types}
    problem = f"the default methodology spells the {kind} type S as s"
    with pytest.raises(ValueError, match=problem):
        read[kind]()
    assert read[other]()["S"] == "f32_r"  # the other table is read for itself
    with pytest.raises(ValueError, match=problem):
        launch.problem(PROBLEM_TYPE, SHAPE)
    assert graph.bench_arguments(PROBLEM_TYPE, SHAPE) is None
    with pytest.raises(ValueError, match="hipblaslt-bench cannot describe this problem type"):
        gpu.sweep("bench", PROBLEM_TYPE, None, SHAPE, arch="gfx942")
    assert sweeps == []
    if kind == "storage":
        with pytest.raises(ValueError, match=problem):
            launch.BENCH_TYPES


def test_the_evaluation_names_types_by_the_documents_tables(tmp_path, monkeypatch):
    """The bias type of a condition and the types a dataset row is matched by are named by
    the document's two tables, on each call, as the document spells them. The tuning tools'
    check of a spelling does not apply here. A type the document spells another way is named that
    way, and the other types keep their names."""
    pytest.importorskip(
        "tensilelite.Common.DataType", reason="TensileLite's data types are not importable"
    )
    names, char = conditions._type_names()
    assert names == launch.bench_types() and (char(0), char(1)) == ("S", "D")
    assert evaluation.HEADER_TYPES[-1] == "ComputeDataType"
    headers = {"single.yaml": dict.fromkeys(evaluation.HEADER_TYPES, 0)}  # type codes
    headers["double.yaml"] = dict.fromkeys(evaluation.HEADER_TYPES, 1)
    monkeypatch.setattr(evaluation, "_library", lambda path: (headers[path.name], []))
    published = {(label, "NN"): {"file": f"{label}.yaml"} for label in ("single", "double")}
    double = {("f64_r",) * 4: {"double"}}
    assert evaluation._client_types(tmp_path, published) == {("f32_r",) * 4: {"single"}, **double}
    for kind, expected in (
        ("storage", ("s", "s", "s", "f32_r")),  # A, B and D by the storage table
        ("compute", ("f32_r", "f32_r", "f32_r", "s")),  # the compute type by its own
    ):

        def edit(document, kind=kind):
            document["settings"]["type_names"]["value"][kind]["S"] = "s"

        _ship(monkeypatch, edit)
        assert evaluation._client_types(tmp_path, published) == {expected: {"single"}, **double}
        assert conditions._type_names()[0]["S"] == expected[0]
        assert conditions._type_names()[0]["D"] == "f64_r"


def test_each_type_argument_is_named_by_its_own_table(tmp_path, monkeypatch):
    """The readers are given names that tell the two tables apart. The four storage arguments
    of a tuning, sweep and graph command take the storage name and the compute argument the
    compute name, and so do the four types of a dataset row and a bias type."""
    sweeps = _sweeps(monkeypatch)
    storage = {**launch.bench_types(), "S": "bf16_r", "D": "f16_r"}
    compute = {"S": "i32_r", "D": "f64_r"}
    monkeypatch.setattr(launch, "bench_types", lambda: dict(storage))
    monkeypatch.setattr(launch, "compute_types", lambda: dict(compute))
    types = ("--a_type", "--b_type", "--c_type", "--d_type", "--compute_type")
    gpu.sweep("bench", PROBLEM_TYPE, None, SHAPE, arch="gfx942")
    common = launch.common_args(launch.problem(PROBLEM_TYPE, SHAPE), 7)
    for command in (common, sweeps[0], graph.bench_arguments(PROBLEM_TYPE, SHAPE)):
        assert [_value(command, option) for option in types] == ["bf16_r"] * 4 + ["i32_r"]
    # a supported type the compute table does not name keeps its storage name there
    mixed = {**PROBLEM_TYPE, "DataTypeA": "D", "ComputeDataType": "H"}
    described = launch.problem(mixed, SHAPE)
    assert [described[name] for name in ("a_type", "b_type", "d_type", "compute_type")] == [
        "f16_r",
        "bf16_r",
        "bf16_r",
        storage["H"],
    ]
    # the evaluation's readers, given the document's names at ``launch.type_names``
    pytest.importorskip(
        "tensilelite.Common.DataType", reason="TensileLite's data types are not importable"
    )
    tables = {"storage": storage, "compute": compute}
    monkeypatch.setattr(launch, "type_names", lambda kind: dict(tables[kind]))
    header = dict(zip(evaluation.HEADER_TYPES, (0, 1, 0, 0)))  # A, B, D, compute
    monkeypatch.setattr(evaluation, "_library", lambda path: (header, []))
    found = evaluation._client_types(tmp_path, {("label", "NN"): {"file": "library.yaml"}})
    assert found == {("bf16_r", "f16_r", "bf16_r", "i32_r"): {"label"}}
    # the bias type S of a header takes the storage table's name, which the client lists
    biased = {"UseBias": 1, "BiasDataTypeList": [0], "DestDataType": 1}
    assert "bf16_r" in conditions._listed("bias_type")
    assert conditions.library_bias_types(biased) == [("bf16_r", "bf16_r")]
    # and the argument a plan renders for that bias condition
    (bias,) = [found for found in conditions.conditions(biased) if found.reads == "bias"]
    values = conditions.case_values(bias, {"m": 2, "n": 3, "k": 4}, "NN", {})
    rendered = DEFAULT["conditions"]["bias"]["arguments"].format(**values)
    assert rendered == "--bias_vector --bias_type bf16_r"


def test_a_request_gives_the_workspace_another_value(monkeypatch):
    sweeps = _sweeps(monkeypatch)
    shipped = SHIPPED["workspace"]["workspace_bytes"]
    assert _parser().parse_args([]).workspace == shipped
    assert f"(default: {shipped}, the evaluation methodology's)" in _help()
    for size in (0, 4096, 268435456):  # zero is a value, not "none given"
        assert _parser().parse_args(["--workspace", str(size)]).workspace == size
        gpu.sweep("bench", PROBLEM_TYPE, None, SHAPE, arch="gfx942", workspace=size)
        assert _value(sweeps[-1], "--workspace") == str(size)
    gpu.sweep("bench", PROBLEM_TYPE, None, SHAPE, arch="gfx942")
    assert _value(sweeps[-1], "--workspace") == str(shipped)
    assert _value(sweeps[-1], "--algo_method") == "all"


def test_the_tuning_commands_are_the_ones_they_were():
    """The type names read from the document and the shared builder give these commands."""
    assert launch.REAL_TYPES == ("S", "D", "H", "B", "I", "I8", "F8N", "B8N", "F8", "B8")
    assert (
        launch.BENCH_TYPES
        == launch.bench_types()
        == {
            "S": "f32_r",
            "D": "f64_r",
            "H": "f16_r",
            "B": "bf16_r",
            "I": "i32_r",
            "I8": "i8_r",
            "F8N": "f8_fnuz_r",
            "B8N": "bf8_fnuz_r",
            "F8": "f8_r",
            "B8": "bf8_r",
        }
    )
    described = launch.problem(PROBLEM_TYPE, SHAPE)
    assert described == {
        "m": 8,
        "n": 16,
        "k": 24,
        "batch_count": 2,
        "transA": "N",
        "transB": "T",
        "a_type": "f32_r",
        "b_type": "f32_r",
        "c_type": "f32_r",
        "d_type": "f32_r",
        "compute_type": "f32_r",
        "alpha": 1,
        "beta": 0,
    }
    assert list(described)[-2:] == ["alpha", "beta"]
    arguments = (
        "-m 8 -n 16 -k 24 --batch_count 2 --transA N --transB T --a_type f32_r --b_type f32_r "
        "--c_type f32_r --d_type f32_r --compute_type f32_r --alpha 1 --beta 0 --c_equal_d"
    ).split()
    # one builder for the tuning runs, the sweep and the graph
    assert launch.problem_args(described) == arguments
    assert graph.bench_arguments(PROBLEM_TYPE, SHAPE) == arguments
    assert launch.common_args(described, 7) == [
        *arguments,
        "--workspace",
        "7",
        "--output_json",
        "result.jsonl",
    ]
    with pytest.raises(ValueError, match="unsupported TensileLite DataTypeA: 'C'"):
        launch.problem({**PROBLEM_TYPE, "DataType": "C"}, SHAPE)
    assert graph.bench_arguments({**PROBLEM_TYPE, "DataType": "C"}, SHAPE) is None
    # the compute argument is the document's compute name where it has one, and for another
    # supported type its storage name. TF32 math on FP32 data is xf32_r, as a logic file states
    # it (F32XdlMathOp X) and as a GPU-mode request does (ComputeDataType X).
    assert launch.compute_types() == {"S": "f32_r", "D": "f64_r", "I": "i32_r", "X": "xf32_r"}
    for code, name in launch.bench_types().items():
        described = launch.problem({**PROBLEM_TYPE, "ComputeDataType": code}, SHAPE)
        assert described["compute_type"] == name, code
    for tf32 in ({"F32XdlMathOp": "X"}, {"ComputeDataType": "X"}):
        described = launch.problem({**PROBLEM_TYPE, **tf32}, SHAPE)
        assert [described[f"{name}_type"] for name in "abcd"] == ["f32_r"] * 4, tf32
        assert described["compute_type"] == "xf32_r", tf32
    assert launch.problem({**PROBLEM_TYPE, "F32XdlMathOp": "S"}, SHAPE)["compute_type"] == "f32_r"


def test_a_tf32_sweep_times_xf32_compute(monkeypatch):
    """GPU mode reads F32XdlMathOp from a logic file's problem type, as a type code or a type
    character, and the sweep times TF32 math on FP32 data as a tuning run does."""
    sweeps = _sweeps(monkeypatch)
    for math in (10, "X"):
        gpu.sweep("bench", {**PROBLEM_TYPE, "F32XdlMathOp": math}, None, SHAPE, arch="gfx942")
        assert _value(sweeps[-1], "--compute_type") == "xf32_r", math
        assert _value(sweeps[-1], "--a_type") == "f32_r", math


def test_no_overlay_is_measured_for_double_or_integer_scalars():
    """The runtime holds alpha and beta as double for FP64 compute and as int32_t for INT32
    compute, and an overlay row matches float scalars only. A tuning run of such a plan is
    refused before it measures anything."""
    for code, name in (("D", "FP64"), ("I", "INT32")):
        refused = {"problem_type": {**PROBLEM_TYPE, "ComputeDataType": code}}
        with pytest.raises(ValueError, match=f"applies no overlay row to {name} compute"):
            launch.check_overlay_compute(refused["problem_type"])
        with pytest.raises(ValueError, match=f"applies no overlay row to {name} compute"):
            bench_runner.run(_parser().parse_args([]), [], plan=refused)
    for kept in ({}, {"F32XdlMathOp": "X"}, {"ComputeDataType": "X"}, {"DataType": "H"}):
        launch.check_overlay_compute({**PROBLEM_TYPE, **kept})
    host = PACKAGE.parents[1] / "library/src/amd_detail/rocblaslt/src/tensile_host.cpp"
    if not host.is_file():
        pytest.skip("the library sources are not checked out")
    text = " ".join(host.read_text().split())
    assert "std::get_if<float>(&data.inputs.alpha)" in text
    held = ("{rocisa::DataType::Double, (double)0.0}", "{rocisa::DataType::Int32, (int32_t)0}")
    assert all(entry in text for entry in held)


def test_the_scalars_of_a_tuning_request_are_the_runtimes_overlay_profile():
    """Alpha 1, beta 0 and C in D's memory are no methodology values. The runtime replays a
    tuning-cache overlay row for that request alone, where it holds the scalars as floats."""
    assert launch.OVERLAY_SCALARS == {"alpha": 1, "beta": 0}
    assert all(type(value) is int for value in launch.OVERLAY_SCALARS.values())
    assert launch.OVERLAY_STORAGE == "--c_equal_d"
    with pytest.raises(TypeError):  # no caller changes the request of every later command
        launch.OVERLAY_SCALARS["alpha"] = 2
    described = launch.problem(PROBLEM_TYPE, SHAPE)
    assert (described["alpha"], described["beta"]) == (1, 0)
    if not STORE.is_file():
        pytest.skip("the library sources are not checked out")
    profile = re.search(
        r"matchesProfile\(const float\* alpha, const float\* beta, bool deviceAlpha, "
        r"bool cEqualsD\) \{ ([^{}]*) \}",
        " ".join(STORE.read_text().split()),
    )
    assert profile[1] == (
        "return !deviceAlpha && cEqualsD && alpha && *alpha == 1.0f && beta && *beta == 0.0f;"
    )


def test_a_regenerated_graph_keeps_the_workspace_a_report_was_measured_with():
    """The commands a regenerated graph offers to measure state the workspace of the report,
    which may differ from the default."""
    report = measured()
    (record,) = report["measurements"]
    assert all(
        _value(command, "--workspace") == "268435456" for command in record["commands"].values()
    )
    built = graph.build_graph(report)
    assert built["command_template"]["measure"][-2:] == ["--workspace", "268435456"]
    # every command that measures parses, and asks for that workspace
    measuring = [c["argv"] for c in built["runnable_commands"] if c["requires_gpu"]]
    assert measuring and all(parsed(argv[3:]).workspace == 268435456 for argv in measuring)
    # at the default the option is left out
    shipped = str(SHIPPED["workspace"]["workspace_bytes"])
    for command in record["commands"].values():
        command[command.index("--workspace") + 1] = shipped
    assert "--workspace" not in graph.build_graph(report)["command_template"]["measure"]
    # a launch that states no number, or no command at all, names no workspace
    record["commands"]["probe"][record["commands"]["probe"].index("--workspace") + 1] = "x"
    assert "--workspace" not in graph.build_graph(report)["command_template"]["measure"]
    record["commands"] = {}
    assert "--workspace" not in graph.build_graph(report)["command_template"]["measure"]


# A bench measurement that failed before its probe, as ``bench_runner`` leaves it.
BEFORE_PROBE = {"verifier": "bench", "decision": "error", "incumbent": None, "commands": {}}


def _measure_arguments(*probes):
    """The arguments ``graph._Builder._arguments`` rebuilds after --bench and --receipts, and
    its note, for a report whose bench records hold ``probes``. None stands for a record that
    failed before its probe, with the empty commands ``bench_runner`` gives it."""
    records = [
        dict(BEFORE_PROBE) if probe is None else {"verifier": "bench", "commands": {"probe": probe}}
        for probe in probes
    ]
    report = {"source": {"logic_file": "logic.yaml"}, "compute_units": None}
    builder = SimpleNamespace(report=dict(report, measurements=records))
    graph._Builder._arguments(builder)
    return builder.measure_arguments[4:], builder.measure_note


def test_a_recorded_workspace_is_one_size_that_every_probe_states():
    probe = "-m 8 --workspace {} --output_json result.jsonl".format
    earlier, shipped = "268435456", str(SHIPPED["workspace"]["workspace_bytes"])
    unknown = f" ({graph.UNKNOWN_WORKSPACE})"
    assert _measure_arguments(probe(earlier).split()) == (["--workspace", earlier], "")
    both = (probe(earlier).split(), probe(earlier).split())
    assert _measure_arguments(*both) == (["--workspace", earlier], "")
    # zero is a value, and so is every size the client's size_t holds
    for size in ("0", "1" * 20, str(2**64 - 1)):
        assert _measure_arguments(probe(size).split()) == (["--workspace", size], ""), size
    # a record that failed before its probe states nothing, and does not disagree
    assert _measure_arguments(probe(earlier).split(), None) == (["--workspace", earlier], "")
    assert _measure_arguments(None, probe(earlier).split(), None)[0] == ["--workspace", earlier]
    # at the default there is nothing to state and no note
    assert _measure_arguments(probe(shipped).split()) == ([], "")
    assert _measure_arguments(None) == ([], "") and _measure_arguments() == ([], "")
    # with two sizes, or no size a launch writes, none is named and the commands say so
    assert _measure_arguments(probe(earlier).split(), probe("4096").split()) == ([], unknown)
    assert _measure_arguments(probe(earlier).split(), probe(shipped).split()) == ([], unknown)
    for unreadable in ("-1", "+1", "1.5", "x", "", str(2**64), "9" * 5000):
        assert _measure_arguments(probe(unreadable).split()) == ([], unknown), unreadable[:9]
        # nor beside a probe that states a size, because what the other launches used is unknown
        beside = _measure_arguments(probe(earlier).split(), probe(unreadable).split())
        assert beside == ([], unknown), unreadable[:9]
    assert _measure_arguments(probe(earlier).split(), ["-m", "8"]) == ([], unknown)
    twice = [*probe(earlier).split(), "--workspace", "4096"]
    assert _measure_arguments(twice) == ([], unknown)
    assert _measure_arguments(["-m", "8", "--workspace"]) == ([], unknown)  # without a value
    assert _measure_arguments(["-m", "8"]) == ([], unknown)
    # a probe is a list of words, so another shape, or an item that is not a word, is not read
    for commands in ("probe", ["probe"], {"probe": "--workspace 7"}, {"probe": {"a": 1}}, None):
        assert graph._workspace_of({"commands": commands}) is None
    assert graph._workspace_of({}) is None
    assert graph._workspace_of({"commands": {"probe": ["--workspace", 7]}}) is None
    assert graph._workspace_of({"commands": {"probe": ["--workspace", "7", 8]}}) is None
    assert graph._workspace_of({"commands": {"probe": ["--workspace", "7"]}}) == 7
    # nor a word a launch would not save, or the option in a second spelling
    assert graph._workspace_of({"commands": {"probe": ["--workspace", "7", "a\0b"]}}) is None
    again = ["--workspace", "7", "--workspace=4096"]
    assert graph._workspace_of({"commands": {"probe": again}}) is None
    assert graph._workspace_of({"commands": {"probe": ["--workspace=7"]}}) is None
    # Only a record that failed before its probe says nothing. That is an error without an
    # incumbent and with an empty object of commands. A skipped or timed record without
    # commands, an error that had an incumbent, and any other shape, an empty one too, are no
    # reason to fail and none to trust the others.
    good = {"commands": {"probe": ["--workspace", "7"]}}
    assert graph._recorded_workspace([good, BEFORE_PROBE]) == (7, None)
    unknown = (None, graph.UNKNOWN_WORKSPACE)
    for decision in ("skipped", "win", "loss", "unresolved"):
        assert graph._recorded_workspace([good, dict(BEFORE_PROBE, decision=decision)]) == unknown
    assert graph._recorded_workspace([good, dict(BEFORE_PROBE, incumbent={})]) == unknown
    unbound = {key: value for key, value in BEFORE_PROBE.items() if key != "incumbent"}
    assert graph._recorded_workspace([good, unbound]) == unknown  # the field is written
    # a launch that was timed or restarted did not fail before its probe
    counts = {"converged": 0, "stable": 0, "noisy": 0}
    for trace in (
        {"timing_status": dict(counts, converged=1)},
        {"timing_status": []},
        {"relaunches": 1},
        {"pairs_us": [[1.0, 2.0]]},
    ):
        assert graph._recorded_workspace([good, dict(BEFORE_PROBE, **trace)]) == unknown, trace
    idle = dict(BEFORE_PROBE, timing_status=counts, relaunches=0)
    assert graph._recorded_workspace([good, idle]) == (7, None)
    assert graph._recorded_workspace([good, {"commands": {}}]) == unknown
    shapes = ("probe", ["probe"], {"probe": "--workspace 7"}, {"baseline": ["-m", "8"]})
    for commands in (*shapes, [], "", False, 0, None):
        found = graph._recorded_workspace([good, dict(BEFORE_PROBE, commands=commands)])
        assert found == unknown, commands
    assert graph._recorded_workspace([good, {}]) == unknown
    assert graph._recorded_workspace([]) == (None, None)
    assert graph._recorded_workspace([BEFORE_PROBE]) == (None, None)


def test_a_graph_of_several_measurements_keeps_a_workspace_they_share():
    """Through the builder, with a timed and an untimed measurement of two edits."""

    def offered(report):
        return graph.build_graph(report)["command_template"]["measure"][4:]

    def record_of(report):
        (record,) = report["measurements"]
        return record

    def state(report, size):
        for command in record_of(report)["commands"].values():
            command[command.index("--workspace") + 1] = size

    def titles(report):
        commands = graph.build_graph(report)["runnable_commands"]
        return [command["title"] for command in commands if command["requires_gpu"]]

    timed, skipped = measured(), untimed("skipped")
    assert offered(together(timed, skipped)) == ["--workspace", "268435456"]
    assert titles(together(timed, skipped))
    assert not [title for title in titles(together(timed, skipped)) if "workspace" in title]
    # with one of them at another size, no size is offered as the report's, and every command
    # that measures says that it uses the default
    state(skipped, "4096")
    assert offered(together(timed, skipped)) == []
    said = titles(together(timed, skipped))
    assert said and all(title.endswith(f"({graph.UNKNOWN_WORKSPACE})") for title in said)
    # an edit that failed before its probe says nothing
    failed = untimed("error")
    record_of(failed).update(commands={}, incumbent=None)
    assert offered(together(timed, failed)) == ["--workspace", "268435456"]
    # a skipped edit has a probe, so one without commands leaves the workspace unknown
    record_of(failed)["decision"] = "skipped"
    assert offered(together(timed, failed)) == []
    said = titles(together(timed, failed))
    assert said and all(title.endswith(f"({graph.UNKNOWN_WORKSPACE})") for title in said)
    record_of(failed)["decision"] = "error"
    # commands of another shape, or a probe without the option, give no crash and no size
    for commands in (["x"], {"probe": 1}, {"probe": ["-m", "8"]}):
        record_of(failed)["commands"] = commands
        assert offered(together(timed, failed)) == [], commands


def test_the_earlier_budget_is_a_request_away(bench, plan):  # noqa: F811 - the fixtures
    """At the default an incumbent may need at most 134217728 bytes. ``--workspace`` raises
    the budget for every launch and for that check."""
    path = bench / "probe.csv"
    with path.open(newline="") as stream:
        rows = list(csv.reader(stream))

    def needing(size):
        rows[-1][rows[1].index("required_workspace")] = str(size)
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)

    shipped = SHIPPED["workspace"]["workspace_bytes"]
    needing(shipped)
    assert one(bench, plan)["decision"] == "win"
    needing(shipped + 1)
    refused = one(bench, plan)
    assert refused["decision"] == "error"
    assert "insufficient workspace for incumbent" in refused["detail"]
    # the same incumbent under a larger budget, which every launch then states
    for stage in ("probe", "baseline", "edited"):
        replace(bench, stage, "problem", workspace=268435456)
    (bench / "calls").unlink()
    record = one(bench, plan, "--workspace", "268435456")
    assert record["decision"] == "win", record["detail"]
    launches = calls(bench)
    assert [call["stage"] for call in launches] == ["probe"] + ["baseline", "edited"] * 2
    assert all(_value(call["argv"], "--workspace") == "268435456" for call in launches)
    # and those captures are not the request a default launch makes
    mismatch = one(bench, plan)
    assert mismatch["decision"] == "error" and "probe problem mismatch" in mismatch["detail"]


# --- the client's default request is read from the client ------------------------------------


def test_the_clients_default_request_is_read_from_its_option_table(monkeypatch):
    options = conditions.bench_options()
    assert options["alpha"]["default"] == 1.0 and options["alpha"]["written"] == "1.0"
    assert options["workspace"]["default"] is None and options["workspace"]["written"] == WORKSPACE
    assert options["transA"]["written"] == "'N'" and options["help"]["written"] is None
    assert (options["c_equal_d"]["written"], options["c_equal_d"]["default"]) == ("false", False)
    assert conditions.client_defaults() == VALUES
    assert type(conditions.client_defaults()["alpha"]) is int
    # it is the shipped value of each parameter, which is why a plan leaves them to the base
    assert conditions.client_defaults() == conditions.BASE
    for parameters in SHIPPED.values():
        for key, value in parameters.items():
            assert conditions.client_defaults()[key] == value
    # a caller that changes what it was given changes nothing here
    known, stated = _known(), DEFAULT["conditions"]["workspace"]
    conditions.client_defaults()["workspace_bytes"] = 4096
    conditions.BASE["workspace_bytes"] = 4096
    assert conditions.client_defaults() == VALUES == conditions.BASE
    moved = {**stated, "parameters": {"workspace_bytes": 4096}}
    assert conditions.left_to_base(known["workspace"], moved) is None
    assert conditions.left_to_base(known["workspace"], stated)
    # nor through the cached option table it reads
    with pytest.raises(TypeError):
        conditions.bench_options()["workspace"]["written"] = "4096"
    with pytest.raises(TypeError):
        conditions.bench_options()["workspace"] = {"written": "4096", "type": "size_t"}
    assert conditions.client_defaults() == VALUES
    with pytest.raises(AttributeError):
        conditions.NO_SUCH_NAME
    # the values follow the client, shown with another product, a plain size and another alpha
    _client(monkeypatch, ": 128 * 1024 * 1024)", ": 64 * 1024)")
    assert conditions.client_defaults() == {**VALUES, "workspace_bytes": 64 * 1024}
    _client(monkeypatch, f"default_value({WORKSPACE})", "default_value(4096)")
    assert conditions.client_defaults() == {**VALUES, "workspace_bytes": 4096}
    _client(monkeypatch, f"default_value({WORKSPACE})", "default_value(2 * 1024)")
    assert conditions.client_defaults() == {**VALUES, "workspace_bytes": 2048}
    _client(monkeypatch, ": 128 * 1024 * 1024)", ": 128*1024 *1024)")  # the same product
    assert conditions.client_defaults() == VALUES
    # one literal is read as written, past the range of an int too
    _client(monkeypatch, f"default_value({WORKSPACE})", "default_value(4294967296)")
    assert conditions.client_defaults() == {**VALUES, "workspace_bytes": 1 << 32}
    _client(monkeypatch, ": 128 * 1024 * 1024)", ": 2047 * 1024 * 1024)")  # inside an int
    assert conditions.client_defaults() == {**VALUES, "workspace_bytes": 2047 << 20}
    # The alpha is the value the client holds, a double. An integer literal is read as
    # written (the option table keeps it), and the default is what a double makes of it.
    # That is the same integer up to 2**53 and where a double holds it, else the nearest one.
    largest = 2**63 - 1  # the last integer literal C++ reads as written
    for written, value in (
        ("2.5", 2.5),
        ("2", 2),
        ("-1.0", -1),
        ("0.0", 0),
        (str(2**53), 2**53),
        (str(2**53 + 1), 2**53),
        (str(2**63 - 1024), 2**63 - 1024),
        (str(largest), 2**63),
    ):
        _client(monkeypatch, ALPHA, ALPHA.replace("1.0", written))
        assert conditions.client_defaults() == {**VALUES, "alpha": value}, written
        assert type(conditions.client_defaults()["alpha"]) is type(value)
        if "." not in written:
            assert conditions.bench_options()["alpha"]["default"] == int(written)
    # the shipped values do not, because they are the document's with or without the client
    assert conditions.BASE == VALUES


@pytest.mark.parametrize(
    "old, new, problem",
    [
        (": 128 * 1024 * 1024)", ": defaultWorkspace)", "the default of --workspace changed"),
        ("tuningEnv && tuningMaxWorkSpace ?", "tuningMaxWorkSpace ?", "of --workspace changed"),
        (": 128 * 1024 * 1024)", ": 128 * 1024 * 1024 + 1)", "of --workspace changed"),
        (f"->default_value({WORKSPACE})", "", "of --workspace changed"),
        # octal, hexadecimal, a suffix and a sign, which C++ and Python read differently or
        # which are no size
        (": 128 * 1024 * 1024)", ": 010 * 1024 * 1024)", "of --workspace changed"),
        (": 128 * 1024 * 1024)", ": 0x80 * 1024 * 1024)", "of --workspace changed"),
        (": 128 * 1024 * 1024)", ": 128ULL * 1024 * 1024)", "of --workspace changed"),
        (f"default_value({WORKSPACE})", "default_value(-1)", "of --workspace changed"),
        (f"default_value({WORKSPACE})", "default_value(010)", "of --workspace changed"),
        (": 128 * 1024 * 1024)", ": 128 * 1024 /* MiB */ * 1024)", "of --workspace changed"),
        # a product of int literals past the range of an int, a literal past any integer
        # type, and an option of another type than the one read here
        (": 128 * 1024 * 1024)", ": 2048 * 1024 * 1024)", "of --workspace changed"),
        (": 128 * 1024 * 1024)", ": 1 * 4294967296)", "of --workspace changed"),
        (f"default_value({WORKSPACE})", "default_value(9223372036854775808)", "of --workspace"),
        (
            "value<size_t>(&arg.user_allocated_workspace)",
            "value<int>(&arg.user_allocated_workspace)",
            "of --workspace changed",
        ),
        ("value<double>(&arg.alpha)", "value<float>(&arg.alpha)", "--alpha has no plain numeric"),
        # a default stated twice, however the second call is written, or under a value the
        # client is given outright. The later one counts, and the reader takes neither.
        (
            f"default_value({WORKSPACE})",
            "default_value(4096)->default_value(8192)",
            "of --workspace",
        ),
        (
            f"default_value({WORKSPACE})",
            "default_value(134217728)->default_value (4096)",
            "of --workspace",
        ),
        (
            f"default_value({WORKSPACE})",
            "default_value(134217728)\n            ->default_value\n            (4096)",
            "of --workspace",
        ),
        (
            f"default_value({WORKSPACE})",
            "default_value(134217728)->default_value /* later */ (4096)",
            "of --workspace",
        ),
        (
            f"default_value({WORKSPACE})",
            "default_value(134217728)->actual_value(4096)",
            "of --workspace",
        ),
        (
            "(&arg.alpha)->default_value(1.0)",
            "(&arg.alpha)->default_value(1.0)->default_value(2.0)",
            "--alpha has",
        ),
        # the option declared a second time. Which declaration the client takes is not read.
        (
            '("workspace",',
            '("workspace", value<size_t>(&other)->default_value(4096), "again")\n\n'
            '        ("workspace",',
            "of --workspace",
        ),
        # the int product leaves its range before a later factor brings it back
        (": 128 * 1024 * 1024)", ": 2048 * 1024 * 1024 * 0)", "of --workspace changed"),
        (f"default_value({WORKSPACE})", f"default_value({'9' * 5000})", "of --workspace changed"),
        # an integer literal no C++ integer type holds, as the alpha
        (
            "(&arg.alpha)->default_value(1.0)",
            "(&arg.alpha)->default_value(18446744073709551616)",
            "--alpha has",
        ),
        (
            "(&arg.alpha)->default_value(1.0)",
            f"(&arg.alpha)->default_value({'9' * 5000})",
            "--alpha has",
        ),
        (
            "(&arg.alpha)->default_value(1.0)",
            f"(&arg.alpha)->default_value(1{'0' * 400}.0)",
            "--alpha has",
        ),
        ("(&arg.alpha)->default_value(1.0)", "(&arg.alpha)", "--alpha has no plain numeric"),
        ("(&arg.alpha)->default_value(1.0)", "(&arg.alpha)->default_value(one)", "--alpha has"),
        ("(&arg.alpha)->default_value(1.0)", "(&arg.alpha)->default_value(010)", "--alpha has"),
        ("(&arg.alpha)->default_value(1.0)", "(&arg.alpha)->default_value(1.0f)", "--alpha has"),
        ("(&arg.alpha)->default_value(1.0)", "(&arg.alpha)->default_value(1e0)", "--alpha has"),
    ],
)
def test_a_client_default_written_another_way_is_refused(monkeypatch, old, new, problem):
    _client(monkeypatch, old, new)
    with pytest.raises(conditions.CatalogError, match=re.escape(problem)):
        conditions.client_defaults()
    if "default_value(134217728)" in new or "again" in new:
        # no first value is handed out as the default of an option stated more than once
        row = conditions.bench_options()["workspace"]
        assert (row["default"], row["written"]) == (None, None)
    # the plan's question has no answer then, and it is not read as left to the base cases
    known = _known()
    for name in SHIPPED:
        with pytest.raises(conditions.CatalogError, match=re.escape(problem)):
            conditions.left_to_base(known[name], DEFAULT["conditions"][name])
    assert conditions.BASE == VALUES  # the document's values need no client


SECOND_GROUP = (
    "\n    more.add_options /* again */ ( )\n"
    '        ("workspace", value<size_t>(&other)->default_value(4096), "second");\n'
)


def test_an_option_declared_in_a_second_group_has_no_default(monkeypatch):
    """However the second group's call is spaced, which declaration the client takes is not
    read, so neither default is the client's."""
    _patched(monkeypatch, {"bench": lambda text: text + SECOND_GROUP})
    row = conditions.bench_options()["workspace"]
    assert (row["default"], row["written"]) == (None, None)
    with pytest.raises(conditions.CatalogError, match="the default of --workspace changed"):
        conditions.client_defaults()
    # a group of options the table did not have is found the same way
    late = '\n    more.add_options\n    ( )\n        ("late_option", bool_switch(&y), "late");\n'
    _patched(monkeypatch, {"bench": lambda text: text + late})
    assert conditions.bench_options()["late_option"]["flag"] is True
    assert conditions.client_defaults() == VALUES


@pytest.mark.parametrize(
    ("added", "problem"),
    [
        # the group's call in parentheses, whose options are not walked
        (
            '\n    (more.add_options())(\n        "workspace",\n'
            '        value<size_t>(&other)->default_value(4096), "second");\n',
            "an option group without a readable option",
        ),
        ("\n    more.add_options();\n", "an option group without a readable option"),
        # a name in two adjacent literals is not read as its first part
        (
            '\n    more.add_options()\n        ("work" "space", value<size_t>(&other), "x");\n',
            "an option without a name",
        ),
    ],
)
def test_an_option_group_the_reader_cannot_walk_is_refused(monkeypatch, added, problem):
    """Such a group could declare an option again, so the table is not read past it and no
    default is taken from the part that could be read."""
    _patched(monkeypatch, {"bench": lambda text: text + added})
    for read in (conditions.bench_options, conditions.client_defaults):
        with pytest.raises(conditions.CatalogError, match=problem):
            read()


def test_only_the_clients_default_leaves_a_condition_to_the_base_cases(monkeypatch):
    """A shipped value is left to the base cases because it is the client's default request,
    not because it is the shipped one. With another client default ``left_to_base`` gives
    it up, and takes the client's value instead."""
    stated = DEFAULT["conditions"]
    known = _known()
    for name in SHIPPED:
        assert conditions.left_to_base(known[name], stated[name])
    _client(monkeypatch, ": 128 * 1024 * 1024)", ": 64 * 1024 * 1024)")
    known = _known()
    assert conditions.left_to_base(known["workspace"], stated["workspace"]) is None
    moved = {**stated["workspace"], "parameters": {"workspace_bytes": 64 << 20}}
    assert conditions.left_to_base(known["workspace"], moved)
    for name in set(SHIPPED) - {"workspace"}:  # the other parameters are unaffected
        assert conditions.left_to_base(known[name], stated[name])
    _client(monkeypatch, ALPHA, ALPHA.replace("1.0", "2.0"))
    known = _known()
    assert conditions.left_to_base(known["alpha_host_scalar"], stated["alpha_host_scalar"]) is None
    moved = {**stated["alpha_host_scalar"], "parameters": {"alpha": 2}}
    assert conditions.left_to_base(known["alpha_host_scalar"], moved)
    assert conditions.left_to_base(known["workspace"], stated["workspace"])  # and back
    # An alpha is compared as the double the client holds. Past 2**53 two integers can be
    # one request, and an integer no double holds is none.
    _client(monkeypatch, ALPHA, ALPHA.replace("1.0", str(2**53 + 1)))
    known = _known()

    def left(alpha):
        entry = {**stated["alpha_host_scalar"], "parameters": {"alpha": alpha}}
        return conditions.left_to_base(known["alpha_host_scalar"], entry)

    assert left(2**53) and left(2**53 + 1) and left(float(2**53))
    assert left(2**53 + 2) is None and left(2**53 - 1) is None and left(10**400) is None


# --- the guides restate the default document -------------------------------------------------


def _table(text, header):
    """The rows of the table whose header line starts with ``header``, as lists of cells."""
    lines = text[text.index(header) :].splitlines()[2:]
    rows = []
    for line in lines:
        if not line.strip().startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def _spans(cell):
    return re.findall(r"`([^`]+)`", cell)


def test_the_wiki_tables_give_the_values_of_the_default_document():
    guide = (PACKAGE / "docs" / "evaluation-settings.md").read_text()
    settings = DEFAULT["settings"]
    rows = {_spans(row[0])[0]: row for row in _table(guide, "| Setting | Default | Status |")}
    assert set(rows) == set(settings)
    described = set()
    for name, (_, default, status, _) in rows.items():
        value, spans = settings[name]["value"], _spans(default)
        assert status == settings[name]["status"], name
        if not spans:
            described.add(name)
        elif name == "library_dirs":
            assert spans == [value[side] for side in methodology.SIDES]
        elif isinstance(value, str):
            assert spans == [value], name
        else:
            assert [json.loads(span) for span in spans] == [value], name
            assert type(json.loads(spans[0])) is type(value), name  # false is not 0
    assert described == {"type_names", "load_evidence", "uid_capture"}  # text, not a value
    seen = {}
    for first, default, status, _ in _table(guide, "| Parameter of `conditions` |"):
        for path in _spans(first):
            name, _, key = path.partition(".parameters.")
            assert json.loads(_spans(default)[0]) == SHIPPED[name][key], path
            assert status == DEFAULT["conditions"][name]["status"], path
            seen.setdefault(name, {})[key] = SHIPPED[name][key]
    assert seen == SHIPPED
    # The page of the tuning runs states the default of their --workspace option, which is
    # the document's workspace.
    tuning = (PACKAGE / "docs" / "runtime-edits.md").read_text()
    (stated,) = re.findall(r"`--workspace` defaults to (\d+) bytes \((\d+) MiB\)", tuning)
    size, mib = map(int, stated)
    assert size == SHIPPED["workspace"]["workspace_bytes"] == mib << 20
    for command in (["benchmark", "--report", "queue.json"], ["run", "--logic", "logic.yaml"]):
        assert parsed(command).workspace == size, command[0]


def _stated_parameters(section):
    """``{condition: {parameter: value}}`` of the table of the conditions. A parameter is a
    name in a code span followed by its value. The value is the whole token after the name,
    and one that is not a whole number stays text."""
    given = {}
    for first, arguments, _ in _table(section, "| Condition entry | Default arguments |"):
        parameter = re.search(r"`(\w+)` (?:of )?(\d\S*)", arguments)
        for name in _spans(first) if parameter else ():
            value = parameter[2].rstrip(".,;")
            given[name] = {parameter[1]: int(value) if re.fullmatch(r"[0-9]+", value) else value}
    return given


def test_the_methodology_page_gives_the_values_of_the_default_document():
    guide = (PACKAGE / "docs" / "zero-shot" / "evaluation-methodology.md").read_text()
    section = guide[guide.index("## Settings and evidence") :]
    settings, command = DEFAULT["settings"], DEFAULT["steps"]["timing"]["command"]
    rows = {row[0]: row[1] for row in _table(section, "| Setting | Default | Evidence |")}
    assert _spans(rows["Initialization"]) == [settings["initialization"]["value"]]
    rotating = f"--rotating {settings['rotating_buffer']['value']}"
    assert _spans(rows["Rotating buffers, which flush the data cache"]) == [rotating]
    flush, timer = settings["icache_flush"], settings["gpu_timer"]
    assert rows["Instruction-cache flush"] == f"Off, so no `{flush['flag']}`" and not flush["value"]
    assert rows["Timer"] == f"The host timer, so no `{timer['flag']}`" and not timer["value"]
    assert settings["warmup_iterations"]["value"] == {"iterations_divided_by": 1}
    assert rows["Warm-up"] == "`--cold_iters` equal to `--iters`"
    rule = settings["iterations"]["value"]
    timed = re.search(
        r"ceil\((\d+) ms / \(max\(T_compute, T_memory\) \+ (\d+) us\)\)", rows["Timed iterations"]
    )
    assert (int(timed[1]), int(timed[2])) == (rule["target_ms"], rule["overhead_us"])
    # the selection and the scalars are words of the shipped timing command
    words = command.split()
    stated = {option: _value(words, option) for option in ("--algo_method", "--requested_solution")}
    assert stated == {"--algo_method": "heuristic", "--requested_solution": "1"}
    selection = " ".join(f"{option} {value}" for option, value in stated.items())
    scalars = f"alpha {_value(words, '--alpha')} and beta {_value(words, '--beta')}"
    assert rows["Solution selection and scalars"] == f"`{selection}`, {scalars}"
    count = settings["condition_sizes"]["value"]
    assert count == 1 and rows["Run-time conditions"].startswith("One fresh size for each")
    assert settings["aggregation"]["value"] == "geomean"
    assert rows["Aggregation"].startswith("The geometric mean")
    assert _stated_parameters(section) == SHIPPED
    # a value that only begins with the shipped digits is not read as the shipped value
    for name, key, written, changed in (
        ("alpha_host_scalar", "alpha", "`alpha` of 1", "`alpha` of 1.5"),
        ("padded_leading_dimensions", "padding", "`padding` of 0", "`padding` of 0.25"),
    ):
        assert written in section
        given = _stated_parameters(section.replace(written, changed))
        assert given[name] == {key: changed.rpartition(" ")[2]} != SHIPPED[name]
        assert given != SHIPPED
