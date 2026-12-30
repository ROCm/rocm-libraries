# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Turn a Kintsugi report into an optimization graph for people and coding agents.

The graph joins what the report already records. Its nodes are the exact problem, the
kernel hipBLASLt selects for it, each launch parameter of that kernel, the quantities
and guards the parameter couples to, every proposed edit and what happened to it.
A structure plan adds the kernel's stored parameters and the values next to them.

Every node and edge names its tier, runtime or compile-time, and the source of its
content. A source is the static oracle, a model, a GPU measurement or nothing yet.
Nothing here measures or predicts.
"""

from __future__ import annotations

import math
import re
import shlex
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from tensilelite.Kintsugi.parameters import tunable_parameters

from . import launch
from .advisor.zeroshot import methodology
from .logic_patch import LogicText
from .queue import selector
from .schema import SchemaError, encode, require, sha256

SCHEMA = "kintsugi.graph/2"
RUNTIME, COMPILE_TIME = "runtime", "compile_time"
# How an edit is applied and tested. Each entry is a label, what it costs and the full rule.
TIERS = {
    RUNTIME: (
        "Runtime",
        "no recompile",
        "A launch override of the installed kernel. A run tests it with --edit and exports a "
        "measured win as a tuning-cache overlay row.",
    ),
    COMPILE_TIME: (
        "Compile-time",
        "rebuild kernel",
        "Stored kernel state. Testing it means patching the logic file and rebuilding the "
        "library. It is never queued, measured or exported to an overlay by a run.",
    ),
}
STATIC, ANALYTICAL, MEASURED, UNMEASURED = "static_oracle", "analytical", "measured", "unmeasured"
# Where the content of a node or edge comes from. Each entry is a label, a badge and a meaning.
PROVENANCES = {
    STATIC: (
        "Static / oracle",
        "ORACLE",
        "Determined on the CPU by the logic file, TensileLite's solution generator or a "
        "static guard. Deterministic.",
    ),
    ANALYTICAL: (
        "Analytical",
        "PREDICTED",
        "Predicted on the CPU by a model. Not a measurement.",
    ),
    MEASURED: (
        "Measured",
        "MEASURED",
        "Observed on a GPU: timed against the unchanged kernel, or refused by the runtime.",
    ),
    UNMEASURED: (
        "Unmeasured",
        "UNMEASURED",
        "Not measured on a GPU and without a usable forecast, or stopped by a guard.",
    ),
}
# The evidence an edit rests on. Exactly one applies, in this order of precedence.
EVIDENCE = {
    "measured": ("MEASURED", "Timed on a GPU against the unchanged kernel."),
    "blocked": ("BLOCKED", "Stopped by a guard before it could be timed."),
    "analytical": ("PREDICTED", "Forecast by a CPU model, not measured."),
    "unmeasured": ("UNMEASURED", "Legal, but neither measured nor forecast."),
}
# MAX_GSU_WORKSPACE_SIZE of the WorkspaceCheck predicate in ContractionTaskPredicates.hpp.
SPLIT_WORKSPACE_LIMIT = 128 * 1024 * 1024
SPLIT = "GlobalSplitU"
PROGRAM = ["python3", "-m", "kintsugi"]
PYTHONPATH = ["projects/hipblaslt/utilities", "projects/hipblaslt/tensilelite"]
NODE_TYPES = ("problem", "solution", "parameter", "derived", "constraint", "edit", "outcome")
EDGE_TYPES = (
    "selects",
    "configures",
    "couples_to",
    "constrains",
    "proposes",
    "perturbs",
    "satisfies",
    "blocked_by",
    "outcome",
)

# Stage, title, rule and tier of every guard an edit can meet, in the order Kintsugi applies
# them. The tier says whether the guard protects the launch or the generated kernel.
GUARDS = {
    "problem-dimensions": (
        "plan",
        "Positive problem size",
        "Every problem dimension is positive.",
        RUNTIME,
    ),
    "incumbent-supported": (
        "plan",
        "Replayable incumbent",
        "The generator can replay the selected kernel: valid, checked, generated and with a UID.",
        COMPILE_TIME,
    ),
    "launch-restriction": (
        "plan",
        "Launch restriction",
        "No problem or kernel flag listed in the parameter's blocked_by rules out the override.",
        RUNTIME,
    ),
    "incumbent-value": (
        "plan",
        "Known incumbent value",
        "The stored value is positive, or an automatic value the planner can resolve for the row.",
        RUNTIME,
    ),
    "override-range": (
        "plan",
        "Override range",
        "The target is an integer inside the parameter's launch range.",
        RUNTIME,
    ),
    "generator-legality": (
        "plan",
        "Generator legality",
        "TensileLite still accepts the solution when it replays its derivation with the edit.",
        COMPILE_TIME,
    ),
    "lds-capacity": (
        "plan",
        "LDS capacity",
        "The local data share one workgroup allocates fits the limit TensileLite derives for "
        "the device.",
        COMPILE_TIME,
    ),
    "runtime-support": (
        "plan",
        "Runtime support flag",
        "The kernel was generated with the parameter's support flag, so a launch can override it.",
        RUNTIME,
    ),
    "split-workspace": (
        "runtime",
        "Split workspace cap",
        "hipBLASLt drops a solution whose split workspace, M x N x batch x bytes per element x "
        "split, exceeds 128 MiB.",
        RUNTIME,
    ),
    "queue-policy": (
        "queue",
        "Queue policy",
        "Removals and changes are queued; additions need --include-additions or --edit.",
        RUNTIME,
    ),
    "queue-limit": (
        "queue",
        "Queue limit",
        "The edit is within the first --limit queued edits.",
        RUNTIME,
    ),
    "launch": (
        "measure",
        "Benchmark launch",
        "Every benchmark process wrote a valid result.",
        RUNTIME,
    ),
    "incumbent-binding": (
        "measure",
        "Incumbent binding",
        "The installed solution, architecture and CU count match the planned incumbent.",
        RUNTIME,
    ),
    "runtime-acceptance": (
        "measure",
        "Runtime acceptance",
        "hipBLASLt accepts the override for the installed solution and problem.",
        RUNTIME,
    ),
    "timing-convergence": (
        "measure",
        "Timing convergence",
        "Every timed launch reports converged or stable adaptive timing.",
        RUNTIME,
    ),
    "timing-spread": (
        "decide",
        "Timing spread",
        "Neither timing series spreads beyond the limit (100 x the standard deviation of log times).",
        RUNTIME,
    ),
    "bitwise": (
        "decide",
        "Bitwise result",
        "The edited launch reproduces the baseline output.",
        RUNTIME,
    ),
    "signal": (
        "decide",
        "Signal above dispersion",
        "|ln(edited / baseline)| exceeds the combined log spread of both timing series.",
        RUNTIME,
    ),
    "noise-floor": (
        "decide",
        "Noise floor",
        "The median changes by more than the noise floor.",
        RUNTIME,
    ),
    "export-key": (
        "export",
        "First win per problem key",
        "Only the first win for a full problem key becomes an overlay row.",
        RUNTIME,
    ),
}
# A guard checked while planning or queueing is static; the others need a GPU run.
STAGE_PROVENANCE = {
    "plan": STATIC,
    "runtime": STATIC,
    "queue": STATIC,
    "measure": MEASURED,
    "decide": MEASURED,
    "export": MEASURED,
}

# Quantities of one launch that follow from the problem, the kernel and its parameters.
DERIVED = {
    "tile_grid": (
        "Tile grid",
        "ceil(M / MacroTile0) x ceil(N / MacroTile1) x batch",
        "Output tiles the kernel covers: one workgroup per tile before any split.",
    ),
    "workgroups": ("Workgroups", "tile_grid x split", "Workgroups one launch starts."),
    "grid_occupancy": (
        "Grid occupancy",
        "workgroups / compute units",
        "Workgroups per compute unit. Below 1 the launch leaves compute units idle.",
    ),
    "summation_loops": (
        "Summation loops",
        "K / (DepthU x split)",
        "Unrolled summation iterations each workgroup runs.",
    ),
    "split_workspace": (
        "Split workspace",
        "M x N x batch x bytes per element x split, for a split above 1",
        "Bytes staged to combine the partial sums of a split.",
    ),
}
# Launch quantities that follow a kernel quantity a structural edit changes.
KERNEL_COUPLINGS = {
    "MacroTile0": {"tile_grid": "resizes", "workgroups": "resizes", "grid_occupancy": "resizes"},
    "MacroTile1": {"tile_grid": "resizes", "workgroups": "resizes", "grid_occupancy": "resizes"},
    "DepthU": {"summation_loops": "divides"},
}
# What a launch parameter changes, and what its effect depends on without changing it.
COUPLINGS = {
    SPLIT: {
        "workgroups": "scales",
        "grid_occupancy": "scales",
        "summation_loops": "divides",
        "split_workspace": "scales",
    },
    "WorkGroupMapping": {"tile_grid": "orders"},
}
OCCUPANCY_BUCKETS = ((0.25, "< 0.25"), (1, "0.25 to 1"), (4, "1 to 4"), (32, "4 to 32"))
OUTCOMES = {
    "win": "Win",
    "loss": "Loss",
    "unresolved": "Unresolved",
    "skipped": "Skipped by runtime",
    "error": "Error",
    "preview": "Preview only",
    "illegal": "Illegal",
    "blocked": "Blocked",
    "queued": "Queued, not measured",
    "not_queued": "Not queued",
    "untested": "Legal, needs a rebuild to test",
}
OUTCOME_TIER = dict.fromkeys(OUTCOMES, RUNTIME) | dict.fromkeys(
    ("illegal", "untested"), COMPILE_TIME
)
OUTCOME_PROVENANCE = {
    **dict.fromkeys(("win", "loss", "unresolved", "skipped", "error"), MEASURED),
    **dict.fromkeys(("illegal", "blocked"), STATIC),
    **dict.fromkeys(("preview", "queued", "not_queued", "untested"), UNMEASURED),
}
_NAME_FIELDS = {
    "GlobalSplitU": "GSU",
    "WorkGroupMapping": "WGM",
    "StreamK": "SK",
    "StaggerU": "SU",
    "PrefetchGlobalRead": "PGR",
    "PrefetchLocalRead": "PLR",
    "1LDSBuffer": "LDSB",
}
_ALGORITHMS = {"MB": "MultipleBuffer", "SB": "SingleBuffer", "MBSK": "MultipleBufferSingleKernel"}
_LOGIC_FIELDS = (
    "MacroTile0 MacroTile1 DepthU WorkGroup NumThreads WavefrontSize MatrixInstruction MIWaveGroup "
    "MIWaveTile GlobalSplitU GlobalSplitUAlgorithm _GlobalAccumulation WorkGroupMapping "
    "WorkGroupMappingXCC StreamK StaggerU StaggerUMapping StaggerUStride PrefetchGlobalRead "
    "PrefetchLocalRead 1LDSBuffer LdsNumBytes MaxOccupancy LoopIters VectorWidthA VectorWidthB "
    "GlobalReadVectorWidthA GlobalReadVectorWidthB LocalReadVectorWidth StoreVectorWidth "
    "DirectToLds TransposeLDS _WorkspaceSizePerElemC WorkspaceCheck InternalSupportParams"
).split()


def decode_solution_name(name):
    """Read the launch geometry that TensileLite spells out in a generated solution name."""
    config = {}

    def integers(pattern):
        match = re.search(rf"(?<![A-Za-z0-9]){pattern}(?=_|$)", name)
        return [int(text.replace("n", "-")) for text in match.groups()] if match else None

    tile = integers(r"MT(\d+)x(\d+)x(\d+)")
    if tile:
        config["MacroTile0"], config["MacroTile1"], config["DepthU"] = tile
    group = integers(r"WG(\d+)_(\d+)_(\d+)")
    if group:
        config["WorkGroup"] = group
        config["NumThreads"] = math.prod(group)
    for field, short in _NAME_FIELDS.items():
        value = integers(rf"{short}(n?\d+)")
        if value:
            config[field] = value[0]
    algorithm = re.search(r"(?<![A-Za-z0-9])GSUA([A-Z]+)(?=_|$)", name)
    if algorithm:
        config["GlobalSplitUAlgorithm"] = _ALGORITHMS.get(algorithm.group(1), algorithm.group(1))
    return config


def read_logic(path):
    """Read stored kernel state with a YAML parser alone, never the kernel generator."""
    try:
        import yaml
    except ImportError as error:
        raise ValueError(f"--logic requires PyYAML: {error}") from error
    data = Path(path).read_bytes()
    try:
        if hasattr(yaml, "CSafeLoader"):
            document = yaml.load(data, Loader=yaml.CSafeLoader)
        else:
            document = yaml.safe_load(data)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: invalid YAML: {error}") from error
    try:
        text = LogicText(data)
    except (SchemaError, ValueError, UnicodeDecodeError):
        text = None  # not a layout TensileLite writes, so it cannot be patched by line
    if isinstance(document, list) and len(document) >= 9:
        device = document[2]
        document = {
            "ArchitectureName": device["Architecture"] if isinstance(device, dict) else device,
            "CUCount": device.get("CUCount") if isinstance(device, dict) else None,
            "Solutions": document[5],
            "ExactLogic": document[7],
            "PerfMetric": document[10] if len(document) > 10 else None,
            "DefaultSolution": document[12] if len(document) > 12 else None,
        }
    require(
        isinstance(document, dict) and isinstance(document.get("Solutions"), list),
        f"{path}: expected TensileLite library logic",
    )
    default = document.get("DefaultSolution") or {}
    solutions = []
    for solution in document["Solutions"]:
        require(isinstance(solution, dict), f"{path}: expected solution mappings")
        solutions.append({**default, **solution})
    exact = []
    for row in document.get("ExactLogic") or []:
        match row:
            case [[dim_m, dim_n, batch, dim_k, *_], [slot, *rest]]:
                efficiency = rest[0] if rest and type(rest[0]) in (int, float) else None
                exact.append((dict(m=dim_m, n=dim_n, batch=batch, k=dim_k), slot, efficiency))
            case _:
                raise ValueError(f"{path}: invalid ExactLogic row")
    return {
        "sha256": sha256(data),
        "arch": document.get("ArchitectureName"),
        "compute_units": document.get("CUCount"),
        "perf_metric": document.get("PerfMetric"),
        "solutions": solutions,
        "exact": exact,
        "text": text,
    }


def _shell(arguments):
    path = ":".join(PYTHONPATH)
    return f'PYTHONPATH="{path}${{PYTHONPATH:+:$PYTHONPATH}}" ' + shlex.join(
        [*PROGRAM, *map(str, arguments)]
    )


def _command(identifier, title, arguments, *, gpu, needs, edits=()):
    arguments = [str(argument) for argument in arguments]
    return {
        "id": identifier,
        "title": title,
        "requires_gpu": gpu,
        "needs": needs,
        "argv": [*PROGRAM, *arguments],
        "shell": _shell(arguments),
        "edits": list(edits),
    }


def _default_target(parameter, before):
    """The target the planner proposes without a --target for this parameter."""
    return parameter.alternative if before == parameter.neutral else parameter.neutral


def _delta(baseline, edited):
    return 100 * (edited - baseline) / baseline


def _direction(delta, floor):
    if delta is None:
        return None
    return "flat" if abs(delta) <= floor else "faster" if delta < 0 else "slower"


def _bucket(occupancy):
    for limit, label in OCCUPANCY_BUCKETS:
        if occupancy < limit:
            return label
    return ">= 32"


NOT_MEASURED = "Not measured on a GPU yet."


def analytical_evidence(expected, backend, kinds, rows, missing=None):
    """What a CPU model forecasts for an edit, or why it forecasts nothing."""
    if backend is not None and expected is not None:
        return {
            "status": "predicted",
            "model": backend,
            "kind": kinds.get(backend),
            "delta_pct": expected,
            "detail": None,
        }
    details = [row.get("detail") for row in rows if row.get("status") != "ok" and row.get("detail")]
    detail = "; ".join(dict.fromkeys(details)) or missing
    if not detail:
        detail = "No model was asked." if not rows else "No backend returned a usable forecast."
    return {"status": "unscored", "model": None, "kind": None, "delta_pct": None, "detail": detail}


def measured_evidence(measurement, missing=NOT_MEASURED):
    """What a GPU run observed for an edit, stated so that a preview cannot pass for it.

    Only a timed edit has a change and a spread.
    """
    if measurement is None:
        return dict(status="not_measured", detail=missing)
    decision, detail = measurement["decision"], measurement["detail"]
    if decision in ("skipped", "error"):
        status = "refused" if decision == "skipped" else "error"
        return dict(status=status, decision=decision, detail=detail)
    spread = measurement.get("dispersion_log")
    timed = dict(
        decision=decision,
        delta_pct=measurement["delta_pct"],
        spread_pct=None if spread is None else 100 * spread,
        baseline_us=measurement["baseline_median_us"],
        edited_us=measurement["edited_median_us"],
    )
    if measurement["verifier"] != "bench":
        return dict(
            timed, status="preview", detail="Fixture timings: a preview, never a measurement."
        )
    return dict(timed, status="measured", detail=detail)


def evidence_class(status, analytical):
    """The evidence class of an edit, one of measured, blocked, analytical or unmeasured."""
    if status in ("win", "loss", "unresolved"):
        return "measured"
    if status in ("illegal", "blocked", "skipped", "error"):
        return "blocked"
    return "analytical" if analytical["status"] == "predicted" else "unmeasured"


def evidence(status, trace, analytical, measured):
    """The three layers of evidence side by side, and the class that sums them up.

    ``static`` names the first guard that stopped the edit, if one did.
    """
    stopped = next((entry for entry in trace if entry["status"] == "fail"), None)
    return {
        "class": evidence_class(status, analytical),
        "static": (
            None
            if stopped is None
            else {
                "guard": stopped["constraint"],
                "stage": stopped["stage"],
                "reason": stopped["reason"],
            }
        ),
        "analytical": analytical,
        "measured": measured,
    }


def provenance_of(proof):
    """The provenance of an edit is its evidence class, with a stopped edit left unmeasured."""
    return {"measured": MEASURED, "analytical": ANALYTICAL}.get(proof["class"], UNMEASURED)


class _Graph:
    """Collect nodes and edges once each, then emit them in a fixed order."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}

    def node(self, identifier, kind, label, *, tier, provenance, **fields):
        require(tier in TIERS and provenance in PROVENANCES, f"untyped graph node {identifier}")
        self.nodes[identifier] = dict(
            id=identifier, type=kind, label=label, tier=tier, provenance=provenance, **fields
        )
        return identifier

    def edge(self, kind, source, target, *, tier, provenance, **fields):
        """An edge is identified by its type and endpoints; omit fields without a value."""
        identifier = (kind, source, target)
        require(identifier not in self.edges, f"duplicate graph edge {identifier}")
        require(tier in TIERS and provenance in PROVENANCES, f"untyped graph edge {identifier}")
        known = {name: value for name, value in fields.items() if value is not None}
        self.edges[identifier] = dict(
            type=kind, source=source, target=target, tier=tier, provenance=provenance, **known
        )
        return self.edges[identifier]

    def ordered(self):
        for edge in self.edges.values():
            require(
                edge["source"] in self.nodes and edge["target"] in self.nodes,
                f"dangling graph edge {edge['source']} > {edge['target']}",
            )
        guards = {f"constraint:{guard}": place for place, guard in enumerate(GUARDS)}
        nodes = sorted(
            self.nodes.values(),
            key=lambda node: (NODE_TYPES.index(node["type"]), guards.get(node["id"], 0)),
        )
        edges = sorted(self.edges.values(), key=lambda edge: EDGE_TYPES.index(edge["type"]))
        return nodes, edges


def _compute_units(report):
    """Prefer the device that was measured over the plan and the scorer's model."""
    environment = report.get("environment") or {}
    hardware = (report.get("prediction_provenance") or {}).get("hardware") or {}
    for value, source in (
        (environment.get("compute_units"), "measured device"),
        (report.get("compute_units"), "plan"),
        (hardware.get("N_CU"), "scorer hardware model"),
    ):
        if type(value) is int and value > 0:
            return {"value": value, "source": source}
    return {"value": None, "source": None}


def _problem_type(problem_type):
    """Keep the fields that name the GEMM, not the generator's whole problem state."""
    summary = {
        name: problem_type[name]
        for name in (
            "OperationType DataType DataTypeA DataTypeB DestDataType ComputeDataType TransposeA "
            "TransposeB HighPrecisionAccumulate UseBias Activation ActivationType GroupedGemm "
            "Index01A Index01B"
        ).split()
        if name in problem_type
    }
    try:
        bench = launch.problem(problem_type, dict(m=1, n=1, k=1, batch=1))
        summary["bench"] = {
            name: value
            for name, value in bench.items()
            if name not in ("m", "n", "k", "batch_count")
        }
    except (KeyError, ValueError):
        summary["bench"] = None
    return summary


def bench_arguments(problem_type, problem):
    """hipblaslt-bench arguments that describe one exact problem, or None for an odd type."""
    try:
        return launch.problem_args(launch.problem(problem_type, problem))
    except (KeyError, ValueError):
        return None


def _workspace_of(record):
    """The workspace size the probe command of a recorded measurement states, or None.

    None when the record has no probe command as a launch saves it, or when the command does
    not state one decimal --workspace size.
    """
    commands = record.get("commands")
    probe = commands.get("probe") if isinstance(commands, dict) else None
    # Words as a launch saves them (launch.saved_options), with the option stated once and
    # in no other spelling (--workspace=N).
    words = isinstance(probe, list) and all(
        isinstance(word, str) and "\0" not in word for word in probe
    )
    if not words or [word.partition("=")[0] for word in probe].count("--workspace") != 1:
        return None
    if "--workspace" not in probe:
        return None
    value = probe[probe.index("--workspace") + 1 :][:1]
    if not value or not re.fullmatch(r"[0-9]{1,20}", value[0]):
        return None
    size = int(value[0])
    return size if size < 2**64 else None  # what the client's size_t holds


UNKNOWN_WORKSPACE = "the recorded launches state no one workspace: the default is used"


def _recorded_workspace(records):
    """Return ``(size, doubt)`` for the workspace the recorded bench launches stated.

    ``size`` is the one size every record states, and ``doubt`` is then None. A record that
    failed before its probe is left out. ``bench_runner`` leaves it as an error with no
    incumbent, no commands and no timing count, relaunch or timed pair. If the other records
    state different sizes, or one states none that ``_workspace_of`` can read, the result is
    ``(None, UNKNOWN_WORKSPACE)`` and the offered commands use the default workspace. If no
    other record exists, the result is ``(None, None)``.
    """

    def before_probe(record):
        failed = record.get("decision") == "error" and record.get("commands") == {}
        status = record.get("timing_status")
        counted = any(status.values()) if isinstance(status, dict) else status is not None
        launched = counted or record.get("relaunches") or record.get("pairs_us")
        return failed and "incumbent" in record and record["incumbent"] is None and not launched

    stated = {_workspace_of(record) for record in records if not before_probe(record)}
    if not stated:
        return None, None
    if len(stated) > 1 or None in stated:
        return None, UNKNOWN_WORKSPACE
    return stated.pop(), None


def _geometry(problem, config, problem_type, split, units):
    """Launch quantities of one exact row, with tiles counted as the launch counts workgroups
    (``ContractionSolution::calculateGrid``)."""
    tile = [config.get(name) for name in ("MacroTile0", "MacroTile1", "DepthU")]
    if not all(type(size) is int and size > 0 for size in tile):
        return None
    rows, columns = problem["m"], problem["n"]
    if problem_type.get("Index01B") == 0:
        rows, columns = columns, rows
    tiles = [math.ceil(rows / tile[0]), math.ceil(columns / tile[1])]
    grid = tiles[0] * tiles[1] * problem["batch"]
    geometry = {
        "tiles": tiles,
        "tile_grid": grid,
        "split": split,
        "workgroups": None,
        "grid_occupancy": None,
        "summation_loops": None,
        "depth_loops": problem["k"] / tile[2],
        "partial_tiles": [rows % tile[0] != 0, columns % tile[1] != 0],
    }
    if split:
        geometry["workgroups"] = grid * split
        geometry["summation_loops"] = problem["k"] / (tile[2] * split)
        if units:
            geometry["grid_occupancy"] = grid * split / units
    return geometry


def _workspace(problem, bytes_per_element, split):
    return (
        problem["m"]
        * problem["n"]
        * problem["batch"]
        * bytes_per_element
        * (split if split > 1 else 0)
    )


def _evaluation(guard, status, reason=None, **fields):
    entry = dict(constraint=f"constraint:{guard}", stage=GUARDS[guard][0], status=status)
    entry["reason"] = reason
    entry.update({name: value for name, value in fields.items() if value is not None})
    return entry


def _measured_trace(record, report, exported):
    """Replay the order of binding.py and decision.py from the fields a record keeps."""
    bench = record["verifier"] == "bench"
    decision, detail = record["decision"], record.get("detail")
    if decision == "error":
        return [_evaluation("launch", "fail", detail)]
    trace = [_evaluation("launch", "pass")] if bench else []
    if decision == "skipped":
        mismatch = str(detail).startswith(("planned UID", "planned architecture", "AutoGSU used"))
        if mismatch:
            return [*trace, _evaluation("incumbent-binding", "fail", detail)]
        return [
            *trace,
            _evaluation("incumbent-binding", "pass"),
            _evaluation("runtime-acceptance", "fail", detail),
        ]
    if bench:
        trace += [
            _evaluation("incumbent-binding", "pass"),
            _evaluation("runtime-acceptance", "pass"),
        ]
        noisy = record["timing_status"]["noisy"]
        trace.append(
            _evaluation(
                "timing-convergence",
                "fail" if noisy else "pass",
                (
                    f"{noisy} of {2 * record['repeats']} timed launches did not converge"
                    if noisy
                    else None
                ),
                observed=noisy,
                limit=0,
            )
        )
    if "sd_log" not in record:
        return trace
    spread = 100 * max(record["sd_log"].values())
    limit = record.get("max_spread_pct")
    stable = limit is None or spread <= limit
    trace.append(
        _evaluation(
            "timing-spread",
            "pass" if stable else "fail",
            None if stable else f"Spread {spread:.2f}% exceeds the {limit:g}% limit",
            observed=spread,
            limit=limit,
            unit="%",
        )
    )
    bitwise = record.get("bitwise_ok")
    if bitwise is None:
        trace.append(_evaluation("bitwise", "not_evaluated", "Bitwise equality was not checked"))
    else:
        trace.append(
            _evaluation(
                "bitwise",
                "pass" if bitwise else "fail",
                None if bitwise else "The edited launch changed the output",
            )
        )
    if not stable or bitwise is False:
        return trace
    baseline, edited = record["baseline_median_us"], record["edited_median_us"]
    signal, dispersion = abs(record["ln_ratio"]), record["dispersion_log"]
    change, floor = 100 * abs(edited - baseline) / baseline, record["noise_floor_pct"]
    trace.append(
        _evaluation(
            "signal",
            "pass" if signal > dispersion else "fail",
            None if signal > dispersion else "The change is within the spread of the two series",
            observed=signal,
            limit=dispersion,
        )
    )
    trace.append(
        _evaluation(
            "noise-floor",
            "pass" if change > floor else "fail",
            None if change > floor else f"The median changes by {change:.2f}%, within {floor:g}%",
            observed=change,
            limit=floor,
            unit="%",
        )
    )
    if bench and decision == "win":
        if not report["exported"]:
            trace.append(
                _evaluation("export-key", "not_evaluated", "This report has no exported rows")
            )
        elif exported:
            trace.append(_evaluation("export-key", "pass"))
        else:
            trace.append(
                _evaluation("export-key", "fail", "An earlier win already holds this problem key")
            )
    return trace


def _status(edit, candidate, record, trace, queued):
    if record is not None:
        return record["decision"] if record["verifier"] == "bench" else "preview"
    if candidate.get("excluded") == "illegal" or not edit["legal"] or edit["reject_reasons"]:
        return "illegal"
    if any(entry["status"] == "fail" and entry["stage"] in ("plan", "runtime") for entry in trace):
        return "blocked"
    return "queued" if queued else "not_queued"


class _Builder:
    def __init__(self, report, logic, structure, report_path, title):
        self.report = report
        self.logic = logic
        self.structure = structure
        self.report_path = None if report_path is None else str(report_path)
        self.title = title
        self.graph = _Graph()
        self.parameters = tunable_parameters()
        self.units = _compute_units(report)
        self.floor = report.get("noise_floor_pct") or 1.0
        self.records = {record["edit_id"]: record for record in report["measurements"]}
        self.exported = {row.get("measurement_sha256") for row in report["exported"]}
        self.queue = {identifier: place for place, identifier in enumerate(report["queue"])}
        self.rows = {}
        self.slots = {}
        self.edits = []
        self.evaluations = defaultdict(Counter)
        self.blocked = defaultdict(list)
        self.commands = []
        if logic is not None:
            require(
                logic["sha256"] == report["source"]["logic_sha256"],
                "the logic file does not match the report's logic_sha256",
            )
        if structure is not None:
            require(
                structure["source"]["logic_sha256"] == report["source"]["logic_sha256"],
                "the structure plan does not match the report's logic_sha256",
            )
            require(structure["arch"] == report["arch"], "the structure plan is for another arch")

    # Rows, kernels and parameters -------------------------------------------------

    def _collect(self):
        """Index every exact row the report or the logic file knows, by file position."""
        report = self.report
        entries = [candidate["edit"] for candidate in report["candidates"]] + report["unresolved"]
        for entry in entries:
            row, slot = entry["exact_index"], entry.get("solution_index")
            if slot is None or "problem" not in entry:
                continue
            self.rows.setdefault(row, dict(problem=entry["problem"], slot=slot, planned=True))
            self.slots.setdefault(
                slot,
                {
                    name: entry.get(name)
                    for name in (
                        "solution_id solution_name kernel_name active_signature code_object_sha256"
                    ).split()
                },
            )
        if self.logic is None:
            return
        for row, (problem, slot, efficiency) in enumerate(self.logic["exact"]):
            known = self.rows.get(row)
            if known is not None:
                require(
                    known["problem"] == problem and known["slot"] == slot,
                    f"the logic file disagrees with the report on exact row {row}",
                )
            else:
                known = self.rows[row] = dict(problem=problem, slot=slot, planned=False)
            known["efficiency"] = efficiency
            if slot not in self.slots:
                state = self.logic["solutions"][slot]
                self.slots[slot] = {
                    "solution_id": state.get("SolutionUID"),
                    "solution_name": state.get("SolutionNameMin"),
                    "kernel_name": state.get("KernelNameMin"),
                    "active_signature": None,
                    "code_object_sha256": None,
                }

    def _config(self, slot):
        if self.logic is not None:
            state = self.logic["solutions"][slot]
            return {name: state[name] for name in _LOGIC_FIELDS if name in state}, "logic file"
        config = decode_solution_name(self.slots[slot]["solution_name"] or "")
        return config, "solution name" if config else None

    def _launch_values(self):
        """The value each row's edits start from. An automatic split is the planner's resolved
        one (Origami's grid selection), which the launch's own choice can differ from."""
        values = defaultdict(dict)
        for candidate in self.report["candidates"]:
            edit = candidate["edit"]
            values[edit["solution_index"], edit["param"]][edit["exact_index"]] = edit["from"]
        return values

    def _structure(self):
        graph, report = self.graph, self.report
        problem_type = report["problem_type"]
        values = self._launch_values()
        supported = {}
        for candidate in report["candidates"]:
            edit = candidate["edit"]
            supported[edit["solution_index"], edit["param"]] = edit["runtime_expressible"]
        timings = defaultdict(list)
        installed = {}
        for candidate in report["candidates"]:
            record = self.records.get(candidate["edit"]["id"])
            if record is not None and record["verifier"] == "bench":
                if "baseline_median_us" in record:
                    timings[candidate["edit"]["exact_index"]].append(record["baseline_median_us"])
                incumbent = record.get("incumbent") or {}
                if type(incumbent.get("solution_index")) is int:
                    installed[candidate["edit"]["solution_index"]] = incumbent["solution_index"]

        groups = defaultdict(set)
        for group in report["equivalence"]:
            if len(group["members"]) > 1:
                for member in group["members"]:
                    groups[member].update(set(group["members"]) - {member})

        by_slot = defaultdict(list)
        for row in sorted(self.rows):
            by_slot[self.rows[row]["slot"]].append(row)
        self.configs = {}
        for slot in sorted(self.slots):
            identity = self.slots[slot]
            config, source = self._config(slot)
            self.configs[slot] = config
            tile = [config.get(name) for name in ("MacroTile0", "MacroTile1", "DepthU")]
            label = f"#{slot}" + (f" MT{tile[0]}x{tile[1]}x{tile[2]}" if all(tile) else "")
            graph.node(
                f"solution:{slot}",
                "solution",
                label,
                tier=COMPILE_TIME,
                provenance=STATIC,
                solution_index=slot,
                installed_index=installed.get(slot),
                config=config,
                config_source=source,
                rows=by_slot[slot],
                equivalent=sorted(groups.get(identity["solution_id"], ())),
                **identity,
            )
            support = config.get("InternalSupportParams")
            for parameter in self.parameters.values():
                name = parameter.name
                stored = config.get(name) if type(config.get(name)) is int else None
                flag = supported.get((slot, name))
                if flag is None and isinstance(support, dict):
                    flag = support.get(parameter.support_flag) is True
                launches = defaultdict(list)
                for row, value in sorted(values.get((slot, name), {}).items()):
                    launches[value].append(row)
                shown = sorted(launches) or ([stored] if stored is not None else [])
                automatic = stored is not None and stored == parameter.automatic
                text = ", ".join(map(str, shown)) if shown else "?"
                node = graph.node(
                    f"parameter:{slot}:{name}",
                    "parameter",
                    f"{parameter.label} = {'auto: ' if automatic else ''}{text}",
                    tier=RUNTIME,
                    provenance=STATIC,
                    name=name,
                    domain=name,
                    coupling_group=parameter.label,
                    solution=f"solution:{slot}",
                    stored=stored,
                    automatic=automatic,
                    supported=flag,
                    launch_values=[
                        dict(value=value, rows=rows) for value, rows in sorted(launches.items())
                    ],
                    rows=by_slot[slot],
                )
                graph.edge(
                    "configures",
                    f"solution:{slot}",
                    node,
                    tier=RUNTIME,
                    provenance=STATIC,
                    stored=stored,
                    supported=flag,
                )

        self.geometry = {}
        split = self.parameters.get(SPLIT)
        for row in sorted(self.rows):
            known = self.rows[row]
            problem, slot = known["problem"], known["slot"]
            config = self.configs[slot]
            launched = values.get((slot, SPLIT), {}).get(row)
            if launched is None and split is not None:
                stored = config.get(SPLIT)
                launched = stored if type(stored) is int and stored > 0 else None
            geometry = _geometry(problem, config, problem_type, launched, self.units["value"])
            self.geometry[row] = geometry
            baseline = median(timings[row]) if timings[row] else None
            gflops = None
            if baseline:
                operations = 2 * math.prod(problem[key] for key in ("m", "n", "k", "batch"))
                gflops = operations / (baseline * 1000)
            label = f"{problem['m']} x {problem['n']} x {problem['k']}"
            if problem["batch"] != 1:
                label += f" (batch {problem['batch']})"
            node = graph.node(
                f"problem:{row}",
                "problem",
                label,
                tier=RUNTIME,
                provenance=STATIC,
                exact_index=row,
                arch=report["arch"],
                solution=f"solution:{slot}",
                planned=known["planned"],
                launch=geometry,
                baseline_us=baseline,
                gflops=gflops,
                logic_efficiency=known.get("efficiency"),
                bench_arguments=bench_arguments(problem_type, problem),
                rows=[row],
                **problem,
            )
            graph.edge(
                "selects",
                node,
                f"solution:{slot}",
                tier=RUNTIME,
                provenance=STATIC,
                baseline_us=baseline,
            )

    # Guards and derived quantities ------------------------------------------------

    def _derived(self, key, tier=RUNTIME, quantity=None):
        """A launch quantity, or generator state that an edit of this tier changes."""
        identifier = f"derived:{key}"
        if identifier not in self.graph.nodes:
            unit = None
            if key in DERIVED:
                label, formula, description = DERIVED[key]
                source = "launch geometry"
            elif quantity is not None:
                label, formula, unit = quantity["label"], None, quantity["unit"]
                description, source = quantity["description"], "generator"
            else:
                label, formula = key.partition(":")[2], None
                description = "TensileLite state that changed when the generator replayed an edit."
                source = "generator"
            self.graph.node(
                identifier,
                "derived",
                label,
                tier=tier,
                provenance=STATIC,
                formula=formula,
                description=description,
                source=source,
                unit=unit,
            )
        return identifier

    def _guard(self, guard):
        identifier = f"constraint:{guard}"
        if identifier not in self.graph.nodes:
            stage, title, rule, tier = GUARDS[guard]
            self.graph.node(
                identifier,
                "constraint",
                title,
                tier=tier,
                provenance=STAGE_PROVENANCE[stage],
                stage=stage,
                description=rule,
            )
        return identifier

    def _block(self, source, guard, reason, row):
        """Add a row without an edit to the guard that refused its parameter, kernel or problem."""
        edge = self.graph.edges.get(("blocked_by", source, self._guard(guard)))
        if edge is None:
            edge = self.graph.edge(
                "blocked_by",
                source,
                f"constraint:{guard}",
                tier=RUNTIME,
                provenance=STAGE_PROVENANCE[GUARDS[guard][0]],
                stage=GUARDS[guard][0],
                reason=reason,
                rows=[],
            )
        edge["rows"].append(row)
        self.evaluations[guard]["fail"] += 1
        self.blocked[guard].append(dict(source=source, reason=reason, row=row, tier=RUNTIME))

    def _unplanned(self):
        report = self.report
        for entry in report["unresolved"]:
            row = entry["exact_index"]
            if row not in self.rows:
                continue
            slot = self.rows[row]["slot"]
            for key, reason in sorted(entry["reasons"].items()):
                if key == "problem":
                    self._block(f"problem:{row}", "problem-dimensions", reason, row)
                elif key == "incumbent":
                    self._block(f"solution:{slot}", "incumbent-supported", reason, row)
                elif key in self.parameters:
                    guard = (
                        "launch-restriction"
                        if reason.startswith("Override blocked by")
                        else "incumbent-value"
                    )
                    self._block(f"parameter:{slot}:{key}", guard, reason, row)
        if self.logic is None:
            return
        # The planner proposes nothing, and says nothing, for a parameter the kernel cannot
        # override unless removing it is still worth a generator replay.
        reported = {entry["exact_index"] for entry in report["unresolved"]}
        for row, known in sorted(self.rows.items()):
            if row in reported:
                continue
            support = self.configs[known["slot"]].get("InternalSupportParams")
            for parameter in self.parameters.values():
                node = self.graph.nodes[f"parameter:{known['slot']}:{parameter.name}"]
                proposed = any(row in entry["rows"] for entry in node["launch_values"])
                if (
                    not proposed
                    and not parameter.directional
                    and isinstance(support, dict)
                    and support.get(parameter.support_flag) is not True
                ):
                    self._block(
                        node["id"],
                        "runtime-support",
                        f"The kernel does not set {parameter.support_flag}",
                        row,
                    )

    def _couple(self):
        """Link each parameter to what it changes and to the guards that apply to it."""
        graph = self.graph
        observed = defaultdict(set)
        for candidate in self.report["candidates"]:
            edit = candidate["edit"]
            for key in edit["derived_changes"]:
                observed[edit["solution_index"], edit["param"]].add(f"state:{key}")
        runtime = [
            node
            for node in graph.nodes.values()
            if node["type"] == "parameter" and node["tier"] == RUNTIME
        ]
        for node in runtime:
            slot = graph.nodes[node["solution"]]["solution_index"]
            name = node["name"]
            couplings = dict(COUPLINGS.get(name, {}))
            if not self.configs[slot].get("MacroTile0"):
                couplings = {}
            for key in sorted(observed.get((slot, name), ())):
                couplings[key] = "changes"
            for key, relation in couplings.items():
                graph.edge(
                    "couples_to",
                    node["id"],
                    self._derived(key),
                    tier=RUNTIME,
                    provenance=STATIC,
                    relation=relation,
                )
            parameter = self.parameters[name]
            guards = {
                "override-range": f"{parameter.minimum}..{parameter.maximum}",
                "generator-legality": None,
                "runtime-support": parameter.support_flag,
            }
            if name == SPLIT:
                guards["split-workspace"] = SPLIT_WORKSPACE_LIMIT
            for guard, limit in guards.items():
                if f"constraint:{guard}" in graph.nodes:
                    graph.edge(
                        "constrains",
                        node["id"],
                        f"constraint:{guard}",
                        tier=RUNTIME,
                        provenance=STATIC,
                        limit=limit,
                    )

    # Edits ---------------------------------------------------------------------------

    def _planned_trace(self, edit, candidate):
        parameter = self.parameters[edit["param"]]
        target = edit["to"]
        accepted = parameter.accepts(target)
        trace = [
            _evaluation(
                "override-range",
                "pass" if accepted else "fail",
                None if accepted else f"{target} is outside the launch range",
                observed=target,
                limit=f"{parameter.minimum}..{parameter.maximum}",
            )
        ]
        legal = edit["legal"] and not edit["reject_reasons"]
        reasons = "; ".join(edit["reject_reasons"]) or "TensileLite rejected the edited solution"
        trace.append(
            _evaluation(
                "generator-legality", "pass" if legal else "fail", None if legal else reasons
            )
        )
        expressible = edit["runtime_expressible"]
        trace.append(
            _evaluation(
                "runtime-support",
                "pass" if expressible else "fail",
                None if expressible else f"The kernel does not set {parameter.support_flag}",
            )
        )
        if edit["param"] == SPLIT:
            size = self._bytes_per_element(edit)
            if size is not None:
                used = _workspace(edit["problem"], size, target)
                fits = used <= SPLIT_WORKSPACE_LIMIT
                trace.append(
                    _evaluation(
                        "split-workspace",
                        "pass" if fits else "fail",
                        (
                            None
                            if fits
                            else f"A split of {target} stages {used / 2**20:.0f} MiB, above the "
                            "128 MiB runtime cap"
                        ),
                        observed=used,
                        limit=SPLIT_WORKSPACE_LIMIT,
                        unit="bytes",
                        predicted=True,
                    )
                )
        excluded = candidate.get("excluded")
        if excluded in ("illegal", "not a runtime bench edit"):
            return trace
        trace.append(
            _evaluation(
                "queue-policy",
                "fail" if excluded else "pass",
                excluded[:1].upper() + excluded[1:] if excluded else None,
            )
        )
        if not excluded:
            place = self.queue.get(edit["id"])
            trace.append(
                _evaluation(
                    "queue-limit",
                    "fail" if place is None else "pass",
                    (
                        f"Beyond the first {self.report['limit']} queued edits"
                        if place is None
                        else f"Position {place + 1} in the queue"
                    ),
                    limit=self.report["limit"],
                )
            )
        return trace

    def _bytes_per_element(self, edit):
        check = edit["derived_changes"].get("WorkspaceCheck")
        if check and isinstance(check[1], list) and check[1] and type(check[1][0]) is int:
            return check[1][0]
        size = self.configs[edit["solution_index"]].get("_WorkspaceSizePerElemC")
        return size if type(size) is int else None

    def _derived_changes(self, edit):
        """Generator state first, then the launch quantities a split scales."""
        changes = [
            dict(quantity=self._derived(f"state:{key}"), before=pair[0], after=pair[1])
            for key, pair in sorted(edit["derived_changes"].items())
        ]
        geometry = self.geometry[edit["exact_index"]]
        if edit["param"] != SPLIT or geometry is None:
            return changes
        before, after = edit["from"], edit["to"]
        grid, loops = geometry["tile_grid"], geometry["depth_loops"]
        units = self.units["value"]
        values = {
            "workgroups": (grid * before, grid * after),
            "grid_occupancy": (grid * before / units, grid * after / units) if units else None,
            "summation_loops": (loops / before, loops / after),
        }
        size = self._bytes_per_element(edit)
        if size is not None:
            values["split_workspace"] = tuple(
                _workspace(edit["problem"], size, split) for split in (before, after)
            )
        for key, pair in values.items():
            if pair is not None:
                changes.append(dict(quantity=self._derived(key), before=pair[0], after=pair[1]))
        return changes

    def _measurement(self, record, exported):
        if record is None:
            return None
        result = {
            name: record.get(name)
            for name in (
                "verifier decision detail baseline_median_us edited_median_us ln_ratio "
                "dispersion_log sd_log noise_floor_pct max_spread_pct repeats relaunches "
                "timing_status bitwise_ok pairs_us device commands"
            ).split()
        }
        incumbent = record.get("incumbent") or {}
        result["installed_solution_index"] = incumbent.get("solution_index")
        result["delta_pct"] = result["speedup"] = None
        if record.get("baseline_median_us") and record.get("edited_median_us"):
            baseline, edited = record["baseline_median_us"], record["edited_median_us"]
            result["delta_pct"] = _delta(baseline, edited)
            result["speedup"] = baseline / edited
        result["measurement_sha256"] = sha256(encode(record))
        result["exported"] = exported
        return result

    def _edit_commands(self, edit, measurable):
        if not measurable:
            return {}
        name = selector(edit)
        stem = f"edit-{edit['exact_index']}-{edit['param']}"
        arguments = ["run", *self.plan_arguments]
        parameter = self.parameters[edit["param"]]
        if edit["to"] != _default_target(parameter, edit["from"]):
            arguments += ["--target", f"{edit['param']}={edit['to']}"]
        arguments += ["--edit", name]
        change = (
            f"{parameter.label} {edit['from']} to {edit['to']} on exact row {edit['exact_index']}"
        )
        preview = _command(
            f"preview:{name}",
            f"Plan, predict and preview {change} without a GPU",
            [*arguments, "--dry-run", "--output", f"{stem}.preview.json", "--html", f"{stem}.html"],
            gpu=False,
            needs=["rocisa", "ROCm compiler", "origami-score"],
            edits=[edit["id"]],
        )
        measure = _command(
            f"measure:{name}",
            f"Measure {change} against the unchanged kernel{self.measure_note}",
            [
                *arguments,
                *self.measure_arguments,
                "--output",
                f"{stem}.json",
                "--html",
                f"{stem}.html",
            ],
            gpu=True,
            needs=["rocisa", "ROCm compiler", "origami-score", "hipblaslt-bench", "idle GPU"],
            edits=[edit["id"]],
        )
        self.commands += [preview, measure]
        return {"preview": preview["id"], "measure": measure["id"]}

    def _edits(self):
        graph, report = self.graph, self.report
        kinds = {
            name: backend.get("kind") for name, backend in (report.get("backends") or {}).items()
        }
        for candidate in report["candidates"]:
            edit = candidate["edit"]
            row, slot, name = edit["exact_index"], edit["solution_index"], edit["param"]
            parameter = self.parameters[name]
            record = self.records.get(edit["id"])
            exported = record is not None and sha256(encode(record)) in self.exported
            trace = self._planned_trace(edit, candidate)
            if record is not None:
                trace += _measured_trace(record, report, exported)
            queued = edit["id"] in self.queue
            status = _status(edit, candidate, record, trace, queued)
            measurement = self._measurement(record, exported)
            measured = measurement["delta_pct"] if measurement else None
            expected = candidate.get("expected_delta_pct")
            forecast = _direction(expected, self.floor)
            observed = None
            if status in ("win", "loss", "unresolved") and measured is not None:
                observed = {"win": "faster", "loss": "slower", "unresolved": "flat"}[status]
            agreement = None
            if forecast and observed:
                agreement = "agree" if forecast == observed else "disagree"
            proof = evidence(
                status,
                trace,
                analytical_evidence(
                    expected, candidate.get("expected_backend"), kinds, candidate["predictions"]
                ),
                measured_evidence(measurement),
            )
            provenance = provenance_of(proof)
            node = graph.node(
                f"edit:{edit['id'][: self.width]}",
                "edit",
                f"{parameter.label} {edit['from']} -> {edit['to']}",
                tier=RUNTIME,
                provenance=provenance,
                evidence=proof["class"],
                edit=edit["id"],
                status=status,
                param=name,
                direction=edit["direction"],
                measured_delta_pct=measured,
                predicted_delta_pct=expected,
                rows=[row],
                **{"from": edit["from"], "to": edit["to"]},
            )
            graph.edge(
                "proposes",
                f"parameter:{slot}:{name}",
                node,
                tier=RUNTIME,
                provenance=STATIC,
                direction=edit["direction"],
                **{"from": edit["from"], "to": edit["to"]},
            )
            changes = self._derived_changes(edit)
            for change in changes:
                graph.edge(
                    "perturbs",
                    node,
                    change["quantity"],
                    tier=RUNTIME,
                    provenance=STATIC,
                    before=change["before"],
                    after=change["after"],
                )
            blockers = self.guard_edges(node, trace, RUNTIME, row)
            self.outcome_edge(
                node,
                status,
                RUNTIME,
                provenance,
                predicted_delta_pct=expected,
                predicted_backend=candidate.get("expected_backend"),
                measured_delta_pct=measured,
                speedup=measurement["speedup"] if measurement else None,
                agreement=agreement,
            )
            measurable = (
                edit["legal"]
                and not edit["reject_reasons"]
                and edit["runtime_expressible"]
                and parameter.accepts(edit["to"])
            )
            commands = self._edit_commands(edit, measurable)
            override = {
                "bench_option": parameter.bench_option,
                "cache_column": parameter.cache_column,
                "value": edit["to"],
            }
            retarget = edit["to"] != _default_target(parameter, edit["from"])
            self.edits.append(
                {
                    "id": edit["id"],
                    "node": node,
                    "tier": RUNTIME,
                    "provenance": provenance,
                    "selector": selector(edit),
                    "problem": f"problem:{row}",
                    "solution": f"solution:{slot}",
                    "parameter": f"parameter:{slot}:{name}",
                    "exact_index": row,
                    "rows": [row],
                    "solution_index": slot,
                    "param": name,
                    "label": parameter.label,
                    "from": edit["from"],
                    "to": edit["to"],
                    "direction": edit["direction"],
                    "status": status,
                    "measurable": measurable,
                    "derived_changes": changes,
                    "legality": {
                        "legal": edit["legal"],
                        "runtime_expressible": edit["runtime_expressible"],
                        "reject_reasons": edit["reject_reasons"],
                        "excluded": candidate.get("excluded"),
                        "queue_position": self.queue.get(edit["id"]),
                        "trace": trace,
                        "blockers": blockers,
                    },
                    "prediction": {
                        "expected_delta_pct": expected,
                        "expected_backend": candidate.get("expected_backend"),
                        "forecast": forecast,
                        "backends": candidate["predictions"],
                    },
                    "measurement": measurement,
                    "agreement": agreement,
                    "evidence": proof,
                    "override": override,
                    "commands": commands,
                    "recipe": (
                        {
                            "kind": "runtime_override",
                            "tier": RUNTIME,
                            "arguments": [
                                *(["--target", f"{name}={edit['to']}"] if retarget else []),
                                "--edit",
                                selector(edit),
                            ],
                            "override": override,
                            "commands": commands,
                            "export": "a measured win becomes a tuning-cache overlay row",
                        }
                        if measurable
                        else None
                    ),
                }
            )

    def guard_edges(self, node, trace, tier, row, passed=True):
        """Add one edge per guard an edit met, either satisfied or blocked with the reason.

        Without ``passed`` only the blocking guards get an edge; the trace keeps the rest.
        """
        blockers = []
        for entry in trace:
            guard = entry["constraint"].partition(":")[2]
            self._guard(guard)
            self.evaluations[guard][entry["status"]] += 1
            failed = entry["status"] == "fail"
            if entry["status"] == "not_evaluated" or not (failed or passed):
                continue
            self.graph.edge(
                "blocked_by" if failed else "satisfies",
                node,
                entry["constraint"],
                tier=tier,
                provenance=STAGE_PROVENANCE[entry["stage"]],
                stage=entry["stage"] if failed else None,
                reason=entry["reason"],
                predicted=entry.get("predicted"),
            )
            if failed:
                blockers.append(entry["constraint"])
                self.blocked[guard].append(
                    dict(source=node, reason=entry["reason"], row=row, edit=node, tier=tier)
                )
        return blockers

    def outcome_edge(self, node, status, tier, provenance, **fields):
        outcome = f"outcome:{status}"
        if outcome not in self.graph.nodes:
            self.graph.node(
                outcome,
                "outcome",
                OUTCOMES[status],
                tier=OUTCOME_TIER[status],
                provenance=OUTCOME_PROVENANCE[status],
                status=status,
            )
        self.graph.edge(
            "outcome", node, outcome, tier=tier, provenance=provenance, status=status, **fields
        )

    # Commands ------------------------------------------------------------------------

    def _arguments(self):
        """Rebuild the planning and measurement options this report was made with."""
        report = self.report
        self.plan_arguments = ["--logic", report["source"]["logic_file"]]
        if report["compute_units"] is not None:
            self.plan_arguments += ["--compute-units", report["compute_units"]]
        self.measure_arguments = ["--bench", "hipblaslt-bench", "--receipts", "receipts"]
        self.measure_note = ""
        bench = [record for record in report["measurements"] if record["verifier"] == "bench"]
        if bench:
            first = bench[0]
            for option, value, default in (
                ("--repeats", first.get("repeats"), 5),
                ("--noise-floor-pct", first.get("noise_floor_pct"), 1.0),
                ("--max-spread-pct", first.get("max_spread_pct"), 5.0),
            ):
                if value is not None and value != default:
                    self.measure_arguments += [option, f"{value:g}"]
            # The workspace its launches stated, when it is one size and not the default.
            # When they state no one size, the titles of the commands that measure say so.
            stated, doubt = _recorded_workspace(bench)
            default = methodology.default_parameter("workspace", "workspace_bytes")
            if stated is not None and stated != default:
                self.measure_arguments += ["--workspace", str(stated)]
            self.measure_note = f" ({doubt})" if doubt else ""

    def _run_commands(self):
        report = self.report
        targets = defaultdict(set)
        for candidate in report["candidates"]:
            edit = candidate["edit"]
            if edit["to"] != _default_target(self.parameters[edit["param"]], edit["from"]):
                targets[edit["param"]].add(edit["to"])
        plan = list(self.plan_arguments)
        for name, values in sorted(targets.items()):
            if len(values) == 1:
                plan += ["--target", f"{name}={min(values)}"]
        queue = list(plan)
        for name in report.get("selection") or []:
            queue += ["--edit", name]
        if report["include_additions"] and not report.get("selection"):
            queue.append("--include-additions")
        if report["limit"] is not None:
            queue += ["--limit", report["limit"]]
        planning = ["rocisa", "ROCm compiler"]
        commands = [
            _command(
                "plan",
                "Replan every exact row and list its legal and rejected edits",
                ["candidates", *plan, "--output", "candidates.json"],
                gpu=False,
                needs=planning,
            ),
            _command(
                "structure",
                "Replay the values next to every structural parameter and forecast them",
                [
                    "structure",
                    "--logic",
                    report["source"]["logic_file"],
                    "--output",
                    "structure.json",
                ],
                gpu=False,
                needs=[*planning, "origami-score"],
            ),
            _command(
                "preview",
                "Plan, predict and preview this queue without a GPU",
                ["run", *queue, "--dry-run", "--output", "preview.json", "--html", "preview.html"],
                gpu=False,
                needs=[*planning, "origami-score"],
            ),
            _command(
                "measure",
                f"Measure this queue against the unchanged kernels{self.measure_note}",
                [
                    "run",
                    *queue,
                    *self.measure_arguments,
                    "--output",
                    "measured.json",
                    "--html",
                    "measured.html",
                ],
                gpu=True,
                needs=[*planning, "origami-score", "hipblaslt-bench", "idle GPU"],
            ),
        ]
        if self.report_path is not None:
            tiers, needs = [], []
            if self.logic is not None:
                tiers = ["--logic", report["source"]["logic_file"]]
                if self.structure is None:
                    tiers.append("--no-structure")
                else:
                    needs = [*planning, "origami-score"]
            commands.append(
                _command(
                    "graph",
                    "Rebuild this graph as JSON from the saved report",
                    ["graph", "--report", self.report_path, *tiers, "--output", "graph.json"],
                    gpu=False,
                    needs=needs,
                )
            )
            if report.get("verifier") == "bench" and report["measurements"]:
                commands.append(
                    _command(
                        "export",
                        "Replay the measurements and write the measured wins to a new overlay",
                        ["export", "--report", self.report_path, "--overlay", "wins.csv"],
                        gpu=False,
                        needs=[],
                    )
                )
        self.commands = commands + self.commands

    # Indexes ------------------------------------------------------------------------

    def _domains(self):
        domains = []
        for parameter in self.parameters.values():
            nodes = [
                node
                for node in self.graph.nodes.values()
                if node["type"] == "parameter" and node["name"] == parameter.name
            ]
            incumbents, targets = Counter(), Counter()
            for edit in self.edits:
                if edit["tier"] == RUNTIME and edit["param"] == parameter.name:
                    incumbents[edit["from"]] += 1
                    targets[edit["to"]] += 1
            values = {parameter.neutral, parameter.alternative, *incumbents, *targets}
            values.update(value for value in (1, 2, 4, 8, 16, 32) if parameter.accepts(value))
            edges = [
                edge
                for edge in self.graph.edges.values()
                if edge["source"].startswith("parameter:")
                and edge["source"].endswith(f":{parameter.name}")
            ]
            domains.append(
                {
                    "name": parameter.name,
                    "label": parameter.label,
                    "description": parameter.description,
                    "tier": RUNTIME,
                    "minimum": parameter.minimum,
                    "maximum": parameter.maximum,
                    "neutral": parameter.neutral,
                    "alternative": parameter.alternative,
                    "automatic": parameter.automatic,
                    "automatic_resolver": parameter.automatic_resolver,
                    "directional": parameter.directional,
                    "support_flag": parameter.support_flag,
                    "blocked_by": {key: list(flags) for key, flags in parameter.blocked_by.items()},
                    "bench_option": parameter.bench_option,
                    "cache_column": parameter.cache_column,
                    "values": sorted(value for value in values if parameter.accepts(value)),
                    "incumbent_values": [
                        dict(value=value, edits=count)
                        for value, count in sorted(incumbents.items())
                    ],
                    "target_values": [
                        dict(value=value, edits=count) for value, count in sorted(targets.items())
                    ],
                    "couples_to": sorted(
                        {edge["target"] for edge in edges if edge["type"] == "couples_to"}
                    ),
                    "constraints": sorted(
                        {edge["target"] for edge in edges if edge["type"] == "constrains"}
                    ),
                    "instances": len(nodes),
                }
            )
        if self.layer is not None:
            domains += self.layer.parameter_domains()
        return domains

    def _constraints(self):
        constraints = []
        for guard, (stage, title, rule, tier) in GUARDS.items():
            counts = self.evaluations.get(guard, Counter())
            reasons = Counter(item["reason"] for item in self.blocked.get(guard, ()))
            constraints.append(
                {
                    "id": f"constraint:{guard}",
                    "kind": "guard",
                    "tier": tier,
                    "provenance": STAGE_PROVENANCE[stage],
                    "stage": stage,
                    "label": title,
                    "description": rule,
                    "passed": counts["pass"],
                    "failed": counts["fail"],
                    "not_evaluated": counts["not_evaluated"],
                    "reasons": [
                        dict(reason=reason, count=count)
                        for reason, count in sorted(
                            reasons.items(), key=lambda item: (-item[1], str(item[0]))
                        )
                    ],
                }
            )
        for node in self.graph.nodes.values():
            if node["type"] == "derived":
                constraints.append(
                    {
                        "id": node["id"],
                        "kind": "derived",
                        "tier": node["tier"],
                        "provenance": node["provenance"],
                        "label": node["label"],
                        "unit": node["unit"],
                        "formula": node["formula"],
                        "description": node["description"],
                        "source": node["source"],
                    }
                )
        return constraints

    def _regimes(self):
        """Count outcomes by parameter, direction and how full the incumbent launch is."""
        groups = defaultdict(list)
        for edit in self.edits:
            if edit["tier"] != RUNTIME:
                continue
            geometry = self.geometry[edit["exact_index"]]
            if geometry is None or geometry["grid_occupancy"] is None:
                continue
            key = (edit["param"], edit["direction"], _bucket(geometry["grid_occupancy"]))
            groups[key].append(edit)
        order = [label for _, label in OCCUPANCY_BUCKETS] + [">= 32"]
        regimes = []
        for (name, direction, bucket), edits in sorted(
            groups.items(), key=lambda item: (item[0][0], item[0][1], order.index(item[0][2]))
        ):
            statuses = Counter(edit["status"] for edit in edits)
            deltas = [
                edit["measurement"]["delta_pct"]
                for edit in edits
                if edit["status"] in ("win", "loss", "unresolved")
                and edit["measurement"]["delta_pct"] is not None
            ]
            wins, losses = (
                [edit["measurement"]["delta_pct"] for edit in edits if edit["status"] == status]
                for status in ("win", "loss")
            )
            regimes.append(
                {
                    "parameter": name,
                    "direction": direction,
                    "quantity": "derived:grid_occupancy",
                    "bucket": bucket,
                    "edits": len(edits),
                    "statuses": dict(sorted(statuses.items())),
                    "timed": len(deltas),
                    "median_delta_pct": median(deltas) if deltas else None,
                    "best_win_pct": min(wins) if wins else None,
                    "worst_loss_pct": max(losses) if losses else None,
                }
            )
        return regimes

    def _prediction_summary(self):
        report = self.report
        backends = defaultdict(Counter)
        details = defaultdict(Counter)
        for candidate in report["candidates"]:
            for row in candidate["predictions"]:
                backends[row["backend"]][row["status"]] += 1
                if row["status"] != "ok" and row.get("detail"):
                    details[row["backend"]][row["detail"]] += 1
        compared = [edit for edit in self.edits if edit.get("agreement")]
        forecasts = Counter(
            edit["tier"]
            for edit in self.edits
            if edit["prediction"]["expected_delta_pct"] is not None
        )
        errors = [
            abs(edit["prediction"]["expected_delta_pct"] - edit["measurement"]["delta_pct"])
            for edit in compared
        ]
        hardware = (report.get("prediction_provenance") or {}).get("hardware") or {}
        device = (report.get("environment") or {}).get("compute_units")
        modeled = hardware.get("N_CU")
        return {
            "backends": {
                name: {
                    "kind": (report.get("backends") or {}).get(name, {}).get("kind"),
                    "statuses": dict(sorted(counts.items())),
                    "unavailable": [
                        dict(detail=detail, count=count)
                        for detail, count in sorted(
                            details[name].items(), key=lambda item: (-item[1], item[0])
                        )
                    ],
                }
                for name, counts in sorted(backends.items())
            },
            "forecasts": forecasts[RUNTIME],
            "structural_forecasts": forecasts[COMPILE_TIME],
            "compared": len(compared),
            "agree": sum(1 for edit in compared if edit["agreement"] == "agree"),
            "median_abs_error_pct": median(errors) if errors else None,
            "modeled_compute_units": modeled,
            "device_compute_units": device,
            "hardware_mismatch": bool(modeled and device and modeled != device),
        }

    def _summary(self, nodes, edges, regimes):
        edits = self.edits
        constraints = {guard: GUARDS[guard][1] for guard in GUARDS}

        def timed(edit):
            return edit["measurement"]["delta_pct"]

        by_status = defaultdict(list)
        by_parameter, by_problem, by_solution = (
            defaultdict(list),
            defaultdict(list),
            defaultdict(list),
        )
        runtime = [edit for edit in edits if edit["tier"] == RUNTIME]
        for edit in edits:
            by_status[edit["status"]].append(edit["node"])
            by_parameter[edit["param"]].append(edit["node"])
            for row in edit["rows"]:
                by_problem[f"problem:{row}"].append(edit["node"])
            by_solution[edit["solution"]].append(edit["node"])
        wins = sorted((edit for edit in edits if edit["status"] == "win"), key=timed)
        losses = sorted(
            (edit for edit in edits if edit["status"] == "loss"), key=timed, reverse=True
        )

        def brief(edit):
            return {
                "edit": edit["node"],
                "selector": edit["selector"],
                "problem": edit["problem"],
                "delta_pct": edit["measurement"]["delta_pct"],
                "speedup": edit["measurement"]["speedup"],
                "predicted_delta_pct": edit["prediction"]["expected_delta_pct"],
                "exported": edit["measurement"]["exported"],
            }

        blockers = []
        for guard, items in self.blocked.items():
            reasons = Counter(item["reason"] for item in items)
            blockers.append(
                {
                    "constraint": f"constraint:{guard}",
                    "label": constraints[guard],
                    "stage": GUARDS[guard][0],
                    "blocked": len(items),
                    "tiers": dict(sorted(Counter(item["tier"] for item in items).items())),
                    "edits": [item["edit"] for item in items if "edit" in item],
                    "sources": sorted({item["source"] for item in items if "edit" not in item}),
                    "reasons": [
                        dict(reason=reason, count=count)
                        for reason, count in sorted(
                            reasons.items(), key=lambda item: (-item[1], str(item[0]))
                        )
                    ],
                }
            )
        blockers.sort(key=lambda item: (-item["blocked"], item["constraint"]))

        # Queue policy and limits are the operator's choices, not properties of the problem.
        # An edit a decision guard stops was measured and made no difference, so it is listed last.
        stopped, inconclusive = [], []
        for item in blockers:
            if item["stage"] == "queue":
                continue
            (inconclusive if item["stage"] in ("decide", "export") else stopped).append(
                {
                    "kind": "constraint",
                    "constraint": item["constraint"],
                    "count": item["blocked"],
                    "summary": f"{item['label']} stops {item['blocked']} "
                    + ("edit or row" if item["blocked"] == 1 else "edits or rows")
                    + (
                        f" ({item['tiers'][COMPILE_TIME]} compile-time)"
                        if COMPILE_TIME in item["tiers"]
                        else ""
                    )
                    + (f", for example: {item['reasons'][0]['reason']}" if item["reasons"] else ""),
                }
            )
        bottlenecks = stopped
        opportunities = []
        for regime in regimes:
            statuses = regime["statuses"]
            label = self.parameters[regime["parameter"]].label
            where = f"{label} {regime['direction']} at {regime['bucket']} workgroups per CU"
            if regime["timed"] and statuses.get("loss", 0) and not statuses.get("win", 0):
                bottlenecks.append(
                    {
                        "kind": "regime",
                        "regime": regime,
                        "count": statuses["loss"],
                        "summary": f"{where}: {statuses['loss']} of {regime['timed']} timed edits "
                        f"lose, median {regime['median_delta_pct']:+.1f}%",
                    }
                )
            if statuses.get("win", 0):
                opportunities.append(
                    {
                        "kind": "regime",
                        "regime": regime,
                        "count": statuses["win"],
                        "summary": f"{where}: {statuses['win']} of {regime['timed']} timed edits "
                        f"win, best {regime['best_win_pct']:+.1f}%",
                    }
                )
        bottlenecks += inconclusive
        prediction = self._prediction_summary()
        for name, backend in prediction["backends"].items():
            missing = sum(count for status, count in backend["statuses"].items() if status != "ok")
            if missing and backend["unavailable"]:
                bottlenecks.append(
                    {
                        "kind": "forecast",
                        "backend": name,
                        "count": missing,
                        "summary": f"{name} has no forecast for {missing} of {len(runtime)} "
                        f"runtime edits: {backend['unavailable'][0]['detail']}",
                    }
                )
        if prediction["hardware_mismatch"]:
            bottlenecks.append(
                {
                    "kind": "forecast",
                    "count": prediction["forecasts"],
                    "summary": f"The scorer modeled {prediction['modeled_compute_units']} compute "
                    f"units; the measured device has {prediction['device_compute_units']}",
                }
            )
        structural = self.layer.source()["prediction"] if self.layer is not None else {}
        if structural.get("hardware_mismatch"):
            bottlenecks.append(
                {
                    "kind": "forecast",
                    "count": prediction["structural_forecasts"],
                    "summary": "The structural forecasts model "
                    f"{structural['modeled_compute_units']} compute units; the measured device "
                    f"has {structural['device_compute_units']}",
                }
            )

        untested = [
            edit
            for edit in edits
            if edit["status"] in ("queued", "not_queued") and edit["measurable"]
        ]
        untested.sort(
            key=lambda edit: (
                edit["prediction"]["expected_delta_pct"] is None,
                edit["prediction"]["expected_delta_pct"] or 0,
                edit["exact_index"],
                edit["param"],
            )
        )
        structural = [
            edit
            for edit in edits
            if edit["tier"] == COMPILE_TIME and edit["prediction"]["expected_delta_pct"] is not None
        ]
        structural.sort(key=lambda edit: (edit["prediction"]["expected_delta_pct"], edit["id"]))

        def tally(items, field):
            return dict(sorted(Counter(item[field] for item in items).items()))

        return {
            "counts": {
                "nodes": dict(Counter(node["type"] for node in nodes)),
                "edges": dict(Counter(edge["type"] for edge in edges)),
                "edits": dict(sorted(Counter(edit["status"] for edit in edits).items())),
                "tiers": {
                    "nodes": tally(nodes, "tier"),
                    "edges": tally(edges, "tier"),
                    "edits": tally(edits, "tier"),
                },
                "provenance": {
                    "nodes": tally(nodes, "provenance"),
                    "edges": tally(edges, "provenance"),
                    "edits": tally(edits, "provenance"),
                },
                "evidence": {
                    tier: dict(
                        sorted(
                            Counter(
                                edit["evidence"]["class"] for edit in edits if edit["tier"] == tier
                            ).items()
                        )
                    )
                    for tier in TIERS
                },
            },
            "edits_by_status": dict(sorted(by_status.items())),
            "edits_by_parameter": dict(sorted(by_parameter.items())),
            "edits_by_problem": dict(by_problem),
            "edits_by_solution": dict(by_solution),
            "wins": [brief(edit) for edit in wins],
            "regressions": [brief(edit) for edit in losses],
            "blockers": blockers,
            "regimes": regimes,
            "bottlenecks": bottlenecks,
            "opportunities": opportunities,
            "prediction": prediction,
            "next_edits": [
                {
                    "edit": edit["node"],
                    "selector": edit["selector"],
                    "status": edit["status"],
                    "predicted_delta_pct": edit["prediction"]["expected_delta_pct"],
                    "command": edit["commands"].get("measure"),
                }
                for edit in untested[:50]
            ],
            "next_structural_edits": [
                {
                    "edit": edit["node"],
                    "selector": edit["selector"],
                    "predicted_delta_pct": edit["prediction"]["expected_delta_pct"],
                    "predicted_backend": edit["prediction"]["expected_backend"],
                    "rebuild": edit["recipe"]["rebuild"],
                    "arguments": edit["recipe"]["arguments"],
                }
                for edit in structural[:50]
            ],
        }

    def _width(self):
        """Shortest prefix that still tells every edit of both tiers apart."""
        identifiers = [candidate["edit"]["id"] for candidate in self.report["candidates"]]
        if self.structure is not None:
            from .structure import candidates

            identifiers += [candidate["id"] for _, _, candidate in candidates(self.structure)]
        width = 12
        while len({identifier[:width] for identifier in identifiers}) != len(set(identifiers)):
            width += 4
        return width

    def document(self):
        report = self.report
        self.width = self._width()
        self._arguments()
        self._collect()
        self._structure()
        self._edits()
        self._unplanned()
        self._couple()
        self.layer = None
        if self.structure is not None:
            from .graph_structure import StructureLayer

            self.layer = StructureLayer(self)
            self.layer.add()
        self._run_commands()
        nodes, edges = self.graph.ordered()
        regimes = self._regimes()
        source = report["source"]
        environment = report.get("environment")
        logic = None
        if self.logic is not None:
            logic = {
                "sha256": self.logic["sha256"],
                "compute_units": self.logic["compute_units"],
                "perf_metric": self.logic["perf_metric"],
                "exact_rows": len(self.logic["exact"]),
                "solutions": len(self.logic["solutions"]),
                "patchable": self.logic["text"] is not None,
            }
        name = Path(source["logic_file"]).name
        return {
            "schema": SCHEMA,
            "title": self.title or f"{report['arch']} {name}",
            "tiers": [
                dict(name=tier, label=label, cost=cost, description=description)
                for tier, (label, cost, description) in TIERS.items()
            ],
            "provenances": [
                dict(name=key, label=label, badge=badge, description=description)
                for key, (label, badge, description) in PROVENANCES.items()
            ],
            "evidence_classes": [
                dict(name=key, badge=badge, description=description)
                for key, (badge, description) in EVIDENCE.items()
            ],
            "source": {
                "arch": report["arch"],
                "logic_file": source["logic_file"],
                "logic_sha256": source["logic_sha256"],
                "library_type": source.get("library_type"),
                "legality_scope": source.get("legality_scope"),
                "tensilelite_git": source.get("tensilelite_git"),
                "plan_sha256": report.get("plan_sha256"),
                "report_sha256": report.get("report_sha256"),
                "report_path": self.report_path,
                "verifier": report.get("verifier"),
                "compute_units": self.units,
                "plan_compute_units": report["compute_units"],
                "environment": environment,
                "noise_floor_pct": report.get("noise_floor_pct"),
                "include_additions": report["include_additions"],
                "limit": report["limit"],
                "selection": report.get("selection"),
                "queued": len(report["queue"]),
                "logic": logic,
                "structure": None if self.layer is None else self.layer.source(),
            },
            "problem_type": _problem_type(report["problem_type"]),
            "nodes": nodes,
            "edges": edges,
            "parameter_domains": self._domains(),
            "constraints": self._constraints(),
            "edits": self.edits,
            "runnable_commands": self.commands,
            "command_template": {
                "program": PROGRAM,
                "pythonpath": PYTHONPATH,
                "cwd": "repository root",
                "shell_prefix": _shell([]).removesuffix(shlex.join(PROGRAM)),
                "plan": [str(argument) for argument in self.plan_arguments],
                "measure": [str(argument) for argument in self.measure_arguments],
                "preview": ["--dry-run"],
                "edit_option": "--edit",
                "target_option": "--target",
                "structural": None if self.layer is None else self.layer.commands(),
            },
            "summary_index": self._summary(nodes, edges, regimes),
        }


def build_graph(report, *, logic=None, structure=None, report_path=None, title=None):
    """Return the kintsugi.graph/2 document of one validated report.

    ``logic`` is the result of read_logic for the report's own logic file. ``structure`` is a
    validated structure plan of that file, which adds the compile-time tier.
    """
    return _Builder(report, logic, structure, report_path, title).document()


def build_graphs(reports, *, logic_files=(), structures=(), report_paths=None, title=None):
    """Build one graph per report, giving each the logic file and structure plan with its digest."""
    require(reports, "expected at least one Kintsugi report")
    logics = {}
    for path in logic_files:
        logic = read_logic(path)
        logics[logic["sha256"]] = logic
    plans = {plan["source"]["logic_sha256"]: plan for plan in structures}
    wanted = {report["source"]["logic_sha256"] for report in reports}
    for digest in logics.keys() - wanted:
        raise ValueError("a --logic file matches none of the reports")
    for digest in plans.keys() - wanted:
        raise ValueError("a structure plan matches none of the reports")
    paths = list(report_paths) if report_paths is not None else [None] * len(reports)
    return [
        build_graph(
            report,
            logic=logics.get(report["source"]["logic_sha256"]),
            structure=plans.get(report["source"]["logic_sha256"]),
            report_path=path,
            title=title,
        )
        for report, path in zip(reports, paths, strict=True)
    ]


def summary_lines(graph):
    """A short structural reading of one graph for the terminal."""
    index = graph["summary_index"]
    counts = index["counts"]
    statuses = ", ".join(
        f"{count} {status.replace('_', ' ')}" for status, count in counts["edits"].items()
    )
    lines = [
        f"{graph['title']}: {sum(counts['nodes'].values())} nodes, "
        f"{sum(counts['edges'].values())} edges; {len(graph['edits'])} edits ({statuses or 'none'})"
    ]
    for tier, (label, cost, _) in TIERS.items():
        classes = counts["evidence"][tier]
        if classes:
            text = ", ".join(
                f"{classes[name]} {EVIDENCE[name][0].lower()}"
                for name in EVIDENCE
                if name in classes
            )
            lines.append(f"  {label.lower()} ({cost}): {sum(classes.values())} edits: {text}")
    lines += [f"  bottleneck: {item['summary']}" for item in index["bottlenecks"][:8]]
    lines += [f"  opportunity: {item['summary']}" for item in index["opportunities"][:4]]
    for item in index["next_edits"][:3]:
        forecast = item["predicted_delta_pct"]
        text = "no forecast" if forecast is None else f"forecast {forecast:+.1f}%"
        lines.append(f"  untested: --edit {item['selector']} ({text})")
    for item in index["next_structural_edits"][:3]:
        lines.append(
            f"  structural: patch {' '.join(item['arguments'])} "
            f"(forecast {item['predicted_delta_pct']:+.1f}%, rebuild {item['rebuild']})"
        )
    return lines
