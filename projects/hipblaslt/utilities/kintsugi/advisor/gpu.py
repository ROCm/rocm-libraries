# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Mode ``gpu`` measures, on a GPU the person has, the kernels the analytical ranking proposes.

For each requested size:

1. The analytical backend ranks the candidate kernels on the CPU, as in ``analytical`` mode.
2. ``hipblaslt-bench --algo_method all`` times every kernel the installed library holds for
   the size, with adaptive GPU timing, and writes one JSON record each. A record counts only
   if it describes this size and type on this device, passed the bench's own checks, and
   names its kernel without conflict.
3. The fastest kernel that is also a candidate kernel becomes the size's exact row, so the
   written Equality file names a measured winner. A faster kernel that is not one is reported.
4. If the size is an exact row of a shipped Equality file and the problem type has no
   epilogue, the optimization graph of that file ranks the runtime edits of the row, and
   ``kintsugi run`` measures the first ones against the unchanged kernel. A measured win
   becomes an overlay row.

The bench executable is the operator's (``--bench`` or ``KINTSUGI_BENCH``), never a caller's.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .. import scheduler
from . import corpus, engine, library
from .models import ideal_us
from .spec import TYPE_CHARS
from .zeroshot import methodology

TYPE_FIELDS = (
    "DataType",
    "DataTypeA",
    "DataTypeB",
    "DestDataType",
    "ComputeDataType",
)
# Environment that changes what the bench times. A tuning file turns "--algo_method all" into
# the heuristic, and the others override solutions or logging.
BENCH_ENVIRONMENT_DROPPED = (
    "HIPBLASLT_TUNING_FILE",
    "HIPBLASLT_TUNING_OVERRIDE_FILE",
    "HIPBLASLT_LOG_LEVEL",
    "HIPBLASLT_LOG_MASK",
    "HIPBLASLT_LOG_FILE",
    "TENSILE_SOLUTION_SELECTION_METHOD",
)
SWEEP_TIMEOUT, PREVIEW_TIMEOUT, MEASURE_TIMEOUT = 600.0, 900.0, 1800.0

_ACTIVE = set()
_ACTIVE_LOCK = threading.Lock()


class TimedOut(RuntimeError):
    """A child process ran past the request's deadline and was stopped."""


def bench_executable(bench=None):
    """The absolute path of the hipblaslt-bench to run, the operator's or the one on ``PATH``."""
    candidate = bench or os.environ.get("KINTSUGI_BENCH") or "hipblaslt-bench"
    found = shutil.which(candidate)
    return str(Path(found).resolve()) if found else None


def visible_gpus():
    """What this process can tell about GPUs without starting a GPU runtime."""
    masked = [
        name
        for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
        if name in os.environ and os.environ.get(name, "").strip() in ("-1", "")
    ]
    nodes = [path for path in ("/dev/kfd", "/dev/dxg") if os.path.exists(path)]
    return {
        "device_nodes": nodes,
        "masked_by": masked,
        "likely_available": bool(nodes) and not masked,
    }


def _remaining(deadline, default):
    if deadline is None:
        return default
    return min(default, deadline - time.monotonic())


def run(command, *, cwd, env, timeout):
    """Run a child in its own process group, with no stdin; stop the whole group on timeout."""
    if timeout is not None and timeout <= 0:
        raise TimedOut("the time budget was spent before this step")
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    with _ACTIVE_LOCK:
        _ACTIVE.add(process)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill(process)
        process.communicate()
        raise TimedOut(f"{Path(command[0]).name} ran past the time budget and was stopped")
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.discard(process)
    return process.returncode, stdout, stderr


def _kill(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def stop_all():
    """Stop every running child of this module, with its descendants (server shutdown)."""
    with _ACTIVE_LOCK:
        processes = list(_ACTIVE)
    for process in processes:
        _kill(process)


def _bench_problem_type(problem_type):
    """The problem type with type characters, as the bench command builder reads it."""
    converted = dict(problem_type)
    for name in TYPE_FIELDS:
        value = converted.get(name)
        if type(value) is int:
            converted[name] = TYPE_CHARS.get(value, value)
    if problem_type.get("F32XdlMathOp") not in (None, 0, "S", "Float"):
        converted["ComputeDataType"] = "X"  # TF32 math (--compute_type xf32_r)
    return converted


SCALE_MODES = {"scalar": 1, "vector": 2}


def problem_arguments(problem_type, spec, problem):
    """hipblaslt-bench options that describe the size and the problem type's epilogue.

    The epilogue comes from the problem type the file is written for, so the sweep times the
    same GEMM the file serves. An epilogue the bench cannot be told unambiguously is refused.
    """
    from ..graph import bench_arguments

    arguments = bench_arguments(_bench_problem_type(problem_type), problem)
    if arguments is None:
        raise ValueError("hipblaslt-bench cannot describe this problem type")
    found = corpus.features(problem_type)
    if found["bias"]:
        source = spec.bias_source or _bias_source(problem_type)
        arguments += ["--bias_vector", "--bias_source", source]
    if found["activation"]:
        if spec.activation_type is None:
            raise engine.NeedsInput(
                [
                    "Which activation should the GPU run time (relu, gelu, swish or clamp)? The "
                    "kernels support several, and each takes a different time."
                ]
            )
        arguments += ["--activation_type", spec.activation_type]
    if found["aux"]:
        arguments.append("--use_e")
    if found["gradient"]:
        arguments.append("--gradient")
    if found["scale_ab"]:
        mode = SCALE_MODES.get(str(problem_type.get("UseScaleAB")).lower())
        if mode is None:
            raise ValueError(
                f"hipblaslt-bench cannot time UseScaleAB {problem_type.get('UseScaleAB')!r} here"
            )
        arguments += ["--scaleA", str(mode), "--scaleB", str(mode)]
    if found["scale_alpha_vector"]:
        arguments.append("--scaleAlpha_vector")
    return arguments


def _bias_source(problem_type):
    """The problem type's bias source (TensileLite stores "A", "B" or "D"; D by default)."""
    source = str(problem_type.get("BiasSrc") or "D").lower()
    if source not in ("a", "b", "d"):
        raise ValueError(f"hipblaslt-bench cannot take its bias from {source!r}")
    return source


def bench_environment(device):
    """The parent's environment with tuning overrides removed and one visible GPU."""
    environment = {
        key: value for key, value in os.environ.items() if key not in BENCH_ENVIRONMENT_DROPPED
    }
    # The device ID indexes the inherited HIP mask (scheduler.detect_devices), so this narrows
    # the visible set and never widens it.
    environment["HIP_VISIBLE_DEVICES"] = str(device)
    return environment


def _check_record(record, problem, problem_type, arch, compute_units):
    """Why a bench record does not describe this size on this device, or None if it does."""
    if record.get("schema") != "hipblaslt-bench/1":
        return "unknown record schema"
    if record.get("status") != "ok":
        return f"status {record.get('status')!r}"
    described = record.get("problem") or {}
    expected = {
        "m": problem["m"],
        "n": problem["n"],
        "k": problem["k"],
        "batch_count": problem["batch"],
        "transA": "T" if problem_type.get("TransposeA") else "N",
        "transB": "T" if problem_type.get("TransposeB") else "N",
    }
    for name, value in expected.items():
        if described.get(name) != value:
            return f"problem {name} {described.get(name)!r} instead of {value!r}"
    device = record.get("device") or {}
    found_arch = str(device.get("gcnArchName", "")).split(":")[0]
    if found_arch != arch:
        return f"device {found_arch or 'unknown'} instead of {arch}"
    if compute_units is not None and device.get("CUs") not in (None, compute_units):
        return f"device has {device.get('CUs')} CUs, the logic targets {compute_units}"
    timing = record.get("timing")
    if not isinstance(timing, dict):
        return "no timing"
    value = timing.get("us")
    if type(value) not in (int, float) or not 0 < value < float("inf"):
        return "no positive timing"
    timed = timing.get("use_gpu_timer")
    if type(timed) is not int or timed != 1:  # hipblaslt-bench writes a flag as 0 or 1
        return "not timed with the GPU timer"
    if timing.get("status") not in ("converged", "stable"):
        return f"timing {timing.get('status') or 'without adaptive status'}"
    validation = record.get("validation") or {}
    if validation.get("failures"):
        return "failed the bench's checks"
    return None


def sweep(
    bench,
    problem_type,
    spec,
    problem,
    *,
    arch,
    compute_units=None,
    device="0",
    timeout=SWEEP_TIMEOUT,
    workspace=None,
):
    """Time every installed kernel for one size.

    ``workspace`` None is the evaluation methodology's default. Returns the command, the
    record count, the usable records fastest first (``ok``) and the rejected ones counted by
    reason. Raises RuntimeError when the bench exits nonzero.
    """
    if workspace is None:
        workspace = methodology.default_parameter("workspace", "workspace_bytes")
    with tempfile.TemporaryDirectory(prefix="kintsugi-sweep-") as scratch:
        output = Path(scratch) / "sweep.jsonl"
        command = [
            bench,
            *problem_arguments(problem_type, spec, problem),
            "--workspace",
            str(workspace),
            "--api_method",
            "cpp",
            "--algo_method",
            "all",
            "--use_gpu_timer",
            "--adaptive",
            "--output_json",
            str(output),
        ]
        code, _, stderr = run(command, cwd=scratch, env=bench_environment(device), timeout=timeout)
        records = []
        if output.exists():
            for line in output.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except ValueError:
                        records.append({"status": "unreadable"})
    if code != 0:
        detail = stderr.decode("utf-8", errors="replace").strip().splitlines()[-3:]
        raise RuntimeError(f"hipblaslt-bench exited with status {code}: {' '.join(detail)}")
    usable, rejected = [], {}
    for record in records:
        reason = _check_record(record, problem, problem_type, arch, compute_units)
        if reason is None:
            usable.append(record)
        else:
            rejected[reason] = rejected.get(reason, 0) + 1
    usable.sort(key=lambda record: record["timing"]["us"])
    return {
        "command": command,
        "records": len(records),
        "ok": usable,
        "failed": len(records) - len(usable),
        "rejected": rejected,
    }


def _index(kernels):
    """Candidate kernel positions by SolutionUID, solution name and kernel name."""
    found = {"uid": {}, "name": {}}
    for row, kernel in enumerate(kernels):
        uid = kernel.solution.get("SolutionUID")
        if uid:
            found["uid"].setdefault(uid, row)
        for key in ("SolutionNameMin", "KernelNameMin"):
            value = kernel.solution.get(key)
            if value:
                found["name"].setdefault(value, row)
    return found


def pool_row(record, index):
    """The candidate row of the kernel a record measured, or None.

    A nonzero UID decides alone. An unknown one never falls back to a name match, since
    another build can reuse a name for a different kernel.
    """
    solution = record.get("solution") or {}
    uid = solution.get("uid")
    if uid and uid != "0u0":
        return index["uid"].get(uid)
    for key in ("name", "kernel_name"):
        value = solution.get(key)
        if value and value in index["name"]:
            return index["name"][value]
    return None


def exact_row_of(ctx, problem):
    """The shipped Equality file and row whose size this is, if any."""
    for item in ctx.family:
        if item.entry.library_type != "Equality":
            continue
        data = corpus.read_logic(item.entry.path)
        if data.get("IndexOrder") != [2, 3, 0, 1]:
            continue
        for ordinal, row in enumerate(data.get("ExactLogic") or []):
            try:
                (m, n, batch, k, *_), _ = row
            except (TypeError, ValueError):
                continue
            if (m, n, k, batch) == (problem["m"], problem["n"], problem["k"], problem["batch"]):
                return item.entry.path, ordinal
    return None, None


def _kintsugi(arguments, cwd, timeout):
    """Run one Kintsugi command in a fresh interpreter, isolated from the working directory.

    ``-P`` keeps the working directory off ``sys.path``, so no file there can shadow a module;
    the package is found through its own absolute directory.
    """
    utilities = str(Path(__file__).resolve().parents[2])
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [utilities, *filter(None, environment.get("PYTHONPATH", "").split(os.pathsep))]
    )
    code, stdout, stderr = run(
        [sys.executable, "-P", "-m", "kintsugi", *map(str, arguments), "--json"],
        cwd=cwd,
        env=environment,
        timeout=timeout,
    )
    try:
        payload = json.loads(stdout or b"null")
    except ValueError:
        payload = None
    return code, payload, stderr.decode("utf-8", errors="replace")


RUNNABLE = ("queued", "not_queued", "preview")


def select_edits(graph, row, limit):
    """Runtime edits of one exact row from the whole graph, best forecast first.

    Every legal, measurable runtime edit of the row with a status in ``RUNNABLE`` counts,
    including a fixture-timed ``preview``. The graph's ``next_edits`` summary is not used,
    because it is truncated across all rows and leaves previews out. Sorted by predicted delta
    (edits without one last), then parameter name.
    """
    edits = [
        edit
        for edit in graph.get("edits") or []
        if edit.get("tier") == "runtime"
        and edit.get("exact_index") == row
        and edit.get("measurable")
        and edit.get("status") in RUNNABLE
        and (edit.get("legality") or {}).get("legal", True)
        and not (edit.get("legality") or {}).get("reject_reasons")
    ]
    edits.sort(
        key=lambda edit: (
            (edit.get("prediction") or {}).get("expected_delta_pct") is None,
            (edit.get("prediction") or {}).get("expected_delta_pct") or 0,
            edit.get("param") or "",
        )
    )
    return [
        {
            "edit": edit.get("node"),
            "selector": edit["selector"],
            "status": edit["status"],
            "predicted_delta_pct": (edit.get("prediction") or {}).get("expected_delta_pct"),
        }
        for edit in edits[:limit]
    ]


def graph_edits(logic, row, work, *, limit=3, timeout=PREVIEW_TIMEOUT):
    """Runtime edits of one exact row, best forecast first, from the optimization graph.

    Returns ``(edits, None)``, or ``(None, reason)`` when the preview fails.
    """
    graph_path = work / "graph.json"
    code, payload, stderr = _preview(logic, work, graph_path, timeout)
    if code != 0 or not graph_path.exists():
        detail = (payload or {}).get("error") if isinstance(payload, dict) else None
        lines = stderr.strip().splitlines()
        return None, detail or (lines[-1] if lines else "the preview failed")
    graph = json.loads(graph_path.read_text(encoding="utf-8"))
    graph = graph[0] if isinstance(graph, list) else graph
    return select_edits(graph, row, limit), None


def _preview(logic, work, graph_path, timeout):
    return _kintsugi(
        [
            "run",
            "--logic",
            logic,
            "--dry-run",
            "--no-structure",
            "--output",
            work / "preview.json",
            "--graph-json",
            graph_path,
        ],
        work,
        timeout,
    )


def measure_edits(
    logic, selectors, bench, work, *, devices=None, timeout=MEASURE_TIMEOUT, workspace=None
):
    """Measure the selected runtime edits of a shipped logic file against its incumbents.

    ``kintsugi run`` builds the bench arguments, epilogue included, from the shipped file's
    problem type, which is the problem type of the request's candidate kernels.
    """
    overlay = work / "overlay.csv"
    arguments = [
        "run",
        "--logic",
        logic,
        "--bench",
        bench,
        "--receipts",
        work / "receipts",
        "--output",
        work / "measured.json",
        "--overlay",
        overlay,
        "--no-structure",
    ]
    for selector in selectors:
        arguments += ["--edit", selector]
    if devices:
        arguments += ["--devices", devices]
    if workspace is not None:  # else the default of the run, which is the methodology's
        arguments += ["--workspace", str(workspace)]
    code, payload, stderr = _kintsugi(arguments, work, timeout)
    if not isinstance(payload, dict) or "measurements" not in payload:
        detail = payload.get("error") if isinstance(payload, dict) else stderr.strip()[-400:]
        return {"status": "error", "exit_code": code, "detail": detail}
    return {
        "status": "measured" if code == 0 else "error",
        "exit_code": code,
        "measurements": [
            {
                "edit_id": record["edit_id"],
                "decision": record["decision"],
                "detail": record.get("detail"),
            }
            for record in payload["measurements"]
        ],
        # This attempt created the work directory, so an overlay there is this run's.
        "overlay": str(overlay) if code == 0 and overlay.exists() else None,
        "report": str(work / "measured.json"),
    }


def _devices(devices):
    """The first visible GPU, by the scheduler's discovery (which honors inherited masks).

    Without ``devices`` only an idle GPU qualifies. Raises NeedsInput when none is found.
    """
    if devices is not None and ("," in str(devices) or not str(devices).strip().isdecimal()):
        raise ValueError("devices must be one GPU index, for example '0'")
    found = scheduler.detect_devices(devices)
    if not found:
        raise engine.NeedsInput(
            [
                "No GPU is visible to the Kintsugi server (HIP_VISIBLE_DEVICES, "
                "ROCR_VISIBLE_DEVICES or the device nodes hide them). Run on the CPU only (mode "
                "'analytical'), or start the server where a GPU is visible?"
            ]
        )
    return found[0]


def optimize(
    request,
    out_dir,
    *,
    logic_root=None,
    bench=None,
    devices=None,
    edits=3,
    hardware_override=None,
    progress=print,
    lock_dir=None,
    workspace=None,
):
    """Mode ``gpu`` times the installed kernels per size and writes the measured winners.

    ``workspace`` is the bytes every bench launch gets, of the sweep and of the edits. None is
    the evaluation methodology's default.

    Raises NeedsInput when the request rules out a GPU or names no size, or when no bench
    executable or visible GPU is found.
    """
    if request.no_gpu:
        raise engine.NeedsInput(
            ["The request rules out a GPU. Run on the CPU only (mode 'analytical')?"], request
        )
    if not request.problems:
        raise engine.NeedsInput(["Which problem sizes (M, N, K and batch)?"], request)
    executable = bench_executable(bench)
    if executable is None:
        raise engine.NeedsInput(
            [
                "hipblaslt-bench is not configured: start the server with --bench PATH or set "
                "KINTSUGI_BENCH. GPU mode times the installed library, so it needs a hipBLASLt "
                "build with its clients."
            ],
            request,
        )
    device = _devices(devices)
    deadline = None if request.time_budget_s is None else time.monotonic() + request.time_budget_s
    ctx = engine.context(request, logic_root, hardware_override=hardware_override)
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    analytical_backend = request.backend if request.backend != "gpu" else "auto"
    matrix = engine.model_matrix(ctx, request.problems, analytical_backend, deadline, progress)
    index = _index(ctx.kernels)
    sizes, measured_rows, fastest_record, stopped = [], {}, {}, None
    plain = not any(corpus.features(ctx.header["ProblemType"])[name] for name in corpus.EPILOGUE)
    for column, size in enumerate(request.problems):
        label = f"{size['m']}x{size['n']}x{size['k']}x{size['batch']}"
        entry = {
            "problem": size,
            "ideal_us": round(ideal_us(size, ctx.types, ctx.device), 3),
            "analytical_choice": None,
        }
        sizes.append(entry)
        if stopped:
            entry["skipped"] = stopped
            continue
        progress(f"Timing every installed kernel for {label} on GPU {device.id}")
        try:
            with scheduler.reserve_devices([device], 1, lock_dir):
                result = sweep(
                    executable,
                    ctx.header["ProblemType"],
                    ctx.spec,
                    size,
                    arch=ctx.arch,
                    compute_units=ctx.header.get("CUCount"),
                    device=device.id,
                    timeout=_remaining(deadline, SWEEP_TIMEOUT),
                    workspace=workspace,
                )
        except TimedOut as error:
            stopped = f"time budget: {error}"
            entry["skipped"] = stopped
            continue
        measured = result["ok"]
        fastest = measured[0] if measured else None
        fastest_record[column] = fastest
        in_pool = [(record, pool_row(record, index)) for record in measured]
        in_pool = [(record, row) for record, row in in_pool if row is not None]
        forecast = dict(matrix.column(column))
        entry.update(
            kernels_timed=len(measured),
            failed_records=result["failed"],
            rejected_records=result["rejected"],
            fastest_installed=_brief(fastest),
        )
        if forecast:
            row = min(forecast, key=forecast.get)
            timed = next((record for record, found in in_pool if found == row), None)
            entry["analytical_choice"] = dict(
                ctx.kernels[row].describe(ctx.root),
                predicted_us=round(forecast[row], 3),
                measured_us=timed["timing"]["us"] if timed else None,
            )
        measured_rows[column] = in_pool
        if not in_pool:
            entry["chosen"] = None
            entry["note"] = (
                "No usable timed kernel is one of the candidate kernels of this problem type."
            )
        logic, row_index = exact_row_of(ctx, size)
        if logic is not None and edits and not plain:
            entry["runtime_edits"] = {
                "logic_file": str(logic),
                "exact_row": row_index,
                "skipped": "kintsugi run times the plain GEMM of a row; this problem type has an "
                "epilogue (bias, activation, scaling, ...), so its runtime edits are not measured",
            }
        elif logic is not None and edits:
            entry["runtime_edits"] = _edits(
                logic,
                row_index,
                out_dir,
                label,
                executable,
                device,
                edits,
                deadline,
                progress,
                workspace,
            )
    target = out_dir / library.file_name(
        ctx.family[0].entry.path.name, ctx.arch, ctx.header.get("ScheduleName")
    )
    picks = {}

    def compose(refused, refused_cells):
        rows, chosen, slot_of, columns = [], [], {}, []
        picks.clear()
        for column, size in enumerate(request.problems):
            options = [
                (record, row)
                for record, row in measured_rows.get(column, [])
                if row not in refused and (row, column) not in refused_cells
            ]
            if not options:
                continue
            record, row = options[0]
            if row not in slot_of:
                slot_of[row] = len(chosen)
                chosen.append(row)
            efficiency = min(sizes[column]["ideal_us"] / record["timing"]["us"], 1.0)
            picks[column] = (record, row, efficiency)
            rows.append((size, slot_of[row], 100 * efficiency))
            columns.append(column)
        note = library.GENERATED.format(
            how="measured on a GPU",
            evidence="hipblaslt-bench timings of the installed library; the exact-row value is "
            "the measured percent of each size's roofline",
        )
        return chosen, dict(
            library_type="Equality",
            rows=rows,
            comment=note,
            taken_uids=engine.kernel_uids(ctx),
            columns=columns,
            empty_reason="no usable measured kernel is one of the candidate kernels",
        )

    (chosen, uids), verdict = engine.validated(ctx, compose, target, progress)
    for column, entry in enumerate(sizes):
        if column not in picks:
            entry.setdefault("chosen", None)
            continue
        record, row, efficiency = picks[column]
        forecast = dict(matrix.column(column))
        entry["chosen"] = dict(
            ctx.kernels[row].describe(ctx.root),
            measured_us=record["timing"]["us"],
            gflops=record["timing"].get("gflops"),
            roofline_efficiency=round(efficiency, 4),
            predicted_us=round(forecast[row], 3) if row in forecast else None,
        )
        if fastest_record.get(column) is not record:
            entry["note"] = (
                "The fastest installed kernel is not a generator-checked kernel of this "
                "problem type's logic files, or the loader refused it, so the file names the "
                "fastest one that is."
            )
    written = verdict["status"] in ("accepted", "unchecked")
    status = engine.outcome(verdict, complete=stopped is None and len(picks) == len(sizes))
    result = {
        "schema": engine.SCHEMA,
        "kind": "gpu",
        "outcome": status,
        "context": ctx.describe(),
        "backend": {"name": "gpu", "kind": "measured", "bench": executable, "device": device.id},
        "analytical_backend": matrix.backend["name"],
        "evidence": "measured" if picks else "none",
        "sizes": sizes,
        "stopped_by": stopped,
        "logic_file": str(target) if written else None,
        "loader_check": verdict,
        "kernels": (
            [
                dict(ctx.kernels[row].describe(ctx.root), new_solution_uid=uid)
                for row, uid in zip(chosen, uids)
            ]
            if written
            else []
        ),
        "assumptions": request.assumptions,
    }
    if written:
        result["install"] = library.install_hint(
            ctx.root, ctx.family[0].entry, "Equality", target.name, target
        )
    return result


def _edits(
    logic, row_index, out_dir, label, executable, device, limit, deadline, progress, workspace=None
):
    """Rank and measure the runtime edits of one exact row, in a directory made for this attempt."""
    work = Path(tempfile.mkdtemp(prefix=f"edits-{label}-", dir=out_dir))
    report = {"logic_file": str(logic), "exact_row": row_index, "directory": str(work)}
    progress(f"Ranking runtime edits of exact row {row_index} of {logic.name} with the graph")
    try:
        ranked, problem = graph_edits(
            logic, row_index, work, limit=limit, timeout=_remaining(deadline, PREVIEW_TIMEOUT)
        )
        if not ranked:
            report["skipped"] = problem or "the graph proposes no measurable runtime edit here"
            return report
        selectors = [item["selector"] for item in ranked]
        progress(f"Measuring {', '.join(selectors)} on GPU {device.id}")
        report["ranked_by_graph"] = ranked
        # Pass a workspace only when the request gives one, so the run keeps its own default.
        given = {} if workspace is None else {"workspace": workspace}
        report["result"] = measure_edits(
            logic,
            selectors,
            executable,
            work,
            devices=device.id,
            timeout=_remaining(deadline, MEASURE_TIMEOUT),
            **given,
        )
    except TimedOut as error:
        report["skipped"] = f"time budget: {error}"
    return report


def _brief(record):
    if not record:
        return None
    solution = record.get("solution") or {}
    timing = record.get("timing") or {}
    return {
        "index": solution.get("index"),
        "uid": solution.get("uid"),
        "kernel_name": solution.get("kernel_name") or solution.get("name"),
        "measured_us": timing.get("us"),
        "gflops": timing.get("gflops"),
    }
