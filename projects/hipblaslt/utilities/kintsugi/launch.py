# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Build hipblaslt-bench commands and read a single structured result.

The same builders reconstruct saved commands without starting a process.
"""

import csv
import math
import shlex
import signal
import subprocess
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from types import MappingProxyType

from tensilelite.Kintsugi.parameters import tunable_parameters

from .advisor.zeroshot import methodology
from .decision import check_spread_limit
from .schema import SchemaError, decode, encode, require, sha256

# The types a tuning run supports, which are the real types the bench times without further
# options. This tool decides the set. The methodology decides how the bench spells each.
REAL_TYPES = ("S", "D", "H", "B", "I", "I8", "F8N", "B8N", "F8", "B8")
# TF32 math on FP32 data, a compute type that the bench names in its compute table. A logic
# file states it as F32XdlMathOp X beside ComputeDataType S, and a GPU-mode request as
# ComputeDataType X (``advisor.gpu``).
TF32 = "X"
# The compute types whose alpha and beta the runtime holds as a type other than float, by
# name and held type (GetTensileInputs in the library's tensile_host.cpp). An overlay row
# matches float scalars only (ValidatedOverlay::matchesProfile), so the runtime applies no
# overlay row to a request of these types.
NO_OVERLAY_COMPUTE = {"D": ("FP64", "double"), "I": ("INT32", "int32_t")}


def type_names(kind):
    """The default methodology's names of the supported types in its ``kind`` table (storage
    or compute), read on each call, as the document spells them. The compute table also names
    TF32 (``TF32``)."""
    names = methodology.default_type_names(kind)
    chars = (*REAL_TYPES, TF32) if kind == "compute" else REAL_TYPES
    return {char: names[char] for char in chars if char in names}


def is_tf32(problem_type):
    """Whether ``problem_type`` asks for TF32 math (``TF32``), as a logic file or a GPU-mode
    request states it."""
    math = problem_type.get("F32XdlMathOp")
    return problem_type.get("ComputeDataType") == TF32 or math not in (None, 0, "S", "Float")


def check_overlay_compute(problem_type):
    """Refuse a problem type whose measured wins the runtime would never apply as overlay rows,
    because of its compute type (``NO_OVERLAY_COMPUTE``)."""
    code = problem_type.get("ComputeDataType")
    if code in NO_OVERLAY_COMPUTE:
        name, held = NO_OVERLAY_COMPUTE[code]
        raise SchemaError(
            f"the runtime applies no overlay row to {name} compute: it holds alpha and beta as "
            f"{held}, and an overlay row matches float scalars only"
        )


def _named(kind):
    """``type_names`` for a tuning command. Each name must be the bench's first spelling of the
    type, which is the one the bench writes. A tuning run compares the bench's echo and its
    cache row with the name it asked for, so another spelling is refused here."""
    found, written = type_names(kind), methodology.BENCH.types[kind]
    odd = [f"{char} as {name}" for char, name in found.items() if name != written[char][0]]
    require(
        not odd,
        f"the default methodology spells the {kind} type {', '.join(odd)}: a tuning run needs "
        "the name the bench writes",
    )
    return found


def bench_types():
    """The bench's storage name of each type a tuning run supports (``REAL_TYPES``), from the
    default evaluation methodology (``_named``)."""
    names = _named("storage")
    missing = [char for char in REAL_TYPES if char not in names]
    require(not missing, f"the default methodology names no storage type {', '.join(missing)}")
    return names


def compute_types():
    """The bench's compute name of each supported type the default methodology has one for
    (``_named``)."""
    return _named("compute")


def __getattr__(name):
    # BENCH_TYPES is ``bench_types()``, read on use, so importing this module reads no document.
    if name == "BENCH_TYPES":
        return bench_types()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# The runtime replays a tuning-cache overlay row only for a request with host scalars
# alpha 1 and beta 0, which it holds as floats, and with C and D in the same memory
# (ValidatedOverlay::matchesProfile in the library's TuningCacheStore.hpp; a test pins both
# to it). A measurement whose edit is to become an overlay row makes that request, and the
# sweep and the graph state it too, by choice. This is the runtime's condition, not a value
# of the evaluation methodology.
OVERLAY_SCALARS = MappingProxyType({"alpha": 1, "beta": 0})
OVERLAY_STORAGE = "--c_equal_d"
OUTPUT = "result.jsonl"
PROBE_OPTIONS = "--api_method c --algo_method heuristic --requested_solution 1 -j 0 -i 1".split()


@dataclass(frozen=True)
class _LaunchOptions:
    workspace: int
    extra: list[str]

    def __post_init__(self):
        require(self.workspace >= 0, "--workspace must be nonnegative")
        _check_extra(self.extra)


def options(args):
    check_spread_limit(args.max_spread_pct)
    require(args.repeats >= 2, "--repeats must be at least 2")
    require(0 < args.noise_floor_pct < 100, "--noise-floor-pct must be between 0 and 100")
    require(0 < args.timeout < math.inf, "--timeout must be positive and finite")
    require(
        type(args.launch_retries) is int and args.launch_retries >= 0,
        "--launch-retries must be a nonnegative integer",
    )
    require(
        args.max_workers is None or args.max_workers > 0,
        "--max-workers must be positive",
    )
    return _LaunchOptions(args.workspace, shlex.split(args.bench_args))


def _check_extra(extra):
    reserved = set(
        "-m -n -k --sizem --sizen --sizek --batch --batch_count --transA --transB "
        "-f --function -r --precision --a_type --b_type --c_type --d_type --compute_type "
        "--alpha --beta --c_equal_d --device --partitions --grouped_gemm --api_method "
        "--algo_method --solution_index --solution_uid --requested_solution --data --yaml "
        "--output_json --workspace --adaptive --use_gpu_timer -i -j --iters --cold_iters".split()
    )
    reserved.update(parameter.bench_option for parameter in tunable_parameters().values())
    for token in extra:
        require(
            token.partition("=")[0] not in reserved and not token.startswith("--adaptive_"),
            f"--bench-args cannot override {token}",
        )


def problem(problem_type, shape):
    """Only describe the plain GEMM; hipBLASLt resolves the full cache key."""

    names, compute = bench_types(), compute_types()

    def code_of(name):
        code = problem_type.get(name, problem_type.get("DataType"))
        require(code in names, f"unsupported TensileLite {name}: {code!r}")
        return code

    def data_type(name):
        return names[code_of(name)]

    def compute_type():
        # TF32 math on FP32 data has the compute name of TF32. Otherwise the document's compute
        # name where it has one. Another supported type keeps its storage name, because the
        # bench has no compute name of its own for it.
        if is_tf32(problem_type):
            require(TF32 in compute, "the default methodology names no TF32 compute type (X)")
            return compute[TF32]
        code = code_of("ComputeDataType")
        return compute.get(code, names[code])

    return {
        "m": shape["m"],
        "n": shape["n"],
        "k": shape["k"],
        "batch_count": shape["batch"],
        "transA": "T" if problem_type["TransposeA"] else "N",
        "transB": "T" if problem_type["TransposeB"] else "N",
        "a_type": data_type("DataTypeA"),
        "b_type": data_type("DataTypeB"),
        "c_type": data_type("DestDataType"),
        "d_type": data_type("DestDataType"),
        "compute_type": compute_type(),
        **OVERLAY_SCALARS,
    }


def problem_args(problem):
    """The arguments of one described problem, with C and D in the same memory
    (``OVERLAY_STORAGE``), as a tuning run, the sweep and the graph request it."""
    command = []
    for name, value in problem.items():
        command.extend([("-" if len(name) == 1 else "--") + name, str(value)])
    return [*command, OVERLAY_STORAGE]


def common_args(problem, workspace):
    return [*problem_args(problem), "--workspace", str(workspace), "--output_json", OUTPUT]


def probe_command(common, extra=()):
    return [*common, *PROBE_OPTIONS, *extra]


def timed_commands(common, index, parameter, target, options):
    command = [
        *common,
        "--api_method",
        "cpp",
        "--algo_method",
        "index",
        "--solution_index",
        str(index),
        "--adaptive",
        "--use_gpu_timer",
    ]
    return {
        "baseline": [*command, *options.extra],
        "edited": [*command, parameter.bench_option, str(target), *options.extra],
    }


def _diagnostics(stderr):
    """Keep diagnostics, excluding the HIP shutdown warning also seen on success."""
    lines = (stderr or b"").decode("utf-8", errors="replace").splitlines()
    tail = "\n".join(
        line
        for line in lines
        if line.strip()
        and not line.lstrip().startswith("Warning: Resource leak detected by SharedSignalPool,")
    )[-2048:]
    return f"; stderr: {tail}" if tail else ""


def _check_validation(checks, command):
    """A check can fail without changing the bench exit status."""
    require(isinstance(checks, dict), "missing validation results")
    relaunch = "--post_bench_verify_iters"
    check_relaunch = relaunch in command and int(command[command.index(relaunch) + 1]) > 0
    if check_relaunch or {"--verify", "-v", "--verify_strict", "--ulp"}.intersection(command):
        require(
            {"atol", "rtol", "norm_error"} <= checks.keys(),
            "missing CPU validation results",
        )
    if "--ulp" in command:
        require({"max_ulp_error", "avg_ulp_error"} <= checks.keys(), "missing ULP results")
    if "--uniform_check" in command:
        mode = command[command.index("--uniform_check") + 1].lower()
        field = {"row": "row_uniform", "column": "col_uniform"}.get(mode)
        require(not field or field in checks, f"missing {field} result")
    require(type(checks["failures"]) is int and checks["failures"] == 0, "validation failed")
    if check_relaunch or "relaunches_match" in checks:
        require(checks["relaunches_match"] == 1, "validation failed: relaunches_match")
    for field in ("row_uniform", "col_uniform"):
        if field in checks:
            require(checks[field] == "pass", f"validation {field}: {checks[field]}")
    for field in ("norm_error", "atol", "rtol", "max_ulp_error", "avg_ulp_error"):
        if field in checks:
            value = checks[field]
            require(
                type(value) in (int, float) and value >= 0,
                f"validation failed: {field}",
            )


def _check_result(result, stage, command, returncode):
    require(
        isinstance(result, dict) and result.get("schema") == "hipblaslt-bench/1",
        "expected one hipblaslt-bench/1 result",
    )
    status = result.get("hipblas_status")
    outcome, message = result.get("status"), result.get("message")
    ok = outcome == "ok" and status == "HIPBLAS_STATUS_SUCCESS"
    refused = (
        stage == "edited"
        and outcome == "rejected"
        and status in ("HIPBLAS_STATUS_INVALID_VALUE", "HIPBLAS_STATUS_NOT_SUPPORTED")
        and isinstance(message, str)
        and message.strip()
        and not {"solution", "timing", "applied", "validation"}.intersection(result)
    )
    require(returncode == 0 and (ok or refused), f"{outcome}: {status}: {message}")
    if ok:
        _check_validation(result["validation"], command)


def _exit_reason(code):
    if code >= 0:
        return f"exited {code}"
    try:
        cause = signal.Signals(-code).name
    except ValueError:
        cause = f"signal {-code}"
    return f"launch died from {cause}"


def _run(executable, record, env, directory, stage, args):
    """Retry only a signal death with no output, never even a partial result."""
    path = directory / OUTPUT
    for attempt in range(args.launch_retries + 1):
        path.unlink(missing_ok=True)
        if attempt:
            if stage == "probe":
                Path(env["HIPBLASLT_TUNING_CACHE_PATH"]).unlink(missing_ok=True)
            record["relaunches"] += 1
        try:
            process = subprocess.run(
                [executable, *record["commands"][stage]],
                env=env,
                cwd=directory,
                timeout=args.timeout,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.TimeoutExpired as error:
            detail = f"{stage} timed out after {args.timeout:g}s"
            raise ValueError(detail + _diagnostics(error.stderr)) from None
        if process.returncode == -signal.SIGINT:
            raise KeyboardInterrupt
        if process.returncode >= 0 or (path.is_file() and path.stat().st_size):
            return process
    detail = f"{stage} {_exit_reason(process.returncode)} before writing a result"
    raise ValueError(detail + _diagnostics(process.stderr))


@contextmanager
def invoke(executable, record, env, directory, stage, args):
    """Keep process diagnostics attached to both parsing and identity failures."""
    process = _run(executable, record, env, directory, stage, args)
    path = directory / OUTPUT
    try:
        require(path.is_file(), "no structured bench result")
        result = decode(path.read_bytes())
        _check_result(result, stage, record["commands"][stage], process.returncode)
        yield result
    except (ValueError, LookupError, TypeError, OSError, csv.Error, OverflowError) as error:
        detail = f"{stage} {_exit_reason(process.returncode)}: {error}"
        raise ValueError(detail + _diagnostics(process.stderr)) from None


def saved_options(commands, problem):
    """Read only operator-controlled settings. Regenerate every argument before use."""
    require(
        isinstance(commands, dict) and commands.keys() == {"probe", "baseline", "edited"},
        "expected three benchmark commands",
    )
    for command in commands.values():
        require(
            isinstance(command, list)
            and all(isinstance(token, str) and "\0" not in token for token in command),
            "expected benchmark argument lists",
        )

    probe = commands["probe"]
    workspace = int(probe[probe.index("--workspace") + 1])
    prefix = probe_command(common_args(problem, workspace))
    return _LaunchOptions(workspace, probe[len(prefix) :])


def inputs_hash(plan, binary_hash, args, options):
    """Changing the plan, executable or measurement controls invalidates receipts."""
    settings = dict(
        plan=sha256(encode(plan)),
        bench=binary_hash,
        launch=asdict(options),
        repeats=args.repeats,
        floor=args.noise_floor_pct,
        max_spread_pct=args.max_spread_pct,
        timeout=args.timeout,
    )
    return sha256(encode(settings))
