#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Run a TensileLite test command under the rocjitsu emulator (CPU only).

Usage: run_rocjitsu.py -- <command...>
TheRock's tensilelite-rocjitsu job runs ``-- python pytest_runner.py`` with
TEST_CATEGORY=rocjitsu-standard. This script:
- picks the device config for AMDGPU_TARGETS (or the AMDGPU_FAMILIES family)
  from the rocjitsu installed with ROCm;
- splits the CPUs it may use (affinity, capped by a cgroup CPU quota) between
  pytest-xdist workers and each worker's emulator threads, with no more workers
  than the memory (cgroup limit, else physical) holds, and passes the worker
  count and per-test timeout to pytest_runner.py / the rocjitsu_pytest plugin
  through the environment;
- runs ``rocjitsu --config ... -- <command>`` (in-process simulation) as a
  child subreaper with a suite timeout, so timed-out tests' clients never
  outlive the job step;
- prints the counts and the tests that never finished (pytest itself reports
  the failures), and fails a run that passed no test or did not finish.

Environment: THEROCK_BIN_DIR (its parent is the ROCm install; else ROCM_PATH,
else this install tree),
AMDGPU_TARGETS / AMDGPU_FAMILIES, optional ROCJITSU_REPORT_DIR,
ROCJITSU_SUITE_TIMEOUT (seconds), PYTEST_TEST_TIMEOUT, PYTEST_NUM_WORKERS,
SHARD_INDEX / TOTAL_SHARDS, ROCJITSU_ENGINE_THREADS (rocjitsu engine threads per
emulator process, default 1).
ROCJITSU_GTEST=1 runs a gtest binary instead of pytest: one process with every
core and gtest sharding from SHARD_INDEX / TOTAL_SHARDS; the run fails if no
test passed. ROCJITSU_GTEST_BATCHES=K splits that shard into K batches, each its
own emulator process, ROCJITSU_GTEST_PARALLEL of them at a time on an equal share
of the cores (see run_gtest_batches).
"""

import concurrent.futures
import contextlib
import ctypes
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent

# Emulated target -> device config under share/rocjitsu/configs.
TARGETS = {
    "gfx942": "gfx942_cdna3_kmd.json",
    "gfx950": "gfx950_mi355x_kmd.json",
    "gfx1250": "gfx1250_mi455x.json",
}
FAMILY_TARGETS = {"gfx94": "gfx942", "gfx950": "gfx950", "gfx125": "gfx1250"}

# The split validated on the full gfx1250 set: 16 pytest-xdist workers, each
# client emulating with 6 threads, on a 96-core host (285 configs, 0 failures,
# 2026-11-19). More threads per client do not help much: one emulated client
# kept about 16 cores busy whether it was given 32 or 128 (2026-11-25).
MAX_WORKERS = 16
THREADS_PER_WORKER = 6
# 16 workers peaked at 151 GB on a 96-core host, about 9.4 GB each.
MEMORY_PER_WORKER = 10 * 2**30
# rocjitsu-standard leaves out configs recorded at over 45 min (the rocjitsu_full
# marker), the same 45-minute per-test limit the ffm-quick category in
# test_categories.yaml uses.
SLOW_CONFIG_THRESHOLD = 45 * 60
# The per-test limit sits 5 min above that threshold, so an unmarked config
# close to it does not time out: sk_mxf6b8gemm_tdm_pap took about 42 min in
# one full-set run.
DEFAULT_TEST_TIMEOUT = 50 * 60
# A ~35-min shard plus one test hung to its timeout, inside TheRock's 100-min
# step with time left to reap and exit.
DEFAULT_SUITE_TIMEOUT = 90 * 60
# After the suite timeout's SIGINT, time for pytest to stop its xdist workers
# before the clients are killed. ROCJITSU_SUITE_GRACE overrides it, so tests of
# the stop path do not wait the full 30 s.
SUITE_GRACE = 30
# From <linux/prctl.h>.
PR_SET_CHILD_SUBREAPER = 36


def rocm_root(env):
    # THEROCK_BIN_DIR first, like pytest_runner.py: it names the install the
    # CI job fetched, while ROCM_PATH may point at an unrelated ROCm.
    if env.get("THEROCK_BIN_DIR"):
        return Path(env["THEROCK_BIN_DIR"]).resolve().parent
    if env.get("ROCM_PATH"):
        return Path(env["ROCM_PATH"])
    # <rocm>/share/hipblaslt/tensilelite/tensilelite/Tests/emulation
    return HERE.parents[5]


def emulated_target(env):
    targets = [t for t in env.get("AMDGPU_TARGETS", "").split(",") if t]
    if targets:
        target = targets[0]
    else:
        family = env.get("AMDGPU_FAMILIES", "")
        target = next(
            (t for prefix, t in FAMILY_TARGETS.items() if family.startswith(prefix)),
            "",
        )
    if target not in TARGETS:
        raise SystemExit(f"rocjitsu has no device config for target {target!r}")
    return target


def cgroup_limits(root=Path("/sys/fs/cgroup")):
    """(CPUs, memory bytes) a cgroup v2 or v1 quota allows; None where unlimited.

    A container's CPU quota does not show in its CPU affinity, so sizing by
    affinity alone oversubscribes a quota-limited runner.
    """

    def read(name):
        try:
            return (root / name).read_text().split()
        except OSError:
            return None

    cpus = memory = None
    if cpu_max := read("cpu.max"):
        if cpu_max[0] != "max":
            cpus = max(1, int(cpu_max[0]) // int(cpu_max[1]))
    elif (quota := read("cpu/cpu.cfs_quota_us")) and (
        period := read("cpu/cpu.cfs_period_us")
    ):
        if int(quota[0]) > 0:
            cpus = max(1, int(quota[0]) // int(period[0]))
    limit = read("memory.max") or read("memory/memory.limit_in_bytes")
    # cgroup v1 reports "unlimited" as a value near 2**63.
    if limit and limit[0] != "max" and int(limit[0]) < 2**60:
        memory = int(limit[0])
    return cpus, memory


def split_cpus(cores, memory=None):
    """(xdist workers, emulator threads per worker) for these CPUs and memory."""
    workers = min(MAX_WORKERS, cores // THREADS_PER_WORKER)
    if memory:
        workers = min(workers, memory // MEMORY_PER_WORKER)
    workers = max(1, workers)
    return workers, max(1, cores // workers)


def engine_threads(env: dict[str, str]) -> int:
    """Engine threads per emulator process, from `ROCJITSU_ENGINE_THREADS`.

    rocjitsu's engine threads (`num_threads` in its config) each run whole XCDs of a
    dispatch, so more of them can speed up large kernels; gfx1250 has 8 XCDs. The
    default stays 1, the only setting validated on the full gfx1250 set: a Stream-K
    flag-store bug that only showed with 2 engines has since been fixed in the
    kernel, but the full set has not been rerun with more engines. rocjitsu lets an explicit engine
    count exceed `cpu_thread_budget`, so it suits gtest mode (one process with every
    core); in pytest mode each xdist worker runs its own emulator with that many engines.
    """
    value = env.get("ROCJITSU_ENGINE_THREADS") or "1"
    if not value.isdigit() or int(value) < 1:
        raise SystemExit(f"ROCJITSU_ENGINE_THREADS must be a positive integer, not {value!r}")
    return int(value)


def write_config(source: Path, destination: Path, budget: int, engines: int) -> int:
    """Copy the device config with this host's thread budget and engine threads;
    return its CU count."""
    config = json.loads(Path(source).read_text())
    config["cpu_thread_budget"] = budget
    config["num_threads"] = engines
    Path(destination).write_text(json.dumps(config, indent=2))
    device = config["vm"]["gpu"]["device"]
    return device["simd_count"] // device["simd_per_cu"]


def llvm_lib_dirs(rocm):
    """The compiler runtime (libomp) is flat or under a host-triple directory."""
    base = rocm / "lib" / "llvm" / "lib"
    triple = base / f"{os.uname().machine}-unknown-linux-gnu"
    return [str(base)] + ([str(triple)] if (triple / "libomp.so").exists() else [])


def prepend(env, name, *paths):
    env[name] = os.pathsep.join([*paths, *filter(None, [env.get(name)])])


def emulation_setup(env, cores, report_dir, memory=None):
    """Return (rocjitsu command prefix, environment) for running a test command."""
    rocm = rocm_root(env)
    target = emulated_target(env)
    rocjitsu = rocm / "bin" / "rocjitsu"
    config = rocm / "share" / "rocjitsu" / "configs" / TARGETS[target]
    for required in (rocjitsu, config):
        if not required.exists():
            raise SystemExit(f"missing from the ROCm install: {required}")

    gtest = env.get("ROCJITSU_GTEST") == "1"
    # A gtest binary is one process: give it every core.
    workers, budget = (1, cores) if gtest else split_cpus(cores, memory)
    if not gtest and env.get("PYTEST_NUM_WORKERS"):
        # A job that fixes the worker count gets the cores shared among that many workers,
        # e.g. 96 cores and 32 workers -> 3 emulator threads each, not the default split's 6.
        workers = int(env["PYTEST_NUM_WORKERS"])
        budget = max(1, cores // workers)
    report_dir.mkdir(parents=True, exist_ok=True)
    run_config = report_dir / "rocjitsu-config.json"
    engines = engine_threads(env)
    compute_units = write_config(config, run_config, budget, engines)
    env = dict(env)
    env.update(
        ROCM_PATH=str(rocm),
        # Tensile asks rocminfo for the CU count unless CU is set; rocminfo
        # needs the amdgpu driver, which rocjitsu does not emulate.
        CU=str(compute_units),
        # The client's CPU reference would otherwise ask OpenMP for 64 threads.
        OMP_NUM_THREADS=str(budget),
        OMP_THREAD_LIMIT=str(budget),
        # Private dir for rocjitsu's per-process files (it reaps stale ones).
        ROCJITSU_RUNTIME_DIR=tempfile.mkdtemp(prefix="rocjitsu-"),
    )
    if gtest:
        # The CI job's shard picks this process's share of the binary's tests.
        env.setdefault("GTEST_TOTAL_SHARDS", env.get("TOTAL_SHARDS", "1"))
        env.setdefault("GTEST_SHARD_INDEX", str(int(env.get("SHARD_INDEX", "1")) - 1))
        # Always the report directory: check_gtest reads the XML from there.
        env["GTEST_OUTPUT"] = f"xml:{report_dir / 'gtest'}/"
    else:
        # Read by pytest_runner.py and the rocjitsu_pytest plugin (on PYTHONPATH).
        env.update(
            PYTEST_NUM_WORKERS=str(workers),
            PYTEST_TEST_TIMEOUT=env.get("PYTEST_TEST_TIMEOUT") or str(DEFAULT_TEST_TIMEOUT),
            ROCJITSU_REPORT_DIR=str(report_dir),
        )
        prepend(env, "PYTHONPATH", str(HERE))
    prepend(env, "PATH", str(rocm / "bin"), str(rocm / "lib" / "llvm" / "bin"))
    prepend(
        env,
        "LD_LIBRARY_PATH",
        str(rocm / "lib"),
        str(rocm / "lib" / "rocm_sysdeps" / "lib"),
        *llvm_lib_dirs(rocm),
    )
    print(
        f"rocjitsu: target={target} config={TARGETS[target]} cores={cores} "
        f"memory_gib={memory // 2**30 if memory else None} "
        f"workers={workers} threads_per_worker={budget} engines={engines} "
        f"cu={compute_units} shard={env.get('SHARD_INDEX', 1)}/{env.get('TOTAL_SHARDS', 1)}",
        flush=True,
    )
    # Without --daemon, rocjitsu preloads the simulator into the command itself.
    return [str(rocjitsu), "--config", str(run_config), "--"], env


def reap_descendants():
    """Kill and reap only children owned/adopted by this supervisor."""
    children_file = Path(f"/proc/self/task/{os.getpid()}/children")
    # SIGKILLed processes exit within milliseconds; 10 s covers a busy host.
    deadline = time.monotonic() + 10
    while True:
        children = [int(pid) for pid in children_file.read_text().split()]
        if not children:
            return
        for pid in children:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        # Killing an intermediate parent reparents its descendants to us.
        while True:
            try:
                pid, _ = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
        if time.monotonic() >= deadline:
            raise RuntimeError("emulation descendants did not exit after SIGKILL")
        time.sleep(0.01)


def supervise(command, env, timeout, grace):
    if sys.platform != "linux":
        raise RuntimeError("rocjitsu emulation runs require Linux")
    # PR_SET_CHILD_SUBREAPER applies only to this process and needs no privilege.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")

    def interrupt(signum, frame):
        raise InterruptedError(signum)

    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, interrupt)
    timed_out = False
    proc = subprocess.Popen(command, env=env, start_new_session=True)
    try:
        try:
            status = proc.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, InterruptedError) as error:
            timed_out = isinstance(error, subprocess.TimeoutExpired)
            status = 124 if timed_out else 128 + error.args[0]
            # Give pytest time to stop its xdist workers before the clients are killed.
            for signum in (signal.SIGTERM, signal.SIGINT):
                signal.signal(signum, signal.SIG_IGN)
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    finally:
        # This also handles a successful parent that left children behind.
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        reap_descendants()
    return dict(
        exit_code=status if status >= 0 else 128 - status,
        timed_out=timed_out,
    )


def summarize(report_dir, result):
    """Return the run's exit code, failing a run that passed nothing or did not finish.

    pytest reports failures and timeouts itself; this adds the counts and the
    tests that started but never finished, e.g. when the suite timeout stops
    the run.
    """
    progress_path = report_dir / "progress.json"
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    complete = bool(progress.get("selected")) and (
        progress.get("selected") == progress.get("finished") and not result["timed_out"]
    )
    counts = {key: value for key, value in progress.items() if key != "tests"}
    print(f"rocjitsu pytest results: {counts}", flush=True)
    for nodeid, test in progress.get("tests", {}).items():
        if test["outcome"] == "incomplete":
            print(f"  incomplete: {nodeid}", flush=True)
    if result["exit_code"] == 0 and not progress.get("passed"):
        result["exit_code"] = 1
        result["error"] = "pytest passed no emulation test"
    elif result["exit_code"] == 0 and not complete:
        result["exit_code"] = 1
        result["error"] = "the pytest run did not finish every selected test"
    if result.get("error"):
        print(f"rocjitsu: {result['error']}", flush=True)
    return result["exit_code"]


def gtest_passed(report_dir):
    """Number of tests that passed, from the gtest XML files in report_dir/gtest.

    Raises xml.etree.ElementTree.ParseError for a file gtest did not finish writing.
    """
    passed = 0
    for path in sorted((report_dir / "gtest").glob("*.xml")):
        for case in ET.parse(path).getroot().iter("testcase"):
            # gtest lists disabled tests with status="notrun"; they did not pass.
            ran = case.get("status", "run") == "run" and case.get("result") != "skipped"
            if ran and case.find("failure") is None and case.find("skipped") is None:
                passed += 1
    return passed


def check_gtest(report_dir, result):
    """Return the run's exit code, failing a run in which no test passed.

    gtest reports its own results; a filter or shard that matches nothing makes
    it exit 0 without running a test, so that case is caught here.
    """
    try:
        passed = gtest_passed(report_dir)
    except ET.ParseError as error:
        passed = 0
        result["error"] = f"unreadable gtest XML: {error}"
    if result["exit_code"] == 0 and not passed:
        result["exit_code"] = 1
        result.setdefault("error", "the gtest run reported no passing tests")
    if result.get("error"):
        print(f"rocjitsu: {result['error']}", flush=True)
    return result["exit_code"]


def gtest_counts(report_dir):
    """passed / failed / skipped from the gtest XML in report_dir/gtest, or None without one."""
    counts = dict(passed=0, failed=0, skipped=0)
    paths = sorted((report_dir / "gtest").glob("*.xml"))
    if not paths:
        return None
    for path in paths:
        try:
            cases = list(ET.parse(path).getroot().iter("testcase"))
        except ET.ParseError:
            return None
        for case in cases:
            if case.find("failure") is not None:
                counts["failed"] += 1
            elif case.get("result") == "skipped" or case.find("skipped") is not None:
                counts["skipped"] += 1
            elif case.get("status", "run") == "run":
                counts["passed"] += 1
    return counts


def positive_int(env, name):
    """A positive integer setting from the environment, default 1."""
    value = env.get(name) or "1"
    if not value.isdigit() or int(value) < 1:
        raise SystemExit(f"{name} must be a positive integer, not {value!r}")
    return int(value)


def batch_shards(shard_index, total_shards, batches):
    """gtest's 0-based (GTEST_SHARD_INDEX, GTEST_TOTAL_SHARDS) for each of `batches`
    batches of TheRock's 1-based SHARD_INDEX of TOTAL_SHARDS.

    gtest gives test n to shard n % total, so 0-based shard i of N split into K
    batches is exactly the union of gtest shards i, i + N, ..., i + (K - 1) * N of
    N * K: the batches run the
    same tests as one process would. Example: shard 2 of 7 in 3 batches is gtest
    shards 1, 8 and 15 of 21.
    """
    return [(shard_index - 1 + total_shards * batch, total_shards * batches) for batch in range(batches)]


def run_gtest_batches(command, env, report_dir, cpus, batches, parallel):
    """Run this job's gtest shard as `batches` emulator processes, `parallel` at a time.

    Why: rocjitsu reports free device memory as 64 GiB minus everything the process
    has allocated, so one process per shard skips its later tests with "Not enough
    memory"; a fresh process every few tests does not. One emulator also keeps only
    about 16 cores busy (MAX_WORKERS above), so a large runner fits several at once.
    Each batch reruns this launcher in gtest mode on its own slice of `cpus`.
    A batch fails on any non-zero exit (a failed test, a crash, or the suite timeout's
    124) or without a gtest report; one whose tests all skipped passes, because batch
    launchers do not require a passing test. The run fails if any batch failed or
    no test passed in any batch.
    """
    # More batches at once than cores would leave some batches no core to run on.
    parallel = min(parallel, len(cpus))
    per_batch = len(cpus) // parallel
    free_slots = [cpus[i * per_batch : (i + 1) * per_batch] for i in range(parallel)]
    lock = threading.Lock()
    shards = batch_shards(int(env.get("SHARD_INDEX", "1")), int(env.get("TOTAL_SHARDS", "1")), batches)
    print(
        f"rocjitsu: shard {env.get('SHARD_INDEX', 1)}/{env.get('TOTAL_SHARDS', 1)} as {batches} "
        f"batches, {parallel} at a time x {per_batch} cores",
        flush=True,
    )

    def run(number):
        index, total = shards[number]
        batch_dir = report_dir / f"batch-{number + 1:05d}"
        batch_env = dict(
            env,
            ROCJITSU_GTEST_BATCHES="1",
            ROCJITSU_REPORT_DIR=str(batch_dir),
            GTEST_SHARD_INDEX=str(index),
            GTEST_TOTAL_SHARDS=str(total),
        )
        with lock:
            slot = free_slots.pop()
        # The batch's launcher pins itself to these cores and sizes its emulator from
        # them (main reads ROCJITSU_BATCH_CPUS); a preexec_fn would be unsafe here,
        # because other threads are starting batches at the same time.
        batch_env["ROCJITSU_BATCH_CPUS"] = ",".join(map(str, slot))
        try:
            start = time.monotonic()
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--", *command],
                env=batch_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            minutes = (time.monotonic() - start) / 60
        finally:
            with lock:
                free_slots.append(slot)
        counts = gtest_counts(batch_dir)
        failed = counts is None or counts["failed"] > 0 or result.returncode != 0
        with lock:
            print(f"::group::rocjitsu batch {number + 1}/{batches}: gtest shard {index}/{total}, "
                  f"exit {result.returncode}, {counts}, {minutes:.1f} min", flush=True)
            print(result.stdout, end="", flush=True)
            print("::endgroup::", flush=True)
        return failed, counts or {}

    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(parallel) as pool:
        results = list(pool.map(run, range(batches)))
    totals = {key: sum(counts.get(key, 0) for _, counts in results) for key in ("passed", "failed", "skipped")}
    failed = [number + 1 for number, (bad, _) in enumerate(results) if bad]
    print(
        f"rocjitsu batches: {batches} in {(time.monotonic() - start) / 60:.1f} min, {totals}, "
        f"failed batches: {failed or 'none'}",
        flush=True,
    )
    return 1 if failed or not totals["passed"] else 0


def main(argv=None, env=None):
    argv = sys.argv[1:] if argv is None else argv
    env = dict(os.environ if env is None else env)
    command = argv[1:] if argv[:1] == ["--"] else argv
    if not command:
        raise SystemExit("usage: run_rocjitsu.py -- <command...>")
    report_dir = Path(env.get("ROCJITSU_REPORT_DIR") or "rocjitsu-report").resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    # A reused report directory must never turn an interrupted run into a pass.
    (report_dir / "progress.json").unlink(missing_ok=True)
    for stale in (report_dir / "gtest").glob("*.xml"):
        stale.unlink()
    if env.get("ROCJITSU_BATCH_CPUS"):
        # One batch of run_gtest_batches: only this batch's share of the cores.
        os.sched_setaffinity(0, {int(cpu) for cpu in env["ROCJITSU_BATCH_CPUS"].split(",")})
    cores = len(os.sched_getaffinity(0))
    quota_cpus, memory = cgroup_limits()
    if quota_cpus:
        cores = min(cores, quota_cpus)
    if not memory:
        memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    batches = positive_int(env, "ROCJITSU_GTEST_BATCHES")
    if env.get("ROCJITSU_GTEST") == "1" and batches > 1:
        cpus = sorted(os.sched_getaffinity(0))[:cores]
        parallel = positive_int(env, "ROCJITSU_GTEST_PARALLEL")
        return run_gtest_batches(command, env, report_dir, cpus, batches, parallel)
    prefix, run_env = emulation_setup(env, cores, report_dir, memory)
    # Every rocjitsu build reports the same release (0.3.0 since July); only the
    # git revision it prints tells two CI runs' emulators apart.
    version = subprocess.run([prefix[0], "--version"], env=run_env, capture_output=True, text=True, check=True)
    print(f"rocjitsu version: {' '.join(version.stdout.split())}", flush=True)
    timeout = float(env.get("ROCJITSU_SUITE_TIMEOUT") or DEFAULT_SUITE_TIMEOUT)
    try:
        grace = float(env.get("ROCJITSU_SUITE_GRACE") or SUITE_GRACE)
        result = supervise([*prefix, *command], run_env, timeout, grace)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        result = dict(exit_code=1, timed_out=False, error=str(error))
    if env.get("ROCJITSU_GTEST") == "1":
        if env.get("ROCJITSU_BATCH_CPUS"):
            # A batch of a few tests may all skip; run_gtest_batches checks the shard
            # as a whole passed something.
            return result["exit_code"]
        return check_gtest(report_dir, result)
    return summarize(report_dir, result)


if __name__ == "__main__":
    sys.exit(main())
