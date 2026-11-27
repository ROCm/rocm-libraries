#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""pin_runner.py: hipblaslt-bench timings of plain bf16/f16 T/N GEMMs at a pinned GPU clock.

Fleet runner (fleet-hipblaslt ships it as bench_shapes.py). For each shape of the list and each
solution asked for, one hipblaslt-bench process under rocprofv3 (kernel trace). The GPU shader
clock is capped with `gpu-freq-scoped run <MHz> --cap` for the whole run (a holder process keeps
the cap; the benches keep their own environment) and the clock is sampled while each process runs.

Shape list: CSV with header rows,tokens,K[,ldb][,ldd] (rows = weight rows = out features, tokens = activation
vectors). The GEMM is C[rows x tokens] = A^T[rows x K] * B[K x tokens]: -m rows -n tokens,
transA T, transB N. Weight rows (lda) are padded to an odd multiple of 128 B; activations and
output keep their natural strides unless ldb / ldd (elements) are given.

Modes (--mode): pick = the solution the library selects; all = every solution that supports the
problem, each in its own process (--solutions filters by substring of the name).
--grids: Stream-K grids to force (TENSILE_STREAMK_FIXED_GRID) or NAME=VALUE launch switches.

Output: one row per (shape, solution, grid): time per call from the kernel trace (median, mean,
min, p90 over the timed calls, each call = the GEMM kernel plus any kernel launched with it),
the clock samples taken while the GPU was busy (min / median / max MHz), and the host."""
import argparse
import csv
import glob
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

TOOL = "/usr/local/sbin/gpu-freq-scoped"
HELPERS = r"fill|copyBuffer|init_device|memset"


def odd128(nbytes):
    """Smallest odd multiple of 128 B that is >= nbytes."""
    q = -(-nbytes // 128)
    return (q if q % 2 else q + 1) * 128


class Clock(threading.Thread):
    """Samples (time, MHz, busy %) of the single AMD GPU."""

    def __init__(self, interval):
        super().__init__(daemon=True)
        self.interval, self.samples, self.stop = interval, [], threading.Event()
        f = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"))
        self.freq = f[0] if f else None
        self.busy = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(self.freq))), "gpu_busy_percent") if f else None

    def run(self):
        while self.freq and not self.stop.is_set():
            try:
                mhz = int(open(self.freq).read()) // 1_000_000
                busy = int(open(self.busy).read())
                self.samples.append((time.time(), mhz, busy))
            except (OSError, ValueError):
                pass
            self.stop.wait(self.interval)

    def window(self, t0, t1):
        """Clock samples in [t0, t1]: busy ones if any, else all."""
        w = [(m, b) for t, m, b in self.samples if t0 <= t <= t1]
        busy = [m for m, b in w if b >= 50]
        use = busy or [m for m, _ in w]
        if not use:
            return dict(clk_min="", clk_med="", clk_max="", clk_n=0, clk_busy=0)
        return dict(clk_min=min(use), clk_med=int(statistics.median(use)), clk_max=max(use), clk_n=len(use), clk_busy=len(busy))


def pin(mhz, mode="cap"):
    """Cap the shader clock while the returned holder lives."""
    if not os.access(TOOL, os.X_OK):
        sys.exit(f"pin_runner: {TOOL} is missing on {socket.gethostname()}: cannot pin the clock")
    h = subprocess.Popen([TOOL, "run", str(mhz)] + (["--cap"] if mode == "cap" else []) + ["--", "cat"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(2.0)
    if h.poll() is not None:
        sys.exit(f"pin_runner: {TOOL} run {mhz} --cap exited at once ({h.returncode}): {h.stdout.read().strip()}")
    return h


def calls_us(prof, cold):
    """Time of each timed call (us): the GEMM kernel plus the kernels launched with it."""
    f = next(iter(glob.glob(os.path.join(prof, "**", "*kernel_trace.csv"), recursive=True)), None)
    if f is None:
        return None, None
    rows = [r for r in csv.DictReader(open(f)) if not re.search(HELPERS, r["Kernel_Name"])]
    if not rows:
        return None, None
    rows.sort(key=lambda r: int(r["Start_Timestamp"]))
    names = [r["Kernel_Name"] for r in rows]
    main = max(set(names), key=names.count)
    starts = [i for i, n in enumerate(names) if n == main]
    out = []
    t0 = int(rows[starts[0]]["Start_Timestamp"])
    for j, i in enumerate(starts):
        end = starts[j + 1] if j + 1 < len(starts) else len(rows)
        out.append(((int(rows[i]["Start_Timestamp"]) - t0) / 1e9,
                    sum(int(r["End_Timestamp"]) - int(r["Start_Timestamp"]) for r in rows[i:end]) / 1000.0))
    return out[cold:], main


def att_run(cmd, sel, env, a):
    """One short run under rocprofv3 advanced thread trace; returns the gzip+base64 of every code.json it wrote
    (per-instruction hit count, latency and stall of the traced WGP) and the list of output files."""
    import base64, gzip, json
    prof = tempfile.mkdtemp(prefix="pin_att_", dir=a.prof_dir)
    rp = shutil.which("rocprofv3") or "rocprofv3"
    lib = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(rp))), "lib")
    q = subprocess.run([rp, "--att", "--att-library-path", lib, "--att-target-cu", str(a.att_cu), "--kernel-include-regex", "Cijk",
                        "--att-consecutive-kernels", "1", "-d", prof, "-o", "att", "--"] + cmd
                       + ["--iters", "3", "--cold_iters", "3", "--rotating", str(a.rotating)] + sel, capture_output=True, text=True, env=env)
    files = sorted(glob.glob(os.path.join(prof, "**", "*"), recursive=True))
    names = [os.path.relpath(f, prof) for f in files if os.path.isfile(f)]
    codes = [f for f in files if os.path.basename(f) == "code.json"]
    blob = ""
    if codes:
        # the largest code.json (the dispatch with most traced waves)
        best = max(codes, key=os.path.getsize)
        blob = base64.b64encode(gzip.compress(open(best, "rb").read())).decode()
    err = "" if codes else (q.stdout + q.stderr)[-600:].replace("\n", " | ")
    shutil.rmtree(prof, ignore_errors=True)
    return blob, ";".join(names[:40]), err


def bench_cmd(c, a):
    t = f"{a.act}_r"
    lda = odd128(2 * c["K"]) // 2
    ldb = c.get("ldb") or c["K"]
    return lda, [a.bench, "-m", str(c["rows"]), "-n", str(c["tokens"]), "-k", str(c["K"]),
                 "--lda", str(lda), "--ldb", str(ldb), "--ldc", str(c.get("ldd") or c["rows"]), "--ldd", str(c.get("ldd") or c["rows"]),
                 "--transA", "T", "--transB", "N", "--a_type", t, "--b_type", t, "--c_type", t, "--d_type", t,
                 "--compute_type", "f32_r", "--print_kernel_info"]


_ALL = []


def solutions(cmd, a, c=None):
    """(index, name) of the solutions to time."""
    if a.mode == "pick":
        return [(None, None)]
    if c is not None and c.get("sol"):
        # the shapes file names the kernel of this shape ("sub1&sub2": every part in the solution name); the library's
        # solution list is read once
        if not _ALL:
            p = subprocess.run(cmd + ["--iters", "1", "--cold_iters", "0", "--algo_method", "all"], capture_output=True, text=True)
            _ALL.extend(dict.fromkeys(re.findall(r"--Solution index:\s+(-?\d+)\s*\n\s*--Solution name:\s+(\S+)", p.stdout + p.stderr)))
        return [s for s in _ALL if all(x in s[1] for x in c["sol"].split("&"))]
    p = subprocess.run(cmd + ["--iters", "1", "--cold_iters", "0", "--algo_method", "all"], capture_output=True, text=True)
    sols = list(dict.fromkeys(re.findall(r"--Solution index:\s+(-?\d+)\s*\n\s*--Solution name:\s+(\S+)", p.stdout + p.stderr)))
    if a.solutions:
        sols = [s for s in sols if any(x in s[1] for x in a.solutions)]
    return sols


def verify_one(cmd, idx, grid, a):
    """One call checked against the CPU (hipblaslt-bench -v): the normalized error."""
    env = dict(os.environ)
    if grid != "default" and "=" not in grid:
        env["TENSILE_STREAMK_FIXED_GRID"] = grid
    sel = ["--algo_method", "index", "--solution_index", idx] if idx is not None else []
    q = subprocess.run(cmd + ["-v", "--iters", "1", "--cold_iters", "0"] + sel, capture_output=True, text=True, env=env)
    lines = (q.stdout + q.stderr).splitlines()
    hdr = next((i for i, l in enumerate(lines) if "hipblaslt-Gflops" in l), None)
    m = re.search(r"--Solution name:\s+(\S+)", "\n".join(lines))
    row = dict(solution=m.group(1) if m else "", grid=grid)
    try:
        names = lines[hdr].strip().split(","); vals = lines[hdr + 1].strip().split(",")
        err = float(vals[names.index("norm_error")])
    except (TypeError, ValueError, IndexError):
        return dict(status="fail", error=(lines[-1][:200] if lines else "no output"), **row)
    return dict(status="ok" if err <= a.verify_tol else "wrong", us=err, error=f"norm_error {err:g}", **row)


def time_one(c, cmd, idx, grid, a, clock):
    env = dict(os.environ)
    if "=" in grid:
        for kv in grid.split("+"):
            k, v = kv.split("=")
            env["TENSILE_" + k] = v
    elif grid != "default":
        env["TENSILE_STREAMK_FIXED_GRID"] = grid
    prof = tempfile.mkdtemp(prefix="pin_prof_", dir=a.prof_dir)
    rp = shutil.which("rocprofv3") or "rocprofv3"
    sel = ["--algo_method", "index", "--solution_index", idx] if idx is not None else []
    iters, cold = a.iters, a.cold_iters
    if a.load_s:
        # pilot: the time of one call, to size a run of about load_s seconds of GPU work
        pq = subprocess.run(cmd + ["--iters", "20", "--cold_iters", "5", "--rotating", str(a.rotating)] + sel,
                            capture_output=True, text=True, env=env)
        pl = (pq.stdout + pq.stderr).splitlines()
        ph = next((i for i, l in enumerate(pl) if "hipblaslt-Gflops" in l), None)
        try:
            pilot_us = float(pl[ph + 1].strip().split(",")[-1])
        except (TypeError, ValueError, IndexError):
            pilot_us = 1000.0
        iters, cold = int(min(a.max_iters, max(200, a.load_s * 1e6 / max(pilot_us, 1.0)))), 0
    t0 = time.time()
    q = subprocess.run([rp, "--kernel-trace", "--output-format", "csv", "-d", prof, "-o", "run", "--"] + cmd
                       + ["--iters", str(iters), "--cold_iters", str(cold), "--rotating", str(a.rotating)] + sel,
                       capture_output=True, text=True, env=env)
    t1 = time.time()
    o = q.stdout + q.stderr
    lines = o.splitlines()
    hdr = next((i for i, l in enumerate(lines) if "hipblaslt-Gflops" in l), None)
    host_us = float(lines[hdr + 1].strip().split(",")[-1]) if hdr is not None and hdr + 1 < len(lines) else ""
    m = re.search(r"--Solution name:\s+(\S+)", o)
    calls, _ = calls_us(prof, cold)
    shutil.rmtree(prof, ignore_errors=True)
    row = dict(solution=m.group(1) if m else "", grid=grid, us_host=host_us)
    if not calls:
        return dict(status="fail", error=(lines[-1][:200] if lines else "no output"), **row, **clock.window(t0, t1))
    # Timed calls: the last half of the run (the first half brings the clock up).  The clock is
    # judged on the samples of the last half of the process's wall time.
    n = len(calls)
    tail = [u for _, u in calls[n // 2:]]
    head = [u for _, u in calls[: max(1, n // 10)]]
    cw = clock.window(t0 + (t1 - t0) / 2, t1)
    status = "ok"
    if a.mhz and (cw["clk_med"] == "" or abs(cw["clk_med"] - a.mhz) > a.clock_tol):
        status = "unpinned"
    # per-call series, 40 points: seconds since the first call : median us of the bucket : clock MHz then
    step = max(1, n // 40)
    ser = []
    for i in range(0, n, step):
        b = calls[i:i + step]
        tw = t0 + (t1 - t0) * (i + step / 2) / n
        near = min(clock.samples, key=lambda x: abs(x[0] - tw))[1] if clock.samples else 0
        ser.append(f"{b[0][0]:.2f}:{statistics.median(u for _, u in b):.1f}:{near}")
    tail.sort()
    flop = 2.0 * c["rows"] * c["tokens"] * c["K"]
    med = statistics.median(tail)
    extra = {}
    if a.att:
        blob, names, err = att_run(cmd, sel, env, a)
        extra = dict(att=blob, att_files=names, error=err)
    return dict(status=status, **extra, us=round(med, 3), us_mean=round(statistics.fmean(tail), 3), us_min=round(tail[0], 3),
                us_p90=round(tail[int(0.9 * (len(tail) - 1))], 3), us_first=round(statistics.median(head), 3), calls=len(tail),
                wall_s=round(t1 - t0, 1), tflops=round(flop / med / 1e6, 3), series=" ".join(ser), **row, **cw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--lock", default="")  # the fleet job already holds the GPU lock
    ap.add_argument("--act", choices=["bf16", "f16"], default="bf16")
    ap.add_argument("--zp", action="store_true")  # fleet variant fields, unused for plain GEMM
    ap.add_argument("--encoding", default="signed")
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--cold_iters", type=int, default=10)
    ap.add_argument("--rotating", type=int, default=512)
    ap.add_argument("--pin-mode", choices=["cap", "soft"], default="soft", help="cap: --cap (maximum only); soft: the tool's default (soft minimum = maximum)")
    ap.add_argument("--mhz", type=int, default=2100, help="clock cap; 0 = do not pin (functional checks only)")
    ap.add_argument("--mode", choices=["pick", "all"], default="pick")
    ap.add_argument("--solutions", nargs="+")
    ap.add_argument("--grids", nargs="+", default=["default"])
    ap.add_argument("--reps", type=int, default=1, help="processes per point; every one is a row")
    ap.add_argument("--clock-interval", type=float, default=0.02)
    ap.add_argument("--load-s", type=float, default=10.0, help="seconds of GPU work per point (0: use --iters/--cold_iters)")
    ap.add_argument("--max-iters", type=int, default=300000)
    ap.add_argument("--clock-tol", type=int, default=60, help="MHz the median busy clock of the timed half may differ from the cap")
    ap.add_argument("--prof-dir", default=None)
    ap.add_argument("--verify", action="store_true", help="check each point against the CPU instead of timing it (us = normalized error)")
    ap.add_argument("--verify-tol", type=float, default=5e-3)
    ap.add_argument("--att", action="store_true", help="also one short run under rocprofv3 advanced thread trace per point")
    ap.add_argument("--att-cu", type=int, default=1)
    a = ap.parse_args()
    cases = [{k: (v if k == "sol" else int(v)) for k, v in r.items() if v not in ("", None)} for r in csv.DictReader(open(a.shapes))]
    i, n = (int(x) for x in a.chunk.split("/"))
    cases = cases[i::n]
    holder = pin(a.mhz, a.pin_mode) if a.mhz else None
    clock = Clock(a.clock_interval)
    clock.start()
    host = socket.gethostname()
    fields = ["M", "N", "K", "group", "lda", "act", "status", "us", "us_mean", "us_min", "us_p90", "us_first", "calls", "wall_s", "tflops", "us_host",
              "grid", "rep", "clk_min", "clk_med", "clk_max", "clk_n", "clk_busy", "mhz", "host", "solution", "error", "series", "att_files", "att"]
    try:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for j, c in enumerate(cases):
                lda, cmd = bench_cmd(c, a)
                for idx, _name in solutions(cmd, a, c):
                    for grid in a.grids:
                        for rep in range(a.reps):
                            r = verify_one(cmd, idx, grid, a) if a.verify else time_one(c, cmd, idx, grid, a, clock)
                            # M = rows, N = tokens (hipBLASLt's own m, n); group is unused (fleet key)
                            w.writerow(dict(M=c["rows"], N=c["tokens"], K=c["K"], group=0, lda=lda, act=a.act, rep=rep,
                                            mhz=a.mhz, host=host, **r))
                            f.flush()
                print(f"[{j + 1}/{len(cases)}] {c['rows']}x{c['tokens']}x{c['K']} done", flush=True)
    finally:
        clock.stop.set()
        if holder:
            holder.stdin.close()
            try:
                holder.wait(30)
            except subprocess.TimeoutExpired:
                holder.kill()


if __name__ == "__main__":
    main()
