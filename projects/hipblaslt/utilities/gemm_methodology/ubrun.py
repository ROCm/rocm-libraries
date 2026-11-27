#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ubrun.py: run the hardware micro-benchmarks of ubgen.py at a capped GPU clock.

Fleet runner (fleet-hipblaslt ships it as bench_shapes.py; the "shapes" file is ubgen.py's JSON).
Each kernel is a one-wave workgroup loop. For each kernel and each number of workgroups G it is
launched through HIP (ctypes) at N and at 2N loop iterations, repeatedly for --point-s seconds
each; the time of one loop iteration is (median T(2N) - median T(N)) / N, which removes the
launch and set-up time. Times are host times around launch + synchronize (launches are sized to
about --target-ms, so the host overhead cancels in the difference).

Output row: bench, G, N, us at N and 2N, ns per iteration, and the clock samples."""
import argparse
import base64
import csv
import ctypes
import glob
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time

TOOL = "/usr/local/sbin/gpu-freq-scoped"
BUF_BYTES = 6 << 30


class Clock(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.interval, self.samples, self.stop = interval, [], threading.Event()
        f = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"))
        self.freq = f[0] if f else None
        self.busy = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(self.freq))), "gpu_busy_percent") if f else None

    def run(self):
        while self.freq and not self.stop.is_set():
            try:
                self.samples.append((time.time(), int(open(self.freq).read()) // 1_000_000, int(open(self.busy).read())))
            except (OSError, ValueError):
                pass
            self.stop.wait(self.interval)

    def window(self, t0, t1):
        w = [m for t, m, b in self.samples if t0 <= t <= t1]
        return (min(w), int(statistics.median(w)), max(w)) if w else ("", "", "")


def pin(mhz, mode="cap"):
    if not os.access(TOOL, os.X_OK):
        sys.exit(f"ubrun: {TOOL} is missing on {socket.gethostname()}")
    h = subprocess.Popen([TOOL, "run", str(mhz)] + (["--cap"] if mode == "cap" else []) + ["--", "cat"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    time.sleep(2.0)
    if h.poll() is not None:
        sys.exit(f"ubrun: {TOOL} run {mhz} --cap exited at once: {h.stdout.read().strip()}")
    return h


class Hip:
    def __init__(self):
        cands = [c for d in os.environ.get("LD_LIBRARY_PATH", "").split(":") if d for c in sorted(glob.glob(os.path.join(d, "libamdhip64.so*")))]
        self.l = ctypes.CDLL(cands[0] if cands else "libamdhip64.so")
        self.check(self.l.hipInit(0), "hipInit")
        self.buf = ctypes.c_void_p()
        self.check(self.l.hipMalloc(ctypes.byref(self.buf), ctypes.c_size_t(BUF_BYTES)), "hipMalloc")
        self.check(self.l.hipMemset(self.buf, 0, ctypes.c_size_t(BUF_BYTES)), "hipMemset")
        self.l.hipDeviceSynchronize()

    @staticmethod
    def check(rc, what):
        if rc:
            raise RuntimeError(f"{what} failed: {rc}")

    def load(self, image, name):
        self._img = ctypes.create_string_buffer(image, len(image))
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        self.check(self.l.hipModuleLoadData(ctypes.byref(mod), self._img), "hipModuleLoadData")
        self.check(self.l.hipModuleGetFunction(ctypes.byref(fn), mod, name.encode()), "hipModuleGetFunction")
        return mod, fn

    def unload(self, mod):
        self.l.hipModuleUnload(mod)

    def launch(self, fn, grid, iters, stride, waves=1, base=0):
        a0, a1, a2 = ctypes.c_uint64(self.buf.value + base), ctypes.c_uint32(iters), ctypes.c_uint32(stride)
        params = (ctypes.c_void_p * 3)(ctypes.cast(ctypes.byref(a0), ctypes.c_void_p), ctypes.cast(ctypes.byref(a1), ctypes.c_void_p),
                                       ctypes.cast(ctypes.byref(a2), ctypes.c_void_p))
        t0 = time.perf_counter()
        rc = self.l.hipModuleLaunchKernel(fn, grid, 1, 1, 32 * waves, 1, 1, 0, None, params, None)
        self.l.hipDeviceSynchronize()
        t1 = time.perf_counter()
        self.check(rc, "hipModuleLaunchKernel")
        return (t1 - t0) * 1e6


def sized(b, grid, iters):
    """(iters, stride) so that the regions of all workgroups fit the buffer."""
    if b.get("region"):  # fixed region per workgroup, any number of iterations
        return iters, b["region"]
    bpi = b.get("bytes_per_iter", 0)
    if not bpi:
        return iters, 4096
    cap = (BUF_BYTES - (1 << 20)) // grid // bpi
    iters = max(1, min(iters, cap // 2))  # the 2N run must fit too
    return iters, min(2 * iters * bpi, (1 << 32) - 4096)


def point(hip, fn, b, grid, a):
    wv = b.get("waves", 1)
    if b.get("fixed_iters"):  # absolute time of a launch at a fixed iteration count (no differencing)
        n, ts, t0 = b["fixed_iters"], [], time.time()
        stride = b["region"] if b.get("region") else 32 * b["lane_stride"] if b.get("lane_stride") else 4096
        step = (b["rotate"] if b.get("rotate", 0) > 1 else max(4 << 20, -(-2 * grid * stride // (4 << 20)) * (4 << 20))) if b.get("rotate") else 0   # a new region per launch
        while time.time() - t0 < a.point_s or len(ts) < 200:
            ts.append(hip.launch(fn, grid, n, stride, wv, base=(len(ts) * step) % (BUF_BYTES - (64 << 20)) if step else 0))
        ts = sorted(ts[len(ts) // 2:])
        return n, stride, {1: (statistics.median(ts), len(ts)), 2: (ts[0], len(ts))}
    # calibrate N for about target-ms per launch
    n = 64
    while True:
        n1, stride = sized(b, grid, n)
        t = min(hip.launch(fn, grid, n1, stride, wv) for _ in range(3))
        if t >= a.target_ms * 1000 / 4 or n1 < n or n >= 1 << 28:
            break
        n *= 4
    n, stride = sized(b, grid, int(max(16, n1 * a.target_ms * 1000 / max(t, 1.0))))
    res = {}
    for mult in (1, 2):
        ts, t0 = [], time.time()
        while time.time() - t0 < a.point_s or len(ts) < 8:
            ts.append(hip.launch(fn, grid, n * mult, stride, wv))
        res[mult] = statistics.median(ts[len(ts) // 2:]), len(ts)
    return n, stride, res


def att_run(a, name, grid):
    """One short run of a bench under rocprofv3 advanced thread trace: gzip + base64 of the largest code.json."""
    import gzip, shutil, tempfile
    prof = tempfile.mkdtemp(prefix="ub_att_")
    rp = shutil.which("rocprofv3") or "rocprofv3"
    lib = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(rp))), "lib")
    q = subprocess.run([rp, "--att", "--att-library-path", lib, "--att-target-cu", "1", "--kernel-include-regex", "ub_", "--att-consecutive-kernels", "1",
                        "-d", prof, "-o", "att", "--", sys.executable, os.path.abspath(__file__), "--shapes", a.shapes, "--out", os.devnull,
                        "--att-child", f"{name}:{grid}", "--att-iters", str(a.att_iters), "--mhz", "0"], capture_output=True, text=True)
    codes = [f for f in glob.glob(os.path.join(prof, "**", "code.json"), recursive=True)]
    blob = base64.b64encode(gzip.compress(open(max(codes, key=os.path.getsize), "rb").read())).decode() if codes else ""
    err = "" if codes else (q.stdout + q.stderr)[-400:].replace("\n", " | ")
    shutil.rmtree(prof, ignore_errors=True)
    return blob, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bench", default="")
    ap.add_argument("--lock", default="")
    ap.add_argument("--act", default="bf16")
    ap.add_argument("--zp", action="store_true")
    ap.add_argument("--encoding", default="signed")
    ap.add_argument("--chunk", default="0/1")
    ap.add_argument("--pin-mode", choices=["cap", "soft"], default="soft", help="cap: --cap (maximum only); soft: the tool's default (soft minimum = maximum)")
    ap.add_argument("--mhz", type=int, default=2100)
    ap.add_argument("--grids", type=int, nargs="+", default=[1, 20, 40, 80, 160, 320, 640])
    ap.add_argument("--target-ms", type=float, default=30.0)
    ap.add_argument("--point-s", type=float, default=1.5)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--att", action="store_true", help="also one short run of every point under rocprofv3 advanced thread trace")
    ap.add_argument("--att-iters", type=int, default=2000)
    ap.add_argument("--att-child", default="", help="internal: <bench>:<grid>, launch it three times and exit")
    a = ap.parse_args()
    spec = json.load(open(a.shapes))
    if a.att_child:
        nm, g = a.att_child.rsplit(":", 1)
        b = [x for x in spec["benches"] if x["name"] == nm][0]
        hip = Hip()
        mod, fn = hip.load(base64.b64decode(b["co"]), b["kernel"])
        n, stride = sized(b, int(g), b.get("fixed_iters") or a.att_iters)
        if b.get("fixed_iters"):
            stride = b["region"] if b.get("region") else 32 * b["lane_stride"] if b.get("lane_stride") else 4096
        for _ in range(3):
            hip.launch(fn, int(g), n, stride, b.get("waves", 1))
        return
    benches = [b for b in spec["benches"] if not a.only or any(x in b["name"] for x in a.only)]
    i, n = (int(x) for x in a.chunk.split("/"))
    benches = benches[i::n]
    holder = pin(a.mhz, a.pin_mode) if a.mhz else None
    clock = Clock()
    clock.start()
    host = socket.gethostname()
    fields = ["M", "N", "K", "group", "lda", "status", "bench", "grid", "iters", "stride", "us_n", "us_2n", "launches", "ns_iter", "us", "tflops",
              "clk_min", "clk_med", "clk_max", "mhz", "host", "counts", "error", "solution", "att"]
    try:
        hip = Hip()
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for j, b in enumerate(benches):
                mod, fn = hip.load(base64.b64decode(b["co"]), b["kernel"])
                for g in b.get("grids") or a.grids:
                    t0 = time.time()
                    row = dict(M=j, N=g, K=0, group=0, lda=0, bench=b["name"], grid=g, mhz=a.mhz, host=host,
                               counts=json.dumps(b["counts"]), solution=b["name"])
                    try:
                        n_it, stride, res = point(hip, fn, b, g, a)
                        ns = 0.0 if b.get("fixed_iters") else (res[2][0] - res[1][0]) * 1000.0 / n_it
                        cmin, cmed, cmax = clock.window(t0, time.time())
                        row.update(status="ok", iters=n_it, stride=stride, us_n=round(res[1][0], 2), us_2n=round(res[2][0], 2),
                                   launches=res[1][1] + res[2][1], ns_iter=round(ns, 4), us=round(res[1][0], 2), tflops=0,
                                   clk_min=cmin, clk_med=cmed, clk_max=cmax)
                    except RuntimeError as e:
                        row.update(status="fail", error=str(e)[:200])
                    if a.att and row.get("status") == "ok":
                        row["att"], err = att_run(a, b["name"], g)
                        if err:
                            row["error"] = err
                    w.writerow(row)
                    f.flush()
                hip.unload(mod)
                print(f"[{j + 1}/{len(benches)}] {b['name']} done", flush=True)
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
