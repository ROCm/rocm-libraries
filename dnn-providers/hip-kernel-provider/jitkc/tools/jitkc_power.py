#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Sample socket power and graphics clock with amd-smi while a command runs (kb/gpu/cdna-profiling.md,
"Power and clock").

  jitkc_power.py [--gpu N] [--interval S] [--skip-s S] [--active-mhz M] -- <command ...>

Runs the command, polls `amd-smi metric -g N --power --clock --json` every --interval seconds, drops the first
--skip-s seconds (warm-up, compile) and the samples whose mean gfx clock is below --active-mhz (idle gaps
between launches), and prints one JSON object on stderr (last line): the median, 10th and 90th percentile of
socket power (W) and the mean gfx clock over the XCDs (MHz), the sample count, the power cap when amd-smi
reports it, and the command's exit code. The command's own stdout passes through unchanged.

The GPU index is amd-smi's: inside a slurm job that hides the other GPUs it is 0. Check with `amd-smi list`
that the BDF matches the device under test (rocminfo BDFID).
"""
import argparse
import json
import statistics
import subprocess
import sys
import threading
import time


def sample(gpu):
    out = subprocess.run(
        ["amd-smi", "metric", "-g", str(gpu), "--power", "--clock", "--json"],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    d = json.loads(out)
    g = d["gpu_data"][0] if isinstance(d, dict) else d[0]
    pw = g["power"]["socket_power"]
    pw = pw["value"] if isinstance(pw, dict) else pw
    clks = []
    for k, v in g["clock"].items():
        if (
            k.startswith("gfx_")
            and isinstance(v, dict)
            and isinstance(v.get("clk"), dict)
        ):
            clks.append(float(v["clk"]["value"]))
    return float(pw), (sum(clks) / len(clks) if clks else float("nan"))


def power_cap(gpu):
    try:
        out = subprocess.run(
            ["amd-smi", "static", "-g", str(gpu), "--limit", "--json"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
        d = json.loads(out)
        g = d["gpu_data"][0] if isinstance(d, dict) else d[0]
        lim = g.get("limit", {})
        lim = lim.get("ppt0", lim)  # MI355X: limit.ppt0.socket_power_limit
        for key in ("max_power", "socket_power_limit", "power_cap", "ppt0_power_limit"):
            v = lim.get(key)
            if isinstance(v, dict):
                return v.get("value")
            if isinstance(v, (int, float)):
                return v
    except Exception:
        pass
    return None


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, max(0, int(round(q * (len(v) - 1)))))]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--interval", type=float, default=0.1)
    p.add_argument("--skip-s", type=float, default=1.0)
    p.add_argument("--active-mhz", type=float, default=600.0)
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        p.error("no command")
    samples, stop = [], threading.Event()
    t0 = time.monotonic()

    def poll():
        while not stop.is_set():
            try:
                pw, clk = sample(a.gpu)
                samples.append((time.monotonic() - t0, pw, clk))
            except Exception:
                pass
            stop.wait(a.interval)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    rc = subprocess.call(cmd)
    stop.set()
    th.join()
    act = [s for s in samples if s[0] >= a.skip_s and s[2] >= a.active_mhz]
    rec = {
        "tool": "jitkc_power",
        "rc": rc,
        "samples": len(samples),
        "active": len(act),
        "power_cap_w": power_cap(a.gpu),
    }
    if act:
        pw = [s[1] for s in act]
        ck = [s[2] for s in act]
        rec.update(
            power_w={
                "median": statistics.median(pw),
                "p10": pct(pw, 0.1),
                "p90": pct(pw, 0.9),
            },
            gfx_mhz={
                "median": statistics.median(ck),
                "p10": pct(ck, 0.1),
                "p90": pct(ck, 0.9),
            },
        )
    print(json.dumps(rec), file=sys.stderr)
    return rc


if __name__ == "__main__":
    sys.exit(main())
