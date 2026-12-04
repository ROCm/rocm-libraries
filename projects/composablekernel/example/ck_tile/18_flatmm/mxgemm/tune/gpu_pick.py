#!/usr/bin/env python3
"""Picks a fully free GPU partition pair on a partitioned host (two partitions per physical GPU).

As a CLI: prints the HIP index to use (the pair's first partition) on stdout, the reasoning on
stderr, so `export HIP_VISIBLE_DEVICES=$(python3 gpu_pick.py)` works. Exit 1 if no pair is free.

    python3 gpu_pick.py [--pairs "6,7 0,1 2,3 4,5"] [--samples 6] [--interval 10] [--allow-single]

Busy = another process with cu_occupancy > 0 in any `amd-smi process` sample; a process that only
holds memory does not count. HIP indices are matched to amd-smi GPU ids by PCI bus id. No rocm-smi
needed.
"""
import argparse
import subprocess
import sys
import time

PAIRS = "6,7 0,1 2,3 4,5"


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def _amdsmi(args):
    r = subprocess.run(["timeout", "30", "amd-smi"] + args, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"amd-smi {' '.join(args)} failed or timed out")
    return r.stdout


def hip_index_map():
    """amd-smi GPU id -> HIP device index, matched on PCI bus id. The HIP query runs in its own
    short-lived process, before any sampling, so its context is never mistaken for a job."""
    bdf_of = {}
    for line in _amdsmi(["list", "--csv"]).splitlines()[1:]:
        f = line.split(",")
        if len(f) >= 2 and f[0].strip().isdigit():
            bdf_of[f[0].strip()] = f[1].strip().lower()
    code = ("import ctypes,sys\nh=ctypes.CDLL('/opt/rocm/lib/libamdhip64.so')\n"
            "for i in range(int(sys.argv[1])):\n b=ctypes.create_string_buffer(64)\n"
            " h.hipDeviceGetPCIBusId(b,64,i)\n print(i,b.value.decode().lower())\n")
    r = subprocess.run(["timeout", "60", sys.executable, "-c", code, str(len(bdf_of))],
                       capture_output=True, text=True)
    hip_of_bdf = {}
    for line in r.stdout.splitlines():
        i, b = line.split()
        hip_of_bdf[b] = int(i)
    return {g: hip_of_bdf[b] for g, b in bdf_of.items() if b in hip_of_bdf}


def busy_sample(gmap, own_pid=None, detail=None):
    """HIP indices where another process is computing right now (one amd-smi process sample)."""
    lines = _amdsmi(["process", "--csv"]).splitlines()
    if not lines:
        return set()
    head = [h.strip() for h in lines[0].split(",")]
    col = {h: i for i, h in enumerate(head)}
    busy = set()
    if "pid" not in col or "gpu" not in col:
        return busy  # no process running: amd-smi then prints just "gpu,process_info"
    for line in lines[1:]:
        f = [x.strip() for x in line.split(",")]
        if len(f) < len(head) or not f[col["pid"]].isdigit() or f[col["gpu"]] not in gmap:
            continue
        if own_pid is not None and int(f[col["pid"]]) == own_pid:
            continue
        occ = f[col["cu_occupancy"]] if "cu_occupancy" in col else "1"
        if not occ.isdigit() or int(occ) > 0:
            busy.add(gmap[f[col["gpu"]]])
            if detail is not None:
                detail.append(f"HIP {gmap[f[col['gpu']]]} pid {f[col['pid']]} "
                              f"{f[col['name']].split('/')[-1] if 'name' in col else '?'} cu_occ {occ}")
    return busy


def pick(pairs=PAIRS, samples=6, interval=10.0, allow_single=False):
    """(HIP index, pair, gmap, single): the first pair whose partitions both stayed idle."""
    gmap = hip_index_map()
    if not gmap:
        raise SystemExit("could not map amd-smi GPUs to HIP indices")
    busy = {}
    log(f"sampling amd-smi {samples} times, {interval:g} s apart ...")
    for s in range(samples):
        for i in busy_sample(gmap):
            busy[i] = busy.get(i, 0) + 1
        if s + 1 < samples:
            time.sleep(interval)
    plist = [tuple(int(x) for x in p.split(",")) for p in pairs.split()]
    for p in plist:
        log(f"  pair {p}: " + ", ".join(f"HIP {i} " + (f"busy ({busy[i]} samples)" if i in busy else "free")
                                         for i in p))
    for p in plist:
        if all(i in gmap.values() and i not in busy for i in p):
            log(f"pair {p} free: using HIP {p[0]}")
            return p[0], p, gmap, False
    if allow_single:
        for p in plist:
            for i in p:
                if i in gmap.values() and i not in busy:
                    log(f"no free pair; SINGLE partition HIP {i} (quick checks only)")
                    return i, (i,), gmap, True
    raise SystemExit("no free pair" + ("" if allow_single else " (--allow-single takes one partition)"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=PAIRS)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--allow-single", action="store_true")
    o = ap.parse_args()
    try:
        gpu, _, _, _ = pick(o.pairs, o.samples, o.interval, o.allow_single)
    except SystemExit as e:
        log(str(e))
        sys.exit(1)
    print(gpu)


if __name__ == "__main__":
    main()
