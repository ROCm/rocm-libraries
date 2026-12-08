#!/usr/bin/env python3
"""Print the HIP index of the first partition pair whose two partitions both stayed idle.

Partitioned hosts (two partitions per physical GPU): samples `amd-smi process` SAMPLES times,
INTERVAL s apart, and takes the first pair of PAIRS (default 6,7 0,1 2,3 4,5) where neither
partition had a process with cu_occupancy > 0 in any sample. Prints the pair's first HIP index
on stdout; the log goes to stderr. Exit 1 if no pair is free.

usage: pick_gpu.py [--pairs "6,7 0,1 2,3 4,5"] [--samples 6] [--interval 10]
"""
import argparse
import subprocess
import sys
import time


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def amdsmi(args):
    r = subprocess.run(["timeout", "30", "amd-smi"] + args, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"amd-smi {' '.join(args)} failed or timed out")
    return r.stdout


def hip_index_map():
    """amd-smi GPU id -> HIP device index, matched on PCI bus id."""
    bdf_of = {}
    for line in amdsmi(["list", "--csv"]).splitlines()[1:]:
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


def busy_sample(gmap):
    """HIP indices where a process is computing (cu_occupancy > 0) in one sample."""
    lines = amdsmi(["process", "--csv"]).splitlines()
    if not lines:
        return {}
    head = [h.strip() for h in lines[0].split(",")]
    col = {h: i for i, h in enumerate(head)}
    busy = {}
    if "pid" not in col or "gpu" not in col:
        return busy
    for line in lines[1:]:
        f = [x.strip() for x in line.split(",")]
        if len(f) < len(head) or not f[col["pid"]].isdigit() or f[col["gpu"]] not in gmap:
            continue
        occ = f[col["cu_occupancy"]] if "cu_occupancy" in col else "1"
        if not occ.isdigit() or int(occ) > 0:
            name = f[col["name"]].split("/")[-1] if "name" in col else "?"
            busy.setdefault(gmap[f[col["gpu"]]], set()).add(f"pid {f[col['pid']]} {name}")
    return busy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="6,7 0,1 2,3 4,5")
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--interval", type=float, default=10.0)
    o = ap.parse_args()
    gmap = hip_index_map()
    if not gmap:
        log("pick_gpu: could not map amd-smi GPUs to HIP indices; pass a GPU index instead")
        return 1
    busy = {}
    log(f"pick_gpu: {o.samples} samples, {o.interval:g} s apart ...")
    for s in range(o.samples):
        for i, who in busy_sample(gmap).items():
            busy.setdefault(i, set()).update(who)
        if s + 1 < o.samples:
            time.sleep(o.interval)
    pairs = [tuple(int(x) for x in p.split(",")) for p in o.pairs.split()]
    for p in pairs:
        log(f"  pair {p}: " + ", ".join(
            f"HIP {i} " + (f"busy ({'; '.join(sorted(busy[i]))})" if i in busy else "free")
            for i in p))
    for p in pairs:
        if all(i in gmap.values() and i not in busy for i in p):
            log(f"pick_gpu: pair {p} free, running on HIP {p[0]}")
            print(p[0])
            return 0
    log("pick_gpu: no free pair")
    return 1


if __name__ == "__main__":
    sys.exit(main())
