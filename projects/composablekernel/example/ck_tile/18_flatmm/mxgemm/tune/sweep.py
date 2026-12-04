#!/usr/bin/env python3
"""Times the MX MoE layer plans (atomic / per-slot x two kernels / persistent) on a set of shapes and
token counts, on one GPU (by default the first fully free partition pair, see gpu_pick.py).

    sweep.py --exe BIN --out DIR [--gpu auto|N] [--timing split|layer|cold] [--shapes ACDBFGE]
             [--tokens 1,2,4,...] [--plans A2,AP,S2,SP] [--reps N] [--extra "-max_slices=2"]

Shapes (experts, top-k, hidden, intermediate): A 128,8,2048,768  B 8,2,4096,7168
C 64,6,2048,1280  D 32,4,4096,1536  E 256,8,7168,2048 (held out)  F 16,4,2048,1024  G 64,8,4096,4096.
Default tokens: 1 to 1024 in powers of 2 (shape E: 1, 4, 16, 64, 256, 1024).

Each value: layer time per launch in microseconds (mean of --repeat launches after --warmup), the
median of --reps runs. Writes DIR/plan_sweep_fp4xfp4.log (shapes other than E) and
DIR/plan_holdout_fp4xfp4.log (E), the format score_plans.py reads, with "-" for plans not run.
A point timed while another process computed on the pair is re-timed at the end (--retries).
"""
import argparse
import fcntl
import os
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_pick  # noqa: E402

SHAPES = {"A": (128, 8, 2048, 768), "B": (8, 2, 4096, 7168), "C": (64, 6, 2048, 1280),
          "D": (32, 4, 4096, 1536), "E": (256, 8, 7168, 2048), "F": (16, 4, 2048, 1024),
          "G": (64, 8, 4096, 4096)}
TOKENS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]
TOKENS_E = [1, 4, 16, 64, 256, 1024]
PLANS = {"A2": ["-combine=atomic"], "AP": ["-combine=atomic", "-persistent=1"],
         "S2": ["-combine=per_slot"], "SP": ["-combine=per_slot", "-persistent=1"]}
ORDER = ["A2", "AP", "S2", "SP"]


def log(msg):
    print(msg, flush=True)


def time_plan(o, env, shape, tokens, plan):
    e, k, h, i = SHAPES[shape]
    cmd = [o.exe, "-gemm_kind=layer", "-mx_prec=fp4xfp4", "-validate=0", f"-warmup={o.warmup}",
           f"-repeat={o.repeat}", f"-timing={o.timing}", f"-experts={e}", f"-TopK={k}", f"-hidden={h}",
           f"-inter={i}", f"-NumTokens={tokens}"] + PLANS[plan] + o.extra.split()
    vals = []
    for _ in range(o.reps):
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        except subprocess.TimeoutExpired:
            return None
        m = re.search(r"quant\) ([0-9.e+-]+) ms, down ([0-9.e+-]+)", r.stdout + r.stderr)
        if not m or r.returncode:
            return None
        vals.append((float(m.group(1)) + float(m.group(2))) * 1000)
    return statistics.median(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", default="auto", help="HIP device index, or auto")
    ap.add_argument("--pairs", default=gpu_pick.PAIRS)
    ap.add_argument("--timing", default="layer", choices=["split", "layer", "cold"])
    ap.add_argument("--shapes", default="ACDBFGE")
    ap.add_argument("--tokens", default=None, help="comma list (default: 1..1024; E: 1,4,16,64,256,1024)")
    ap.add_argument("--plans", default="A2,AP,S2,SP")
    ap.add_argument("--reps", type=int, default=1, help="runs per point; the median is kept")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--repeat", type=int, default=100)
    ap.add_argument("--extra", default="", help="more options for every run, e.g. -max_slices=2")
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--no-pair-check", action="store_true")
    ap.add_argument("--header", default="", help="text appended to the log headers (e.g. the commit)")
    o = ap.parse_args()
    os.makedirs(o.out, exist_ok=True)
    lock = open(os.path.join(o.out, ".sweep.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another sweep.py is already running in this directory; not starting")
    lock.write(f"{os.getpid()}\n")
    lock.flush()
    if not os.path.exists(o.exe):
        sys.exit(f"{o.exe} not found")
    plans = o.plans.split(",")

    pair, gmap = None, None
    if o.gpu == "auto":
        gpu, pair, gmap, _ = gpu_pick.pick(o.pairs)
    else:
        gpu = int(o.gpu)
    env = dict(os.environ, HIP_VISIBLE_DEVICES=str(gpu))
    log(f"running on HIP {gpu}" + (f" (pair {pair})" if pair else "") + f"; timing {o.timing}, reps {o.reps}")

    def measure(s, t):
        busy = False
        if pair and not o.no_pair_check:
            why = []
            try:
                busy = bool(gpu_pick.busy_sample(gmap, os.getpid(), why) & set(pair))
            except RuntimeError:
                busy, why = True, ["amd-smi failed"]
            if busy:
                log("  pair busy: " + "; ".join(why))
        return {p: time_plan(o, env, s, t, p) for p in plans}, busy

    toks = [int(x) for x in o.tokens.split(",")] if o.tokens else None
    jobs = [(s, t) for s in o.shapes for t in (toks or (TOKENS_E if s == "E" else TOKENS))]
    results, t0 = {}, time.time()
    for n, (s, t) in enumerate(jobs, 1):
        results[(s, t)] = measure(s, t)
        vals, busy = results[(s, t)]
        log(f"[{n}/{len(jobs)} {time.time() - t0:5.0f} s] {s} {t:>4}: "
            + " ".join(f"{p} " + ("ERR" if vals[p] is None else f"{vals[p]:.1f}") for p in plans)
            + ("  [busy]" if busy else ""))
    for attempt in range(o.retries):
        redo = [k for k in jobs if results[k][1]]
        if not redo:
            break
        log(f"re-timing {len(redo)} busy point(s), attempt {attempt + 1}")
        for k in redo:
            time.sleep(30)
            results[k] = measure(*k)

    head = (f"set T atomic2 atomicP perslot2 perslotP   # fp4xfp4 timing={o.timing} warmup={o.warmup} "
            f"repeat={o.repeat} reps={o.reps} extra='{o.extra}' HIP {gpu} {o.header}\n")
    for name, keep in (("plan_sweep_fp4xfp4.log", lambda s: s != "E"), ("plan_holdout_fp4xfp4.log", lambda s: s == "E")):
        rows = [k for k in jobs if keep(k[0])]
        if not rows:
            continue
        with open(os.path.join(o.out, name), "w") as f:
            f.write(head)
            for s, t in rows:
                vals, busy = results[(s, t)]
                cells = []
                for p in ORDER:
                    v = vals.get(p, "-")
                    cells.append("-" if v == "-" else ("ERR" if v is None else f"{v:.1f}"))
                f.write(f"{s} {t} " + " ".join(cells) + ("   # busy" if busy else "") + "\n")
        log(f"wrote {os.path.join(o.out, name)}")
    nb = sum(1 for v in results.values() if v[1])
    log(f"done in {time.time() - t0:.0f} s; " + (f"{nb} point(s) still marked busy" if nb else "every point clean"))


if __name__ == "__main__":
    main()
