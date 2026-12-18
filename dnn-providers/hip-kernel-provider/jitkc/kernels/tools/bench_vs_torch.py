#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Times jitkc convolution kernels against PyTorch (MIOpen conv) in ONE process,
on the same stream, same random tensors, interleaved, with alternating order.

  python bench_vs_torch.py conv --build BUILD [--dtype f16] [--shapes substr] [--cfg FILE] [--cand TAG:k=v ...]

Run with a Python that imports a ROCm torch, under flock /tmp/jitkc-gpu.lock.

How a jitkc kernel is launched: `jitkc compile` writes <out>.co and <out>.json (amdhsa
metadata with the kernarg layout); the code object is loaded with hipModuleLoadData from torch's own
HIP runtime (ctypes) and launched with hipModuleLaunchKernel on torch's current stream, so torch
events time both sides identically.

Timing protocol: a ~300 ms burn-in over all sides, then per side and round: device sync, idle `--idle-ms` (the iGPU boosts after idle and
throttles within ~10 ms), warm-up launches for >= `--warm-ms`, then `--reps` x (launches for >= `--time-ms`)
between torch.cuda events; the round's sample is the median rep. `--rounds` rounds alternate the
order (torch first, jitkc first, ...). Reported: median over rounds, [min, max], and the median of the
per-round paired ratios (each round's two sides run back to back, so they share the machine state).
Conv: torch.backends.cudnn (MIOpen) enabled with benchmark=True. PyTorch hands channels_last tensors to
MIOpen as NHWC only with PYTORCH_MIOPEN_SUGGEST_NHWC=1 in the environment; without it torch makes x
contiguous (NCHW) and MIOpen runs NCHW (output NCHW). Each row prints which one ran (miopen-nhwc/-nchw).
Rest of the conv protocol: (MIOpen Find picks its best solver
on the first call, outside timing); x and w channels_last; jitkc's catalog configs are timed
once each (one round) and the best is then timed interleaved against torch.
"""
import argparse
import ctypes
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools")
)
import jitkc_ctypes  # noqa: E402

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
K = os.path.dirname(HERE)  # the kernel tree
# Kernels it times: this tree's, and the ports beside it (the default conv kernel is a hip-kernel-provider port).
ROOTS = [K, os.path.join(os.path.dirname(K), "ported")]


def descriptor(name):
    """<name>.jitkcd.json anywhere under the kernel trees."""
    for root in ROOTS:
        for d, _, files in os.walk(root):
            if name + ".jitkcd.json" in files:
                return os.path.join(d, name + ".jitkcd.json")
    sys.exit("no %s.jitkcd.json under %s" % (name, " or ".join(ROOTS)))


# ---------------------------------------------------------------------------- HIP module launch
_hip = None


def hip():
    global _hip
    if _hip is None:
        torch.zeros(1, device="cuda")  # initialise torch's runtime first
        path = None
        for line in open("/proc/self/maps"):
            if "libamdhip64.so" in line:
                path = line.split()[-1]
                break
        _hip = ctypes.CDLL(path)
    return _hip


def hip_ok(rc, what):
    if rc != 0:
        raise RuntimeError("%s failed: hipError %d" % (what, rc))


class Kernel:
    """A compiled jitkc variant: code object + kernarg layout."""

    def __init__(self, build, desc, knobs, target="gfx1151", out=None):
        self.knobs = dict(knobs)
        out = out or os.path.join(
            tempfile.gettempdir(),
            "jitkc-bench-%d-%s"
            % (os.getpid(), abs(hash((desc, tuple(sorted(knobs.items())))))),
        )
        kv = json.dumps(knobs)
        r = subprocess.run(
            [
                jitkc_ctypes.jitkc_path(build),
                "compile",
                desc,
                "--target",
                target,
                "--knobs",
                kv,
                "-o",
                out,
            ],
            capture_output=True,
            text=True,
        )
        info = json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}
        if r.returncode != 0 or not info.get("ok"):
            raise RuntimeError(
                "jitkc compile failed for %s %s: %s %s"
                % (desc, kv, r.stdout[-400:], r.stderr[-400:])
            )
        self.info = info
        self.meta = json.load(open(out + ".json"))["amdhsa"]
        self.name = self.meta[".name"]
        code = open(out + ".co", "rb").read()
        h = hip()
        self._code = ctypes.create_string_buffer(code, len(code))
        self.mod = ctypes.c_void_p()
        hip_ok(
            h.hipModuleLoadData(ctypes.byref(self.mod), self._code), "hipModuleLoadData"
        )
        self.fn = ctypes.c_void_p()
        hip_ok(
            h.hipModuleGetFunction(ctypes.byref(self.fn), self.mod, self.name.encode()),
            "hipModuleGetFunction",
        )
        self.size = self.meta[".kernarg_segment_size"]
        self.lds = self.meta[".group_segment_fixed_size"]

    def bind(self, args, grid, block):
        """Packs the kernargs once (tensors -> data_ptr) and returns a zero-argument launcher."""
        buf = ctypes.create_string_buffer(max(self.size, 8))
        for a in self.meta[".args"]:
            kind, off, sz, name = (
                a[".value_kind"],
                a[".offset"],
                a[".size"],
                a.get(".name"),
            )
            if kind == "global_buffer":
                v = args[name]
                ctypes.c_uint64.from_buffer(buf, off).value = (
                    v.data_ptr() if hasattr(v, "data_ptr") else int(v)
                )
            elif kind == "by_value":
                if sz == 4:
                    ctypes.c_int32.from_buffer(buf, off).value = int(args[name])
                elif sz == 8:
                    ctypes.c_int64.from_buffer(buf, off).value = int(args[name])
                else:
                    raise RuntimeError("unsupported arg size %d for %s" % (sz, name))
            elif kind.startswith("hidden"):
                pass  # zero
            else:
                raise RuntimeError("unsupported arg kind " + kind)
        size = ctypes.c_size_t(self.size)
        extra = (ctypes.c_void_p * 5)(
            1,
            ctypes.cast(buf, ctypes.c_void_p),
            2,
            ctypes.cast(ctypes.pointer(size), ctypes.c_void_p),
            3,
        )
        keep = (buf, size, extra)
        h, fn = hip(), self.fn
        gx, gy, gz = (list(grid) + [1, 1])[:3]
        bx = block

        def launch():
            stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
            rc = h.hipModuleLaunchKernel(
                fn, gx, gy, gz, bx, 1, 1, 0, stream, None, extra
            )
            if rc:
                raise RuntimeError("hipModuleLaunchKernel: %d" % rc)

        launch._keep = keep
        return launch


# ---------------------------------------------------------------------------- timing
def other_gpu_users():
    """Other processes holding the GPU device (WSL: /dev/dxg; Linux: /dev/kfd): unlocked GPU work
    that would share the GPU with this measurement. Reported, not prevented."""
    out = []
    me = os.getpid()
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            for fd in os.listdir("/proc/%s/fd" % pid):
                t = os.readlink("/proc/%s/fd/%s" % (pid, fd))
                if t in ("/dev/dxg", "/dev/kfd"):
                    cmd = (
                        open("/proc/%s/cmdline" % pid, "rb")
                        .read()
                        .split(b"\0")[0]
                        .decode(errors="replace")
                    )
                    out.append("%s:%s" % (pid, os.path.basename(cmd)))
                    break
        except OSError:
            pass
    return out


def report_contention(when):
    o = other_gpu_users()
    if o:
        print("  WARNING: GPU shared with %s (%s)" % (", ".join(o), when))


def time_side(fn, idle_ms, warm_ms, time_ms, reps):
    torch.cuda.synchronize()
    time.sleep(idle_ms / 1000.0)
    # Estimate the launch time from one call, then size warm-up and timed batches by wall time.
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    fn()
    e1.record()
    e1.synchronize()
    one = max(e0.elapsed_time(e1), 0.005)
    for _ in range(max(2, int(warm_ms / one))):
        fn()
    n = max(5, int(time_ms / one))
    samples = []
    for _ in range(reps):
        e0.record()
        for _ in range(n):
            fn()
        e1.record()
        e1.synchronize()
        samples.append(e0.elapsed_time(e1) / n)
    return statistics.median(samples)


def interleave(sides, rounds, **kw):
    """sides: list of (name, fn). Returns {name: [per-round ms]}, alternating the order per round.
    Rounds during which another process held the GPU (other_gpu_users, checked before and after the
    round) are dropped when at least MIN_CLEAN clean rounds remain; up to 2 * rounds are tried.
    """
    out = {name: [] for name, _ in sides}
    dirty = {name: [] for name, _ in sides}
    # Burn-in: the first timed side after a long idle (e.g. waiting for the GPU lock) runs on boost
    # clocks the rest never see; heat the GPU first.
    for name, fn in sides:
        time_side(fn, idle_ms=0, warm_ms=BURN_MS / len(sides), time_ms=1, reps=1)
    r = 0
    seen = set()
    while len(out[sides[0][0]]) < rounds and r < 2 * rounds:
        order = sides if r % 2 == 0 else list(reversed(sides))
        users = other_gpu_users()
        got = {name: time_side(fn, **kw) for name, fn in order}
        users += other_gpu_users()
        seen.update(users)
        for name in got:
            (dirty if users else out)[name].append(got[name])
        r += 1
    clean = len(out[sides[0][0]])
    if clean < MIN_CLEAN:
        for name in out:
            out[name] += dirty[name]
        print(
            "  WARNING: only %d clean rounds; all %d rounds kept (GPU shared with %s)"
            % (clean, r, ", ".join(sorted(seen)))
        )
    elif seen:
        print(
            "  note: %d of %d rounds dropped (GPU shared with %s)"
            % (r - clean, r, ", ".join(sorted(seen)))
        )
    return out


def summ(xs):
    return statistics.median(xs), min(xs), max(xs)


def parse_knobs(text):
    out = {}
    for item in text.split(","):
        if not item:
            continue
        k, _, v = item.partition("=")
        try:
            out[k] = int(v)
        except ValueError:
            out[k] = v
    return out


def parse_cands(cands):
    """TAG[@descriptor.jitkcd.json]:k=v,k=v -> (tag, knobs, descriptor or None)."""
    res = []
    for c in cands:
        tag, _, kv = c.partition(":")
        tag, _, desc = tag.partition("@")
        res.append((tag, parse_knobs(kv), desc or None))
    return res


BURN_MS = 300
MIN_CLEAN = 3
TDT = {"f16": torch.float16, "bf16": torch.bfloat16}


# ---------------------------------------------------------------------------- conv
CONV_SHAPES = (
    [  # label N H W C K R S stride pad [G [D T]] (tests/bench/run_conv_bench.sh)
        ("rn50_3x3_c64_56", 16, 56, 56, 64, 64, 3, 3, 1, 1),
        ("rn50_1x1_c256k64_56", 16, 56, 56, 256, 64, 1, 1, 1, 0),
        ("rn50_1x1_c64k256_56", 16, 56, 56, 64, 256, 1, 1, 1, 0),
        ("rn50_3x3s2_c128_56", 16, 56, 56, 128, 128, 3, 3, 2, 1),
        ("rn50_3x3_c128_28", 16, 28, 28, 128, 128, 3, 3, 1, 1),
        ("rn50_3x3_c256_14", 16, 14, 14, 256, 256, 3, 3, 1, 1),
        ("rn50_1x1_c1024k256_14", 16, 14, 14, 1024, 256, 1, 1, 1, 0),
        ("rn50_3x3_c512_7", 16, 7, 7, 512, 512, 3, 3, 1, 1),
        ("unet_3x3_c320_64", 2, 64, 64, 320, 320, 3, 3, 1, 1),
        ("unet_3x3_c640_32", 2, 32, 32, 640, 640, 3, 3, 1, 1),
        ("unet_3x3_c1280_16", 2, 16, 16, 1280, 1280, 3, 3, 1, 1),
        ("rnx50_g32_3x3_c256_28", 16, 28, 28, 256, 256, 3, 3, 1, 1, 32),
        ("rnx50_g32_3x3_c512_14", 16, 14, 14, 512, 512, 3, 3, 1, 1, 32),
        ("r3d_3x3x3_c64_28x8", 4, 28, 28, 64, 64, 3, 3, 1, 1, 1, 8, 3),
        ("vae3d_3x3x3_c128_32x8", 1, 32, 32, 128, 128, 3, 3, 1, 1, 1, 8, 3),
    ]
)


def read_cfg(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        out.append((parts[0], parse_knobs(",".join(parts[1:]))))
    return out


def run_conv(a):
    desc = descriptor(a.kernel)
    cfgs = parse_cands(a.cand) if a.cand else [(t, k, None) for t, k in read_cfg(a.cfg)]
    dt = TDT[a.dtype]
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    print(
        "method: one process, torch stream, randn data, cudnn(MIOpen) enabled=%s benchmark=True, channels_last; "
        "jitkc: each of %d configs timed once (1 round), best re-timed interleaved with torch; idle %d ms, warm >= %d ms, "
        "%d x >= %d ms per sample, %d rounds alternating; median [min, max]"
        % (
            torch.backends.cudnn.is_available(),
            len(cfgs),
            a.idle_ms,
            a.warm_ms,
            a.reps,
            a.time_ms,
            a.rounds,
        )
    )
    kernels = {}
    for tag, kn, cdesc in cfgs:
        kn = dict(kn)
        kn["dtype"] = a.dtype
        if a.kernel == "conv_igemm_fwd" and cdesc is None:
            # the cfg's tiles are the HIP original's wmma11 tiles
            kn.setdefault("atom", "wmma")
        kernels[tag] = Kernel(a.build, cdesc or desc, kn)
    ratios = []
    rows = []
    for sh in CONV_SHAPES:
        label = sh[0]
        if a.shapes and not any(f in label for f in a.shapes.split(",")):
            continue
        N, H, W, C, K, R, S, st, pd = sh[1:10]
        G = sh[10] if len(sh) > 10 else 1
        D, T = (sh[11], sh[12]) if len(sh) > 12 else (1, 1)
        is3d = len(sh) > 12
        sd, pdd = (st, T // 2) if is3d else (1, 0)
        P = (H + 2 * pd - R) // st + 1
        Q = (W + 2 * pd - S) // st + 1
        Z = (D + 2 * pdd - T) // sd + 1
        torch.manual_seed(0)
        if is3d:
            x = torch.randn(N, C, D, H, W, device="cuda", dtype=dt).to(
                memory_format=torch.channels_last_3d
            )
            w = (torch.randn(K, C // G, T, R, S, device="cuda", dtype=dt) * 0.1).to(
                memory_format=torch.channels_last_3d
            )
            tconv = lambda: F.conv3d(
                x, w, stride=(sd, st, st), padding=(pdd, pd, pd), groups=G
            )
        else:
            x = torch.randn(N, C, H, W, device="cuda", dtype=dt).to(
                memory_format=torch.channels_last
            )
            w = (torch.randn(K, C // G, R, S, device="cuda", dtype=dt) * 0.1).to(
                memory_format=torch.channels_last
            )
            tconv = lambda: F.conv2d(x, w, stride=st, padding=pd, groups=G)
        ref = tconv()  # MIOpen Find (benchmark=True) happens here
        torch.cuda.synchronize()
        ref = tconv()
        torch.cuda.synchronize()
        # jitkc writes y channels-last (N (Z) P Q K in memory) whatever layout torch returned.
        y = torch.empty_like(
            ref, memory_format=torch.channels_last_3d if is3d else torch.channels_last
        )
        mode = (
            "nhwc"
            if ref.is_contiguous(
                memory_format=torch.channels_last_3d if is3d else torch.channels_last
            )
            else "nchw"
        )
        args = dict(
            x=x,
            w=w,
            y=y,
            N=N,
            C=C,
            D=D,
            H=H,
            W=W,
            K=K,
            G=G,
            Z=Z,
            P=P,
            Q=Q,
            T=T,
            R=R,
            S=S,
            pad_d=pdd,
            pad_h=pd,
            pad_w=pd,
            stride_d=sd,
            stride_h=st,
            stride_w=st,
            dil_d=1,
            dil_h=1,
            dil_w=1,
        )
        if a.kernel == "conv_igemm_fwd":
            args["xcds"] = 1
        M = N * Z * P * Q
        cands = []
        for tag, k in kernels.items():
            kn = k.info["knobs"]
            if k.name == "conv_fwd_group_wmma":
                # small-group block-diagonal kernel: grid (pixel tiles, channel tiles)
                if G < 2 or C != K or C // G != kn["cg"] or C % kn["bn"]:
                    continue
                grid = [math.ceil(M / kn["bm"]), C // kn["bn"], 1]
            else:
                if (C // G) % kn["vec"] or (K // G) % kn["vec"]:
                    continue
                grid = [math.ceil(M / kn["bm"]), math.ceil((K // G) / kn["bn"]), G]
            # conv_igemm_fwd names its wave grid wm x wn; the group kernel waves_m x waves_n.
            waves = kn.get("wm", kn.get("waves_m")) * kn.get("wn", kn.get("waves_n"))
            launch = k.bind(args, grid, 32 * waves)
            y.fill_(float("nan"))
            launch()
            torch.cuda.synchronize()
            err = (
                (y.float() - ref.float()).abs().max() / ref.float().abs().max()
            ).item()
            if not err < (5e-3 if a.dtype == "f16" else 3e-2) and tag not in a.nocheck:
                print("  FAIL %s %s: max rel err %g" % (label, tag, err))
                sys.exit(1)
            cands.append((tag, launch))
        # Screen: one sample per config (short), keep the best.
        scr = {
            tag: time_side(
                fn,
                idle_ms=a.idle_ms // 2,
                warm_ms=a.warm_ms // 2,
                time_ms=a.time_ms // 2,
                reps=1,
            )
            for tag, fn in cands
        }
        best = sorted(scr, key=scr.get)[: a.top]
        print(
            "  screen: "
            + "  ".join(
                "%s %.1f" % (t, scr[t] * 1e3) for t in sorted(scr, key=scr.get)[:5]
            )
        )
        sides = [("miopen", tconv)] + [(t, dict(cands)[t]) for t in best]
        res = interleave(
            sides,
            a.rounds,
            idle_ms=a.idle_ms,
            warm_ms=a.warm_ms,
            time_ms=a.time_ms,
            reps=a.reps,
        )
        if len(best) > 1:
            for t in best:
                pt = summ([m / x for m, x in zip(res["miopen"], res[t])])
                print(
                    "    %-26s %8.1f us  miopen/this paired %.3f [%.3f, %.3f]"
                    % (t, summ(res[t])[0] * 1e3, pt[0], pt[1], pt[2])
                )
        tm = summ(res["miopen"])
        bb = min(best, key=lambda t: summ(res[t])[0])
        bm_ = summ(res[bb])
        pr = summ([t / x for t, x in zip(res["miopen"], res[bb])])
        ratio = pr[
            0
        ]  # median of per-round paired ratios (adjacent runs share the machine's state)
        ratios.append(ratio)
        fl = 2.0 * M * K * (C // G) * T * R * S
        rows.append((label, a.dtype, bm_, bb, tm, ratio, fl))
        print(
            (
                "%-24s %s jitkc %8.1f us [%.1f,%.1f] (%s, %.1f TFLOP/s)  miopen-"
                + mode
                + " %8.1f us [%.1f,%.1f]  miopen/jitkc paired %.3f [%.3f, %.3f]"
            )
            % (
                label,
                a.dtype,
                bm_[0] * 1e3,
                bm_[1] * 1e3,
                bm_[2] * 1e3,
                bb,
                fl / bm_[0] / 1e9,
                tm[0] * 1e3,
                tm[1] * 1e3,
                tm[2] * 1e3,
                ratio,
                pr[1],
                pr[2],
            )
        )
        sys.stdout.flush()
    if ratios:
        print(
            "geomean miopen/jitkc = %.3f over %d shapes"
            % (math.exp(sum(map(math.log, ratios)) / len(ratios)), len(ratios))
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["conv"])
    p.add_argument("--build", required=True)
    p.add_argument("--kernel")
    p.add_argument("--dtype", default="f16")
    p.add_argument("--shapes", default="")
    p.add_argument(
        "--cfg",
        default=os.path.join(
            ROOTS[1], "hipdnn", "tests", "bench", "conv_igemm_fwd_wmma.cfg"
        ),
    )
    p.add_argument("--cand", action="append", default=[])
    p.add_argument(
        "--nocheck",
        action="append",
        default=[],
        help="candidate tag whose result is not checked (proxies)",
    )
    p.add_argument(
        "--top", type=int, default=1, help="conv: best N screened configs re-timed"
    )
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--idle-ms", type=int, default=200)
    p.add_argument("--warm-ms", type=int, default=30)
    p.add_argument("--time-ms", type=int, default=40)
    a = p.parse_args()
    if not a.kernel:
        a.kernel = "conv_igemm_fwd"
    run_conv(a)


if __name__ == "__main__":
    main()
