# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""asmlab replay CLI.

Variant spec:  LABEL=CAPDIR[:CODE][+neg][@reused]
  CAPDIR  capture directory (capture.sh output)
  CODE    optional replacement: an edited .s (assembled with clang/ld.lld, cached) or a
          .hsaco/.co; default is the captured code object, unmodified
  +neg    built-in negative control (weight-scale bytes shifted by one); must FAIL
  @reused per-call temporaries of the production path (FlyDSL split-K partials) use one
          persistent buffer instead of a per-call allocation (default: per call, as production)

Modes:
  check  strict correctness (slot 0 eager + every rotated slot), bitwise determinism over
         --repeat launches, bitwise comparison with the production output of the capture
  time   check, then the accepted graph timer (S rotating slots >= 400 MiB, 2 traversals per
         graph, 5 warm-ups, --num samples x 5 replays; passes alternate forward/reverse
         variant order) for every passing variant; JSON with --out
  once   eager launches for profilers: --iters launches cycling over the rotating slots

--real hipbmm[:SOL] / --real flydsl adds the production API call on the same data (needs the
vLLM/AITER imports; the hipBLASLt build is the one mapped via ASMLAB_LIB).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import torch

import fixture
import lab


def parse_variant(spec: str, caps: dict, nslots: int, asm_flags) -> lab.Variant:
    label, rest = spec.split("=", 1)
    temps = "percall"
    if rest.endswith("@reused"):
        rest, temps = rest[:-7], "reused"
    neg = None
    if rest.endswith("+neg"):
        rest, neg = rest[:-4], "scale"
    capdir, _, code = rest.partition(":")
    if capdir not in caps:
        caps[capdir] = lab.Capture(capdir)
    v = lab.Variant(label, caps[capdir], code or None, neg, nslots, asm_flags)
    v.temps = temps
    return v


def check_variant(v, ref, golden, repeat: int) -> dict:
    outs = [v.launch(0)]
    torch.cuda.synchronize()
    res = fixture.strict_check(outs[0], ref)
    for i in range(1, len(v.slots)):
        r = fixture.strict_check(v.launch(i), ref)
        if not r["ok"]:
            res.update(ok=False, failing_slot=i, slot_result=r)
            break
    for _ in range(repeat - 1):
        outs.append(v.launch(0))
    torch.cuda.synchronize()
    bits = [o.contiguous().view(torch.int16) for o in outs]
    res["deterministic"] = all(torch.equal(bits[0], b) for b in bits[1:])
    res["repeat"] = repeat
    res["bitwise_equal_capture"] = bool(torch.equal(bits[0], golden.contiguous().view(torch.int16)))
    res["out_sha256"] = hashlib.sha256(bits[0].cpu().numpy().tobytes()).hexdigest()[:16]
    return res


def graph_timer(functions, validators, num: int, passes: int, warmups: int = 5, replays: int = 5):
    """coda_benchmark.runner.run_graph_benchmarks with per-variant validators and
    `passes` alternating-order passes (2 = the accepted forward + reverse)."""
    graphs, outputs = {}, {}
    for name, calls in functions.items():
        for call in calls:
            validators[name](call())
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[name] = [call() for _ in range(2) for call in calls]
        graphs[name] = graph
        graph.replay()
        torch.cuda.synchronize()
        for output in outputs[name]:
            validators[name](output)
    result = []
    names = list(functions)
    for p in range(passes):
        order = names if p % 2 == 0 else names[::-1]
        samples = {}
        for name in order:
            graph = graphs[name]
            for _ in range(warmups):
                graph.replay()
            events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(num)]
            for start, end in events:
                start.record()
                for _ in range(replays):
                    graph.replay()
                end.record()
                end.synchronize()
            samples[name] = [s.elapsed_time(e) / (replays * 2 * len(functions[name])) for s, e in events]
        result.append(samples)
    return result


def summarize(passes):
    out = {}
    for name in passes[0]:
        med = [statistics.median(p[name]) * 1000 for p in passes]
        out[name] = {"median_us": statistics.median(med), "pass_median_us": med,
                     "order_spread_pct": (max(med) / min(med) - 1) * 100}
    return out


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("check", "time", "once"))
    p.add_argument("variants", nargs="*")
    p.add_argument("--real", action="append", default=[], help="hipbmm[:SOL] or flydsl")
    p.add_argument("--data", default="probe", help="fixture data for --real (match the captures)")
    p.add_argument("--quick", action="store_true", help="num 10, 2 passes, 400 MiB rotation kept")
    p.add_argument("--num", type=int, default=30)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--slots", type=int, default=0, help="rotating weight slots (default >= 400 MiB)")
    p.add_argument("--repeat", type=int, default=20, help="check: launches for the determinism check")
    p.add_argument("--iters", type=int, default=8, help="once: launches per variant")
    p.add_argument("--bind-real", action="store_true",
                   help="diagnostic: replay variants read the first --real fixture's X/SX/W/SW")
    p.add_argument("--asm-flag", action="append", default=[])
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.quick:
        a.num = 10
    nslots = a.slots or fixture.slots()
    if a.mode == "check":
        nslots = a.slots or 4
    t0 = time.time()
    caps: dict = {}
    variants = [parse_variant(s, caps, nslots, tuple(a.asm_flag)) for s in a.variants]
    record = {"mode": a.mode, "argv": sys.argv, "slots": nslots, "variants": {}, "check": {}}
    functions, validators = {}, {}
    if a.mode == "once":  # profiler launches first (back-to-back, rotating), checks afterwards
        for v in variants:
            for i in range(a.iters):
                v.launch(i % len(v.slots))
            torch.cuda.synchronize()
    for v in variants:
        record["variants"][v.label] = v.info()
        res = check_variant(v, v.cap.ref, v.cap.golden, a.repeat if a.mode == "check" else 3)
        record["check"][v.label] = res
        status = "PASS" if res["ok"] else "FAIL"
        print(f"{v.label:24s} {status} rel_l2 {res['rel_l2']:.3g} bad {res['bad_elems']} "
              f"max_err/bound {res['max_err_over_bound']:.3g} det {res['deterministic']} "
              f"=capture {res['bitwise_equal_capture']} out {res['out_sha256']}", flush=True)
        if res["ok"]:
            functions[v.label] = v.calls()
            ref = v.cap.ref
            validators[v.label] = (lambda r: (lambda o: _assert(fixture.strict_check(o, r))))(ref)
    if a.real:
        fixture.setup_environment()
        for spec in a.real:
            backend, _, sol = spec.partition(":")
            calls, roles_fn, ref, info = fixture.build(backend, a.data, nslots, int(sol or -1))
            if a.bind_real:
                for v in variants:
                    v.bind(roles_fn, nslots)
                a.bind_real = False
            label = f"real-{backend}" + (f":{sol}" if sol else "")
            out = calls[0]()
            torch.cuda.synchronize()
            res = fixture.strict_check(out, ref)
            record["check"][label] = res
            record["variants"][label] = info
            print(f"{label:24s} {'PASS' if res['ok'] else 'FAIL'} rel_l2 {res['rel_l2']:.3g}", flush=True)
            if res["ok"]:
                functions[label] = calls
                validators[label] = (lambda r: (lambda o: _assert(fixture.strict_check(o, r))))(ref)
        from coda_benchmark.runner import _mapped_hipblaslt_library
        lib = _mapped_hipblaslt_library()
        record["hipblaslt"] = {"path": str(lib), "sha256": lab.sha256(lib)}
    if a.mode == "once":
        for name, calls in [(k, c) for k, c in functions.items() if k.startswith("real-")]:
            for i in range(a.iters):
                calls[i % len(calls)]()
            torch.cuda.synchronize()
        print("once done", flush=True)
    elif a.mode == "time" and functions:
        passes = graph_timer(functions, validators, a.num, a.passes)
        record["summary"] = summarize(passes)
        record["samples_ms"] = passes
        for name, s in record["summary"].items():
            print(f"{name:24s} {s['median_us']:7.2f} us  passes "
                  + " ".join(f"{m:.2f}" for m in s["pass_median_us"])
                  + f"  spread {s['order_spread_pct']:.2f}%", flush=True)
    record["seconds"] = time.time() - t0
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(record, indent=1, default=str) + "\n")
    print(f"done in {record['seconds']:.1f} s", flush=True)


def _assert(res):
    assert res["ok"], res


if __name__ == "__main__":
    main()
