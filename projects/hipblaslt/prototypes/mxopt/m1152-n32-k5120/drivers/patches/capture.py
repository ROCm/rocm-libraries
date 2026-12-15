# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""asmlab capture: run one production GEMM-only call under the LD_PRELOAD shim.

Usage (inside the container, via scripts/capture.sh which sets LD_PRELOAD/ASMLAB_*):
  capture.py OUTDIR {hipbmm,flydsl} [--data probe|accepted] [--sol N]

Writes OUTDIR/{ref.pt,out.pt,roles.json,info.json}; the shim writes OUTDIR/caps/<seq>/
(meta.json, kernarg.bin, buf*.{pre,post}.bin), OUTDIR/co/*.co and OUTDIR/launches.log.
"""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path

import torch

import fixture


def temporaries(trace: list, roles: dict, out: Path) -> dict:
    """Per-call temporaries of the production path (e.g. FlyDSL split-K partials): torch
    allocations made *and freed* during the captured call that a captured kernarg word points
    into. Replay allocates them per call, after Y, in this order (inside a graph: from the
    graph pool, like production)."""
    import struct
    live, temps = {}, []
    for e in trace:
        if e["action"] == "alloc":
            live[e["addr"]] = e["size"]
        elif e["action"] in ("free_requested", "free_completed") and e["addr"] in live:
            temps.append((e["addr"], live.pop(e["addr"])))
    words = set()
    for cap in sorted((out / "caps").glob("*")):
        ka = (cap / "kernarg.bin").read_bytes()
        words |= {w for (w,) in struct.iter_unpack("<Q", ka[: len(ka) // 8 * 8])}
    tmp = {}
    for addr, size in temps:
        if any(addr <= w < addr + size for w in words) and addr not in [v["ptr"] for v in tmp.values()]:
            tmp[f"TMP{len(tmp)}"] = {"ptr": addr, "nbytes": size, "temporary": True}
    return tmp


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("backend", choices=("hipbmm", "flydsl"))
    p.add_argument("--data", default="probe", choices=("probe", "accepted"))
    p.add_argument("--sol", type=int, default=-1)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shim = ctypes.CDLL(None)
    shim.asmlab_arm(0)  # nothing before the measured call is captured
    fixture.setup_environment()
    calls, roles, ref, info = fixture.build(a.backend, a.data, 1, a.sol)
    torch.cuda.synchronize()
    calls[0]()  # warm-up (JIT, heuristics); not captured
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=100000)
    shim.asmlab_arm(1)
    out = calls[0]()  # the shim captures the matching launches of this call
    torch.cuda.synchronize()
    shim.asmlab_arm(0)
    trace = torch.cuda.memory._snapshot()["device_traces"][0]
    torch.cuda.memory._record_memory_history(enabled=None)
    out2 = calls[0]()
    torch.cuda.synchronize()
    check = fixture.strict_check(out, ref)
    r = dict(roles(0), Y=out)
    roles_json = {k: {"ptr": t.data_ptr(), "nbytes": t.numel() * t.element_size(),
                      "dtype": str(t.dtype), "shape": list(t.shape), "stride": list(t.stride())}
                  for k, t in r.items()}
    roles_json.update(temporaries(trace, roles_json, a.out))
    roles_json["_alloc_trace"] = [[e["action"], e["addr"], e["size"]] for e in trace]
    torch.save(ref.cpu(), a.out / "ref.pt")
    torch.save(out.cpu(), a.out / "out.pt")
    (a.out / "roles.json").write_text(json.dumps(roles_json, indent=1) + "\n")
    lib = next(Path(l.split()[-1]).resolve() for l in Path('/proc/self/maps').read_text().splitlines() if 'libhipblaslt.so' in l)
    info.update(check=check, repeat_bitwise=bool(torch.equal(out.view(torch.int16), out2.view(torch.int16))),
                hipblaslt={"path": str(lib), "sha256": hashlib.sha256(lib.read_bytes()).hexdigest()},
                env={k: v for k, v in os.environ.items()
                     if k.startswith(("TENSILE_", "TUNE_", "HIPBLASLT", "LD_LIBRARY_PATH", "ASMLAB"))})
    try:
        import flydsl
        info["flydsl"] = flydsl.__version__
    except Exception:  # noqa: BLE001
        pass
    (a.out / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info["check"]), "repeat_bitwise", info["repeat_bitwise"], flush=True)


if __name__ == "__main__":
    main()
