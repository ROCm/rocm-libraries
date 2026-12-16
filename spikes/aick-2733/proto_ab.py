"""AICK-2733 prototype on silicon: canary, KV sweep with odd tile counts and tails, 20-run bitwise
check, interleaved A/B against the dense persistent body and its Step-0 controls.

Base specs come from the dispatch factory (``attention_tuning_spec``); the prototype flags are
applied on top with ``dataclasses.replace`` (the tuning axes do not know them).

  python proto_ab.py --canary          # S=320, one launch per dual arm (run under `timeout`)
  python proto_ab.py [--best-dense J]  # KV sweep, bitwise, A/B at 8192 and 4096
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import common as C


def dense_spec(S, spec_id="gfx950_dense_persist", knobs=None, **dual):
    ks = C.spec_dense(S, spec_id, knobs or {}).kernel_spec
    return replace(ks, **dual) if dual else ks


ARMS = {
    "BASE": dict(),
    "DW1": dict(dual_wave_groups=True),
    "DW2": dict(dual_wave_groups=True, dual_wave_group_offset2=True),
}


def arm_spec(S, name, best_dense):
    if name in ARMS:
        return dense_spec(S, **ARMS[name])
    if name == "DW1P0":
        return dense_spec(S, knobs={"pv_priority": 0}, dual_wave_groups=True)
    if name == "BM128":
        return dense_spec(S, knobs={"block_m": 128})
    if name == "BM128W4":
        return dense_spec(
            S,
            knobs={"block_m": 128, "waves_per_eu": 4, "pv_sched_group_template": False},
        )
    if name == "BEST_DENSE":
        return dense_spec(S, best_dense["spec_id"], best_dense["knobs"])
    raise KeyError(name)


def once(data, spec):
    import torch

    fn, out = C.launcher(data, "dense", spec, "dense")
    out.fill_(float("nan"))
    fn()
    torch.cuda.synchronize()
    return fn, out


def canary():
    data = C.make_data(320)
    ref = C.reference(data)
    for name in ("BASE", "DW1", "DW2"):
        spec = arm_spec(320, name, None)
        _, out = once(data, spec)
        ok, mx, rel = C.gate(out, ref)
        C.emit(
            {
                "stage": "canary",
                "arm": name,
                "kernel_name": spec.kernel_name(),
                "ok": ok,
                "max_abs": mx,
                "rel_l2": rel,
            }
        )


def kv_sweep():
    import torch

    for S in (8192, 4160, 4128, 1088, 320):
        data = C.make_data(S)
        ref = C.reference(data)
        for name in ("BASE", "DW1", "DW2"):
            spec = arm_spec(S, name, None)
            try:
                _, out = once(data, spec)
                ok, mx, rel = C.gate(out, ref)
                C.emit(
                    {
                        "stage": "kv_sweep",
                        "S": S,
                        "kv_tiles": S / 64,
                        "arm": name,
                        "kernel_name": spec.kernel_name(),
                        "ok": ok,
                        "max_abs": mx,
                        "rel_l2": rel,
                    }
                )
            except Exception as e:  # noqa: BLE001
                C.emit(
                    {
                        "stage": "kv_sweep",
                        "S": S,
                        "arm": name,
                        "ok": False,
                        "error": repr(e)[:500],
                    }
                )
        del data, ref
        torch.cuda.empty_cache()


def bitwise():
    import torch

    for S in (8192, 4160):
        data = C.make_data(S)
        for name in ("BASE", "DW1", "DW2"):
            spec = arm_spec(S, name, None)
            outs = []
            for _ in range(20):
                _, out = once(data, spec)
                outs.append(out.view(torch.int16).clone())
            same = sum(torch.equal(o, outs[0]) for o in outs)
            C.emit(
                {
                    "stage": "bitwise",
                    "S": S,
                    "arm": name,
                    "equal_to_first": same,
                    "runs": 20,
                }
            )
        del data
        torch.cuda.empty_cache()


def ab(S, rounds, best_dense, t_end):
    import torch

    names = ["BASE", "BM128", "BM128W4", "DW1", "DW2", "DW1P0"] + (
        ["BEST_DENSE"] if best_dense else []
    )
    data = C.make_data(S)
    ref = C.reference(data)
    specs = {n: arm_spec(S, n, best_dense) for n in names}
    fns = {}
    for n, spec in specs.items():
        fns[n] = C.launcher(data, "dense", spec, "dense")
        fns[n][0]()
    torch.cuda.synchronize()
    k = len(names)
    for r in range(rounds):
        if time.time() > t_end:
            C.emit({"stage": f"ab{S}", "truncated_at_round": r})
            break
        for i in range(k):
            n = names[(r + i) % k]
            fn, out = fns[n]
            ms = C.time_ms(fn, 10, 50)
            torch.cuda.synchronize()
            ok, mx, rel = C.gate(out, ref)
            C.emit(
                {
                    "stage": f"ab{S}",
                    "round": r,
                    "arm": n,
                    "kernel_name": specs[n].kernel_name(),
                    "ms": ms,
                    "tflops": C.tflops(S, ms),
                    "ok": ok,
                    "max_abs": mx,
                    "rel_l2": rel,
                }
            )
    del data, ref
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--canary", action="store_true")
    ap.add_argument("--best-dense", type=json.loads, default=None)
    ap.add_argument("--minutes", type=float, default=25)
    a = ap.parse_args()
    import torch

    C.emit(
        {
            "stage": "env",
            "compiler": C.compiler_info(),
            "device": torch.cuda.get_device_name(0),
            "cu": torch.cuda.get_device_properties(0).multi_processor_count,
        }
    )
    if a.canary:
        canary()
        return
    t_end = time.time() + a.minutes * 60
    kv_sweep()
    bitwise()
    ab(8192, 9, a.best_dense, t_end)
    ab(4096, 5, a.best_dense, t_end + 300)


if __name__ == "__main__":
    main()
