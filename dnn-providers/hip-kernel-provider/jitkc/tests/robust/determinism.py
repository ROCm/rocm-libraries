#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A5 determinism, key sensitivity and compile latency (RFC 0023 A5, L1, L2, L3) on jitkc's test kernels. CPU only.

  python3 tests/robust/determinism.py <build-dir> [--targets gfx1151,gfx942] [--variants 3]

1. tools/check_determinism.py over tests/kernels: every test kernel with default knobs plus up to --variants
   single-knob variants, compiled in four processes (one with another working directory, environment and job
   order); every job must give the same status, code-object bytes, key and metadata in all four. It also
   reports compile latency.
2. Key sensitivity: the key must change with knob, target, fusion request and kernel text, and
   must not change with descriptor whitespace/key order, an explicit default knob, or fusion-request
   whitespace.
3. In-process artifact cache: a repeated request is served from memory with the same bytes.

A kernel tree checks its own kernels with tools/check_determinism.py.
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import check_determinism  # noqa: E402

KERNELS = os.path.join(ROOT, "tests", "kernels")
VADD = os.path.join(KERNELS, "vadd", "vadd.jitkcd.json")


def key_checks(api, ctx):
    """Returns [(what, expected 'same'|'differs', ok)]."""
    va = VADD
    desc = open(va).read()
    text = open(os.path.join(os.path.dirname(va), "vadd.jitkc")).read()

    def key(desc_text=desc, kern=text, knobs="{}", target="gfx1151", fusion=None):
        st, k, msg = api.kernel(ctx, desc_text, kern)
        assert st == 0, msg
        _, kn, _ = api.knobs(k, knobs)
        st, a, msg = api.compile(ctx, k, kn, target, fusion)
        assert st == 0, msg
        r = api.key(a), hashlib.sha256(api.code_object(a)).hexdigest()
        api.lib.jitkc_artifact_destroy(a)
        api.lib.jitkc_knobs_destroy(kn)
        api.lib.jitkc_kernel_destroy(k)
        return r

    base = key()
    relu = '{"schema": "jitkc.fusion/v0", "hooks": {"c": [{"op": "relu"}]}}'
    dj = json.loads(desc)
    cases = [
        ("knob value (block=128)", "differs", key(knobs='{"block": 128}')),
        ("knob value (dtype=f16)", "differs", key(knobs='{"dtype": "f16"}')),
        ("target (gfx1100)", "differs", key(target="gfx1100")),
        ("target (gfx11-generic)", "differs", key(target="gfx11-generic")),
        ("fusion request (relu)", "differs", key(fusion=relu)),
        (
            "kernel text (operation changed)",
            "differs",
            key(kern=text.replace("a[i] + b[i]", "a[i] - b[i]")),
        ),
        ("kernel text (comment added)", "differs", key(kern=text + "  -- comment\n")),
        (
            "descriptor semantics (constraint added)",
            "differs",
            key(
                desc_text=json.dumps(
                    dict(dj, constraints=dj["constraints"] + ["block >= 64"])
                )
            ),
        ),
        (
            "descriptor whitespace (re-indented)",
            "same",
            key(desc_text=json.dumps(dj, indent=7)),
        ),
        (
            "descriptor key order",
            "same",
            key(desc_text=json.dumps(dict(reversed(list(dj.items()))))),
        ),
        ("explicit default knob (block=256)", "same", key(knobs='{"block": 256}')),
    ]
    relu_key = key(fusion=relu)
    cases = [c + (base,) for c in cases] + [
        (
            "fusion request whitespace/key order (vs relu)",
            "same",
            key(
                fusion='{ "hooks" : {"c":[ {"op":"relu"} ]},  "schema":"jitkc.fusion/v0"}'
            ),
            relu_key,
        )
    ]
    out = []
    for what, expect, (k, co), ref in cases:
        same = k == ref[0]
        out.append(
            (what, expect, (same if expect == "same" else not same), co == ref[1])
        )
    return out


def cache_check(api):
    """In-process artifact cache: a repeated request is served from memory with the same bytes, and
    after jitkc_artifact_cache_clear it compiles again (in the worker) to the same bytes.
    """
    ctx = api.context()
    va = VADD
    st, k, _ = api.kernel_file(ctx, va)
    _, kn, _ = api.knobs(k)
    api.lib.jitkc_artifact_cache_clear()
    # Contexts with the same settings share one pool (and its counters): count this check's requests only.
    s0 = json.loads(api.lib.jitkc_context_worker_stats_json(ctx).decode())
    out = []
    for clear in (False, False, True):
        if clear:
            api.lib.jitkc_artifact_cache_clear()
        t = time.perf_counter()
        st, a, _ = api.compile(ctx, k, kn, "gfx1151")
        out.append((api.code_object(a), time.perf_counter() - t))
        api.lib.jitkc_artifact_destroy(a)
    stats = json.loads(api.lib.jitkc_context_worker_stats_json(ctx).decode())
    same = out[0][0] == out[1][0] == out[2][0]
    hits, reqs = (
        stats["cache_hits"] - s0["cache_hits"],
        stats["requests"] - s0["requests"],
    )
    return same, hits == 1 and reqs == 2, [round(x[1] * 1000, 2) for x in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("build")
    ap.add_argument("--targets", default="gfx1151,gfx942")
    ap.add_argument("--variants", type=int, default=3)
    a = ap.parse_args()
    build = os.path.abspath(a.build)
    bad, api, ctx, tmp = check_determinism.run(
        build,
        check_determinism.descriptors([KERNELS]),
        a.targets.split(","),
        a.variants,
        first="vadd",
        tag="jitkc-robust-det-",
    )

    print("\nkey sensitivity (vadd, gfx1151):")
    kbad = 0
    for what, expect, ok, sameco in key_checks(api, ctx):
        kbad += not ok
        print(
            "  %-44s key %-8s %s   (code object %s)"
            % (what, expect, "PASS" if ok else "FAIL", "same" if sameco else "differs")
        )
    healed_ok, counted, ms = cache_check(api)
    print(
        "\nin-process artifact cache: same bytes (miss, hit, miss after clear): %s; 1 hit / 2 worker requests: %s; ms %s"
        % (healed_ok, counted, ms)
    )
    healed_ok = healed_ok and counted
    print("\nraw results: %s" % tmp)
    return 1 if (bad or kbad or not healed_ok) else 0


if __name__ == "__main__":
    sys.exit(main())
