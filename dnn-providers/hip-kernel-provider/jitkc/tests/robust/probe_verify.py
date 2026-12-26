#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Second half of the intrinsic-table measurement. LLVM's AMDGPU backend can emit an
instruction a target does not have without any error (e.g. v_cvt_scalef32_pk_f32_fp8 for gfx90a), so
"LLVM compiled the probe" is not enough to allow a row. For every probe x target that compiled with the
table bypassed (fuzz.py --intrinsic-matrix --probes --matrix-json, JITKC_EXPERIMENT_NO_INTRINSIC_TABLE=1),
this recompiles it with --emit isa and assembles the ISA with llvm-mc for that processor: a row may allow
a target only if both succeed.

  probe_verify.py <build> <notable.json> <out.json>
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import jitkc_ctypes  # noqa: E402

LLVM_BIN = os.path.join(os.environ.get("ROCM_PATH", "/opt/rocm"), "lib/llvm/bin")


def main():
    build, notable, out = sys.argv[1:4]
    d = json.load(open(notable))
    probes = {
        p["name"]: p["snippet"]
        for p in json.load(open(os.path.join(HERE, "intrinsic_probes.json")))
    }
    tmp = tempfile.mkdtemp(prefix="jitkc-probe-verify-")
    desc = os.path.join(tmp, "vadd.jitkcd.json")
    src = open(os.path.join(ROOT, "tests/kernels/vadd/vadd.jitkc")).read()
    open(desc, "w", newline="\n").write(
        open(os.path.join(ROOT, "tests/kernels/vadd/vadd.jitkcd.json")).read()
    )
    env = dict(os.environ, JITKC_EXPERIMENT_NO_INTRINSIC_TABLE="1")
    res = {}
    for name, row in d["rows"].items():
        res[name] = {}
        for t, r in row.items():
            if r["class"] != ".":
                res[name][t] = r["class"]
                continue
            open(os.path.join(tmp, "vadd.jitkc"), "w", newline="\n").write(
                src.replace("code:\n", "code:\n  " + probes[name] + "\n", 1)
            )
            o = os.path.join(tmp, "p")
            j = subprocess.run(
                [
                    jitkc_ctypes.jitkc_path(build),
                    "compile",
                    desc,
                    "--target",
                    t,
                    "--emit",
                    "isa",
                    "-o",
                    o,
                ],
                capture_output=True,
                text=True,
                env=env,
            )
            if '"ok": true' not in j.stdout:
                res[name][t] = "recompile-failed"
                continue
            mc = subprocess.run(
                [
                    os.path.join(LLVM_BIN, "llvm-mc"),
                    "-triple=amdgcn-amd-amdhsa",
                    "-mcpu=" + t,
                    "-filetype=null",
                    o + ".s",
                ],
                capture_output=True,
                text=True,
            )
            res[name][t] = (
                "ok"
                if mc.returncode == 0
                else "asm-reject: "
                + (mc.stderr.strip().splitlines() or ["?"])[0][-160:]
            )
        print(
            name,
            " ".join(
                "%s=%s" % (t, v[:10])
                for t, v in res[name].items()
                if v != "ok" and not v in "dFCH"
            ),
            flush=True,
        )
    json.dump(
        {"targets": d["targets"], "rows": res}, open(out, "w", newline="\n"), indent=1
    )


if __name__ == "__main__":
    sys.exit(main())
