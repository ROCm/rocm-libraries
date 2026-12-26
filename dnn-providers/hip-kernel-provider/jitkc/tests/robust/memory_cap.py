#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The jitkc process's memory cap (kb/policy/memory.md). CPU only.

A cap below the process's address space at start makes the first heap growth fail: the run must end with exit
code 86 and one JSON result naming the phase, the sizes and the request (command, descriptor, target, knobs).
Also: the environment form, a malformed value, and cap 0 (none). The compile worker's own cap and its
diagnostic are covered by jitkc_worker_faults (case "memory").

  python3 tests/robust/memory_cap.py <build-dir>
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import jitkc_ctypes  # noqa: E402

DESC = os.path.join(ROOT, "tests", "kernels", "unrolled", "unrolled.jitkcd.json")


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    cli = jitkc_ctypes.jitkc_path(os.path.abspath(sys.argv[1]))
    bad = 0

    def check(what, ok, detail=""):
        nonlocal bad
        bad += not ok
        print(
            "%-52s %s%s" % (what, "PASS" if ok else "FAIL", "" if ok else "  " + detail)
        )

    def run(args, env=None):
        p = subprocess.run(
            [cli] + args,
            capture_output=True,
            text=True,
            timeout=300,
            env=dict(os.environ, **(env or {})),
        )
        return p.returncode, p.stdout, p.stderr

    base = ["bir", DESC, "--target", "gfx942", "--knobs", '{"steps": 256}']
    for label, args, env, command in (
        ("flag: bir under a 64 MiB cap", base + ["--memory-cap-mb", "64"], None, "bir"),
        (
            "environment: bir under JITKC_MEMORY_CAP_MB=64",
            base,
            {"JITKC_MEMORY_CAP_MB": "64"},
            "bir",
        ),
    ):
        rc, out, err = run(args, env)
        try:
            j = json.loads(out)
        except ValueError:
            check(
                label,
                False,
                "exit %d, stdout not JSON: %r %r" % (rc, out[:200], err[:200]),
            )
            continue
        m = j.get("memory", {})
        ok = (
            rc == 86
            and j.get("ok") is False
            and j.get("stage") == "memory"
            and m.get("process") == "jitkc"
            and m.get("cap_mib") == 64
            and m.get("phase")
            and m.get("peak_rss_mib", 0) > 0
            and m.get("size_mib", 0) > 0
            and m.get("size_measure") == "address space"
            and m.get("command") == command
            and m.get("descriptor") == DESC
            and m.get("target") == "gfx942"
            and m.get("knobs") == '{"steps": 256}'
            and "kb/policy/memory.md" in j.get("diagnostic", "")
        )
        check(label, ok, "exit %d: %s" % (rc, out[:600]))

    rc, out, err = run(base + ["--memory-cap-mb", "lots"])
    check(
        "a malformed cap is refused",
        rc == 2 and "not a number of MiB" in err,
        "exit %d: %s" % (rc, err),
    )

    rc, out, err = run(base + ["--memory-cap-mb", "0"], {"JITKC_MEMORY_CAP_MB": "64"})
    check(
        "cap 0 (none; the flag wins over the environment)",
        rc == 0 and out.startswith("bir.v0"),
        "exit %d: %s" % (rc, (out or err)[:300]),
    )

    rc, out, err = run(base)
    check(
        "the default cap (16 GiB) leaves a normal run alone",
        rc == 0 and out.startswith("bir.v0"),
        "exit %d: %s" % (rc, (out or err)[:300]),
    )
    print("%d failure(s)" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
