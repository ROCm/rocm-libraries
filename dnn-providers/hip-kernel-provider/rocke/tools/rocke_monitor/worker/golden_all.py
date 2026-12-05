# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Check every representative-IR harness case against the tree's golden, per flavor. A case the golden records under
expected_failures must still fail with the same error; one that now lowers, or fails another way, is drift.
Usage: python golden_all.py <rocke_root> [flavors, comma-separated; default: every flavor the golden has]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path[:0] = [
    str(root / "platform/python"),
    str(root / "library"),
    str(root / "platform/tests/instances"),
]
import rocke_ir_parity_harness as h  # noqa: E402

# One file, or one shard per family in a directory of that name; the tree's own loader merges them.
gdir = root / "platform/tests/golden/rocke_representative_ir_sha256"
if gdir.is_dir():
    from rocke.core.ir_golden import (
        load_golden,
    )  # the tree under test is first on sys.path

    golden = load_golden(gdir)
else:
    golden = json.loads(gdir.with_suffix(".json").read_text())
aliases = golden.get("aliases", {})
flavors = (
    sys.argv[2].split(",")
    if len(sys.argv) > 2
    else sorted({*golden["flavors"], *aliases})
)
cases = h.cases()
ids = {c["case_id"] for c in cases}
print("cases:", len(cases), flush=True)
for fl in flavors:
    base = golden["flavors"][aliases.get(fl, fl)]
    g, fails = base.get("cases", {}), base.get("expected_failures", {})
    drift, ok, missing = [], 0, []
    for c in cases:
        cid = c["case_id"]
        try:
            rec, _ = h.lower_case(c, fl)
        except Exception as e:  # report, keep going
            exp = fails.get(cid)
            if exp and (exp.get("type"), exp.get("message")) == (
                type(e).__name__,
                str(e),
            ):
                ok += 1
            else:
                drift.append(f"{cid}: {type(e).__name__}: {str(e)[:120]}")
            continue
        exp = g.get(cid)
        if cid in fails:
            drift.append(f"{cid}: lowers, but the golden expects it to fail")
        elif exp is None:
            missing.append(cid)
        elif exp["sha256"] != rec["sha256"]:
            drift.append(f"{cid}: got {rec['sha256'][:12]} exp {exp['sha256'][:12]}")
        else:
            ok += 1
    stale = sorted((set(g) | set(fails)) - ids)
    print(
        f"{fl}: ok {ok} drift {len(drift)} missing {len(missing)} stale {len(stale)}",
        flush=True,
    )
    for d in drift[:40]:
        print("   DRIFT", d)
    for m in missing[:20]:
        print("   MISSING", m)
