#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CDNA counter ratios per MFMA for one `jitkc-tools run` launch (kb/gpu/cdna-profiling.md).

  jitkc_counters.py [--kernel SYMBOL] [--groups G1;G2;...] -- <jitkc-tools run command ... --check none>

Runs the command once per counter group under `rocprofv3 --pmc` (counters and timing are separate runs: do not
pass --time), sums each counter over the dispatches of --kernel (default: every dispatch whose name does not
start with "__amd"), and prints one JSON object: the raw sums and the ratios the profiling page names (L2 read
requests, LDS instructions, VALU and SALU instructions, wait share and LDS bank-conflict cycles, per MFMA;
MFMA busy share; L2 hit rate). The run should launch the kernel once (jitkc-tools run without --time launches it once
for the check).
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

DEFAULT_GROUPS = [
    "SQ_INSTS_MFMA SQ_INSTS_VALU SQ_INSTS_SALU SQ_INSTS_LDS SQ_INSTS_VMEM_RD SQ_INSTS_SMEM",
    "SQ_VALU_MFMA_BUSY_CYCLES GRBM_GUI_ACTIVE SQ_BUSY_CYCLES SQ_WAVE_CYCLES SQ_WAIT_INST_ANY SQ_WAIT_ANY",
    "SQ_LDS_BANK_CONFLICT SQ_ACTIVE_INST_LDS SQ_WAIT_INST_LDS SQ_ACTIVE_INST_VALU",
    "TCP_TCC_READ_REQ_sum TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum",
]


def run_group(cmd, group, kernel):
    d = tempfile.mkdtemp(prefix="jitkc_ctr-")
    r = subprocess.run(
        ["rocprofv3", "--pmc"]
        + group.split()
        + ["-d", d, "-o", "run", "--output-format", "csv", "--"]
        + cmd,
        capture_output=True,
        text=True,
    )
    files = glob.glob(os.path.join(d, "**", "*counter_collection.csv"), recursive=True)
    if not files:
        raise SystemExit(
            "rocprofv3 wrote no counter file (rc %d): %s"
            % (r.returncode, r.stderr[-2000:])
        )
    sums, disp = {}, set()
    for row in csv.DictReader(open(files[0])):
        name = row.get("Kernel_Name", "")
        if kernel and kernel not in name:
            continue
        if not kernel and name.startswith("__amd"):
            continue
        disp.add(row.get("Dispatch_Id"))
        cn = row["Counter_Name"]
        sums[cn] = sums.get(cn, 0.0) + float(row["Counter_Value"])
    return sums, len(disp)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--kernel", default="")
    ap.add_argument("--groups", default=";".join(DEFAULT_GROUPS))
    ap.add_argument(
        "--xcds", type=int, default=8, help="XCDs GRBM_GUI_ACTIVE sums over (MI355X: 8)"
    )
    ap.add_argument(
        "--simds",
        type=int,
        default=1024,
        help="SIMDs in the device (MI355X: 256 CUs x 4)",
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    raw, disp = {}, {}
    for g in a.groups.split(";"):
        s, n = run_group(cmd, g.strip(), a.kernel)
        raw.update(s)
        disp[g.strip()] = n
    mf = raw.get("SQ_INSTS_MFMA") or float("nan")

    def per(k):
        return round(raw[k] / mf, 4) if k in raw else None

    rat = {
        "valu_per_mfma": (
            round((raw.get("SQ_INSTS_VALU", 0) - raw.get("SQ_INSTS_MFMA", 0)) / mf, 3)
            if "SQ_INSTS_VALU" in raw
            else None
        ),
        "salu_per_mfma": per("SQ_INSTS_SALU"),
        "lds_per_mfma": per("SQ_INSTS_LDS"),
        "vmem_rd_per_mfma": per("SQ_INSTS_VMEM_RD"),
        "l2_rd_req_per_mfma": per("TCP_TCC_READ_REQ_sum"),
        "hbm_rd_req_per_mfma": per("TCC_EA0_RDREQ_sum"),
        "lds_conflict_cycles_per_mfma": per("SQ_LDS_BANK_CONFLICT"),
        "lds_conflict_rate": (
            round(raw["SQ_LDS_BANK_CONFLICT"] / raw["SQ_ACTIVE_INST_LDS"], 4)
            if raw.get("SQ_ACTIVE_INST_LDS")
            else None
        ),
        "wait_share": (
            round(raw["SQ_WAIT_INST_ANY"] / raw["SQ_WAVE_CYCLES"], 4)
            if raw.get("SQ_WAVE_CYCLES") and "SQ_WAIT_INST_ANY" in raw
            else None
        ),
        "l2_hit": (
            round(raw["TCC_HIT_sum"] / (raw["TCC_HIT_sum"] + raw["TCC_MISS_sum"]), 4)
            if raw.get("TCC_HIT_sum") is not None
            and "TCC_MISS_sum" in raw
            and (raw.get("TCC_HIT_sum", 0) + raw.get("TCC_MISS_sum", 0))
            else None
        ),
        # MFMA busy cycles over SIMD cycles: GRBM_GUI_ACTIVE sums the XCDs, so per-XCD active cycles x the
        # SIMDs of the device (CUs x 4) is the SIMD-cycle count. Pass --simds for another device (MI355X: 1024).
        "mfma_busy_share": (
            round(
                raw["SQ_VALU_MFMA_BUSY_CYCLES"]
                / (raw["GRBM_GUI_ACTIVE"] / a.xcds * a.simds),
                4,
            )
            if raw.get("GRBM_GUI_ACTIVE") and "SQ_VALU_MFMA_BUSY_CYCLES" in raw
            else None
        ),
    }
    print(
        json.dumps(
            {"tool": "jitkc_counters", "dispatches": disp, "raw": raw, "ratios": rat}
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
