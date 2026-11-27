#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ubfirst_report.py <campaign>: launch time of the first-load micro-benchmarks minus the empty launch (first_none)."""
import csv, glob, sys
for f in glob.glob(f"/scratch/rogarcia/fleet/{sys.argv[1]}/master/results/*/*/*/A.csv"):
    rows = list(csv.DictReader(open(f)))
    base = [r for r in rows if r["bench"] == "first_none"][0]
    for r in rows:
        print(f'{r["bench"]:22s} {r["status"]} med {r["us_n"]:>8s} min {r["us_2n"]:>8s}  d_med {float(r["us_n"]) - float(base["us_n"]):6.2f} d_min {float(r["us_2n"]) - float(base["us_2n"]):6.2f} '
              f'clk {r["clk_min"]}/{r["clk_med"]}/{r["clk_max"]} {r["host"]} n={r["launches"]}')
