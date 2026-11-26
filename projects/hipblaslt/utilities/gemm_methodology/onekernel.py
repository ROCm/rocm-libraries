#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""onekernel.py <Origami logic.yaml> <out logic root> <MT0> <MT1> <DepthU> <a> <b>: a logic file with that one kernel
(for per-macro-tile work: ablations and timing of a single kernel)."""
import sys, os, yaml
src, root, mt0, mt1, du, a, b = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:8])
d = yaml.load(open(src), Loader=yaml.CSafeLoader)
sel = [s for s in d["Solutions"] if (s["MacroTile0"], s["MacroTile1"], s["DepthU"], *s["MIWaveTile"]) == (mt0, mt1, du, a, b)]
assert len(sel) == 1, f"{len(sel)} kernels match"
sel[0]["SolutionIndex"] = 0
d["Solutions"] = sel
out = os.path.join(root, "src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1151/Origami"); os.makedirs(out, exist_ok=True)
yaml.dump(d, open(os.path.join(out, os.path.basename(src)), "w"), Dumper=yaml.CSafeDumper, default_flow_style=None, sort_keys=False)
print("kernel:", sel[0].get("SolutionNameMin", "")[:90], "WG", sel[0]["WorkGroup"], "LDS", sel[0]["LdsNumBytes"])
