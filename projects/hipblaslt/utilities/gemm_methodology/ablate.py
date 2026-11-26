#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""ablate.py: assembler launcher for kernel ablation (set Tensile_ASM_COMPILER_LAUNCHER="python3 ablate.py").

TensileLite prefixes every assembler command with the launcher. This script rewrites the .s source named on
the command line according to $ABLATE (comma-separated), then runs the assembler. The ablated kernels give
wrong results on purpose: they are for timing only.

  nowmma    remove every WMMA
  noload    remove every global load (buffer_load_*)
  nolds     remove every LDS load and store
  nodsload  remove every LDS load (ds_load_*)
  nodsstore remove every LDS store (ds_store_*)
  nostore   remove every global store (buffer_store_*)
  noepi     skip the whole epilogue: branch from the end of the summation loops to the end of the kernel
  noact     remove the activation calls of the epilogue (s_swappc_b64)
  noloop    remove the WMMAs, the global loads and the LDS traffic (loop skeleton only)
  empty     end the kernel at its first instruction (the dispatch floor of its grid)
  nobarrier remove every s_barrier
  nowait    remove every s_waitcnt
  cumode    not an ablation: run the kernel in CU mode (.amdhsa_workgroup_processor_mode 0); results stay correct
With ABLATE unset the source is not touched."""
import os, re, subprocess, sys

RULES = {
    "nowmma": [r"^\s*v_wmma_"],
    "noload": [r"^\s*buffer_load_"],
    "nolds": [r"^\s*ds_load_", r"^\s*ds_store_"],
    "nodsload": [r"^\s*ds_load_"],
    "nodsstore": [r"^\s*ds_store_"],
    "nostore": [r"^\s*buffer_store_"],
    "nobarrier": [r"^\s*s_barrier"],
    "nowait": [r"^\s*s_waitcnt"],
    "noact": [r"^\s*s_swappc_b64"],
}
RULES["noloop"] = RULES["nowmma"] + RULES["noload"] + RULES["nolds"]


def ablate(src, what):
    pats = [re.compile(p) for w in what for p in RULES.get(w, [])]
    out = []
    for line in src.splitlines():
        if any(p.match(line) for p in pats):
            out.append("// ablated: " + line.split("//")[0].strip())
            continue
        out.append(line)
        if "cumode" in what and re.match(r"^\s*\.amdhsa_wavefront_size32", line):
            out.append("  .amdhsa_workgroup_processor_mode 0  // cumode")
        if "empty" in what and re.match(r"^label_ASM_Start:", line):
            out.append("s_endpgm  // ablated: empty kernel")
        if "noepi" in what and re.match(r"^label_Summation_End[A-Za-z0-9_]*:", line):
            out.append("s_branch label_KernelEnd  // ablated: no epilogue")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    args = sys.argv[1:]
    what = [w for w in os.environ.get("ABLATE", "").split(",") if w]
    if what:
        for a in args:
            if a.endswith(".s") and os.path.isfile(a):
                src = open(a).read()
                if "label_ASM_Start" in src or "v_wmma" in src:
                    open(a, "w").write(ablate(src, what))
    sys.exit(subprocess.call(args))
