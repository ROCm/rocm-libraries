#!/usr/bin/env python3
"""Build an uninstrumented code object plus the rocgdb breakpoint info.

Adds the label ``rcd_mask_done`` where instrument.py would insert its dump
(right after the multicast mask block), assembles the kernel with and without
that label, and checks the two .text sections are byte-identical: the label
emits nothing, so rocgdb runs exactly the generated kernel.

Writes <out>.co and <out>.json with
  kernel        kernel symbol
  bp_offset     rcd_mask_done - kernel entry
  exit_offset   the kernel's last s_endpgm - kernel entry
  sgprs         {name: index} of WorkGroup0/1/2, WaveIdx and the mask SGPRs
"""
import argparse
import json
import re
import subprocess
import sys

LLVM = "/opt/rocm/llvm/bin"
ASFLAGS = ["-x", "assembler", "--target=amdgcn-amd-amdhsa", "-mcode-object-version=5",
           "-Xclangas", "-target-feature", "-Xclangas", "+real-true16",
           "-mcpu=gfx1250", "-mno-wavefrontsize64", "-c"]
NAMES = ("WorkGroup0", "WorkGroup1", "WorkGroup2", "WaveIdx",
         "MulticastMask", "MulticastMaskA", "MulticastMaskB", "MulticastMaskMetadata")


def run(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def build(src, base):
    open(base + ".s", "w").write(src)
    run(LLVM + "/clang", *ASFLAGS, base + ".s", "-o", base + ".o")
    run(LLVM + "/ld.lld", "-shared", base + ".o", "-o", base + ".co")
    run(LLVM + "/llvm-objcopy", "-O", "binary", "--only-section=.text", base + ".co", base + ".text")
    return open(base + ".text", "rb").read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out", help="output prefix")
    args = ap.parse_args()
    text = open(args.src).read()
    lines = text.split("\n")

    start = lines.index("/* Calculate multicast mask */")
    end = start + 1
    while not (lines[end].strip().startswith("/*") and "multicast" not in lines[end].lower()):
        end += 1
    labeled = "\n".join(lines[:end] + ["rcd_mask_done:"] + lines[end:])

    plain = build(text, args.out + ".plain")
    withLabel = build(labeled, args.out)
    if plain != withLabel:
        sys.exit("prep_gdb: the label changed .text, refusing")

    syms = {}
    for ln in run(LLVM + "/llvm-nm", args.out + ".co").splitlines():
        parts = ln.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    kernel = re.search(r"^\.amdhsa_kernel (\S+)", text, re.M).group(1)
    entry = syms[kernel]
    bp = syms["rcd_mask_done"]

    endpgms = [int(m.group(1), 16) for m in re.finditer(
        r"s_endpgm\s+//\s*([0-9A-Fa-f]+):", run(LLVM + "/llvm-objdump", "-d", "--mcpu=gfx1250", args.out + ".co"))]
    if not endpgms:
        sys.exit("prep_gdb: no s_endpgm")

    from instrument import METADATA, written_sgprs
    blockWrites = set()
    for ln in lines[start:end]:
        blockWrites |= written_sgprs(ln)
    sgprs = {}
    for ln in lines:
        m = re.match(r"\.set sgpr(\w+), (\d+)$", ln.strip())
        if m and m.group(1) in NAMES and m.group(1) not in sgprs:
            if m.group(1) == METADATA and METADATA not in blockWrites:
                continue
            sgprs[m.group(1)] = int(m.group(2))
    kernarg = int(re.search(r"\.kernarg_segment_size:\s+(\d+)", text).group(1))
    info = {"kernel": kernel, "bp_offset": bp - entry, "exit_offset": max(endpgms) - entry,
            "kernarg": kernarg, "sgprs": sgprs}
    json.dump(info, open(args.out + ".json", "w"), indent=1)
    print("bp_offset=0x%x exit_offset=0x%x sgprs=%s" % (info["bp_offset"], info["exit_offset"], sgprs))


if __name__ == "__main__":
    main()
