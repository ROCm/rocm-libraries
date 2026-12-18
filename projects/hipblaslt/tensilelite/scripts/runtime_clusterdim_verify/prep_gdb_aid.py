#!/usr/bin/env python3
"""Build an uninstrumented code object plus rocgdb breakpoints for the AID remap.

Adds two labels that emit nothing:
  rcd_aid_xcc   right after ClusterAIDRemap waits for s_sendmsg_rtn_b32 135, where
                its destination SGPR holds the raw MSG_RTN_GET_SE_AID_ID value
                (only in kernels with the remap)
  rcd_aid_done  right after label_WGM:, where instrument_aid.py dumps
and checks the .text section is byte-identical with and without them.

Writes <out>.co and <out>.json with
  kernel, bp_offset (rcd_aid_done), xcc_offset (rcd_aid_xcc or null), xcc_sgpr,
  exit_offset (the last s_endpgm), kernarg, sgprs {WorkGroup0/1/2, WaveIdx}
"""
import argparse
import json
import re
import sys

from prep_gdb import LLVM, build, run

NAMES = ("WorkGroup0", "WorkGroup1", "WorkGroup2", "WaveIdx")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out", help="output prefix")
    args = ap.parse_args()
    text = open(args.src).read()
    lines = text.split("\n")

    wgm = [i for i, ln in enumerate(lines) if ln.strip() == "label_WGM:"]
    if len(wgm) != 1:
        sys.exit("prep_gdb_aid: expected one label_WGM:, found %d" % len(wgm))
    msg = [i for i, ln in enumerate(lines[:wgm[0]]) if ln.strip().startswith("s_sendmsg_rtn_b32")
           and "MSG_RTN_GET_SE_AID_ID" in ln]
    if len(msg) > 1:
        sys.exit("prep_gdb_aid: more than one SE_AID_ID read before label_WGM")
    insert = {wgm[0] + 1: "rcd_aid_done:"}
    xccSgpr = None
    if msg:
        m = re.match(r"\s*s_sendmsg_rtn_b32 s(\d+), 135\b", lines[msg[0]])
        if not m or not lines[msg[0] + 1].strip().startswith("s_wait_kmcnt 0"):
            sys.exit("prep_gdb_aid: unexpected SE_AID_ID read: %s / %s" % (lines[msg[0]], lines[msg[0] + 1]))
        xccSgpr = int(m.group(1))
        insert[msg[0] + 2] = "rcd_aid_xcc:"
    labeled = []
    for i, ln in enumerate(lines):
        if i in insert:
            labeled.append(insert[i])
        labeled.append(ln)

    plain = build(text, args.out + ".plain")
    withLabel = build("\n".join(labeled), args.out)
    if plain != withLabel:
        sys.exit("prep_gdb_aid: the labels changed .text, refusing")

    syms = {}
    for ln in run(LLVM + "/llvm-nm", args.out + ".co").splitlines():
        parts = ln.split()
        if len(parts) == 3:
            syms[parts[2]] = int(parts[0], 16)
    kernel = re.search(r"^\.amdhsa_kernel (\S+)", text, re.M).group(1)
    entry = syms[kernel]
    endpgms = [int(m.group(1), 16) for m in re.finditer(
        r"s_endpgm\s+//\s*([0-9A-Fa-f]+):", run(LLVM + "/llvm-objdump", "-d", "--mcpu=gfx1250", args.out + ".co"))]
    if not endpgms:
        sys.exit("prep_gdb_aid: no s_endpgm")

    sgprs = {}
    for ln in lines:
        m = re.match(r"\.set sgpr(\w+), (\d+)$", ln.strip())
        if m and m.group(1) in NAMES and m.group(1) not in sgprs:
            sgprs[m.group(1)] = int(m.group(2))
    kernarg = int(re.search(r"\.kernarg_segment_size:\s+(\d+)", text).group(1))
    info = {"kernel": kernel, "bp_offset": syms["rcd_aid_done"] - entry,
            "xcc_offset": syms["rcd_aid_xcc"] - entry if xccSgpr is not None else None,
            "xcc_sgpr": xccSgpr, "exit_offset": max(endpgms) - entry, "kernarg": kernarg, "sgprs": sgprs}
    json.dump(info, open(args.out + ".json", "w"), indent=1)
    print("bp_offset=0x%x xcc_offset=%s xcc_sgpr=%s" % (
        info["bp_offset"], info["xcc_offset"] and hex(info["xcc_offset"]), xccSgpr))


if __name__ == "__main__":
    main()
