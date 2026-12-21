#!/usr/bin/env python3
"""Turn a generated GEMM kernel into a cluster-AID-remap dump kernel.

The kernel runs unmodified from its entry through the WorkGroup mapping
(ClusterAIDRemap, or its skip). Right before "label_TDMInitA:", where every
cluster kernel lands with its final WorkGroup0/1 (and ClusterAIDRemap ends),
every wave writes one 32-byte record to a debug buffer and exits:

  dword 0..3  WorkGroup0, WorkGroup1, WorkGroup2, WaveIdx   (kernel SGPRs, after remap)
  dword 4     s_sendmsg_rtn_b32 135 (MSG_RTN_GET_SE_AID_ID, [31:16] = XCC)
  dword 5..7  ttmp7, ttmp9, ttmp6 (hardware cluster id and wg / nwg inside the cluster)

ttmp6/7/9 give the WorkGroup0/1 the hardware launched before the remap. The
record layout, debug buffer argument and atomic slot are the same as
instrument.py.

With --masks, dword 4..6 instead hold mask0, mask1, mask2 as instrument.py
names them: the multicast masks the kernel uses from label_TDMInitA: on, i.e.
recomputed for the remapped cluster position, or the prologue's where the
remap is skipped. Dword 2 then holds (WorkGroup2 << 16) | GSUSumIdx: with
GSU > 1, WorkGroup1 is already the N tile here, so GSUSumIdx tells the split
apart.
"""
import argparse
import re
import sys

from instrument import ARG_SHIFT, RECORD_BYTES, RECORD_BASE, MASKS, METADATA, written_sgprs


def fail(msg):
    sys.exit("instrument_aid: " + msg)


def dump_point(lines, fail):
    """Index of label_TDMInitA:, the first line after the WorkGroup mapping, and
    whether ClusterAIDRemap (which ends right before it) is in the kernel."""
    tdm = [i for i, ln in enumerate(lines) if ln.strip() == "label_TDMInitA:"]
    if len(tdm) != 1:
        fail("expected one label_TDMInitA:, found %d" % len(tdm))
    remapEnd = [i for i, ln in enumerate(lines) if ln.strip() == "label_ClusterAIDRemapEnd:"]
    if len(remapEnd) > 1:
        fail("more than one ClusterAIDRemap")
    if remapEnd and remapEnd[0] != tdm[0] - 1:
        fail("label_ClusterAIDRemapEnd: is not right before label_TDMInitA:")
    return tdm[0], bool(remapEnd)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--masks", action="store_true", help="dump the multicast masks instead of XCC and ttmp7/9")
    args = ap.parse_args()
    lines = open(args.src).read().split("\n")

    sets = {}
    for ln in lines:
        m = re.match(r"\.set sgpr(\w+), (\d+)$", ln.strip())
        if m and m.group(1) not in sets:
            sets[m.group(1)] = int(m.group(2))
    for need in ("WorkGroup0", "WorkGroup1", "WorkGroup2", "WaveIdx", "KernArgAddress"):
        if need not in sets:
            fail("sgpr%s missing" % need)

    at, remapEnd = dump_point(lines, fail)

    if args.masks:
        masks = next((g for g in MASKS if g[0] in sets), None)
        if masks is None:
            fail("no multicast mask SGPR in %s" % args.src)
        if "GSUSumIdx" not in sets:
            fail("sgprGSUSumIdx missing")
        before = set().union(*(written_sgprs(ln) for ln in lines[:at]))
        masks = masks + ((METADATA,) if METADATA in before else (None,))
        for i, ln in enumerate(lines[at:], at):
            bad = written_sgprs(ln) & {m for m in masks if m}
            if bad and ".set" not in ln:
                fail("sgpr%s written after the dump point (line %d): %s" % (bad.pop(), i + 1, ln.strip()))

    shifts = [ln for ln in lines[:at] if "s[sgprKernArgAddress]" in ln and "Shift common args" in ln]
    if len(shifts) != 1 or "0x10" not in shifts[0]:
        fail("unexpected kernarg shift: %s" % shifts)

    kernargSize = None
    for ln in lines:
        m = re.match(r"\s*\.kernarg_segment_size:\s+(\d+)", ln)
        if m:
            kernargSize = int(m.group(1))
    if kernargSize is None:
        fail("no .kernarg_segment_size")
    dumpOffset = (kernargSize + 7) & ~7
    newSize = dumpOffset + 8
    loadOffset = dumpOffset - ARG_SHIFT

    ptr = 2 if sets["KernArgAddress"] != 2 else 4
    dump = [
        "/* AID_DUMP begin */",
        "s_set_vgpr_msb 0",
        "v_mov_b32 v4, s[sgprWorkGroup0]",
        "v_mov_b32 v5, s[sgprWorkGroup1]",
    ]
    if args.masks:
        dump += [
            "s_lshl_b32 s%d, s[sgprWorkGroup2], 16" % ptr,
            "s_or_b32 s%d, s%d, s[sgprGSUSumIdx]" % (ptr, ptr),
            "v_mov_b32 v6, s%d" % ptr,
        ]
    else:
        dump += ["v_mov_b32 v6, s[sgprWorkGroup2]"]
    dump += ["v_mov_b32 v7, s[sgprWaveIdx]"]
    if args.masks:
        dump += ["v_mov_b32 v%d, %s" % (8 + i, "s[sgpr%s]" % n if n else "0xffffffff")
                 for i, n in enumerate(masks)]
    else:
        dump += [
            "s_sendmsg_rtn_b32 s%d, 135" % ptr,
            "s_wait_kmcnt 0",
            "v_mov_b32 v8, s%d" % ptr,
            "s_mov_b32 s%d, ttmp7" % ptr,
            "v_mov_b32 v9, s%d" % ptr,
            "s_mov_b32 s%d, ttmp9" % ptr,
            "v_mov_b32 v10, s%d" % ptr,
        ]
    dump += [
        "s_mov_b32 s%d, ttmp6" % ptr,
        "v_mov_b32 v11, s%d" % ptr,
        "s_mov_b32 exec_lo, 1",
        "s_mov_b32 exec_hi, 0",
        "s_nop 15",
        "s_wait_alu depctr_va_vdst(0)",
        "s_load_b64 s[%d:%d], s[sgprKernArgAddress:sgprKernArgAddress+1], %d" % (ptr, ptr + 1, loadOffset),
        "s_wait_kmcnt 0",
        "v_mov_b32 v12, 0",
        "v_mov_b32 v13, 1",
        "s_nop 15",
        "s_wait_alu depctr_va_vdst(0)",
        "global_atomic_add_u32 v14, v12, v13, s[%d:%d] th:TH_ATOMIC_RETURN scope:SCOPE_SYS" % (ptr, ptr + 1),
        "s_wait_loadcnt 0",
        "v_lshlrev_b32 v14, %d, v14" % (RECORD_BYTES.bit_length() - 1),
        "v_add_nc_u32 v14, %d, v14" % RECORD_BASE,
        "s_nop 15",
        "s_wait_alu depctr_va_vdst(0)",
        "global_store_b128 v14, v[4:7], s[%d:%d] scope:SCOPE_SYS" % (ptr, ptr + 1),
        "global_store_b128 v14, v[8:11], s[%d:%d] offset:16 scope:SCOPE_SYS" % (ptr, ptr + 1),
        "s_wait_storecnt 0",
        "s_endpgm",
        "/* AID_DUMP end */",
    ]
    out = lines[:at] + dump + lines[at:]

    text = "\n".join(out)
    text = re.sub(r"(\.kernarg_segment_size:\s+)\d+", r"\g<1>%d" % newSize, text)
    argEntry = ("      - .name:            mcastDump\n"
                "        .size:            8\n"
                "        .offset:          %d\n"
                "        .value_kind:      by_value\n"
                "        .value_type:      u64\n" % dumpOffset)
    text, n = re.subn(r"(\n)(    \.group_segment_fixed_size:)", r"\1" + argEntry + r"\2", text, count=1)
    if n != 1:
        fail("cannot append the dump argument to the metadata")
    text, n = re.subn(r"(\n)(\.end_amdhsa_kernel)", r"\1  .amdhsa_kernarg_size %d\n\2" % newSize, text, count=1)
    if n != 1:
        fail("no .end_amdhsa_kernel")
    open(args.dst, "w").write(text)

    name = re.search(r"^\.amdhsa_kernel (\S+)", text, re.M).group(1)
    print("kernel=%s kernarg=%d dump_offset=%d remap=%d%s" % (
        name, newSize, dumpOffset, bool(remapEnd),
        " masks=%s" % ",".join(n for n in masks if n) if args.masks else ""))


if __name__ == "__main__":
    main()
