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
"""
import argparse
import re
import sys

from instrument import ARG_SHIFT, RECORD_BYTES, RECORD_BASE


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
        "v_mov_b32 v6, s[sgprWorkGroup2]",
        "v_mov_b32 v7, s[sgprWaveIdx]",
        "s_sendmsg_rtn_b32 s%d, 135" % ptr,
        "s_wait_kmcnt 0",
        "v_mov_b32 v8, s%d" % ptr,
        "s_mov_b32 s%d, ttmp7" % ptr,
        "v_mov_b32 v9, s%d" % ptr,
        "s_mov_b32 s%d, ttmp9" % ptr,
        "v_mov_b32 v10, s%d" % ptr,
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
    print("kernel=%s kernarg=%d dump_offset=%d remap=%d" % (name, newSize, dumpOffset, bool(remapEnd)))


if __name__ == "__main__":
    main()
