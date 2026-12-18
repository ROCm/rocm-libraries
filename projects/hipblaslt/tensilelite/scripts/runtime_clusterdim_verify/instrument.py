#!/usr/bin/env python3
"""Turn a generated GEMM kernel into a multicast-mask dump kernel.

The kernel runs unmodified from its entry through the multicast mask
computation. Right where the mask block ends, every wave writes one 32-byte
record to a debug buffer and exits:

  dword 0..3  WorkGroup0, WorkGroup1, WorkGroup2, WaveIdx   (kernel SGPRs)
  dword 4..6  mask0, mask1, mask2                           (kernel SGPRs)
  dword 7     ttmp6 (hardware cluster info: wg_x/y/z, nwg_x/y/z - 1)

mask0/mask1 are MulticastMask/- (combined, per-wave) or
MulticastMaskA/MulticastMaskB (split); mask2 is MulticastMaskMetadata when the
mask block sets it (sparse). Unused fields are written as 0xFFFFFFFF. The slot comes from an atomic
counter at buffer offset 0; records start at offset 64.

The debug buffer pointer is a new 8-byte kernel argument appended after the
original ones. The script refuses kernels where the dump would not reflect the
value the kernel uses: a mask SGPR written after the dump point, or a
kernarg pointer that is not exactly "base + 0x10" at the dump point.
"""
import argparse
import re
import sys

MASKS = (("MulticastMask", None), ("MulticastMaskA", "MulticastMaskB"))
METADATA = "MulticastMaskMetadata"  # declared with TDM metadata, set only for sparse
ARG_SHIFT = 0x10
RECORD_BYTES = 32
RECORD_BASE = 64


def fail(msg):
    sys.exit("instrument: " + msg)


def written_sgprs(line):
    """Named SGPRs written by an instruction line (its first operand)."""
    code = line.split("//")[0].strip()
    if not code or code.startswith((".", "/*")) or code.endswith(":"):
        return set()
    parts = code.split(None, 1)
    if len(parts) < 2:
        return set()
    dst = parts[1].split(",")[0]
    return set(re.findall(r"sgpr(\w+)", dst))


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
    masks = next((g for g in MASKS if g[0] in sets), None)
    if masks is None:
        fail("no multicast mask SGPR in %s" % args.src)
    for need in ("WorkGroup0", "WorkGroup1", "WorkGroup2", "WaveIdx", "KernArgAddress"):
        if need not in sets:
            fail("sgpr%s missing" % need)

    try:
        start = lines.index("/* Calculate multicast mask */")
    except ValueError:
        fail("no multicast mask block")
    end = start + 1
    while end < len(lines):
        s = lines[end].strip()
        if s.startswith("/*") and "multicast" not in s.lower():
            break
        end += 1
    blockWrites = set()
    for ln in lines[start:end]:
        blockWrites |= written_sgprs(ln)
    for mk in masks:
        if mk and mk not in blockWrites:
            fail("sgpr%s is not set inside the mask block" % mk)
    masks = masks + ((METADATA,) if METADATA in blockWrites else (None,))

    # The dump must see the value the kernel keeps using: no later writes.
    for i, ln in enumerate(lines[end:], end):
        bad = written_sgprs(ln) & {m for m in masks if m}
        if bad and ".set" not in ln:
            fail("sgpr%s written after the dump point (line %d): %s" % (bad.pop(), i + 1, ln.strip()))

    # The kernarg pointer must be shifted exactly once by 0x10 before the dump.
    shifts = [ln for ln in lines[:start] if "s[sgprKernArgAddress]" in ln and "Shift common args" in ln]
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

    pick = lambda n: "s[sgpr%s]" % n if n in sets else "0xffffffff"
    m0, m1, m2 = (pick(n) if n else "0xffffffff" for n in masks)
    ptr = 2 if sets["KernArgAddress"] != 2 else 4
    dump = [
        "/* MCAST_DUMP begin */",
        "s_set_vgpr_msb 0",
        "v_mov_b32 v4, s[sgprWorkGroup0]",
        "v_mov_b32 v5, s[sgprWorkGroup1]",
        "v_mov_b32 v6, s[sgprWorkGroup2]",
        "v_mov_b32 v7, s[sgprWaveIdx]",
        "v_mov_b32 v8, %s" % m0,
        "v_mov_b32 v9, %s" % m1,
        "v_mov_b32 v10, %s" % m2,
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
        "/* MCAST_DUMP end */",
    ]
    out = lines[:end] + dump + lines[end:]

    text = "\n".join(out)
    text = re.sub(r"(\.kernarg_segment_size:\s+)\d+", r"\g<1>%d" % newSize, text)
    argEntry = ("      - .name:            mcastDump\n"
                "        .size:            8\n"
                "        .offset:          %d\n"
                "        .value_kind:      by_value\n"
                "        .value_type:      u64\n" % dumpOffset)
    text, n = re.subn(r"(\n)(    \.group_segment_fixed_size:)", r"\1" + argEntry.replace("\\", "\\\\") + r"\2", text, count=1)
    if n != 1:
        fail("cannot append the dump argument to the metadata")
    text, n = re.subn(r"(\n)(\.end_amdhsa_kernel)", r"\1  .amdhsa_kernarg_size %d\n\2" % newSize, text, count=1)
    if n != 1:
        fail("no .end_amdhsa_kernel")
    open(args.dst, "w").write(text)

    name = re.search(r"^\.amdhsa_kernel (\S+)", text, re.M).group(1)
    print("kernel=%s kernarg=%d dump_offset=%d masks=%s" % (
        name, newSize, dumpOffset, ",".join(n for n in masks if n and n in sets)))


if __name__ == "__main__":
    main()
