#!/usr/bin/env python3
"""Comment out everything in the main loop except TDM, descriptor math, L2 prefetch, barriers,
s_wait_tensorcnt, s_wait_alu/s_nop and loop control.

usage: make_tdmonly.py <in.s> <out.s>
"""
import re
import sys

src, dst = sys.argv[1:]
lines = open(src).read().split("\n")

begin = next(i for i, l in enumerate(lines) if l.startswith("label_LoopBeginL:"))
end = next(i for i, l in enumerate(lines) if re.match(r"\s*s_cbranch_scc0\s+label_LoopBeginL\b", l))

DROP_PREFIX = ("v_wmma", "ds_", "s_wait_dscnt", "v_xor_b32", "v_add_nc_u32")
KEEP_PREFIX = ("tensor_", "s_wait_tensorcnt", "s_barrier", "s_wait_alu", "s_nop",
               "global_prefetch", "flat_prefetch", "v_add_co_u32", "v_add_co_ci_u32")


def mnem(line):
    s = line.strip()
    if not s or s.startswith(("//", "/*", ".", ";")) or s.endswith(":") or re.match(r"^\w+:", s):
        return None
    return s.split()[0]


def uses_vgpr(line):
    code = line.split("//")[0]
    return bool(re.search(r"\bv\[|\bv\d+\b|vgpr", code))


decision = {}
for i in range(begin, end + 1):
    m = mnem(lines[i])
    if m is None:
        continue
    if m == "s_set_vgpr_msb":
        decision[i] = "msb"
    elif m.startswith(DROP_PREFIX):
        decision[i] = "drop"
    elif m.startswith(KEEP_PREFIX) or m.startswith("s_"):
        decision[i] = "keep"
    else:
        raise SystemExit(f"unclassified line {i + 1}: {lines[i]}")

msb_lines = [i for i, d in decision.items() if d == "msb"]
keep_msb = set()


def nearest_msb_before(i):
    prev = [j for j in msb_lines if j < i]
    return prev[-1] if prev else msb_lines[-1]


for i, d in decision.items():
    if d == "keep" and (uses_vgpr(lines[i]) or mnem(lines[i]).startswith("s_cbranch")):
        keep_msb.add(nearest_msb_before(i))
keep_msb.add(msb_lines[-1])

out = list(lines)
counts = {"keep": 0, "drop": 0, "msb_keep": 0, "msb_drop": 0, "va_vdst_fixed": 0}
for i, d in decision.items():
    if d == "drop" or (d == "msb" and i not in keep_msb):
        out[i] = "// TDMONLY " + lines[i]
        counts["drop" if d == "drop" else "msb_drop"] += 1
    else:
        counts["keep" if d == "keep" else "msb_keep"] += 1
        if re.search(r"depctr_va_vdst\(\d+\)", lines[i]):
            out[i] = re.sub(r"depctr_va_vdst\(\d+\)", "depctr_va_vdst(0)", lines[i])
            counts["va_vdst_fixed"] += 1

kept_msb = sorted(keep_msb)
msb_re = re.compile(r"^(\s*s_set_vgpr_msb\s+)(\S+)")
prev_low = int(msb_re.match(lines[kept_msb[-1]]).group(2), 0) & 0xFF
for i in kept_msb:
    m = msb_re.match(out[i])
    low = int(m.group(2), 0) & 0xFF
    out[i] = msb_re.sub(lambda mm: f"{mm.group(1)}{(prev_low << 8) | low}", out[i], count=1)
    prev_low = low

open(dst, "w").write("\n".join(out))
print(f"loop lines {begin + 1}-{end + 1}", counts)
