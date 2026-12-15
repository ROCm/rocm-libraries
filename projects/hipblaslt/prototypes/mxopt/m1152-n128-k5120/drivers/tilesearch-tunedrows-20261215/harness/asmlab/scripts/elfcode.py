# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Compare a kernel's machine code and descriptor between two AMDGPU code objects.

Usage: elfcode.py A.(co|hsaco|s) B.(co|hsaco|s) [KERNEL]
A .s is assembled first (lab.assemble). Bundles are unbundled. Prints whether the kernel
code bytes (symbol KERNEL, default: the only/first kernel) and its .kd descriptor match.
"""
import struct
import sys
from pathlib import Path


def symbols(path: Path) -> dict:
    d = path.read_bytes()
    shoff, = struct.unpack_from("<Q", d, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * shentsize) for i in range(shnum)]
    syms = []
    for s in secs:
        if s[1] != 2:  # SHT_SYMTAB
            continue
        strtab = secs[s[6]]
        for i in range(s[5] // 24):
            name, info, _, shndx, value, size = struct.unpack_from("<IBBHQQ", d, s[4] + i * 24)
            if shndx == 0 or shndx >= len(secs) or (info & 0xF) not in (1, 2):  # OBJECT/FUNC
                continue
            n = d[strtab[4] + name: d.index(b"\0", strtab[4] + name)].decode()
            syms.append((shndx, value, size, n))
    out = {}
    for shndx, value, size, n in syms:
        sec = secs[shndx]
        if size == 0:  # no .size directive (Tensile .s): extent up to the next symbol
            nxt = [v for h, v, _, _ in syms if h == shndx and v > value]
            size = (min(nxt) if nxt else sec[3] + sec[5]) - value
        off = sec[4] + value - sec[3]
        out[n] = d[off: off + size]
    return out


def load(p: str, cov: int = 5) -> Path:
    import lab
    path = Path(p)
    if path.suffix == ".s":
        return lab.assemble(path, cov)
    return lab.unbundle(path)


def main():
    import lab
    pb = load(sys.argv[2])
    a, b = symbols(load(sys.argv[1], lab.code_object_version(pb))), symbols(pb)
    names = [sys.argv[3]] if len(sys.argv) > 3 else [n for n in a if n + ".kd" in a]
    for n in names:
        for key in (n, n + ".kd"):
            x, y = a.get(key), b.get(key)
            if y is None:
                cand = [k for k in b if k.endswith(".kd") == key.endswith(".kd")]
                y = b[cand[0]] if len(cand) == 1 else None
            if key.endswith(".kd") and x and y:  # ignore kernel_code_entry_byte_offset
                x, y = x[:16] + x[24:], y[:16] + y[24:]
            diff = [i for i in range(min(len(x or b""), len(y or b""))) if x[i] != y[i]]
            if diff:
                print(f"  first differing byte offsets: {diff[:8]} ({len(diff)} total)")
            same = x == y
            pre = bool(x and y) and x[:min(len(x), len(y))] == y[:min(len(x), len(y))]
            print(f"{key[-40:]}: A {len(x) if x else None} B {len(y) if y else None} bytes, "
                  f"identical={same} common-prefix-identical={pre}")


if __name__ == "__main__":
    main()
