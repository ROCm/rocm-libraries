#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Code objects name no path of the machine that built them.

Every code object jitkc writes here (a compile, a compile with line tables, the AOT objects of `jitkc hipdnn
--aot`) must have no DT_RUNPATH / DT_RPATH entry in its dynamic section and no absolute path anywhere in the file:
no "/home", no install prefix of the SDK the build uses, no string that reads as an absolute POSIX or Windows path.
The link passes -fno-rtlib-add-rpath (codegen/toolchain.h, LINK_OPTIONS); without it clang's link driver adds its
runtime-library directories as DT_RUNPATH. Self-tests first: a planted DT_RUNPATH and a planted path string must be
reported.

usage: check_no_build_paths.py BUILD_DIR [SDK_PREFIX ...]   (ctest jitkc_no_build_paths)
"""
import json
import os
import re
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(B, "tools"))
import jitkc_ctypes  # noqa: E402

build = os.path.abspath(sys.argv[1])
PREFIXES = [os.path.realpath(p).encode() for p in sys.argv[2:] if p]
PREFIXES += [p.encode() for p in sys.argv[2:] if p]
JITKC = jitkc_ctypes.jitkc_path(build)
tmp = tempfile.mkdtemp(prefix="jitkc-no-build-paths-")
fails = []

DT_RPATH, DT_RUNPATH = 15, 29
# A printable run that reads as an absolute path: "/a/b..." (two components at least; not a URL's "//host/..."
# as in the .comment section's compiler identification) or "C:\..." / "C:/...".
ABS_POSIX = re.compile(rb"(?<![\w.+:/-])/[\w.+-]+(?:/[\w.+-]+)+")
ABS_WIN = re.compile(rb"(?<![\w])[A-Za-z]:[\\/][\w.+ -]+")


def check(name, ok, detail=""):
    print("%-64s %s" % (name, "PASS" if ok else "FAIL  " + str(detail)[:600]))
    if not ok:
        fails.append(name)


def dynamic_tags(data):
    """The d_tag of every entry of the SHT_DYNAMIC section(s) of an ELF64 little-endian file."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    tags = []
    for i in range(shnum):
        _name, typ, _flags, _addr, off, size = struct.unpack_from(
            "<IIQQQQ", data, shoff + i * shentsize
        )
        if typ == 6:  # SHT_DYNAMIC
            for e in range(off, off + size, 16):
                (tag,) = struct.unpack_from("<q", data, e)
                tags.append(tag)
                if tag == 0:
                    break
    return tags


def string_sections(data):
    """[(name, bytes)] of the sections that hold text: string tables (SHT_STRTAB), notes (SHT_NOTE: the kernel
    metadata), .comment and the DWARF string sections. The absolute-path pattern is matched there only: code and
    data bytes can read as "/xY/z" by chance (a bf16 conv's .text did)."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    hdrs = [
        struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)
    ]
    stro = hdrs[shstrndx][4]
    out = []
    for name_off, typ, _flags, _addr, off, size in hdrs:
        name = data[stro + name_off : data.index(b"\0", stro + name_off)].decode()
        if typ in (3, 7) or name in (".comment", ".debug_str", ".debug_line_str"):
            out.append((name, data[off : off + size]))
    return out


def problems(data):
    """What makes a code object name a build-machine path (empty: nothing)."""
    out = []
    tags = dynamic_tags(data)
    if DT_RUNPATH in tags:
        out.append("DT_RUNPATH")
    if DT_RPATH in tags:
        out.append("DT_RPATH")
    if b"/home" in data:
        out.append("'/home'")
    for p in PREFIXES:
        if len(p) > 1 and p in data:
            out.append("SDK prefix %r" % p.decode(errors="replace"))
    for name, body in string_sections(data):
        for pattern in (ABS_POSIX, ABS_WIN):
            m = pattern.search(body)
            if m:
                out.append(
                    "absolute path %r in %s"
                    % (m.group(0)[:80].decode(errors="replace"), name)
                )
    return out


def plant(data, section, text):
    """data with the start of a section's contents overwritten by text (NUL-terminated)."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    hdrs = [
        struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)
    ]
    stro = hdrs[shstrndx][4]
    for name_off, _typ, _flags, _addr, off, size in hdrs:
        if (
            data[stro + name_off : data.index(b"\0", stro + name_off)].decode()
            == section
        ):
            assert len(text) + 1 <= size, (section, size)
            return data[:off] + text + b"\0" + data[off + len(text) + 1 :]
    raise KeyError(section)


def jitkc(*args):
    r = subprocess.run([JITKC] + list(args), capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"ok": False, "raw": r.stdout[:300] + r.stderr[:300]}


objects = []  # (label, path)
vadd = os.path.join(B, "examples", "vector_add", "vector_add.jitkcd.json")
dl = os.path.join(B, "tests", "debug_lines", "debug_lines.jitkcd.json")
for target in ("gfx942", "gfx1151"):
    for desc, knobs, label in (
        (vadd, [], "vector_add"),
        (dl, ["--knob", "case=std"], "std import"),
    ):
        for extra, how in (([], "default"), (["--debug-lines"], "line tables")):
            o = os.path.join(
                tmp,
                "%s-%s-%s"
                % (os.path.basename(desc).split(".")[0], target, how.replace(" ", "_")),
            )
            j = jitkc("compile", desc, "--target", target, *knobs, "-o", o, *extra)
            check("compiles: %s %s %s" % (label, target, how), j.get("ok") is True, j)
            if os.path.exists(o + ".co"):
                objects.append(("%s %s %s" % (label, target, how), o + ".co"))
aot = os.path.join(tmp, "aot")
j = jitkc(
    "hipdnn",
    os.path.join(B, "tests", "kernels", "rownorm", "rownorm.jitkcd.json"),
    "-o",
    aot,
    "--arch",
    "gfx942,gfx1151",
    "--aot",
    "--aot-select",
    "defaults",
)
check("jitkc hipdnn --aot writes code objects", j.get("ok") is True, j)
aot_cos = sorted(
    os.path.join(d, f) for d, _, fs in os.walk(aot) for f in fs if f.endswith(".co")
)
check("jitkc hipdnn --aot: at least one object per arch", len(aot_cos) >= 2, aot_cos)
objects += [("aot " + os.path.relpath(p, aot), p) for p in aot_cos]

# Self-tests: a planted DT_RUNPATH (the dynamic section's terminator retagged) and a planted path are found.
if objects:
    data = bytearray(open(objects[0][1], "rb").read())
    check(
        "self-test: a clean object passes",
        problems(bytes(data)) == [],
        problems(bytes(data)),
    )
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    planted = bytearray(data)
    for i in range(shnum):
        _n, typ, _f, _a, off, size = struct.unpack_from(
            "<IIQQQQ", planted, shoff + i * shentsize
        )
        if typ == 6:
            for e in range(off, off + size, 16):
                if struct.unpack_from("<q", planted, e)[0] == 0:
                    struct.pack_into("<q", planted, e, DT_RUNPATH)
                    break
    check(
        "self-test: a planted DT_RUNPATH fails",
        "DT_RUNPATH" in problems(bytes(planted)),
        problems(bytes(planted)),
    )
    for s in (b"/opt/rocm/lib/llvm/lib", b"C:\\rocm\\lib"):
        for sec in (".comment", ".dynstr"):
            p = problems(plant(bytes(data), sec, s))
            check("self-test: %r planted in %s fails" % (s.decode(), sec), p != [], p)
    p = problems(bytes(data) + b"\0/home/someone/x\0")
    check("self-test: '/home' anywhere in the file fails", p != [], p)
    # Code bytes can read as a path ("/oH5/a" in a bf16 depthwise conv's .text on gfx1151): not reported.
    p = problems(plant(bytes(data), ".text", b"/oH5/a"))
    check("self-test: path-like bytes in .text pass", p == [], p)
    if PREFIXES:
        p = problems(bytes(data) + b"\0" + PREFIXES[0] + b"\0")
        check("self-test: the SDK prefix fails", any("SDK prefix" in x for x in p), p)

for label, path in objects:
    p = problems(open(path, "rb").read())
    check("no build-machine path: " + label, p == [], p)

if fails:
    print("FAILED: %d" % len(fails))
    sys.exit(1)
print("all passed (%d code objects)" % len(objects))
