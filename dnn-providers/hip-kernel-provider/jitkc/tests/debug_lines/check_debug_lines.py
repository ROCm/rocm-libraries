#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU checks of source-line tables (jitkc compile --debug-lines, JITKC_COMPILE_DEBUG_LINES, JITKC_DEBUG_LINES=1):

- the code is unchanged: every ELF section but .debug_* (and the section-name table) is byte-identical, at the same
  address, with and without line tables; the metadata differs only in its key and the object's size and digest; the
  default compile has no .debug_*;
- the key: --debug-lines changes it, `jitkc key --debug-lines` predicts it, JITKC_DEBUG_LINES=1 gives the same key
  and bytes as --debug-lines; two compiles give the same bytes; --emit isa does not change the object and its
  listing still matches it;
- the lines (llvm-dwarfdump, llvm-objdump): instructions map to the debug_lines.jitkc lines tagged "line:<tag>" for a
  plain kernel, a std-importing kernel (std/math.lua rows, inline frames called from the kernel lines, a jkl closure
  passed to std.reduce at its own kernel line), a noinline jitkc.func (its own function rows, the call at the call
  line) and an inline one (inline frames at the call line); file names are relative, the compilation directory ".".

usage: check_debug_lines.py BUILD_DIR [LLVM_BIN_DIR]   (ctest jitkc_debug_lines). Without llvm-dwarfdump and
llvm-objdump in LLVM_BIN_DIR the DWARF checks cannot run: the script runs the rest and fails, naming the tools.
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
LLVM_BIN = sys.argv[2] if len(sys.argv) > 2 else ""
JITKC = jitkc_ctypes.jitkc_path(build)
DESC = os.path.join(HERE, "debug_lines.jitkcd.json")
KERNEL = "debug_lines.jitkc"
TARGETS = ("gfx942", "gfx1151")
tmp = tempfile.mkdtemp(prefix="jitkc-debug-lines-")
fails = []


def check(name, ok, detail=""):
    print("%-60s %s" % (name, "PASS" if ok else "FAIL  " + str(detail)[:600]))
    if not ok:
        fails.append(name)


def tool(name):
    exe = os.path.join(LLVM_BIN, name + (".exe" if os.name == "nt" else ""))
    return exe if LLVM_BIN and os.path.isfile(exe) else None


DWARFDUMP, OBJDUMP = tool("llvm-dwarfdump"), tool("llvm-objdump")

# The tagged lines of the kernel file ("-- line:<tag>").
LINES = {}
for n, text in enumerate(
    open(os.path.join(HERE, KERNEL), encoding="utf-8").read().splitlines(), 1
):
    m = re.search(r"-- line:(\w+)", text)
    if m:
        LINES[m.group(1)] = n


def jitkc(*args, env=None):
    e = dict(os.environ)
    e.pop("JITKC_DEBUG_LINES", None)
    e.update(env or {})
    r = subprocess.run([JITKC] + list(args), capture_output=True, text=True, env=e)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"ok": False, "raw": r.stdout[:300] + r.stderr[:300]}


def compile_case(c, target, tag, *extra, env=None):
    o = os.path.join(tmp, "%s.%s.%s" % (c, target, tag))
    j = jitkc(
        "compile",
        DESC,
        "--target",
        target,
        "--knob",
        "case=" + c,
        "-o",
        o,
        *extra,
        env=env
    )
    out = {"j": j, "co": b"", "meta": {}, "s": ""}
    if os.path.exists(o + ".co"):
        out["co"] = open(o + ".co", "rb").read()
        out["path"] = o + ".co"
        out["meta"] = json.load(open(o + ".json"))
    if os.path.exists(o + ".s"):
        out["s"] = open(o + ".s").read()
    return out


def sections(data):
    """[(name, address, bytes)] of an ELF64 little-endian code object (NOBITS: empty bytes), in file order."""
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    hdrs = [
        struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)
    ]
    stro = hdrs[shstrndx][4]
    out = []
    for name_off, typ, _flags, addr, off, size in hdrs:
        name = data[stro + name_off : data.index(b"\0", stro + name_off)].decode()
        out.append((name, addr, b"" if typ == 8 else data[off : off + size]))
    return out


def code_sections(data):
    return [
        s
        for s in sections(data)
        if not s[0].startswith(".debug_") and s[0] != ".shstrtab"
    ]


def line_rows(path):
    """[(address, file, line)] of the code object's line table (llvm-dwarfdump --debug-line)."""
    text = subprocess.run(
        [DWARFDUMP, "--debug-line", path], capture_output=True, text=True
    ).stdout
    dirs = {
        int(m.group(1)): m.group(2)
        for m in re.finditer(r'include_directories\[\s*(\d+)\] = "([^"]*)"', text)
    }
    files, rows = {}, []
    for m in re.finditer(
        r'file_names\[\s*(\d+)\]:\s*\n\s*name:\s*"([^"]*)"\s*\n\s*dir_index:\s*(\d+)',
        text,
    ):
        d = dirs.get(int(m.group(3)), "?")
        files[int(m.group(1))] = (
            d + "/" + m.group(2) if d not in ("", ".") else m.group(2)
        )
    for m in re.finditer(r"^0x([0-9a-f]+)\s+(\d+)\s+\d+\s+(\d+)\s", text, re.M):
        rows.append(
            (int(m.group(1), 16), files.get(int(m.group(3)), "?"), int(m.group(2)))
        )
    return rows, text


def instructions(path):
    """{function: [(address, mnemonic)]} (llvm-objdump -d)."""
    text = subprocess.run([OBJDUMP, "-d", path], capture_output=True, text=True).stdout
    fns, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if m:
            cur = fns.setdefault(m.group(1), [])
            continue
        m = re.match(r"^\s+(\w+).*//\s*([0-9A-F]+):", line)
        if m and cur is not None:
            cur.append((int(m.group(2), 16), m.group(1)))
    return fns


def line_of(rows, addr):
    """(file, line) of the row covering addr: the last row at or below it."""
    best = None
    for a, f, ln in rows:
        if a <= addr and (best is None or a >= best[0]):
            best = (a, f, ln)
    return (best[1], best[2]) if best else (None, None)


def lines_of(rows, insts, pred):
    return {line_of(rows, a) for a, mn in insts if pred(mn)}


def inline_call_lines(path):
    """[(name of the inlined scope, call line)] of every DW_TAG_inlined_subroutine (llvm-dwarfdump --debug-info)."""
    text = subprocess.run(
        [DWARFDUMP, "--debug-info", path], capture_output=True, text=True
    ).stdout
    out = []
    for block in text.split("DW_TAG_inlined_subroutine")[1:]:
        origin = re.search(
            r"DW_AT_abstract_origin\s+\(0x[0-9a-f]+ \"([^\"]+)\"\)", block
        )
        call = re.search(r"DW_AT_call_line\s+\((\d+)\)", block)
        if call:
            out.append((origin.group(1) if origin else "?", int(call.group(1))))
    return out, text


check("kernel file tags every checked line", len(LINES) == 8, LINES)
for target in TARGETS:
    for c in ("plain", "std", "func", "func_inline"):
        name = "%s %s" % (c, target)
        off = compile_case(c, target, "off")
        on = compile_case(c, target, "on", "--debug-lines")
        if not (off["j"].get("ok") and on["j"].get("ok")):
            check(name + ": compiles", False, (off["j"], on["j"]))
            continue
        # The code is unchanged; only .debug_* sections are added.
        check(
            name + ": default object has no .debug_*",
            not any(s[0].startswith(".debug_") for s in sections(off["co"])),
        )
        names_on = [s[0] for s in sections(on["co"])]
        check(
            name + ": line tables add .debug_line and .debug_info",
            ".debug_line" in names_on and ".debug_info" in names_on,
            names_on,
        )
        a, b = code_sections(off["co"]), code_sections(on["co"])
        check(
            name + ": every other section identical (name, address, bytes)",
            a == b,
            [
                (x[0], y[0], x[1], y[1], len(x[2]), len(y[2]))
                for x, y in zip(a, b)
                if x != y
            ][:4],
        )
        ma, mb = json.loads(json.dumps(off["meta"])), json.loads(json.dumps(on["meta"]))
        ka, kb = ma.pop("key", None), mb.pop("key", None)
        for m, co in ((ma, off["co"]), (mb, on["co"])):
            obj = m.get("code_object", {})
            check(
                name + ": metadata code_object.bytes is the object's size",
                obj.pop("bytes", None) == len(co),
            )
            obj.pop("fnv1a64", None)
        check(
            name
            + ": metadata identical but for the key and the object's size and digest",
            ma == mb,
        )
        check(
            name + ": the key differs",
            ka != kb and ka == off["j"].get("key") and kb == on["j"].get("key"),
        )
        if c != "std":
            continue
        # Keys, determinism, the environment variable and the ISA listing, on the std case.
        k_on = jitkc(
            "key", DESC, "--target", target, "--knob", "case=std", "--debug-lines"
        )
        k_off = jitkc("key", DESC, "--target", target, "--knob", "case=std")
        check(
            name + ": jitkc key [--debug-lines] predicts both keys",
            k_on.get("key") == kb and k_off.get("key") == ka,
            (k_on, k_off),
        )
        again = compile_case(c, target, "again", "--debug-lines")
        check(name + ": line tables are deterministic", again["co"] == on["co"])
        env = compile_case(c, target, "env", env={"JITKC_DEBUG_LINES": "1"})
        check(
            name + ": JITKC_DEBUG_LINES=1 equals --debug-lines",
            env["co"] == on["co"] and env["j"].get("key") == kb,
            env["j"],
        )
        isa = compile_case(c, target, "isa", "--debug-lines", "--emit", "isa,llvm")
        check(name + ": --emit isa does not change the object", isa["co"] == on["co"])
        check(
            name + ": the listing matches the object and carries .loc",
            isa["s"].startswith("; jitkc: LLVM's listing, checked against")
            and "\t.loc\t" in isa["s"],
            isa["s"][:200],
        )
        if DWARFDUMP is None or OBJDUMP is None:
            continue
        rows, text = line_rows(on["path"])
        names = sorted({f for _, f, _ in rows})
        dirs = re.findall(r'include_directories\[\s*\d+\] = "([^"]*)"', text)
        check(
            name
            + ': file names are the chunk names (relative), compilation directory "."',
            names[0] == KERNEL
            and "std/math.lua" in names
            and all(n.startswith("std/") for n in names[1:])
            and dirs[:1] == ["."]
            and all(d in (".", "std") for d in dirs),
            (names, dirs),
        )

    if DWARFDUMP is None or OBJDUMP is None:
        continue
    o = {
        c: compile_case(c, target, "on", "--debug-lines")
        for c in ("plain", "std", "func", "func_inline")
    }
    k = "debug_lines"
    # plain: the multiply and the store at their lines.
    rows, insts = line_rows(o["plain"]["path"])[0], instructions(o["plain"]["path"])
    mul = lines_of(rows, insts[k], lambda mn: mn.startswith("v_mul_f32"))
    store = lines_of(rows, insts[k], lambda mn: mn.startswith("global_store"))
    check(
        "plain %s: v_mul_f32 at line:plain_mul" % target,
        mul == {(KERNEL, LINES["plain_mul"])},
        mul,
    )
    check(
        "plain %s: global_store at line:plain_store" % target,
        store == {(KERNEL, LINES["plain_store"])},
        store,
    )
    # std: rows in std/math.lua inlined at the tanh line and std/reduce.lua at the wave line; the closure's add
    # at its own kernel line; the store at its line.
    path = o["std"]["path"]
    rows, insts = line_rows(path)[0], instructions(path)
    files = {f for _, f, _ in rows}
    check(
        "std %s: rows in std/math.lua and the reduction's module" % target,
        "std/math.lua" in files and len(files - {KERNEL, "std/math.lua"}) >= 1,
        files,
    )
    calls, _ = inline_call_lines(path)
    check(
        "std %s: std/math.lua inlined at line:std_tanh" % target,
        ("std/math.lua", LINES["std_tanh"]) in calls,
        calls,
    )
    # The innermost module that built the op: std/reduce.lua, or std/shuffle.lua for a DPP peer (RDNA).
    check(
        "std %s: a std module inlined at line:std_wave" % target,
        any(f.startswith("std/") and ln == LINES["std_wave"] for f, ln in calls),
        calls,
    )
    adds = lines_of(rows, insts[k], lambda mn: mn.startswith("v_add_f32"))
    check(
        "std %s: the closure's adds at line:std_wave" % target,
        (KERNEL, LINES["std_wave"]) in adds,
        adds,
    )
    store = lines_of(rows, insts[k], lambda mn: mn.startswith("global_store"))
    check(
        "std %s: global_store at line:std_store" % target,
        store == {(KERNEL, LINES["std_store"])},
        store,
    )
    # func (noinline): its own function, rows at its body lines; the call at the call line.
    path = o["func"]["path"]
    rows, insts = line_rows(path)[0], instructions(path)
    fn = insts.get("__jitkc_fn_cube", [])
    muls = lines_of(rows, fn, lambda mn: mn.startswith("v_mul_f32"))
    check(
        "func %s: the device function's multiplies at line:func_sq / line:func_ret"
        % target,
        muls == {(KERNEL, LINES["func_sq"]), (KERNEL, LINES["func_ret"])},
        muls,
    )
    call = lines_of(rows, insts[k], lambda mn: mn.startswith("s_swappc"))
    check(
        "func %s: the call at line:func_call" % target,
        call == {(KERNEL, LINES["func_call"])},
        call,
    )
    # func_inline: the body inlined at the call line (two calls), its rows at the body lines.
    path = o["func_inline"]["path"]
    rows, insts = line_rows(path)[0], instructions(path)
    calls, _ = inline_call_lines(path)
    check(
        "func_inline %s: cube inlined twice at line:func_call" % target,
        calls.count(("cube", LINES["func_call"])) == 2,
        calls,
    )
    muls = lines_of(rows, insts[k], lambda mn: mn.startswith("v_mul_f32"))
    check(
        "func_inline %s: the multiplies at line:func_sq / line:func_ret" % target,
        muls == {(KERNEL, LINES["func_sq"]), (KERNEL, LINES["func_ret"])},
        muls,
    )

# The C API: JITKC_COMPILE_DEBUG_LINES gives --debug-lines' key; an unknown flag bit is rejected.
L = jitkc_ctypes.Api(build)
ctx = L.context()
st, kh, d = L.kernel_file(ctx, DESC)
st2, kn, _ = L.knobs(kh, json.dumps({"case": "std"}))
st3, art, d3 = L.compile(
    ctx, kh, kn, TARGETS[0], flags=jitkc_ctypes.COMPILE_DEBUG_LINES
)
key = L.key(art) if st3 == jitkc_ctypes.OK else None
ref = jitkc(
    "key", DESC, "--target", TARGETS[0], "--knob", "case=std", "--debug-lines"
).get("key")
check(
    "C API: JITKC_COMPILE_DEBUG_LINES gives the --debug-lines key",
    key is not None and key == ref,
    (st3, d3, key, ref),
)
st4, _, d4 = L.compile(ctx, kh, kn, TARGETS[0], flags=0x80)
check(
    "C API: an unknown flags bit is an invalid argument",
    st4 == 1 and "flags" in d4,
    (st4, d4),
)

if fails:
    print("FAILED: %d" % len(fails))
    sys.exit(1)
if DWARFDUMP is None or OBJDUMP is None:
    print(
        "FAILED: the DWARF checks need llvm-dwarfdump and llvm-objdump in %r" % LLVM_BIN
    )
    sys.exit(1)
print("all passed")
