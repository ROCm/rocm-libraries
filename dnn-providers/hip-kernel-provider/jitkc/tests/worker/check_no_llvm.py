#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""libjitkc links no LLVM (every compile runs in jitkc-worker) and exports only the C API; the compiler
executables use LLVM through its C API only.

  check_no_llvm.py <libjitkc.so | jitkc.dll> [--readobj llvm-readobj]
  check_no_llvm.py --compiler <jitkc-worker> [<jitkc> ...] [--readobj llvm-readobj]

--compiler: each executable links the LLVM shared library and comgr, and no LLD, clang or LLVM component
library. On Linux (libLLVM) it also references no LLVM / lld C++ symbol (only LLVM* C functions and amd_comgr_*)
and defines no LLVM / lld code. On Windows it delay-loads LLVM-C.dll (LLVM's C API library) and comgr, which it
loads itself by absolute path, and imports no other LLVM, LLD or clang DLL.

Linux (readelf, ldd, nm): no libLLVM / lld / comgr / HIP runtime in its DT_NEEDED or ldd closure, no LLVM / lld /
kernel-language interpreter (jkl) symbol referenced or defined, and only the C API (jitkc[A-Z]*) exported.
Windows (llvm-readobj --coff-imports --coff-exports, from the ROCm SDK's lib/llvm/bin or PATH): no LLVM / lld /
comgr / HIP runtime DLL imported, and only the C API exported. A static link of LLVM code into the DLL leaves no
symbol table to inspect there; the import and export checks are what Windows can prove.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

# The C API's exported names: jitkc followed by a capitalized word (jitkcCompile, ...).
C_API = re.compile(r"jitkc[A-Z]")

BAD_DEP = re.compile(r"llvm|lld|comgr", re.I)
GPU_RT = re.compile(r"amdhip|hsa-runtime", re.I)


def sh(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def check_elf(lib):
    fail = False
    needed = [l for l in sh(["readelf", "-d", lib]).splitlines() if "NEEDED" in l]
    print("\n".join(needed))
    ldd = sh(["ldd", lib]).splitlines()
    if bad := [l for l in ldd if BAD_DEP.search(l)]:
        print("\n".join(bad) + "\nFAIL: libjitkc depends on LLVM")
        fail = True
    # The HIP runtime is loaded on first launch (dlopen), never linked.
    if bad := [l for l in ldd if GPU_RT.search(l)]:
        print("\n".join(bad) + "\nFAIL: libjitkc links a GPU runtime")
        fail = True
    und = [
        l
        for l in sh(["nm", "-D", "--undefined-only", lib]).splitlines()
        if re.search(r"llvm|lld|jkl_", l, re.I)
    ]
    defined = []
    for l in sh(["nm", "-D", "--defined-only", lib]).splitlines():
        f = l.split()
        if len(f) >= 3 and re.fullmatch(r"[TDBRVW]", f[1]):
            defined.append(f[2])
    extra = [
        s
        for s in defined
        if not C_API.match(s)
        and s not in ("_init", "_fini", "_edata", "_end", "__bss_start")
    ]
    print("undefined LLVM/lld/jkl symbols: %d" % len(und))
    print("exported symbols other than the C API: %d" % len(extra))
    if und:
        print("FAIL: LLVM symbols referenced")
        fail = True
    if extra:
        print("FAIL: exports beyond the C API:\n" + "\n".join(extra[:10]))
        fail = True
    if any(
        re.search(r" [TtWw] (llvm::|lld::|LLVM[A-Z])", l)
        for l in sh(["nm", "-C", lib]).splitlines()
    ):
        print("FAIL: LLVM code inside the library")
        fail = True
    print(
        "exported C API functions: %d"
        % sum(
            1
            for l in sh(["nm", "-D", "--defined-only", lib]).splitlines()
            if re.search(r" jitkc[A-Z]", l)
        )
    )
    return fail


def find_readobj(given):
    if given:
        return given
    for name in ("llvm-readobj", "llvm-readobj.exe"):
        rocm = os.environ.get("ROCM_PATH", "")
        for d in (
            (
                os.path.join(rocm, "lib", "llvm", "bin"),
                os.path.join(rocm, "llvm", "bin"),
            )
            if rocm
            else ()
        ):
            if os.path.exists(os.path.join(d, name)):
                return os.path.join(d, name)
        if p := shutil.which(name):
            return p
    sys.exit("FAIL: llvm-readobj not found (pass --readobj or set ROCM_PATH)")


def check_coff(lib, readobj):
    fail = False
    text = sh([readobj, "--coff-imports", "--coff-exports", lib])
    dlls = re.findall(r"^\s*Name:\s*(\S+\.dll)\s*$", text, re.M | re.I)
    print("imported DLLs: " + " ".join(dlls))
    if bad := [d for d in dlls if BAD_DEP.search(d)]:
        print("FAIL: jitkc.dll imports LLVM: " + " ".join(bad))
        fail = True
    if bad := [d for d in dlls if GPU_RT.search(d)]:
        print("FAIL: jitkc.dll imports a GPU runtime: " + " ".join(bad))
        fail = True
    syms = re.findall(r"^\s*Symbol:\s*(\S+)", text, re.M)
    # Case-sensitive: LLVM C functions (LLVM*), mangled LLVM / lld C++ names (@llvm@, @lld@), the kernel-language
    # interpreter (jkl_*); not Windows names such as AddDllDirectory.
    und = [s for s in syms if re.search(r"^LLVM|llvm|lld|jkl_", s)]
    print("imported LLVM/lld/jkl symbols: %d" % len(und))
    if und:
        print("FAIL: LLVM symbols imported: " + " ".join(und[:10]))
        fail = True
    # Export blocks: "Export {\n Ordinal: N\n Name: sym\n RVA: ...\n}"
    exports = re.findall(r"Export\s*\{[^}]*?Name:\s*(\S+)", text)
    extra = [e for e in exports if not C_API.match(e)]
    print("exported symbols other than the C API: %d" % len(extra))
    if extra:
        print("FAIL: exports beyond the C API:\n" + "\n".join(extra[:10]))
        fail = True
    print("exported C API functions: %d" % (len(exports) - len(extra)))
    if not exports:
        print("FAIL: no exports found (is this the DLL?)")
        fail = True
    return fail


def demangle(names):
    if not names:
        return []
    return subprocess.run(
        ["c++filt"], input="\n".join(names), capture_output=True, text=True, check=True
    ).stdout.splitlines()


def check_compiler_elf(exe):
    fail = False
    print("== %s (%d bytes)" % (exe, os.path.getsize(exe)))
    needed = re.findall(
        r"\[(.+?)\]",
        "\n".join(l for l in sh(["readelf", "-d", exe]).splitlines() if "NEEDED" in l),
    )
    print("DT_NEEDED: " + " ".join(needed))
    if not any(n.startswith("libLLVM.so") for n in needed):
        print("FAIL: libLLVM is not a direct dependency")
        fail = True
    if not any(n.startswith("libamd_comgr") for n in needed):
        print("FAIL: comgr is not a direct dependency")
        fail = True
    if bad := [n for n in needed if re.search(r"lld|clang|LLVM[A-Z]", n)]:
        print("FAIL: links LLD, clang or an LLVM component library: " + " ".join(bad))
        fail = True
    und = [
        l.split()[-1].split("@")[0]
        for l in sh(["nm", "-D", "--undefined-only", exe]).splitlines()
        if l.strip()
    ]
    cxx = [d for d in demangle(und) if re.search(r"(^|[^A-Za-z_])(llvm|lld)::", d)]
    capi = [u for u in und if u.startswith("LLVM")]
    comgr = [u for u in und if u.startswith("amd_comgr_")]
    print(
        "undefined: %d LLVM C API functions, %d amd_comgr functions, %d LLVM/lld C++ symbols"
        % (len(capi), len(comgr), len(cxx))
    )
    if cxx:
        print("FAIL: LLVM C++ symbols referenced:\n  " + "\n  ".join(cxx[:10]))
        fail = True
    if not capi:
        print("FAIL: no LLVM C API reference (wrong binary?)")
        fail = True
    inside = [
        l
        for l in sh(["nm", "-C", exe]).splitlines()
        if re.search(r" [TtWw] (llvm::|lld::)", l)
    ]
    print("LLVM/lld code defined inside: %d" % len(inside))
    if inside:
        print(
            "FAIL: LLVM/lld code inside the executable:\n  " + "\n  ".join(inside[:10])
        )
        fail = True
    return fail


def check_compiler_coff(exe, readobj):
    fail = False
    text = sh([readobj, "--coff-imports", exe])
    dlls = re.findall(r"^\s*Name:\s*(\S+\.dll)\s*$", text, re.M | re.I)
    print("== %s (%d bytes) imports: %s" % (exe, os.path.getsize(exe), " ".join(dlls)))
    # jitkc-worker and jitkc load these themselves, by absolute path (proc::loadWorkerLibraries), which binds
    # only a delay-loaded import; a plain import would resolve through System32 first, where the AMD driver
    # keeps an older amd_comgr.dll, and through PATH, where an LLVM install may put another LLVM-C.dll.
    delayed = re.findall(r"DelayImport\s*\{\s*Name:\s*(\S+\.dll)", text, re.I)
    for name, pattern in (("comgr", r"amd_comgr"), ("LLVM-C.dll", r"LLVM-C\.dll$")):
        if not any(re.match(pattern, d, re.I) for d in dlls):
            print("FAIL: %s is not imported" % name)
            fail = True
        elif not any(re.match(pattern, d, re.I) for d in delayed):
            print("FAIL: imports %s without delay-loading it" % name)
            fail = True
    if bad := [
        d
        for d in dlls
        if re.search(r"llvm|lld|clang", d, re.I)
        and not re.fullmatch(r"LLVM-C\.dll", d, re.I)
    ]:
        print("FAIL: imports another LLVM, LLD or clang DLL: " + " ".join(bad))
        fail = True
    return fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("lib", nargs="+")
    ap.add_argument("--readobj")
    ap.add_argument(
        "--compiler",
        action="store_true",
        help="check compiler executables (jitkc-worker, jitkc)",
    )
    a = ap.parse_args()
    fail = False
    for lib in a.lib:
        with open(lib, "rb") as f:
            magic = f.read(4)
        if magic == b"\x7fELF":
            fail |= check_compiler_elf(lib) if a.compiler else check_elf(lib)
        elif magic[:2] == b"MZ":
            fail |= (
                check_compiler_coff(lib, find_readobj(a.readobj))
                if a.compiler
                else check_coff(lib, find_readobj(a.readobj))
            )
        else:
            sys.exit("FAIL: %s is neither ELF nor PE" % lib)
    if not fail:
        print("PASS")
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
