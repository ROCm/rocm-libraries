#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Installed Windows jitkc and jitkc-worker load LLVM-C.dll and comgr with no env search path.

  check_install_win.py <cmake> <build-dir> <kernels-dir> <scratch-dir> <llvm-dll> <comgr-dll>

Checks:
1. `cmake --install` installs jitkc.exe and jitkc-worker.exe; with ROCM_PATH / HIP_PATH /
   JITKC_ROCM_PATH unset, SDK dirs stripped from PATH, and decoy 0-byte DLLs in CWD, installed
   jitkc.exe compiles a kernel (via build-time JITKC_DEFAULT_DLL_DIRS; never CWD or PATH).
2. In a relocated SDK prefix (<prefix>/bin/{jitkc.exe,jitkc-worker.exe,jitkc.dll,<comgr>} and
   <prefix>/lib/llvm/bin/LLVM-C.dll) with no env vars, jitkc.exe compiles a kernel.
3. Corrupting <prefix>/lib/llvm/bin/LLVM-C.dll causes both jitkc.exe and jitkc-worker.exe to fail
   naming that relocated path (proving executable-relative ../lib/llvm/bin precedes build-time
   defaults).
4. Setting JITKC_ROCM_PATH to an SDK with a corrupt LLVM-C.dll overrides both relative and
   build-time directories.
"""
import os
import shutil
import subprocess
import sys


def scrubbed_env(sdk_dll_names):
    drop = {"ROCM_PATH", "HIP_PATH", "JITKC_ROCM_PATH", "JITKC_WORKER_PATH"}
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    path_key = next((k for k in env if k.upper() == "PATH"), "PATH")
    kept = []
    for entry in env.get(path_key, "").split(os.pathsep):
        if not entry:
            continue
        if any(os.path.exists(os.path.join(entry, name)) for name in sdk_dll_names):
            continue
        kept.append(entry)
    env[path_key] = os.pathsep.join(kept)
    return env


def find_first(root, filename):
    want = filename.lower()
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower() == want:
                return os.path.join(dirpath, f)
    return ""


def run(cmd, env=None, cwd=None):
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)


def main():
    if len(sys.argv) != 7:
        sys.exit(
            "usage: check_install_win.py <cmake> <build-dir> <kernels-dir> <scratch-dir> "
            "<llvm-dll> <comgr-dll>"
        )
    cmake, build, kernels, scratch, llvm_dll, comgr_dll = sys.argv[1:7]
    llvm_name = os.path.basename(llvm_dll)
    comgr_name = os.path.basename(comgr_dll)

    shutil.rmtree(scratch, ignore_errors=True)
    os.makedirs(scratch, exist_ok=True)
    prefix = os.path.join(scratch, "prefix")

    r = run([cmake, "--install", build, "--prefix", prefix])
    if r.returncode != 0:
        print(r.stdout + r.stderr)
        sys.exit("FAIL: cmake --install failed")

    jitkc = find_first(prefix, "jitkc.exe")
    worker = find_first(prefix, "jitkc-worker.exe")
    jitkc_dll = find_first(prefix, "jitkc.dll")
    if not jitkc or not worker:
        sys.exit(
            f"FAIL: jitkc.exe ({jitkc!r}) or jitkc-worker.exe ({worker!r}) not installed"
        )

    # Install prefix does not bundle the SDK DLLs beside jitkc.exe.
    for name in (llvm_name, comgr_name):
        if os.path.exists(os.path.join(os.path.dirname(jitkc), name)):
            sys.exit(f"FAIL: unexpected SDK DLL {name} installed beside {jitkc}")

    env = scrubbed_env([llvm_name, comgr_name])
    vadd = os.path.join(kernels, "vadd", "vadd.jitkcd.json")

    # Decoy DLLs in CWD: must never be loaded when ROCM_PATH/HIP_PATH are unset.
    cwd_decoy = os.path.join(scratch, "cwd_decoy")
    os.makedirs(os.path.join(cwd_decoy, "bin"), exist_ok=True)
    os.makedirs(os.path.join(cwd_decoy, "lib", "llvm", "bin"), exist_ok=True)
    for decoy in (
        os.path.join(cwd_decoy, "bin", comgr_name),
        os.path.join(cwd_decoy, "lib", "llvm", "bin", llvm_name),
    ):
        with open(decoy, "wb") as f:
            f.write(b"x")

    # 1. Installed binaries compile with no ROCM_PATH / HIP_PATH / SDK on PATH (build-time dirs).
    out1 = os.path.join(scratch, "vadd")
    r = run(
        [jitkc, "compile", vadd, "--target", "gfx1151", "-o", out1],
        env=env,
        cwd=cwd_decoy,
    )
    if (
        r.returncode != 0
        or '"ok": true' not in r.stdout
        or not os.path.getsize(out1 + ".co")
    ):
        print(r.stdout + r.stderr)
        sys.exit("FAIL: installed jitkc.exe could not compile with scrubbed env")
    # 2. Relocated SDK prefix: <reloc>/bin/{jitkc.exe,jitkc-worker.exe,comgr} + <reloc>/lib/llvm/bin/LLVM-C.dll.
    reloc = os.path.join(scratch, "reloc_sdk")
    reloc_bin = os.path.join(reloc, "bin")
    reloc_llvm_bin = os.path.join(reloc, "lib", "llvm", "bin")
    os.makedirs(reloc_bin, exist_ok=True)
    os.makedirs(reloc_llvm_bin, exist_ok=True)
    for src in (jitkc, worker, comgr_dll) + ((jitkc_dll,) if jitkc_dll else ()):
        shutil.copyfile(src, os.path.join(reloc_bin, os.path.basename(src)))
    reloc_llvm = os.path.join(reloc_llvm_bin, llvm_name)
    shutil.copyfile(llvm_dll, reloc_llvm)
    reloc_jitkc = os.path.join(reloc_bin, "jitkc.exe")

    out2 = os.path.join(scratch, "reloc_vadd")
    r = run(
        [reloc_jitkc, "compile", vadd, "--target", "gfx1151", "-o", out2],
        env=env,
        cwd=cwd_decoy,
    )
    if (
        r.returncode != 0
        or '"ok": true' not in r.stdout
        or not os.path.getsize(out2 + ".co")
    ):
        print(r.stdout + r.stderr)
        sys.exit("FAIL: relocated SDK jitkc.exe could not compile with scrubbed env")
    print(f"relocated SDK jitkc compiled vadd: {os.path.getsize(out2 + '.co')} bytes")

    # 3. Relative ../lib/llvm/bin precedes build-time defaults: a relocated tree with a corrupt
    #    LLVM-C.dll fails both jitkc.exe and jitkc-worker.exe naming that relocated file.
    reloc_bad = os.path.join(scratch, "reloc_bad_sdk")
    reloc_bad_bin = os.path.join(reloc_bad, "bin")
    reloc_bad_llvm_bin = os.path.join(reloc_bad, "lib", "llvm", "bin")
    os.makedirs(reloc_bad_bin, exist_ok=True)
    os.makedirs(reloc_bad_llvm_bin, exist_ok=True)
    for src in (jitkc, worker, comgr_dll) + ((jitkc_dll,) if jitkc_dll else ()):
        shutil.copyfile(src, os.path.join(reloc_bad_bin, os.path.basename(src)))
    reloc_bad_llvm = os.path.join(reloc_bad_llvm_bin, llvm_name)
    with open(reloc_bad_llvm, "wb") as f:
        f.write(b"x")
    for label, exe in (
        ("jitkc.exe", os.path.join(reloc_bad_bin, "jitkc.exe")),
        ("jitkc-worker.exe", os.path.join(reloc_bad_bin, "jitkc-worker.exe")),
    ):
        r = run([exe], env=env, cwd=cwd_decoy)
        combined = r.stdout + r.stderr
        if (
            r.returncode == 0
            or "reloc_bad_sdk" not in combined.lower()
            or llvm_name.lower() not in combined.lower()
        ):
            print(combined)
            sys.exit(
                f"FAIL: {label} did not load relocated {reloc_bad_llvm} before build-time defaults"
            )
    print("relative ../lib/llvm/bin takes precedence over build-time defaults")

    # 4. JITKC_ROCM_PATH precedes both relative and build-time directories.
    env_sdk = os.path.join(scratch, "env_sdk")
    os.makedirs(os.path.join(env_sdk, "lib", "llvm", "bin"), exist_ok=True)
    with open(os.path.join(env_sdk, "lib", "llvm", "bin", llvm_name), "wb") as f:
        f.write(b"x")
    env_override = dict(env)
    env_override["JITKC_ROCM_PATH"] = env_sdk
    r = run([reloc_jitkc], env=env_override, cwd=cwd_decoy)
    combined = r.stdout + r.stderr
    if (
        r.returncode == 0
        or "env_sdk" not in combined.lower()
        or llvm_name.lower() not in combined.lower()
    ):
        print(combined)
        sys.exit(
            "FAIL: JITKC_ROCM_PATH did not take precedence over relative/default dirs"
        )
    print("JITKC_ROCM_PATH takes precedence over relative and build-time dirs")

    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
