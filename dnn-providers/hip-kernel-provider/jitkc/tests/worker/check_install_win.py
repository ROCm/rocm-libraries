#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Installed Windows jitkc and jitkc-worker load LLVM-C.dll and comgr with no env search path.

  check_install_win.py <cmake> <build-dir> <kernels-dir> <scratch-dir> <llvm-dll> <comgr-dll> [hip-lib-or-dll]

Checks:
1. `cmake --install` installs jitkc.exe, jitkc-worker.exe, and jitkc.dll; with ROCM_PATH /
   HIP_PATH / JITKC_ROCM_PATH unset, SDK dirs stripped from PATH, and decoy 0-byte DLLs in CWD,
   installed jitkc.exe compiles a kernel (via build-time JITKC_DEFAULT_DLL_DIRS; never CWD or PATH).
2. In a relocated SDK prefix (<prefix>/bin/{jitkc.exe,jitkc-worker.exe,jitkc.dll,<comgr>} and
   <prefix>/lib/llvm/bin/LLVM-C.dll) with no env vars, jitkc.exe compiles a kernel.
3. Corrupting <prefix>/lib/llvm/bin/LLVM-C.dll causes both jitkc.exe and jitkc-worker.exe to fail
   naming that relocated path (proving executable-relative ../lib/llvm/bin precedes build-time
   defaults).
4. JITKC_ROCM_PATH naming an SDK with a corrupt LLVM-C.dll does not replace the relocated tree's
   ../lib/llvm/bin (the relocated jitkc.exe still compiles), and in a tree without one it outranks the
   build-time directories (jitkc.exe and jitkc-worker.exe fail naming it).
5. In a simulated split-wheel layout (<split_libs>/bin/hipdnn_plugins/engines/{jitkc.dll,
   jitkc-worker.exe} and sibling <split_core>/{bin/{amdhip64*.dll,<comgr>},lib/llvm/bin/LLVM-C.dll}),
   preloading <split_core>/bin/amdhip64*.dll forwards <split_core> as JITKC_HOST_ROCM_PATH ahead of
   build-time defaults, stripping any stale or empty inherited JITKC_HOST_ROCM_PATH.
"""
import os
import shutil
import subprocess
import sys


def scrubbed_env(sdk_dll_names):
    drop = {
        "ROCM_PATH",
        "HIP_PATH",
        "JITKC_ROCM_PATH",
        "JITKC_HOST_ROCM_PATH",
        "JITKC_WORKER_PATH",
    }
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
    if len(sys.argv) not in (7, 8):
        sys.exit(
            "usage: check_install_win.py <cmake> <build-dir> <kernels-dir> <scratch-dir> "
            "<llvm-dll> <comgr-dll> [hip-lib-or-dll]"
        )
    cmake, build, kernels, scratch, llvm_dll, comgr_dll = sys.argv[1:7]
    hip_hint = sys.argv[7] if len(sys.argv) == 8 else ""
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
    if not jitkc or not worker or not jitkc_dll:
        sys.exit(
            f"FAIL: jitkc.exe ({jitkc!r}), jitkc-worker.exe ({worker!r}), or "
            f"jitkc.dll ({jitkc_dll!r}) not installed"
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

    # 4. JITKC_ROCM_PATH ranks after the executable-relative directories (a variable cannot replace what an
    #    install ships) and before the build-time directories (process.h, resolveWorkerDllDirectories).
    env_sdk = os.path.join(scratch, "env_sdk")
    os.makedirs(os.path.join(env_sdk, "lib", "llvm", "bin"), exist_ok=True)
    with open(os.path.join(env_sdk, "lib", "llvm", "bin", llvm_name), "wb") as f:
        f.write(b"x")
    env_override = dict(env)
    env_override["JITKC_ROCM_PATH"] = env_sdk
    # 4a. The relocated tree ships ../lib/llvm/bin: its LLVM-C.dll wins over the corrupt one at JITKC_ROCM_PATH.
    out4 = os.path.join(scratch, "env_vadd")
    r = run(
        [reloc_jitkc, "compile", vadd, "--target", "gfx1151", "-o", out4],
        env=env_override,
        cwd=cwd_decoy,
    )
    if (
        r.returncode != 0
        or '"ok": true' not in r.stdout
        or not os.path.getsize(out4 + ".co")
    ):
        print(r.stdout + r.stderr)
        sys.exit(
            "FAIL: JITKC_ROCM_PATH replaced the relocated tree's ../lib/llvm/bin LLVM-C.dll"
        )
    print("relative ../lib/llvm/bin takes precedence over JITKC_ROCM_PATH")
    # 4b. A tree without ../lib/llvm/bin: the corrupt LLVM-C.dll at JITKC_ROCM_PATH is found before the
    #     build-time directories' valid one, so both executables fail naming it.
    env_only = os.path.join(scratch, "env_only_tree")
    env_only_bin = os.path.join(env_only, "bin")
    os.makedirs(env_only_bin, exist_ok=True)
    for src in (jitkc, worker, comgr_dll) + ((jitkc_dll,) if jitkc_dll else ()):
        shutil.copyfile(src, os.path.join(env_only_bin, os.path.basename(src)))
    for label, exe in (
        ("jitkc.exe", os.path.join(env_only_bin, "jitkc.exe")),
        ("jitkc-worker.exe", os.path.join(env_only_bin, "jitkc-worker.exe")),
    ):
        r = run([exe], env=env_override, cwd=cwd_decoy)
        combined = r.stdout + r.stderr
        if (
            r.returncode == 0
            or "env_sdk" not in combined.lower()
            or llvm_name.lower() not in combined.lower()
        ):
            print(combined)
            sys.exit(
                f"FAIL: {label} did not load JITKC_ROCM_PATH's {llvm_name} before build-time defaults"
            )
    print("JITKC_ROCM_PATH takes precedence over build-time dirs")

    # 5. Split-wheel layout: jitkc.dll and jitkc-worker.exe live under <libs>/bin/hipdnn_plugins/engines
    #    while amdhip64*.dll, comgr and LLVM-C.dll live under sibling <core>/. With no ROCM_PATH/HIP_PATH/
    #    JITKC_ROCM_PATH, preloading <core>/bin/amdhip64*.dll in the host forwards <core> as a fallback
    #    SDK root ahead of build-time defaults.
    comgr_dir = os.path.dirname(comgr_dll)
    hip_search_dirs = []
    if hip_hint:
        if hip_hint.lower().endswith(".dll") and os.path.isfile(hip_hint):
            hip_dll = hip_hint
        else:
            hip_hint_dir = (
                hip_hint if os.path.isdir(hip_hint) else os.path.dirname(hip_hint)
            )
            hip_search_dirs.append(
                os.path.normpath(os.path.join(hip_hint_dir, "..", "bin"))
            )
            hip_search_dirs.append(hip_hint_dir)
            hip_dll = ""
    else:
        hip_dll = ""
    hip_search_dirs.append(comgr_dir)
    hip_search_dirs.append(
        os.path.normpath(
            os.path.join(os.path.dirname(llvm_dll), "..", "..", "..", "bin")
        )
    )
    if not hip_dll:
        for d in hip_search_dirs:
            if not os.path.isdir(d):
                continue
            for cand in sorted(os.listdir(d), reverse=True):
                low = cand.lower()
                if low.startswith("amdhip64") and low.endswith(".dll"):
                    hip_dll = os.path.join(d, cand)
                    break
            if hip_dll:
                break
    if not hip_dll:
        sys.exit(
            f"FAIL: amdhip64*.dll not found in {hip_search_dirs} for split-wheel check 5"
        )
    hip_dir = os.path.dirname(hip_dll)
    split_libs_eng = os.path.join(
        scratch, "split_libs", "bin", "hipdnn_plugins", "engines"
    )
    split_core = os.path.join(scratch, "split_core")
    split_core_bin = os.path.join(split_core, "bin")
    split_core_llvm_bin = os.path.join(split_core, "lib", "llvm", "bin")
    os.makedirs(split_libs_eng, exist_ok=True)
    os.makedirs(split_core_bin, exist_ok=True)
    os.makedirs(split_core_llvm_bin, exist_ok=True)
    for src in (jitkc_dll, worker):
        shutil.copyfile(src, os.path.join(split_libs_eng, os.path.basename(src)))
    core_bin_files = [comgr_dll, hip_dll]
    for d in dict.fromkeys((comgr_dir, hip_dir)):
        for cand in sorted(os.listdir(d)):
            low = cand.lower()
            if low.startswith("rocm_kpack") and low.endswith(".dll"):
                core_bin_files.append(os.path.join(d, cand))
    for src in core_bin_files:
        shutil.copyfile(src, os.path.join(split_core_bin, os.path.basename(src)))
    split_core_llvm = os.path.join(split_core_llvm_bin, llvm_name)
    shutil.copyfile(llvm_dll, split_core_llvm)

    probe_script = (
        "import ctypes, os, sys\n"
        "os.add_dll_directory(os.path.dirname(sys.argv[1]))\n"
        "ctypes.WinDLL(sys.argv[1])\n"
        "lib = ctypes.CDLL(sys.argv[2])\n"
        "lib.jitkcContextCreate.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]\n"
        "lib.jitkcContextCreate.restype = ctypes.c_int\n"
        "lib.jitkcContextJitAvailable.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_void_p)]\n"
        "lib.jitkcContextJitAvailable.restype = ctypes.c_int\n"
        "lib.jitkcDiagMessage.argtypes = [ctypes.c_void_p]\n"
        "lib.jitkcDiagMessage.restype = ctypes.c_char_p\n"
        "lib.jitkcDiagDestroy.argtypes = [ctypes.c_void_p]\n"
        "lib.jitkcContextDestroy.argtypes = [ctypes.c_void_p]\n"
        "ctx = ctypes.c_void_p()\n"
        "assert lib.jitkcContextCreate(None, ctypes.byref(ctx)) == 0\n"
        "wp = ctypes.c_char_p()\n"
        "diag = ctypes.c_void_p()\n"
        "st = lib.jitkcContextJitAvailable(ctx, ctypes.byref(wp), ctypes.byref(diag))\n"
        "msg = lib.jitkcDiagMessage(diag).decode('utf-8', 'replace') if diag else ''\n"
        "if diag: lib.jitkcDiagDestroy(diag)\n"
        "print('STATUS', st, 'WORKER', (wp.value or b'').decode('utf-8', 'replace'), 'DIAG', msg)\n"
        "lib.jitkcContextDestroy(ctx)\n"
        "sys.exit(0 if st == 0 else 1)\n"
    )
    split_env = scrubbed_env([llvm_name, comgr_name, os.path.basename(hip_dll)])
    split_hip = os.path.join(split_core_bin, os.path.basename(hip_dll))
    split_jitkc = os.path.join(split_libs_eng, os.path.basename(jitkc_dll))

    # 5a. Valid split core: host preloads split_core/bin/amdhip64*.dll -> worker starts cleanly.
    r = run(
        [sys.executable, "-c", probe_script, split_hip, split_jitkc],
        env=split_env,
        cwd=cwd_decoy,
    )
    if r.returncode != 0 or "split_libs" not in (r.stdout + r.stderr).lower():
        print(r.stdout + r.stderr)
        sys.exit("FAIL: split-wheel worker did not start with host-preloaded amdhip64")

    # 5b. Pre-existing stale or empty JITKC_HOST_ROCM_PATH in the host environment must be
    #     stripped so the host's loaded amdhip64*.dll SDK root always wins.
    for label, bad_val in (("stale", reloc_bad), ("empty", "")):
        env_bad_host_root = dict(split_env)
        env_bad_host_root["JITKC_HOST_ROCM_PATH"] = bad_val
        r = run(
            [sys.executable, "-c", probe_script, split_hip, split_jitkc],
            env=env_bad_host_root,
            cwd=cwd_decoy,
        )
        if r.returncode != 0 or "split_libs" not in (r.stdout + r.stderr).lower():
            print(r.stdout + r.stderr)
            sys.exit(
                f"FAIL: inherited {label} JITKC_HOST_ROCM_PATH was not stripped in split-wheel check"
            )

    # 5c. Corrupt split_core/lib/llvm/bin/LLVM-C.dll: proves host-loaded HIP SDK root ran
    #     ahead of build-time JITKC_DEFAULT_DLL_DIRS (which still holds a valid LLVM-C.dll),
    #     and cannot be bypassed by an inherited JITKC_HOST_ROCM_PATH pointing at a valid SDK.
    with open(split_core_llvm, "wb") as f:
        f.write(b"x")
    env_valid_stale_root = dict(split_env)
    env_valid_stale_root["JITKC_HOST_ROCM_PATH"] = reloc
    env_empty_host_root = dict(split_env)
    env_empty_host_root["JITKC_HOST_ROCM_PATH"] = ""
    for label, run_env in (
        ("unset", split_env),
        ("stale-valid", env_valid_stale_root),
        ("empty", env_empty_host_root),
    ):
        r = run(
            [sys.executable, "-c", probe_script, split_hip, split_jitkc],
            env=run_env,
            cwd=cwd_decoy,
        )
        combined = r.stdout + r.stderr
        if (
            r.returncode == 0
            or "split_core" not in combined.lower()
            or llvm_name.lower() not in combined.lower()
        ):
            print(combined)
            sys.exit(
                f"FAIL: host-loaded HIP SDK root ({label}) did not take precedence over build-time defaults"
            )
    print(
        "host-loaded HIP SDK root resolves split-wheel DLLs ahead of build-time defaults"
    )
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
