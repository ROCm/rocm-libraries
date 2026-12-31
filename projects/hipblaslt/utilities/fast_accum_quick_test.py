#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Quick GPU check of every FAST_ACCUM variant on gfx1250. Run it after each design change.

For Default, FlipNegate (_WHPFN) and DoubleStep (_WHPDS) it runs
  modes   the FastAccum smoke tests: kernel choice, exact products, one-sided error, repeatability
  matmul  an evenly spread sample of the regular 8-bit float matmul tests with that variant requested
and prints one verdict per variant. The exit code is 0 only if everything passed.

  fast_accum_quick_test.py --build build/release --library <dir with TensileLibrary files>
  fast_accum_quick_test.py ... --gpus 0,1,2 --launcher "run-on-gpu.sh {gpu}"
"""
import argparse
import os
import queue
import re
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1] / "clients" / "tests"
# variant: (FAST_ACCUM, uniform summation order); -1 leaves the library default in place
VARIANTS = {"Default": (1, -1), "FlipNegate": (0, 0), "DoubleStep": (0, 1)}
MODES = "*FastAccum*smoke*"
MATMUL = ":".join(f"*matmul*_{a}_r{b}_r*" for a in ("f8", "bf8") for b in ("f8", "bf8"))


def make_data(variant, work):
    """The regular test data, with this variant's settings as the defaults of every test."""
    data, src = work / f"{variant}.data", work / f"{variant}.yaml.d"
    inputs = list((TESTS / "data").glob("*.yaml")) + [TESTS / "hipblaslt_gentest.py"]
    if data.exists() and data.stat().st_mtime > max(p.stat().st_mtime for p in inputs):
        return data
    shutil.copytree(TESTS / "data", src, dirs_exist_ok=True)
    common = src / "hipblaslt_common.yaml"
    text = common.read_text()
    for key, value in zip(("fast_accum", "uniform_summation_order"), VARIANTS[variant]):
        text, n = re.subn(rf"(?m)^(  {key}: )-1$", rf"\g<1>{value}", text)
        if n != 1:
            sys.exit(f"{common}: expected one default for {key}, found {n}")
    common.write_text(text)
    partial = data.with_suffix(".partial")
    subprocess.run([sys.executable, str(TESTS / "hipblaslt_gentest.py"), "-I", str(src),
                    "-t", str(src / "hipblaslt_template.yaml"), "-o", str(partial),
                    str(src / "hipblaslt_gtest.yaml")], check=True)
    partial.replace(data)
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--build", type=Path, required=True, help="hipBLASLt build directory")
    p.add_argument("--library", type=Path, help="Tensile library to test (default: the build's own)")
    p.add_argument("--work", type=Path, default=Path("fast_accum_quick"), help="test data and logs")
    p.add_argument("--gpus", default="0", help="comma-separated; steps run in parallel over them")
    p.add_argument("--launcher", default="env ROCR_VISIBLE_DEVICES={gpu}", help="command prefix, {gpu} is replaced")
    p.add_argument("--tests", type=int, default=600, help="matmul tests per variant")
    args = p.parse_args()

    start, build, work = time.time(), args.build.resolve(), args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    exe = build / "clients" / "hipblaslt-test"
    libs = [str(build / d) for d in ("library", "tensilelite", "origami")]
    env = ["LD_LIBRARY_PATH=" + ":".join(libs + ["/opt/rocm/lib", os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":")]
    if args.library:
        env.append(f"HIPBLASLT_TENSILE_LIBPATH={args.library.resolve()}")
    with ThreadPoolExecutor() as pool:
        data = dict(zip(VARIANTS, pool.map(lambda s: make_data(s, work), VARIANTS)))
    print(f"test data ready after {time.time() - start:.0f} s", flush=True)

    gpus = queue.Queue()
    for g in args.gpus.split(","):
        gpus.put(g)

    def run(step):
        name, tests, extra, shards = step
        log, gpu = work / f"{name}.log", gpus.get()
        try:
            cmd = [*shlex.split(args.launcher.format(gpu=gpu)), "env", *env, f"GTEST_TOTAL_SHARDS={shards}",
                   "GTEST_SHARD_INDEX=0", str(exe), f"--gtest_filter={tests}", *extra]
            with log.open("w") as out:
                rc = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
        finally:
            gpus.put(gpu)
        text = log.read_text(errors="replace")
        count = lambda tag: int((re.findall(rf"\[  {tag}  ?\] (\d+) test", text) or [0])[-1])
        passed, failed, skipped = count("PASSED"), count("FAILED"), count("SKIPPED")
        ok = rc == 0 and passed > 0 and failed == 0
        state = "ok" if ok else "FAIL" if passed + failed else "NOT RUN"
        print(f"{state:8}{name:18} {passed} passed, {failed} failed, {skipped} skipped"
              + ("" if ok else f" (exit code {rc}, see {log})"), flush=True)
        return state

    def sample(variant):
        listing = subprocess.run(["env", *env, str(exe), "--gtest_list_tests", f"--gtest_filter={MATMUL}",
                                  "--data", str(data[variant])], capture_output=True, text=True).stdout
        total = sum(line.startswith("  ") for line in listing.splitlines())
        return f"matmul-{variant}", MATMUL, ["--data", str(data[variant])], max(1, total // args.tests)

    with ThreadPoolExecutor() as pool:
        steps = [("modes", MODES, [], 1), *pool.map(sample, VARIANTS)]
        results = dict(zip([s[0] for s in steps], pool.map(run, steps)))
    print()
    for variant in VARIANTS:
        states = {results["modes"], results[f"matmul-{variant}"]}
        verdict = "BROKEN" if "FAIL" in states else "NOT TESTED" if "NOT RUN" in states else "WORKING"
        print(f"{variant:11} {verdict}")
    print(f"{time.time() - start:.0f} s")
    return 0 if set(results.values()) == {"ok"} else 1


if __name__ == "__main__":
    sys.exit(main())
