# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""One-off GPU validation of TheRock#10657 against unchanged installed tests."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

THEROCK_SHA = "6a5351e629765d84f200b7892393bcc7a226e771"
RUNNER_PATH = Path("build_tools/github_actions/test_executable_scripts/test_runner.py")
START = re.compile(r"^\s*Start\s+\d+:\s+(.+)$")
CASE = re.compile(r"^\d+:\s+\[\s*RUN\s*\]\s+(.+)$")
EXEC = re.compile(r"\+\+ Exec \[.*\]\$ (ctest .+)$")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def parse_execution(log: str) -> tuple[list[str], Counter, list[str]]:
    entries = []
    cases = Counter()
    command = []
    current = None
    for line in ANSI.sub("", log).splitlines():
        if match := START.match(line):
            current = match[1].strip()
            entries.append(current)
        if match := CASE.match(line):
            require(current is not None, "GTest case appeared before a CTest entry")
            cases[(current, match[1].strip())] += 1
        if match := EXEC.search(line):
            command = shlex.split(match[1])
    return entries, cases, command


def run_selection(
    name: str,
    env: dict[str, str],
    evidence: Path,
    runner: Path,
) -> dict:
    log_file = evidence / f"{name}.log"
    started = time.monotonic()
    print(f"\n=== {name} ===", flush=True)
    # Keep the live Actions log concise; complete child output is an artifact.
    with log_file.open("w", encoding="utf-8") as log:
        result = subprocess.run(
            [sys.executable, str(runner)],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=2400,
        )
    output = log_file.read_text(encoding="utf-8", errors="replace")
    entries, cases, command = parse_execution(output)
    summary = {
        "name": name,
        "runner": str(runner),
        "returncode": result.returncode,
        "seconds": round(time.monotonic() - started, 2),
        "inputs": {
            key: env.get(key)
            for key in (
                "TEST_COMPONENT",
                "TEST_TYPE",
                "CTEST_LABELS",
                "TEST_SHARD_MODE",
                "SHARD_INDEX",
                "TOTAL_SHARDS",
                "GTEST_SHARD_INDEX",
                "GTEST_TOTAL_SHARDS",
                "GTEST_LISTENER",
            )
        },
        "ctest_command": command,
        "entries": entries,
        "gtest_case_executions": sum(cases.values()),
        "cases": [
            {"entry": entry, "case": case, "count": count}
            for (entry, case), count in sorted(cases.items())
        ],
    }
    (evidence / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cases"}, indent=2))
    require(result.returncode == 0, f"{name} failed; see {log_file}")
    require(entries, f"{name} executed no CTest entries")
    require(command, f"{name} did not report its CTest command")
    inventory = subprocess.run(
        command + ["--show-only=json-v1"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    (evidence / f"{name}.inventory.json").write_text(inventory.stdout)
    selected_tests = json.loads(inventory.stdout)["tests"]
    expected = [test["name"] for test in selected_tests]
    require(
        Counter(entries) == Counter(expected),
        f"{name}: executed entries differ from inventory",
    )
    if labels := env.get("CTEST_LABELS", "").strip():
        requested = set(labels.split(","))
        matched = set()
        for test in selected_tests:
            properties = {p["name"]: p["value"] for p in test["properties"]}
            matching = requested & set(properties.get("LABELS", []))
            require(matching, f"{name}: {test['name']} lacks a requested bundle label")
            matched.update(matching)
        if env.get("TOTAL_SHARDS", "1") == "1":
            require(
                matched == requested, f"{name}: a requested bundle was not exercised"
            )
    return {"entries": Counter(entries), "cases": cases, "summary": summary}


def compare_defaults(env: dict, evidence: Path, baseline_runner: Path) -> None:
    reference = run_selection("pre-pr-default", env, evidence, baseline_runner)
    require(reference["cases"], "Default comparison recorded no GTest cases")
    for name, overrides in (
        ("fixed-unset", {}),
        ("fixed-empty", {"TEST_SHARD_MODE": "", "CTEST_LABELS": ""}),
        ("fixed-whitespace", {"TEST_SHARD_MODE": " \t ", "CTEST_LABELS": " \t "}),
    ):
        actual = run_selection(name, env | overrides, evidence, RUNNER_PATH.resolve())
        require(
            actual["entries"] == reference["entries"], f"{name}: CTest entries changed"
        )
        require(
            actual["cases"] == reference["cases"],
            f"{name}: GTest case executions changed",
        )


def compare_shards(env: dict, evidence: Path, mode: str) -> None:
    labels = "smoke,forwarding_parity" if mode == "ctest" else "smoke"
    selected_env = env | {"CTEST_LABELS": labels, "TEST_SHARD_MODE": mode}
    baseline = run_selection("unsharded", selected_env, evidence, RUNNER_PATH.resolve())
    require(baseline["cases"], "Selected suite has no recorded GTest cases")
    if mode == "ctest":
        require(
            len(baseline["entries"]) >= 2,
            "CTest partition check requires at least two entries",
        )
    else:
        require(
            set(baseline["entries"]) == {entry for entry, _ in baseline["cases"]},
            "GTest mode selected an entry without recorded GTest cases",
        )
    shards = []
    for index in (1, 2):
        shard_env = selected_env | {"SHARD_INDEX": str(index), "TOTAL_SHARDS": "2"}
        if mode == "ctest":
            # A CTest shard must run all cases even with inherited GTest sharding.
            shard_env.update(GTEST_SHARD_INDEX="9", GTEST_TOTAL_SHARDS="10")
        shards.append(
            run_selection(f"shard-{index}", shard_env, evidence, RUNNER_PATH.resolve())
        )
    if mode == "ctest":
        require(
            not (shards[0]["entries"] & shards[1]["entries"]), "CTest shards overlap"
        )
        require(
            shards[0]["entries"] + shards[1]["entries"] == baseline["entries"],
            "CTest shards lost or repeated entries",
        )
    else:
        for shard in shards:
            require(
                shard["entries"] == baseline["entries"],
                "GTest shard did not visit every entry",
            )
            require(shard["cases"], "GTest shard executed no cases")
        require(not (shards[0]["cases"] & shards[1]["cases"]), "GTest shards overlap")
    require(
        shards[0]["cases"] + shards[1]["cases"] == baseline["cases"],
        "Shards lost or repeated GTest cases",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario", choices=("defaults", "ctest", "gtest"), required=True
    )
    parser.add_argument("--component", choices=("rocblas", "miopen"), required=True)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--baseline-runner", type=Path, required=True)
    args = parser.parse_args()
    args.evidence_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("GTEST_")}
    for key in ("TEST_SHARD_MODE", "CTEST_LABELS"):
        env.pop(key, None)
    env.update(
        TEST_COMPONENT=args.component,
        TEST_TYPE="quick",
        SHARD_INDEX="1",
        TOTAL_SHARDS="1",
        PYTHONUNBUFFERED="1",
    )
    if args.component == "rocblas":
        # rocBLAS hides individual case names by default. Enable its existing
        # verbose listener for both runners so their executed cases can be compared.
        env["GTEST_LISTENER"] = "PASS_LINE_IN_LOG"
    # Match the normal component workflow's CPU thread limits.
    threads = env.get("KUBE_CPU_REQUEST", "1").split(".")[0]
    env.update(OPENBLAS_NUM_THREADS=threads, OMP_NUM_THREADS=threads)
    manifest = {
        "therock_sha": None,
        "artifact_repository": "ROCm/rocm-libraries",
        "artifact_run_id": env.get("ARTIFACT_RUN_ID"),
        "artifact_libraries_sha": env.get("ARTIFACT_LIBRARIES_SHA"),
        "scenario": args.scenario,
        "component": args.component,
        "gpu_family": env.get("AMDGPU_FAMILIES"),
        "status": "running",
    }
    manifest_path = args.evidence_dir / "result.json"
    try:
        # The job container and checkout can have different owners. Trust only
        # this checkout for this command, preserving the exact pinned-SHA check.
        actual_sha = subprocess.check_output(
            ["git", "-c", f"safe.directory={Path.cwd()}", "rev-parse", "HEAD"],
            text=True,
        ).strip()
        manifest["therock_sha"] = actual_sha
        require(
            actual_sha == THEROCK_SHA,
            f"Expected TheRock {THEROCK_SHA}, got {actual_sha}",
        )
        if args.scenario == "defaults":
            compare_defaults(env, args.evidence_dir, args.baseline_runner.resolve())
        else:
            compare_shards(env, args.evidence_dir, args.scenario)
        manifest["status"] = "passed"
        return 0
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(json.dumps(manifest, indent=2))
        if summary_file := os.getenv("GITHUB_STEP_SUMMARY"):
            with Path(summary_file).open("a", encoding="utf-8") as summary:
                summary.write(
                    f"### {args.scenario} / {args.component}\n\n```json\n{json.dumps(manifest, indent=2)}\n```\n"
                )


if __name__ == "__main__":
    sys.exit(main())
