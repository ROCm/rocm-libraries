#!/usr/bin/env python3
# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Replay captured JSON and the incumbent row without querying a GPU."""

import json
import os
import shutil
import sys
import time
from pathlib import Path


def option(name):
    return sys.argv[sys.argv.index(name) + 1]


def main():
    folder = Path(__file__).parent
    requested = json.loads((folder / "probe.json").read_bytes())["requested"]
    if option("--api_method") == "c":
        stage = "probe"
    elif any("--" + name in sys.argv for name in requested):
        stage = "edited"
    else:
        stage = "baseline"
    tuning = {
        key: value for key, value in os.environ.items() if key.startswith("HIPBLASLT_TUNING_")
    }
    with (folder / "calls").open("a") as stream:
        call = dict(
            stage=stage,
            argv=sys.argv[1:],
            tuning=tuning,
            device=os.environ["HIP_VISIBLE_DEVICES"],
        )
        print(json.dumps(call), file=stream)

    if stage == "probe" and (folder / "probe.csv").exists():
        shutil.copyfile(folder / "probe.csv", tuning["HIPBLASLT_TUNING_CACHE_PATH"])
    if os.environ.get("FAKE_TIMEOUT") == stage:
        print("waiting for launch", file=sys.stderr, flush=True)
        time.sleep(60)
    print("unstructured output, not a result; error handling enabled")
    print("diagnostic from " + stage, file=sys.stderr)
    print(
        "Warning: Resource leak detected by SharedSignalPool, 2 Signals leaked.",
        file=sys.stderr,
    )
    result = folder / (stage + ".json")
    if result.exists():
        shutil.copyfile(result, option("--output_json"))
    return 23 if os.environ.get("FAKE_NONZERO") == stage else 0


if __name__ == "__main__":
    sys.exit(main())
