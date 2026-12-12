# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""A GPU job's trees, packed from the monitor's clone for the login host: rkmon_lib/gpu_pack.py says what it writes.

Usage: python3 -I -B gpu_pack.py --repo CLONE --out FILE --mode merge|head|develop --head SHA --develop SHA
[--pr N] [--base-branch NAME] PATH... Prints "MODE <mode>", or "STAGE_FAIL <why>" (exit 1).
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.dont_write_bytecode = True  # the toolkit's folder is read-only at run time
sys.path.insert(0, str(ROOT))
from rkmon_lib import gpu_pack  # noqa: E402

if __name__ == "__main__":
    sys.exit(gpu_pack.main())
