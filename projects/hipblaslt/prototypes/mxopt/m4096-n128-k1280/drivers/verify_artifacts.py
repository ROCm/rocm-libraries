# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Verify the current full-chain paired results."""
from pathlib import Path
import runpy
runpy.run_path(str(Path(__file__).resolve().parent/"review1-full-20261215/verify.py"),run_name="__main__")
