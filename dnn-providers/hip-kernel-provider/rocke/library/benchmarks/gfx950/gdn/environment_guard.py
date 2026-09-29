# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import re


def validate_environment() -> dict:
    path_text = os.environ.get("GDN_ENVIRONMENT_JSON", "")
    if not path_text:
        raise RuntimeError("GDN_ENVIRONMENT_JSON is required")
    revision = os.environ.get("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "")
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise RuntimeError(
            "AICK2294_APPROVED_IMPLEMENTATION_REVISION must be exactly "
            "40 lowercase hexadecimal characters"
        )
    source = Path(__file__).with_name("preflight_gdn_environment.py")
    spec = importlib.util.spec_from_file_location("aick2294_preflight", source)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load environment validator from {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate(Path(path_text).resolve(), revision)
