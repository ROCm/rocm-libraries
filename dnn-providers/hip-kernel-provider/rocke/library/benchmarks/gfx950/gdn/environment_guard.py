# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib.util
import os
from pathlib import Path


def validate_environment(expected_revision: str | None = None) -> dict:
    path_text = os.environ.get("AICK2294_ENVIRONMENT_JSON", "")
    if not path_text:
        raise RuntimeError("AICK2294_ENVIRONMENT_JSON is required")
    revision = expected_revision or os.environ.get("AICK2294_APPROVED_IMPLEMENTATION_REVISION", "")
    source = Path(__file__).with_name("preflight_gdn_environment.py")
    spec = importlib.util.spec_from_file_location("aick2294_preflight", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.validate(Path(path_text).resolve(), revision)
