# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The generator of the API reference, loaded for the tests.

The generator lives with its Sphinx project in ``docs/reference``, outside the package, so it
is loaded from its file.
"""

import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "docs" / "reference" / "generate.py"


def _load():
    spec = importlib.util.spec_from_file_location("kintsugi_reference", PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


generate = _load()
