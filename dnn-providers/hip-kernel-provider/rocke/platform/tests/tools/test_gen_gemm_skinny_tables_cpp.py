# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ gemm_skinny tables must hold exactly the Python dispatcher's rows.

The build generates the C++ copy from the DVC-tracked
``dispatch/gemm/skinny_table.json`` and ``skinny_native_table.json``
(``tools/gen_gemm_skinny_tables_cpp.py``); the Python dispatcher reads the same
files through ``skinny_table.py`` / ``skinny_native_table.py``. These tests hold
the generated text to the Python tables, and check that missing data stops with
the command that fetches it rather than producing empty tables.
"""

from __future__ import annotations

import importlib.util
import re

import pytest
from rocke.assets import platform_tools_dir, require_dvc_data
from rocke.dispatch.gemm.skinny_native_table import SKINNY_NATIVE_TABLE
from rocke.dispatch.gemm.skinny_table import SKINNY_TABLE
from rocke.tests.lanes import SOURCE_TREE, skip_until_reason

GENERATOR = platform_tools_dir() / "gen_gemm_skinny_tables_cpp.py"

# The installed test layout ships no tools/ tree.
pytestmark = pytest.mark.skipif(
    not GENERATOR.exists(),
    reason=skip_until_reason(
        SOURCE_TREE,
        reason="runs the platform's generator, which an installed test layout omits",
    ),
)


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location(
        "rocke_gen_gemm_skinny_tables_cpp", GENERATOR
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rows(text: str, macro: str) -> list[tuple]:
    """The arguments of every ``macro(...)`` row, strings unquoted, ints parsed."""
    out = []
    for args in re.findall(rf"^{macro}\((.*)\)$", text, flags=re.MULTILINE):
        out.append(
            tuple(
                a.strip('"') if a.startswith('"') else int(a) for a in args.split(", ")
            )
        )
    return out


def test_the_generated_tables_hold_the_python_rows_sorted(generator, tmp_path):
    out = tmp_path / "gemm_dispatch_skinny_tables.inc"
    assert generator.main(["--out", str(out)]) == 0
    text = out.read_text()
    assert _rows(text, "ROCKE_GD_SKINNY_TABLE") == [
        (*k, *v) for k, v in sorted(SKINNY_TABLE.items())
    ]
    assert _rows(text, "ROCKE_GD_SKINNY_NATIVE_TABLE") == [
        (arch, *k, *v)
        for arch in sorted(SKINNY_NATIVE_TABLE)
        for k, v in sorted(SKINNY_NATIVE_TABLE[arch].items())
    ]


def test_missing_data_names_the_pointer_to_pull(generator, tmp_path):
    missing = tmp_path / "skinny_table.json"
    with pytest.raises(SystemExit) as stopped:
        generator.load_entries(missing)
    assert f"dvc pull {missing}.dvc" in str(stopped.value)
    with pytest.raises(FileNotFoundError) as raised:
        require_dvc_data(missing)
    assert f"dvc pull {missing}.dvc" in str(raised.value)


def test_present_data_resolves_to_itself(tmp_path):
    present = tmp_path / "table.json"
    present.write_text("{}")
    assert require_dvc_data(present) == present
