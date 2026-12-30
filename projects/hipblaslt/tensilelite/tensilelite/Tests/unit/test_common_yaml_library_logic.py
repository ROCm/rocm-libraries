################################################################################
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
################################################################################
"""Guard common test YAMLs against unneeded LibraryLogic/LibraryClient steps."""

from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml


pytestmark = pytest.mark.unit

_TESTS_DIR = Path(__file__).resolve().parent.parent
_COMMON_DIR = _TESTS_DIR / "common"
_LIBRARY_SECTIONS = ("LibraryLogic", "LibraryClient")


@dataclass(frozen=True)
class LibrarySectionsAllowed:
    path: str
    reason: str

    def __post_init__(self):
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError(
                f"LibraryLogic/LibraryClient whitelist entry for {self.path} requires a reason"
            )


_LIBRARY_SECTIONS_ALLOWED = {
    LibrarySectionsAllowed(
        "common/comm/gfx950/a2a_gemm_loop.yaml",
        "A2AGemm logic keyed per world and A2A extent, written and loaded by the client",
    ),
    LibrarySectionsAllowed(
        "common/comm/gfx950/fused_a2a.yaml",
        "fused GEMM+A2A logic keyed per world and A2A extent, written and loaded by the client",
    ),
    LibrarySectionsAllowed(
        "common/gemm/fp8nfp16mix_hfp8ns.yaml",
        "LibraryLogic built from real benchmark data (mixed FP8/F16 inputs)",
    ),
    LibrarySectionsAllowed(
        "common/gemm/gfx950/prediction_bf16.yaml",
        "end-to-end Prediction coverage for the non-MX types hipBLASLt ships: logic write, library build, Origami selection",
    ),
    LibrarySectionsAllowed(
        "common/gemm/xfp32.yaml",
        "GridBased LibraryLogic and LibraryClient built from real benchmark data (XF32)",
    ),
    LibrarySectionsAllowed(
        "common/groupedgemm/gfx11/grouped_gemm_gfx11.yaml",
        "grouped GEMM LibraryLogic built from real benchmark data (gfx11)",
    ),
    LibrarySectionsAllowed(
        "common/groupedgemm/grouped_gemm.yaml",
        "grouped GEMM FreeSize LibraryLogic built from real benchmark data",
    ),
    LibrarySectionsAllowed(
        "common/groupedgemm/grouped_gemm_ck_gfx942.yaml",
        "grouped GEMM LibraryLogic built from real benchmark data (gfx942)",
    ),
    LibrarySectionsAllowed(
        "common/sparse/gfx94x/libray_logic.yaml",
        "sparse GEMM LibraryLogic built from real benchmark data",
    ),
}

# Prediction logic with MXFP8 problem types: the logic write, library build and Origami selection
# run through LibraryClient. No other config covers Prediction with MX types.
_MX_PREDICTION_REASON = (
    "Prediction LibraryLogic and LibraryClient with MXFP8 problem types: the only coverage of "
    "Prediction logic write, library build and Origami selection for MX types"
)
_MX_PREDICTION_YAMLS = (
    "common/gemm/gfx950/mxfp8_residual_fail_classes_repro.yaml",
    "common/gemm/gfx950/mxfp8_verify_fail_repro.yaml",
    "common/gemm/gfx950/subtile_mxfp8_2d_scale_persistent_tail_rows.yaml",
    "common/gemm/gfx950/subtile_mxfp8_2d_scale_tail_rows.yaml",
    "common/gemm/gfx950/subtile_mxfp8_correctness_regression.yaml",
    "common/gemm/gfx950/subtile_mxfp8_correctness_regression_mt192x256_plr1_wgm4.yaml",
    "common/gemm/gfx950/subtile_mxfp8_correctness_regression_mt256x192_plr1_wgm1.yaml",
    "common/gemm/gfx950/subtile_mxfp8_correctness_regression_mt256x320_plr0_wgm1.yaml",
    "common/gemm/gfx950/subtile_mxfp8_correctness_regression_mt320x256_plr1_wgm4.yaml",
    "common/gemm/gfx950/subtile_mxfp8_deep_plr_k_below_depthu.yaml",
    "common/gemm/gfx950/subtile_mxfp8_localsplitu_a32x32.yaml",
    "common/gemm/gfx950/subtile_mxfp8_multi_du_multi_partition.yaml",
    "common/gemm/gfx950/subtile_mxfp8_multi_du_multi_partition_a32x32.yaml",
    "common/gemm/gfx950/subtile_mxfp8_pgr3_persistent_odd_wavetile.yaml",
    "common/gemm/gfx950/subtile_mxfp8_scale_limit_floor.yaml",
    "common/gemm/gfx950/subtile_mxfp8_scale_limit_floor_bc3.yaml",
    "common/gemm/gfx950/subtile_mxfp8_tail_loop.yaml",
    "common/gemm/gfx950/subtile_mxfp8_tail_loop_smoke.yaml",
    "common/gemm/gfx950/subtile_mxfp8_tail_loop_smoke_a32x32.yaml",
    "common/gemm/gfx950/subtile_persistent_multi_round.yaml",
)
_LIBRARY_SECTIONS_ALLOWED |= {
    LibrarySectionsAllowed(path, _MX_PREDICTION_REASON) for path in _MX_PREDICTION_YAMLS
}
_LIBRARY_SECTIONS_ALLOWED_PATHS = {entry.path for entry in _LIBRARY_SECTIONS_ALLOWED}


def _scanned_yaml_files():
    return sorted({
        path
        for pattern in ("*.yaml", "*.yml")
        for path in _COMMON_DIR.rglob(pattern)
    })


def _relative_to_tests(path):
    return path.relative_to(_TESTS_DIR).as_posix()


def _library_sections(path):
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        return []

    return [section for section in _LIBRARY_SECTIONS if section in data]


def test_library_sections_only_in_whitelisted_yaml_files():
    """LibraryLogic/LibraryClient steps cost run time; only listed YAMLs may have them."""
    stale_entries = []
    for entry in sorted(_LIBRARY_SECTIONS_ALLOWED, key=lambda entry: entry.path):
        yaml_path = _TESTS_DIR / entry.path
        if not yaml_path.is_file():
            stale_entries.append(f"{entry.path} (file does not exist; {entry.reason})")
        elif not _library_sections(yaml_path):
            stale_entries.append(
                f"{entry.path} (no LibraryLogic/LibraryClient section; {entry.reason})"
            )

    failures = []
    for yaml_path in _scanned_yaml_files():
        rel_path = _relative_to_tests(yaml_path)
        if rel_path in _LIBRARY_SECTIONS_ALLOWED_PATHS:
            continue

        sections = _library_sections(yaml_path)
        if sections:
            failures.append(f"{rel_path} ({', '.join(sections)})")

    if stale_entries or failures:
        message_parts = []
        if stale_entries:
            message_parts.append(
                "Stale LibraryLogic/LibraryClient whitelist entries:\n"
                + "\n".join(f"  - {entry}" for entry in stale_entries)
            )
        if failures:
            message_parts.append(
                "Only whitelisted Tests/common YAML files may have a top-level "
                "LibraryLogic or LibraryClient section (add an entry with a reason "
                "if the test needs the library path). Failing paths:\n"
                + "\n".join(f"  - {failure}" for failure in failures)
            )
        pytest.fail("\n\n".join(message_parts))
