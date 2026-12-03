# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
#
# tests/parity/_gemm_config_rows.py -- the shared half of the parity families whose
# rows are universal GEMM bodies named by a selector config string (gemm_hb,
# gemm_mn_layout): a row is (name, selector config string, layout, dtype).
#
# The Python emitter builds a row through rocke.dispatch.gemm.selector.parse_config;
# its C twin builds the same row through rocke::parse_universal_config. The C rows
# are not committed: `python <fam>_emit.py --c-cases` prints them, and run_diff.py
# writes them to <fam>_emit_cases.inc when it builds <fam>_emit.c, so the Python
# table is the one source of truth.
import sys

ARCH = "gfx950"


def _c_str(s: str) -> str:
    """``s`` as a C string literal."""
    if any(ch in s for ch in "\n\r\0"):
        raise ValueError(f"row field {s!r} has a control character")
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def c_cases(rows) -> str:
    """The rows of the ROWS table of the family's C emitter."""
    return "".join(
        "    {" + ", ".join(_c_str(str(f)) for f in row) + "},\n" for row in rows
    )


def spec_for(rows, idx: int):
    from rocke.dispatch.gemm.selector import parse_config
    from rocke.instances.common.gemm_universal import (
        DataSpec,
        TileSpec,
        TraitSpec,
        UniversalGemmSpec,
        is_valid_spec,
    )

    if not 0 <= idx < len(rows):
        raise SystemExit(f"unknown config index {idx}")
    name, cfg, lay, dt = rows[idx]
    tl, tr = parse_config(cfg)
    spec = UniversalGemmSpec(
        name=name,
        tile=TileSpec(**tl),
        trait=TraitSpec(**tr),
        data=DataSpec(dtype_a=dt, dtype_b=dt, dtype_c=dt, layout=lay),
    )
    ok, why = is_valid_spec(spec, arch=ARCH)
    if not ok:
        # a ValueError: the refusal the HIP source identity check recognises
        raise ValueError(f"invalid spec: {why}")
    return spec, ARCH


def build(spec, arch):
    from rocke.instances.common.gemm_universal import build_universal_gemm

    return build_universal_gemm(spec, arch)


def main(family: str, rows) -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--c-cases":
        sys.stdout.write(c_cases(rows))
        return 0
    from _emit_common import run_emit

    return run_emit(
        lambda idx: spec_for(rows, idx),
        build,
        usage=f"usage: {family}_emit.py <config_index>\n",
    )
