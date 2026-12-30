# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
################################################################################
# Codegen test for CGEMM (single-complex GEMM) on gfx1250 (WMMA, wave32).
#
# gfx1250 has no f64 matrix op and is WMMA-only. CGEMM is emulated as 4 real
# f32 matrix multiplies. Unlike MFMA (K=1), WMMA needs K=4 operands, so the
# interleaved complex load [r0,i0,r1,i1] is de-interleaved into planar
# [r0,r1]/[i0,i1] before the WMMA. This test compiles the kernels with
# --build-only (ISA pinned to gfx1250 in the yaml, so no GPU is needed) and
# asserts every emitted kernel contains that de-interleaved 4-WMMA pattern,
# with the accumulator-negate pair its conjugation calls for.
################################################################################

import re
from collections import defaultdict

import pytest

pytestmark = pytest.mark.unit

from pathlib import Path

from tensilelite import run

# Reuse the common CGEMM gfx1250 config (small enough to double as codegen input).
_CONFIG = (Path(__file__).parent / ".." / "common" / "gemm" / "gfx12"
           / "cgemm_gfx1250.yaml").resolve()


def _gfx1250_asm_supported() -> bool:
    import subprocess, tempfile, os
    from toolchain_test_helpers import cxx_compiler
    try:
        asm = cxx_compiler()
    except (ValueError, FileNotFoundError):
        return False
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.s")
        Path(src).write_text("v_wmma_f32_16x16x4_f32 v[0:7], v[8:9], v[8:9], v[0:7]\n")
        r = subprocess.run(
            [asm, "-x", "assembler", "-target", "amdgcn-amd-amdhsa",
             "-mcpu=gfx1250", "-c", src, "-o", os.path.join(d, "t.o")],
            capture_output=True,
        )
        return r.returncode == 0


_NEG_ACC = "neg_lo:[0,0,1]"
# Kernel file name: Cijk_A<indices>[_C]_B<indices>[_C]_C_B..., "_C" behind an operand marks its conjugation.
_NAME_RE = re.compile(r"Cijk_A[il]{2}k(_C)?_B[jl]{2}k(_C)?_C_B")
_WMMA_RE = re.compile(r"^v_wmma_f32_16x16x4_f32 v\[([^\]]+)\], [^/]*// (.*?)(?: <This is \d+-cycle>)?$")


def _expected_products(conj_a: bool, conj_b: bool) -> tuple[list[str], list[str]]:
    """Comments of the two matrix instructions on a real and on an imaginary accumulator, in program
    order.

    A product is subtracted through the accumulator, C = X - C ; C = Y - C, the subtracted product
    first: on the real part when both or neither operand is conjugated, else on the imaginary part.
    With both conjugated the imaginary part adds two products of negated operand copies.
    """
    if conj_a == conj_b:
        sign = "-" if conj_a else ""
        return (["Cr = Ai*Bi - Cr", "Cr = Ar*Br - Cr"],
                ["Ci += %sAi*Br" % sign, "Ci += %sAr*Bi" % sign])
    if conj_a:
        return ["Cr += Ar*Br", "Cr += Ai*Bi"], ["Ci = Ai*Br - Ci", "Ci = Ar*Bi - Ci"]
    return ["Cr += Ar*Br", "Cr += Ai*Bi"], ["Ci = Ar*Bi - Ci", "Ci = Ai*Br - Ci"]


def _check_kernel(asm_file: Path) -> tuple[bool, bool]:
    """Check the complex WMMA pattern of one kernel; return its (conjugate A, conjugate B)."""
    name = _NAME_RE.match(asm_file.name)
    assert name, asm_file.name
    conj_a, conj_b = bool(name[1]), bool(name[2])
    real, imag = _expected_products(conj_a, conj_b)
    lines = asm_file.read_text().splitlines()
    text = "\n".join(lines)

    # De-interleave of the interleaved complex load into planar operands.
    for part in ("deint A re", "deint A im", "deint B re", "deint B im"):
        assert part in text, (asm_file.name, part)
    # Operands are negated only when both are conjugated (-Ai and -Ar for the imaginary part).
    assert ("Ai=-Ai" in text) == ("Ar=-Ar" in text) == (conj_a and conj_b), asm_file.name

    # 4-multiply complex emulation with the WMMA f32 matrix op: every accumulator takes its two
    # products in order, and exactly the instructions of a pair negate the accumulator input.
    by_acc = defaultdict(list)
    for line in lines:
        if not line.startswith("v_wmma"):
            continue
        wmma = _WMMA_RE.match(line)
        assert wmma, (asm_file.name, line)
        by_acc[wmma[1]].append(wmma[2])
        assert (_NEG_ACC in line) == wmma[2].endswith((" - Cr", " - Ci")), (asm_file.name, line)
        assert line.count("neg_lo") == line.count(_NEG_ACC), (asm_file.name, line)
    assert by_acc, asm_file.name
    parts = defaultdict(int)
    for acc, comments in by_acc.items():
        expected = real if comments[0].startswith("Cr") else imag
        assert len(comments) % 2 == 0, (asm_file.name, acc)
        assert comments == expected * (len(comments) // 2), (asm_file.name, acc, comments[:4])
        parts[comments[0][:2]] += 1
    # One real and one imaginary accumulator per subtile.
    assert parts["Cr"] == parts["Ci"] == len(by_acc) // 2, asm_file.name
    return conj_a, conj_b


@pytest.mark.skipif(not _gfx1250_asm_supported(),
                    reason="assembler does not support gfx1250 WMMA")
def test_cgemm_gfx1250_codegen(tensile_args: list[str], tmp_path: Path) -> None:
    output_dir = tmp_path / "output"
    # Force gfx1250 last so it wins over any CI-provided --gpu-targets (this is a
    # gfx1250-only codegen check; other targets reject the complex WMMA solutions).
    args = [
        str(_CONFIG), str(output_dir), "--build-only",
        "--global-parameters", "KeepBuildTmp=True",
        *tensile_args,
        "--gpu-targets", "gfx1250",
    ]
    run.main(args)

    asm_files = sorted(output_dir.rglob("*C_B*.s"))
    assert asm_files, "no CGEMM assembly generated"
    orientations = set()
    for asm_file in asm_files:
        orientations.add(_check_kernel(asm_file))
    # The configuration covers both forms of the accumulator negate: the real pair (neither or both
    # operands conjugated) and the imaginary pair (one operand conjugated).
    assert {(False, False), (True, True), (False, True)} <= orientations
