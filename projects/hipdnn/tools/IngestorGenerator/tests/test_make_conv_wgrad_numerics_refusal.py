# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""tools/make_conv_wgrad_numerics_refusal.py: which measured pairs the gfx950 wgrad numerics
refusal table lists, and that the committed table is one the tool writes."""

import json
import sys
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_TOOLS = _HERE.parent / "tools"
sys.path.insert(0, str(_TOOLS))

import launch_surface  # noqa: E402
import make_conv_wgrad_numerics_refusal as tool  # noqa: E402

_TABLE = (
    launch_surface.find_repo_root(_TOOLS)
    / "dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/packs"
    / "ConvWgradNumericsRefusalIds.inc"
)

BF16 = "2,64,64,512,512,3,3,1,1,1,1,1,1,1,bf16"
FP16 = "2,64,64,512,512,3,3,1,1,1,1,1,1,1,fp16"
ANY = "2,64,64,512,512,3,3,1,1,*,*,1,1,1,bf16"


@pytest.fixture
def bundle(tmp_path):
    """A bundle of one fp16 and three bf16 main kernels, and a helper."""
    kernels = [("f0", "fp16", 0), ("b0", "bf16", 0), ("b1", "bf16", 1)]
    kernels += [("b2", "bf16", 1), ("fold", "bf16", 2)]
    (tmp_path / "artifacts").mkdir()
    (tmp_path / "artifacts" / "pack.kdp.json").write_text(
        json.dumps(
            {
                "kernelDescriptors": [
                    {"id": i, "metadata": {"dtype": d, "kernel_family": f}}
                    for i, d, f in kernels
                ]
            }
        )
    )
    return tmp_path


def _sweep(path, *rows):
    lines = ["\t".join(tool.COLUMNS), *("\t".join(r) for r in rows)]
    path.write_text("\n".join(lines) + "\n")
    return path


def _run(bundle, *sweeps, extra=()):
    out = bundle / "table.inc"
    args = ["--bundle", str(bundle), "--out", str(out), *extra]
    for sweep in sweeps:
        args += ["--sweep", str(sweep)]
    code = tool.main(args)
    rows = (
        [l for l in out.read_text().splitlines() if l.startswith("{")]
        if out.exists()
        else []
    )
    return code, rows


@pytest.mark.parametrize(
    "verdict, ratio, k8, refused",
    [
        ("passed", "0.89", "pass", False),
        ("passed", "0.89", "", False),
        ("passed", "0.90", "pass", True),
        ("passed", "0.89", "fail", True),
        ("passed", "", "pass", True),
        ("passed", "nan", "pass", True),
        ("failed", "0.10", "pass", True),
    ],
)
def test_the_rules_that_refuse_a_pair(bundle, verdict, ratio, k8, refused):
    code, rows = _run(
        bundle, _sweep(bundle / "s.tsv", (BF16, "b0", verdict, ratio, k8))
    )
    assert code == 0
    assert rows == ([f'{{"{BF16}", "b0"}},'] if refused else [])


def test_one_bad_measurement_refuses_and_unshipped_kernels_are_left_out(bundle, capsys):
    first = _sweep(
        bundle / "a.tsv",
        (BF16, "b0", "passed", "0.5", "pass"),
        (BF16, "gone", "failed", "", ""),
        (FP16, "f0", "failed", "2.0", ""),
    )
    second = _sweep(
        bundle / "b.tsv",
        (BF16, "b0", "failed", "1.5", ""),
        (BF16, "b1", "passed", "0.5", ""),
        (ANY, "b1", "failed", "", ""),
        (BF16, "b1", "failed", "2.0", ""),
    )
    code, rows = _run(bundle, first, second)
    assert code == 0
    # Sorted; b1's own row on BF16 is covered by its any-padding one.
    assert rows == [
        f'{{"{ANY}", "b1"}},',
        f'{{"{BF16}", "b0"}},',
        f'{{"{FP16}", "f0"}},',
    ]
    report = capsys.readouterr().out
    assert "1 measured kernels are not shipped" in report
    assert "not measured: b2" in report
    assert "fold" not in report
    assert f"every measured kernel is refused on {FP16}" in report
    assert f"every measured kernel is refused on {BF16}" in report
    assert _run(bundle, first, second, extra=["--check"])[0] == 0
    assert _run(bundle, first, extra=["--check"])[0] == 1


@pytest.mark.parametrize(
    "problem, kernel",
    [
        (BF16, "f0"),
        (BF16.replace("bf16", "fp32"), "b0"),
        (ANY.replace("*,*", "*,1"), "b0"),
        ("2,64,64,512,512", "b0"),
    ],
)
def test_a_wrong_dtype_or_a_malformed_key_is_an_error(bundle, problem, kernel):
    sweep = _sweep(bundle / "s.tsv", (problem, kernel, "failed", "", ""))
    assert _run(bundle, sweep) == (2, [])


def test_the_committed_table_is_the_tools_own_rendering():
    text = _TABLE.read_text()
    pairs = [
        (line.split('"')[1], line.split('"')[3])
        for line in text.splitlines()
        if line.startswith("{")
    ]
    assert pairs
    for problem, _ in pairs:
        tool.problem_dtype(problem)
    assert tool.render(set(pairs)) == text
