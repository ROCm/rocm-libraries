# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Tests for hipBLASLt's ``scripts/generate_grouped_gemm_type_table.py``.

The script turns the grouped logic files into the grouped GEMM data type table
in ``docs/reference/data-type-support.rst``. The synthetic cases pin how it reads
logic headers and derives what a caller passes. The corpus case fails when the
committed table no longer matches the shipped logic, so a pull request that adds
or removes grouped kernels has to regenerate it.
"""

import importlib.util
from pathlib import Path

import pytest

from logic_corpus import corpus_required, needs_logic_corpus, require_logic_root

pytestmark = pytest.mark.unit

_PROJECT = Path(__file__).resolve().parents[4]
_SCRIPT = _PROJECT / "scripts" / "generate_grouped_gemm_type_table.py"
_TABLE = _PROJECT / "docs" / "data" / "reference" / "grouped-gemm-support.yaml"

_F32, _F16, _BF16, _F8N, _F8, _F4 = 0, 4, 7, 11, 15, 21


@pytest.fixture(scope="module")
def gen():
    if not _SCRIPT.is_file():
        pytest.skip("hipBLASLt scripts/ is not in this tree")
    spec = importlib.util.spec_from_file_location("generate_grouped_gemm_type_table", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _problem_type(**overrides):
    fields = {
        "ComputeDataType": _F32,
        "DataType": _F16,
        "DataTypeA": _F16,
        "DataTypeB": _F16,
        "DestDataType": _F16,
        "F32XdlMathOp": _F32,
        "GroupedGemm": True,
        "TransposeA": False,
        "TransposeB": False,
    }
    fields.update(overrides)
    return {k: v for k, v in fields.items() if v is not None}


def _yaml_lines(mapping, indent):
    return "".join(
        f"{' ' * indent}{k}: {str(v).lower() if isinstance(v, bool) else v}\n"
        for k, v in mapping.items()
    )


def _write_dict_logic(path, arch, problemType, solutions=("{}",), default=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"MinimumRequiredVersion: 5.0.0\nScheduleName: {arch}\nArchitectureName: {arch}\n"
        "CUCount: null\nDeviceNames: [Device 0049]\nProblemType:\n"
        + _yaml_lines(problemType, 2)
        + f"DefaultSolution: {{{default}}}\nSolutions:\n"
        + "".join(f"- {s}\n" for s in solutions)
    )
    return path


def _write_list_logic(path, arch, problemType, solutions=("{}",)):
    path.parent.mkdir(parents=True, exist_ok=True)
    body = _yaml_lines(problemType, 2)
    path.write_text(
        f"- {{MinimumRequiredVersion: 5.0.0}}\n- schedule\n- {arch}\n- [Device 73f0]\n"
        f"- {body[2:]}"
        f"- [{', '.join(solutions)}]\n"
    )
    return path


def _rows(gen, root):
    return {
        (r.architecture, r.a_type, r.b_type, r.cd_type, r.compute_type, r.notes): sorted(t)
        for r, t in gen.collect(root).items()
    }


def test_reads_both_header_formats_and_skips_plain_gemm(gen, tmp_path):
    _write_dict_logic(tmp_path / "a" / "hhs_nn.yaml", "gfx942", _problem_type())
    _write_dict_logic(
        tmp_path / "a" / "plain.yaml", "gfx942", _problem_type(GroupedGemm=False, DataTypeA=_BF16)
    )
    # The legacy list format, with no DataTypeA or DataTypeB, as aldebaran's files are.
    _write_list_logic(
        tmp_path / "b" / "hss_tn.yaml",
        "gfx90a",
        _problem_type(DataTypeA=None, DataTypeB=None, DestDataType=_F32, TransposeA=True),
    )
    assert _rows(gen, tmp_path) == {
        ("gfx942", "HIP_R_16F", "HIP_R_16F", "HIP_R_16F", "HIPBLAS_COMPUTE_32F", ""): ["NN"],
        ("gfx90a", "HIP_R_16F", "HIP_R_16F", "HIP_R_32F", "HIPBLAS_COMPUTE_32F", ""): ["TN"],
    }


def test_list_header_reads_architecture_mapping(gen, tmp_path):
    path = _write_list_logic(
        tmp_path / "x.yaml", "{Architecture: gfx950, CUCount: 256}", _problem_type()
    )
    assert gen.read_header(path)[0] == "gfx950"


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, "HIPBLAS_COMPUTE_32F"),
        (
            {"DataType": _F32, "DataTypeA": _F32, "DataTypeB": _F32, "F32XdlMathOp": 10},
            "HIPBLAS_COMPUTE_32F_FAST_TF32",
        ),
        # hipBLASLt computes a mixed f16 x fp8 problem in fp8 unless asked for FAST_16F.
        ({"DataTypeB": _F8N}, "HIPBLAS_COMPUTE_32F_FAST_16F"),
        ({"DataTypeA": _F8N}, "HIPBLAS_COMPUTE_32F_FAST_16F"),
        (
            {"DataType": _BF16, "DataTypeA": _BF16, "DataTypeB": _F8N},
            "HIPBLAS_COMPUTE_32F_FAST_16BF",
        ),
        ({"DataType": _F8N, "DataTypeA": _F8N, "DataTypeB": _F8N}, "HIPBLAS_COMPUTE_32F"),
        ({"DataType": _F8, "DataTypeA": _F8, "DataTypeB": _F4}, "HIPBLAS_COMPUTE_32F"),
    ],
)
def test_compute_type(gen, tmp_path, fields, expected):
    row, _ = gen.classify("gfx942", _problem_type(**fields), tmp_path / "x.yaml")
    assert row.compute_type == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"DataTypeA": 24},  # Int4 has no row yet.
        {"DestDataType": "h"},
        {"ComputeDataType": _F16},
        {"DataType": _F8N, "DataTypeA": _F16, "DataTypeB": _BF16},
        {"DataType": _F16, "F32XdlMathOp": 10},
    ],
)
def test_unmodelled_combination_raises(gen, tmp_path, fields):
    with pytest.raises(gen.LogicFileError):
        gen.classify("gfx942", _problem_type(**fields), tmp_path / "x.yaml")


def _mx(**fields):
    mx = dict(
        DataType=_F4,
        DataTypeA=_F4,
        DataTypeB=_F4,
        DestDataType=_BF16,
        TransposeA=True,
        MXBlockA=32,
        MXBlockB=32,
        DataTypeMXSA=22,
        DataTypeMXSB=22,
    )
    mx.update(fields)
    return _problem_type(**mx)


def test_mx_on_gfx950_resolves_auto_to_pre_swizzled_scales(gen, tmp_path):
    _write_list_logic(tmp_path / "f4.yaml", "gfx950", _mx(), ("{ISA: [9, 5, 0]}",))
    _write_dict_logic(
        tmp_path / "f8.yaml",
        "gfx950",
        _mx(DataType=_F8, DataTypeA=_F8, DataTypeB=_F8),
        ("{MXScaleFormat: HostPreSwizzle}",),
        default="ISA: [9, 5, 0]",
    )
    notes = {r.notes for r in gen.collect(tmp_path)}
    assert notes == {gen._MX_NOTES["HostPreSwizzle"]}
    assert "BLK32_UE8M0_32_8_EXT" in notes.pop()


@pytest.mark.parametrize(
    "solution",
    [
        "{ISA: [12, 5, 0]}",  # Auto resolves to NoSwizzle off gfx950.
        "{ISA: [9, 5, 0], MXLoadInst: TDM}",  # Auto resolves to InMemorySwizzle.
        "{ISA: [9, 5, 0], MXScaleFormat: NoSwizzle}",
    ],
)
def test_mx_scale_format_without_a_note_raises(gen, tmp_path, solution):
    _write_list_logic(tmp_path / "f4.yaml", "gfx950", _mx(), (solution,))
    with pytest.raises(gen.LogicFileError):
        gen.collect(tmp_path)


def test_render_merges_transposes_and_orders_architectures(gen, tmp_path):
    for arch in ("gfx1250-strict", "gfx1250", "gfx950", "gfx90a", "gfx908"):
        for ta, tb in ((True, True), (False, True), (True, False), (False, False)):
            _write_dict_logic(
                tmp_path / arch / f"{ta}{tb}.yaml",
                arch,
                _problem_type(TransposeA=ta, TransposeB=tb),
            )
    text = gen.render(gen.collect(tmp_path))
    archs = [l.split('"')[1] for l in text.splitlines() if "architecture:" in l]
    assert archs == ["gfx908", "gfx90a", "gfx950", "gfx1250", "gfx1250-strict"]
    assert text.count('transposes: "NN, NT, TN, TT"') == 5


def test_check_reports_a_stale_table(gen, tmp_path, capsys):
    logic = tmp_path / "logic"
    _write_dict_logic(logic / "hhs.yaml", "gfx942", _problem_type())
    table = tmp_path / "table.yaml"
    args = ["--logic-root", str(logic), "--output", str(table)]
    assert gen.main(args + ["--check"]) == 1
    assert gen.main(args) == 0
    assert gen.main(args + ["--check"]) == 0
    _write_dict_logic(logic / "hss.yaml", "gfx942", _problem_type(DestDataType=_F32))
    assert gen.main(args + ["--check"]) == 1
    assert '+    cd_type: "HIP_R_32F"' in capsys.readouterr().out


@needs_logic_corpus
def test_docs_table_matches_logic_corpus(gen):
    root = require_logic_root()
    if not _TABLE.is_file():
        message = f"{_TABLE} is not in this tree"
        if corpus_required():
            pytest.fail(message, pytrace=False)
        pytest.skip(message)
    expected = gen.render(gen.collect(root))
    assert _TABLE.read_text(encoding="utf-8") == expected, (
        "The grouped GEMM type table is stale. From projects/hipblaslt, run "
        "python scripts/generate_grouped_gemm_type_table.py and commit the result."
    )
