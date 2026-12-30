# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The classification of TensileLite's ProblemType keys, the request forms and the header gate.

The tables that copy hipBLASLt's API are compared with its sources; the probes need
TensileLite's generator and the ROCm assembler. CPU only.
"""

import copy
import dataclasses
import importlib
import itertools
import json
import os
import re
from pathlib import Path

import pytest
from kintsugi.advisor.zeroshot import axes, coverage, discovery, driver, guard, oracle

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator
from .test_coverage import library, row, write_logic

ROOT = Path(__file__).resolve().parents[3]
REPORT = coverage.report  # the fakes replace it
F16, BF16, F8, F32C = "f16->f16/f32", "bf16->bf16/f32", "f8->bf16/f32", "f32c->f32c/f32c"

pytestmark = needs_generator


def source(name):
    return (ROOT / axes.SOURCES[name]).read_text()


def problem():
    return importlib.import_module("tensilelite.SolutionStructs.Problem")


def function(text, name):
    """The body of the C++ function whose definition starts with ``name``."""
    body = text[text.index(name) :]
    return body[: body.index("\n    }\n" if body.index("{") > body.index("\n") else "\n}\n")]


def cases(body):
    """``{returned expression: [case labels]}`` of a switch."""
    out, pending = {}, []
    for line in body.splitlines():
        found = re.match(r"\s*case (\w+):", line)
        if found:
            pending.append(found.group(1))
        returned = re.match(r"\s*return (.+);", line)
        if returned and pending:
            out.setdefault(returned.group(1), []).extend(pending)
            pending = []
    return out


# --- the classification ----------------------------------------------------------------------


def test_every_problem_type_key_is_classified_once():
    defaults = set(problem()._defaultProblemType)
    table = axes.classification()
    assert {key for key, axis in table.items() if not axis.config} == defaults
    # The config keys ProblemType reads beside its defaults are classified too.
    text = source("problem")
    init = text[
        text.index("class ProblemType(Mapping):") : text.index("def _checkIfSupportedGEMMType")
    ]
    read = set(re.findall(r'"(\w+)" in config', init)) | set(re.findall(r'config\["(\w+)"\]', init))
    read |= set(re.findall(r'config\.get\("(\w+)"', init))
    assert read - defaults == {key for key, axis in table.items() if axis.config}
    for axis in table.values():
        assert axis.kind in axes.KINDS and axis.match in axes.MATCHES and axis.reason
        assert (axis.kind == "delegated") == bool(axis.owner)
        assert not axis.pins or axis.kind == "enumerated"


def test_an_unclassified_key_stops_the_gate(tmp_path, monkeypatch):
    module, defaults = problem(), problem()._defaultProblemType
    logic = write_logic(tmp_path, "gfxX", F16, "NN")
    # A copy, so the generator's own table keeps its order for every other test.
    monkeypatch.setattr(module, "_defaultProblemType", {**defaults, "BrandNewKey": False})
    with pytest.raises(axes.Unclassified, match="BrandNewKey"):
        axes.classification()
    report = coverage.report("gfxX", [row(F16, "served")])
    assert not report["passes"] and not report["architecture_complete"]
    assert "BrandNewKey" in report["reasons"][0] and "BrandNewKey" in report["axes"]["unclassified"]
    assert "BrandNewKey" in coverage.artifact_problem("gfxX", F16, "NN", logic, tmp_path)
    # A key TensileLite drops is as unclassified as one it adds.
    dropped = {k: v for k, v in defaults.items() if k != "TileAwareSelection"}
    monkeypatch.setattr(module, "_defaultProblemType", dropped)
    with pytest.raises(axes.Unclassified, match="TileAwareSelection"):
        axes.classification()
    # Form rows, listed from the generator's own table, are not reconciled with a table that
    # has an unclassified key. The memo is cleared so that the forms are listed with the key.
    # The report says so, and a job that names forms fails for that too.
    monkeypatch.setattr(module, "_defaultProblemType", defaults)
    axes._listed.cache_clear()
    try:
        forms = every_form(F16, coverage.LAYOUTS)
        monkeypatch.setattr(module, "_defaultProblemType", {**defaults, "BrandNewKey": False})
        axes._listed.cache_clear()
        probed = coverage.report("gfxX", [row(F16, "served")], variant_list=forms)
        named = coverage.report("gfxX", [row(F16, "served")], variant_list=forms, forms="all")
    finally:
        axes._listed.cache_clear()
    why = "the job's forms were not reconciled with the classification"
    assert why in named["reasons"] and why not in probed["reasons"]
    for found in (probed, named):
        assert not found["passes"] and not found["architecture_complete"]
        assert any(
            item.startswith("forms not reconciled with the classification:")
            and "BrandNewKey" in item
            for item in found["incomplete"]
        )


def test_every_reason_has_evidence_that_holds():
    extra = axes.SWIZZLE_EVIDENCE + axes.IMPLIED_EVIDENCE
    texts = {}
    for owner, evidence in [(a.key, a.evidence) for a in axes.AXES.values()] + [("api", extra)]:
        assert evidence, f"{owner} has a reason without evidence"
        for path, text, present in evidence:
            assert path in axes.SOURCES.values(), (owner, path)
            texts.setdefault(path, (ROOT / path).read_text())
            assert (text in texts[path]) == present, (owner, path, text, present)
    # An exclusion rests on the absence of a request. A predicate existing is not enough.
    for axis in axes.AXES.values():
        if axis.kind == "excluded":
            assert any(not present for _, _, present in axis.evidence), axis.key


def test_enumerated_domains_come_from_the_generator_and_the_api():
    module, alpha = problem(), importlib.import_module("tensilelite.Common.ScaleAlphaVec")
    for key, axis in axes.AXES.items():
        if axis.kind == "enumerated":
            values = axes.domain(key)
            assert len(values) >= 1 and set(axes.requests(key)) - set(values) <= {4}, key
            default = module._defaultProblemType.get(key)
            if isinstance(default, (bool, str)) and key not in ("DataTypeMXSA", "DataTypeMXSB"):
                assert default in values, key
    assert axes.domain("UseScaleAlphaVec") == tuple(alpha.VALID_SCALE_ALPHA_VEC_MODES)
    assert axes.domain("FusedA2A") == tuple(module.FUSED_A2A_MODES)
    assert axes.domain("Int4EncodingA") == tuple(module._INT4_ENCODING_CHAR)
    assert set(axes.domain("DataType")) == {t for r in module._validGEMMTypes for t in r[:2]}
    assert f"biasSrcList = {list(axes.domain('BiasSrc'))!r}".replace("'", '"') in source("problem")
    assert axes.domain("UseBias") == (0, 1, 2, 3)
    assert '"UseBias": 0,  # =1 support bias vector on M direction, =2' in source("problem")
    assert "=3 support bias vector on both M,N direction" in source("problem")
    # The math types the host sets, and the bias it requests as a flag.
    data_type = importlib.import_module("tensilelite.Common.DataType").DataType
    math = set(re.findall(r"setF32XdlMathOp\(rocisa::DataType::(\w+)\)", source("host")))
    chars = {row["enum"].name: row["char"] for row in data_type.properties}
    assert {chars[name] for name in math} == set(axes.domain("F32XdlMathOp")) == {"S", "X"}
    assert axes.domain("F32XdlMathOp") == ("S", "X")  # each once, the plain type first
    assert 'self["F32XdlMathOp"] = DataType(DataTypeEnum.Float)' in source("problem")
    assert "tensileProblem.setUseBias(prob.bias != nullptr);" in source("host")
    assert axes.requests("UseBias") == (0, 1) and set(axes.requests("UseBias")) < set(
        axes.domain("UseBias")
    )
    groups = ", ".join(str(g) for g in axes.INT4_GROUPS)
    assert f"g not in ({groups})" in source("contractions")
    # The least library value that admits each request. A device-scalar alpha needs mode 5.
    assert axes.library_values("UseScaleAlphaVec") == (0, 1, 5)
    assert axes.library_values("UseBias") == (0, 1)
    assert axes.serves("UseScaleAB", "Scalar", "") and not axes.serves("UseScaleAB", "", "Scalar")
    assert not axes.serves("UseScaleAB", "Vector", "Scalar")
    assert axes.serves("UseScaleAlphaVec", 5, 4) and not axes.serves("UseScaleAlphaVec", 1, 4)
    assert not axes.serves("OutputAmaxD", True, False)
    assert axes.serves("OutputAmaxD", True, True)  # a value serves itself under every rule
    # A library serves a request for int4 group sizes it holds, and no request without sizes.
    assert axes.serves("ScaleBlockSizesA", (32, 64, 128), (64,))
    assert not axes.serves("ScaleBlockSizesA", (32,), (64,))
    assert not axes.serves("ScaleBlockSizesA", (32, 64, 128), ())
    with pytest.raises(KeyError):
        axes.domain("UseBeta")


def test_api_tables_match_hipblaslt_sources():
    DataType = importlib.import_module("tensilelite.Common.DataType").DataType
    char = {DataType(r["char"]).toName(): r["char"] for r in DataType.properties}
    host, utility = source("host"), source("utility")
    storage = cases(function(source("type_map"), "hipDataType_to_tensile_type"))
    assert {char[e.split("::")[-1]] for e in storage if "None" not in e} == set(axes.API_STORAGE)
    fast = {}
    for index, name in enumerate(("roc2TensileComputeInputTypeA", "roc2TensileComputeInputTypeB")):
        body = function(host, f"        {name}(")
        for returned, labels in cases(body[: body.index("default:")]).items():
            for label in labels:
                mode = label.removeprefix("rocblaslt_compute_f32_fast_")
                fast.setdefault(mode, [None, None])[index] = char[returned.split("::")[-1]]
        narrow = re.findall(r"type[AB] == rocisa::DataType::(\w+)", body[body.rindex("if(type") :])
        assert {char[n] for n in narrow} == set(axes.API_NARROW)
        assert "if(typeA == rocisa::DataType::Int4)" in body
        assert "TensileLite::DataTypeInfo::Get(typeA).elementSize" in body
    assert {mode: tuple(pair) for mode, pair in fast.items()} == axes.API_FAST_COMPUTE
    scale = function(host, "inline void setTensileScaleAB(")
    assert set(re.findall(r'setUseScaleAB\("(\w*)"\)', scale)) == set(axes.API_SCALE_AB)
    # Every epilogue enumerator, and what each of the five helpers says about it.
    names = re.findall(r"ROCBLASLT_EPILOGUE_(\w+)\s*=", source("types"))
    assert set(names) == set(axes.API_EPILOGUES)

    def enabled(function_name, text):
        body = function(text, f"inline bool {function_name}(")
        return {label.removeprefix("ROCBLASLT_EPILOGUE_") for label in cases(body).get("true", [])}

    flags = [enabled(f"is_{n}_enabled", utility) for n in ("act", "bias", "e", "grad")]
    sources = cases(function(host, "getBiasSrc(rocblaslt_epilogue epilogue)"))
    bias_source = {
        label.removeprefix("ROCBLASLT_EPILOGUE_"): returned.split("::")[-1]
        for returned, labels in sources.items()
        for label in labels
    }
    for name in names:
        expected = (*(name in flag for flag in flags), bias_source.get(name, "D"))
        assert axes.API_EPILOGUES[name] == expected, name
    assert (
        "setUseScaleAlphaVec(prob.deviceScalarAlpha ? TensileLite::ScaleAlphaVecDeviceScalarBit"
        in host
    )
    # A request has no alpha vector, one along M (a flag), or the device-scalar bit.
    alpha = importlib.import_module("tensilelite.Common.ScaleAlphaVec")
    assert axes.API_ALPHA_REQUESTS == (0, 1, alpha.SCALE_ALPHA_DEVICE_SCALAR_BIT)
    assert ": prob.scaleAlphaVec != nullptr);" in host
    # The fused modes the host maps a request to. A mode of the generator alone is no request.
    fused = function(host, "TensileLite::FusedA2A toTensileFusedA2A(")
    mapped = set(re.findall(r"return TensileLite::FusedA2A::(\w+);", fused))
    assert mapped == set(axes.API_FUSED_A2A) <= set(axes.domain("FusedA2A"))
    assert axes.requests("FusedA2A") == axes.API_FUSED_A2A


def test_api_mac_types_follow_the_host_rules():
    assert axes.api_mac("H", "H") == ("H", "H") and axes.api_mac("H", "S") == ("H", "H")
    assert axes.api_mac("S", "H") == ("H", "H") and axes.api_mac("F8", "B8") == ("F8", "B8")
    assert axes.api_mac("H", "F8") == ("F8", "F8") and axes.api_mac("I4", "B") == ("B", "B")
    assert axes.api_mac("H", "H", "f8_fnuz") == ("F8N", "F8N")
    assert not axes.api_hpa("S", "S") and axes.api_hpa("H", "S") and axes.api_hpa("I4", "S")
    # Every type the API reaches is the MAC type of its own storage, with the label's HPA.
    for label, item in coverage.candidates().items():
        if not item["api_unreachable"]:
            a, b, _, compute = item["key"][:4]
            assert axes.api_mac(a, b) == (a, b), label
            assert item["fields"]["HighPrecisionAccumulate"] == axes.api_hpa(a, compute), label
    reach = axes.api_storage("F8N", "F8N", "S")
    assert reach[("H", "H")] == "compute mode f32_fast_f8_fnuz"  # both operands converted
    assert ("H", "H") not in axes.api_storage("F8N", "F8N", "H")
    assert "no fast compute mode" in axes.api_storage("H", "H", "S")[("H", "S")]


# --- labels and forms ------------------------------------------------------------------------


def test_a_label_carries_its_form_and_refuses_what_is_not_enumerated(monkeypatch):
    monkeypatch.setattr(axes, "OWNERS", {})  # no owner of forms is registered
    label = f"{F16}+UseScaleAB=Scalar+UseScaleCD"
    assert axes.split(label) == (F16, {"UseScaleAB": "Scalar", "UseScaleCD": True})
    assert axes.join(F16, {"UseScaleCD": True, "UseScaleAB": "Scalar"}) == label
    assert coverage.base(label) == F16 and coverage.known(label) and coverage.known(F16)
    assert coverage.fields(label) == dict(
        coverage.fields(F16), UseScaleAB="Scalar", UseScaleCD=True
    )
    assert coverage.layouts(f"{F32C}+GroupedGemm") == coverage.layouts(F32C)
    converted = coverage.fields(f"{F8}+DataTypeA=f16+DataTypeB=f16")
    assert (converted["DataTypeA"], converted["MacDataTypeA"]) == ("H", "F8")
    assert converted["HighPrecisionAccumulate"] is True
    # A stored as fp32 is as wide as the compute type, so hipBLASLt turns HPA off.
    assert coverage.fields(f"{F16}+DataTypeA=f32")["HighPrecisionAccumulate"] is False
    assert coverage.mi_shapes(converted) == coverage.mi_shapes(coverage.fields(F8))
    aux = coverage.fields(f"{F16}+UseE")
    assert aux["Activation"] is True and aux["ActivationType"] == "hipblaslt_all"
    assert coverage.fields(f"{F16}+Gradient+BiasSrc=A")["UseBias"] == 1
    for bad, why in (
        (f"{F16}+UseBeta", "fixed"),
        (f"{F16}+Sparse=1", "excluded"),
        (f"{F16}+MXBlockA=32", "mx stage report"),
        (f"{F16}+UseScaleAB=Tensor", "not a value"),
        (f"{F16}+DataTypeA=f128", "not a value"),
        (f"{F16}+UseScaleCD=1", "flag"),
        (f"{F16}+UseScaleAB", "needs a value"),
        (f"{F16}+NoSuchKey", "not a ProblemType key"),
        (f"{F16}+UseScaleCD+UseScaleCD", "twice"),
    ):
        with pytest.raises(ValueError, match=why):
            axes.split(bad)
        assert not coverage.known(bad)
    assert not coverage.known("f128->f128/f128+UseScaleCD")


def test_forms_list_every_request_class_per_layout():
    forms = {form.name: form for form in axes.forms(F16, "TN")}
    assert len(forms) == len(axes.forms(F16, "TN"))  # names are unique
    classes = {form.cls for form in forms.values()}
    assert classes >= {"scale", "epilogue", "conversion", "int4", "swizzle", "amax", "grouped"}
    assert classes >= {"aux", "gradient", "peer", "a2a"}
    scale = [name for name, form in forms.items() if form.cls == "scale"]
    assert sorted(scale) == sorted(
        ["UseScaleCD", "UseScaleAB=Scalar", "UseScaleAB=Scalar+UseScaleCD"]
        + ["UseScaleAB=Vector", "UseScaleAB=Vector+UseScaleCD"]
    )
    assert forms["OutputAmaxD"].pins == {"GlobalSplitU": 1, "StreamK": 0}
    assert forms["SwizzleTensorA"].pins == {"DirectToVgprA": True}  # a bool to TensileLite
    both = forms["SwizzleTensorA+SwizzleTensorB"]
    assert both.pins == {"DirectToVgprA": True, "DirectToVgprB": True}
    # In TN, A is transposed and B is not. A bias gradient of D alone is no epilogue of the API.
    assert [name for name, form in forms.items() if form.unreachable] == ["Gradient"]
    assert "is_grad_enabled" in forms["Gradient"].unreachable
    # The same forms in other layouts. The API refuses a swizzled A that is not transposed,
    # and the reason is the layout's own.
    nn = {form.name: form for form in axes.forms(F16, "NN")}
    assert "validateMatmulSwizzleArgs" in nn["SwizzleTensorA"].unreachable
    assert not nn["SwizzleTensorB"].unreachable
    tt = {form.name: form for form in axes.forms(F16, "TT")}
    assert "validateMatmulSwizzleArgs" in tt["SwizzleTensorB"].unreachable
    assert "swizzled A" in nn["SwizzleTensorA+SwizzleTensorB"].unreachable
    assert "swizzled B" in tt["SwizzleTensorA+SwizzleTensorB"].unreachable
    # The gradient and aux classes are those of the API's epilogues, in each aux type.
    gradient = {name for name, form in forms.items() if form.cls == "gradient"}
    # They are exactly the key alone, the bias gradient of A and of B, and the activation
    # gradient with E in D's type (the default) and in every other type the API stores.
    aux = [coverage._type_name(t) for t in axes.API_STORAGE if t != "H"]
    assert len(aux) == len(set(aux)) == len(axes.API_STORAGE) - 1
    assert gradient == {
        "Gradient",
        "UseE+Gradient",
        "Gradient+BiasSrc=A",
        "Gradient+BiasSrc=B",
        *(f"DataTypeE={name}+UseE+Gradient" for name in aux),
    }
    assert "DataTypeE=f32+UseE+Gradient" in gradient  # the host takes the E type of a gradient
    assert "this->aux_type = this->d_type;" in source("host")
    assert "UseE" in forms and forms["DataTypeE=f32+UseE"].fields["DataTypeE"] == "S"
    assert forms["UseScaleAlphaVec=5"].cls == "epilogue"
    int4 = [form for form in forms.values() if form.cls == "int4"]
    assert len(int4) == 8 and all(f.fields["ScaleBlockSizesA"] == [32, 64, 128] for f in int4)
    assert {form.fields.get("DataTypeB", "H") for form in int4} == set(axes.API_INT4_B)
    # Every form is named by its own fields, so the label parses back to them.
    for name, form in forms.items():
        explicit = axes.split(f"{F16}+{name}")[1]
        assert axes.complete(coverage.candidates()[F16]["key"], explicit) == form.fields, name


def test_every_value_of_every_enumerated_key_is_a_form():
    module = problem()
    listed = [form for label in (F16, F8, "f32->f32/f32") for form in axes.forms(label, "TN")]
    for key, axis in axes.AXES.items():
        if axis.kind != "enumerated" or axis.group in axes.BASE_GROUPS:
            continue
        default = module._defaultProblemType.get(key, axes.OFF.get(key))
        if key == "ScaleBlockSizesA":
            # One library holds every group size, so it serves each request of one.
            assert any(form.fields.get(key) == list(axes.INT4_GROUPS) for form in listed)
            continue
        for value in axes.library_values(key):
            if value != default:
                assert any(form.fields.get(key) == value for form in listed), (key, value)


def test_a_newly_classified_key_gets_a_form(monkeypatch):
    module = problem()
    monkeypatch.setattr(
        module, "_defaultProblemType", {**module._defaultProblemType, "OutputNewD": False}
    )
    new = axes._enumerated("OutputNewD", "amax", "equal", "a new flag", ("f", "t", True))
    monkeypatch.setattr(axes, "AXES", {**axes.AXES, "OutputNewD": new})
    axes._listed.cache_clear()
    try:
        new_form = {form.name: form for form in axes.forms(F16, "NN")}["OutputNewD"]
        assert new_form.cls == "amax" and new_form.fields == {"OutputNewD": True}
        # A key that is not a flag needs its values stated. Without them the listing stops.
        monkeypatch.setattr(
            module, "_defaultProblemType", {**module._defaultProblemType, "NewMode": "off"}
        )
        mode = dataclasses.replace(new, key="NewMode", reason="a new mode")
        monkeypatch.setattr(axes, "AXES", {**axes.AXES, "NewMode": mode})
        axes._listed.cache_clear()
        with pytest.raises(axes.Unclassified, match="enumerated key NewMode has no value domain"):
            axes.forms(F16, "NN")
    finally:
        axes._listed.cache_clear()


def test_converted_inputs_cover_one_operand_and_both():
    listed = axes.conversions(F8, "NN")
    found = {form.name: form for form in listed}
    assert len(listed) == len(found)  # no form is listed twice
    assert "DataTypeA=f16" in found and "DataTypeB=f16" in found
    assert "no fast compute mode" in found["DataTypeA=f16"].via  # fp8 B is its own MAC type
    assert found["DataTypeA=f16+DataTypeB=f16"].via == "compute mode f32_fast_f8"
    pairs = [name for name in found if "DataTypeA" in name and "DataTypeB" in name]
    assert len(pairs) > len(found) - len(pairs) > 0
    assert "DataTypeA=f16+DataTypeB=bf16" in found  # a mixed pair, both operands converted
    # Exactly every storage pair of the API but the type's own, since the f8 fast mode computes
    # each of them in fp8. Int4 weights are the int4 class.

    def named(a, b):
        sides = (("A", a), ("B", b))
        return "+".join(
            f"DataType{side}={coverage._type_name(t)}" for side, t in sides if t != "F8"
        )

    assert coverage.candidates()[F8]["key"][:2] == ["F8", "F8"]
    assert {name for name, form in found.items() if form.cls == "conversion"} == {
        named(a, b)
        for a, b in itertools.product(axes.API_STORAGE, repeat=2)
        if a != "I4" and (a, b) != ("F8", "F8")
    }
    # Every storage pair is its own form, whatever its halves do, in both encodings.
    assert "DataTypeA=f32+DataTypeB=f32" in {form.name for form in axes.conversions(F16)}
    assert any("f8n" in form.name for form in axes.conversions(F16, "NN"))


def test_storage_follows_the_argument_checks_of_the_api():
    text = source("mat_utils")
    for _, expected, present in axes.API_COMPUTE_EVIDENCE + axes.API_INT4_EVIDENCE:
        assert (expected in text) is present
    checks = function(text, "inline rocblaslt_status validateMatmulArgs(")
    xf32 = checks[: checks.index("&& compute_type == rocblaslt_compute_f32_fast_xf32)")]
    assert xf32.rstrip().endswith(
        "type_a == HIP_R_32F && type_b == HIP_R_32F && type_c == HIP_R_32F && type_d == HIP_R_32F)"
    )
    i32 = checks[: checks.index("&& compute_type == rocblaslt_compute_i32)")]
    assert i32.count("type_a == HIP_R_8I && type_b == HIP_R_8I") == 2
    scale = function(text, "inline hipDataType w4a16ScaleType(")
    assert set(re.findall(r"return (HIP_R_\w+);", scale)) == {"HIP_R_16BF", "HIP_R_16F"}
    assert axes.API_COMPUTE_STORAGE == {"f32_fast_xf32": "S", "i32": "I8"}
    # TF32 and int8 requests take one storage type, so they have no converted form.
    for label in ("f32->f32/xf32", "i8->i32/i32", "i8->i8/i32"):
        key = coverage.candidates()[label]["key"]
        assert axes.conversions(label) == []
        refused = axes.api_refused(key[0], key[1], key[3], key[4:] == ["X"])
        assert refused and all("validateMatmulArgs" in why for why in refused)
    assert "DataTypeB=i32" in {form.name for form in axes.conversions("f32->f32/f32")}
    # int4 weights only beside a B of fp16 or bf16.
    key = coverage.candidates()[BF16]["key"]
    assert list(axes.api_refused(key[0], key[1], key[3])) == [
        "int4 weights need a group scale of B's type, f16 or bf16 (validateW4A16Args)"
    ]
    assert not any(form.cls == "int4" for form in axes.conversions("f32->f32/f32"))


def test_a_swizzled_operand_has_two_kernel_paths():
    forms = {form.name: form for form in axes.forms(F16, "TN")}
    one, both = forms["SwizzleTensorB"], forms["SwizzleTensorA+SwizzleTensorB"]
    assert one.alternatives == (("HasWMMA_V3", {"TDMInst": 2}),)
    assert both.alternatives == (("HasWMMA_V3", {"TDMInst": 3}),)
    assert axes.pin_sets(both, {}) == [both.pins]
    assert axes.pin_sets(both, {"HasWMMA_V3": True}) == [both.pins, {"TDMInst": 3}]
    assert 'hasWmmaV3     = isaInfoMap[isa].asmCaps["HasWMMA_V3"]' in source("solution")
    assert forms["OutputAmaxD"].alternatives == ()


def test_the_mx_keys_wait_for_their_owner(monkeypatch):
    delegated = {key for key, axis in axes.AXES.items() if axis.kind == "delegated"}
    assert delegated == {
        k for k in problem()._defaultProblemType if "MX" in k and "Mirror" not in k
    }
    # The MX stage report registers when coverage is imported.
    assert axes.summary()["delegated"]["MXBlockA"]["registered"]
    assert axes.providers().startswith("mx=")
    monkeypatch.setattr(axes, "OWNERS", {})
    assert not axes.summary()["delegated"]["MXBlockA"]["registered"]
    with pytest.raises(KeyError):
        axes.register_owner("nobody", lambda label, layout: [])
    mine = axes.Form("MXBlockA=32", "mx", {"MXBlockA": 32})
    axes.register_owner("mx", lambda label, layout: [mine] if layout == "TN" else [])
    assert axes.summary()["delegated"]["MXBlockA"]["registered"]
    assert mine in axes.forms(F8, "TN") and mine not in axes.forms(F8, "NN")
    assert axes.split(f"{F8}+MXBlockA=32") == (F8, {"MXBlockA": 32})
    assert axes.form_of(f"{F8}+MXBlockA=32", "TN") is mine
    with pytest.raises(ValueError, match="not a form of the mx stage report"):
        axes.form_of(f"{F8}+MXBlockA=16", "TN")
    # Rows of forms are cached for the owners they were listed with.
    assert axes.providers().startswith("mx=") and "mx" in axes.classes()
    monkeypatch.setattr(axes, "OWNERS", {})
    assert axes.providers() == "none"


def owned(label, layout):
    """A stand-in for the MX stage report, with one form in TN."""
    pins = dict(coverage.MX_KERNEL)
    return [axes.Form("MXBlockA=32+MXBlockB=32", "mx", dict(coverage.MX_FORM), pins)] * (
        layout in (None, "TN")
    )


def few_forms(monkeypatch, names):
    """Narrow the forms the probes list to ``names``."""
    every = coverage._forms_of

    def forms_of(row_):
        return {
            layout: [form for form in listed if form.name in names]
            for layout, listed in every(row_).items()
        }

    monkeypatch.setattr(coverage, "_forms_of", forms_of)


@pytest.mark.parametrize("workers", [1, 2])
def test_an_unowned_mx_row_is_evidence_and_an_owner_s_forms_are_probed(workers, monkeypatch):
    few_forms(monkeypatch, {"OutputAmaxD", "MXBlockA=32+MXBlockB=32"})
    rows = [
        served_row("f8->f8/f32", [16, 16, 128, 1], ("TN",)),
        served_row("b8->b8/f32", [16, 16, 128, 1], ("TN",)),
    ]
    monkeypatch.setattr(axes, "OWNERS", {})
    plain = coverage.variants("gfx950", rows, workers)
    unowned = [entry for entry in plain if entry["class"] == "mx"]
    assert len(unowned) == 2 and not any("label" in entry for entry in unowned)
    assert all("not registered" in entry["reasons"]["TN"] for entry in unowned)
    assert coverage._valid_variants(plain)
    # Registered, the owner's forms are listed here and probed in the workers.
    monkeypatch.setattr(axes, "OWNERS", {"mx": owned})
    mine = [entry for entry in coverage.variants("gfx950", rows, workers) if entry["class"] == "mx"]
    assert [entry["label"] for entry in mine] == [
        f"{row_['type']}+MXBlockA=32+MXBlockB=32" for row_ in rows
    ]
    assert all(set(entry["layouts"]) == {"TN"} for entry in mine)


# --- the header gate -------------------------------------------------------------------------


def _other(value):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return value + 1
    if isinstance(value, str):
        return "Scalar" if value == "" else value + "x"
    return [*value, 1]


@pytest.mark.parametrize("label,layout", [(F16, "NN"), (F32C, "CT"), (f"{F16}+OutputAmaxD", "TN")])
def test_the_gate_reads_every_key_as_tensilelite_does(label, layout):
    request = oracle.problem_type(label, layout, False)
    header = axes.state(request)
    assert axes.header_problem(label, layout, header) is None
    assert (
        axes.header_problem(label, layout, axes.state(oracle.problem_type(label, layout))) is None
    )
    table = axes.classification()
    for key in problem()._defaultProblemType:
        changed = dict(copy.deepcopy(header), **{key: _other(header[key])})
        try:
            same = axes.state(changed, header=True) == header
        except ValueError:
            same = False
        why = axes.header_problem(label, layout, changed)
        if same:  # TensileLite ignores the header's value, and the classification says why
            assert table[key].kind == "fixed" or key in axes.CONDITIONAL, key
            assert why is None, key
        else:
            assert why is not None, key
    # A fixed key holds its one value in every request.
    for key, axis in table.items():
        if axis.kind == "fixed" and axis.value is not None:
            assert header[key] == axis.value, key


def test_the_default_epilogue_never_moves_a_form_to_another_class():
    plain = oracle.problem_type(f"{F16}+Gradient+BiasSrc=A", "NN", False)
    full = oracle.problem_type(f"{F16}+Gradient+BiasSrc=A", "NN", True)
    # An activation would turn the bias gradient into an activation gradient (UseE).
    assert "Activation" not in full and full["UseScaleAlphaVec"] == 1
    assert axes.same_class(axes.state(plain), axes.state(full))
    assert oracle.problem_type(F16, "NN", True) == dict(
        oracle.problem_type(F16, "NN", False), **oracle.EPILOGUE
    )
    aux = oracle.problem_type(f"{F16}+UseE", "NN", True)
    assert aux["UseBias"] == 1 and aux["UseE"] is True
    # The epilogue never replaces a value the form sets itself.
    assert oracle.problem_type(f"{F16}+UseScaleAlphaVec=5", "NN", True)["UseScaleAlphaVec"] == 5


def test_a_library_admits_a_request_as_the_predicates_do():
    def state(label):
        return axes.state(oracle.problem_type(label, "NN", False))

    base, scaled, amax = (
        state(F16),
        state(f"{F16}+UseScaleAB=Scalar+UseScaleCD"),
        state(f"{F16}+OutputAmaxD"),
    )
    assert axes.admits(scaled, base) and axes.admits(scaled, state(f"{F16}+UseScaleCD"))
    assert not axes.admits(base, scaled) and not axes.admits(
        scaled, state(f"{F16}+UseScaleAB=Vector")
    )
    assert not axes.admits(base, amax) and not axes.admits(amax, base)
    epilogue = axes.state(oracle.problem_type(F16, "NN", True))
    assert axes.admits(epilogue, base) and axes.admits(epilogue, state(f"{F16}+UseBias=1"))
    assert axes.admits(epilogue, state(f"{F16}+Activation")) and not axes.admits(base, epilogue)
    assert not axes.admits(epilogue, state(f"{F16}+UseScaleAlphaVec=5"))
    assert axes.admits(state(f"{F16}+UseScaleAlphaVec=5"), state(f"{F16}+UseScaleAlphaVec=1"))
    assert not axes.admits(state(F16), state(BF16))
    # An int4 library with every group size admits a request of one, not the reverse.
    every = state(f"{F16}+DataTypeA=i4+ScaleBlockSizesA=32.64.128")
    one = state(f"{F16}+DataTypeA=i4+ScaleBlockSizesA=64")
    assert axes.admits(every, one) and not axes.admits(one, every)
    assert not axes.admits(one, state(f"{F16}+DataTypeA=i4+ScaleBlockSizesA=32"))


# --- the report and the job plan -------------------------------------------------------------


def form_row(label, name, cls, **layouts):
    return {
        "type": label,
        "variant": name,
        "class": cls,
        "label": f"{label}+{name}",
        "status": next(s for s in coverage.VARIANT_STATUSES if s in layouts.values()),
        "layouts": layouts,
        "reasons": {layout: f"{status} because" for layout, status in layouts.items()},
    }


def every_form(label, layouts, **verdicts):
    """A row for every expected form of ``label``. ``verdicts`` are given by form name (``/``
    for ``=``, as a keyword) and the other forms are refused."""
    named = {name.replace("/", "="): value for name, value in verdicts.items()}
    return [
        form_row(
            label, form.name, form.cls, **named.get(form.name, dict.fromkeys(layouts, "refused"))
        )
        for form in axes.forms(label, layouts[0])
    ]


def test_the_report_counts_the_classes_and_completeness_needs_them(tmp_path):
    rows = [row(F16, "served", layouts=("NN", "TN"))]
    verdicts = {
        "UseBias/1": {"NN": "scoped", "TN": "scoped"},
        "OutputAmaxD": {"NN": "scoped", "TN": "unresolved"},
        "SwizzleTensorA": {"NN": "unreachable", "TN": "refused"},
    }
    forms = every_form(F16, ("NN", "TN"), **verdicts)
    others = 2 * (len(forms) - 3)
    probe = coverage.report("gfxX", rows)
    assert probe["passes"] and not probe["architecture_complete"]
    assert probe["incomplete"] == ["forms not probed: ask for the variants"]
    assert probe["axes"]["counts"]["excluded"] == len(probe["axes"]["excluded"]) >= 1
    assert "Sparse" in probe["axes"]["excluded"] and "MXBlockA" in probe["axes"]["delegated"]
    assert all(e["evidence"] and e["reason"] for e in probe["axes"]["excluded"].values())
    probe = coverage.report("gfxX", rows, variant_list=forms)
    found = probe["variants"]
    assert found["counts"] == {
        "scoped": 3,
        "unresolved": 1,
        "refused": 1 + others,
        "unreachable": 1,
    }
    assert found["classes"]["amax"] == {"scoped": 1, "unresolved": 1}
    assert found["unserved"]["count"] == 3 and not probe["architecture_complete"]
    assert found["missing"]["count"] == found["unreasoned"]["count"] == 0
    assert found["unresolved"]["examples"] == [
        {"type": F16, "variant": "OutputAmaxD", "layout": "TN"}
    ]
    assert probe["passes"]  # the probe's own scope has no failing verdict
    # A job with the default epilogue serves the bias form; AmaxD still has no library.
    libs = [
        library(
            F16,
            layout,
            write_logic(
                tmp_path,
                "gfxX",
                F16,
                layout,
                **{k: v for k, v in axes.state(oracle.problem_type(F16, layout)).items()},
            ),
        )
        for layout in ("NN", "TN")
    ]
    gate = coverage.report("gfxX", rows, libs, out_dir=tmp_path, variant_list=forms)
    assert gate["passes"] and gate["counts"]["covered"] == 2
    assert gate["variants"]["unserved"]["count"] == 1 and not gate["architecture_complete"]
    assert gate["variants"]["unserved"]["examples"] == [
        {"type": F16, "variant": "OutputAmaxD", "layout": "NN"}
    ]
    assert gate["incomplete"] == [
        "1 supported forms without a library",
        "1 forms unresolved: no kernel assembled in the probe's search and nothing refused them",
    ]
    # Complete, since every expected form has a verdict with a reason, none unknown or unserved.
    settled = dict(verdicts, OutputAmaxD={"NN": "refused", "TN": "refused"})
    known = every_form(F16, ("NN", "TN"), **settled)
    done = coverage.report("gfxX", rows, libs, out_dir=tmp_path, variant_list=known)
    assert done["architecture_complete"] and done["incomplete"] == []
    # Rows that leave an expected form out, or give no reason, are not evidence of it.
    fewer = [entry for entry in known if entry["variant"] != "OutputAmaxD"]
    lacking = coverage.report("gfxX", rows, libs, out_dir=tmp_path, variant_list=fewer)
    assert lacking["incomplete"] == ["2 expected forms without a probe verdict"]
    assert lacking["variants"]["missing"]["examples"][0] == {
        "type": F16,
        "variant": "OutputAmaxD",
        "layout": "NN",
    }
    nothing = coverage.report("gfxX", rows, libs, out_dir=tmp_path, variant_list=[])
    assert not nothing["architecture_complete"]
    assert nothing["variants"]["missing"]["count"] == 2 * len(forms)
    silent = copy.deepcopy(known)
    next(e for e in silent if e["variant"] == "OutputAmaxD")["reasons"]["TN"] = ""
    unreasoned = coverage.report("gfxX", rows, libs, out_dir=tmp_path, variant_list=silent)
    assert unreasoned["incomplete"] == ["1 form verdicts without a reason"]
    # A subset scope lists its own types' forms and still judges the whole architecture.
    other = [*rows, row(BF16, "served", layouts=("NN",))]
    more = [*forms, form_row(BF16, "GroupedGemm", "grouped", NN="scoped")]
    scoped = coverage.report("gfxX", other, types={BF16}, variant_list=more)
    assert [v["type"] for v in scoped["variants"]["rows"]] == [BF16]
    assert scoped["variants"]["unserved"]["count"] == 4


def test_an_attachment_cannot_stand_in_for_the_request(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import always_on

    def gate(label, header, attached, requested=()):
        fields = axes.state(dict(oracle.problem_type(label, "TN", False), **header))
        logic = write_logic(tmp_path, "gfxX", label, "TN", **fields)
        return coverage.artifact_problem("gfxX", label, "TN", logic, tmp_path, attached, requested)

    # A field no required epilogue feature sets is never an attachment, requested or not.
    for field_, value in (("GroupedGemm", True), ("OutputAmaxD", True), ("SwizzleTensorA", True)):
        assert field_ in gate(F16, {field_: value}, None)
        why = gate(F16, {field_: value}, {field_: value}, ("UseBias",))
        assert why and "is not a field a required epilogue feature sets" in why
    # A pattern's field needs the job's request and the evidence of the library's own types.
    table = {"origami": {"gfxX": {}}, "arch": {"gfxX": {}}, "any": {}}
    shipped = {"UseBias": 1, "BiasDataTypeList": [0], "UseScaleAB": "Scalar"}
    table["any"]["H,H,H,S"] = {"header": shipped, "files": 1}
    monkeypatch.setattr(always_on, "shipped_table", lambda path=None: table)
    assert "not requested" in gate(F16, {"UseBias": 1}, {"UseBias": 1})
    assert gate(F16, {"UseBias": 1}, {"UseBias": 1}, ("UseBias",)) is None
    assert "against the evidence" in gate(F16, {"UseBias": 2}, {"UseBias": 2}, ("UseBias",))
    assert "against the evidence" in gate(
        F16, {"UseScaleCD": True}, {"UseScaleCD": True}, ("UseScaleCD",)
    )
    # A converted form is looked up under its storage types, as the attachment was made.
    stored = f"{F16}+DataTypeA=f8+DataTypeB=f8"
    assert "no shipped logic carries F8,F8,H,S" in gate(
        stored, {"UseScaleAB": "Scalar"}, {"UseScaleAB": "Scalar"}, ("UseScaleAB",)
    )
    table["any"]["F8,F8,H,S"] = {"header": {"UseScaleAB": "Scalar"}, "files": 1}
    assert gate(stored, {"UseScaleAB": "Scalar"}, {"UseScaleAB": "Scalar"}, ("UseScaleAB",)) is None


def test_a_library_admits_a_biased_request_only_with_its_bias_types():
    request = axes.state(oracle.problem_type(f"{F16}+UseBias=1", "NN", False))
    assert request["UseBias"] == 1 and len(request["BiasDataTypeList"]) > 1
    narrow = dict(request, BiasDataTypeList=request["BiasDataTypeList"][:1])
    assert axes.admits(request, request) and not axes.admits(narrow, request)
    assert axes.admits(request, narrow)
    plain = axes.state(oracle.problem_type(F16, "NN", False))
    assert axes.admits(narrow, plain)  # without a bias the list is not consulted
    assert "if(value[i] == problem.bias().dataType())" in source("predicates")


def test_the_gate_accepts_a_form_library_only_under_its_own_label(tmp_path):
    amax = f"{F16}+OutputAmaxD"
    logic = write_logic(tmp_path, "gfxX", amax, "NN")
    assert coverage.artifact_problem("gfxX", amax, "NN", logic, tmp_path) is None
    assert "OutputAmaxD" in coverage.artifact_problem("gfxX", F16, "NN", logic, tmp_path)
    plain = write_logic(tmp_path, "gfxX", F16, "NN")
    assert "OutputAmaxD" in coverage.artifact_problem("gfxX", amax, "NN", plain, tmp_path)
    for field in ("GroupedGemm", "SwizzleTensorA", "SwizzleTensorB", "OutputAmaxD"):
        wrong = write_logic(tmp_path / field, "gfxX", F16, "NN", **{field: True})
        assert field in coverage.artifact_problem("gfxX", F16, "NN", wrong, tmp_path), field
    assert "unknown problem type" in coverage.artifact_problem(
        "gfxX", f"{F16}+UseBeta", "NN", plain, tmp_path
    )


def test_each_library_of_a_job_needs_a_readable_logic_file_of_its_own(tmp_path):
    biased, rows = f"{F16}+UseBias=1", [row(F16, "served", layouts=("NN",))]
    logic = write_logic(tmp_path, "gfxX", F16, "NN", **axes.state(oracle.problem_type(F16, "NN")))
    # With the default epilogue the header of the type's library is also its bias form's.
    for label in (F16, biased):
        assert coverage.artifact_problem("gfxX", label, "NN", logic, tmp_path) is None

    def gate(*libraries):
        found = coverage.report("gfxX", rows, list(libraries), out_dir=tmp_path)
        return found["passes"], found["uncovered"], found["reasons"]

    assert gate(library(F16, "NN", logic)) == (True, [], [])
    # A file counts for the first library that names it, here the form's, so the type has none.
    why = f"logic file shared with another library: {logic}"
    assert gate(library(biased, "NN", logic), library(F16, "NN", logic)) == (
        False,
        [{"type": F16, "layout": "NN", "outcome": "built", "problem": why}],
        [f"uncovered: {F16} NN: {why}"],
    )
    # An accepted row that names no file, or one that does not read as a logic file.
    assert gate(library(F16, "NN"))[1][0]["problem"] == "no logic file"
    torn = tmp_path / "torn.yaml"
    torn.write_text("ArchitectureName: gfxX\nProblemType: [\n")
    passes, uncovered, reasons = gate(library(F16, "NN", str(torn)))
    assert not passes and uncovered[0]["problem"].startswith(f"unreadable logic file {torn}: ")
    assert reasons == [f"uncovered: {F16} NN: {uncovered[0]['problem']}"]


def test_a_full_architecture_job_plans_complex_types_in_conjugate_layouts(tmp_path, monkeypatch):
    assert coverage.layouts(F32C) == coverage.LAYOUTS + coverage.CONJUGATE_LAYOUTS
    complex_labels = [
        label
        for label, item in coverage.candidates().items()
        if any(t in ("C", "Z") for t in item["key"][:2])
    ]
    assert complex_labels and all(len(coverage.layouts(label)) == 9 for label in complex_labels)
    fakes.install(monkeypatch, labels=())
    rows = [
        row(label, "served", layouts=coverage.layouts(label)) for label in (F16, *complex_labels)
    ]
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx1201": rows})
    result = driver.build_all("gfx1201", tmp_path / "job", progress=lambda _m: None)
    planned = {(lib["type"], lib["layout"]) for lib in result["libraries"]}
    for label in complex_labels:
        assert {(label, layout) for layout in coverage.CONJUGATE_LAYOUTS} <= planned
    assert len(planned) == 4 + 9 * len(complex_labels)
    assert result["scope"] == {"all_types": True, "types": sorted([F16, *complex_labels])}
    # A target that computes none of its candidates has nothing to plan, so no scope is written.
    excluded = [row(F16, "excluded")]
    monkeypatch.setattr(coverage, "matrix", lambda arch, progress=None, workers=1: excluded)
    with pytest.raises(ValueError, match="nothing to build on gfx1201: no served type in scope"):
        driver.build_all("gfx1201", tmp_path / "none", progress=lambda _m: None)
    assert not list((tmp_path / "none").glob("*"))


def test_the_freeze_seals_the_form_rows_of_the_gate(tmp_path, monkeypatch):
    from kintsugi.advisor.zeroshot import freeze

    fakes.install(monkeypatch, labels=())
    monkeypatch.setattr(coverage, "report", REPORT)
    monkeypatch.setattr(coverage, "_MATRIX", {"gfx1201": [row(F16, "served", layouts=("TN",))]})
    monkeypatch.setattr(coverage, "_VARIANTS", {"gfx1201": every_form(F16, ("TN",))})
    job = tmp_path / "job"
    result = driver.build_all("gfx1201", job, progress=lambda _m: None)
    rows = job / freeze.FORMS
    assert result["coverage"]["variants"]["rows_file"] == freeze.FORMS
    assert result["freeze"]["status"] == "frozen" and freeze.verify(job)["status"] == "verified"
    assert freeze.FORMS in json.loads((job / freeze.RECORD).read_text())["records"]
    text = rows.read_text()
    rows.chmod(0o644)
    rows.write_text(text.replace("refused", "scoped", 1))
    assert freeze.verify(job)["detail"] == f"{freeze.FORMS}: content changed"
    rows.unlink()
    assert freeze.verify(job)["detail"] == f"{freeze.FORMS}: missing"
    # A gate that names rows the job directory does not hold is not frozen.
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / freeze.JOB).write_text("{}")
    claimed = {"coverage": {"variants": {"rows_file": freeze.FORMS, "rows_sha256": "0"}}}
    with pytest.raises(freeze.FreezeError, match="not the form rows the gate recorded"):
        freeze.freeze(bare, claimed)


# --- probes (generator and assembler) --------------------------------------------------------


def served_row(label, instruction, layouts):
    return {
        "type": label,
        "key": coverage.candidates()[label]["key"],
        "ranked_by_origami": bool(instruction),
        "kernel_family": {"matrix_instruction": instruction},
        "layouts": {layout: {"status": "served"} for layout in layouts},
    }


def probed(arch, label, instruction, layouts, names=None):
    """The form rows of one served type, probed on ``arch``. Without ``names`` every form is
    probed in a probe process, as a job probes them (one form may end the generator). With
    ``names`` only those forms are probed."""
    served = served_row(label, instruction, layouts)
    forms = coverage._forms_of(served)
    if names is None:
        rows = coverage._isolated(arch, served, forms, True)
        # The rows themselves, before they are keyed by name, are well formed, of this type
        # only, none twice, and hold a verdict for every form in every layout.
        assert coverage._valid_variants(rows)
        assert {entry["type"] for entry in rows} == {label}
        assert whole(rows, label, layouts)
    else:
        forms = {
            layout: [form for form in listed if form.name in names]
            for layout, listed in forms.items()
        }
        rows = coverage._variants_of(arch, served, forms, True)
    return {entry["variant"]: entry for entry in rows}


def whole(rows, label, layouts):
    """Whether ``rows`` hold a verdict for every form of ``label`` in each of ``layouts``, for
    nothing else, and the one row of the storage pairs the API refuses in all of them."""
    refused = "DataTypeA=*+DataTypeB=*"
    have = sorted(
        (entry["variant"], layout)
        for entry in rows
        if entry["type"] == label and entry["variant"] != refused
        for layout in entry["layouts"]
    )
    catalog = sorted((f.name, layout) for layout in layouts for f in axes.forms(label, layout))
    evidence = [e for e in rows if e["type"] == label and e["variant"] == refused]
    return (
        len(catalog) > 2 * len(layouts)
        and have == catalog
        and [sorted(e["layouts"]) for e in evidence] == [sorted(layouts)]
    )


@pytest.mark.slow
def test_forms_are_probed_in_every_served_layout_with_their_pins():
    found = probed("gfx942", BF16, [16, 16, 16, 1], ("NN", "TN"))  # every form of the type
    assert found["OutputAmaxD"]["layouts"] == {"NN": "scoped", "TN": "scoped"}
    assert found["GroupedGemm"]["layouts"] == {"NN": "scoped", "TN": "scoped"}
    assert found["UseE"]["status"] == found["Gradient+BiasSrc=A"]["status"] == "scoped"
    assert found["UseScaleAB=Vector+UseScaleCD"]["class"] == "scale"
    swizzle = found["SwizzleTensorA"]
    assert swizzle["layouts"] == {"NN": "unreachable", "TN": "scoped"}
    assert "validateMatmulSwizzleArgs" in swizzle["reasons"]["NN"]  # each layout's own reason
    assert "assembles" in swizzle["reasons"]["TN"] and "pins" not in swizzle
    assert found["SwizzleTensorA"]["label"] == f"{BF16}+SwizzleTensorA"
    # With both operands converted, every storage pair has its own row, which says how the API
    # reaches it. The pairs the API refuses are the one row of evidence.
    pair = [e for name, e in found.items() if "DataTypeA" in name and "DataTypeB=" in name]
    assert pair and all("via" in entry or entry["class"] == "conversion" for entry in pair)
    concrete = [entry for entry in pair if "label" in entry]
    assert len(concrete) == len(pair) - 1 > 1 and all(entry["via"] for entry in concrete)
    assert found["DataTypeA=f32+DataTypeB=f32"]["via"] == "compute mode f32_fast_bf16"
    forms = [entry for entry in found.values() if "label" in entry]
    assert coverage._variant_counts(forms)["classes"]["scale"] == {"scoped": 10}
    assert coverage._valid_variants(list(found.values()))


def test_a_form_that_needs_a_larger_tile_is_found_in_the_grid():
    found = probed("gfx942", BF16, [16, 16, 16, 1], ("TN",), {"FusedA2A=GemmA2A"})
    assert found["FusedA2A=GemmA2A"]["layouts"] == {"TN": "scoped"}

    # An assembler that cannot be run while the form is probed leaves it unresolved. The tool
    # said nothing about the form, so it is not refused.
    def launcher_died(self, certificate):
        raise oracle.ToolError("the assembler could not run: launcher died")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(oracle.Oracle, "assembles", launcher_died)
        found = probed("gfx942", BF16, [16, 16, 16, 1], ("TN",), {"FusedA2A=GemmA2A"})
    assert found["FusedA2A=GemmA2A"]["layouts"] == {"TN": "unresolved"}
    assert found["FusedA2A=GemmA2A"]["reasons"] == {
        "TN": "toolchain: the assembler could not run: launcher died"
    }


@pytest.mark.slow
def test_worker_processes_probe_the_same_rows_under_a_guard():
    rows = [served_row(F16, [16, 16, 16, 1], ("NN",)), served_row(BF16, [16, 16, 16, 1], ("NN",))]
    alone = coverage.variants("gfx1201", rows)
    assert coverage.variants("gfx1201", rows, workers=2) == alone
    assert {entry["type"] for entry in alone} == {F16, BF16}
    # every form of both types, not a sample of them
    assert coverage._valid_variants(alone)
    assert whole(alone, F16, ("NN",)) and whole(alone, BF16, ("NN",))
    # Under a session's guard (two forms of each type are enough to see it) the forms get
    # the verdicts they got above, and the session's audit counts the probe processes, none
    # of them this one. Each type had one of its own, whose guard checked what it opened.
    names = {"OutputAmaxD", "GroupedGemm"}
    with pytest.MonkeyPatch.context() as patch, guard.LibraryFree() as session:
        few_forms(patch, names)
        guarded = coverage.variants("gfx1201", rows, workers=2)
    again = [entry for entry in guarded if entry["variant"] in names]
    assert len(again) == 4 and again == [entry for entry in alone if entry["variant"] in names]
    audit = session.report()
    children = audit["child_processes"]
    finished = [child for child in children if child["complete"]]
    assert len(finished) >= 2 and os.getpid() not in {child["pid"] for child in children}
    assert all(child["events_checked"] > 0 and child["distinct_paths"] > 0 for child in finished)
    assert audit["clean"] is True and audit["violations"] == []
    assert audit["events_checked"] >= sum(child["events_checked"] for child in children)


def test_a_form_whose_probe_kills_the_generator_is_unresolved_alone(monkeypatch):
    import concurrent.futures
    from concurrent.futures.process import BrokenProcessPool

    class Pool:
        """The executor of ``discovery.Probes``, with its process run here. The pool breaks, as
        when TensileLite ends the process, on a probe that holds the form."""

        def __init__(self, **_):
            pass

        def submit(self, run, function, args):
            assert run is discovery._probe and function is coverage._variants_of
            forms = args[2]
            if any(form.name == "OutputAmaxD" for found in forms.values() for form in found):
                raise BrokenProcessPool("died")
            audit = {"pid": os.getpid(), "events": 0, "paths": [], "violations": []}
            future = concurrent.futures.Future()
            future.set_result((function(*args), None, audit))
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            pass

    # The real ``discovery.each`` is what turns the broken pool into ProbeDied.
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(coverage, "_variant", lambda *args, **kw: ("scoped", "legal", None))
    few_forms(monkeypatch, {"OutputAmaxD", "GroupedGemm", "UseScaleCD"})
    served = served_row(F16, None, ("NN", "TN"))
    with pytest.raises(coverage.ProbeDied, match="probe process died before answering: died"):
        discovery.each(1, coverage._variants_of, [("gfxX", served, coverage._forms_of(served))])
    rows = coverage.variants("gfxX", [served])
    found = {entry["variant"]: entry for entry in rows}
    assert found["OutputAmaxD"]["layouts"] == {"NN": "unresolved", "TN": "unresolved"}
    assert "process died" in found["OutputAmaxD"]["reasons"]["NN"]
    assert found["GroupedGemm"]["layouts"] == found["UseScaleCD"]["layouts"]
    assert found["GroupedGemm"]["layouts"] == {"NN": "scoped", "TN": "scoped"}
    assert len(rows) == 4 and "label" not in found["DataTypeA=*+DataTypeB=*"]
    assert coverage._valid_variants(rows)
    # A type served in no layout has no form to probe, so no probe process is asked for.
    nowhere = dict(served, layouts={"NN": {"status": "excluded"}})
    monkeypatch.setattr(discovery, "ProcessPoolExecutor", lambda **_: pytest.fail("a probe"))
    assert coverage.variants("gfxX", [nowhere]) == []


def test_every_storage_pair_is_probed_on_its_own():
    found = probed("gfx942", "f8n->f16/f32", [32, 32, 16, 1], ("TN",))  # every form
    assert found["DataTypeA=f16+DataTypeB=f16"]["layouts"] == {"TN": "scoped"}
    assert found["DataTypeA=f16+DataTypeB=f16"]["via"] == "compute mode f32_fast_f8_fnuz"
    # The target does not compute the other 8-bit encoding, which is refused with that reason.
    assert found["DataTypeA=f8"]["layouts"] == {"TN": "refused"}
    assert "not OCP" in found["DataTypeA=f8"]["reasons"]["TN"]
    assert found["DataTypeB=b8"]["layouts"] == {"TN": "refused"}
    assert "not OCP" in found["DataTypeB=b8"]["reasons"]["TN"]
    # What the API's argument checks refuse is one row of evidence, not a form to build.
    refused = found["DataTypeA=*+DataTypeB=*"]
    assert refused["status"] == "unreachable" and refused["count"] > 0 and "label" not in refused
    assert "validateW4A16Args" in refused["reasons"]["TN"]
    # A pair has its own verdict whatever its halves get.
    names = {"DataTypeA=f32", "DataTypeB=f32", "DataTypeA=f32+DataTypeB=f32"}
    pair = probed("gfx942", F16, [16, 16, 16, 1], ("TN",), names)
    assert set(pair) >= names
    assert all(entry["reasons"]["TN"] for entry in pair.values())


def test_a_generator_exit_refuses_a_form_and_a_crash_leaves_it_unresolved():
    found = probed("gfx1201", F16, [16, 16, 16, 1], ("TN",))  # every form of the type
    wide = found["DataTypeA=f64"]
    assert wide["status"] == "refused" and "Unsupported combination" in wide["reasons"]["TN"]
    assert found["SwizzleTensorA"]["status"] == "unresolved"
    assert found["OutputPeerD"]["status"] == "unresolved"
    assert "OutputPeerD needs" in found["OutputPeerD"]["reasons"]["TN"]


def test_a_swizzled_pair_is_loaded_by_tdm_where_the_target_has_it():
    names = {"SwizzleTensorA+SwizzleTensorB", "OutputPeerD"}
    found = probed("gfx1250", "f8->f8/f32", [16, 16, 128, 1], ("TN",), names)
    both = found["SwizzleTensorA+SwizzleTensorB"]
    assert both["layouts"] == {"TN": "scoped"} and both["pins"] == {"TN": {"TDMInst": 3}}
    assert found["OutputPeerD"]["layouts"] == {"TN": "scoped"}
