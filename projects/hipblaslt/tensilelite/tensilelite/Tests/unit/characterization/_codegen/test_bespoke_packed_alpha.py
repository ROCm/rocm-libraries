# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Serialized VW1 stores must not lose alpha packing when bias is removed.

Feature: align the first data VGPR of each bespoke packed-alpha batch to two.
Restoring first-fit alignment splits one packed multiply into two scalar ones.
Preservation: leave keyless recipes, including their odd starts, unchanged.
Applying the alignment rule without the bespoke gate changes the BASE hashes.

The compact fixture retains an existing f32 Stream-K recipe. Only activation,
SAV and the store-batch budget are reduced for the controlled input; bias removal
is the sole epilogue difference between its stock and bespoke variants.
"""
import hashlib
import json
from pathlib import Path
import re

import pytest

import codegen_harness as H
from bespoke_codegen_common import variant

pytestmark = pytest.mark.unit
DATA = Path(__file__).parent / "data/test_data/_logic/bespoke_packed_alpha"
BETA_PATHS = (0, 1)
ALPHA = re.compile(r"^(v_(?:pk_)?mul_f32)\s+v\[vgprValuC(?:\+(\d+))?[:\]]")


def alpha_batches(source, beta):
    """Read actual alpha instructions and VGPR operands, never comments."""
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    label = f"label_GW_B{beta}_FD0_VW1_GSU1_NonEdge"
    assert code.count(label + ":") == 1, f"missing or ambiguous {label}"
    assert code.count(label + "End:") == 1, f"missing or ambiguous {label}End"
    body = code.split(label + ":", 1)[1].split(label + "End:", 1)[0]
    base, = re.findall(r"^\.set\s+vgprValuC,\s*(\d+)\s*$", code, re.M)
    batches, current = [], []
    for line in body.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.search(r"\bs\[sgprAlpha[:\]]", line):
            match = ALPHA.match(line)
            assert match is not None, f"unrecognized alpha operation: {line}"
            current.append((match[1], int(base) + int(match[2] or 0)))
        elif current:
            batches.append(tuple(current))
            current = []
    if current:
        batches.append(tuple(current))
    assert batches, f"{label} contains no alpha multiplication"
    return tuple(batches)


@pytest.fixture(scope="module")
def emitted(tmp_path_factory):
    out = tmp_path_factory.mktemp("packed_alpha")
    sources = {}
    for arm in ("stock", "keyless_no_bias", "bespoke"):
        path = DATA / "f32_streamk.yaml"
        if arm != "stock":
            path = variant(path, out / (arm + ".yaml"),
                           problem={"UseBias": 0, "BiasDataTypeList": []},
                           solution={"BespokeNarrowing": True} if arm == "bespoke" else {})
        solution, = H.solutions_from_logic(path)
        assert solution["Valid"], f"normal derivation refused {arm}"
        assert solution["ProblemType"]["ComputeDataType"].isSingle()
        assert solution["ProblemType"]["UseBeta"] is True
        assert solution["MIArchVgpr"] is False
        assert solution["StoreVectorWidth"] == 1
        assert (solution["MacroTile0"], solution["MacroTile1"]) == (96, 128)
        (_, source, error), = H.emit_kernels_from_logic(path)
        assert error == 0, f"emission failed for {arm}"
        sources[arm] = source
        (out / (arm + ".s")).write_text(source)
        # Four 12-element batches are the fixed input, not an oracle computed
        # from the generator. Count scalar elements before testing the packing.
        for beta in BETA_PATHS:
            batches = alpha_batches(source, beta)
            elements = tuple(sum(2 if op == "v_pk_mul_f32" else 1 for op, _ in batch)
                             for batch in batches)
            assert elements == (12, 12, 12, 12), f"{arm} beta={beta}: lost or rebatched elements {elements}"
    return sources


@pytest.mark.parametrize("beta", BETA_PATHS, ids=["beta_zero", "beta_nonzero"])
def test_bespoke_alpha_uses_only_packed_multiplies(emitted, beta):
    batches = alpha_batches(emitted["bespoke"], beta)
    split = {index: tuple(op for op, _ in batch) for index, batch in enumerate(batches)
             if any(op != "v_pk_mul_f32" for op, _ in batch)}
    assert not split, f"beta={beta}: bespoke packed-alpha batch contains split scalar multiplies: {split}"


@pytest.mark.parametrize("beta", BETA_PATHS, ids=["beta_zero", "beta_nonzero"])
def test_bespoke_first_store_data_vgpr_is_even(emitted, beta):
    batches = alpha_batches(emitted["bespoke"], beta)
    first = tuple(batch[0][1] for batch in batches)
    assert all(reg % 2 == 0 for reg in first), f"beta={beta}: odd first store-data VGPRs {first}"


@pytest.mark.parametrize("arm", ["stock", "keyless_no_bias"])
def test_stock_packed_alpha_source_matches_develop(emitted, arm):
    pins = json.loads((DATA / "stock_source_digests.json").read_text())
    digest = hashlib.sha256(emitted[arm].encode()).hexdigest()
    assert digest == pins["sources"][arm], f"{arm}: stock emitted source changed from develop"
    # Bias-on is the packed positive control; bias-off is deliberately odd on
    # develop, so an ungated alignment fix cannot hide behind an even fixture.
    expected = (("v_pk_mul_f32",) * 6 if arm == "stock" else
                ("v_mul_f32",) + ("v_pk_mul_f32",) * 5 + ("v_mul_f32",))
    for beta in BETA_PATHS:
        shapes = tuple(tuple(op for op, _ in batch) for batch in alpha_batches(emitted[arm], beta))
        assert shapes == (expected,) * 4, f"{arm} beta={beta}: stock alpha packing changed: {shapes}"


def test_bespoke_bf16_does_not_add_scalar_alpha_multiplies(tmp_path):
    """Disabling packed alpha for bf16 must fail despite its allocation gaps."""
    recipe = DATA.parent / "bespoke_codegen/bf16_streamk.yaml"
    counts = {}
    for arm in ("stock", "bespoke"):
        problem = {"Activation": False, "ActivationType": "none", "UseScaleAlphaVec": 0}
        solution = {"StoreVectorWidth": 1, "NumElementsPerBatchStore": 12}
        if arm == "bespoke":
            problem.update(UseBias=0, BiasDataTypeList=[])
            solution["BespokeNarrowing"] = True
        path = variant(recipe, tmp_path / (arm + ".yaml"), problem=problem, solution=solution)
        derived, = H.solutions_from_logic(path)
        assert derived["Valid"] and derived["ProblemType"]["DataType"].isBFloat16()
        (_, source, error), = H.emit_kernels_from_logic(path)
        assert error == 0
        counts[arm] = []
        for beta in BETA_PATHS:
            batch, = alpha_batches(source, beta)
            assert sum(2 if op == "v_pk_mul_f32" else 1 for op, _ in batch) == 4
            counts[arm].append(sum(op == "v_mul_f32" for op, _ in batch))
    assert counts["stock"] == [2, 2], "bf16 stock positive control changed"
    assert all(got <= stock for got, stock in zip(counts["bespoke"], counts["stock"])), \
        f"bf16 bias removal added scalar alpha multiplies: {counts}"
