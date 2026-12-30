# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import subprocess
import sys
from types import SimpleNamespace

import pytest

from ..schema import SchemaError, encode
from ..scoring import ORIGAMI_INPUT, ORIGAMI_OUTPUT, OrigamiScorer, scorer, validate_predictions
from .cases import candidates, edit, predictions


def response_bytes(result):
    return encode(
        dict(
            schema=ORIGAMI_OUTPUT,
            scores=result["predictions"],
            backends=result["backends"],
            provenance=result["provenance"],
        )
    )


def test_scorer_translates_only_the_wire_documents(monkeypatch, tmp_path):
    plan = candidates(edit())
    original = encode(plan)
    expected = predictions(plan)

    def score(command, *, input, capture_output):
        assert command == ["test-scorer", "--backend", "all", "--repo-root", str(tmp_path)]
        assert capture_output and input == encode(dict(plan, schema=ORIGAMI_INPUT))
        raw = {"origami-analytical": dict(kind="analytical", accuracy_ref="unused")}
        return subprocess.CompletedProcess(
            command, 0, stdout=response_bytes(dict(expected, backends=raw))
        )

    monkeypatch.setattr(subprocess, "run", score)
    assert OrigamiScorer("test-scorer", repo_root=tmp_path).predict(plan) == expected
    assert encode(plan) == original
    assert expected["plan_sha256"] != expected["provenance"]["input_sha256"]


def test_resolve_logic_from_the_checkout_not_the_install_directory(tmp_path, monkeypatch):
    checkout = tmp_path / "checkout"
    logic = checkout / "logic" / "problem.yaml"
    logic.parent.mkdir(parents=True)
    (checkout / ".git").touch()
    args = SimpleNamespace(scorer="origami-score", backend="all")
    monkeypatch.chdir(logic.parent)
    assert scorer(args).repo_root == checkout
    monkeypatch.chdir(tmp_path)
    args.logic = logic
    assert scorer(args).repo_root == checkout


@pytest.mark.parametrize("modeled", [None, 0, -1, 38.0, True, "38", 304, 38])
def test_only_predict_for_the_planned_cu_count(monkeypatch, modeled):
    plan = dict(candidates(edit()), compute_units=38)
    result = predictions(plan)
    if modeled is not None:
        result["provenance"]["hardware"]["N_CU"] = modeled

    def score(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, stdout=response_bytes(result))

    monkeypatch.setattr(subprocess, "run", score)
    fresh = OrigamiScorer().predict(plan)
    validate_predictions(fresh, plan)
    if type(modeled) is int and modeled == 38:
        assert fresh == result
    else:
        row = fresh["predictions"][0]
        assert row["status"] == "unsupported" and "CU count" in row["detail"]
        assert row["base_us"] is row["edit_us"] is row["predicted_delta_pct"] is None
        with pytest.raises(SchemaError, match="CU count"):
            validate_predictions(result, plan)


def modeled_device(arch, modeled, **record):
    """A hardware profile as origami-score reports one, with Origami's CU count and its record."""
    return {"arch": arch, "N_CU": modeled, "device": dict(record, arch=arch)}


# A profile, the count HIP reports for its device, and Origami's CUs in one unit HIP reports
# there (OCCUPANCY_SIMDS over get_simds_per_cu of Origami's hardware_t).
UNIT_CASES = [
    (modeled_device("gfx1201", 64, kind="properties", multiProcessorCount=32), 32, 2),
    (modeled_device("gfx1201", 64, kind="nominal", compute_units=64), 32, 2),
    (modeled_device("gfx942", 304, kind="properties", multiProcessorCount=304), 304, 1),
    (modeled_device("gfx942", 304, kind="nominal", compute_units=304), 304, 1),
]


def forecast(hardware, planned):
    """A scorer answer of ``hardware`` for a plan of a device that reports ``planned`` CUs."""
    plan = dict(candidates(edit()), arch=hardware["arch"], compute_units=planned)
    result = predictions(plan)
    result["provenance"]["hardware"] = dict(hardware)
    return result, plan


def other_counts(hardware, units):
    """Counts of other devices, among them the one that reports Origami's own number."""
    return sorted({hardware["N_CU"], 2 * units, units // 2, units + 1} - {units})


@pytest.mark.parametrize("hardware, units, held", UNIT_CASES)
def test_the_planned_cu_count_is_compared_in_the_unit_hip_reports(
    monkeypatch, hardware, units, held
):
    """The scorer's count is Origami's and the plan's is the one HIP reports. A forecast is of
    the plan's device when the scorer's device reports the plan's count."""
    from tensilelite.Kintsugi import automatic

    def convert(arch, modeled):
        assert arch == hardware["arch"] and hardware["device"]["kind"] != "properties"
        return None if modeled % held else modeled // held

    monkeypatch.setattr(automatic, "reported_units", convert)

    def answer(result):
        response = subprocess.CompletedProcess([], 0, stdout=response_bytes(result))
        monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: response)

    result, plan = forecast(hardware, units)
    validate_predictions(result, plan)
    answer(result)
    assert OrigamiScorer().predict(plan) == result
    for other in other_counts(hardware, units):
        result, plan = forecast(hardware, other)
        with pytest.raises(SchemaError, match="CU count"):
            validate_predictions(result, plan)
        answer(result)
        row = OrigamiScorer().predict(plan)["predictions"][0]
        assert row["status"] == "unsupported" and "CU count" in row["detail"]
        assert row["base_us"] is row["edit_us"] is row["predicted_delta_pct"] is None


@pytest.mark.parametrize("hardware, units, held", UNIT_CASES)
def test_a_count_that_cannot_be_converted_matches_no_plan(monkeypatch, hardware, units, held):
    """Without Origami's ratio the count of a nominal record matches no planned count, not the
    one its device reports and not Origami's own number. A record of device properties states
    the reported count and needs no conversion."""
    from tensilelite.Kintsugi import automatic

    stated = hardware["device"]["kind"] == "properties"
    for absent in (
        lambda patch: patch.setattr(automatic, "reported_units", lambda arch, modeled: None),
        lambda patch: patch.setitem(sys.modules, "tensilelite.Kintsugi.automatic", None),
    ):
        with monkeypatch.context() as patch:
            absent(patch)
            for planned in [units, *other_counts(hardware, units)]:
                result, plan = forecast(hardware, planned)
                if stated and planned == units:
                    validate_predictions(result, plan)
                    continue
                reason = "does not match" if stated else "cannot be converted"
                with pytest.raises(SchemaError, match=f"CU count .* {reason}"):
                    validate_predictions(result, plan)


def test_origamis_own_ratio_converts_the_scorers_count():
    """Origami's own table gives the ratio and the reported count of every case."""
    from tensilelite.Kintsugi import automatic

    from ..scoring import reported_units

    package = automatic._origami()
    if package is None:
        pytest.skip("requires the origami Python package (rocm-origami)")
    # What the conversion reads.
    if not all(
        hasattr(package.hardware_t, name) for name in ("get_simds_per_cu", "OCCUPANCY_SIMDS")
    ):
        pytest.skip("requires the origami Python package (rocm-origami) with simds_per_cu")
    for hardware, units, held in UNIT_CASES:
        architecture = getattr(package.architecture_t, hardware["arch"])
        simds = package.hardware_t.get_simds_per_cu(architecture)
        assert package.hardware_t.OCCUPANCY_SIMDS // simds == held
        assert reported_units(hardware["arch"], hardware) == units
        validate_predictions(*forecast(hardware, units))
        for other in other_counts(hardware, units):
            with pytest.raises(SchemaError, match="CU count"):
                validate_predictions(*forecast(hardware, other))


def test_preserve_scorer_explanation_for_unknown_device(monkeypatch):
    plan = dict(candidates(edit()), compute_units=38)
    result = predictions(plan)
    result["provenance"]["hardware"]["supported"] = False
    result["predictions"][0].update(
        status="unsupported",
        detail="no device model",
        base_us=None,
        edit_us=None,
        predicted_delta_pct=None,
    )
    response = subprocess.CompletedProcess([], 0, stdout=response_bytes(result))
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: response)
    assert OrigamiScorer().predict(plan) == result
    validate_predictions(result, plan)


def test_scorer_preserves_stderr(monkeypatch):
    def fail(command, **kwargs):
        return subprocess.CompletedProcess(command, 2, stderr=b"invalid logic source\n")

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(ValueError, match="status 2: invalid logic source"):
        OrigamiScorer().predict(candidates())


def test_the_backends_that_answer_are_the_ones_asked_for(monkeypatch, tmp_path):
    plan = candidates(edit())
    answer = predictions(plan)  # from origami-analytical alone
    asked = []

    def score(command, **kwargs):
        asked.append(command[1:3])
        return subprocess.CompletedProcess(command, 0, stdout=response_bytes(answer))

    monkeypatch.setattr(subprocess, "run", score)
    assert OrigamiScorer("test-scorer", "origami-analytical", tmp_path).predict(plan) == answer
    with pytest.raises(SchemaError, match="different scorer backend"):
        OrigamiScorer("test-scorer", "formocast", tmp_path).predict(plan)
    assert asked == [["--backend", "origami-analytical"], ["--backend", "formocast"]]
    # Asked for all of them, an answer that lists a backend it did not run is refused too.
    answer["backends"]["formocast"] = dict(kind="simulation")
    with pytest.raises(SchemaError, match="different scorer backend"):
        OrigamiScorer("test-scorer", repo_root=tmp_path).predict(plan)


@pytest.mark.parametrize(
    "where, name, value",
    [
        # The scorer answered for other inputs, or does not say for which.
        ("provenance", "input_sha256", "d" * 64),
        ("provenance", "logic_sha256", "f" * 64),
        ("provenance", "tensilelite_git", "c" * 40),
        ("provenance", "hardware", {"arch": "gfx950"}),
        ("provenance", "edit_id_scheme", None),
        ("provenance", "origami_source_hash", "unknown"),
        ("provenance", "scorer_source_hash", "sha256:"),
        ("provenance", "requested_backends", ["formocast"]),
        # One forecast is not a forecast of this plan.
        ("prediction", "edit_id", "a" * 64),
        ("prediction", "backend", "unexpected"),
        ("prediction", "status", "pending"),
        ("prediction", "base_us", 0),
        ("prediction", "edit_us", True),
        ("prediction", "predicted_delta_pct", -10),
    ],
)
def test_mismatched_provenance_or_invalid_prediction(where, name, value):
    plan = candidates(edit())
    result = predictions(plan)
    target = result["provenance"] if where == "provenance" else result["predictions"][0]
    target[name] = value
    with pytest.raises(SchemaError):
        validate_predictions(result, plan)


def test_reused_edit_ids_do_not_bind_different_plans():
    plan = candidates(edit())
    result = predictions(plan)
    plan["edits"][0]["code_object_sha256"] = "e" * 64
    with pytest.raises(SchemaError, match="another plan"):
        validate_predictions(result, plan)


def test_every_requested_backend_must_respond_once_per_edit():
    plan = candidates(edit(1), edit(2))
    result = predictions(plan)
    first, second = result["predictions"]
    for rows in ([], [first], [first, first], [first, second, first]):
        with pytest.raises(SchemaError, match="duplicate|coverage"):
            validate_predictions(dict(result, predictions=rows), plan)
    second.update(status="unsupported", base_us=None, edit_us=None, predicted_delta_pct=None)
    validate_predictions(result, plan)


# A grid kernel of the 16x16x128 matrix instruction, as a logic file stores it.
_WIDE = {
    "GlobalSplitU": 1,
    "WorkGroupMapping": 4,
    "PrefetchGlobalRead": 2,
    "StreamK": 0,
    "MacroTile0": 64,
    "MacroTile1": 64,
    "DepthU": 128,
    "MatrixInstruction": [16, 16, 128, 1],
    "MIWaveGroup": [2, 2],
    "NumThreads": 256,
    "WavefrontSize": 64,
    "CUOccupancy": 2,
    "GlobalReadVectorWidthA": 1,
    "GlobalReadVectorWidthB": 1,
    "StoreVectorWidth": 1,
    "VectorWidthA": 1,
    "VectorWidthB": 1,
    "_GlobalAccumulation": None,
}


def test_the_live_scorer_scores_narrow_and_mx_types():
    """4- and 6-bit operands with MX blocks go through origami-score and back; a scale type
    given as an operand comes back refused by its name."""
    from ..advisor import models
    from ..advisor.zeroshot import scoring as zero_shot

    try:
        native, _ = zero_shot.native_module()
    except (ValueError, ImportError, OSError):
        pytest.skip("requires the current origami-score")
    ids = {row["name"]: row["id"] for row in native.data_types()}
    arch = next(
        (
            name
            for name in models.origami_modeled()
            if [16, 16, 128] in [row[:3] for row in _instructions(native, name, "Float4")]
        ),
        None,
    )
    if arch is None:
        pytest.skip("no modelled architecture has the 16x16x128 4-bit instruction")
    probe = models.OrigamiProbe("origami-analytical")
    kernel = SimpleNamespace(solution=dict(_WIDE), name="wide", key="wide", stream_k=False)
    size = [dict(m=4096, n=4096, k=4096, batch=1)]

    def header(a, b):
        kind = {"DataType": ids[a], "DataTypeA": ids[a], "DataTypeB": ids[b]}
        kind.update(MacDataTypeA=ids[a], MacDataTypeB=ids[b], DestDataType=ids["Float"])
        kind.update(TransposeA=True, TransposeB=False, MXBlockA=32, MXBlockB=32)
        return {"ArchitectureName": arch, "ProblemType": kind}

    scored = {}
    for a, b in (("Float4", "Float8"), ("Float8", "Float4"), ("Float6", "BFloat6")):
        scores = probe.scores([kernel], [(0, 0)], header(a, b), size)
        assert scores.reasons == {} and scores.latency[0, 0] > 0, (a, b, scores.reasons)
        scored[a, b] = scores.latency[0, 0]
    assert scored["Float4", "Float8"] != scored["Float8", "Float4"]  # A's type is the MI's
    refused = probe.scores([kernel], [(0, 0)], header("E8", "Float8"), size)
    assert not refused.latency
    (reason,) = refused.reasons
    assert "unsupported data type" in reason and "TensileLite's E8" in reason


def _instructions(native, arch, name):
    return (native.instructions(arch).get(name) or {}).get("instructions", [])
