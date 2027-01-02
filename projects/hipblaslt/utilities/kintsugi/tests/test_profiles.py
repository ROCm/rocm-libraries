# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Device profiles, launch policy and dispatch replay on every architecture Origami names.

The architectures come from the scorer module, never from a list here, so a test that walks
them fails when Origami names one the Python side cannot profile.
"""

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import coverage, driver, evaluation, launch, scoring

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator

HIPBLASLT = Path(__file__).resolve().parents[3]
ROCBLASLT = HIPBLASLT / "library" / "src" / "amd_detail" / "rocblaslt" / "src"
HOST = HIPBLASLT / "tensilelite"
ORIGAMI = HIPBLASLT.parents[1] / "shared" / "origami"
SHAPES = (
    {"m": 1, "n": 1024, "k": 1024, "batch": 1},
    {"m": 64, "n": 64, "k": 65536, "batch": 1},
    {"m": 2048, "n": 2048, "k": 2048, "batch": 1},
    {"m": 4096, "n": 4096, "k": 4096, "batch": 1},
    {"m": 777, "n": 33, "k": 5000, "batch": 3},
)
STREAM_K = {"tileProcessingStrategy": "StreamK", "globalAccumulation": 4}


def _native():
    try:
        return scoring.native_module()[0]
    except (ValueError, ImportError, OSError):
        return None


NATIVE = _native()
ARCHS = [str(name) for name in NATIVE.architectures()] if NATIVE else []
needs_scorer = pytest.mark.skipif(NATIVE is None, reason="requires the current origami-score")


def source(path):
    if not path.is_file():
        pytest.skip(f"requires {path.name} in the checkout")
    return path.read_text()


def handle_order(arch):
    """What a new hipBLASLt handle reports for uniform summation order on ``arch``, by
    handle.h's default and the constructor's rule of handle.cpp, read from the sources."""
    header = source(ROCBLASLT / "include" / "handle.h")
    default = int(re.search(r"int32_t\s+uniform_summation_order\s*=\s*(\d+)\s*;", header).group(1))
    body = source(ROCBLASLT / "handle.cpp")
    rule = re.search(r"if\(((?:[^;{}])*?)\)\s*uniform_summation_order\s*=\s*(\d+)\s*;", body, re.S)
    patterns = re.findall(r'arch\.find\("([^"]+)"\)\s*!=\s*std::string::npos', rule.group(1))
    # The condition is a disjunction of substring tests on the device's architecture name.
    assert len(patterns) == rule.group(1).count("arch.find") == rule.group(1).count("||") + 1
    return int(rule.group(2)) if any(p in arch for p in patterns) else default


def chip_id(arch):
    """A PCI chip id TensileLite registers for ``arch`` where the runtime reads one, else None."""
    from tensilelite.Common import Architectures

    if not Architectures.supportsChipIdPredicate(arch):
        return None
    return int(Architectures.GFX_CHIP_IDS[arch][0], 16)


def recorded(arch):
    """The scorer's reference record of ``arch``, or None."""
    return next((dict(d) for d in NATIVE.reference_devices() if d["arch"] == arch), None)


def properties(arch, units, **extra):
    """A device record of ``arch`` as HIP and a hipBLASLt handle report one."""
    record = {
        "kind": "properties",
        "arch": arch,
        "multiProcessorCount": units,
        "sharedMemPerBlock": 65536,
        "regsPerBlock": 131072,
        "l2CacheSize": 4194304,
        "clockRate": 2400000,
        "memoryClockRate": 1600000,
        "numXccs": None,
        "pciChipId": chip_id(arch),
        "uniformSummationOrder": handle_order(arch),
    }
    return dict(record, **extra)


def device(arch, units=96):
    """The reference device record of ``arch``, else HIP-style properties."""
    return recorded(arch) or properties(arch, units)


def instruction(profile):
    """The first matrix instruction the profile lists with a TensileLite type, and that type."""
    table = NATIVE.instructions(profile.arch, profile.device)
    name, entry = next((n, e) for n, e in table.items() if e["id"] is not None)
    code = entry["id"]
    kind = {"DataType": code, "DestDataType": code, "ComputeDataType": code}
    return scoring.largest_first(entry)[0][:3], kind


def library(profile, rng, count=24):
    """Loader records of kernels of one instruction. Tiles, occupancy, buffer use and
    non-temporal loads vary, and every fourth kernel copies its neighbour's tile."""
    (m, n, k), kind = instruction(profile)
    out = []
    for index in range(count):
        tiles = [int(v) for v in rng.choice([1, 2, 4, 8], size=2)]
        record = scoring.one_wave((m, n, k), int(profile.hardware["wavefront_size"]))
        record.update(
            macroTile=[m * tiles[0], n * tiles[1], 1],
            depthU=k * int(rng.choice([1, 2, 4])),
            CUOccupancy=int(rng.choice([1, 2, 4])),
            BufferLoad=bool(rng.integers(0, 4)),
            nonTemporalB=int(rng.choice([0, 0, 4])),
            index=index,
        )
        if index % 4 == 3:
            record.update(macroTile=out[-1]["macroTile"], depthU=out[-1]["depthU"])
        out.append(record)
    return kind, out


# --- one source of architectures -------------------------------------------------------------


@needs_scorer
def test_the_architectures_are_origamis_hardware_table():
    text = source(ORIGAMI / "include" / "origami" / "hardware.hpp")
    body = text[text.index("enum class architecture_t") :]
    body = body[body.index("{") + 1 : body.index("}")]
    named = [item.strip() for item in body.split(",") if item.strip() and item.strip() != "Count"]
    assert ARCHS == named and len(set(ARCHS)) == len(ARCHS)


def test_no_architecture_is_listed_in_the_scorer_or_its_python_callers(tmp_path):
    package = Path(scoring.__file__).parent
    paths = [
        ORIGAMI / "edit_delta" / "bindings.cpp",
        ORIGAMI / "edit_delta" / "edit_delta.cpp",
        ORIGAMI / "edit_delta" / "score.py.in",
        package / "scoring.py",
        package.parents[1] / "space" / "origami.py",
        package.parents[1] / "native.py",
    ]
    # edit_delta.cpp names one architecture, in the words of what its stock estimate reads.
    allowed = {"edit_delta.cpp": {"gfx1250"}}
    for path in paths:
        named = set(re.findall(r"gfx\d\w*", source(path)))
        assert named <= allowed.get(path.name, set()), (path.name, named)
    assert not hasattr(models, "ORIGAMI_HARDWARE")
    # Under any name, without a scorer module to ask, the advisor models no architecture.
    absent = str(tmp_path / "no-such-origami-score")
    assert models.origami_hardware(absent) == {} and models.origami_modeled(absent) == []


def staged(directory):
    """Stage the package under ``directory`` as hipBLASLt installs it, by the rule of its
    CMakeLists.txt. Returns the rule's patterns, its excluded names and the package's source."""
    rule = source(HIPBLASLT / "CMakeLists.txt")
    rule = rule[rule.index('DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/utilities/kintsugi"') :]
    rule = rule[: rule.index(")")]
    patterns = re.findall(r'PATTERN "([^"]+)"(?! EXCLUDE)', rule)
    excluded = re.findall(r'PATTERN "([^"]+)" EXCLUDE', rule)
    package = Path(scoring.__file__).resolve().parents[2]
    for path in package.rglob("*"):
        relative = path.relative_to(package)
        if not path.is_file() or set(relative.parts) & set(excluded):
            continue
        if any(fnmatch.fnmatch(path.name, pattern) for pattern in patterns):
            target = directory / "kintsugi" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    return patterns, excluded, package


def test_the_install_rule_takes_every_file_of_the_zero_shot_package(tmp_path):
    """The install half, which needs no scorer. hipBLASLt's install rule takes every file the
    zero-shot package keeps beside its modules. The test below probes the staged package."""
    patterns, excluded, package = staged(tmp_path)
    assert "*.py" in patterns and "tests" in excluded
    left = [
        path.name
        for path in Path(scoring.__file__).parent.iterdir()
        if path.is_file() and not (tmp_path / "kintsugi" / path.relative_to(package)).is_file()
    ]
    assert left == []


def test_the_installed_package_holds_everything_the_scorer_layer_reads(tmp_path):
    """The package as hipBLASLt installs it (the patterns of its CMakeLists.txt) answers the
    scorer probe, so nothing the probe reads is left behind in the source tree. This is the
    half that needs the scorer; what the install rule takes is checked by the test above."""
    if NATIVE is None:
        pytest.skip("requires the current origami-score")
    staged(tmp_path)
    script = (
        "import json; from kintsugi.advisor.zeroshot import scoring; "
        "print(json.dumps({a: p['available'] or p['detail'] "
        "for a, p in scoring.probe_all().items()}))"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(HOST)]))
    env.pop(scoring.DEVICE_ENV, None)
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    answers = json.loads(done.stdout.strip().splitlines()[-1])
    assert sorted(answers) == sorted(ARCHS)
    for arch, answer in answers.items():
        assert answer is True if recorded(arch) else "no device record" in answer, (arch, answer)


@needs_scorer
def test_the_reference_devices_are_the_data_file():
    document = json.loads(source(ORIGAMI / "edit_delta" / "devices.json"))
    assert [dict(d) for d in NATIVE.reference_devices()] == document["devices"]
    for record in document["devices"]:
        assert record["arch"] in ARCHS and record["kind"] in ("properties", "nominal")
        assert record["source"] and record["name"]
        # The handle default a record states is the runtime's for that architecture.
        assert record["uniformSummationOrder"] == handle_order(record["arch"]), record["name"]
        if record["kind"] == "properties":
            assert {"numXccs", "pciChipId"} <= set(record)
        built = scoring.profile(NATIVE, record["arch"], record)
        assert built.policy["uniform_summation_order"] == bool(record["uniformSummationOrder"])


# --- every architecture has a profile, or says why -------------------------------------------


@needs_scorer
@pytest.mark.parametrize("arch", ARCHS)
def test_every_origami_architecture_is_classified(arch, monkeypatch):
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    probe = scoring.probe_native(arch=arch)
    reported = probe["device_profile"]
    if recorded(arch) is None:
        assert not probe["available"]
        assert arch in probe["detail"] and "no device record" in probe["detail"]
        assert reported["status"] == "unknown" and arch in reported["detail"]
    else:
        assert probe["available"] and probe["detail"] == ""
        exact = recorded(arch)["kind"] == "properties"
        assert reported["status"] == ("matches_runtime" if exact else "nominal")
        assert reported["hardware"]["N_CU"] > 0 and reported["device"]["arch"] == arch
        assert reported["policy"] == {
            "uniform_summation_order": bool(handle_order(arch)),
            "num_cus": 0,
            "stream_k_scheduling_mode": 0,
            "contention_unknown": False,
        }
        assert len(reported["device_sha256"]) == 64 and len(reported["profile_sha256"]) == 64


@needs_scorer
@pytest.mark.parametrize("arch", ARCHS)
def test_python_profiles_every_origami_architecture_from_a_device_record(arch):
    record = device(arch)
    profile = scoring.profile(NATIVE, arch, record)
    assert profile.arch == arch and profile.device == record and not profile.reference
    assert profile.exact == (record["kind"] == "properties")
    units = record.get("multiProcessorCount") or record.get("compute_units")
    assert profile.compute_units in (units, 2 * units)  # HIP counts WGPs on RDNA
    assert profile.policy["uniform_summation_order"] == bool(handle_order(arch))
    again = scoring.profile(NATIVE, arch, **profile.snapshot())
    assert again.hardware == profile.hardware and again.digest() == profile.digest()
    # The roofline's limits are Origami's rates on that device.
    table = NATIVE.instructions(arch, profile.device)
    limits = models.hardware_from_origami(arch, profile.hardware, table)
    assert limits.compute_units == profile.compute_units and limits.peak_tflops["f16"] > 0
    assert limits.clock_ghz == profile.hardware["compute_clock_ghz"]
    assert limits.hbm_gbps == pytest.approx(
        profile.hardware["mem3_perf_ratio"] * profile.hardware["compute_clock_ghz"]
    )
    assert limits.lds_bytes == profile.hardware["lds_capacity"]
    # The fp16 peak is the roofline's reference, so a table without one gives no limits.
    other = {n: e for n, e in table.items() if models.origami_class(n, e["bits"]) != "f16"}
    with pytest.raises(ValueError, match=f"Origami lists no fp16 matrix instruction for {arch}"):
        models.hardware_from_origami(arch, profile.hardware, other)
    # One kernel of the profile's own instruction ranks, with a known instruction.
    (m, n, k), kind = instruction(profile)
    kernel = scoring.one_wave((m, n, k), int(profile.hardware["wavefront_size"]))
    ranked = NATIVE.rank_latency(profile.native, kind, kernel, SHAPES[3])
    assert (ranked["status"], ranked["mi_known"]) == ("ok", True), ranked


@needs_scorer
def test_the_probe_says_why_a_profile_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    unnamed = scoring.probe_native(arch="gfxX")
    assert not unnamed["available"] and "names no architecture gfxX" in unnamed["detail"]
    missing = scoring.probe_native(str(tmp_path / "no-such-origami-score"), arch=ARCHS[0])
    assert not missing["available"] and "not installed" in missing["detail"]
    without = next(arch for arch in ARCHS if recorded(arch) is None)
    assert "no device record for " + without in scoring.probe_native(arch=without)["detail"]
    # The caller's device record gives that architecture a profile, and is what is recorded.
    path = tmp_path / "device.json"
    path.write_text(json.dumps({"devices": [properties(without, 48)]}))
    monkeypatch.setenv(scoring.DEVICE_ENV, str(path))
    given = scoring.probe_native(arch=without)
    assert given["available"], given["detail"]
    assert given["device_profile"]["status"] == "matches_runtime"
    assert given["device_profile"]["device"]["multiProcessorCount"] == 48
    assert scoring.DEVICE_ENV in given["device_profile"]["source"]
    # A stated device is never replaced by a reference one.
    other = next(arch for arch in ARCHS if recorded(arch) is not None)
    assert "0 device records of " + other in scoring.probe_native(arch=other)["detail"]


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"arch": "gfxX", "name": "alone"}', {"arch": "gfxX", "name": "alone"}),
        (
            '[{"arch": "gfxY"}, {"arch": "gfxX", "name": "listed"}]',
            {"arch": "gfxX", "name": "listed"},
        ),
        (
            '{"devices": [{"arch": "gfxX", "name": "named"}, "gfxX"]}',
            {"arch": "gfxX", "name": "named"},
        ),
        (None, "cannot read the device records"),
        ('{"arch": "gfxX"', "cannot read the device records"),
        ('[{"arch": "gfxY"}]', "has 0 device records of gfxX; expected exactly one"),
        (
            '[{"arch": "gfxX"}, {"arch": "gfxX"}]',
            "has 2 device records of gfxX; expected exactly one",
        ),
    ],
    ids=["one record", "a list", "devices", "no file", "not JSON", "another device", "two devices"],
)
def test_a_device_file_states_exactly_one_record_of_the_architecture(
    tmp_path, monkeypatch, text, expected
):
    """``scoring.device_record`` reads the file the environment names, which holds one record,
    a list of records or ``{"devices": [...]}``. A file that cannot be read, or that holds no
    record or several of the architecture, is refused. A reference device never stands in for
    it."""
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    assert scoring.device_record("gfxX") is None  # no stated device, so the scorer's reference
    path = tmp_path / "devices.json"
    if text is not None:
        path.write_text(text)
    monkeypatch.setenv(scoring.DEVICE_ENV, str(path))
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            scoring.device_record("gfxX")
    else:
        assert scoring.device_record("gfxX") == expected


@needs_scorer
def test_a_record_that_gives_no_usable_device_is_refused(monkeypatch):
    arch = next(a for a in ARCHS if NATIVE.profile(a, properties(a, 64)).hardware["NUM_XCD"] > 1)
    good = properties(arch, 64)
    scoring.profile(NATIVE, arch, good)
    for change, why in (
        ({"multiProcessorCount": -1}, "multiProcessorCount is -1"),
        ({"multiProcessorCount": 0}, "multiProcessorCount is 0"),
        ({"memoryClockRate": 0}, "memoryClockRate is 0"),
        ({"clockRate": -5}, "clockRate is -5"),
        ({"sharedMemPerBlock": 0}, "sharedMemPerBlock is 0"),
        ({"l2CacheSize": 2**40}, "l2CacheSize is"),
        ({"numXccs": -1}, "numXccs is -1"),
        ({"numXccs": 0}, "numXccs is 0"),
        ({"numXccs": 128}, "no usable compute units"),  # more XCDs than compute units
        ({"uniformSummationOrder": 2}, "uniformSummationOrder is 2"),
        ({"kind": "tuned"}, "unknown device record kind tuned"),
        ({"arch": "other"}, "is of other"),
    ):
        with pytest.raises(ValueError, match=why):
            scoring.profile(NATIVE, arch, dict(good, **change))
    # What the runtime asks HIP for must be stated, as a value or as null; never left out.
    for key, why in (
        ("multiProcessorCount", "has no multiProcessorCount"),
        ("numXccs", "does not state numXccs"),
        ("pciChipId", "does not state pciChipId"),
        ("uniformSummationOrder", "has no uniformSummationOrder"),
        ("kind", "has no kind"),
    ):
        with pytest.raises(ValueError, match=why):
            scoring.profile(NATIVE, arch, {k: v for k, v in good.items() if k != key})
    nominal = recorded(next(a for a in ARCHS if recorded(a) and recorded(a)["kind"] == "nominal"))
    for change, why in (
        ({"compute_units": 0}, "compute_units is 0"),
        ({"compute_clock_khz": -1}, "compute_clock_khz is -1"),
    ):
        with pytest.raises(ValueError, match=why):
            scoring.profile(NATIVE, nominal["arch"], dict(nominal, **change))
    # Where the runtime builds its hardware from the PCI chip id, device properties without
    # it are not the runtime's profile (TensileLite's supportsChipIdPredicate says where).
    chipped = next((a for a in ARCHS if chip_id(a) is not None), None)
    if chipped is not None:
        with pytest.raises(ValueError, match="has no pciChipId"):
            scoring.profile(NATIVE, chipped, properties(chipped, 256, pciChipId=None))
    # The refusal follows TensileLite's predicate, whichever architectures it names.
    from tensilelite.Common import Architectures

    monkeypatch.setattr(Architectures, "supportsChipIdPredicate", lambda name: name == arch)
    with pytest.raises(ValueError, match=f"the device record of {arch} has no pciChipId"):
        scoring.profile(NATIVE, arch, dict(good, pciChipId=None))


@needs_scorer
def test_compute_units_and_the_xcc_count_follow_the_record():
    """The half of the runtime's variant choices that every architecture has. The CU count and
    the XCC count follow the record. The PCI chip id is the test below."""
    many = None
    for arch in ARCHS:
        small = scoring.profile(NATIVE, arch, properties(arch, 40))
        large = scoring.profile(NATIVE, arch, properties(arch, 80))
        assert large.compute_units == 2 * small.compute_units
        if small.hardware["NUM_XCD"] > 1:
            many = arch
    queried = scoring.profile(NATIVE, many, properties(many, 64, numXccs=2))
    assert queried.hardware["NUM_XCD"] == 2 and queried.hardware["CU_per_L2"] == 32


@needs_scorer
def test_device_variants_come_from_the_record():
    """The half of the runtime's variant choices that needs an architecture whose memory row
    a PCI chip id selects. The row follows the record's chip id, and so do the roofline's
    limits, for two devices of one compute-unit count too. The CU and XCC counts are the test
    above."""
    chipped = next((a for a in ARCHS if chip_id(a) is not None), None)
    if chipped is None:
        pytest.skip("requires an architecture whose memory row the PCI chip id selects")
    from tensilelite.Common import Architectures

    limits = {}
    for chip in sorted(int(text, 16) for text in Architectures.GFX_CHIP_IDS[chipped]):
        for clock in (2100000, 2400000):
            record = properties(chipped, 256, pciChipId=chip, clockRate=clock)
            profile = scoring.profile(NATIVE, chipped, record)
            assert profile.hardware["pci_chip_id"] == chip and profile.compute_units == 256
            limits[chip, clock] = models.hardware_from_origami(
                chipped, profile.hardware, NATIVE.instructions(chipped, record)
            )
    # Equal compute units with another memory row or clock give other limits.
    assert len({round(found.hbm_gbps, 3) for found in limits.values()}) > 2
    slow, fast = (limits[min(limits)[0], clock] for clock in (2100000, 2400000))
    assert slow.clock_ghz == 2.1 and fast.clock_ghz == 2.4
    assert slow.peak_tflops["f16"] == pytest.approx(fast.peak_tflops["f16"] * 2.1 / 2.4)


# --- the launch policy is the runtime's ------------------------------------------------------


@needs_scorer
def test_the_policy_is_what_the_runtime_passes_into_ranking():
    arch = next(a for a in ARCHS if recorded(a) is not None)
    default = scoring.profile(NATIVE, arch).policy
    header = source(ROCBLASLT / "include" / "handle.h")
    target = int(re.search(r"int32_t\s+sm_count_target\s*=\s*(\d+)\s*;", header).group(1))
    problem = source(HOST / "include" / "Tensile" / "ContractionProblem.hpp")
    mode = int(re.search(r"m_streamKTileSchedulingMode\s*=\s*(\d+)\s*;", problem).group(1))
    assert (default["num_cus"], default["stream_k_scheduling_mode"]) == (target, mode)
    # cuContentionUnknown, as the binding derives it from the same two values.
    unknown = re.search(
        r"cuContentionUnknown\(\) const\s*\{\s*return m_streamKTileSchedulingMode == (\d+) "
        r"&& m_smCountTarget <= 0;",
        problem,
    )
    auto = int(unknown.group(1))
    for mode, cus in ((0, 0), (1, 0), (2, 0), (2, 16), (0, 16)):
        policy = {"stream_k_scheduling_mode": mode, "num_cus": cus}
        found = scoring.profile(NATIVE, arch, policy=policy).policy
        assert found["contention_unknown"] == (mode == auto and cus <= 0), policy
        assert (found["stream_k_scheduling_mode"], found["num_cus"]) == (mode, cus)
    # What the runtime passes into ranking is what a profile carries.
    library_source = source(HOST / "include" / "Tensile" / "PredictionLibrary.hpp")
    for name, getter in {
        "num_cus": "smCountTarget()",
        "contention_unknown": "cuContentionUnknown()",
        "uniform_summation_order": "uniformSummationOrder()",
    }.items():
        assert re.search(rf"\.{name}\s*=[^,]*{re.escape(getter)}", library_source, re.S), name
        assert name in default
    flipped = scoring.profile(
        NATIVE, arch, policy={"uniform_summation_order": not default["uniform_summation_order"]}
    )
    assert flipped.policy["uniform_summation_order"] != default["uniform_summation_order"]
    for bad in ({"stagger": 1}, {"num_cus": -1}, {"stream_k_scheduling_mode": 3}):
        with pytest.raises(ValueError, match="invalid ranking policy"):
            scoring.profile(NATIVE, arch, policy=bad)


@needs_scorer
def test_every_summation_order_refusal_of_the_runtime_is_classified():
    text = source(HOST / "src" / "ContractionSolution.cpp")
    start = text.index("std::string streamKUniformSummationOrderObstacle(")
    end = text.index("void ContractionSolution::checkUniformSummationOrder(")
    host = set(re.findall(r'refuse\(\s*"(\w+)"', text[start:end]))
    replayed = set(NATIVE.selection_tokens())
    left_out = set(scoring.ORDER_REFUSALS_NOT_AT_SELECTION)
    assert not replayed & left_out
    # The scorer adds streamKDynamicQueueSupported's refusal, which the host does not name.
    assert host == (replayed - {"DynamicQueueUnsupported"}) | left_out
    assert all(scoring.ORDER_REFUSALS_NOT_AT_SELECTION.values())
    # The library applies the wider filter only under uniform summation order.
    library_source = source(HOST / "include" / "Tensile" / "PredictionLibrary.hpp")
    assert re.search(r"uniformSummationOrder\(\) != 0\s*\?\s*softwarePredicate\(", library_source)
    selection = source(HOST / "include" / "Tensile" / "SolutionLibrary.hpp")
    for call in ("streamKDynamicQueueSupported", "uniformSummationOrderSupported"):
        assert f"solutions.{call}(problem, hardware)" in selection
    assert "(*solutions.taskPredicate)(task)" in selection
    # The replay places both task predicates TensileLite attaches (``launch.CLASSIFIED``).
    contractions = source(HOST / "tensilelite" / "Contractions.py")
    body = contractions[contractions.index("class TaskPredicate") :]
    body = body[: body.index("class ProblemPredicate")]
    assert set(re.findall(r"cls\(['\"](\w+)['\"]\)", body)) == set(launch.CLASSIFIED)
    assert models.WORKSPACE_CAP.startswith("WorkspaceCheck")


@needs_scorer
def test_the_selection_filter_follows_the_host_under_both_policy_states():
    arch = next(a for a in ARCHS if NATIVE.profile(a, properties(a, 256)).hardware["NUM_XCD"] > 1)
    record = properties(arch, 256)
    on = scoring.profile(NATIVE, arch, record, {"uniform_summation_order": 1})
    off = scoring.profile(NATIVE, arch, record, {"uniform_summation_order": 0})
    (m, n, k), kind = instruction(on)
    grid = scoring.one_wave((m, n, k), int(on.hardware["wavefront_size"]))
    grid.update(macroTile=[2 * m, 2 * n, 1], globalAccumulation=2)
    stream = dict(grid, **STREAM_K)
    shapes = list(SHAPES)

    def refusals(profile, kernel, problem_type=None):
        tokens = NATIVE.selection_refusals(profile.native, problem_type or kind, [kernel], shapes)
        return set(tokens[0])

    mx = dict(kind, MXBlockA=32, MXBlockB=32)
    wide = dict(stream, matrixInstruction=[m, n, 128, 1], depthU=256, mxScaleFormat=1)
    cases = [
        (grid, kind, None),
        (stream, kind, None),
        (dict(grid, globalAccumulation=1, globalSplitU=4), kind, "GlobalAccumulation"),
        (dict(grid, globalAccumulation=0, globalSplitU=1), kind, None),
        (dict(grid, globalAccumulation=1, globalSplitU=-1), kind, "?GlobalAccumulation"),
        (
            dict(grid, globalAccumulation=1, globalSplitU=1, adaptiveGemmGSUA=1),
            kind,
            "?GlobalAccumulation",
        ),
        (dict(stream, streamKAtomic=1), kind, "StreamKAtomic"),
        (stream, dict(kind, UseInitialStridesCD=True), "UseInitialStridesCD"),
        (dict(stream, packBatchDims=1), kind, "PackedC0Index"),
        (dict(stream, packBatchDims=2), kind, "PackedC1Index"),
        (dict(stream, workGroup=[8, 8, 2]), kind, "WaveSplitK"),
        (dict(stream, workGroup=[8, 8, 2], LocalSplitU=2), kind, None),
        (wide, mx, None),
        (dict(wide, mxScaleFormat=0), mx, "MXScaleFormat"),
        (dict(wide, mxScaleFormat=3), mx, "MXScaleFormat"),
        (wide, dict(mx, MXBlockA=16), "MXBlockSize"),
        (dict(wide, matrixInstruction=[m, n, 64, 1]), mx, "MXMatrixInstK"),
        (dict(wide, depthU=128, mxScaleFormat=1), mx, None),  # two 128-deep steps per epoch
        (dict(wide, depthU=384), mx, "MXScaleSwizzleGranule"),
        (dict(wide, mxScaleFormat=2, depthU=384), dict(mx, MXBlockA=16), None),
    ]
    for kernel, problem_type, expected in cases:
        assert refusals(off, kernel, problem_type) == {None}  # the narrow filter drops none
        assert refusals(on, kernel, problem_type) == {expected}, (expected, kernel)
    # A dynamic work queue needs the XCD count its kernels are generated for.
    queue = dict(stream, workAssignment="DynamicWorkQueue")
    hybrid = dict(stream, workAssignment="Hybrid")
    assert on.hardware["dynamic_queue"] and refusals(on, queue) == {None}
    for xccs in (4, 6):  # another power of two, and none
        part = scoring.profile(
            NATIVE, arch, properties(arch, 128, numXccs=xccs), {"uniform_summation_order": 1}
        )
        assert not part.hardware["dynamic_queue"]
        assert refusals(part, queue) == {"DynamicQueueUnsupported"}
        assert refusals(part, stream) == {None}
        # A hybrid kernel stays on its static path unless the launch asks for the queue.
        assert refusals(part, hybrid) == {None}
        forced = scoring.profile(
            NATIVE,
            arch,
            properties(arch, 128, numXccs=xccs),
            {"uniform_summation_order": 1, "stream_k_scheduling_mode": 1},
        )
        assert refusals(forced, hybrid) == {"DynamicQueueUnsupported"}
        narrow = scoring.profile(
            NATIVE, arch, properties(arch, 128, numXccs=xccs), {"uniform_summation_order": 0}
        )
        assert refusals(narrow, queue) == {None}
    assert {token for _, _, token in cases if token and not token.startswith("?")} <= set(
        NATIVE.selection_tokens()
    )


# --- the pick is origami::rank_configs' ------------------------------------------------------


@needs_scorer
@pytest.mark.parametrize("arch", ARCHS)
def test_the_pick_is_the_first_admitted_kernel_of_origamis_order(arch):
    """On every architecture, with its device CU count and handle default, the kernel picked
    from a library is the first one origami::rank_configs lists that the filter admits."""
    record = device(arch)
    profile = scoring.profile(NATIVE, arch, record)
    assert profile.policy["uniform_summation_order"] == bool(handle_order(arch))
    rng = np.random.default_rng(len(arch) + sum(map(ord, arch)))
    kind, kernels = library(profile, rng)
    shapes = list(SHAPES)
    admitted = (rng.random((len(kernels), len(shapes))) < 0.7).tolist()
    picks = NATIVE.rank_picks(profile.native, kind, kernels, shapes, admitted)
    for column, shape in enumerate(shapes):
        order = [int(i) for i, _ in NATIVE.rank_order(profile.native, kind, kernels, shape)]
        assert sorted(order) == list(range(len(kernels)))
        expected = next((i for i in order if admitted[i][column]), -1)
        assert picks[column] == expected, (arch, shape)
    none = NATIVE.rank_picks(profile.native, kind, kernels, shapes, [[False] * 5] * len(kernels))
    assert list(none) == [-1] * len(shapes)
    assert list(NATIVE.rank_picks(profile.native, kind, [], shapes, [])) == [-1] * len(shapes)


@needs_scorer
def test_siblings_and_buffer_use_decide_as_in_origami():
    """Two kernels differ only in a non-temporal load or in buffer loads. A library ranks
    them with each other in view, which a kernel scored alone cannot show."""
    for arch in (a for a in ARCHS if recorded(a) is not None):
        profile = scoring.profile(NATIVE, arch)
        (m, n, k), kind = instruction(profile)
        base = scoring.one_wave((m, n, k), int(profile.hardware["wavefront_size"]))
        base.update(macroTile=[4 * m, 4 * n, 1], depthU=4 * k)
        shape = {"m": 64, "n": 4096, "k": 64, "batch": 1}
        for change in ({"nonTemporalB": 4}, {"BufferLoad": False}, {"CUOccupancy": 4}):
            for pair in ([base, dict(base, **change)], [dict(base, **change), base]):
                order = [int(i) for i, _ in NATIVE.rank_order(profile.native, kind, pair, shape)]
                picks = NATIVE.rank_picks(profile.native, kind, pair, [shape], [[True], [True]])
                assert list(picks) == [order[0]], (arch, change)
        # Buffer loads rank ahead of none at equal latency, whichever comes first in the file.
        plain = [dict(base, BufferLoad=False), base]
        assert NATIVE.rank_order(profile.native, kind, plain, shape)[0][0] == 1


@needs_scorer
def test_the_occupancy_tie_break_divides_by_the_devices_compute_units():
    """With two copies of a 128x128 tile at occupancies 1 and 4, M = N = 2048 and batch 1, the
    pick is the occupancy-4 copy on 64 compute units and the occupancy-1 copy on 256, where
    the two score alike and Origami's tie-break decides by tiles per compute unit."""
    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "nominal")
    shape = {"m": 2048, "n": 2048, "k": 2048, "batch": 1}
    picked = {}
    for units in (64, 256):
        profile = scoring.profile(NATIVE, arch, dict(recorded(arch), compute_units=units))
        assert profile.compute_units == units
        (m, n, k), kind = instruction(profile)
        base = scoring.one_wave((m, n, k), int(profile.hardware["wavefront_size"]))
        pair = [
            dict(base, macroTile=[128, 128, 1], depthU=max(16, k), CUOccupancy=o) for o in (1, 4)
        ]
        order = NATIVE.rank_order(profile.native, kind, pair, shape)
        (pick,) = NATIVE.rank_picks(profile.native, kind, pair, [shape], [[True], [True]])
        assert pick == order[0][0]
        picked[units] = (pair[pick]["CUOccupancy"], order[0][1] == order[1][1])
    assert picked[64][0] == 4 and picked[256] == (1, True)


@needs_scorer
def test_the_summation_order_reaches_origamis_ranking():
    """A Stream-K kernel's ranking latency differs with the flag on some architecture and size,
    because the binding passes it into the problem, as the runtime does."""
    moved = []
    for arch in ARCHS:
        record = device(arch)
        base = scoring.profile(NATIVE, arch, record)
        kind, kernels = library(base, np.random.default_rng(1), 8)
        values = {}
        for flag in (0, 1):
            profile = scoring.profile(NATIVE, arch, record, {"uniform_summation_order": flag})
            values[flag] = [
                NATIVE.rank_latency(profile.native, kind, dict(kernel, **STREAM_K), shape)["us"]
                for kernel in kernels
                for shape in SHAPES
            ]
        if values[0] != values[1]:
            moved.append(arch)
    assert moved


# --- kernels reach the scorer as the host loads them -----------------------------------------


def test_the_binding_reads_the_size_mapping_as_the_host_does():
    """Every field makeOrigamiConfig reads of a loaded size mapping is read by the binding
    under the name the host's serialization gives it, required where the host requires it."""
    serialization = source(
        HOST / "include" / "Tensile" / "Serialization" / "ContractionSolution.hpp"
    )
    internal = serialization[
        serialization.index("MappingTraits<ContractionSolution::InternalArgsSupport") :
    ]
    serialization = serialization[serialization.index("struct MappingTraits<SizeMapping, IO>") :]
    serialization = serialization[: serialization.index("struct MappingTraits<", 1)]
    mapped = {}
    for kind, name, member in re.findall(
        r'iot::map(Required|Optional)\(\s*io,\s*"(\w+)",\s*s\.(\w+)', serialization
    ):
        mapped.setdefault(member, (name, kind == "Required"))
    for name in ("tileProcessingStrategy", "workAssignment"):  # read through a local string
        assert f'iot::mapOptional(io, "{name}"' in serialization
        mapped[name] = (name, False)
    utils = source(HOST / "include" / "Tensile" / "UtilsOrigami.hpp")
    body = utils[utils.index("origami::config_t makeOrigamiConfig") :]
    members = set(re.findall(r"\bsm\.(\w+)\b(?!\()", body))
    # Methods of the size mapping, by the members they read (ContractionSolution.hpp).
    members |= {"hasTemporalHint", "temporalHintA", "temporalHintB", "temporalHintD"}
    members |= {"nonTemporalA", "nonTemporalB", "NonTemporalD"}
    members |= {"tileProcessingStrategy", "workAssignment"}
    binding = source(ORIGAMI / "edit_delta" / "bindings.cpp")
    body = binding[binding.index("config_t make_runtime_config(const nb::dict& record)") :]
    body = (
        body[: body.index("\n}\n")]
        + binding[
            binding.index("int stream_k_mode(") : binding.index("config_t make_runtime_config(")
        ]
    )
    required = set(re.findall(r'(?:need|required)\(record,\s*"(\w+)"', body))
    optional = set(re.findall(r'(?:optional|flag|name)\(record,\s*"(\w+)"', body))
    optional |= set(re.findall(r'record\.contains\("(\w+)"\)', body))
    # The loader adds the solution's position and, from its internal arguments, one flag.
    loader = source(HOST / "include" / "Tensile" / "Serialization" / "PredictionLibrary.hpp")
    assert "origami_config.workspace_size_per_elem_c" in loader
    assert "origami_config.tensile().stream_k_per_tile_extra_iters" in loader
    assert 'iot::mapOptional(io, "perTileExtraIters", s.perTileExtraIters)' in internal
    expected = {mapped[member] for member in members | {"workspaceSizePerElemC"}}
    assert required == {name for name, needed in expected if needed}
    assert optional - {"index", "perTileExtraIters"} == {
        name for name, needed in expected if not needed
    }


@needs_generator
@needs_scorer
def test_the_loader_record_is_tensilelites_conversion():
    """A space-filling kernel ranks with the work-group mapping the loader derives for it."""
    from kintsugi.advisor.zeroshot import synth
    from tensilelite.Contractions import SizeMapping

    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "properties")
    synthesis = synth.Synthesis(arch, "f16->f16/f32", "NN", progress=lambda _m: None)
    synthesis.choose_mode()
    genome = synth.mi_probe_genome(synthesis.instruction)
    (plain,) = synthesis.oracle.derive_many(synthesis.params([genome], synthesis.instruction))
    state = synthesis._stored(plain)
    record = scoring.loader_record(state)
    mapping = SizeMapping.FromOriginalState(state)
    assert set(SizeMapping.StateKeys) <= set(record)
    for key in SizeMapping.StateKeys:
        value = getattr(mapping, key)
        assert record[key] == getattr(value, "value", value), key
    assert record["workGroupMapping"] == state["WorkGroupMapping"]
    filled = dict(state, SpaceFillingAlgo=[0, 1], SFCWGM=[[4, 3], [2, 1]])
    assert scoring.loader_record(filled)["workGroupMapping"] == 0x01020304
    scorer = synthesis.scorer
    shape = SHAPES[3]
    assert scorer.probe(state, shape)["status"] == "ok"
    # The scorer ranks what the loader holds, so the two kernels are not the same to it.
    order = scorer.native.rank_order(
        scorer.target, scorer.problem_type, [record, scoring.loader_record(filled)], shape
    )
    assert sorted(int(i) for i, _ in order) == [0, 1]
    picks = scorer.picks([state, filled], [shape], scorer.admits([state, filled], [shape]))
    assert picks.tolist() == [int(order[0][0])]


@needs_generator
@needs_scorer
def test_task_predicates_apply_only_under_uniform_summation_order():
    """The workspace check is a task predicate. The Prediction library applies it only with
    the order on, and so does the replay."""
    from kintsugi.advisor.zeroshot import synth

    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "properties")
    synthesis = synth.Synthesis(arch, "f16->f16/f32", "NN", progress=lambda _m: None)
    synthesis.choose_mode()
    genome = synth.mi_probe_genome(synthesis.instruction)
    (kernel,) = synthesis.oracle.derive_many(synthesis.params([genome], synthesis.instruction))
    state = dict(synthesis._stored(kernel), GlobalSplitU=4, _WorkspaceSizePerElemC=4)
    shape = {"m": 8192, "n": 8192, "k": 4096, "batch": 1}
    types = models.Types.of(synthesis.logic_type)
    why = models.not_applicable(state, shape, types, synthesis.logic_type)
    assert why == models.WORKSPACE_CAP
    for order, admitted in ((0, True), (1, False)):
        scorer = scoring.RuntimeScorer(
            arch, synthesis.logic_type, policy={"uniform_summation_order": order}
        )
        assert scorer.admits([state], [shape]).tolist() == [[admitted]]
        assert scorer.admits([state], [SHAPES[2]]).tolist() == [[True]]
        # Selected with the order off, the kernel serves nothing there.
        selected, runs = scorer.admits([state], [shape, SHAPES[2]], runs=True)
        assert selected.tolist() == [[admitted, True]] and runs.tolist() == [[False, True]]
        # A request's own workspace limit applies under either order.
        small = dict(SHAPES[2], workspace_bytes=1)
        assert scorer.admits([state], [small]).tolist() == [[False]]


@needs_generator
@needs_scorer
def test_a_written_solution_reads_back_with_the_loaders_support_parameters(tmp_path):
    """A logic file leaves ``KernArgsVersion`` out of a solution. ``oracle.stored_solution``
    reads the solution back with every support parameter TensileLite's loader gives it, so
    the scorer's loader conversion and the launch replay read the kernel that was written."""
    import yaml
    from kintsugi.advisor.zeroshot import oracle, synth
    from tensilelite.Common.GlobalParameters import defaultInternalSupportParams
    from tensilelite.Kintsugi.logic_loader import load_logic

    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "properties")
    synthesis = synth.Synthesis(arch, "f16->f16/f32", "NN", progress=lambda _m: None)
    synthesis.choose_mode()
    genome = synth.mi_probe_genome(synthesis.instruction)
    # a plain kernel and a persistent one, whose support parameters differ
    written = synthesis.oracle.derive_many(
        synthesis.params([genome, dict(genome, sk=3)], synthesis.instruction)
    )
    assert all(kernel.legal for kernel in written), [kernel.reasons for kernel in written]
    target, data, _, _ = synthesis.write([], tmp_path, certificates=written)
    target.write_bytes(data)
    library = yaml.load(data, Loader=yaml.CSafeLoader)
    loaded = load_logic(target).solutions
    assert len(loaded) == len(written) == 2
    for slot, kernel in enumerate(written):
        in_file = {**library["DefaultSolution"], **library["Solutions"][slot]}
        assert "KernArgsVersion" not in in_file["InternalSupportParams"]
        read_back = oracle.stored_solution(library, slot)
        support = read_back["InternalSupportParams"]
        assert set(support) >= set(defaultInternalSupportParams)
        assert support == dict(loaded[slot]["InternalSupportParams"]), slot
        assert support == kernel.state["InternalSupportParams"], slot
        derived = dict(synthesis._stored(kernel), SolutionIndex=slot)
        assert scoring.loader_record(read_back) == scoring.loader_record(derived), slot
        # the launch replay reads the argument version of the written kernel
        assert launch.linear_grid(read_back) == launch.linear_grid(derived)
        assert launch.linear_grid(read_back) == launch.linear_grid(dict(loaded[slot]))
    assert launch.linear_grid(oracle.stored_solution(library, 0))
    # a support parameter the file states is kept, whatever its value
    stated = {"KernArgsVersion": 0, "SupportUserGSU": False}
    sketch = {"DefaultSolution": {}, "Solutions": [{"InternalSupportParams": stated}]}
    assert oracle.stored_solution(sketch, 0)["InternalSupportParams"] == {
        **defaultInternalSupportParams,
        **stated,
    }


@needs_generator
@needs_scorer
def test_predict_admits_a_stated_workspace_by_the_scorers_own_filter(tmp_path, monkeypatch):
    """``evaluation.predict`` on a written library with the scorer itself. The request's
    workspace and the count HIP reports for the device reach the automatic split through
    ``RuntimeScorer.admits``, and a request it cannot decide is marked. Only the split is
    fixed here, so that the workspace is known."""
    import dataclasses

    from kintsugi.advisor.zeroshot import conditions, synth

    # The reference record of the architecture, which states the count HIP reports.
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "properties")
    synthesis = synth.Synthesis(arch, "f16->f16/f32", "NN", progress=lambda _m: None)
    synthesis.choose_mode()
    genome = synth.mi_probe_genome(synthesis.instruction)
    (kernel,) = synthesis.oracle.derive_many(synthesis.params([genome], synthesis.instruction))
    assert kernel.legal, kernel.reasons
    # A kernel that splits by itself, and one that never splits. The second is deeper than LDS
    # holds and of lower tile intensity, so Origami ranks it after the first.
    deep = {"MacroTile0": 16, "MacroTile1": 16, "DepthU": 65536}
    fields = (
        {"GlobalSplitU": -1, "_WorkspaceSizePerElemC": 4},
        {"GlobalSplitU": 1, "_WorkspaceSizePerElemC": 0, **deep},
    )
    written = [dataclasses.replace(kernel, state={**kernel.state, **item}) for item in fields]
    target, data, _, uids = synthesis.write([], tmp_path, certificates=written)
    target.write_bytes(data)
    split, plain = uids
    size = {"m": 128, "n": 128, "k": 4096, "batch": 1}
    request, _ = conditions.request_of("bench", size, "NN")
    stated = {**size, **conditions.replay_fields(request)}
    small = dict(stated, workspace_bytes=1 << 20)
    resolved = []

    def fixed(solution, problem_type, compute_units, m, n, batch, k):
        resolved.append(compute_units)
        return 64

    monkeypatch.setattr(models, "automatic_split", fixed)
    # whole tiles of the output, times the split and four bytes an element, make 4 MiB
    tile = written[0].state["MacroTile0"], written[0].state["MacroTile1"]
    assert 128 % tile[0] == 128 % tile[1] == 0 and 128 * 128 * 64 * 4 == 4 << 20
    requests = [stated, small, dict(small, workspace_bytes=4 << 20)]
    assert evaluation.predict(arch, target, requests) == [
        split,  # no workspace stated, so the first kernel of Origami's order
        plain,  # 4 MiB of split workspace does not fit in 1 MiB
        split,
    ]
    # The resolver converts the count HIP reports to Origami's itself.
    reported = scoring.profile(NATIVE, arch).device["multiProcessorCount"]
    assert resolved == [reported, reported]

    def unresolved(*_):
        raise models.ReplayUnavailable("automatic split unresolved: no launch mapping")

    monkeypatch.setattr(models, "automatic_split", unresolved)
    found = evaluation.predict(arch, target, [stated, small])
    assert found[0] == split
    assert found[1] == {"unavailable": "automatic split unresolved: no launch mapping"}


# --- a job ranks on one recorded profile -----------------------------------------------------


@needs_generator
@needs_scorer
def test_synthesis_and_its_roofline_follow_the_jobs_profile():
    from kintsugi.advisor.zeroshot import synth

    arch = next(a for a in ARCHS if recorded(a) is not None and recorded(a)["kind"] == "nominal")
    limits = {}
    for units, clock in ((64, 2100000), (256, 2100000), (256, 2400000)):
        record = dict(recorded(arch), compute_units=units, compute_clock_khz=clock)
        snapshot = scoring.profile(NATIVE, arch, record, {"num_cus": 8}).snapshot()
        synthesis = synth.Synthesis(
            arch, "f16->f16/f32", "NN", progress=lambda _m: None, profile=snapshot
        )
        assert synthesis.scorer.profile.snapshot() == snapshot
        assert synthesis.scorer.compute_units == units and synthesis.scorer.policy["num_cus"] == 8
        limits[units, clock] = synthesis.device
        assert synthesis.device.compute_units == units
        assert synthesis.device.clock_ghz == clock / 1e6
    assert limits[256, 2100000].peak_tflops["f16"] == pytest.approx(
        4 * limits[64, 2100000].peak_tflops["f16"]
    )
    assert limits[256, 2400000].peak_tflops["f16"] > limits[256, 2100000].peak_tflops["f16"]
    assert limits[256, 2400000].hbm_gbps != limits[256, 2100000].hbm_gbps


def test_the_driver_passes_one_profile_to_every_worker(tmp_path, monkeypatch):
    fakes.install(monkeypatch)
    seen = []
    worker = fakes.Pool.worker

    def spy(arch, label, layout, out_dir, deny, options):
        seen.append(options.get("profile"))
        return worker(arch, label, layout, out_dir, deny, options)

    fakes.Pool.worker = spy
    resolved = {
        "status": "nominal",
        "device": {"kind": "nominal", "arch": "gfxX", "compute_units": 96},
        "policy": {
            "uniform_summation_order": True,
            "num_cus": 0,
            "stream_k_scheduling_mode": 0,
            "contention_unknown": False,
        },
    }
    provenance = fakes.complete_provenance()
    provenance["scorer"]["probe"] = {"device_profile": resolved}
    monkeypatch.setattr(driver.provenance_module, "collect", lambda arch, **_: provenance)
    result = driver.build_all("gfx1201", tmp_path / "job", progress=lambda _m: None)
    snapshot = {
        "device": resolved["device"],
        "policy": {name: resolved["policy"][name] for name in scoring.POLICY_FIELDS},
    }
    assert seen and all(profile == snapshot for profile in seen)
    assert result["options"]["profile"] == snapshot


def test_the_parity_replay_ranks_on_the_jobs_recorded_profile(tmp_path, monkeypatch):
    built = []

    class Scorer:
        def __init__(self, arch, problem, snapshot=None):
            built.append(snapshot)
            raise ValueError("built")

    monkeypatch.setattr(scoring, "RuntimeScorer", Scorer)
    snapshot = {"device": {"kind": "nominal"}, "policy": {"num_cus": 4}}
    logic = tmp_path / "library.yaml"
    logic.write_text("ProblemType: {}\nDefaultSolution: {}\nSolutions: []\n")
    for job, expected in (({"options": {"profile": snapshot}}, snapshot), ({"arch": "gfxX"}, None)):
        replay = evaluation.recorded_replay(job)
        with pytest.raises(ValueError, match="built"):
            replay("gfxX", logic, [SHAPES[0]])
        assert built[-1] == expected


@needs_scorer
def test_the_coverage_cache_key_follows_the_profile(tmp_path, monkeypatch):
    monkeypatch.setattr(coverage, "toolchain_digest", lambda arch: "toolchain")
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    arch = next(a for a in ARCHS if recorded(a) is not None)
    reference = coverage._cache_key(arch)
    assert reference == coverage._cache_key(arch) and len(reference["profile"]) == 64
    path = tmp_path / "device.json"
    keys = {json.dumps(reference, sort_keys=True)}
    for units in (64, 256):  # another device of the architecture
        path.write_text(json.dumps(properties(arch, units)))
        monkeypatch.setenv(scoring.DEVICE_ENV, str(path))
        keys.add(json.dumps(coverage._cache_key(arch), sort_keys=True))
    path.write_text(json.dumps(properties(arch, 64, uniformSummationOrder=1 - handle_order(arch))))
    keys.add(json.dumps(coverage._cache_key(arch), sort_keys=True))  # another launch policy
    path.write_text(json.dumps(properties(arch, 64, multiProcessorCount=0)))
    keys.add(json.dumps(coverage._cache_key(arch), sort_keys=True))  # no profile at all
    assert len(keys) == 5


# --- backends and limits follow the scorer ---------------------------------------------------


@needs_scorer
def test_each_origami_backend_is_offered_where_the_scorer_has_it(monkeypatch):
    monkeypatch.delenv(scoring.DEVICE_ENV, raising=False)
    modeled = models.origami_hardware()
    assert sorted(modeled) == sorted(ARCHS)
    for arch in ARCHS:
        found = modeled[arch]
        if recorded(arch) is None:
            assert isinstance(found, str) and "no device record" in found
            for backend in ("origami-analytical", "formocast"):
                with pytest.raises(ValueError, match="no hardware model"):
                    models.resolve(backend, arch)
            continue
        simulated = NATIVE.hardware_profile(arch)["formocast"] is not None
        assert found == {
            "compute_units": NATIVE.hardware_profile(arch)["N_CU"],
            "formocast": simulated,
        }
        assert models.resolve("origami-analytical", arch) == "origami-analytical"
        assert (arch in models.origami_modeled(backend="formocast")) == simulated
        if simulated:
            assert models.resolve("formocast", arch) == "formocast"
        else:
            with pytest.raises(ValueError, match=f"Formocast has no constants for {arch}"):
                models.resolve("formocast", arch)
        # The advisor has limits wherever the scorer has a profile, with or without a row.
        limits = models.hardware(arch)
        if arch not in models.HARDWARE:
            assert limits.compute_units == found["compute_units"] and "Origami" in limits.source
    assert set(models.origami_modeled(backend="formocast")) < set(models.origami_modeled())
    # Without an architecture there is no device to check, so auto is Origami's model wherever
    # origami-score is installed.
    assert models.resolve("auto") == "origami-analytical"
    bare = next(a for a in ARCHS if recorded(a) is None and a not in models.HARDWARE)
    with pytest.raises(ValueError, match="no device record"):
        models.hardware(bare)


@needs_scorer
@pytest.mark.parametrize("arch", sorted(models.HARDWARE))
def test_the_roofline_rows_agree_with_origamis_instruction_table(arch):
    """A nominal row's compute units are the reference device's, and each of its peaks is an
    Origami matrix instruction's rate on that many compute units at its clock."""
    row = models.HARDWARE[arch]
    record = {
        "kind": "nominal",
        "arch": arch,
        "compute_units": row.compute_units,
        "lds_capacity": row.lds_bytes,
        "rf_capacity": 524288,
        "l2_capacity": 4194304,
        "compute_clock_khz": round(row.clock_ghz * 1e6),
        "uniformSummationOrder": handle_order(arch),
    }
    profile = scoring.profile(NATIVE, arch, record)
    table = NATIVE.instructions(arch, record)
    derived = models.hardware_from_origami(arch, profile.hardware, table)
    assert derived.compute_units == row.compute_units and derived.lds_bytes == row.lds_bytes
    rates = {}
    for name, entry in table.items():
        key = models.origami_class(name, entry["bits"])
        one = models.hardware_from_origami(
            arch, profile.hardware, {"Half": table["Half"], name: entry}
        )
        rates.setdefault(key, set()).add(round(one.peak_tflops[key], 1))
    shared = set(rates) & set(row.peak_tflops)
    assert "f16" in shared
    for key in shared:
        assert any(row.peak_tflops[key] == pytest.approx(rate, rel=2e-3) for rate in rates[key]), (
            key,
            row.peak_tflops[key],
            rates[key],
        )
        assert derived.peak_tflops[key] >= row.peak_tflops[key] * (1 - 2e-3)  # the class's best
    reference = recorded(arch)
    if reference is not None:
        assert scoring.profile(NATIVE, arch, reference).compute_units == row.compute_units
