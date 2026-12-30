# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The vector (no matrix instruction) path on the CPU. The tests cover the roofline at K = 0, the
peak class of complex double, and the stop a vector library's record reports. No generator, no
scorer."""

import json
import math
import types

import numpy as np
import pytest
from kintsugi.advisor import models
from kintsugi.advisor.zeroshot import launch, synth

from .test_certificate_stats import _synthesize

DEVICE = models.Hardware(
    "gfxT", "test device", 64, 2.0, 500.0, 65536, {"f16": 160.0, "f32": 40.0, "f64": 20.0}
)
FIELDS = (
    "tile0",
    "tile1",
    "depth",
    "split",
    "stream_k",
    "threads",
    "wave",
    "lds",
    "matrix",
    "swap",
)
GEOMETRIES = (
    (32, 32, 8, 1, False, 256, 32, 8192, False, False),  # unsplit
    (64, 32, 16, -1, False, 128, 32, 12288, False, False),  # the host chooses the split
    (16, 64, 4, 0, False, 64, 32, 0, False, False),  # at 0 the model searches the splits, as for -1
    (96, 48, 8, 4, False, 256, 32, 16384, False, False),  # split in four
    (128, 128, 16, 0, True, 256, 32, 32768, False, False),  # Stream-K
    (256, 256, 64, 1, False, 256, 64, 32768, True, False),  # unsplit, matrix instruction
    (64, 256, 32, 2, False, 256, 64, 20480, True, True),  # split in two, free indices swapped
)
SIZES = (
    (1, 1, 1, 1),
    (7, 5, 3, 2),
    (64, 64, 64, 1),
    (100, 300, 17, 4),
    (1024, 1024, 1024, 1),
    (4096, 31, 65536, 1),
    (3, 9234356, 1, 96),
    (2731, 1, 8, 107139),
    (333, 777, 129, 3),
)
TYPES = (("S", "S", "S", "S"), ("D", "D", "D", "D"))
RATES = (None, 0.4)
NO_SPLIT = "GlobalSplitU exceeds the loop count of this K"
# Reference values of ``Roofline.latency`` in microseconds over the grid (types, rates,
# geometries, sizes, in that order); null where a fixed split exceeds the loop count.
BASE_POSITIVE_K = json.loads(
    """
[5.0834316, 5.0834872, 8.0243584, 7.9034624, 440.0670208, 3548.875456, 235910.3220992,
79048.4279812, 59.042534800000006, 8.8114444, 8.8115, 13.0785024, 12.2257664, 437.6670208,
3561.79392, 522097.5345280001, 87649.23390759999, 67.79229480000001, 5.7474316000000005,
5.7474872, 10.696064, 7.484032, 440.0670208, 6985.5132928, 95972.36128, 156131.25065000003,
65.15913, null, null, 12.9299328, null, 566.6549759999999, 7857.0812160000005, null, null,
130.43687719999997, 20.069774, 20.0698296, 20.074688000000002, 20.128652799999998, 436.3790208,
13858.7809664, 815519.0718592001, 278126.6207492, 74.23918119999999, 35.539546800000004,
35.53960240000001, 35.54446080000001, 35.5984256, 439.45102080000004, 27604.7243136,
854693.2638592002, 291473.826522, 89.708954, null, null, 15.605152, null, 125.77936,
5276.6976064, null, null, 50.85694759999999, 4.7950732, 4.7951288, 5.7174912, 6.173312,
144.7880192, 2222.4726752, 173500.6252288, 58290.9485572, 24.7278852, 6.5045772,
6.5046327999999995, 9.6552192, 7.612031999999999, 142.3880192, 2223.1185984, 272457.59361279994,
46132.54490919999, 26.268685199999997, 5.4590732, 5.4591288, 7.4300672, 6.04224, 144.7880192,
2276.1929664, 80369.86497279999, 114857.9361412, 27.0958212, null, null, 10.3347072, null,
234.4660992, 2542.0591872000005, null, null, 85.0204292, 10.8423052, 10.8423608, 10.8472192,
10.901184, 141.10001920000002, 4409.8529152, 316239.1900288, 108202.7827972, 28.1018372,
35.539546800000004, 35.53960240000001, 35.54446080000001, 35.5984256, 439.45102080000004,
27604.7243136, 854693.2638592002, 291473.826522, 89.708954, null, null, 15.605152, null,
125.77936, 5276.6976064, null, null, 50.85694759999999, 5.5668632, 5.566974399999999,
11.4487168, 10.606924800000002, 871.3340416, 7093.150912, 341958.0441984, 114901.85596239999,
109.8850696, 12.4228888, 12.423, 16.6948608, 19.2515328, 868.9340416000001, 7106.261376,
914331.8690559999, 153698.06781520002, 129.1845896, 6.2948632, 6.2949744, 11.3532672,
9.768063999999999, 871.3340416, 13965.826585600002, 127011.12255999999, 226379.30129999996,
121.51826, null, null, 16.9977216, null, 1053.401088, 15696.835967999998, null, null,
198.99548240000001, 34.515547999999995, 34.5156592, 34.525375999999994, 34.6333056, 868.1580416,
27711.9379328, 1598569.3437184002, 545199.2174984, 142.8543624, 66.4790936, 66.47920479999999,
66.4889216, 66.5968512, 874.3020416, 55204.8486272, 1693150.1277184, 577418.853044,
174.81790800000005, null, null, 22.179232000000003, null, 209.10428800000003, 10540.4319808,
null, null, 67.9747592, 4.9901464, 4.9902576, 6.8349823999999995, 7.146624, 280.7760384,
4440.9153504000005, 217138.6504576, 73386.8971144, 41.255770399999996, 7.8091544, 7.8092656,
12.081126399999999, 10.024064, 278.37603839999997, 4441.5708736, 415051.9872256,
70664.68981839999, 46.1373704, 5.7181464, 5.718257599999999, 9.6601344, 6.88448, 280.7760384,
4548.3259327999995, 95806.1299456, 143832.6722824, 45.3916424, null, null, 11.8072704, null,
389.02333439999995, 5066.7919104, null, null, 108.16258640000001, 16.0606104, 16.0607216,
16.0704384, 16.178368, 277.6000384, 8814.0818304, 600009.5800575999, 205351.54159439998,
50.5796744, 66.4790936, 66.47920479999999, 66.4889216, 66.5968512, 874.3020416, 55204.8486272,
1693150.1277184, 577418.853044, 174.81790800000005, null, null, 22.179232000000003, null,
209.10428800000003, 10540.4319808, null, null, 67.9747592]
"""
)
# The same for the Stream-K geometry with every K set to 0, where Stream-K has a price.
BASE_STREAM_K_AT_ZERO = json.loads(
    """
[6.6480004, 6.648028, 6.649638400000001, 6.696, 12.469808, 6.6987904, 88939.1898112,
30028.0226436, 10.342184, 6.6480004, 6.648028, 6.649638400000001, 6.696, 12.469808, 6.6987904,
88939.1898112, 30028.0226436, 10.342184, 7.672000799999999, 7.6720559999999995, 7.6752768,
7.768, 20.909616, 7.7735807999999995, 145409.5796224, 49002.021287200005, 16.603167999999997,
7.672000799999999, 7.6720559999999995, 7.6752768, 7.768, 20.909616, 7.7735807999999995,
145409.5796224, 49002.021287200005, 16.603167999999997]
"""
)


def _grid(k=None):
    """``(geometry, size, types, rate)`` in the tables' order; ``k`` replaces every K."""
    for letters in TYPES:
        for rate in RATES:
            for fields in GEOMETRIES:
                geometry = models.Geometry(**dict(zip(FIELDS, fields)))
                for m, n, own, batch in SIZES:
                    size = dict(m=m, n=n, k=own if k is None else k, batch=batch)
                    yield geometry, size, models.Types(*letters), rate


def _epilogue_only_us(geometry, size, letters):
    """The time of an unsplit launch at K = 0, its epilogue rounds against the HBM time of D."""
    m, n, batch = size["m"], size["n"], size["batch"]
    if geometry.swap:
        m, n = n, m
    d_bytes = models.TYPE_BYTES[letters.d]
    tiles = math.ceil(m / geometry.tile0) * math.ceil(n / geometry.tile1) * batch
    waves = max(1, geometry.threads // geometry.wave)
    resident = 4 if geometry.lds <= 0 else max(1, min(4, DEVICE.lds_bytes // geometry.lds))
    resident = max(1, min(resident, 16 // waves if waves < 16 else 1))
    clock = DEVICE.clock_ghz * 1e9
    bandwidth = DEVICE.l2_bytes_per_clock_per_cu * clock
    epilogue = geometry.tile0 * geometry.tile1 * d_bytes / bandwidth + 600 / clock
    compute = math.ceil(tiles / (DEVICE.compute_units * resident)) * resident * epilogue
    memory = m * n * batch * d_bytes / (DEVICE.hbm_gbps * 1e9)
    hidden = max(compute, memory) + models.OVERLAP_LOSS * min(compute, memory)
    return hidden * 1e6 + DEVICE.launch_us


def test_positive_k_latencies_are_what_they_were():
    model = models.Roofline(DEVICE)
    found = [model.latency(g, size, letters, vector_rate=r) for g, size, letters, r in _grid()]
    assert [value for value, _ in found] == BASE_POSITIVE_K
    assert all(reason == (NO_SPLIT if value is None else None) for value, reason in found)
    assert sum(value is None for value in BASE_POSITIVE_K) == 40  # the two fixed splits


def test_an_unsplit_launch_is_priced_at_k_zero():
    """K = 0 is an epilogue-only request. The host launches a kernel of split 1 unsplit there,
    and its automatic split (-1) is 1 (``ContractionSolution::calculateAutoGSU``); the model
    reads 0 like -1.
    Such a kernel has its epilogue's price: no loop iteration, then D's traffic and the launch."""
    model = models.Roofline(DEVICE)
    priced = 0
    for geometry, size, letters, rate in _grid(k=0):
        if geometry.stream_k or geometry.split > 1:
            continue
        value, reason = model.latency(geometry, size, letters, vector_rate=rate)
        assert reason is None and value == _epilogue_only_us(geometry, size, letters)
        assert value >= models.ideal_us(size, letters, DEVICE) - 1e-9
        assert value < model.latency(geometry, dict(size, k=1), letters, vector_rate=rate)[0]
        priced += 1
    assert priced == len(TYPES) * len(RATES) * 4 * len(SIZES)


def test_a_fixed_split_and_stream_k_are_unchanged_at_k_zero():
    model = models.Roofline(DEVICE)
    stream = []
    for geometry, size, letters, rate in _grid(k=0):
        found = model.latency(geometry, size, letters, vector_rate=rate)
        if geometry.stream_k:
            stream.append(found)
        elif geometry.split > 1:
            assert found == (None, NO_SPLIT)
    assert stream == [(value, None) for value in BASE_STREAM_K_AT_ZERO]


def test_the_runtime_admits_the_unsplit_and_the_automatic_split_at_k_zero():
    """The generator attaches the minimum-K predicate to a kernel with a global accumulation
    buffer that is not persistent. It refuses a fixed split above 1 at K = 0, and admits a
    split of 1, 0 or -1. A kernel without that buffer carries no such predicate."""
    nn = {"TransposeA": False, "TransposeB": False}
    letters, size = models.Types("S", "S", "S", "S"), dict(m=64, n=64, k=0, batch=1)
    for split, refused in ((4, True), (2, True), (1, False), (0, False), (-1, False)):
        kernel = {"GlobalSplitU": split, "_GlobalAccumulation": "MultipleBuffer"}
        reason = models.not_applicable(kernel, size, letters, nn)
        assert (reason == f"GlobalSplitUCheckMinK {split}x32") if refused else reason is None
    for accumulation in ({}, {"_GlobalAccumulation": None}):
        assert models.not_applicable(dict(accumulation, GlobalSplitU=4), size, letters, nn) is None


@pytest.mark.parametrize("fields", [{}, {"EnableMatrixInstruction": False}], ids=["mi", "vector"])
def test_the_advisor_scores_a_regular_kernel_at_k_zero(fields):
    stored = {"MacroTile0": 32, "MacroTile1": 32, "DepthU": 8, "GlobalSplitU": 1}
    kernel = types.SimpleNamespace(solution=dict(stored, **fields), stream_k=False)
    sizes = [dict(m=100, n=300, k=0, batch=4), dict(m=100, n=300, k=17, batch=4)]
    plain = {"TransposeA": False, "TransposeB": False}
    letters = models.Types("S", "S", "S", "S")
    scores = models.roofline_scores(models.Roofline(DEVICE), [kernel], sizes, plain, letters)
    assert sorted(scores.latency) == [(0, 0), (0, 1)] and scores.reasons == {}
    assert scores.latency[0, 0] < scores.latency[0, 1]


def _kernel(**fields):
    """A stored vector kernel as the replay reads one (``Synthesis._stored``)."""
    state = {
        "MacroTile0": 32,
        "MacroTile1": 32,
        "DepthU": 8,
        "NumThreads": 256,
        "WavefrontSize": 32,
        "LdsNumBytes": 8192,
        "EnableMatrixInstruction": False,
        "ThreadTile": [4, 4],
        "GlobalSplitU": 1,
        "TileProcessingStrategy": "None",
        "WorkAssignment": "StaticGrid",
    }
    return types.SimpleNamespace(state=dict(state, **fields))


def test_a_vector_library_has_a_utility_at_an_epilogue_only_size():
    """In ``Synthesis._score`` of a vector library Origami rejects every kernel and the roofline
    prices them. A regular kernel the runtime dispatches at K = 0 has a utility above zero."""
    letters = models.Types("S", "S", "S", "S")
    search = object.__new__(synth.Synthesis)
    search.mode, search.types, search.device = "mac", letters, DEVICE
    search.logic_type = {"TransposeA": False, "TransposeB": False}
    search.roofline = models.Roofline(DEVICE)
    search.launch = launch.record(
        "gfxT", types.SimpleNamespace(policy={"uniform_summation_order": False})
    )
    kernels = [
        _kernel(),
        _kernel(GlobalSplitU=-1, MacroTile0=64),
        _kernel(TileProcessingStrategy="StreamK", GlobalSplitU=0, MacroTile1=64),
    ]
    sizes = [dict(m=100, n=300, k=k, batch=4) for k in (0, 17)]
    for size in sizes:
        size["ideal_us"] = models.ideal_us(size, letters, DEVICE)
    shape = (len(kernels), len(sizes))
    search.scorer = types.SimpleNamespace(
        admits=lambda solutions, problems, runs=False, undecided=None: (
            np.ones(shape, dtype=bool),
            np.ones(shape, dtype=bool),
        ),
        matrix=lambda solutions, problems: (
            np.full(shape, np.inf),
            {"the model rejected the launch": len(kernels) * len(sizes)},
        ),
    )
    (latency, admitted, utility, launchable), _ = search._score(kernels, sizes)
    assert np.isinf(latency).all() and admitted.all() and launchable.all()
    assert ((utility > 0) & (utility <= 1)).all()
    for row, kernel in enumerate(kernels[:2]):  # the two regular kernels, at K = 0
        geometry = models.Geometry.of(search._stored(kernel), search.logic_type, stream_k=False)
        expected = _epilogue_only_us(geometry, sizes[0], letters)
        assert utility[row, 0] == sizes[0]["ideal_us"] / expected


@pytest.mark.parametrize(
    ("a", "b", "compute", "expected"),
    [
        ("S", "S", "S", "f32"),
        ("D", "D", "D", "f64"),
        ("C", "C", "C", "f32"),  # complex single is single precision
        ("Z", "Z", "Z", "f64"),  # complex double is double precision
        ("H", "H", "S", "f16"),
        ("H", "H", "H", "f16"),
        ("B", "B", "S", "f16"),
        ("X", "X", "S", "xf32"),
        ("I8", "I8", "I", "i8"),
        ("F8", "B8", "S", "f8"),
        ("H", "F8", "S", "f16"),
        ("F6", "F6", "S", "f6"),
        ("F4", "F4", "S", "f4"),
    ],
)
def test_the_peak_class_follows_the_precision(a, b, compute, expected):
    assert models.type_class(a, b, compute) == expected
    assert expected in models.PEAK_CLASSES


def test_complex_types_take_the_peak_of_their_precision():
    # A nominal row with different fp32 and fp64 peaks, and one without an fp64 peak.
    for arch in ("gfx950", "gfx1201"):
        device = models.hardware(arch)
        assert device.peak("Z", "Z", "Z") == device.peak("D", "D", "D")
        assert device.peak("C", "C", "C") == device.peak("S", "S", "S")
        assert device.peak("Z", "Z", "Z") != device.peak("S", "S", "S")
    assert models.hardware("gfx950").peak("Z", "Z", "Z") == 78.6


def test_complex_double_is_timed_with_the_fp64_peak():
    """The first geometry at 1x1x1 takes two rounds of one loop iteration and the epilogue, then
    D's traffic and the launch. The iteration is 16,384 flops at an eighth of the peak of one
    of 64 units, which is 0.4194304 us at the fp64 peak (20 TFLOPS) and 0.2097152 us at fp32's
    (40)."""
    model = models.Roofline(DEVICE)
    geometry = models.Geometry(**dict(zip(FIELDS, GEOMETRIES[0])))
    size = dict(m=1, n=1, k=1, batch=1)
    double = model.latency(geometry, size, models.Types(*"ZZZZ"))[0]
    single = model.latency(geometry, size, models.Types(*"CCCC"))[0]
    # 2 * (iteration + epilogue) + 0.05 * traffic + launch, in microseconds
    assert double == pytest.approx(2 * (0.4194304 + 0.428) + 0.05 * 96e-6 + 4.0, rel=1e-12)
    assert single == pytest.approx(2 * (0.2097152 + 0.364) + 0.05 * 48e-6 + 4.0, rel=1e-12)


def _profiled(letter):
    """A Synthesis with what ``_device`` and ``ridge`` read, which is a profile with an fp16 matrix
    instruction and no fp32 or fp64 one, as Origami's gfx1201 profile has."""
    search = object.__new__(synth.Synthesis)
    search.arch, search.types, search.notes = "gfxT", models.Types(*[letter] * 4), []
    profile = {
        "N_CU": 64,
        "compute_clock_ghz": 2.0,
        "mem3_perf_ratio": 250.0,
        "lds_capacity": 65536,
    }
    table = {"Half": {"bits": 16, "instructions": [(16, 16, 16, 8)]}}
    search.scorer = types.SimpleNamespace(
        profile=types.SimpleNamespace(hardware=profile, device=None),
        native=types.SimpleNamespace(instructions=lambda arch, device: table),
    )
    search.device = search._device()
    return search


def test_a_complex_double_library_is_scored_with_the_fp64_peak():
    single, double, complex_single, complex_double = map(_profiled, "SDCZ")
    assumed = ["fp64 peak assumed 1/32 of fp32 (Origami lists no fp64 matrix instruction)"]
    assert double.notes == assumed and complex_double.notes == assumed
    assert single.notes == [] and complex_single.notes == []
    assert complex_double.ridge() == double.ridge() == single.ridge() / 32
    assert complex_single.ridge() == single.ridge()
    assert complex_double.device.peak_tflops["f64"] == single.device.peak("S", "S", "S") / 32


MET = "limits met and mean gain 3.14e-04 < 0.001"
FALLBACK = "no kernel raises the mean under the runtime's fallback order"


def _routing(used):
    """The entry ``Synthesis.choose`` appends to a vector library's trace, without the
    validation figures the real one also carries."""
    entry = {"routing": "arithmetic-intensity bands", "used": used}
    if not used:
        entry["why_not"] = "no band count beat the runtime's fallback order on the routing sizes"
    return entry


TRACES = {
    "matrix instruction": ([{"kernel": 3, "mean_gain": 0.01, "kernels": 4}, {"stop": MET}], MET),
    "vector, bands not used": (
        [{"kernel": 5, "mean": 0.69}, {"stop": FALLBACK}, _routing(False)],
        FALLBACK,
    ),
    "vector, bands used": (
        [{"kernel": 5, "mean": 0.69}, {"stop": FALLBACK}, _routing(True)],
        FALLBACK,
    ),
    "two stops": (
        [
            {"stop": "an earlier stop"},
            {"kernel": 5, "mean": 0.69},
            {"stop": FALLBACK},
            _routing(True),
        ],
        FALLBACK,
    ),
    "no selection step": ([], None),
    "no stop": ([{"kernel": 5, "mean": 0.69}], None),
}


@pytest.mark.parametrize("name", sorted(TRACES))
def test_the_stop_of_a_selection_is_the_last_one_its_trace_gives(name):
    trace, stop = TRACES[name]
    assert synth.selection_stop(trace) == stop


@pytest.mark.parametrize("name", sorted(TRACES))
def test_a_record_reports_the_stop_of_its_selection(name, monkeypatch, tmp_path):
    """The record of a (faked) synthesis whose selection left ``trace`` reports the stop even
    when a vector library's routing entry follows it."""
    trace, stop = TRACES[name]
    real = synth.synthesize

    def synthesize(*arguments, **options):
        class Traced(synth.Synthesis):  # ``_synthesize``'s fake, with this selection trace
            def choose(self, shortlist):
                return dict(super().choose(shortlist), refine=list(trace))

        monkeypatch.setattr(synth, "Synthesis", Traced)
        return real(*arguments, **options)

    monkeypatch.setattr(synth, "synthesize", synthesize)
    record, _ = _synthesize(monkeypatch, tmp_path, final_loss=0.0)
    assert record["refine_trace"] == trace[-3:]
    assert record["refine_stop"] == stop
    assert record["logic_file"]  # the synthesis ran to its end and wrote the library
