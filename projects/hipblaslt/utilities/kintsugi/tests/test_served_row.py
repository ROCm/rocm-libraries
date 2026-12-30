# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""For a type served in another layout than NN, its matrix row says how it is served, to the
request preview, the build, the form probes and the cache. The verdicts have the shapes the
probes return; CPU fakes only."""

import pytest
from kintsugi.advisor.zeroshot import axes, coverage, shapes

from . import zeroshot_fakes as fakes

ARCH = "gfx1201"
LAYOUTS = coverage.LAYOUTS
BF16, FP16, FP32 = "bf16->bf16/f32", "f16->f16/f32", "f32->f32/f32"
TABLE = {
    label: {
        "key": [char, char, char, "S"],
        "fields": dict(DataType=char, DestDataType=char, ComputeDataType="S"),
    }
    for label, char in ((BF16, "B"), (FP16, "H"), (FP32, "S"))
}
OWN, OTHER = [16, 16, 32, 1], [32, 32, 16, 1]  # matrix instructions
# What a row sets beside the details of the verdict it is made from.
SUMMARY = ("layout", "status", "served", "reason", "layouts")
SEVERITY = ("error", "inconclusive", "gap", "served", "excluded")  # most severe first
EVERY = {"description": "library", "arch": ARCH, "all_types": True}


def verdict(label, layout, status, reason, **extra):
    """A verdict as ``coverage.probe`` and ``mx.base_probe`` return one."""
    found = {"type": label, "layout": layout, "key": TABLE[label]["key"]}
    return dict(found, status=status, served=status == "served", reason=reason, **extra)


def kernel(layout, instruction):
    """What a probe records of the kernel it would synthesize in ``layout``."""
    return dict(
        problem_type=f"Cijk_{layout}",
        epilogue=True,
        notes=[],
        kernel_family={"family": "mi" if instruction else "mac", "matrix_instruction": instruction},
        legal_matrix_instruction=instruction,
    )


def mi(label, layout):
    return verdict(label, layout, "served", "", ranked_by_origami=True, **kernel(layout, OWN))


def mac(label, layout):
    why = "no matrix instruction that Origami models for this type; MAC kernels"
    return verdict(label, layout, "served", why, ranked_by_origami=False, **kernel(layout, None))


def inherited(nn, layout):
    """NN's verdict for another layout, as ``coverage._same_kernel`` hands it out."""
    return dict(nn, layout=layout, reason=nn["reason"] or f"NN's {OWN} assembles in {layout}")


# A layout that is not served, by the verdict a probe gives it.
NOT_SERVED = {
    # from mx.base_probe, where the generator rules this layout out and not the others
    "excluded": lambda label, layout: verdict(
        label, layout, "excluded", f"no kernel in {layout}", api="", stage="generation"
    ),
    # from coverage.probe, where a kernel assembles and synthesis fails
    "gap": lambda label, layout: verdict(
        label, layout, "gap", f"not synthesized in {layout}", legal_matrix_instruction=OTHER
    ),
    # ... or takes an instruction that does not assemble, and the gap carries what it tried
    "gap with a kernel": lambda label, layout: verdict(
        label, layout, "gap", f"{OTHER} does not assemble in {layout}", **kernel(layout, OTHER)
    ),
    "inconclusive": lambda label, layout: verdict(
        label,
        layout,
        "inconclusive",
        f"nothing assembled in {layout}",
        refusals={str(OTHER): ("inconclusive", "?")},
    ),
    "error": lambda label, layout: verdict(
        label, layout, "error", "toolchain: the assembler could not run"
    ),
}


def outside_nn(label, kind, served):
    """The verdicts of a type that is not served in NN and NT, and is in TN and TT."""
    other = NOT_SERVED[kind]
    return {
        "NN": other(label, "NN"),
        "NT": other(label, "NT"),
        "TN": served(label, "TN"),
        "TT": served(label, "TT"),
    }


def layout_verdicts(verdicts):
    """What a row keeps of each layout."""
    return {
        layout: {key: v[key] for key in ("status", "reason", "ranked_by_origami") if key in v}
        for layout, v in verdicts.items()
    }


# --- the row ---------------------------------------------------------------------------------


@pytest.mark.parametrize("served", [mi, mac])
@pytest.mark.parametrize("kind", NOT_SERVED)
def test_a_row_served_outside_nn_has_the_details_of_its_first_served_layout(kind, served):
    verdicts = outside_nn(FP16, kind, served)
    nn, first = verdicts["NN"], verdicts["TN"]
    row = coverage._row(FP16, verdicts)
    # The summary of any row is the most severe status with its first reason, served by any layout.
    worst = first if kind == "excluded" else nn
    assert (row["status"], row["reason"]) == (worst["status"], worst["reason"])
    assert row["served"] is True and row["layout"] is None
    assert row["layouts"] == layout_verdicts(verdicts)
    # The details say how the type is served. Every one is TN's, none is NN's.
    assert row.get("ranked_by_origami") is first["ranked_by_origami"]
    assert row.get("kernel_family") == first["kernel_family"]
    details = {key: value for key, value in row.items() if key not in SUMMARY}
    assert details == {key: value for key, value in first.items() if key not in SUMMARY}


def _nn_everywhere():
    nn = mi(BF16, "NN")
    return {"NN": nn, **{layout: inherited(nn, layout) for layout in LAYOUTS[1:]}}


def _excluded_everywhere():
    refusals = {str(OTHER): ("isa", "invalid instruction"), "MAC": ("tensilelite", "no")}
    nn = verdict(BF16, "NN", "excluded", "a rule", refusals=refusals, layout_independent=True)
    return {"NN": nn, **{layout: dict(nn, layout=layout) for layout in LAYOUTS[1:]}}


UNCHANGED = {
    "NN's kernel in every layout": _nn_everywhere,
    "served in NN alone": lambda: {
        "NN": mi(BF16, "NN"),
        **{layout: NOT_SERVED["gap"](BF16, layout) for layout in LAYOUTS[1:]},
    },
    "a matrix instruction in NN, MAC outside it": lambda: {
        "NN": mi(BF16, "NN"),
        "NT": mac(BF16, "NT"),
        "TN": NOT_SERVED["error"](BF16, "TN"),
        "TT": NOT_SERVED["excluded"](BF16, "TT"),
    },
    "MAC in every served layout": lambda: {
        "NN": mac(BF16, "NN"),
        "NT": inherited(mac(BF16, "NN"), "NT"),
        "TN": mac(BF16, "TN"),
        "TT": NOT_SERVED["gap"](BF16, "TT"),
    },
    "excluded in every layout": _excluded_everywhere,
    "served in no layout": lambda: {
        "NN": NOT_SERVED["gap with a kernel"](BF16, "NN"),
        "NT": NOT_SERVED["inconclusive"](BF16, "NT"),
        "TN": NOT_SERVED["gap"](BF16, "TN"),
        "TT": NOT_SERVED["excluded"](BF16, "TT"),
    },
}


@pytest.mark.parametrize("case", UNCHANGED)
def test_a_row_is_nn_s_verdict_with_the_summary_where_no_later_layout_adds_an_instruction(case):
    verdicts = UNCHANGED[case]()
    statuses = [v["status"] for v in verdicts.values()]
    status = min(statuses, key=SEVERITY.index)
    expected = dict(
        verdicts["NN"],
        layout=None,
        status=status,
        served="served" in statuses,
        reason=next(v["reason"] for v in verdicts.values() if v["status"] == status),
        layouts=layout_verdicts(verdicts),
    )
    row = coverage._row(BF16, verdicts)
    assert row == expected and repr(row) == repr(expected)  # key by key, in NN's order


# --- its readers -----------------------------------------------------------------------------


def test_the_forms_of_a_type_served_outside_nn_are_tried_with_its_served_instruction(monkeypatch):
    tried = []

    def variant(arch, row, form, layout, instruction, fixed_kernel=False):
        tried.append((row["type"], layout, instruction))
        return "scoped", "legal", None

    monkeypatch.setattr(coverage, "_variant", variant)
    form = axes.Form("UseScaleCD", "scale", {"UseScaleCD": True})
    for label, served, instruction in ((FP16, mi, OWN), (FP32, mac, None)):
        # NN's gap names an instruction that does not assemble, not the one the type is served with.
        row = coverage._row(label, outside_nn(label, "gap with a kernel", served))
        forms = {layout: [form] for layout, v in row["layouts"].items() if v["status"] == "served"}
        found = coverage._variants_of(ARCH, row, forms, evidence=False)
        assert [entry["layouts"] for entry in found] == [{"TN": "scoped", "TT": "scoped"}]
        assert tried == [(label, "TN", instruction), (label, "TT", instruction)]
        tried.clear()


@pytest.mark.parametrize("kind", NOT_SERVED)
def test_discovery_gives_a_row_served_outside_nn_and_the_cache_returns_it(
    tmp_path, monkeypatch, kind
):
    verdicts, probes = outside_nn(FP16, kind, mi), []

    def probe(arch, label, layout="NN"):
        probes.append(layout)
        return verdicts[layout]

    monkeypatch.setattr(coverage, "candidates", lambda: {FP16: TABLE[FP16]})
    monkeypatch.setattr(coverage, "preflight", lambda arch: None)
    monkeypatch.setattr(coverage, "probe", probe)
    for part in ("toolchain", "generator", "source", "scorer", "profile"):
        monkeypatch.setattr(coverage, f"{part}_digest", lambda *arch: "digest")
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "CACHE_DIR", None)
    monkeypatch.setattr(coverage, "_CACHE_DIR_SET", False)
    coverage.set_cache_dir(tmp_path / "cache")
    first = coverage.matrix(ARCH)
    assert first == [coverage._row(FP16, verdicts)] and probes == list(LAYOUTS)
    assert first[0].get("ranked_by_origami") is True
    assert first[0].get("kernel_family") == verdicts["TN"]["kernel_family"]
    monkeypatch.setattr(coverage, "_MATRIX", {})
    again = coverage.matrix(ARCH)
    assert again == first and repr(again) == repr(first)  # tuples and key order survive
    # A hit leaves one record, and no probe ran again.
    assert len(list((tmp_path / "cache").glob("matrix-*.json"))) == 1 and probes == list(LAYOUTS)


# --- the request preview and the build -------------------------------------------------------


def matrix_verdicts():
    """BF16 is served in every layout; FP16 and FP32 in TN and TT only, FP32 by MAC kernels."""
    return {
        BF16: _nn_everywhere(),
        FP16: outside_nn(FP16, "excluded", mi),
        FP32: outside_nn(FP32, "gap", mac),
    }


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A library-free server under a session guard and on the fake pool; its matrix holds the
    rows of ``matrix_verdicts``."""
    fakes.install(monkeypatch, labels=TABLE, arch=ARCH)
    monkeypatch.setattr(coverage, "candidates", lambda: TABLE)
    rows = [coverage._row(label, found) for label, found in matrix_verdicts().items()]
    monkeypatch.setattr(coverage, "_MATRIX", {ARCH: rows})
    domain = shapes.domain

    def sampled(arch, label, **options):
        # A request asks by label; a worker asks by types and keeps its own domain.
        if isinstance(label, str):
            return {"box": {"batch": [1, 16]}}
        return domain(arch, label, **options)

    monkeypatch.setattr(shapes, "domain", sampled)
    with fakes.session(tmp_path):
        yield fakes.server(tmp_path)


def _parse(server, **arguments):
    return server.handlers.call("kintsugi_parse_request", dict(arguments, mode="library"))


def _build(server, **arguments):
    return server.handlers.call("kintsugi_build_library", dict(arguments, wait_seconds=60))


def test_the_preview_answers_for_types_served_outside_nn(server):
    parsed = _parse(server, **EVERY)
    assert parsed["ready"] and parsed["next_tool"] == "kintsugi_build_library", parsed
    types = parsed["data_types"]
    assert types["served"] == [BF16, FP16, FP32] and types["not_served"] == []
    assert types["not_ranked_by_origami"] == [FP32]  # its served layouts take MAC kernels
    assert parsed["effective_request"]["types"] == [BF16, FP16, FP32]
    for stated, label, unscoreable in (("fp16", FP16, []), ("fp32", FP32, [FP32])):
        one = _parse(server, description="library", arch=ARCH, a_type=stated)
        assert one["ready"] and one["data_types"]["served"] == [label], one
        assert one["data_types"]["not_ranked_by_origami"] == unscoreable


def test_the_build_writes_the_served_layouts_of_types_served_outside_nn(server):
    def built(**arguments):
        job = _build(server, **arguments)
        assert job["state"] == "succeeded", job
        libraries = job["result"]["libraries"]
        assert all(library["outcome"] == "built" for library in libraries), libraries
        return job["result"], [(library["type"], library["layout"]) for library in libraries]

    result, pairs = built(**EVERY)
    assert pairs == [
        (label, layout)
        for label, found in matrix_verdicts().items()
        for layout, v in found.items()
        if v["served"]
    ]
    assert len(pairs) == 8 and result["effective_request"]["types"] == [BF16, FP16, FP32]
    _, pairs = built(description="library", arch=ARCH, a_type="fp16")
    assert pairs == [(FP16, "TN"), (FP16, "TT")]


# --- served layouts that differ in mode ------------------------------------------------------

# NN fails, so NT and TN are probed on their own. Each case gives NT's kernel, TN's kernel and
# the layout whose details the row takes.
MODES = {
    "MAC, then a matrix instruction": (mac, mi, "TN"),
    "a matrix instruction, then MAC": (mi, mac, "NT"),
    "MAC alone": (mac, mac, "NT"),
}


def modes(label, case):
    nt, tn, _ = MODES[case]
    return {
        "NN": NOT_SERVED["error"](label, "NN"),
        "NT": nt(label, "NT"),
        "TN": tn(label, "TN"),
        "TT": NOT_SERVED["gap"](label, "TT"),
    }


# NN is served by MAC kernels, which do not assemble in NT, so its own probe finds a matrix
# instruction.
NN_MAC = "MAC in NN, then a matrix instruction"
MIXED = [*MODES, NN_MAC]


def mixed(label, case):
    """The verdicts of a case of ``MIXED`` and the layout whose details the row takes."""
    if case != NN_MAC:
        return modes(label, case), MODES[case][2]
    verdicts = {
        "NN": mac(label, "NN"),
        "NT": mi(label, "NT"),
        "TN": NOT_SERVED["error"](label, "TN"),
        "TT": NOT_SERVED["excluded"](label, "TT"),
    }
    return verdicts, "NT"


@pytest.mark.parametrize("case", MIXED)
def test_a_row_has_the_matrix_instruction_a_served_layout_uses(case):
    verdicts, source = mixed(FP32, case)
    source, scored = verdicts[source], case != "MAC alone"
    row = coverage._row(FP32, verdicts)
    assert row.get("ranked_by_origami") is scored
    assert row["kernel_family"]["matrix_instruction"] == (OWN if scored else None)
    details = {key: value for key, value in row.items() if key not in SUMMARY}
    assert details == {key: value for key, value in source.items() if key not in SUMMARY}
    # The summary and each layout's own verdict are those of any row.
    assert (row["status"], row["served"], row["layout"]) == ("error", True, None)
    assert row["reason"] == next(v["reason"] for v in verdicts.values() if v["status"] == "error")
    assert row["layouts"] == layout_verdicts(verdicts)


@pytest.mark.parametrize("case", MIXED)
def test_the_forms_of_every_served_layout_are_tried_with_that_instruction(monkeypatch, case):
    tried = []

    def variant(arch, row, form, layout, instruction, fixed_kernel=False):
        tried.append((layout, instruction))
        return "scoped", "legal", None

    monkeypatch.setattr(coverage, "_variant", variant)
    verdicts, _ = mixed(FP32, case)
    row = coverage._row(FP32, verdicts)
    form = axes.Form("UseScaleCD", "scale", {"UseScaleCD": True})
    forms = {layout: [form] for layout, v in row["layouts"].items() if v["status"] == "served"}
    coverage._variants_of(ARCH, row, forms, evidence=False)
    instruction = None if case == "MAC alone" else OWN
    served = ("NN", "NT") if case == NN_MAC else ("NT", "TN")
    assert tried == [(layout, instruction) for layout in served]


@pytest.mark.parametrize("case", MIXED)
def test_the_preview_lists_a_type_with_a_served_layout_origami_does_not_score(server, case):
    coverage._MATRIX[ARCH][-1] = coverage._row(FP32, mixed(FP32, case)[0])
    types = _parse(server, **EVERY)["data_types"]
    assert types["served"] == [BF16, FP16, FP32] and types["not_ranked_by_origami"] == [FP32]


def test_the_preview_lists_a_type_served_in_nn_with_such_a_layout(server):
    # NN's matrix instruction does not assemble in TT, whose own probe finds MAC kernels.
    verdicts = dict(_nn_everywhere(), TT=mac(BF16, "TT"))
    coverage._MATRIX[ARCH][0] = coverage._row(BF16, verdicts)
    types = _parse(server, **EVERY)["data_types"]
    assert types["served"] == [BF16, FP16, FP32]
    assert types["not_ranked_by_origami"] == [BF16, FP32]


def _mac_everywhere():
    nn = mac(FP32, "NN")
    return {"NN": nn, **{layout: inherited(nn, layout) for layout in LAYOUTS[1:]}}


# Rows whose served layouts all have the row's flag, or carry none (the fakes' rows).
AGREEING = {
    "NN's verdict in every layout": lambda: [
        coverage._row(BF16, _nn_everywhere()),
        coverage._row(FP32, _mac_everywhere()),
    ],
    "no flag in the layout verdicts": lambda: [
        fakes.row(BF16),
        dict(fakes.row(FP32), ranked_by_origami=False),
    ],
}


@pytest.mark.parametrize("case", AGREEING)
def test_the_preview_follows_the_row_s_flag_where_the_served_layouts_agree(server, case):
    rows = AGREEING[case]()
    coverage._MATRIX[ARCH][:] = rows
    types = _parse(server, **EVERY)["data_types"]
    assert types["served"] == [BF16, FP32]
    # The types whose row is not Origami-scoreable.
    unranked = [r["type"] for r in rows if not r["ranked_by_origami"]]
    assert types["not_ranked_by_origami"] == unranked == [FP32]
