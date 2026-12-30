# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Form rows of the coverage cache are read only if they answer every form the probe asks.

``coverage.variants`` probes each form ``coverage._forms_of`` lists for a row of the matrix,
in each layout the type is served in, and a build plans its form libraries from the rows
that are ``scoped``. Cached rows that are well formed but hold no verdict for one of those
forms, in one of those layouts, are not the probe's answer for that matrix. Read as a hit,
they leave the form's library out of every later build. Such an entry is a miss, probed
again and replaced. The target is the made-up one of ``test_coverage_cache`` with a type
that is served; the last tests ask TensileLite's own forms of a real type and need the
generator. CPU only.
"""

import json

import pytest
from kintsugi.advisor.zeroshot import axes, coverage, stages

from .advisor_cases import needs_generator
from .test_axes import BF16
from .test_coverage_cache import ARCH, LABELS, fake, files, rewrite  # noqa: F401 - the fixture

# The real ones, for the last tests. The fixture ``fake`` puts stand-ins in their place.
CANDIDATES, LAYOUTS, VARIANTS = coverage.candidates, coverage.layouts, coverage.variants
SERVED, UNSERVED = LABELS  # the made-up types, the first served and the second served nowhere
# A stand-in for ``axes.forms`` lists these for a made-up type, one form in both of its
# layouts and one in NT only.
SCALE = axes.Form("UseScaleCD", "scale", {"UseScaleCD": True})
BIAS = axes.Form("UseBias=1", "epilogue", {"UseBias": 1})
LISTED = {"NN": [SCALE], "NT": [SCALE, BIAS]}
EVIDENCE = "DataTypeA=*+DataTypeB=*"  # the row a probe writes beside the forms of a type


@pytest.fixture(autouse=True)
def nothing_left(monkeypatch):
    """What an enumeration keeps in the process beside its memo is this test's alone."""
    monkeypatch.setattr(coverage, "_VARIANT_OWNERS", {})
    monkeypatch.setattr(stages, "_PRODUCED", {})


def later(monkeypatch):
    """Forget what this process enumerated, as a later process has only the cache."""
    monkeypatch.setattr(coverage, "_MATRIX", {})
    monkeypatch.setattr(coverage, "_VARIANTS", {})


def asked(rows):
    """``{(type, form name, layout)}`` of every form the probe asks of the matrix ``rows``."""
    return {
        (row["type"], form.name, layout)
        for row in rows
        for layout, listed in coverage._forms_of(row).items()
        for form in listed
    }


def answered(variant_list):
    """``{(type, form name, layout)}`` of every verdict ``variant_list`` holds."""
    return {
        (row["type"], row["variant"], layout) for row in variant_list for layout in row["layouts"]
    }


@pytest.fixture
def target(fake, monkeypatch):  # noqa: F811 - the fixture
    """The made-up target with ``SERVED`` served in the layouts of ``served`` (a test may
    change them) and the forms of ``LISTED``. The stand-in for ``coverage.variants`` answers
    every form ``coverage._forms_of`` lists for the rows it is given, as the probe does, with
    one row per form of a type and a verdict for each layout it is listed in."""
    calls, _, cache = fake
    served, excluded = {"NN", "NT"}, coverage.probe

    def probe(arch, label, layout="NN"):
        verdict = excluded(arch, label, layout)
        if label == SERVED and layout in served:
            verdict.update(status="served", served=True, reason="")
        return verdict

    def variants(arch, rows, workers=1, progress=None):
        calls["variants"] += 1
        found = {}
        for label, form, layout in sorted(asked(rows)):
            entry = found.setdefault(
                (label, form),
                {"type": label, "variant": form, "class": "c", "layouts": {}, "reasons": {}},
            )
            entry["layouts"][layout] = "scoped"
            entry["reasons"][layout] = "legal"
        return [dict(entry, status="scoped") for entry in found.values()]

    monkeypatch.setattr(coverage, "probe", probe)
    monkeypatch.setattr(coverage, "variants", variants)
    monkeypatch.setattr(axes, "forms", lambda label, layout: list(LISTED[layout]))
    return calls, cache, served


def _no_rows(record):
    record["rows"] = []


def _a_form_short(record):
    del record["rows"][0]


def _a_layout_short(record):
    row = next(row for row in record["rows"] if len(row["layouts"]) > 1)
    layout = list(row["layouts"])[-1]
    del row["layouts"][layout], row["reasons"][layout]


def _another_form_in_its_place(record):
    record["rows"][0]["variant"] += "+UseBias=2"


SHORT = [_no_rows, _a_form_short, _a_layout_short, _another_form_in_its_place]


def _without_its_last_row(record):
    del record["rows"][-1]


def edited(path, edit):
    """Apply ``edit`` to the entry at ``path``, its digest kept in step. Returns the rows it
    then holds, which are form rows of the right shape."""
    rewrite(path, edit)
    rows = coverage._decode(json.loads(path.read_text())["rows"])
    assert coverage._valid_variants(rows)
    return rows


def test_rows_that_answer_every_form_asked_are_a_hit(target, monkeypatch):
    calls, cache, _ = target
    first = coverage.variant_rows(ARCH)
    assert [(row["variant"], row["layouts"]) for row in first] == [
        ("UseBias=1", {"NT": "scoped"}),
        ("UseScaleCD", {"NN": "scoped", "NT": "scoped"}),
    ]
    assert answered(first) == asked(coverage.matrix(ARCH)) and len(files(cache, "variants")) == 1
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first and calls == {"probe": 4, "variants": 1}


@pytest.mark.parametrize("edit", SHORT)
def test_rows_short_of_a_form_asked_are_probed_again_and_replaced(target, monkeypatch, edit):
    calls, cache, _ = target
    first = coverage.variant_rows(ARCH)
    (path,) = files(cache, "variants")
    stored = path.read_text()
    short = edited(path, edit)
    assert asked(coverage.matrix(ARCH)) - answered(short)  # a form asked has no verdict
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first
    # The matrix was read from the cache; the forms were probed again and stored.
    assert calls == {"probe": 4, "variants": 2} and path.read_text() == stored
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first and calls["variants"] == 2


def test_no_rows_are_the_answer_where_no_type_is_served(target, monkeypatch):
    calls, cache, served = target
    served.clear()
    assert coverage.variant_rows(ARCH) == [] and not asked(coverage.matrix(ARCH))
    (path,) = files(cache, "variants")
    assert json.loads(path.read_text())["rows"] == []
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == [] and calls == {"probe": 4, "variants": 1}


def test_a_row_that_no_form_asked_for_does_not_make_an_entry_a_miss(target, monkeypatch):
    calls, cache, _ = target
    first = coverage.variant_rows(ARCH)
    (path,) = files(cache, "variants")
    beside = {
        "type": UNSERVED,
        "variant": EVIDENCE,
        "class": "conversion",
        "layouts": {"NN": "unreachable"},
        "reasons": {"NN": "3 storage pairs: a rule of the API"},
        "count": 3,
        "status": "unreachable",
    }
    assert edited(path, lambda record: record["rows"].append(beside)) == [*first, beside]
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == [*first, beside] and calls["variants"] == 1


def test_rows_are_complete_for_the_matrix_they_are_read_with(target, monkeypatch):
    """The forms asked are those of the matrix the process plans from when it reads the rows,
    whatever the type was served in when they were stored."""
    calls, cache, served = target
    served.discard("NT")
    narrow = coverage.variant_rows(ARCH)
    assert [(row["variant"], row["layouts"]) for row in narrow] == [
        ("UseScaleCD", {"NN": "scoped"})
    ]
    (entry,) = files(cache)
    entry.unlink()  # the next process probes the types itself, and finds NT served as well
    served.add("NT")
    later(monkeypatch)
    wide = coverage.variant_rows(ARCH)
    assert answered(wide) == asked(coverage.matrix(ARCH)) and len(answered(wide)) == 3
    assert calls == {"probe": 8, "variants": 2}


# --- TensileLite's own forms -----------------------------------------------------------------


@pytest.fixture
def generator(fake, monkeypatch):  # noqa: F811 - the fixture
    """TensileLite's table of types on the made-up target, with ``BF16`` served in NN and TN.

    Its forms are listed by ``axes.forms`` and its rows are written by the probe's own code
    (``coverage.variants``, ``_variants_of``), in this process and with a stand-in for the
    search of each form's kernel. ``calls["variants"]`` counts the types whose forms were
    probed."""
    calls, _, cache = fake

    def probe(arch, label, layout="NN"):
        calls["probe"] += 1
        verdict = {"type": label, "layout": layout, "key": coverage.candidates()[label]["key"]}
        if label == BF16 and layout in ("NN", "TN"):
            family = {"family": "mi", "matrix_instruction": [16, 16, 16, 1]}
            return dict(
                verdict,
                status="served",
                served=True,
                reason="",
                ranked_by_origami=True,
                kernel_family=family,
            )
        return dict(verdict, status="excluded", served=False, reason="rule")

    def isolated(arch, row, forms, unowned_mx, evidence=True, watch=None):
        calls["variants"] += 1
        return coverage._variants_of(arch, row, forms, unowned_mx, evidence)

    def variant(arch, row, form, layout, instruction, fixed_kernel=False):
        return "scoped", f"legal on {arch}", None

    monkeypatch.setattr(coverage, "candidates", CANDIDATES)
    monkeypatch.setattr(coverage, "layouts", LAYOUTS)
    monkeypatch.setattr(coverage, "probe", probe)
    monkeypatch.setattr(coverage, "variants", VARIANTS)
    monkeypatch.setattr(coverage, "_isolated", isolated)
    monkeypatch.setattr(coverage, "_variant", variant)
    return calls, cache


@needs_generator
def test_the_rows_a_probe_writes_answer_every_form_of_the_generator_and_are_a_hit(
    generator, monkeypatch
):
    calls, cache = generator
    first = coverage.variant_rows(ARCH)
    matrix = coverage.matrix(ARCH)
    wanted = asked(matrix)
    assert {(label, layout) for label, _, layout in wanted} == {(BF16, "NN"), (BF16, "TN")}
    assert len(wanted) > 40 and wanted <= answered(first)
    # The row beside the forms is the probe's too, and no form asks for it.
    assert [row["variant"] for row in first if "label" not in row] == [EVIDENCE]
    probes = calls["probe"]
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first
    assert calls == {"probe": probes, "variants": 1}  # read back, and nothing was probed again
    # Without the row beside the forms the entry still answers every form asked.
    (path,) = files(cache, "variants")
    edited(path, _without_its_last_row)
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first[:-1] and calls["variants"] == 1


@needs_generator
@pytest.mark.parametrize("edit", SHORT)
def test_rows_short_of_a_form_of_the_generator_are_probed_again_and_replaced(
    generator, monkeypatch, edit
):
    calls, cache = generator
    first = coverage.variant_rows(ARCH)
    (path,) = files(cache, "variants")
    stored, probes = path.read_text(), calls["probe"]
    short = edited(path, edit)
    assert asked(coverage.matrix(ARCH)) - answered(short)
    later(monkeypatch)
    assert coverage.variant_rows(ARCH) == first
    assert calls == {"probe": probes, "variants": 2} and path.read_text() == stored
