# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Form rows that hold a tool failure are not kept in the coverage cache.

A form whose probe could not run its assembler, or whose probe process died, is ``unresolved``
like one whose search found no kernel, and a build plans only the forms that are ``scoped``.
Read from the cache, such a row would withhold the form from every later build, so the next
process probes again. The probes are the stand-ins of ``test_coverage_cache``. CPU only.
"""

import pytest
from kintsugi.advisor.zeroshot import axes, coverage, discovery, oracle

from .advisor_cases import needs_generator
from .test_axes import BF16, probed
from .test_coverage_cache import ARCH, LABELS, fake, files  # noqa: F401 - fake is the fixture

COULD_NOT_RUN = "toolchain: the assembler could not run: launcher died"  # as ``_variant`` says it


def forms(calls, said):
    """A stand-in for ``coverage.variants`` with one form per type, ``unresolved`` with the
    reason ``said["why"]`` while there is one, and ``scoped`` once the tool answers."""

    def variants(arch, rows):
        calls["variants"] += 1
        status = "unresolved" if said["why"] else "scoped"
        return [
            {
                "type": row["type"],
                "variant": "v",
                "class": "c",
                "layouts": {"NN": status},
                "reasons": {"NN": said["why"] or "legal"},
                "status": status,
            }
            for row in rows
        ]

    return variants


@pytest.mark.parametrize("why", [COULD_NOT_RUN, coverage._DIED], ids=["assembler", "died"])
def test_form_rows_with_a_tool_failure_are_probed_again_by_the_next_process(
    fake, monkeypatch, why  # noqa: F811 - the fixture
):
    calls, _, cache = fake
    said = {"why": why}
    monkeypatch.setattr(coverage, "variants", forms(calls, said))

    def later():  # as the next process asks
        monkeypatch.setattr(coverage, "_VARIANTS", {})
        return coverage.variant_rows(ARCH)

    failed = coverage.variant_rows(ARCH)
    assert [row["status"] for row in failed] == ["unresolved"] * len(LABELS)
    # The matrix, which holds no failure, is kept; the form rows are not.
    assert len(files(cache)) == 1 and not files(cache, "variants")
    assert later() == failed and calls["variants"] == 2 and not files(cache, "variants")
    said["why"] = None  # the tool answers
    rows = later()
    assert [row["status"] for row in rows] == ["scoped"] * len(LABELS)
    assert calls["variants"] == 3 and len(files(cache, "variants")) == 1
    assert later() == rows and calls["variants"] == 3  # a fact about the target, so a hit
    assert calls["probe"] == 4  # the matrix was probed once, and read since


def test_form_rows_of_a_search_that_found_no_kernel_are_kept_as_before(
    fake, monkeypatch  # noqa: F811 - the fixture
):
    calls, _, cache = fake
    monkeypatch.setattr(coverage, "variants", forms(calls, {"why": "no kernel assembled"}))
    first = coverage.variant_rows(ARCH)
    assert [row["status"] for row in first] == ["unresolved"] * len(LABELS)
    assert len(files(cache, "variants")) == 1
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    assert coverage.variant_rows(ARCH) == first and calls["variants"] == 1


# --- what counts as a tool failure -----------------------------------------------------------


def test_a_matrix_holds_a_tool_failure_where_a_layout_verdict_is_an_error():
    def row(**statuses):
        return {"layouts": {name: {"status": status} for name, status in statuses.items()}}

    assert not coverage._tool_failure("matrix", [])
    assert not coverage._tool_failure(
        "matrix", [row(NN="served", NT="gap"), row(NN="excluded", NT="inconclusive")]
    )
    assert coverage._tool_failure("matrix", [row(NN="served", NT="served"), row(NN="error")])


def test_form_rows_hold_a_tool_failure_by_the_reason_of_a_layout():
    def row(**reasons):
        return {"layouts": dict.fromkeys(reasons, "unresolved"), "reasons": reasons}

    assert not coverage._tool_failure("variants", [])
    assert not coverage._tool_failure("variants", [row(NN="no kernel assembled", TN="legal")])
    assert coverage._tool_failure("variants", [row(NN="legal"), row(NN="legal", TN=COULD_NOT_RUN)])
    assert coverage._tool_failure("variants", [row(TN=coverage._DIED)])
    # The built-in MX probe adds a note to its reason.
    assert coverage._tool_failure("variants", [row(TN=f"{COULD_NOT_RUN}; evidence only")])
    # A reason that only mentions the words is that of a search.
    assert not coverage._tool_failure("variants", [row(NN=f"refused, not a {COULD_NOT_RUN}")])


def test_the_rows_of_a_probe_process_that_died_hold_a_tool_failure(monkeypatch):
    def died(*arguments, **options):
        raise coverage.ProbeDied("the probe process died")

    monkeypatch.setattr(discovery, "each", died)
    form = axes.Form("UseE", "scale", {"UseE": True})
    rows = coverage._isolated(ARCH, {"type": "a->a/a"}, {"NN": [form]}, False)
    assert [row["reasons"] for row in rows] == [{"NN": coverage._DIED}]
    assert coverage._tool_failure("variants", rows)


@needs_generator
def test_the_rows_of_an_assembler_that_could_not_run_hold_a_tool_failure():
    """The reason is the one the probe of a form writes (``coverage._variant``)."""

    def launcher_died(self, certificate):
        raise oracle.ToolError("the assembler could not run: launcher died")

    form = {"FusedA2A=GemmA2A"}
    found = probed("gfx942", BF16, [16, 16, 16, 1], ("TN",), form)
    assert not coverage._tool_failure("variants", list(found.values()))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(oracle.Oracle, "assembles", launcher_died)
        found = probed("gfx942", BF16, [16, 16, 16, 1], ("TN",), form)
    assert found["FusedA2A=GemmA2A"]["reasons"] == {"TN": COULD_NOT_RUN}
    assert coverage._tool_failure("variants", list(found.values()))
