# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Two wordings of a request that must reach the MX selection of a zero-shot build. One is an
MX type word followed by "no swizzle", the other ``swizzle`` assigned as ``name=value``. CPU
fakes only."""

import pytest
from kintsugi.advisor import spec
from kintsugi.mcp import constraints, tools

from .advisor_cases import needs_generator
from .test_request_constraints import (  # noqa: F401 - server is the fixture
    ARCH,
    MIXED,
    built,
    mx_cases,
    real_gate,
    server,
)

PROPERTIES = {"mode", *tools.REQUEST_PROPERTIES, *tools.LIBRARY_PROPERTIES}
BOTH = "The description both requests and disables mx. Which setting?"


def read(description, zero_shot=True, **fields):
    """What a library request states beside its wording, each value with its type, and the
    questions it gets. ``zero_shot`` false reads it as a server with a logic tree does."""
    arguments = {"description": description, "arch": ARCH, "mode": "library", **fields}
    request = spec.from_arguments(arguments, zero_shot=zero_shot, properties=PROPERTIES)
    stated = request.constraints()
    del stated["description"]
    return {name: (type(value), value) for name, value in stated.items()}, request.questions


def switches(stated, expected):
    """The stated values of the switches ``expected`` names, and what they should be."""
    found = {name: stated.get(name) for name in expected}
    return found, {name: (bool, value) for name, value in expected.items()}


# --- a "no" between two features negates the one after it --------------------------------------


def test_an_mx_type_word_before_no_swizzle_still_asks_for_mx():
    stated, questions = read("gfx1201 library for MXFP8 no swizzle")
    assert not questions
    assert stated == {
        "arch": (str, ARCH),
        "mode": (str, "library"),
        "a_type": (str, "F8"),
        "mx": (bool, True),
        "swizzle": (bool, False),
    }
    # The same request in two clauses, with the type assigned, and with the type as a field.
    assert read("library for MXFP8, no swizzle") == (stated, [])
    assert read("library a_type=mxfp8, no swizzle") == (stated, [])
    assert read("library, no swizzle", a_type="mxfp8") == (stated, [])


@pytest.mark.parametrize("zero_shot", [True, False])
@pytest.mark.parametrize(
    "words, expected",
    [
        ("gfx1201 library for MXFP8 no swizzle", {"mx": True, "swizzle": False}),
        ("fp8 library with MX no swizzle", {"mx": True, "swizzle": False}),
        ("fp16 library with bias no gradient", {"bias": True, "gradient": False}),
        # "no longer" before a feature word is that feature's, like a bare "no".
        ("library for MXFP8 no longer swizzled", {"mx": True, "swizzle": False}),
    ],
)
def test_a_no_before_the_next_feature_does_not_disable_the_one_before_it(
    words, expected, zero_shot
):
    found, wanted = switches(read(words, zero_shot)[0], expected)
    assert found == wanted


@pytest.mark.parametrize("zero_shot", [True, False])
@pytest.mark.parametrize(
    "words, expected",
    [
        ("fp16 library, bias: no", {"bias": False}),
        ("fp16 library with gradient no.", {"gradient": False}),
        ("fp16 library, bias no", {"bias": False}),
        ("fp16 library, bias no, gradient", {"bias": False, "gradient": True}),
        # A word that only joins what follows is not a feature the "no" could negate.
        ("fp16 library with bias no on this target", {"bias": False}),
        ("fp16 library with gradient no for now", {"gradient": False}),
        ("fp16 library with bias no and gradient", {"bias": False}),
        # "no longer" and "no more" are whole negations of the feature before them.
        ("library for MXFP8, swizzle no longer allowed", {"mx": True, "swizzle": False}),
        ("fp16 library, gradient no longer used", {"gradient": False}),
        ("fp16 library, bias no more", {"bias": False}),
        # A completed negation stays one whatever follows it.
        ("library for MXFP8, swizzle no longer supported by this target", {"swizzle": False}),
        ("fp16 library, bias no longer needed here", {"bias": False}),
        # Only a feature word takes the "no" from the feature before it. Any other word
        # leaves the reading as it was.
        ("fp16 library, bias no longer necessary.", {"bias": False}),
        ("fp16 library\nbias no\ntarget gfx1201", {"bias": False}),
        ("fp16 library with bias no more than 8 kernels", {"bias": False}),
        # The "no" moves only to a feature word that follows it at once, on its own line.
        ("fp8 library - MX no - swizzle off", {"mx": False, "swizzle": False}),
        ("fp16 library, bias no longer needed\tactivation on", {"bias": False}),
        ("fp16 library\nbias no\ngradient off", {"bias": False, "gradient": False}),
        ("fp16 library, gradient off. Bias no longer backward-compatible", {"bias": False}),
        ("fp16 library with bias no fancy gradient", {"bias": False}),
        # Nor does it move across a line end or a selector that stood between the two.
        ("fp8 library, no bias no\nswizzle", {"bias": False, "swizzle": False}),
        ("fp16 library\nbias no more\ngradient off", {"bias": False, "gradient": False}),
        ("fp16 library, bias no\tarch=gfx1201\tgradient off", {"bias": False, "gradient": False}),
        ("fp16 library, turn off bias\nno gradient", {"bias": False, "gradient": False}),
        ("fp16 library, turn off bias no\rgradient", {"bias": False, "gradient": False}),
        (
            "fp16 library, turn off vector\nalpha no gradient",
            {"scale_alpha_vector": False, "gradient": False},
        ),
        (
            "fp16 library, turn off bias no vector\nalpha",
            {"bias": False, "scale_alpha_vector": False},
        ),
        ("fp8 library, no MXFP8", {"mx": False}),
        ("fp8 library without mx", {"mx": False}),
        ("fp8 library, MXFP8 off", {"mx": False}),
        ("fp8 library, mx: no", {"mx": False}),
    ],
)
def test_a_no_that_ends_its_clause_or_follows_an_assignment_still_disables(
    words, expected, zero_shot
):
    found, wanted = switches(read(words, zero_shot)[0], expected)
    assert found == wanted


@pytest.mark.parametrize(
    "words",
    [
        "fp8 library with MX, without MX",
        "library for MXFP8, no MX",
        "library for MXFP8 no swizzle, without MX",
    ],
)
def test_a_description_that_requests_and_disables_mx_is_asked_which(words):
    assert BOTH in read(words)[1]


def fp8_rows():
    """Served MX cases of the fp8 type, block scales over column-order operands in two
    layouts, and over swizzled operands."""
    from .test_mx import PRE, case, mx_row

    column = [mx_row(case(MIXED, layout, PRE, PRE)) for layout in ("TN", "NN")]
    return column, mx_row(case(MIXED, "TN", PRE, PRE, "swizzled", "swizzled"))


@needs_generator
def test_an_mx_type_word_before_no_swizzle_builds_the_scaled_column_case(
    server, monkeypatch  # noqa: F811 - the fixture
):
    (column, _), swizzled = fp8_rows()
    kept, left_out = mx_cases(column, swizzled)
    real_gate(server, monkeypatch)
    recorded = {"required": [kept], "excluded": [left_out]}
    for words in ("gfx1201 library for MXFP8 no swizzle", "gfx1201 library for MXFP8, no swizzle"):
        result = built(server, [MIXED], description=words)
        stated = result["scope"]["constraints"]
        assert stated["mx"] is True and stated["swizzle"] is False and stated["a_type"] == "F8"
        # The scaled case in column order, beside the base libraries; the swizzled one is out.
        assert [row["mx"] for row in result["mx_libraries"]] == [kept]
        assert result["scope"]["mx_cases"] == result["effective_request"]["mx_cases"] == recorded
        assert result["verdict"] == {"status": "checks_passed", "reasons": []}, result["verdict"]
        assert result["coverage"]["mx"]["covered"] == [kept]
        assert result["coverage"]["mx"]["excluded_by_scope"] == [left_out]
        server.jobs.jobs.clear()


# --- swizzle assigned in a description ---------------------------------------------------------


@pytest.mark.parametrize(
    "assigned, prose, value",
    [
        ("swizzle=false", "no swizzle", False),
        ("swizzle=off", "without swizzle", False),
        ("Swizzle = No", "no swizzle", False),
        ("swizzle: false", "no swizzle", False),
        ("swizzle=true", "swizzled", True),
        ("swizzle=on", "swizzled", True),
        ("swizzle: true", "swizzled", True),
    ],
)
def test_swizzle_assigned_in_a_description_is_the_boolean_the_prose_states(assigned, prose, value):
    stated, questions = read(f"fp8 library {assigned}")
    assert not questions and stated.get("swizzle") == (bool, value)
    assert read(f"fp8 library, {prose}") == (stated, [])


@pytest.mark.parametrize(
    "assigned, prose, value",
    [
        ("A/B swizzle: true", "A/B swizzled", True),
        ("swizzle=true for A and B", "swizzled A and B", True),
        ("A/B swizzle: false", "A/B swizzle off", False),
    ],
)
def test_an_assigned_swizzle_keeps_the_operands_the_description_names(assigned, prose, value):
    stated, questions = read(f"fp8 library, {assigned}")
    found, wanted = switches(stated, {"swizzle_a": value, "swizzle_b": value})
    assert not questions and found == wanted and "swizzle" not in stated
    assert read(f"fp8 library, {prose}") == (stated, [])


def test_a_swizzle_flag_outside_a_zero_shot_request_is_no_field():
    # Only a zero-shot request has the field. Elsewhere the flag is an unknown option, taken
    # out of the text like any other.
    stated, _ = read("fp8 library --swizzle no GPU access", zero_shot=False)
    assert "swizzle" not in stated and "swizzle_a" not in stated, stated


def test_swizzle_after_a_colon_is_read_as_the_sentence_it_is():
    # "name: words" is prose, so its negations and its operands are the English reader's.
    stated, questions = read("fp8 library, swizzle: not needed.")
    assert not questions and switches(stated, {"swizzle": False}) == (
        {"swizzle": (bool, False)},
        {"swizzle": (bool, False)},
    )
    stated, questions = read("fp8 library, apply (swizzle: true) to both A and B.")
    found, wanted = switches(stated, {"swizzle_a": True, "swizzle_b": True})
    assert not questions and found == wanted and "swizzle" not in stated


def test_an_assigned_swizzle_reads_the_operands_of_its_own_clause():
    # "A and B" in another sentence does not make the assignment one of both operands.
    words = "fp8 library for inputs A and B. swizzle=true for A only, swizzle_b=false"
    stated, questions = read(words)
    found, wanted = switches(stated, {"swizzle": True, "swizzle_b": False})
    assert not questions and found == wanted and "swizzle_a" not in stated
    # The value's own closing punctuation ends its clause.
    for words in (
        "fp8 library, swizzle_b=false, swizzle=true. A and B are inputs.",
        "fp8 library (swizzle_b=false, swizzle=true) for inputs A and B",
    ):
        assert read(words) == (stated, []), words


@pytest.mark.parametrize("other", ["mx", "bias"])
@pytest.mark.parametrize(
    "words, value", [("--{}", True), ("--{} false", True), ("--{}=false", False)]
)
def test_a_swizzle_flag_reads_as_the_other_boolean_flags_do(words, value, other):
    # A flag states true and takes no value, as a hipblaslt-bench switch takes none, so a
    # word after it is not read. An assignment gives the value.
    for name in (other, "swizzle"):
        stated, questions = read("fp8 library " + words.format(name))
        assert not questions and stated.get(name) == (bool, value), name


def test_a_swizzle_value_that_is_no_boolean_word_is_asked_about_as_one_of_mx_is():
    for name in ("mx", "swizzle"):
        stated, questions = read(f"fp8 library {name}=maybe")
        assert name not in stated, stated
        asked = [question.split(". ")[0] for question in questions]
        assert asked == [f"Could not read {name}=maybe in the description"]


@pytest.mark.parametrize(
    "name, on, off",
    [
        ("mx", {"MXBlockA": 32, "MXBlockB": 0}, {"MXBlockA": 0, "MXBlockB": 0}),
        (
            "swizzle",
            {"SwizzleTensorA": False, "SwizzleTensorB": True},
            {"SwizzleTensorA": False, "SwizzleTensorB": False},
        ),
    ],
)
def test_a_boolean_word_for_mx_or_swizzle_holds_what_its_boolean_holds(name, on, off):
    held = constraints._holds
    assert held(name, True, on, None) and held(name, False, off, None)
    assert not held(name, True, off, None) and not held(name, False, on, None)
    for word, value in spec.BOOLEANS.items():
        for fields in (on, off):
            assert held(name, word.upper(), fields, None) is held(name, value, fields, None), word
    assert not held(name, "maybe", on, None) and not held(name, "maybe", off, None)


def chosen(result):
    """What a build selected (its types, base libraries, MX libraries, MX scope and fields)."""
    stated = dict(result["scope"]["constraints"])
    del stated["description"]
    return {
        "types": result["scope"]["types"],
        "libraries": sorted((lib["type"], lib["layout"]) for lib in result["libraries"]),
        "mx_libraries": sorted(row["mx"] for row in result["mx_libraries"]),
        "mx_cases": result["scope"]["mx_cases"],
        "constraints": stated,
    }


@needs_generator
@pytest.mark.parametrize(
    "word, prose, value", [("false", "no swizzle", False), ("true", "swizzled", True)]
)
def test_swizzle_assigned_in_a_description_selects_and_builds_as_the_prose_does(
    server, word, prose, value  # noqa: F811 - the fixture
):
    column, swizzled = fp8_rows()
    *plain, other = mx_cases(*column, swizzled)
    kept, left_out = ([other], sorted(plain)) if value else (sorted(plain), [other])
    assigned = built(server, [MIXED], description=f"fp8 library swizzle={word}")
    server.jobs.jobs.clear()
    spoken = built(server, [MIXED], description=f"fp8 library, {prose}")
    assert assigned["scope"]["constraints"]["swizzle"] is value
    assert chosen(assigned) == chosen(spoken)
    assert assigned["scope"]["mx_cases"] == {"required": kept, "excluded": left_out}
    assert sorted(row["mx"] for row in assigned["mx_libraries"]) == kept
