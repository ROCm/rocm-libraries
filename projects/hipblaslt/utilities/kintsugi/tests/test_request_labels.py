# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A zero-shot request that names a problem type by its label gets that type or a question,
never another type. That holds in a description (``f8xb8->f16/f32``) and in the four type
fields in the label's own words. The labels are those of TensileLite's typed-GEMM table as
``coverage.candidates`` writes them; the server's matrix is a CPU fake that serves them all."""

import re

import pytest
from kintsugi.advisor import spec
from kintsugi.advisor.zeroshot import coverage, shapes

from . import zeroshot_fakes as fakes
from .advisor_cases import needs_generator

pytestmark = needs_generator  # the labels are TensileLite's table

ARCH = "gfx1201"  # a name a request can state; nothing here asks the toolchain about it
INSTRUCTION = [16, 16, 4, 1]
# Labels whose input words (b8, f8xb8, b8xf8) are no words of a sentence, so only a label
# reader keeps them from being read as fp32.
MISREAD = ("b8->f32/f32", "f8xb8->f32/f32", "b8xf8->f32/f32")
OCP, FNUZ, TF32 = "f8->bf16/f32", "f8n->bf16/f32", "f32->f32/xf32"


def sentence(label):
    return f"Build an Origami library for {ARCH} for the problem type {label}."


def stated(label):
    """The four types a request states for a label, which are its typed-GEMM key with TF32
    math as the ``X`` input type."""
    a, b, d, compute, *math = coverage.candidates()[label]["key"]
    return ("X", "X", d, compute) if math else (a, b, d, compute)


def read(**arguments):
    return spec.from_arguments({"mode": "library", **arguments}, zero_shot=True)


def types_of(request):
    return (request.spec.a, request.spec.b, request.spec.d, request.spec.compute)


def verdict(label, layout):
    """A served verdict as ``coverage.probe`` returns one."""
    return dict(
        type=label,
        layout=layout,
        key=coverage.candidates()[label]["key"],
        status="served",
        served=True,
        reason="",
        ranked_by_origami=True,
        problem_type=f"Cijk_{layout}",
        epilogue=True,
        notes=[],
        kernel_family={"mode": "mi", "matrix_instruction": INSTRUCTION},
        legal_matrix_instruction=INSTRUCTION,
    )


@pytest.fixture
def server(tmp_path, monkeypatch):
    """A library-free server under a session guard whose matrix serves every candidate in
    every layout, on a target that computes the OCP 8-bit floats."""
    fakes.install(monkeypatch, labels=(), arch=ARCH)
    rows = [
        coverage._row(label, {layout: verdict(label, layout) for layout in coverage.layouts(label)})
        for label in coverage.candidates()
    ]
    monkeypatch.setattr(coverage, "_MATRIX", {ARCH: rows})
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"OCP"}))
    domain = shapes.domain

    def sampled(arch, label, **options):
        # A request asks by label; a worker asks by types and keeps its own domain.
        if isinstance(label, str):
            return {"box": {"batch": [1, 16]}}
        return domain(arch, label, **options)

    monkeypatch.setattr(shapes, "domain", sampled)
    with fakes.session(tmp_path):
        yield fakes.server(tmp_path)


def parse(server, **arguments):
    return server.handlers.call("kintsugi_parse_request", dict(arguments, mode="library"))


def served(parsed):
    return (parsed.get("data_types") or {}).get("served", [])


# --- the description ---------------------------------------------------------------------------


def test_a_label_in_a_description_states_its_four_types():
    labels = list(coverage.candidates())
    assert set(MISREAD) <= set(labels) and len(labels) > 100
    for label in labels:
        request = read(description=sentence(label))
        assert types_of(request) == stated(label), label
        assert request.questions == [] and request.label == label, (label, request.questions)
    # TF32 math is the label's compute word and the request's input type.
    assert stated(TF32) == ("X", "X", "S", "S")
    # In capitals, with other words around it or with blanks around its arrow, it is the
    # same label.
    shouted, spaced = "LIBRARY, TYPE F8XB8->F16/F32, please", "library f8xb8 -> f16/f32"
    for text in (f"{ARCH} {shouted}", f"{ARCH} {spaced}"):
        request = read(description=text)
        assert types_of(request) == ("F8", "B8", "H", "S") and request.questions == [], text


def test_a_request_for_a_label_previews_that_label(server):
    for label in coverage.candidates():
        parsed = parse(server, description=sentence(label))
        assert parsed["ready"] and served(parsed) == [label], (label, parsed.get("questions"))
        assert parsed["next_tool"] == "kintsugi_build_library"


@pytest.mark.parametrize("label", MISREAD)
def test_the_labels_once_read_as_fp32_are_read_as_themselves(server, label):
    parsed = parse(server, description=sentence(label))
    assert parsed["ready"] and served(parsed) == [label] != ["f32->f32/f32"]
    assert parsed["effective_request"]["types"] == [label]


@pytest.mark.parametrize(
    "word,unread",
    [
        ("b9->f32/f32", "b9->f32/f32"),  # a misspelled type
        ("fp8->bf16/fp32", "fp8->bf16/fp32"),  # the names of a sentence in the shape of a label
        ("f8->bf16/f64", "f8->bf16/f64"),  # type words, and no row of the table
        ("f8->bf16/f32->f32/f32", "->f32/f32"),  # a label, and a second arrow on it
        ("b8->/f32", "b8->/f32"),  # no output
        ("->f32/f32", "->f32/f32"),  # no input
        ("b8->", "b8->"),  # an arrow and nothing after it
        ("b9-> f32/f32", "b9->"),  # a blank on one side only
    ],
)
def test_a_word_with_an_arrow_that_is_no_label_is_asked_about(server, word, unread):
    assert word not in coverage.candidates()
    request = read(description=sentence(word))
    # None of the type words it joins is read on its own.
    assert types_of(request) == (None, None, None, None) and request.label is None
    asked = [q for q in request.questions if "Kintsugi cannot read" in q]
    assert len(asked) == 1 and f"read {unread} as a problem type" in asked[0], request.questions
    parsed = parse(server, description=sentence(word))
    assert not parsed["ready"] and served(parsed) == [] and parsed["next_tool"] is None


def test_an_arrow_between_blanks_that_joins_no_label_is_left_to_the_sentence():
    request = read(description=f"library for {ARCH}: bf16 inputs -> fp32 output")
    assert (request.spec.a, request.spec.d, request.label) == ("B", "S", None)
    assert request.questions == []


def test_a_type_beside_a_label_must_agree_with_it(server):
    agreeing = f"{sentence(OCP)} That is fp8 inputs, bf16 output and fp32 accumulation."
    request = read(description=agreeing)
    assert types_of(request) == stated(OCP) and request.questions == []
    assert served(parse(server, description=agreeing)) == [OCP]
    for label, clause, name in (
        (OCP, "with fp16 output", "d_type"),
        (OCP, "with bf8 inputs", "a_type"),
        (OCP, "with fp64 accumulation", "compute_type"),
        (OCP, "with f8_fnuz inputs", "a_type"),  # another encoding than the label's
        ("f8xb8->bf16/f32", "with both inputs fp8", "b_type"),  # B is bf8
        ("f32->f32/f32", "with TF32 math", "compute_type"),  # the label computes in fp32
        (TF32, "with TF32 output", "d_type"),  # TF32 is no storage type of an output
    ):
        request = read(description=f"{sentence(label)} {clause}")
        asked = f"The description gives two values for {name}. Which type?"
        assert asked in request.questions, (label, clause, request.questions)
        parsed = parse(server, description=f"{sentence(label)} {clause}")
        assert not parsed["ready"] and served(parsed) == []
    # TF32 math restates the label that computes in TF32, whose storage is fp32.
    for clause in ("with TF32 math", "with fp32 inputs and fp32 output"):
        parsed = parse(server, description=f"{sentence(TF32)} {clause}")
        assert parsed["ready"] and served(parsed) == [TF32], (clause, parsed.get("questions"))
    # A type with no role beside the label is not the label's either.
    stray = read(description=f"int8. {sentence(OCP)}")
    assert any("no unambiguous role" in q for q in stray.questions)
    # A type key the text names is still read. The label does not stand in for its value.
    keyed = parse(server, description=f"{sentence(OCP)} with DataTypeB q8")
    assert not keyed["ready"] and any("DataTypeB" in q for q in keyed["questions"])
    # A value the labels spell is read beside a label. Here b8 is bf8, and the label's B is fp8.
    valued = parse(server, description=f"{sentence(OCP)} with DataTypeB b8")
    assert not valued["ready"] and served(valued) == []
    assert "The description gives two values for b_type. Which type?" in valued["questions"]
    # A structured field that differs from the label is a conflict, as with any description.
    parsed = parse(server, description=sentence(OCP), d_type="fp16")
    assert not parsed["ready"] and any("d_type conflicts" in q for q in parsed["questions"])


def test_two_labels_in_one_description_are_asked_about(server):
    text = f"Build an Origami library for {ARCH} for f8->bf16/f32 and f8->f16/f32."
    request = read(description=text)
    assert "The description names several problem types" in " ".join(request.questions)
    assert types_of(request) == (None, None, None, None) and request.label is None
    parsed = parse(server, description=text)
    assert not parsed["ready"] and served(parsed) == []
    # The same label twice is one label.
    twice = read(description=f"{sentence(OCP)} Again: {OCP}")
    assert types_of(twice) == stated(OCP) and twice.questions == []


def test_a_label_names_its_8_bit_encodings(server, monkeypatch):
    # A bare 8-bit float takes the encoding the target computes; a label states its own.
    monkeypatch.setattr(coverage, "fp8_encodings", lambda arch: frozenset({"FNUZ"}))
    bare = parse(server, description=f"library for {ARCH}", a_type="fp8", d_type="bf16")
    assert served(bare) == [FNUZ]
    for label in (OCP, FNUZ, "b8xf8->f16/f32", "f16->f8/f32"):
        parsed = parse(server, description=sentence(label))
        assert parsed["ready"] and served(parsed) == [label], label
    # The selection uses the label the parser read, whatever else the text held. Here that is
    # an arrow between two names the selector pass takes out, after a comma and after a blank.
    for label, mark in ((OCP, ","), (FNUZ, "")):
        noisy = f"library for {ARCH} {label}{mark} HIPBLASLT_ORDER_COL->HIPBLASLT_ORDER_COL"
        parsed = parse(server, description=noisy)
        assert parsed["ready"] and served(parsed) == [label], (noisy, parsed.get("questions"))
    # A bare word beside a label is the label's encoding of it.
    restated = parse(server, description=f"{sentence(FNUZ)} That is fp8 inputs.")
    assert restated["ready"] and served(restated) == [FNUZ], restated.get("questions")
    # Where the target does not serve the label's own type, the answer is a question.
    rows = coverage._MATRIX[ARCH]
    at = next(i for i, row in enumerate(rows) if row["type"] == OCP)
    excluded = dict(rows[at]["layouts"]["NN"], status="excluded", reason="FNUZ, not OCP")
    rows[at] = dict(
        rows[at],
        status="excluded",
        served=False,
        reason="FNUZ, not OCP",
        layouts={layout: dict(excluded) for layout in rows[at]["layouts"]},
    )
    parsed = parse(server, description=sentence(OCP))
    assert not parsed["ready"] and served(parsed) == []
    assert "FNUZ, not OCP" in " ".join(parsed["questions"])


def test_a_label_selects_no_other_type_through_a_form(server, monkeypatch):
    label, other = "f16->f16/f32", "f8n->f16/f32"
    # A converted-input form of another type whose libraries hold the label's four types.
    entry = {"layouts": list(coverage.LAYOUTS), "fields": {"DataTypeA": "H", "DataTypeB": "H"}}
    form = {"fields": ["DataTypeA", "DataTypeB"], "types": {other: entry}}
    asked = []

    def buildable(arch, types=None, variant_list=None):
        asked.append(types)
        forms = {"DataTypeA=f16+DataTypeB=f16": form} if types is None or other in types else {}
        classes = {"types": {"keys": [], "forms": forms}}
        return {"arch": arch, "classes": classes, "not_buildable": {}}

    monkeypatch.setattr(coverage, "buildable", buildable)
    parsed = parse(server, description=f"{sentence(label)} UseBeta=true")
    assert parsed["ready"] and served(parsed) == [label], parsed.get("questions")
    assert asked[0] == [label]  # the forms of the label's own type, and of no other
    # The same four types as fields are held by that form too, because only a label names one row.
    del asked[:]
    fields = dict(a_type="f16", d_type="f16", compute_type="f32")
    parsed = parse(server, description=f"library for {ARCH} UseBeta=true", **fields)
    assert other in asked[0] and set(served(parsed)) == {label, other}, parsed.get("questions")


# --- the four fields, in the words of the label ------------------------------------------------


def test_the_words_of_a_label_are_values_of_the_type_fields(server):
    table = [label for label, item in coverage.candidates().items() if len(item["key"]) == 4]
    assert len(table) == len(coverage.candidates()) - 1  # all but fp32 with TF32 math
    for label in table:
        key = coverage.candidates()[label]["key"]
        a, b, d, compute = (coverage._type_name(char) for char in key)
        assert label == f"{a if a == b else f'{a}x{b}'}->{d}/{compute}"
        fields = dict(a_type=a, b_type=b, d_type=d, compute_type=compute)
        assert types_of(read(description=f"library for {ARCH}", **fields)) == tuple(key), label
        parsed = parse(server, description=f"library for {ARCH}", **fields)
        assert parsed["ready"] and served(parsed) == [label], (label, parsed.get("questions"))


@pytest.mark.parametrize(
    "word,char", [("f32c", "C"), ("f64c", "Z"), ("f16c", "CH"), ("bf16c", "CBF")]
)
def test_the_complex_types_are_field_values_as_their_labels_spell_them(word, char):
    assert spec.type_char(word) == spec.type_char(f"{word[:-1]}_c") == char
    assert spec.type_char(word.upper()) == spec.type_char(f"{word}_r") == char
    field = read(description=f"library for {ARCH}", a_type=word, d_type=word, compute_type=word)
    assert types_of(field) == (char, None, char, char)
    assigned = read(description=f"library for {ARCH} a_type={word}, d_type={word}")
    assert (assigned.spec.a, assigned.spec.d) == (char, char)
    # In a zero-shot sentence they are type words too, also after an option of the bench.
    prose = read(description=f"library for {ARCH} with {word} inputs and {word} output")
    assert (prose.spec.a, prose.spec.d) == (char, char) and prose.questions == []
    option = read(description=f"{sentence('f32->f32/f32')} --d_type {word}")
    assert "The description gives two values for d_type. Which type?" in option.questions
    # A request that is not zero-shot does not read the label, and asks for the input type.
    plain = spec.parse_text(f"library for {ARCH} {word}->{word}/{word}")
    assert plain.spec.a is None and plain.label is None
    assert any("Which input data type" in q for q in plain.questions)


# --- a pair with blanks around its x, and an input joined to a label by a sign ---------------


def _pair(text):
    """The label a joined text would be with x for its sign, and the row of its second input."""
    inputs, rest = re.sub(r"\s", "", text).split("->")
    words = re.split(r"[x\u00d7*+&/-]", inputs)
    return f"{'x'.join(words)}->{rest}", f"{words[-1]}->{rest}"


def test_a_pair_written_with_blanks_around_its_x_is_that_pair(server):
    pairs = [label for label in coverage.candidates() if "x" in label.split("->")[0]]
    assert "b8xf8->f16/f32" in pairs and len(pairs) >= 8
    for label in pairs:
        (a, b), rest = label.split("->")[0].split("x"), label.split("->")[1]
        for text in (f"{a} x {b}->{rest}", f"{a} x {b} -> {rest}", f"{a}x {b}->{rest}"):
            assert _pair(text)[0] == label
            request = read(description=sentence(text))
            assert types_of(request) == stated(label) and request.label == label, text
            assert request.questions == [], (text, request.questions)
            parsed = parse(server, description=sentence(text))
            assert parsed["ready"] and served(parsed) == [label], (text, parsed.get("questions"))


@pytest.mark.parametrize(
    "text,with_x",
    [
        ("b8 x f8 -> f16/f32", True),
        ("f8n x b8n->bf16/f32", True),
        ("f8 x b8->f8/f32", True),
        ("f8x b8->f16/f32", True),
        ("b8\u00d7f8->f32/f32", False),  # a multiplication sign
        ("b8-f8->f32/f32", False),
        ("b8 \u00d7 f8 -> f32/f32", False),
        ("b8 * f8->f32/f32", False),
        ("b8*f8->f32/f32", False),
        ("b8 - f8->f32/f32", False),
        ("b8 + f8->f32/f32", False),
        ("b8+f8->f32/f32", False),
        ("b8 & f8->f32/f32", False),
        ("b8 / f8 -> f32/f32", False),
        ("fp8 x b8->f8/f32", True),  # a sentence's word for the first input, which has no row
        ("f16 x f8->bf16/f32", True),  # two inputs that are no pair of the table
        ("f16 - f8->bf16/f32", False),
    ],
)
def test_an_input_joined_to_a_label_by_a_sign_is_the_pair_or_a_question(server, text, with_x):
    swapped = text.replace("f8", "\0").replace("b8", "f8").replace("\0", "b8")
    for words in (text, swapped):  # and its mirror image
        pair, second = _pair(words)
        request = read(description=sentence(words))
        parsed = parse(server, description=sentence(words))
        # Never the row of the second input alone.
        assert request.label != second and served(parsed) != [second], words
        if with_x and pair in coverage.candidates():
            assert types_of(request) == stated(pair) and request.label == pair, words
            assert parsed["ready"] and served(parsed) == [pair], (words, parsed.get("questions"))
        else:
            asked = [q for q in request.questions if "Kintsugi cannot read" in q]
            assert len(asked) == 1 and request.label is None, (words, request.questions)
            assert not parsed["ready"] and served(parsed) == [] and parsed["next_tool"] is None


def test_a_word_before_a_label_that_no_sign_joins_to_it_is_left_alone(server):
    for before in ("the matrix", "here -", "prefix", "type:", "(", "a"):
        parsed = parse(server, description=f"library for {ARCH}, {before} {OCP}")
        assert parsed["ready"] and served(parsed) == [OCP], (before, parsed.get("questions"))


@pytest.mark.parametrize(
    "text",
    [
        "f8, b8 -> f8/f32",  # the first equals the label's output
        "f8 and b8->f8/f32",
        "f8 or b8->f8/f32",
        "f8 ,b8->f8/f32",
        "fp8, f8->bf16/f32",  # a sentence's word, the label's own input
        "f32 and f8->bf16/f32",  # the label's accumulator
        "b8, f8 -> f16/f32",  # a word of the labels
        "f16, b8 x f8 -> f16/f32",  # before a pair
    ],
)
def test_a_type_listed_before_the_input_of_a_label_is_asked_about(server, text):
    request = read(description=sentence(text))
    asked = [q for q in request.questions if "Kintsugi cannot read" in q]
    assert len(asked) == 1 and request.label is None, (text, request.questions)
    assert types_of(request) == (None, None, None, None)
    parsed = parse(server, description=sentence(text))
    assert not parsed["ready"] and served(parsed) == [] and parsed["next_tool"] is None


def test_a_word_listed_before_a_label_that_is_no_type_or_has_a_role_is_left_alone(server):
    for before in (
        "",  # the comma after the architecture
        "types: fp8 inputs,",  # the type has its role, and the word before the comma is none
        "with output bf16,",  # a role before the type
        "--a_type f8,",
        "here and",
        "matrices A and B,",  # a single letter is no type word of a text
    ):
        parsed = parse(server, description=f"library for {ARCH}, {before} {OCP}")
        assert parsed["ready"] and served(parsed) == [OCP], (before, parsed.get("questions"))
    # A type with a role that the label gives another type is still that role's question.
    parsed = parse(server, description=f"library for {ARCH} with output f16, {OCP}")
    assert "The description gives two values for d_type. Which type?" in parsed["questions"]


# --- a label behind an arrow that is left to the sentence ------------------------------------


@pytest.mark.parametrize(
    "text,label",
    [
        ("type -> b8 -> f32/f32", "b8->f32/f32"),  # b8 is no word of a sentence
        ("type -> b8->f32/f32", "b8->f32/f32"),
        ("type -> f8 x b8 -> f16/f32", "f8xb8->f16/f32"),
        ("inputs -> f8 -> bf16/f32", OCP),
    ],
)
def test_a_label_behind_an_arrow_left_to_the_sentence_keeps_its_input(server, text, label):
    assert label in coverage.candidates()
    request = read(description=f"library for {ARCH}, {text}")
    assert types_of(request) == stated(label) and request.label == label, request.questions
    assert request.questions == []
    parsed = parse(server, description=f"library for {ARCH}, {text}")
    assert parsed["ready"] and served(parsed) == [label], parsed.get("questions")


# --- the 8-bit words of a label beside a label -------------------------------------------------


@pytest.mark.parametrize("word,char", [("b8", "B8"), ("f8n", "F8N"), ("b8n", "B8N")])
def test_an_8_bit_word_of_a_label_beside_a_label_is_not_dropped(server, word, char):
    label = "f16->f16/f32"
    # In a role the label gives another type, it is the role's question.
    for clause, name in ((f"--b_type {word}", "b_type"), (f"with {word}_r inputs", "a_type")):
        parsed = parse(server, description=f"{sentence(label)} {clause}")
        assert not parsed["ready"] and served(parsed) == [], clause
        asked = f"The description gives two values for {name}. Which type?"
        assert asked in parsed["questions"], (clause, parsed["questions"])
    # Without a role, and none of the label's types, it is asked about.
    stray = parse(server, description=f"{sentence(label)} {word}")
    assert not stray["ready"] and any("no unambiguous role" in q for q in stray["questions"])
    # Where it is the label's own type it restates the label.
    own = next(name for name in coverage.candidates() if name.startswith(f"{word}->"))
    agreeing = parse(server, description=f"{sentence(own)} That is {word} inputs, --a_type {word}")
    assert agreeing["ready"] and served(agreeing) == [own], agreeing.get("questions")
    assert spec.type_char(word) == char
    # A text without a label does not read the word at all.
    alone = read(description=f"library for {ARCH} with {word} inputs")
    assert alone.spec.a is None and any("Which input data type" in q for q in alone.questions)
    assert not any("two values" in q or "unambiguous" in q for q in alone.questions)


def test_a_word_that_is_no_type_beside_a_label_is_ignored_as_before(server):
    # f8n holds its encoding, so with _fnuz it is no type, as a field and in a text.
    with pytest.raises(ValueError):
        spec.type_char("f8n_fnuz")
    for word in ("f8n_fnuz", "b8n_fnuz", "b8x", "q8"):
        parsed = parse(server, description=f"{sentence(OCP)} tag {word}")
        assert parsed["ready"] and served(parsed) == [OCP], (word, parsed.get("questions"))


# --- texts the label reader leaves alone ---------------------------------------------------------


def test_a_text_without_an_arrow_or_a_word_of_a_label_is_read_with_the_words_of_before():
    texts = (
        f"library for {ARCH} with fp8 inputs, bf16 output and fp32 accumulation",
        f"an fp16 library on {ARCH}, 512x512x512, with bias and relu, half an hour",
        f"{ARCH}: int8 inputs, int32 output --a_type f8_fnuz_r, DataTypeB bf8, e5m2 x e4m3",
        f"every data type on {ARCH}, matrix A x matrix B, a - b, f16 / f32, bf16 & tf32, f32_c",
    )
    scan = "(?<![a-z0-9_])({})(?![a-z0-9_])"
    for text in texts:
        low, asked = f" {text.lower()} ", []
        assert spec._label(low, asked) == (low, None) and asked == [], text
        before = re.findall(scan.format(spec._TYPE_PATTERN), low)
        for pattern in (spec._ZERO_SHOT_TYPE_PATTERN, spec._BESIDE_LABEL_TYPE_PATTERN):
            assert before and re.findall(scan.format(pattern), low) == before, text
        assert read(description=text).label is None


def test_a_request_that_is_not_zero_shot_reads_no_pair_and_no_joined_input():
    for text in ("b8 x f8 -> f16/f32", "b8-f8->f32/f32", "type -> b8 -> f32/f32", f"{OCP} b8"):
        plain = spec.parse_text(f"library for {ARCH} {text}")
        assert plain.label is None and not any("Kintsugi cannot read" in q for q in plain.questions)
        assert not any("two values" in q for q in plain.questions)


# --- the arrow as one character -----------------------------------------------------------------

SIGN = "\u2192"


def test_a_label_written_with_the_arrow_sign_is_that_label(server):
    for label in coverage.candidates():
        signed = label.replace("->", SIGN)
        request = read(description=sentence(signed))
        assert types_of(request) == stated(label) and request.label == label, signed
        assert request.questions == [], (signed, request.questions)
        parsed = parse(server, description=sentence(signed))
        assert parsed["ready"] and served(parsed) == [label], (signed, parsed.get("questions"))
    # In capitals, with other words around it or with blanks around the sign, it is the same
    # label.
    shouted, spaced = f"LIBRARY, TYPE F8XB8{SIGN}F16/F32, please", f"library f8xb8 {SIGN} f16/f32"
    for text in (f"{ARCH} {shouted}", f"{ARCH} {spaced}"):
        request = read(description=text)
        assert types_of(request) == ("F8", "B8", "H", "S") and request.questions == [], text


@pytest.mark.parametrize("label", MISREAD)
def test_the_labels_once_read_as_fp32_are_themselves_with_the_arrow_sign(server, label):
    for signed in (label.replace("->", SIGN), label.replace("->", f" {SIGN} ")):
        parsed = parse(server, description=sentence(signed))
        assert parsed["ready"] and served(parsed) == [label], signed
        assert parsed["effective_request"]["types"] == [label]


@pytest.mark.parametrize(
    "word,unread",
    [
        (f"b9{SIGN}f32/f32", "b9->f32/f32"),  # a misspelled type
        (f"fp8{SIGN}bf16/fp32", "fp8->bf16/fp32"),  # a sentence's names in the shape of a label
        (f"f8{SIGN}bf16/f64", "f8->bf16/f64"),  # type words, and no row of the table
        (f"b8{SIGN}/f32", "b8->/f32"),  # no output
        (f"{SIGN}f32/f32", "->f32/f32"),  # no input
        (f"b8{SIGN}", "b8->"),  # the sign and nothing after it
        (f"b9{SIGN} f32/f32", "b9->"),  # a blank on one side only
        (f"f8{SIGN}bf16/f32{SIGN}f32/f32", "->f32/f32"),  # a label, and a second sign on it
        (f"f8->bf16/f32{SIGN}f32/f32", "->f32/f32"),  # a label, and a sign on it
        (f"f8{SIGN}bf16/f32->f32/f32", "->f32/f32"),  # a label with the sign, and an arrow on it
        (f"b8-f8{SIGN}f32/f32", "b8-f8->f32/f32"),  # an input joined by a sign
        (f"f8, b8 {SIGN} f8/f32", "f8,b8->f8/f32"),  # a type listed before the input
    ],
)
def test_a_word_with_the_arrow_sign_that_is_no_label_is_asked_about(server, word, unread):
    request = read(description=sentence(word))
    # None of the type words it joins is read on its own.
    assert types_of(request) == (None, None, None, None) and request.label is None
    asked = [q for q in request.questions if "Kintsugi cannot read" in q]
    assert len(asked) == 1 and f"read {unread} as a problem type" in asked[0], request.questions
    parsed = parse(server, description=sentence(word))
    assert not parsed["ready"] and served(parsed) == [] and parsed["next_tool"] is None


def test_the_arrow_sign_between_blanks_that_joins_no_label_is_left_to_the_sentence():
    request = read(description=f"library for {ARCH}: bf16 inputs {SIGN} fp32 output")
    assert (request.spec.a, request.spec.d, request.label) == ("B", "S", None)
    assert request.questions == []


def test_a_label_in_either_notation_is_one_label_and_two_are_asked_about(server):
    both = f"{sentence(OCP)} Again: {OCP.replace('->', SIGN)}"
    request = read(description=both)
    assert types_of(request) == stated(OCP) and request.questions == []
    text = f"Build an Origami library for {ARCH} for f8->bf16/f32 and f8{SIGN}f16/f32."
    request = read(description=text)
    assert "The description names several problem types" in " ".join(request.questions)
    assert types_of(request) == (None, None, None, None) and request.label is None
    parsed = parse(server, description=text)
    assert not parsed["ready"] and served(parsed) == []


@pytest.mark.parametrize(
    "text,label",
    [
        (f"type {SIGN} b8 {SIGN} f32/f32", "b8->f32/f32"),  # the sign before a label with blanks
        (f"type {SIGN} b8{SIGN}f32/f32", "b8->f32/f32"),  # ... and before a label without them
        (f"type -> b8 {SIGN} f32/f32", "b8->f32/f32"),  # an arrow before a label with the sign
        (f"type {SIGN} b8 -> f32/f32", "b8->f32/f32"),  # the sign before a label with an arrow
        (f"type {SIGN} f8nxb8n {SIGN} b8n/f32 compute", "f8nxb8n->b8n/f32"),
        (f"b8 x f8 {SIGN} f16/f32", "b8xf8->f16/f32"),  # a pair with blanks around its x
    ],
)
def test_a_label_with_the_sign_keeps_its_input_and_its_pair(server, text, label):
    assert label in coverage.candidates()
    request = read(description=f"library for {ARCH}, {text}")
    assert types_of(request) == stated(label) and request.label == label, request.questions
    parsed = parse(server, description=f"library for {ARCH}, {text}")
    assert parsed["ready"] and served(parsed) == [label], parsed.get("questions")


def test_a_label_and_a_sign_on_it_leave_the_words_before_them_alone(server):
    # The label is asked about, and the option's value before it is still the option's.
    text = f"library for {ARCH} --d_type f16 f16->f32/f32{SIGN}f32/f32"
    request = read(description=text)
    asked = [q for q in request.questions if "Kintsugi cannot read" in q]
    assert len(asked) == 1 and "read ->f32/f32 as a problem type" in asked[0], request.questions
    assert types_of(request) == (None, None, "H", None) and request.label is None
    parsed = parse(server, description=text)
    assert not parsed["ready"] and served(parsed) == []


def test_a_request_that_is_not_zero_shot_does_not_read_the_arrow_sign():
    for label in (OCP, *MISREAD):
        plain = spec.parse_text(f"library for {ARCH} {label.replace('->', SIGN)}")
        assert plain.label is None and not any("Kintsugi cannot read" in q for q in plain.questions)
