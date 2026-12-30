# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""A GEMM request (problem type, sizes, mode, backend and budget), read from fields or English.

The parser is deliberately literal. Every value it did not read from the text is listed in
``assumptions``, and every value it needs but could not settle is listed in ``questions``, so
an agent can ask the person instead of guessing.
"""

import re
from dataclasses import asdict, dataclass, field, fields
from typing import ClassVar, get_args

from . import problem_words

# TensileLite DataType enumeration (rocisa DataType), by character.
TYPE_CODES = {
    "S": 0,
    "D": 1,
    "C": 2,
    "Z": 3,
    "H": 4,
    "4xi8": 5,
    "I": 6,
    "B": 7,
    "I8": 8,
    "I64": 9,
    "X": 10,
    "F8N": 11,
    "B8N": 12,
    "F8B8N": 13,
    "B8F8N": 14,
    "F8": 15,
    "B8": 16,
    "F8B8": 17,
    "B8F8": 18,
    "F6": 19,
    "B6": 20,
    "F4": 21,
    "E8": 22,
    "E5M3": 23,
    "I4": 24,
    "CH": 25,
    "CBF": 26,
}
TYPE_CHARS = {code: char for char, code in TYPE_CODES.items()}
TYPE_BYTES = {
    "S": 4,
    "D": 8,
    "C": 8,
    "Z": 16,
    "H": 2,
    "4xi8": 4,
    "I": 4,
    "B": 2,
    "I8": 1,
    "I64": 8,
    "X": 4,
    "F8N": 1,
    "B8N": 1,
    "F8B8N": 1,
    "B8F8N": 1,
    "F8": 1,
    "B8": 1,
    "F8B8": 1,
    "B8F8": 1,
    "F6": 0.75,
    "B6": 0.75,
    "F4": 0.5,
    "E8": 1,
    "E5M3": 1,
    "I4": 0.5,
    "CH": 4,
    "CBF": 4,
}
TYPE_NAMES = {
    "S": "fp32",
    "D": "fp64",
    "H": "fp16",
    "B": "bf16",
    "X": "tf32",
    "I": "int32",
    "I8": "int8",
    "F8N": "fp8 (fnuz)",
    "B8N": "bf8 (fnuz)",
    "F8": "fp8",
    "B8": "bf8",
    "F6": "fp6",
    "B6": "bf6",
    "F4": "fp4",
}
# Architectures whose 8-bit floats are the FNUZ variants, not the OCP ones.
FNUZ_ARCHS = ("gfx940", "gfx941", "gfx942")

# Words a person uses for a type.
_TYPE_WORDS = [
    ("bfloat16", "B"),
    ("bf16", "B"),
    ("float16", "H"),
    ("fp16", "H"),
    ("f16", "H"),
    ("half", "H"),
    ("tf32", "X"),
    ("xf32", "X"),
    ("float32", "S"),
    ("fp32", "S"),
    ("f32", "S"),
    ("single", "S"),
    ("float64", "D"),
    ("fp64", "D"),
    ("f64", "D"),
    ("double", "D"),
    ("int8", "I8"),
    ("i8", "I8"),
    ("int32", "I"),
    ("i32", "I"),
    ("mxfp8", "F8"),
    ("mxbf8", "B8"),
    ("e4m3", "F8"),
    ("fp8", "F8"),
    ("f8", "F8"),
    ("e5m2", "B8"),
    ("bf8", "B8"),
    ("mxfp6", "F6"),
    ("mxbf6", "B6"),
    ("bf6", "B6"),
    ("fp6", "F6"),
    ("f6", "F6"),
    ("mxfp4", "F4"),
    ("fp4", "F4"),
    ("f4", "F4"),
    ("int4", "I4"),
    ("i4", "I4"),
    ("f32_c", "C"),
    ("f64_c", "Z"),
    ("bf16_c", "CBF"),
    ("f16_c", "CH"),
]
_TYPE_BY_WORD = dict(_TYPE_WORDS)
# The complex types as a zero-shot job's labels spell them. They are values of a type field and
# words of a zero-shot sentence only.
_LABEL_WORDS = {"f32c": "C", "f64c": "Z", "bf16c": "CBF", "f16c": "CH"}
# One type word with the suffixes of hipBLASLt's type names ("f8_fnuz_r"), longest word first.
_TYPE_PATTERN = (
    "(?:"
    + "|".join(sorted(map(re.escape, _TYPE_BY_WORD), key=len, reverse=True))
    + r")(?:_fnuz)?(?:_r)?"
)
_ZERO_SHOT_TYPE_PATTERN = "(?:" + "|".join(_LABEL_WORDS) + "|" + _TYPE_PATTERN[3:]
# Beside a label of a zero-shot description, the 8-bit floats as the labels spell them are read
# too, so that none is dropped; in any other text they stay values of a type field only. The
# FNUZ ones hold their encoding and take no _fnuz.
_BESIDE_LABEL_TYPE_PATTERN = (
    rf"(?:(?:f8n|b8n)(?:_r)?|b8(?:_fnuz)?(?:_r)?|{_ZERO_SHOT_TYPE_PATTERN})"
)
# "all data types", "every supported type" or "each precision" asks for one library per type.
_ALL_TYPES = re.compile(
    r"(?<![a-z0-9])(?:all|every|each)[\s_-]+(?:of\s+)?(?:the\s+|its\s+|their\s+)?"
    r"(?:supported\s+|available\s+|shipped\s+)?(?:data[\s-]*types?|dtypes?|types?|precisions?)"
    r"(?![a-z0-9])"
)
# Words that state a performance goal, not a target ("peak performance for any M, N and K",
# "out-of-the-box performance"). They are reported as an assumption, never read as a target.
_PERFORMANCE_GOAL = re.compile(
    r"peak|out[\s-]of[\s-]the[\s-]box|any\s+m\b|any\s+(?:problem\s+)?sizes?|not\s+known"
)
# Input types an all-types library build tries, in this order; FNUZ variants follow the arch.
ALL_TYPE_INPUTS = (
    ("S", "S"),
    ("D", "D"),
    ("X", "X"),
    ("H", "H"),
    ("B", "B"),
    ("I8", "I8"),
    ("F8", "F8"),
    ("B8", "B8"),
    ("F8", "B8"),
    ("B8", "F8"),
    ("F6", "F6"),
    ("B6", "B6"),
    ("F4", "F4"),
)

# Product names people use, mapped to the TensileLite architecture.
DEVICE_ARCHS = [
    (r"mi\s*3[05]5x|mi\s*350x?", "gfx950"),
    (r"mi\s*300[xa]?|mi\s*325x", "gfx942"),
    (r"mi\s*250x?|mi\s*210", "gfx90a"),
    (r"mi\s*100", "gfx908"),
    (r"rx\s*90[67]0(\s*xt)?|r9700", "gfx1201"),
    (r"rx\s*7900(\s*xtx?)?", "gfx1100"),
]
MODES = ("gpu", "analytical", "library")
BACKENDS = ("auto", "roofline", "origami-analytical", "formocast", "gpu")


@dataclass
class GemmSpec:
    """The problem type. ``None`` means not requested, so the plainest shipped variant wins."""

    a: str | None = None
    b: str | None = None
    d: str | None = None
    compute: str | None = None
    trans_a: bool | None = None
    trans_b: bool | None = None
    bias: bool | None = None
    gradient: bool | None = None
    activation: bool | None = None
    aux: bool | None = None
    scale_ab: bool | None = None
    scale_alpha_vector: bool | None = None
    activation_type: str | None = None  # relu, gelu, ... for a GPU run
    bias_source: str | None = None  # a, b or d for a GPU run

    def resolved(self, arch=None, fnuz=None):
        """A copy with the types a person leaves implicit filled in.

        A and B default to each other, D defaults to A (FP32 for TF32; left unset below 2
        bytes), and the accumulator to FP64, INT32 or FP32. 8-bit floats named without an
        encoding become FNUZ when ``fnuz`` is true (by default on gfx94x).
        """
        spec = GemmSpec(**asdict(self))
        if spec.a is None and spec.b is not None:
            spec.a = spec.b
        if spec.b is None:
            spec.b = spec.a
        if arch in FNUZ_ARCHS if fnuz is None else fnuz:
            spec.a, spec.b, spec.d = (_fnuz(value) for value in (spec.a, spec.b, spec.d))
        if spec.d is None and spec.a is not None:
            if spec.a == "X":
                spec.d = "S"  # TF32 is FP32 storage with reduced-precision matrix math
            else:
                spec.d = spec.a if TYPE_BYTES.get(spec.a, 2) >= 2 else None
        if spec.compute is None and spec.a is not None:
            spec.compute = {"D": "D", "I8": "I"}.get(spec.a, "S")
        return spec


def _fnuz(char):
    return {"F8": "F8N", "B8": "B8N"}.get(char, char)


TYPE_FIELDS = {"a_type": "a", "b_type": "b", "d_type": "d", "compute_type": "compute"}
SPEC_FIELDS = {
    **TYPE_FIELDS,
    **{f.name: f.name for f in fields(GemmSpec) if f.name not in TYPE_FIELDS.values()},
}


@dataclass
class Request:
    """Everything a tool needs to act, and what it had to assume."""

    spec: GemmSpec = field(default_factory=GemmSpec)
    problem_fields: dict = field(default_factory=dict)  # further ProblemType constraints
    problems: list = field(default_factory=list)
    arch: str | None = None
    compute_units: int | None = None
    mode: str | None = None
    backend: str = "auto"
    target_efficiency: float = 0.8
    # What the target is measured against, one of EFFICIENCY_REFERENCES.
    efficiency_reference: str | None = None
    time_budget_s: float | None = None
    max_kernels: int | None = None
    batch: int | None = None  # a batch count stated without sizes, for a library's coverage
    no_gpu: bool = False  # the person said not to use a GPU
    all_types: bool = False  # one library per data type the architecture's logic serves
    assumptions: list = field(default_factory=list)
    questions: list = field(default_factory=list)
    text: str | None = None
    # Fields given or read from text, not defaulted; and "duration", "kernel_count" or
    # "dimensions" for a constraint the text states that no field holds.
    stated: list = field(default_factory=list)
    # The problem type label a zero-shot description names (``_label``), for the selection. No
    # argument states it and no reply shows it, so it is not a field.
    label: ClassVar[str | None] = None

    def as_dict(self):
        """The request as a reply shows it, with the problem type under ``problem_type``."""
        result = asdict(self)
        return {"problem_type": result.pop("spec"), **result}

    def constraints(self):
        """The value of every stated field. The fields are marked (``mark_stated``) before
        ``finish`` fills in the defaults."""
        values = {**vars(self), **self.problem_fields, "description": self.text}
        values.update({key: getattr(self.spec, attr) for key, attr in SPEC_FIELDS.items()})
        # A stated name without a field of its own is still a constraint.
        return {key: values.get(key, True) for key in self.stated}

    def mark_stated(self):
        """Include values read from prose and explicit arguments equal to a default."""
        empty = Request()
        stated = set(self.stated) | self.problem_fields.keys()
        if self.text is not None:
            stated.add("description")
        stated.update(k for k, attr in SPEC_FIELDS.items() if getattr(self.spec, attr) is not None)
        for name in REQUEST_FIELDS:
            if getattr(self, name) != getattr(empty, name):
                stated.add(name)
        self.stated = sorted(stated)


REQUEST_FIELDS = {f.name for f in fields(Request)} - {
    "spec",
    "problem_fields",
    "text",
    "assumptions",
    "questions",
    "stated",
}


# hipBLASLt sizes are 32-bit in most APIs; larger values are refused, not truncated.
MAX_DIMENSION = (1 << 31) - 1
# HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT is int32_t and defaults to 1 (hipblaslt.h).
MAX_BATCH = (1 << 31) - 1
DEFAULT_BATCH = 1
MAX_PROBLEMS = 256


def problem(m, n, k, batch=1):
    """A size dict; raises ValueError outside 1..MAX_DIMENSION (1..MAX_BATCH for the batch)."""
    sizes = dict(m=m, n=n, k=k, batch=batch)
    for name, value in sizes.items():
        limit = MAX_BATCH if name == "batch" else MAX_DIMENSION
        if type(value) is not int or value <= 0 or value > limit:
            raise ValueError(f"{name} must be an integer from 1 to {limit}, not {value!r}")
    return sizes


def problems_from(items):
    """Problems from dicts with m, n, k and optional batch, or from "MxNxK[xB]" strings."""
    result = []
    if items is not None and not isinstance(items, list):
        raise ValueError("problems must be a list")
    if items and len(items) > MAX_PROBLEMS:
        raise ValueError(f"at most {MAX_PROBLEMS} problem sizes per request")
    for item in items or []:
        if isinstance(item, str):
            parts = re.split(r"\s*[x×]\s*", item.strip().lower())
            if len(parts) not in (3, 4) or not all(part.isdecimal() for part in parts):
                raise ValueError(f"expected MxNxK or MxNxKxBATCH, not {item!r}")
            result.append(problem(*(int(part) for part in parts)))
        elif isinstance(item, dict):
            unknown = set(item) - {"m", "n", "k", "batch"}
            if unknown:
                raise ValueError(f"unknown problem fields {sorted(unknown)}")
            result.append(
                problem(item.get("m"), item.get("n"), item.get("k"), item.get("batch", 1))
            )
        else:
            raise ValueError(f"expected a problem object or string, not {item!r}")
    return result


def type_char(word):
    """A type character from a word ("bf16", "f8_fnuz_r", "h") or a character ("B")."""
    if word is None:
        return None
    text = str(word).strip()
    if text in TYPE_CODES:
        return text
    name = text.lower().removesuffix("_r")
    fnuz = name.endswith("_fnuz")
    name = name.removesuffix("_fnuz")
    char = _TYPE_BY_WORD.get(name) or _LABEL_WORDS.get(name)
    char = char or (name.upper() if name.upper() in TYPE_CODES else None)
    if char is None or (fnuz and _fnuz(char) == char):
        raise ValueError(f"unknown data type {word!r}")
    return _fnuz(char) if fnuz else char


def _names_mx(word):
    """Whether a type word asks for MX block scaling ("mxfp8")."""
    return str(word).strip().lower().startswith("mx")


def _number(text):
    text = text.lower().replace(",", "").replace("_", "")
    scale = 1
    if text.endswith("k"):
        text, scale = text[:-1], 1024
    elif text.endswith("m"):
        text, scale = text[:-1], 1024 * 1024
    value = float(text) * scale
    if value != int(value):
        raise ValueError(f"{text!r} is not a whole number")
    return int(value)


# A number is digits with optional thousands separators (1,024), an optional fraction and an
# optional k or m multiplier. A comma not followed by exactly three digits ends the number, and
# a k or m followed by a letter (other than the x of MxNxK), "=" or ":" is not a multiplier.
_NUM = r"((?:\d{1,3}(?:,\d{3})+(?!\d)|\d[\d_]*)(?:\.\d+)?(?:[km](?![a-wyz0-9=:]))?)"
# Words that negate what follows them in the same clause.
_NEGATION = (
    r"(?<![a-z0-9'])(?:no|not|without|never|disable[sd]?|don'?t|doesn'?t|dont|cannot|can'?t|"
    r"unable|lack(?:ing)?|instead\s+of|rather\s+than|avoid(?:ing)?)(?![a-z0-9])"
)
_NEG = _NEGATION + r"\s+(?:an?\s+|any\s+|the\s+|use\s+|using\s+|need\s+|want\s+)?"
# Negations that follow a feature, such as "bias disabled", "gradient off" or "bias: no".
_POST_NEG = (
    r"\s*(?:is\s+|=\s*|:\s*)?(?:disabled|off|false|none|no|0|not\s+(?:needed|required|used|"
    r"wanted|enabled))(?![a-z0-9])"
)
_SWIZZLE = r"(?:pre[ -]?)?swizzl(?:ed?|ing)"
# Every word the English reader takes for a feature (``_flag``).
_FEATURE = "|".join(
    (
        *problem_words.WORDS.values(),
        _SWIZZLE,
        problem_words.MX,
        *(pattern for values in problem_words.VALUES.values() for pattern in values.values()),
    )
)
# What follows a bare "no" on its line when the "no" is that feature's. The feature word comes
# at once, after "longer", "more" or an article at most, and not as the first part of a
# hyphenated word.
_REACHES = (
    r"[ \t]+(?:(?:longer|more)[ \t]+)?(?:(?:an?|any|the)[ \t]+)?"
    rf"(?:{_FEATURE})(?![a-z0-9]|-[a-z])"
)
_LINE_END = r"[\n\r\x0b\x0c\x1c-\x1e\x85\u2028\u2029]"  # str.splitlines
_WORD_NUMBERS = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
}
_TENS = ("twenty", "thirty", "forty", "fifty")
_ONES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
_AMOUNT = (
    r"(\d+(?:\.\d+)?|half\s+an?|(?:"
    + "|".join(_TENS)
    + r")[\s-](?:"
    + "|".join(_ONES)
    + r")|"
    + "|".join(sorted(_WORD_NUMBERS, key=len, reverse=True))
    + r")"
)
# A spelled amount needs a space before its unit, so "as" is not "a s" (one second).
_DURATION = re.compile(
    rf"(?<![a-z0-9]){_AMOUNT}(?:(?<=\d)\s*|\s+)"
    r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)(?![a-z0-9])"
)


# A number of kernels in any wording ("a cap of 8 kernels", "8-kernel", "kernel limit 8").
_KERNEL_COUNT = re.compile(
    rf"(?<![a-z0-9]){_NUM}[\s-]*(?:kernels?|candidates|solutions?)(?![a-z0-9])"
    r"|(?<![a-z])(?:kernels?|solutions?)[\s_-]*(?:cap|limit|budget|count|max(?:imum)?)"
    rf"\s*(?:=|:|of|is|to|at)?\s*{_NUM}(?![a-z0-9])"
)


def _amount(text):
    text = text.strip()
    if text.startswith("half"):
        return 0.5
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    parts = re.split(r"[\s-]+", text)
    return float(sum(_WORD_NUMBERS[part] for part in parts))


_CLAUSE_END = r"[,;.!?()\n]|\bbut\b|\bwhile\b"


def _clauses(text):
    """Pieces of the text a negation cannot cross, split at punctuation and 'but'."""
    return [piece for piece in re.split(_CLAUSE_END, text) if piece.strip()]


def _clause_at(text, span):
    """The clause of ``text`` (``_clauses``) around ``span``, without the span's own text.
    Punctuation that closes the span's last word ends the clause there."""
    before = [found.end() for found in re.finditer(_CLAUSE_END, text[: span[0]])]
    stop = span[0] + len(text[span[0] : span[1]].rstrip(".)\"'"))
    after = re.search(_CLAUSE_END, text[stop:])
    end = stop + after.start() if after else len(text)
    return text[before[-1] if before else 0 : span[0]] + " " + text[stop:end]


def _negated_in_clause(clause, position):
    """Whether a negation precedes ``position`` in its clause."""
    return re.search(_NEGATION, clause[:position]) is not None


def _moved(feature, rest, found):
    """Whether the "no" that ``found`` (``_POST_NEG``) matched in ``rest``, the text after
    ``feature``, negates the feature word right after it and not ``feature``.

    That is a bare "no" on one line with both, with only spaces or tabs between ("mxfp8 no
    swizzle", "mxfp8 no longer swizzled"). The texts have their line ends."""
    if re.search(_LINE_END, feature) or not re.fullmatch(r"[ \t]*no", found[0]):
        return False
    return re.match(_REACHES, re.split(_LINE_END, rest[found.end() :], 1)[0]) is not None


def _flag(text, words, name, questions, marked=None):
    """True if a feature is present, False if it is negated, None if absent. ``marked`` is the
    text with its line ends and removed selectors as line ends (``_read``), which a "no" does
    not reach a feature across."""
    word = rf"(?<![a-z0-9])(?:{words})(?![a-z0-9])"
    marked = text if marked is None else marked
    states, start = set(), 0
    for boundary in (*re.finditer(_CLAUSE_END, text), None):
        end = boundary.start() if boundary else len(text)
        clause = text[start:end]
        for found in re.finditer(word, clause):
            before = re.search(rf"{_NEG}(?:[a-z0-9_-]+\s+)?$", clause[: found.start()])
            feature = marked[start + found.start() : start + found.end()]
            rest = marked[start + found.end() : end]
            after = re.match(_POST_NEG, rest)
            states.add(not (before or (after and not _moved(feature, rest, after))))
        start = boundary.end() if boundary else end
    if len(states) > 1 and questions is not None:
        questions.append(f"The description both requests and disables {name}. Which setting?")
    return min(states, default=None)


# What a person says to allow or forbid a GPU, read clause by clause.
_GPU_WORDS = r"gpus?|graphics\s+cards?|accelerators?|mi\s*\d{3}\w*|hardware"
_GPU_ACTIONS = r"benchmark\w*|measur\w*|tim(?:e|ing)\s+(?:it|them|the\s+kernels?)|real\s+runs?"
_CPU_ONLY = re.compile(
    r"cpu[- ]only|only\s+(?:on\s+)?(?:the\s+|a\s+|my\s+)?cpu|on\s+(?:the\s+|a\s+|my\s+)?cpu\b|"
    r"(?:analytical(?:ly)?|predict(?:ed|ion)?|model)\s+only"
)
_GPU_YES = re.compile(
    rf"on\s+(?:the\s+|my\s+|a\s+|an\s+)?(?:{_GPU_WORDS})|(?:have|with|using|use|got)\s+"
    rf"(?:a\s+|an\s+|the\s+|my\s+|access\s+to\s+(?:a\s+)?)?(?:{_GPU_WORDS})|gpu\s+access|"
    rf"{_GPU_ACTIONS}"
)


def _gpu_intent(text):
    """``(no, yes)``, whether the text forbids a GPU and whether it affirmatively asks for one.

    A GPU word or a measuring verb preceded by a negation in its clause forbids; one without
    a negation asks. Both can be true, and then the request is contradictory.
    """
    no = yes = False
    for clause in _clauses(text):
        if _CPU_ONLY.search(clause):
            no = True
        for found in re.finditer(rf"(?<![a-z0-9])(?:{_GPU_WORDS}|{_GPU_ACTIONS})", clause):
            if _negated_in_clause(clause, found.start()):
                no = True
        for found in _GPU_YES.finditer(clause):
            if not _negated_in_clause(clause, found.start()):
                yes = True
    return no, yes


# Type roles. Word roles bind a type written before them first ("int8 inputs"), then after
# them ("output fp32"); the one-letter roles A, B, C and D bind only a type after them.
_FILLER = r"\s*(?:(?:matrix|type|data\s*type|in|is|as|of|=|:)\s*)*"
_WORD_ROLES = (
    ("a", r"input\s+a|matrix\s+a|a_type|datatypea"),
    ("b", r"input\s+b|matrix\s+b|b_type|datatypeb"),
    (
        "compute",
        r"compute(?:_type|d)?|computedatatype|computation|accumulat\w*|math|precision\s+accumulation",
    ),
    ("d", r"outputs?|results?|destination|d_type|destdatatype"),
    ("inputs", r"inputs?|operands?"),
)
_LETTER_ROLES = (("a", "a"), ("b", "b"), ("d", "d|c"))


def _type_roles(low, questions=None, beside_label=False):
    """Types bound to roles, each type mention used once; and the unbound mentions in order."""
    # E4M3 may name the scale format instead of an FP8 operand.
    low = re.sub(
        r"(?:mx[ _-]*scale[ _-]*type[ _-]*[ab]?|(?:datatype)?mxs[ab])\s*[=:]?\s*e4m3\b",
        " ",
        low,
    )
    if questions is not None:
        # "half an hour" is a duration, not the FP16 type.
        low = re.sub(
            r"\bhalf(?=\s+an?\s+(?:hours?|hrs?|minutes?|mins?|seconds?|secs?)\b)", " ", low
        )
    type_spelling = _TYPE_PATTERN if questions is None else _ZERO_SHOT_TYPE_PATTERN
    if beside_label:
        type_spelling = _BESIDE_LABEL_TYPE_PATTERN
    mentions = [
        (found.start(1), found.end(1), type_char(found.group(1)))
        for found in re.finditer(rf"(?<![a-z0-9_])({type_spelling})(?![a-z0-9_])", low)
    ]
    used, roles = set(), {}

    def bind(role, start):
        for index, (begin, _, char) in enumerate(mentions):
            if begin == start and index not in used:
                if role in roles:
                    if questions is not None and roles[role] != char:
                        name = "a_type" if role == "inputs" else f"{role}_type"
                        questions.append(
                            f"The description gives two values for {name}. Which type?"
                        )
                    return
                used.add(index)
                roles[role] = char
                return

    for role, words in _WORD_ROLES:  # "int8 inputs", "fp32 accumulate"
        for found in re.finditer(
            rf"(?<![a-z0-9_])({type_spelling})\s+(?:for\s+(?:the\s+)?)?(?:{words})"
            r"(?![a-z0-9_]|\s*[:=])",
            low,
        ):
            bind(role, found.start(1))
    for role, words in (*_WORD_ROLES, *_LETTER_ROLES):  # "output fp32", "A: bf16"
        for found in re.finditer(
            rf"(?<![a-z0-9])(?:{words}){_FILLER}({type_spelling})(?![a-z0-9_])", low
        ):
            bind(role, found.start(1))
    free = [char for index, (_, _, char) in enumerate(mentions) if index not in used]
    return roles, free


# An arrow and the two words it joins. A zero-shot job writes a problem type this way,
# A[xB]->D/compute ("f8xb8->f16/f32").
_ARROW = re.compile(r"([\w/]*)(\s*)->(\s*)([\w/]*)")
# The same with the arrow as one character (U+2192), as a client may write it.
_ARROW_SIGN = re.compile(r"([\w/]*)(\s*)\u2192(\s*)([\w/]*)")
# A word and the sign that joins it to the word after it. It is the first input of a pair,
# written "f8 x b8" for f8xb8, or something else put before the input of a label.
_JOINED = re.compile(r"([\w/]+)(\s*)(x|\u00d7|[*+&/-])(\s*)$")
# A word that a comma, "and" or "or" puts before the word after it, that is a type listed
# before the input of a label.
_LISTED = re.compile(r"([\w/]+)(\s*,\s*|\s+(?:and|or)\s+)$")


def _label(low, questions):
    """The problem type label a zero-shot description names, and the text without the words
    its arrows join.

    A label is a candidate of TensileLite's typed-GEMM table as ``coverage.candidates`` writes
    it, with or without blanks around its arrow; the arrow is ``->`` or the one character
    U+2192. Any other word that touches an arrow names no type, and neither do two labels.
    Both are asked about, and the words an arrow joins are not read as types of their own. An
    arrow that stands between blanks and joins no label is left to the sentence, and the word
    after it may be the input of the next arrow.

    A pair may be written with blanks around its x ("f8 x b8->f16/f32"). Anything else that a
    sign joins to the input of a label is asked about, and never read as the row of the input
    alone. That covers a sign that touches the input, x or a multiplication sign that stands
    alone, or any of the signs after a word that names a type. A type that a comma, "and" or
    "or" lists before the input is asked about in the same way, unless the text gives it a role."""
    if "->" not in low and "\u2192" not in low:
        return low, None
    try:
        from .zeroshot import coverage

        table = coverage.candidates()
    except ImportError:  # without the generator nothing here says what a label is
        table = {}
    labels, unread = [], []

    def names_type(word):
        try:
            return bool(type_char(word))
        except ValueError:
            return False

    def has_role(end):  # a role and its filler end here, so the type after them is that role's
        return any(
            re.search(rf"(?<![a-z0-9])(?:{words}){_FILLER}$", low[at:end])
            for _, words in (*_WORD_ROLES, *_LETTER_ROLES)
        )

    def arrow():  # the next arrow of the text, in either spelling
        found = (_ARROW.search(low, at), _ARROW_SIGN.search(low, at))
        return min(filter(None, found), key=lambda match: match.start(), default=None)

    at = 0  # the arrows in the order of the text; nothing before ``at`` is read again
    while found := arrow():
        left, before, after, right = found.groups()
        word, begin = f"{left}->{right}", found.start()
        joined = _JOINED.search(low, at, begin) if left else None
        first, apart, sign, close = joined.groups() if joined else ("", "", "", "")
        if sign == "x" and f"{first}x{word}" in table:  # the pair; then what stands before it
            word, begin = f"{first}x{word}", joined.start()
            joined = _JOINED.search(low, at, begin)
            first, apart, sign, close = joined.groups() if joined else ("", "", "", "")
        listed = _LISTED.search(low, at, begin) if left and word in table else None
        if (
            word in table
            and joined
            and (not close or sign in "\u00d7*" or (sign == "x" and apart) or names_type(first))
        ):
            unread.append(f"{first}{sign}{word}")
            begin = joined.start()
        elif (
            listed
            and len(listed[1]) > 1  # a single letter is no type word of a text
            and names_type(listed[1])
            and not has_role(listed.start())
        ):
            mark = "," if "," in listed[2] else f" {listed[2].strip()} "
            unread.append(f"{listed[1]}{mark}{word}")
            begin = listed.start()
        elif word in table:
            labels.append(word)
        elif (left and not before) or (right and not after):
            unread.append(("" if before else left) + "->" + ("" if after else right))
        else:  # left to the sentence; the word after it may be the next arrow's input
            at = found.start(4) if right else found.end()
            continue
        low = low[:begin] + " " * (found.end() - begin) + low[found.end() :]
        at = found.end()
    if unread:
        questions.append(
            f"Kintsugi cannot read {', '.join(dict.fromkeys(unread))} as a problem type of "
            "TensileLite's typed-GEMM table. Which a_type, b_type, d_type and compute_type "
            "should the library use?"
        )
    elif len(set(labels)) > 1:
        questions.append(
            "The description names several problem types. Which one should the library use?"
        )
    elif labels:
        return low, labels[0]
    return low, None


def _label_roles(label, roles, free, questions):
    """The roles of a description that names ``label``, and its types without a role.

    The label gives all four types (``models.Types``, as the selection compares them). A role
    the rest of the text binds to another type is asked about; a type that is the label's is
    not one more type."""
    from . import models
    from .zeroshot import coverage

    types = models.Types.of(coverage.fields(label))
    named = {"a": types.a, "b": types.b, "d": types.d, "compute": types.compute}

    def same(char, name):
        # A bare 8-bit float is the label's encoding of it. TF32 math shows as the input type
        # of fp32 storage and is a way to accumulate, never an output type.
        tf32 = types.a == "X" and name != "d" and char in ("S", "X")
        return char == named[name] or _fnuz(char) == named[name] or tf32

    for role, char in roles.items():
        for name in ("a", "b") if role == "inputs" else (role,):
            if not same(char, name):
                questions.append(f"The description gives two values for {name}_type. Which type?")
    return {**roles, **named}, [c for c in free if not any(same(c, name) for name in named)]


def parse_text(text):
    """Read a request in English, then list what it assumed and what it still needs."""
    return finish(_read(text, Request()))


# Words that give a true or false value. "1" is left out because a bench option uses it for a mode.
BOOLEANS = {
    **dict.fromkeys(("true", "yes", "on", "enabled"), True),
    **dict.fromkeys(("false", "no", "off", "disabled", "none", "0"), False),
}


def _boolean(word):
    return BOOLEANS[word.lower()]


def _whole(word):
    if not word.isdecimal():
        raise ValueError(f"{word!r} is not a whole number")
    return int(word)


def _transposed(word):
    return {"n": False, "t": True}.get(word.lower(), BOOLEANS.get(word.lower()))


def _reader(kind):
    """The reader of one word for a dataclass field of this type, or None for a list."""
    types = set(get_args(kind)) or {kind}
    return next(
        (read for base, read in _BY_TYPE.items() if base in types),
        None,
    )


_BY_TYPE = {bool: _boolean, int: _whole, float: float, str: str.lower}
# How one word of a description becomes the value of each request field.
_READERS = {
    **{
        f.name: _reader(f.type)
        for f in fields(Request)
        if f.name in REQUEST_FIELDS and _reader(f.type)
    },
    **{key: _reader(f.type) for f in fields(GemmSpec) for key in [f.name] if key in SPEC_FIELDS},
    **dict.fromkeys(TYPE_FIELDS, type_char),
    **dict.fromkeys((*problem_words.PROBLEM_FLAGS, "mx"), _boolean),
    **{
        name: problem_words.scale_code if "scale_type" in name else _whole
        for name in problem_words.MX_PARAMS
    },
    **dict.fromkeys(problem_words.LAYOUT_FLAGS, _transposed),
}
# The names a description can assign. They are the fields and "swizzle", which only a
# description states (either operand or both, see ``_swizzle_names``).
_ASSIGNABLE = {**_READERS, "swizzle": _boolean}
_KEYS = {key.lower(): key for key in problem_words.WORDS}
_OPTIONS = {
    name.lower(): name for name in (*problem_words.BENCH_FIELDS, *problem_words.BENCH_UNUSED)
}
# Bench options a sentence would not hold by accident, written with "_" or an inner capital.
_DISTINCT = re.compile(
    r"(?<![\w-])("
    + "|".join(
        sorted(
            (re.escape(n) for n in _OPTIONS.values() if "_" in n or n[1:] != n[1:].lower()),
            key=len,
            reverse=True,
        )
    )
    + r")(?![\w-])"
)
_ASSIGNED = re.compile(r"(?<![\w-])(?:--)?([A-Za-z_][\w-]*)\s*([=:])\s*([^\s,;]+)")
_DASHED = re.compile(r"(?<!\S)--([A-Za-z][\w-]*)")
_API_NAME = re.compile(r"(?<![\w-])hipblaslt_\w+", re.IGNORECASE)


def _target(name):
    """What a written name selects, a request field, a ProblemType key or a bench option."""
    low = name.lower()
    if low in _ASSIGNABLE or low == "transpose":
        return low
    if low in _KEYS:
        return problem_words.TYPE_KEYS.get(_KEYS[low], _KEYS[low])
    option = _OPTIONS.get(low)
    return problem_words.BENCH_FIELDS.get(option, option)


def _alias_before(low, end):
    """The ProblemType key whose spelling ends at ``end``, and where that spelling starts."""
    found = [
        (match.start(), key)
        for key, pattern in problem_words.WORDS.items()
        for match in re.finditer(rf"(?<![a-z0-9])(?:{pattern})(?![a-z0-9])", low)
        if match.end() == end
    ]
    return min(found, default=(None, None))


def _literal(target, word):
    """``[(field, value)]`` for one word given to a request field; ValueError if it has none."""
    if target == "transpose":
        if word.lower() not in ("nn", "nt", "tn", "tt"):
            raise ValueError("transpose must be NN, NT, TN or TT")
        return [(name, op == "t") for name, op in zip(("trans_a", "trans_b"), word.lower())]
    try:
        value = _ASSIGNABLE[target](word)
    except KeyError:
        raise ValueError(f"{word!r} is not a value of {target}") from None
    choices = _CHOICES.get(target)
    if value is None or (choices and value not in choices):
        raise ValueError(f"{word!r} is not a value of {target}")
    if target == "batch":
        problem(1, 1, 1, value)
    if target in TYPE_FIELDS and _names_mx(word):
        return [(target, value), ("mx", True)]
    return [(target, value)]


def _selectors(text, request, zero_shot, properties):
    """Read the selectors of a description and return the text without them.

    A selector is a ``name=value`` pair, a ``--name`` flag, a hipblaslt-bench option or a
    ``HIPBLASLT_`` enumerator. A zero-shot request applies each one (``stated`` holds the values
    given per field or ProblemType key). Other requests only record the names they cannot use.
    """
    stated, spans = {}, []
    extra = request.problem_fields
    low = text.lower()

    def state(target, value, span=None):
        names = (target,)
        if target == "swizzle" and span:  # the operands its own clause names, as in prose
            names = _swizzle_names(_clause_at(low, span))
        for name in names:
            stated.setdefault(name, []).append(value)

    def unread(name, word, target):
        request.questions.append(
            f"Could not read {name}={word} in the description. Give {target} as a "
            "structured field?"
        )

    def free(span):
        return all(span[1] <= taken[0] or span[0] >= taken[1] for taken in spans)

    def following(end):
        """The word after a bare option, and where it ends."""
        found = re.compile(r"\s+([^\s,;=:]+)").match(text, end)
        return (found[1].rstrip(".)"), found.end()) if found else (None, end)

    def keyed(key, value):
        flag = problem_words.KEY_FLAGS.get(key)
        state(flag if flag and isinstance(value, bool) else key, value)

    def bare(name, span):
        target = _target(name)
        if target == "swizzle" and not zero_shot:
            target = None  # no field outside a zero-shot request, so an unknown option
        word, end = following(span[1])
        if target is None:
            extra["--" + name] = True
        elif target in problem_words.BENCH_UNUSED or target == "problems":
            extra[_OPTIONS[name.lower()]] = True
        elif not zero_shot:
            return
        elif target in problem_words.WORDS:
            try:  # in "--aux_type f16_r" the type that follows is the value
                keyed(target, type_char(word) if word else True)
                span = (span[0], end if word else span[1])
            except ValueError:
                keyed(target, True)
        elif _ASSIGNABLE[target] is _boolean:
            state(target, True, span)
        elif _ASSIGNABLE[target] is _transposed:
            value = {"n": False, "t": True}.get((word or "").lower())
            state(target, True if value is None else value)
            span = (span[0], span[1] if value is None else end)
        elif name.lower() == target:
            return  # a field named in a sentence, which the English reader takes
        else:
            try:
                for field_name, value in _literal(target, word or ""):
                    state(field_name, value)
                span = (span[0], end)
            except ValueError:
                return
        spans.append(span)

    for found in _API_NAME.finditer(text):
        meaning = problem_words.api(found[0])
        if zero_shot and isinstance(meaning, dict):
            for target, value in meaning.items():
                if target in problem_words.WORDS:
                    keyed(target, value)
                else:
                    state(target, value)
        else:
            extra[found[0].upper()] = True
        spans.append(found.span())
    for found in _ASSIGNED.finditer(text) if zero_shot else ():
        name, sign, word = found[1], found[2], found[3].rstrip(".)\"'")
        span, target = found.span(), _target(name)
        if not free(span):
            continue
        if sign == ":" and target == "swizzle":
            continue  # a sentence, which the English reader takes with its negations and operands
        if target is None:
            begin, target = _alias_before(low, found.end(1))
            if target is not None:
                span = (begin, span[1])
                target = problem_words.TYPE_KEYS.get(target, target)
        if target is None:
            if sign == ":" or len(name) == 1:
                continue  # a sentence, or a size letter the English reader takes
            if name.lower() in properties:
                unread(name, word, "it")
            else:
                extra[name] = word
        elif target in problem_words.BENCH_UNUSED or target == "problems":
            extra[_OPTIONS.get(name.lower(), name)] = word
        elif target in problem_words.WORDS:
            keyed(target, BOOLEANS.get(word.lower(), word))
        else:
            try:
                for field_name, value in _literal(target, word):
                    state(field_name, value, span)
            except (ValueError, OverflowError):
                unread(name, word, "swizzle_a or swizzle_b" if target == "swizzle" else target)
        spans.append(span)
    for found in _DASHED.finditer(text):
        if free(found.span()):
            bare(found[1], found.span())
    for found in _DISTINCT.finditer(text):
        if free(found.span()):
            bare(found[1], found.span())
    for begin, end in spans:
        text = text[:begin] + " " * (end - begin) + text[end:]
    return text, stated


_UNSET = object()


def _apply(stated, request):
    """Set what the selectors state; a field given two values becomes a question."""
    spec, extra = request.spec, request.problem_fields
    for target, values in stated.items():
        if target in SPEC_FIELDS:
            current = getattr(spec, SPEC_FIELDS[target])
            current = _UNSET if current is None else current
        elif target in REQUEST_FIELDS:
            current = getattr(request, target)
            current = _UNSET if current == getattr(Request(), target) else current
        else:
            current = extra.get(target, _UNSET)
        distinct = {*values, *(() if current is _UNSET else (current,))}
        if target in problem_words.WORDS and len(distinct) > 1:
            distinct.discard(True)  # a named value says more than the bare key
        if len(distinct) > 1:
            listed = ", ".join(sorted(map(str, distinct)))
            request.questions.append(
                f"The description gives {target} more than once ({listed}). Which value?"
            )
            continue
        value = distinct.pop()
        if target in SPEC_FIELDS:
            setattr(spec, SPEC_FIELDS[target], value)
        elif target in REQUEST_FIELDS:
            setattr(request, target, value)
            request.stated.append(target)
        else:
            extra[target] = value


def _swizzle_names(low):
    """The fields a swizzle stated without an operand sets. They are both operands' when the
    description names them together ("A/B swizzle", "swizzled inputs"), else either's."""
    if re.search(r"\ba\s*(?:/|and|&)\s*b\b|swizzled inputs\b", low):
        return ("swizzle_a", "swizzle_b")
    return ("swizzle",)


def _read_problem_fields(low, request, roles, questions, marked=None):
    """Keep even selectors which have no equivalent in the shipped-library GemmSpec."""

    def flag(text, words, name, questions):  # every feature of this text, with its marks
        return _flag(text, words, name, questions, marked)

    spec = request.spec
    extra = request.problem_fields
    words = problem_words.WORDS
    for name, key in problem_words.SPEC_FLAGS.items():
        setattr(spec, name, flag(low, words[key], name, questions))
    for name, key in problem_words.PROBLEM_FLAGS.items():
        value = flag(low, words[key], name, questions)
        if value is not None:
            extra[name] = value
    for name, key in problem_words.LAYOUT_FLAGS.items():  # "transA", "TransposeB"
        value = flag(low, words[key], name, questions)
        if value is not None and getattr(spec, name) is None:
            setattr(spec, name, value)
        elif value is not None and getattr(spec, name) != value and questions is not None:
            questions.append(f"The description gives two values for {name}. Which layout?")
    if spec.scale_ab:
        mode = re.search(r"\b(scalar|vector)\s+(?:a/b|scal)|scal\w*\s*[=:]\s*(scalar|vector)", low)
        if mode:
            extra["scale_ab_mode"] = (mode[1] or mode[2]).title()
    swizzle = flag(low, _SWIZZLE, "swizzle", questions)
    if swizzle is not None:
        names = _swizzle_names(low)
        if len(names) > 1 or not ("swizzle_a" in extra or "swizzle_b" in extra):
            extra.update(dict.fromkeys(names, swizzle))
    mx = flag(low, problem_words.MX, "mx", questions)
    extra.update(problem_words.mx_fields(low, mx))
    for key, values in problem_words.VALUES.items():
        chosen = set()
        for literal, pattern in values.items():
            value = flag(low, pattern, key, questions)
            if value is not None and literal.lower() in BOOLEANS:
                # A negated true-or-false word states the other value ("no pointer array").
                chosen.add(_boolean(literal) is value)
            elif value is not None:
                chosen.add(literal if value else False)
        if len(chosen) > 1 and not all(isinstance(value, bool) for value in chosen):
            chosen.discard(False)  # "GemmA2A, not A2AGemm" names one value
        if len(chosen) > 1 and questions is not None:
            questions.append(f"The description gives several values for {key}. Which one?")
        if chosen:
            extra[key] = sorted(chosen, key=str)[0]
    types = {"a": "DataTypeA", "b": "DataTypeB", "d": "DestDataType", "compute": "ComputeDataType"}
    parsed = {
        *problem_words.SPEC_FLAGS.values(),
        *problem_words.PROBLEM_FLAGS.values(),
        *problem_words.LAYOUT_FLAGS.values(),
        *(key for name, key in problem_words.MX_PARAMS.items() if name in extra),
        *(key for name, key in types.items() if name in roles),
    }
    for key, pattern in words.items():
        if key in parsed:
            continue
        value = flag(low, pattern, key, questions)
        if value is None:
            continue
        if extra.get(key, value) is not value and value is False and questions is not None:
            questions.append(f"The description both requests and disables {key}. Which setting?")
        if key not in extra or value is False:
            extra[key] = value


def _read(text, request, *, zero_shot=False, properties=()):
    """Fill ``request`` with what the text states, and nothing else."""
    request.text = text
    plain, stated = _selectors(text, request, zero_shot, properties)
    low = " " + plain.lower().replace("\n", " ") + " "
    # The same text with its line ends kept and each selector it lost as line ends.
    marked = ("\n" if kept == " " and not was.isspace() else kept for kept, was in zip(plain, text))
    marked = " " + "".join(marked).lower() + " "
    spec = request.spec
    notes = request.assumptions
    conflicts = request.questions if zero_shot else None

    named = [
        arch
        for pattern, arch in DEVICE_ARCHS
        if re.search(rf"(?<![a-z0-9]){pattern}(?![0-9])", low)
    ]
    arches = re.findall(r"(?<![a-z0-9])(gfx[0-9]{2,4}[a-z]?(?:-strict)?)(?![a-z0-9-])", low)
    if zero_shot and len({*named, *arches, *stated.get("arch", ())}) > 1:
        request.questions.append("The description names multiple targets. Which arch?")
    if named or arches:
        request.arch = (arches or named)[0]
    match = re.search(rf"{_NUM}\s*(?:cus|compute\s+units)(?![a-z])", low)
    if match:
        request.compute_units = _number(match.group(1))
        request.stated.append("compute_units")

    if _ALL_TYPES.search(low):
        request.all_types = True
    if zero_shot:
        low, request.label = _label(low, conflicts)
    stated_roles, free = _type_roles(low, conflicts, bool(request.label))
    roles = stated_roles
    if request.label:
        roles, free = _label_roles(request.label, stated_roles, free, conflicts)
    spec.a = roles.get("a") or spec.a
    spec.b = roles.get("b") or spec.b
    spec.d = roles.get("d") or spec.d
    spec.compute = roles.get("compute") or spec.compute
    if spec.a is None and roles.get("inputs"):
        spec.a = roles["inputs"]
    if spec.a is None and free and "a_type" not in stated:
        spec.a = free[0]
        notes.append(f"input type {TYPE_NAMES.get(free[0], free[0])}: the first type named")
    if zero_shot and set(free) - {spec.a}:
        request.questions.append(
            "Several data types have no unambiguous role. Which a_type, b_type, d_type and "
            "compute_type should the library use?"
        )

    layout = re.search(
        r"(?<![a-z0-9])(nn|nt|tn|tt)(?:\s+(?:layout|gemm|matmul|case))?(?![a-z0-9])", low
    )
    if layout and re.search(
        rf"(?<![a-z0-9]){layout.group(1)}(?:\s+(?:layout|gemm|matmul|case)|(?=[ ,.;]))", low
    ):
        spec.trans_a = layout.group(1)[0] == "t"
        spec.trans_b = layout.group(1)[1] == "t"
    for name, letter in (("trans_a", "a"), ("trans_b", "b")):
        negative = (
            rf"(?:{_NEGATION}|non)[\s-]*transpose[sd]?\s+(?:of\s+)?{letter}(?![a-z])|"
            rf"(?<![a-z]){letter}\s+(?:is\s+)?(?:not|un)[\s-]*transposed"
        )
        positive = rf"(?<![a-z]){letter}\s+(?:is\s+)?transposed|transpose[sd]?\s+(?:of\s+)?{letter}(?![a-z])"
        if re.search(negative, low):
            setattr(spec, name, False)
        elif re.search(positive, low):
            setattr(spec, name, True)

    _read_problem_fields(low, request, stated_roles, conflicts, marked)
    kinds = set(re.findall(r"(?<![a-z])d?(relu|gelu|swish|silu|clamp)(?![a-z])", low))
    other = set(re.findall(r"(?<![a-z])(sigmoid|tanh)(?![a-z])", low)) if zero_shot else set()
    if spec.activation is not False and spec.activation_type is None:
        if len(kinds) == 1 and not other:
            spec.activation_type = {"silu": "swish"}.get(*kinds, *kinds)
        elif len(kinds | other) > 1 and zero_shot:
            request.questions.append(
                "The description names several activations. Which activation_type?"
            )
        elif other:
            # hipBLASLt has no problem type for it; the literal matches no library.
            request.problem_fields["ActivationType"] = other.pop()
    source = re.search(
        r"bias[ _-]*(?:source|src|from|on)\s*(?:=|:|is)?\s*(?:matrix\s+)?([abd])(?![a-z])"
        r"|(?<![a-z])bgrad([ab])(?![a-z])",
        low,
    )
    if source:
        spec.bias_source = source.group(1) or source.group(2)
        request.problem_fields.pop("BiasSrc", None)

    sizes = []
    for found in re.finditer(
        rf"(?<![a-z0-9]){_NUM}\s*[x×]\s*{_NUM}\s*[x×]\s*{_NUM}(?:\s*[x×]\s*{_NUM})?", low
    ):
        values = [_number(group) for group in found.groups() if group]
        sizes.append(problem(*values))
    named = {}
    for name in ("m", "n", "k"):
        found = re.search(rf"(?<![a-z0-9_]){name}\s*(?:=|:|is|of)?\s*{_NUM}(?![a-z0-9])", low)
        if found:
            named[name] = _number(found.group(1))
    batches = re.findall(
        rf"(?<![a-z])batch(?:es|[\s_-]*(?:count|size))?\s*(?:=|:|of|is)?\s*(-?){_NUM}([a-z0-9_]*)",
        low,
    )
    batches += [(*found, "") for found in re.findall(rf"(?<![a-z0-9])(-?){_NUM}\s+batches\b", low)]
    if zero_shot and any(rest for _, _, rest in batches):
        request.questions.append(
            "Could not read the batch count in the description. Give batch as a structured field?"
        )
    try:
        counts = [_number(sign + number) for sign, number, _ in batches]
    except (ValueError, OverflowError):
        raise ValueError(f"batch must be an integer from 1 to {MAX_BATCH}") from None
    if zero_shot and len(set(counts)) > 1:
        request.questions.append("The batch counts disagree. Which batch count?")
    batch = counts[0] if counts else None
    if len(named) == 3:
        sizes.append(problem(named["m"], named["n"], named["k"], batch or 1))
    elif batch is not None:
        sizes = [dict(size, batch=batch) if size["batch"] == 1 else size for size in sizes]
    if named and len(named) < 3:
        request.stated.append("dimensions")  # M, N or K alone gives no size, but it is a constraint
    if batch is not None:
        problem(1, 1, 1, batch)  # range check
        request.batch = batch
        request.stated.append("batch")
    if sizes:
        request.problems = sizes

    _read_targets(low, request)

    no_gpu, gpu_yes = _gpu_intent(low)
    request.no_gpu = no_gpu
    library = re.search(r"librar(?:y|ies)|coverage|every size|all sizes", low)
    if library:
        request.mode = "library"
        if gpu_yes and not no_gpu:
            request.questions.append(
                "A library build runs on the CPU only. Build the library without a GPU (mode "
                "'library'), or time kernels on your GPU for given sizes (mode 'gpu')?"
            )
    elif no_gpu and gpu_yes:
        request.questions.append(
            "The request both rules out a GPU and asks for GPU runs. Should Kintsugi run on the "
            "GPU (mode 'gpu') or on the CPU only (mode 'analytical')?"
        )
    elif (no_gpu and not zero_shot) or re.search(
        r"analytical(?:ly)?|predict(?:ed|ion)?\s+only|model\s+only", low
    ):
        request.mode = "analytical"
    elif gpu_yes:
        request.mode = "gpu"
    if no_gpu:
        notes.append("no GPU: only CPU backends")

    _read_backend(low, request)
    _apply(stated, request)
    if request.mode == "gpu" and request.backend == "auto":
        request.backend = "gpu"
    return request


def _read_targets(low, request):
    """Target efficiency and what it is measured against, time budget and kernel cap."""
    found = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", low)
    if found:
        request.stated.append("target_efficiency")
        value = float(found.group(1)) / 100
        if 0 < value <= 1:
            request.target_efficiency = value
        else:
            request.questions.append(
                f"The target {found.group(1)}% is not between 0 and 100%: which target?"
            )
        after = low[found.end() : found.end() + 40]
        if re.match(
            r"\s*(?:or\s+(?:above|more|better)\s+)?of\s+(?:the\s+)?(?:roofline|peak)", after
        ):
            request.efficiency_reference = "roofline"
            request.stated.append("efficiency_reference")
        elif re.match(r"\s*(?:or\s+(?:above|more|better)\s+)?of\s+(?:the\s+)?best", after):
            request.efficiency_reference = "best_kernel"
            request.stated.append("efficiency_reference")
    durations = list(_DURATION.finditer(low))
    if durations and re.search(
        r"within|budget|in\s+under|under|at\s+most|limit|max(?:imum)?|(?<![a-z])in\s|take|spend|allow",
        low,
    ):
        # Add up one run of durations ("1 hour 30 minutes", "1 hour and 30 minutes").
        total, previous = 0.0, None
        for found in durations:
            if previous is not None and not re.fullmatch(
                r"[\s,]*(?:and\s+)?", low[previous.end() : found.start()]
            ):
                break
            amount, unit = _amount(found.group(1)), found.group(2)
            total += amount * (3600 if unit.startswith("h") else 60 if unit.startswith("m") else 1)
            previous = found
        if total > 0:
            request.time_budget_s = total
            request.stated.append("time_budget_s")
    found = re.search(
        rf"(?:at most|up to|max(?:imum)?(?: of)?|no more than)\s+{_NUM}\s+(?:kernels|candidates|solutions)",
        low,
    )
    if found:
        request.max_kernels = _number(found.group(1))
        request.stated.append("max_kernels")
    # The rules above read some wordings into a field. A duration or a kernel count in any other
    # wording is still stated, so a build that takes neither asks about it instead of dropping it.
    if "time_budget_s" not in request.stated and any(
        found.group(1)[0].isdigit() or len(found.group(2)) > 1 for found in durations
    ):
        request.stated.append("duration")
    if "max_kernels" not in request.stated and _KERNEL_COUNT.search(low):
        request.stated.append("kernel_count")


def _read_backend(low, request):
    """The analytical backend named and not negated; a question when several are."""
    text = re.sub(
        r"\d+(?:\.\d+)?\s*(?:%|percent)\s*(?:or\s+\w+\s+)?of\s+(?:the\s+)?roofline", " ", low
    )
    named = []
    for clause in _clauses(text):
        for word, backend in (
            (r"formocast", "formocast"),
            (r"origami(?:[\s-]+(?:analytical|model))?", "origami-analytical"),
            (r"roofline", "roofline"),
        ):
            for found in re.finditer(rf"(?<![a-z]){word}(?![a-z-])", clause):
                if backend == "origami-analytical" and re.match(
                    r"\s+(?:\w+\s+)?librar", clause[found.end() :]
                ):
                    continue  # "an Origami library" names the output, not the model
                if _negated_in_clause(clause, found.start()):
                    continue
                if backend not in named:
                    named.append(backend)
    if named:
        request.stated.append("backend")
    if len(named) == 1:
        request.backend = named[0]
    elif len(named) > 1:
        request.questions.append(
            f"The request names several analytical backends ({', '.join(named)}): which one?"
        )


def finish(request):
    """List the values still assumed or missing, fill defaults, and validate the request.

    Never guesses the mode or architecture. A library build gets a 600 s budget by default and
    every request the ``best_kernel`` efficiency reference. Raises ValueError on an unknown or
    out-of-range field.
    """
    request.mark_stated()
    spec = request.spec
    notes = request.assumptions
    if request.arch is None:
        request.questions.append(
            "Which GPU architecture should the kernels target (for example gfx942 for MI300X, gfx950 for MI355X)?"
        )
    if request.all_types:
        named = spec.a or spec.b
        if named is not None:
            request.questions.append(
                f"The request names {TYPE_NAMES.get(named, named)} and all data types: build "
                "that type only, or one library for every data type?"
            )
        elif request.mode not in (None, "library"):
            request.questions.append(
                f"All data types applies to a library build; mode '{request.mode}' works on "
                "one type. Which input data type, or a library build instead?"
            )
        else:
            notes.append(
                "data types: every input type the architecture's shipped logic serves, one "
                "library each"
            )
    elif spec.a is None:
        request.questions.append("Which input data type (for example bf16, fp16, fp8, fp32)?")
    if request.mode is None and not any(
        question.startswith("The request both") for question in request.questions
    ):
        request.questions.append(
            "Which mode: 'gpu' (time kernels on a GPU you have), 'analytical' (CPU only: choose "
            "kernels with an analytical model and write a logic YAML), or 'library' (CPU only: "
            "build a complete Origami library that covers many sizes)?"
        )
    if request.mode in ("gpu", "analytical") and not request.problems:
        request.questions.append("Which problem sizes (M, N, K and batch)?")
    if request.mode == "gpu" and request.no_gpu:
        request.questions.append(
            "The request rules out a GPU, but mode 'gpu' times kernels on one. Run on the GPU, "
            "or on the CPU only (mode 'analytical')?"
        )
    if request.backend == "gpu" and request.no_gpu:
        request.questions.append(
            "The request rules out a GPU but names the gpu backend: which backend?"
        )
    if request.mode == "library" and request.time_budget_s is None:
        if request.all_types:  # left unset, so each data type gets the default
            notes.append("time budget: 600 seconds per data type (default)")
        else:
            notes.append("time budget: 600 seconds (default)")
            request.time_budget_s = 600.0
    goal = (
        request.mode == "library"
        and request.text
        and _PERFORMANCE_GOAL.search(request.text.lower())
    )
    if request.efficiency_reference is None:
        request.efficiency_reference = "best_kernel"
        if request.mode == "library":
            notes.append(f"efficiency reference: {REFERENCE_WORDS['best_kernel']} (default)")
    if goal:
        reference = request.efficiency_reference
        if reference in EFFICIENCY_REFERENCES:  # an unknown one is refused below
            reference = REFERENCE_WORDS[reference]
        # Sizes are added only to a coverage the build generates, not to requested sizes.
        added = "" if request.problems else "the coverage adds small and irregular sizes, and "
        notes.append(
            "performance goal: not a selection parameter. The selection target stays "
            f"{request.target_efficiency:.0%} of {reference}; {added}each result reports its "
            "roofline efficiency. Only a GPU measurement can show how close the library comes "
            "to peak."
        )
    resolved = spec.resolved(request.arch)
    if spec.d is None and resolved.d:
        notes.append(f"output type {TYPE_NAMES.get(resolved.d, resolved.d)}: same as the input")
    if spec.compute is None and resolved.compute:
        notes.append(
            f"compute type {TYPE_NAMES.get(resolved.compute, resolved.compute)}: the usual accumulator"
        )
    for name, label in (("trans_a", "A not transposed"), ("trans_b", "B not transposed")):
        if getattr(spec, name) is None:
            notes.append(f"{label} unless a shipped variant needs otherwise (layout not given)")
    for name in problem_words.SPEC_FLAGS:
        if getattr(spec, name) is None:
            notes.append(
                f"{name.replace('_', ' ')}: not requested; the plainest shipped variant is preferred"
            )
    if request.backend not in BACKENDS:
        raise ValueError(
            f"unknown backend {request.backend!r}; expected one of {', '.join(BACKENDS)}"
        )
    if request.mode is not None and request.mode not in MODES:
        raise ValueError(f"unknown mode {request.mode!r}; expected one of {', '.join(MODES)}")
    if request.efficiency_reference not in EFFICIENCY_REFERENCES:
        raise ValueError(
            f"unknown efficiency_reference {request.efficiency_reference!r}; expected one of "
            f"{', '.join(EFFICIENCY_REFERENCES)}"
        )
    if not 0 < request.target_efficiency <= 1:
        raise ValueError("target efficiency must be in (0, 1]")
    if request.time_budget_s is not None and not 0 < request.time_budget_s <= MAX_BUDGET_S:
        raise ValueError(f"time budget must be in (0, {MAX_BUDGET_S}] seconds")
    if request.max_kernels is not None and not 0 < request.max_kernels <= 100000:
        raise ValueError("max_kernels must be a positive integer")
    if spec.activation_type is not None and spec.activation_type not in ACTIVATIONS:
        raise ValueError(f"activation_type must be one of {', '.join(ACTIVATIONS)}")
    if spec.bias_source is not None and spec.bias_source not in ("a", "b", "d"):
        raise ValueError("bias_source must be a, b or d")
    return request


# What a target efficiency is measured against, and how a sentence names each ("80% of the
# roofline bound"). The candidate kernels of a request are the generator-checked kernels of
# the shipped logic files of its problem type.
EFFICIENCY_REFERENCES = ("best_kernel", "roofline")
REFERENCE_WORDS = {
    "best_kernel": "the best candidate kernel at each size",
    "roofline": "the roofline bound",
}
ACTIVATIONS = ("relu", "gelu", "swish", "clamp")
MAX_BUDGET_S = 7 * 24 * 3600.0
_CHOICES = {
    "mode": MODES,
    "backend": BACKENDS,
    "efficiency_reference": EFFICIENCY_REFERENCES,
    "activation_type": ACTIVATIONS,
    "bias_source": ("a", "b", "d"),
}


def from_arguments(arguments, *, zero_shot=False, properties=()):
    """A request from a tool's arguments. Structured fields override the description, and a
    zero-shot request asks about conflicts.

    ``properties`` are the names a tool accepts as structured fields. A zero-shot description
    that gives one as ``name=value`` without a reader for it gets a question.
    """
    arguments = dict(arguments or {})
    text = arguments.pop("description", None)
    request = Request()
    if arguments.get("transpose"):
        layout = str(arguments.pop("transpose")).lower()
        if layout not in ("nn", "nt", "tn", "tt"):
            raise ValueError("transpose must be NN, NT, TN or TT")
        for name, op in zip(("trans_a", "trans_b"), layout):
            if arguments.setdefault(name, op == "t") != (op == "t") and zero_shot:
                request.questions.append(f"transpose conflicts with {name}. Which layout?")
    if text is not None:
        _read(text, request, zero_shot=zero_shot, properties=properties)
    if zero_shot:
        request.mark_stated()
        prose = request.constraints()
    for key, name in SPEC_FIELDS.items():
        if arguments.get(key) is not None:
            value = arguments[key]
            if key in TYPE_FIELDS:
                if _names_mx(value):
                    request.problem_fields["mx"] = True
                try:
                    value = type_char(value)
                except ValueError as error:
                    raise ValueError(f"Invalid {key}. {error}") from None
            elif name in ("activation_type", "bias_source"):
                value = str(value).lower()
            elif type(value) is not bool:
                raise ValueError(f"{key} must be true or false, not {value!r}")
            setattr(request.spec, name, value)
    for name in (*problem_words.PROBLEM_FLAGS, *problem_words.MX_PARAMS):
        if name in arguments:
            value = arguments[name]
            if "scale_type" in name:
                value = problem_words.scale_code(value)
            request.problem_fields[name] = value
    if problem_words.MX_PARAMS.keys() & request.problem_fields.keys():
        request.problem_fields["mx"] = True
    if "mx" in arguments:
        if request.problem_fields.get("mx") and not arguments["mx"]:
            request.questions.append("mx=false conflicts with the MX type or scales. Which mode?")
        request.problem_fields["mx"] = arguments["mx"]
    if "batch" in arguments:
        problem(1, 1, 1, arguments["batch"])
    if "problems" in arguments:
        arguments["problems"] = problems_from(arguments["problems"])
    if arguments.get("all_types") is not None:
        if type(arguments["all_types"]) is not bool:
            raise ValueError(f"all_types must be true or false, not {arguments['all_types']!r}")
    for key in REQUEST_FIELDS:
        if arguments.get(key) is not None:
            setattr(request, key, arguments[key])
            request.stated.append(key)
    if zero_shot and request.mode is None and request.no_gpu:
        # Ruling out a GPU names no mode. It means the CPU mode only when no field names one.
        request.mode = "analytical"
    if request.arch is not None:
        request.arch = str(request.arch).lower()
    if request.compute_units is not None and (
        type(request.compute_units) is not int or not 0 < request.compute_units < 1 << 16
    ):
        raise ValueError("compute_units must be a positive integer")
    finish(request)
    if zero_shot:
        for key, value in request.constraints().items():
            if key in prose and prose[key] != value:
                request.questions.append(
                    f"{key} conflicts with the description ({value!r} and {prose[key]!r}). Which value?"
                )
    return request
