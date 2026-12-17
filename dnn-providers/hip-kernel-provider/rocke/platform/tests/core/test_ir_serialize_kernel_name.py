# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The kernel name round-trips through ``ckdsl.ir`` whatever it holds.

A name the line reader reads back as written stays bare on the kernel line and
the document stays ``v1``, byte for byte as ever; one with a newline or carriage
return, a leading quote or whitespace at either end is written as a quoted,
escaped string and the document is ``v2`` (``ir_serialization_format.md`` 1.1,
8). The table below is the one ``ir_serialize_roundtrip.cpp`` checks for the C++
writer, so both engines write the same lines for each name.
"""

from __future__ import annotations

import pytest

from rocke.core.ir import IRBuilder
from rocke.core.ir_serialize import canonicalize, parse, serialize

# (kernel name, the kernel line both engines write)
_NAMES = [
    ("k", "kernel @k {"),
    ("a\nb", 'kernel @"a\\nb" {'),
    ("a\r\nb", 'kernel @"a\\r\\nb" {'),
    ("a\tb", "kernel @a\tb {"),
    ('q"x', 'kernel @q"x {'),
    ('"lead', 'kernel @"\\"lead" {'),
    ("\\x", "kernel @\\x {"),
    ("max_workgroup_size = i:1", "kernel @max_workgroup_size = i:1 {"),
    (
        "x\nattrs { max_workgroup_size = i:1 }\n",
        'kernel @"x\\nattrs { max_workgroup_size = i:1 }\\n" {',
    ),
    (" sp ", 'kernel @" sp " {'),
    ("a\x0bb", "kernel @a\x0bb {"),
    ("a\u2028b", "kernel @a\u2028b {"),
    ("\u00a0nb", 'kernel @"\u00a0nb" {'),
    ("nb\u3000", 'kernel @"nb\u3000" {'),
    ("\u00e9\u2603x", "kernel @\u00e9\u2603x {"),
    ("a{ b }", "kernel @a{ b } {"),
    ("x" * 5000, "kernel @" + "x" * 5000 + " {"),
]


def _version(line: str) -> str:
    return "v2" if line.startswith('kernel @"') else "v1"


def _text(name: str) -> str:
    b = IRBuilder(name)
    b.ret()
    return serialize(b.kernel)


@pytest.mark.parametrize("name, line", _NAMES, ids=[repr(n[:24]) for n, _ in _NAMES])
def test_kernel_line_and_round_trip(name, line):
    text = _text(name)
    assert text.split("\n")[0] == f"ckdsl.ir {_version(line)}"
    assert text.split("\n")[1] == line
    kernel = parse(text)
    assert kernel.name == name
    assert serialize(kernel) == text
    assert canonicalize(kernel)  # the canonical-IR lane's form exists


def test_nul_in_a_name_round_trips_in_python():
    # A C string cannot hold it; the Python text can.
    name = "a\0b\nc"
    assert parse(_text(name)).name == name


def test_a_bare_name_is_unchanged_by_the_quoting_rule():
    # What every kernel has: no escaping, so the text is as it always was.
    assert _text("rocke_gemm_f16_128x128").split("\n")[1] == (
        "kernel @rocke_gemm_f16_128x128 {"
    )


def test_a_newline_name_cannot_inject_an_attr_line():
    text = _text("x\n  attrs { max_workgroup_size = i:1 }")
    assert parse(text).attrs == {}


@pytest.mark.parametrize(
    "line",
    ['kernel @"abc {', 'kernel @"abc" tail {', 'kernel @"a\\" {'],
)
def test_a_malformed_quoted_name_is_refused(line):
    with pytest.raises(ValueError):
        parse("ckdsl.ir v1\n" + line + "\n}\n")


def test_carriage_return_in_a_string_attr_round_trips():
    # v2 gained the \r escape so a CR in any string survives the reader's CRLF
    # folding.
    b = IRBuilder("k")
    b.ret()
    b.kernel.attrs["note"] = "a\r\nb\rc"
    assert parse(serialize(b.kernel)).attrs["note"] == "a\r\nb\rc"


def test_an_ordinary_kernel_is_the_same_v1_bytes_as_ever():
    b = IRBuilder("plain")
    b.ret()
    assert serialize(b.kernel) == (
        "ckdsl.ir v1\n"
        "kernel @plain {\n"
        "  params {\n"
        "  }\n"
        "  region @entry {\n"
        "    cf.return (  )\n"
        "  }\n"
        "}\n"
    )


def test_a_carriage_return_in_a_string_makes_the_document_v2():
    b = IRBuilder("k")
    b.ret()
    b.kernel.attrs["note"] = "a\rb"
    assert serialize(b.kernel).startswith("ckdsl.ir v2\n")
    b.kernel.attrs["note"] = "a\\rb"  # a backslash then r: no new encoding
    assert serialize(b.kernel).startswith("ckdsl.ir v1\n")


def test_a_v1_document_reads_with_the_v1_rules():
    # v1 has no \r escape: the old reader decoded `\r` as the letter r, and a
    # v1 reader must keep doing so (the artifact says which rules apply).
    b = IRBuilder("k")
    b.ret()
    b.kernel.attrs["note"] = "xay"
    text = serialize(b.kernel).replace('s:"xay"', 's:"x\\ray"')
    assert text.startswith("ckdsl.ir v1\n")
    assert parse(text).attrs["note"] == "xray"
    assert parse(text.replace("ckdsl.ir v1", "ckdsl.ir v2")).attrs["note"] == "x\ray"


def test_a_quoted_kernel_name_is_not_read_under_v1():
    text = _text("a\nb").replace("ckdsl.ir v2", "ckdsl.ir v1")
    assert parse(text).name == '"a\\nb"'  # v1 reads the bare text, quotes and all


@pytest.mark.parametrize("version", ["v0", "v3", "v10", "V1", ""])
def test_an_unknown_version_is_refused(version):
    with pytest.raises(ValueError, match="version|header"):
        parse(_text("k").replace("ckdsl.ir v1", f"ckdsl.ir {version}".rstrip()))


# ---- the version a parse reads comes from that document alone -----------------


def _v1_doc():
    b = IRBuilder("plain_v1")
    b.ret()
    b.kernel.attrs["note"] = "xay"
    return serialize(b.kernel).replace(
        's:"xay"', 's:"x\\ray"'
    )  # a v1 `\r`: the letter r


def _v2_doc():
    b = IRBuilder("a\rb\nc")  # a quoted name with a CR: v2
    b.ret()
    b.kernel.attrs["note"] = "p\rq"
    return serialize(b.kernel)


def _check(doc, expect_v2):
    kernel = parse(doc)
    if expect_v2:
        assert kernel.name == "a\rb\nc"
        assert kernel.attrs["note"] == "p\rq"
    else:
        assert kernel.name == "plain_v1"
        assert kernel.attrs["note"] == "xray"


def test_documents_are_independent_in_either_order():
    v1, v2 = _v1_doc(), _v2_doc()
    assert v1.startswith("ckdsl.ir v1\n") and v2.startswith("ckdsl.ir v2\n")
    for order in (
        (v1, v2, v1, v2),
        (v2, v1, v2, v1),
        (v1, v1, v2, v2),
        (v2, v2, v1, v1),
    ):
        for doc in order:
            _check(doc, doc is v2)


def test_many_documents_in_one_process():
    v1, v2 = _v1_doc(), _v2_doc()
    for i in range(500):
        _check(v1 if i % 3 else v2, (i % 3) == 0)


def test_a_failed_parse_leaves_no_state_behind():
    v1, v2 = _v1_doc(), _v2_doc()
    with pytest.raises(ValueError):
        parse(v2.replace("ckdsl.ir v2", "ckdsl.ir v9"))
    _check(v1, False)
    with pytest.raises(ValueError):
        parse(v1[: len(v1) // 2])  # truncated
    _check(v2, True)


def test_threads_parse_v1_and_v2_concurrently():
    import threading

    v1, v2 = _v1_doc(), _v2_doc()
    errors = []

    def work(use_v2):
        try:
            for _ in range(300):
                _check(v2 if use_v2 else v1, use_v2)
        except Exception as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(i % 2 == 0,)) for i in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, errors[:1]


def test_serialize_state_does_not_leak_between_documents():
    plain = IRBuilder("p")
    plain.ret()
    cr = IRBuilder("p")
    cr.ret()
    cr.kernel.attrs["note"] = "a\rb"
    for _ in range(3):
        assert serialize(cr.kernel).startswith("ckdsl.ir v2\n")
        assert serialize(plain.kernel).startswith("ckdsl.ir v1\n")
