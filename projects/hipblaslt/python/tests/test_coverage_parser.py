# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The enum parser, on synthetic preprocessed text with each form the headers use.

Without this, a parser that silently drops values would make the coverage checks look perfect.
"""

import pytest

from hipblaslt._coverage import parse_enums

SYNTHETIC = """
typedef enum
{
    A_ZERO,
    A_TWO = 2,
    A_OR = A_TWO | 0x10,
    A_SHIFT = (1 << 5),
    A_LAST = 200,
} enumA_t;

typedef enum enumB_tag {
  B_ONE = 1,
  B_TWO = 2
} enumB_t;

namespace ns
{
    enum class GemmLike : int
    {
        G_ONE = 1,
        G_TWO = 2,
    };
}
"""


def test_values_with_and_without_initializers_and_a_trailing_comma():
    assert parse_enums(SYNTHETIC)["enumA_t"] == [
        "A_ZERO",
        "A_TWO",
        "A_OR",
        "A_SHIFT",
        "A_LAST",
    ]


def test_typedef_enum_with_a_tag():
    assert parse_enums(SYNTHETIC)["enumB_t"] == ["B_ONE", "B_TWO"]


def test_enum_class_in_a_namespace():
    assert parse_enums(SYNTHETIC)["GemmLike"] == ["G_ONE", "G_TWO"]


def test_select_skips_enums_it_rejects_even_unreadable_ones():
    # Preprocessed text includes standard-library enums the parser can't read.
    text = SYNTHETIC + "\nenum class _Std { _X = f(1, 2) };\n"
    assert set(parse_enums(text, select=lambda n: n.startswith("enum"))) == {
        "enumA_t",
        "enumB_t",
    }
    with pytest.raises(ValueError, match="_Std"):
        parse_enums(text)


@pytest.mark.parametrize(
    "decl, name",
    [
        ("enum class A : unsigned int { A_ONE, A_TWO };", "A"),
        ("enum Plain { P_ONE, P_TWO };", "Plain"),
        ("typedef enum : int { T_ONE, T_TWO } Typed_t;", "Typed_t"),
        ("enum struct S : std::uint8_t { S_ONE, S_TWO };", "S"),
        (
            'enum __attribute__((visibility("default"))) XAttr { X_ONE, X_TWO };',
            "XAttr",
        ),
        ("typedef enum { D_ONE, D_TWO } __attribute__((deprecated)) Dep_t;", "Dep_t"),
        ("typedef enum { M_ONE, M_TWO } Multi_t, *MultiPtr_t;", "Multi_t"),
    ],
)
def test_every_enum_form_is_read(decl, name):
    # A form the parser skipped would let a new enum in that form pass the coverage test.
    assert list(parse_enums(decl).values()) == [[f"{name[0]}_ONE", f"{name[0]}_TWO"]]
    assert list(parse_enums(decl)) == [name]


def test_an_owned_enum_the_parser_cant_read_raises():
    with pytest.raises(ValueError, match="hipblasLtOdd_t"):
        parse_enums("enum hipblasLtOdd_t { ODD_ONE = f(1, 2) };", select=lambda n: True)
