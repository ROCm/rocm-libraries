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
