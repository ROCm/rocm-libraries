// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jkl numbers: 64-bit integers and doubles, as in Lua 5.4 (the reference manual, section 3.4.3 conversions).
#pragma once

#include "jkl/object.h"

#include <string>
#include <string_view>

namespace jitkc::jkl
{

enum class F2I
{
    EXACT, // only floats with an exact integer value
    FLOOR,
    CEIL
};

// Text to number: an integer (decimal, or hexadecimal with wrap-around) or a float (decimal or hexadecimal, with
// optional exponent), surrounded by optional spaces. "inf" and "nan" are not numerals. False if not a numeral.
bool textToNumber(std::string_view s, Value& out);
// Float to integer by `mode`; false when the result is out of the integer range (or not exact).
bool floatToInt(double d, int64_t& out, F2I mode);
// A number, or a numeral string, to an integer (floats by `mode`).
bool valueToInt(const Value& v, int64_t& out, F2I mode = F2I::EXACT);
// A number, or a numeral string, to a number value (ints stay ints).
bool valueToNumber(const Value& v, Value& out);
// The text of a number: integers in decimal, floats as "%.14g" with ".0" added when that reads as an integer.
std::string numberText(const Value& v);
std::string floatText(double d);

// Integer floor division and modulo (b != 0), floor modulo of floats, shifts.
int64_t intFloorDiv(int64_t a, int64_t b);
int64_t intMod(int64_t a, int64_t b);
double floatMod(double a, double b);
int64_t shiftLeft(int64_t x, int64_t y);

} // namespace jitkc::jkl
