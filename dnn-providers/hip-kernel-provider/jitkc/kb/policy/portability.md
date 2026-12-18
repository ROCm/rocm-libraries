# Same output on every platform

jitkc runs on Linux and Windows, and a kernel must compile to the same code object, BIR and metadata on both.
This page lists what kernel and module code must do for that. The rules for jitkc's own C++, CMake and Python are
in `B/docs/building.md` (§Writing code that also runs on Windows).

## Generation-time math: exact operations only

Kernel code runs at generation time, and any number it computes can become a constant in the kernel. jkl
computes these functions with the C library of the platform jitkc runs on, and C libraries differ in the last
bit of their results:

- `math.exp`, `math.log`, `math.sin`, `math.cos`, `math.tan`, `math.asin`, `math.acos`, `math.atan`;
- `^` (`std::pow`), except an exact power of two.

A constant computed with them can differ between Linux and Windows, and so can the code object. Use instead:

- a literal, written with enough digits to round to the value you want (`1.4426950408889634` for 1 / ln 2);
- exact operations: `+ - * /` on floats, `//`, `%`, `math.sqrt`, `math.floor`, `math.ceil`, `math.fmod`,
  `math.abs`, integer and bitwise arithmetic;
- `2 ^ n` or `2.0 ^ n` with an integer literal `n` (exact on every C library), or `1 << n` for integers.

Device math (`std.math` and the other operations on device values) is unaffected: it runs on the GPU.
`tools/check_kernel_tree.py` (rule 6, run by each kernel tree's tests; `jitkc_kernel_tree_layout` on the test kernels) and `tests/portability/check_portable.py`
(rule `gen-math`, ctest `jitkc_portable`, for `std/`) reject the functions above and any other `^`.

## Numbers as text

`tostring`, `..`, `print` and `string.format` print a float the same way on every platform, as Lua 5.4 on Linux
does (`B/src/core/float_text.h`): `-nan` and `nan` by the sign bit (`0/0` is `-nan` on x86), `inf` and `-inf`,
exact rounding with ties to even (`%.0f` of 2.5 is `2`), and glibc's `%a`. A name, note or symbol built from a
number is therefore portable.

## Values that differ by design

Keep these out of anything a kernel emits:

- addresses: `tostring` of a table or function, `string.format("%p")`; they change from run to run;
- file paths in diagnostics, which use the platform's separator.
