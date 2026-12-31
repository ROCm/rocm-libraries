// Which types have one kernel set per FAST_ACCUM setting: device, type of A, type of B, expected.
// Read by test_WmmaHighPrecisionVariants.py and included by clients/tests/unit/fast_accum_variant_gtest.cpp,
// so that the generator and the host library cannot disagree.
FAST_ACCUM_TYPES(gfx1250, Float8, Float8, true)
FAST_ACCUM_TYPES(gfx1250, Float8, BFloat8, true)
FAST_ACCUM_TYPES(gfx1250, BFloat8, Float8, true)
FAST_ACCUM_TYPES(gfx1250, BFloat8, BFloat8, true)
FAST_ACCUM_TYPES(gfx1250, Float8, Float4, false)
FAST_ACCUM_TYPES(gfx1250, Float4, Float8, false)
FAST_ACCUM_TYPES(gfx1250, Float4, Float4, false)
FAST_ACCUM_TYPES(gfx1250, Float6, Float6, false)
FAST_ACCUM_TYPES(gfx1250, Half, Half, false)
FAST_ACCUM_TYPES(gfx1250, BFloat16, BFloat16, false)
FAST_ACCUM_TYPES(gfx1250, Float, Float, false)
FAST_ACCUM_TYPES(gfx1250, Int8, Int8, false)
FAST_ACCUM_TYPES(gfx950, Float8, Float8, false)
FAST_ACCUM_TYPES(gfx950, BFloat8, BFloat8, false)
