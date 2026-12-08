* [Reduce] BF16 input or output uses FP32 compute. The final BF16 output conversion now honors
  the `MIOPEN_USE_RNE_BFLOAT16` build option: round-to-nearest, ties-to-even when ON, and
  truncate the low mantissa bits when OFF.
