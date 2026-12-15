# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Independent expectations for binary floating-point values and their stored codes."""

import math
from dataclasses import dataclass

import numpy as np

import hostnumerics as hv


@dataclass(frozen=True)
class BinaryFormat:
    name: str
    scalar_type: hv.ScalarType
    storage_bits: int
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int
    maximum_finite_raw: int
    infinity_raw: int | None = None
    nan_raw: int | None = None
    signed: bool = True
    signed_zero: bool = True

    @property
    def sign_mask(self):
        return 1 << (self.storage_bits - 1) if self.signed else 0

    @property
    def finite_overflow_raw(self):
        # FP16 and BF16 overflow to infinity. OCP E5M2 saturates finite
        # overflow even though it can represent an infinity input.
        return self.infinity_raw if self.storage_bits == 16 else self.maximum_finite_raw


FP16 = BinaryFormat(
    "fp16", hv.ScalarType.Float16, 16, 5, 10, 15, 0x7BFF, 0x7C00, 0x7E00
)
BF16 = BinaryFormat(
    "bf16", hv.ScalarType.BFloat16, 16, 8, 7, 127, 0x7F7F, 0x7F80, 0x7FC0
)
FP4_E2M1 = BinaryFormat("fp4_e2m1", hv.ScalarType.Float4E2M1, 4, 2, 1, 1, 0x07)
FP6_E2M3 = BinaryFormat("fp6_e2m3", hv.ScalarType.Float6E2M3, 6, 2, 3, 1, 0x1F)
FP6_E3M2 = BinaryFormat("fp6_e3m2", hv.ScalarType.Float6E3M2, 6, 3, 2, 3, 0x1F)
FP8_E4M3 = BinaryFormat(
    "fp8_e4m3", hv.ScalarType.Float8E4M3, 8, 4, 3, 7, 0x7E, nan_raw=0x7F
)
FP8_E5M2 = BinaryFormat(
    "fp8_e5m2", hv.ScalarType.Float8E5M2, 8, 5, 2, 15, 0x7B, 0x7C, 0x7F
)
E4M3_SCALE = BinaryFormat(
    "e4m3_scale",
    hv.ScalarType.E4M3,
    8,
    4,
    3,
    7,
    0x7E,
    nan_raw=0x7F,
    signed=False,
    signed_zero=False,
)
E5M3_SCALE = BinaryFormat(
    "e5m3_scale",
    hv.ScalarType.E5M3,
    8,
    5,
    3,
    15,
    0xFE,
    nan_raw=0xFF,
    signed=False,
    signed_zero=False,
)
FP8_E4M3_FNUZ = BinaryFormat(
    "fnuz_fp8_e4m3",
    hv.ScalarType.Float8E4M3Fnuz,
    8,
    4,
    3,
    8,
    0x7F,
    nan_raw=0x80,
    signed_zero=False,
)
FP8_E5M2_FNUZ = BinaryFormat(
    "fnuz_fp8_e5m2",
    hv.ScalarType.Float8E5M2Fnuz,
    8,
    5,
    2,
    16,
    0x7F,
    nan_raw=0x80,
    signed_zero=False,
)

BINARY_FORMATS = (
    FP16,
    BF16,
    FP4_E2M1,
    FP6_E2M3,
    FP6_E3M2,
    FP8_E4M3,
    FP8_E5M2,
    E4M3_SCALE,
    E5M3_SCALE,
    FP8_E4M3_FNUZ,
    FP8_E5M2_FNUZ,
)


def finite_binary_value(fmt, raw):
    """Decode a finite code directly from its sign, exponent and fraction."""
    exponent = (raw >> fmt.mantissa_bits) & ((1 << fmt.exponent_bits) - 1)
    fraction = (raw & ((1 << fmt.mantissa_bits) - 1)) / (1 << fmt.mantissa_bits)
    significand = 1 + fraction if exponent else fraction
    value = math.ldexp(significand, max(1, exponent) - fmt.exponent_bias)
    return -value if raw & fmt.sign_mask else value


def decode_binary(fmt, raw):
    # Unsigned E4M3 ignores the unused high bit. FNUZ reserves negative zero for NaN.
    magnitude = raw & ((1 << (fmt.exponent_bits + fmt.mantissa_bits)) - 1)
    if magnitude == fmt.infinity_raw:
        return -math.inf if raw & fmt.sign_mask else math.inf
    if magnitude > fmt.maximum_finite_raw or raw == fmt.nan_raw:
        return math.nan
    return finite_binary_value(fmt, raw)


def pack_little_endian(codes, bits):
    """Place the first code in the low bits and zero any unused final bits."""
    if bits in (8, 16):
        return np.asarray(codes, dtype="<u2" if bits == 16 else "u1").tobytes()
    shifts = np.arange(bits, dtype=np.uint8)
    fields = (np.asarray(codes, dtype=np.uint8)[:, None] >> shifts) & 1
    return np.packbits(fields, bitorder="little").tobytes()


def unpack_little_endian(storage, count, bits):
    if bits in (8, 16):
        return np.frombuffer(
            storage, dtype="<u2" if bits == 16 else "u1", count=count
        ).tolist()
    stream = np.unpackbits(np.frombuffer(storage, dtype=np.uint8), bitorder="little")
    fields = stream[: count * bits].reshape(count, bits)
    return (fields @ (1 << np.arange(bits))).tolist()
