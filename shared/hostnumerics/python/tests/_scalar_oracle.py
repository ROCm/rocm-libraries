# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Independent expectations for binary floating-point values and their stored codes."""

import math
from dataclasses import dataclass

import numpy as np

import hostnumerics as hv


@dataclass(frozen=True)
class BinaryFormat:
    scalar_type: hv.ScalarType
    storage_bits: int
    exponent_bits: int
    mantissa_bits: int
    exponent_bias: int
    maximum_finite_raw: int
    infinity_raw: int | None = None
    nan_raw: int | None = None
    signed: bool = True

    @property
    def sign_mask(self):
        return 1 << (self.storage_bits - 1) if self.signed else 0

    @property
    def negative_zero_raw(self):
        # FNUZ reserves the sign bit alone for NaN.
        return 0 if self.sign_mask == self.nan_raw else self.sign_mask

    @property
    def overflow_to_infinity(self):
        # HostNumerics rounds finite overflow to infinity for FP16 and BF16.
        # For E5M2 it saturates finite overflow and preserves infinity inputs.
        return self.scalar_type in (hv.ScalarType.Float16, hv.ScalarType.BFloat16)


# Keep the reference independent of HostNumerics' scalar_type_info.
BINARY_FORMATS = (
    # IEEE 754 binary16 and bfloat16 (the upper 16 bits of binary32) use an
    # all-ones exponent for infinity and NaN. The encoder sets only the top
    # fraction bit for their quiet NaNs.
    BinaryFormat(hv.ScalarType.Float16, 16, 5, 10, 15, 0x7BFF, 0x7C00, 0x7E00),
    BinaryFormat(hv.ScalarType.BFloat16, 16, 8, 7, 127, 0x7F7F, 0x7F80, 0x7FC0),
    # OCP Microscaling Formats (MX) v1.0, Tables 2, 4 and 5. E5M2 has three
    # NaN payloads per sign. HostNumerics emits the all-ones payload.
    BinaryFormat(hv.ScalarType.Float4E2M1, 4, 2, 1, 1, 0x07),
    BinaryFormat(hv.ScalarType.Float6E2M3, 6, 2, 3, 1, 0x1F),
    BinaryFormat(hv.ScalarType.Float6E3M2, 6, 3, 2, 3, 0x1F),
    BinaryFormat(hv.ScalarType.Float8E4M3, 8, 4, 3, 7, 0x7E, nan_raw=0x7F),
    BinaryFormat(hv.ScalarType.Float8E5M2, 8, 5, 2, 15, 0x7B, 0x7C, 0x7F),
    # Unsigned scales follow the AMD CDNA5 ISA reference (27 July 2026),
    # section 7.12, "Block Scaling." The all-ones magnitude encodes NaN.
    BinaryFormat(hv.ScalarType.E4M3, 8, 4, 3, 7, 0x7E, nan_raw=0x7F, signed=False),
    BinaryFormat(hv.ScalarType.E5M3, 8, 5, 3, 15, 0xFE, nan_raw=0xFF, signed=False),
    # ONNX "Float stored in 8 bits" gives the FNUZ biases and the single NaN
    # code 0x80, where the sign bit is set and the other bits are zero.
    BinaryFormat(hv.ScalarType.Float8E4M3Fnuz, 8, 4, 3, 8, 0x7F, nan_raw=0x80),
    BinaryFormat(hv.ScalarType.Float8E5M2Fnuz, 8, 5, 2, 16, 0x7F, nan_raw=0x80),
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


def assert_float_values_equal(observed, expected):
    # NumPy treats NaNs at matching positions as equal, but also equates +0 and -0.
    np.testing.assert_array_equal(observed, expected)
    zeros = expected == 0
    np.testing.assert_array_equal(
        np.signbit(observed[zeros]), np.signbit(expected[zeros])
    )


def pack_little_endian(codes, bits):
    """Place the first code in the low bits and zero any unused final bits."""
    if bits in (8, 16):
        return np.asarray(codes, dtype="<u2" if bits == 16 else "u1").tobytes()
    shifts = np.arange(bits, dtype=np.uint8)
    fields = (np.asarray(codes, dtype=np.uint8)[:, None] >> shifts) & 1
    return np.packbits(fields, bitorder="little").tobytes()


def unpack_little_endian(storage, count, bits):
    if bits in (8, 16):
        return np.frombuffer(storage, dtype="<u2" if bits == 16 else "u1")
    np.testing.assert_equal(len(storage), (count * bits + 7) // 8)
    stream = np.unpackbits(np.frombuffer(storage, dtype=np.uint8), bitorder="little")
    fields = stream[: count * bits].reshape(count, bits)
    return fields @ (1 << np.arange(bits))
