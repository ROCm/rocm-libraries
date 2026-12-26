#pragma once

// FLOPs and issue cycles of one MFMA instruction, for the launch costs of the cdna4 kernel
// families.

namespace hipconv::cdna4
{

// Cycles are those one SIMD spends issuing each of a stream of independent instructions, f16 or
// bf16. A sparse MFMA counts the products of its dense K, zeros included.
//
// Measured on MI355X within 3% of these values, except 4×4×4 (16 blocks) at up to 13% above.
struct MfmaShape
{
    double flops;
    double cycles;
};

constexpr MfmaShape MFMA_4X4X4_BATCH16{2.0 * 4 * 4 * 4 * 16, 8};
constexpr MfmaShape MFMA_16X16X16{2.0 * 16 * 16 * 16, 16};
constexpr MfmaShape MFMA_16X16X32{2.0 * 16 * 16 * 32, 16};
constexpr MfmaShape MFMA_32X32X16{2.0 * 32 * 32 * 16, 32};
constexpr MfmaShape SMFMAC_16X16X64{2.0 * 16 * 16 * 64, 16};

// Issue cycles of `flops` MFMA FLOPs executed as `instr` instructions.
constexpr double mfma_cycles(double flops, MfmaShape instr)
{
    return flops / instr.flops * instr.cycles;
}

// MFMA instructions per multiply: tf32 splits each operand into a big and a small bf16 part
// and issues three, a 16-bit type one.
constexpr double mfmas_per_product(bool tf32)
{
    return tf32 ? 3.0 : 1.0;
}

} // namespace hipconv::cdna4
