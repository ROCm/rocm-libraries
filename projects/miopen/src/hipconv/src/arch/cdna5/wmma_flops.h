#pragma once

// FLOPs and issue cycles of one WMMA instruction, for the launch costs of the cdna5 kernel
// families.

namespace hipconv::cdna5
{

// FLOPs and issue cycles of one WMMA instruction.
//
// Cycles are those one SIMD spends issuing each of a stream of independent instructions.
struct WmmaShape
{
    double flops;
    double cycles;
};

// f16 or bf16 operands, an fp32 or 16-bit accumulator.
constexpr WmmaShape WMMA_16X16X32{2.0 * 16 * 16 * 32, 8};
constexpr WmmaShape WMMA_16X16X4_F32{2.0 * 16 * 16 * 4, 16};
// A 2:4 sparse A, counted at its dense K, zeros included; twice the dense rate.
constexpr WmmaShape SWMMAC_16X16X64{2.0 * 16 * 16 * 64, 8};

// Issue cycles of `flops` WMMA FLOPs executed as `instr` instructions.
constexpr double wmma_cycles(double flops, WmmaShape instr)
{
    return flops / instr.flops * instr.cycles;
}

// WMMA instructions per multiply: tf32 splits each operand into a big and a small bf16 part and
// issues three, a 16-bit type one.
constexpr double wmmas_per_product(bool tf32)
{
    return tf32 ? 3.0 : 1.0;
}

} // namespace hipconv::cdna5
