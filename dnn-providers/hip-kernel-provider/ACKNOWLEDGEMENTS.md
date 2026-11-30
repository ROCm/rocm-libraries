<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# Acknowledgements

hip-kernel-provider builds on the work of the AITER, AOTriton and FlyDSL teams, and on LekKit's SHA-256. Thank you.

## AITER

https://github.com/ROCm/aiter

- **Vendored:** the fmha_v3 forward and backward ASM kernels (gfx942, gfx950); the FlyDSL RDNA forward attention kernel.
- **Ported or adapted:** the ASM SDPA engine's host code (launch math, kernel arguments, kernel selection); the FlyDSL gfx11 backward kernels, adapted from the RDNA forward kernel.
- **Design follows:** rocKE's unified attention. Its selector logic mirrors AITER's; its kernels reimplement AITER's 2D/3D split-KV design.

## AOTriton

https://github.com/ROCm/aotriton

- **Vendored:** the FlyDSL gfx12 forward attention kernels and their Philox RNG, which every FlyDSL dropout path uses; shared helper and ABI modules used by FlyDSL backward kernels.
- **Ported:** the FlyDSL gfx950 backward kernels and the gfx950 forward head_dim 256 path.
- **Design follows:** the gfx11 backward loop structure and LDS tuning.

## FlyDSL

https://github.com/ROCm/FlyDSL

The DSL every FlyDSL kernel is written in, and the vendored FlyDSL kernels (common, normalization, CDNA attention).

## LekKit SHA-256

https://github.com/LekKit/sha256

The SHA-256 implementation the provider uses to verify kernel code-object digests.

## Details

Per-file provenance lives in [`flydsl/README.md`](https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/hip-kernel-provider/flydsl/README.md), the per-directory `README.md` files under [`flydsl/kernels_src/kernels/`](https://github.com/ROCm/rocm-libraries/tree/develop/dnn-providers/hip-kernel-provider/flydsl/kernels_src/kernels), and [`asm_kernels/README.md`](https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/asm/asm_kernels/README.md).

License terms are in [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) (LekKit SHA-256), [`flydsl/THIRD_PARTY_LICENSES.md`](flydsl/THIRD_PARTY_LICENSES.md) (FlyDSL kernels) and the ASM notice, [`asm_sdpa/THIRD_PARTY_LICENSES.md`](https://github.com/ROCm/rocm-libraries/blob/develop/dnn-providers/hip-kernel-provider/src/engines/asm_sdpa_engine/asm/asm_kernels/THIRD_PARTY_LICENSES.md).
