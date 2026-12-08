<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# WIP: gfx11 `sdpa_rdna` forward performance

Work in progress. This file goes away before the work merges. It records what this branch changes in the
RDNA FlyDSL SDPA forward kernel (`kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py`), how to
build it, and what has been measured.

> **State of this branch.** The kernel changes are behind `FA_*` environment switches, read when the kernel
> is built, and all of them default to off. The checked-in objects (DVC content) were **not** regenerated.
> The build's FlyDSL `--check` therefore reports an `inputs_sha256` mismatch for `sdpa_rdna` and
> `sdpa_rdna_decode`, which share this kernel file, until they are regenerated (REGEN.md §3).
>
> Before merging:
> - make the winning switches unconditional and drop the losing ones;
> - regenerate gfx11-generic and gfx12-generic under the pinned FlyDSL 0.3.4;
> - run the GPU suites;
> - refit the UHD heuristics.

## Kernel changes (all `FA_*` switches, off by default)

| Switch | What it does | Source of the idea |
|---|---|---|
| `FA_P_PACK` | Exchange packed 16-bit P dwords with the xor-16 peer, not 8 floats. Half the permlanes and conversions; bit-identical. | — |
| `FA_SKIP_RESCALE` | Skip the O rescale when no lane's max moved. Wave-uniform ballot branch, bit-identical. | — |
| `FA_VT` | Keep V transposed in LDS (`[d][kv]`, padded), so each PV operand is two 16-byte reads instead of 16 two-byte reads. | AITER, rocKE |
| `FA_PREFETCH_K` | Carry the next K tile in registers across the iteration, as V already is. Off for head-dim pairs and bias. | AITER (num_stages 2) |
| `FA_FULL_TILE` | Skip per-score masks on tiles every lane sees whole. Wave-uniform branch. | rocKE, CK |
| `FA_GRID_AUTO` | Grid order from K's strides at run time, non-causal only. BHSD: Q tiles fastest inside a GQA group. BSHD: groups of max(4, kv_group) heads. Keeps one head's K/V resident in cache at long sequence lengths. | AOTriton |
| `FA_ROWMAX_NUM` | Row max with `maxnumf` in a tree (v_max3), not a serial NaN-propagating `maximumf` chain. NaN still reaches O through P. | — |
| `FA_VT_GENERIC`, `FA_PREFETCH_K_GENERIC` | Let the generic (runtime head_dim) tier use VT and K prefetch. | — |
| `FA_LAZY_T=8` | Lazy rescale: keep the stale max unless some lane grows by more than 2^8. | rocKE, CK, FA3 |
| `FA_LDS_BARRIER` | Loop barriers fence the workgroup (LDS) address space only. A plain `gpu.barrier` lowered to `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier; buffer_gl0_inv` in WGP mode, draining the K/V prefetch at every barrier. | CK, rocKE |
| `FA_BF16_FAST_RNE` | bf16 P rounding by integer add (`u + 0x7fff + ((u >> 16) & 1)`) plus `v_perm`. Bit-identical for finite values; quiet NaN stays NaN. | rocKE |
| `FA_KPAD8` | K LDS rows padded by 8 (16-byte aligned): `ds_load_b128` instead of `ds_load_2addr_b64` pairs. | rocKE, CK |
| `FA_VT_PAIR` | Load two adjacent key rows per thread so the V^T store packs key pairs into dwords: 8 dword stores instead of 16 two-byte stores. | rocKE, CK |
| `FA_ONE_BARRIER` | Double-buffered K/V LDS, one barrier per key tile. Non-causal; only where two tiles fit 64 KB. | rocKE |
| `FA_P_PERM` | `v_perm_b32` with per-lane selectors for the P lane exchange. Fewer instructions, but costs VGPRs; off. | CK, rocKE |

## Instance table (`generators/_instances.py`)

- **d128 non-causal plain/sink/dropout:** 64 rows → 128 rows (6 objects renamed).
- **New d64 non-causal plain tiles:** 128x64 and 64x64, bf16 and f16 (+4 objects). Total 312 → 316.

## Building candidates

Use the pinned toolchain (REGEN.md §1). Set the switches in the environment of the generator, for example:

```bash
FA_P_PACK=1 FA_SKIP_RESCALE=1 FA_VT=1 FA_PREFETCH_K=1 FA_FULL_TILE=1 FA_GRID_AUTO=1 FA_ROWMAX_NUM=1 \
FA_VT_GENERIC=1 FA_PREFETCH_K_GENERIC=1 FA_LAZY_T=8 FA_LDS_BARRIER=1 FA_BF16_FAST_RNE=1 FA_KPAD8=1 \
  $PY -m generators.gen_sdpa_rdna --arch gfx11-generic --out-dir "$REGEN_OUT"
```

- **FlyDSL 0.3.4 (pinned):** compiles all 316 objects. One spills 1 VGPR: `bf16_d256_causal0_bm64_bn32_pair1_dropout1`. The 0.3.4 toolchain reproduces the shipped objects byte for byte from the develop kernel.
- **FlyDSL 0.5.5 vs 0.3.4:** the same speed on this set (0.3.4 / 0.5.5 = 1.004 geomean over 70 points).

## Measured so far (gfx1151 Strix Halo, Windows)

Each number is a geomean of (best of PyTorch SDPA / AITER Triton FA) / hipDNN, over 36 model attention shapes × 2 layouts. The shapes come from FLUX.1/2, Qwen-Image, Z-Image, Wan 2.1/2.2, Qwen2.5-VL, Qwen3, SDXL and Whisper.

| | Geomean | Wins |
|---|---|---|
| Shipped | 0.877 | 8 / 70 |
| Through FA_VT_GENERIC, plus the 4 d64 tiles | 1.10 | 63 / 70 |

- **GPU suites** (standard, comprehensive and IntegrationGpuFlydslSdpa*) pass on the 316-object build with the switches through FA_VT_GENERIC. That includes the NaN cases.
- **End to end:** hipDNN dnn-benchmark `--autotune` on 74 captured model graphs is 1.70x geomean vs PyTorch, with rocKE enabled. FlyDSL is fastest on large d128 diffusion shapes; rocKE on d64, short-Skv cross-attention and decode.
- **The later switches** (LDS barrier, fast RNE, KPAD8, VT_PAIR, ONE_BARRIER, LAZY_T) are under A/B.
- **Static per-iteration instruction count:**

  | Kernel | d128 128x32 | f16 d64 64x32 |
  |---|---|---|
  | Through FA_LAZY_T | 599 | 419 |
  | Plus LDS barrier, fast RNE, KPAD8, VT_PAIR | 531 | 404 |

- **Elsewhere:**
  - **gfx1100 (Linux):** CK flash-attention leads us by 16-21% on large d128 bf16; we lead at d64.
  - **gfx1201:** we are 1.03x vs CK.
  - The CK and rocKE analyses that drove the later switches are not part of this branch.
