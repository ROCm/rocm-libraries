# Row-wise reductions: norms and softmax (memory-bound)

Kernels: the test kernels `tests/kernels/rownorm` (an RMSNorm) and `tests/kernels/rowsoftmax` (shared harness
`tests/common/rowwise_test_util.h`). Production norm kernels live with the library that ships them. Evidence below is
from gfx1151, 2026-11-16, under the GPU lock, measured on LayerNorm and softmax kernels written for jitkc at that
time.

## Regime first

- Traffic per row-op is ~2 x rows x cols x sizeof(dtype). At 4096x4096 f16 that is 64 MB, at the edge of the 32 MB
  MALL; 16384x4096 (256 MB) is the clean DRAM shape. The floor is `bytes / 216 GB/s` (copy probe); a good kernel and
  PyTorch both sit at 205-230 GB/s there. Nothing in the kernel body matters once at that floor.
- 128x32768 f16 (16 MB traffic) is **cache-resident**: bandwidth can exceed 400 GB/s and VALU, address math, reductions
  and workgroup residency show up. Treat it as a different regime; never report it as "% of DRAM roofline".
- Oracle: PyTorch (`F.layer_norm`, `torch.softmax`) from a Python with ROCm PyTorch (`$JITKC_TORCH_PY`), timed with
  `torch.cuda.Event` around 20 launches after 5 warmups, in the same `flock` session as the jitkc run. It is a
  library binary: record its time and GB/s; disassembly is not required.

## Decomposition that works

- One workgroup per row; thread `t` owns `vec`-element chunks `t*vec + i*block*vec` (16-byte loads: `vec` 8 for
  f16/bf16, 4 for f32). Statistics in f32.
- **Register-resident row** (`cache` knob = chunks per thread, applicability `cols <= block*vec*cache`): load the row
  once, compute every statistic and the output from registers. Without it a two-pass LayerNorm reads x three times.
  Effect: 128x32768 bf16 0.057 -> 0.039 ms (+47%), f16 +25%; DRAM shapes +5-10% (the re-reads hit L2 but still
  cost issue slots). Keep `cache` small (<= 4 chunks of 16 B): VGPRs grow ~2x the raw estimate (pitfalls #22).
- `block` should cover the row: `block = clamp(cols/vec, 64, 1024)`, `cache = ceil(cols / (block*vec))`. With a
  fixed block 256, a 1024-col f16 row leaves half the threads idle; block 1024 on 16384x1024 is 3x slower.
- bf16 output costs ~7 VALU per element (round-to-nearest-even with a NaN check: gfx11 has no f32->bf16 convert);
  it is hidden at the DRAM floor and visible in the cache-resident regime.

## Softmax specifics (softmax_fwd)

- Stable form: block max, then `exp2(fma(x, log2e, -max*log2e))`, block sum, multiply by the reciprocal. The streaming
  path (`cache = 0`) is an online softmax: per-thread running (max, sum) rescaled when the max grows, initialized to a
  finite lowest value (-3e38) so `exp2(old - new)` is never `exp2(-inf - -inf) = NaN`. Logits around 100 pass in f32
  (max error 6e-8).
- Use the raw `v_exp_f32` (`llvm.amdgcn.exp2.f32`, reference.md intrinsic table): `jitkc.exp2` adds a denormal fixup of
  ~4 VALU per element. Cached path: VALU 531 -> 379, 128x32768 +8-15% across dtypes; DRAM shapes unchanged.
- Causal mask as a semantic bool knob: lane columns `splat(c) + {0..V-1}` compared with `row % q_len`, `jitkc.select`
  to -inf. Skipping the read of fully masked chunks (`skip_masked`) is +35% on 128x32768 but only +3-4% on DRAM shapes
  (writes dominate: write-only streaming is ~168 GB/s, gfx1151.md) and -9% on 16384x1024: keep it a tuning knob.
- PyTorch's eager causal softmax (`masked_fill` + `softmax`) is 3-4x slower than a fused mask; that comparison measures
  fusion, not the softmax.

## Reductions

- LDS tree (`1 + log2(block)` barriers, `jitkc.barrier("lds")`) and the wave butterfly (`ds_bpermute`, reference.md
  "Cross-lane recipes", one barrier) were measured against each other on layernorm_fwd: the butterfly was 6% **slower**
  on 128x32768 bf16 and within noise elsewhere. Barrier count is not the bottleneck at block <= 1024.
- Give each reduction its own LDS buffer (call `jitkc.lds` per reduction at top level) so no barrier is needed before
  reuse.

## Rejected (with numbers, layernorm_fwd 128x32768 bf16)

| Mechanism (knob or variant) | Result |
|---|---|
| Cross-lane butterfly reductions instead of an LDS tree (wave butterfly) | 0.0421 vs tree 0.0396 ms: barrier count is not the bottleneck at block ≤ 1024 |
| Smaller workgroups holding more of the row in registers, for more rows resident per WGP (block 512 / 256 with `cache` 8 / 16) | 0.0407 / 0.0488-0.0517 vs 0.0383-0.0392 ms: VGPRs grow to 130 / 250 and occupancy falls |
| softmax: cheaper f32→bf16 rounding that drops the NaN check | not taken: an all-ones NaN payload rounds to -0, breaking NaN parity with torch |
