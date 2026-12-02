# Generalized Dot-Product Attention (GDPA) forward

GDPA is attention with an elementwise activation in place of softmax:

```
S = scale * Q K^T
P = act(S)          (elementwise, no row max, no row sum)
O = P V             (no normalization)
```

`act` is `fast_gelu`, GELU with the tanh approximation:
`0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Since `act(0) = 0`, a key past a batch's
length contributes nothing. There is no LSE output.

The kernels are `FmhaFwdKernel` running the GDPA pipeline
`BlockFmhaPipelineQRKSVSTdmGdpaQLoop` (`include/ck_tile/ops/fmha`), the TDM pipeline of
`01_fmha`'s `qr_tdm_pingpong` with the activation in place of the online softmax. This example
has its own code generator, API and runner, separate from `01_fmha`'s.

## Scope

- gfx1250 (gfx125x targets only; on other targets the directory builds nothing);
- fp16 and bf16, head dim 128 for Q, K and V;
- `fast_gelu` only; no mask, bias, dropout or LSE;
- batch mode (equal lengths) and group mode (per-batch lengths, packed rows);
- MHA, and GQA/MQA (`nhead_q` a multiple of `nhead_k`);
- layout `[rows, nhead, 128]` with rows of a head `stride` elements apart. O has to suit the
  asynchronous O store: 16-byte aligned, strides multiples of 8 elements.

## Dispatch

`gdpa_fwd()` has two kernels per data type and mode:

- **K/V resident** (`BlockFmhaPipelineQRKSVSTdmGdpaResidentPolicy`, occupancy 1): one workgroup
  of three teams of four waves a CU, which stages a batch's K and V in LDS once and walks the
  batch's query tiles against them. It takes
  `max_seqlen_k <= 384` (what fits in LDS) when the grid, counting one workgroup per 12288
  (128 x 96) queries of a batch and head, fills the CUs at least twice over:
  `batch * nhead_q * ceil(max_seqlen_q / 12288) >= 2 * num_cus`.
- **q-loop** (`BlockFmhaPipelineQRKSVSTdmGdpaQLoopPolicy`): every other call. A workgroup
  takes several 128-row query tiles of a batch and head, streaming the keys through LDS for
  each.

`max_seqlen_k` is a dispatch hint as well as a bound: a caller that knows its batches' key
lengths are short passes them so the resident kernel can be chosen.

Performance on gfx1250, 768 batches x 3 heads, 256 keys a batch, bf16, at the GPU's power
limit (steady state), resident vs q-loop:

| shape | queries a batch | q-loop | resident |
|-------|-----------------|--------|----------|
| TCX6   | 5252  | 1.26 ms | 1.11 ms |
| TCX7/8 | 12288 | 2.86 ms | 2.53 ms |

## Build

```bash
# in a build directory configured with GPU_TARGETS including gfx1250
ninja tile_example_gdpa_fwd        # the example (and the instances, tile_gdpa_fwd_instances)
```

`-DGDPA_FWD_INSTANCE_FILTER=<fnmatch pattern>` restricts the generated instances
(e.g. `*_bf16_group_*`; `|` between alternatives).

## Usage

```
tile_example_gdpa_fwd [-option=value ...]
  -v       1        0: no validation, 1: CPU validation
  -mode    1        0: batch, 1: group
  -b       2        batch size
  -h       3        heads of q
  -h_k     -1       heads of k/v, -1 means h (GQA/MQA when different)
  -s       1024     queries of every batch, or (group mode) -s=s0,s1,... one a batch
  -s_k     -1       keys of every batch, -1 means s, or (group mode) -s_k=s0,s1,... one a batch
  -d       128      head dim of q, k and v
  -scale   1        scale of S = scale * Q K^T
  -act     fast_gelu
  -prec    bf16     fp16 / bf16
  -init    nf       uf: uniform floats, ui: uniform integers, nf: normal floats
  -seed    11939
  -warmup  5
  -repeat  20
  -kname   0        1: print the selected kernel
```

For example, the TCX6 shape (resident kernel):

```bash
./bin/tile_example_gdpa_fwd -prec=bf16 -mode=1 -b=768 -h=3 -s=5252 -s_k=256 -kname=1
```

The result line gives the time, TFlops, GB/s and, with `-v=1`, the relative L2 error of O
against the CPU reference (`P` rounded to the input type before `P V`, as the kernels do) and
`valid:y` when it is within 2e-3 (fp16) or 1e-2 (bf16). The exit code is non-zero on
`valid:n` and when no kernel takes the arguments (`not supported yet`).
