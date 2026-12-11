# Hardware probes

Small kernels that turn a hardware claim into a VERIFIED fact. Each is a descriptor + kernel file + a host
program over the C API. Results recorded in `../gfx1151.md` were taken on gfx1151 on 2026-11-16.

Build a host (from the probe directory; `BUILD` is the jitkc build dir, `B` the jitkc root):

```
g++ -O1 -std=c++17 -w -D__HIP_PLATFORM_AMD__ -I$B/include -I$ROCM_PATH/include host.cpp \
    -L$BUILD -ljitkc -L$ROCM_PATH/lib -lamdhip64 -Wl,-rpath,$BUILD:$ROCM_PATH/lib -o host
flock /tmp/jitkc-gpu.lock ./host        # run from the probe directory; it loads ./<probe>.jitkcd.json
```

| Probe | Question | Result on gfx1151 |
|---|---|---|
| `wmma_layout/` | A/B/C fragment lane maps of `v_wmma_*_16x16x16_f16`; are lanes 16-31 read? | A lane l = row l%16, B lane l = column l%16, element e = k; C element r = (row 2r + l/16, col l%16); f16-C uses even halves; lanes 16-31 operands **are** read (must be replicated) |
| `lds_banks/` | LDS conflict period per access width | 128-byte period for b32, b64 and b128; cost linear in conflict degree |
| `mfma_peak/` | Register-only MFMA rate: the power-capped matrix ceiling (`cdna-profiling.md`) | gfx950 results in `../gfx950.md` "Power and clocks"; run with `tools/jitkc_power.py -- tools/jitkc-tools run mfma_peak.jitkcd.json --tensors '{"x":"nwg*block*16","y":"nwg*block"}' --problem '{"iters":100000,"nwg":2048}' --check none --time`. Keep nwg within one wave of workgroups (CUs x the occupancy the probe's VGPRs allow; on gfx942 at 134 VGPRs, 3 workgroups of 256 per CU), or the second wave's tail reads as a lower rate; on MI325X: `32x32x8` 1 or 2 waves/SIMD, `../gfx942.md` |
| `stream_bw/` | Sustained DRAM bandwidth, and the cache cliff | 216 GB/s copy at 512 MB; 859 GB/s at 16 MB (cache-resident) |
| `occupancy_probe.hip` | VGPR allocation granule, occupancy per VGPR count and per LDS size (compiler model) | `hipcc -O3 --offload-arch=gfx1151 --genco -save-temps occupancy_probe.hip`, then read `; Occupancy:` per kernel in the `.s` |

A probe must show it measured the mechanism it claims: read its ISA (`jitkc compile ... --emit isa`, then
`kb/tools/isa_stats.py`) and check the loads, WMMAs or stores are really there.
