# Hardware probes

Small kernels that turn a hardware claim into a VERIFIED fact. Each is a descriptor + kernel file + a host
program over the C API. Results recorded in `../gfx1151.md` were taken on gfx1151 on 2026-11-16.

Build a host (from the probe directory; `BUILD` is the jitKC build dir, `B` the jitKC root):

```
g++ -O1 -std=c++17 -w -D__HIP_PLATFORM_AMD__ -I$B/include -I$ROCM_PATH/include host.cpp \
    -L$BUILD -ljitkc -L$ROCM_PATH/lib -lamdhip64 -Wl,-rpath,$BUILD:$ROCM_PATH/lib -o host
flock /tmp/jitkc-gpu.lock ./host        # run from the probe directory; it loads ./<probe>.jitkcd.json
```

| Probe | Question | Result on gfx1151 |
|---|---|---|
| `wmma_layout/` | A/B/C fragment lane maps of `v_wmma_*_16x16x16_f16`; are lanes 16-31 read? | A lane l = row l%16, B lane l = column l%16, element e = k; C element r = (row 2r + l/16, col l%16); f16-C uses even halves; lanes 16-31 operands **are** read (must be replicated) |
| `lds_banks/` | LDS conflict cost of one instruction per access class and pattern (the model rows of `B/std/target.lua`) | 128-byte period for b32, b64 and b128 reads; cost linear in conflict degree. Every target: `../../skills/jitkc-lds-banks/SKILL.md`; measured on gfx906, gfx908, gfx90a (MI210), gfx942 (MI325X), gfx950 (MI355X), gfx1030, gfx1101, gfx1150, gfx1151, gfx1200, gfx1201 (`../../tools/jitkc_lds_data.json`); the st64 pairs, RDNA `read2_b64` / `write2_b64` and the sub-dword classes on every one of them (gfx1200 / gfx1201 sub-dword writes and gfx1201 `read_b8` stay UNVERIFIED: misfit or drift, labels in `B/std/target.lua`) |
| `mfma_peak/` | Register-only MFMA rate: the power-capped matrix ceiling (`cdna-profiling.md`) | gfx950 results in `../gfx950.md` "Power and clocks"; run with `tools/jitkc_power.py -- tools/jitkc-tools run mfma_peak.jitkcd.json --tensors '{"x":"nwg*block*16","y":"nwg*block"}' --problem '{"iters":100000,"nwg":2048}' --check none --time`. Keep nwg within one wave of workgroups (CUs x the occupancy the probe's VGPRs allow; on gfx942 at 134 VGPRs, 3 workgroups of 256 per CU), or the second wave's tail reads as a lower rate; on MI325X: `32x32x8` 1 or 2 waves/SIMD, `../gfx942.md` |
| `stream_bw/` | Sustained DRAM bandwidth, and the cache cliff | 216 GB/s copy at 512 MB; 859 GB/s at 16 MB (cache-resident) |
| `occupancy_probe.hip` | VGPR allocation granule, occupancy per VGPR count and per LDS size (compiler model) | `hipcc -O3 --offload-arch=gfx1151 --genco -save-temps occupancy_probe.hip`, then read `; Occupancy:` per kernel in the `.s` |

A probe must show it measured the mechanism it claims: read its ISA (`jitkc compile ... --emit isa`, then
`kb/tools/isa_stats.py`) and check the loads, WMMAs or stores are really there.

## lds_banks: every target

The probe kernel (`lds_banks/lds_probe.jitkc`) issues one LDS instruction class (`cls` knob) 16 times an iteration
at a per-lane byte address it reads from a buffer (a pair class, `read2_b64` / `read2st64_b64` / `write2_b64`: two 8-byte
accesses from that address, 8 or 512 bytes apart, which the backend joins into one `ds_read2*_b64` / `ds_write2*_b64`;
`read2st64_b32` / `write2st64_b32`: two 4-byte accesses 256 bytes apart; the sub-dword classes `read_b8` / `read_b16` /
`write_b8` / `write_b16`: one byte or 16-bit half at the address), so one code object per class serves every access pattern; the
loop holds only the LDS instructions (check with `--emit isa`). `host.cpp` uses the HIP runtime only and loads code
objects compiled ahead, so a GPU node needs nothing but a ROCm runtime:

```
python3 kb/tools/jitkc_lds.py --probe-bundle /tmp/lds --jitkc $BUILD/jitkc --targets gfx942   # CPU only
# (--classes read2_b64,write2_b64 probes only those; --ingest then adds them to the target's data)
g++ -O2 -std=c++17 -D__HIP_PLATFORM_AMD__ -I$ROCM_PATH/include kb/gpu/probes/lds_banks/host.cpp \
    -L$ROCM_PATH/lib -lamdhip64 -Wl,-rpath,$ROCM_PATH/lib -o /tmp/lds/host
cd /tmp/lds && flock /tmp/jitkc-gpu.lock ./host co patterns out.jsonl                       # 1-3 min of GPU
python3 kb/tools/jitkc_lds.py --ingest out.jsonl --write && python3 kb/tools/jitkc_lds.py --fit gfx942
```

`--load` adds, on matrix-core wave64 targets, `write2_b64` and `write_b128` timed under load (`<cls>@mfma`: knob
`load = mfma`, every store followed by one independent 16x16x16 f16 MFMA, kept in that order by a scheduling barrier)
and the MFMAs alone (`mfma_only`), on the contiguous, stride and 16-byte copy-store patterns (`copy16_p<pitch>`: the
store map of a 16-bit tile copied in 16-byte chunks, rows `pitch` bytes apart). `--ingest` records them under the
target's `load` entry by pattern name; they are not model classes. A fourth host argument (`cls:pattern,...`) runs
only those patterns, e.g. one at a time under a counter profiler (`rocprofv3 --pmc SQ_LDS_BANK_CONFLICT
SQ_LDS_IDX_ACTIVE -- host co patterns out.jsonl write2_b64:copy16_p72`).

Per class, `iters` is calibrated so one launch of the lane-contiguous pattern takes about 0.5 ms (8 workgroups of
256 a CU, 16 KB of LDS each); each pattern gets 2 warm-up launches and 3 timed groups of 5. The host checks every
lane's address mapping (workgroup 0) and times the contiguous pattern again at the end of each class (drift).
The host runs the GPU for about a second before the first timed pattern: without it the first class's first
patterns ran at ramping clocks (up to 4x slow on gfx1030), which the drift check caught. Nodes whose ROCm has no HIP
headers build the host against the HIP API headers the job ships beside it.
