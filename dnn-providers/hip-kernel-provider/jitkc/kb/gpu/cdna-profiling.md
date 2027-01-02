# CDNA profiling basics: counters, ratios, power and clock

What to read on gfx90a, gfx942 and gfx950 to classify a kernel's bottleneck, and how to turn raw counters
into ratios per matrix instruction that compare across variants and shapes. gfx11 has no usable counters in
this workflow; its classification is static plus ablation (`playbooks/optimization-loop.md` §9). The
step-by-step procedure per platform (tool invocations, replay modes, multi-XCD aggregation, automation) is
future work (`B/docs/design.md`, "Future work"); this page holds the parts every optimization needs.

Counter names are SOURCED from the rocprofiler counter definitions for CDNA3 and from rocprof-compute's
derived metrics. Names and availability change between ROCm releases and differ per target: list what the
installed release offers with `rocprofv3 -L` before relying on a name (UNVERIFIED per release).

## Rules

- **Counters and timing are separate runs.** Counter collection can serialize or replay kernels; take times
  from an uninstrumented, interleaved run (`playbooks/optimization-loop.md` §7), counters from another.
- **Ratios, not totals.** Divide by the number of matrix instructions (MFMA) the kernel issued. A ratio
  survives shape and grid changes; a total does not.
- **Model the ratio first.** From the tiling, compute what each ratio should be (e.g. bytes staged per K step
  divided by MFMAs per K step). A measured ratio far above the model is the finding.
- **Same device, same clock state, same counter set** for every variant compared. Sum per-XCD or per-channel
  instances (`_sum` forms) the same way each time.

## Counters and the ratios built from them

| Quantity | Counters (CDNA3 names) | Ratio | Reads as |
|---|---|---|---|
| Matrix instructions | `SQ_INSTS_MFMA`, or the per-type `SQ_INSTS_VALU_MFMA_*` (F16, BF16, F32, F64, I8); `SQ_INSTS_VALU_MFMA_MOPS_*` count work in units of 512 operations | the denominator for everything below | MOPS × 512 / time is the attained matrix rate |
| MFMA busy | `SQ_VALU_MFMA_BUSY_CYCLES`, `GRBM_GUI_ACTIVE` | busy cycles / (active cycles × CUs), normalized as rocprof-compute's MFMA utilization | how much of the active time the matrix units worked; read with the clock (below) |
| L2 read requests | `TCP_TCC_READ_REQ_sum` (vector L1 to L2) | L2 read requests per MFMA | on-chip data movement per unit of math; the main energy lever when power-capped |
| L2 write requests | `TCP_TCC_WRITE_REQ_sum` | per MFMA | epilogue and split-K traffic |
| L2 hit rate | `TCC_HIT_sum`, `TCC_MISS_sum` | hit / (hit + miss) | reuse across workgroups; low with high L2 requests means HBM pressure |
| HBM traffic | `TCC_EA0_RDREQ_sum`, `TCC_EA0_WRREQ_sum` (with their 32/64-byte variants) | bytes / time vs sustained bandwidth | memory-bound test |
| LDS instructions | `SQ_INSTS_LDS` | LDS instructions per MFMA | LDS traffic per unit of math; compare to the tile model |
| LDS bank conflicts | `SQ_LDS_BANK_CONFLICT`, `SQ_LDS_IDX_ACTIVE` (RDNA: `SQC_LDS_BANK_CONFLICT`, `SQC_LDS_IDX_ACTIVE`) | conflict cycles / indexed-LDS cycles | LDS-bound test; predict with `tools/jitkc_lds.py` (below) |
| Units, checked against the LDS model: summed over every SE / XCC instance, `SQ_LDS_BANK_CONFLICT` per dispatch equals the sum over all waves and all executed LDS instructions of (model cycles without the write floor - the conflict-free cycles of the class), and `SQ_LDS_IDX_ACTIVE` the sum of the model cycles without the floor (the write floor is issue throughput, not LDS-busy time). `SQ_INSTS_LDS` counts wave-level LDS instructions. Measured on `tests/kernels/gemm_sched` at 4096^3 (gfx942 MI325X three variants, gfx950 three, gfx1151 two): instruction counts exact, conflict and active cycles 1-3.2% above the model applied to the emitted ISA (the remainder: epilogue LDS instructions whose addresses the evaluator leaves unresolved) (`tests/lds_emitted/check_lds_emitted.py`), all 8 once gfx950's `ds_read2_b64` takes the 128-byte pair rule (`gpu/gfx950.md`). Zero conflicts predicted = zero measured (gfx950 BK 64, gfx1151 BK 64). `SQ_ACTIVE_INST_LDS` is per-wave latency in quad-cycles: not comparable with the model. On the gfx1201 node tried, every LDS counter (even `SQ_INSTS_LDS`) read 0 | VERIFIED(hw counters, rocprofv3, 2026-12-12) |
| VALU and SALU | `SQ_INSTS_VALU`, `SQ_INSTS_SALU` (check whether the VALU count includes MFMA on the installed release; subtract if so) | VALU per MFMA, SALU per MFMA | address and conversion overhead around the math |
| Vector memory | `SQ_INSTS_VMEM_RD`, `SQ_INSTS_VMEM_WR` | per MFMA | load width and count; compare to the ISA (`tools/isa_stats.py`) |
| Waiting | `SQ_WAIT_INST_ANY`, `SQ_WAVE_CYCLES` | wait cycles / wave cycles | latency-bound test when occupancy is low |

## Power and clock

A compute-heavy kernel on a power-limited part does not run at the maximum clock. Sample socket (or board)
power and the graphics clock during the timed run, not before or after it:

- run the kernel back to back for long enough to reach steady state (seconds, not one launch);
- sample with `amd-smi metric` (power and clock fields) in a background loop at about 100 ms, on the GPU
  under test only;
- report the median power and gfx clock over the steady window next to the time, plus the power limit the
  device reports;
- on an APU (MI300A) the socket power includes the CPU cores: keep the host side idle while measuring.

**The power-capped compute ceiling.** Measure it once per device and dtype: a register-only matrix loop (MFMA
on random data held in registers, no global or LDS traffic in the loop, all CUs busy). Its rate is the most a
matrix-heavy kernel can attain under the power cap with near-zero data-movement energy; its clock is the clock
that cap allows for the matrix units alone. Report a kernel against both the nominal peak and this ceiling.
Peak per clock × CUs × measured clock reproduces the measured rate to within a few percent on gfx942
(`gfx942.md`).

## Classifying from counters (CDNA)

| Evidence | Bound | Levers |
|---|---|---|
| HBM bytes / time ≥ ~80% of sustained bandwidth | memory-bandwidth | fewer bytes: reuse, tile shape, fusion, layout, L2-friendly raster and XCD remap |
| Power at the limit, gfx clock well below max, MFMA busy high relative to the clock | power-capped | less energy per useful operation: fewer L2 requests and LDS instructions per MFMA (larger register tiles, operand reuse in registers, input-reuse schemes), fewer VALU per MFMA |
| Power below the limit, clock near max, MFMA busy high | compute | instruction mix: wider-K atoms, fewer non-MFMA instructions in the loop, better issue overlap |
| Wait cycles high, MFMA busy low, low occupancy | latency | occupancy, ILP, prefetch depth, software pipelining |
| Bank-conflict cycles high, LDS instructions per MFMA above the model | LDS | layout, swizzle or padding, wider LDS reads, fewer LDS round trips |
| Kernel time under ~10 µs, grid smaller than the CU count | launch | more work per workgroup, fusion, persistent or stream-K schedules |

Data movement costs energy in proportion to distance: an L2 access costs far more than a register access,
and HBM more again (SOURCED: M. Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC
2014, doi:10.1109/ISSCC.2014.6757323, energy table). The energy roofline makes the same point formally: a
kernel can be compute-bound in time and data-bound in energy (SOURCED: J. W. Choi, D. Bedard, R. Fowler,
R. Vuduc, "A Roofline Model of Energy", IPDPS 2013, doi:10.1109/IPDPS.2013.77). Under a power cap,
energy decides the clock, and the clock decides the time.
