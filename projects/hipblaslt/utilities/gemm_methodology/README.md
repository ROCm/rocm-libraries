# GEMM methodology tools

Tools of [the GEMM kernel methodology](../../docs/gemm-kernel-methodology.md).

| File | Purpose |
| --- | --- |
| `pin_runner.py` | `hipblaslt-bench` timings at a pinned GPU clock: kernel time from the rocprofv3 kernel trace, clock read back, per-call series. `--mode pick` (library selection) or `--mode all` (every solution in its own process), `--verify` (norm error against the CPU), `--att` (rocprofv3 advanced thread trace). |
| `ubgen.py` | Hardware micro-benchmarks as one-wave assembly kernels (WMMA, fillers of one instruction class, load and store streams, round trips, row gather, LDS layouts, dispatch). Needs the ROCm assembler (`UB_CLANG`). Writes a JSON with the code objects. |
| `ubrun.py` | Runs the micro-benchmarks of `ubgen.py` through HIP at a pinned clock; time per loop iteration as `(T(2N) - T(N)) / N`. |
| `ablate.py` | Assembler launcher (`Tensile_ASM_COMPILER_LAUNCHER`) that rewrites a TensileLite kernel before it is assembled (`ABLATE=nowmma,noload,nolds,nostore,noact,noepi,noloop`). Timing only. |
| `loopcount.py` | Instruction counts of the main K loop of generated kernels, by class. |
| `legal_mt.py` | Macro tiles the hardware limits allow (VGPRs, LDS, waves). |
| `ideal.py` | Ideal shapes of the kernels of a logic file. |

The clock is pinned with `gpu-freq-scoped run <MHz> -- <holder>`; the runners start the holder
themselves and reject points whose clock was not at the pin.
