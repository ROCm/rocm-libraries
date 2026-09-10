# GDN/KDA chunk-scan tile prefetch (`prefetch_tiles`)

Branch `users/avirgoel/rocke/gdn-scan-prefetch`, based on `7af7b6af5c`.
All work is in `dnn-providers/hip-kernel-provider/rocke/library/kernels/gfx950/kda_chunkwise.py`
plus two test files. No GPU on this box: everything below is host-side emission,
comgr compilation, and `llvm-objdump` disassembly of the resulting code object.

---

## 1. What the loop looked like before I touched it

`build_kda_chunk_scan` -> `scf_for_iter` over `n in [0, nc)`, one workgroup per
`(batch, head, v-band)`. Per iteration, in emission order:

| # | what | where it lands in LDS |
|---|---|---|
| 1 | `stage(gk_ptr,  gk_lds,  C, DK, cd)` | `gk_s`  `[C, DK+pad_dk]` |
| 2 | `stage(gq_ptr,  gq_lds,  C, DK, cd)` | `gq_s`  `[C, DK+pad_dk]` |
| 3 | `stage(kt_ptr,  kt_lds,  DK, C, cd)` | `kt_s`  `[DK, C+pad_cb]` |
| 4 | `stage(a_ptr,   ab_lds,  C, C,  cc)` | `a_s`   `[C, C+pad_cb]` |
| 5 | `stage(aqk_ptr, aqb_lds, C, C,  cc)` | `aqk_s` `[C, C+pad_cb]` |
| 6 | guarded `tid < DK/4` fp32x4 copy | `dec_s` `[DK]` |
| 7 | `b.sync_lds_only()` | — |
| 8 | `_emit_scan_body(sc, carried, tile)` | reads all six |

`stage` is a `global_load_vN(..., 8)` feeding a `smem_store_vN(..., 8)` — one
128-bit load and one `ds_write_b128` per thread per slot. The load and the write
are adjacent in the emitted IR, so **the wait for a tile's data sits immediately
in front of that tile's LDS write**, and the whole staging block sits in front of
the barrier that publishes it, which sits in front of all the math.

Loop-carried values: only the `sc.NS` state accumulator vectors (`s0..s7` at the
tuned geometry, fp32 `<4 x float>` each). The chunk index `n` is the induction
variable; `nc` is a kernel parameter, so the loop is in-kernel and its trip count
is a runtime value. Nothing else crosses an iteration — the `S^T` mirror
(`stb_s`) and `V~` (`vn_s`) are rebuilt from registers inside every body.

Reads of the staged tiles inside `_emit_scan_body`:

* `gk_s` — `Z^T = S^T GK^T`, first product.
* `a_s` — `V~^T = R^T A^T`, second product.
* `gq_s`, `aqk_s` — `O = GQ S + Aqk V~`, third product.
* `kt_s`, `dec_s` — `S^T <- Diag(dec) S^T + V~^T Kt^T`, **last** product.

That last row is why a single buffer cannot work for this kernel: three of the
six tiles are still live at the point where the fused kernel's `_InputPrefetch`
lands its writes, and `dec` is live to the very last instruction group.

## 2. What the ISA actually does with that (the real problem)

Disassembling the default kernel (`gfx950`, GDN geometry: `C=32, DK=DV=128,
block_size=64, scan_atom_m=16, value_splits=8, has_initial_state, token_major`)
shows LLVM already rotates the loop so the staging block ends up *after* the scan
body of the previous chunk. But it does **not** overlap it with anything:

```
default kernel, chunk loop = 600 instructions
  28 v_mfma at indices  86..405
  29 staging global_load_dwordx4 at indices 412..596
  28 full  s_waitcnt vmcnt(0)  interleaved between those loads
  MFMAs issued after the first staging load: 0
```

The register allocator is out of VGPRs (228 in use), so it recycles one `v[0:3]`
quad for the staging: `load -> s_waitcnt vmcnt(0) -> ds_write_b128 -> load ->
s_waitcnt vmcnt(0) -> ...`, 28 times. The staging is effectively **serialised**,
with one HBM round trip exposed per load and zero MFMA work covering any of them.
That matches the counters in the ticket (`SQ_WAIT_ANY` 56% of wave cycles,
`SQ_INST_LEVEL_VMEM / SQ_WAIT_ANY` = 93%, one wave per CU so nothing else runs).

## 3. What `prefetch_tiles=True` does

Opt-in flag on `KdaChunkScanSpec`, default `False`, appended to `kernel_name()`
as `_pf` only when set. Every staged tile gets a second buffer, selected by a
loop-carried `buf` bit that biases the *row index* (`_ScanCtx.buf_bias`), so the
allocations stay one memref each and the scan body is unchanged.

```
prologue                       load chunk 0 -> write buffer 0   (guarded on nc > 0)
loop n, carrying (state, buf):
    scan body on chunk n, reading buffer buf
      ... Z^T, then the residual's own V loads from HBM ...
      >>> issue chunk n+1's 29 tile loads          (registers, no wait)
      ... V~, O, state update: 20 of the 28 MFMAs ...
      >>> write them into buffer 1-buf             (the vmcnt wait lands here)
    yield (state', 1-buf)
```

Two placement facts drove the design, and both are load-bearing:

* **The issue cannot be earlier than the residual's V load.** `vmcnt` retires in
  order. The scan body loads `V` from HBM in the residual step; the wait that
  load forces would drag every tile load issued before it in with it. So the
  scan's prefetcher declares `issue_after_v = True` and `_emit_scan_body` calls
  `issue()` after the residual instead of at the top. (The fused kernel parks `V`
  in LDS during its solve and has no HBM load in its scan body, which is exactly
  why its `_InputPrefetch` can issue first thing. Both flags default to the
  fused behaviour, so its IR is untouched.)
* **The commit cannot be that late without the second buffer.** `GQ`, `Aqk`,
  `Kt` and `dec` are read after the fused kernel's commit point.

Measured on the emitted code object, same geometry:

```
prefetch kernel, chunk loop = 687 instructions
  29 staging global_load_dwordx4 at indices 245..371
  full s_waitcnt vmcnt(0) between staging loads: 0      (was 28)
  first wait feeding a staging ds_write_b128: index 594 (was 454, 42 after the load)
  in the load -> wait window: 20 v_mfma and 30 ds_read  (was 0 and 0)
```

So all 29 requests are in flight simultaneously and the waits (`vmcnt(29)`
descending to `vmcnt(8)`) are behind 20 of the body's 28 MFMAs.

## 4. LDS accounting

`lds_bytes()` doubles the six staged tiles and nothing else. `stb_s` and `vn_s`
are rebuilt from registers each chunk, so they keep one copy.

GDN geometry (`C=32`, `DK=128`, `ev = 128/8 = 16`, `pad_dk=8`, `pad_cb=8`):

| tile | shape | default | prefetch |
|---|---|---:|---:|
| `gk_s`  | bf16 `[C, DK+8]`  |  8,704 | 17,408 |
| `gq_s`  | bf16 `[C, DK+8]`  |  8,704 | 17,408 |
| `a_s`   | bf16 `[C, C+8]`   |  2,560 |  5,120 |
| `aqk_s` | bf16 `[C, C+8]`   |  2,560 |  5,120 |
| `kt_s`  | bf16 `[DK, C+8]`  | 10,240 | 20,480 |
| `dec_s` | fp32 `[DK]`       |    512 |  1,024 |
| `stb_s` | bf16 `[ev, DK+8]` |  4,352 |  4,352 |
| `vn_s`  | bf16 `[ev, C+8]`  |  1,280 |  1,280 |
| **total** | | **38,912** | **72,192** |

Budget is `163,840 / min_occupancy(2) = 81,920`, so this fits with 9,728 B spare
and `min_occupancy=2` did **not** have to be relaxed. The code object's
`group_segment_fixed_size` reads back 72,192, matching `lds_bytes()` exactly.

The ticket's estimate was 71,680 because it left `dec` single-buffered. `dec` has
to be doubled: it is read by the very last product in the body, so one copy would
be overwritten by the next chunk's staging while it is still live. The extra cost
is 512 B.

The default `KdaChunkScanSpec()` (no v split, `ev = 128`, so `stb_s` alone is
34,816 B) needs 111,616 B with prefetch and is therefore **rejected** at
`min_occupancy=2`. That is the existing budget rule doing its job, not a new
restriction; it validates at `min_occupancy=1`.

## 5. Resources (comgr + llvm-objdump, gfx950)

| | default | prefetch |
|---|---:|---:|
| VGPR | 228 | 330 |
| SGPR | 44 | 52 |
| **scratch** | **0** | **0** |
| LDS | 38,912 | 72,192 |
| hsaco | 12,688 B | 15,336 B |
| loop body | 600 instr | 687 instr |

**No spilling.** VGPR 228 -> 330 is the price of holding a chunk's whole staging
payload live across two thirds of the body. At this geometry the grid is
`BH * value_splits = 256` single-wave workgroups on 256 CUs, so occupancy is 1
wave/CU either way and the VGPR rise costs nothing there; on a geometry where
waves per SIMD is the binding constraint it would.

Other geometries built and compiled clean (scratch 0, ISA LDS == `lds_bytes()`):

* `value_splits=1, block_size=256`, 4 waves, `min_occupancy=1`: 111,616 B, VGPR 240.
* `chunk=16, block_size=512, pad_cb=16`, 8 waves, `min_occupancy=1`: 81,920 B,
  VGPR 106. This one exercises the guarded/clamped staging pass
  (`n_slot=256 < block_size=512`).

## 6. Default path is byte-identical

Both required specs, built from this branch and from `7af7b6af5c`, lowered with
`_lower_kernel_to_llvm_python` and diffed: **no differences**, all three LLVM
flavors.

GDN scan (`head_k=head_v=128, chunk=32, block_size=64, scan_atom_m=16,
value_splits=8, has_initial_state=True, token_major_io=True`):

| flavor | sha256 | bytes |
|---|---|---:|
| llvm20 | `afcfbf2be1ff5820a3905ebe0c077c14155d782c5f6c60c6fb279410a81f5c7d` | 130,296 |
| llvm22 | `f1d6c1733f200f16a236c3732e2ea5ccb66a803c43f97e19a3c92a460bbceb12` | 130,303 |
| llvm23 | `3f0284f12a55ba3e6d4ecf4b0b365ff3c040c71d0eb5ee12db5b581308e4fad8` | 130,307 |

KDA scan (`KdaChunkScanSpec()`, the spec the parity tests enforce):

| flavor | sha256 | bytes |
|---|---|---:|
| llvm20 | `c789c33410b0e19a458c4fff0742340465ef84ae5b8f8c810dbfd8443056d3a9` | 173,959 |
| llvm22 | `6141220badadc913363758769b31c38240b7138f1beb0585d27472b8e29e7fbb` | 173,966 |
| llvm23 | `3a5994d628f0685de3b5ee259e73355981f3e40add204aca5f996a7eaacf6978` | 173,970 |

Independently, `tests/golden/kda_gfx950_ir_sha256.json` was regenerated: all 20
pre-existing cases (both chunk sizes, both scan atoms, split and fused, every
value-split geometry, the raw/GDN prep fusions) kept their hashes across all
three flavors; the only change to the fixture is the added
`kda_gfx950/split_c32_scan_vs8_prefetch` entry. That covers the fused kernel too,
which shares `_ScanCtx` and `_emit_scan_body` with the scan.

## 7. Negative result: direct-to-LDS DMA does NOT work here

My first implementation used `global_load_lds` (the `llvm.amdgcn.global.load.lds`
DMA the IR builder already exposes and the gfx942 attention kernels use). It
needs no VGPR landing zone, so it looked like the obviously better way to hold a
chunk's tiles in flight across the whole body. It was built, compiled and
disassembled. **It does not hide anything, and I dropped it.**

* Correctness of the emission was fine: 258 `global_load_lds` per chunk (66
  `_dword` for the `DK`-wide rows, 192 `_ubyte` for the 64 B rows, 2 for `dec`),
  LDS 72,192 B, scratch 0, VGPR **188** (lower than the default's 228).
* But the backend inserts its own `s_waitcnt vmcnt(0)` **immediately after the
  DMA block and before the first following LDS instruction** — measured at body
  index 1237, with the last DMA at 1235 and the first MFMA at 1307. LLVM's
  `SIInsertWaitcnts` tracks LDS-DMA stores and must assume they alias any
  subsequent `ds_read`/`ds_write`; the destination is an `inttoptr i64` it cannot
  disambiguate, and 258 of them overflow its tracking table anyway. So the wait
  cannot be deferred past the issue no matter where the issue is placed, because
  every part of the scan body touches LDS.
* Net effect: the explicit `s_waitcnt(vmcnt=0)` I placed at the top of the body
  became dead, the real drain sat in front of all the math, and the variant paid
  an extra ~1,000 instructions per chunk of address arithmetic (loop body 1,655
  instructions vs 600) for it. Also 192 of the 258 DMAs move only 64 B each,
  because a `global_load_lds` call fills one *contiguous* wave-wide block and the
  padded row pitch breaks contiguity at every row.

To make that route work you would need the DMA destination to be an AA-visible
LDS object distinct from everything read in the body — i.e. separate allocations
per buffer plus the chunk loop unrolled by two so the buffer identity is static,
and probably unpadded destination rows so a tile is one contiguous run
(`kt_s` would go from 128 calls to 8). That is a much larger change, it perturbs
the LDS read layout the ticket said to leave alone, and I have no way to measure
whether it wins. Recorded here as the follow-up, not attempted.

The shipped register-staged version does not have this problem: the wait is
forced by a *register* dependency, so `SIInsertWaitcnts` places it exactly at the
`ds_write` that consumes the value, which is where I put it.

## 8. What I could NOT verify (no GPU on this box)

* **Numerical equivalence.** Nothing was executed. The claim that the prefetch
  path computes the same thing rests on: (a) `issue`/`commit` reuse the default
  `stage` decomposition unchanged — same `off = vidx*8`, same
  `[off//cols, off%cols]` destination, same chunk base, same predicate — with
  only a row bias added; (b) the bias is `buf*C` for the `C`-rowed tiles and
  `buf*DK` for `kt_s`/`dec_s`, always in `[0, 2*rows)`; (c) the read side uses
  `buf` and the write side uses `1-buf`. Not the same as running it.
* **Any speedup.** No wall clock, no rocprof, no ATT. Everything in §2/§3 is
  static instruction placement in the disassembly. Whether removing 28 serialised
  round trips per chunk beats +87 instructions of loop body and +102 VGPRs is a
  hardware question.
* **The C++ lowering engine.** `rocke_engine` is not importable here, so
  `backend="cpp"` silently fell back to the Python lowerer (it printed the
  fallback warning). The new path emits only ops the C++ engine already handles
  on other kernels (`memref.global_load_vN`, `tile.smem_store_vN`, `arith.select`,
  `scf.for` with an extra i32 iter arg), but I did not prove byte-equality
  between the two engines for the prefetch variant. **Run `backend="both"` on a
  box with the engine built before trusting it in the C++ path.**
* **Multi-wave hazards on real hardware.** At the GDN geometry the workgroup is
  one wave and the backend elides every `s_barrier` (the disassembly contains
  none), so the cross-wave WAR/RAW reasoning is untested by the artifacts I can
  produce. The 4-wave and 8-wave geometries compile but were not run.
* **Dispatcher reachability.** `library/dispatch/` was deliberately not touched,
  so nothing selects `prefetch_tiles=True` yet. It is reachable only by
  constructing the spec directly.

## 9. Correctness risks, ranked

1. **Buffer-alternation bug would be silent.** If the read bias and write bias
   were ever the same parity, the scan would read the next chunk's tiles and
   produce plausible-looking wrong numbers, not a crash. The GDN parity test is
   the gate; run it before enabling the flag anywhere.
2. **Cross-wave publication.** The commit writes buffer `1-buf` just before the
   body's closing `sync_lds_only()`. WAR against the previous chunk's reads is
   covered by *that* chunk's closing barrier; RAW against the next chunk's reads
   is covered by this one. Both barriers already existed. On the single-wave GDN
   geometry the barriers are elided and only per-wave LDS ordering carries it —
   fine, but it means the multi-wave path is the one that needs the real test.
3. **The last chunk prefetches itself.** When `n+1 == nc` the index is clamped to
   `n`, so the final body re-reads chunk `n`'s tiles into the buffer nobody
   reads. Chosen over an `scf.if` because a value defined in a region cannot
   outlive it (the same reason `_emit_stage_issue` clamps rather than branches).
   Costs one chunk of redundant HBM traffic per stream — 1.6% at `nc=64` — and is
   in-bounds by construction.
4. **Register pressure is geometry-dependent.** 330 VGPRs at the tuned geometry
   with zero scratch, but a geometry with more slots per thread would push the
   staging payload higher. There is no spec-level check for this; a spill would
   show up as `scratch_bytes > 0` in `analyze_hsaco` and would almost certainly
   erase the win.
