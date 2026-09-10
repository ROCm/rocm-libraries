# Option A — split the GDN chunkwise prep kernel so `chunk = 64` fits

Branch `users/avirgoel/rocke/gdn-c64-split`, worktree `gdn/optA-wt`, base
`7af7b6af5c`. Host-side only: **no GPU on this box**, so nothing here has been
run on hardware. Everything below is spec arithmetic, emitted IR, and a
compiled gfx950 code object.

## The problem in one line

The prep kernel keeps thirteen tiles live in LDS (Local Data Share — the small
per-workgroup scratchpad). At `C=64` they add up to **189,184 B** against a
**163,840 B** budget: over by 25,344 B (15%). The scan is not the blocker —
`is_valid_scan_spec` already accepts `C=64`.

## What changed

Two new files. **`kda_chunkwise.py` is not touched at all** (`git status` shows
three untracked additions and zero modified files), so the parent PR's
byte-identical-IR guarantee holds by construction, and is proved below anyway.

| file | what it is |
| --- | --- |
| `library/kernels/gfx950/kda_chunkwise_c64.py` | new specs, validators, emitters and builders for the two halves |
| `library/builders/gfx950/kda/c64_variant.py` | the uniform `VARIANT` / `specs_c64` / `alloc` / `run_prep` / `lds_report` entry point |
| `library/builders/gfx950/kda/verify_c64_split.py` | the host-side proof script (four checks, run below) |

The prep kernel is cut at the seam between phase 5 and phase 6:

1. **Half A — `rocke_kda_chunk_prep_tiles`** (`build_kda_chunk_prep_tiles`).
   Phases 1–5: stage `q/k/g/beta`, cumulative log decay, `dec = gamma_C`, the
   fused elementwise pass, and the two `C x C` MFMAs that produce
   `T' = StrictTril(Diag(beta) Akk)` and `Aqk = Tril(.)`. Writes `gk`, `gq`,
   `kt`, `dec`, `aqk` to their existing destinations, plus `T'` to a **new**
   fp32 `[NT, C, C+pad_c]` buffer.
2. **Half B — `rocke_kda_chunk_prep_solve`** (`build_kda_chunk_prep_solve`).
   Reads `T'` back (fp32 for the substitution, bf16 for the rank update),
   rebuilds `RHS = Diag(beta)` from `beta_ptr` directly, runs the blocked
   forward substitution, writes `a`.

Not carrying `a_mat` across the boundary is the whole trick: it is what keeps
half A under budget. `run_prep` launches A then B on the same stream, so the
parent's harness still makes one call and gets the same six tiles.

### One real algorithm change, in half B

The single kernel's rank update assumes one MFMA atom covers the whole chunk
(`32x32` at `C=32`). At `C=64` it does not, so the update is now tiled: for each
solve block, the product is computed over `C / atom.n` column panels of the row
panel that holds the block. A block sits wholly inside one row panel (the
validator enforces `solve_block | atom.m`), so only that panel row runs — two
`32x32` panels per block step at `C=64`, not four. At `C=32` this collapses to
exactly one panel and the emitted schedule is the single kernel's.

## LDS accounting, before and after

Real numbers, from `spec.lds_bytes()` **and** cross-checked against the
`smem_alloc` shapes the builder emits and the `addrspace(3)` pool in the
compiled LLVM IR. All three agree exactly.

At `C=64`, `DK=DV=128`, `pad_dk=8`, `pad_c=4`, `pad_cb=8` (so `PDK=136`,
`PC=68`, `PCB=72`):

| tile | shape | bytes | A | B |
| --- | --- | ---: | :-: | :-: |
| `g_cum` fp32 | `[64,128]` | 32,768 | ● | |
| `k_s` bf16 | `[64,128]` | 16,384 | ● | |
| `q_s` bf16 | `[64,128]` | 16,384 | ● | |
| `x_s` bf16 | `[64,136]` | 17,408 | ● | |
| `y_s` bf16 | `[64,136]` | 17,408 | ● | |
| `xq_s` bf16 | `[64,136]` | 17,408 | ● | |
| `m_mat` fp32 (`T'`) | `[64,68]` | 17,408 | ● | ● |
| `aqk_mat` fp32 | `[64,68]` | 17,408 | ● | |
| `a_mat` fp32 | `[64,68]` | 17,408 | | ● |
| `tb_s` bf16 | `[64,72]` | 9,216 | | ● |
| `zs_s` bf16 | `[64,72]` | 9,216 | | ● |
| `beta_s` fp32 | `[64]` | 256 | ● | ● |
| `gl_s` fp32 | `[128]` | 512 | ● | |

```
single-kernel prep at C=64   189,184 B   over budget by 25,344 B   REJECTED
half A (phases 1-5)          153,344 B   10,496 B headroom         OK
half B (phases 6-7)           53,504 B  110,336 B headroom         OK
budget                       163,840 B
```

The predicted split in the assignment was 153,344 / 53,504 — the real accounting
lands on exactly those numbers, so the seam did not have to move.

For scale, the same halves at the shipping chunk lengths:

| chunk | half A | half B | single kernel |
| ---: | ---: | ---: | ---: |
| 16 (`pad_cb=16`) | 32,576 | 4,672 | 35,904 |
| 32 | 68,736 | 14,464 | 78,464 |
| 64 | 153,344 | 53,504 | 189,184 |

## Verification performed (no GPU)

`python library/builders/gfx950/kda/verify_c64_split.py` — all five checks pass.

1. **Default path unchanged (constraint 2).** Loads `kda_chunkwise.py` from
   `7af7b6af5c` *and* from the working tree as two standalone modules (the file
   has no relative imports), builds the default GDN prep spec from both
   (`chunk=32`, `raw_inputs=True`, `gate_kind="gdn"`, `kv_group=2`,
   `block_size=256`) and diffs the IR texts:
   `base 396,333 chars sha256 1f3b305b947add51` vs
   `live 396,333 chars sha256 1f3b305b947add51` — **diff EMPTY**.
   `git status` independently shows no tracked file modified.
2. **Both halves validate and fit at `C=64`.** `is_valid_prep_tiles_spec` and
   `is_valid_prep_solve_spec` both return `(True, "ok")`; `lds_bytes()` is
   153,344 / 53,504 B and equals the bytes the emitted `smem_alloc` ops request.
3. **Both halves compile** to a real gfx950 code object (24,608 B / 14,968 B
   hsaco), with `addrspace(3)` pools of exactly `[153344 x i8]` and
   `[53504 x i8]`. Also compiled clean at `C=16` and `C=32`.
4. **The generalized solve is the solve it claims to be.** The panelized
   schedule — `MfmaAtom.lane_to_output` mapping, panel loop, `zs`/`tb` layout,
   in-block substitution — is replayed in float64 and checked against
   `inv(I + T') @ diag(beta)`: rel err `≤ 6.2e-16` for every
   `C ∈ {16,32,64} × solve_block ∈ {8,16,32}`.
5. **The host path hands each half exactly the arguments its ABI declares.**
   With `torch` stubbed (this box has none), `alloc` and `run_prep` run for
   real: `alloc` returns a superset of `alloc_tiles` plus `tp` at
   `fp32 [1024, 64, 68]`, and the two recorded launches carry 17 and 7
   arguments whose names equal the emitted signatures element for element, at
   `grid=(1024,1,1)`, half A before half B, on one stream. This is the check
   that catches argument-name drift between a signature and its `run_*`, which
   is the classic way a two-kernel split breaks.

## What I could NOT verify

* **Anything on hardware.** No GPU on this box. No numerical parity against the
  fp64 oracle, no real dispatch, no timing. Check 5 above proves the argument
  dicts and grids match the ABI, but it dispatches nothing.
* **The predicted ~124 us scan.** Not measured, and see the caveat below.
* **Prep occupancy halves, and this is a real regression.** Two workgroups per
  CU needs ≤ 81,920 B. The shipping single-kernel prep at `C=32` asks 78,464 B,
  so it gets two. Half A at `C=64` asks 153,344 B and gets **one**. Half B
  (53,504 B) gets three. I did not measure what that costs the prep phase — the
  prep is bandwidth-heavy and fully parallel over chunks, so it may not care,
  but "may not care" is a guess, not a result. Note this is inherent to `C=64`
  and not to the split: the `C x DK` family alone is 117,760 B at `C=64`.

## Known risks

1. **Lost overlap (called out in the assignment, confirmed).** In the single
   kernel phase 6 runs on wave 0 while the other waves emit `Kt`
   (`_emit_idle_during_solve`). Splitting removes that window: half A emits `Kt`
   on every wave after the `Aqk` store, and half B leaves three of its four
   waves idle across the serial substitution. **I could not measure this.** It is
   the most likely way Option A loses.
2. **Extra traffic and an extra dispatch.** `T'` costs one 16 KB round trip per
   chunk at `C=64` (write in A, read in B) plus one more kernel launch per prep.
   At B1/T2048/Hv32 that is 1,024 chunks → ~16 MB each way per prep call.
3. **The `C=64` scan is not an apples-to-apples continuation.** Under the
   default `min_occupancy=2` rule, `block_size=64 / scan_atom_m=16 /
   value_splits=8` (78,848 B) is the *only* legal scan shape at `C=64` — a
   longer chunk widens every staged scan tile. The `C=16`/`C=32` baselines were
   measured at `value_splits=1`. Relaxing to `min_occupancy=1` re-opens
   `value_splits ∈ {1,2,4}` (125,440 / 98,816 / 85,504 B, one workgroup per CU).
   `specs_c64(value_splits=...)` exposes all four so the race can sweep them;
   the prep halves are identical in every case. **Comparing `C=64 @ vs=8`
   against `C=32 @ vs=1` would measure two changes at once.**
4. **`T'` precision is unchanged but its trip is new.** `T'` crosses the kernel
   boundary in fp32, the same precision it had in LDS, so no accuracy is lost at
   the seam. The pad columns of the `[NT, C, C+pad_c]` buffer are never written
   and never read; only `[0, C)` of each row moves.
5. **`beta` is loaded and cooked twice** (once per half). Cheap — one f32 per
   token — but it means the sigmoid is evaluated twice; bit-identical both
   times, since it is the same `_sigmoid_via_exp2` on the same input.
6. **Two validator rules I added that the single kernel does not have.**
   `block_size >= chunk` (both halves stage `beta` under one `tid < C`
   predicate) and `chunk * head_k % (8 * block_size) == 0` (the all-wave `Kt`
   sweep has no tail predicate). The second is a latent hole in the existing
   kernel too — `C=16, block_size=512` passes `is_valid_spec` upstream and would
   under-cover `Kt` — but fixing that is out of scope here and I did not touch it.

## Entry points (the uniform contract)

`library/builders/gfx950/kda/c64_variant.py`:

```python
VARIANT = "split"
specs_c64(*, with_h0=True, kv_group=2, value_splits=8)  # -> (scan, (tiles, solve))
alloc(nt, prep, device="cuda")                          # alloc_tiles + "tp"
run_prep(prep, q, k, g, beta, ws, scale, stream=None, *, batch, heads,
         tseq, nc, a_log, dt_bias)                      # launches A then B
lds_report()                                            # {kernel: bytes, ..., "budget": 163840}
```

`lds_report()` returns:

```python
{'rocke_kda_chunk_prep_tiles': 153344,
 'rocke_kda_chunk_prep_solve': 53504,
 'peak': 153344,
 'rocke_kda_chunk_prep': 189184,   # the single kernel, for scale
 'budget': 163840}
```

## First thing to do on hardware

Run the split prep at **`C=32`** against the single-kernel prep and diff the six
tiles. `C=32` exercises the identical code path with a schedule that must match
the shipping kernel's exactly, so any mismatch there is a seam bug, not a
`C=64` bug. Only then move to `C=64` parity against the fp64 oracle.
