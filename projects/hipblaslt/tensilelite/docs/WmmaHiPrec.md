# WmmaHiPrec

`WmmaHiPrec` is a TensileLite kernel parameter for gfx1250 GEMMs with FP8, BF8 or FP4 inputs, MX
types included. At most one of A and B can be FP4. It controls the signs of the WMMA operands and
accumulators along K. The kernel flips signs in the main loop and restores them before the epilogue.
The flips are exact, so only the rounding changes.

| Value | What the kernel does | Cost |
|---|---|---|
| `0` (Default) | Nothing. | - |
| `FlipNegate` | Every WMMA computes `D = A*B - C`, and one operand is negated on every other K step. The accumulator holds `+S, -S, +S, ...` along K. Each wave draws one random coin per tile, which picks the step that is negated first. | XORs in the loop |
| `DoubleStep` | Every K step runs each WMMA twice with C negated, the second time with one operand negated. The two roundings of a step land on accumulators of opposite sign. | 2x the WMMA work |

`WmmaHiPrec` 0 leaves existing kernels unchanged.

Set it in a TensileLite yaml with:

```yaml
ForkParameters:
  - WmmaHiPrec: [FlipNegate]        # 0, FlipNegate or DoubleStep
```

---

## 1. FlipNegate

```
mask = coin ? flip : 0            // one coin per wave and tile
for each K step:
    F[*] ^= mask                  // F = the operand with fewer fragments
    C[*] = A[*] x B[*] - C[*]
    mask ^= flip
C *= (mask == 0) ? -1 : 1         // after the loop
```

`flip` is the sign bits of a packed dword: `0x80808080` for FP8 / BF8, `0x88888888` for FP4. Every
WMMA negates C and every K step toggles the mask, so the chain ends at `-S` exactly when the mask is
0, for both coins and every chain length.

The coin is a hash of the realtime clock, the wave id and the work-group ids. Two runs can therefore
differ in the last bits.

| Area | File | What |
|---|---|---|
| Coin | `KernelWriterAssembly.wmmaHiPrecSetup`, called from `KernelWriter.setupNewTile` | Draws the coin and sets `sgprHiPrecParity`, the mask of the next K step. This is a dedicated SGPR: a temporary in the loop could overlap `sgprMulticastMask` and corrupt loads. |
| Flips | `KernelWriterAssembly.mfmaIter` | XORs each fragment with the mask before its first WMMA use, then toggles the mask. |
| Sign restore | `KernelWriterAssembly.wmmaHiPrecUnsign`, first in `endSummation` | Runs before anything reads or moves the accumulators. `WmmaDToValuMinSlots` (section 5) keeps it far enough behind the last WMMA. |
| One loop per coin | StinkyTofu `RegionClonePass`, job `WmmaHiPrecPhase` | Gives each coin its own main loop. The XORs with a zero mask and the toggles are removed, so only every other K step has XORs. The pass leaves the loop unchanged when it has an odd number of K steps. |

## 2. DoubleStep

```
for each K step:
    C[*] = A[*] x B[*] - C[*]     // pass 0: every WMMA of the tile
    F[*] ^= flip                  // F = the operand with fewer fragments
    C[*] = A[*] x B[*] - C[*]     // pass 1: the same WMMAs
C *= -0.5                         // after the loop: C = -2 * A*B
```

With P = A*B of the step, pass 0 gives `C1 = P - C0` and pass 1 gives `C2 = -P - C1 = C0 - 2P`. If
the rounding always goes in the same direction, the rounding errors of the two passes cancel. Each pair
is inside one K step, so tails and odd step counts need no bookkeeping. The result does not depend on
a random coin.

| Area | File | What |
|---|---|---|
| Passes | `KernelWriterAssembly.mfmaIter` | Runs the tile loop twice. Pass 1 negates each fragment in place before its first use. |
| Scale | `KernelWriterAssembly.wmmaHiPrecUnsign` | Multiplies every accumulator by -0.5, which is exact. |
| HalfPLR | `KernelWriter.py` | The second half of the local reads overwrites fragments that pass 1 still needs, so it starts after 3/4 of the WMMAs instead of 1/2. |

## 3. Common parts

| Area | File | What |
|---|---|---|
| Parameter | `Common/ValidParameters.py`, `GlobalParameters.py`, `RequiredParameters.py` | Values 0, FlipNegate and DoubleStep; default 0. |
| Rejects | `SolutionStructs/Solution.py` | See below. |
| C negate | rocisa `MFMAInstruction.negAcc`, `MXMFMAInstruction.negAcc` | Prints `neg_lo:[0,0,1]`, after the matrix reuse hints as the assembler requires. |
| C negate in StinkyTofu | `LogicalInstructionData.hpp`, `ToStinkyTofuUtils.cpp`, `ToStinkyAsmPass.cpp` | `negAcc` of the MFMA and MX MFMA data becomes `negLo = {0, 0, 1}`. |

Rejected configurations: other targets than gfx1250; A or B not FP8 / BF8 / FP4; A and B both FP4;
an accumulator other than FP32; sparse; complex; WMMA shapes other than 16x16; DirectToVgpr;
`UseSubtileImpl`; `numSubTiles > 1`, `ForceUnrollSubIter`, `InnerUnroll != 1`; F32X emulation;
ReuseAcrossPersistent; `MIWaveTile` above 16, except for FP8 without MX blocks or with MX block 32
on both sides.

StreamK is supported. A tile split along K is safe: each
part sets its signs up at its own start and restores them before it stores its partial sum.

`Tests/unit/test_WmmaHiPrec.py` replays the sign bookkeeping with exact arithmetic, checks the signs in
generated FP8 and MX FP8 kernels, and covers every reject reason.
`Tests/common/gemm/gfx1250/wmma_hiprec.yaml` runs the same kernels on the GPU and validates every result.

### Limits

The rounding error cancels when the products of a sum have mixed signs or lie within a few powers of
two. On same-sign data with a wide range (all FP8 codes equally likely, or log-normal with sigma 2)
part of it remains, and it can be larger than with `WmmaHiPrec` 0.

---

## 4. LocalSplitU VGPR reuse (`tensilelite/Components/LSU.py`)

The LocalSplitU reduction took its registers on top of the accumulators, although the accumulators
are no longer needed once they are in LDS. With LSU 4 and MIWaveTile 8x8 the kernel ran out of VGPRs.
For FlipNegate and DoubleStep, the accumulator registers now go back to the pool after the last local
write. Kernels with `WmmaHiPrec` 0 keep their allocation.

---

## 5. StinkyTofu scheduling options

These are module options (`include/stinkytofu/bindings/python/Module.hpp`). All defaults keep the
previous schedule. `KernelWriter.py` sets them for FlipNegate and DoubleStep, and a yaml can override them:

```yaml
ForkParameters:
  - StinkyTofuParameters:
    - {WmmaParentValuLeadWindows: 48}
```

### `WmmaParentValuLeadWindows` (int, default 2)

How many WMMA windows before its first consumer a VALU that feeds a WMMA may issue. With 2, the flip
XORs are squeezed into two windows and stall the matrix unit. KernelWriter sets 48 for FlipNegate when
the wave tile has at least 64 blocks, and for DoubleStep when both sides are at least 4.

### `WmmaParentValuFirst` (bool, default false)

A ready VALU that feeds a WMMA goes before ds_loads and other fillers. It is only useful together
with a larger lead. KernelWriter sets it for DoubleStep, with the lead of 48.

### `WmmaFlipClearWindows` (int, default 0 = off)

FlipNegate gets one loop per wave coin from `RegionClonePass`, after the scheduler has placed the XORs
of both coins together. Half of them are then deleted, and the rest run right up to the LDS barriers,
so the WMMA queue is empty when the wave waits. `WmmaFlipPlacementPass` places the XORs of each loop
again: from 10 WMMAs behind the ds_load up to the first use, at most 3 per WMMA, and none in the last
N WMMAs before a barrier wait or a stage end. Flips may cross a stage or the back-edge; the loop entry
then gets the flips it misses. The pass computes `s_wait_dscnt` again and replays the old and the new
order symbolically. It leaves the loop unchanged if an operand would differ, if code after the loop
reads a VGPR the loop loads, or if the flips do not all use one mask that stays constant in the loop.
Loops that are not cloned per coin toggle their mask every K step, so a flip must not cross the toggle.

KernelWriter sets 14 for FlipNegate without MX blocks at MIWaveTile 8x8 and VectorWidthB below 8. With
VectorWidthB 8 some kernels get slower, so it stays off there.

### `DsWarDelayWmmas` (int, default 0 = off)

The scheduler works block by block. At a stage top it does not see that the last WMMA still reads the
MX scale registers the next ds_load overwrites, and the hazard rules then need
`s_wait_alu va_vdst(0)`, which drains the WMMA queue. `DelayWarDsLoadPass` moves such a load N WMMAs
later, with the other scale loads of its window. "War" in the names is write-after-read.

KernelWriter sets 12 for FlipNegate with MX blocks at MIWaveTile 8x8.

### `WmmaDToValuMinSlots` (int, default 0 = off)

After the loop the first VALU that restores the accumulators can follow the WMMA that writes them.
`InsertCoexecHazardPass` then puts `v_nop`s in between until N VALUs separate the two. Its coexec rule
does that behind the nearest WMMA only; this option also covers older ones. KernelWriter sets 3 for
FlipNegate and DoubleStep, the most that an FP8, BF8 or FP4 WMMA needs. A yaml can raise it, not lower
it.
