# AICK-2733 go criteria (PROPOSED, pending the epic owner's confirmation)

Written before any prototype work. The epic owner has not confirmed these yet; the spike result is
reported against them as proposed.

## Pinned comparison point

- gfx950, 256 CUs; bf16; batch 1; 128 query heads, 8 KV heads; head size 128; Sq = Skv = 8192.
- Causal with the selection policy's mask: bottom-right, identical to top-left at Sq = Skv.
- The unified 2D path reads a paged KV cache with block size 64. The dense path reads contiguous BSHD
  tensors holding the same values. FlyDSL runs natively paged at block size 64.
- FLOPs = 4 * Hq * D * S(S+1)/2 = 2.199e12 per call, for every arm.

## GO threshold for a production dual wave-group kernel family (all four must hold)

1. Throughput at the pinned point is at least 0.90 x FlyDSL, both measured in the same process on the
   same node. If FlyDSL cannot run on the allocated node: at least 980 TFLOP/s (0.90 x the recorded
   value of about 1090).
2. Zero VGPR/AGPR spill and zero scratch (static HSACO notes).
3. Bitwise-identical output over 20 repeated runs, and the fp32-reference gate passes over a KV-length
   sweep with odd tile counts and tails.
4. The dual wave-group change alone is at least 5 % faster (paired median, interleaved runs) than the
   best Step-0 configuration of the same kernel body.

NO-GO: any of 1-4 fails. PARTIAL (reported as such): 2, 3 and 4 hold, 1 fails.

## Step-0 rule

The baseline is the swept ceiling of the existing levers (raw-flag sweep of the D128 single-batch
cohort over the D256 knob set plus wave count and waves per EU, and the dense kernel on the same
shapes, numeric gate on). Only a gap to FlyDSL that survives that ceiling counts as structural.
