# Review 3 main-loop pipeline diff

Positions count preceding MFMAs in the current tile. Native bodies0–19 execute once; hand row5 repeats two bodies nine times, rows6/8 repeat six bodies three times, and hand row23 has twenty bodies. Each expands to480computeMFMAs. Terminal tile19 has alternative fused/unfused paths: its entry and first linear24MFMAs are shown; terminal store control flow is not inferred by this parser. Detailed instructions and line references are in evidence/review3-loop-diff.json.

Both sides use the same FP32 scale contract and total400-register allocation (256VGPR/144AGPR). Weight banks: row5 two, rows6/8/23 three; weight prefetch distance: row5 one K tile, rows6/8/23 two. Activation global prefetch distance is two tiles at rows5/6/8 and four at row23; B LDS operands are read one tile ahead, with two alternating VGPR/AGPR operand banks. Native scales occupy one current bank through row22 and two prefetched banks at row23; hand scales use two banks throughout. Native pre-ring B stages are64KiB apart; hand B stages24KiB apart. Native row23 and hand row23 both have four24KiB activation stages. The native allocated LDS footprint is131072bytes at rows5/6/8 and163840at row23; hand reserves139264and163840respectively.

| Row | Side | Tile | MFMA | Wait positions | Barrier positions | W global | B global | Scale global | B LDS | Scale LDS |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| row5 | native | 0 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 1,1,1,1,1,1 | 2,4 | 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row5 | native | 1 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 1,1,1,1,1,1 | 2,4 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row5 | native | 2 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 1,1,1,1,1,1 | 2,4 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row5 | native | 5 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 1,1,1,1,1,1 | 2,4 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row5 | native | 18 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row5 | native | 19 | 24 | 0:vmcnt(0),0:lgkmcnt(0),16:lgkmcnt(0),16:lgkmcnt(0),16:0,16:lgkmcnt(0),18:lgkmcnt(0),20:lgkmcnt(0),20:lgkmcnt(0),22:lgkmcnt(0) | 0,20 | — | — | — | — | 0,0,0,0 |
| row5 | hand | 0 | 24 | 0:vmcnt(0) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row5 | hand | 1 | 24 | 0:vmcnt(0) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row5 | hand | 18 | 24 | 0:vmcnt(0) lgkmcnt(0) | 0 | 1,4,7,10,13,16,19,22 | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row5 | hand | 19 | 24 | 0:vmcnt(0) lgkmcnt(0),0:lgkmcnt(0) | — | — | — | — | — | — |
| row6 | native | 0 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row6 | native | 1 | 24 | 0:vmcnt(8),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row6 | native | 2 | 24 | 0:vmcnt(8),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row6 | native | 5 | 24 | 0:vmcnt(8),0:lgkmcnt(0) | 0,1 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row6 | native | 18 | 24 | 0:vmcnt(8),0:lgkmcnt(0) | 0 | — | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row6 | native | 19 | 24 | 0:vmcnt(0),0:lgkmcnt(0),16:lgkmcnt(0),16:lgkmcnt(0),16:0,16:lgkmcnt(0),18:lgkmcnt(0),20:lgkmcnt(0),20:lgkmcnt(0),22:lgkmcnt(0) | 0,20 | — | — | — | — | 0,0,0,0 |
| row6 | hand | 0 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row6 | hand | 1 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row6 | hand | 2 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row6 | hand | 5 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 13,14,16,17,19,20,22,23 | 4,5,7,8,10,11 | 1,2 | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row6 | hand | 18 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | — | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row6 | hand | 19 | 24 | 0:vmcnt(0) lgkmcnt(0),0:lgkmcnt(0) | — | — | — | — | — | — |
| row8 | native | 0 | 24 | 0:vmcnt(0),0:lgkmcnt(0) | 0,1 | 11,13,14,16,18,19,21,23 | 1,1,1,1,1,1 | — | 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row8 | native | 1 | 24 | 0:lgkmcnt(0), vmcnt(8),0:lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,1,1,1,1,1 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row8 | native | 2 | 24 | 0:lgkmcnt(0), vmcnt(8),0:lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,1,1,1,1,1 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row8 | native | 5 | 24 | 0:lgkmcnt(0), vmcnt(8),0:lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,1,1,1,1,1 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row8 | native | 18 | 24 | 0:lgkmcnt(0), vmcnt(8),0:lgkmcnt(0) | 0 | — | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 0,0,0,0 |
| row8 | native | 19 | 24 | 0:0,0:lgkmcnt(0),16:lgkmcnt(0),16:lgkmcnt(0),16:0,16:lgkmcnt(0),18:lgkmcnt(0),20:lgkmcnt(0),20:lgkmcnt(0),22:lgkmcnt(0) | 0,20 | — | — | — | — | 0,0,0,0 |
| row8 | hand | 0 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,2,4,6,7,9 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row8 | hand | 1 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,2,4,6,7,9 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row8 | hand | 2 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,2,4,6,7,9 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row8 | hand | 5 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | 11,13,14,16,18,19,21,23 | 1,2,4,6,7,9 | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row8 | hand | 18 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | — | — | — | 3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14 | 1,1,2,2 |
| row8 | hand | 19 | 24 | 0:vmcnt(0) lgkmcnt(0),0:lgkmcnt(0) | — | — | — | — | — | — |
| row23 | native | 0 | 24 | 0:vmcnt(12),0:lgkmcnt(0) | 0,15 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 0,0,0,0,0,1,1,2,2,3 |
| row23 | native | 1 | 24 | 0:lgkmcnt(0), vmcnt(20) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | native | 2 | 24 | 0:lgkmcnt(0), vmcnt(20) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | native | 5 | 24 | 0:lgkmcnt(0), vmcnt(20) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | native | 18 | 24 | 0:lgkmcnt(0), vmcnt(8) | 0 | — | — | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | native | 19 | 24 | 0:0 | 0 | — | — | — | — | — |
| row23 | hand | 0 | 24 | 0:vmcnt(12) lgkmcnt(0) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | hand | 1 | 24 | 0:vmcnt(20) lgkmcnt(0) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | hand | 2 | 24 | 0:vmcnt(20) lgkmcnt(0) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | hand | 5 | 24 | 0:vmcnt(20) lgkmcnt(0) | 0 | 2,3,5,6,8,10,11,13 | 15,16,18,20,21,23 | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | hand | 18 | 24 | 0:vmcnt(8) lgkmcnt(0) | 0 | — | — | — | 3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15 | 1,1,2,2,3 |
| row23 | hand | 19 | 24 | 0:vmcnt(0) lgkmcnt(0) | — | — | — | — | — | — |

Observed differences and disposition:

- B request grouping: row6 issues six independent requests in hand slots with SA/SB first; later scale-preload rows retain the burst because spreading is measured slower. Both choices belong to the guarded prefetch-lookahead emitter. row23 matches the hand interior request positions.
- Activation request order: native0,3,1,4,2,5 versus hand0,1,2,3,4,5. Hand probes e2t/e2d-b-order preserve the issue positions and all six request triples.
- Scale reads: native current scales after publication and a separateDS0drain; hand reads next scales during the previous tile MFMAs. Hand probes e2t/e2d-serial-scales change only that scheduling difference (with the panel address advance moved as required to preserve values). row23 scale-read positions match.
- WAR barriers: native row6 retains one per refill tile for correctness; hand probe e2t-war adds exactly18dynamic barriers. row8 retains only startup WAR; e2d-startup-war adds one barrier outside the repeated loop. Native cannot remove the startup barrier because tile0 B reads follow publication.
- Loop body footprint: native unrolls20tiles; hand row6/8 uses a six-body runtime loop. e2t/e2d-unroll measures expansion without changing the dynamic compute/load stream.
- Startup publication: native row6/8 has a full global drain followed by current operands; hand publishes early B/scales before the loop and usesvm8+DS0at loop entry. This remains a separate startup scheduling difference; no cost is inferred from counts.
- Native row23 and hand row23 match every interior global/LDS issue position. Native still has its guarded generic prologue and terminal publication barrier; hand has a preloop publication barrier. Instruction counts alone do not establish their costs.
