Review 1: exact row and predecessor attribution on the develop environment. The original branch hand assembly is unchanged; all diagnostics are separately named hand transformations. Generated source cut is 221fbc66e522ba53f4457c7ccc894191c8998d6a, integrated with accepted mxopt-v12 59a0a0bbb14f0368988700040e7c64585794028b. No generated finished assembly was patched.

`prologue-trim`: The generated owner removes exact native tile-map division and split-index iteration. The hand row additionally inserts a 509-line closed FP setup at the common entry, bypasses native setup, issues addresses early, and translates its address ABI. The predecessor-map-split-index hand probe changes only the generated mechanisms in h4. Its matched four-peer-context pair also replaces the hand independent peer-count loop by four, because generated h4 already uses the fixed four-peer reducer; both ends retain the same peer-count context. The final late-reducer pair also bypasses the hand early-tail partial publication and uses its existing guarded late reducer after native post-loop setup, matching the generated predecessor publication position; apply the exact map/split-index change in that same position at both ends. This measures the interaction with native metadata/setup instead of assuming the early-tail and late-reducer costs are interchangeable. Original untouched-predecessor comparisons remain diagnostic; fast-native-setup and fast-late-maps separately retain native setup or delay the same address work.

M=1152: generated step -0.11491 µs, matched hand step -0.50329 µs; generated−hand gap +0.41633 µs, predecessor gap +0.02098 µs. Mechanism-normalized residual -0.01765 µs, per-order residuals -0.01765, -0.00976, -0.01851, residual spread 0.00874 µs; comparison noise 0.02266 µs; within measured noise. Exact predecessor→row diffs: [m1152-prologue-trim-generated.diff](m1152-prologue-trim-generated.diff.gz) and [m1152-prologue-trim-hand.diff](m1152-prologue-trim-hand.diff.gz).

M=1792: generated step -0.10896 µs, matched hand step -0.49360 µs; generated−hand gap +0.42802 µs, predecessor gap +0.04040 µs. Mechanism-normalized residual -0.01907 µs, per-order residuals -0.05000, -0.00871, -0.01907, residual spread 0.04128 µs; comparison noise 0.04128 µs; within measured noise. Exact predecessor→row diffs: [m1792-prologue-trim-generated.diff](m1792-prologue-trim-generated.diff.gz) and [m1792-prologue-trim-hand.diff](m1792-prologue-trim-hand.diff.gz).

`lds-ring`: Both owners retain three 18432-byte stages, native PLR and global-read spreading. The hand row additionally translates FP→native→FP address ABI, drains the initial younger copies, waits for LDS reads before mapped refill, pads drain-tile transitions with two s_nop7, and uses aligned eight-byte scale reads plus byte alignment. The generated owner uses the live native maps, initial vmcnt36, no separate pre-refill LDS drain, no intermediate two-s_nop7 padding, and native aligned four-byte scale reads. The generated owner also spreads the eighteen refill copies as 5/5/4/4 after the four low-half MFMAs, versus hand 0/6/6/6. It also computes only native scale LR coordinates after the three initial copies, whereas hand FP setup computes them before the copies; the final combined hand probe moves exactly that scale block and retains the early A/B LR coordinates. The broader all-coordinate move is a separate diagnostic and overstates the overlap. The combined hand probe applies precisely those differences to h6; each component and earlier incomplete combinations are also validated and timed. Steady next-half vmcnt0 drains remain in both. These are integration/scheduling differences inside the ring owner, rather than a later-row closure.

M=1152: generated step +0.19749 µs, matched hand step +1.00463 µs; generated−hand gap -0.38847 µs, predecessor gap +0.41633 µs. Mechanism-normalized residual -0.00868 µs, per-order residuals -0.01635, -0.00868, +0.02643, residual spread 0.04278 µs; comparison noise 0.05456 µs; within measured noise. Exact predecessor→row diffs: [m1152-lds-ring-generated.diff](m1152-lds-ring-generated.diff.gz) and [m1152-lds-ring-hand.diff](m1152-lds-ring-hand.diff.gz).

M=1792: generated step +0.17527 µs, matched hand step +0.97774 µs; generated−hand gap -0.38800 µs, predecessor gap +0.42802 µs. Mechanism-normalized residual -0.01020 µs, per-order residuals -0.03322, -0.00269, -0.01020, residual spread 0.03053 µs; comparison noise 0.03053 µs; within measured noise. Exact predecessor→row diffs: [m1792-lds-ring-generated.diff](m1792-lds-ring-generated.diff.gz) and [m1792-lds-ring-hand.diff](m1792-lds-ring-hand.diff.gz).

`k-loop-unroll`: The hand h10 appends a second closed setup and fixed five-tile loop at FP_Join, after executing the earlier FP/native setup, and bypasses native post-loop setup. The generated owner fixes the loop/frontiers while retaining the predecessor native setup and native post-loop work until direct entry. unroll-native-setup reuses predecessor SRDs/operand maps through an explicit adapter and runs the exact hand fixed compute/reducer. Its joint native-postloop probe reintroduces native metadata/SRD/coordinates, beta capture and store eligibility, omitting only the redundant hand epilogue argument reload. Subtract its matched snapshot control and add back the bare native-setup probe in each order, preserving the measured interaction. Normalize the hand predecessor with register-no-bridge-generated-vgpr-context, matching generated h9 allocation of240 vector+16accumulator registers (hand previously reserved256+16, although its exact ring uses at mostv239), and which removes nineteen redundant temporary saves while retaining the nineteen ordered address-shift moves; the fixed native-setup adapter already avoids those redundant saves. The first FP→native conversion remains common, and both owner paths retain the necessary shifted operand ABI. The full-drain fixed probe isolates wait-frontier changes; early-entry separately removes the bundled predecessor setup. The actual matched hand step is h10−h9; the review table’s −2.087 µs used a different predecessor and is not the h10−h9 step in this chain.

M=1152: generated step -1.01779 µs, matched hand step -1.34894 µs; generated−hand gap +0.32749 µs, predecessor gap +0.00036 µs. Mechanism-normalized residual +0.03961 µs, per-order residuals +0.07705, +0.02980, +0.03961, residual spread 0.04724 µs; comparison noise 0.06114 µs; within measured noise. Exact predecessor→row diffs: [m1152-k-loop-unroll-generated.diff](m1152-k-loop-unroll-generated.diff.gz) and [m1152-k-loop-unroll-hand.diff](m1152-k-loop-unroll-hand.diff.gz).

M=1792: generated step -1.03463 µs, matched hand step -1.31428 µs; generated−hand gap +0.36696 µs, predecessor gap +0.07968 µs. Mechanism-normalized residual -0.04467 µs, per-order residuals -0.04467, -0.05330, -0.03053, residual spread 0.02276 µs; comparison noise 0.06311 µs; within measured noise. Exact predecessor→row diffs: [m1792-k-loop-unroll-generated.diff](m1792-k-loop-unroll-generated.diff.gz) and [m1792-k-loop-unroll-hand.diff](m1792-k-loop-unroll-hand.diff.gz).

`specialized-prologue`: The hand h11 relocates its closed fixed body to preload, bypassing the prior FP/native prologue and wrapper. The generated h11 replaces general native setup; its h10 did not add the hand second closed setup. Compare h11 against the validated unroll-native-setup probe, which retains the predecessor native setup and identical fixed compute. unroll-early-entry independently moves the existing hand h10 body to preload with equivalent loads/XCD mapping. This distinguishes entry placement from removal of the hand redundant second setup. Both generated endpoints retain native post-loop/capture while both closed hand endpoints bypass it, so the complete comparison also adds the exact copied native post-loop/capture block at each hand endpoint and subtracts its matched preservation control before computing the row difference. hand_row_probes.py explicitly copies the same specialized injection into unroll-native-setup; review_extra_probes.py removes the same duplicated argument reload at both endpoints. Its execution cost interacts with entry setup and cannot be assumed equal. The earlier four-term setup-only comparison is retained, including its M1792 failure. The selected eight-term joint comparison uses all fully validated final8 probes in the same processes; its noise comes from its own three-process paired spread and the ordinary identical-kernel control, without substituting another row or the setup-only duplicate bound.

M=1152: generated step -0.71259 µs, matched hand step -0.82972 µs; generated−hand gap +0.45441 µs, predecessor gap +0.32749 µs. Mechanism-normalized residual -0.03474 µs, per-order residuals -0.04293, -0.03474, +0.00452, residual spread 0.04745 µs; comparison noise 0.04745 µs; within measured noise. Exact predecessor→row diffs: [m1152-specialized-prologue-generated.diff](m1152-specialized-prologue-generated.diff.gz) and [m1152-specialized-prologue-hand.diff](m1152-specialized-prologue-hand.diff.gz).

M=1792: generated step -0.72225 µs, matched hand step -0.83286 µs; generated−hand gap +0.46990 µs, predecessor gap +0.36696 µs. Mechanism-normalized residual -0.04460 µs, per-order residuals +0.00505, -0.04896, -0.04460, residual spread 0.05401 µs; comparison noise 0.05401 µs; within measured noise. Exact predecessor→row diffs: [m1792-specialized-prologue-generated.diff](m1792-specialized-prologue-generated.diff.gz) and [m1792-specialized-prologue-hand.diff](m1792-specialized-prologue-hand.diff.gz).

`direct-epilogue-entry`: The hand h12 hoists 28 resource/coordinate instructions and removes 43 late guard/setup instructions; its fixed path already bypassed native post-loop work at h10. The generated h12 additionally branches directly from the ring, bypassing the native metadata/SRD/coordinate/store-eligibility setup retained by generated h11. Reintroduce that work into hand h11 with native ABI adaptation and matched SGPR/v96 snapshot control, while removing the duplicated hand epilogue argument reload already satisfied by cached entry arguments and the native setup. Replace the eleven legacy hand beta/activation/bias/stride guards with the three-instruction captured eligibility guard used by the generated reducer; otherwise the injection double-counts legacy guards that the hand direct step already removed. A matched control retains the baseline guards and mirrors the extra v249 flag-preservation copy. The exact h12 joint resource/fold/output-ABI probe moves those28resources and scalar folding to ring exit on every workgroup and preserves D/strides in four VGPRs, matching generated direct entry. Use that joint probe in place of h12 in the normalized step; costs are measured together. Direct-late-resources and fold-only variants are separately retained. Earlier native-postloop-only and duplicated-reload variants remain separate controls, not additive cost claims.

M=1152: generated step -0.41744 µs, matched hand step -0.06217 µs; generated−hand gap +0.10182 µs, predecessor gap +0.45441 µs. Mechanism-normalized residual +0.00034 µs, per-order residuals +0.00034, +0.03137, -0.01844, residual spread 0.04981 µs; comparison noise 0.05702 µs; within measured noise. Exact predecessor→row diffs: [m1152-direct-epilogue-entry-generated.diff](m1152-direct-epilogue-entry-generated.diff.gz) and [m1152-direct-epilogue-entry-hand.diff](m1152-direct-epilogue-entry-hand.diff.gz).

M=1792: generated step -0.41622 µs, matched hand step -0.06126 µs; generated−hand gap +0.10713 µs, predecessor gap +0.46990 µs. Mechanism-normalized residual -0.01174 µs, per-order residuals -0.01174, -0.02109, -0.01105, residual spread 0.01004 µs; comparison noise 0.02259 µs; within measured noise. Exact predecessor→row diffs: [m1792-direct-epilogue-entry-generated.diff](m1792-direct-epilogue-entry-generated.diff.gz) and [m1792-direct-epilogue-entry-hand.diff](m1792-direct-epilogue-entry-hand.diff.gz).

M=1152, prologue-trim: exact-computation duplicate control has paired null -0.00351 µs, null spread 0.02266 µs, per-order nulls +0.00307, -0.00351, -0.01958. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1152, lds-ring: exact-computation duplicate control has paired null +0.00413 µs, null spread 0.05456 µs, per-order nulls +0.00413, -0.00344, +0.05112. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1152, k-loop-unroll: exact-computation duplicate control has paired null +0.01441 µs, null spread 0.06114 µs, per-order nulls +0.06785, +0.00671, +0.01441. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1152, direct-epilogue-entry: exact-computation duplicate control has paired null +0.00759 µs, null spread 0.05702 µs, per-order nulls +0.00759, +0.05436, -0.00267. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1792, prologue-trim: exact-computation duplicate control has paired null +0.01095 µs, null spread 0.03245 µs, per-order nulls -0.01376, +0.01868, +0.01095. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1792, lds-ring: exact-computation duplicate control has paired null +0.00479 µs, null spread 0.00943 µs, per-order nulls -0.00138, +0.00805, +0.00479. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1792, k-loop-unroll: exact-computation duplicate control has paired null -0.02205 µs, null spread 0.06311 µs, per-order nulls +0.00662, -0.05649, -0.02205. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1792, direct-epilogue-entry: exact-computation duplicate control has paired null +0.01075 µs, null spread 0.02259 µs, per-order nulls -0.00653, +0.01606, +0.01075. Each term uses byte-identical assembly and identical launch arguments under its duplicate label. Original normalization, copied normalization, coefficients and source/launch identity are retained in row-attribution.json; this is a paired zero-effect control for this complete calculation.

M=1152, prologue-trim: complete generated-versus-hand source diff at [the row](m1152-prologue-trim-generated-vs-hand-row.diff.gz) and [its predecessor](m1152-prologue-trim-generated-vs-hand-predecessor.diff.gz).

M=1152, lds-ring: complete generated-versus-hand source diff at [the row](m1152-lds-ring-generated-vs-hand-row.diff.gz) and [its predecessor](m1152-lds-ring-generated-vs-hand-predecessor.diff.gz).

M=1152, k-loop-unroll: complete generated-versus-hand source diff at [the row](m1152-k-loop-unroll-generated-vs-hand-row.diff.gz) and [its predecessor](m1152-k-loop-unroll-generated-vs-hand-predecessor.diff.gz).

M=1152, specialized-prologue: complete generated-versus-hand source diff at [the row](m1152-specialized-prologue-generated-vs-hand-row.diff.gz) and [its predecessor](m1152-specialized-prologue-generated-vs-hand-predecessor.diff.gz).

M=1152, direct-epilogue-entry: complete generated-versus-hand source diff at [the row](m1152-direct-epilogue-entry-generated-vs-hand-row.diff.gz) and [its predecessor](m1152-direct-epilogue-entry-generated-vs-hand-predecessor.diff.gz).

M=1792, prologue-trim: complete generated-versus-hand source diff at [the row](m1792-prologue-trim-generated-vs-hand-row.diff.gz) and [its predecessor](m1792-prologue-trim-generated-vs-hand-predecessor.diff.gz).

M=1792, lds-ring: complete generated-versus-hand source diff at [the row](m1792-lds-ring-generated-vs-hand-row.diff.gz) and [its predecessor](m1792-lds-ring-generated-vs-hand-predecessor.diff.gz).

M=1792, k-loop-unroll: complete generated-versus-hand source diff at [the row](m1792-k-loop-unroll-generated-vs-hand-row.diff.gz) and [its predecessor](m1792-k-loop-unroll-generated-vs-hand-predecessor.diff.gz).

M=1792, specialized-prologue: complete generated-versus-hand source diff at [the row](m1792-specialized-prologue-generated-vs-hand-row.diff.gz) and [its predecessor](m1792-specialized-prologue-generated-vs-hand-predecessor.diff.gz).

M=1792, direct-epilogue-entry: complete generated-versus-hand source diff at [the row](m1792-direct-epilogue-entry-generated-vs-hand-row.diff.gz) and [its predecessor](m1792-direct-epilogue-entry-generated-vs-hand-predecessor.diff.gz).

M=1152, GPU 6, complete set `convsk32-review1-final8-m1152`:

| Normalization / diagnostic | Residual µs | Per-order spread µs | Noise µs |
| --- | ---: | ---: | ---: |
| prologue_generated_mechanism | -0.02461 | 0.01688 | 0.02000 |
| prologue_generated_mechanism_four_peer_context | -0.04514 | 0.02888 | 0.02888 |
| prologue_generated_mechanism_late_reducer_context | -0.01765 | 0.00874 | 0.02266 |
| ring_entry_and_bridge_split_incomplete | -0.20560 | 0.03364 | 0.03364 |
| specialized_without_bundled_second_setup | -0.03546 | 0.03171 | 0.04213 |
| specialized_with_contextual_native_postloop | -0.03474 | 0.04745 | 0.04745 |
| direct_native_postloop_and_capture_with_duplicate_hand_loads | +0.06770 | 0.02410 | 0.02410 |
| direct_native_postloop_setup_only | -0.02311 | 0.02461 | 0.02461 |
| ring-entry-no-roundtrip-no-refill-wait | -0.18809 | 0.05025 | 0.05025 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops | -0.11732 | 0.03603 | 0.03603 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32 | -0.04298 | 0.03934 | 0.03934 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread | -0.03781 | 0.03358 | 0.03358 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-lr-maps | +0.06798 | 0.04302 | 0.04302 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps | -0.00868 | 0.04278 | 0.05456 |
| direct_native_postloop_capture_without_duplicate_hand_loads | +0.04834 | 0.02382 | 0.02382 |
| direct_native_postloop_exact_captured_guards | +0.03123 | 0.00959 | 0.02000 |
| direct_native_postloop_captured_guards_joint_placement | +0.00034 | 0.04981 | 0.05702 |
| unroll_native_setup_and_postloop_split | +0.04398 | 0.05164 | 0.05164 |
| unroll_native_setup_postloop_without_duplicate_hand_loads | +0.06208 | 0.05135 | 0.05135 |
| unroll_native_setup_postloop_matched_predecessor_bridge | +0.03006 | 0.04944 | 0.04944 |
| unroll_native_setup_postloop_matched_predecessor_vgpr_context | +0.03961 | 0.04724 | 0.06114 |

| Hand probe | Compared to hand row | Paired cost µs | Per-order costs µs |
| --- | ---: | ---: | --- |
| cost-row-predecessor-map | h4 | -0.03926 | -0.03740, -0.03926, -0.04202 |
| cost-row-predecessor-map-split-index | h4 | -0.08448 | -0.09029, -0.08448, -0.08016 |
| cost-row-fast-late-maps | h5 | +0.10744 | +0.12328, +0.10744, +0.09967 |
| cost-row-fast-native-setup | h5 | +0.58703 | +0.60238, +0.58703, +0.54085 |
| cost-row-ring-lookahead-frontiers | h6 | -1.29318 | -1.28987, -1.29318, -1.32369 |
| cost-row-register-lookahead-frontiers | h9 | -1.44993 | -1.45136, -1.44977, -1.44993 |
| cost-row-ring-entry-frontier | h6 | -0.46089 | -0.46089, -0.45598, -0.47272 |
| cost-row-register-entry-frontier | h9 | -0.48590 | -0.48590, -0.48606, -0.46375 |
| cost-row-ring-no-bridge | h6 | -0.08731 | -0.08731, -0.07883, -0.10147 |
| cost-row-register-no-bridge | h9 | -0.04050 | -0.04201, -0.04050, -0.03162 |
| cost-row-ring-no-compatibility-roundtrip | h6 | -0.14798 | -0.14621, -0.14798, -0.15260 |
| cost-row-register-no-compatibility-roundtrip | h9 | -0.15317 | -0.15830, -0.15317, -0.14631 |
| cost-row-ring-entry-frontier-no-roundtrip | h6 | -0.59920 | -0.59522, -0.59920, -0.61430 |
| cost-row-register-entry-frontier-no-roundtrip | h9 | -0.63534 | -0.64193, -0.63534, -0.62682 |
| cost-row-unroll-full-drain-frontiers | h10 | +1.28631 | +1.28750, +1.28631, +1.28156 |
| cost-row-unroll-native-setup | h10 | -0.14913 | -0.14990, -0.14913, -0.14454 |
| cost-row-unroll-native-setup-no-bridge | h10 | -0.20914 | -0.20877, -0.22579, -0.20914 |
| cost-row-unroll-early-entry | h10 | -0.83028 | -0.82723, -0.84284, -0.83028 |
| cost-row-specialized-postloop-copy-control | h11 | +0.35781 | +0.35781, +0.34520, +0.37813 |
| cost-row-specialized-native-postloop | h11 | +0.69342 | +0.69342, +0.67379, +0.69921 |
| cost-row-direct-postloop-copy-control | h12 | +0.35800 | +0.35800, +0.35780, +0.36760 |
| cost-row-direct-native-postloop | h12 | +0.67973 | +0.67486, +0.67973, +0.68942 |
| cost-row-specialized-postloop-eligibility-copy-control | h11 | +0.36293 | +0.36293, +0.34728, +0.38966 |
| cost-row-specialized-native-postloop-eligibility | h11 | +0.79399 | +0.79399, +0.76668, +0.80669 |
| cost-row-direct-postloop-eligibility-copy-control | h12 | +0.37296 | +0.37296, +0.35292, +0.37822 |
| cost-row-direct-native-postloop-eligibility | h12 | +0.78369 | +0.78369, +0.76538, +0.80192 |
| cost-row-unroll-native-setup-postloop-eligibility-copy-control | h10 | +0.23240 | +0.23925, +0.22306, +0.23240 |
| cost-row-unroll-native-setup-native-postloop-eligibility | h10 | +0.65275 | +0.65169, +0.65275, +0.65777 |
| cost-row-direct-late-resources | h12 | -0.00723 | -0.00723, -0.01441, +0.00272 |
| cost-row-ring-entry-no-refill-wait | h6 | -0.53430 | -0.52670, -0.53430, -0.55508 |
| cost-row-ring-entry-no-refill-wait-no-intertile-nops | h6 | -0.50775 | -0.50775, -0.49495, -0.52190 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait | h6 | -0.61969 | -0.61969, -0.60586, -0.64454 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops | h6 | -0.69046 | -0.69046, -0.68102, -0.70548 |
| cost-row-specialized-native-postloop-eligibility-no-duplicate-loads | h11 | +0.75969 | +0.75969, +0.75806, +0.78341 |
| cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads | h10 | +0.63456 | +0.63419, +0.63456, +0.64008 |
| cost-row-ring-entry-frontier-no-roundtrip-native-scale-b32 | h6 | -0.64079 | -0.64079, -0.63806, -0.65713 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32 | h6 | -0.76480 | -0.76480, -0.75477, -0.78253 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread | h6 | -0.76950 | -0.76950, -0.76699, -0.78852 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-lr-maps | h6 | -0.87576 | -0.87576, -0.86692, -0.89836 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps | h6 | -0.79612 | -0.79144, -0.79612, -0.81967 |
| cost-row-specialized-native-postloop-captured-guards | h11 | +0.75088 | +0.75088, +0.75066, +0.75999 |
| cost-row-specialized-captured-guard-copy-control | h11 | +0.37123 | +0.37123, +0.36240, +0.37453 |
| cost-row-predecessor-four-peer-context | h4 | -0.11660 | -0.12192, -0.10863, -0.11660 |
| cost-row-predecessor-map-split-index-four-peer-context | h4 | -0.18750 | -0.19169, -0.18750, -0.17915 |
| cost-row-register-no-bridge-generated-vgpr-context | h9 | -0.03227 | -0.03599, -0.03227, -0.02207 |
| cost-row-direct-generated-resource-fold-placement | h12 | +0.00481 | +0.00481, -0.00619, +0.01344 |
| cost-row-direct-generated-resource-fold-output-abi | h12 | +0.03089 | +0.03089, +0.00519, +0.04541 |
| cost-row-predecessor-four-peer-context-late-reducer | h4 | +0.20686 | +0.20937, +0.19283, +0.20686 |
| cost-row-predecessor-map-split-index-four-peer-context-late-reducer | h4 | +0.10489 | +0.11211, +0.09467, +0.10489 |

For specialized-prologue, the complete comparison is (g11−g10)−(h11−bare)−(specialized-full−specialized-control)+(unroll-full−unroll-control). Exact injected-block identity at both endpoints is recorded in specialized-context-identity.json; literal full/control endpoint context diffs are retained beside the row diffs. This joint comparison measures the generated owner with its retained native post-loop/capture, instead of assuming that context-dependent costs cancel.

All costs and residuals are medians of within-process differences. A normalized residual is computed per process before taking its median; separate medians are not summed. Noise is reported as the maximum of0.02µs, identical-copy paired noise, the spread of the normalized paired difference, and the paired median/spread of the exact-computation duplicate null for that particular normalization. The latter measures the complete multi-term calculation rather than propagating an assumed independent error for each label. The noise bound before this matched null and its pass/fail result are preserved; no noise from other rows or a global maximum is substituted. All individual per-order values are retained so a large residual cannot be hidden by a final-row closure. Incomplete normalizations above are diagnostics of missing mechanisms, and are not claimed as successful closures.

M=1792, GPU 7, complete set `convsk32-review1-final8-m1792`:

| Normalization / diagnostic | Residual µs | Per-order spread µs | Noise µs |
| --- | ---: | ---: | ---: |
| prologue_generated_mechanism | -0.00731 | 0.03773 | 0.03773 |
| prologue_generated_mechanism_four_peer_context | -0.05406 | 0.02807 | 0.02807 |
| prologue_generated_mechanism_late_reducer_context | -0.01907 | 0.04128 | 0.04128 |
| ring_entry_and_bridge_split_incomplete | -0.20022 | 0.02455 | 0.02455 |
| specialized_without_bundled_second_setup | -0.03386 | 0.02201 | 0.02227 |
| specialized_with_contextual_native_postloop | -0.04460 | 0.05401 | 0.05401 |
| direct_native_postloop_and_capture_with_duplicate_hand_loads | +0.05885 | 0.03849 | 0.03849 |
| direct_native_postloop_setup_only | -0.05663 | 0.03905 | 0.03905 |
| ring-entry-no-roundtrip-no-refill-wait | -0.19033 | 0.03602 | 0.03602 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops | -0.12656 | 0.03933 | 0.03933 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32 | -0.04680 | 0.01802 | 0.02000 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread | -0.04562 | 0.03183 | 0.03183 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-lr-maps | +0.07478 | 0.01351 | 0.02000 |
| ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps | -0.01020 | 0.03053 | 0.03053 |
| direct_native_postloop_capture_without_duplicate_hand_loads | +0.05070 | 0.03267 | 0.03267 |
| direct_native_postloop_exact_captured_guards | +0.02368 | 0.02207 | 0.02207 |
| direct_native_postloop_captured_guards_joint_placement | -0.01174 | 0.01004 | 0.02259 |
| unroll_native_setup_and_postloop_split | +0.00955 | 0.02853 | 0.02853 |
| unroll_native_setup_postloop_without_duplicate_hand_loads | +0.01018 | 0.03700 | 0.03700 |
| unroll_native_setup_postloop_matched_predecessor_bridge | -0.03617 | 0.05120 | 0.05120 |
| unroll_native_setup_postloop_matched_predecessor_vgpr_context | -0.04467 | 0.02276 | 0.06311 |

| Hand probe | Compared to hand row | Paired cost µs | Per-order costs µs |
| --- | ---: | ---: | --- |
| cost-row-predecessor-map | h4 | -0.05162 | -0.03321, -0.05344, -0.05162 |
| cost-row-predecessor-map-split-index | h4 | -0.09462 | -0.07321, -0.10164, -0.09462 |
| cost-row-fast-late-maps | h5 | +0.09820 | +0.11682, +0.09445, +0.09820 |
| cost-row-fast-native-setup | h5 | +0.59385 | +0.61320, +0.59385, +0.58693 |
| cost-row-ring-lookahead-frontiers | h6 | -1.28470 | -1.28797, -1.28470, -1.28445 |
| cost-row-register-lookahead-frontiers | h9 | -1.39694 | -1.39367, -1.44519, -1.39694 |
| cost-row-ring-entry-frontier | h6 | -0.44094 | -0.44094, -0.46043, -0.43962 |
| cost-row-register-entry-frontier | h9 | -0.45935 | -0.45935, -0.48429, -0.43407 |
| cost-row-ring-no-bridge | h6 | -0.08478 | -0.08478, -0.08951, -0.07469 |
| cost-row-register-no-bridge | h9 | -0.05118 | -0.05118, -0.06423, -0.01909 |
| cost-row-ring-no-compatibility-roundtrip | h6 | -0.14711 | -0.12816, -0.14927, -0.14711 |
| cost-row-register-no-compatibility-roundtrip | h9 | -0.15318 | -0.14435, -0.19416, -0.15318 |
| cost-row-ring-entry-frontier-no-roundtrip | h6 | -0.60023 | -0.59238, -0.60174, -0.60023 |
| cost-row-register-entry-frontier-no-roundtrip | h9 | -0.60349 | -0.58667, -0.63663, -0.60349 |
| cost-row-unroll-full-drain-frontiers | h10 | +1.25654 | +1.24214, +1.26903, +1.25654 |
| cost-row-unroll-native-setup | h10 | -0.13680 | -0.12830, -0.14280, -0.13680 |
| cost-row-unroll-native-setup-no-bridge | h10 | -0.20416 | -0.21371, -0.20333, -0.20416 |
| cost-row-unroll-early-entry | h10 | -0.81465 | -0.82201, -0.81465, -0.80290 |
| cost-row-specialized-postloop-copy-control | h11 | +0.37807 | +0.37807, +0.35529, +0.39543 |
| cost-row-specialized-native-postloop | h11 | +0.69275 | +0.70030, +0.69116, +0.69275 |
| cost-row-direct-postloop-copy-control | h12 | +0.35523 | +0.34071, +0.35523, +0.36391 |
| cost-row-direct-native-postloop | h12 | +0.67558 | +0.65655, +0.67558, +0.68267 |
| cost-row-specialized-postloop-eligibility-copy-control | h11 | +0.37048 | +0.39367, +0.36817, +0.37048 |
| cost-row-specialized-native-postloop-eligibility | h11 | +0.81157 | +0.82001, +0.78165, +0.81157 |
| cost-row-direct-postloop-eligibility-copy-control | h12 | +0.36836 | +0.36836, +0.35796, +0.37411 |
| cost-row-direct-native-postloop-eligibility | h12 | +0.77301 | +0.76470, +0.77301, +0.78901 |
| cost-row-unroll-native-setup-postloop-eligibility-copy-control | h10 | +0.23847 | +0.23423, +0.26342, +0.23847 |
| cost-row-unroll-native-setup-native-postloop-eligibility | h10 | +0.66641 | +0.66641, +0.67485, +0.63983 |
| cost-row-direct-late-resources | h12 | -0.00258 | -0.03097, -0.00258, +0.02933 |
| cost-row-ring-entry-no-refill-wait | h6 | -0.52822 | -0.52822, -0.52341, -0.54631 |
| cost-row-ring-entry-no-refill-wait-no-intertile-nops | h6 | -0.50627 | -0.47672, -0.50771, -0.50627 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait | h6 | -0.61061 | -0.60401, -0.61061, -0.62434 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops | h6 | -0.67389 | -0.65356, -0.67770, -0.67389 |
| cost-row-specialized-native-postloop-eligibility-no-duplicate-loads | h11 | +0.78195 | +0.79621, +0.77350, +0.78195 |
| cost-row-unroll-native-setup-native-postloop-eligibility-no-duplicate-loads | h10 | +0.65925 | +0.65927, +0.65925, +0.63920 |
| cost-row-ring-entry-frontier-no-roundtrip-native-scale-b32 | h6 | -0.63454 | -0.60572, -0.63652, -0.63454 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32 | h6 | -0.75785 | -0.75785, -0.76067, -0.75365 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread | h6 | -0.75483 | -0.74543, -0.76206, -0.75483 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-lr-maps | h6 | -0.88003 | -0.88172, -0.88003, -0.87523 |
| cost-row-ring-entry-no-roundtrip-no-refill-wait-no-intertile-nops-native-scale-b32-generated-refill-spread-late-native-scale-lr-maps | h6 | -0.79025 | -0.78292, -0.79825, -0.79025 |
| cost-row-specialized-native-postloop-captured-guards | h11 | +0.76212 | +0.77392, +0.75672, +0.76212 |
| cost-row-specialized-captured-guard-copy-control | h11 | +0.38332 | +0.39331, +0.37827, +0.38332 |
| cost-row-predecessor-four-peer-context | h4 | -0.11720 | -0.10587, -0.12707, -0.11720 |
| cost-row-predecessor-map-split-index-four-peer-context | h4 | -0.17635 | -0.17005, -0.17635, -0.18754 |
| cost-row-register-no-bridge-generated-vgpr-context | h9 | -0.04071 | -0.03573, -0.08136, -0.04071 |
| cost-row-direct-generated-resource-fold-placement | h12 | +0.00375 | -0.02082, +0.01118, +0.00375 |
| cost-row-direct-generated-resource-fold-output-abi | h12 | +0.03473 | +0.01349, +0.04491, +0.03473 |
| cost-row-predecessor-four-peer-context-late-reducer | h4 | +0.21022 | +0.21022, +0.21363, +0.20089 |
| cost-row-predecessor-map-split-index-four-peer-context-late-reducer | h4 | +0.11802 | +0.14197, +0.11338, +0.11802 |

For specialized-prologue, the complete comparison is (g11−g10)−(h11−bare)−(specialized-full−specialized-control)+(unroll-full−unroll-control). Exact injected-block identity at both endpoints is recorded in specialized-context-identity.json; literal full/control endpoint context diffs are retained beside the row diffs. This joint comparison measures the generated owner with its retained native post-loop/capture, instead of assuming that context-dependent costs cancel.

All costs and residuals are medians of within-process differences. A normalized residual is computed per process before taking its median; separate medians are not summed. Noise is reported as the maximum of0.02µs, identical-copy paired noise, the spread of the normalized paired difference, and the paired median/spread of the exact-computation duplicate null for that particular normalization. The latter measures the complete multi-term calculation rather than propagating an assumed independent error for each label. The noise bound before this matched null and its pass/fail result are preserved; no noise from other rows or a global maximum is substituted. All individual per-order values are retained so a large residual cannot be hidden by a final-row closure. Incomplete normalizations above are diagnostics of missing mechanisms, and are not claimed as successful closures.

