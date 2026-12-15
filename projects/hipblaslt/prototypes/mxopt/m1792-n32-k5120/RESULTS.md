hipBLASLt descriptor M=1792, N=32, K=5120; PyTorch X=[32,5120], W=[1792,5120], Y=[32,1792]. One `splitk-xcd-colocation` row combines native XCC8 with the explicit tile-owner map immediately before `partial-store-scope` (required by partial-store-scope). The previous early parameter-only XCC8 row is removed. Prologue-trim through kernarg-preload-loads use XCC1. Other optimizations keep their order.

All chain rows, both PLSIN modes, FlyDSL, exact tuned controls and the previous XCC8 intermediate kernels were timed in the same three rotated process orders on smci355-ccs-aus-m13-29 physical GPU5. 45 slots rotate 414.84 MiB. Maximum power 675.0 W. Default/tuned values remain exactly mxopt-v18. Each callable launches one GPU kernel and no explicit memset.

Chain noise is 0.237119 us: the maximum of the duplicate-kernel gap, adjacent-row paired-delta spreads, and all variant-versus-base paired-delta spreads. The table noise is the adjacent pair spread (max minus min across the three orders). Every base-and-later row passed full strict FP32 every slot, 20-repeat determinism, 300 stress, wrong-scale negative and head/tail guards in both modes. Static hazard scans cover all row kernels; the colocation and scope kernels have zero sites.

Rejected paired attempts are excluded from every table and noise calculation: order 2 attempt 1, maximum drift 2.7103%, foreign VRAM 0 B / activity growth 0; order 2 attempt 2, maximum drift 3.1078%, foreign VRAM 0 B / activity growth 0; order 3 attempt 1, maximum drift 2.1452%, foreign VRAM 0 B / activity growth 0; order 3 attempt 2, maximum drift 2.4006%, foreign VRAM 0 B / activity growth 0. The accepted set still contains three complete rotated orders.

For M=1792, 56 output tiles already divide across eight XCDs: the grid remains 224 workgroups, with no physical padding. The explicit map interleaves whole-tile owners and keeps the four peers of each tile together; the scope hook requires this explicit proof for both shapes.

The partial-store-scope row changes exactly six instruction modifiers: four partial stores lose sc0/sc1, the arrival atomic keeps device scope sc0, and the flag reset becomes temporal. It changes no arithmetic, waits, instruction order or launch geometry. The map-only and scope kernels differ only in these six modifiers in both modes; see the scope-only diffs in drivers/pssplit/. Existing specialized-prologue and kernarg-preload-loads maps now respect the row-configured XCC1 before colocation; their accepted XCC8 behavior and every other case kernel remain byte-identical. All 480 generated row/mode records assembled, 76 distinct all-off configs match mxopt-v18, and four modified hack prefixes reproduce 1010 selected records exactly. Source revisions, the clean source diff and hashes are recorded in drivers/pssplit/source-identity.json.gz.

Fresh GPU5 noise is driven by variant-versus-base-spread for prod minus base_p1, 0.237119 us; the three values are +4.895657, +4.890117, +4.658538 us. The duplicate gaps are 0.109869, 0.112089, 0.121378 us.

PLSIN 1

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| default (historical) | 15.609392 | — | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/default/default.disasm) |
| tuned (historical) | 7.565653 | historical | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/tuned-plsin1.s) |
| base | 10.839848 | 3.277466 | 0.184600 | k-loop-unroll | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/base-plsin1.s) |
| last-arrival-splitk | 8.833788 | -2.006059 | 0.226128 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/last-arrival-splitk-plsin1.s) |
| parallel-reload | 8.087931 | -0.754092 | 0.037306 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/parallel-reload-plsin1.s) |
| prologue-trim | 7.990559 | -0.090934 | 0.014290 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/prologue-trim-plsin1.s) |
| lds-ring | 8.182362 | 0.183511 | 0.019244 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/lds-ring-plsin1.s) |
| splitk-reducer-store | 8.040077 | -0.136245 | 0.039932 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-reducer-store-plsin1.s) |
| AIHPBLAS-5998-preshuffle | 7.927865 | -0.106713 | 0.031534 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin1.s) |
| preshuffle-to-registers | 7.847586 | -0.086066 | 0.027438 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/preshuffle-to-registers-plsin1.s) |
| k-loop-unroll | 6.851217 | -1.000270 | 0.040769 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/k-loop-unroll-plsin1.s) |
| specialized-prologue | 6.134444 | -0.718623 | 0.061512 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/specialized-prologue-plsin1.s) |
| direct-epilogue-entry | 5.738703 | -0.394335 | 0.061782 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/direct-epilogue-entry-plsin1.s) |
| kernarg-preload-loads | 5.356257 | -0.382446 | 0.046941 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/kernarg-preload-loads-plsin1.s) |
| splitk-xcd-colocation | 5.288635 | -0.072333 | 0.010734 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin1.s) |
| partial-store-scope | 5.008746 | -0.274047 | 0.011090 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/partial-store-scope-plsin1.s) |
| staged-packed-sum | 4.940306 | -0.072622 | 0.004335 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/staged-packed-sum-plsin1.s) |
| scale-preload | 4.936413 | 0.000290 | 0.011289 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/scale-preload-plsin1.s) |
| final-store-hint | 4.963395 | 0.023088 | 0.013866 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/final-store-hint-plsin1.s) |
| wide-output-store | 4.891682 | -0.071713 | 0.003734 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/wide-output-store-plsin1.s) |

PLSIN 0

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| default (historical) | 15.609392 | — | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/default/default.disasm) |
| tuned (historical) | not timed historically | historical | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/tuned-plsin0.s) |
| base | 10.642583 | 2.803852 | 0.155632 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/base-plsin0.s) |
| last-arrival-splitk | 8.631477 | -2.001336 | 0.176073 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/last-arrival-splitk-plsin0.s) |
| parallel-reload | 7.909757 | -0.737597 | 0.052692 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/parallel-reload-plsin0.s) |
| prologue-trim | 7.845016 | -0.049159 | 0.054941 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/prologue-trim-plsin0.s) |
| lds-ring | 8.053027 | 0.203867 | 0.055991 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/lds-ring-plsin0.s) |
| splitk-reducer-store | 7.835087 | -0.229378 | 0.065256 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-reducer-store-plsin0.s) |
| AIHPBLAS-5998-preshuffle | 7.721795 | -0.113292 | 0.070216 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin0.s) |
| preshuffle-to-registers | 7.637248 | -0.066999 | 0.034235 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/preshuffle-to-registers-plsin0.s) |
| k-loop-unroll | 6.639928 | -1.014868 | 0.027210 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/k-loop-unroll-plsin0.s) |
| specialized-prologue | 6.076838 | -0.563090 | 0.017523 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/specialized-prologue-plsin0.s) |
| direct-epilogue-entry | 5.712376 | -0.364601 | 0.015665 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/direct-epilogue-entry-plsin0.s) |
| kernarg-preload-loads | 5.357036 | -0.352557 | 0.011243 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/kernarg-preload-loads-plsin0.s) |
| splitk-xcd-colocation | 5.276924 | -0.073244 | 0.008957 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin0.s) |
| partial-store-scope | 5.002917 | -0.280601 | 0.024711 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/partial-store-scope-plsin0.s) |
| staged-packed-sum | 4.933306 | -0.067622 | 0.011557 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/staged-packed-sum-plsin0.s) |
| scale-preload | 4.937361 | 0.005400 | 0.004867 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/scale-preload-plsin0.s) |
| final-store-hint | 4.954540 | 0.019045 | 0.004634 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/final-store-hint-plsin0.s) |
| wide-output-store | 4.877805 | -0.075636 | 0.012905 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/wide-output-store-plsin0.s) |

The XCC1 versus XCC8 step comparisons below use old XCC8 control kernels measured on GPU5 inside these same paired orders. Each step change is the median of (new-row minus its new predecessor) minus (old-row minus its old predecessor) within each order; this includes removing the preceding native-XCC8 row for prologue-trim. Differences above chain noise are marked; their mechanism order is retained.

| Row | PLSIN | XCC1 step us | XCC8 step us | Step change us | Above chain noise |
| --- | ---: | ---: | ---: | ---: | --- |
| prologue-trim | 1 | -0.090934 | -0.214173 | +0.121464 | no |
| lds-ring | 1 | +0.183511 | +0.195680 | -0.012170 | no |
| splitk-reducer-store | 1 | -0.136245 | -0.162430 | +0.016911 | no |
| AIHPBLAS-5998-preshuffle | 1 | -0.106713 | -0.071623 | -0.037812 | no |
| preshuffle-to-registers | 1 | -0.086066 | -0.027489 | -0.053466 | no |
| k-loop-unroll | 1 | -1.000270 | -1.044802 | +0.043134 | no |
| specialized-prologue | 1 | -0.718623 | -0.712781 | -0.005843 | no |
| direct-epilogue-entry | 1 | -0.394335 | -0.418223 | +0.023888 | no |
| kernarg-preload-loads | 1 | -0.382446 | -0.373957 | +0.003555 | no |
| prologue-trim | 0 | -0.049159 | -0.154641 | +0.105481 | no |
| lds-ring | 0 | +0.203867 | +0.192779 | -0.005756 | no |
| splitk-reducer-store | 0 | -0.229378 | -0.212000 | -0.008289 | no |
| AIHPBLAS-5998-preshuffle | 0 | -0.113292 | -0.086823 | -0.026469 | no |
| preshuffle-to-registers | 0 | -0.066999 | -0.022512 | -0.044865 | no |
| k-loop-unroll | 0 | -1.014868 | -1.046179 | +0.033779 | no |
| specialized-prologue | 0 | -0.563090 | -0.602623 | +0.039533 | no |
| direct-epilogue-entry | 0 | -0.364601 | -0.349444 | -0.014602 | no |
| kernarg-preload-loads | 0 | -0.352557 | -0.370113 | +0.017556 | no |

Previous GPU3 chain noise 0.135022 us was driven by PLSIN0 base versus tuned: order-1/2/3 deltas 2.850831, 2.715809 and 2.747697 us. Duplicate base-kernel gaps were 0.081731, 0.091293 and 0.091432 us, below that spread. This contrasts with M1152, whose larger 0.311782 us came from the duplicate gap in order 1. The retained telemetry does not isolate a physical cause for the control variability.

Final PLSIN1 4.891682 us; FlyDSL 5.835153 us; paired final-minus-FlyDSL -0.947069 us. Source and launch configs, raw paired orders, guards, hazard scans, exact CPU identity checks, XCC8 controls and previous noise records are in `drivers/pssplit/`. To regenerate the controls with the same source hooks, use `specs/old-xcc8-controls.json` as `DEVPORT_SPEC_FILE`; their XCC8 paths are byte-identical to mxopt-v18 and their SHA256s are pinned.

The existing legacy case consumers reproduce all 78 row/mode kernels, and the old-XCC8 control specs reproduce all 40 control kernels, with exact hashes after assembly. See `drivers/pssplit/followup-reproduction.json` and compressed per-case identity records. GPU5 container stopped at 21:06Z, no workload processes, VRAM returned to 297754624 B and the own watchdog was cancelled; cleanup evidence is in `drivers/pssplit/runtime/cleanup.json.gz`. Nothing pushed.
