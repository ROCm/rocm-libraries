hipBLASLt descriptor M=1152, N=32, K=5120; PyTorch X=[32,5120], W=[1152,5120], Y=[32,1152]. One `splitk-xcd-colocation` row combines native XCC8 with the explicit tile-owner map immediately before `partial-store-scope` (required by partial-store-scope). The previous early parameter-only XCC8 row is removed. Prologue-trim through kernarg-preload-loads use XCC1. Other optimizations keep their order.

All chain rows, both PLSIN modes, FlyDSL, exact tuned controls and the previous XCC8 intermediate kernels were timed in the same three rotated process orders on smci355-ccs-aus-m13-29 physical GPU5. 70 slots rotate 421.09 MiB. Maximum power 590.0 W. Default/tuned values remain exactly mxopt-v18. Each callable launches one GPU kernel and no explicit memset.

Chain noise is 0.323176 us: the maximum of the duplicate-kernel gap, adjacent-row paired-delta spreads, and all variant-versus-base paired-delta spreads. The table noise is the adjacent pair spread (max minus min across the three orders). Every base-and-later row passed full strict FP32 every slot, 20-repeat determinism, 300 stress, wrong-scale negative and head/tail guards in both modes. Static hazard scans cover all row kernels; the colocation and scope kernels have zero sites.

Rejected paired attempts are excluded from every table and noise calculation: order 2 attempt 1, maximum drift 2.1109%, foreign VRAM 0 B / activity growth 0. The accepted set still contains three complete rotated orders.

For M=1152, 36 output tiles are padded to 40 whole-tile owners / 160 workgroups; 16 idle workgroups exit before weight reads. For raw workgroup r, the map computes tile=8*(r>>5)+(r&7) and split=(r>>3)&3, so all four peers of a tile have the same XCD owner tile&7.

The partial-store-scope row changes exactly six instruction modifiers: four partial stores lose sc0/sc1, the arrival atomic keeps device scope sc0, and the flag reset becomes temporal. It changes no arithmetic, waits, instruction order or launch geometry. The map-only and scope kernels differ only in these six modifiers in both modes; see the scope-only diffs in drivers/pssplit/. Existing specialized-prologue and kernarg-preload-loads maps now respect the row-configured XCC1 before colocation; their accepted XCC8 behavior and every other case kernel remain byte-identical. All 480 generated row/mode records assembled, 76 distinct all-off configs match mxopt-v18, and four modified hack prefixes reproduce 1010 selected records exactly. Source revisions, the clean source diff and hashes are recorded in drivers/pssplit/source-identity.json.gz.

Fresh GPU5 noise is driven by variant-versus-base-spread for base_p0 minus base_p1, 0.323176 us; the three values are -0.119143, -0.442319, -0.347324 us. The duplicate gaps are 0.111144, 0.083315, 0.102841 us.

PLSIN 1

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| default (historical) | 15.576394 | — | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/default/default.disasm) |
| tuned (historical) | 7.416939 | historical | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/tuned-plsin1.s) |
| base | 10.511765 | 3.100193 | 0.167210 | k-loop-unroll | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/base-plsin1.s) |
| last-arrival-splitk | 8.626306 | -1.891483 | 0.153200 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/last-arrival-splitk-plsin1.s) |
| parallel-reload | 7.886627 | -0.737922 | 0.011728 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/parallel-reload-plsin1.s) |
| prologue-trim | 7.770997 | -0.109873 | 0.024293 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/prologue-trim-plsin1.s) |
| lds-ring | 7.972936 | 0.193274 | 0.010994 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/lds-ring-plsin1.s) |
| splitk-reducer-store | 7.812052 | -0.159531 | 0.017671 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-reducer-store-plsin1.s) |
| AIHPBLAS-5998-preshuffle | 7.748326 | -0.063072 | 0.021405 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin1.s) |
| preshuffle-to-registers | 7.632845 | -0.116753 | 0.032564 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/preshuffle-to-registers-plsin1.s) |
| k-loop-unroll | 6.615376 | -1.017469 | 0.023023 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/k-loop-unroll-plsin1.s) |
| specialized-prologue | 5.889382 | -0.725994 | 0.026572 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/specialized-prologue-plsin1.s) |
| direct-epilogue-entry | 5.498543 | -0.389918 | 0.014115 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/direct-epilogue-entry-plsin1.s) |
| kernarg-preload-loads | 5.092181 | -0.406361 | 0.012214 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/kernarg-preload-loads-plsin1.s) |
| splitk-xcd-colocation | 4.991180 | -0.098101 | 0.010385 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin1.s) |
| partial-store-scope | 4.694883 | -0.292674 | 0.032371 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/partial-store-scope-plsin1.s) |
| staged-packed-sum | 4.624324 | -0.068672 | 0.003858 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/staged-packed-sum-plsin1.s) |
| scale-preload | 4.602546 | -0.026643 | 0.007194 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/scale-preload-plsin1.s) |
| five-way-split-k | 4.470893 | -0.138509 | 0.013531 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/five-way-split-k-plsin1.s) |
| final-store-hint | 4.428459 | -0.042434 | 0.003814 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/final-store-hint-plsin1.s) |
| wide-output-store | 4.428747 | 0.007285 | 0.008840 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/wide-output-store-plsin1.s) |

PLSIN 0

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| default (historical) | 15.576394 | — | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/default/default.disasm) |
| tuned (historical) | not timed historically | historical | historical | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/tuned-plsin0.s) |
| base | 10.221951 | 2.533260 | 0.248936 | prologue-trim | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/base-plsin0.s) |
| last-arrival-splitk | 8.432104 | -1.789847 | 0.263811 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/last-arrival-splitk-plsin0.s) |
| parallel-reload | 7.706746 | -0.726606 | 0.041033 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/parallel-reload-plsin0.s) |
| prologue-trim | 7.632636 | -0.074172 | 0.023106 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/prologue-trim-plsin0.s) |
| lds-ring | 7.839505 | 0.210351 | 0.010428 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/lds-ring-plsin0.s) |
| splitk-reducer-store | 7.599380 | -0.240288 | 0.001513 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-reducer-store-plsin0.s) |
| AIHPBLAS-5998-preshuffle | 7.530744 | -0.068473 | 0.015415 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin0.s) |
| preshuffle-to-registers | 7.428819 | -0.110202 | 0.023944 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/preshuffle-to-registers-plsin0.s) |
| k-loop-unroll | 6.413016 | -1.012367 | 0.015600 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/k-loop-unroll-plsin0.s) |
| specialized-prologue | 5.825845 | -0.590607 | 0.018072 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/specialized-prologue-plsin0.s) |
| direct-epilogue-entry | 5.483827 | -0.341247 | 0.008043 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/direct-epilogue-entry-plsin0.s) |
| kernarg-preload-loads | 5.057754 | -0.423348 | 0.010172 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/kernarg-preload-loads-plsin0.s) |
| splitk-xcd-colocation | 4.986301 | -0.072386 | 0.008458 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin0.s) |
| partial-store-scope | 4.678948 | -0.309976 | 0.012115 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/partial-store-scope-plsin0.s) |
| staged-packed-sum | 4.609945 | -0.072060 | 0.014990 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/staged-packed-sum-plsin0.s) |
| scale-preload | 4.588961 | -0.022515 | 0.005284 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/scale-preload-plsin0.s) |
| five-way-split-k | 4.480148 | -0.110315 | 0.010472 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/five-way-split-k-plsin0.s) |
| final-store-hint | 4.423560 | -0.048343 | 0.018371 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/final-store-hint-plsin0.s) |
| wide-output-store | 4.437147 | 0.018686 | 0.011785 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/wide-output-store-plsin0.s) |

The XCC1 versus XCC8 step comparisons below use old XCC8 control kernels measured on GPU5 inside these same paired orders. Each step change is the median of (new-row minus its new predecessor) minus (old-row minus its old predecessor) within each order; this includes removing the preceding native-XCC8 row for prologue-trim. Differences above chain noise are marked; their mechanism order is retained.

| Row | PLSIN | XCC1 step us | XCC8 step us | Step change us | Above chain noise |
| --- | ---: | ---: | ---: | ---: | --- |
| prologue-trim | 1 | -0.109873 | -0.183926 | +0.074053 | no |
| lds-ring | 1 | +0.193274 | +0.196708 | -0.003434 | no |
| splitk-reducer-store | 1 | -0.159531 | -0.160393 | +0.004061 | no |
| AIHPBLAS-5998-preshuffle | 1 | -0.063072 | -0.096769 | +0.032568 | no |
| preshuffle-to-registers | 1 | -0.116753 | -0.088873 | -0.025785 | no |
| k-loop-unroll | 1 | -1.017469 | -1.008025 | -0.006961 | no |
| specialized-prologue | 1 | -0.725994 | -0.725093 | -0.009522 | no |
| direct-epilogue-entry | 1 | -0.389918 | -0.417962 | +0.025629 | no |
| kernarg-preload-loads | 1 | -0.406361 | -0.416201 | +0.009839 | no |
| prologue-trim | 0 | -0.074172 | -0.133173 | +0.078686 | no |
| lds-ring | 0 | +0.210351 | +0.212548 | -0.000547 | no |
| splitk-reducer-store | 0 | -0.240288 | -0.235882 | -0.002893 | no |
| AIHPBLAS-5998-preshuffle | 0 | -0.068473 | -0.097738 | +0.029613 | no |
| preshuffle-to-registers | 0 | -0.110202 | -0.088480 | -0.021722 | no |
| k-loop-unroll | 0 | -1.012367 | -1.010653 | -0.004071 | no |
| specialized-prologue | 0 | -0.590607 | -0.597863 | +0.011428 | no |
| direct-epilogue-entry | 0 | -0.341247 | -0.337747 | +0.001615 | no |
| kernarg-preload-loads | 0 | -0.423348 | -0.424519 | +0.005215 | no |

Previous GPU3 chain noise 0.311782 us was driven by the identical base-kernel copies in order 1: sacL=10.392639 us, sacR=10.704421 us, gap 0.311782 us. Orders 2/3 had gaps 0.115729/0.147567 us. The next largest adjacent spread was PLSIN0 base versus tuned, 0.228889 us; its three deltas were 2.561842, 2.507876 and 2.736765 us. The previous map-only step spread was at most 0.046339 us. The reported 0.31 us therefore came from the duplicate/base controls, not the colocation step. The retained telemetry does not isolate a physical cause for that within-process difference.

Final PLSIN1 4.428747 us; FlyDSL 5.365375 us; paired final-minus-FlyDSL -0.930596 us. Source and launch configs, raw paired orders, guards, hazard scans, exact CPU identity checks, XCC8 controls and previous noise records are in `drivers/pssplit/`. To regenerate the controls with the same source hooks, use `specs/old-xcc8-controls.json` as `DEVPORT_SPEC_FILE`; their XCC8 paths are byte-identical to mxopt-v18 and their SHA256s are pinned.

The existing legacy case consumers reproduce all 78 row/mode kernels, and the old-XCC8 control specs reproduce all 40 control kernels, with exact hashes after assembly. See `drivers/pssplit/followup-reproduction.json` and compressed per-case identity records. GPU5 container stopped at 21:06Z, no workload processes, VRAM returned to 297754624 B and the own watchdog was cancelled; cleanup evidence is in `drivers/pssplit/runtime/cleanup.json.gz`. Nothing pushed.
