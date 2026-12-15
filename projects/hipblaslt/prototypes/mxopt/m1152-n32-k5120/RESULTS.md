# m1152-n32-k5120: ring dependency check

Descriptor M=1152, N=32, K=5120; PyTorch X=[32,5120], W=[1152,5120], Y=[32,1152]. Clean generator source mxopt-v19 `7da4c9e7a2ce2b139702fa2cb5ac1c2562cc319f`. The current chain and every built no-ring control were fully validated and timed in one paired set on smci355-ccs-aus-m13-29.cs-aus.dcgpu, physical GPU 5, logical GPU 0; three rotated process orders, both PLSIN modes, 70 slots rotating 421.09 MiB. Every invocation launches one GPU kernel and no explicit memset. Maximum power 589.0 W; standard timer. Chain noise 0.217329 us.

Retain `lds-ring` and set `required_by=splitk-reducer-store`. The no-ring chain fails generation at that next row in both modes: the native store route cannot lease 84 VGPRs for the parallel partial sums. Later register delivery, fixed unrolling, specialized entry and scale preload consume the custom ring owner; the M1152 five-way split-K step also uses it. Kernarg preload explicitly rejects its absence. Detailed source call sites and exceptions are in [the dependency audit](drivers/ringchk/DEPENDENCIES.md). All built no-ring early controls are byte-identical to their current counterparts and pass all probes. A no-ring final cannot generate, so it has no valid timing. No reorder is needed.

| PLSIN | Ring-only cost us | Dependent reducer gain us | Fixed-unroll gain us | Final us | Final minus FlyDSL us |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +0.181101 | -0.162900 | -1.012705 | 4.441349 | -0.919670 |
| 0 | +0.207430 | -0.255162 | -1.003075 | 4.433764 | -0.916175 |

PLSIN 1

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| tuned | 7.408449 | -8.116450 | 0.011949 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/tuned-plsin1.s) |
| base | 10.702479 | +3.298715 | 0.177672 | k-loop-unroll | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/base-plsin1.s) |
| last-arrival-splitk | 8.639463 | -2.063016 | 0.155201 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/last-arrival-splitk-plsin1.s) |
| parallel-reload | 7.886661 | -0.752802 | 0.013616 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/parallel-reload-plsin1.s) |
| prologue-trim | 7.781022 | -0.103001 | 0.009710 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/prologue-trim-plsin1.s) |
| lds-ring | 7.960235 | +0.181101 | 0.025227 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/lds-ring-plsin1.s) |
| splitk-reducer-store | 7.799223 | -0.162900 | 0.030634 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-reducer-store-plsin1.s) |
| AIHPBLAS-5998-preshuffle | 7.736534 | -0.060291 | 0.033077 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin1.s) |
| preshuffle-to-registers | 7.623605 | -0.112928 | 0.034466 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/preshuffle-to-registers-plsin1.s) |
| k-loop-unroll | 6.610901 | -1.012705 | 0.033712 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/k-loop-unroll-plsin1.s) |
| specialized-prologue | 5.884389 | -0.729332 | 0.015088 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/specialized-prologue-plsin1.s) |
| direct-epilogue-entry | 5.502141 | -0.386687 | 0.013919 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/direct-epilogue-entry-plsin1.s) |
| kernarg-preload-loads | 5.078965 | -0.418173 | 0.030043 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/kernarg-preload-loads-plsin1.s) |
| splitk-xcd-colocation | 5.023708 | -0.061688 | 0.019915 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin1.s) |
| partial-store-scope | 4.712893 | -0.310815 | 0.013196 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/partial-store-scope-plsin1.s) |
| staged-packed-sum | 4.639379 | -0.070782 | 0.006931 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/staged-packed-sum-plsin1.s) |
| scale-preload | 4.618308 | -0.039443 | 0.037134 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/scale-preload-plsin1.s) |
| five-way-split-k | 4.479463 | -0.134144 | 0.018090 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/five-way-split-k-plsin1.s) |
| final-store-hint | 4.432233 | -0.047230 | 0.012014 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/final-store-hint-plsin1.s) |
| wide-output-store | 4.441349 | +0.009485 | 0.008828 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/wide-output-store-plsin1.s) |

PLSIN 0

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| tuned | 7.686149 | -7.843420 | 0.009964 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/tuned-plsin0.s) |
| base | 10.319060 | +2.631768 | 0.110398 | prologue-trim | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/base-plsin0.s) |
| last-arrival-splitk | 8.419952 | -1.899108 | 0.119799 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/last-arrival-splitk-plsin0.s) |
| parallel-reload | 7.706620 | -0.719070 | 0.006886 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/parallel-reload-plsin0.s) |
| prologue-trim | 7.621810 | -0.078086 | 0.012533 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/prologue-trim-plsin0.s) |
| lds-ring | 7.833107 | +0.207430 | 0.023453 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/lds-ring-plsin0.s) |
| splitk-reducer-store | 7.583002 | -0.255162 | 0.022057 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-reducer-store-plsin0.s) |
| AIHPBLAS-5998-preshuffle | 7.517693 | -0.068372 | 0.018753 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin0.s) |
| preshuffle-to-registers | 7.420141 | -0.097552 | 0.021000 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/preshuffle-to-registers-plsin0.s) |
| k-loop-unroll | 6.414429 | -1.003075 | 0.004893 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/k-loop-unroll-plsin0.s) |
| specialized-prologue | 5.825513 | -0.593002 | 0.011258 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/specialized-prologue-plsin0.s) |
| direct-epilogue-entry | 5.472126 | -0.353387 | 0.014499 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/direct-epilogue-entry-plsin0.s) |
| kernarg-preload-loads | 5.063037 | -0.412945 | 0.014129 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/kernarg-preload-loads-plsin0.s) |
| splitk-xcd-colocation | 4.990410 | -0.065915 | 0.038440 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin0.s) |
| partial-store-scope | 4.672451 | -0.310501 | 0.026366 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/partial-store-scope-plsin0.s) |
| staged-packed-sum | 4.601279 | -0.072726 | 0.002170 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/staged-packed-sum-plsin0.s) |
| scale-preload | 4.587020 | -0.015543 | 0.008039 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/scale-preload-plsin0.s) |
| five-way-split-k | 4.480964 | -0.108530 | 0.023184 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/five-way-split-k-plsin0.s) |
| final-store-hint | 4.436092 | -0.047632 | 0.005898 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/final-store-hint-plsin0.s) |
| wide-output-store | 4.433764 | +0.010385 | 0.033711 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1152-n32-k5120/kernels/generated/wide-output-store-plsin0.s) |

Built no-ring controls, measured inside the same paired set

| Control | Current us | No-ring us | Paired no-ring minus current us | Pair noise us |
| --- | ---: | ---: | ---: | ---: |
| noring-base_p1 | 10.702479 | 10.650893 | -0.094115 | 0.091372 |
| noring-last-arrival-splitk_p1 | 8.639463 | 8.642982 | +0.003721 | 0.038657 |
| noring-parallel-reload_p1 | 7.886661 | 7.879272 | -0.008521 | 0.017854 |
| noring-prologue-trim_p1 | 7.781022 | 7.756906 | -0.024014 | 0.004045 |
| noring-base_p0 | 10.319060 | 10.195178 | -0.123881 | 0.006817 |
| noring-last-arrival-splitk_p0 | 8.419952 | 8.424266 | +0.004315 | 0.037044 |
| noring-parallel-reload_p0 | 7.706620 | 7.699206 | -0.007414 | 0.043835 |
| noring-prologue-trim_p0 | 7.621810 | 7.621720 | -0.000090 | 0.049172 |
| noring-old_tuned_v17_p1 | 7.408449 | 7.406376 | +0.002528 | 0.005187 |
| noring-old_tuned_v17_p0 | 7.686149 | 7.684576 | -0.000029 | 0.009695 |

The ring-only cost above uses the current prologue-trim parent. Its byte-identical no-ring copy is independently measured in that same run; `ring-check.json` also records ring minus this no-ring parent. The reducer gain is reducer minus ring; the fixed-unroll gain is unroll minus register-delivery. These are medians of within-order differences, so they need not equal differences of table medians.

1 timing attempts were excluded by the 2% per-kernel drift/foreign-activity gate and contribute to no table or noise calculation. Exact discarded timing records and reconstructed drift reasons are in `drivers/ringchk/rejected-attempts.json`; every accepted order has zero foreign VRAM and GFX activity growth.
Both task-owned GPU containers were stopped, both assigned GPUs returned to idle driver-baseline VRAM, and the task-owned deadline watchdog was cancelled. Exact cleanup evidence is in `drivers/ringchk/runtime/cleanup.json.gz`. Nothing pushed.

Every generated row and built no-ring control passed strict FP32 on every slot (finite output, relative L2 error below 5e-3, and every element error at most abs(reference)*2^-7 + RMS(reference)*2^-10), 20 repeated deterministic calls, 300 stress launches, wrong-scale negative checks and head/tail guards. Hazard scans cover all built kernels; generic fallback sites are identical to v19. All 480 accepted row/mode kernels regenerated, assembled and matched v19; all 480 all-off records assembled, and generator source is unchanged. The other ten case directories are unchanged. Full raw orders, validation records, launch settings, generation failures and exact source/runtime identity are in `drivers/ringchk/`. Historical v19 results are archived separately; every displayed value above is from this fresh same-GPU paired run.
