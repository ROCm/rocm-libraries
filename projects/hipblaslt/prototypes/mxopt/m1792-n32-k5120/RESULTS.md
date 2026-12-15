# m1792-n32-k5120: ring dependency check

Descriptor M=1792, N=32, K=5120; PyTorch X=[32,5120], W=[1792,5120], Y=[32,1792]. Clean generator source mxopt-v19 `7da4c9e7a2ce2b139702fa2cb5ac1c2562cc319f`. The current chain and every built no-ring control were fully validated and timed in one paired set on smci355-ccs-aus-m13-29.cs-aus.dcgpu, physical GPU 6, logical GPU 0; three rotated process orders, both PLSIN modes, 45 slots rotating 414.84 MiB. Every invocation launches one GPU kernel and no explicit memset. Maximum power 667.0 W; standard timer. Chain noise 0.243002 us.

Retain `lds-ring` and set `required_by=splitk-reducer-store`. The no-ring chain fails generation at that next row in both modes: the native store route cannot lease 84 VGPRs for the parallel partial sums. Later register delivery, fixed unrolling, specialized entry and scale preload consume the custom ring owner; the M1152 five-way split-K step also uses it. Kernarg preload explicitly rejects its absence. Detailed source call sites and exceptions are in [the dependency audit](drivers/ringchk/DEPENDENCIES.md). All built no-ring early controls are byte-identical to their current counterparts and pass all probes. A no-ring final cannot generate, so it has no valid timing. No reorder is needed.

| PLSIN | Ring-only cost us | Dependent reducer gain us | Fixed-unroll gain us | Final us | Final minus FlyDSL us |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | +0.200509 | -0.154690 | -0.982450 | 4.862372 | -0.974299 |
| 0 | +0.192712 | -0.214490 | -0.990940 | 4.858910 | -0.978826 |

PLSIN 1

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| tuned | 7.529410 | -8.039383 | 0.102800 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/tuned-plsin1.s) |
| base | 10.671586 | +3.140371 | 0.190667 | k-loop-unroll | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/base-plsin1.s) |
| last-arrival-splitk | 8.803616 | -1.852876 | 0.174220 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/last-arrival-splitk-plsin1.s) |
| parallel-reload | 8.077345 | -0.726270 | 0.029731 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/parallel-reload-plsin1.s) |
| prologue-trim | 7.965993 | -0.113592 | 0.008399 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/prologue-trim-plsin1.s) |
| lds-ring | 8.166302 | +0.200509 | 0.002511 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/lds-ring-plsin1.s) |
| splitk-reducer-store | 8.011813 | -0.154690 | 0.021695 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-reducer-store-plsin1.s) |
| AIHPBLAS-5998-preshuffle | 7.899213 | -0.112600 | 0.030564 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin1.s) |
| preshuffle-to-registers | 7.826153 | -0.073060 | 0.029207 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/preshuffle-to-registers-plsin1.s) |
| k-loop-unroll | 6.843997 | -0.982450 | 0.023706 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/k-loop-unroll-plsin1.s) |
| specialized-prologue | 6.110227 | -0.736582 | 0.038992 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/specialized-prologue-plsin1.s) |
| direct-epilogue-entry | 5.725117 | -0.385601 | 0.043572 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/direct-epilogue-entry-plsin1.s) |
| kernarg-preload-loads | 5.346156 | -0.378491 | 0.023391 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/kernarg-preload-loads-plsin1.s) |
| splitk-xcd-colocation | 5.267489 | -0.069334 | 0.022365 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin1.s) |
| partial-store-scope | 4.987911 | -0.275964 | 0.014048 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/partial-store-scope-plsin1.s) |
| staged-packed-sum | 4.918492 | -0.069419 | 0.024314 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/staged-packed-sum-plsin1.s) |
| scale-preload | 4.917155 | -0.001337 | 0.004720 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/scale-preload-plsin1.s) |
| final-store-hint | 4.940847 | +0.025466 | 0.003029 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/final-store-hint-plsin1.s) |
| wide-output-store | 4.862372 | -0.078428 | 0.002024 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/wide-output-store-plsin1.s) |

PLSIN 0

| Row | Median us | Paired delta previous us | Pair noise us | Required by | Kernel |
| --- | ---: | ---: | ---: | --- | --- |
| tuned | 7.813939 | -7.758544 | 0.088629 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/tuned-plsin0.s) |
| base | 10.524341 | +2.712286 | 0.066505 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/base-plsin0.s) |
| last-arrival-splitk | 8.631149 | -1.885410 | 0.076051 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/last-arrival-splitk-plsin0.s) |
| parallel-reload | 7.900325 | -0.730823 | 0.009563 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/parallel-reload-plsin0.s) |
| prologue-trim | 7.835100 | -0.067134 | 0.008354 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/prologue-trim-plsin0.s) |
| lds-ring | 8.029239 | +0.192712 | 0.026982 | splitk-reducer-store | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/lds-ring-plsin0.s) |
| splitk-reducer-store | 7.814749 | -0.214490 | 0.005042 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-reducer-store-plsin0.s) |
| AIHPBLAS-5998-preshuffle | 7.693051 | -0.122495 | 0.002120 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/AIHPBLAS-5998-preshuffle-plsin0.s) |
| preshuffle-to-registers | 7.621727 | -0.071324 | 0.011875 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/preshuffle-to-registers-plsin0.s) |
| k-loop-unroll | 6.628651 | -0.990940 | 0.020047 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/k-loop-unroll-plsin0.s) |
| specialized-prologue | 6.046808 | -0.583978 | 0.009934 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/specialized-prologue-plsin0.s) |
| direct-epilogue-entry | 5.698784 | -0.348025 | 0.014801 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/direct-epilogue-entry-plsin0.s) |
| kernarg-preload-loads | 5.328845 | -0.369801 | 0.006489 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/kernarg-preload-loads-plsin0.s) |
| splitk-xcd-colocation | 5.250022 | -0.077697 | 0.004488 | partial-store-scope | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/splitk-xcd-colocation-plsin0.s) |
| partial-store-scope | 4.977678 | -0.273016 | 0.016947 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/partial-store-scope-plsin0.s) |
| staged-packed-sum | 4.900600 | -0.077445 | 0.004232 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/staged-packed-sum-plsin0.s) |
| scale-preload | 4.906358 | +0.004889 | 0.001956 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/scale-preload-plsin0.s) |
| final-store-hint | 4.930289 | +0.025134 | 0.005733 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/final-store-hint-plsin0.s) |
| wide-output-store | 4.858910 | -0.071379 | 0.009546 | — | [assembly](https://github.com/rkayaith/rocm-libraries/blob/{TAG}/projects/hipblaslt/prototypes/mxopt/m1792-n32-k5120/kernels/generated/wide-output-store-plsin0.s) |

Built no-ring controls, measured inside the same paired set

| Control | Current us | No-ring us | Paired no-ring minus current us | Pair noise us |
| --- | ---: | ---: | ---: | ---: |
| noring-base_p1 | 10.671586 | 10.733642 | +0.096278 | 0.130285 |
| noring-last-arrival-splitk_p1 | 8.803616 | 8.815333 | +0.000783 | 0.027689 |
| noring-parallel-reload_p1 | 8.077345 | 8.061769 | -0.021956 | 0.018277 |
| noring-prologue-trim_p1 | 7.965993 | 7.947924 | -0.018069 | 0.012472 |
| noring-base_p0 | 10.524341 | 10.415718 | -0.108623 | 0.037266 |
| noring-last-arrival-splitk_p0 | 8.631149 | 8.597353 | -0.031089 | 0.022362 |
| noring-parallel-reload_p0 | 7.900325 | 7.874234 | -0.016446 | 0.015021 |
| noring-prologue-trim_p0 | 7.835100 | 7.817037 | -0.015467 | 0.016313 |
| noring-old_tuned_v17_p1 | 7.529410 | 7.529787 | -0.000935 | 0.011905 |
| noring-old_tuned_v17_p0 | 7.813939 | 7.811101 | -0.002838 | 0.002111 |

The ring-only cost above uses the current prologue-trim parent. Its byte-identical no-ring copy is independently measured in that same run; `ring-check.json` also records ring minus this no-ring parent. The reducer gain is reducer minus ring; the fixed-unroll gain is unroll minus register-delivery. These are medians of within-order differences, so they need not equal differences of table medians.

5 timing attempts were excluded by the 2% per-kernel drift/foreign-activity gate and contribute to no table or noise calculation. Exact discarded timing records and reconstructed drift reasons are in `drivers/ringchk/rejected-attempts.json`; every accepted order has zero foreign VRAM and GFX activity growth.
Both task-owned GPU containers were stopped, both assigned GPUs returned to idle driver-baseline VRAM, and the task-owned deadline watchdog was cancelled. Exact cleanup evidence is in `drivers/ringchk/runtime/cleanup.json.gz`. Nothing pushed.

Every generated row and built no-ring control passed strict FP32 on every slot (finite output, relative L2 error below 5e-3, and every element error at most abs(reference)*2^-7 + RMS(reference)*2^-10), 20 repeated deterministic calls, 300 stress launches, wrong-scale negative checks and head/tail guards. Hazard scans cover all built kernels; generic fallback sites are identical to v19. All 480 accepted row/mode kernels regenerated, assembled and matched v19; all 480 all-off records assembled, and generator source is unchanged. The other ten case directories are unchanged. Full raw orders, validation records, launch settings, generation failures and exact source/runtime identity are in `drivers/ringchk/`. Historical v19 results are archived separately; every displayed value above is from this fresh same-GPU paired run.
