# Changelog for hipTensor

Full documentation for hipTensor is available at [rocm.docs.amd.com/projects/hiptensor](https://rocm.docs.amd.com/projects/hipTensor/en/latest/index.html).

## hipTensor 2.7.0 for ROCm 10.4

### Added
* Added KE, hipTensor's own kernel backend, built by default (`-DHIPTENSOR_ENABLE_KE_BACKEND=OFF` leaves it out) and the default backend (see Changed). Its kernels are compiled into the library for every target of `GPU_TARGETS`. It serves permutations and elementwise binary and trinary operations of up to eight dimensions after contiguous modes are merged, computing in f32 (in f64 for f64 data or scalars) and rounding once to the output type. Operations with an input contiguous along another mode than the output, such as permutations that move the fastest mode, run on a tiled kernel that reads that input and writes the output along their contiguous modes. It also serves reductions with up to eight kept and eight reduced dimensions after merging, with every reduction and unary operator: `HIPTENSOR_OP_MAX` and `HIPTENSOR_OP_MIN` propagate NaN, A isn't read when `alpha` is zero, and C isn't read when `beta` is zero. A reduction into few outputs is split over workgroups when the plan's workspace allows it (the default estimate of `hiptensorEstimateWorkspaceSize` does), and runs in one launch otherwise. It also serves contractions with a direct kernel that reads A, B and C and writes D through their own strides in one launch, without workspace, on the matrix cores where the target has them for the operands (MFMA on gfx908, gfx90a, gfx942 and gfx950, except f64 operands on gfx908; WMMA for f16 and bf16 operands on gfx11 and gfx12) and with FMAs otherwise: every mode layout, batch modes, every data type (operands rounded once to a 16-bit compute type; with a 32F compute type, the results of A's and B's operators on f16 and bf16 data stay in f32), complex data with conjugation, and every unary operator. Larger real contractions run on a GEMM kernel instead, on targets with matrix cores for their operands: it reads A and B in place when they are matrices of the operand type (one dimension per mode group after merging, with no operator), packs them into the workspace first otherwise, and splits K over workgroups when the output has few tiles and the workspace allows it. C and D keep any layout. On f16 and bf16 data, the result of C's operator is rounded to C's type, as the operand operators' results are and as with the Composable Kernel backend. It also serves trinary contractions as two of these contractions, through an intermediate `opA(A) * opB(B)` of E's data type in the workspace, as the Composable Kernel backend does. `HIPTENSOR_BACKEND_AB` accepts `ke`. With `HIPTENSOR_JIT_MODE_DEFAULT` (a library built with `-DHIPTENSOR_ENABLE_KE_JIT=ON`, the default, which links hipRTC), KE plans of permutations and elementwise binary and trinary operations run on a kernel specialized to the problem when they take its generic kernel: the extents, strides, data types and operators become constants of the kernel, which is compiled with hipRTC from the device headers embedded in the library, without the ROCm development headers. KE keeps the kernels in its kernel cache, which `hiptensorWriteKernelCacheToFile` and `hiptensorReadKernelCacheFromFile` save and load for the device's architecture and `HIPTENSOR_KERNEL_CACHE_DIR` shares between processes; kernels of another hipRTC are kept but not used unless `HIPTENSOR_KERNEL_CACHE_ACCEPT_STALE` is set. `HIPTENSOR_KE_JIT=0` turns the KE JIT off. KE plans honor the plan preference's selection: `HIPTENSOR_PLAN_PREFERENCE_KERNEL_RANK` takes the k-th of KE's ranked candidates (each GEMM configuration is one, and a rank past them returns `HIPTENSOR_STATUS_INVALID_VALUE`); `HIPTENSOR_ALGO_DEFAULT_PATIENT` times the first `HIPTENSOR_KE_AUTOTUNE_TOPK` candidates (8 by default, `HIPTENSOR_KE_AUTOTUNE_REPS` runs each, 5 by default) on buffers of its own and keeps the fastest in the handle's plan cache, which later plans of the problem take with `HIPTENSOR_CACHE_MODE_PEDANTIC`; and `hiptensorEstimateWorkspaceSize` covers the candidates such plans may take.
* Added the `contraction_bench` test client, which runs contractions of any mode count and order. Each problem in its YAML config pairs a `Lengths` entry with the `Modes` entry at the same position.
* Added benchmark columns to the CSV output of the contraction (except trinary), elementwise, and reduction test clients, after the existing columns: the backend and kernel that serve the plan, the plan creation time, the median, minimum, maximum, and standard deviation of the per-call times, the number of timed calls, the device bytes the operands occupy, and a problem class. The new `--min_bench_ms` option keeps the timing loop running until the timed calls reach a minimum time.
* Added cache flushing to the timing loop of the test clients of contractions (but not trinary contractions), elementwise operations (permute, binary, and trinary), and reductions, with the same options as rocblas-bench and hipblas-bench. `--flush_batch_count <n>` makes the loop cycle through `n` copies of the operands, a different copy on each call, so each copy is evicted from the caches before it is used again. `--flush_memory_size <bytes>` sets the number of copies to that size over the operand bytes of one call. The copies are capped to nine tenths of the free device memory, less the memory complex contractions allocate on each call; when they cannot be allocated, the loop runs without flushing. A new `OperandCopies` CSV column reports the copies used.
* Added GPU clock reporting to the test clients that report benchmark columns, as in rocblas-bench, hipblas-bench, and hipblaslt-bench. With `HIPTENSOR_BENCH_FREQ` set, the clients sample the engine and memory clocks with AMD SMI while the timed calls run, and add the `lowest-avg-freq`, `lowest-median-freq`, `avg-MCLK`, and `median-MCLK` columns, in MHz. With `HIPTENSOR_BENCH_FREQ_ALL`, the engine clock is reported for every XCD instead (`avg-freq_<i>` and `median-freq_<i>`). The first sample is taken 5 ms after the timed calls start, then every 50 ms: timed loops shorter than 5 ms report 0, so use `--min_bench_ms` to make them long enough. The tests link AMD SMI when CMake finds it (not on Windows), and the tests package then depends on `amd-smi-lib`; without AMD SMI the variables only print a warning.
* Added the `hiptensor_bench.py` and `hiptensor_plot.py` benchmark scripts in `scripts/performance`, installed to `bin/hiptensor/bench/scripts`. `hiptensor_bench.py` runs the `bench` entries with timing, cache flushing, and clock options, and times the GEMM of the same M, N, and K as every contraction with rocblas-bench, hipblaslt-bench, or hipblas-bench. `hiptensor_plot.py` plots the results against the theoretical ceilings of a machine description, scaled to the clocks each result ran at: contraction rooflines, the fraction of the ceiling of every result, contractions against their GEMM baseline, and bandwidth by problem class. It also compares two result sets.
* Added the `--plan_cache_file` option to the contraction test clients (except trinary). Each problem's handle uses the plan cache, reads it from the file when the file exists, and writes it back with the kernel it selected, so kernel selection runs once per problem across runs. A cached kernel is used whatever the selection algorithm. A cached kernel is kept as long as the library build has it, so use one file per build and one client per file at a time. `hiptensor_bench.py` passes a plan cache file in its output directory by default (`--plan-cache-file`), one per hipTensor library build, so a rebuilt library selects its kernels again.

### Changed
* Changed the default backend to KE: `HIPTENSOR_BACKEND=auto` (or unset) now selects the KE backend in a library built with it (the default), and the Composable Kernel backend serves the problems KE declines unless `HIPTENSOR_BACKEND_FALLBACK=0`. `HIPTENSOR_BACKEND=ck` selects the Composable Kernel backend as before. The selection algorithms keep their meaning: `HIPTENSOR_ALGO_DEFAULT` takes KE's first candidate, `HIPTENSOR_ALGO_DEFAULT_PATIENT` times its candidates, and `HIPTENSOR_ALGO_ACTOR_CRITIC`, whose tables name Composable Kernel kernels, behaves as `HIPTENSOR_ALGO_DEFAULT` on KE. Plan cache lines are kept per backend, so lines written by Composable Kernel plans are not used by KE plans, and kernel names in logs and benchmark results change.
* Changed `hiptensorCreatePlan` to return `HIPTENSOR_STATUS_NOT_SUPPORTED` for a permutation whose output tensor's data type differs from the input tensor's, and for an elementwise trinary operation whose D data type differs from that of C, as for elementwise binary operations. These problems are now refused when the plan is created instead of when it's executed.
* Changed `hiptensorCreatePermutation`, `hiptensorCreateElementwiseBinary`, `hiptensorCreateElementwiseTrinary`, `hiptensorCreateReduction`, `hiptensorCreateContraction`, and `hiptensorCreateContractionTrinary` to return `HIPTENSOR_STATUS_INVALID_VALUE` when an operator argument is of the wrong kind: a per-operand operator that isn't unary, or a combining operator (`opAC`, `opAB`, `opABC`, `opReduce`) other than `HIPTENSOR_OP_ADD`, `HIPTENSOR_OP_MUL`, `HIPTENSOR_OP_MAX`, or `HIPTENSOR_OP_MIN`. Such operators were previously applied as the identity, left the result undefined, or failed only at execution. Operators of operands that aren't given aren't checked.
* Changed `hiptensorCreateContraction` and `hiptensorCreateContractionTrinary` to reject modes that don't describe a contraction: a mode repeated within a tensor, a mode of extent greater than 1 carried by only one tensor, or a C (trinary: D) that doesn't carry the output's modes returns `HIPTENSOR_STATUS_NOT_SUPPORTED`, and a mode whose extent differs between tensors returns `HIPTENSOR_STATUS_INVALID_VALUE`. `hiptensorCreatePlan` and `hiptensorEstimateWorkspaceSize` return `HIPTENSOR_STATUS_NOT_SUPPORTED` for contractions without a free mode in each input, or with more than six modes in a group. These problems previously gave wrong results or undefined behavior.
* Changed `hiptensorCreateReduction` to reject reduction shapes it can't compute: a D whose data type, extents, strides, or modes differ from C's, a mode repeated within A or C, or a mode of C that A doesn't carry returns `HIPTENSOR_STATUS_NOT_SUPPORTED`, and a mode of C whose extent differs from A's returns `HIPTENSOR_STATUS_INVALID_VALUE`. `hiptensorCreatePlan` and `hiptensorEstimateWorkspaceSize` return `HIPTENSOR_STATUS_NOT_SUPPORTED` for reductions with data and compute types or ranks no kernel serves. These problems previously failed in `hiptensorReduce` or gave wrong results.
* Changed the plan cache file written by `hiptensorHandleWritePlanCacheToFile` to start with a header recording the file format version, the platform (operating system and C++ standard library), and the GPU architecture and compute unit count. `hiptensorHandleReadPlanCacheFromFile` now refuses, without changing the plan cache, files that aren't plan cache files, including those written by earlier versions (`HIPTENSOR_STATUS_INVALID_VALUE`), files written for another platform or GPU (`HIPTENSOR_STATUS_NOT_SUPPORTED`), and damaged or unreadable files (`HIPTENSOR_STATUS_IO_ERROR`). Plan cache files can't be shared between operating systems or devices.
* Changed `hiptensorReduce`, `hiptensorPermute`, `hiptensorElementwiseBinaryExecute`, and `hiptensorElementwiseTrinaryExecute` to not read an input whose scaling factor is zero: the input isn't read and its operator isn't applied, so NaN or Inf in that input, or produced by its operator (for example `HIPTENSOR_OP_LOG` of zero), no longer reaches the output, and the input may be `NULL`. This applies to `alpha` and `beta` in `hiptensorReduce`, where `beta` equal to zero also no longer reads the previous contents of D, `alpha` in `hiptensorPermute`, `alpha` and `gamma` in `hiptensorElementwiseBinaryExecute`, and `alpha`, `beta`, and `gamma` in `hiptensorElementwiseTrinaryExecute`.
* Changed the contraction (except trinary), elementwise, and reduction test clients to record an event between consecutive timed calls, which gives the time of every call instead of only their total. `ElapsedMs` is still the mean time per call.
* Changed the test clients to skip copying tensors to the host when validation is off (`-v OFF`). These copies took longer than the timed calls on large benchmark problems.
* Changed the `bench` contraction configs to select kernels with `HIPTENSOR_ALGO_DEFAULT` instead of `HIPTENSOR_ALGO_ACTOR_CRITIC`. With the Composable Kernel backend it times every candidate kernel, so the benchmarks measure the fastest kernel of each problem. With a plan cache file, the selection runs once per problem.

### Removed
* Removed the rocKE backend, which hipTensor 2.6.0 added as an optional, non-default backend: `HIPTENSOR_BACKEND=rocke`, the `HIPTENSOR_ENABLE_ROCKE_BACKEND` and `HIPTENSOR_ENABLE_ROCKE_JIT` build options, the `HIPTENSOR_ROCKE_*` build options and environment variables, and the build-time dependency on a rocKE source tree. The KE backend (`HIPTENSOR_BACKEND=ke`) serves every problem rocKE served, built from hipTensor's own sources. `HIPTENSOR_BACKEND=rocke` is now an unknown backend: `hiptensorCreatePlan` and `hiptensorEstimateWorkspaceSize` return `HIPTENSOR_STATUS_INVALID_VALUE`. Kernel cache files written by the rocKE backend aren't read by the KE backend; plan cache lines of rocKE plans are ignored.
* Removed the `BenchmarkContraction.sh`, `BenchmarkPermutation.sh`, and `BenchmarkReduction.sh` scripts. `scripts/performance/hiptensor_bench.py` replaces them.

### Optimized

### Resolved issues
* Fixed `hiptensorElementwiseTrinaryExecute` applying `opAB` and `opABC` in swapped positions. It now computes `opABC(opAB(alpha * A, beta * B), gamma * C)` as documented. Results change whenever `opAB` and `opABC` differ.
* Fixed `hiptensorContractTrinary` with a D tensor returning NaN when the workspace held NaN before the call.
* Fixed `hiptensorCreatePlan` aborting with a GPU memory access fault for contractions with padded (non-packed) strides when the algorithm is `HIPTENSOR_ALGO_DEFAULT` or `HIPTENSOR_ALGO_DEFAULT_PATIENT`.
* Fixed complex (`HIPTENSOR_C_32F` and `HIPTENSOR_C_64F`) contractions with padded or non-unit strides returning wrong results, writing to the memory between D's elements, and aborting `hiptensorCreatePlan` with a GPU memory access fault. The complex kernels now read and write each tensor at its own strides, so complex contractions also accept a C laid out differently from D (for trinary contractions, a D laid out differently from E), as real contractions do.
* Fixed complex FP64 contractions crashing when alpha or beta isn't 16-byte aligned, for example a complex double passed as `double alpha[2]`. The scalars of every operation are now read at any alignment.
* Fixed `hiptensorPermute` reading past the end of its kernel tuning table for extents above the largest tuned size. Such extents now use the tuning of the largest tuned size.
* Fixed `hiptensorCreateTensorDescriptor` crashing for a `NULL` `desc`, or a `NULL` `lens` with `numModes` greater than zero, and accepting non-positive extents and negative strides. It now returns `HIPTENSOR_STATUS_NOT_INITIALIZED` for a `NULL` `desc`, `HIPTENSOR_STATUS_INVALID_VALUE` for a `NULL` `lens` or a non-positive extent, and `HIPTENSOR_STATUS_NOT_SUPPORTED` for a negative stride.
* Fixed `hiptensorOperationDescriptorSetAttribute`, `hiptensorOperationDescriptorGetAttribute`, `hiptensorPlanPreferenceSetAttribute`, and `hiptensorPlanGetAttribute` overwriting neighboring attributes when `sizeInBytes` didn't match the attribute, and crashing on a `NULL` buffer or on `HIPTENSOR_OPERATION_DESCRIPTOR_PADDING_VALUE`. They now return `HIPTENSOR_STATUS_INVALID_VALUE` for a `NULL` buffer or a size that doesn't match the attribute, and `HIPTENSOR_STATUS_NOT_INITIALIZED` for a `NULL` handle or object. `PADDING_LEFT` and `PADDING_RIGHT` take one `uint32_t` per mode of the output tensor.
* Fixed `hiptensorHandleResizePlanCache`, `hiptensorHandleWritePlanCacheToFile`, and `hiptensorHandleReadPlanCacheFromFile` crashing for a `NULL` `handle` or `numCachelinesRead`. They now return `HIPTENSOR_STATUS_NOT_INITIALIZED` or `HIPTENSOR_STATUS_INVALID_VALUE`, and `hiptensorHandleReadPlanCacheFromFile` reports 0 lines read when the plan cache is disabled.
* Fixed `hiptensorCreatePermutation`, `hiptensorCreateElementwiseBinary`, `hiptensorCreateElementwiseTrinary`, `hiptensorCreateReduction`, `hiptensorCreateContraction`, and `hiptensorCreateContractionTrinary` accepting a compute descriptor that has no scalar type. They now return `HIPTENSOR_STATUS_NOT_SUPPORTED` for the integer compute descriptors and `HIPTENSOR_STATUS_INVALID_VALUE` for `HIPTENSOR_COMPUTE_DESC_NONE` and values that aren't compute descriptors.
* Fixed `hiptensorCreatePlanPreference` crashing for a `NULL` `handle` or `pref`. It now returns `HIPTENSOR_STATUS_NOT_INITIALIZED`.
* Fixed `hiptensorCreatePlan` accepting permutations and elementwise binary or trinary operations that no kernel supports (an output rank other than 2 to 6, or an unsupported data type combination), which then failed when executed. It now returns `HIPTENSOR_STATUS_NOT_SUPPORTED`, and `hiptensorEstimateWorkspaceSize` refuses those problems as well.
* Fixed `hiptensorCreatePlan` overwriting `*plan` with `nullptr` when the selected backend refused the problem, which lost a plan the caller had stored there. A failed call now always leaves `*plan` unchanged.
* Fixed permutations, elementwise operations, and reductions returning wrong results without an error, and contractions failing, when a tensor's elements span 2^31 bytes or more. `hiptensorCreatePlan` now returns `HIPTENSOR_STATUS_NOT_SUPPORTED` for such tensors, measured from their lengths and strides, including the intermediate `A * B` tensor of a trinary contraction. For `HIPTENSOR_R_64F` permutations and elementwise binary and trinary operations with an input laid out differently from the output, the limit is 2^29 bytes. The limits are conservative, so some sizes that previously gave correct results are also refused.
* Fixed contractions returning wrong results when C is laid out differently from D (for trinary contractions, D differently from E), or when the tensors mix memory layouts or use mode orders that aren't packed once normalized.
* Fixed contraction plans selecting kernels that can't run the problem. Plans created with `HIPTENSOR_ALGO_ACTOR_CRITIC`, and trinary contraction plans, no longer fail at execution with `HIPTENSOR_STATUS_INTERNAL_ERROR`, and `HIPTENSOR_ALGO_ACTOR_CRITIC` no longer fails with `HIPTENSOR_STATUS_EXECUTION_FAILED` for contractions its tuned kernels don't cover. `hiptensorCreatePlan` returns `HIPTENSOR_STATUS_NOT_SUPPORTED` (or `HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE`) when no kernel can run the problem.
* Fixed `hiptensorEstimateWorkspaceSize` returning 0 for contractions (only the intermediate tensor for trinary contractions) whatever the kernels need, and `HIPTENSOR_PLAN_REQUIRED_WORKSPACE` reporting a contraction plan's workspace limit instead of what its kernels need. Creating a trinary contraction plan with a workspace limit smaller than its intermediate tensor now fails with `HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE`.
* Fixed `hiptensorReduce` writing to the memory between D's elements, and leaving some of D's elements with stale values, when C and D are different tensors with padded or strided layouts. Only D's elements are now written.
* Fixed reductions whose output keeps every mode of the input failing with `HIPTENSOR_STATUS_NOT_SUPPORTED` for tensors of rank 1, 7, or 8. They're now supported up to rank 8.
* Fixed the plan cache applying the kernel cached for one problem to a different problem that differed only in its unary or elementwise operators, the output tensor of a trinary contraction, tensor alignments, the scalar type, or how its dimensions were split between tensors.
* Fixed `hiptensorCreatePlan` leaking device memory when a device allocation failed while it selected a contraction kernel by timing the candidates. It now returns `HIPTENSOR_STATUS_ALLOC_FAILED` for out-of-memory and `HIPTENSOR_STATUS_HIP_ERROR` for other HIP failures, instead of `HIPTENSOR_STATUS_ALLOC_FAILED` for all of them.
* Fixed exceptions raised inside hipTensor API functions, for example by a failed host memory allocation, Composable Kernel, or the logger callback, escaping the C API and terminating the application. They're now returned as `HIPTENSOR_STATUS_ALLOC_FAILED` (`std::bad_alloc`) or `HIPTENSOR_STATUS_INTERNAL_ERROR`, and the create functions leave their output argument unchanged when this happens.
* Fixed the FLOP count and the bandwidth that the contraction test clients (except trinary) report. The contracted extents are now found from the modes, so the count is right for any mode order, complex contractions count 8 FLOPs per multiply-add instead of 2, and C is counted with its own data type whenever beta is not zero (for complex compute types, including a beta with only an imaginary part). The validation tolerance also uses the contracted extents found from the modes.
* Fixed the contraction test clients overflowing the element count of a tensor with 2^31 or more elements, and the test data fill of tensors with 2^32 or more elements.

## hipTensor 2.6.0 for ROCm 10.3

### Added
* Added support for the following new GPU targets:
  * gfx11-7: gfx1170, gfx1171.
  * gfx12: gfx1251.
* Added a backend interface between the solution layer and the kernels. The Composable Kernel backend remains the default. The environment variables `HIPTENSOR_BACKEND`, `HIPTENSOR_BACKEND_FALLBACK`, and `HIPTENSOR_BACKEND_AB` select the backend, control the fallback, and compare two backends.
* Added initial support for rocKE as an optional, non-default backend for contractions, permutations, elementwise operations, and reductions. Build it with `-DHIPTENSOR_ENABLE_ROCKE_BACKEND=ON` and select it with `HIPTENSOR_BACKEND=rocke`.
* Added fp64 support to hiptensorPermute for ranks 2-6.
* Added bf16 support to hiptensorPermute for ranks 2-6, with a bf16 or fp32 scalar type.
* Added bf16 support to `hiptensorElementwiseTrinaryExecute` for ranks 2-6, with a bf16 or fp32 scalar type, and fp32 scalar support for fp16 tensors. Trinary now accepts the same data type combinations as `hiptensorElementwiseBinaryExecute`.

### Changed
* Changed the plan cache to keep its entries per backend, so plans of one backend never take a kernel cached for another. Composable Kernel entries keep their earlier keys, so plan cache files written by earlier versions still apply. The plan cache file format is unchanged.
* Changed `hiptensorWriteKernelCacheToFile` and `hiptensorReadKernelCacheFromFile` to return `HIPTENSOR_STATUS_NOT_INITIALIZED` for a null `handle` and `HIPTENSOR_STATUS_INVALID_VALUE` for a null `fileName`. With no backend that keeps a kernel cache, both still succeed without touching the file.
* Changed `hiptensorPermute` to return `HIPTENSOR_STATUS_NOT_SUPPORTED` when the output tensor's data type differs from the input tensor's. Previously the mismatch passed validation and the call failed with `HIPTENSOR_STATUS_INTERNAL_ERROR` because no kernel matched.
* Changed `hiptensorElementwiseTrinaryExecute` to return `HIPTENSOR_STATUS_NOT_SUPPORTED` when the data type of D differs from that of C, matching `hiptensorElementwiseBinaryExecute`. Previously the mismatch failed later with `HIPTENSOR_STATUS_INTERNAL_ERROR`.
* Changed the `hiptensor::hiptensor` CMake target to propagate `hip::host` instead of `hip::device`. Code that links hipTensor is no longer compiled as HIP for every GPU target by default. Projects that compile their own HIP kernels must link `hip::device` themselves.
* Changed the build to require only the Composable Kernel headers. hipTensor uses the `headers` component of the Composable Kernel package when available, so Composable Kernel can be built with `-DCK_HEADERS_ONLY=ON` without compiling any instance library, and otherwise falls back to the include directories of `device_other_operations`.

### Optimized
* Reduced build time by compiling library, test, and sample sources that define no GPU kernels for the host only, and by removing the unused CPU reference implementations from `libhiptensor.so`. They are now built only into the test suite's host reference library.

### Resolved issues
* Fixed concurrent calls to `hiptensorContract`, `hiptensorContractTrinary`, `hiptensorPermute`, `hiptensorElementwiseBinaryExecute`, `hiptensorElementwiseTrinaryExecute`, and `hiptensorReduce` that select the same kernel crashing, returning another call's result, or returning `HIPTENSOR_STATUS_CK_ERROR`. Plan creation, workspace estimation, and plan cache autotuning are also now safe to call concurrently, and a plan can be executed by several threads at once.
* Fixed `hiptensorContractTrinary` returning `HIPTENSOR_STATUS_INTERNAL_ERROR` on the first call of a plan created after the same problem was already in the plan cache.
* Fixed `hiptensorContract` and the other execute functions searching every candidate kernel on each call when the plan cache already holds the plan's kernel.
* Fixed `HIPTENSOR_AUTOTUNE_MODE_INCREMENTAL` caching the wrong kernel when calls on different problems of the same operation were interleaved. Autotuning counted calls and kept the fastest kernel per operation type, so timings from one problem could select the kernel cached for another. Autotuning is now tracked per problem and handle. A failed `hiptensorContract` or `hiptensorContractTrinary` call is no longer cached as the fastest kernel; autotuning skips the failed candidate and moves on to the next one. Calls that share a plan each run the candidate they were given, and a round caches its kernel only after all of its candidates finish.
* Fixed `hiptensorPermute` ignoring alpha when a plan first executed with alpha equal to 1 was executed again with another alpha. The plan kept the copy-only kernel of its first call; a call that needs scaling now selects a kernel that scales.
* Fixed `hiptensorReduce` reporting 0 TFlops/s and 0 GB/s in `HIPTENSOR_LOG_LEVEL_PERF_TRACE` logs.
* Fixed `hiptensorReduce` returning wrong results on a non-blocking stream when C and D are different tensors. The copy of C into D now runs on the caller's stream, ahead of the reduction kernel, instead of on the default stream.
* Fixed `hiptensorDestroy` aborting with a double free, or corrupting the heap, after `hiptensorHandleWritePlanCacheToFile` was called on a handle whose plan cache held entries.
* Fixed a full plan cache growing past its size limit when a new problem was added, and evicting its least recently used entry when an existing problem was updated instead. A new entry now evicts the least recently used one, and updating an existing entry evicts nothing.
* Fixed `hiptensorElementwiseBinaryExecute` and `hiptensorReduce` treating the alpha, beta, and gamma scalars as 0 when the compute descriptor is `HIPTENSOR_COMPUTE_DESC_16BF`.
* Fixed hipTensor terminating the application while the library was loading, before `main()`, when the current GPU was unsupported or a HIP device query failed. The device is now checked when `hiptensorCreate` is called on the calling thread's current device: it returns `HIPTENSOR_STATUS_ARCH_MISMATCH` for an unsupported GPU and `HIPTENSOR_STATUS_HIP_ERROR` when HIP initialization or the device query fails, and leaves the handle set to `nullptr`. The error log says whether the architecture or the warp size was rejected. `hiptensorCreate` returns `HIPTENSOR_STATUS_INVALID_VALUE` when `handle` is `nullptr`. hipTensor no longer calls `exit()` when a HIP call fails.
* Fixed complex contractions reporting a device out-of-memory condition as an unsupported problem. `hiptensorCreatePlan` and `hiptensorContract` now return `HIPTENSOR_STATUS_ALLOC_FAILED` when the scratch buffers for the real and imaginary parts can't be allocated.
* Fixed `hiptensorReduce`, `hiptensorPermute`, `hiptensorElementwiseBinaryExecute`, and `hiptensorElementwiseTrinaryExecute` launching kernels on the wrong GPU when the current device differs from the one the handle was created on. Like the contraction APIs, they now return `HIPTENSOR_STATUS_ARCH_MISMATCH` in that case.

## hipTensor 2.5.0 for ROCm 10.2

### Added
* Added broadcast support to the elementwise operations. An input tensor of `hiptensorCreatePermutation`, `hiptensorCreateElementwiseBinary`, and `hiptensorCreateElementwiseTrinary` may now carry a subset of the output tensor's modes, in which case it's broadcast along the modes it lacks. For example, `A` with modes `{n}` can be combined with `B`, `C`, and `D` with modes `{m,n}`.
* Added `gfx1250-strict` as a supported offload target and classified its device pass as `gfx1250`.

### Changed
* Changed `hiptensorCreatePermutation`, `hiptensorCreateElementwiseBinary`, and `hiptensorCreateElementwiseTrinary` to return `HIPTENSOR_STATUS_INVALID_VALUE` when a mode shared by an input tensor and the output tensor has a different extent in each, and `HIPTENSOR_STATUS_NOT_SUPPORTED` when a mode is repeated within one tensor. An input tensor that carries a mode the output tensor doesn't carry is still rejected with `HIPTENSOR_STATUS_NOT_SUPPORTED`, since that would have to be reduced away rather than broadcast.
* Changed `libhiptensor.so` to export symbols with hidden visibility by default, so only the documented public C API is exposed. Internal C++ classes and Composable Kernel template instantiations that were previously visible are now local to the library. Code that relied on those undocumented internal symbols will no longer find them.

### Resolved issues
* Fixed `hiptensorPermute` and the element-wise binary/trinary execute paths ignoring user-supplied output tensor strides, which caused the output to always be written contiguously regardless of the strides set on the output descriptor.
* Fixed elementwise operations reading the wrong elements when two input tensors ordered the same modes differently. Every tensor's strides are now permuted into the output tensor's mode order before reaching the kernel.

## hipTensor 2.4.0 for ROCm 10.1

### Added
* Added `ffm-quick` and `ffm-full` test categories for emulation tests.
* Added a Windows version resource so `hiptensor.dll` exposes file metadata (file description, version, product name, and copyright) in File Explorer properties.

### Changed
* Reorganized test configurations per tier and category.

### Optimized
* Reduced test execution duration.

### Resolved issues
* Enabled `-frtti` on Windows to fix RTTI-related build failures.
* Fixed batched contractions reporting success while producing incorrect results. `hiptensorCreateContraction` and `hiptensorCreateContractionTrinary` now return `HIPTENSOR_STATUS_NOT_SUPPORTED` when a mode is shared by both inputs and the output of a contraction.
* Changed `hiptensorCreatePermutation`, `hiptensorCreateElementwiseBinary`, and `hiptensorCreateElementwiseTrinary` to return `HIPTENSOR_STATUS_NOT_SUPPORTED` when an input tensor doesn't carry the same modes as the output tensor. These configurations previously produced a valid descriptor and plan, then failed with `HIPTENSOR_STATUS_INTERNAL_ERROR` at execution.
* Removed the internal compiler flags `-amdgpu-early-inline-all=true` and `-amdgpu-function-calls=false` from the build, which caused excessive compile-time memory usage (OOM) with newer ROCm/LLVM toolchains (JIRA: LCOMPILER-2589).

## hipTensor 2.3.0 for ROCm 7.14

### Added
* Added Windows support.
* Added contraction support with FP16 and BF16 data and compute types for gfx11 and gfx12 targets.
* Added support for the following new GPU targets:
  * gfx11: gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1152, gfx1153.
  * gfx12: gfx1200, gfx1201, gfx1250.
* Added unary element-wise operators to contraction, including the new `BilinearUnary` class, dedicated instances, samples, and tests.
* Added Dockerfiles (prebuilt and full build) and documentation to streamline hipTensor build environment setup.
* Added the `CREATE_TEST_APP_LOCAL_DEPLOY` CMake option to stage required ROCm DLLs on Windows, and updated the Windows build documentation accordingly.
* Added YAML-driven CTest test filter standardization, applying `quick`/`standard`/`comprehensive`/`full` tier labels to the installed test tree so tests can be run by tier with `ctest -L <tier>`.
* Added support for trinary contractions.
* Added hipTensor to the TheRock build system, enabling source builds, artifact distribution, and CI testing on both Linux and Windows.
* Added native Linux packages with HPC SDK metapackages: `amdrocm-hiptensor` (runtime), `amdrocm-hiptensor-devel` (headers and CMake config), and `amdrocm-hiptensor-test` (CTest binaries).

### Changed
* Replaced numeric UID-based actor-critic kernel lookup with platform-stable string-based kernel name comparison to enable cross-platform compatibility.
* Adopted FNV-1a string hashing in place of `std::hash` to ensure plan cache files are portable across platforms.
* Switched to ROCm-provided CMake install functions (`rocm_export_targets`) for consistency with other ROCm libraries.
* Adapted hipTensor to CK namespace changes for `host_tensor` functions.
* Cleaned up `rtest` script formatting and removed invalid run commands from `rtest.xml`.

### Removed
* Removed the legacy `.jenkins` folder since CI migration to rocJenkins.

### Optimized
* Improved column-major contraction performance by applying CK-style stride reordering for column-major inputs.
* Achieved 2x–3x speedup in contraction TFLOPS/s by using switch-case dispatch in `HiptensorUnaryOp` instead of static table lookup.
* Re-selected `HIPTENSOR_ALGO_ACTOR_CRITIC` winning kernels for all contraction type/rank/layout combinations to reflect current Composable Kernel tile parameters.

### Resolved issues
* Fixed use-after-free bug where `hiptensorCreatePlan` held dangling pointers to user-provided descriptors; the plan now deep-copies all descriptors.
* Fixed incorrect BF16 results in contraction with unary ops caused by silent `bhalf_t`-to-float integer promotion in cross-type overloads.

## hipTensor 2.2.0 for ROCm 7.2.0

### Added

* Added software-managed plan cache support.
* Added `hiptensorHandleWritePlanCacheToFile` to write the plan cache of a hipTensor handle to a file.
* Added `hiptensorHandleReadPlanCacheFromFile` to read a plan cache from a file into a hipTensor handle.
* Added `simple_contraction_plan_cache` to demonstrate plan cache usages.
* Added `plan_cache_test` to test the plan cache across various tensor ranks.
* Added C API headers to enable compatibility with C programs.
* Added a CMake function to allow projects to query architecture support.
* Added an option to configure the memory layout for tests and benchmarks.

### Changed

* hipTensor has been moved into the new rocm-libraries "monorepo" repository (https://github.com/ROCm/rocm-libraries). This repository consolidates a number of separate ROCm libraries and shared components.
  * The repository migration requires a few changes to the CMake configuration of hipTensor.
* Updated C++ standard from C++17 to C++20.
* Include files `hiptensor/hiptensor.hpp` and `hiptensor/hiptensor_types.hpp` are now deprecated. Use `hiptensor/hiptensor.h` and `hiptensor/hiptensor_types.h` instead.
* Converted include guards from #ifndef/#define/#endif to #pragma once.

### Resolved issues

* Removed large tensor sizes causing problem in benchmarks.

## hipTensor 2.1.0 for ROCm 7.1.0

### Added

* Added large tensor lengths in benchmark YAML files.
* Added a new "-l" option to tests for redirecting logs to a file.

### Changed

* Replaced `permutation` with `elementwise` or `elementwise_permute` across folder names, file names, function names, and variable names.

### Resolved issues

* Fixed an issue where `hiptensor-test` files are not removed after uninstallation.
* Fixed memory leaks in the test code and cleared Valgrind leak reports.

## hipTensor 2.0.0 for ROCm 7.0.0

### Added

* Added element-wise binary operation support.
* Added element-wise trinary operation support.
* Added support for new GPU target gfx950.
* Added dynamic unary and binary operator support for element-wise operations and permutation.
* Added a CMake check for `f8` datatype availability.
* Added `hiptensorDestroyOperationDescriptor` to free all resources related to the provided descriptor.
* Added `hiptensorOperationDescriptorSetAttribute` to set attribute of a `hiptensorOperationDescriptor_t` object.
* Added `hiptensorOperationDescriptorGetAttribute` to retrieve an attribute of the provided `hiptensorOperationDescriptor_t` object.
* Added `hiptensorCreatePlanPreference` to allocate the `hiptensorPlanPreference_t` and enabled users to limit the applicable kernels for a given plan or operation.
* Added `hiptensorDestroyPlanPreference` to free all resources related to the provided preference.
* Added `hiptensorPlanPreferenceSetAttribute` to set attribute of a `hiptensorPlanPreference_t` object.
* Added `hiptensorPlanGetAttribute` to retrieve information about an already-created plan.
* Added `hiptensorEstimateWorkspaceSize` to determine the required workspaceSize for the given operation.
* Added `hiptensorCreatePlan` to allocate a `hiptensorPlan_t` object, select an appropriate kernel for a given operation and prepare a plan that encodes the execution.
* Added `hiptensorDestroyPlan` to free all resources related to the provided plan.

### Changed

* Removed architecture support for gfx940 and gfx941.
* Generalized opaque buffer now for any descriptor.
* Replaced `hipDataType` with `hiptensorDataType_t` for all supported types, for example, `HIP_R_32F` to `HIPTENSOR_R_32F`.
* Replaced `hiptensorComputeType_t` with `hiptensorComputeDescriptor_t` for all supported types.
* Replaced `hiptensorInitTensorDescriptor` with `hiptensorCreateTensorDescriptor`.
* Changed handle type and API usage from `*handle` to `handle`.
* Replaced `hiptensorContractionDescriptor_t` with `hipTensorOperationDescriptor_t`.
* Replaced `hiptensorInitContractionDescriptor` with `hiptensorCreateContraction`.
* Replaced `hiptensorContractionFind_t` with `hiptensorPlanPreference_t`.
* Replaced `hiptensorInitContractionFind` with `hiptensorCreatePlanPreference`.
* Replaced `hiptensorContractionGetWorkspaceSize` with `hiptensorEstimateWorkspaceSize`.
* Replaced `HIPTENSOR_WORKSPACE_RECOMMENDED` with `HIPTENSOR_WORKSPACE_DEFAULT`.
* Replaced `hiptensorContractionPlan_t` with `hiptensorPlan_t`.
* Replaced `hiptensorInitContractionPlan` with `hiptensorCreatePlan`.
* Replaced `hiptensorContraction` with `hiptensorContract`.
* Replaced `hiptensorPermutation` with `hiptensorPermute`.
* Replaced `hiptensorReduction` with `hiptensorReduce`.
* Replaced `hiptensorElementwiseBinary` with `hiptensorElementwiseBinaryExecute`.
* Replaced `hiptensorElementwiseTrinary` with `hiptensorElementwiseTrinaryExecute`.
* Removed function `hiptensorReductionGetWorkspaceSize`.

## hipTensor 1.5.0 for ROCm 6.4.0

### Added

* Added benchmarking suites for contraction, permutation, and reduction. YAML files are categorized into bench and validation folders for organization
* Added emulation test suites for contraction, permutation, and reduction
* Support has been added for changing the default data layout using the `HIPTENSOR_DEFAULT_STRIDES_COL_MAJOR` environment variable

### Changed

* Used `GPU_TARGETS` instead of `AMDGPU_TARGETS` in `cmakelists.txt`
* Binary sizes can be reduced on supported compilers by using the `--offload-compress` compiler flag

### Optimized

* Optimized the hyper-parameter selection algorithm for permutation

### Resolved issues

* For CMake bug workaround, set `CMAKE_NO_BUILTIN_CHRPATH` when `BUILD_OFFLOAD_COMPRESS` is unset

## hipTensor 1.4.0 for ROCm 6.3.0

### Added

* Added support for tensor reduction, including APIs, CPU reference, unit tests, and documentation

### Changed

* ASAN builds only support xnack+ targets.
* ASAN builds use `-mcmodel=large` to accommodate library sizes greater than 2GB.
* Updated the permute backend to accommodate changes to element-wise operations.
* Updated the actor-critic implementation.

### Optimized

* Split kernel instances to improve build times

### Resolved issues

* Fixed a bug in randomized tensor input data generation.
* Fixed the default strides calculation to be in column major order.
* Fixed a small memory leak by properly destroying HIP event objects in tests.
* Default strides calculations now follow column-major convention.
* Various documentation formatting updates and fixes.

## hipTensor 1.3.0 for ROCm 6.2.0

### Additions

* Added support for tensor permutation of ranks of 2, 3, 4, 5 and 6
* Added tests for tensor permutation of ranks of 2, 3, 4, 5 and 6
* Added support for tensor contraction of M6N6K6: M, N, K up to rank 6
* Added tests for tensor contraction of M6N6K6: M, N, K up to rank 6
* Added new test YAML parsing to support sequential parameters ordering

### Changes

* Documentation updates for installation, programmer's guide and API reference
* Prefer amd-llvm-devel package before system LLVM library
* Preferred compilers changed to CC=amdclang CXX=amdclang++
* Updated actor-critic selection for new contraction kernel additions

### Fixes

* Fixed LLVM parsing crash
* Fixed memory consumption issue in complex kernels
* Work-around implemented for compiler crash during debug build
* Allow random modes ordering for tensor contractions

## hipTensor 1.2.0 for ROCm 6.1.0

### Additions

* API support for permutation of rank 4 tensors: f16 and f32
* New datatype support in contractions of rank 4: f16, bf16, complex f32, complex f64
* Added scale and bilinear contraction samples and tests for new supported data types
* Added permutation samples and tests for f16, f32 types

### Fixes

* Fixed bug in contraction calculation with data type f32

## hipTensor 1.1.0 for ROCm 6.0.0

### Additions

* Architecture support for gfx940, gfx941, and gfx942
* Client tests configuration parameters now support YAML file input format

### Changes

* Doxygen now treats warnings as errors

### Fixes

* Client tests output redirections now behave accordingly
* Removed dependency static library deployment
* Security issues for documentation
* Compile issues in debug mode
* Corrected soft link for ROCm deployment

## hipTensor 1.0.0 for ROCm 5.7.0

### Additions

* Initial prototype enablement of hipTensor library that supports tensor operations
* Kernel selection support for Default and Actor-Critic algorithms
* API support for:
  * Definition and contraction of rank 4 tensors
  * Contextual logging and output redirection
  * Kernel selection caching
* Data type support for f32 and f64
* Architecture support for gfx908 and gfx90a
