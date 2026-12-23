# Changelog for hipBLASLt

Full documentation for hipBLASLt is available at [rocm.docs.amd.com/projects/hipBLASLt](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/index.html).

## hipBLASLt 1.5.1

### Added

* `hipblaslt-bench --partitions N --split_dim M|N|B`, which runs `testing_matmul` through the
  experimental `PartitionedGemm` (see Experimental) with the same data, reference and verification,
  and `samples/31_hipblaslt_gemm_partitioned_ext`.
* Fused Swish/SiLU GEMM with auxiliary pre-activation output, with or without bias, enabled by `HIPBLASLT_EPILOGUE_SWISH_AUX_EXT` and `HIPBLASLT_EPILOGUE_SWISH_AUX_BIAS_EXT`.
* Added `GemmInstance::setStreamKTileSchedulingMode()` to select Hybrid scheduling.
* Device scalar alpha on gfx1250 through
  `HIPBLASLT_POINTER_MODE_ALPHA_DEVICE_SCALAR_BETA_HOST_EXT`, Extension API
  `GemmInputs::setScaleAlphaScalar()` / `getScaleAlphaScalar()`, and
  `hipblaslt-bench --device_scalar_alpha`. Alpha points to one FP32 value in
  device memory and beta remains on the host. The descriptor mode requires
  `scaleType = HIP_R_32F`; algorithm selection requires a scalar-alpha-capable kernel.
* FP64 and FP32 GEMM emulation with INT8 fixed-point arithmetic (Ozaki Scheme II) on supported devices. Request it with the `HIPBLAS_COMPUTE_64F_EMULATED_FIXEDPOINT` or `HIPBLAS_COMPUTE_32F_EMULATED_FIXEDPOINT` compute type, or set `HIPBLAS_EMULATE_DOUBLE_PRECISION=1` or `HIPBLAS_EMULATE_SINGLE_PRECISION=1` for the plain `HIPBLAS_COMPUTE_64F`/`HIPBLAS_COMPUTE_32F` compute types. New API: the `hipblasLtEmulationDesc_t` descriptor with `hipblasLtEmulationDescCreate`, `hipblasLtEmulationDescDestroy`, `hipblasLtEmulationDescSetAttribute` and `hipblasLtEmulationDescGetAttribute`; the `HIPBLASLT_MATMUL_DESC_EMULATION_DESCRIPTOR` matmul attribute; and `hipblasLtEmulationWorkspaceSize`, which returns the workspace that emulation needs. The emulated compute types and `hipblasEmulationStrategy_t` require hipblas-common 1.5.0 or later; `HIPBLASLT_HAS_HIPBLAS_EMULATION_TYPES` is 1 when they are available. Against an older hipblas-common, emulation is still available through the environment variables, and the strategy attribute takes a plain `int32_t`.
* `HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_128_4_EXT` scale mode (`1018`, `--scaleA`/`--scaleB` in `hipblaslt-bench`) and `HIPBLASLT_ORDER_COL256_R128_EXT` matrix order (`104`) for MXFP6 (`HIP_R_6F_E2M3`, `HIP_R_6F_E3M2`) GEMMs whose A, and optionally B, is pre-tiled and whose E8M0 scales are shuffled in tiles of 128 rows by 4 K blocks. Both scale modes are set together with the order on A, with `opA = T` and `opB = N`; B uses the same order or `HIPBLASLT_ORDER_COL`.
* rocKE MXFP6 GEMM kernels for that scale mode and order, registered for gfx950 PCI chip IDs `0x75a0` and `0x75a3`: E2M3 and E3M2, TN, `m = n = 4096` with `K = 65536` or `131584`, bf16 C and D, alpha `1` and beta `0`; with B in `HIPBLASLT_ORDER_COL`, E2M3 at `K = 65536` only. `hipblasLtMatmulAlgoGetHeuristic` does not return them; the extension API's heuristic does, and `hipblasLtMatmul` runs the algo it returns.
* `HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_UE8M0_EXT` scale mode (`1019`, `--scaleA`/`--scaleB` in `hipblaslt-bench`), with one E8M0 scale per 128 elements along K, and gfx1250 GEMMs for it: FP8 E4M3 A and B with a BF16 D, `opA = T` and `opB = N`, the mode set on both A and B, and K a multiple of 128.
* `A2AGemm` mode for the `FusedA2A` TensileLite problem-type parameter (bf16 B): gathers B's K shards from the peers inside the GEMM kernel, and the `A2ASubRounds` solution parameter (`1`, `2` or `4`) splits each shard into sub-rounds. The `A2APeerGroups` solution parameter (`0`-`7`) caps the number of peer groups that start on different shards; `0` forms ceil(count / ceil(count / (W−1))) groups for a batch of `count` token blocks and world size `W`, and `1` starts every token block on the same shard.
* Fused all-to-all prologue: `hipblasLtExperimentalFusionAddPrologue` with `HIPBLASLT_EXPERIMENTAL_FUSEABLE_PROLOGUE_A2A_PREFIX`, attached through `HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_PROLOGUE`, gathers B across the registered ranks before the GEMM (`FusedA2A: A2AGemm`), with the peer-B and staging-buffer attributes `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_PEER_B_PTRS` and `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_BUFFER`; tuned for gfx950 bf16. `hipblaslt-bench-a2a` gains `--a2a_mode a2a-gemm`.
* `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_STAGING_KEEP` on the fused all-to-all prologue: the call also writes this rank's own block into the staging buffer, which then holds the whole gathered B, `N` rows of `K` with `k` contiguous, for reuse after the call, for example by a weight-gradient GEMM. `hipblaslt-bench-a2a` gains `--a2a_staging_keep`.
* `FusedA2A: GemmA2A` TensileLite kernels for gfx1250. `hipblasLtExperimentalSetDeviceComm_v2` takes each rank's `hipblasLtExperimentalPeerRelation_t` (`HIPBLASLT_EXPERIMENTAL_PEER_SELF`, `HIPBLASLT_EXPERIMENTAL_PEER_SAME_CARD` or `HIPBLASLT_EXPERIMENTAL_PEER_SAME_NODE`); on gfx1250, the `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES` entry of a `SELF` or `SAME_CARD` rank is not used and may be left empty.
* `FusedA2A: A2AGemm` TensileLite kernels for gfx1250, with TDM loads, `A2ASubRounds` 1, workgroup clusters (`ClusterDim`), `PrefetchGL2`, `HalfPLR` and `TDMIterateMode`. On gfx1250, an `A2AGemm` prologue may leave the `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_SDMA_QUEUES` entries of other ranks empty as long as one of them is complete; the copies to those ranks then go on another rank's queue.
* `HIPBLASLT_TUNING_MODE=tune` for the runtime tuning cache. With `HIPBLASLT_TUNING_CACHE_PATH=<file>`, the library benchmarks candidate kernels for an unseen problem at its first `hipblasLtMatmul`, records the winner in the file, and replays it afterwards. `tune` measures candidates the way `hipblaslt-bench` does (warm-up and timed launches over rotating buffers, with an instruction-cache flush), serialises tuning within a process, and bounds each shape's search to five minutes by default (`HIPBLASLT_TUNING_BUDGET_MS_PER_SHAPE`). A search the budget stops records its best candidate as incomplete, which is never slower than the untuned kernel because that kernel is measured first, and tune mode revisits it when a later run can finish or widen the search. Tune mode reports each tuned shape's start and result without needing a log level, and a process in a secure execution context ignores every tuning variable.
* High-Density Mesh selection is enabled by default and takes priority over the other selection libraries (for example, Origami prediction). When several algorithms are requested, the mesh supplies at most one kernel and the next library fills the rest. Set `TENSILE_USE_MESHBASED=0` to select kernels as if no mesh library existed.
* `MeshRegions` key for High-Density Mesh (`LibraryType: MeshBased`) logic files: a list of boxes of inclusive M, N, K, and batch bounds. Outside every box the mesh is inactive and selection falls through to the next library. Without `MeshRegions`, the mesh remains eligible at every size.
* w4a16 GEMM support on gfx1150: the w4a16 scale modes (`HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT` through `HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_ZP_EXT`) now have kernels for bf16 and fp16 activations, both int4 encodings, and group sizes 32, 64, and 128.
* `HIPBLASLT_MATMUL_DESC_EXPERIMENTAL_RESERVED` (`0x40000000`) in `hipblasLtMatmulDescAttributes_t`. It is not an attribute, and `hipblasLtMatmulDescSetAttribute` rejects it. It reserves the range of experimental matmul attributes, so that in C++ they are valid values of the enum, which converting them to was undefined behavior before. The enum's size and underlying type are unchanged.
* The `TilesK` grid term and the `TilesKPartials` workspace type for custom kernels' `custom.config`, for kernels that split K over workgroups and sum the splits themselves. `TilesK` launches `ceil(K / macrotile[2])` workgroups along its grid dimension, and `TilesKPartials` reserves `workspaceSizePerElemC` bytes per element of one macrotile per workgroup, which hipBLASLt reports as the algorithm's workspace size. Such a kernel's `AddressSynchronizer` gets its stream's 32,768-int block of the Stream-K flag table rather than the GSU Synchronizer that every stream on the handle shares, and `HIPBLASLT_CHECK_SYNCHRONIZER` now scans that whole block rather than its first 2,048 ints.
* `hipblaslt_ext::getUidFromAlgo`, which returns the SolutionUID of an algo (0 when it has none, such as a JIT kernel), and the `--Solution UID:` line that `hipblaslt-bench --print_kernel_info` prints for each solution.
* `hipblaslt-bench --icache_rotate N` and the `HIPBLASLT_ICACHE_ROTATE_COPIES` environment variable: the library loads every code object N additional times (1 to 1024) and runs each kernel launch from the next copy, preventing kernel launches from finding their code in the instruction cache, as happens when a workload runs other kernels between GEMMs. Unlike `--flush`, no kernel runs between the GEMM launches. Each additional copy consumes device memory for every code object loaded.
* `hipblaslt_ext::getAlgosFromUid`, which returns the algos of a list of SolutionUIDs, the inverse of `getUidFromAlgo`. A UID the library does not know has no result and makes the call return `HIPBLAS_STATUS_INVALID_VALUE`; the results for the UIDs that were found are still returned. When no UID map is loaded, the call returns `HIPBLAS_STATUS_NOT_SUPPORTED`, and with a handle on a device of another architecture than the first device the process initialized, it returns `HIPBLAS_STATUS_ARCH_MISMATCH`.
* The algos that `hipblasLtMatmulAlgoGetHeuristic`, `getAllAlgos`, `getAlgosFromIndex` and `getAlgosFromUid` return store their solution's SolutionUID in bytes 8-15, which were reserved, and set bit 1 of byte 4 to say so. `getUidFromAlgo` returns the stored UID without a lookup, and looks the UID up from the solution index only for an algo that stores none. Bytes 0-3 still hold the solution index, which is what the library runs, and `sizeof(hipblasLtMatmulAlgo_t)` is unchanged.
* `hipblaslt-bench --algo_method uid --solution_uid <UID>`, which runs the solution with a given `0u` base62 SolutionUID, and `--solution_uid 0` to search every solution that has a UID, as `--solution_index -1` does. The bench warns when `--solution_uid` or `--solution_index` is given with an `--algo_method` that does not read it, and rejects either, or `--algo_method uid` or `index`, with `--yaml` or `--data`, whose file supplies the arguments. `solution_uid` is also a field of the client YAML test data and takes the same text. The field changes the layout of `.data` files, so regenerate them from their YAML.
* `samples/06_hipblaslt_gemm_get_algo_by_uid_ext`, which saves the SolutionUID of a heuristic result with `getUidFromAlgo` and finds the solution again with `getAlgosFromUid`.
* Cross-file solutions in TensileLite logic files: a `Solutions` entry with only a `SolutionIndex` and an `ExternalUID` runs the solution of another logic file of the same architecture whose stored `SolutionUID` it names, without building that kernel again. `TensileCreateLibrary` resolves these stubs after it has settled every SolutionUID and fails when one cannot be used (see `docs/solution-uid.md`). A build for some variants of an architecture keeps the solutions its stubs name from the variants it drops, without their rows. `tensilelite-client` runs a stub's target as hipBLASLt does, also when the target's file is for other hardware such as another CU count. Logic files without stubs build as before.

### Experimental

* Experimental API tier in the new `hipblaslt/hipblaslt-experimental.h` header. The header is installed but not included by `hipblaslt.h`, and declares nothing unless the consumer defines the ROCm-wide `ROCM_ENABLE_EXPERIMENTAL_APIS` switch. Each feature defines a revision macro, `HIPBLASLT_EXPERIMENTAL_<FEATURE>`, and `hipblasLtExperimentalGetFeatureRevision` returns the loaded library's revision of a feature (0 if absent), so consumers can fall back on a mismatch. Reserves `HIPBLASLT_EXPERIMENTAL_ENUM_BIT` for experimental values of stable enums; experimental enumerator values are never reused. Experimental APIs can change or be removed in any ROCm release.
* Experimental API lifecycle enforcement: each feature is registered in `library/experimental/features.cmake` with a deadline of four ROCm releases, and configure fails once a feature is past it; `tools/scripts/check_experimental_api.py` fails a PR that changes a function, type or enumerator in place, or breaks a feature or its contract tests without bumping that feature's revision.
* CMake target `roc::hipblaslt_experimental`: `roc::hipblaslt` plus `ROCM_ENABLE_EXPERIMENTAL_APIS=1`, exported with the hipBLASLt package but not listed in `hipblaslt_LIBRARIES`.
* `check_experimental_api.py` checks C++ features: functions and methods are compared by scope, name and parameter types, so a new method or overload is an addition, a removed one needs a revision bump, and a changed return type, default argument or qualifier is never allowed. A class's bases, data members and virtual functions are its layout, which never changes under the same name. Scoped enums follow the enumerator rules, and templates are rejected. Contract headers (`contract_<feature>*.hpp`) count as contract tests.
* Experimental feature PARTITIONED_GEMM, revision 2, in `hipblaslt/hipblaslt-experimental-partitioned-gemm.h` (C++ only): `hipblaslt_experimental::PartitionedGemm` runs one GEMM as slices on the devices of a partitioned GPU (for example, a device in DPX mode) or on separate GPUs that can reach each other's memory, with one handle, stream, and workspace per partition, `hipblaslt_experimental::SplitDim::M`, `N` or `Batch`, and one pointer per partition for each matrix (the same pointer shares a matrix, different pointers replicate it). It is supported on gfx1250 only; elsewhere `setProblem` returns `HIPBLAS_STATUS_NOT_SUPPORTED`. hipBLASLt allocates and copies nothing and does not enable peer access: every partition's slices must be accessible from its device, otherwise the run faults like any GEMM given an inaccessible pointer. The device user arguments overloads return `HIPBLAS_STATUS_NOT_SUPPORTED`. Contract tests: `pre_checkin_partitioned_gemm_contract` in `hipblaslt-test`.
* PARTITIONED_GEMM (still revision 2; the change is an addition): a `PartitionedGemm::setProblem` overload that takes a `hipblaslt_ext::GemmEpilogue` supports the epilogue (activation, bias, aux, bias gradients), the scale inputs (scaleA/B/C/D, scaleAlphaVec, scaleAlphaScalar), `amaxD` (one per partition: the amax of its slice, the caller takes the largest) and MX block-scaled and fp4/fp6 types, with each tensor sliced like the matrices. Combinations that cannot be sliced return `HIPBLAS_STATUS_NOT_SUPPORTED` with a logged reason (see the header). `hipblaslt-bench --partitions` runs these cases too.
* Experimental feature GEMM_A2A, revision 3, in `hipblaslt/hipblaslt-experimental-gemm-a2a.h` (C API): the fused GEMM + all-to-all epilogue and prologue, which `hipblaslt.h` declared only in builds with `HIPBLASLT_ENABLE_GEMM_A2A_FUSION`. Every build now compiles in the API and the fused kernels. Code written against the old declarations must move to the experimental names: functions and types take the `hipblasLtExperimental` prefix (for example `hipblasLtExperimentalFusionCreate`, `hipblasLtExperimentalSetDeviceComm_v2` and `hipblasLtExperimentalSdmaQueue_t`), and constants and enumerators the `HIPBLASLT_EXPERIMENTAL_` prefix (for example `HIPBLASLT_EXPERIMENTAL_MATMUL_DESC_FUSED_EPILOGUE` and `HIPBLASLT_EXPERIMENTAL_FUSION_A2A_EXTENT`). Every enumerator has a new value, and the two matmul descriptor attributes are experimental values of `hipblasLtMatmulDescAttributes_t`. Contract tests: `pre_checkin_gemm_a2a_contract*` in `hipblaslt-test`.
* In builds with `HIPBLASLT_ENABLE_LOCAL_KERNELS`, a kernel registered with `hipblasLtLocalKernelRegister` keeps the SolutionUID its payload's library file gives it, unless the UID already names a solution of the shipped library or a kernel registered earlier, in which case it keeps none. Its algos store the UID, and `getUidFromAlgo` and `getAlgosFromUid` report and find it. With `HIPBLASLT_LOCAL_KERNEL_LIBRARY`, "earlier" is across all processes: a payload is registered after what other processes saved before it, so every process that loads the library gives a UID to the same kernel. A process that cannot load an earlier saved payload, or cannot read the library back, registers the payloads after it without UIDs, and one that finds the library's journal replaced takes the UIDs back from the kernels it registered before. A payload copied from the shipped library keeps no UIDs.
* GEMM_A2A (still revision 3; the change is an addition): `HIPBLASLT_EXPERIMENTAL_A2A_COMPLETION_DEFERRED` for the epilogue, a completion mode in which the kernel may retire before this rank's receive buffer is full, and `hipblasLtExperimentalDeviceCommWait`, which the caller calls once per deferred matmul to wait for it in stream order. `HIPBLASLT_EXPERIMENTAL_ENUM_HIGH_WATER` is 20. `hipblaslt-bench-a2a --a2a_completion` selects the mode.

### Changed

* The `hipblaslt-bench` command that hipBLASLt logs (`HIPBLASLT_LOG_MASK` bit 5) selects the solution with `--algo_method uid --solution_uid <UID>`; a solution without a UID, such as a JIT or locally registered kernel, is still logged with `--algo_method index --solution_index`. The UID logged is the one the algo stores; only an algo that stores none has it looked up. The profile and extended profile log lines of a TensileLite solution add a `solution_uid` field next to `solution_index`, except when the bench line names the index; an extended profile line with a `solution_uid` also has `algo_method: 3`. rocRoller log lines are unchanged.
* Tuning files written by `hipblaslt-bench` and the online tuner have a `solution_uid` column. Replay looks the UID up first, so a row keeps its solution after a library rebuild moves the solution index, as long as that solution still has the recorded kernel name; a row without a UID, with one the library does not know, or whose UID names a solution with another name, is validated by index and kernel name as before. A row without a kernel name is replayed by index, and by its UID only when the index names no solution. Legacy rows that record the running device's `gcnArchName` and `CUs` are tried before rows tuned on another device. An empty `solution_uid` cell, also the last cell of a row, means no UID; a cell that is not a UID makes the row invalid, and the load logs how many rows it dropped for that.
* The `FusedGemmA2A` TensileLite problem-type parameter and solution predicate are now `FusedA2A` (`Disabled`, `GemmA2A` or `A2AGemm`), and the `tensilelite-client` option `--fused-gemm-a2a=1` is now `--fused-a2a=GemmA2A`. Device libraries and client configuration files from before this change must be regenerated.
* `tensilelite-client` now moves each remote peer's SDMA queue off KFD's recommended engine by default (`--fused-a2a-sdma-rotate`, default `-1`), in both fused modes. Remote peer queues need an even xGMI SDMA engine from KFD, and a nonzero rotation also needs 14 xGMI SDMA engines; on other nodes pass `--fused-a2a-sdma-rotate=0`.
* The value of the `GemmA2AShape` solution predicate is now `[MacroTile0, pitch bits, width bits]` instead of `MacroTile0`: the size limits of a `FusedA2A: GemmA2A` solution follow the SDMA copy command of its architecture. Device libraries with such solutions from before this change must be regenerated.
* `hipblaslt.h` no longer includes `<regex>`, which none of the hipBLASLt headers use. Code that uses `std::regex` must include `<regex>` itself.
* `TensileCreateLibrary` writes `MatchTable.yaml` (unless run with `--no-generate-solution-table`) keyed by SolutionUID (`0u` base62 text) instead of by solution index, with the same `[logic YAML path, SolutionIndex]` value. A UID that names different logic in different architectures is left out of the table with a warning. A build split by architecture, such as `gfx1250;gfx1250-strict`, merges the table of each part after all parts succeed. Geko, `find_exact.py` and `ExperimentalLibrary` select solutions by UID, QuickTune records the UID, and `tensile_config_generator.py` parses `--solution_uid` as well as `--solution_index`: `ExperimentalLibrary bench` takes `--solution-uid` instead of `--solution-index`, `ExperimentalLibrary find-index` runs the bench with `--print_kernel_info`, `find_exact.py` takes `AlgoMethod: uid` with `SolutionUid`, and Geko benchmarks its second search stage with `--algo_method uid`. QuickTune reads latency from the `us` column by name and the solution from the labeled lines of the bench output, not from fixed positions. `find_exact.py`'s `UpdateGrid` reads the grid point and the UID the heuristic selected from one `TENSILE_DB` line, `Solution UID selected: <decimal UID> at <m>, <n>, <b>, <k>`, which TensileLite now prints on the distance-table and `GridBased` lookups.
* Columns that hold a SolutionUID are named for it: Geko's `solutionIdx` columns are now `solutionUid` (`solutionUid_reference` and `solutionUid_tuned` in its comparisons), and QuickTune adds `baseline_solution_uid` and `tuned_solution_uid` next to `baseline_solution_idx` and `tuned_solution_idx`, which keep the solution index of the build. Scripts that read Geko's old names must be updated.
* Breaking change: inputs that name solutions by index are rejected instead of read, because an index names another solution in another build. Regenerate them as follows. A `MatchTable.yaml` keyed by solution index: build the library again with this `TensileCreateLibrary`. A `find_exact.py` config with `AlgoMethod: index`: use `AlgoMethod: uid` with `SolutionUid`, taking the UID from the `--Solution UID:` line of `hipblaslt-bench --print_kernel_info`. Geko results with `solutionIdx` columns (search CSVs, `winners.csv`, bench `.out` files without UID lines): run the search again. Geko deletes saved search results that record no UID and benchmarks their GEMMs again, and benchmarks a cached `.out` file again when it records no UID. A QuickTune `tuning_result.csv` without `*_solution_uid` columns: run QuickTune again.

### Removed

* The `HIPBLASLT_ENABLE_GEMM_A2A_FUSION` CMake option, and the `hipblaslt/hipblaslt-opt-in-features.h` header with its `HIPBLASLT_HAS_GEMM_A2A_FUSION` macro: GEMM+A2A is always built and is declared in the experimental API (see Experimental). TensileCreateLibrary's `--enable-gemm-a2a-fusion` option is removed too, because fused logic files are always built. `hipblaslt-bench-a2a` and the multi-process GEMM+A2A tests, which need `hsakmt` to create SDMA queues, build with the client option `HIPBLASLT_ENABLE_A2A_SDMA_CLIENTS` (`invoke build --a2a-sdma-clients`); `invoke build --gemm-a2a-fusion` is a deprecated alias for it.

### Changed

* Public functions whose C++ exceptions reach the shared exception handler now log
  the function name and exception message at `HIPBLASLT_LOG_LEVEL=1` (error).
  The returned status is unchanged.
* In a build without rocRoller (`HIPBLASLT_ENABLE_ROCROLLER=OFF`), a GEMM that hipBLASLt routes to rocRoller now runs the checked-in kernel for the configuration the rocRoller build would pick, or gets no algorithm. Previously it could run the kernel of a lower-ranked configuration or, through the `hipblaslt_ext` API, a TensileLite kernel. This applies to `hipblasLtMatmul`, `hipblasLtMatmulAlgoGetHeuristic` and the `hipblaslt_ext` API.
  A rocRoller Stream-K launch is rejected with `HIPBLAS_STATUS_INVALID_VALUE` only when uniform summation order is on and its grid does not divide the output tiles. Otherwise that kernel runs, and no other kernel is substituted for a rejected one.
  A routed GEMM with bias, or with `batch_count` other than 1, returns `HIPBLAS_STATUS_INVALID_VALUE`, including from the `hipblaslt_ext` heuristic. With `HIPBLASLT_USE_ROCROLLER` set so that its first character is `1`, every GEMM is routed, and one that has no checked-in kernel gets no algorithm.
  Tuning files, cache replay and adaptive re-selection are not consulted for a routed GEMM, so they cannot replace the checked-in kernel with a TensileLite one. An algorithm the caller supplies must be one of those rocRoller kernels; any other index returns `HIPBLAS_STATUS_INVALID_VALUE`.

### Optimized

* Grouped `hipblasLtMatmul` (layouts from `hipblasLtGroupedMatrixLayoutCreate`) runs in a single kernel launch when the selected gfx942 or gfx950 kernel supports it: the GEMM kernel reads the per-group size, pointer, and scalar arrays itself, instead of a kernel first packing one record per group into the workspace. This saves about 3 µs per call and brings the C API within 2.6% of `hipblaslt_ext::GroupedGemm` (geometric mean over 147 gfx950 cases). Arrays that are not 4-byte aligned, and uniform sizes or leading dimensions above `INT32_MAX`, are still packed. `HIPBLASLT_GROUPED_NATIVE_ARGS=0` packs records for every call.
* Improved w4a16 GEMM performance on gfx1151 with Stream-K kernels for prefill and dedicated kernels for 1 to 5 tokens, selected by Origami. For best performance on gfx1150 and gfx1151, pad every row of A, B, C, and D to an odd multiple of 128 bytes and pass a workspace of at least 8 MiB.
* Improved gfx950 performance of skinny BF16 and FP16 TN GEMMs with one to five tokens and a bias vector of D's type (`F.linear` with a bias) by adding a bias epilogue to the vLLM wave-split-K custom kernels and routing them there.
* Improved gfx950 performance of skinny FP8 TN GEMMs with one to four tokens, scalar or no A and B scales, BF16 or FP16 output and no bias or a bias of the output type (`torch._scaled_mm` with per-tensor scales) by routing them to vLLM's wave-split-K FP8 custom kernels.
* Improved gfx950 performance of skinny BF16 and FP16 TN GEMMs with 10 to 128 tokens, m up to 2048 and K from 513 to 16384 (decode MoE routers, MLA `kv_a_proj` and tensor-parallel slices of projections), with no bias or a bias of the output type, by routing them to vLLM's split-K custom kernels (wvSplitKrc). These take up to 3 MiB of the caller's workspace; with less, hipBLASLt uses its previous kernels.
* Improved gfx1201 performance of skinny TN GEMMs on devices that report 32 CUs (Radeon RX 9070 XT, Radeon AI PRO R9700): BF16 and FP16 with one to five tokens, and FP8 with scalar or no A and B scales, BF16 or FP16 output and one to four tokens, each with no bias or a bias of the output type, by routing them to vLLM's wave-split-K custom kernels.
* Improved gfx1200 performance of skinny TN GEMMs on devices that report 16 CUs (Radeon RX 9060 XT): BF16 and FP16 with one to five tokens, and FP8 with scalar or no A and B scales, BF16 or FP16 output and one to four tokens, each with no bias or a bias of the output type, by routing them to vLLM's wave-split-K custom kernels.

### Changed

* `HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` and the `hipblasLtMatmul` workspace size are no longer clamped to `UINT32_MAX` (4 GiB - 1), because FP64/FP32 emulation can need a larger workspace. The preference now reads back the value that was set, and `hipblasLtMatmulAlgoGetHeuristic` can report a `workspaceSize` above 4 GiB for an emulated matmul. Native kernels, which address the workspace with 32-bit offsets, still use at most `UINT32_MAX` bytes of it. Grouped GEMM and the extension API (`setMaxWorkspaceBytes`) still clamp to `UINT32_MAX`. This partly reverts the clamping introduced in 1.5.0.

### Resolved issues

* Fixed C++ GEMMs losing descriptor scheduling settings and the benchmark ignoring C++ scheduling options.
* Fixed `hipblaslt-bench` and `hipblaslt-test` rejecting a compute-input type override for A alone and accepting an unsupported override for B alone.
* `hipblasLtMatmul` with a null algo failed for a problem that `hipblasLtMatmulAlgoGetHeuristic` finds an algorithm for, when no ranked library row covers the problem: for example, FP32 with A and B transposed on gfx1151, whose libraries for that case select by exact size only. The null-algo path now tops up with the same size-independent algorithms as the heuristic.
* `hipblasLtMatmul` with a null algo returned `HIPBLAS_STATUS_INTERNAL_ERROR` when no algorithm supports the problem. It now returns `HIPBLAS_STATUS_NOT_SUPPORTED`, and logs the problem with `HIPBLASLT_LOG_LEVEL` set to 1 (error) or higher. Block-scaled problems that rocRoller generates kernels for still return `HIPBLAS_STATUS_INTERNAL_ERROR`, because rocRoller reports a failed kernel generation the same way as no algorithm.
* Fixed `hipblasLtMatmulAlgoGetHeuristic` crashing when `heuristicResultsArray` is NULL. It now returns `HIPBLAS_STATUS_INVALID_VALUE`. `hipblasLtMatmulAlgoGetHeuristic` and `hipblasLtMatmul` also return `HIPBLAS_STATUS_INVALID_VALUE` instead of `HIPBLAS_STATUS_NOT_INITIALIZED` for a NULL matmul descriptor, matrix layout, preference, or `returnAlgoCount`. A NULL handle still returns `HIPBLAS_STATUS_NOT_INITIALIZED`.
* Fixed `hipblasLtMatmul` and `hipblaslt_ext::Gemm::initialize` accepting an algo for a grouped GEMM solution, and `hipblaslt_ext::GroupedGemm::initialize` accepting one for a non-grouped solution. They now return `HIPBLAS_STATUS_INVALID_VALUE`.
* Fixed `hipblaslt_ext::GroupedGemm::initialize` with `useUserArgs = false` accepting an algo for a hand-written kernel (gfx942 only) whose problem predicates a GEMM of the group fails. It now returns `HIPBLAS_STATUS_INVALID_VALUE`, as `hipblaslt_ext::Gemm::initialize` does. With `useUserArgs = true` the sizes come from device memory and are not checked.
* Fixed `hipblasLtMatrixLayoutSetAttribute` accepting a `HIPBLASLT_MATRIX_LAYOUT_BATCH_MODE` value that is not a `hipblasLtBatchMode_t`. A matmul with such a layout ran its main kernel in strided mode, but the GSU output-conversion kernel read C and D as pointer arrays. It now returns `HIPBLAS_STATUS_INVALID_VALUE`.
* Fixed the extension API examples that passed `stream` as the `useUserArgs` argument of `initialize`, and the device user arguments examples that ran with an undefined buffer.
* Fixed `hipblaslt.h`, `hipblaslt-ext-op.h`, and `hipblaslt-local-kernel.h` failing to compile in a C translation unit. The C++ standard library includes, the default member initializers in `hipblasLtMatmulHeuristicResult_t`, the `static_cast` in the `*_INVALID` macros, and the C++-only `hipblaslt_e8.h` and `hipblaslt_e5m3.h` types now apply only to C++. In C, the `HIP_R_*_EXT` type ids are enumeration constants, so two C files that include the headers no longer fail to link with duplicate symbols. C++ consumers see no change.
* gfx1200 and gfx1201 GEMM kernels, and the amax, layer norm and softmax extension-op kernels, now include the `s_wait_alu` instructions these GPUs require, as LLVM does for compiled code. Once a vector instruction has read a scalar register, a later write to that register needs a wait before the next read, or the read can return the old value. Small GEMMs can run 1-4% slower.
* Fixed a user split-K override (for example `GemmTuning` split-K above 1) on the gfx950 skinny TN custom kernels writing D to the workspace instead of D. Their solutions now refuse split-K and WGM overrides, which the kernels do not take.
* Fixed `hipblasLtMatmul` accepting a negative leading dimension, and the `hipblaslt_ext` `Gemm` and `GroupedGemm` `setProblem` functions accepting a negative M, N, K or leading dimension. The GPU kernels received these as 32-bit unsigned values near 4 billion. Calls with a negative leading dimension, which used to be accepted, now return `HIPBLAS_STATUS_INVALID_VALUE`, and so do the extension API calls with a negative M, N or K. Grouped layouts (`HIPBLASLT_BATCH_MODE_GROUPED`) with a negative uniform leading dimension are refused the same way, in `hipblasLtMatmul` and `hipblasLtMatmulAlgoGetHeuristic`. For a non-grouped layout with a negative leading dimension, `hipblasLtMatmulAlgoGetHeuristic` returns `HIPBLAS_STATUS_SUCCESS` with no algorithms.
* Fixed grouped `hipblasLtMatmul` (layouts with `HIPBLASLT_BATCH_MODE_GROUPED`) passing a size or leading dimension of 2^32 or more, or a negative per-group one, to the GPU kernels, which received it as a 32-bit unsigned value and read and wrote the wrong memory. A uniform rows, columns or leading dimension, used when the per-group array is NULL, of 2^32 or more now makes `hipblasLtMatmul` and `hipblasLtMatmulAlgoGetHeuristic` return `HIPBLAS_STATUS_INVALID_VALUE`. For the same non-grouped value, `hipblasLtMatmulAlgoGetHeuristic` returns `HIPBLAS_STATUS_SUCCESS` with no algorithms. Per-group arrays are read on the GPU, so `hipblasLtMatmul` skips a group whose M, N, K or leading dimension there is negative or 2^32 or more: that group's D is not written, and the call returns `HIPBLAS_STATUS_SUCCESS`.
* Fixed QuickTune reporting `PARSE_ERROR` for every GEMM since `hipblaslt-bench` began printing the `--Solution UID:` line, which moved the lines its fixed positions read.
* Fixed `find_exact.py` writing a solution with its source's SolutionUID, which duplicated the UID when the exact or grid logic file was built next to its source, and changing the first copy of a solution it writes again with another `GlobalSplitU`. Each written solution now gets a new UID.
* Fixed `find_exact.py` `UpdateGrid` timing the heuristic's solution for both grid runs when the recorded bench line used `--algo_method all`; the runs now use `--algo_method uid`.

### Upcoming changes

* `hipblaslt_ext::getIndexFromAlgo` and `hipblaslt_ext::getAlgosFromIndex(std::vector<int>&)` will be deprecated in the next release. A solution index is specific to one build of the library; use `getUidFromAlgo` and `getAlgosFromUid`, whose SolutionUID stays the same across builds.
* PyTorch TunableOp stores the `solution_index` of each tuned GEMM and selects the solution again by that index, which names another solution in another build of the library. That path is deprecated in the next release with the index APIs above; for a TensileLite solution, the hipBLASLt bench and profile logs and tuning files now also record the `solution_uid`, which selects the same solution across builds.

## hipBLASLt 1.5.0 for ROCm 10.2.0

### Added

* `HIPBLASLT_CHECK_SYNCHRONIZER` environment variable: opt-in post-launch
  dirty-buffer check for the handle's inter-workgroup flag buffers, which their
  kernels must leave at zero (`1`, `on` or `true` to enable; anything else
  disables). It scans the whole `Synchronizer` buffer used by GSU
  MultipleBufferSingleKernel and amaxD, and the Stream-K flag block bound to the
  launch's stream. Covers `rocblaslt_matmul_impl` only. Unlike
  `HIPBLASLT_CHECK_NUMERICS`, each covered call pays a stream sync and a
  device-to-host copy, so this is single-threaded debugging use only, not for
  concurrent-stream workloads.
* Opt-in runtime tuning cache, off by default. `HIPBLASLT_TUNING_MODE=cache` with `HIPBLASLT_TUNING_CACHE_PATH=<file>` replays a tuning file, validating each entry as `HIPBLASLT_TUNING_OVERRIDE_FILE` does. Unlike the override file, it also serves `hipblasLtMatmul` calls that pass no `algo`, and it reports what it loaded and a closing summary of how many problems it served without needing a log level. An explicit `algo` always launches as given. With a tuning mode set, `HIPBLASLT_TUNING_OVERRIDE_FILE` is ignored. A process in a secure execution context ignores both variables.
* `TENSILELITE_EMIT_OCCUPANCY_PROBE` CMake option and `invoke build --emit-occupancy-probe` (off by default) to emit a CU-occupancy probe into gfx950 Stream-K Hybrid kernels, needed by `HIPBLASLT_ADAPTIVE_SM_COUNT`.
* Adaptive `sm_count_target` mode, off by default. With `HIPBLASLT_ADAPTIVE_SM_COUNT=1`, `hipblasLtMatmul` periodically measures the CUs available to a stream with the occupancy probe and uses the count as an implicit `sm_count_target`; `HIPBLASLT_ADAPTIVE_SM_COUNT_*` variables tune or force it. In this mode the top heuristic result reports `workspaceSize = min(MAX_WORKSPACE_BYTES, max(required, 128 MiB))`, and `hipblaslt-bench`, `hipblaslt-sequence`, and `hipblaslt-api-overhead` refuse to time unless `HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE` is set.
* In adaptive `sm_count_target` mode, `hipblasLtMatmul` re-selects the top heuristic result at launch when the adaptive hint differs from the one it was ranked under and the new solution fits the workspace. A result from `HIPBLASLT_TUNING_OVERRIDE_FILE` or the tuning cache, or a launch on a capturing stream, is never re-selected.
* Row-major (`HIPBLASLT_ORDER_ROW`) A and B layouts in `hipblasLtMatmul` and `hipblasLtMatmulAlgoGetHeuristic`. The library computes them with the existing column-major kernels by describing each row-major matrix as its column-major transpose. C and D must still be column-major.
* w4a16 mixed-precision GEMM support: matrix A accepts `HIP_R_4I` (signed int4, two elements per byte) with per-K-group scales, as used by GPTQ, AWQ, and compressed-tensors checkpoints. Group sizes are 32, 64, and 128, with symmetric scales or asymmetric scales that carry packed zero-points. New API: twelve `hipblasLtMatmulMatrixScale_t` values (`HIPBLASLT_MATMUL_MATRIX_SCALE_VEC32_16BF_EXT` through `HIPBLASLT_MATMUL_MATRIX_SCALE_VEC128_16F_EXT`, plus the matching `_ZP_EXT` variants), the `HIPBLASLT_MATMUL_DESC_A_INT4_ENCODING_EXT` descriptor attribute with `hipblasLtInt4Encoding_t` (`HIPBLASLT_INT4_ENCODING_SIGNED_EXT` or `HIPBLASLT_INT4_ENCODING_UNSIGNED_BIAS8_EXT`), and `hipblaslt_ext::GemmProblemType::setInt4EncodingA` and `getInt4EncodingA`. Custom gfx1151 assembly kernels cover bf16 and fp16 activations. `hipblaslt-bench` adds `--int4_encoding`.
* gfx1170 and gfx1171 GPU target support, with tuned Equality and GridBased GEMM libraries for gfx1170.
* gfx1250 GEMM support for bf16 and fp32 with bias, GELU activation, and Aux output (`UseE`), and for per-tensor FP8 and BF8 inputs with FP8 or BF8 output and `OutputAmaxD`, each for all four transpose combinations. MXFP8 (TN only) adds mixed e4m3/e5m2 inputs, FP8 inputs with FP16 output, and BF8 inputs.
* Non-TN (NT, NN, and TT) MXFP4 GEMM support on gfx950.
* Custom gfx950 kernels for FP6 and BF6 GEMMs, and for block-scaled mixed-MX GEMMs (FP8, BF8, FP6, BF6, and FP4 inputs), with `Half`, `BFloat16`, and `Float` outputs.
* Tuned grid-based DGEMM library logic for gfx942 at 228 CUs (MI300A), covering all four transpose combinations.
* Gemm-From-Anywhere (GFA) custom kernel framework, which lets hipBLASLt load and dispatch GEMM kernels written outside TensileLite (for example AITER, Composable Kernel, rocRoller, Wave, and Triton) through the existing solution-selection path. Each custom kernel's `.s` file embeds a `custom.config` YAML block in its `.amdgpu_metadata` section that records its provenance, supported features, and, for external kernels, its Tensile interface. The `Tensile.AddCustomConfig` tool injects that block, and `Tensile.ValidateMetadata` validates it.
* BF16 TN skinny-GEMM kernels (`n` up to 4) for gfx950, adapted from rocBLAS `wvSpltK` and dispatched automatically through the GFA framework, for LLM decode shapes.

### Changed

* Non-grouped `hipblasLtMatmul` calls using `HIPBLASLT_POINTER_MODE_DEVICE` now return `HIPBLAS_STATUS_INTERNAL_ERROR` instead of proceeding without support for device alpha and device beta.
* Uniform summation order is temporarily off by default on RDNA (gfx11, gfx120x), where it disables StaggerU and slows some GEMMs. It stays on by default elsewhere, and explicit settings still override it.
* Persistent launch controls now use `TENSILE_PERSISTENT_*` environment names, and Hybrid assignment uses `--hybrid_assignment_policy` in `hipblaslt-bench` and `HybridAssignmentPolicy` in TensileLite YAML. Legacy environment, CLI, and YAML aliases remain supported. Preferred environment names take precedence; conflicting old and new CLI or YAML values are rejected.
* A tuning file is now trusted one entry at a time instead of all or nothing. `HIPBLASLT_TUNING_OVERRIDE_FILE` records solution indices, which are positions in one build's kernel library. Previously the C API ignored the whole file when its build-version line did not match the running build, while the C++ API applied it regardless and could run kernels it was never tuned on. `hipblaslt-bench` now records a `kernel_name` beside each `solution_index` in `HIPBLASLT_TUNING_FILE`, and on both APIs a row that records a name is checked at replay and dropped only if its index no longer names that kernel. A row without a name is used only when the file's `Git Version` line matches the running build; a build made outside a git checkout has no version, so it uses no such rows. Problems whose rows are dropped fall back to normal kernel selection.
* Extension API `initialize` compares against the size set with `setMaxWorkspaceBytes` on the `Gemm` or `GroupedGemm` instance, which defaults to 0. A caller that passes a large enough buffer without setting it is now rejected with `HIPBLAS_STATUS_INVALID_VALUE` for solutions with a fixed workspace requirement, such as GSU. Stream-K and zero-workspace solutions are unaffected.
* Workspace limits and sizes above `UINT32_MAX` (4 GiB - 1), such as `SIZE_MAX` for no limit, are clamped to `UINT32_MAX`, because kernels address the workspace with 32-bit offsets. This applies to `HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES` (which then reads back as `UINT32_MAX`), the `hipblasLtMatmul` workspace size, and the extension API `setMaxWorkspaceBytes`.
* Grouped GEMM calls that select a flag-reading Stream-K solution and contain more than 16 problems now fail with `HIPBLAS_STATUS_INVALID_VALUE` instead of assigning the excess problems another problem's flags.
* `hipblasLtMatmulDescSetAttribute` now returns `HIPBLAS_STATUS_NOT_SUPPORTED` for a non-NULL `HIPBLASLT_MATMUL_DESC_EPILOGUE_AUX_SCALE_POINTER` (setting it to NULL still succeeds), and `hipblaslt_ext::Gemm::setProblem` and `hipblaslt_ext::GroupedGemm::setProblem` do the same when `GemmInputs::setScaleAux` is given a non-NULL pointer. No kernel applies an epilogue aux scale, so the pointer was previously accepted and silently ignored, leaving the auxiliary output unscaled.

### Removed

* `TENSILE_PRECISE_SM_TARGET` environment variable, which previously disabled the rounding of the SM count target.
* `install.sh --asic-revision` option and `HIPBLASLT_ASIC_REVISION` CMake variable.

### Optimized

* Improved DGEMM performance on gfx942 (MI300X) with retuned GridBased library logic.
* Improved fp16 and bf16 NN GEMM performance on gfx1100 and fp8, bf8, and int8 TN GEMM performance on gfx1201 with Origami libraries.
* Added tuned Origami libraries for CGEMM, ZGEMM, and int8 GEMMs on gfx950.
* Improved gfx950 performance of skinny BF16 and FP16 TN GEMMs with one to five tokens (`n` of 1 to 5, the decode layout of `torch.mm(x, w.t())`) by routing them to wave-split-K custom kernels adapted from vLLM.

### Resolved issues

* Fixed hipBLASLt never selecting the gfx950 wave-split-K skinny GEMM kernels (vLLM wvSplitK and rocBLAS wvSpltK) under uniform summation order, which is on by default: it refused every handwritten custom kernel in that mode. A handwritten kernel that reduces every row of D in the same order now declares `uniformSummationOrder: true` in the `CustomKernel` block of its `custom.config`, and these kernels do.
* Fixed rocisa macro expansion ignoring conditions after `&&`, which could omit required final-loop LDS waits in gfx950 kernels using custom main-loop scheduling.
* Fixed premature LDS reads when handwritten gfx950 BF16 and FP16 TN kernels skip the second global prefetch at `K=64`.
* Fixed `hipblaslt-bench` using C's batch stride for D and computing its CPU reference with the wrong layout when C and D have different leading dimensions or batch strides.
* Fixed output-amax accumulation omitting packed-store values and returning zero when C/D scaling is disabled. Invalid Stream-K or split-reduction combinations with output-amax are rejected during solution validation.
* Fixed GEMM output scaling reading C/D scale values before their scalar memory loads completed.
* Fixed C++ algorithm support checks rejecting integer and complex scalar types, and preserved complex conjugation when constructing or updating GEMM descriptors.
* Fixed gfx1250 output-amax generation to use Wave32 masks, supported atomics, cross-workgroup memory ordering, and target-specific buffer descriptors.
* When a tuning file held several entries for one problem and the first could not be used, the later entries were never used either. The replay loop reused a single vector across entries and always read element `[0]`, so each later entry was checked against the first entry's solution instead of its own.
* Solution index `0` in a tuning file was rejected outright, despite being a valid index that is present in the shipped logic.
* A grouped GEMM heuristic query crashed when `HIPBLASLT_TUNING_OVERRIDE_FILE` held any entry, because the override lookup read the grouped problem as a single GEMM. Grouped GEMMs now use default selection.
* `hipblaslt-bench` recorded grouped GEMM winners in `HIPBLASLT_TUNING_FILE`, where a single-group winner read back as a single GEMM of the same shape. Grouped runs no longer write to the file.
* An XF32 problem on the C++ extension API could fall back to FP32 kernels. When a tuning file entry failed both the XF32 check and its FP32 fallback check, the problem was left in FP32 mode for the remaining entries and for default kernel selection.
* `*returnAlgoCount` was read uninitialised when an override satisfied a single-algo request, and then used to scan one element past the end of the caller's array.
* A tuning file that yielded no usable rows was re-read and re-parsed on every heuristic query instead of once.
* A tuning file row cut short, for example when the disk fills while `hipblaslt-bench` appends it, could be replayed with a truncated `solution_index`. A row whose cells do not line up with its header is now ignored.
* `GemmInstance::getSolutionName()` in `hipblaslt_ext` crashed for a RocRoller solution. It looked the encoded RocRoller index up in the Tensile library and dereferenced the null result. It now returns the RocRoller short name, as `hipblaslt_ext::getSolutionNameFromAlgo()` already did.
* The logger's destructor called `close()` on the log file, which throws out of a destructor and terminates the process at exit when the log file has failed, for example on a full disk. Reproducible with `HIPBLASLT_LOG_LEVEL=4` and a failing `HIPBLASLT_LOG_FILE`.
* `hipblasLtMatmul` with no `algo` could return success for a GEMM that never launched. Its status already held the result of choosing the algorithm, and an exception thrown after that returned it unchanged instead of an error.
* A matrix layout with `HIPBLASLT_ORDER_ROW` was computed as column-major, so matmul returned wrong results with `HIPBLAS_STATUS_SUCCESS`. `hipblasLtMatmul`, `hipblasLtMatmulAlgoGetHeuristic`, and the extension API `Gemm`, `GroupedGemm`, `matmulIsAlgoSupported`, and `isSolutionSupported` now return `HIPBLAS_STATUS_NOT_SUPPORTED` when A, B, C, or D uses `HIPBLASLT_ORDER_ROW`, or when `GemmProblemType` sets it for A or B, and `matmulIsTuned` returns `-1`. They also refuse a swizzled or unrecognized order on C or D, which were likewise computed as column-major. `hipblasLtMatrixTransform` still accepts `HIPBLASLT_ORDER_ROW`.
* `hipblasLtMatrixLayoutGetAttribute` returned `HIPBLAS_STATUS_INVALID_VALUE` for `HIPBLASLT_MATRIX_LAYOUT_TYPE`, `ORDER`, `ROWS`, `COLS`, and `LD`, which `hipblasLtMatrixLayoutSetAttribute` accepts. It now reads them back.
* Fixed silently incorrect GEMM results from 32-bit overflow in the scalar division helpers that rocisa emits for tile-index and macrotile arithmetic. `scalarStaticDivideAndRemainder` and `scalarStaticCeilDivide` corrupted the quotient for large dividends, and `scalarUInt32DivideAndRemainder` produced wrong workgroup coordinates for problems with more than 2^24 output tiles, which left parts of D unwritten while `hipblasLtMatmul` returned success.
* Fixed `hipblasLtMatmul` returning success with a wrong or partly unwritten D for problems that exceed 32-bit limits. Problems whose M, N, K, leading dimensions, or batch strides reach 2^32 elements are now rejected, and `hipblasLtMatmulAlgoGetHeuristic` returns no algorithms for them. Launches whose grid does not fit in 32 bits now return `hipErrorInvalidValue` instead of launching a truncated grid.
* Fixed `hipblasLtMatmul` returning `HSA_STATUS_ERROR_MEMORY_FAULT` or silently incorrect results for fp32 NN GEMMs with large leading dimensions on gfx1201, caused by the StaggerU global-read increment overflowing a signed 32-bit register.
* Fixed incorrect work-group count calculation for GEMMs with matrix dimensions above 262,144 elements on MI300, which caused out-of-bounds memory accesses and wrong results.
* Fixed wrong results in Stream-K tree-reduction GEMMs with `LocalSplitU > 1` when the partials write spans more than one workspace batch. Peer workgroups summed incorrect values into the output tile.
* Fixed bf16 GEMM solutions with `LocalSplitU > 1` on gfx942 and gfx950 that stored unscaled results in later store batches, producing values about half the expected magnitude for `alpha = 2`.
* Fixed a race in persistent direct-to-LDS GEMM kernels on gfx950 where the prefetch of the next tile could overwrite the bias and `scaleAlpha` vectors while slower waves were still reading them, producing nondeterministic wrong results.
* Fixed incorrect GEMM results for narrow-input (sub-4-byte) kernels configured with `PrefetchLocalRead=2` and `ClusterLocalRead=0`. TensileLite now rejects these solutions.
* Fixed incorrect results on gfx950 where a bf16-bias query could be served f16-bias solutions cached for an earlier `hipblasLtMatmulAlgoGetHeuristic` call of the same shape, so `hipblasLtMatmul` returned success and wrote D without the bias. Solution caches are now keyed on every field the solution predicates read.
* Fixed wrong or NaN values in the auxiliary output E when an FP16 E store used a 16-byte vector store on gfx940-family GPUs, including gfx950.
* Fixed a hang when a Stream-K GEMM was launched on the legacy null stream (`nullptr` or `hipStreamLegacy`). The null stream now claims its own flag block instead of aliasing the block of the next stream that claimed one. Grouped GEMM solution switching also no longer leaves a stale Stream-K flag binding that could send a later GSU reduction into the smaller Stream-K region.
* Fixed batched TF32 GEMMs on gfx950 that select Stream-K SK3 custom kernels failing with `HIPBLAS_STATUS_INTERNAL_ERROR` for large batch counts.
* Fixed MI300A (gfx942, 228 CUs) kernel selection, which rejected most generic gfx942 solutions and left SGEMM NT and fp8/bf8 GEMMs with only a few tiles. The full MI300X kernel set is available again. The k-d tree batch search also now skips cells with no entry for the problem's batch count, which could return an incorrect or missing solution.
* Fixed a regression that increased `hipblasLtMatmulAlgoGetHeuristic` host time on small GEMMs, most visibly on gfx1200 and gfx1201.
* Fixed the SM count target being rounded down to a multiple of 32, which applied a target of 100 as 96 and treated any target below 32 as 0 (use all CUs). The target is now used as given.
* Fixed gfx1250 hangs and faults: an intermittent hang at compute-loop entry in clustered GEMM kernels, a memory fault and GPU hang in MXFP8 GEMMs with Multicast, TDM, and `ClusterDim` on non-power-of-2 macro tiles, and a page fault in bf16 pointer-array batched GEMMs with GL2 prefetch.

## hipBLASLt 1.5.0 for ROCm 10.1.0

### Added

* `FusedGemmA2A` TensileLite problem-type parameter (default `0`, off) that fuses an all-to-all redistribution into the GEMM store path using SDMA, avoiding a separate collective kernel and staging buffer; currently limited to gfx950 and bf16.
* Tensor swizzling (pre-swizzled/pre-tiled A/B tensors) support for gfx11 (WMMA) architectures.
* Batch-offset support for General Batched GEMM on gfx1250.
* gfx1250 v0 ASIC revision support, modeled as a separate `gfx1250v0` architecture identity (selectable via `--architecture=gfx1250v0`, `--gpu-targets gfx1250v0`, or `GlobalParameters.Architecture: gfx1250v0`) that shares ISA `{12,5,0}` and compiler target `gfx1250` but disables TDM multicast and the FP4 32x16 WMMA path, with a dedicated tuned GEMM library subtree selected at runtime by device `asicRevision`; use `install.sh --asic-revision <v0|v1>` or the `HIPBLASLT_ASIC_REVISION` CMake cache variable to build a specific revision, or leave it unset to build both.
* `gbps-bandwidth` (`GbpsBW`) result key in `tensilelite-client` for logging approximate R/W bandwidth in GB/s during performance reporting.
* Complex CGEMM/ZGEMM support for gfx1250.
* `TENSILE_FIXED_WGMXCCSPLITK` environment variable to override the split-K work-group XCC mapping factor for StreamK GEMMs.
* `HIPBLASLT_MATRIX_LAYOUT_OFFSET` matrix-layout attribute for 64-bit element offsets into sub-matrices in General Batched GEMM (`batch_mode=1`), along with `hipblaslt-bench` `batch_offset_a/b/c/d` arguments; nonzero offsets require `HIPBLASLT_BATCH_MODE_POINTER_ARRAY` and are rejected for sub-byte MX types (`HIP_R_6F_E2M3`, `HIP_R_6F_E3M2`, `HIP_R_4F_E2M1`) with `HIPBLAS_STATUS_NOT_SUPPORTED`.

### Changed

* `--global-parameters` and `--benchmark-parameters` values are now parsed as Python literals via `ast.literal_eval` instead of `eval`, correctly handling values containing `=` and rejecting non-literal expressions with an `argparse.ArgumentTypeError`.
* `HIPBLASLT_TENSILE_LIBPATH` and `HIPBLASLT_EXT_OP_LIBRARY_PATH` are now ignored when the process runs in a secure execution context (set-uid/set-gid or other credential-changing exec), falling back to the default library location with a diagnostic; behavior is unchanged for non-privileged processes.
* Enabled gfx1250 cluster-launch kernels for GEMM sizes whose work-group count is not a multiple of `ClusterDim` by padding the launch grid up to a `ClusterDim` multiple and early-exiting the padded work-groups, removing the `ClusterDimCheck` predicate that previously rejected these sizes.
* Stream-K flags are now per-stream: a handle reserves an extra fixed 8 MiB at creation and serves at most 64 distinct streams for Stream-K matmuls (claimed on a stream's first use, held until the handle is destroyed); beyond that the matmul returns `HIPBLAS_STATUS_INTERNAL_ERROR`.
* Stream-K workspace size reported by the heuristic APIs is now smaller, and the SK grid is bounded, so `TENSILE_STREAMK_GRID_MULTIPLIER` values past that bound no longer take effect.
* Solution cache key now includes `HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET` and the StreamK tile scheduling mode, so the same problem can select a different kernel than before.

### Removed

* Removed the OpenCL runtime backend from TensileLite: `RuntimeLanguage: OCL` (`--runtime-language OCL`), the `-p`/`--platform` option and `Platform` global parameter, and the `platform-idx` client option are no longer accepted, leaving only `HIP` and `HSA`.

### Optimized

* Improved gfx950 GEMM performance by updating Origami solution libraries with work-stealing support and additional tuned TF32 and MX kernels.
* Improved split-K GEMM performance with a K-first work-group reordering (K-Coherent) approach that increases L2 cache reuse across K-slices.

### Resolved issues

* Fixed incorrect results (`beta` applied twice) for `AdaptiveGemmGSUA` GEMMs that resolve to MultipleBuffer accumulation with a non-zero `beta`.
* Fixed out-of-bounds tensor loads in the single-wave TDM kernel for edge (non-tile-aligned) `M`/`N` sizes on gfx1250, which could produce incorrect results.
* Fixed a Stream-K flag-region overrun on dynamic-queue paths (`StreamK=4` and the SK4 sub-path of `StreamK=5`) where a grid scaled via `TENSILE_STREAMK_GRID_MULTIPLIER` could write past its own region.
* Fixed a deadlock in the Stream-K remainder path when concurrent GEMMs ran on multiple streams sharing one handle, where the process hung with the GPU at 100% and no HIP error reported.
* Fixed a race condition in StreamK (SK4/SK5) kernels where untokened mailbox `ds_store`/`ds_load` operations could overlap with LDS0 traffic, and incorrect results in SK5 hybrid StreamK caused by AND-masking the live `MagicShiftItersPerTile` register that corrupted the aliased `SKTiles` overlay.
* Fixed intermittent nonfinite (`NaN`/`Inf`) values in `hipblasLtMatmul` output on gfx950 caused by the first MFMA instruction executing before pre-loop local-data-share reads completed, affecting kernels using custom main-loop scheduling with forced unroll subiterations.
* Fixed a missing wait for VALU-to-global-atomic/store read-after-write dependencies under expert scheduling mode 2 on gfx1250, which could leave the StreamK dynamic work-queue counter dirty and produce nondeterministic incorrect results.
* Restored the StinkyTofu ESM2 scheduling path for sparse SpMM problem types on gfx1250 after resolving the intermittent correctness failures that previously required disabling it.
* Fixed a cross-wave read-after-write race in triple LDS buffering (`TDMPlusLdsBuf`) that could produce incorrect results; triple buffering now falls back to double buffering.
* Fixed incorrect results for general-batched (pointer-array) GEMM on gfx1250 in the TDM path, where A/B batch pointers were not dereferenced before tile-offset arithmetic.
* Fixed out-of-bounds GSU synchronizer pointer arithmetic for grouped GEMMs with more than 16 problems, which handed later problems a pointer past the end of the synchronizer allocation on gfx942 and gfx90a.
* Fixed nondeterministic wrong results on gfx1250 caused by read-token races in the `TDMSplit` load path, which is now disabled (rejected during solution selection) until a complete fix lands.
* Fixed out-of-bounds global memory reads in TDM iterate mode (`iterate_enable`) when a workgroup processed a partial tile.
* Fixed incorrect kernel selection for very large `K` problems where Dot2 kernels were mistakenly parameterized as Stream-K kernels.
* Fixed a `branch size exceeds simm16` build failure caused by replay hazard protection enlarging the loop body, by emitting a 32-bit branch sequence for the backward branch.
* Fixed an SGPR budget overflow in gfx1250 StreamK GEMM kernels using wave-separated TDM stagger (for example `PrefetchGL2=1` with `StreamKForceDPOnly=0`) that caused affected kernels to write nothing and produce incorrect results for MX-FP8 and MX-FP4 problems.
* Fixed an `hipErrorIllegalAddress` crash on gfx1201 (RDNA4) for GEMMs using DirectToVgpr transpose loads (`global_load_tr`) when the free dimension is not a multiple of the macro-tile, caused by an out-of-bounds read past the operand.
* Fixed an intermittent `SIGBUS` crash in the `tensilelite-client` hardware-monitoring thread on gfx1151 caused by out-of-bounds indexing of `amdsmi_frequencies_t::frequency[]` when a clock domain is power-gated.
* Fixed silent build failures when the assembler binary is missing or not executable; `rocisa` now raises a `RuntimeError` naming the assembler path instead of returning an empty capability map.
* Fixed incorrect results for XFP32 (`F32XdlMathOp: X`) GEMM on gfx1250 where the transpose could overwrite local-read data before it landed, along with an SGPR double-checkout error affecting XFP32 emulation kernels.
* Fixed a possible page fault or silent data corruption on gfx1250 caused by an xnack replay hazard in multi-dword SMEM loads (`SLoadB64`) where the destination and base address registers overlapped.
* Fixed a hang and stale partial reads on gfx1250 in the StreamK dynamic and hybrid fixup paths caused by a missing acquire fence on the partial-tile flag read.
* Corrected `PhysicalMaxVgprCU` for gfx1102 and gfx1103, where gfx1103 was reported with a 1536-VGPR per-SIMD file instead of 1024 and gfx1102 omitted the two-SIMDs-per-CU factor, both affecting occupancy and kernel selection.
* Fixed a StreamK per-XCD work-queue counter that failed to reset between launches when the StreamK grid size was not a multiple of the XCD count, causing progressively slower execution on repeated GEMM launches (`WorkGroupMappingXCC == -1` and `StreamKXCCMapping` chiplet-remap paths).
* Fixed out-of-bounds stores in subtile GEMM kernels on gfx950 and gfx1250 when the `M` dimension does not evenly fill the macro tile (for example `M=8` with a 32-row tile).
* When a tuning file held several entries for one problem and the first could not be used, the later entries were never used either. The replay loop reused a single vector across entries and always read element `[0]`, so each later entry was checked against the first entry's solution instead of its own.
* Solution index `0` in a tuning file was rejected outright, despite being a valid index that is present in the shipped logic.
* A grouped GEMM heuristic query crashed when `HIPBLASLT_TUNING_OVERRIDE_FILE` held any entry, because the override lookup read the grouped problem as a single GEMM. Grouped GEMMs now use default selection.
* `hipblaslt-bench` recorded grouped GEMM winners in `HIPBLASLT_TUNING_FILE`, where a single-group winner read back as a single GEMM of the same shape. Grouped runs no longer write to the file.
* An XF32 problem on the C++ extension API could fall back to FP32 kernels. When a tuning file entry failed both the XF32 check and its FP32 fallback check, the problem was left in FP32 mode for the remaining entries and for default kernel selection.
* `*returnAlgoCount` was read uninitialised when an override satisfied a single-algo request, and then used to scan one element past the end of the caller's array.
* A tuning file that yielded no usable rows was re-read and re-parsed on every heuristic query instead of once.
* A tuning file row cut short, for example when the disk fills while `hipblaslt-bench` appends it, could be replayed with a truncated `solution_index`. A row whose cells do not line up with its header is now ignored.
* `GemmInstance::getSolutionName()` in `hipblaslt_ext` crashed for a RocRoller solution. It looked the encoded RocRoller index up in the Tensile library and dereferenced the null result. It now returns the RocRoller short name, as `hipblaslt_ext::getSolutionNameFromAlgo()` already did.
* The logger's destructor called `close()` on the log file, which throws out of a destructor and terminates the process at exit when the log file has failed, for example on a full disk. Reproducible with `HIPBLASLT_LOG_LEVEL=4` and a failing `HIPBLASLT_LOG_FILE`.
* `hipblasLtMatmul` with no `algo` could return success for a GEMM that never launched. Its status already held the result of choosing the algorithm, and an exception thrown after that returned it unchanged instead of an error.
* A matrix layout with `HIPBLASLT_ORDER_ROW` was computed as column-major, so matmul returned wrong results with `HIPBLAS_STATUS_SUCCESS`. `hipblasLtMatmul` and `hipblasLtMatmulAlgoGetHeuristic` now compute row-major A and B layouts, and return `HIPBLAS_STATUS_NOT_SUPPORTED` for a row-major C or D and the other combinations listed under `hipblasLtOrder_t`. A fused all-to-all epilogue still returns `HIPBLAS_STATUS_INVALID_VALUE` for a row-major D. The extension API `Gemm`, `GroupedGemm`, `matmulIsAlgoSupported`, and `isSolutionSupported` return `HIPBLAS_STATUS_NOT_SUPPORTED` when A, B, C, or D uses `HIPBLASLT_ORDER_ROW`, or when `GemmProblemType` sets it for A or B, and `matmulIsTuned` returns `-1`. Both APIs also refuse a swizzled or unrecognized order on C or D, which was likewise computed as column-major.
* `hipblasLtMatrixLayoutGetAttribute` returned `HIPBLAS_STATUS_INVALID_VALUE` for `HIPBLASLT_MATRIX_LAYOUT_TYPE`, `ORDER`, `ROWS`, `COLS`, and `LD`, which `hipblasLtMatrixLayoutSetAttribute` accepts. It now reads them back.

## hipBLASLt 1.4.1 for ROCm 7.14

### Added

* Introduced a new API: hipBLASLt-ext::isSolutionSupported(). This API is used by new hipBLASLt integration from rocBLAS to check if a given solution is supported for a certain GPU and Problem Type. 
* `HIPBLASLT_MATMUL_DESC_UNIFORM_SUMMATION_ORDER_EXT`,
  `hipblaslt_ext::GemmPreference::setUniformSummationOrder`, and
  `hipblasLtSetUniformSummationOrder` / `hipblasLtGetUniformSummationOrder`
  opt into a uniform summation order across `M` (not run-to-run determinism).
  See `hipblaslt.h`. `hipblaslt-bench --uniform_summation_order` forwards
  the descriptor attribute.

## hipBLASLt 1.4.0

### Added

* Complex datatype support for gfx942 and gfx950.
* `hipblasLtSetSmCountTarget()` / `hipblasLtGetSmCountTarget()` handle-level
  helpers (the analogue of cuBLAS's `cublasSetSmCountTarget` /
  `cublasGetSmCountTarget`). `int32_t`, default `0` meaning "use all
  compute units"; negative values are rejected with
  `HIPBLAS_STATUS_INVALID_VALUE`.
* `HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET` matmul-descriptor attribute and
  `HIPBLASLT_MATMUL_PREF_SM_COUNT_TARGET` preference attribute (same
  semantics). When a per-matmul / per-preference value is non-zero it
  takes precedence over the handle-level value. Lets callers convey an
  estimate of how many CUs hipBLASLt should target for kernel selection
  and persistent-grid sizing — useful when another kernel (e.g. RCCL)
  is co-running on the device or when a persistent grid should be sized
  for a known CU budget. (This is a hint, not a CU reservation.)
* `HIPBLASLT_MATMUL_DESC_STREAMK_TILE_SCHEDULING_EXT` and matching ext API
  (`setStreamKTileSchedulingMode()` / `getStreamKTileSchedulingMode()`) accept
  the tri-state `hipblasLtStreamKTileSchedulingMode_t` enum (OFF=0 static SK3,
  ON=1 dynamic SK4, AUTO=2 origami heuristic). Invalid values return
  `HIPBLAS_STATUS_INVALID_VALUE`. `hipblaslt-bench` `--streamk_tile_scheduling`
  and `--sm_count_target` forward into the matmul descriptor
  (see `clients/bench/README.md`).

### Changed

* StreamK=5 tile scheduling default is now `OFF` (`0`, static SK3 sub-path)
  instead of `AUTO` (`2`). Set `HIPBLASLT_MATMUL_DESC_SM_COUNT_TARGET` (or
  `hipblasLtSetSmCountTarget`) to a positive value to engage the origami
  hybrid-mode heuristic per launch even when the mode is `OFF`; use
  `HIPBLASLT_STREAMK_TILE_SCHEDULING_AUTO` (`2`) to always delegate to the
  heuristic regardless of `sm_count_target`.

## hipBLASLt 1.3.0

### Added

* General Batched GEMM support.
* `HIPBLASLT_CHECK_NUMERICS` environment variable: opt-in post-GEMM NaN
  scanner for `hipblasLtMatmul` output (D matrix). Accepts numeric
  (`1`, `2`) or word values (`info`, `warn`, `none`/`off`). Output goes
  to the standard hipBLASLt log sink (or `stderr` if no log sink is
  configured). Per-call cost is one scanner kernel launch only -- no
  `hipStreamSynchronize`, no per-call alloc/free. A persistent 4-byte
  device flag is allocated once in the handle constructor and drained
  once at handle destruction with a single `hipDeviceSynchronize`;
  a teardown log line reports the first matmul call_id at which NaN
  was observed (or that none was, with a sampling caveat when the
  scanner only ran on a subset of calls). Companion env vars allow
  sampling (`HIPBLASLT_CHECK_NUMERICS_SCAN_EVERY`) and a bisect window
  (`HIPBLASLT_CHECK_NUMERICS_SCAN_FROM` / `_SCAN_UNTIL`). A C API
  `hipblasLtCheckNumericsDrain(handle, &first_nan_call_id)` lets
  frameworks drive a drain on demand.

### Changed

* Replaced `install.sh` with an invoke-based task runner (`tasks.py`) to support cross-platform builds including Windows (ROCm 7.0+).
* gtest and msgpack-cxx are now fetched automatically via CMake FetchContent if not found on the system.
* Greatly improved MXFP4 GEMM performance when using HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT

## hipBLASLt 1.2.2 for ROCm 7.2.1

### Added

* Support for AMD SMI.

### Changed

* Migrate `HIPBLASLT_ENABLE_LLVM` to `HIPBLASLT_ENABLE_YAML` and synchronize with tensilelite's build library format.

### Deprecation

* ROCm SMI is deprecated and dependencies are removed.

## hipBLASLt 1.2.1 for ROCm 7.2.1

### Resolved issues

* Fix issue where users might encounter a `HIPBLAS_STATUS_INTERNAL_ERROR` with various sizes in CPX mode.

## hipBLASLt 1.2.0 for ROCm 7.2.0

### Added

* Support for 'BF16' input with 'FP32' output data type for gfx90a.
* Support for hipBLASLtExt operation APIs on gfx11XX and gfx12XX.
* Added ``HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32_UE8M0_32_8_EXT`` to support pre-swizzled block scaling data.

## hipBLASLt 1.1.0 for ROCm 7.1.0

### Added

* Fused Clamp GEMM for ``HIPBLASLT_EPILOGUE_CLAMP_EXT`` and ``HIPBLASLT_EPILOGUE_CLAMP_BIAS_EXT``. This feature requires the minimum (``HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG0_EXT``) and maximum (``HIPBLASLT_MATMUL_DESC_EPILOGUE_ACT_ARG1_EXT``) to be set.
* Support for ReLU/Clamp activation functions with auxiliary output for the `f16` and `bf16` data types for gfx942 to capture intermediate results. This feature is enabled for ``HIPBLASLT_EPILOGUE_RELU_AUX``, ``HIPBLASLT_EPILOGUE_RELU_AUX_BIAS``, ``HIPBLASLT_EPILOGUE_CLAMP_AUX_EXT``, and ``HIPBLASLT_EPILOGUE_CLAMP_AUX_BIAS_EXT``.
* Support for `HIPBLAS_COMPUTE_32F_FAST_16BF` for FP32 data type for gfx950 only.
* Added the CPP extension APIs ``setMaxWorkspaceBytes`` and ``getMaxWorkspaceBytes``.
* Added the ability to print logs (using ``HIPBLASLT_LOG_MASK=32``) for Grouped GEMM.
* Support for swizzleA by using the hipblaslt-ext cpp API.
* Support for hipBLASLt extop for gfx11xx and gfx12xx.

### Changed

* ``hipblasLtMatmul()`` now returns an error when the workspace size is insufficient, rather than causing a segmentation fault.

### Resolved issues

* Fix incorrect results when using ldd and ldc with some solutions

## hipBLASLt 1.0.0 for ROCm 7.0.0

### Added

* Stream-K GEMM support has been enabled for the `FP32`, `FP16`, `BF16`, `FP8`, and `BF8` data types on the MI300A APU. To activate this feature, set the `TENSILE_SOLUTION_SELECTION_METHOD` environment variable to `2`, for example, `export TENSILE_SOLUTION_SELECTION_METHOD=2`.
* Fused Swish/SiLU GEMM in hipBLASLt (enabled by ``HIPBLASLT_EPILOGUE_SWISH_EXT`` and ``HIPBLASLT_EPILOGUE_SWISH_BIAS_EXT``)
* Added support for ``HIPBLASLT_EPILOGUE_GELU_AUX_BIAS`` for gfx942
* Added `HIPBLASLT_TUNING_USER_MAX_WORKSPACE` to constrain max workspace size for user offline tuning
* Added ``HIPBLASLT_ORDER_COL16_4R16`` and ``HIPBLASLT_ORDER_COL16_4R8`` to ``hipblasLtOrder_t`` to support FP16/BF16 swizzle GEMM and FP8/BF8 swizzle GEMM respectively.
* Added TF32 emulation on gfx950

### Changed

* ``HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER_VEC_EXT`` and ``HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER_VEC_EXT`` are removed. Use the ``HIPBLASLT_MATMUL_DESC_A_SCALE_MODE`` and ``HIPBLASLT_MATMUL_DESC_B_SCALE_MODE`` attributes to set scalar (``HIPBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F``) or vector (``HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F``).
* The non-V2 APIs (``GemmPreference``, ``GemmProblemType``, ``GemmEpilogue``, ``GemmTuning``, ``GemmInputs``) in the Cpp header are now the same as the V2 APIs (``GemmPreferenceV2``, ``GemmProblemTypeV2``, ``GemmEpilogueV2``, ``GemmTuningV2``, ``GemmInputsV2``). The original non-V2 APIs are removed.
* `hipblasltExtAMaxWithScale` API is removed.

### Optimized

* Improved performance for 8-bit (FP8/BF8/I8) NN/NT cases by adding ``s_delay_alu`` to reduce stalls from dependent ALU operations on gfx12+.
* Improved performance for 8-bit and 16-bit (FP16/BF16) TN cases by enabling software dependency check (Expert Scheduling Mode) under certain restrictions to reduce redundant hardware dependency checks on gfx12+.
* Improved performance for 8-bit, 16-bit, and 32-bit batched GEMM with a better heuristic search algorithm for gfx942.

### Upcoming changes

* V2 APIs (``GemmPreferenceV2``, ``GemmProblemTypeV2``, ``GemmEpilogueV2``, ``GemmTuningV2``, ``GemmInputsV2``) are deprecated.

## hipBLASLt 0.12.1 for ROCm 6.4.2

### Added

* Support for gfx1151

## hipBLASLt 0.12.1 for ROCm 6.4.1

### Resolved issues

* Fixed an accuracy issue that occurred for some solutions using an `FP32` or `TF32` data type with a TT transpose.

## hipBLASLt 0.12.0 for ROCm 6.4.0

### Added

* Support roctx if `HIPBLASLT_ENABLE_MARKER=1` is set
* Output the profile logging if `HIPBLASLT_LOG_MASK=64` is set
* Support FP16 compute type
* Add memory bandwidth information in hipblaslt-bench output
* Support user offline tuning mechanism
* Add more samples

### Changed

* Output the bench command along with solution index if `HIPBLASLT_LOG_MASK=32` is set

### Optimized

* Improve the overall performance of XF32/FP16/BF16/FP8/BF8 data type
* Reduce library size

### Resolved issues

* Fix multi-threads bug
* Fix multi-streams bug

## hipBLASLt 0.10.0 for ROCm 6.3.0

### Added

* Support the V2 CPP extension API for backward compatibility
* Support for data type Int8 in with Int8 out
* Support for data type FP32/FP64 for gfx110x
* Add the Extension API `hipblaslt_ext::matmulIsTuned`
* Output atol and rtol for hipblaslt-bench validation
* Output the bench command for hipblaslt CPP ext API path if `HIPBLASLT_LOG_MASK=32` is set
* Support odd sizes for FP8/BF8 GEMM

### Changed

* Reorganize and add more sample code
* Add a dependency with the hipblas-common package and remove the dependency with the hipblas package

### Optimized

* Support fused kernel for HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER for FP8/BF8 data type
* Improve the library loading time
* Improve the overall performance of first returned solution

### Upcoming changes

*  The V1 CPP extension API will be deprecated in a future release of hipBLASLt

## hipBLASLt 0.8.0

### Added

* Extension APIs:
  * `hipblasltExtAMaxWithScale`
* `GemmTuning` extension parameter to set wgm by user
* Support HIPBLASLT_MATMUL_DESC_AMAX_D_POINTER for the FP8/BF8 data types
* Support for FP8/BF8 input, FP32/FP16/BF16/F8/BF8 output (only for the gfx94x architectures)
* Support HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_A_EXT and HIPBLASLT_MATMUL_DESC_COMPUTE_INPUT_TYPE_B_EXT for FP16 input data type to use FP8/BF8 mfma
* Support for the gfx110x architecture

### Optimized

* Improve the library loading time

## hipBLASLt 0.7.0

### Additions

* Extension APIs:
  * `hipblasltExtSoftmax`
  * `hipblasltExtLayerNorm`
  * `hipblasltExtAMax`
* `GemmTuning` extension parameter to set split-k by user
* Support for mixed-precision datatype: FP16/FP8 in with FP16 out
* Add CMake support for documentation

### Deprecations

* algoGetHeuristic() ext API for GroupGemm will be deprecated in a future release of hipBLASLt

## hipBLASLt 0.6.0

### Additions

* New `UserArguments` variable for `GroupedGemm`
* Support for datatype: FP16 in with FP32 out
* Support for datatype: Int8 in Int32 out
* Support for gfx94x platform
* Support for FP8/BF8 datatype (only for gfx94x platform)
* Support scalar A,B,C,D for FP8/BF8 datatype
* Added samples

### Changes

* Replaced `hipblasDatatype_t` with `hipDataType`
* Replaced `hipblasLtComputeType_t` with `hipblasComputeType_t`

### Removals

* Deprecated `HIPBLASLT_MATMUL_DESC_D_SCALE_VECTOR_POINTER`

## hipBLASLt 0.3.0

### Additions

* Added `getAllAlgos` extension APIs
* TensileLite support for new epilogues: gradient gelu, gradient D, gradient A/B, aux
* Added a sample package that includes three sample apps
* Added a new C++ GEMM class in the hipBLASLt extension

### Changes

* Refactored GroupGemm APIs as C++ class in the hipBLASLt extension
* Changed the scaleD vector enum to `HIPBLASLT_MATMUL_DESC_D_SCALE_VECTOR_POINTER`

### Fixes

* Enabled norm check validation for CI

### Optimizations

* GSU kernel: wider memory, PGR N
* Updated logic yaml to improve some FP16 NN sizes
* GroupGemm support for GSU kernel
* Added grouped GEMM tuning for aldebaran

## hipBLASLt 0.2.0

### Additions

* Added CI tests for TensileLite
* Initialized extension group GEMM APIs (FP16 only)
* Added a group GEMM sample app: `example_hipblaslt_groupedgemm`

### Fixes

* Fixed incorrect results for the ScaleD kernel

### Optimizations

* Tuned equality sizes for the HHS data type
* Reduced host-side overhead for `hipblasLtMatmul()`
* Removed unused kernel arguments
* Schedule values setup before first `s_waitcnt`
* Refactored TensileLite host codes
* Optimized build time

## hipBLASLt 0.1.0

### Additions

* Enabled hipBLASLt APIs
* Support for gfx90a
* Support for problem type: FP32, FP16, BF16
* Support activation: relu, gelu
* Support for bias vectors
* Integrated with TensileLite kernel generator
* Added Gtest: `hipblaslt-test`
* Added the full function tool `hipblaslt-bench`
* Added the sample app `example_hipblaslt_preference`

### Optimizations

* gridBase solution search algorithm for untuned size
* Tuned 10k sizes for each problem type
