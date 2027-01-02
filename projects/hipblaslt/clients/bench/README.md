# hipblaslt-bench test

```
# Go to hipBLASLt build directory
cd hipBLASLt; cd build/release

# run hipblaslt-bench
./clients/hipblaslt-bench --help

./clients/hipblaslt-bench [ --data <path> | --yaml <path> ] <options> ...

--sizem |-m <value>        Specific matrix size: the number of rows or columns in matrix.                      (Default value is: 128)
--sizen |-n <value>        Specific matrix the number of rows or columns in matrix                             (Default value is: 128)
--sizek |-k <value>        Specific matrix size: the number of columns in A and rows in B.                     (Default value is: 128)
--lda <value>              Leading dimension of matrix A.
--ldb <value>              Leading dimension of matrix B.
--ldc <value>              Leading dimension of matrix C.
--ldd <value>              Leading dimension of matrix D.
--lde <value>              Leading dimension of matrix E.
--any_stride               Do not modify input strides based on leading dimensions
--stride_a <value>         Specific stride of strided_batched matrix A, second dimension * leading dimension.
--stride_b <value>         Specific stride of strided_batched matrix B, second dimension * leading dimension.
--stride_c <value>         Specific stride of strided_batched matrix C, second dimension * leading dimension.
--stride_d <value>         Specific stride of strided_batched matrix D, second dimension * leading dimension.
--stride_e <value>         Specific stride of strided_batched matrix E, second dimension * leading dimension.
--alpha <value>            specifies the scalar alpha                                                           (Default value is: 1)
--beta <value>             specifies the scalar beta                                                            (Default value is: 0)
--function |-f <value>     BLASLt function to test. Options: matmul                                             (Default value is: matmul)
--precision |-r <value>    Precision of matrix A,B,C,D Options: f32_r, f16_r, bf16_r, f64_r, i32_r, i8_r, f32_c, f64_c (Default value is: f16_r)
--a_type <value>           Precision of matrix A. Options: f32_r, f64_r, i32_r, f16_r, bf16_r, i8_r, f32_c, f64_c 
--b_type <value>           Precision of matrix B. Options: f32_r, f64_r, i32_r, f16_r, bf16_r, i8_r, f32_c, f64_c 
--c_type <value>           Precision of matrix C. Options: f32_r, f64_r, i32_r, f16_r, bf16_r, i8_r, f32_c, f64_c 
--d_type <value>           Precision of matrix D. Options: f32_r, f64_r, i32_r, f16_r, bf16_r, i8_r, f32_c, f64_c 
--compute_type <value>     Precision of computation. Options: s,f32_r,x,xf32_r,f64_r,i32_r          (Default value is: f32_r)
--compute_input_typeA <value>     Options: f32_r, f16_r, bf16_r, f8_r, bf8_r, f8_fnuz_r, bf8_fnuz_r, f6_r, bf6_r, f4_r. The default value indicates that the argument has no effect. (Default value is: INVALID)
--compute_input_typeB <value>     Options: f32_r, f16_r, bf16_r, f8_r, bf8_r, f8_fnuz_r, bf8_fnuz_r, f6_r, bf6_r, f4_r. The default value indicates that the argument has no effect. (Default value is: INVALID)
--scale_type <value>       Precision of scalar. Options: f16_r,bf16_r, f32_c, f64_c
--initialization <value>   Initialize matrix data.Options: rand_int, trig_float, hpl(floating), special, zero, norm_dist, uniform_01, maf1_0, maf2_0, maf2_0_unit_scale   (Default value is: hpl)
--transA <value>           N = no transpose, T = transpose, C = conjugate                                       (Default value is: N)
--transB <value>           N = no transpose, T = transpose, C = conjugate                                       (Default value is: N)
--batch_count <value>      Number of matrices. Only applicable to batched and strided_batched routines          (Default value is: 1)
--batch_mode <value>       Strided Batched GEMM or General Batched GEMM. 0 = Strided Batched GEMM, 1 = General Batched GEMM  (Default value is: 0)
--HMM                      Parameter requesting the use of HipManagedMemory
--verify |-v               Validate GPU results with CPU?
--verify_strict            Exit with code 2 if a --verify check of D fails (norm_error above its limit, or allclose failed). Checks D only. Implies --verify. Computes a CPU reference per problem and copies and compares D on the host for each solution.
--post_bench_verify_iters <value> After timing, relaunch each solution this many more times, untimed and without host synchronization between relaunches, and check on the GPU that every relaunch gives the same D, bit for bit, as the first launch. The timed launches are not checked. Implies --verify, so it also runs the CPU reference. (Default value is: 0, off)
--iters |-i <value>        Iterations to run inside timing loop                                                 (Default value is: 10)
--cold_iters |-j <value>   Cold Iterations to run before entering the timing loop                               (Default value is: 2)
--adaptive                       Enable adaptive timing; not compatible with --iters / --cold_iters
--adaptive_warmup_time <value>   Warm up (ms) until this much wall-time has elapsed; requires --adaptive
--adaptive_sample_time <value>   Wall-time (ms) of each timed sample = back-to-back batch size (>= measure_time gives one batch); requires --adaptive
--adaptive_measure_time <value>  Minimum total measurement time (ms); requires --adaptive
--adaptive_max_measure_time <value> Measurement ceiling (ms, 0 = unbounded); requires --adaptive
--adaptive_min_iters <value>     Floor on total timed iterations; requires --adaptive
--adaptive_max_iters <value>     Ceiling on total timed iterations (0 = unbounded); requires --adaptive
--adaptive_noise_threshold <value> Convergence target: past the floor, keep running until the mean's relative standard error drops below this fraction (converged), or the robust spread plateaus (stable), or the ceiling is hit (noisy); 0 disables both (run to the ceiling); requires --adaptive
--adaptive_stability_threshold <value> Noise-plateau fallback: stop with status=stable once the recent rel_iqr readings vary by less than this fraction; 0 disables the fallback (a non-converging run then goes to the ceiling, status=noisy); requires --adaptive
--adaptive_stability_window <value> Number of recent rel_iqr readings the stability fallback tests for a plateau (>= 2); requires --adaptive
--adaptive_stability_interval <value> Record one rel_iqr reading for the stability fallback every N samples (>= 1); requires --adaptive
(adaptive defaults are shown by --help / -h)
--algo_method <value>      Use different algorithm search API. Options: heuristic, all, index, uid (index is build-specific; a UID stored in the logic YAML persists across builds that ship its solution). With HIPBLASLT_TUNING_FILE set, all, index and uid use heuristic.             (Default value is: heuristic)
--solution_index <value>   Used with --algo_method index.  Specify solution index to use in benchmark. An index names a solution only in this build of the library; --algo_method uid selects the solution in a later build that ships it, if its UID is stored in the logic YAML.          (Default value is: -1)
--solution_uid <value>     Used with --algo_method uid.  Specify a 0u base62 SolutionUID, as the --Solution UID line of --print_kernel_info shows it; 0 searches the solutions that have a UID.  (Default value is: 0)
--requested_solution <value> Requested solution num. Set to -1 to get all solutions. Only valid when algo_method is set to heuristic.  (Default value is: 1)
--activation_type <value>  Options: None, gelu, relu, swish, clamp                                              (Default value is: none)
--activation_arg1 <value>  First extra argument for activation function if needed.                              (Default value is: 0)
--activation_arg2 <value>  Second extra argument for activation function if neeeded.                            (Default value is: inf)
--bias_type <value>        Precision of bias vector.Options: f16_r,bf16_r,f32_r,default(same with D type)
--bias_source <value>      Choose bias source: a, b, d                                                          (Default value is: d)
--bias_vector              Apply bias vector
--scaleA <value>           Apply scale for A buffer. 0 = None, 1 = scalar, 2 = vector. --help lists the block formats and the w4a16 group scales.  (Default value is: 0)
--scaleB <value>           Apply scale for B buffer. 0 = None, 1 = scalar, 2 = vector. --help lists the block formats.  (Default value is: 0)
--scaleC <value>           Apply scale for C buffer. 0 = None, 1 = scalar                                       (Default value is: 0)
--scaleD <value>           Apply scale for D buffer. 0 = None, 1 = scalar                                       (Default value is: 0)
--scaleAlpha_vector        Apply scaleAlpha vector
--device_scalar_alpha      Read alpha as one scalar from device memory
--amaxScaleA               Apple scale for A buffer by abs max of A buffer
--amaxScaleB               Apple scale for B buffer by abs max of B buffer
--use_e                    Apply AUX output/ gradient input
--gradient                 Enable gradient
--grouped_gemm             Use grouped_gemm.
--use_user_args            Use UserArguments located in device memory for grouped gemm.
--device <value>           Set default device to be used for subsequent program runs                            (Default value is: 0)
--c_equal_d                C and D are stored in same memory
--workspace <value>        Set fixed workspace memory size (bytes) instead of using hipblaslt managed memory    (Default value is: 134217728)
--log_function_name        Function name precedes other items.
--function_filter <value>  Simple strstr filter on function name only without wildcards
--api_method <value>       Use extension API. c: C style API. mix: declaration with C hipblasLtMatmul Layout/Desc but set, initialize, and run the problem with C++ extension API. cpp: Using C++ extension API only. Options: c, mix, cpp.  (Default value is: c)
--print_kernel_info        Print solution, kernel name, solution index and SolutionUID.
--rotating <value>         Use rotating memory blocks for each iteration, size in MB.                           (Default value is: 0)
--use_gpu_timer            Use hipEventElapsedTime to profile elapsed time.                                    (Default value is: false)
--splitk <value>           [Tuning parameter] Set split K for a solution, 0 is use solution's default value. (Only support GEMM + api_method mix or cpp)
--wgm <value>              [Tuning parameter] Set workgroup mapping for a solution, 0 is use solution's default value. (Only support GEMM + api_method mix or cpp)
--flush                    Flush icache
--icache_rotate <value>    Load every code object N more times and run each kernel launch from the next copy, so no launch finds its code in the instruction cache. Sets HIPBLASLT_ICACHE_ROTATE_COPIES; 0 leaves the value as it is. (Default value is: 0)
--launch_prefetch_AB <value> With every GEMM launch, ask the command processor to load A and B, or the first rows of large ones, into GL2 before the kernel starts (gfx1250). Options: 0, 1, 2; see below. Sets HIPBLASLT_LAUNCH_PREFETCH_AB; without the option it keeps its value.
--sm_count_target <value>  Target compute-unit (CU) count for the matmul kernel selection and persistent-grid sizing. 0 (default) means use all CUs the device exposes. Negative values are rejected. (Default value is: 0)
--hybrid_assignment_policy <value>  Select the assignment policy for a Hybrid kernel: Default, DynamicWorkQueue, or Auto (case-sensitive). (Default value is: unset)
--streamk_tile_scheduling <value>  Legacy alias for hybrid_assignment_policy: off|0, on|1, or auto|2 (case-insensitive). (Default value is: unset)
--uniform_summation_order <value>  Set the handle-level request for every API method: off|0 or on|1. An explicit YAML case value overrides this option. When both are unset, the library default for the device applies.
--fast_accum <value>       Set HIPBLASLT_MATMUL_DESC_FAST_ACCUM on every matmul descriptor: off|0 or on|1. On is the library default. Off requests precise accumulation for FP8, BF8, MXFP8 and MXBF8 on gfx1250; --uniform_summation_order then selects the kernel. The C++ API has no equivalent, so --api_method cpp rejects off. An explicit YAML case value overrides this option.
--uniform_check <value>            none, row or column. row makes every row of op(A), C, E and the bias, scaleA and scaleAlpha vectors along M equal row 0, and checks after timing that every row of D is bitwise equal to row 0, adding the row_uniform (pass, FAIL or skip), row_uniform_bad_cols and row_uniform_first_row columns. column does the same along N (every column of op(B), C and E equal column 0 and the scaleB vector constant; every column of D equal column 0) and adds col_uniform, col_uniform_bad_rows and col_uniform_first_col; a row-major PyTorch X@W reaches hipBLASLt as W^T X^T, so equal rows of X are equal columns of op(B) and its output rows are columns of D. Check row and column in separate runs. A FAIL is also reported on stderr and does not stop the run. With uniform summation order on, a FAIL counts as a failed check for `--verify_strict`. Inputs that sum exactly in any order (rand_int, integer_exact, integer types, ...) get a warning, since a pass shows little. Also a YAML key. (Default value is: none)
--help |-h                 produces this help message
--version <value>          Prints the version number
```

`--hybrid_assignment_policy` controls the mode of an already selected Hybrid kernel:

| Policy | Legacy value | Behavior |
| --- | --- | --- |
| `Default` | `off` or `0` | Preserve the library default, including heuristic mode selection when `--sm_count_target` is positive. |
| `DynamicWorkQueue` | `on` or `1` | Force dynamic work-queue assignment. |
| `Auto` | `auto` or `2` | Always use the Origami heuristic to select static or dynamic assignment. |

SM-count and assignment-policy options apply to `--api_method c`, `mix`, and `cpp`,
with heuristic, explicit-index, or all-algorithm selection. The `mix` and `cpp` methods
also forward both options for grouped GEMMs. The separate `grouped_gemm_c` method currently
forwards only the SM-count request.
Omitting both policy options leaves the scheduling mode unset.
Matching old and new options are accepted; conflicting values are rejected.
These options do not select the kernel family or change the public C API names.
For debugging, `TENSILE_PERSISTENT_HYBRID_FORCE_MODE` overrides the policy: `-1` respects it,
`0` forces static assignment, and `1` forces dynamic assignment. Invalid values are ignored.
The legacy environment alias `TENSILE_STREAMK5_FORCE_MODE` remains supported;
the preferred environment name takes precedence when present.

`hipblaslt-bench`, `hipblaslt-sequence`, and `hipblaslt-api-overhead` exit with an error when
`HIPBLASLT_ADAPTIVE_SM_COUNT` is enabled without `HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE`, because the
adaptive hint can change the timed solution during a run. Set `HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE=<cus>`
to time the solution adaptive mode picks at that CU count, and add
`HIPBLASLT_ADAPTIVE_SM_COUNT_FORCE_PROBE=1` to include the probe cost.

# demo
Run fp32 GEMM with validation
```
./clients/hipblaslt-bench --precision f32_r -v
[0]:transA,transB,grouped_gemm,batch_count,m,n,k,alpha,lda,stride_a,beta,ldb,stride_b,ldc,stride_c,ldd,stride_d,a_type,b_type,c_type,d_type,compute_type,scaleA,scaleB,scaleC,scaleD,amaxD,activation_type,bias_vector,bias_type,hipblaslt-Gflops,hipblaslt-GB/s,us,CPU-Gflops,CPU-us,norm_error,atol,rtol
    N,N,0,1,128,128,128,1,128,16384,0,128,16384,128,16384,128,16384,f32_r,f32_r,f32_r,f32_r,f32_r,0,0,0,0,0,none,0,non-supported type,403.298,17.6063,10.4,0.0960059,43688,2.44879e-07,1e-05,1e-05
```

### What `-v` checks

`-v` (`--verify`) compares the GPU result D with a CPU reference computed from the same inputs, and adds three columns to the output.

- `norm_error` is the Frobenius norm of the difference divided by the Frobenius norm of the reference, summed over batches and gemms. It averages over each whole matrix, so a few wrong elements in a large result can still give a small value. When the problem also has E, a bias gradient or amaxD, their errors are added in too, so a large `norm_error` does not by itself mean that D is wrong; the failure lines below name the output.
- `atol` and `rtol` come from an element-wise check. It tries the pairs 1e-6, 1e-5, ..., 1e-1 for each, tightest `atol` first, and reports the first pair under which every element satisfies `|reference - result| <= atol + rtol * |result|`. With several batches, or the gemms of a grouped GEMM, the columns show the loosest pair any one matrix needed. `failed` means at least one element is outside even `atol 0.1 + rtol 0.1 * |result|`.

The norm check of D fails when any one batch's norm_error reaches the same limit `hipblaslt-test` uses for the GEMM. The limit is the largest tolerance among the output and both input types (1e-5 for f32, 0.01 for f16, 0.1 for bf16); f32 output with `c_f32_fast_bf16_r` uses at least 0.5. For example, f16 inputs with f32 output use 0.01. The bench and `hipblaslt-test` apply this limit per batch; `norm_error` still reports the sum. When a check fails, the bench prints one line per failing gemm to stderr, then a line naming the solution:
```
norm check failed for D of gemm 0: batch 2 has norm_error 0.408248, at or above the limit of 1e-05
allclose check failed for D of gemm 0: 1 of 96 elements are outside atol 0.1 + rtol 0.1 * |result|; the worst is batch 2, row 5, column 0: result 7, reference 2
the failed checks above are for solution 3 of 12 (library index 8805, kernel <kernel name>)
```

If D's type has no norm limit, or isn't one the norm check can compare, the bench prints that D was not verified and counts it as a failed check.

E is checked per batch with the same kind of norm limit as D. amaxD is checked once per GEMM: its single value is the maximum across all batches. Bias-gradient verification supports one batch; host verification rejects a bias-gradient problem with more than one batch before computing its reference. The bias gradient and amaxD use the tolerance of their own type. A failing one prints a line like D's, and the line naming the solution follows. These outputs are reported the same way when their type can't be compared.
```
norm check failed for the bias gradient of gemm 0: batch 0 has norm_error 2.44902, at or above the limit of 1e-05
```

With `norm_check_assert`, which YAML input enables by default and the command line and `--verify_strict` disable, the first failing norm check of D, E, the bias gradient or amaxD prints its line and then ends the run with exit code 1, before the line naming the solution.

By default the exit code is 0 whether or not a check fails. With `--verify_strict`, the bench exits with code 2 when any check of D failed. It counts the checks of D only: the checks of E, the bias gradient and amaxD, and `--ulp`, don't affect this exit code. Only the first launch of each solution is compared with the reference; the launches timed by `--iters` and `--cold_iters` are not checked.

Verification computes a CPU reference for each problem and copies and compares D on the host for each solution, including every selected datafile record. This work is outside the timed GEMM launches and can substantially increase the total runtime of `--algo_method all` sweeps.

To catch a solution that is wrong only on some launches, add `--post_bench_verify_iters N`. After timing each solution, the bench relaunches it N more times, untimed and without a co-tenant or cache flush, and compares each relaunch's D bit for bit with the first launch's D, which the checks above compared with the CPU. The timed launches themselves are not checked, so a fast timing says nothing about whether those launches were right. The comparison runs on the GPU after each relaunch, and the host doesn't synchronize between relaunches. A small compare kernel (and one capture kernel per copy of D) runs between two GEMMs, so the load isn't the same as in the timed loop. It needs a second copy of D in device memory. The option implies `--verify`, so it also computes the CPU reference for every problem.

When a relaunch differs, the bench prints how many of the N relaunches differed and, for the first one, how many elements changed and the first changed element with its old and new values, in hex and (when it isn't NaN) decoded. It names the solution by library index and kernel, as the first-launch check does. A difference counts as a failed check for `--verify_strict`, but it doesn't remove the solution from the ranking or from the `HIPBLASLT_TUNING_FILE` output, so read stderr before using a tuning result. The comparison is bitwise, so it fits solutions that give the same bits on every launch. A solution whose summation order changes from launch to launch (some split-K kernels that accumulate with atomics, for example) can differ by a few units in the last place and still be right, and it will be reported; there is no tolerance mode. If the first launch already failed the CPU check, the relaunches still run and are compared with that D, and the bench says so; a match then doesn't mean the result is right. Relaunches use the first rotation block only, and `--c_equal_d` with a nonzero beta is refused, since each launch then reads the D the previous launch wrote. With `--adaptive`, N stays the number given; it doesn't follow the number of timed launches. The relaunches run between solutions, so timings from a run with this option may not be comparable with timings from a run without it; this hasn't been measured.

### Cold instruction cache: `--flush` and `--icache_rotate`

A GEMM launched back to back finds its code in the instruction cache, which a workload that runs other kernels between its GEMMs does not. Two options time it without that advantage:

- `--flush` launches a kernel that invalidates the instruction cache (`s_icache_inv`) before each GEMM launch, and subtracts its time.
- `--icache_rotate N` makes the library load every code object N more times and run each kernel launch from the next copy, so each launch's code is at an address the instruction cache does not hold, the way a GEMM is launched after other kernels. No kernel runs between the GEMM launches. Each copy takes device memory for every code object loaded, and the library loads the copies when it loads the code object, outside the timed launches. If a copy cannot be loaded, the library warns and launches from the original code objects. A GEMM that runs on the rocRoller backend fails with this option, since rocRoller loads its kernels itself; set `HIPBLASLT_USE_ROCROLLER=0` to run it on TensileLite.

The two can be combined. `--icache_rotate` sets the environment variable `HIPBLASLT_ICACHE_ROTATE_COPIES`, which applies to every hipBLASLt process that reads it, such as `hipblaslt-test`. With rotation on, whether from the option or from the variable, the bench adds an `icache_rotate` column to the results, and the `hipblaslt-bench` command that the library logs for each GEMM includes `--icache_rotate N`; without it, the columns and the command are unchanged. With `HIPBLASLT_LOG_LEVEL=4` (info), the library also logs the number of copies when it sets up each device.

### Data prefetch at launch: `--launch_prefetch_AB`

On gfx1250 the command processor (CP) can load memory into the GL2 cache when it reads a kernel launch, while the previous kernel still runs. With `--launch_prefetch_AB` every GEMM launch asks it for A and B. Of a matrix of more than 4 MB, padding included, it asks for the rows that the first work-groups read, as many work-groups as can run at once. The kernels and their selection stay the same. This loads data, not instructions.

| Value | Prefetch of A and of B | Status |
|---|---|---|
| `0` | None | The default, the same as without the option and the variable |
| `1` | 1-D: a matrix of up to 4 MB whole. Of a larger one the rows as one contiguous range. Both in bursts of up to 512 KB, the most that a burst can hold | Works for up to 512 KB of A and of B, more needs the stride fix below |
| `2` | 2-D: a matrix of up to 4 MB whole, as with `1`. Of a larger one rows of up to 512 KB in total as one burst, else one burst per row, with the K tiles that are read first | The same as `1` up to 512 KB, more needs the stride fix below |

Stride fix: the launch descriptor defines the stride between bursts in units of 256 bytes, and HIP converts the bytes of its API to that. Current firmware reads the field as bytes, so all bursts of a region land on or right behind the first one. The unit has to be fixed in the firmware or in HIP. The library passes what the HIP API asks for.

It is off by default for three reasons. Without the stride fix only small GEMMs become faster. A launch with a prefetch takes the CP 0.44 us longer with the runtime of ROCm 10.3.0rc1, which makes the shortest GEMMs slower. And HIP cannot report whether the firmware prefetches at all, so a value other than `0` does not prove that it did: current firmware ignores, without an error, what the runtime of ROCm 10.2 sends.

- A matrix of more than 4 MB is prefetched only if K is contiguous in both A and B, as with `--transA T --transB N`.
- For first rows of more than 512 KB in total, `2` takes one contiguous range as well if the leading dimension is not a multiple of 256 bytes, or if the K tiles that are read first fill it.
- A strided batch without gaps, as with `stride_a` = m * `lda`, is prefetched like one matrix with the rows of all. Of a batch with gaps, `1` prefetches the first matrix only, and `2` one burst per matrix if the matrix is not larger than 512 KB and the stride is a multiple of 256 bytes.
- A and B together get at most 96 MB, the capacity of the GL2 cache.
- An array of batch pointers gets no prefetch, nor does a grouped GEMM or a launch that is captured into a HIP graph.

The K tiles that are read first, and what `2` takes of each row:

| Launch | Read first | Taken by `2` |
|---|---|---|
| GSU 1, or Stream-K without split tiles | The first 2 K tiles | These |
| GSU above 1 | The first 2 * GSU K tiles | These |
| K cut into consecutive parts: Stream-K with more work-groups than tiles, or a coalesced GSU | The first 2 K tiles of every part | These, as one burst per part, if the parts are equal and fill the leading dimension. Else the whole row, of a row longer than 512 KB the first 512 KB |

The option sets the environment variable `HIPBLASLT_LAUNCH_PREFETCH_AB`, which also works for every other hipBLASLt process, such as `hipblaslt-test`. When either one is set, the bench adds a `launch_prefetch_AB` column to the results, and with a prefetch the `hipblaslt-bench` command that the library logs for each GEMM includes the option.

Show the frequency with environment variable
```
HIPBLASLT_BENCH_FREQ=1 ./clients/hipblaslt-bench -m 16 -n 16 -k 4096 --transA T --transB N --a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r --activation_type none --compute_type f32_r
[0]:transA,transB,grouped_gemm,batch_count,m,n,k,alpha,lda,stride_a,beta,ldb,stride_b,ldc,stride_c,ldd,stride_d,a_type,b_type,c_type,d_type,compute_type,scaleA,scaleB,scaleC,scaleD,amaxD,swizzle_a,swizzle_b,activation_type,bias_vector,bias_type,aux_type,rotating_buffer,flush,use_gpu_timer,lowest_avg_freq,lowest_median_freq,avg_MCLK,median_MCLK,hipblaslt-Gflops,hipblaslt-GB/s,us
    T,N,0,1,16,16,4096,1,4096,65536,0,4096,65536,16,256,16,256,bf16_r,bf16_r,bf16_r,bf16_r,f32_r,0,0,0,0,0,0,0,none,0,bf16_r,bf16_r,0,0,0,191,191,2000,2000,275.941,32.1865,7.6
```
Show the multi-XCD frequencies with environment variable
```
HIPBLASLT_BENCH_FREQ_ALL=1 ./clients/hipblaslt-bench -m 16 -n 16 -k 4096 --transA T --transB N --a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r --activation_type none --compute_type f32_r
[0]:transA,transB,grouped_gemm,batch_count,m,n,k,alpha,lda,stride_a,beta,ldb,stride_b,ldc,stride_c,ldd,stride_d,a_type,b_type,c_type,d_type,compute_type,scaleA,scaleB,scaleC,scaleD,amaxD,swizzle_a,swizzle_b,activation_type,bias_vector,bias_type,aux_type,rotating_buffer,flush,use_gpu_timer,avg_freq0,avg_freq1,avg_freq2,avg_freq3,avg_freq4,avg_freq5,avg_freq6,avg_freq7,median_freq0,median_freq1,median_freq2,median_freq3,median_freq4,median_freq5,median_freq6,median_freq7,avg_MCLK,median_MCLK,hipblaslt-Gflops,hipblaslt-GB/s,us
    T,N,0,1,16,16,4096,1,4096,65536,0,4096,65536,16,256,16,256,bf16_r,bf16_r,bf16_r,bf16_r,f32_r,0,0,0,0,0,0,0,none,0,bf16_r,bf16_r,0,0,0,223,205,221,217,209,211,191,191,223,205,221,217,209,211,191,191,2000,2000,249.661,29.1211,8.4
```
Show the efficiency and other performance related args with environment variable
```
HIPBLASLT_BENCH_PERF=1 ./clients/hipblaslt-bench -m 4096 -n 4864 -k 32896 --transA N --transB N --a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r --compute_type f32_r --iters 416 --cold_iters 416 --use_gpu_timer
[0]:transA,transB,grouped_gemm,batch_count,m,n,k,alpha,lda,stride_a,beta,ldb,stride_b,ldc,stride_c,ldd,stride_d,a_type,b_type,c_type,d_type,compute_type,scaleA,scaleB,scaleC,scaleD,amaxD,swizzle_a,swizzle_b,activation_type,bias_vector,bias_type,aux_type,rotating_buffer,flush,use_gpu_timer,num_cu,tiles_per_cu,tile0_gran,tile1_gran,cu_gran,wave_gran,total_gran,mem_read_bytes,mem_write_bytes,lowest_avg_freq,lowest_median_freq,avg_MCLK,median_MCLK,efficiency,hipblaslt-Gflops,hipblaslt-GB/s,us
    N,N,0,1,4096,4864,32896,1,4096,134742016,0,32896,160006144,4096,19922944,4096,19922944,bf16_r,bf16_r,bf16_r,bf16_r,f32_r,0,0,0,0,0,0,0,none,0,bf16_r,bf16_r,0,0,1,256,0,0.984615,1,-nan,1,-nan,13312511180,119537664,1119,1205,2000,2000,92.3889,1.08405e+06,484.741,1209.14
```

## Adaptive timing

By default the benchmark runs `--cold_iters` warmups followed by a single timed
loop of `--iters` enqueues and reports the mean. Pass **`--adaptive`** to instead
take a distribution-based measurement that is robust to noise and lets fast
kernels accumulate more iterations automatically — without precomputing iteration
counts per problem. The fixed-count default is unchanged, so existing commands
behave exactly as before.

A *sample* is a batch of back-to-back iterations run with no synchronization
between them, timed only at its start and end (so the sample's per-iteration time
is that span divided by the batch size). The batch is sized from a quick warmup so
each sample spans roughly `--adaptive_sample_time` ms.

The run lasts **at least** the floor — `--adaptive_min_iters` and
`--adaptive_measure_time` — and **at most** the ceiling —
`--adaptive_max_measure_time` and `--adaptive_max_iters`. Past the floor, it stops on
the first of: the mean's relative standard error (stddev / mean / sqrt(n)) falling
below `--adaptive_noise_threshold` (**converged**, `status=converged`); or, when that
target cannot be met, the robust spread (IQR / median) flattening out so more samples
will not change the result (**stable**, `status=stable`) — a fallback for heavy-tailed
or unlocked-clock kernels; otherwise the ceiling (`status=noisy`). The stable fallback
is tuned by `--adaptive_stability_window` / `--adaptive_stability_interval` and can be
turned off with `--adaptive_stability_threshold 0` (a non-converging run then runs to
the ceiling and reports `noisy`). With `--adaptive_noise_threshold 0` both the
convergence check and the fallback are disabled, so the run goes to the ceiling and
`status` is `-`. A ceiling is required — at least one of
`--adaptive_max_measure_time` / `--adaptive_max_iters` must be > 0 (it is by default),
otherwise the run is rejected — so a non-converging run is always bounded. (To run a
fixed budget, set the floor and ceiling equal, e.g. `--adaptive_measure_time 200
--adaptive_max_measure_time 200`.)

The reported `us`/`Gflops` are the **median**; extra columns expose the distribution:
`batch`, `samples`, `hot_iters`, `mean_us`, `min_us`, `cv` (stddev/mean), `rel_iqr`
(interquartile range / median — a drift-robust dispersion measure), and `status`
(`converged` / `stable` / `noisy` / `-`). Convergence requires at least 10 samples so
the stddev is trustworthy.

`--adaptive` is the gate; the `--adaptive_*` options tune it and **require**
`--adaptive` (passing one without it is an error). Run `--help` for their current
default values.

Under `--adaptive`, warmup and per-sample batch size are determined adaptively, so
`--iters` and `--cold_iters` have no effect and **passing either with `--adaptive`
is an error** (use `--adaptive_warmup_time` for warmup and `--adaptive_sample_time`
to influence the batch). Without `--adaptive`, timing is the fixed-count
`--cold_iters` / `--iters` path and no distribution columns are printed.

Note on the statistic: the **median** is reported as the headline because it is
robust to the occasional slow sample (OS/power jitter, clock dips) that inflates the
mean on an unlocked GPU. The **mean** is kept as a column for comparison and matches
the fixed-count number exactly (where median, mean and min coincide).

```
./clients/hipblaslt-bench -m 4096 -n 4096 -k 4096 --transA N --transB T \
  --a_type bf16_r --b_type bf16_r --c_type bf16_r --d_type bf16_r --compute_type f32_r \
  --rotating 512 --adaptive
```
