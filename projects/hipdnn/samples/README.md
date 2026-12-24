# hipDNN Samples

## How to Build

1. **Prerequisites:**

   - A hipDNN installation that CMake can discover (via `find_package`), plus an engine plugin for the samples to load at runtime. If you are building hipDNN from source, see [Building the Samples](../docs/Building.md#building-the-samples) for how to build the samples against your build (the superbuild sets up hipDNN and the plugins together).
   - If you're new to hipDNN, see [Add hipDNN to your project](https://rocm.docs.amd.com/projects/hipdnn/en/latest/install/add-project.html) for project setup basics.
   - Follow the instructions in [Building.md](../docs/Building.md) to install the needed dependencies, compilers, and libraries for building hipDNN projects. Specifically:
     * CMake
     * Ninja
     * ROCm (for HIP runtime)
     * GoogleTest including GoogleMock, for the separately built example engine plugin's tests
   - A ROCm-compatible GPU is required to run the samples

2. **Build Samples:** From this `samples` directory:
   ```bash
   mkdir build && cd build
   cmake -G Ninja ..
   ninja
   ```
   - In the [developer image](../dockerfiles/README.md), GoogleTest/GoogleMock and spdlog are installed automatically in `/usr/local`, so no manual dependency download, install, additional prefix, or fetch flag is needed for those packages.

Outside the image, use a complete set of installed packages. From the `samples/build` directory, choose one configuration:

```bash
# Installed packages only, using absolute paths.
cmake -G Ninja -DALLOW_FETCH_DEPS=OFF \
    -DCMAKE_PREFIX_PATH="/path/to/hipdnn-install;/path/to/rocm;/path/to/dependencies" ..

# Alternatively, let the nested example plugin fetch missing GoogleTest.
cmake -G Ninja -DALLOW_FETCH_DEPS=ON \
    -DCMAKE_PREFIX_PATH="/path/to/hipdnn-install;/path/to/rocm;/path/to/dependencies" ..
```

The combined prefixes must provide the hipDNN frontend, test, plugin, data, and FlatBuffers SDK packages and their transitive dependencies (including FlatBuffers and nlohmann_json when enabled), HIP/HIPRTC, and GoogleTest including GoogleMock. A custom hipDNN install prefix alone is not necessarily sufficient. You can use `GTest_DIR` for an installed GoogleTest package instead of adding its prefix. The `ON` alternative only fetches GoogleTest, not hipDNN, HIP, or other SDK dependencies. This separate samples configure does not inherit the fetch setting from a previous hipDNN build; it forwards its own `ALLOW_FETCH_DEPS` to the nested plugin, including an explicit `OFF`.

The sample executables will be created in the `build/bin` directory. Each executable name has the prefix `hipdnn_sample_` (for example, `hipdnn_sample_conv_fprop`).

## Running Samples

The batchnorm, convolution, SDPA, and serialization samples use the shared parser in [`utils/Helpers.hpp`](./utils/Helpers.hpp). They accept these command line options:
- `--verify-cpu` (`-vc`) - Enable CPU reference validation of results
- `--dtype <fp32|fp16|bf16>` - Run only one data type (default: all three)
- `--layout <nchw|nhwc>` - Run only one layout (SDPA: `<bhsd|bshd>`)
- `--engine-id <id>` or `--engine-name <name>` - Prefer a specific engine
- `--help` (`-h`) - Displays help message and the full list of options for the sample

The knobs, autotune, dynamic, and cuDNN shim samples have their own options. Use `--help` where the sample supports it.

Example:
```bash
./build/bin/hipdnn_sample_conv_fprop --verify-cpu
```

## Profiling Samples

Samples can be profiled using ROCprofiler-SDK (`rocprofv3`), included in ROCm version 6.2 or later.

```bash
# Profile a sample with system trace and perfetto output format
rocprofv3 --sys-trace -f pftrace -o ./profile_output -- ./build/bin/hipdnn_sample_bn_inference
```

Since `rocprofv3` has limited host-side tracing, `hipDeviceSynchronize()` calls can be added to gauge granular performance.

```cpp
HIP_CHECK(hipDeviceSynchronize()); // Flush previous work and record in trace

HIPDNN_FE_CHECK(graph->execute(handle, variantPack, nullptr));

HIP_CHECK(hipDeviceSynchronize()); // Await completion and record in trace for approximate delta
```

## Available Samples

The batchnorm, convolution, SDPA, and serialization samples are templated for mixed-precision execution with Fp32, Fp16, and Bfp16 input/output data types, with Fp32 intermediate accumulation.

> [!TIP]
> 💡 Set `HIPDNN_LOG_LEVEL=info` to observe detailed logs from the samples.

The current samples include:


### [**`BnInference`**](./batchnorm/BnInference.cpp)

Executes a single-node batch normalization inference graph on a 4D input tensor using inverse variance.

- It normalizes each dimension of the input tensor `x` of shape `(N, C, H, W)`, using pre-calculated population statistics (mean and inverse variance). The result is then transformed by the learned parameters `scale` and `bias`, each with shape `(1, C, 1, 1)`:
    ```python
    y = scale * ((x - mean) * inv_variance) + bias
    ```

### [**`BnInferenceWithVariance`**](./batchnorm/BnInferenceWithVariance.cpp)

Executes a single-node batch normalization inference with variance graph on a 4D input tensor.

- It normalizes each dimension of the input tensor `x` of shape `(N, C, H, W)`, using pre-calculated population statistics. The result is then transformed by the learned parameters `scale` and `bias`, each with shape `(1, C, 1, 1)` to enable broadcasting over the batch (N) and spatial (H, W) dimensions. At a high-level, the following element-wise linear transformation is broadcast over the batch and spatial dimensions:
    ```python
    y = scale * ((x - mean) / sqrt(variance + epsilon)) + bias
    ```

### [**`BnTraining`**](./batchnorm/BnTraining.cpp)

Executes the forward pass of a batch normalization training graph on a 4D input tensor.
- For an input `x` of shape `(N, C, H, W)`, the mean and variance are calculated over the `N`, `H`, and `W` dimensions for each of the `C` channels, resulting in a `mean` and `inv_variance` of shape `(1, C, 1, 1)`. It then transforms the input and updates the running statistics:
    ```python
    y = scale * ((x - mean) * inv_variance) + bias
    next_running_mean = (1 - momentum) * prev_running_mean + momentum * batch_mean
    next_running_variance = (1 - momentum) * prev_running_variance + momentum * batch_variance
    ```
- The graph outputs the normalized tensor `y`, along with the batch mean/variance (`mean`, `inv_variance`) required for the backward pass, and the updated population statistics (`next_running_mean`, `next_running_variance`) required for inference.

### [**`FusedBnTrainingActiv`**](./batchnorm/FusedBnTrainingActiv.cpp)

Executes a fused batch normalization training and activation graph.

The fused graph consists of two operations:

1. **Batchnorm Training**: Normalizes input `x` using batch statistics, updates running statistics (optional), and outputs saved mean and inverse variance.
   ```python
   y_bn = scale * ((x - mean) * inv_variance) + bias
   ```

2. **Activation (ReLU)**: Applies ReLU activation
   ```python
   y = relu(y_bn) = max(y_bn, 0)
   ```

**Key Features:**
- Demonstrates fusion of batch normalization training and activation
- Supports both full training (updating running stats) and batch-stats-only modes
- Uses `CpuReferenceGraphExecutor` for validation

### [**`BnBackward`**](./batchnorm/BnBackward.cpp)

Executes the backward pass of a batch normalization graph to compute gradients of the loss function.
- Given the upstream gradient `dy` of shape `(N, C, H, W)`, the downstream learnable gradients are computed with the chain-rule over the batch and spatial dimensions (`N, H, W`) using saved batch statistics:
    ```python
    dbias = sum(dy)
    x_hat = (x - mean) * inv_variance
    dscale = sum(dy * x_hat)
    dx = (scale * inv_variance) * (dy - (dbias + x_hat * dscale) / nhw)
    ```
    where `nhw = N * H * W` is the number of elements averaged per channel.

### [**`FusedBnInfDReluBnBwd`**](./batchnorm/FusedBnInfDReluBnBwd.cpp)

Executes a fused 3-operation graph demonstrating batchnorm inference followed by activation backward and batchnorm backward passes.

The fused graph consists of three operations:

1. **Batchnorm Inference (Forward)**: Normalizes input `x` using saved statistics
   ```python
   bn_y = scale * ((x - mean) * inv_variance) + bias
   ```

2. **Activation Backward (ReLU)**: Computes gradient through ReLU activation
   ```python
   # ReLU backward: gradient flows through only where forward output was positive
   dx_drelu[i] = dy[i] if bn_y[i] > 0 else 0
   ```

3. **Batchnorm Backward**: Computes gradients with respect to inputs and parameters
   ```python
   dbias = sum(dx_drelu)
   x_hat = (x - mean) * inv_variance
   dscale = sum(dx_drelu * x_hat)
   dx = (scale * inv_variance) * (dx_drelu - (dbias + x_hat * dscale) / nhw)
   ```

**Key Features:**
- Demonstrates multi-operation graph fusion with virtual intermediate tensors
- The intermediate outputs (`bn_y` and `dx_drelu`) are marked as virtual, allowing the backend to optimize memory usage
- Uses `CpuReferenceGraphExecutor` for validation, which executes the entire fused graph on CPU

**Graph Flow:**
```
Inputs: x, dy, scale, bias, mean, inv_variance
        ↓
    bn_y = batchnorm_inference(x, mean, inv_variance, scale, bias)
        ↓ (virtual tensor)
    dx_drelu = activation_backward(bn_y, dy)
        ↓ (virtual tensor)
    [dx, dscale, dbias] = batchnorm_backward(dx_drelu, x, scale, mean, inv_variance)
        ↓
Outputs: dx, dscale, dbias
```

### [**`FusedBnInferenceActiv`**](./batchnorm/FusedBnInferenceActiv.cpp)

Executes a fused batch normalization inference and activation graph.

The fused graph consists of two operations:

1. **Batchnorm Inference**: Normalizes input `x` using saved statistics (mean and inverse variance)
   ```python
   bn_y = scale * ((x - mean) * inv_variance) + bias
   ```

2. **Activation (ReLU)**: Applies ReLU activation
   ```python
   y = relu(bn_y) = max(bn_y, 0)
   ```

**Key Features:**
- Demonstrates fusion of batch normalization inference and activation
- Uses `CpuReferenceGraphExecutor` for validation

### [**`FusedBnInferenceVarianceActiv`**](./batchnorm/FusedBnInferenceVarianceActiv.cpp)

Executes a fused batch normalization inference (with variance) and activation graph.

The fused graph consists of two operations:

1. **Batchnorm Inference (with Variance)**: Normalizes input `x` using saved statistics (mean and variance)
   ```python
   bn_y = scale * ((x - mean) / sqrt(variance + epsilon)) + bias
   ```

2. **Activation (ReLU)**: Applies ReLU activation
   ```python
   y = relu(bn_y) = max(bn_y, 0)
   ```

**Key Features:**
- Demonstrates fusion of batch normalization inference (using variance input) and activation
- Uses `CpuReferenceGraphExecutor` for validation

### [**`ConvFprop`**](./convolution/ConvFprop.cpp)

Executes the forward pass of a 2D convolution operation on a 4D input tensor.

- For an input tensor `x` of shape `(N, C, H_in, W_in)` and a filter tensor `w` of shape `(K, C, R, S)`, the convolution operation computes the output tensor `y` of shape `(N, K, H_out, W_out)`. At a high-level, each output element is computed by the following summation over input channels and filter spatial positions:

    ```python
    y[n, k, p, q] = sum(sum(sum(x[n, c, h, w] * w[k, c, r, s]
                                for c in range(C))
                            for r in range(R))
                        for s in range(S))
    ```

    where the input spatial indices `(h, w)` are determined by the output position `(p, q)`, stride, padding, and dilation:

    ```python
    h = p * stride_h - pad_h + r * dilation_h
    w = q * stride_w - pad_w + s * dilation_w
    ```

    The output spatial dimensions are calculated as:

    ```python
    H_out = floor((H_in + 2*pad_h - dilation_h*(R - 1) - 1) / stride_h) + 1
    W_out = floor((W_in + 2*pad_w - dilation_w*(S - 1) - 1) / stride_w) + 1
    ```

### [**`ConvDgrad`**](./convolution/ConvDgrad.cpp)

Executes the backward pass (data gradient) of a 2D convolution operation to compute input gradients.

- For an output gradient tensor `dy` of shape `(N, K, H_out, W_out)` and a filter tensor `w` of shape `(K, C, R, S)`, the convolution backward data operation computes the input gradient tensor `dx` of shape `(N, C, H_in, W_in)`. At a high-level, each input gradient element is computed by accumulating contributions from all output gradients that were influenced by that input position:

    ```python
    dx[n, c, h, w] = sum(sum(sum(dy[n, k, p, q] * w[k, c, r, s]
                                 for k in range(K))
                             for r in range(R))
                         for s in range(S))
    ```

    where for each input position `(h, w)` and filter position `(r, s)`, the corresponding output position `(p, q)` that contribute is computed as:

    ```python
    p = (h + pad_h - r * dilation_h) / stride_h  # must be integer in [0, H_out)
    q = (w + pad_w - s * dilation_w) / stride_w  # must be integer in [0, W_out)
    ```
    Only positions where both divisions yield integers within the valid output range contribute to the gradient.

    The input gradient dimensions are calculated as the inverse of the forward convolution:

    ```python
    H_in = stride_h * (H_out - 1) + dilation_h * (R - 1) + 1 - 2*pad_h
    W_in = stride_w * (W_out - 1) + dilation_w * (S - 1) + 1 - 2*pad_w
    ```

### [**`ConvWgrad`**](./convolution/ConvWgrad.cpp)

Executes the backward pass (filter gradient) of a 2D convolution operation to compute filter gradients.

- For an output gradient tensor `dy` of shape `(N, K, H_out, W_out)` and an input tensor `x` of shape `(N, C, H_in, W_in)`, the convolution backward filter operation computes the filter gradient tensor `dw` of shape `(K, C, R, S)`. At a high-level, each filter gradient element is computed by accumulating contributions from all batch samples and valid spatial positions:

    ```python
    dw[k, c, r, s] = sum(sum(sum(dy[n, k, p, q] * x[n, c, h, w]
                                 for n in range(N))
                             for p in range(H_out))
                         for q in range(W_out))
    ```

    where for each output position `(p, q)` and filter position `(r, s)`, the corresponding input position `(h, w)` is computed as:

    ```python
    h = p * stride_h - pad_h + r * dilation_h
    w = q * stride_w - pad_w + s * dilation_w
    ```

    For each valid output position, the input position `(h, w)` must fall within the input bounds `[0, H_in) × [0, W_in)` to contribute to the gradient. Input positions outside these bounds (from padding regions) do not contribute.

    The filter gradient dimensions match the original filter tensor from the forward pass:

    ```python
    dw.shape = w.shape = (K, C, R, S)
    ```

    where:
    - `K` = number of output channels (filters)
    - `C` = number of input channels per filter
    - `R, S` = filter spatial dimensions (height, width)

### [**`ConvFpropDeterministic`**](./convolution/ConvFpropDeterministic.cpp)

Executes a deterministic forward pass of a 2D convolution operation. This sample specifically targets the deterministic engine variant (`MIOPEN_ENGINE_DETERMINISTIC`), which guarantees bit-reproducible results across runs at a potential performance cost. This is useful for debugging and validation scenarios where exact reproducibility is required.

### [**`FusedConvFpropBiasActiv`**](./convolution/FusedConvFpropBiasActiv.cpp)

Executes a fused convolution forward pass with bias addition and activation function in a single graph.

The fused graph consists of three operations:

1. **Convolution Forward**: Performs standard 2D convolution
2. **Pointwise Add (Bias)**: Adds a per-channel bias vector to the convolution output
3. **Activation**: Applies an activation function (clamped ReLU) to the result

This demonstrates a common deep learning pattern where convolution, bias, and activation are fused into a single graph for improved performance.

### [**`FusedConvFpropActiv`**](./convolution/FusedConvFpropActiv.cpp)

Executes a fused convolution forward pass with activation function in a single graph.

The fused graph consists of two operations:

1. **Convolution Forward**: Performs standard convolution
    ```python
    conv_y = conv(x, w, stride, padding, dilation)
    ```

2. **Activation (Clamped ReLU)**: Applies ReLU activation with upper and lower clipping bounds to convolution output
    ```python
    y = clamp(relu(conv_y), lower_clip, upper_clip) = min(max(conv_y, lower_clip), upper_clip)
    ```

**Key Features:**
- Demonstrates kernel fusion by combining convolution and activation in a single graph
- The intermediate convolution output (`conv_y`) is marked as virtual, allowing the backend to optimize memory usage and potentially fuse operations
- Shows performance benefits of operation fusion compared to separate kernel launches
- Uses `CpuReferenceGraphExecutor` for validation, which executes the entire fused graph on CPU

**Graph Flow:**
```
Inputs: x (input tensor), w (filter weights)
          ↓
     conv_y = convolution_forward(x, w, stride, padding, dilation)
          ↓ (virtual tensor)
     y = activation_forward(conv_y, mode=RELU, lower_clip=0.2, upper_clip=0.7)
          ↓
Output: y (activated convolution result)
```

**Performance Benefits:**
- Reduces memory bandwidth by avoiding intermediate tensor writes/reads
- Eliminates kernel launch overhead between operations
- Enables better cache utilization by processing data in a single pass

### [**`SdpaFprop`**](./sdpa/SdpaFprop.cpp)

Executes the forward pass of a scaled dot-product attention (SDPA) operation on rank-4 input tensors.

- For query `Q`, key `K`, and value `V` tensors of shape `(B, H, S, D)`, the attention output is computed as:

    ```python
    O = softmax(scale * Q @ K^T) @ V
    ```

    where:
    - `B` = batch size
    - `H` = number of attention heads
    - `S` = sequence length
    - `D` = head dimension
    - `scale` = the attention scale; the sample sets `1/sqrt(D)`. A graph that sets no scale gets 1.0 (no scaling).

- Supports both `BHSD` (row-major) and `BSHD` (sequence-major) memory layouts via strides.
- Configurations without engine support are gracefully skipped.
- Built only when hipDNN is configured with `HIPDNN_ENABLE_SDPA`.

### [**`SdpaBprop`**](./sdpa/SdpaBprop.cpp)

Executes the backward pass of a scaled dot-product attention (SDPA) operation on rank-4 dense tensors to compute gradients with respect to `Q`, `K`, and `V`.

- Given forward inputs `Q`, `K`, `V`, forward output `O`, upstream gradient `dO` of shape `(B, H, S, D)`, and forward softmax statistics `Stats` (natural-log log-sum-exp `max(s) + log(sum(exp(s - max(s))))` in `FP32` with shape `(B, H, S, 1)` and packed `BHSD` strides), the backward pass computes:

    ```python
    P = exp(scale * Q @ K^T - Stats)
    D = rowsum(dO * O)
    dV = P^T @ dO
    dP = dO @ V^T
    dS = P * (dP - D)
    dQ = scale * (dS @ K)
    dK = scale * (dS^T @ Q)
    ```

- Supports `fp32`, `fp16`, and `bf16` in both `BHSD` (row-major) and `BSHD` (sequence-major) layouts via explicit output strides on `dQ`, `dK`, and `dV`.
- Supports both compile-time constant `attn_scale` (`1/sqrt(D)`) and `--runtime-pass-by-value` (re-executing the same built graph with an updated scale of `1.0`).
- Generates forward `O` and `Stats` on the CPU reference (`CpuFpReferenceSdpa::forward`) and validates `dQ`, `dK`, and `dV` against `CpuFpReferenceSdpa::backward` under `--verify-cpu`, reporting the selected engine on each validated pass.
- Configurations without engine support are gracefully skipped.
- Built only when hipDNN is configured with `HIPDNN_ENABLE_SDPA`.

### [**`SdpaRaggedBprop`**](./sdpa/SdpaRaggedBprop.cpp)

Executes the backward pass of a variable-length (ragged) scaled dot-product attention operation using `RaggedTensor` buffers in `BSHD` physical layout over `BHSD` logical dimensions `(B, H, S_max, D)`.

- Uses `INT32` `[B + 1, 1, 1, 1]` ragged offset tables storing cumulative token offsets with inter-batch padding gaps, scaled to element offsets via `set_ragged_offset_multiplier(...)`:
  - `qRaggedAttr` is shared across `Q`, `O`, `dO`, `dQ` (`multiplier = H * D`) and ragged `Stats` (`multiplier = H`).
  - `kvRaggedAttr` is shared across `K`, `V`, `dK`, and `dV` (`multiplier = H * D`).
- Uses token-major `TH` strides `{S_MAX * H, 1, H, 1}` for the `FP32` ragged `Stats` tensor so every batch start stays 16-byte aligned for arbitrary integer token offsets, and supplies `padding_mask = true` with `seq_len_q` and `seq_len_kv` (`INT32` `[B, 1, 1, 1]`).
- Produces `O` and `Stats` via `CpuFpReferenceSdpaRagged::forward`; under `--verify-cpu`, validates live `dQ`, `dK`, and `dV` rows via `CpuReferenceGraphExecutor` and verifies that sentinel values in inter-batch padding gap rows remain untouched.
- Iterates `fp32`, `fp16`, and `bf16`; configurations without engine support are gracefully skipped.
- Built only when hipDNN is configured with `HIPDNN_ENABLE_SDPA`.

### [**`SerializationRoundTrip`**](./serialization/SerializationRoundTrip.cpp)

Demonstrates graph serialization and deserialization (round-trip) using hipDNN's JSON and binary serialization formats. The sample builds a convolution forward graph, serializes and deserializes it in both formats, then executes the deserialized graphs to verify correctness. This shows how graphs can be saved, transmitted, and restored for deployment or caching scenarios.

### [**`KnobsUsage`**](./knobs/KnobsUsage.cpp)

Demonstrates how to use hipDNN's engine configuration knobs system for runtime parameter tuning.

**What This Sample Shows:**
1. **Querying Available Knobs**: How to discover what knobs an engine supports (`get_knobs_for_engine` and `get_knob_lookup_for_engine`)
2. **Knob Metadata**: Understanding knob types, constraints, and default values
3. **Setting Knob Values**: Creating execution plans with custom knob settings (`create_execution_plan_ext`)
4. **Knob Validation**: Validating settings against knob constraints (`Knob::validate`)
5. **Real Execution**: Running a batchnorm inference graph with default or benchmarking knob settings

**Common Knobs:**
- `global.benchmarking` (int64, 0-1): Enable MIOpen kernel benchmarking for optimal performance
- `global.workspace_size_limit` (int64, dynamic): Limit workspace memory for convolution operations

**Usage:**
```bash
./build/bin/hipdnn_sample_knobs_usage              # Run all demonstrations with default knobs
./build/bin/hipdnn_sample_knobs_usage --benchmark  # Execute with global.benchmarking=1
```

**Key Features:**
- Demonstration of the knobs API
- Shows both query and configuration workflows
- Demonstrates validation and error handling
- Includes real graph execution with the selected knob configuration
- Educational sample with console output

**Sample Output Sections:**
- `Querying Knobs (vector)`: List available knobs and their metadata
- `Querying Knobs (map)`: Use the knob lookup map for a specific knob
- `Setting KnobSettings`: Create an execution plan with custom knob values
- `Validating KnobSettings`: Validate knob settings against constraints
- `Execution OK`: Execute the graph and print the first output values

**Related Documentation:**
- [hipDNN Knobs Documentation](../docs/Knobs.md) - Complete knobs guide
- [HowTo Guide](../docs/HowTo.md#configuring-engine-knobs) - Quick start
- [MIOpen Provider Knobs](../../../dnn-providers/miopen-provider/docs/Knobs.md) - Provider-specific knobs

> [!NOTE]
> This sample is educational and demonstrates the knobs API. It is not a performance benchmark or validation test.

### [**`AutotuneSample`**](./autotune/AutotuneSample.cpp)

Demonstrates the hipDNN autotune API end-to-end on a convolution graph. The target is `hipdnn_sample_autotune`.

The sample runs six scenarios. Use `--scenario=N` to run only one:
1. Quick autotune (`add_all_engines`, then autotune and execute)
2. Exhaustive autotune with a ranked result table
3. Filtered autotune (`get_engine_configs`, workspace filter, `add_engine_configs`)
4. Autotune with `AutotuneStorageConfig` to save results to a config file
5. Compiled-plan autotune (`create_execution_plans`, `build_plans`, autotune)
6. Manual benchmark loop with timing and workspace filtering

Other options: `--large` (larger tensors), `--strategy=stable|average`, and `--iterations=N`. The sample accepts `--verify-cpu` but ignores it.

### [**`DynamicBackendLoading`**](./dynamic/DynamicBackendLoading.cpp)

Shows the runtime-load frontend target `hipdnn_frontend_dynamic`. The sample links only `hipdnn_frontend_dynamic`, not `libhipdnn_backend`. Creating the handle opens the backend at runtime. The sample runs an all-ones 1x1 convolution and checks that each output element equals the input channel count. The target is `hipdnn_sample_dynamic_backend_loading`. It takes no options.

## cuDNN Compatibility Shim Samples

Built when hipDNN is built with `-DHIPDNN_ENABLE_CUDNN_COMPATIBILITY=ON`, or, in a standalone samples build, when the installed `hipdnn_frontend` provides the `cudnn_compatibility` component. They use cuDNN frontend spellings through the compatibility layer; see the [cuDNN compatibility layer guide](../docs/cudnn-shim.md).

- [`cudnn_shim/ConvFprop.cpp`](./cudnn_shim/ConvFprop.cpp): builds and validates a convolution forward graph (host only).
- [`cudnn_shim/Matmul.cpp`](./cudnn_shim/Matmul.cpp): builds and validates a batched matmul graph (host only).
- [`cudnn_shim/Layernorm.cpp`](./cudnn_shim/Layernorm.cpp): builds and validates a layernorm forward graph (host only).
- [`cudnn_shim/Pointwise.cpp`](./cudnn_shim/Pointwise.cpp): builds and validates a binary pointwise graph (host only).
- [`cudnn_shim/SdpaRoundTrip.cpp`](./cudnn_shim/SdpaRoundTrip.cpp): builds and validates an SDPA forward graph (host only; also needs `HIPDNN_ENABLE_SDPA`).
- [`cudnn_shim/HipifyConvFprop.cpp`](./cudnn_shim/HipifyConvFprop.cpp): a cuDNN frontend convolution forward program after textual hipify, with each rewritten line marked `// cuDNN:`. Runs on a GPU and checks the output.
- [`cudnn_shim/ConvFpropV8.cpp`](./cudnn_shim/ConvFpropV8.cpp): a convolution forward built with the v0.x builders (cuDNN v8 API). Runs on a GPU and checks the output; `--overhead` reports the compatibility layer's per-call cost, and `--enforce-budget` makes that report fail when over budget.
- [`cudnn_shim/ConvDgradV8.cpp`](./cudnn_shim/ConvDgradV8.cpp), [`cudnn_shim/ConvWgradV8.cpp`](./cudnn_shim/ConvWgradV8.cpp): convolution backward data and backward filter built the way PyTorch builds them. Run on a GPU and check the output. Each also tries a true-convolution (`CUDNN_CONVOLUTION`) and an asymmetric-padding variant; MIOpen rejects both, so they are skipped and their output has not been checked on any provider.
- [`cudnn_shim/ConvBiasReluV8.cpp`](./cudnn_shim/ConvBiasReluV8.cpp): a fused convolution, bias and ReLU built with the v0.x builders. Runs on a GPU and checks the output. Its ctest waives the floor on gfx90a, where the MIOpen provider disables conv + bias + activation fusion ([rocm-libraries#5409](https://github.com/ROCm/rocm-libraries/issues/5409)).
- [`cudnn_shim/MatmulBiasActV8.cpp`](./cudnn_shim/MatmulBiasActV8.cpp): a matmul with bias and activation built with the v0.x builders. Runs on a GPU and checks the output when the hipBLASLt provider is loaded; skipped elsewhere, including gfx115x on Windows, where hipBLASLt declines matmul.
- [`cudnn_shim/PointwiseReluV8.cpp`](./cudnn_shim/PointwiseReluV8.cpp): a pointwise ReLU built with the v0.x builders. Runs on a GPU and checks the output; the bf16 variants have no MIOpen engine and are skipped.
- [`cudnn_shim/BatchnormV8.cpp`](./cudnn_shim/BatchnormV8.cpp): batch norm forward training and backward built with the v0.x norm builders. Runs on a GPU and checks the output.
- [`cudnn_shim/LayernormV8.cpp`](./cudnn_shim/LayernormV8.cpp), [`cudnn_shim/ResampleV8.cpp`](./cudnn_shim/ResampleV8.cpp): layer norm forward training and backward, and average and max pooling forward and backward, built with the v0.x builders. Run on a GPU and check the output only when hip-kernel-provider is loaded; skipped otherwise.
- [`cudnn_shim/ReductionV8.cpp`](./cudnn_shim/ReductionV8.cpp): per-channel ADD and MAX reductions built with the v0.x builders. y is always fp32, and the MIOpen provider needs x and y in one data type, so it runs the fp32 variants, whose output is checked against the CPU reference; the fp16 and bf16 variants find no engine and are skipped.

The v8 samples print `RESULT ran=<n> skipped=<m>`; a variant with no applicable engine is skipped, and a sample in which no variant ran prints `SKIPPED`. `--require-ran <n>` fails the run when fewer than `n` variants ran, and `--require-variant <name>` (repeatable) fails it when the named variant did not run; the name is the one a `Skipping variant:` line shows, without a parenthesized note after it, such as resample backward max-pooling's `(needs the forward plan for its index)`. `--waive-arch <stem>` (repeatable) drops both checks on a device whose base arch, without feature suffixes, starts with the stem: `gfx90a` matches `gfx90a:xnack+`, and `gfx11` matches every gfx11 device. The run prints `NOTE: floor waived on <arch> (--waive-arch <stem>)`, and numeric mismatches still fail it. They run the heuristics' first engine config, so they reject `--engine-id` and `--engine-name`.

Each v8 ctest passes a floor, the number of fp32 variants MIOpen runs on every device unless the test waives that device's arch, and, where the floor is above 0, names fp32 NCHW variants that must run (see `CMakeLists.txt`). Matmul needs the hipBLASLt provider, and layer norm and resample need hip-kernel-provider. TheRock's `hipdnn-samples` job loads only the MIOpen provider, so these three samples report Skipped there and their floors are 0. A TheRock change makes that job load the hipBLASLt and hip-kernel providers; their floors rise once the TheRock version that rocm-libraries CI uses includes it. The `hipdnn-samples` superbuild preset builds the hipBLASLt provider but not hip-kernel-provider.
