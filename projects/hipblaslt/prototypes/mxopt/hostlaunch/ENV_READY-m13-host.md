# m13 host environment

Use `smci355-ccs-aus-m13-29.cs-aus.dcgpu` directly. [WORKFLOW.md](WORKFLOW.md) and [m13common.md](m13common.md) supersede the container and private-prefix-copy recipe in ENV_READY-m13.md. Use the single immutable CI ROCm installation plus an agent-owned overlay containing only rebuilt libraries; create venvs with uv and reuse the host's uv cache. Do not create containers, install another ROCm nightly, or modify the shared installation.

The shared installation is `/dev/shm/rkayaith-m13env-20261215/shared/develop-rocm`, complete CI run 49362767512 attempt 2, source `9e4b647c6c8197473d3f0ebf4e3ffae66becb370`. Runtime archives are `/dev/shm/rkayaith-m13env-20261215/venv/archives`. Exact package source URLs, versions and SHA256 values are in [hostlaunch/python-packages.json](hostlaunch/python-packages.json): Torch `2.16.0a0+rocm10.3.0a20261127`, rocm and rocm-sdk packages `10.3.0a20261127`, FlyDSL `0.4.0`, Triton `3.9.0+gitb7ddcf86.rocm10.3.0a20261127`. AITER is the shared source `/dev/shm/rkayaith-m13env-20261215/shared/env/sources/aiter`, revision `78f416704fa989cc9db3765bcdccc10f89e8afb8`, with its shipped FlyDSL vLLM config. Native baseline SHA256: `libamdhip64.so = 502c71d5f396bbb9ea881f70f25129c34bb332fab3797af2319187dc9955f1d9`, `libhipblaslt.so = 0bece06b809bab5905759a4ccf51a726ff2d204405dbc23e701a704a3bcbfcf0`.

The following is the reusable host recipe. Choose your own task directory and an explicitly assigned physical GPU. Keep agent-owned data below 30 GB remotely and 5 GB locally; keep at least 50 GiB free on the remote root filesystem.

```bash
task_root="$HOME/aiter-custom-hipblaslt-image/round8/<task>"
physical_gpu=<assigned-physical-GPU>
shared_rocm=/dev/shm/rkayaith-m13env-20261215/shared/develop-rocm
mkdir -p "$task_root/tools" "$task_root/overlay/lib" "$task_root/tmp"
# Reuse the installed uv binary when available; hostlaunch's exact version is 0.13.16.
# Install the pinned uv release into your own task root if it is not already available.
mkdir -p "$task_root/tools"
curl -fL https://github.com/astral-sh/uv/releases/download/0.13.16/uv-x86_64-unknown-linux-gnu.tar.gz -o "$task_root/tools/uv.tar.gz"
tar -xzf "$task_root/tools/uv.tar.gz" -C "$task_root/tools"
uv="$task_root/tools/uv-x86_64-unknown-linux-gnu/uv"
"$uv" --version  # uv 0.13.16
export UV_CACHE_DIR="$HOME/.cache/uv" UV_LINK_MODE=hardlink
export UV_PYTHON_INSTALL_DIR="$HOME/.local/share/uv/python"
"$uv" venv --python 3.12.16 "$task_root/runtime-venv"
# Copy python-packages.json and install_host_runtime.py from round8/hostlaunch/ into your root.
# The installer expects tools/uv-x86_64-unknown-linux-gnu/uv; provide a symlink to the shared binary if necessary.
mkdir -p "$task_root/tools/uv-x86_64-unknown-linux-gnu"
# If you reuse an external uv binary instead, link it at this installer path.
"$task_root/runtime-venv/bin/python" "$task_root/install_host_runtime.py" "$task_root"
export ROCM_PATH="$shared_rocm" HIP_PATH="$shared_rocm" ROCM_HOME="$shared_rocm"
export PATH="$task_root/runtime-venv/bin:$shared_rocm/bin:$shared_rocm/llvm/bin:$PATH"
export LD_LIBRARY_PATH="$task_root/overlay/lib:$shared_rocm/lib:$shared_rocm/lib/rocm_sysdeps/lib:$shared_rocm/llvm/lib:$shared_rocm/lib/host-math/lib"
unset CPATH CPLUS_INCLUDE_PATH AITER_HIPBLASLT_PATH HIPBLASLT_TENSILE_LIBPATH
mkdir -p "$task_root/runtime-tools"
# Copy overlay_sdk.py into runtime-tools when using a rebuilt hipBLASLt overlay.
export PYTHONPATH="$task_root/runtime-tools:/dev/shm/rkayaith-m13env-20261215/shared/env/sources/aiter"
export TMPDIR="$task_root/tmp"
export AITER_JIT_DIR="$task_root/aiter-cache" TRITON_CACHE_DIR="$task_root/triton-cache"
export FLYDSL_RUNTIME_CACHE_DIR="$task_root/flydsl-cache" AMD_COMGR_CACHE_DIR="$task_root/comgr-cache"
export ROCR_VISIBLE_DEVICES="$physical_gpu" HIP_VISIBLE_DEVICES=0 HIP_ONLINE_TUNING=0
# Recheck the assigned GPU's utilization, memory and process ownership before first use.
"$shared_rocm/bin/rocm-smi" --showbus --showuniqueid --showuse --showmeminfo vram --showpids --json
# Copy smoke_host.py from round8/hostlaunch/ into your root.
"$task_root/runtime-venv/bin/python" "$task_root/smoke_host.py" "$task_root"
```

Expected installation output: `HOST_RUNTIME_INSTALLED`. The installer verifies the pinned archives, calls `uv pip install`, and replaces native `_rocm_sdk*` package trees with symlinks into the shared ROCm installation. Before reinstalling it unlinks its own native adapters so uv cannot traverse the read-only shared installation. Do not omit this adapter: loading native libraries directly from ROCm wheels would introduce a second ROCm installation. The cache must be on the same filesystem as the venv so uv can hardlink packages.

Expected smoke output: `HOST_SMOKE_PASS`, Torch and FlyDSL versions exactly as above, `pass_: true`, one logical GPU and native ROCm libraries mapped from the shared installation. If an overlay is active, only the explicitly rebuilt libraries may map from `<task_root>/overlay/lib`. Verify `/proc/<pid>/maps`; neither `/opt/rocm` nor native `_rocm_sdk*` wheel libraries may appear. Select each case's overlay through LD_LIBRARY_PATH before starting its Python process. Torch also asks rocm_sdk to preload hipBLASLt by absolute package path, so LD_LIBRARY_PATH alone can load both the shared baseline and overlay. Copy [hostlaunch/runtime-tools/overlay_sdk.py](hostlaunch/runtime-tools/overlay_sdk.py) to your Python tools path, set `MXOPT_HOST_OVERLAY=<task_root>/overlay`, and execute `import overlay_sdk` before importing Torch. This process-local adapter redirects only `rocm_sdk.find_libraries("hipblaslt")` to the overlay and preserves shared SDK resolution for every other library. It does not modify Torch or shared files. Assert that `/proc/self/maps` contains exactly one resolved hipBLASLt path, from the selected overlay. Device libraries belong next to the rebuilt host library at `overlay/lib/hipblaslt/library/gfx950`; the hipBLASLt loader finds them relative to the loaded host library. Do not set HIPBLASLT_TENSILE_LIBPATH.

AITER may otherwise fail with `PermissionError: /tmp/aiter_configs/...csv.lock`. Set TMPDIR to your own existing directory before Python starts; this preserves the shipped config bytes while giving each agent its own config locks. Strict two-slot AITER hipb_mm and FlyDSL smokes passed concurrently on physical GPUs 4–7 in the initial host environment, using identical 32x32-quantized source tensors: relL2 `0.001654828`, zero elements outside the FP32 bound, max error/bound `0.4716487`. The expected backend marker is `HOST_BACKENDS_PASS`. Overlay migration smoke evidence is recorded separately in hostlaunch/STATUS.md.

For generator work create a second uv venv, using the same cache and Python version. The m13env container-built rocisa wheel requires GLIBC_2.38 and cannot run on Ubuntu 22.04; rebuild rocisa from your exact worktree with the shared CI compiler. Do not copy an existing venv's site-packages into a new seeded venv.

```bash
source_root=<your-own-worktree>
"$uv" venv --python 3.12.16 "$task_root/generator-venv"
"$uv" pip install --python "$task_root/generator-venv/bin/python" nanobind scikit-build-core cmake ninja setuptools wheel pyyaml joblib msgpack packaging pyflakes filelock numpy tqdm
"$uv" pip install --python "$task_root/generator-venv/bin/python" --no-build-isolation --no-deps "$source_root/projects/hipblaslt/tensilelite/rocisa" --config-settings=cmake.define.ROCM_PATH="$shared_rocm" --config-settings=cmake.define.CMAKE_PREFIX_PATH="$shared_rocm" --config-settings=cmake.define.nanobind_DIR="$task_root/generator-venv/lib/python3.12/site-packages/nanobind/cmake" --config-settings=cmake.define.CMAKE_CXX_COMPILER="$shared_rocm/bin/amdclang++"
"$task_root/generator-venv/bin/python" -c 'import rocisa; print(rocisa.__file__)'
```

Expected generator output: rocisa imports from the agent's generator venv without GLIBC errors. CI compiler is clang `24.0.0git`, LLVM revision `0b12d57f0b92481a0d87da8b99a86819290865eb`. Hostlaunch's normal-library roundtrip reproduces all 484 current primary row/mode source hashes exactly. During iteration regenerate only rows a subsequent change can affect; before final integration regenerate every accepted row in both modes; record hashes and launch metadata, then remove temporary generation/build trees. Keep built device libraries only while they are needed for validation.

For a host rebuild, configure CMAKE_PREFIX_PATH/compilers against the shared installation and CMAKE_INSTALL_PREFIX against an unused agent-owned directory. Install only the rebuilt hipBLASLt host library, its rebuilt TensileLite host dependency, and the case device library; do not install a complete ROCm prefix or write to shared_rocm. The hostlaunch baseline host build uses Release, gfx950, device/clients/extops/matrix-transform/rocRoller OFF, THEROCK ON and dependency fetch ON for msgpack. Its recorded configure/build logs provide the exact original command; subsequent overlays contain the same rebuilt host and per-case normal device libraries.

Build the host from your sparse worktree with this exact configuration (hostlaunch’s initial build used the same flags with a private prefix; that prefix was subsequently deleted and the cache’s install destination must remain agent owned):

```bash
source_root=<your-own-worktree>
"$task_root/generator-venv/bin/cmake" -S "$source_root/projects/hipblaslt" -B "$task_root/build-host" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$shared_rocm/bin/amdclang" -DCMAKE_CXX_COMPILER="$shared_rocm/bin/amdclang++" -DCMAKE_PREFIX_PATH="$shared_rocm" -DCMAKE_INSTALL_PREFIX="$task_root/unused-install" -DGPU_TARGETS=gfx950 -DHIPBLASLT_ENABLE_DEVICE=OFF -DHIPBLASLT_ENABLE_CLIENT=OFF -DHIPBLASLT_ENABLE_EXTOPS=OFF -DHIPBLASLT_ENABLE_MATRIX_TRANSFORM=OFF -DHIPBLASLT_ENABLE_ROCROLLER=OFF -DHIPBLASLT_ENABLE_THEROCK=ON -DHIPBLASLT_ENABLE_FETCH=ON -DPython_EXECUTABLE="$task_root/generator-venv/bin/python"
"$task_root/generator-venv/bin/cmake" --build "$task_root/build-host" -j12
# Stage only rebuilt libraries, never the full install target.
cp "$task_root/build-host/library/libhipblaslt.so.1.5" "$task_root/overlay/lib/"
cp "$task_root/build-host/tensilelite/libtensilelite-host.so.1.0" "$task_root/overlay/lib/"
ln -sf libhipblaslt.so.1.5 "$task_root/overlay/lib/libhipblaslt.so.1"
ln -sf libhipblaslt.so.1 "$task_root/overlay/lib/libhipblaslt.so"
ln -sf libtensilelite-host.so.1.0 "$task_root/overlay/lib/libtensilelite-host.so.1"
ln -sf libtensilelite-host.so.1 "$task_root/overlay/lib/libtensilelite-host.so"
```

For each case, `hostlaunch/checkout/projects/hipblaslt/prototypes/mxopt/hostlaunch/prepare_cpu.py` emits normal FreeSize logic with every exact accepted config and source SHA256; `hostlaunch/create_library.py <task_root> <case>` invokes TensileLite’s standard library build (gfx950, HIP, msgpack, COV4, 12 jobs). Copy only its `build/library/gfx950/` tree to `overlay/lib/hipblaslt/library/gfx950/`. `indices.json` must identify the serialized solution index for every row/mode, including duplicate-source modes; do not assume source hashes are unique across shapes. Keep hashes and launch records, delete regeneration/build trees after final review evidence is recorded.

Hostlaunch discovered that normal symbol-based library deduplication can collapse distinct accepted mxopt rows: their exported names omit MxOpts and normalize fixed XCC selectors. `build_singletons.py <task_root> [cases...] --jobs 12` therefore invokes the same normal library builder separately for each distinct accepted source hash, verifies the actual emitted `.s` SHA256, copies each unchanged code object to `mxopt-<source-sha256>.co`, and combines its normal serialized solution record with the case's original index and `libraryLogicIndex`. The optional host-only `mxoptHostCodeObject` field selects this file when `MXOPT_HOSTLAUNCH_CODE_OBJECTS=1`; the same gate scopes native function-cache keys to the code object and symbol. All calls still use AITER hipb_mm solution indices and native hipBLASLt argument/workspace generation. No assembly or code-object bytes are edited. Capture validation must check the actual module path and code-object SHA256 as well as launch fields. Delete isolated build trees after retaining source/code-object hashes and serialized index manifests.
