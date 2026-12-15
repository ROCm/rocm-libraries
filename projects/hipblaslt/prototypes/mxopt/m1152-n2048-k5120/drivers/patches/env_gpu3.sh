export AITER_JIT_DIR=/venv/cache-gpu3/aiter TRITON_CACHE_DIR=/venv/cache-gpu3/triton FLYDSL_RUNTIME_CACHE_DIR=/venv/cache-gpu3/flydsl PYTORCH_KERNEL_CACHE_PATH=/venv/cache-gpu3/torch AMD_COMGR_CACHE_DIR=/venv/cache-gpu3/comgr
export RT_BUS=75
mkdir -p "$AITER_JIT_DIR" "$TRITON_CACHE_DIR" "$FLYDSL_RUNTIME_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$AMD_COMGR_CACHE_DIR"
