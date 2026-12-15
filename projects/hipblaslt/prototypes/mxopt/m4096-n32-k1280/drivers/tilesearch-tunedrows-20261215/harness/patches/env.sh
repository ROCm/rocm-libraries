source /venv/bin/activate
export PATH=/venv/bin:/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
export PYTHONPATH=/workspace/patches:/workspace/asmlab/python:/workspace/asmlab/scripts:/env/sources/aiter
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/rocm_sysdeps/lib:/opt/rocm/llvm/lib:/opt/rocm/lib/host-math/lib
export AITER_JIT_DIR=/venv/cache/aiter TRITON_CACHE_DIR=/venv/cache/triton FLYDSL_RUNTIME_CACHE_DIR=/venv/cache/flydsl PYTORCH_KERNEL_CACHE_PATH=/venv/cache/torch AMD_COMGR_CACHE_DIR=/venv/cache/comgr
export HIP_VISIBLE_DEVICES=0 HIP_ONLINE_TUNING=0 ASMLAB_LIB=prod
unset CPATH CPLUS_INCLUDE_PATH AITER_HIPBLASLT_PATH HIPBLASLT_TENSILE_LIBPATH
mkdir -p "$AITER_JIT_DIR" "$TRITON_CACHE_DIR" "$FLYDSL_RUNTIME_CACHE_DIR" "$PYTORCH_KERNEL_CACHE_PATH" "$AMD_COMGR_CACHE_DIR"
