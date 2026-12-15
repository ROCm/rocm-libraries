# Source inside a round7 task container. The primary selected GPU is logical 0.
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
export ASMLAB_T=${ASMLAB_T:-32} ASMLAB_H1=${ASMLAB_H1:-5120} ASMLAB_H2=${ASMLAB_H2:-1152}
unset AITER_HIPBLASLT_PATH HIPBLASLT_TENSILE_LIBPATH CPATH CPLUS_INCLUDE_PATH
unset HIPBLASLT_LOG_FILE HIPBLASLT_LOG_MASK TORCH_BLAS_PREFER_HIPBLASLT
export PYTHONPATH=/workspace/asmlab:/workspace/asmlab/scripts:/workspace/sources/benchmark:/workspace/sources/vllm:/workspace/sources/aiter
export AITER_JIT_DIR=/workspace/cache/aiter
export TRITON_CACHE_DIR=/workspace/cache/triton
export FLYDSL_RUNTIME_CACHE_DIR=/workspace/cache/flydsl
export PYTORCH_KERNEL_CACHE_PATH=/workspace/cache/torch
export AMD_COMGR_CACHE_DIR=/workspace/cache/comgr
export LD_LIBRARY_PATH=/opt/rocm/lib:/opt/rocm/lib/rocm_sysdeps/lib:/opt/rocm/llvm/lib
asmlab_configs=/workspace/sources/aiter/aiter/configs
export AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_MXSCALE_BPRESHUFFLE=$asmlab_configs/a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$asmlab_configs/model_configs/dsv4_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv:$asmlab_configs/model_configs/dsv41_a8w8_blockscale_mxscale_bpreshuffle_tuned_gemm.csv
unset asmlab_configs
# Exploratory private library selection retained for existing assembly scripts.
case "${ASMLAB_LIB:-prod}" in
  prod) ;;
  /*) export LD_LIBRARY_PATH=$ASMLAB_LIB/lib:$LD_LIBRARY_PATH
      export TORCH_BLAS_PREFER_HIPBLASLT=0 ;;
  *) echo "ASMLAB_LIB must be prod or an absolute exploratory install path" >&2; return 1 ;;
esac
