# RUN: %stinkytofu-opt --arch gfx1250 %s -O0 --keep-authored=nop,mov,reuse --optimization-pipeline=minimal --emit-asm 2>&1
# XFAIL
#
# OptimizationPipeline is empty or fmha-minimal, matched exactly. stinkytofu-opt reports any
# other name with this message before it builds the pipeline (whose own report would start
# with "FATAL ERROR") and exits with status 1, which XFAIL notes but does not check.
#
# CHECK: Error: OptimizationPipeline: unknown value 'minimal' (known: '', 'fmha-minimal')

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    s_endpgm
