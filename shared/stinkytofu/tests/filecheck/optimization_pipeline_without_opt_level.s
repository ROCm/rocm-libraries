# RUN: %stinkytofu-opt --arch gfx1250 %s --optimization-pipeline=fmha-minimal --emit-asm 2>&1
# XFAIL
#
# OptimizationPipeline picks the pipeline -O<N> runs, so stinkytofu-opt takes
# --optimization-pipeline only together with -O<N>. Without it the tool reports this error and
# exits with status 1, which XFAIL notes but does not check.
#
# CHECK: Error: --optimization-pipeline applies to the -O<N> pipeline only

.amdgcn_target "amdgcn-amd-amdhsa--gfx1250"
.text

optimization_pipeline:
    s_endpgm
